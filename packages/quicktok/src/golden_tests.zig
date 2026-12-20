// SPDX-License-Identifier: Apache-2.0

//! Real-model Zig golden replay suite for `packages/quicktok`.
//!
//! Consumes `golden_manifest.json` produced by `scripts/quicktok/gen_golden.py --export-zig-dir`
//! and replays all 4 pinned Apache-2.0 HuggingFace models directly through Zig's `Library`,
//! `Tokenizer.openModelDir`, `DecodeStream`, `normalizeChatRequestAlloc`, and `Template.openModelDir`.
//! Run via `zig build quicktok-golden-test -Dquicktok-lib=<path> -Dquicktok-golden-manifest=<path>`.

const std = @import("std");
const fsopen = @import("fsopen");
const qt = @import("quicktok");
const opts = @import("quicktok_golden_opts");

const testing = std.testing;

const EncodeCase = struct {
    text: []const u8,
    add_special_tokens: bool,
    encode_special_tokens: bool,
    ids: []const u32,
};

const DecodeStreamCase = struct {
    skip_special_tokens: bool,
    ids: []const u32,
    deltas: []const []const u8,
};

const ChatCase = struct {
    name: []const u8,
    raw_request: []const u8,
    expect_error: bool,
    rendered: ?[]const u8 = null,
    token_ids: ?[]const u32 = null,
};

const ModelManifest = struct {
    name: []const u8,
    model_dir: []const u8,
    sha256: []const u8,
    now_unix: i64,
    encode_cases: []const EncodeCase,
    decode_stream_cases: []const DecodeStreamCase,
    chat_cases: []const ChatCase,
};

const GoldenManifest = struct {
    models: []const ModelManifest,
};

test "quicktok golden: replay real HF models through Zig Tokenizer, DecodeStream, normalizer, and Template" {
    const gpa = testing.allocator;

    const raw_manifest = try fsopen.readAlloc(gpa, fsopen.CWD, opts.golden_manifest_path, .{
        .source = .typed,
        .max_bytes = 64 * 1024 * 1024,
    });
    defer gpa.free(raw_manifest);

    const parsed = try std.json.parseFromSlice(GoldenManifest, gpa, raw_manifest, .{
        .ignore_unknown_fields = false,
    });
    defer parsed.deinit();

    // Refuse empty or truncated manifests (4 pinned Apache-2.0 models expected).
    try testing.expect(parsed.value.models.len >= 4);

    var lib = try qt.Library.open(opts.quicktok_lib_path);
    defer lib.close();

    for (parsed.value.models) |m| {
        try testing.expect(m.encode_cases.len > 0);
        try testing.expect(m.decode_stream_cases.len > 0);
        try testing.expect(m.chat_cases.len > 0);

        var tok = try qt.Tokenizer.openModelDir(gpa, &lib, m.model_dir);
        defer tok.deinit();

        var tpl = try qt.Template.openModelDir(gpa, &lib, m.model_dir, null);
        defer tpl.deinit();

        // 1. Replay all 4-mode encode goldens.
        for (m.encode_cases) |ec| {
            const got_ids = try tok.encodeAlloc(gpa, ec.text, .{
                .add_special_tokens = ec.add_special_tokens,
                .encode_special_tokens = ec.encode_special_tokens,
            });
            defer gpa.free(got_ids);
            try testing.expectEqualSlices(u32, ec.ids, got_ids);
        }

        // 2. Replay all DecodeStream step-by-step goldens.
        for (m.decode_stream_cases) |dc| {
            try testing.expectEqual(dc.ids.len, dc.deltas.len);
            var stream = try tok.newDecodeStream(dc.skip_special_tokens);
            defer stream.deinit();
            for (dc.ids, dc.deltas) |tid, expected_delta| {
                const got_opt = try stream.step(tid);
                const got = got_opt orelse "";
                try testing.expectEqualStrings(expected_delta, got);
            }
        }

        // 3. Replay all chat template cases (D10 normalize -> render -> end-to-end encode).
        for (m.chat_cases) |cc| {
            const norm = try lib.normalizeChatRequestAlloc(gpa, cc.raw_request);
            defer gpa.free(norm);

            if (cc.expect_error) {
                try testing.expectError(error.TemplateError, tpl.renderAlloc(gpa, norm, m.now_unix));
            } else {
                const rendered = try tpl.renderAlloc(gpa, norm, m.now_unix);
                defer gpa.free(rendered);
                const expected_rendered = cc.rendered orelse return error.TestUnexpectedResult;
                try testing.expectEqualStrings(expected_rendered, rendered);

                const expected_ids = cc.token_ids orelse return error.TestUnexpectedResult;
                const e2e_ids = try tok.encodeAlloc(gpa, rendered, .{
                    .add_special_tokens = false,
                    .encode_special_tokens = false,
                });
                defer gpa.free(e2e_ids);
                try testing.expectEqualSlices(u32, expected_ids, e2e_ids);
            }
        }
    }
}
