// SPDX-License-Identifier: Apache-2.0

//! Real-model Zig golden replay suite for `packages/quicktok`.
//!
//! Consumes `golden_manifest.json` produced by `scripts/quicktok/gen_golden.py --export-zig-dir`,
//! verifies exact 1-to-1 SHA-256 bijection with `packages/quicktok/rust/src/allowlist.rs`, and
//! replays all pinned Apache-2.0 HuggingFace models directly through Zig's `Library`,
//! `Tokenizer.openModelDir`, `DecodeStream`, `normalizeChatRequestAlloc`, and `Template.openModelDir`.
//! Run via `zig build quicktok-golden-test -Dquicktok-lib=<path> -Dquicktok-golden-manifest=<path>`.

const std = @import("std");
const fsopen = @import("fsopen");
const qt = @import("quicktok");
const opts = @import("quicktok_golden_opts");

const allowlist_rs_src = @embedFile("allowlist_rs");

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

fn isHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        const ok = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f');
        if (!ok) return false;
    }
    return true;
}

/// Extract every `sha256_hex: "<64 lowercase hex>"` from `allowlist.rs`.
fn parseAllowlistShas(allocator: std.mem.Allocator) ![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer list.deinit(allocator);

    const needle = "sha256_hex:";
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, allowlist_rs_src, pos, needle)) |idx| {
        pos = idx + needle.len;
        while (pos < allowlist_rs_src.len and (allowlist_rs_src[pos] == ' ' or allowlist_rs_src[pos] == '\t' or allowlist_rs_src[pos] == '\n' or allowlist_rs_src[pos] == '\r')) {
            pos += 1;
        }
        // Skip the struct field declaration (`pub sha256_hex: &'static str,`).
        if (pos >= allowlist_rs_src.len or allowlist_rs_src[pos] != '"') continue;
        const q2 = std.mem.indexOfScalarPos(u8, allowlist_rs_src, pos + 1, '"') orelse return error.InvalidAllowlistSha;
        const hex = allowlist_rs_src[pos + 1 .. q2];
        pos = q2 + 1;
        if (!isHex64(hex)) return error.InvalidAllowlistSha;
        // Refuse duplicate SHA-256 entries in allowlist.rs.
        for (list.items) |prev| {
            if (std.mem.eql(u8, prev, hex)) return error.DuplicateAllowlistSha;
        }
        try list.append(allocator, hex);
    }
    if (list.items.len == 0) return error.EmptyAllowlist;
    return list.toOwnedSlice(allocator);
}

test "quicktok golden: allowlist bijection and replay of real HF models through Zig Tokenizer, DecodeStream, normalizer, and Template" {
    const gpa = std.testing.allocator;

    const allowlist_shas = try parseAllowlistShas(gpa);
    defer gpa.free(allowlist_shas);

    const raw_manifest = try fsopen.readAlloc(gpa, fsopen.CWD, opts.golden_manifest_path, .{
        .source = .typed,
        .max_bytes = 64 * 1024 * 1024,
    });
    defer gpa.free(raw_manifest);

    const parsed = try std.json.parseFromSlice(GoldenManifest, gpa, raw_manifest, .{
        .ignore_unknown_fields = false,
    });
    defer parsed.deinit();

    // Enforce exact 1-to-1 bijection between `allowlist.rs` and `golden_manifest.json`:
    // an extra unverified allowlist entry or duplicate/missing manifest entry fails closed.
    try std.testing.expectEqual(allowlist_shas.len, parsed.value.models.len);
    for (allowlist_shas) |expected_sha| {
        var count: usize = 0;
        for (parsed.value.models) |m| {
            if (std.mem.eql(u8, m.sha256, expected_sha)) count += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), count);
    }

    var lib = try qt.Library.open(opts.quicktok_lib_path);
    defer lib.close();

    for (parsed.value.models) |m| {
        try std.testing.expect(isHex64(m.sha256));
        try std.testing.expect(m.encode_cases.len > 0);
        try std.testing.expect(m.decode_stream_cases.len > 0);
        try std.testing.expect(m.chat_cases.len > 0);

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
            try std.testing.expectEqualSlices(u32, ec.ids, got_ids);
        }

        // 2. Replay all DecodeStream step-by-step goldens.
        for (m.decode_stream_cases) |dc| {
            try std.testing.expectEqual(dc.ids.len, dc.deltas.len);
            var stream = try tok.newDecodeStream(dc.skip_special_tokens);
            defer stream.deinit();
            for (dc.ids, dc.deltas) |tid, expected_delta| {
                const got_opt = try stream.step(tid);
                const got = got_opt orelse "";
                try std.testing.expectEqualStrings(expected_delta, got);
            }
        }

        // 3. Replay all chat template cases (D10 normalize -> render -> end-to-end encode).
        for (m.chat_cases) |cc| {
            const norm = try lib.normalizeChatRequestAlloc(gpa, cc.raw_request);
            defer gpa.free(norm);

            if (cc.expect_error) {
                try std.testing.expectError(error.TemplateError, tpl.renderAlloc(gpa, norm, m.now_unix));
            } else {
                const rendered = try tpl.renderAlloc(gpa, norm, m.now_unix);
                defer gpa.free(rendered);
                const expected_rendered = cc.rendered orelse return error.TestUnexpectedResult;
                try std.testing.expectEqualStrings(expected_rendered, rendered);

                const expected_ids = cc.token_ids orelse return error.TestUnexpectedResult;
                const e2e_ids = try tok.encodeAlloc(gpa, rendered, .{
                    .add_special_tokens = false,
                    .encode_special_tokens = false,
                });
                defer gpa.free(e2e_ids);
                try std.testing.expectEqualSlices(u32, expected_ids, e2e_ids);
            }
        }
    }
}
