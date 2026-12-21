// SPDX-License-Identifier: Apache-2.0

//! Real-model native Zig golden replay suite for pure-Zig `packages/quicktok`.
//!
//! Consumes `golden_manifest.json` produced by `scripts/quicktok/gen_golden.py --export-zig-dir`,
//! verifies exact 1-to-1 SHA-256 bijection with the compiled-in allowlist (`qt.allowlistShasAlloc`),
//! and replays all pinned Apache-2.0 HuggingFace models natively across:
//! - 4-mode `EncodeOptions` goldens
//! - Full 1,112,064 Unicode scalar sweep (543 chunk SHA-256 digests)
//! - Stateful `DecodeStream` step-by-step goldens
//! - D10 request-layer refusal goldens
//! - 22/22 chat template normalize -> render -> end-to-end encode goldens
//!
//! Run via `zig build quicktok-golden-test -Dquicktok-golden-manifest=<path>`.

const std = @import("std");
const fsopen = @import("fsopen");
const qt = @import("quicktok");
const opts = @import("quicktok_golden_opts");

const UNICODE_CHUNK_SIZE: usize = 2048;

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

const RefusalCase = struct {
    name: []const u8,
    raw_request: []const u8,
    expected_error: []const u8,
};

const ModelManifest = struct {
    name: []const u8,
    model_dir: []const u8,
    sha256: []const u8,
    now_unix: i64,
    encode_cases: []const EncodeCase,
    decode_stream_cases: []const DecodeStreamCase,
    chat_cases: []const ChatCase,
    unicode_chunk_sha256s: []const []const u8,
};

const GoldenManifest = struct {
    models: []const ModelManifest,
    refusal_cases: []const RefusalCase,
};

fn buildUnicodeChunkText(allocator: std.mem.Allocator, chunk_idx: usize) !?[]u8 {
    // All Unicode scalar values: 0x0000..0xD7FF (55,296) + 0xE000..0x10FFFF (1,056,768) = 1,112,064.
    const low_count: usize = 0xD800;
    const total: usize = 0xD800 + (0x110000 - 0xE000);
    const start = chunk_idx * UNICODE_CHUNK_SIZE;
    if (start >= total) return null;
    const end = @min(start + UNICODE_CHUNK_SIZE, total);

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try buf.ensureTotalCapacity(allocator, (end - start) * 4);
    var utf8: [4]u8 = undefined;
    for (start..end) |idx| {
        const cp: u21 = @intCast(if (idx < low_count) idx else idx + 0x800);
        const n = std.unicode.utf8Encode(cp, &utf8) catch unreachable;
        buf.appendSliceAssumeCapacity(utf8[0..n]);
    }
    return try buf.toOwnedSlice(allocator);
}

fn hashU32SliceLeHex(ids: []const u32) [64]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var le: [4]u8 = undefined;
    for (ids) |id| {
        std.mem.writeInt(u32, &le, id, .little);
        hasher.update(&le);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn resolveModelDirAlloc(allocator: std.mem.Allocator, manifest_path: []const u8, model_dir: []const u8) ![]u8 {
    if (std.fs.path.isAbsolute(model_dir)) return allocator.dupe(u8, model_dir);
    const base = std.fs.path.dirname(manifest_path) orelse ".";
    return std.fs.path.join(allocator, &.{ base, model_dir });
}

test "quicktok golden: allowlist bijection, full Unicode sweep, D10 refusals, and real HF model replay" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const allowlist_shas = try qt.allowlistShasAlloc(gpa);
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

    // Enforce exact 1-to-1 bijection between compiled allowlist and golden_manifest.json.
    try std.testing.expectEqual(allowlist_shas.len, parsed.value.models.len);
    for (allowlist_shas) |expected_sha| {
        var count: usize = 0;
        for (parsed.value.models) |m| {
            if (std.mem.eql(u8, m.sha256, &expected_sha)) count += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), count);
    }

    // 0. Replay D10 request-layer refusal cases.
    try std.testing.expect(parsed.value.refusal_cases.len > 0);
    for (parsed.value.refusal_cases) |rc| {
        if (qt.normalizeChatRequestAlloc(gpa, rc.raw_request)) |norm| {
            gpa.free(norm);
            return error.TestUnexpectedResult;
        } else |err| {
            try std.testing.expectEqualStrings(rc.expected_error, @errorName(err));
        }
    }

    for (parsed.value.models) |m| {
        try std.testing.expect(qt.isHex64(m.sha256));
        try std.testing.expect(m.encode_cases.len > 0);
        try std.testing.expect(m.decode_stream_cases.len > 0);
        try std.testing.expect(m.chat_cases.len > 0);
        try std.testing.expectEqual(@as(usize, 543), m.unicode_chunk_sha256s.len);

        const resolved_dir = try resolveModelDirAlloc(gpa, opts.golden_manifest_path, m.model_dir);
        defer gpa.free(resolved_dir);

        var tok = try qt.Tokenizer.openModelDir(io, gpa, resolved_dir);
        defer tok.deinit();

        var tpl = try qt.Template.openModelDir(gpa, resolved_dir, null);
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

        // 2. Replay full 1,112,064 Unicode scalar sweep natively (543 chunks x 2048).
        for (m.unicode_chunk_sha256s, 0..) |expected_hex, chunk_idx| {
            const chunk = (try buildUnicodeChunkText(gpa, chunk_idx)) orelse return error.TestUnexpectedResult;
            defer gpa.free(chunk);
            const got_ids = try tok.encodeAlloc(gpa, chunk, .{
                .add_special_tokens = false,
                .encode_special_tokens = false,
            });
            defer gpa.free(got_ids);
            const got_hex = hashU32SliceLeHex(got_ids);
            try std.testing.expectEqualStrings(expected_hex, &got_hex);
        }

        // 3. Replay all DecodeStream step-by-step goldens.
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

        // 4. Replay all chat template cases (D10 normalize -> render -> end-to-end encode).
        for (m.chat_cases) |cc| {
            const norm = try qt.normalizeChatRequestAlloc(gpa, cc.raw_request);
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
