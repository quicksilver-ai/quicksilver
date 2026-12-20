// SPDX-License-Identifier: Apache-2.0

//! Headless CPU unit, FFI contract, stateful `DecodeStream`, and TSAN concurrency tests
//! for `packages/quicktok`.

const std = @import("std");
const qt = @import("quicktok");
const test_opts = @import("quicktok_test_opts");

const testing = std.testing;
const Allocator = std.mem.Allocator;

// ── Fake VTable for ABI / version / backend / panic-status unit tests ───────

const FakeConfig = struct {
    abi_fn_ver: u32 = qt.ABI_REV,
    info_abi_ver: u32 = qt.ABI_REV,
    info_status: qt.Status = .ok,
    tok_ver: ?[*:0]const u8 = "0.22.1",
    regex_backend: ?[*:0]const u8 = "onig",
    encode_status: qt.Status = .ok,
    last_err: []const u8 = "",
};

var g_fake_cfg: FakeConfig = .{};
var g_fake_tok_sentinel: u8 = 0;

fn fakeAbiVersion() callconv(.c) u32 {
    return g_fake_cfg.abi_fn_ver;
}

fn fakeInfo(out: *qt.Info) callconv(.c) qt.Status {
    out.abi_version = g_fake_cfg.info_abi_ver;
    out.tokenizers_version = g_fake_cfg.tok_ver;
    out.regex_backend = g_fake_cfg.regex_backend;
    return g_fake_cfg.info_status;
}

fn fakeLastError(out: ?[*]u8, cap: usize) callconv(.c) usize {
    const msg = g_fake_cfg.last_err;
    if (out) |ptr| {
        if (cap > 0) {
            const n = @min(msg.len, cap - 1);
            if (n > 0) @memcpy(ptr[0..n], msg[0..n]);
            ptr[n] = 0;
        }
    }
    return msg.len;
}

fn fakeOpenJson(_: [*]const u8, _: usize, out_handle: *?*qt.RawTokenizer) callconv(.c) qt.Status {
    out_handle.* = @ptrCast(&g_fake_tok_sentinel);
    return .ok;
}

fn fakeFree(_: ?*qt.RawTokenizer) callconv(.c) void {}
fn fakeVocabSize(_: *const qt.RawTokenizer, _: bool) callconv(.c) u32 {
    return 42;
}

fn fakeEncode(
    _: *const qt.RawTokenizer,
    _: ?[*]const u8,
    _: usize,
    _: bool,
    _: bool,
    out_ids: *?[*]u32,
    out_len: *usize,
) callconv(.c) qt.Status {
    out_ids.* = null;
    out_len.* = 0;
    return g_fake_cfg.encode_status;
}

fn fakeU32Free(_: ?[*]u32, _: usize) callconv(.c) void {}
fn fakeBytesFree(_: ?[*]u8, _: usize) callconv(.c) void {}

fn fakeDecode(
    _: *const qt.RawTokenizer,
    _: ?[*]const u32,
    _: usize,
    _: bool,
    out_bytes: *?[*]u8,
    out_len: *usize,
) callconv(.c) qt.Status {
    out_bytes.* = null;
    out_len.* = 0;
    return .ok;
}

fn fakeIdToToken(_: *const qt.RawTokenizer, _: u32, out_bytes: *?[*]u8, out_len: *usize) callconv(.c) qt.Status {
    out_bytes.* = null;
    out_len.* = 0;
    return .not_found;
}

fn fakeStreamNew(_: *const qt.RawTokenizer, _: bool, out_stream: *?*qt.RawDecodeStream) callconv(.c) qt.Status {
    out_stream.* = null;
    return .decode_failed;
}

fn fakeStreamStep(_: *qt.RawDecodeStream, _: u32, out_ptr: *?[*]const u8, out_len: *usize) callconv(.c) qt.Status {
    out_ptr.* = null;
    out_len.* = 0;
    return .ok;
}

fn fakeStreamFree(_: ?*qt.RawDecodeStream) callconv(.c) void {}

const fake_vtable: qt.VTable = .{
    .abi_version = fakeAbiVersion,
    .info = fakeInfo,
    .last_error = fakeLastError,
    .tok_open_json = fakeOpenJson,
    .tok_free = fakeFree,
    .tok_vocab_size = fakeVocabSize,
    .tok_encode = fakeEncode,
    .u32_free = fakeU32Free,
    .bytes_free = fakeBytesFree,
    .tok_decode = fakeDecode,
    .tok_id_to_token = fakeIdToToken,
    .decode_stream_new = fakeStreamNew,
    .decode_stream_step = fakeStreamStep,
    .decode_stream_free = fakeStreamFree,
};

test "quicktok: Library.openFromVTable enforces ABI version, pinned crate version, onig backend, and status mapping" {
    const gpa = testing.allocator;

    // 1. Valid vtable succeeds.
    g_fake_cfg = .{};
    var lib = try qt.Library.openFromVTable(fake_vtable);
    defer lib.close();
    try testing.expectEqualStrings(qt.PINNED_TOKENIZERS_CRATE, lib.tokenizers_version);
    try testing.expectEqualStrings(qt.PINNED_REGEX_BACKEND, lib.regex_backend);

    // 2. ABI version mismatch (function & struct).
    g_fake_cfg = .{ .abi_fn_ver = 99 };
    try testing.expectError(error.AbiVersionMismatch, qt.Library.openFromVTable(fake_vtable));
    g_fake_cfg = .{ .info_abi_ver = 2 };
    try testing.expectError(error.AbiVersionMismatch, qt.Library.openFromVTable(fake_vtable));

    // 3. Crate version mismatch refused.
    g_fake_cfg = .{ .tok_ver = "0.21.0" };
    try testing.expectError(error.VersionMismatch, qt.Library.openFromVTable(fake_vtable));

    // 4. Non-onig regex backend (`fancy-regex`) refused.
    g_fake_cfg = .{ .regex_backend = "fancy-regex" };
    try testing.expectError(error.UnsupportedRegexBackend, qt.Library.openFromVTable(fake_vtable));

    // 5. Panic status during qt_info refused.
    g_fake_cfg = .{ .info_status = .panic };
    try testing.expectError(error.DylibPanic, qt.Library.openFromVTable(fake_vtable));

    // 6. Non-existent dylib fails closed with LibraryLoadFailed.
    try testing.expectError(error.LibraryLoadFailed, qt.Library.open("/nonexistent/libquicktok_missing.dylib"));

    // 7. Error mapping + lastErrorAlloc through valid fake vtable.
    g_fake_cfg = .{ .encode_status = .invalid_utf8, .last_err = "invalid utf8 test" };
    var tok = try qt.Tokenizer.openJsonBytes(&lib, "{}");
    defer tok.deinit();
    try testing.expectEqual(@as(u32, 42), tok.vocabSize(true));
    try testing.expectError(error.InvalidUtf8, tok.encodeAlloc(gpa, "x", .{
        .add_special_tokens = false,
        .encode_special_tokens = false,
    }));
    const diag = try lib.lastErrorAlloc(gpa);
    defer gpa.free(diag);
    try testing.expectEqualStrings("invalid utf8 test", diag);

    g_fake_cfg.encode_status = .panic;
    try testing.expectError(error.DylibPanic, tok.encodeAlloc(gpa, "x", .{
        .add_special_tokens = true,
        .encode_special_tokens = true,
    }));

    try testing.expect((try tok.idToTokenAlloc(gpa, 123)) == null);
}

// ── Synthetic HF tokenizer.json fixtures for real libquicktok FFI tests ─────

/// Synthetic WordLevel + ByteLevel + TemplateProcessing (BOS) + AddedToken(special=true)
/// that intentionally configures truncation (max_length=2) and Fixed padding (16) so tests
/// prove `qt_tok_open_json` calls `with_truncation(None)` and `with_padding(None)` at load.
const SYNTHETIC_BPE_SPECIAL_JSON =
    \\{
    \\  "version": "1.0",
    \\  "truncation": { "direction": "Right", "max_length": 2, "strategy": "LongestFirst", "stride": 0 },
    \\  "padding": { "strategy": { "Fixed": 16 }, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "<pad>" },
    \\  "added_tokens": [
    \\    { "id": 0, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 1, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 2, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
    \\  ],
    \\  "normalizer": null,
    \\  "pre_tokenizer": {
    \\    "type": "ByteLevel",
    \\    "add_prefix_space": false,
    \\    "trim_offsets": true,
    \\    "use_regex": true
    \\  },
    \\  "post_processor": {
    \\    "type": "TemplateProcessing",
    \\    "single": [
    \\      { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } }
    \\    ],
    \\    "pair": [
    \\      { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } },
    \\      { "Sequence": { "id": "B", "type_id": 1 } }
    \\    ],
    \\    "special_tokens": {
    \\      "<bos>": { "id": "<bos>", "ids": [1], "tokens": ["<bos>"] }
    \\    }
    \\  },
    \\  "decoder": {
    \\    "type": "ByteLevel",
    \\    "add_prefix_space": true,
    \\    "trim_offsets": true,
    \\    "use_regex": true
    \\  },
    \\  "model": {
    \\    "type": "BPE",
    \\    "dropout": null,
    \\    "unk_token": null,
    \\    "continuing_subword_prefix": null,
    \\    "end_of_word_suffix": null,
    \\    "fuse_unk": false,
    \\    "byte_fallback": false,
    \\    "vocab": {
    \\      "<pad>": 0,
    \\      "<bos>": 1,
    \\      "<|end|>": 2,
    \\      "H": 3, "e": 4, "l": 5, "o": 6, "Ġ": 7, "<": 8, "|": 9, "n": 10, "d": 11, ">": 12,
    \\      "w": 13, "r": 14, "a": 15, "b": 16, "c": 17,
    \\      "He": 18, "Hel": 19, "Hell": 20, "Hello": 21
    \\    },
    \\    "merges": [
    \\      "H e",
    \\      "He l",
    \\      "Hel l",
    \\      "Hell o"
    \\    ]
    \\  }
    \\}
;

/// Synthetic SentencePiece-style Metaspace + ByteFallback + Fuse + Strip tokenizer.json
/// proving stateful `DecodeStream` suppresses BOS, strips the leading Metaspace space (P6),
/// and buffers 4-byte UTF-8 ByteFallback emoji (`😀` = F0 9F 98 80) across 4 token steps.
const SYNTHETIC_METASPACE_BYTEFALLBACK_JSON =
    \\{
    \\  "version": "1.0",
    \\  "truncation": null,
    \\  "padding": null,
    \\  "added_tokens": [
    \\    { "id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
    \\  ],
    \\  "normalizer": {
    \\    "type": "Sequence",
    \\    "normalizers": [
    \\      { "type": "Prepend", "prepend": "▁" },
    \\      { "type": "Replace", "pattern": { "String": " " }, "content": "▁" }
    \\    ]
    \\  },
    \\  "pre_tokenizer": null,
    \\  "post_processor": {
    \\    "type": "TemplateProcessing",
    \\    "single": [
    \\      { "SpecialToken": { "id": "<s>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } }
    \\    ],
    \\    "pair": [
    \\      { "SpecialToken": { "id": "<s>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } },
    \\      { "Sequence": { "id": "B", "type_id": 1 } }
    \\    ],
    \\    "special_tokens": {
    \\      "<s>": { "id": "<s>", "ids": [1], "tokens": ["<s>"] }
    \\    }
    \\  },
    \\  "decoder": {
    \\    "type": "Sequence",
    \\    "decoders": [
    \\      { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
    \\      { "type": "ByteFallback" },
    \\      { "type": "Fuse" },
    \\      { "type": "Strip", "content": " ", "start": 1, "stop": 0 }
    \\    ]
    \\  },
    \\  "model": {
    \\    "type": "BPE",
    \\    "dropout": null,
    \\    "unk_token": "<unk>",
    \\    "continuing_subword_prefix": null,
    \\    "end_of_word_suffix": null,
    \\    "fuse_unk": false,
    \\    "byte_fallback": true,
    \\    "vocab": {
    \\      "<unk>": 0,
    \\      "<s>": 1,
    \\      "▁": 2,
    \\      "H": 3, "e": 4, "l": 5, "o": 6,
    \\      "w": 7, "r": 8, "d": 9, "!": 10,
    \\      "▁H": 11, "▁He": 12, "▁Hel": 13, "▁Hell": 14, "▁Hello": 15,
    \\      "▁w": 16, "▁wo": 17, "▁wor": 18, "▁worl": 19, "▁world": 20,
    \\      "<0xF0>": 21, "<0x9F>": 22, "<0x98>": 23, "<0x80>": 24
    \\    },
    \\    "merges": [
    \\      "▁ H", "▁H e", "▁He l", "▁Hel l", "▁Hell o",
    \\      "▁ w", "▁w o", "▁wo r", "▁wor l", "▁worl d"
    \\    ]
    \\  }
    \\}
;

test "quicktok dylib: real libquicktok encode modes (D5/D6), no_truncation/no_padding, UTF-8 check, fsopen, DecodeStream (P6), TSAN concurrency" {
    const lib_path = test_opts.quicktok_lib_path orelse return;
    const gpa = testing.allocator;
    const io = testing.io;

    var lib = try qt.Library.open(lib_path);
    defer lib.close();
    try testing.expectEqualStrings(qt.PINNED_TOKENIZERS_CRATE, lib.tokenizers_version);
    try testing.expectEqualStrings(qt.PINNED_REGEX_BACKEND, lib.regex_backend);

    // 1. Malformed tokenizer.json fails closed with LoadFailed + diagnostic.
    try testing.expectError(error.LoadFailed, qt.Tokenizer.openJsonBytes(&lib, "{not valid json"));
    const bad_diag = try lib.lastErrorAlloc(gpa);
    defer gpa.free(bad_diag);
    try testing.expect(bad_diag.len > 0);

    // 2. BPE + special tokens + truncation/padding disabled at load + D5/D6 both modes.
    {
        var tok = try qt.Tokenizer.openJsonBytes(&lib, SYNTHETIC_BPE_SPECIAL_JSON);
        defer tok.deinit();
        try testing.expectEqual(@as(u32, 22), tok.vocabSize(true));

        // Long input (>2 tokens, <16 tokens) must NOT be truncated to 2 or padded to 16.
        const ids_plain = try tok.encodeAlloc(gpa, "abcabc", .{
            .add_special_tokens = false,
            .encode_special_tokens = true,
        });
        defer gpa.free(ids_plain);
        try testing.expectEqualSlices(u32, &.{ 15, 16, 17, 15, 16, 17 }, ids_plain);

        // D5/D6 mode matrix on input containing special-token text `<|end|>`:
        const input = "a<|end|>b";
        // (a) add_special=true, encode_special=false: BOS (1) + 'a' (15) + special <|end|> (2) + 'b' (16)
        const ids_tf = try tok.encodeAlloc(gpa, input, .{
            .add_special_tokens = true,
            .encode_special_tokens = false,
        });
        defer gpa.free(ids_tf);
        try testing.expectEqualSlices(u32, &.{ 1, 15, 2, 16 }, ids_tf);

        // (b) add_special=false, encode_special=false (chat mode): 'a' (15) + special <|end|> (2) + 'b' (16)
        const ids_ff = try tok.encodeAlloc(gpa, input, .{
            .add_special_tokens = false,
            .encode_special_tokens = false,
        });
        defer gpa.free(ids_ff);
        try testing.expectEqualSlices(u32, &.{ 15, 2, 16 }, ids_ff);

        // (c) add_special=true, encode_special=true (D5/D6 /v1/completions mode): BOS (1) + ordinary chars, NEVER ID 2!
        const ids_tt = try tok.encodeAlloc(gpa, input, .{
            .add_special_tokens = true,
            .encode_special_tokens = true,
        });
        defer gpa.free(ids_tt);
        try testing.expectEqualSlices(u32, &.{ 1, 15, 8, 9, 4, 10, 11, 9, 12, 16 }, ids_tt);

        // (d) add_special=false, encode_special=true: NO BOS and NEVER ID 2!
        const ids_ft = try tok.encodeAlloc(gpa, input, .{
            .add_special_tokens = false,
            .encode_special_tokens = true,
        });
        defer gpa.free(ids_ft);
        try testing.expectEqualSlices(u32, ids_tt[1..], ids_ft);

        // Invalid UTF-8 rejected with typed error.InvalidUtf8 + diagnostic.
        try testing.expectError(error.InvalidUtf8, tok.encodeAlloc(gpa, &.{ 0xFF, 0xFE }, .{
            .add_special_tokens = false,
            .encode_special_tokens = true,
        }));
        const utf8_diag = try lib.lastErrorAlloc(gpa);
        defer gpa.free(utf8_diag);
        try testing.expect(utf8_diag.len > 0);

        // idToTokenAlloc returns exact vocab string or null if out of range.
        const t2 = (try tok.idToTokenAlloc(gpa, 2)) orelse return error.TestUnexpectedResult;
        defer gpa.free(t2);
        try testing.expectEqualStrings("<|end|>", t2);
        try testing.expect((try tok.idToTokenAlloc(gpa, 999_999)) == null);
    }

    // 3. Stateful DecodeStream (Metaspace + ByteFallback + Fuse + Strip): fixes P6 leading space & buffers 4-byte emoji.
    {
        var tok = try qt.Tokenizer.openJsonBytes(&lib, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON);
        const ids = try tok.encodeAlloc(gpa, "Hello world!😀", .{
            .add_special_tokens = true,
            .encode_special_tokens = false,
        });
        defer gpa.free(ids);
        // Expected: [1 (<s>), 15 (▁Hello), 20 (▁world), 10 (!), 21 (<0xF0>), 22 (<0x9F>), 23 (<0x98>), 24 (<0x80>)]
        try testing.expectEqualSlices(u32, &.{ 1, 15, 20, 10, 21, 22, 23, 24 }, ids);

        const batch_decoded = try tok.decodeAlloc(gpa, ids, true);
        defer gpa.free(batch_decoded);
        try testing.expectEqualStrings("Hello world!😀", batch_decoded);

        var stream = try tok.newDecodeStream(true);
        // Deliberately free `tok` BEFORE stepping/freeing `stream` to prove Arc<Tokenizer> pinning!
        tok.deinit();
        defer stream.deinit();

        var assembled: std.ArrayList(u8) = .empty;
        defer assembled.deinit(gpa);

        // Step BOS (1): skipped -> null
        try testing.expect((try stream.step(1)) == null);
        // Step ▁Hello (15): leading Metaspace stripped -> "Hello" (NO leading space!)
        const p_hello = (try stream.step(15)) orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings("Hello", p_hello);
        try assembled.appendSlice(gpa, p_hello);
        // Step ▁world (20) -> " world"
        const p_world = (try stream.step(20)) orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings(" world", p_world);
        try assembled.appendSlice(gpa, p_world);
        // Step ! (10) -> "!"
        const p_bang = (try stream.step(10)) orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings("!", p_bang);
        try assembled.appendSlice(gpa, p_bang);
        // Step 4-byte ByteFallback emoji (21, 22, 23 -> null buffering; 24 -> "😀")
        try testing.expect((try stream.step(21)) == null);
        try testing.expect((try stream.step(22)) == null);
        try testing.expect((try stream.step(23)) == null);
        const p_emoji = (try stream.step(24)) orelse return error.TestUnexpectedResult;
        try testing.expectEqualStrings("😀", p_emoji);
        try assembled.appendSlice(gpa, p_emoji);

        try testing.expectEqualStrings("Hello world!😀", assembled.items);
    }

    // 4. fsopen openModelDir (missing, HF Hub symlink, dangling symlink, regular file).
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer gpa.free(dir_path);

        try testing.expectError(error.NotFound, qt.Tokenizer.openModelDir(gpa, &lib, dir_path));

        try tmp.dir.writeFile(io, .{ .sub_path = "blob_tok.json", .data = SYNTHETIC_BPE_SPECIAL_JSON });
        try tmp.dir.symLink(io, "blob_tok.json", "tokenizer.json", .{});
        var sym_tok = try qt.Tokenizer.openModelDir(gpa, &lib, dir_path);
        sym_tok.deinit();
        try tmp.dir.deleteFile(io, "tokenizer.json");

        try tmp.dir.symLink(io, "missing_blob.json", "tokenizer.json", .{});
        try testing.expectError(error.NotFound, qt.Tokenizer.openModelDir(gpa, &lib, dir_path));
        try tmp.dir.deleteFile(io, "tokenizer.json");

        try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = SYNTHETIC_METASPACE_BYTEFALLBACK_JSON });
        var reg_tok = try qt.Tokenizer.openModelDir(gpa, &lib, dir_path);
        defer reg_tok.deinit();
        try testing.expectEqual(@as(u32, 25), reg_tok.vocabSize(true));
    }

    // 5. Concurrent multi-thread encode (both modes) + independent DecodeStream instances (TSAN check).
    {
        var tok = try qt.Tokenizer.openJsonBytes(&lib, SYNTHETIC_METASPACE_BYTEFALLBACK_JSON);
        defer tok.deinit();

        const WorkerCtx = struct {
            tok: *const qt.Tokenizer,
            gpa: Allocator,
            failed: std.atomic.Value(bool) = .init(false),
        };
        var ctx: WorkerCtx = .{ .tok = &tok, .gpa = gpa };

        const runWorker = struct {
            fn f(c: *WorkerCtx, idx: usize) void {
                for (0..32) |_| {
                    const ids = c.tok.encodeAlloc(c.gpa, "Hello world!😀", .{
                        .add_special_tokens = (idx % 2 == 0),
                        .encode_special_tokens = (idx % 2 == 1),
                    }) catch {
                        c.failed.store(true, .release);
                        return;
                    };
                    defer c.gpa.free(ids);

                    var ds = c.tok.newDecodeStream(true) catch {
                        c.failed.store(true, .release);
                        return;
                    };
                    defer ds.deinit();

                    var buf: std.ArrayList(u8) = .empty;
                    defer buf.deinit(c.gpa);
                    for (ids) |tid| {
                        const piece = ds.step(tid) catch {
                            c.failed.store(true, .release);
                            return;
                        };
                        if (piece) |p| buf.appendSlice(c.gpa, p) catch {
                            c.failed.store(true, .release);
                            return;
                        };
                    }
                    if (!std.mem.eql(u8, buf.items, "Hello world!😀")) {
                        c.failed.store(true, .release);
                        return;
                    }
                }
            }
        }.f;

        var threads: [4]std.Thread = undefined;
        for (&threads, 0..) |*t, i| {
            t.* = try std.Thread.spawn(.{}, runWorker, .{ &ctx, i });
        }
        for (&threads) |*t| t.join();
        try testing.expect(!ctx.failed.load(.acquire));
    }
}
