// SPDX-License-Identifier: Apache-2.0

//! Headless CPU unit tests for `packages/quicktok` (no external dylib required).
//! Real `libquicktok` FFI tests live in `dylib_tests.zig` under `quicktok-dylib-test`.

const std = @import("std");
const qt = @import("quicktok");


const FakeConfig = struct {
    abi_fn_ver: u32 = qt.ABI_REV,
    info_abi_ver: u32 = qt.ABI_REV,
    info_status: qt.Status = .ok,
    tok_ver: ?[*:0]const u8 = "0.22.1",
    mj_ver: ?[*:0]const u8 = "2.24.0",
    regex_backend: ?[*:0]const u8 = "onig",
    open_status: qt.Status = .ok,
    encode_status: qt.Status = .ok,
    normalize_status: qt.Status = .ok,
    allowlist_shas: []const [64]u8 = &.{},
    allowlist_sha_status: qt.Status = .ok,
    tpl_open_status: qt.Status = .ok,
    tpl_render_status: qt.Status = .ok,
    last_err: []const u8 = "",
};

var g_fake_cfg: FakeConfig = .{};
var g_fake_tok_sentinel: u8 = 0;
var g_fake_tpl_sentinel: u8 = 0;

fn fakeAbiVersion() callconv(.c) u32 {
    return g_fake_cfg.abi_fn_ver;
}

fn fakeInfo(out: *qt.Info) callconv(.c) qt.Status {
    out.abi_version = g_fake_cfg.info_abi_ver;
    out.tokenizers_version = g_fake_cfg.tok_ver;
    out.regex_backend = g_fake_cfg.regex_backend;
    out.minijinja_version = g_fake_cfg.mj_ver;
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

fn fakeOpenJson(ptr: ?[*]const u8, len: usize, out_handle: *?*qt.RawTokenizer) callconv(.c) qt.Status {
    if (ptr == null or len == 0) {
        g_fake_cfg.last_err = "empty json";
        out_handle.* = null;
        return .invalid_arg;
    }
    if (g_fake_cfg.open_status != .ok) {
        out_handle.* = null;
        return g_fake_cfg.open_status;
    }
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

fn fakeNormalize(
    _: ?[*]const u8,
    _: usize,
    out_bytes: *?[*]u8,
    out_len: *usize,
) callconv(.c) qt.Status {
    out_bytes.* = null;
    out_len.* = 0;
    return g_fake_cfg.normalize_status;
}

fn fakeTplAllowlistCount() callconv(.c) usize {
    return g_fake_cfg.allowlist_shas.len;
}

fn fakeTplAllowlistSha256(index: usize, out_hex: ?[*]u8) callconv(.c) qt.Status {
    if (g_fake_cfg.allowlist_sha_status != .ok) return g_fake_cfg.allowlist_sha_status;
    const dst = out_hex orelse return .invalid_arg;
    if (index >= g_fake_cfg.allowlist_shas.len) return .not_found;
    @memcpy(dst[0..64], &g_fake_cfg.allowlist_shas[index]);
    return .ok;
}

fn fakeTplIsAllowlisted(_: ?[*]const u8, _: usize, out_hex: ?[*]u8) callconv(.c) bool {
    if (out_hex) |p| {
        @memset(p[0..64], '0');
    }
    return false;
}

fn fakeTplOpen(
    _: ?[*]const u8,
    _: usize,
    _: ?[*]const u8,
    _: usize,
    out_handle: *?*qt.RawTemplate,
) callconv(.c) qt.Status {
    if (g_fake_cfg.tpl_open_status != .ok) {
        out_handle.* = null;
        return g_fake_cfg.tpl_open_status;
    }
    out_handle.* = @ptrCast(&g_fake_tpl_sentinel);
    return .ok;
}

fn fakeTplRender(
    _: *const qt.RawTemplate,
    _: ?[*]const u8,
    _: usize,
    _: i64,
    _: bool,
    out_bytes: *?[*]u8,
    out_len: *usize,
) callconv(.c) qt.Status {
    out_bytes.* = null;
    out_len.* = 0;
    return g_fake_cfg.tpl_render_status;
}

fn fakeTplFree(_: ?*qt.RawTemplate) callconv(.c) void {}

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
    .normalize_chat_request = fakeNormalize,
    .tpl_allowlist_count = fakeTplAllowlistCount,
    .tpl_allowlist_sha256 = fakeTplAllowlistSha256,
    .tpl_is_allowlisted = fakeTplIsAllowlisted,
    .tpl_open = fakeTplOpen,
    .tpl_render = fakeTplRender,
    .tpl_free = fakeTplFree,
};

test "quicktok: Library.openFromVTable enforces ABI v3, pinned tokenizers & minijinja versions, onig backend, allowlist reader, and status mapping" {
    const gpa = std.testing.allocator;

    // 1. Valid vtable succeeds.
    g_fake_cfg = .{};
    var lib = try qt.Library.openFromVTable(fake_vtable);
    defer lib.close();
    try std.testing.expectEqualStrings(qt.PINNED_TOKENIZERS_CRATE, lib.tokenizers_version);
    try std.testing.expectEqualStrings(qt.PINNED_MINIJINJA_CRATE, lib.minijinja_version);
    try std.testing.expectEqualStrings(qt.PINNED_REGEX_BACKEND, lib.regex_backend);

    // 2. ABI version mismatch (function & struct).
    g_fake_cfg = .{ .abi_fn_ver = 99 };
    try std.testing.expectError(error.AbiVersionMismatch, qt.Library.openFromVTable(fake_vtable));
    g_fake_cfg = .{ .info_abi_ver = 1 };
    try std.testing.expectError(error.AbiVersionMismatch, qt.Library.openFromVTable(fake_vtable));

    // 3. Crate version mismatches refused (both tokenizers and minijinja).
    g_fake_cfg = .{ .tok_ver = "0.21.0" };
    try std.testing.expectError(error.VersionMismatch, qt.Library.openFromVTable(fake_vtable));
    g_fake_cfg = .{ .mj_ver = "2.23.0" };
    try std.testing.expectError(error.VersionMismatch, qt.Library.openFromVTable(fake_vtable));
    g_fake_cfg = .{ .mj_ver = null };
    try std.testing.expectError(error.InvalidInfo, qt.Library.openFromVTable(fake_vtable));

    // 4. Non-onig regex backend (`fancy-regex`) refused.
    g_fake_cfg = .{ .regex_backend = "fancy-regex" };
    try std.testing.expectError(error.UnsupportedRegexBackend, qt.Library.openFromVTable(fake_vtable));

    // 5. Panic status during qt_info refused.
    g_fake_cfg = .{ .info_status = .panic };
    try std.testing.expectError(error.DylibPanic, qt.Library.openFromVTable(fake_vtable));

    // 6. Non-existent dylib fails closed with LibraryLoadFailed.
    try std.testing.expectError(error.LibraryLoadFailed, qt.Library.open("/nonexistent/libquicktok_missing.dylib"));

    // 7. Empty JSON forwards to dylib so last_error is refreshed cleanly.
    g_fake_cfg = .{ .last_err = "stale error" };
    try std.testing.expectError(error.InvalidArg, qt.Tokenizer.openJsonBytes(&lib, ""));
    const empty_diag = try lib.lastErrorAlloc(gpa);
    defer gpa.free(empty_diag);
    try std.testing.expectEqualStrings("empty json", empty_diag);

    // 8. Tokenizer status mapping + lastErrorAlloc through valid fake vtable.
    g_fake_cfg = .{ .encode_status = .invalid_utf8, .last_err = "invalid utf8 test" };
    var tok = try qt.Tokenizer.openJsonBytes(&lib, "{}");
    defer tok.deinit();
    try std.testing.expectEqual(@as(u32, 42), tok.vocabSize(true));
    try std.testing.expectError(error.InvalidUtf8, tok.encodeAlloc(gpa, "x", .{
        .add_special_tokens = false,
        .encode_special_tokens = false,
    }));
    const diag = try lib.lastErrorAlloc(gpa);
    defer gpa.free(diag);
    try std.testing.expectEqualStrings("invalid utf8 test", diag);

    g_fake_cfg.encode_status = .panic;
    try std.testing.expectError(error.DylibPanic, tok.encodeAlloc(gpa, "x", .{
        .add_special_tokens = true,
        .encode_special_tokens = true,
    }));

    try std.testing.expect((try tok.idToTokenAlloc(gpa, 123)) == null);

    // 9. Normalizer & Template status mappings (D4/D10).
    g_fake_cfg = .{ .normalize_status = .unsupported_feature };
    try std.testing.expectError(error.UnsupportedFeature, lib.normalizeChatRequestAlloc(gpa, "{}"));
    g_fake_cfg.normalize_status = .unsupported_content_part;
    try std.testing.expectError(error.UnsupportedContentPart, lib.normalizeChatRequestAlloc(gpa, "{}"));

    var hex: [64]u8 = undefined;
    try std.testing.expect(!lib.isTemplateAllowlisted("hello", &hex));
    try std.testing.expectEqual(@as(u8, '0'), hex[0]);

    g_fake_cfg = .{ .tpl_open_status = .template_not_allowlisted };
    try std.testing.expectError(error.TemplateNotAllowlisted, qt.Template.open(&lib, "x", null));
    g_fake_cfg.tpl_open_status = .template_unsupported;
    try std.testing.expectError(error.TemplateUnsupported, qt.Template.open(&lib, "x", null));

    g_fake_cfg = .{ .tpl_open_status = .ok, .tpl_render_status = .template_error };
    var tpl = try qt.Template.open(&lib, "x", null);
    defer tpl.deinit();
    try std.testing.expectError(error.TemplateError, tpl.renderAlloc(gpa, "{}", null));

    // 10. Compiled allowlist C-ABI reader (`allowlistShasAlloc`) fails closed on empty, invalid hex, duplicates, or error status.
    g_fake_cfg = .{ .allowlist_shas = &.{} };
    try std.testing.expectError(error.EmptyAllowlist, lib.allowlistShasAlloc(gpa));

    const sha_a: [64]u8 = @splat('a');
    const sha_b: [64]u8 = @splat('b');
    const sha_bad: [64]u8 = @splat('Z');

    const valid_list = [_][64]u8{ sha_a, sha_b };
    g_fake_cfg = .{ .allowlist_shas = &valid_list };
    const got_shas = try lib.allowlistShasAlloc(gpa);
    defer gpa.free(got_shas);
    try std.testing.expectEqual(@as(usize, 2), got_shas.len);
    try std.testing.expectEqualStrings(&sha_a, &got_shas[0]);
    try std.testing.expectEqualStrings(&sha_b, &got_shas[1]);

    const bad_list = [_][64]u8{ sha_a, sha_bad };
    g_fake_cfg = .{ .allowlist_shas = &bad_list };
    try std.testing.expectError(error.InvalidAllowlistSha, lib.allowlistShasAlloc(gpa));

    const dup_list = [_][64]u8{ sha_a, sha_a };
    g_fake_cfg = .{ .allowlist_shas = &dup_list };
    try std.testing.expectError(error.DuplicateAllowlistSha, lib.allowlistShasAlloc(gpa));

    g_fake_cfg = .{ .allowlist_shas = &valid_list, .allowlist_sha_status = .load_failed };
    try std.testing.expectError(error.LoadFailed, lib.allowlistShasAlloc(gpa));
}
