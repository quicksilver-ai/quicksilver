// SPDX-License-Identifier: Apache-2.0

//! Runtime loader and single-owner Zig wrapper for `libquicktok` (C-ABI dylib binding
//! pinned HuggingFace `tokenizers` with the `onig` regex backend, stateful `DecodeStream`,
//! D10 single-owner OpenAI chat request normalizer, and D4 allowlisted `minijinja` chat
//! template renderer).
//!
//! Invariants:
//! - Verifies ABI revision, `tokenizers` crate version (`0.22.1`), `minijinja` crate version
//!   (`2.24.0`), and `"onig"` regex backend at load.
//! - Every `encodeAlloc` call requires explicit `EncodeOptions` (`add_special_tokens` and
//!   `encode_special_tokens`) with no silent defaults (D5/D6).
//! - Model files (`tokenizer.json`, `chat_template.jinja`, `tokenizer_config.json`,
//!   `special_tokens_map.json`) are read via `fsopen` (`.typed` dir anchor + `.entry`
//!   single-component reads, supporting HF Hub snapshot blob symlinks while bounding size).

const std = @import("std");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

pub const ABI_REV: u32 = 3;
pub const PINNED_TOKENIZERS_CRATE: []const u8 = "0.22.1";
pub const PINNED_MINIJINJA_CRATE: []const u8 = "2.24.0";
pub const PINNED_REGEX_BACKEND: []const u8 = "onig";
pub const MAX_TOKENIZER_JSON_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_CONFIG_JSON_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_TEMPLATE_BYTES: usize = 1 * 1024 * 1024;

const SPECIAL_TOKEN_KEYS = [_][]const u8{
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
    "additional_special_tokens",
};

pub const Status = enum(u32) {
    ok = 0,
    invalid_arg = 1,
    invalid_utf8 = 2,
    load_failed = 3,
    encode_failed = 4,
    decode_failed = 5,
    not_found = 6,
    panic = 7,
    template_not_allowlisted = 8,
    template_unsupported = 9,
    template_error = 10,
    unsupported_feature = 11,
    unsupported_content_part = 12,
    _,
};

pub const Info = extern struct {
    struct_size: u32 = @sizeOf(Info),
    abi_version: u32 = 0,
    tokenizers_version: ?[*:0]const u8 = null,
    regex_backend: ?[*:0]const u8 = null,
    minijinja_version: ?[*:0]const u8 = null,
};

pub const RawTokenizer = opaque {};
pub const RawDecodeStream = opaque {};
pub const RawTemplate = opaque {};

pub const VTable = struct {
    abi_version: *const fn () callconv(.c) u32,
    info: *const fn (*Info) callconv(.c) Status,
    last_error: *const fn (?[*]u8, usize) callconv(.c) usize,

    tok_open_json: *const fn (?[*]const u8, usize, *?*RawTokenizer) callconv(.c) Status,
    tok_free: *const fn (?*RawTokenizer) callconv(.c) void,
    tok_vocab_size: *const fn (*const RawTokenizer, bool) callconv(.c) u32,
    tok_encode: *const fn (
        *const RawTokenizer,
        ?[*]const u8,
        usize,
        bool,
        bool,
        *?[*]u32,
        *usize,
    ) callconv(.c) Status,
    u32_free: *const fn (?[*]u32, usize) callconv(.c) void,
    bytes_free: *const fn (?[*]u8, usize) callconv(.c) void,
    tok_decode: *const fn (
        *const RawTokenizer,
        ?[*]const u32,
        usize,
        bool,
        *?[*]u8,
        *usize,
    ) callconv(.c) Status,
    tok_id_to_token: *const fn (
        *const RawTokenizer,
        u32,
        *?[*]u8,
        *usize,
    ) callconv(.c) Status,

    decode_stream_new: *const fn (*const RawTokenizer, bool, *?*RawDecodeStream) callconv(.c) Status,
    decode_stream_step: *const fn (
        *RawDecodeStream,
        u32,
        *?[*]const u8,
        *usize,
    ) callconv(.c) Status,
    decode_stream_free: *const fn (?*RawDecodeStream) callconv(.c) void,

    normalize_chat_request: *const fn (?[*]const u8, usize, *?[*]u8, *usize) callconv(.c) Status,
    tpl_allowlist_count: *const fn () callconv(.c) usize,
    tpl_allowlist_sha256: *const fn (usize, ?[*]u8) callconv(.c) Status,
    tpl_is_allowlisted: *const fn (?[*]const u8, usize, ?[*]u8) callconv(.c) bool,
    tpl_open: *const fn (?[*]const u8, usize, ?[*]const u8, usize, *?*RawTemplate) callconv(.c) Status,
    tpl_render: *const fn (
        *const RawTemplate,
        ?[*]const u8,
        usize,
        i64,
        bool,
        *?[*]u8,
        *usize,
    ) callconv(.c) Status,
    tpl_free: *const fn (?*RawTemplate) callconv(.c) void,
};

pub const OpenError = error{
    LibraryLoadFailed,
    MissingSymbol,
    AbiVersionMismatch,
    VersionMismatch,
    UnsupportedRegexBackend,
    DylibPanic,
    InvalidInfo,
};

pub const Error = error{
    InvalidArg,
    InvalidUtf8,
    LoadFailed,
    EncodeFailed,
    DecodeFailed,
    DylibPanic,
    TemplateNotAllowlisted,
    TemplateUnsupported,
    TemplateError,
    UnsupportedFeature,
    UnsupportedContentPart,
    UnexpectedStatus,
};

pub const TemplateLoadError = Error || Allocator.Error || error{
    TemplateNotFound,
    InvalidTokenizerConfig,
};

pub const AllowlistError = Error || Allocator.Error || error{
    EmptyAllowlist,
    InvalidAllowlistSha,
    DuplicateAllowlistSha,
};

pub fn isHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        const ok = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f');
        if (!ok) return false;
    }
    return true;
}

/// Explicit encoding flags (D5/D6): no defaults so every endpoint states its policy.
pub const EncodeOptions = struct {
    /// Whether to run the tokenizer's post-processor (e.g. BOS/EOS insertion).
    add_special_tokens: bool,
    /// When `false`, special tokens present in input text match as special IDs (e.g. chat prompts).
    /// When `true`, special-token text is encoded as ordinary text (e.g. raw `/v1/completions`).
    encode_special_tokens: bool,
};

fn mapStatus(status: Status) Error!void {
    return switch (status) {
        .ok => {},
        .invalid_arg => error.InvalidArg,
        .invalid_utf8 => error.InvalidUtf8,
        .load_failed => error.LoadFailed,
        .encode_failed => error.EncodeFailed,
        .decode_failed => error.DecodeFailed,
        .panic => error.DylibPanic,
        .template_not_allowlisted => error.TemplateNotAllowlisted,
        .template_unsupported => error.TemplateUnsupported,
        .template_error => error.TemplateError,
        .unsupported_feature => error.UnsupportedFeature,
        .unsupported_content_part => error.UnsupportedContentPart,
        else => error.UnexpectedStatus,
    };
}

pub const Library = struct {
    dynlib: ?std.DynLib = null,
    vt: VTable,
    tokenizers_version: []const u8,
    minijinja_version: []const u8,
    regex_backend: []const u8,

    /// Dynamically open `libquicktok` from `path`, resolve all ABI symbols, and verify
    /// ABI revision, pinned `tokenizers`/`minijinja` versions, and `"onig"` regex backend.
    pub fn open(path: []const u8) OpenError!Library {
        var dl = std.DynLib.open(path) catch return error.LibraryLoadFailed;
        errdefer dl.close();

        const vt: VTable = .{
            .abi_version = dl.lookup(*const fn () callconv(.c) u32, "qt_abi_version") orelse return error.MissingSymbol,
            .info = dl.lookup(*const fn (*Info) callconv(.c) Status, "qt_info") orelse return error.MissingSymbol,
            .last_error = dl.lookup(*const fn (?[*]u8, usize) callconv(.c) usize, "qt_last_error") orelse return error.MissingSymbol,
            .tok_open_json = dl.lookup(*const fn (?[*]const u8, usize, *?*RawTokenizer) callconv(.c) Status, "qt_tok_open_json") orelse return error.MissingSymbol,
            .tok_free = dl.lookup(*const fn (?*RawTokenizer) callconv(.c) void, "qt_tok_free") orelse return error.MissingSymbol,
            .tok_vocab_size = dl.lookup(*const fn (*const RawTokenizer, bool) callconv(.c) u32, "qt_tok_vocab_size") orelse return error.MissingSymbol,
            .tok_encode = dl.lookup(*const fn (*const RawTokenizer, ?[*]const u8, usize, bool, bool, *?[*]u32, *usize) callconv(.c) Status, "qt_tok_encode") orelse return error.MissingSymbol,
            .u32_free = dl.lookup(*const fn (?[*]u32, usize) callconv(.c) void, "qt_u32_free") orelse return error.MissingSymbol,
            .bytes_free = dl.lookup(*const fn (?[*]u8, usize) callconv(.c) void, "qt_bytes_free") orelse return error.MissingSymbol,
            .tok_decode = dl.lookup(*const fn (*const RawTokenizer, ?[*]const u32, usize, bool, *?[*]u8, *usize) callconv(.c) Status, "qt_tok_decode") orelse return error.MissingSymbol,
            .tok_id_to_token = dl.lookup(*const fn (*const RawTokenizer, u32, *?[*]u8, *usize) callconv(.c) Status, "qt_tok_id_to_token") orelse return error.MissingSymbol,
            .decode_stream_new = dl.lookup(*const fn (*const RawTokenizer, bool, *?*RawDecodeStream) callconv(.c) Status, "qt_decode_stream_new") orelse return error.MissingSymbol,
            .decode_stream_step = dl.lookup(*const fn (*RawDecodeStream, u32, *?[*]const u8, *usize) callconv(.c) Status, "qt_decode_stream_step") orelse return error.MissingSymbol,
            .decode_stream_free = dl.lookup(*const fn (?*RawDecodeStream) callconv(.c) void, "qt_decode_stream_free") orelse return error.MissingSymbol,
            .normalize_chat_request = dl.lookup(*const fn (?[*]const u8, usize, *?[*]u8, *usize) callconv(.c) Status, "qt_normalize_chat_request") orelse return error.MissingSymbol,
            .tpl_allowlist_count = dl.lookup(*const fn () callconv(.c) usize, "qt_tpl_allowlist_count") orelse return error.MissingSymbol,
            .tpl_allowlist_sha256 = dl.lookup(*const fn (usize, ?[*]u8) callconv(.c) Status, "qt_tpl_allowlist_sha256") orelse return error.MissingSymbol,
            .tpl_is_allowlisted = dl.lookup(*const fn (?[*]const u8, usize, ?[*]u8) callconv(.c) bool, "qt_tpl_is_allowlisted") orelse return error.MissingSymbol,
            .tpl_open = dl.lookup(*const fn (?[*]const u8, usize, ?[*]const u8, usize, *?*RawTemplate) callconv(.c) Status, "qt_tpl_open") orelse return error.MissingSymbol,
            .tpl_render = dl.lookup(*const fn (*const RawTemplate, ?[*]const u8, usize, i64, bool, *?[*]u8, *usize) callconv(.c) Status, "qt_tpl_render") orelse return error.MissingSymbol,
            .tpl_free = dl.lookup(*const fn (?*RawTemplate) callconv(.c) void, "qt_tpl_free") orelse return error.MissingSymbol,
        };

        var lib = try openFromVTable(vt);
        lib.dynlib = dl;
        return lib;
    }

    /// Verify a resolved `VTable` (shared by `open` and unit tests).
    pub fn openFromVTable(vt: VTable) OpenError!Library {
        if (vt.abi_version() != ABI_REV) {
            return error.AbiVersionMismatch;
        }
        var info: Info = .{};
        switch (vt.info(&info)) {
            .ok => {},
            .panic => return error.DylibPanic,
            else => return error.InvalidInfo,
        }
        if (info.abi_version != ABI_REV) {
            return error.AbiVersionMismatch;
        }
        const tv_ptr = info.tokenizers_version orelse return error.InvalidInfo;
        const rb_ptr = info.regex_backend orelse return error.InvalidInfo;
        const mj_ptr = info.minijinja_version orelse return error.InvalidInfo;
        const tv = std.mem.span(tv_ptr);
        const rb = std.mem.span(rb_ptr);
        const mj = std.mem.span(mj_ptr);
        if (!std.mem.eql(u8, tv, PINNED_TOKENIZERS_CRATE)) {
            return error.VersionMismatch;
        }
        if (!std.mem.eql(u8, mj, PINNED_MINIJINJA_CRATE)) {
            return error.VersionMismatch;
        }
        if (!std.mem.eql(u8, rb, PINNED_REGEX_BACKEND)) {
            return error.UnsupportedRegexBackend;
        }
        return .{
            .dynlib = null,
            .vt = vt,
            .tokenizers_version = tv,
            .minijinja_version = mj,
            .regex_backend = rb,
        };
    }

    pub fn close(self: *Library) void {
        if (self.dynlib) |*dl| {
            dl.close();
            self.dynlib = null;
        }
    }

    /// Copy the current thread's last FFI diagnostic string into `allocator`.
    pub fn lastErrorAlloc(self: *const Library, allocator: Allocator) Allocator.Error![]u8 {
        const needed = self.vt.last_error(null, 0);
        if (needed == 0) return allocator.alloc(u8, 0);
        const buf = try allocator.alloc(u8, needed + 1);
        defer allocator.free(buf);
        const actual = self.vt.last_error(buf.ptr, buf.len);
        const n = @min(actual, needed);
        return allocator.dupe(u8, buf[0..n]);
    }

    /// Normalize an OpenAI `/v1/chat/completions` JSON request body into canonical template input JSON (D10).
    pub fn normalizeChatRequestAlloc(
        self: *const Library,
        allocator: Allocator,
        raw_req_json: []const u8,
    ) (Error || Allocator.Error)![]u8 {
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        const ptr: ?[*]const u8 = if (raw_req_json.len > 0) raw_req_json.ptr else null;
        try mapStatus(self.vt.normalize_chat_request(ptr, raw_req_json.len, &raw_ptr, &raw_len));
        defer self.vt.bytes_free(raw_ptr, raw_len);

        if (raw_len == 0) return allocator.alloc(u8, 0);
        const slice = (raw_ptr orelse return error.InvalidArg)[0..raw_len];
        return allocator.dupe(u8, slice);
    }

    /// Return the exact compiled-in chat-template SHA-256 allowlist exported by `libquicktok` (D4).
    /// Fails closed if the allowlist is empty, contains a non-64-lowercase-hex entry, or has duplicates.
    pub fn allowlistShasAlloc(self: *const Library, allocator: Allocator) AllowlistError![][64]u8 {
        const count = self.vt.tpl_allowlist_count();
        if (count == 0) return error.EmptyAllowlist;

        const out = try allocator.alloc([64]u8, count);
        errdefer allocator.free(out);

        for (0..count) |i| {
            try mapStatus(self.vt.tpl_allowlist_sha256(i, &out[i]));
            if (!isHex64(&out[i])) return error.InvalidAllowlistSha;
            for (out[0..i]) |prev| {
                if (std.mem.eql(u8, &prev, &out[i])) return error.DuplicateAllowlistSha;
            }
        }
        return out;
    }

    /// Return true iff `tpl_bytes` has a SHA-256 on the compiled-in allowlist (D4).
    /// When `out_sha256_hex` is non-null, fills it with the 64 lowercase ASCII hex digits.
    pub fn isTemplateAllowlisted(
        self: *const Library,
        tpl_bytes: []const u8,
        out_sha256_hex: ?*[64]u8,
    ) bool {
        const ptr: ?[*]const u8 = if (tpl_bytes.len > 0) tpl_bytes.ptr else null;
        const hex_ptr: ?[*]u8 = if (out_sha256_hex) |h| h else null;
        return self.vt.tpl_is_allowlisted(ptr, tpl_bytes.len, hex_ptr);
    }
};

pub const Tokenizer = struct {
    lib: *const Library,
    handle: *RawTokenizer,

    pub fn openJsonBytes(lib: *const Library, json_bytes: []const u8) Error!Tokenizer {
        var raw: ?*RawTokenizer = null;
        const ptr: ?[*]const u8 = if (json_bytes.len > 0) json_bytes.ptr else null;
        try mapStatus(lib.vt.tok_open_json(ptr, json_bytes.len, &raw));
        return .{
            .lib = lib,
            .handle = raw orelse return error.LoadFailed,
        };
    }

    /// Open `<model_dir>/tokenizer.json` via `fsopen` (`.typed` dir anchor + `.entry` read,
    /// supporting HF Hub snapshot blob symlinks while enforcing `MAX_TOKENIZER_JSON_BYTES`).
    pub fn openModelDir(allocator: Allocator, lib: *const Library, model_dir: []const u8) !Tokenizer {
        var dir = try fsopen.openDir(allocator, fsopen.CWD, model_dir, .{
            .source = .typed,
            .max_bytes = 0,
        });
        defer dir.close();

        const raw = try fsopen.readAlloc(allocator, dir.fd, "tokenizer.json", .{
            .source = .entry,
            .max_bytes = MAX_TOKENIZER_JSON_BYTES,
        });
        defer allocator.free(raw);

        return openJsonBytes(lib, raw);
    }

    pub fn deinit(self: *Tokenizer) void {
        self.lib.vt.tok_free(self.handle);
        self.* = undefined;
    }

    pub fn vocabSize(self: *const Tokenizer, with_added_tokens: bool) u32 {
        return self.lib.vt.tok_vocab_size(self.handle, with_added_tokens);
    }

    pub fn encodeAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        text: []const u8,
        opts: EncodeOptions,
    ) (Error || Allocator.Error)![]u32 {
        var raw_ptr: ?[*]u32 = null;
        var raw_len: usize = 0;
        const text_ptr: ?[*]const u8 = if (text.len > 0) text.ptr else null;
        try mapStatus(self.lib.vt.tok_encode(
            self.handle,
            text_ptr,
            text.len,
            opts.add_special_tokens,
            opts.encode_special_tokens,
            &raw_ptr,
            &raw_len,
        ));
        defer self.lib.vt.u32_free(raw_ptr, raw_len);

        if (raw_len == 0) return allocator.alloc(u32, 0);
        const slice = (raw_ptr orelse return error.EncodeFailed)[0..raw_len];
        return allocator.dupe(u32, slice);
    }

    pub fn decodeAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        ids: []const u32,
        skip_special_tokens: bool,
    ) (Error || Allocator.Error)![]u8 {
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        const ids_ptr: ?[*]const u32 = if (ids.len > 0) ids.ptr else null;
        try mapStatus(self.lib.vt.tok_decode(
            self.handle,
            ids_ptr,
            ids.len,
            skip_special_tokens,
            &raw_ptr,
            &raw_len,
        ));
        defer self.lib.vt.bytes_free(raw_ptr, raw_len);

        if (raw_len == 0) return allocator.alloc(u8, 0);
        const slice = (raw_ptr orelse return error.DecodeFailed)[0..raw_len];
        return allocator.dupe(u8, slice);
    }

    pub fn idToTokenAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        id: u32,
    ) (Error || Allocator.Error)!?[]u8 {
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        const status = self.lib.vt.tok_id_to_token(self.handle, id, &raw_ptr, &raw_len);
        if (status == .not_found) return null;
        try mapStatus(status);
        defer self.lib.vt.bytes_free(raw_ptr, raw_len);

        if (raw_len == 0) return try allocator.alloc(u8, 0);
        const slice = (raw_ptr orelse return error.DecodeFailed)[0..raw_len];
        return try allocator.dupe(u8, slice);
    }

    pub fn newDecodeStream(self: *const Tokenizer, skip_special_tokens: bool) Error!DecodeStream {
        var raw: ?*RawDecodeStream = null;
        try mapStatus(self.lib.vt.decode_stream_new(self.handle, skip_special_tokens, &raw));
        return .{
            .lib = self.lib,
            .handle = raw orelse return error.DecodeFailed,
        };
    }
};

pub const DecodeStream = struct {
    lib: *const Library,
    handle: *RawDecodeStream,

    /// Step the stateful decoder by one token ID.
    /// Returns `null` while buffering (e.g. incomplete multi-byte UTF-8 / ByteFallback or skipped special token),
    /// or a borrowed UTF-8 slice valid until the next `step()` or `deinit()` call.
    pub fn step(self: *DecodeStream, id: u32) Error!?[]const u8 {
        var ptr: ?[*]const u8 = null;
        var len: usize = 0;
        try mapStatus(self.lib.vt.decode_stream_step(
            self.handle,
            id,
            &ptr,
            &len,
        ));
        if (len == 0) return null;
        return (ptr orelse return error.DecodeFailed)[0..len];
    }

    pub fn deinit(self: *DecodeStream) void {
        self.lib.vt.decode_stream_free(self.handle);
        self.* = undefined;
    }
};

fn readOptionalEntry(
    allocator: Allocator,
    dir_fd: std.posix.fd_t,
    name: []const u8,
    max_bytes: usize,
) !?[]u8 {
    return fsopen.readAlloc(allocator, dir_fd, name, .{
        .source = .entry,
        .max_bytes = max_bytes,
    }) catch |err| switch (err) {
        error.NotFound => null,
        else => return err,
    };
}

fn openOptionalSubdir(
    allocator: Allocator,
    dir_fd: std.posix.fd_t,
    name: []const u8,
) !?fsopen.Dir {
    return fsopen.openDir(allocator, dir_fd, name, .{
        .source = .entry,
        .max_bytes = 0,
    }) catch |err| switch (err) {
        error.NotFound, error.NotDir => null,
        else => return err,
    };
}

fn isSafeVariantName(name: []const u8) bool {
    if (name.len == 0 or std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    for (name) |c| {
        if (c == '/' or c == '\\' or c == 0) return false;
    }
    return true;
}

fn isNonEmptySpecialToken(val: std.json.Value) bool {
    return switch (val) {
        .string => |s| s.len > 0,
        .object => |obj| blk: {
            const content = obj.get("content") orelse break :blk false;
            break :blk content == .string and content.string.len > 0;
        },
        .array => |arr| arr.items.len > 0,
        else => false,
    };
}

fn copySpecialTokensFromObject(
    allocator: Allocator,
    dst: *std.json.ObjectMap,
    src: std.json.ObjectMap,
) Allocator.Error!void {
    for (SPECIAL_TOKEN_KEYS) |key| {
        if (src.get(key)) |val| {
            if (isNonEmptySpecialToken(val)) {
                try dst.put(allocator, key, val);
            }
        }
    }
}

fn extractTemplateFromConfig(
    cfg_obj: std.json.ObjectMap,
    variant_name: ?[]const u8,
) error{ TemplateNotFound, InvalidTokenizerConfig }![]const u8 {
    const field = cfg_obj.get("chat_template") orelse return error.TemplateNotFound;
    const is_default = variant_name == null or std.mem.eql(u8, variant_name.?, "default");
    return switch (field) {
        .null => error.TemplateNotFound,
        .string => |s| if (is_default) s else error.TemplateNotFound,
        .array => |arr| {
            const want = variant_name orelse "default";
            for (arr.items) |item| {
                if (item != .object) return error.InvalidTokenizerConfig;
                const name_val = item.object.get("name") orelse continue;
                const tpl_val = item.object.get("template") orelse continue;
                if (name_val == .string and tpl_val == .string and std.mem.eql(u8, name_val.string, want)) {
                    return tpl_val.string;
                }
            }
            return error.TemplateNotFound;
        },
        else => error.InvalidTokenizerConfig,
    };
}

pub const Template = struct {
    lib: *const Library,
    handle: *RawTemplate,

    /// Compile an allowlisted Jinja2 chat template with optional special-token JSON globals (D4).
    /// Fails closed with `error.TemplateNotAllowlisted` for unlisted templates and
    /// `error.TemplateUnsupported` for templates using `{% generation %}`.
    pub fn open(
        lib: *const Library,
        template_bytes: []const u8,
        special_tokens_json: ?[]const u8,
    ) Error!Template {
        var raw: ?*RawTemplate = null;
        const tpl_ptr: ?[*]const u8 = if (template_bytes.len > 0) template_bytes.ptr else null;
        const sp_slice = special_tokens_json orelse "";
        const sp_ptr: ?[*]const u8 = if (sp_slice.len > 0) sp_slice.ptr else null;
        try mapStatus(lib.vt.tpl_open(tpl_ptr, template_bytes.len, sp_ptr, sp_slice.len, &raw));
        return .{
            .lib = lib,
            .handle = raw orelse return error.LoadFailed,
        };
    }

    /// Open a caller-supplied template file (e.g. `--chat-template <path>`) via `fsopen`
    /// and enforce the D4 SHA-256 allowlist.
    pub fn openFile(
        allocator: Allocator,
        lib: *const Library,
        template_path: []const u8,
        special_tokens_json: ?[]const u8,
    ) !Template {
        const raw = try fsopen.readAlloc(allocator, fsopen.CWD, template_path, .{
            .source = .typed,
            .max_bytes = MAX_TEMPLATE_BYTES,
        });
        defer allocator.free(raw);
        return open(lib, raw, special_tokens_json);
    }

    /// Open a caller-supplied template file (`--chat-template <path>`) with special-token
    /// globals loaded from `<model_dir>` (`special_tokens_map.json` overlaid by
    /// `tokenizer_config.json`), enforcing the D4 SHA-256 allowlist.
    pub fn openFileForModelDir(
        allocator: Allocator,
        lib: *const Library,
        template_path: []const u8,
        model_dir: []const u8,
    ) !Template {
        var dir = try fsopen.openDir(allocator, fsopen.CWD, model_dir, .{
            .source = .typed,
            .max_bytes = 0,
        });
        defer dir.close();

        const cfg_bytes = try readOptionalEntry(allocator, dir.fd, "tokenizer_config.json", MAX_CONFIG_JSON_BYTES);
        defer if (cfg_bytes) |b| allocator.free(b);

        const sp_bytes = try readOptionalEntry(allocator, dir.fd, "special_tokens_map.json", MAX_CONFIG_JSON_BYTES);
        defer if (sp_bytes) |b| allocator.free(b);

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        var specials: std.json.ObjectMap = .empty;
        if (sp_bytes) |raw| {
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{}) catch
                return error.InvalidTokenizerConfig;
            if (parsed != .object) return error.InvalidTokenizerConfig;
            try copySpecialTokensFromObject(aa, &specials, parsed.object);
        }
        if (cfg_bytes) |raw| {
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{}) catch
                return error.InvalidTokenizerConfig;
            if (parsed != .object) return error.InvalidTokenizerConfig;
            try copySpecialTokensFromObject(aa, &specials, parsed.object);
        }

        const sp_json: ?[]u8 = if (specials.count() > 0)
            try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = specials }, .{})
        else
            null;
        defer if (sp_json) |j| allocator.free(j);

        const tpl_bytes = try fsopen.readAlloc(allocator, fsopen.CWD, template_path, .{
            .source = .typed,
            .max_bytes = MAX_TEMPLATE_BYTES,
        });
        defer allocator.free(tpl_bytes);

        return open(lib, tpl_bytes, sp_json);
    }

    /// Discover and open a model directory's chat template via `fsopen` (`.typed` dir anchor
    /// + `.entry` single-component reads).
    /// - When `variant_name` is `null` or `"default"`, checks `chat_template.jinja` first,
    ///   then `tokenizer_config.json` (`chat_template` string or `"default"` list entry).
    /// - When a non-default `variant_name` is requested, checks `additional_chat_templates/<name>.jinja`
    ///   first, then `tokenizer_config.json`'s `chat_template` variant list, failing closed with
    ///   `error.TemplateNotFound` rather than silently falling back to `chat_template.jinja`.
    /// - Populates special-token globals from `special_tokens_map.json` overlaid by
    ///   `tokenizer_config.json` (modern `transformers` 4.x precedence), omitting null/empty entries.
    pub fn openModelDir(
        allocator: Allocator,
        lib: *const Library,
        model_dir: []const u8,
        variant_name: ?[]const u8,
    ) !Template {
        const is_default = variant_name == null or std.mem.eql(u8, variant_name.?, "default");
        if (variant_name) |v| {
            if (!isSafeVariantName(v)) return error.InvalidArg;
        }

        var dir = try fsopen.openDir(allocator, fsopen.CWD, model_dir, .{
            .source = .typed,
            .max_bytes = 0,
        });
        defer dir.close();

        var file_tpl: ?[]u8 = null;
        defer if (file_tpl) |b| allocator.free(b);

        if (is_default) {
            file_tpl = try readOptionalEntry(allocator, dir.fd, "chat_template.jinja", MAX_TEMPLATE_BYTES);
        } else if (variant_name) |v| {
            if (try openOptionalSubdir(allocator, dir.fd, "additional_chat_templates")) |sub_const| {
                var sub = sub_const;
                defer sub.close();
                const fname = try std.fmt.allocPrint(allocator, "{s}.jinja", .{v});
                defer allocator.free(fname);
                file_tpl = try readOptionalEntry(allocator, sub.fd, fname, MAX_TEMPLATE_BYTES);
            }
        }

        const cfg_bytes = try readOptionalEntry(allocator, dir.fd, "tokenizer_config.json", MAX_CONFIG_JSON_BYTES);
        defer if (cfg_bytes) |b| allocator.free(b);

        const sp_bytes = try readOptionalEntry(allocator, dir.fd, "special_tokens_map.json", MAX_CONFIG_JSON_BYTES);
        defer if (sp_bytes) |b| allocator.free(b);

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        var specials: std.json.ObjectMap = .empty;

        if (sp_bytes) |raw| {
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{}) catch
                return error.InvalidTokenizerConfig;
            if (parsed != .object) return error.InvalidTokenizerConfig;
            try copySpecialTokensFromObject(aa, &specials, parsed.object);
        }

        var cfg_obj: ?std.json.ObjectMap = null;
        if (cfg_bytes) |raw| {
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{}) catch
                return error.InvalidTokenizerConfig;
            if (parsed != .object) return error.InvalidTokenizerConfig;
            try copySpecialTokensFromObject(aa, &specials, parsed.object);
            cfg_obj = parsed.object;
        }

        const tpl_bytes: []const u8 = if (file_tpl) |ft|
            ft
        else if (cfg_obj) |obj|
            try extractTemplateFromConfig(obj, variant_name)
        else
            return error.TemplateNotFound;

        const sp_json: ?[]u8 = if (specials.count() > 0)
            try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = specials }, .{})
        else
            null;
        defer if (sp_json) |j| allocator.free(j);

        return open(lib, tpl_bytes, sp_json);
    }

    /// Render a normalized chat request JSON payload (`Library.normalizeChatRequestAlloc` output).
    /// Pass `now_unix_secs` for deterministic `strftime_now` rendering or `null` for live UTC.
    pub fn renderAlloc(
        self: *const Template,
        allocator: Allocator,
        normalized_req_json: []const u8,
        now_unix_secs: ?i64,
    ) (Error || Allocator.Error)![]u8 {
        var raw_ptr: ?[*]u8 = null;
        var raw_len: usize = 0;
        const req_ptr: ?[*]const u8 = if (normalized_req_json.len > 0) normalized_req_json.ptr else null;
        try mapStatus(self.lib.vt.tpl_render(
            self.handle,
            req_ptr,
            normalized_req_json.len,
            now_unix_secs orelse 0,
            now_unix_secs != null,
            &raw_ptr,
            &raw_len,
        ));
        defer self.lib.vt.bytes_free(raw_ptr, raw_len);

        if (raw_len == 0) return allocator.alloc(u8, 0);
        const slice = (raw_ptr orelse return error.TemplateError)[0..raw_len];
        return allocator.dupe(u8, slice);
    }

    pub fn deinit(self: *Template) void {
        self.lib.vt.tpl_free(self.handle);
        self.* = undefined;
    }
};
