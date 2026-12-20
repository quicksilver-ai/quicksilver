// SPDX-License-Identifier: Apache-2.0

//! Runtime loader and single-owner Zig wrapper for `libquicktok` (C-ABI dylib binding
//! pinned HuggingFace `tokenizers` with the `onig` regex backend and stateful `DecodeStream`).
//!
//! Invariants:
//! - Verifies ABI version, `tokenizers` crate version (`0.22.1`), and `"onig"` regex backend at load.
//! - Every `encodeAlloc` call requires explicit `EncodeOptions` (`add_special_tokens` and
//!   `encode_special_tokens`) with no silent defaults (D5/D6).
//! - Model files (`tokenizer.json`) are read via `fsopen` (`.typed` dir anchor + `.entry`
//!   single-component read, supporting HF Hub snapshot blob symlinks while bounding size).

const std = @import("std");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

pub const ABI_REV: u32 = 1;
pub const PINNED_TOKENIZERS_CRATE: []const u8 = "0.22.1";
pub const PINNED_REGEX_BACKEND: []const u8 = "onig";
pub const MAX_TOKENIZER_JSON_BYTES: usize = 64 * 1024 * 1024;

pub const Status = enum(u32) {
    ok = 0,
    invalid_arg = 1,
    invalid_utf8 = 2,
    load_failed = 3,
    encode_failed = 4,
    decode_failed = 5,
    not_found = 6,
    panic = 7,
    _,
};

pub const Info = extern struct {
    struct_size: u32 = @sizeOf(Info),
    abi_version: u32 = 0,
    tokenizers_version: ?[*:0]const u8 = null,
    regex_backend: ?[*:0]const u8 = null,
};

pub const RawTokenizer = opaque {};
pub const RawDecodeStream = opaque {};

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
    UnexpectedStatus,
};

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
        else => error.UnexpectedStatus,
    };
}

pub const Library = struct {
    dynlib: ?std.DynLib = null,
    vt: VTable,
    tokenizers_version: []const u8,
    regex_backend: []const u8,

    /// Dynamically open `libquicktok` from `path`, resolve all ABI symbols, and verify
    /// ABI version, pinned `tokenizers` version, and `"onig"` regex backend.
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
        const tv = std.mem.span(tv_ptr);
        const rb = std.mem.span(rb_ptr);
        if (!std.mem.eql(u8, tv, PINNED_TOKENIZERS_CRATE)) {
            return error.VersionMismatch;
        }
        if (!std.mem.eql(u8, rb, PINNED_REGEX_BACKEND)) {
            return error.UnsupportedRegexBackend;
        }
        return .{
            .dynlib = null,
            .vt = vt,
            .tokenizers_version = tv,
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
