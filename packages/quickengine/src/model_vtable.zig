// SPDX-License-Identifier: Apache-2.0
//! Pluggable Copy-Out C-ABI Model Backend Vtable (`QsModelVtable`, ABI v3) and `ModelRegistry` (#896).
//!
//! Invariant (#896): the host never follows a pointer stored inside data that a model plugin
//! supplied.
//! - `QsModelVtable` carries inline NUL-terminated `name[64]` and `model_version[32]` arrays
//!   validated via `plugin_boundary.acceptStr`, exact `size` + `version == 3` checked via
//!   `plugin_boundary.acceptStruct`, and every required + non-null optional function pointer
//!   verified via `plugin_boundary.acceptCodeInResolvedImage`.
//! - `QsModelInfo` carries inline fixed arrays (`name`, `version`, `startup`, `eos`) — zero pointers.
//! - `prefill`, `decode_step`, and `verify_step` write `f32` logits directly into host-owned
//!   buffers `(out_logits, out_logits_cap, out_logits_len)` checked with `plugin_boundary.acceptLen`.
//! - `token_bytes`, `chat_template`, and `report_json` copy out into host-owned `(out_buf, cap)`.

const std = @import("std");
const pb = @import("plugin_boundary");
const abi = @import("engine_abi.zig");

pub const model_abi_version: u32 = 3;

pub const MAX_MODEL_NAME_BYTES: usize = 64;
pub const MAX_MODEL_VERSION_BYTES: usize = 32;
pub const MAX_MODEL_STARTUP_BYTES: usize = 256;
pub const MAX_MODEL_EOS: usize = 32;

/// Copy-out metadata populated by `QsModelVtable.open`. Contains ZERO plugin pointers.
pub const QsModelInfo = extern struct {
    size: u32 = @sizeOf(QsModelInfo),
    vocab_size: u32 = 0,
    context_window: u32 = 0,
    max_concurrent: u32 = 1,
    prefill_chunk_size: u32 = 512,
    max_draft_tokens: u32 = 0,
    embedding_dims: u32 = 0,
    eos_len: u32 = 0,
    eos: [MAX_MODEL_EOS]u32 = @splat(0),
    name: [MAX_MODEL_NAME_BYTES]u8 = @splat(0),
    version: [MAX_MODEL_VERSION_BYTES]u8 = @splat(0),
    startup: [MAX_MODEL_STARTUP_BYTES]u8 = @splat(0),
    /// Boolean wire flags (`0` or `1`; `u8` in the C ABI to avoid UB on arbitrary bytes).
    has_prefix_cache: u8 = 0,
    owns_tokenizer: u8 = 0,
    owns_template: u8 = 0,
    supports_prompt_logprobs: u8 = 0,
    _pad: [4]u8 = @splat(0),

    pub fn hasPrefixCache(self: *const QsModelInfo) bool {
        return self.has_prefix_cache != 0;
    }

    pub fn ownsTokenizer(self: *const QsModelInfo) bool {
        return self.owns_tokenizer != 0;
    }

    pub fn ownsTemplate(self: *const QsModelInfo) bool {
        return self.owns_template != 0;
    }

    pub fn supportsPromptLogprobs(self: *const QsModelInfo) bool {
        return self.supports_prompt_logprobs != 0;
    }

    pub fn nameSlice(self: *const QsModelInfo) []const u8 {
        return pb.acceptStr(&self.name) catch "";
    }

    pub fn versionSlice(self: *const QsModelInfo) []const u8 {
        return pb.acceptStr(&self.version) catch "";
    }

    pub fn startupSlice(self: *const QsModelInfo) []const u8 {
        return pb.acceptStr(&self.startup) catch "";
    }

    pub fn eosSlice(self: *const QsModelInfo) []const u32 {
        const n = @min(@as(usize, self.eos_len), MAX_MODEL_EOS);
        return self.eos[0..n];
    }

    pub fn setEos(self: *QsModelInfo, tokens: []const u32) void {
        const n = @min(tokens.len, MAX_MODEL_EOS);
        self.eos = @splat(0);
        if (n > 0) @memcpy(self.eos[0..n], tokens[0..n]);
        self.eos_len = @intCast(n);
    }

    pub fn validate(self: *const QsModelInfo) bool {
        if (self.size != @sizeOf(QsModelInfo)) return false;
        if (self.eos_len > MAX_MODEL_EOS) return false;
        if (self.has_prefix_cache > 1 or self.owns_tokenizer > 1 or self.owns_template > 1 or self.supports_prompt_logprobs > 1) return false;
        _ = pb.acceptStr(&self.name) catch return false;
        _ = pb.acceptStr(&self.version) catch return false;
        _ = pb.acceptStr(&self.startup) catch return false;
        return true;
    }
};

/// Pure copy-out C-ABI model backend vtable (ABI v3) plugged into `quickengine`.
/// Every function slot is nullable so invalid/zeroed C structs are refused safely without UB.
pub const QsModelVtable = extern struct {
    size: u32 = @sizeOf(QsModelVtable),
    version: u32 = model_abi_version,

    name: [MAX_MODEL_NAME_BYTES]u8 = @splat(0),
    model_version: [MAX_MODEL_VERSION_BYTES]u8 = @splat(0),

    // Discovery & lifecycle
    probe: ?*const fn (model_dir: abi.Str, config_json: abi.Str, out: *abi.Verdict) callconv(.c) bool = null,
    load_bytes: ?*const fn (o: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict = null,
    context_for: ?*const fn (o: *const abi.Open, out: *u32) callconv(.c) abi.Verdict = null,
    open: ?*const fn (o: *const abi.Open, out_info: *QsModelInfo, out_verdict: *abi.Verdict) callconv(.c) ?*anyopaque = null,
    close: ?*const fn (model: *anyopaque) callconv(.c) void = null,

    // KV / recurrent slot lifecycle (engine worker thread only)
    alloc_slot: ?*const fn (
        model: *anyopaque,
        req_id: u64,
        prompt: abi.Span(u32),
        cache_hint: *const abi.CacheHint,
        out_slot: *u64,
        out_cached: *u32,
    ) callconv(.c) abi.Verdict = null,
    free_slot: ?*const fn (model: *anyopaque, seq: u64, keep_len: u32, cache_key: u64) callconv(.c) void = null,
    rewind_slot: ?*const fn (model: *anyopaque, seq: u64, new_len: u32) callconv(.c) abi.Verdict = null,

    // Execution (engine worker thread only; writes f32 logits into host-owned buffers)
    prefill: ?*const fn (
        model: *anyopaque,
        seq: u64,
        tokens: abi.Span(u32),
        pos_offset: u32,
        is_last_chunk: bool,
        out_logits: ?[*]f32,
        out_logits_cap: usize,
        out_logits_len: *usize,
    ) callconv(.c) abi.Verdict = null,
    decode_step: ?*const fn (
        model: *anyopaque,
        seqs: abi.Span(u64),
        tokens: abi.Span(u32),
        out_logits: [*]f32,
        out_logits_cap: usize,
        out_logits_len: *usize,
    ) callconv(.c) abi.Verdict = null,

    // Optional speculative drafting & target verification (engine worker thread only)
    draft_step: ?*const fn (
        model: *anyopaque,
        seq: u64,
        last_token: u32,
        max_draft: u32,
        out_draft_tokens: [*]u32,
        out_draft_probs: ?[*]f32,
        out_n_draft: *u32,
    ) callconv(.c) abi.Verdict = null,
    verify_step: ?*const fn (
        model: *anyopaque,
        seq: u64,
        root_token: u32,
        draft_tokens: abi.Span(u32),
        out_logits: [*]f32,
        out_logits_cap: usize,
        out_logits_len: *usize,
    ) callconv(.c) abi.Verdict = null,

    // Host telemetry & pressure trim (engine worker thread only)
    memory_stats: ?*const fn (model: *anyopaque, out: *abi.Memory) callconv(.c) void = null,
    trim: ?*const fn (model: *anyopaque, want_bytes: u64) callconv(.c) u64 = null,

    // Optional copy-out tokenizer / chat template / report hooks (any thread while open)
    tokenize: ?*const fn (model: *anyopaque, text: abi.Str, specials: bool, out: [*]u32, cap: usize) callconv(.c) usize = null,
    token_bytes: ?*const fn (model: *anyopaque, token: u32, out_buf: ?[*]u8, cap: usize) callconv(.c) usize = null,
    chat_template: ?*const fn (model: *anyopaque, out_buf: ?[*]u8, cap: usize) callconv(.c) usize = null,
    report_json: ?*const fn (model: *anyopaque, what: abi.Report, out_buf: ?[*]u8, cap: usize) callconv(.c) usize = null,

    pub const required_slots = [_][]const u8{
        "probe",
        "load_bytes",
        "open",
        "close",
        "alloc_slot",
        "free_slot",
        "rewind_slot",
        "prefill",
        "decode_step",
        "memory_stats",
    };

    pub const optional_slots = [_][]const u8{
        "context_for",
        "draft_step",
        "verify_step",
        "trim",
        "tokenize",
        "token_bytes",
        "chat_template",
        "report_json",
    };

    pub fn encodeName(s: []const u8) [MAX_MODEL_NAME_BYTES]u8 {
        return abi.encodeStrTrunc(MAX_MODEL_NAME_BYTES, s);
    }

    pub fn encodeVersion(s: []const u8) [MAX_MODEL_VERSION_BYTES]u8 {
        return abi.encodeStrTrunc(MAX_MODEL_VERSION_BYTES, s);
    }

    pub fn nameSlice(self: *const QsModelVtable) []const u8 {
        return pb.acceptStr(&self.name) catch "";
    }

    pub fn versionSlice(self: *const QsModelVtable) []const u8 {
        return pb.acceptStr(&self.model_version) catch "";
    }

    /// Fail-closed validation of header, inline NUL-terminated strings, and `acceptCode` on
    /// every required and non-null optional function pointer.
    pub fn validate(self: *const QsModelVtable) bool {
        pb.acceptStruct(QsModelVtable, self.size, self.version, model_abi_version) catch return false;
        const nm = pb.acceptStr(&self.name) catch return false;
        if (nm.len == 0) return false;
        _ = pb.acceptStr(&self.model_version) catch return false;

        const req = [_]?*const anyopaque{
            if (self.probe) |f| @ptrCast(f) else null,
            if (self.load_bytes) |f| @ptrCast(f) else null,
            if (self.open) |f| @ptrCast(f) else null,
            if (self.close) |f| @ptrCast(f) else null,
            if (self.alloc_slot) |f| @ptrCast(f) else null,
            if (self.free_slot) |f| @ptrCast(f) else null,
            if (self.rewind_slot) |f| @ptrCast(f) else null,
            if (self.prefill) |f| @ptrCast(f) else null,
            if (self.decode_step) |f| @ptrCast(f) else null,
            if (self.memory_stats) |f| @ptrCast(f) else null,
        };
        for (req) |slot_opt| {
            const slot = slot_opt orelse return false;
            _ = pb.acceptCodeInResolvedImage(@intFromPtr(slot)) catch return false;
        }
        const opt = [_]?*const anyopaque{
            if (self.draft_step) |f| @ptrCast(f) else null,
            if (self.verify_step) |f| @ptrCast(f) else null,
            if (self.trim) |f| @ptrCast(f) else null,
            if (self.tokenize) |f| @ptrCast(f) else null,
            if (self.token_bytes) |f| @ptrCast(f) else null,
            if (self.chat_template) |f| @ptrCast(f) else null,
            if (self.report_json) |f| @ptrCast(f) else null,
            if (self.context_for) |f| @ptrCast(f) else null,
        };
        for (opt) |slot_opt| {
            if (slot_opt) |slot| {
                _ = pb.acceptCodeInResolvedImage(@intFromPtr(slot)) catch return false;
            }
        }
        return true;
    }
};

comptime {
    if (@sizeOf(usize) == 8) {
        if (@sizeOf(QsModelInfo) != 520) @compileError("QsModelInfo v3 ABI size mismatch");
        if (@offsetOf(QsModelInfo, "size") != 0) @compileError("QsModelInfo.size offset mismatch");
        if (@offsetOf(QsModelInfo, "vocab_size") != 4) @compileError("QsModelInfo.vocab_size offset mismatch");
        if (@offsetOf(QsModelInfo, "context_window") != 8) @compileError("QsModelInfo.context_window offset mismatch");
        if (@offsetOf(QsModelInfo, "max_concurrent") != 12) @compileError("QsModelInfo.max_concurrent offset mismatch");
        if (@offsetOf(QsModelInfo, "prefill_chunk_size") != 16) @compileError("QsModelInfo.prefill_chunk_size offset mismatch");
        if (@offsetOf(QsModelInfo, "max_draft_tokens") != 20) @compileError("QsModelInfo.max_draft_tokens offset mismatch");
        if (@offsetOf(QsModelInfo, "embedding_dims") != 24) @compileError("QsModelInfo.embedding_dims offset mismatch");
        if (@offsetOf(QsModelInfo, "eos_len") != 28) @compileError("QsModelInfo.eos_len offset mismatch");
        if (@offsetOf(QsModelInfo, "eos") != 32) @compileError("QsModelInfo.eos offset mismatch");
        if (@offsetOf(QsModelInfo, "name") != 160) @compileError("QsModelInfo.name offset mismatch");
        if (@offsetOf(QsModelInfo, "version") != 224) @compileError("QsModelInfo.version offset mismatch");
        if (@offsetOf(QsModelInfo, "startup") != 256) @compileError("QsModelInfo.startup offset mismatch");
        if (@offsetOf(QsModelInfo, "has_prefix_cache") != 512) @compileError("QsModelInfo.has_prefix_cache offset mismatch");
        if (@offsetOf(QsModelInfo, "owns_tokenizer") != 513) @compileError("QsModelInfo.owns_tokenizer offset mismatch");
        if (@offsetOf(QsModelInfo, "owns_template") != 514) @compileError("QsModelInfo.owns_template offset mismatch");
        if (@offsetOf(QsModelInfo, "supports_prompt_logprobs") != 515) @compileError("QsModelInfo.supports_prompt_logprobs offset mismatch");

        if (@sizeOf(QsModelVtable) != 248) @compileError("QsModelVtable v3 ABI size mismatch");
        if (@offsetOf(QsModelVtable, "size") != 0) @compileError("QsModelVtable.size offset mismatch");
        if (@offsetOf(QsModelVtable, "version") != 4) @compileError("QsModelVtable.version offset mismatch");
        if (@offsetOf(QsModelVtable, "name") != 8) @compileError("QsModelVtable.name offset mismatch");
        if (@offsetOf(QsModelVtable, "model_version") != 72) @compileError("QsModelVtable.model_version offset mismatch");
        if (@offsetOf(QsModelVtable, "probe") != 104) @compileError("QsModelVtable.probe offset mismatch");
        if (@offsetOf(QsModelVtable, "load_bytes") != 112) @compileError("QsModelVtable.load_bytes offset mismatch");
        if (@offsetOf(QsModelVtable, "context_for") != 120) @compileError("QsModelVtable.context_for offset mismatch");
        if (@offsetOf(QsModelVtable, "open") != 128) @compileError("QsModelVtable.open offset mismatch");
        if (@offsetOf(QsModelVtable, "close") != 136) @compileError("QsModelVtable.close offset mismatch");
        if (@offsetOf(QsModelVtable, "alloc_slot") != 144) @compileError("QsModelVtable.alloc_slot offset mismatch");
        if (@offsetOf(QsModelVtable, "free_slot") != 152) @compileError("QsModelVtable.free_slot offset mismatch");
        if (@offsetOf(QsModelVtable, "rewind_slot") != 160) @compileError("QsModelVtable.rewind_slot offset mismatch");
        if (@offsetOf(QsModelVtable, "prefill") != 168) @compileError("QsModelVtable.prefill offset mismatch");
        if (@offsetOf(QsModelVtable, "decode_step") != 176) @compileError("QsModelVtable.decode_step offset mismatch");
        if (@offsetOf(QsModelVtable, "draft_step") != 184) @compileError("QsModelVtable.draft_step offset mismatch");
        if (@offsetOf(QsModelVtable, "verify_step") != 192) @compileError("QsModelVtable.verify_step offset mismatch");
        if (@offsetOf(QsModelVtable, "memory_stats") != 200) @compileError("QsModelVtable.memory_stats offset mismatch");
        if (@offsetOf(QsModelVtable, "trim") != 208) @compileError("QsModelVtable.trim offset mismatch");
        if (@offsetOf(QsModelVtable, "tokenize") != 216) @compileError("QsModelVtable.tokenize offset mismatch");
        if (@offsetOf(QsModelVtable, "token_bytes") != 224) @compileError("QsModelVtable.token_bytes offset mismatch");
        if (@offsetOf(QsModelVtable, "chat_template") != 232) @compileError("QsModelVtable.chat_template offset mismatch");
        if (@offsetOf(QsModelVtable, "report_json") != 240) @compileError("QsModelVtable.report_json offset mismatch");
    }
}

// ── Thread-Safe Global Model Backend Registry ────────────────────────────────

const reg_io = std.Io.Threaded.global_single_threaded.io();
pub const max_registered_models: usize = 64;

threadlocal var tls_last_register_err: [256]u8 = @splat(0);
threadlocal var tls_last_register_err_len: usize = 0;

fn setLastRegisterError(comptime fmt: []const u8, args: anytype) void {
    const rendered = std.fmt.bufPrint(tls_last_register_err[0 .. tls_last_register_err.len - 1], fmt, args) catch "qs_engine_register_model failed";
    tls_last_register_err[rendered.len] = 0;
    tls_last_register_err_len = rendered.len;
}

fn clearLastRegisterError() void {
    tls_last_register_err[0] = 0;
    tls_last_register_err_len = 0;
}

/// Returns the thread-local diagnostic message from the most recent `ModelRegistry.register` /
/// `qs_engine_register_model` failure (empty string after success).
pub fn lastRegisterError() []const u8 {
    return tls_last_register_err[0..tls_last_register_err_len];
}

const VtableHeader = extern struct {
    size: u32 = 0,
    version: u32 = 0,
};

pub const ModelRegistry = struct {
    mu: std.Io.Mutex = .init,
    slots: [max_registered_models]QsModelVtable = undefined,
    len: usize = 0,

    pub fn register(self: *ModelRegistry, raw_vt: ?*const QsModelVtable) error{ InvalidVtable, AlreadyRegistered, RegistryFull }!void {
        clearLastRegisterError();
        // Copy into host stack memory FIRST through the single copyIn owner, then validate the copy.
        const copied = pb.copyInExact(QsModelVtable, raw_vt) catch {
            if (pb.copyIn(VtableHeader, raw_vt, @sizeOf(VtableHeader))) |hdr| {
                if (hdr.version != model_abi_version) {
                    setLastRegisterError(
                        "legacy QsModelVtable ABI v{d} (size={d}) is removed; export QsModelVtable ABI v{d} (size={d})",
                        .{ hdr.version, hdr.size, model_abi_version, @sizeOf(QsModelVtable) },
                    );
                } else {
                    setLastRegisterError(
                        "QsModelVtable size mismatch: got {d}, expected {d} (ABI v{d})",
                        .{ hdr.size, @sizeOf(QsModelVtable), model_abi_version },
                    );
                }
            } else |_| {
                setLastRegisterError(
                    "invalid or truncated QsModelVtable pointer (expected QsModelVtable ABI v{d}, size={d})",
                    .{ model_abi_version, @sizeOf(QsModelVtable) },
                );
            }
            return error.InvalidVtable;
        };
        if (copied.version != model_abi_version) {
            setLastRegisterError(
                "legacy QsModelVtable ABI v{d} is removed; export QsModelVtable ABI v{d}",
                .{ copied.version, model_abi_version },
            );
            return error.InvalidVtable;
        }
        if (!copied.validate()) {
            setLastRegisterError(
                "QsModelVtable ABI v{d} failed name/version or acceptCode validation",
                .{model_abi_version},
            );
            return error.InvalidVtable;
        }
        const name = copied.nameSlice();
        self.mu.lockUncancelable(reg_io);
        defer self.mu.unlock(reg_io);
        for (self.slots[0..self.len]) |*existing| {
            if (std.mem.eql(u8, existing.nameSlice(), name)) {
                setLastRegisterError("QsModelVtable '{s}' is already registered", .{name});
                return error.AlreadyRegistered;
            }
        }
        if (self.len >= max_registered_models) {
            setLastRegisterError("ModelRegistry is full (max {d})", .{max_registered_models});
            return error.RegistryFull;
        }
        const idx = self.len;
        self.slots[idx] = copied;
        self.len += 1;
    }

    pub fn count(self: *ModelRegistry) usize {
        self.mu.lockUncancelable(reg_io);
        defer self.mu.unlock(reg_io);
        return self.len;
    }

    /// Probes registered model backends in registration order (outside the registry lock
    /// by snapshotting host-owned copies first) and returns a copy of the first claiming vtable.
    pub fn findForProbe(self: *ModelRegistry, model_dir: abi.Str, config_json: abi.Str, out_verdict: *abi.Verdict) ?QsModelVtable {
        var snapshot: [max_registered_models]QsModelVtable = undefined;
        var n: usize = 0;
        {
            self.mu.lockUncancelable(reg_io);
            defer self.mu.unlock(reg_io);
            for (self.slots[0..self.len], 0..) |slot, i| {
                snapshot[i] = slot;
                n += 1;
            }
        }
        if (n == 0) {
            out_verdict.* = abi.Verdict.refuse(.unsupported, "no quickengine model backend registered");
            return null;
        }
        var last_refusal: abi.Verdict = abi.Verdict.refuse(.unsupported, "no registered model backend claimed this model");
        for (snapshot[0..n]) |vt| {
            var v: abi.Verdict = .{};
            if (vt.probe.?(model_dir, config_json, &v)) {
                out_verdict.* = .{};
                return vt;
            }
            const accepted = abi.Verdict.accept(v);
            if (!accepted.isOk()) last_refusal = accepted;
        }
        out_verdict.* = last_refusal;
        return null;
    }
};

pub var global_registry: ModelRegistry = .{};

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "model_vtable v3 (#896): registry copy-on-register, acceptCode refusal, and unterminated/size rejection" {
    const Dummy = struct {
        var writable_data: [64]u8 align(16) = @splat(0x42);

        fn probe(model_dir: abi.Str, _: abi.Str, out: *abi.Verdict) callconv(.c) bool {
            if (std.mem.eql(u8, abi.items(u8, model_dir), "/models/dummy")) return true;
            out.* = abi.Verdict.refuse(.unsupported, "not dummy");
            return false;
        }
        fn loadBytes(_: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
            bytes.* = 1024;
            return .{};
        }
        fn open(_: *const abi.Open, _: *QsModelInfo, _: *abi.Verdict) callconv(.c) ?*anyopaque {
            return null;
        }
        fn close(_: *anyopaque) callconv(.c) void {}
        fn allocSlot(_: *anyopaque, _: u64, _: abi.Span(u32), _: *const abi.CacheHint, _: *u64, _: *u32) callconv(.c) abi.Verdict {
            return .{};
        }
        fn freeSlot(_: *anyopaque, _: u64, _: u32, _: u64) callconv(.c) void {}
        fn rewindSlot(_: *anyopaque, _: u64, _: u32) callconv(.c) abi.Verdict {
            return .{};
        }
        fn prefill(_: *anyopaque, _: u64, _: abi.Span(u32), _: u32, _: bool, _: ?[*]f32, _: usize, out_len: *usize) callconv(.c) abi.Verdict {
            out_len.* = 0;
            return .{};
        }
        fn decodeStep(_: *anyopaque, _: abi.Span(u64), _: abi.Span(u32), _: [*]f32, _: usize, out_len: *usize) callconv(.c) abi.Verdict {
            out_len.* = 0;
            return .{};
        }
        fn memStats(_: *anyopaque, out: *abi.Memory) callconv(.c) void {
            out.* = .{};
        }

        const vt: QsModelVtable = .{
            .name = QsModelVtable.encodeName("dummy-test"),
            .model_version = QsModelVtable.encodeVersion("0.1.0"),
            .probe = probe,
            .load_bytes = loadBytes,
            .open = open,
            .close = close,
            .alloc_slot = allocSlot,
            .free_slot = freeSlot,
            .rewind_slot = rewindSlot,
            .prefill = prefill,
            .decode_step = decodeStep,
            .memory_stats = memStats,
        };
    };

    var reg: ModelRegistry = .{};
    var v: abi.Verdict = .{};
    try std.testing.expect(reg.findForProbe(abi.Str.of("/models/dummy"), .{}, &v) == null);
    try std.testing.expectEqual(abi.Verdict.Code.unsupported, v.code);

    // Exact size required (oversized rejected).
    var oversized_vt = Dummy.vt;
    oversized_vt.size = @sizeOf(QsModelVtable) + 64;
    try std.testing.expectError(error.InvalidVtable, reg.register(&oversized_vt));

    // Legacy v2 rejected.
    var v2_vt = Dummy.vt;
    v2_vt.version = 2;
    try std.testing.expectError(error.InvalidVtable, reg.register(&v2_vt));

    // Unterminated name & version rejected.
    var nonul_name = Dummy.vt;
    nonul_name.name = @splat('n');
    try std.testing.expectError(error.InvalidVtable, reg.register(&nonul_name));

    var nonul_ver = Dummy.vt;
    nonul_ver.model_version = @splat('v');
    try std.testing.expectError(error.InvalidVtable, reg.register(&nonul_ver));

    // Data pointer in required slot (probe) and optional slot (trim) rejected by acceptCode.
    var data_req = Dummy.vt;
    data_req.probe = @ptrCast(&Dummy.writable_data);
    try std.testing.expectError(error.InvalidVtable, reg.register(&data_req));

    var data_opt = Dummy.vt;
    data_opt.trim = @ptrCast(&Dummy.writable_data);
    try std.testing.expectError(error.InvalidVtable, reg.register(&data_opt));

    // Null required slot rejected.
    var null_req = Dummy.vt;
    null_req.prefill = null;
    try std.testing.expectError(error.InvalidVtable, reg.register(&null_req));

    // Valid v3 registration succeeds and duplicate is rejected.
    try reg.register(&Dummy.vt);
    try std.testing.expectEqual(@as(usize, 1), reg.count());
    try std.testing.expectError(error.AlreadyRegistered, reg.register(&Dummy.vt));

    const found = reg.findForProbe(abi.Str.of("/models/dummy"), .{}, &v) orelse return error.TestUnexpectedResult;
    try std.testing.expect(v.isOk());
    try std.testing.expectEqualStrings("dummy-test", found.nameSlice());
    try std.testing.expectEqualStrings("0.1.0", found.versionSlice());

    const miss = reg.findForProbe(abi.Str.of("/models/other"), .{}, &v);
    try std.testing.expect(miss == null);
    try std.testing.expectEqualStrings("not dummy", v.whySlice());
}
