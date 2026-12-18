//! Pluggable C-ABI Model Backend Vtable (`QsModelVtable`) and thread-safe `ModelRegistry`.
//!
//! Model backends (such as Qwen4-HINT8 Native Metal, Llama, DeepSeek, or GLM running on
//! Quicksilver) implement `QsModelVtable` and register with `quickengine` without touching
//! `mlx-serve-kit`, `libmlx`, or `libmlxc`.

const std = @import("std");
const abi = @import("engine_abi.zig");

pub const model_abi_version: u32 = 2;

pub const LogitsDtype = enum(u8) {
    f32 = 0,
    f16 = 1,
};

/// Borrowed view over a single next-token logits row returned by `prefill`, `decode_step`,
/// or `verify_step`. Valid until the next model call on the same engine thread.
pub const QsLogitsView = extern struct {
    ptr: ?*const anyopaque = null,
    len: u32 = 0,
    dtype: LogitsDtype = .f32,

    /// Copies the logits row into `dst` as `f32`, converting from `f16` when needed.
    pub fn copyToF32(self: QsLogitsView, dst: []f32) error{ InvalidLogits, BufferTooSmall }![]f32 {
        const raw = self.ptr orelse return error.InvalidLogits;
        const n: usize = self.len;
        if (n == 0) return error.InvalidLogits;
        if (dst.len < n) return error.BufferTooSmall;
        switch (self.dtype) {
            .f32 => {
                const src: [*]const f32 = @ptrCast(@alignCast(raw));
                @memcpy(dst[0..n], src[0..n]);
            },
            .f16 => {
                const src: [*]const f16 = @ptrCast(@alignCast(raw));
                for (0..n) |i| {
                    dst[i] = @floatCast(src[i]);
                }
            },
        }
        return dst[0..n];
    }

    pub fn fromF32(slice: []const f32) QsLogitsView {
        return .{
            .ptr = if (slice.len > 0) @ptrCast(slice.ptr) else null,
            .len = @intCast(slice.len),
            .dtype = .f32,
        };
    }

    pub fn fromF16(slice: []const f16) QsLogitsView {
        return .{
            .ptr = if (slice.len > 0) @ptrCast(slice.ptr) else null,
            .len = @intCast(slice.len),
            .dtype = .f16,
        };
    }
};

/// Metadata populated by `QsModelVtable.open`. Borrowed slices remain valid until `close`.
pub const QsModelInfo = extern struct {
    size: u32 = @sizeOf(QsModelInfo),
    name: abi.Str = .{},
    version: abi.Str = .{},
    startup: abi.Str = .{},
    vocab_size: u32 = 0,
    context_window: u32 = 0,
    max_concurrent: u32 = 1,
    prefill_chunk_size: u32 = 512,
    max_draft_tokens: u32 = 0,
    embedding_dims: u32 = 0,
    eos: abi.Span(u32) = .{},
    has_prefix_cache: bool = false,
    owns_tokenizer: bool = false,
    owns_template: bool = false,
};

/// Pure C-ABI model backend vtable plugged into `quickengine`.
pub const QsModelVtable = extern struct {
    size: u32 = @sizeOf(QsModelVtable),
    version: u32 = model_abi_version,

    name: abi.Str = .{},
    model_version: abi.Str = .{},

    // Discovery & lifecycle
    probe: *const fn (model_dir: abi.Str, config_json: abi.Str, out: *abi.Verdict) callconv(.c) bool,
    load_bytes: *const fn (o: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict,
    context_for: ?*const fn (o: *const abi.Open, out: *u32) callconv(.c) abi.Verdict = null,
    open: *const fn (o: *const abi.Open, out_info: *QsModelInfo, out_verdict: *abi.Verdict) callconv(.c) ?*anyopaque,
    close: *const fn (model: *anyopaque) callconv(.c) void,

    // KV / recurrent slot lifecycle (called exclusively from the engine's worker thread).
    //
    // `seq` handle layout (matches `quicksilver.kv.SeqHandle` bit-for-bit):
    //   - low 32 bits:  slot index (`u32`)
    //   - high 32 bits: generation (`u32`, starts at 1; 0 is invalid)
    //   - on release, incrementing generation MUST permanently retire the slot at
    //     `std.math.maxInt(u32)` and NEVER wrap around.
    // `free_slot`: plugin MUST donate at most `min(keep_len, committed_len)` positions to any
    // prefix cache (`keep_len == 0` donates nothing).
    alloc_slot: *const fn (
        model: *anyopaque,
        req_id: u64,
        prompt: abi.Span(u32),
        cache_hint: *const abi.CacheHint,
        out_slot: *u64,
        out_cached: *u32,
    ) callconv(.c) abi.Verdict,
    free_slot: *const fn (model: *anyopaque, seq: u64, keep_len: u32, cache_key: u64) callconv(.c) void,
    rewind_slot: *const fn (model: *anyopaque, seq: u64, new_len: u32) callconv(.c) abi.Verdict,

    // Execution (called exclusively from the engine's worker thread)
    prefill: *const fn (
        model: *anyopaque,
        seq: u64,
        tokens: abi.Span(u32),
        pos_offset: u32,
        is_last_chunk: bool,
        out_logits: *QsLogitsView,
    ) callconv(.c) abi.Verdict,
    decode_step: *const fn (
        model: *anyopaque,
        seqs: abi.Span(u64),
        tokens: abi.Span(u32),
        out_logits: [*]QsLogitsView,
    ) callconv(.c) abi.Verdict,

    // Optional speculative drafting & target verification (engine worker thread only).
    // `out_draft_probs` is optional scalar metadata; v1 `draft_step` does not carry full draft
    // distributions, so stochastic verification uses exact point-mass verification.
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
        out_logits: [*]QsLogitsView,
    ) callconv(.c) abi.Verdict = null,

    // Host telemetry & pressure trim (called exclusively from the engine's worker thread;
    // EngineRuntime publishes lock-free atomic snapshots for cross-thread `memory()` queries,
    // so `memory()` reflects the last worker-published snapshot and may lag external changes
    // while idle. `Engine.trim()` routes through the worker inbox and blocks non-worker callers
    // until serviced between steps).
    memory_stats: *const fn (model: *anyopaque, out: *abi.Memory) callconv(.c) void,
    trim: ?*const fn (model: *anyopaque, want_bytes: u64) callconv(.c) u64 = null,

    // Optional tokenizer / chat template / report hooks (callable from any thread while the
    // engine is open; MUST be read-only and read only immutable metadata or atomic snapshots,
    // never mutating KV/ledger state).
    tokenize: ?*const fn (model: *anyopaque, text: abi.Str, specials: bool, out: [*]u32, cap: usize) callconv(.c) usize = null,
    token_bytes: ?*const fn (model: *anyopaque, token: u32) callconv(.c) abi.Str = null,
    chat_template: ?*const fn (model: *anyopaque) callconv(.c) abi.Str = null,
    report_json: ?*const fn (model: *anyopaque, what: abi.Report, out: *abi.Str) callconv(.c) void = null,

    pub fn validate(self: *const QsModelVtable) bool {
        if (self.size < @sizeOf(QsModelVtable) or
            self.version != model_abi_version or
            self.name.len == 0 or
            self.name.ptr == null) return false;
        if (self.model_version.len > 0 and self.model_version.ptr == null) return false;
        return true;
    }
};

comptime {
    if (@sizeOf(usize) == 8 and @sizeOf(QsModelVtable) != 184) {
        @compileError("QsModelVtable ABI size mismatch");
    }
}

// ── Thread-Safe Global Model Backend Registry ────────────────────────────────

const reg_io = std.Io.Threaded.global_single_threaded.io();
pub const max_registered_models: usize = 64;
pub const max_slot_str_bytes: usize = 256;

pub const ModelRegistry = struct {
    mu: std.Io.Mutex = .init,
    slots: [max_registered_models]QsModelVtable = undefined,
    name_bufs: [max_registered_models][max_slot_str_bytes]u8 = undefined,
    version_bufs: [max_registered_models][max_slot_str_bytes]u8 = undefined,
    len: usize = 0,

    pub fn register(self: *ModelRegistry, vt: *const QsModelVtable) error{ InvalidVtable, AlreadyRegistered, RegistryFull }!void {
        if (!vt.validate()) return error.InvalidVtable;
        const name = abi.items(u8, vt.name);
        const model_version = abi.items(u8, vt.model_version);
        if (name.len > max_slot_str_bytes or model_version.len > max_slot_str_bytes) {
            return error.InvalidVtable;
        }
        self.mu.lockUncancelable(reg_io);
        defer self.mu.unlock(reg_io);
        for (self.slots[0..self.len]) |existing| {
            if (std.mem.eql(u8, abi.items(u8, existing.name), name)) {
                return error.AlreadyRegistered;
            }
        }
        if (self.len >= max_registered_models) return error.RegistryFull;
        const idx = self.len;
        self.slots[idx] = vt.*;
        self.slots[idx].size = @sizeOf(QsModelVtable);
        @memcpy(self.name_bufs[idx][0..name.len], name);
        self.slots[idx].name = abi.span(u8, self.name_bufs[idx][0..name.len]);
        if (model_version.len == 0) {
            self.slots[idx].model_version = .{};
        } else {
            @memcpy(self.version_bufs[idx][0..model_version.len], model_version);
            self.slots[idx].model_version = abi.span(u8, self.version_bufs[idx][0..model_version.len]);
        }
        self.len += 1;
    }

    pub fn count(self: *ModelRegistry) usize {
        self.mu.lockUncancelable(reg_io);
        defer self.mu.unlock(reg_io);
        return self.len;
    }

    /// Probes registered model backends in registration order (outside the registry lock
    /// by snapshotting slot pointers first) and returns the first claiming vtable.
    /// Slots never move and are never written after registration, so the returned copy
    /// stays valid for the life of the registry.
    pub fn findForProbe(self: *ModelRegistry, model_dir: abi.Str, config_json: abi.Str, out_verdict: *abi.Verdict) ?*const QsModelVtable {
        var snapshot: [max_registered_models]*const QsModelVtable = undefined;
        var n: usize = 0;
        {
            self.mu.lockUncancelable(reg_io);
            defer self.mu.unlock(reg_io);
            for (self.slots[0..self.len], 0..) |*slot, i| {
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
            if (vt.probe(model_dir, config_json, &v)) {
                out_verdict.* = .{};
                return vt;
            }
            if (!v.isOk()) last_refusal = v;
        }
        out_verdict.* = last_refusal;
        return null;
    }
};

pub var global_registry: ModelRegistry = .{};

// ── Unit Tests ───────────────────────────────────────────────────────────────

const testing = std.testing;

test "model_vtable: QsLogitsView converts f32 and f16 cleanly" {
    const src32 = [_]f32{ 1.25, -2.5, 0.0, 42.0 };
    var dst: [4]f32 = undefined;
    const out32 = try QsLogitsView.fromF32(&src32).copyToF32(&dst);
    try testing.expectEqualSlices(f32, &src32, out32);

    const src16 = [_]f16{ 1.5, -0.5, 3.0, 0.25 };
    const out16 = try QsLogitsView.fromF16(&src16).copyToF32(&dst);
    try testing.expectEqualSlices(f32, &.{ 1.5, -0.5, 3.0, 0.25 }, out16);

    try testing.expectError(error.InvalidLogits, (QsLogitsView{}).copyToF32(&dst));
    var small: [2]f32 = undefined;
    try testing.expectError(error.BufferTooSmall, QsLogitsView.fromF32(&src32).copyToF32(&small));
}

test "model_vtable: registry register, copy-on-register, probe, and duplicate rejection" {
    const Dummy = struct {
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
        fn prefill(_: *anyopaque, _: u64, _: abi.Span(u32), _: u32, _: bool, _: *QsLogitsView) callconv(.c) abi.Verdict {
            return .{};
        }
        fn decodeStep(_: *anyopaque, _: abi.Span(u64), _: abi.Span(u32), _: [*]QsLogitsView) callconv(.c) abi.Verdict {
            return .{};
        }
        fn memStats(_: *anyopaque, out: *abi.Memory) callconv(.c) void {
            out.* = .{};
        }

        const vt: QsModelVtable = .{
            .name = abi.Str.of("dummy-test"),
            .model_version = abi.Str.of("0.1.0"),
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
    try testing.expect(reg.findForProbe(abi.Str.of("/models/dummy"), .{}, &v) == null);
    try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);

    var oversized_vt = Dummy.vt;
    oversized_vt.size = @sizeOf(QsModelVtable) + 64;
    try reg.register(&oversized_vt);
    try testing.expectEqual(@as(usize, 1), reg.count());
    try testing.expectError(error.AlreadyRegistered, reg.register(&Dummy.vt));

    var v1_vt = Dummy.vt;
    v1_vt.version = 1;
    v1_vt.name = abi.Str.of("dummy-v1");
    try testing.expect(!v1_vt.validate());
    try testing.expectError(error.InvalidVtable, reg.register(&v1_vt));

    var null_ptr_vt = Dummy.vt;
    null_ptr_vt.name = .{ .ptr = null, .len = 5 };
    try testing.expect(!null_ptr_vt.validate());
    try testing.expectError(error.InvalidVtable, reg.register(&null_ptr_vt));

    var null_version_vt = Dummy.vt;
    null_version_vt.model_version = .{ .ptr = null, .len = 3 };
    try testing.expect(!null_version_vt.validate());
    try testing.expectError(error.InvalidVtable, reg.register(&null_version_vt));

    // The registry owns its copy: the found vtable points into `reg.slots`, its strings
    // point into the per-slot byte arrays, and `size` is normalised to the known ABI size.
    const found = reg.findForProbe(abi.Str.of("/models/dummy"), .{}, &v) orelse return error.TestUnexpectedResult;
    try testing.expect(v.isOk());
    try testing.expect(found != &Dummy.vt);
    try testing.expect(found == &reg.slots[0]);
    try testing.expectEqual(@sizeOf(QsModelVtable), found.size);
    try testing.expectEqualStrings("dummy-test", abi.items(u8, found.name));
    try testing.expectEqualStrings("0.1.0", abi.items(u8, found.model_version));
    try testing.expect(@intFromPtr(found.name.ptr) == @intFromPtr(&reg.name_bufs[0]));
    try testing.expect(@intFromPtr(found.model_version.ptr) == @intFromPtr(&reg.version_bufs[0]));

    const miss = reg.findForProbe(abi.Str.of("/models/other"), .{}, &v);
    try testing.expect(miss == null);
    try testing.expectEqualStrings("not dummy", abi.items(u8, v.why));
}

test "model_vtable: registry copies empty model_version and refuses overlong strings" {
    const Dummy = struct {
        fn probe(_: abi.Str, _: abi.Str, out: *abi.Verdict) callconv(.c) bool {
            out.* = abi.Verdict.ok;
            return true;
        }
        fn loadBytes(_: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
            bytes.* = 0;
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
        fn prefill(_: *anyopaque, _: u64, _: abi.Span(u32), _: u32, _: bool, _: *QsLogitsView) callconv(.c) abi.Verdict {
            return .{};
        }
        fn decodeStep(_: *anyopaque, _: abi.Span(u64), _: abi.Span(u32), _: [*]QsLogitsView) callconv(.c) abi.Verdict {
            return .{};
        }
        fn memStats(_: *anyopaque, out: *abi.Memory) callconv(.c) void {
            out.* = .{};
        }

        const base: QsModelVtable = .{
            .name = abi.Str.of("dummy-empty-version"),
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

    try reg.register(&Dummy.base);
    const found = reg.findForProbe(abi.Str.of("any"), .{}, &v) orelse return error.TestUnexpectedResult;
    try testing.expect(found.model_version.ptr == null and found.model_version.len == 0);

    const long_name: [max_slot_str_bytes + 1]u8 = @splat('n');
    var long_name_vt = Dummy.base;
    long_name_vt.name = abi.Str.of(&long_name);
    try testing.expectError(error.InvalidVtable, reg.register(&long_name_vt));

    const long_version: [max_slot_str_bytes + 1]u8 = @splat('v');
    var long_version_vt = Dummy.base;
    long_version_vt.name = abi.Str.of("dummy-long-version");
    long_version_vt.model_version = abi.Str.of(&long_version);
    try testing.expectError(error.InvalidVtable, reg.register(&long_version_vt));

    try testing.expectEqual(@as(usize, 1), reg.count());
}
