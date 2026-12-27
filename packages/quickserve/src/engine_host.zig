// SPDX-License-Identifier: Apache-2.0
//! Single-entry-point host wrapper around `quickengine.Engine` (`qs_engine_plugin_init_v2`, #896).
//!
//! Supports:
//! - Statically linked `quickengine.builtin_engine` (with any registered `QsModelVtable` v3)
//! - Dynamically loaded `.dylib`/`.so` engine plugins exporting copy-out `qs_engine_plugin_init_v2`
//! - Dynamically loaded external comparison plugins exporting only `mlx_serve_engine_v1`, read
//!   through ONE single-owner copy-out compatibility adapter (`V1CompatAdapter`) that verifies
//!   every slot with `plugin_boundary.acceptCode` and copies every byte into host-owned v2 structs
//!   at the boundary (no plugin pointer is ever retained or followed later)
//! - Presence-only refusal of legacy `qs_engine_v1` plugins
//! - In-process fake/mock `*const quickengine.Engine` tables for headless CPU tests

const std = @import("std");
const pb = @import("plugin_boundary");
const qe = @import("quickengine");
const qpl = @import("quickpack_lookup");
const diag = @import("diag.zig");

const Allocator = std.mem.Allocator;

pub const MAX_OPEN_WHY_BYTES: usize = qe.MAX_VERDICT_WHY_BYTES;

pub const OpenError = error{
    InvalidEngineAbi,
    UnsupportedThreading,
    HostOsTooOld,
    EngineLoadFailed,
    EngineSymbolNotFound,
    EngineOpenFailed,
    /// This process has a model open (`qe.ModelSlot`).
    ModelAlreadyOpen,
    OutOfMemory,
};

/// Held from an open until the end of its close, for every kind of engine (#1627).
var g_model_slot: qe.ModelSlot = .{};

fn claimModelSlot(out_verdict: ?*qe.Verdict) error{ModelAlreadyOpen}!void {
    if (g_model_slot.claim()) return;
    if (out_verdict) |ov| ov.* = qe.Verdict.refuse(.failed, qe.ModelSlot.refusal);
    return error.ModelAlreadyOpen;
}

pub const OpenConfig = struct {
    model_dir: []const u8,
    model_type: []const u8 = "",
    config_json: []const u8 = "",
    context: u32 = 0,
    max_concurrent: u32 = 0,
    memory_budget: u64 = 0,
    settings_json: []const u8 = "",
    options_json: []const u8 = "",
    served_model_name: ?[]const u8 = null,
    log_fn: ?*const fn (level: u8, msg: []const u8) void = null,
};

const HostCallbackState = struct {
    host_cb: qe.Host,
    v1_host_cb: qe.v1.Host = undefined,
    opening: std.atomic.Value(bool) = .init(true),
    log_fn: ?*const fn (level: u8, msg: []const u8) void = null,

    fn emitLog(self: *const HostCallbackState, level: u8, text: []const u8) void {
        if (text.len == 0) return;
        const is_opening = self.opening.load(.acquire);
        if (level < 2 and !is_opening) return;
        if (self.log_fn) |cb| {
            cb(level, text);
            return;
        }
        if (level >= 2) {
            std.log.warn("quickengine: {s}", .{text});
        } else {
            std.log.info("quickengine: {s}", .{text});
        }
    }
};

// ── Single-Owner `mlx_serve_engine_v1` Copy-Out Compatibility Adapter ────────

const V1CompatAdapter = struct {
    table: qe.v1.Engine,

    fn validateTable(v1_tbl: qe.v1.Engine, img: pb.Image) bool {
        if (v1_tbl.size < qe.v1.Engine.min_size or v1_tbl.version != qe.v1.version) return false;
        const req = [_]?*const anyopaque{
            if (v1_tbl.probe) |f| @ptrCast(f) else null,
            if (v1_tbl.load_bytes) |f| @ptrCast(f) else null,
            if (v1_tbl.open) |f| @ptrCast(f) else null,
            if (v1_tbl.close) |f| @ptrCast(f) else null,
            if (v1_tbl.submit) |f| @ptrCast(f) else null,
            if (v1_tbl.cancel) |f| @ptrCast(f) else null,
            if (v1_tbl.status) |f| @ptrCast(f) else null,
            if (v1_tbl.memory) |f| @ptrCast(f) else null,
        };
        for (req) |slot_opt| {
            const slot = slot_opt orelse return false;
            if (!pb.acceptCode(img, @intFromPtr(slot))) return false;
        }
        const opt = [_]?*const anyopaque{
            if (v1_tbl.step) |f| @ptrCast(f) else null,
            if (v1_tbl.report_json) |f| @ptrCast(f) else null,
            if (v1_tbl.trim) |f| @ptrCast(f) else null,
            if (v1_tbl.media_rows) |f| @ptrCast(f) else null,
            if (v1_tbl.embed) |f| @ptrCast(f) else null,
            if (v1_tbl.decide) |f| @ptrCast(f) else null,
            if (v1_tbl.tokenize) |f| @ptrCast(f) else null,
            if (v1_tbl.token_bytes) |f| @ptrCast(f) else null,
            if (v1_tbl.chat_template) |f| @ptrCast(f) else null,
            if (v1_tbl.render) |f| @ptrCast(f) else null,
        };
        for (opt) |slot_opt| {
            if (slot_opt) |slot| {
                if (!pb.acceptCode(img, @intFromPtr(slot))) return false;
            }
        }
        if (v1_tbl.size >= @sizeOf(qe.v1.Engine)) {
            if (v1_tbl.context_for) |cf| {
                if (!pb.acceptCode(img, @intFromPtr(cf))) return false;
            }
        }
        return true;
    }

    fn copyVerdict(v1_v: qe.v1.Verdict) qe.Verdict {
        const code: qe.Verdict.Code = std.enums.fromInt(qe.Verdict.Code, @intFromEnum(v1_v.code)) orelse .failed;
        const why_raw = if (v1_v.why.ptr) |p| p[0..v1_v.why.len] else &.{};
        if (why_raw.len == 0) return .{ .code = code };
        return qe.Verdict.named(code, why_raw);
    }

    fn copyInfo(v1_info: qe.v1.Info) OpenError!qe.Info {
        if (v1_info.size < @offsetOf(qe.v1.Info, "vocab_size")) {
            return error.InvalidEngineAbi;
        }
        const threading = std.enums.fromInt(qe.Threading, @intFromEnum(v1_info.threading)) orelse return error.InvalidEngineAbi;
        const name_raw = if (v1_info.name.ptr) |p| p[0..v1_info.name.len] else &.{};
        const ver_raw = if (v1_info.version.ptr) |p| p[0..v1_info.version.len] else &.{};
        const startup_raw = if (v1_info.startup.ptr) |p| p[0..v1_info.startup.len] else &.{};
        const eos_raw = if (v1_info.eos.ptr) |p| p[0..v1_info.eos.len] else &.{};
        const vocab_size: u32 = if (v1_info.size >= @sizeOf(qe.v1.Info)) v1_info.vocab_size else 0;

        var out: qe.Info = .{
            .vocab_size = vocab_size,
            .caps = @bitCast(@as(u64, @bitCast(v1_info.caps))),
            .threading = threading,
            .context_window = v1_info.context_window,
            .max_concurrent = v1_info.max_concurrent,
            .embedding_dims = v1_info.embedding_dims,
            .name = qe.encodeStrTrunc(qe.MAX_INFO_NAME_BYTES, name_raw),
            .version = qe.encodeStrTrunc(qe.MAX_INFO_VERSION_BYTES, ver_raw),
            .startup = qe.encodeStrTrunc(qe.MAX_INFO_STARTUP_BYTES, startup_raw),
        };
        out.setEos(eos_raw);
        return out;
    }

    fn v1LogTrampoline(ctx: *anyopaque, level: u8, msg: qe.v1.Str) callconv(.c) void {
        const st: *const HostCallbackState = @ptrCast(@alignCast(ctx));
        const raw = if (msg.ptr) |p| p[0..msg.len] else &.{};
        if (raw.len == 0) return;
        // Copy immediately into host stack buffer so no plugin pointer is ever retained.
        var host_msg = qe.LogMsg.from(level, raw);
        st.emitLog(host_msg.level, host_msg.textSlice());
    }

    fn v1WakeTrampoline(_: *anyopaque) callconv(.c) void {}

    fn toV1Open(cfg: OpenConfig, host_cb: *const qe.v1.Host) qe.v1.Open {
        return .{
            .model_dir = qe.v1.Str.of(cfg.model_dir),
            .model_type = qe.v1.Str.of(cfg.model_type),
            .config_json = qe.v1.Str.of(cfg.config_json),
            .context = cfg.context,
            .max_concurrent = cfg.max_concurrent,
            .memory_budget = cfg.memory_budget,
            .settings_json = qe.v1.Str.of(cfg.settings_json),
            .options_json = qe.v1.Str.of(cfg.options_json),
            .host = host_cb,
        };
    }

    const V1SinkBridge = struct {
        allocator: Allocator,
        v2_sink: qe.Sink,
        failed_invalid: bool = false,
        invalid_verdict: qe.Verdict = .{},

        fn onEvent(ctx: *anyopaque, id: u64, raw_ev1: *const qe.v1.Event) callconv(.c) qe.v1.Action {
            const self: *V1SinkBridge = @ptrCast(@alignCast(ctx));
            const ev1 = pb.copyIn(qe.v1.Event, raw_ev1, qe.v1.Event.min_size) catch {
                // Bridge stays alive until the engine delivers its terminal `.finished` callback.
                // Mark sticky failure and request `.stop` so later callbacks never UAF this bridge.
                if (!self.failed_invalid) {
                    self.failed_invalid = true;
                    self.invalid_verdict = qe.Verdict.refuse(.failed, "v1 engine emitted invalid Event struct");
                }
                return .stop;
            };
            const kind: qe.EventKind = switch (ev1.kind) {
                .prefilled => .prefilled,
                .tokens => .tokens,
                .finished => .finished,
                .audio => .audio,
            };
            if (kind != .finished and self.failed_invalid) return .stop;
            const reason: qe.Reason = switch (ev1.reason) {
                .stop => .stop,
                .length => .length,
                .cancelled => .cancelled,
                .failed => .failed,
            };
            const has_prompt_tokens = ev1.size >= @offsetOf(qe.v1.Event, "prompt_tokens") + @sizeOf(u32);
            const has_constraint_at = ev1.size >= @offsetOf(qe.v1.Event, "constraint_at") + @sizeOf(u32);
            const has_constraint_offset = ev1.size >= @offsetOf(qe.v1.Event, "constraint_offset") + @sizeOf(u32);
            const has_finish_details = ev1.size >= @offsetOf(qe.v1.Event, "finish_details") + @sizeOf(qe.v1.Str);
            const has_loop_trim = ev1.size >= @offsetOf(qe.v1.Event, "loop_trim_start") + @sizeOf(u64);
            const has_refused_needed = ev1.size >= @offsetOf(qe.v1.Event, "refused_needed") + @sizeOf(u64);
            const has_refused_avail = ev1.size >= @offsetOf(qe.v1.Event, "refused_available") + @sizeOf(u64);
            const has_sample_rate = ev1.size >= @offsetOf(qe.v1.Event, "sample_rate") + @sizeOf(u32);

            switch (kind) {
                .prefilled => {
                    const ev2: qe.Event = .{
                        .kind = .prefilled,
                        .cached = ev1.cached,
                        .prompt_tokens = if (has_prompt_tokens) ev1.prompt_tokens else 0,
                    };
                    return switch (self.v2_sink.event(self.v2_sink.ctx, id, &ev2)) {
                        .go => .go,
                        .stop => .stop,
                    };
                },
                .tokens => {
                    const toks = if (ev1.tokens.ptr) |p| p[0..ev1.tokens.len] else &.{};
                    const lps = if (ev1.logprobs.ptr) |p| p[0..ev1.logprobs.len] else &.{};
                    if (toks.len == 0) return .go;
                    var off: usize = 0;
                    var act: qe.Action = .go;
                    while (off < toks.len) {
                        const chunk_n = @min(toks.len - off, qe.MAX_EVENT_TOKENS);
                        var ev2: qe.Event = .{ .kind = .tokens };
                        ev2.setTokens(toks[off .. off + chunk_n]);
                        if (lps.len >= off + chunk_n) {
                            var lp_buf: [qe.MAX_EVENT_TOKENS]qe.Logprob = @splat(.{});
                            for (0..chunk_n) |i| {
                                const src_lp = lps[off + i];
                                lp_buf[i] = .{
                                    .token = src_lp.token,
                                    .logprob = src_lp.logprob,
                                };
                                const top_src = if (src_lp.top.ptr) |tp| tp[0..src_lp.top.len] else &.{};
                                const n_top = @min(top_src.len, qe.MAX_TOP_LOGPROBS);
                                lp_buf[i].top_len = @intCast(n_top);
                                for (0..n_top) |j| {
                                    lp_buf[i].top[j] = .{
                                        .token = top_src[j].token,
                                        .bias = top_src[j].bias,
                                    };
                                }
                            }
                            ev2.setLogprobs(lp_buf[0..chunk_n]);
                        }
                        act = self.v2_sink.event(self.v2_sink.ctx, id, &ev2);
                        off += chunk_n;
                        if (act == .stop) break;
                    }
                    return switch (act) {
                        .go => .go,
                        .stop => .stop,
                    };
                },
                .finished => {
                    var ev2: qe.Event = if (self.failed_invalid) .{
                        .kind = .finished,
                        .reason = .failed,
                        .verdict = self.invalid_verdict,
                    } else .{
                        .kind = .finished,
                        .cached = ev1.cached,
                        .reason = reason,
                        .verdict = copyVerdict(ev1.verdict),
                        .prompt_tokens = if (has_prompt_tokens) ev1.prompt_tokens else 0,
                        .constraint_at = if (has_constraint_at) ev1.constraint_at else std.math.maxInt(u32),
                        .constraint_offset = if (has_constraint_offset) ev1.constraint_offset else 0,
                        .loop_trim_start = if (has_loop_trim) ev1.loop_trim_start else std.math.maxInt(u64),
                        .refused_needed = if (has_refused_needed) ev1.refused_needed else 0,
                        .refused_available = if (has_refused_avail) ev1.refused_available else 0,
                    };
                    if (!self.failed_invalid) {
                        if (has_finish_details) {
                            const fd_raw = if (ev1.finish_details.ptr) |p| p[0..ev1.finish_details.len] else &.{};
                            if (fd_raw.len > 0) {
                                ev2.finish_details = qe.encodeStrTrunc(qe.MAX_FINISH_DETAILS_BYTES, fd_raw);
                            }
                        }
                        if (ev1.stats != null) {
                            if (pb.copyIn(qe.v1.Stats, ev1.stats, @sizeOf(u32))) |s1| {
                                ev2.has_stats = 1;
                                if (s1.size >= @offsetOf(qe.v1.Stats, "rounds") + @sizeOf(u64)) ev2.stats.rounds = s1.rounds;
                                if (s1.size >= @offsetOf(qe.v1.Stats, "drafted") + @sizeOf(u64)) ev2.stats.drafted = s1.drafted;
                                if (s1.size >= @offsetOf(qe.v1.Stats, "accepted") + @sizeOf(u64)) ev2.stats.accepted = s1.accepted;
                                if (s1.size >= @offsetOf(qe.v1.Stats, "prefill_ns") + @sizeOf(u64)) ev2.stats.prefill_ns = s1.prefill_ns;
                                if (s1.size >= @offsetOf(qe.v1.Stats, "decode_ns") + @sizeOf(u64)) ev2.stats.decode_ns = s1.decode_ns;
                                if (s1.size >= @offsetOf(qe.v1.Stats, "spec_mode") + @sizeOf(qe.v1.Str)) {
                                    const sm = if (s1.spec_mode.ptr) |p| p[0..s1.spec_mode.len] else &.{};
                                    if (sm.len > 0) ev2.stats.spec_mode = qe.encodeStrTrunc(qe.MAX_SPEC_MODE_BYTES, sm);
                                }
                                if (s1.size >= @offsetOf(qe.v1.Stats, "telemetry_json") + @sizeOf(qe.v1.Str)) {
                                    const tj = if (s1.telemetry_json.ptr) |p| p[0..s1.telemetry_json.len] else &.{};
                                    if (tj.len > 0) ev2.stats.telemetry_json = qe.encodeStrTrunc(qe.MAX_TELEMETRY_JSON_BYTES, tj);
                                }
                            } else |_| {}
                        }
                    }
                    const v2_sink = self.v2_sink;
                    const alloc = self.allocator;
                    // Destroy bridge only upon receiving a valid terminal `.finished` event.
                    alloc.destroy(self);
                    return switch (v2_sink.event(v2_sink.ctx, id, &ev2)) {
                        .go => .go,
                        .stop => .stop,
                    };
                },
                .audio => {
                    const ev2: qe.Event = .{
                        .kind = .audio,
                        .sample_rate = if (has_sample_rate) ev1.sample_rate else 0,
                    };
                    return switch (self.v2_sink.event(self.v2_sink.ctx, id, &ev2)) {
                        .go => .go,
                        .stop => .stop,
                    };
                },
            }
        }
    };

    fn submit(
        self: *const V1CompatAdapter,
        allocator: Allocator,
        handle: *anyopaque,
        id: u64,
        req: *const qe.Request,
        sink: qe.Sink,
    ) qe.Verdict {
        const bridge = allocator.create(V1SinkBridge) catch {
            return qe.Verdict.refuse(.failed, "out of memory");
        };
        bridge.* = .{
            .allocator = allocator,
            .v2_sink = sink,
        };

        // Request and all sub-structs (`Sampling`, `Bias`, `Grammar`, `Think`, `ToolGate`, `Media`,
        // `CacheHint`) are host-owned input structs with identical 64-bit layouts between v1 and v2.
        comptime {
            const pairs = .{
                .{ qe.Str, qe.v1.Str },
                .{ qe.Span(u32), qe.v1.Span(u32) },
                .{ qe.Sampling, qe.v1.Sampling },
                .{ qe.Bias, qe.v1.Bias },
                .{ qe.Span(qe.Bias), qe.v1.Span(qe.v1.Bias) },
                .{ qe.Grammar, qe.v1.Grammar },
                .{ qe.Think, qe.v1.Think },
                .{ qe.ToolGate, qe.v1.ToolGate },
                .{ qe.Media, qe.v1.Media },
                .{ qe.Span(qe.Media), qe.v1.Span(qe.v1.Media) },
                .{ qe.CacheHint, qe.v1.CacheHint },
                .{ qe.Request, qe.v1.Request },
            };
            for (pairs) |pair| {
                const A = pair[0];
                const B = pair[1];
                if (@sizeOf(A) != @sizeOf(B) or @alignOf(A) != @alignOf(B)) {
                    @compileError("v1/v2 input struct layout drift: " ++ @typeName(A));
                }
                const a_info = @typeInfo(A).@"struct";
                const b_info = @typeInfo(B).@"struct";
                if (a_info.field_names.len != b_info.field_names.len) {
                    @compileError("v1/v2 input struct field count drift: " ++ @typeName(A));
                }
                for (a_info.field_names, b_info.field_names, a_info.field_types, b_info.field_types) |an, bn, AT, BT| {
                    if (!std.mem.eql(u8, an, bn) or @sizeOf(AT) != @sizeOf(BT) or @alignOf(AT) != @alignOf(BT)) {
                        @compileError("v1/v2 input struct field drift: " ++ @typeName(A) ++ "." ++ an);
                    }
                }
            }
        }
        const v1_req: *const qe.v1.Request = @ptrCast(req);
        const v1_sink: qe.v1.Sink = .{
            .ctx = @ptrCast(bridge),
            .event = V1SinkBridge.onEvent,
        };
        const v1_verdict = self.table.submit.?(handle, id, v1_req, v1_sink);
        const v2_verdict = copyVerdict(v1_verdict);
        if (!v2_verdict.isOk()) {
            allocator.destroy(bridge);
        }
        return v2_verdict;
    }
};

const BackendDispatch = union(enum) {
    v2: qe.Engine,
    v1_compat: V1CompatAdapter,
};

/// A loaded engine library with no model open. `EngineHost.openLibrary` opens the model through the
/// same handle, so reading the option list first does not load the library twice.
pub const EngineLibrary = struct {
    image: pb.Image,
    dlopen_ns: i128 = 0,
    /// Set before the first call into the library. From then on it stays loaded until the process ends.
    code_ran: bool = false,

    pub const LoadDiag = struct {
        required_os_buf: [32]u8 = undefined,
        required_os_len: usize = 0,
        host_os_buf: [32]u8 = undefined,
        host_os_len: usize = 0,
        dlerror_buf: [512]u8 = undefined,
        dlerror_len: usize = 0,

        pub fn requiredOs(self: *const LoadDiag) []const u8 {
            return self.required_os_buf[0..self.required_os_len];
        }

        pub fn hostOs(self: *const LoadDiag) []const u8 {
            return self.host_os_buf[0..self.host_os_len];
        }

        pub fn dlerrorSlice(self: *const LoadDiag) []const u8 {
            return self.dlerror_buf[0..self.dlerror_len];
        }

        pub fn setVersionMismatch(self: *LoadDiag, req: []const u8, host: []const u8) void {
            const rn = @min(req.len, self.required_os_buf.len);
            @memcpy(self.required_os_buf[0..rn], req[0..rn]);
            self.required_os_len = rn;
            const hn = @min(host.len, self.host_os_buf.len);
            @memcpy(self.host_os_buf[0..hn], host[0..hn]);
            self.host_os_len = hn;
        }

        pub fn setDlerror(self: *LoadDiag, msg: []const u8) void {
            const n = @min(msg.len, self.dlerror_buf.len);
            @memcpy(self.dlerror_buf[0..n], msg[0..n]);
            self.dlerror_len = n;
        }

        pub fn refusal(self: *const LoadDiag, lib_path: []const u8, err: OpenError) Refusal {
            return .{ .diag = self, .lib_path = lib_path, .err = err };
        }
    };

    /// The refusal message for a failed load, printed with `{f}`. It names both macOS versions if the
    /// host is too old, and has a second line if `dlopen` failed with a `dlerror()` text.
    pub const Refusal = struct {
        diag: *const LoadDiag,
        lib_path: []const u8,
        err: OpenError,

        pub fn format(self: Refusal, w: *std.Io.Writer) std.Io.Writer.Error!void {
            if (self.err == error.HostOsTooOld) {
                try w.print("qsrv: engine '{s}' requires macOS {s} or newer (this machine runs macOS {s})", .{ self.lib_path, self.diag.requiredOs(), self.diag.hostOs() });
            } else {
                try w.print("qsrv: failed to open engine '{s}' ({s})", .{ self.lib_path, @errorName(self.err) });
            }
            if (self.diag.dlerror_len > 0) try w.print("\nqsrv: dlopen: {s}", .{self.diag.dlerrorSlice()});
        }
    };

    /// Checks a Mach-O engine library's `LC_BUILD_VERSION` / `LC_VERSION_MIN_MACOSX` minimum
    /// macOS version against `host_os_version` (using `binary_inspect`, the single Mach-O header
    /// parser). Returns `error.HostOsTooOld` when `host_os_version < minos`.
    pub fn checkMachoMinosForHost(
        allocator: Allocator,
        lib_path: []const u8,
        host_os_version: []const u8,
        diag_out: ?*LoadDiag,
    ) error{ HostOsTooOld, OutOfMemory }!void {
        if (host_os_version.len == 0) return;
        const host_v = qpl.binary_inspect.parseVersion(host_os_version) orelse return;
        const req_v = (qpl.binary_inspect.readMachoMinosPath(allocator, lib_path) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return,
        }) orelse return;
        if (qpl.binary_inspect.compareVersion(host_v, req_v) == .lt) {
            if (diag_out) |d| {
                var req_buf: [40]u8 = undefined;
                const req_str = req_v.formatBuf(&req_buf) catch unreachable;
                d.setVersionMismatch(req_str, host_os_version);
            }
            return error.HostOsTooOld;
        }
    }

    pub fn load(allocator: Allocator, lib_path: []const u8, io_opt: ?std.Io) OpenError!EngineLibrary {
        var ignored: LoadDiag = .{};
        return loadWithDiag(allocator, lib_path, "", io_opt, &ignored);
    }

    pub fn loadWithDiag(
        allocator: Allocator,
        lib_path: []const u8,
        host_os_version: []const u8,
        io_opt: ?std.Io,
        diag_out: *LoadDiag,
    ) OpenError!EngineLibrary {
        diag_out.* = .{};
        const t0: i128 = if (io_opt) |io| std.Io.Clock.awake.now(io).nanoseconds else 0;
        if (std.mem.indexOfScalar(u8, lib_path, 0) != null) return error.EngineLoadFailed;
        const path_z = try allocator.dupeSentinel(u8, lib_path, 0);
        defer allocator.free(path_z);
        // Before `dlopen`: dyld loads a library whose macOS minimum is newer than the host.
        try checkMachoMinosForHost(allocator, lib_path, host_os_version, diag_out);
        const image = pb.open(path_z) catch {
            diag_out.setDlerror(pb.lastOpenError());
            return error.EngineLoadFailed;
        };
        const t1: i128 = if (io_opt) |io| std.Io.Clock.awake.now(io).nanoseconds else 0;
        return .{ .image = image, .dlopen_ns = @max(t1 - t0, 0) };
    }

    /// Reads the engine's option list (`qs_engine_options_schema_v1`, #1656). Returns null if the
    /// engine has none. The caller owns the result.
    pub fn readOptionsSchema(
        self: *EngineLibrary,
        allocator: Allocator,
        diag_out: *qe.OptionsDiagnostic,
    ) qe.SchemaError!?qe.OptionsSchema {
        const sym = pb.lookupSymbol(self.image, qe.OPTIONS_SCHEMA_SYMBOL) orelse return null;
        if (!pb.acceptCode(self.image, @intFromPtr(sym))) {
            diag_out.set(qe.OPTIONS_SCHEMA_SYMBOL ++ " is not a function of the engine library", .{});
            return error.InvalidOptionsSchema;
        }
        const schema_fn: qe.EngineOptionsSchemaV1Fn = @ptrCast(@alignCast(sym));
        self.code_ran = true;
        const needed = schema_fn(null, 0);
        if (needed == 0 or needed > qe.MAX_OPTIONS_SCHEMA_BYTES) {
            diag_out.set(qe.OPTIONS_SCHEMA_SYMBOL ++ " returned {d} bytes; the limit is {d}", .{ needed, qe.MAX_OPTIONS_SCHEMA_BYTES });
            return error.InvalidOptionsSchema;
        }
        const buf = try allocator.alloc(u8, needed);
        defer allocator.free(buf);
        const written = schema_fn(buf.ptr, buf.len);
        pb.acceptLen(needed, written) catch {
            diag_out.set(qe.OPTIONS_SCHEMA_SYMBOL ++ " returned {d} bytes, then {d}", .{ needed, written });
            return error.InvalidOptionsSchema;
        };
        return try qe.parseOptionsSchemaJson(allocator, buf, diag_out);
    }

    fn closeUnused(self: EngineLibrary) void {
        if (!self.code_ran) pb.closeUnused(self.image);
    }
};

pub const EngineHost = struct {
    allocator: Allocator,
    dispatch: BackendDispatch,
    handle: *anyopaque,
    info: qe.Info,
    host_state: *HostCallbackState,
    /// Loaded plugin image handle (never `dlclose`d once plugin code has run).
    plugin_image: ?pb.Image = null,
    /// Optional `qs_ext_set_memory_budget` symbol resolved from a dynamic engine plugin and
    /// verified via `plugin_boundary.acceptCodeInResolvedImage`.
    budget_setter: ?*const fn (u64) callconv(.c) u64 = null,
    served_name_buf: []u8,
    created_unix: i64,
    next_req_id: std.atomic.Value(u64) = .init(1),
    log_fn: ?*const fn (level: u8, msg: []const u8) void = null,

    fn defaultLog(ctx: *anyopaque, raw_msg: *const qe.LogMsg) callconv(.c) void {
        const st: *const HostCallbackState = @ptrCast(@alignCast(ctx));
        const msg = pb.copyInExact(qe.LogMsg, raw_msg) catch return;
        st.emitLog(msg.level, msg.textSlice());
    }

    fn noopWake(_: *anyopaque) callconv(.c) void {}

    fn openValidatedV2(
        allocator: Allocator,
        table: qe.Engine,
        image_opt: ?pb.Image,
        cfg: OpenConfig,
        created_unix: i64,
        out_verdict: ?*qe.Verdict,
    ) OpenError!EngineHost {
        if (!table.validate(image_opt)) {
            return error.InvalidEngineAbi;
        }

        const host_state = try allocator.create(HostCallbackState);
        errdefer allocator.destroy(host_state);
        host_state.* = .{
            .host_cb = .{
                .ctx = @ptrCast(host_state),
                .log = defaultLog,
                .wake = noopWake,
                .progress = null,
            },
            .opening = .init(true),
            .log_fn = cfg.log_fn,
        };

        const open_args: qe.Open = .{
            .model_dir = qe.Str.of(cfg.model_dir),
            .model_type = qe.Str.of(cfg.model_type),
            .config_json = qe.Str.of(cfg.config_json),
            .context = cfg.context,
            .max_concurrent = cfg.max_concurrent,
            .memory_budget = cfg.memory_budget,
            .settings_json = qe.Str.of(cfg.settings_json),
            .options_json = qe.Str.of(cfg.options_json),
            .host = &host_state.host_cb,
        };

        var raw_info: qe.Info = .{};
        var verdict: qe.Verdict = .{};

        // Preflight check BEFORE calling `table.open` (#1028).
        if (cfg.memory_budget > 0) {
            var est_bytes: u64 = 0;
            const lbv = qe.Verdict.accept(table.load_bytes.?(&open_args, &est_bytes));
            if (lbv.isOk() and est_bytes > cfg.memory_budget) {
                host_state.opening.store(false, .release);
                if (out_verdict) |ov| {
                    var msg_buf: [256]u8 = undefined;
                    const msg = std.fmt.bufPrint(
                        &msg_buf,
                        "model load_bytes ({d} bytes) exceeds memory_budget ({d} bytes)",
                        .{ est_bytes, cfg.memory_budget },
                    ) catch "model load_bytes exceeds memory_budget";
                    ov.* = qe.Verdict.named(.failed, msg);
                }
                return error.EngineOpenFailed;
            }
        }

        const handle = table.open.?(&open_args, &raw_info, &verdict) orelse {
            host_state.opening.store(false, .release);
            if (out_verdict) |ov| {
                ov.* = qe.Verdict.accept(verdict);
            }
            return error.EngineOpenFailed;
        };
        host_state.opening.store(false, .release);
        errdefer table.close.?(handle);

        const info = pb.copyInExact(qe.Info, &raw_info) catch {
            if (out_verdict) |ov| {
                ov.* = qe.Verdict.refuse(.failed, "engine returned invalid Info struct");
            }
            return error.InvalidEngineAbi;
        };
        if (!info.validate()) {
            if (out_verdict) |ov| {
                ov.* = qe.Verdict.refuse(.failed, "engine returned invalid Info struct");
            }
            return error.InvalidEngineAbi;
        }
        if (info.threading != .own_thread) {
            if (out_verdict) |ov| {
                ov.* = qe.Verdict.refuse(.unsupported, "quickserve requires Threading.own_thread engine");
            }
            return error.UnsupportedThreading;
        }

        const chosen_name: []const u8 = blk: {
            if (cfg.served_model_name) |explicit| {
                if (explicit.len > 0) break :blk explicit;
            }
            const info_name = info.nameSlice();
            if (info_name.len > 0) break :blk info_name;
            if (cfg.model_dir.len > 0) {
                const base = std.fs.path.basename(cfg.model_dir);
                if (base.len > 0) break :blk base;
            }
            break :blk "quicksilver";
        };
        const served_name_buf = try allocator.dupe(u8, chosen_name);
        errdefer allocator.free(served_name_buf);

        if (out_verdict) |ov| ov.* = qe.Verdict.ok;

        return .{
            .allocator = allocator,
            .dispatch = .{ .v2 = table },
            .handle = handle,
            .info = info,
            .host_state = host_state,
            .plugin_image = image_opt,
            .served_name_buf = served_name_buf,
            .created_unix = created_unix,
            .log_fn = cfg.log_fn,
        };
    }

    fn openValidatedV1Compat(
        allocator: Allocator,
        v1_tbl: qe.v1.Engine,
        img: pb.Image,
        cfg: OpenConfig,
        created_unix: i64,
        out_verdict: ?*qe.Verdict,
    ) OpenError!EngineHost {
        const host_state = try allocator.create(HostCallbackState);
        errdefer allocator.destroy(host_state);
        host_state.* = .{
            .host_cb = .{
                .ctx = @ptrCast(host_state),
                .log = defaultLog,
                .wake = noopWake,
                .progress = null,
            },
            .v1_host_cb = .{
                .ctx = @ptrCast(host_state),
                .log = V1CompatAdapter.v1LogTrampoline,
                .wake = V1CompatAdapter.v1WakeTrampoline,
                .progress = null,
            },
            .opening = .init(true),
            .log_fn = cfg.log_fn,
        };

        const v1_open = V1CompatAdapter.toV1Open(cfg, &host_state.v1_host_cb);

        if (cfg.memory_budget > 0) {
            var est_bytes: u64 = 0;
            const lbv = V1CompatAdapter.copyVerdict(v1_tbl.load_bytes.?(&v1_open, &est_bytes));
            if (lbv.isOk() and est_bytes > cfg.memory_budget) {
                host_state.opening.store(false, .release);
                if (out_verdict) |ov| {
                    var msg_buf: [256]u8 = undefined;
                    const msg = std.fmt.bufPrint(
                        &msg_buf,
                        "model load_bytes ({d} bytes) exceeds memory_budget ({d} bytes)",
                        .{ est_bytes, cfg.memory_budget },
                    ) catch "model load_bytes exceeds memory_budget";
                    ov.* = qe.Verdict.named(.failed, msg);
                }
                return error.EngineOpenFailed;
            }
        }

        var raw_v1_info: qe.v1.Info = .{};
        var v1_verdict: qe.v1.Verdict = .{};
        const handle = v1_tbl.open.?(&v1_open, &raw_v1_info, &v1_verdict) orelse {
            host_state.opening.store(false, .release);
            if (out_verdict) |ov| {
                ov.* = V1CompatAdapter.copyVerdict(v1_verdict);
            }
            return error.EngineOpenFailed;
        };
        host_state.opening.store(false, .release);
        errdefer v1_tbl.close.?(handle);

        // Immediately copy every byte of v1_info via copyIn into host-owned v2 qe.Info.
        const v1_info = pb.copyIn(qe.v1.Info, &raw_v1_info, @offsetOf(qe.v1.Info, "vocab_size")) catch {
            if (out_verdict) |ov| {
                ov.* = qe.Verdict.refuse(.failed, "v1 engine returned invalid Info struct");
            }
            return error.InvalidEngineAbi;
        };
        const info = V1CompatAdapter.copyInfo(v1_info) catch |err| {
            if (out_verdict) |ov| {
                ov.* = qe.Verdict.refuse(.failed, "v1 engine returned invalid Info struct");
            }
            return err;
        };
        if (info.threading != .own_thread) {
            if (out_verdict) |ov| {
                ov.* = qe.Verdict.refuse(.unsupported, "quickserve requires Threading.own_thread engine");
            }
            return error.UnsupportedThreading;
        }

        const chosen_name: []const u8 = blk: {
            if (cfg.served_model_name) |explicit| {
                if (explicit.len > 0) break :blk explicit;
            }
            const info_name = info.nameSlice();
            if (info_name.len > 0) break :blk info_name;
            if (cfg.model_dir.len > 0) {
                const base = std.fs.path.basename(cfg.model_dir);
                if (base.len > 0) break :blk base;
            }
            break :blk "quicksilver";
        };
        const served_name_buf = try allocator.dupe(u8, chosen_name);
        errdefer allocator.free(served_name_buf);

        if (out_verdict) |ov| ov.* = qe.Verdict.ok;

        return .{
            .allocator = allocator,
            .dispatch = .{ .v1_compat = .{ .table = v1_tbl } },
            .handle = handle,
            .info = info,
            .host_state = host_state,
            .plugin_image = img,
            .served_name_buf = served_name_buf,
            .created_unix = created_unix,
            .log_fn = cfg.log_fn,
        };
    }

    /// Open an engine from an in-process `*const quickengine.Engine` v2 dispatch table.
    pub fn open(
        allocator: Allocator,
        table: *const qe.Engine,
        cfg: OpenConfig,
        created_unix: i64,
        out_verdict: ?*qe.Verdict,
    ) OpenError!EngineHost {
        if (out_verdict) |ov| ov.* = .{};
        try claimModelSlot(out_verdict);
        errdefer g_model_slot.release();
        const copied = pb.copyInExact(qe.Engine, table) catch {
            if (out_verdict) |ov| ov.* = qe.Verdict.refuse(.failed, "invalid Engine v2 dispatch table");
            return error.InvalidEngineAbi;
        };
        return openValidatedV2(allocator, copied, null, cfg, created_unix, out_verdict);
    }

    pub const OpenTiming = struct {
        dlopen_ns: i128 = 0,
        open_ns: i128 = 0,
    };

    /// Dynamically load an engine shared library (`.dylib` / `.so`) via `plugin_boundary`
    /// (`qs_engine_plugin_init_v2`, or external `mlx_serve_engine_v1` through the single-owner
    /// copy-out compatibility reader; legacy `qs_engine_v1` is refused by presence-only check).
    pub fn openDynamic(
        allocator: Allocator,
        lib_path: []const u8,
        cfg: OpenConfig,
        created_unix: i64,
        out_verdict: ?*qe.Verdict,
    ) OpenError!EngineHost {
        if (out_verdict) |ov| ov.* = .{};
        try claimModelSlot(out_verdict);
        errdefer g_model_slot.release();
        const library = try EngineLibrary.load(allocator, lib_path, null);
        return openLibraryInSlot(allocator, library, cfg, created_unix, out_verdict, null, null);
    }

    /// Open an engine from a library that `EngineLibrary.load` returned. Call it once per library.
    pub fn openLibrary(
        allocator: Allocator,
        library: EngineLibrary,
        cfg: OpenConfig,
        created_unix: i64,
        out_verdict: ?*qe.Verdict,
        io_opt: ?std.Io,
        out_timing: ?*OpenTiming,
    ) OpenError!EngineHost {
        if (out_verdict) |ov| ov.* = .{};
        if (out_timing) |ot| ot.* = .{};
        claimModelSlot(out_verdict) catch |err| {
            library.closeUnused();
            return err;
        };
        errdefer g_model_slot.release();
        return openLibraryInSlot(allocator, library, cfg, created_unix, out_verdict, io_opt, out_timing);
    }

    fn openLibraryInSlot(
        allocator: Allocator,
        library: EngineLibrary,
        cfg: OpenConfig,
        created_unix: i64,
        out_verdict: ?*qe.Verdict,
        io_opt: ?std.Io,
        out_timing: ?*OpenTiming,
    ) OpenError!EngineHost {
        const t0: i128 = if (io_opt) |io| std.Io.Clock.awake.now(io).nanoseconds - library.dlopen_ns else 0;
        const img = library.image;

        // Resolve optional `qs_ext_set_memory_budget` and accept it ONLY if it resides in the
        // plugin image, our own host image, or a linked `libquicksilver` shared library.
        const budget_setter: ?*const fn (u64) callconv(.c) u64 = blk_bs: {
            if (cfg.memory_budget == 0) break :blk_bs null;
            const sym = pb.lookupSymbol(img, "qs_ext_set_memory_budget") orelse break :blk_bs null;
            const fp = @intFromPtr(sym);
            const sym_img = pb.acceptCodeInResolvedImage(fp) catch {
                library.closeUnused();
                return error.InvalidEngineAbi;
            };
            const self_imgs = pb.selfImage();
            const in_allowed_image = sym_img.base == img.base or
                (self_imgs.self_base != 0 and sym_img.base == self_imgs.self_base) or
                (self_imgs.main_base != 0 and sym_img.base == self_imgs.main_base) or
                blk_qs: {
                    const fname_z = sym_img.fname orelse break :blk_qs false;
                    const base_name = std.fs.path.basename(std.mem.span(fname_z));
                    break :blk_qs std.mem.startsWith(u8, base_name, "libquicksilver.");
                };
            if (!in_allowed_image) {
                library.closeUnused();
                return error.InvalidEngineAbi;
            }
            break :blk_bs @ptrCast(@alignCast(sym));
        };

        // 1. Primary path: copy-out `qs_engine_plugin_init_v2`.
        if (pb.lookupSymbol(img, qe.init_symbol)) |init_sym| {
            if (!pb.acceptCode(img, @intFromPtr(init_sym))) {
                library.closeUnused();
                return error.InvalidEngineAbi;
            }
            const init_fn: qe.EnginePluginInitV2Fn = @ptrCast(@alignCast(init_sym));
            var raw_v2_tbl: qe.Engine = std.mem.zeroes(qe.Engine);
            var written: u32 = 0;
            // Once init_fn is invoked, keep the image resident (never dlclose after plugin code runs).
            const rc = init_fn(&raw_v2_tbl, @sizeOf(qe.Engine), &written);
            if (rc != 0) return error.InvalidEngineAbi;
            const v2_tbl = pb.copyInExact(qe.Engine, &raw_v2_tbl) catch return error.InvalidEngineAbi;
            pb.acceptStruct(qe.Engine, written, v2_tbl.version, qe.version) catch return error.InvalidEngineAbi;
            if (!v2_tbl.validate(img)) return error.InvalidEngineAbi;

            if (budget_setter) |set_fn| _ = set_fn(cfg.memory_budget);
            errdefer if (budget_setter) |set_fn| {
                _ = set_fn(0);
            };

            const t1: i128 = if (io_opt) |io| std.Io.Clock.awake.now(io).nanoseconds else 0;
            var host = try openValidatedV2(allocator, v2_tbl, img, cfg, created_unix, out_verdict);
            const t2: i128 = if (io_opt) |io| std.Io.Clock.awake.now(io).nanoseconds else 0;
            if (out_timing) |ot| {
                if (io_opt != null) {
                    ot.dlopen_ns = if (t1 >= t0) t1 - t0 else 0;
                    ot.open_ns = if (t2 >= t1) t2 - t1 else 0;
                }
            }
            host.budget_setter = budget_setter;
            return host;
        }

        // 2. Single-owner compatibility exception (#896): external comparison plugins that ONLY
        //    offer `mlx_serve_engine_v1`. Copy ONLY `min(size, @sizeOf(v1.Engine))` bytes via
        //    `plugin_boundary.copyIn` and verify every slot with `acceptCode` before calling.
        if (pb.lookupSymbol(img, qe.legacy_mlx_serve_symbol)) |v1_sym| {
            const sym_img = pb.imageOf(@intFromPtr(v1_sym)) catch {
                library.closeUnused();
                return error.InvalidEngineAbi;
            };
            if (sym_img.base != img.base) {
                library.closeUnused();
                return error.InvalidEngineAbi;
            }
            const v1_tbl = pb.copyIn(qe.v1.Engine, v1_sym, qe.v1.Engine.min_size) catch {
                library.closeUnused();
                return error.InvalidEngineAbi;
            };
            if (!V1CompatAdapter.validateTable(v1_tbl, img)) {
                library.closeUnused();
                return error.InvalidEngineAbi;
            }

            if (budget_setter) |set_fn| _ = set_fn(cfg.memory_budget);
            errdefer if (budget_setter) |set_fn| {
                _ = set_fn(0);
            };

            const t1: i128 = if (io_opt) |io| std.Io.Clock.awake.now(io).nanoseconds else 0;
            var host = try openValidatedV1Compat(allocator, v1_tbl, img, cfg, created_unix, out_verdict);
            const t2: i128 = if (io_opt) |io| std.Io.Clock.awake.now(io).nanoseconds else 0;
            if (out_timing) |ot| {
                if (io_opt != null) {
                    ot.dlopen_ns = if (t1 >= t0) t1 - t0 else 0;
                    ot.open_ns = if (t2 >= t1) t2 - t1 else 0;
                }
            }
            host.budget_setter = budget_setter;
            return host;
        }

        // 3. Presence-only refusal of legacy `qs_engine_v1` (never dereferenced or called).
        const has_legacy_qs = pb.lookupSymbol(img, qe.legacy_qs_symbol) != null;
        library.closeUnused();
        if (has_legacy_qs) {
            if (out_verdict) |ov| {
                ov.* = qe.Verdict.refuse(.unsupported, "legacy qs_engine_v1 ABI is removed; export qs_engine_plugin_init_v2");
            }
            return error.InvalidEngineAbi;
        }
        return error.EngineSymbolNotFound;
    }

    pub fn abiVersion(self: *const EngineHost) u32 {
        return switch (self.dispatch) {
            .v2 => |t| t.version,
            .v1_compat => |a| a.table.version,
        };
    }

    /// Close the engine handle and release host metadata.
    /// Caller MUST guarantee no requests are in flight before calling `close()`.
    /// Intentionally keeps any dynamically loaded plugin library resident for process lifetime.
    pub fn close(self: *EngineHost) void {
        switch (self.dispatch) {
            .v2 => |t| t.close.?(self.handle),
            .v1_compat => |a| a.table.close.?(self.handle),
        }
        if (self.budget_setter) |set_fn| {
            _ = set_fn(0);
        }
        self.allocator.free(self.served_name_buf);
        self.allocator.destroy(self.host_state);
        self.* = undefined;
        g_model_slot.release();
    }

    pub fn servedModelName(self: *const EngineHost) []const u8 {
        return self.served_name_buf;
    }

    pub fn allocRequestId(self: *EngineHost) u64 {
        return self.next_req_id.fetchAdd(1, .monotonic);
    }

    pub fn submit(self: *const EngineHost, id: u64, req: *const qe.Request, sink: qe.Sink) qe.Verdict {
        return switch (self.dispatch) {
            .v2 => |t| qe.Verdict.accept(t.submit.?(self.handle, id, req, sink)),
            .v1_compat => |*a| a.submit(self.allocator, self.handle, id, req, sink),
        };
    }

    pub fn cancel(self: *const EngineHost, id: u64) void {
        switch (self.dispatch) {
            .v2 => |t| t.cancel.?(self.handle, id),
            .v1_compat => |a| a.table.cancel.?(self.handle, id),
        }
    }

    pub fn status(self: *const EngineHost) qe.Status {
        var out: qe.Status = .{};
        switch (self.dispatch) {
            .v2 => |t| t.status.?(self.handle, &out),
            .v1_compat => |a| {
                var s1: qe.v1.Status = .{};
                a.table.status.?(self.handle, &s1);
                out = .{
                    .running = s1.running,
                    .waiting = s1.waiting,
                    .decode_tps = s1.decode_tps,
                    .prefill_tps = s1.prefill_tps,
                };
            },
        }
        return out;
    }

    pub fn memory(self: *const EngineHost) qe.Memory {
        var out: qe.Memory = .{};
        switch (self.dispatch) {
            .v2 => |t| t.memory.?(self.handle, &out),
            .v1_compat => |a| {
                var m1: qe.v1.Memory = .{};
                a.table.memory.?(self.handle, &m1);
                out = .{
                    .active = m1.active,
                    .cache = m1.cache,
                    .peak = m1.peak,
                };
            },
        }
        return out;
    }
};

test "EngineLibrary.loadWithDiag refuses a library that dlopen accepts when its macOS minimum is newer than the host" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "real.c", .data = "int answer(void) { return 42; }\n" });
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);
    const src_path = try std.fs.path.join(a, &.{ dir_path, "real.c" });
    defer a.free(src_path);
    const lib_path = try std.fs.path.join(a, &.{ dir_path, "libreal.dylib" });
    defer a.free(lib_path);
    const res = try std.process.run(a, io, .{ .argv = &.{ "cc", "-dynamiclib", "-mmacosx-version-min=15.0", src_path, "-o", lib_path } });
    defer a.free(res.stdout);
    defer a.free(res.stderr);
    errdefer std.debug.print("{s}\n", .{res.stderr});
    try std.testing.expect(res.term == .exited and res.term.exited == 0);

    var d: EngineLibrary.LoadDiag = .{};
    try std.testing.expectError(error.HostOsTooOld, EngineLibrary.loadWithDiag(a, lib_path, "14.7", null, &d));
    try std.testing.expectEqualStrings("15.0", d.requiredOs());
    try std.testing.expectEqualStrings("14.7", d.hostOs());

    for ([_][]const u8{ "15.0", "15.0.1", "27.2.1", "" }) |host| {
        const library = try EngineLibrary.loadWithDiag(a, lib_path, host, null, &d);
        pb.closeUnused(library.image);
    }
}

test "EngineLibrary.LoadDiag keeps both versions, the path and dlerror for a long library path" {
    const long_path: [1000]u8 = @splat('p');
    const long_dlerror: [512]u8 = @splat('e');
    var d: EngineLibrary.LoadDiag = .{};
    d.setVersionMismatch("27.2", "26.2");
    try std.testing.expectFmt(
        "qsrv: engine '" ++ long_path ++ "' requires macOS 27.2 or newer (this machine runs macOS 26.2)",
        "{f}",
        .{d.refusal(&long_path, error.HostOsTooOld)},
    );

    d = .{};
    d.setDlerror(&long_dlerror);
    try std.testing.expectFmt(
        "qsrv: failed to open engine '" ++ long_path ++ "' (EngineLoadFailed)\nqsrv: dlopen: " ++ long_dlerror,
        "{f}",
        .{d.refusal(&long_path, error.EngineLoadFailed)},
    );
}

test "EngineLibrary.loadWithDiag checks the macOS minimum before dlopen and reports dlerror when dlopen fails" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const macho_27_2 = try qpl.binary_inspect.TestBuilders.buildSyntheticMachoAlloc(
        a,
        0x0100000c, // CPU_TYPE_ARM64
        0x6, // MH_DYLIB
        .{ .major = 27, .minor = 2, .patch = 0 },
        true,
        "@rpath/libqwen4.dylib",
        &.{},
        &.{},
    );
    defer a.free(macho_27_2);
    try tmp.dir.writeFile(io, .{ .sub_path = "libfake_27_2.dylib", .data = macho_27_2 });
    const dylib_path = try tmp.dir.realPathFileAlloc(io, "libfake_27_2.dylib", a);
    defer a.free(dylib_path);

    // 1. Fake host 26.2 against Mach-O minos 27.2 -> HostOsTooOld, and dlopen never ran.
    var d_old: EngineLibrary.LoadDiag = .{};
    try std.testing.expectError(
        error.HostOsTooOld,
        EngineLibrary.loadWithDiag(a, dylib_path, "26.2", null, &d_old),
    );
    try std.testing.expectEqualStrings("27.2", d_old.requiredOs());
    try std.testing.expectEqualStrings("26.2", d_old.hostOs());
    try std.testing.expectEqualStrings("", d_old.dlerrorSlice());

    // 2. Direct checkMachoMinosForHost passes when host == 27.2, refuses when host == 26.2.
    try EngineLibrary.checkMachoMinosForHost(a, dylib_path, "27.2", null);
    try std.testing.expectError(
        error.HostOsTooOld,
        EngineLibrary.checkMachoMinosForHost(a, dylib_path, "26.2", null),
    );

    // 3. Fake host 27.2 passes the minos check; dlopen fails on the synthetic stub -> EngineLoadFailed + dlerror.
    var d_ok: EngineLibrary.LoadDiag = .{};
    try std.testing.expectError(
        error.EngineLoadFailed,
        EngineLibrary.loadWithDiag(a, dylib_path, "27.2", null, &d_ok),
    );
    try std.testing.expect(d_ok.dlerrorSlice().len > 0);
}
