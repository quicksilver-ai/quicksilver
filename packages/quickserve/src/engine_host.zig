//! Single-entry-point host wrapper around `quickengine.Engine` (`qs_engine_v1` / `mlx_serve_engine_v1`).
//!
//! Supports:
//! - Statically linked `quickengine.qs_engine_v1` (with any registered `QsModelVtable`)
//! - Dynamically loaded `.dylib`/`.so` engine plugins exporting `qs_engine_v1` or `mlx_serve_engine_v1`
//! - In-process fake/mock `*const quickengine.Engine` tables for headless CPU tests

const std = @import("std");
const fsopen = @import("fsopen");
const qe = @import("quickengine");
const diag = @import("diag.zig");

const Allocator = std.mem.Allocator;

/// Thread-local host-owned copy of the last engine `open()` refusal reason (Q05 / 4 KiB cap),
/// so `out_verdict.why` always points into host memory and marks truncation with trailing `~`.
pub const MAX_OPEN_WHY_BYTES: usize = 4096;
threadlocal var g_last_open_why_buf: [MAX_OPEN_WHY_BYTES]u8 = @splat(0);

pub fn copyVerdictWhyToHost(v: *qe.Verdict) void {
    const src = qe.items(u8, v.why);
    if (src.len == 0) {
        v.why = .{};
        return;
    }
    const kept = diag.copyTruncated(&g_last_open_why_buf, src);
    v.why = qe.Str.of(kept);
}

test "copyVerdictWhyToHost is idempotent on exact and partial aliased thread-local slices (#918)" {
    var v = qe.Verdict.refuse(.failed, "plugin-reason");
    copyVerdictWhyToHost(&v);
    try std.testing.expectEqualStrings("plugin-reason", qe.items(u8, v.why));
    // Exact alias into `g_last_open_why_buf` must not alias-panic.
    copyVerdictWhyToHost(&v);
    try std.testing.expectEqualStrings("plugin-reason", qe.items(u8, v.why));
    // Partial overlap (`v.why = stored[1..]` and `[3..]`) must copy safely without alias-panic.
    const stored = qe.items(u8, v.why);
    v.why = qe.Str.of(stored[1..]);
    copyVerdictWhyToHost(&v);
    try std.testing.expectEqualStrings("lugin-reason", qe.items(u8, v.why));
    const stored2 = qe.items(u8, v.why);
    v.why = qe.Str.of(stored2[3..]);
    copyVerdictWhyToHost(&v);
    try std.testing.expectEqualStrings("in-reason", qe.items(u8, v.why));
}

pub const OpenError = error{
    InvalidEngineAbi,
    UnsupportedThreading,
    EngineLoadFailed,
    EngineSymbolNotFound,
    EngineOpenFailed,
    OutOfMemory,
};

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
    opening: std.atomic.Value(bool) = .init(true),
    log_fn: ?*const fn (level: u8, msg: []const u8) void = null,
};

pub const EngineHost = struct {
    allocator: Allocator,
    table: *const qe.Engine,
    handle: *anyopaque,
    info: qe.Info,
    host_state: *HostCallbackState,
    dynlib: ?std.DynLib = null,
    /// Optional `qs_ext_set_memory_budget` symbol resolved from a dynamic engine plugin so
    /// `qsrv` narrows `libquicksilver`'s `MemoryLedger` before `table.open` and clears it on `close`.
    budget_setter: ?*const fn (u64) callconv(.c) u64 = null,
    served_name_buf: []u8,
    created_unix: i64,
    next_req_id: std.atomic.Value(u64) = .init(1),
    log_fn: ?*const fn (level: u8, msg: []const u8) void = null,

    fn validateTable(table: *const qe.Engine) OpenError!void {
        if (table.size < qe.Engine.min_size or table.version != qe.version) {
            return error.InvalidEngineAbi;
        }
    }

    fn defaultLog(ctx: *anyopaque, level: u8, msg: qe.Str) callconv(.c) void {
        const st: *const HostCallbackState = @ptrCast(@alignCast(ctx));
        const text = qe.items(u8, msg);
        if (text.len == 0) return;
        const is_opening = st.opening.load(.acquire);
        if (level < 2 and !is_opening) return;
        if (st.log_fn) |cb| {
            cb(level, text);
            return;
        }
        if (level >= 2) {
            std.log.warn("quickengine: {s}", .{text});
        } else {
            std.log.info("quickengine: {s}", .{text});
        }
    }

    fn noopWake(_: *anyopaque) callconv(.c) void {}

    /// Open an engine from an existing `*const quickengine.Engine` dispatch table.
    pub fn open(
        allocator: Allocator,
        table: *const qe.Engine,
        cfg: OpenConfig,
        created_unix: i64,
        out_verdict: ?*qe.Verdict,
    ) OpenError!EngineHost {
        try validateTable(table);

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

        var info: qe.Info = std.mem.zeroes(qe.Info);
        info.size = @sizeOf(qe.Info);
        var verdict: qe.Verdict = .{};

        // Preflight check BEFORE calling `table.open` (#1028): refuse models whose declared
        // `load_bytes` exceeds `cfg.memory_budget` without loading weights into GPU memory.
        if (cfg.memory_budget > 0) {
            var est_bytes: u64 = 0;
            const lbv = table.load_bytes(&open_args, &est_bytes);
            if (lbv.isOk() and est_bytes > cfg.memory_budget) {
                host_state.opening.store(false, .release);
                if (out_verdict) |ov| {
                    var msg_buf: [256]u8 = undefined;
                    const msg = std.fmt.bufPrint(
                        &msg_buf,
                        "model load_bytes ({d} bytes) exceeds memory_budget ({d} bytes)",
                        .{ est_bytes, cfg.memory_budget },
                    ) catch "model load_bytes exceeds memory_budget";
                    ov.* = .{ .code = .failed, .why = qe.Str.of(msg) };
                    copyVerdictWhyToHost(ov);
                }
                return error.EngineOpenFailed;
            }
        }

        const handle = table.open(&open_args, &info, &verdict) orelse {
            host_state.opening.store(false, .release);
            if (out_verdict) |ov| {
                ov.* = verdict;
                copyVerdictWhyToHost(ov);
            }
            return error.EngineOpenFailed;
        };
        host_state.opening.store(false, .release);
        errdefer table.close(handle);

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
            const info_name = qe.items(u8, info.name);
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
            .table = table,
            .handle = handle,
            .info = info,
            .host_state = host_state,
            .dynlib = null,
            .served_name_buf = served_name_buf,
            .created_unix = created_unix,
            .log_fn = cfg.log_fn,
        };
    }

    pub const OpenTiming = struct {
        dlopen_ns: i128 = 0,
        open_ns: i128 = 0,
    };

    /// Dynamically load an engine shared library (`.dylib` / `.so`) exporting
    /// `qs_engine_v1` or `mlx_serve_engine_v1` and open it.
    pub fn openDynamic(
        allocator: Allocator,
        lib_path: []const u8,
        cfg: OpenConfig,
        created_unix: i64,
        out_verdict: ?*qe.Verdict,
    ) OpenError!EngineHost {
        return openDynamicWithTiming(allocator, lib_path, cfg, created_unix, out_verdict, null, null);
    }

    /// Like `openDynamic`, optionally recording separate monotonic durations for
    /// `dlopen`+symbol lookup vs `table.open` when `io_opt` and `out_timing` are provided.
    pub fn openDynamicWithTiming(
        allocator: Allocator,
        lib_path: []const u8,
        cfg: OpenConfig,
        created_unix: i64,
        out_verdict: ?*qe.Verdict,
        io_opt: ?std.Io,
        out_timing: ?*OpenTiming,
    ) OpenError!EngineHost {
        // Clear any caller-reused verdict up front so pre-`table.open` failures
        // (EngineLoadFailed, EngineSymbolNotFound, InvalidEngineAbi) never leak
        // stale `code`/`why` from an earlier call on the same thread (#918).
        if (out_verdict) |ov| ov.* = .{};
        if (out_timing) |ot| ot.* = .{};

        const t0: i128 = if (io_opt) |io| std.Io.Clock.awake.now(io).nanoseconds else 0;

        fsopen.checkLoadable(allocator, lib_path, .{
            .source = .typed,
            .max_bytes = std.math.maxInt(usize),
        }) catch return error.EngineLoadFailed;

        var lib = std.DynLib.open(lib_path) catch return error.EngineLoadFailed;

        const table_ptr: *const qe.Engine =
            lib.lookup(*const qe.Engine, qe.qs_entry_symbol) orelse
            lib.lookup(*const qe.Engine, qe.entry_symbol) orelse {
                lib.close();
                return error.EngineSymbolNotFound;
            };

        // Narrow `libquicksilver`'s device `MemoryLedger` BEFORE `table.open` loads weights (#1028)
        // when the dynamic engine plugin exports/links `qs_ext_set_memory_budget`.
        const budget_setter: ?*const fn (u64) callconv(.c) u64 = if (cfg.memory_budget > 0)
            lib.lookup(*const fn (u64) callconv(.c) u64, "qs_ext_set_memory_budget")
        else
            null;
        if (budget_setter) |set_fn| {
            _ = set_fn(cfg.memory_budget);
        }
        errdefer if (budget_setter) |set_fn| {
            _ = set_fn(0);
        };

        const t1: i128 = if (io_opt) |io| std.Io.Clock.awake.now(io).nanoseconds else 0;

        // Never `dlclose` once plugin code (`table.open`) has been invoked: loaded plugins may
        // register static state, threads, or async callbacks (process-lifetime residency invariant).
        // `open()` already copies any refusal `verdict.why` into host-owned storage (Q05).
        var host = try open(allocator, table_ptr, cfg, created_unix, out_verdict);
        const t2: i128 = if (io_opt) |io| std.Io.Clock.awake.now(io).nanoseconds else 0;
        if (out_timing) |ot| {
            if (io_opt != null) {
                ot.dlopen_ns = if (t1 >= t0) t1 - t0 else 0;
                ot.open_ns = if (t2 >= t1) t2 - t1 else 0;
            }
        }
        host.dynlib = lib;
        host.budget_setter = budget_setter;
        return host;
    }

    /// Close the engine handle and release host metadata.
    /// Caller MUST guarantee no requests are in flight before calling `close()`.
    /// Intentionally keeps any dynamically loaded plugin library resident for the lifetime of
    /// the process (never calls `dlclose` after plugin code has executed).
    pub fn close(self: *EngineHost) void {
        self.table.close(self.handle);
        if (self.budget_setter) |set_fn| {
            _ = set_fn(0);
        }
        self.allocator.free(self.served_name_buf);
        self.allocator.destroy(self.host_state);
        self.* = undefined;
    }

    pub fn servedModelName(self: *const EngineHost) []const u8 {
        return self.served_name_buf;
    }

    pub fn allocRequestId(self: *EngineHost) u64 {
        return self.next_req_id.fetchAdd(1, .monotonic);
    }

    pub fn submit(self: *const EngineHost, id: u64, req: *const qe.Request, sink: qe.Sink) qe.Verdict {
        return self.table.submit(self.handle, id, req, sink);
    }

    pub fn cancel(self: *const EngineHost, id: u64) void {
        self.table.cancel(self.handle, id);
    }

    pub fn status(self: *const EngineHost) qe.Status {
        var out: qe.Status = .{};
        self.table.status(self.handle, &out);
        return out;
    }

    pub fn memory(self: *const EngineHost) qe.Memory {
        var out: qe.Memory = .{};
        self.table.memory(self.handle, &out);
        return out;
    }
};
