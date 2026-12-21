//! Single-entry-point host wrapper around `quickengine.Engine` (`qs_engine_v1` / `mlx_serve_engine_v1`).
//!
//! Supports:
//! - Statically linked `quickengine.qs_engine_v1` (with any registered `QsModelVtable`)
//! - Dynamically loaded `.dylib`/`.so` engine plugins exporting `qs_engine_v1` or `mlx_serve_engine_v1`
//! - In-process fake/mock `*const quickengine.Engine` tables for headless CPU tests

const std = @import("std");
const fsopen = @import("fsopen");
const qe = @import("quickengine");

const Allocator = std.mem.Allocator;

/// Thread-local host-owned copy of the last dynamic engine `open()` refusal reason (Q05),
/// so `out_verdict.why` always points into host memory and never into plugin storage.
threadlocal var g_last_open_why_buf: [512]u8 = @splat(0);

fn copyVerdictWhyToHost(v: *qe.Verdict) void {
    const src = qe.items(u8, v.why);
    if (src.len == 0) {
        v.why = .{};
        return;
    }
    const n = @min(src.len, g_last_open_why_buf.len);
    const buf_start = @intFromPtr(&g_last_open_why_buf);
    const buf_end = buf_start + g_last_open_why_buf.len;
    const src_start = @intFromPtr(src.ptr);
    const src_end = src_start + n;
    if (src_start < buf_end and src_end > buf_start) {
        // Source already lives in our thread-local buffer (or overlaps it): keep the
        // host-owned slice as-is without calling `@memcpy` on aliased ranges (#918).
        v.why = qe.Str.of(src[0..n]);
        return;
    }
    @memcpy(g_last_open_why_buf[0..n], src[0..n]);
    v.why = qe.Str.of(g_last_open_why_buf[0..n]);
}

test "copyVerdictWhyToHost is idempotent on aliased thread-local slice (#918)" {
    var v = qe.Verdict.refuse(.invalid_request, "plugin-reason");
    copyVerdictWhyToHost(&v);
    try std.testing.expectEqualStrings("plugin-reason", qe.items(u8, v.why));
    // Second call where `v.why` already points into `g_last_open_why_buf` must not alias-panic.
    copyVerdictWhyToHost(&v);
    try std.testing.expectEqualStrings("plugin-reason", qe.items(u8, v.why));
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

pub const EngineHost = struct {
    allocator: Allocator,
    table: *const qe.Engine,
    handle: *anyopaque,
    info: qe.Info,
    host_cb: *qe.Host,
    dynlib: ?std.DynLib = null,
    served_name_buf: []u8,
    created_unix: i64,
    next_req_id: std.atomic.Value(u64) = .init(1),
    log_fn: ?*const fn (level: u8, msg: []const u8) void = null,

    fn validateTable(table: *const qe.Engine) OpenError!void {
        if (table.size < qe.Engine.min_size or table.version != qe.version) {
            return error.InvalidEngineAbi;
        }
    }

    fn defaultLog(_: *anyopaque, level: u8, msg: qe.Str) callconv(.c) void {
        const text = qe.items(u8, msg);
        if (text.len == 0) return;
        if (level >= 2) {
            std.log.warn("quickengine: {s}", .{text});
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

        const host_cb = try allocator.create(qe.Host);
        errdefer allocator.destroy(host_cb);
        host_cb.* = .{
            .ctx = @ptrCast(host_cb),
            .log = defaultLog,
            .wake = noopWake,
            .progress = null,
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
            .host = host_cb,
        };

        var info: qe.Info = std.mem.zeroes(qe.Info);
        info.size = @sizeOf(qe.Info);
        var verdict: qe.Verdict = .{};

        const handle = table.open(&open_args, &info, &verdict) orelse {
            if (out_verdict) |ov| ov.* = verdict;
            return error.EngineOpenFailed;
        };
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
            .host_cb = host_cb,
            .dynlib = null,
            .served_name_buf = served_name_buf,
            .created_unix = created_unix,
            .log_fn = cfg.log_fn,
        };
    }

    /// Dynamically load an engine shared library (`.dylib` / `.so`) exporting
    /// `qs_engine_v1` or `mlx_serve_engine_v1` and open it.
    pub fn openDynamic(
        allocator: Allocator,
        lib_path: []const u8,
        cfg: OpenConfig,
        created_unix: i64,
        out_verdict: ?*qe.Verdict,
    ) OpenError!EngineHost {
        // Clear any caller-reused verdict up front so pre-`table.open` failures
        // (EngineLoadFailed, EngineSymbolNotFound, InvalidEngineAbi) never leak
        // stale `code`/`why` from an earlier call on the same thread (#918).
        if (out_verdict) |ov| ov.* = .{};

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

        // Never `dlclose` once plugin code (`table.open`) has been invoked: loaded plugins may
        // register static state, threads, or async callbacks (process-lifetime residency invariant).
        // Copy any refusal `verdict.why` into host-owned storage only when the engine wrote it (Q05).
        var host = open(allocator, table_ptr, cfg, created_unix, out_verdict) catch |err| {
            if (err == error.EngineOpenFailed) {
                if (out_verdict) |ov| copyVerdictWhyToHost(ov);
            }
            return err;
        };
        host.dynlib = lib;
        return host;
    }

    /// Close the engine handle and release host metadata.
    /// Caller MUST guarantee no requests are in flight before calling `close()`.
    /// Intentionally keeps any dynamically loaded plugin library resident for the lifetime of
    /// the process (never calls `dlclose` after plugin code has executed).
    pub fn close(self: *EngineHost) void {
        self.table.close(self.handle);
        self.allocator.free(self.served_name_buf);
        self.allocator.destroy(self.host_cb);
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

    pub fn ownsTokenizer(self: *const EngineHost) bool {
        return self.info.caps.owns_tokenizer and
            self.table.tokenize != null and
            self.table.token_bytes != null;
    }

    pub fn ownsTemplate(self: *const EngineHost) bool {
        return self.info.caps.owns_template and self.table.render != null;
    }

    /// Tokenize `text` via the engine's own tokenizer hook.
    /// Treats `n >= cap` as potential truncation and grows up to `max(context_window + 1, 65536)`
    /// rather than silently accepting a truncated prompt.
    pub fn tokenizeAlloc(self: *const EngineHost, allocator: Allocator, text: []const u8, specials: bool) ![]u32 {
        if (!self.ownsTokenizer()) return error.TokenizerUnavailable;
        const tok_fn = self.table.tokenize orelse return error.TokenizerUnavailable;
        if (text.len == 0) return allocator.alloc(u32, 0);

        const max_cap: usize = @max(@as(usize, self.info.context_window) + 1, 65536);
        var cap: usize = @min(@max(text.len + 16, 64), max_cap);
        while (true) {
            const buf = try allocator.alloc(u32, cap);
            const n = tok_fn(self.handle, qe.Str.of(text), specials, buf.ptr, buf.len);
            if (n < buf.len) {
                return allocator.realloc(buf, n) catch |err| {
                    allocator.free(buf);
                    return err;
                };
            }
            allocator.free(buf);
            if (cap >= max_cap) return error.TokenizerOverflow;
            const next_cap = @max(n + 1, cap * 2);
            cap = @min(next_cap, max_cap);
        }
    }

    pub fn tokenBytes(self: *const EngineHost, token: u32) ?[]const u8 {
        if (!self.ownsTokenizer()) return null;
        const tb_fn = self.table.token_bytes orelse return null;
        const s = tb_fn(self.handle, token);
        return qe.items(u8, s);
    }

    pub fn chatTemplate(self: *const EngineHost) []const u8 {
        const ct_fn = self.table.chat_template orelse return "";
        return qe.items(u8, ct_fn(self.handle));
    }
};
