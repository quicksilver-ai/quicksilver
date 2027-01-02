// SPDX-License-Identifier: Apache-2.0

//! Diagnostics, timing columns, process physical footprint reader, startup report, and
//! per-request `qsrv: req` line formatting for `quickserve`.
//!
//! Single owners in this file:
//! - `copyTruncated`: single truncation helper marking cut values with a trailing `~`.
//! - `computeColumns`: single definition of the six standard columns (`ttft_s`, `prefill_tok_s`,
//!   `decode_tok_s`, `wall_s`, `hit_pct`, `peak_bytes`) shared by the HTTP request line and
//!   future `qsrv bench`.
//! - `readFootprint`: macOS `proc_pid_rusage(RUSAGE_INFO_V4)` physical footprint reader
//!   (`ri_phys_footprint` and `ri_lifetime_max_phys_footprint`, matching `/usr/bin/time -l`).
//! - `LogSink`: mutex-serialized single-write stderr sink so concurrent requests never interleave.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const qe = @import("quickengine");

const Allocator = std.mem.Allocator;

pub const MAX_SPEC_MODE_BYTES: usize = 32;
pub const MAX_ENGINE_HASH_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Copy `src` into `dst` using overlap-safe `@memmove` (handles exact and partial aliasing, #918).
/// When `src.len > dst.len`, copies `dst.len - 1` bytes and sets the final byte to `'~'`.
pub fn copyTruncated(dst: []u8, src: []const u8) []const u8 {
    if (dst.len == 0) return dst[0..0];
    if (src.len <= dst.len) {
        if (src.len > 0) @memmove(dst[0..src.len], src);
        return dst[0..src.len];
    }
    const prefix = dst.len - 1;
    if (prefix > 0) @memmove(dst[0..prefix], src[0..prefix]);
    dst[prefix] = '~';
    return dst;
}

/// Sanitize a single-line key=value token value (replacing ASCII whitespace / control bytes
/// with `_`) into `dst`, marking truncation with `'~'`.
pub fn sanitizeTokenValue(dst: []u8, src: []const u8) []const u8 {
    const out = copyTruncated(dst, src);
    for (dst[0..out.len]) |*c| {
        if (c.* <= ' ' or c.* == 0x7f) c.* = '_';
    }
    return dst[0..out.len];
}

/// Injectable monotonic clock (nanoseconds).
pub const Clock = struct {
    ctx: ?*anyopaque = null,
    now_ns_fn: *const fn (ctx: ?*anyopaque, io: std.Io) i128 = defaultMonotonicNs,

    pub fn monotonic() Clock {
        return .{};
    }

    pub fn nowNs(self: Clock, io: std.Io) i128 {
        return self.now_ns_fn(self.ctx, io);
    }

    fn defaultMonotonicNs(_: ?*anyopaque, io: std.Io) i128 {
        return std.Io.Clock.awake.now(io).nanoseconds;
    }
};

pub const Footprint = struct {
    current_bytes: ?u64 = null,
    peak_bytes: ?u64 = null,
};

pub const FootprintReader = struct {
    ctx: ?*anyopaque = null,
    read_fn: *const fn (ctx: ?*anyopaque) Footprint = defaultReadFootprint,

    pub fn system() FootprintReader {
        return .{};
    }

    pub fn read(self: FootprintReader) Footprint {
        return self.read_fn(self.ctx);
    }

    fn defaultReadFootprint(_: ?*anyopaque) Footprint {
        return readFootprint();
    }
};

/// Exact macOS `struct rusage_info_v4` (`<sys/resource.h>`, flavor `RUSAGE_INFO_V4 = 4`).
const RusageInfoV4 = extern struct {
    ri_uuid: [16]u8 = @splat(0),
    ri_user_time: u64 = 0,
    ri_system_time: u64 = 0,
    ri_pkg_idle_wkups: u64 = 0,
    ri_interrupt_wkups: u64 = 0,
    ri_pageins: u64 = 0,
    ri_wired_size: u64 = 0,
    ri_resident_size: u64 = 0,
    ri_phys_footprint: u64 = 0,
    ri_proc_start_abstime: u64 = 0,
    ri_proc_exit_abstime: u64 = 0,
    ri_child_user_time: u64 = 0,
    ri_child_system_time: u64 = 0,
    ri_child_pkg_idle_wkups: u64 = 0,
    ri_child_interrupt_wkups: u64 = 0,
    ri_child_pageins: u64 = 0,
    ri_child_elapsed_abstime: u64 = 0,
    ri_diskio_bytesread: u64 = 0,
    ri_diskio_byteswritten: u64 = 0,
    ri_cpu_time_qos_default: u64 = 0,
    ri_cpu_time_qos_maintenance: u64 = 0,
    ri_cpu_time_qos_background: u64 = 0,
    ri_cpu_time_qos_utility: u64 = 0,
    ri_cpu_time_qos_legacy: u64 = 0,
    ri_cpu_time_qos_user_initiated: u64 = 0,
    ri_cpu_time_qos_user_interactive: u64 = 0,
    ri_billed_system_time: u64 = 0,
    ri_serviced_system_time: u64 = 0,
    ri_logical_writes: u64 = 0,
    ri_lifetime_max_phys_footprint: u64 = 0,
    ri_instructions: u64 = 0,
    ri_cycles: u64 = 0,
    ri_billed_energy: u64 = 0,
    ri_serviced_energy: u64 = 0,
    ri_interval_max_phys_footprint: u64 = 0,
    ri_runnable_time: u64 = 0,
};

comptime {
    if (@sizeOf(RusageInfoV4) != 16 + 35 * 8) {
        @compileError("RusageInfoV4 size must match macOS <sys/resource.h> (296 bytes)");
    }
    if (@offsetOf(RusageInfoV4, "ri_phys_footprint") != 16 + 7 * 8) {
        @compileError("RusageInfoV4.ri_phys_footprint offset mismatch");
    }
    if (@offsetOf(RusageInfoV4, "ri_lifetime_max_phys_footprint") != 16 + 28 * 8) {
        @compileError("RusageInfoV4.ri_lifetime_max_phys_footprint offset mismatch");
    }
}

const RUSAGE_INFO_V4: c_int = 4;

extern "c" fn proc_pid_rusage(pid: std.c.pid_t, flavor: c_int, buffer: *anyopaque) c_int;

fn parseProcStatusKbLine(line: []const u8, prefix: []const u8) ?u64 {
    if (!std.mem.startsWith(u8, line, prefix)) return null;
    const rest = std.mem.trim(u8, line[prefix.len..], " \t\r");
    var it = std.mem.tokenizeAny(u8, rest, " \t");
    const num_s = it.next() orelse return null;
    const unit_s = it.next() orelse return null;
    if (!std.mem.eql(u8, unit_s, "kB")) return null;
    if (it.next() != null) return null;
    const kib = std.fmt.parseInt(u64, num_s, 10) catch return null;
    return std.math.mul(u64, kib, 1024) catch null;
}

/// Parse Linux `/proc/self/status` text for `VmRSS` (`current_bytes`) and `VmHWM` (`peak_bytes`).
pub fn parseProcStatusFootprint(text: []const u8) Footprint {
    var out: Footprint = .{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (out.current_bytes == null) {
            if (parseProcStatusKbLine(line, "VmRSS:")) |v| out.current_bytes = v;
        }
        if (out.peak_bytes == null) {
            if (parseProcStatusKbLine(line, "VmHWM:")) |v| out.peak_bytes = v;
        }
        if (out.current_bytes != null and out.peak_bytes != null) break;
    }
    return out;
}

fn readLinuxProcStatusFootprint() Footprint {
    var stack_buf: [16 * 1024]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
    const raw = fsopen.readAlloc(fba.allocator(), fsopen.CWD, "/proc/self/status", .{
        .source = .typed,
        .max_bytes = 8192,
    }) catch return .{};
    return parseProcStatusFootprint(raw);
}

/// Read the current process physical footprint and lifetime peak physical footprint.
/// On macOS uses `proc_pid_rusage(getpid(), RUSAGE_INFO_V4, ...)`.
/// On Linux reads `VmRSS` and `VmHWM` from `/proc/self/status`.
/// On other OSes returns nulls (formatted as `-`).
pub fn readFootprint() Footprint {
    if (builtin.os.tag == .macos) {
        var info: RusageInfoV4 = .{};
        const rc = proc_pid_rusage(std.c.getpid(), RUSAGE_INFO_V4, @ptrCast(&info));
        if (rc != 0) return .{};
        return .{
            .current_bytes = info.ri_phys_footprint,
            .peak_bytes = info.ri_lifetime_max_phys_footprint,
        };
    }
    if (builtin.os.tag == .linux) {
        return readLinuxProcStatusFootprint();
    }
    return .{};
}

/// Deep-copied engine `Stats` captured inside `Sink.event(.finished)` (zero allocation).
pub const CapturedStats = struct {
    present: bool = false,
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    spec_mode_buf: [MAX_SPEC_MODE_BYTES]u8 = @splat(0),
    spec_mode_len: u8 = 0,

    pub fn specMode(self: *const CapturedStats) []const u8 {
        if (!self.present or self.spec_mode_len == 0) return "none";
        return self.spec_mode_buf[0..self.spec_mode_len];
    }

    /// Copy fields present within `stats.size` from a host-owned `qe.Stats` copy into `CapturedStats`.
    pub fn capture(stats: qe.Stats) CapturedStats {
        if (stats.size < @offsetOf(qe.Stats, "size") + @sizeOf(u32)) return .{};

        var out: CapturedStats = .{ .present = true };
        if (stats.size >= @offsetOf(qe.Stats, "rounds") + @sizeOf(u64)) out.rounds = stats.rounds;
        if (stats.size >= @offsetOf(qe.Stats, "drafted") + @sizeOf(u64)) out.drafted = stats.drafted;
        if (stats.size >= @offsetOf(qe.Stats, "accepted") + @sizeOf(u64)) out.accepted = stats.accepted;
        if (stats.size >= @offsetOf(qe.Stats, "prefill_ns") + @sizeOf(u64)) out.prefill_ns = stats.prefill_ns;
        if (stats.size >= @offsetOf(qe.Stats, "decode_ns") + @sizeOf(u64)) out.decode_ns = stats.decode_ns;
        if (stats.size >= @offsetOf(qe.Stats, "spec_mode") + @sizeOf(@FieldType(qe.Stats, "spec_mode"))) {
            const raw = stats.specModeSlice();
            if (raw.len > 0) {
                const kept = sanitizeTokenValue(&out.spec_mode_buf, raw);
                out.spec_mode_len = @intCast(kept.len);
            }
        }
        return out;
    }
};

pub const Route = enum {
    chat,
    completions,
    bench,

    pub fn label(self: Route) []const u8 {
        return switch (self) {
            .chat => "chat",
            .completions => "completions",
            .bench => "bench",
        };
    }
};

pub const FinishKind = enum {
    stop,
    length,
    failed,
    cancelled,
    overflow,
    disconnected,

    pub fn label(self: FinishKind) []const u8 {
        return switch (self) {
            .stop => "stop",
            .length => "length",
            .failed => "failed",
            .cancelled => "cancelled",
            .overflow => "overflow",
            .disconnected => "disconnected",
        };
    }
};

pub const ColumnsInput = struct {
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    t_start_ns: i128,
    t_first_ns: ?i128,
    t_last_ns: ?i128,
    t_end_ns: i128,
    stats: CapturedStats,
    peak_bytes: ?u64,
};

pub const Columns = struct {
    ttft_s: ?f64,
    prefill_tok_s: ?f64,
    decode_tok_s: ?f64,
    wall_s: ?f64,
    hit_pct: ?f64,
    peak_bytes: ?u64,
};

/// Single-owner computation of the six standard columns.
pub fn computeColumns(in: ColumnsInput) Columns {
    const ttft_s: ?f64 = blk: {
        if (in.completion_tokens == 0) break :blk null;
        const tf = in.t_first_ns orelse break :blk null;
        if (tf < in.t_start_ns) break :blk null;
        break :blk @as(f64, @floatFromInt(tf - in.t_start_ns)) / 1_000_000_000.0;
    };

    const prefill_tok_s: ?f64 = blk: {
        if (in.cached_tokens > 0) break :blk null;
        const ttft = ttft_s orelse break :blk null;
        if (ttft <= 0.0) break :blk null;
        break :blk @as(f64, @floatFromInt(in.prompt_tokens)) / ttft;
    };

    const decode_tok_s: ?f64 = blk: {
        if (in.completion_tokens < 2) break :blk null;
        const tf = in.t_first_ns orelse break :blk null;
        const tl = in.t_last_ns orelse break :blk null;
        if (tl <= tf) break :blk null;
        const dt_s = @as(f64, @floatFromInt(tl - tf)) / 1_000_000_000.0;
        if (dt_s <= 0.0) break :blk null;
        break :blk @as(f64, @floatFromInt(in.completion_tokens - 1)) / dt_s;
    };

    const wall_s: ?f64 = blk: {
        const end_t = if (in.completion_tokens > 0) (in.t_last_ns orelse in.t_end_ns) else in.t_end_ns;
        if (end_t < in.t_start_ns) break :blk null;
        break :blk @as(f64, @floatFromInt(end_t - in.t_start_ns)) / 1_000_000_000.0;
    };

    const hit_pct: ?f64 = blk: {
        if (!in.stats.present or in.stats.drafted == 0) break :blk null;
        break :blk 100.0 * @as(f64, @floatFromInt(in.stats.accepted)) / @as(f64, @floatFromInt(in.stats.drafted));
    };

    return .{
        .ttft_s = ttft_s,
        .prefill_tok_s = prefill_tok_s,
        .decode_tok_s = decode_tok_s,
        .wall_s = wall_s,
        .hit_pct = hit_pct,
        .peak_bytes = in.peak_bytes,
    };
}

pub const StartupTiming = struct {
    device_ms: f64 = 0.0,
    recipe_ms: f64 = 0.0,
    model_ms: f64 = 0.0,
    tok_ms: f64 = 0.0,
    tpl_ms: f64 = 0.0,
    dlopen_ms: f64 = 0.0,
    open_ms: f64 = 0.0,
    sha_ms: f64 = 0.0,
    bind_ms: f64 = 0.0,
    ready_ms: f64 = 0.0,
};

pub const RequestTiming = struct {
    body_ms: f64 = 0.0,
    parse_ms: f64 = 0.0,
    template_ms: f64 = 0.0,
    tok_ms: f64 = 0.0,
    submit_ms: f64 = 0.0,
    engine_ttft_ms: ?f64 = null,
};

pub fn elapsedMsNs(start_ns: i128, end_ns: i128) f64 {
    if (end_ns <= start_ns) return 0.0;
    return @as(f64, @floatFromInt(end_ns - start_ns)) / 1_000_000.0;
}

pub const RequestRecord = struct {
    id: u64,
    route: Route,
    stream: bool,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    finish: FinishKind,
    t_start_ns: i128,
    t_first_ns: ?i128,
    t_last_ns: ?i128,
    t_end_ns: i128,
    stats: CapturedStats,
    peak_bytes: ?u64,
    running: u32 = 0,
    waiting: u32 = 0,
    timing: ?RequestTiming = null,
};

fn writeOptFloat2(w: *std.Io.Writer, v: ?f64) !void {
    if (v) |x| {
        try w.print("{d:.2}", .{x});
    } else {
        try w.writeByte('-');
    }
}

fn writeOptFloat1(w: *std.Io.Writer, v: ?f64) !void {
    if (v) |x| {
        try w.print("{d:.1}", .{x});
    } else {
        try w.writeByte('-');
    }
}

fn writeOptU64(w: *std.Io.Writer, v: ?u64) !void {
    if (v) |x| {
        try w.print("{d}", .{x});
    } else {
        try w.writeByte('-');
    }
}

/// Format one `qsrv: req ...` line (including trailing `\n`).
pub fn formatRequestLine(w: *std.Io.Writer, rec: RequestRecord) !void {
    const cols = computeColumns(.{
        .prompt_tokens = rec.prompt_tokens,
        .cached_tokens = rec.cached_tokens,
        .completion_tokens = rec.completion_tokens,
        .t_start_ns = rec.t_start_ns,
        .t_first_ns = rec.t_first_ns,
        .t_last_ns = rec.t_last_ns,
        .t_end_ns = rec.t_end_ns,
        .stats = rec.stats,
        .peak_bytes = rec.peak_bytes,
    });

    try w.print(
        "qsrv: req id={d} route={s} stream={d} prompt_tokens={d} cached_tokens={d} completion_tokens={d} finish={s} ttft_s=",
        .{
            rec.id,
            rec.route.label(),
            @as(u8, if (rec.stream) 1 else 0),
            rec.prompt_tokens,
            rec.cached_tokens,
            rec.completion_tokens,
            rec.finish.label(),
        },
    );
    try writeOptFloat2(w, cols.ttft_s);
    try w.writeAll(" prefill_tok_s=");
    try writeOptFloat1(w, cols.prefill_tok_s);
    try w.writeAll(" decode_tok_s=");
    try writeOptFloat2(w, cols.decode_tok_s);
    try w.writeAll(" wall_s=");
    try writeOptFloat2(w, cols.wall_s);
    try w.print(
        " spec_mode={s} rounds={d} drafted={d} accepted={d} hit_pct=",
        .{
            rec.stats.specMode(),
            if (rec.stats.present) rec.stats.rounds else 0,
            if (rec.stats.present) rec.stats.drafted else 0,
            if (rec.stats.present) rec.stats.accepted else 0,
        },
    );
    try writeOptFloat2(w, cols.hit_pct);
    try w.writeAll(" peak_bytes=");
    try writeOptU64(w, cols.peak_bytes);
    try w.print(" running={d} waiting={d}", .{ rec.running, rec.waiting });
    if (rec.timing) |tm| {
        const engine_ttft_ms: ?f64 = if (rec.completion_tokens == 0) null else tm.engine_ttft_ms;
        try w.print(
            " body_ms={d:.2} parse_ms={d:.2} template_ms={d:.2} tok_ms={d:.2} submit_ms={d:.2} engine_ttft_ms=",
            .{ tm.body_ms, tm.parse_ms, tm.template_ms, tm.tok_ms, tm.submit_ms },
        );
        try writeOptFloat2(w, engine_ttft_ms);
    }
    try w.writeByte('\n');
}

/// Resolve a sibling executable next to `argv0` (e.g. `qpk` beside `qsrv`) using `fsopen`,
/// falling back to the bare `exe_name` on `PATH` when no executable sibling exists.
pub fn findSiblingExeAlloc(
    allocator: std.mem.Allocator,
    argv0: ?[]const u8,
    exe_name: []const u8,
) std.mem.Allocator.Error![]u8 {
    if (argv0) |exe| {
        if (std.fs.path.dirname(exe)) |dir| {
            const sibling = try std.fs.path.join(allocator, &.{ dir, exe_name });
            {
                errdefer allocator.free(sibling);
                if (try fsopen.isExecutableFile(allocator, sibling)) return sibling;
            }
            allocator.free(sibling);
            // If argv0 is a symlink (e.g. Homebrew or solo symlink), also probe next to its real target.
            // Only canonicalize when argv0 contains a path separator (dirname != null); a bare name
            // like "qsrv" was resolved via PATH and must never resolve against the current directory.
            const real_opt: ?[]u8 = fsopen.canonicalPathOptional(allocator, exe) catch |err| switch (err) {
                fsopen.Error.OutOfMemory => return error.OutOfMemory,
                else => null,
            };
            if (real_opt) |real_exe| {
                defer allocator.free(real_exe);
                if (std.fs.path.dirname(real_exe)) |real_dir| {
                    const real_sibling = try std.fs.path.join(allocator, &.{ real_dir, exe_name });
                    {
                        errdefer allocator.free(real_sibling);
                        if (try fsopen.isExecutableFile(allocator, real_sibling)) return real_sibling;
                    }
                    allocator.free(real_sibling);
                }
            }
        }
    }
    return allocator.dupe(u8, exe_name);
}

pub const StartupInfo = struct {
    engine: []const u8,
    sha256_hex: ?[]const u8 = null,
    abi_version: u32,
    name: []const u8,
    version: []const u8,
    model_dir: []const u8,
    context_window: u32,
    max_concurrent: u32,
    max_concurrent_auto_requested: bool = false,
    max_connections: u32 = 0,
    request_memory_per_mb: ?u64 = null,
    request_memory_total_mb: ?u64 = null,
    request_memory_body_mb: ?u64 = null,
    caps: qe.Caps,
    load_s: f64,
    footprint_bytes: ?u64,
    tool_calls: ?[]const u8 = null,
    engine_says: []const u8 = "",
};

pub fn writeCapsList(w: *std.Io.Writer, caps: qe.Caps) !void {
    const Flag = struct { name: []const u8, on: bool };
    const flags = [_]Flag{
        .{ .name = "penalties", .on = caps.penalties },
        .{ .name = "logit_bias", .on = caps.logit_bias },
        .{ .name = "logprobs", .on = caps.logprobs },
        .{ .name = "grammar", .on = caps.grammar },
        .{ .name = "think_budget", .on = caps.think_budget },
        .{ .name = "tool_gate", .on = caps.tool_gate },
        .{ .name = "images", .on = caps.images },
        .{ .name = "video", .on = caps.video },
        .{ .name = "audio", .on = caps.audio },
        .{ .name = "embed", .on = caps.embed },
        .{ .name = "decide", .on = caps.decide },
        .{ .name = "owns_tokenizer", .on = caps.owns_tokenizer },
        .{ .name = "owns_template", .on = caps.owns_template },
        .{ .name = "batches", .on = caps.batches },
        .{ .name = "drafts", .on = caps.drafts },
        .{ .name = "prefix_cache", .on = caps.prefix_cache },
        .{ .name = "distributed", .on = caps.distributed },
        .{ .name = "prompt_logprobs", .on = caps.prompt_logprobs },
    };
    var count: usize = 0;
    for (flags) |f| {
        if (!f.on) continue;
        if (count > 0) try w.writeByte(',');
        try w.writeAll(f.name);
        count += 1;
    }
    if (count == 0) try w.writeAll("none");
}

/// Format the multi-line `qsrv: start ...` startup report (without the `listening=` ready line).
pub fn formatStartupReport(w: *std.Io.Writer, info: StartupInfo) !void {
    const sha = info.sha256_hex orelse "-";
    var engine_buf: [512]u8 = undefined;
    var name_buf: [128]u8 = undefined;
    var ver_buf: [128]u8 = undefined;
    var model_buf: [1024]u8 = undefined;

    const engine_tok = if (info.engine.len > 0) sanitizeTokenValue(&engine_buf, info.engine) else "-";
    const name_tok = if (info.name.len > 0) sanitizeTokenValue(&name_buf, info.name) else "-";
    const ver_tok = if (info.version.len > 0) sanitizeTokenValue(&ver_buf, info.version) else "-";
    const model_tok = if (info.model_dir.len > 0) sanitizeTokenValue(&model_buf, info.model_dir) else "-";

    try w.print(
        "qsrv: start engine={s} sha256={s} abi={d} name={s} version={s}\n",
        .{ engine_tok, sha, info.abi_version, name_tok, ver_tok },
    );
    try w.print(
        "qsrv: start model={s} context={d} max_concurrent={d} max_connections={d} caps=",
        .{ model_tok, info.context_window, info.max_concurrent, info.max_connections },
    );
    try writeCapsList(w, info.caps);
    try w.writeByte('\n');

    try w.print("qsrv: start load_s={d:.2} footprint_bytes=", .{info.load_s});
    try writeOptU64(w, info.footprint_bytes);
    try w.writeByte('\n');

    if (info.request_memory_per_mb) |per_mb| {
        if (info.request_memory_total_mb) |tot_mb| {
            const body_mb = info.request_memory_body_mb orelse (tot_mb / 2);
            try w.print(
                "qsrv: start request_memory={d}MiB/req total={d}MiB body={d}MiB\n",
                .{ per_mb, tot_mb, body_mb },
            );
        }
    }

    if (info.tool_calls) |tc_label| {
        try w.writeAll("qsrv: start tool_calls=");
        for (tc_label) |c| {
            try w.writeByte(if (c < ' ' or c == 0x7f) ' ' else c);
        }
        try w.writeByte('\n');
    }

    if (info.engine_says.len > 0) {
        var says_buf: [4096]u8 = undefined;
        const kept = copyTruncated(&says_buf, info.engine_says);
        try w.writeAll("qsrv: start engine_says=");
        for (kept) |c| {
            try w.writeByte(if (c < ' ' or c == 0x7f) ' ' else c);
        }
        try w.writeByte('\n');
    }

    if (info.max_concurrent_auto_requested and info.max_concurrent == 1) {
        try w.writeAll("qsrv: start note=max_concurrent=0 (auto): the engine runs 1\n");
    }
}

/// Format the `qsrv: start listening=<host>:<port>` ready line.
pub fn formatListeningLine(w: *std.Io.Writer, host: []const u8, port: u16) !void {
    var host_buf: [128]u8 = undefined;
    const host_tok = if (host.len > 0) sanitizeTokenValue(&host_buf, host) else "-";
    try w.print("qsrv: start listening={s}:{d}\n", .{ host_tok, port });
}

/// Format the `qsrv: start timing ...` breakdown line covering every host startup phase
/// from process start to `listening=`.
pub fn formatStartupTimingLine(w: *std.Io.Writer, tm: StartupTiming) !void {
    try w.print(
        "qsrv: start timing device_ms={d:.2} recipe_ms={d:.2} model_ms={d:.2} tok_ms={d:.2} tpl_ms={d:.2} dlopen_ms={d:.2} open_ms={d:.2} sha_ms={d:.2} bind_ms={d:.2} ready_ms={d:.2}\n",
        .{
            tm.device_ms,
            tm.recipe_ms,
            tm.model_ms,
            tm.tok_ms,
            tm.tpl_ms,
            tm.dlopen_ms,
            tm.open_ms,
            tm.sha_ms,
            tm.bind_ms,
            tm.ready_ms,
        },
    );
}

/// Stream-hash a binary/library file via `fsopen` into 64 lowercase hex digits.
pub fn hashBinaryFileSha256Hex(allocator: Allocator, path: []const u8) ?[64]u8 {
    var file = fsopen.openFile(allocator, fsopen.CWD, path, .{
        .source = .typed,
        .max_bytes = MAX_ENGINE_HASH_BYTES,
    }) catch return null;
    defer file.close();
    return fsopen.sha256StreamHex(&file) catch null;
}

/// Lines on their way to a sink's writer. One thread writes them, so a writer that blocks (nobody reads stderr) never
/// holds up the thread that logs. When the queue is full, lines are dropped, and the log says how many (#1969).
pub const LogQueue = struct {
    pub const MAX_LINES: usize = 256;
    pub const MAX_LINE_BYTES: usize = 1024;

    const Line = struct { len: usize = 0, bytes: [MAX_LINE_BYTES]u8 = undefined };

    io: std.Io,
    /// The writer of the sink. A copy, because the thread can outlive the sink.
    write_ctx: ?*anyopaque = null,
    write_fn: *const fn (ctx: ?*anyopaque, bytes: []const u8) void = LogSink.defaultStderrWrite,
    thread: std.Thread = undefined,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    lines: [MAX_LINES]Line = @splat(.{}),
    head: usize = 0,
    count: usize = 0,
    dropped: u64 = 0,
    closing: bool = false,
    ended: bool = false,

    /// Starts the thread and sends every later line of `sink` through this queue. The queue must outlive the thread,
    /// which runs on after `close` when the writer blocks.
    pub fn start(self: *LogQueue, sink: *LogSink) std.Thread.SpawnError!void {
        self.write_ctx = sink.write_ctx;
        self.write_fn = sink.write_fn;
        self.thread = try std.Thread.spawn(.{}, run, .{self});
        sink.queue = self;
    }

    /// Writes the lines that are left, but waits at most `timeout_ms` for them.
    pub fn close(self: *LogQueue, timeout_ms: i64) void {
        self.mu.lockUncancelable(self.io);
        self.closing = true;
        self.cond.broadcast(self.io);
        const deadline = std.Io.Clock.Timestamp.fromNow(self.io, .{ .raw = std.Io.Duration.fromMilliseconds(timeout_ms), .clock = .awake });
        while (!self.ended) {
            self.cond.waitTimeout(self.io, &self.mu, .{ .deadline = deadline }) catch break;
        }
        const ended = self.ended;
        self.mu.unlock(self.io);
        if (ended) self.thread.join() else self.thread.detach();
    }

    fn push(self: *LogQueue, bytes: []const u8) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.count == MAX_LINES) {
            self.dropped += 1;
            return;
        }
        const line = &self.lines[(self.head + self.count) % MAX_LINES];
        line.len = @min(bytes.len, MAX_LINE_BYTES);
        @memcpy(line.bytes[0..line.len], bytes[0..line.len]);
        if (line.len < bytes.len) @memcpy(line.bytes[MAX_LINE_BYTES - 2 ..], "~\n");
        self.count += 1;
        self.cond.broadcast(self.io);
    }

    fn run(self: *LogQueue) void {
        while (true) {
            self.mu.lockUncancelable(self.io);
            while (self.count == 0 and self.dropped == 0 and !self.closing) self.cond.waitUncancelable(self.io, &self.mu);
            if (self.count == 0 and self.dropped == 0) {
                self.ended = true;
                self.cond.broadcast(self.io);
                self.mu.unlock(self.io);
                return;
            }
            var line: Line = .{};
            if (self.count > 0) {
                line = self.lines[self.head];
                self.head = (self.head + 1) % MAX_LINES;
                self.count -= 1;
            }
            const dropped = self.dropped;
            self.dropped = 0;
            self.mu.unlock(self.io);

            if (line.len > 0) self.write_fn(self.write_ctx, line.bytes[0..line.len]);
            if (dropped > 0) {
                var buf: [96]u8 = undefined;
                const note = std.fmt.bufPrint(&buf, "qsrv: {d} log lines were dropped because the log was not read in time\n", .{dropped}) catch unreachable;
                self.write_fn(self.write_ctx, note);
            }
        }
    }
};

/// Default minimum interval between logged refusal lines (`429` / `503`).
pub const DEFAULT_REFUSAL_LOG_INTERVAL_NS: i128 = 10 * std.time.ns_per_s;

/// Thread-safe, single-write diagnostic line sink (defaults to `STDERR_FILENO`).
pub const LogSink = struct {
    mu: std.Io.Mutex = .init,
    write_ctx: ?*anyopaque = null,
    write_fn: *const fn (ctx: ?*anyopaque, bytes: []const u8) void = defaultStderrWrite,
    /// Set by `LogQueue.start`. Without a queue, a line is written by the thread that logs it.
    queue: ?*LogQueue = null,
    refusal_interval_ns: i128 = DEFAULT_REFUSAL_LOG_INTERVAL_NS,
    refusal_mu: std.Io.Mutex = .init,
    last_refusal_log_ns: ?i128 = null,
    suppressed_refusals: u64 = 0,

    pub fn stderr() LogSink {
        return .{};
    }

    /// Silent sink for unit tests that are not asserting stderr output (production default is `stderr()`).
    pub fn discard() LogSink {
        return .{ .write_fn = noopWrite };
    }

    fn noopWrite(_: ?*anyopaque, _: []const u8) void {}

    pub fn writeAllLocked(self: *LogSink, io: std.Io, bytes: []const u8) void {
        if (self.queue) |queue| return queue.push(bytes);
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.write_fn(self.write_ctx, bytes);
    }

    /// Logs one line `qsrv: <text>` about the server itself.
    pub fn writeNote(self: *LogSink, io: std.Io, comptime fmt: []const u8, args: anytype) void {
        var buf: [512]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        const bytes = if (w.print("qsrv: " ++ fmt ++ "\n", args))
            w.buffered()
        else |_|
            finishTruncated(&buf, w.buffered().len);
        self.writeAllLocked(io, bytes);
    }

    fn finishTruncated(buf: []u8, written_len: usize) []const u8 {
        if (buf.len < 2) return buf[0..0];
        const keep = @min(written_len, buf.len - 2);
        buf[keep] = '~';
        buf[keep + 1] = '\n';
        return buf[0 .. keep + 2];
    }

    pub fn writeRequestLine(self: *LogSink, io: std.Io, rec: RequestRecord) void {
        var buf: [1024]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        const bytes = if (formatRequestLine(&w, rec))
            w.buffered()
        else |_|
            finishTruncated(&buf, w.buffered().len);
        self.writeAllLocked(io, bytes);
    }

    /// Emit a rate-limited diagnostic line when a request is refused (`429` or `503`).
    /// At most one line is emitted per `refusal_interval_ns`; suppressed refusals are counted
    /// and reported on the next emitted line. `host.status()` is queried only when a line is
    /// actually emitted, so suppressed floods do not call into the engine.
    pub fn writeRefusal(self: *LogSink, io: std.Io, now_ns: i128, status_code: u16, code: []const u8, host: anytype) void {
        self.refusal_mu.lockUncancelable(io);
        if (self.last_refusal_log_ns) |last| {
            if (now_ns >= last and now_ns - last < self.refusal_interval_ns) {
                self.suppressed_refusals += 1;
                self.refusal_mu.unlock(io);
                return;
            }
        }
        const suppressed = self.suppressed_refusals;
        self.suppressed_refusals = 0;
        self.last_refusal_log_ns = now_ns;
        self.refusal_mu.unlock(io);

        const st: qe.Status = host.status();
        var buf: [512]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        const ok = blk: {
            if (suppressed > 0) {
                w.print(
                    "qsrv: refused status={d} code={s} running={d} waiting={d} suppressed={d}\n",
                    .{ status_code, code, st.running, st.waiting, suppressed },
                ) catch break :blk false;
            } else {
                w.print(
                    "qsrv: refused status={d} code={s} running={d} waiting={d}\n",
                    .{ status_code, code, st.running, st.waiting },
                ) catch break :blk false;
            }
            break :blk true;
        };
        const bytes = if (ok) w.buffered() else finishTruncated(&buf, w.buffered().len);
        self.writeAllLocked(io, bytes);
    }

    pub fn writeStartupReport(self: *LogSink, io: std.Io, info: StartupInfo) void {
        var buf: [8192]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        const bytes = if (formatStartupReport(&w, info))
            w.buffered()
        else |_|
            finishTruncated(&buf, w.buffered().len);
        self.writeAllLocked(io, bytes);
    }

    pub fn writeListeningLine(self: *LogSink, io: std.Io, host: []const u8, port: u16) void {
        var buf: [256]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        const bytes = if (formatListeningLine(&w, host, port))
            w.buffered()
        else |_|
            finishTruncated(&buf, w.buffered().len);
        self.writeAllLocked(io, bytes);
    }

    pub fn writeStartupTimingLine(self: *LogSink, io: std.Io, tm: StartupTiming) void {
        var buf: [512]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        const bytes = if (formatStartupTimingLine(&w, tm))
            w.buffered()
        else |_|
            finishTruncated(&buf, w.buffered().len);
        self.writeAllLocked(io, bytes);
    }

    fn defaultStderrWrite(_: ?*anyopaque, bytes: []const u8) void {
        var off: usize = 0;
        while (off < bytes.len) {
            const rc = std.c.write(std.posix.STDERR_FILENO, bytes.ptr + off, bytes.len - off);
            if (rc > 0) {
                off += @intCast(rc);
                continue;
            }
            if (rc == 0) break;
            if (std.posix.errno(rc) == .INTR) continue;
            break;
        }
    }
};
