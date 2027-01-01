// SPDX-License-Identifier: Apache-2.0

//! One `qsrv bench` run, ported from the shared harness's run1: a fresh `qsrv` server child, one request.
//!
//! 1. The empty-box wait (bench_box.zig), then start the child (this same executable, with the bench's server flags,
//!    `--served-model-name qsrv --host 127.0.0.1 --port 0`, its own HOME) and read its stdout and stderr from pipes.
//! 2. Readiness, as run1 decides it: `GET /health` until its body is `{"status":"ok"}`, at most 400 polls, each
//!    limited to 2 s, 3 s apart, and a server that exits stops the run. The port comes from the child's
//!    `qsrv: start listening=` line (the child binds port 0).
//! 3. Measured runs only: the cool gate (bench_cool.zig).
//! 4. Send the request and time it on the client (bench_stream.zig); every read takes what has arrived, so each event
//!    is timed when it comes. The request gives up after 7200 s without a byte, as the harness's client does.
//! 5. Stop the child (SIGTERM; SIGKILL after 60 s) and read its last `qsrv: req` line.
//!
//! What follows a run is the harness's split (abba over run1): `stop` where run1 exits nonzero (the server did not
//! come up or died, a failed request, a reply that is not an event stream, no `qsrv: req` line, cached tokens, the
//! drafted-tokens rule of llm-test-infra #54, a cool gate that did not run); `invalid` where run1 marks the run "no"
//! and the cell goes on (the reply rule, the VALID_REQUIRE / VALID_FORBID log-line rule).

const std = @import("std");
const builtin = @import("builtin");
const qe = @import("quickengine");
const qpl = @import("quickpack_lookup");
const qsyaml = @import("qsyaml");
const bench_stream = @import("bench_stream.zig");
const bench_cool = @import("bench_cool.zig");
const bench_box = @import("bench_box.zig");
const bench_regex = @import("bench_regex.zig");

const Allocator = std.mem.Allocator;

pub const COOL_TARGET_C: f64 = 40;
pub const COOL_MAX_WAIT_S: f64 = 900;
pub const COOL_INTERVAL_S: f64 = 10;
pub const GUARD_INTERVAL_MS: i64 = 2000;
pub const MEM_INTERVAL_MS: i64 = 5000;
pub const GIB_F64: f64 = 1073741824.0;
pub const MEM_FREE_MIN_WARN_GIB: f64 = 5.0;
pub const MLX_COLD_JUMP_WARN_GIB: f64 = 20.0;
pub const MLX_PROMPT_DIP_WARN_GIB: f64 = 50.0;
pub const MEM_TSV_HEADER = "time\tphase\tused_gb\ttarget_gb\tfree_gb\tinactive_gb\tcompressor_gb\tswap_gb\tpageouts\tmlx_gb\tphysical_gb\tfile_gb\twired_gb\n";

/// run1's limits. Tests shorten them.
pub const Timing = struct {
    health_polls: u32 = 400,
    health_sleep_ms: i64 = 3000,
    health_poll_ms: i64 = 2000,
    request_idle_ms: i64 = 7_200_000,
    stop_wait_ms: i64 = 60_000,
    /// Memory timeline interval (run1's `MEM`, default 5 s). 0 disables the background sampler (unit tests).
    mem_interval_ms: i64 = MEM_INTERVAL_MS,
    /// For tests: gets the phase of the run when it changes.
    phase: ?*std.atomic.Value(MemPhase) = null,
    /// For tests: gets the phase of each row after the memory sampler has written it.
    mem_row: ?*std.atomic.Value(MemPhase) = null,
};

pub const ReqLine = struct {
    cached_tokens: ?u64 = null,
    prompt_tokens: ?u64 = null,
    completion_tokens: ?u64 = null,
    rounds: ?u64 = null,
    drafted: ?u64 = null,
    accepted: ?u64 = null,
    peak_bytes: ?u64 = null,
    /// A slice of the log the line was read from.
    spec_mode: ?[]const u8 = null,
};

/// Parses the last `qsrv: req ` line of a server log (the harness's parse_run.py qsrv branch: `key=value` words, a
/// number only when every character is a digit).
pub fn parseLastReqLine(log: []const u8) ?ReqLine {
    var last: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, log, '\n');
    while (it.next()) |l| {
        if (std.mem.startsWith(u8, l, "qsrv: req ")) last = l;
    }
    const line = last orelse return null;
    var out: ReqLine = .{};
    var kv_it = std.mem.tokenizeAny(u8, line["qsrv: req ".len..], " \t\r");
    while (kv_it.next()) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
        const k = kv[0..eq];
        const v = kv[eq + 1 ..];
        const num: ?u64 = if (v.len > 0 and allDigits(v)) std.fmt.parseInt(u64, v, 10) catch null else null;
        if (std.mem.eql(u8, k, "cached_tokens")) out.cached_tokens = num;
        if (std.mem.eql(u8, k, "prompt_tokens")) out.prompt_tokens = num;
        if (std.mem.eql(u8, k, "completion_tokens")) out.completion_tokens = num;
        if (std.mem.eql(u8, k, "rounds")) out.rounds = num;
        if (std.mem.eql(u8, k, "drafted")) out.drafted = num;
        if (std.mem.eql(u8, k, "accepted")) out.accepted = num;
        if (std.mem.eql(u8, k, "peak_bytes")) out.peak_bytes = num;
        if (std.mem.eql(u8, k, "spec_mode")) out.spec_mode = v;
    }
    return out;
}

fn allDigits(s: []const u8) bool {
    for (s) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

/// The harness's hit rate: accepted / drafted, in %, when the server drafted.
pub fn hitPct(r: ReqLine) ?f64 {
    const d = r.drafted orelse return null;
    const a = r.accepted orelse return null;
    if (d == 0) return null;
    return 100.0 * @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(d));
}

/// parse_run.py's request-line rules: a run without them stops the cell.
pub fn reqLineWhy(req: ReqLine, buf: []u8) ?[]const u8 {
    const c = req.cached_tokens orelse return "the 'qsrv: req' line has no numeric cached_tokens";
    if (c != 0) return std.fmt.bufPrint(buf, "the cache served {d} prompt tokens (must be 0)", .{c}) catch "the cache served prompt tokens (must be 0)";
    return null;
}

/// The request line must say how many tokens the server drafted (llm-test-infra #54: drafted tokens decide whether a
/// run drafted, not rounds). Whether it should have drafted is the arm's declaration, checked as log-line rules
/// (`drafterPatterns`); a line without a numeric `drafted=` cannot be judged and stops the cell, as sweep.sh does.
pub fn draftedLineWhy(req: ReqLine) ?[]const u8 {
    if (req.drafted == null) return "the 'qsrv: req' line has no numeric drafted=";
    return null;
}

/// What the arm declares about drafting (the lane's arm.env Q4_DRAFTER): none by default. `speculative` is the builtin
/// engine, which does not say what kind of drafter its model has.
pub const Drafter = enum { none, mtp, dflash2, speculative };

/// arm.env's two #54 rules for a declared drafter, as log-line patterns: with none, a request line other than
/// "spec_mode=none rounds=N drafted=0 " is forbidden; with a drafter, a request line with that spec_mode and at least
/// one drafted token is required. A run that breaks them is marked "no" (the standard cell's VALID rules).
pub fn drafterPatterns(d: Drafter) struct { require: ?[]const u8, forbid: ?[]const u8 } {
    return switch (d) {
        .none => .{ .require = null, .forbid = "^qsrv: req (?!.* spec_mode=none rounds=[0-9]+ drafted=0 )" },
        .mtp => .{ .require = draftedPattern("mtp"), .forbid = null },
        .dflash2 => .{ .require = draftedPattern("dflash2"), .forbid = null },
        .speculative => .{ .require = draftedPattern(qe.runtime.SPEC_MODE), .forbid = null },
    };
}

fn draftedPattern(comptime spec_mode: []const u8) []const u8 {
    return "^qsrv: req .* spec_mode=" ++ spec_mode ++ " rounds=[0-9]+ drafted=[1-9]";
}

/// outcome.log_lines_why: every required pattern matches some log line and no forbidden pattern matches any.
pub fn logLinesWhy(gpa: Allocator, log: []const u8, require: []const Pattern, forbid: []const Pattern) !?[]u8 {
    for (require) |p| {
        var hit = false;
        var it = std.mem.splitScalar(u8, log, '\n');
        while (it.next()) |raw| {
            if (try p.re.search(gpa, std.mem.trimEnd(u8, raw, "\r"))) {
                hit = true;
                break;
            }
        }
        if (!hit) return try std.fmt.allocPrint(gpa, "the server log has no line matching the required '{s}'", .{p.source});
    }
    for (forbid) |p| {
        var it = std.mem.splitScalar(u8, log, '\n');
        while (it.next()) |raw| {
            const line = std.mem.trimEnd(u8, raw, "\r");
            if (try p.re.search(gpa, line)) {
                const shown = std.mem.trim(u8, line, " \t\r");
                return try std.fmt.allocPrint(gpa, "the server log has a forbidden line ('{s}'): {s}", .{ p.source, shown[0..@min(shown.len, 160)] });
            }
        }
    }
    return null;
}

pub const Pattern = struct {
    source: []const u8,
    re: bench_regex.Regex,
};

/// The port of the `qsrv: start listening=<host>:<port>` line, once the log has it.
pub fn parseListenPort(log: []const u8) ?u16 {
    const key = "qsrv: start listening=";
    const at = std.mem.indexOf(u8, log, key) orelse return null;
    const rest = log[at + key.len ..];
    const eol = std.mem.indexOfScalar(u8, rest, '\n') orelse return null;
    const hostport = std.mem.trim(u8, rest[0..eol], "\r ");
    const colon = std.mem.lastIndexOfScalar(u8, hostport, ':') orelse return null;
    return std.fmt.parseInt(u16, hostport[colon + 1 ..], 10) catch null;
}

/// outcome.health_ok: the /health body is a JSON object whose "status" is "ok". Anything else is not ready.
pub fn healthBodyOk(gpa: Allocator, body: []const u8) bool {
    const parsed = qsyaml.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const s = parsed.value.object.get("status") orelse return false;
    return s == .string and std.mem.eql(u8, s.string, "ok");
}

pub const MemPhase = enum(u8) {
    load = 0,
    prompt = 1,
    decode = 2,
    end = 3,
};

fn round3(v: f64) f64 {
    return @round(v * 1000.0) / 1000.0;
}

fn gbToGib3(gb: f64) f64 {
    return round3(gb * 1e9 / GIB_F64);
}

/// Summary of `memory.tsv` over the request (`prompt` and `decode` rows), matching the harness's `parse_run.py`.
pub const MemSummary = struct {
    free_min_gb: ?f64 = null,
    free_min_gib: ?f64 = null,
    pageouts: ?i64 = null,
    physical_max_gb: ?f64 = null,
    physical_max_gib: ?f64 = null,
    mlx_prompt_start_gb: ?f64 = null,
    mlx_prompt_start_gib: ?f64 = null,
    mlx_prompt_min_gb: ?f64 = null,
    mlx_prompt_min_gib: ?f64 = null,
    mlx_decode_max_gb: ?f64 = null,
    mlx_decode_max_gib: ?f64 = null,
    mlx_cold_jump_gb: ?f64 = null,
    mlx_cold_jump_gib: ?f64 = null,
    mlx_prompt_dip_gb: ?f64 = null,
    mlx_prompt_dip_gib: ?f64 = null,

    /// Free-RAM / pageout distrust rule (`abba_summary.py`): any nonzero pageouts or free RAM below 5 GiB during the request.
    pub fn freeRamDistrusted(self: MemSummary) bool {
        if (self.pageouts) |po| if (po != 0) return true;
        const fmin = self.free_min_gib orelse self.free_min_gb;
        if (fmin) |fg| if (fg < MEM_FREE_MIN_WARN_GIB) return true;
        return false;
    }

    /// Model-memory cold jump rule (`abba_summary.py`): GPU memory jumped >= 20 GiB during the prompt (weights not resident at load).
    pub fn mlxColdJumpDistrusted(self: MemSummary) bool {
        const jump = self.mlx_cold_jump_gib orelse self.mlx_cold_jump_gb;
        return if (jump) |j| j >= MLX_COLD_JUMP_WARN_GIB else false;
    }

    /// Model-memory prompt dip rule (`abba_summary.py`): GPU memory dipped >= 50 GiB during the prompt (residency churn),
    /// checked only when `mlxColdJumpDistrusted` does not fire (matching `abba_summary.py`'s `elif`).
    pub fn mlxPromptDipDistrusted(self: MemSummary) bool {
        if (self.mlxColdJumpDistrusted()) return false;
        const dip = self.mlx_prompt_dip_gib orelse self.mlx_prompt_dip_gb;
        return if (dip) |d| d >= MLX_PROMPT_DIP_WARN_GIB else false;
    }

    pub fn distrusted(self: MemSummary) bool {
        return self.freeRamDistrusted() or self.mlxColdJumpDistrusted() or self.mlxPromptDipDistrusted();
    }
};

pub fn formatMemRow(buf: []u8, time_hms: []const u8, phase: MemPhase, s: bench_box.MemSample) ![]const u8 {
    return std.fmt.bufPrint(
        buf,
        "{s}\t{s}\t{d:.3}\t\t{d:.3}\t{d:.3}\t{d:.3}\t{d:.3}\t{d}\t{d:.3}\t{d:.3}\t{d:.3}\t{d:.3}\n",
        .{
            time_hms,
            @tagName(phase),
            s.used_gb,
            s.free_gb,
            s.inactive_gb,
            s.compressor_gb,
            s.swap_gb,
            s.pageouts,
            s.mlx_gb,
            s.physical_gb,
            s.file_gb,
            s.wired_gb,
        },
    );
}

/// Parses `memory.tsv` over `prompt` and `decode` rows (after the last `warm` row, if any), matching `parse_run.py`'s
/// `free_min_gb`/`free_min_gib`, `pageouts`, `physical_max_gb`/`physical_max_gib`, `mlx_cold_jump_*`, and `mlx_prompt_dip_*`.
pub fn summarizeMemoryTsv(tsv: []const u8) MemSummary {
    var lines = std.mem.splitScalar(u8, tsv, '\n');
    const header_raw = lines.next() orelse return .{};
    const header = std.mem.trimEnd(u8, header_raw, "\r");
    if (header.len == 0) return .{};

    var n_cols: usize = 0;
    var phase_col: ?usize = null;
    var free_col: ?usize = null;
    var pageouts_col: ?usize = null;
    var mlx_col: ?usize = null;
    var physical_col: ?usize = null;
    var h_it = std.mem.splitScalar(u8, header, '\t');
    while (h_it.next()) |col| : (n_cols += 1) {
        if (std.mem.eql(u8, col, "phase")) phase_col = n_cols;
        if (std.mem.eql(u8, col, "free_gb")) free_col = n_cols;
        if (std.mem.eql(u8, col, "pageouts")) pageouts_col = n_cols;
        if (std.mem.eql(u8, col, "mlx_gb")) mlx_col = n_cols;
        if (std.mem.eql(u8, col, "physical_gb")) physical_col = n_cols;
    }
    const p_idx = phase_col orelse return .{};
    const f_idx = free_col orelse return .{};
    const po_idx = pageouts_col orelse return .{};

    var fields: [16][]const u8 = undefined;
    if (n_cols == 0 or n_cols > fields.len) return .{};

    var out: MemSummary = .{};
    var p_count: usize = 0;
    var p_start: f64 = 0;
    var p_min: f64 = 0;
    var p_max: f64 = 0;
    var d_count: usize = 0;
    var d_max_decode: f64 = 0;
    var mlx_bad = false;

    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len == 0) continue;
        var c: usize = 0;
        var it = std.mem.splitScalar(u8, line, '\t');
        while (it.next()) |f| {
            if (c >= fields.len) break;
            fields[c] = f;
            c += 1;
        }
        if (c != n_cols) continue;
        const ph = fields[p_idx];
        if (std.mem.eql(u8, ph, "warm")) {
            // Matching parse_run.py: only rows after the last `warm` row count for the measured request.
            out = .{};
            p_count = 0;
            d_count = 0;
            mlx_bad = false;
            continue;
        }
        const is_prompt = std.mem.eql(u8, ph, "prompt");
        const is_decode = std.mem.eql(u8, ph, "decode");
        if (!is_prompt and !is_decode) continue;
        const fg = std.fmt.parseFloat(f64, fields[f_idx]) catch continue;
        const po = std.fmt.parseInt(i64, fields[po_idx], 10) catch continue;
        out.free_min_gb = if (out.free_min_gb) |cur| @min(cur, fg) else fg;
        out.pageouts = po;
        if (physical_col) |phys_idx| {
            if (std.fmt.parseFloat(f64, fields[phys_idx]) catch null) |pg| {
                out.physical_max_gb = if (out.physical_max_gb) |cur| @max(cur, pg) else pg;
            }
        }
        if (mlx_col) |m_idx| {
            const raw_m = fields[m_idx];
            if (raw_m.len > 0 and !mlx_bad) {
                if (std.fmt.parseFloat(f64, raw_m)) |mv| {
                    if (std.math.isFinite(mv)) {
                        if (is_prompt) {
                            if (p_count == 0) {
                                p_start = mv;
                                p_min = mv;
                                p_max = mv;
                            } else {
                                p_min = @min(p_min, mv);
                                p_max = @max(p_max, mv);
                            }
                            p_count += 1;
                        } else {
                            d_max_decode = if (d_count == 0) mv else @max(d_max_decode, mv);
                            d_count += 1;
                        }
                    }
                } else |_| {
                    mlx_bad = true;
                }
            }
        }
    }
    if (out.free_min_gb) |fg| out.free_min_gib = gbToGib3(fg);
    if (out.physical_max_gb) |pg| out.physical_max_gib = gbToGib3(pg);
    if (!mlx_bad and p_count > 0 and (d_count > 0 or p_count >= 2)) {
        const d_max = if (d_count > 0) d_max_decode else p_max;
        const jump_gb = round3(d_max - p_start);
        const dip_gb = round3(d_max - p_min);
        out.mlx_prompt_start_gb = p_start;
        out.mlx_prompt_start_gib = gbToGib3(p_start);
        out.mlx_prompt_min_gb = p_min;
        out.mlx_prompt_min_gib = gbToGib3(p_min);
        out.mlx_decode_max_gb = d_max;
        out.mlx_decode_max_gib = gbToGib3(d_max);
        out.mlx_cold_jump_gb = jump_gb;
        out.mlx_cold_jump_gib = gbToGib3(jump_gb);
        out.mlx_prompt_dip_gb = dip_gb;
        out.mlx_prompt_dip_gib = gbToGib3(dip_gb);
    }
    return out;
}

pub const Measured = struct {
    result: bench_stream.Result,
    req: ReqLine,
    load_s: f64,
};

pub const RunOutcome = struct {
    /// The cell stops here: run1 would have exited nonzero.
    stop: ?[]u8 = null,
    /// The run is marked "no" and the cell goes on.
    invalid: ?[]u8 = null,
    measured: ?Measured = null,
    cool: ?bench_cool.GateResult = null,
    mem_summary: MemSummary = .{},
    memory_tsv: ?[]u8 = null,
    log: []u8 = &.{},

    pub fn deinit(self: *RunOutcome, gpa: Allocator) void {
        if (self.stop) |w| gpa.free(w);
        if (self.invalid) |w| gpa.free(w);
        if (self.memory_tsv) |t| gpa.free(t);
        gpa.free(self.log);
    }
};

const LogSink = struct {
    gpa: Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    buf: std.ArrayList(u8) = .empty,
    open_pipes: u8 = 0,

    fn append(self: *LogSink, bytes: []const u8) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.buf.appendSlice(self.gpa, bytes) catch {};
    }

    fn snapshot(self: *LogSink, gpa: Allocator) ![]u8 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return gpa.dupe(u8, self.buf.items);
    }

    /// Both of the child's pipes reached their end: the child has exited.
    fn isClosed(self: *LogSink) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.open_pipes == 0;
    }
};

/// Takes what has arrived: one underlying read, the bytes it brought (maybe none). Null at the end of the stream or on
/// a read error.
fn readArrived(r: *std.Io.Reader) ?[]const u8 {
    r.fillMore() catch return null;
    const b = r.buffered();
    r.toss(b.len);
    return b;
}

/// Owns `file`: reads it to its end into the sink, then closes it.
fn drainPipe(io: std.Io, file: std.Io.File, sink: *LogSink) void {
    var rbuf: [4096]u8 = undefined;
    var r = file.reader(io, &rbuf);
    while (readArrived(&r.interface)) |b| sink.append(b);
    file.close(io);
    sink.mu.lockUncancelable(io);
    sink.open_pipes -= 1;
    sink.mu.unlock(io);
}

/// Shuts a socket down at its deadline, which ends any blocked read on it. `bump` moves the deadline on.
const Watchdog = struct {
    io: std.Io,
    stream: std.Io.net.Stream,
    window_ns: u64,
    deadline_ns: std.atomic.Value(u64),
    /// Setting it shuts the socket down before the deadline.
    cancel: ?*const std.atomic.Value(bool) = null,
    done: std.atomic.Value(bool) = .init(false),
    fired: std.atomic.Value(bool) = .init(false),

    fn init(io: std.Io, stream: std.Io.net.Stream, window_ms: i64) Watchdog {
        const w: u64 = @intCast(window_ms * std.time.ns_per_ms);
        return .{ .io = io, .stream = stream, .window_ns = w, .deadline_ns = .init(nowNs(io) + w) };
    }

    fn bump(self: *Watchdog) void {
        self.deadline_ns.store(nowNs(self.io) + self.window_ns, .release);
    }

    fn run(self: *Watchdog) void {
        while (!self.done.load(.acquire)) {
            if (nowNs(self.io) >= self.deadline_ns.load(.acquire) or isSet(self.cancel)) {
                self.fired.store(true, .release);
                self.stream.shutdown(self.io, .both) catch {};
                return;
            }
            sleepMs(self.io, 20);
        }
    }
};

/// The memory timeline sampler (run1's `mem()`, default `MEM=5` s): every `interval_ms` while the server lives,
/// samples `sysctl -n vm.swapusage`, `vm_stat`, and `ioreg -r -d 1 -w 0 -c IOAccelerator` and appends a TSV row.
const MemSampler = struct {
    const MAX_TSV_BYTES: usize = 4 << 20;

    io: std.Io,
    gpa: Allocator,
    sink: *LogSink,
    phase: *std.atomic.Value(MemPhase),
    interval_ms: i64,
    last_row: ?*std.atomic.Value(MemPhase),
    done: std.atomic.Value(bool) = .init(false),
    tsv: std.ArrayList(u8) = .empty,

    fn formatUtcHms(io: std.Io, buf: *[8]u8) []const u8 {
        const secs: i64 = std.Io.Clock.real.now(io).toSeconds();
        const sod: u64 = @intCast(@mod(secs, 86400));
        const hh: u64 = sod / 3600;
        const mm: u64 = (sod % 3600) / 60;
        const ss: u64 = sod % 60;
        return std.fmt.bufPrint(buf, "{d:0>2}:{d:0>2}:{d:0>2}", .{ hh, mm, ss }) catch "00:00:00";
    }

    fn run(self: *MemSampler) void {
        self.tsv.appendSlice(self.gpa, MEM_TSV_HEADER) catch {};
        const po0 = bench_box.samplePageouts(self.io, self.gpa);
        while (!self.done.load(.acquire) and !self.sink.isClosed()) {
            const ph = self.phase.load(.acquire);
            const s = bench_box.sampleMem(self.io, self.gpa, po0);
            var tbuf: [8]u8 = undefined;
            const hms = formatUtcHms(self.io, &tbuf);
            var rbuf: [256]u8 = undefined;
            if (formatMemRow(&rbuf, hms, ph, s)) |row| {
                if (self.tsv.items.len + row.len <= MAX_TSV_BYTES) {
                    if (self.tsv.appendSlice(self.gpa, row)) |_| {
                        if (self.last_row) |r| r.store(ph, .release);
                    } else |_| {}
                }
            } else |_| {}
            var waited: i64 = 0;
            while (waited < self.interval_ms and !self.done.load(.acquire) and !self.sink.isClosed()) {
                const step = @min(@as(i64, 100), self.interval_ms - waited);
                sleepMs(self.io, step);
                waited += step;
            }
        }
    }
};

/// The memory guard (run1's `guard`, GUARD_GIB): every 2 s while the server lives, the box's used memory; past the
/// limit, or with no reading, a GUARD line in the server log and SIGTERM to the server.
const Guard = struct {
    io: std.Io,
    gpa: Allocator,
    sink: *LogSink,
    pid: std.posix.pid_t,
    limit_gib: u64,
    done: std.atomic.Value(bool) = .init(false),

    fn run(self: *Guard) void {
        while (!self.done.load(.acquire) and !self.sink.isClosed()) {
            var line_buf: [160]u8 = undefined;
            const used = bench_box.usedGib(self.io, self.gpa);
            const line: ?[]const u8 = if (used) |u|
                (if (u > self.limit_gib) std.fmt.bufPrint(&line_buf, "GUARD: box used {d} GiB > {d} GiB: stopping the server\n", .{ u, self.limit_gib }) catch "GUARD: stopping the server\n" else null)
            else
                "GUARD: vm_stat gave no reading: the memory guard is blind, stopping the server\n";
            if (line) |l| {
                self.sink.append(l);
                std.posix.kill(self.pid, .TERM) catch {};
                return;
            }
            var waited: i64 = 0;
            while (waited < GUARD_INTERVAL_MS and !self.done.load(.acquire)) : (waited += 100) sleepMs(self.io, 100);
        }
    }
};

fn fail(gpa: Allocator, comptime fmt: []const u8, args: anytype) ![]u8 {
    return std.fmt.allocPrint(gpa, fmt, args);
}

fn isSet(flag: ?*const std.atomic.Value(bool)) bool {
    return if (flag) |f| f.load(.acquire) else false;
}

fn nowNs(io: std.Io) u64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

fn sleepMs(io: std.Io, ms: i64) void {
    io.sleep(std.Io.Duration.fromMilliseconds(ms), .awake) catch {};
}

pub const RunSpec = struct {
    /// argv[0] is this executable; the rest are the server flags.
    server_argv: []const []const u8,
    body: []const u8,
    measured: bool,
    /// The server's HOME (the run's folder), set as run1 does: `env HOME=<dir> <server>`. Null: the bench's own HOME.
    home: ?[]const u8 = null,
    /// The folder of the user's own packages, for a server with another HOME. Null: as in the bench's environment.
    quickpack_home: ?[]const u8 = null,
    cool_gate: bool = true,
    box_wait: bool = true,
    guard_gib: ?u64 = null,
    /// The log-line rules, the arm's declared drafter's (drafterPatterns) among them.
    valid_require: []const Pattern = &.{},
    valid_forbid: []const Pattern = &.{},
    timing: Timing = .{},
};

const Running = struct {
    child: std.process.Child,
    sink: *LogSink,
    threads: [2]std.Thread,
    mem: ?*MemSampler = null,
    mem_thread: ?std.Thread = null,
    guard: ?*Guard = null,
    guard_thread: ?std.Thread = null,
    /// finishRun has stopped the child and joined the threads.
    finished: bool = false,

    /// On an error of the bench's own (out of memory) before finishRun: kill the child, join every thread.
    fn abandon(self: *Running, io: std.Io) void {
        if (self.finished) return;
        if (self.mem) |m| m.done.store(true, .release);
        if (self.guard) |g| g.done.store(true, .release);
        self.child.kill(io);
        for (self.threads) |th| th.join();
        if (self.mem_thread) |mt| mt.join();
        if (self.guard_thread) |gt| gt.join();
        self.finished = true;
    }

    /// SIGTERM, at most `stop_wait_ms` for the child to close its pipes, then SIGKILL; then reap it and join the
    /// threads.
    fn stop(self: *Running, io: std.Io, stop_wait_ms: i64) void {
        if (self.mem) |m| m.done.store(true, .release);
        if (self.guard) |g| g.done.store(true, .release);
        if (self.child.id) |pid| std.posix.kill(pid, .TERM) catch {};
        var waited: i64 = 0;
        while (!self.sink.isClosed() and waited < stop_wait_ms) : (waited += 50) sleepMs(io, 50);
        if (!self.sink.isClosed()) {
            if (self.child.id) |pid| std.posix.kill(pid, .KILL) catch {};
        }
        _ = self.child.wait(io) catch {};
        for (self.threads) |th| th.join();
        if (self.mem_thread) |mt| mt.join();
        if (self.guard_thread) |gt| gt.join();
        self.finished = true;
    }
};

const Started = union(enum) {
    ok: Running,
    /// Why there is no child.
    failed: []u8,
};

/// Starts the server child `argv` and the two threads that read its log into `sink`.
fn startChild(io: std.Io, gpa: Allocator, argv: []const []const u8, sink: *LogSink) !Started {
    var child = std.process.spawn(io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    }) catch |err| return .{ .failed = try fail(gpa, "could not start the server ({s})", .{@errorName(err)}) };
    // The drain threads own the pipes, so that waiting for the child does not close them under a read.
    const pipes = [2]std.Io.File{ child.stdout.?, child.stderr.? };
    child.stdout = null;
    child.stderr = null;
    sink.open_pipes = 2;
    var run: Running = .{ .child = child, .sink = sink, .threads = undefined };
    var started: usize = 0;
    while (started < 2) : (started += 1) {
        run.threads[started] = std.Thread.spawn(.{}, drainPipe, .{ io, pipes[started], sink }) catch |err| {
            var k = started;
            while (k < 2) : (k += 1) pipes[k].close(io);
            sink.mu.lockUncancelable(io);
            sink.open_pipes -= @intCast(2 - started);
            sink.mu.unlock(io);
            run.child.kill(io);
            for (run.threads[0..started]) |t| t.join();
            return .{ .failed = try fail(gpa, "could not read the server log ({s})", .{@errorName(err)}) };
        };
    }
    return .{ .ok = run };
}

const Ready = union(enum) {
    port: u16,
    /// Why the server is not ready.
    failed: []u8,
};

/// Readiness: the listening line, then /health, all within run1's budget counted from the spawn.
fn waitReady(io: std.Io, gpa: Allocator, sink: *LogSink, t: Timing, t_spawn: u64, mem_phase: ?*std.atomic.Value(MemPhase), cancel: ?*const std.atomic.Value(bool)) !Ready {
    const budget_ns: u64 = @as(u64, t.health_polls) * @as(u64, @intCast(t.health_sleep_ms + t.health_poll_ms)) * std.time.ns_per_ms;
    var port: ?u16 = null;
    var polls: u32 = 0;
    var next_poll: u64 = 0;
    while (true) {
        if (isSet(cancel)) return .{ .failed = try fail(gpa, "interrupted", .{}) };
        if (port == null) {
            const snap = try sink.snapshot(gpa);
            defer gpa.free(snap);
            port = parseListenPort(snap);
            if (port != null) if (mem_phase) |mp| mp.store(.prompt, .release);
        }
        const now = nowNs(io);
        if (port) |p| {
            if (now >= next_poll) {
                polls += 1;
                if (healthOk(io, gpa, p, t.health_poll_ms)) return .{ .port = p };
                if (polls >= t.health_polls) return .{ .failed = try fail(gpa, "/health never answered ok ({d} polls)", .{polls}) };
                next_poll = nowNs(io) + @as(u64, @intCast(t.health_sleep_ms)) * std.time.ns_per_ms;
            }
        }
        if (now - t_spawn > budget_ns) return .{ .failed = if (port == null)
            try fail(gpa, "the server logged no 'qsrv: start listening=' line", .{})
        else
            try fail(gpa, "/health never answered ok ({d} polls)", .{polls}) };
        if (sink.isClosed()) return .{ .failed = try fail(gpa, "server died", .{}) };
        sleepMs(io, 100);
    }
}

/// The server flags that every child gets: its fixed model name and a free loopback port.
const CHILD_FLAGS = [_][]const u8{ "--served-model-name", bench_stream.SERVED_MODEL, "--host", "127.0.0.1", "--port", "0" };

/// A ready qsrv child for a caller that sends its own requests (`qsrv kl-eval`).
pub const Server = struct {
    run: Running,
    port: u16,
    timing: Timing,
    cancel: *const std.atomic.Value(bool),

    pub const Failure = struct { why: []u8, log: []u8 };
    pub const Start = union(enum) { ok: Server, failed: Failure };

    /// `argv` is the executable and its flags, without the flags of `CHILD_FLAGS`. Setting `cancel` ends the start and
    /// every request.
    pub fn start(io: std.Io, gpa: Allocator, argv: []const []const u8, timing: Timing, cancel: *const std.atomic.Value(bool)) !Start {
        const full = try std.mem.concat(gpa, []const u8, &.{ argv, &CHILD_FLAGS });
        defer gpa.free(full);
        const sink = try gpa.create(LogSink);
        sink.* = .{ .gpa = gpa, .io = io };
        errdefer freeSink(sink);
        const t_spawn = nowNs(io);
        var run = switch (try startChild(io, gpa, full, sink)) {
            .ok => |r| r,
            .failed => |why| {
                freeSink(sink);
                return .{ .failed = .{ .why = why, .log = &.{} } };
            },
        };
        errdefer run.abandon(io);
        switch (try waitReady(io, gpa, sink, timing, t_spawn, null, cancel)) {
            .port => |p| return .{ .ok = .{ .run = run, .port = p, .timing = timing, .cancel = cancel } },
            .failed => |why| {
                errdefer gpa.free(why);
                run.stop(io, timing.stop_wait_ms);
                const log = try sink.snapshot(gpa);
                freeSink(sink);
                return .{ .failed = .{ .why = why, .log = log } };
            },
        }
    }

    pub fn post(self: *const Server, io: std.Io, gpa: Allocator, path: []const u8, body: []const u8) Exchange {
        return exchange(io, gpa, self.port, "POST", path, body, self.timing.request_idle_ms, self.cancel);
    }

    /// Stops the child and returns its whole log.
    pub fn stop(self: *Server, io: std.Io, gpa: Allocator) ![]u8 {
        self.run.stop(io, self.timing.stop_wait_ms);
        defer freeSink(self.run.sink);
        return self.run.sink.snapshot(gpa);
    }

    fn freeSink(sink: *LogSink) void {
        const gpa = sink.gpa;
        sink.buf.deinit(gpa);
        gpa.destroy(sink);
    }
};

test "error-path: startChild, waitReady, Server.start, Server.stop" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    // The log of a child that has written a line and exited.
    var ended: LogSink = .{ .gpa = std.testing.allocator, .io = io };
    defer ended.buf.deinit(std.testing.allocator);
    ended.append("starting\n");
    _ = try qsgate.run(struct {
        const missing = [_][]const u8{"/nonexistent/qsrv"};
        const never: std.atomic.Value(bool) = .init(false);

        fn go(a: Allocator, sink: *LogSink) !void {
            switch (try startChild(std.testing.io, a, &missing, sink)) {
                .ok => return error.TestUnexpectedResult,
                .failed => |why| a.free(why),
            }
            switch (try waitReady(std.testing.io, a, sink, .{}, nowNs(std.testing.io), null, &never)) {
                .port => return error.TestUnexpectedResult,
                .failed => |why| a.free(why),
            }
            switch (try Server.start(std.testing.io, a, &missing, .{}, &never)) {
                .ok => return error.TestUnexpectedResult,
                .failed => |f| {
                    a.free(f.why);
                    a.free(f.log);
                },
            }
        }
    }.go, .{&ended});

    // The child's log threads allocate at any time, so the child gets an allocator that does not fail.
    _ = try qsgate.run(struct {
        const never: std.atomic.Value(bool) = .init(false);

        fn go(a: Allocator) !void {
            const steady = std.testing.allocator;
            const sink = try steady.create(LogSink);
            sink.* = .{ .gpa = steady, .io = std.testing.io };
            sink.append("starting\n");
            const run = switch (try startChild(std.testing.io, steady, &.{ "/bin/sh", "-c", "exec sleep 60" }, sink)) {
                .ok => |r| r,
                .failed => return error.TestUnexpectedResult,
            };
            var server: Server = .{ .run = run, .port = 0, .timing = .{ .stop_wait_ms = 5000 }, .cancel = &never };
            const log = try Server.stop(&server, std.testing.io, a);
            defer a.free(log);
            try std.testing.expectEqualStrings("starting\n", log);
        }
    }.go, .{});
}

/// Runs one fresh server and one request. A run that stops the cell or does not count is `stop` / `invalid`, not an
/// error; errors are the bench's own (out of memory).
pub fn runOne(io: std.Io, gpa: Allocator, spec: RunSpec, progress: anytype) !RunOutcome {
    var out: RunOutcome = .{};
    errdefer out.deinit(gpa);

    // 1. The empty-box wait, then the server.
    if (spec.box_wait) {
        progress.state("waiting for an empty box");
        const self_pid: i32 = @intCast(std.c.getpid());
        if (bench_box.emptyBoxWait(io, gpa, self_pid) catch |err| try fail(gpa, "the empty-box check could not run ({s})", .{@errorName(err)})) |why| {
            out.stop = why;
            return out;
        }
    }

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(gpa);
    var words: [3]?[]u8 = @splat(null);
    defer for (words) |word| if (word) |w| gpa.free(w);
    if (spec.home != null or spec.quickpack_home != null) words[0] = try gpa.dupe(u8, "/usr/bin/env");
    if (spec.home) |h| words[1] = try std.fmt.allocPrint(gpa, qpl.HOME_VAR ++ "={s}", .{h});
    if (spec.quickpack_home) |h| words[2] = try std.fmt.allocPrint(gpa, qpl.QUICKPACK_HOME_VAR ++ "={s}", .{h});
    for (words) |word| if (word) |w| try argv.append(gpa, w);
    try argv.appendSlice(gpa, spec.server_argv);
    try argv.appendSlice(gpa, &CHILD_FLAGS);

    const sink = try gpa.create(LogSink);
    defer gpa.destroy(sink);
    sink.* = .{ .gpa = gpa, .io = io };
    defer sink.buf.deinit(gpa);

    const t_spawn = nowNs(io);
    var run = switch (try startChild(io, gpa, argv.items, sink)) {
        .ok => |r| r,
        .failed => |why| {
            out.stop = why;
            return out;
        },
    };
    const t = spec.timing;
    var own_phase: std.atomic.Value(MemPhase) = .init(.load);
    const mem_phase = t.phase orelse &own_phase;
    mem_phase.store(.load, .release);
    defer if (run.mem) |m| {
        m.tsv.deinit(gpa);
        gpa.destroy(m);
    };
    defer if (run.guard) |g| gpa.destroy(g);
    errdefer run.abandon(io);
    if (builtin.os.tag == .macos and t.mem_interval_ms > 0) {
        const m = try gpa.create(MemSampler);
        m.* = .{ .io = io, .gpa = gpa, .sink = sink, .phase = mem_phase, .interval_ms = t.mem_interval_ms, .last_row = t.mem_row };
        run.mem = m;
        run.mem_thread = std.Thread.spawn(.{}, MemSampler.run, .{m}) catch |err| {
            out.stop = try fail(gpa, "the memory timeline sampler could not start ({s})", .{@errorName(err)});
            return finishRun(io, gpa, &run, t, out);
        };
    }
    if (spec.guard_gib) |limit| {
        const g = try gpa.create(Guard);
        g.* = .{ .io = io, .gpa = gpa, .sink = sink, .pid = run.child.id.?, .limit_gib = limit };
        run.guard = g;
        run.guard_thread = std.Thread.spawn(.{}, Guard.run, .{g}) catch |err| {
            // A guard that was asked for and is not there: the run does not go on without it.
            out.stop = try fail(gpa, "the memory guard could not start ({s})", .{@errorName(err)});
            return finishRun(io, gpa, &run, t, out);
        };
    }

    // 2. Readiness.
    progress.state("waiting for /health");
    const port = switch (try waitReady(io, gpa, sink, t, t_spawn, mem_phase, null)) {
        .port => |p| p,
        .failed => |why| {
            out.stop = why;
            return finishRun(io, gpa, &run, t, out);
        },
    };
    const load_s = @as(f64, @floatFromInt(nowNs(io) - t_spawn)) / 1e9;

    // 3. Cool gate (measured runs).
    if (spec.measured and spec.cool_gate) {
        progress.state("cooling to 40 C");
        const g = bench_cool.gate(io, COOL_TARGET_C, COOL_MAX_WAIT_S, COOL_INTERVAL_S) catch {
            out.stop = try fail(gpa, "the cool gate did not run: no temperature reader on this system", .{});
            return finishRun(io, gpa, &run, t, out);
        };
        out.cool = g;
        if (g.outcome == .noread) {
            out.stop = try fail(gpa, "the cool gate did not run: no sensor gave a reading", .{});
            return finishRun(io, gpa, &run, t, out);
        }
    }

    // 4. The request.
    progress.state("measuring");
    var stream = bench_stream.Stream.init(gpa, 0);
    defer stream.deinit();
    const sent = sendChat(io, gpa, port, spec.body, &stream, t.request_idle_ms, mem_phase);
    mem_phase.store(.end, .release);
    // Wall time ends with the stream's last byte, as the harness's client stops its clock when the stream ends.
    const t_end = stream.last_byte_ns orelse nowNs(io);
    var why_buf: [400]u8 = undefined;
    switch (sent) {
        .ok => {},
        .failed => |e| {
            out.stop = try fail(gpa, "the request failed ({s})", .{e});
            return finishRun(io, gpa, &run, t, out);
        },
        .http_status => {
            const w = stream.error_message orelse "an HTTP status other than 200";
            out.stop = try fail(gpa, "the request failed ({s})", .{w});
            return finishRun(io, gpa, &run, t, out);
        },
    }
    if (stream.bad_event) |e| {
        out.stop = try fail(gpa, "the request failed (an event that is not JSON: {s})", .{e});
        return finishRun(io, gpa, &run, t, out);
    }
    if (stream.why(&why_buf)) |w| out.invalid = try gpa.dupe(u8, w);
    const result = stream.finish(t_end);

    // 5. Stop the server, then read its request line.
    var finished = try finishRun(io, gpa, &run, t, out);
    out = .{}; // `finished` owns the reasons now
    errdefer finished.deinit(gpa);
    const req = parseLastReqLine(finished.log) orelse {
        finished.stop = try fail(gpa, "the server log has no 'qsrv: req' line", .{});
        return finished;
    };
    if (reqLineWhy(req, &why_buf)) |w| {
        finished.stop = try gpa.dupe(u8, w);
        return finished;
    }
    if (draftedLineWhy(req)) |w| {
        finished.stop = try gpa.dupe(u8, w);
        return finished;
    }
    if (finished.invalid == null) {
        finished.invalid = logLinesWhy(gpa, finished.log, spec.valid_require, spec.valid_forbid) catch |err| switch (err) {
            error.TooSlow => try fail(gpa, "a declared log pattern is too slow for a log line", .{}),
            else => |e| return e,
        };
    }
    finished.measured = .{ .result = result, .req = req, .load_s = load_s };
    return finished;
}

/// Stops the child and takes its memory timeline and its log.
fn finishRun(io: std.Io, gpa: Allocator, run: *Running, t: Timing, out: RunOutcome) !RunOutcome {
    var o = out;
    run.stop(io, t.stop_wait_ms);
    if (run.mem) |m| {
        if (m.tsv.items.len > 0) {
            o.mem_summary = summarizeMemoryTsv(m.tsv.items);
            o.memory_tsv = try m.tsv.toOwnedSlice(gpa);
        }
    }
    o.log = try run.sink.snapshot(gpa);
    return o;
}

/// One /health poll, limited to `limit_ms` (curl -m 2): ready when the body is `{"status":"ok"}`, whatever the status.
fn healthOk(io: std.Io, gpa: Allocator, port: u16, limit_ms: i64) bool {
    switch (exchange(io, gpa, port, "GET", "/health", null, limit_ms, null)) {
        .ok => |reply| {
            defer gpa.free(reply.body);
            return healthBodyOk(gpa, reply.body);
        },
        .failed => return false,
    }
}

pub const Exchange = union(enum) {
    /// The caller frees `body`.
    ok: struct { status: u16, body: []u8 },
    failed: []const u8,
};

const MAX_REPLY_BYTES: usize = 64 << 20;

/// One request on a connection of its own and its whole reply. It fails after `limit_ms`, or once `cancel` is set.
fn exchange(io: std.Io, gpa: Allocator, port: u16, method: []const u8, path: []const u8, body: ?[]const u8, limit_ms: i64, cancel: ?*const std.atomic.Value(bool)) Exchange {
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
    // No connect timeout: Zig 0.17.1's threaded Io panics on one, and a loopback connect completes or fails at once.
    // The watchdog limits the exchange from here on.
    const s = addr.connect(io, .{ .mode = .stream }) catch |e| return .{ .failed = @errorName(e) };
    defer s.close(io);
    var wd = Watchdog.init(io, s, limit_ms);
    wd.cancel = cancel;
    const wt = std.Thread.spawn(.{}, Watchdog.run, .{&wd}) catch |e| return .{ .failed = @errorName(e) };
    defer {
        wd.done.store(true, .release);
        wt.join();
    }
    var wbuf: [4096]u8 = undefined;
    var w = s.writer(io, &wbuf);
    w.interface.print("{s} {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\n", .{ method, path, port }) catch |e| return .{ .failed = @errorName(e) };
    if (body) |b| w.interface.print("Content-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ b.len, b }) catch |e| return .{ .failed = @errorName(e) } else w.interface.writeAll("\r\n") catch |e| return .{ .failed = @errorName(e) };
    w.interface.flush() catch |e| return .{ .failed = @errorName(e) };

    var rbuf: [16384]u8 = undefined;
    var r = s.reader(io, &rbuf);
    var all: std.ArrayList(u8) = .empty;
    defer all.deinit(gpa);
    while (readArrived(&r.interface)) |b| {
        if (all.items.len + b.len > MAX_REPLY_BYTES) return .{ .failed = "a reply that is too long" };
        all.appendSlice(gpa, b) catch return .{ .failed = "OutOfMemory" };
    }
    if (isSet(cancel)) return .{ .failed = "interrupted" };
    if (wd.fired.load(.acquire)) return .{ .failed = "no reply within the request's time limit" };
    const sep = std.mem.indexOf(u8, all.items, "\r\n\r\n") orelse return .{ .failed = "the server closed the connection before its response headers" };
    const hdrs = all.items[0..sep];
    if (hdrs.len < 12 or !std.mem.startsWith(u8, hdrs, "HTTP/1.")) return .{ .failed = "a malformed status line" };
    const status = std.fmt.parseInt(u16, hdrs[9..12], 10) catch return .{ .failed = "a malformed status line" };
    const raw = all.items[sep + 4 ..];
    const decoded = gpa.alloc(u8, raw.len) catch return .{ .failed = "OutOfMemory" };
    defer gpa.free(decoded);
    var dec: ChunkedDecoder = .{ .chunked = containsIgnoreCase(hdrs, "transfer-encoding: chunked") };
    const step = dec.decode(raw, decoded) catch return .{ .failed = "a malformed chunked body" };
    const owned = gpa.dupe(u8, decoded[0..step.produced]) catch return .{ .failed = "OutOfMemory" };
    return .{ .ok = .{ .status = status, .body = owned } };
}

pub const SendResult = union(enum) {
    ok,
    /// Status line and body in `stream.error_message`.
    http_status,
    failed: []const u8,
};

/// Sends the chat request and feeds the decoded event stream into `stream`, with arrival times relative to the
/// moment the request is sent. `idle_ms` without a byte ends it (the harness's client: urllib timeout=7200).
fn sendChat(io: std.Io, gpa: Allocator, port: u16, body: []const u8, stream: *bench_stream.Stream, idle_ms: i64, mem_phase: ?*std.atomic.Value(MemPhase)) SendResult {
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
    const s = addr.connect(io, .{ .mode = .stream }) catch |e| return .{ .failed = @errorName(e) };
    defer s.close(io);
    var wd = Watchdog.init(io, s, idle_ms);
    const wt = std.Thread.spawn(.{}, Watchdog.run, .{&wd}) catch |e| return .{ .failed = @errorName(e) };
    defer {
        wd.done.store(true, .release);
        wt.join();
    }
    var wbuf: [4096]u8 = undefined;
    var w = s.writer(io, &wbuf);
    const t0 = nowNs(io);
    stream.t0_ns = t0;
    w.interface.print(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n",
        .{ port, body.len },
    ) catch |e| return .{ .failed = @errorName(e) };
    w.interface.writeAll(body) catch |e| return .{ .failed = @errorName(e) };
    w.interface.flush() catch |e| return .{ .failed = @errorName(e) };

    var rbuf: [16384]u8 = undefined;
    var r = s.reader(io, &rbuf);
    var dec: ChunkedDecoder = .{};
    var head: std.ArrayList(u8) = .empty;
    defer head.deinit(gpa);
    var status_ok = false;
    var err_body: std.ArrayList(u8) = .empty;
    defer err_body.deinit(gpa);
    var in_body = false;
    var marked_decode = false;
    var out_buf: [16384]u8 = undefined;
    while (!stream.done) {
        const arrived = readArrived(&r.interface) orelse break;
        const now = nowNs(io);
        if (arrived.len > 0) stream.last_byte_ns = now;
        wd.bump();
        var chunk = arrived;
        if (!in_body) {
            head.appendSlice(gpa, chunk) catch return .{ .failed = "OutOfMemory" };
            const sep = std.mem.indexOf(u8, head.items, "\r\n\r\n") orelse continue;
            const hdrs = head.items[0..sep];
            status_ok = std.mem.startsWith(u8, hdrs, "HTTP/1.1 200") or std.mem.startsWith(u8, hdrs, "HTTP/1.0 200");
            dec.chunked = containsIgnoreCase(hdrs, "transfer-encoding: chunked");
            in_body = true;
            chunk = head.items[sep + 4 ..];
        }
        var off: usize = 0;
        while (off < chunk.len) {
            const step = dec.decode(chunk[off..], &out_buf) catch return .{ .failed = "a malformed chunked body" };
            off += step.consumed;
            if (status_ok) {
                stream.feed(out_buf[0..step.produced], now) catch return .{ .failed = "OutOfMemory" };
                if (!marked_decode and stream.first_ns != null) {
                    marked_decode = true;
                    if (mem_phase) |mp| mp.store(.decode, .release);
                }
            } else if (err_body.items.len < 2000) {
                err_body.appendSlice(gpa, out_buf[0..@min(step.produced, 2000 - err_body.items.len)]) catch {};
            }
            if (step.consumed == 0 and step.produced == 0) break;
        }
    }
    if (wd.fired.load(.acquire)) return .{ .failed = "no byte within the request's time limit" };
    if (!in_body) return .{ .failed = "the server closed the connection before its response headers" };
    if (!status_ok) {
        const hdrs = head.items[0 .. std.mem.indexOf(u8, head.items, "\r\n\r\n") orelse head.items.len];
        const eol = std.mem.indexOf(u8, hdrs, "\r\n") orelse hdrs.len;
        const text = std.mem.trim(u8, err_body.items, " \r\n");
        stream.error_message = std.fmt.allocPrint(gpa, "{s}: {s}", .{ hdrs[0..eol], text }) catch null;
        return .http_status;
    }
    return .ok;
}

fn containsIgnoreCase(hay: []const u8, needle: []const u8) bool {
    if (needle.len > hay.len) return false;
    var i: usize = 0;
    while (i + needle.len <= hay.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(hay[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Incremental HTTP/1.1 chunked-transfer decoder (identity when `chunked` is false).
pub const ChunkedDecoder = struct {
    chunked: bool = false,
    state: enum { size, size_ext, size_lf, data, data_cr, data_lf, trailer, done } = .size,
    remaining: usize = 0,

    pub const Step = struct { consumed: usize, produced: usize };

    pub fn decode(self: *ChunkedDecoder, in: []const u8, out: []u8) error{BadChunk}!Step {
        if (!self.chunked) {
            const n = @min(in.len, out.len);
            @memcpy(out[0..n], in[0..n]);
            return .{ .consumed = n, .produced = n };
        }
        var i: usize = 0;
        var o: usize = 0;
        while (i < in.len and o < out.len) {
            const b = in[i];
            switch (self.state) {
                .size => {
                    if (std.fmt.charToDigit(b, 16)) |d| {
                        const m = std.math.mul(usize, self.remaining, 16) catch return error.BadChunk;
                        self.remaining = std.math.add(usize, m, d) catch return error.BadChunk;
                    } else |_| {
                        self.state = if (b == '\r') .size_lf else .size_ext;
                    }
                    i += 1;
                },
                .size_ext => {
                    if (b == '\r') self.state = .size_lf;
                    i += 1;
                },
                .size_lf => {
                    i += 1;
                    self.state = if (self.remaining == 0) .trailer else .data;
                },
                .data => {
                    const n = @min(self.remaining, in.len - i, out.len - o);
                    @memcpy(out[o .. o + n], in[i .. i + n]);
                    i += n;
                    o += n;
                    self.remaining -= n;
                    if (self.remaining == 0) self.state = .data_cr;
                },
                .data_cr => {
                    i += 1;
                    self.state = .data_lf;
                },
                .data_lf => {
                    i += 1;
                    self.state = .size;
                },
                .trailer, .done => {
                    i = in.len;
                    self.state = .done;
                },
            }
        }
        return .{ .consumed = i, .produced = o };
    }
};
