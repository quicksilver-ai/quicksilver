// SPDX-License-Identifier: Apache-2.0

//! Round-width economics, timing ladder, acceptance estimation, and MTP depth bounds for `quickdraft`.
//!
//! Pure-data, clock-free port of `mlx-serve` `sdk/spec/rounds.zig` + `mtp_depth_bounds.zig`:
//! - A model's round latencies are captured once at startup in a `RoundLadder` (via `Timing`,
//!   or parsed deterministically via fail-closed `parseFixedLadder` for replay tests).
//! - A request's acceptance is counted from its own verified rounds (`RoundAcceptance`,
//!   `CopyStats`, `Calibration`) with idle fade on plain steps (no sticky disable).
//! - `RoundController` chooses `.plain`, `.copy(k)`, or `.draft(k)` maximizing expected tokens/ms
//!   with a 2% `ROW_TIE` preference for cheaper row counts (`draft_tie` sets it for `.draft`).
//! - `DepthBounds` enforces explicit `[min, max]` / pinned MTP draft-depth limits without any
//!   process-global mutable state.

const std = @import("std");

/// Anchor token `t1` plus up to 15 drafts.
pub const MAX_ROWS: u32 = 16;
pub const MAX_DRAFTS: u32 = MAX_ROWS - 1;

/// Round ms by verify rows; index = rows (`1..=16`), index `0` unused.
pub const Costs = [MAX_ROWS + 1]f32;

pub const Choice = struct {
    /// Rows to verify, `t1` included (`1` = a plain round).
    rows: u32,
    /// Expected tokens the round emits.
    tokens: f32,
    /// Cost of `rows` in ms.
    ms: f32,

    pub fn rate(c: Choice) f32 {
        return c.tokens / c.ms;
    }
};

/// A row count within this fraction of the best rate loses to the cheaper one.
pub const ROW_TIE: f32 = 0.02;

pub const LadderParseError = error{
    InvalidFormat,
    InvalidNumber,
    NonPositiveValue,
    InvalidCount,
};

/// The row count with the best expected tokens per ms. `p[k]` is the conditional probability
/// that draft `k` is accepted given drafts `0..k-1` were; `costs` are the round's ms by rows.
pub fn chooseRows(p: []const f32, costs: *const Costs) Choice {
    return chooseRowsTie(p, costs, ROW_TIE);
}

/// `chooseRows` with its own tie: the fewest rows within `tie` of the best rate (`0` = the best rate itself).
pub fn chooseRowsTie(p: []const f32, costs: *const Costs, tie: f32) Choice {
    const n: usize = @min(p.len, MAX_DRAFTS);
    var tokens: [MAX_ROWS + 1]f32 = undefined;
    tokens[1] = 1;
    var alive: f32 = 1;
    for (p[0..n], 0..) |pk, k| {
        alive *= if (pk >= 0) @min(pk, 1) else 0; // NaN -> 0
        tokens[k + 2] = tokens[k + 1] + alive;
    }
    var best: f32 = 0;
    for (1..n + 2) |r| best = @max(best, tokens[r] / costs[r]);
    for (1..n + 2) |r| {
        if (tokens[r] / costs[r] >= best * (1 - tie)) {
            return .{ .rows = @intCast(r), .tokens = tokens[r], .ms = costs[r] };
        }
    }
    return .{ .rows = 1, .tokens = 1, .ms = costs[1] };
}

/// Online confidence calibration in 12 bins over `-log10(1 - conf)` pulled toward a logistic
/// prior (or the drafter's own probability head when `head == true`).
pub const Calibration = struct {
    const BINS = 12;
    const PER_UNIT: f32 = 4;
    const PRIOR_WEIGHT: f32 = 3;
    const KEEP: f32 = 0.97;

    hit: [BINS]f32 = @splat(0),
    seen: [BINS]f32 = @splat(0),
    head: bool = false,

    fn axis(conf: f32) f32 {
        if (!std.math.isFinite(conf)) return 0;
        return -std.math.log10(@max(1 - std.math.clamp(conf, 0, 1), 1e-3));
    }

    fn bin(conf: f32) usize {
        return @min(BINS - 1, @as(usize, @intFromFloat(axis(conf) * PER_UNIT)));
    }

    fn prior(self: *const Calibration, conf: f32) f32 {
        if (self.head) return if (std.math.isFinite(conf)) std.math.clamp(conf, 0, 1) else 0;
        return 1 / (1 + @exp(-(-1.15 + 1.58 * axis(conf))));
    }

    pub fn probability(self: *const Calibration, conf: f32) f32 {
        const b = bin(conf);
        return (self.hit[b] + PRIOR_WEIGHT * self.prior(conf)) / (self.seen[b] + PRIOR_WEIGHT);
    }

    pub fn observe(self: *Calibration, conf: f32, accepted: bool) void {
        const b = bin(conf);
        self.hit[b] = self.hit[b] * KEEP + @as(f32, if (accepted) 1 else 0);
        self.seen[b] = self.seen[b] * KEEP + 1;
    }
};

/// How often a copied continuation survives verify, split into weak (`< STRONG`) and strong (`>= STRONG`).
pub const CopyStats = struct {
    pub const STRONG: u32 = 16;
    const PRIOR = [2]f32{ 0.7, 0.9 };
    const PRIOR_WEIGHT: f32 = 3;
    const KEEP: f32 = 0.95;

    hit: [2]f32 = .{ PRIOR[0] * PRIOR_WEIGHT, PRIOR[1] * PRIOR_WEIGHT },
    tries: [2]f32 = .{ PRIOR_WEIGHT, PRIOR_WEIGHT },

    fn class(suffix: u32) usize {
        return @intFromBool(suffix >= STRONG);
    }

    pub fn probability(self: *const CopyStats, suffix: u32) f32 {
        const c = class(suffix);
        return self.hit[c] / self.tries[c];
    }

    /// Observe a copy round that verified `drafts` copied tokens and accepted `accepted`.
    pub fn observe(self: *CopyStats, suffix: u32, drafts: u32, accepted: u32) void {
        const c = class(suffix);
        self.hit[c] = self.hit[c] * KEEP + @as(f32, @floatFromInt(accepted));
        self.tries[c] = self.tries[c] * KEEP + @as(f32, @floatFromInt(@min(accepted + 1, drafts)));
    }
};

/// Best copy round width for a copy `len` tokens long with `suffix` agreement under `costs`.
pub fn copyChoice(copy: *const CopyStats, suffix: u32, len: usize, costs: *const Costs) Choice {
    var p: [MAX_DRAFTS]f32 = undefined;
    const n = @min(len, MAX_DRAFTS);
    @memset(p[0..n], copy.probability(suffix));
    return chooseRows(p[0..n], costs);
}

/// Conditional per-position draft acceptance estimator with hierarchical shrinkage to `overall()`
/// and `prior`, plus exponential idle fade on plain steps (no sticky disable).
pub const RoundAcceptance = struct {
    pub const SAMPLED: f32 = 0.7;
    pub const GREEDY: f32 = 0.9;
    const PRIOR_WEIGHT: f32 = 6;
    const PLACE_WEIGHT: f32 = 4;
    const KEEP: f32 = 0.95;
    const ROUND_KEEP: f32 = 0.9;
    const IDLE_KEEP: f32 = 0.9;

    prior: f32,
    hit: [MAX_DRAFTS]f32 = @splat(0),
    tries: [MAX_DRAFTS]f32 = @splat(0),
    all_hit: f32 = 0,
    all_tries: f32 = 0,

    pub fn overall(self: *const RoundAcceptance) f32 {
        return (self.all_hit + PRIOR_WEIGHT * self.prior) / (self.all_tries + PRIOR_WEIGHT);
    }

    /// Fill `p[k] = P(draft k accepted | drafts 0..k-1 accepted)`.
    pub fn fill(self: *const RoundAcceptance, p: []f32) void {
        const base = self.overall();
        for (p, self.hit[0..p.len], self.tries[0..p.len]) |*o, h, t| {
            o.* = (h + PLACE_WEIGHT * base) / (t + PLACE_WEIGHT);
        }
    }

    /// Observe a round that verified `drafts` drafts and accepted the first `accepted`.
    /// Only tested positions `0..min(drafts, accepted + 1)` are updated.
    pub fn observe(self: *RoundAcceptance, drafts: u32, accepted: u32) void {
        const tested = @min(drafts, accepted + 1, MAX_DRAFTS);
        const kept = @min(accepted, tested);
        for (self.hit[0..tested], self.tries[0..tested], 0..) |*h, *t, k| {
            h.* = h.* * KEEP + @as(f32, if (k < kept) 1 else 0);
            t.* = t.* * KEEP + 1;
        }
        self.all_hit = self.all_hit * ROUND_KEEP + @as(f32, @floatFromInt(kept));
        self.all_tries = self.all_tries * ROUND_KEEP + @as(f32, @floatFromInt(tested));
    }

    /// Fade counts on a plain step so a losing stretch returns toward `prior` and retries drafting.
    pub fn idle(self: *RoundAcceptance) void {
        for (&self.hit, &self.tries) |*h, *t| {
            h.* *= IDLE_KEEP;
            t.* *= IDLE_KEEP;
        }
        self.all_hit *= IDLE_KEEP;
        self.all_tries *= IDLE_KEEP;
    }
};

pub const Acceptance = RoundAcceptance;

/// Startup-calibrated round latencies in ms (timed once at load via `Timing`, never inside a request).
pub const RoundLadder = struct {
    plain: f32,
    copies: [MAX_ROWS]f32,
    drafts: [MAX_ROWS]f32,
    block: u32,

    pub fn copyCosts(l: *const RoundLadder) Costs {
        return l.costs(&l.copies, MAX_DRAFTS);
    }

    pub fn draftCosts(l: *const RoundLadder) Costs {
        return l.costs(&l.drafts, @min(l.block, MAX_DRAFTS));
    }

    /// Slice of drafted-round costs (`drafts[0 .. block + 1]`) for passing `round_ms` to a drafter.
    pub fn roundMs(l: *const RoundLadder) []const f32 {
        const clamped = @min(l.block, MAX_DRAFTS);
        return l.drafts[0 .. clamped + 1];
    }

    fn costs(l: *const RoundLadder, by_drafts: *const [MAX_ROWS]f32, most: u32) Costs {
        var out: Costs = @splat(std.math.inf(f32));
        out[1] = l.plain;
        for (1..most + 1) |k| out[k + 1] = by_drafts[k];
        return out;
    }

    /// Fail-closed parser for deterministic test/replay fixed ladders:
    /// format `"plain;c0/c1/.../c15;d0/d1/.../dB"` (accepting `/` or `,` as item separators,
    /// `0 <= B <= 15`, all values finite and strictly positive).
    pub fn parseFixed(text: []const u8) LadderParseError!RoundLadder {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        var parts = std.mem.splitScalar(u8, trimmed, ';');
        const plain_s = parts.next() orelse return LadderParseError.InvalidFormat;
        const copies_s = parts.next() orelse return LadderParseError.InvalidFormat;
        const drafts_s = parts.next() orelse return LadderParseError.InvalidFormat;
        if (parts.next() != null) return LadderParseError.InvalidFormat;

        const plain = try parsePositiveF32(plain_s);

        var copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
        const copy_count = try parseListF32(copies_s, &copies);
        if (copy_count != MAX_ROWS) return LadderParseError.InvalidCount;

        var drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32));
        const draft_count = try parseListF32(drafts_s, &drafts);
        if (draft_count < 1 or draft_count > MAX_ROWS) return LadderParseError.InvalidCount;

        return .{
            .plain = plain,
            .copies = copies,
            .drafts = drafts,
            .block = @intCast(draft_count - 1),
        };
    }
};

pub const Ladder = RoundLadder;

fn parsePositiveF32(raw: []const u8) LadderParseError!f32 {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return LadderParseError.InvalidNumber;
    const v = std.fmt.parseFloat(f32, s) catch return LadderParseError.InvalidNumber;
    if (!std.math.isFinite(v) or v <= 0.0) return LadderParseError.NonPositiveValue;
    return v;
}

fn parseListF32(raw: []const u8, out: []f32) LadderParseError!usize {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return LadderParseError.InvalidCount;
    var count: usize = 0;
    var it = std.mem.splitAny(u8, s, "/,");
    while (it.next()) |tok| {
        if (count >= out.len) return LadderParseError.InvalidCount;
        out[count] = try parsePositiveF32(tok);
        count += 1;
    }
    return count;
}

/// Startup ladder timing schedule (`2 + 16 + block` cells, `REPS + 1 = 5` rounds per cell).
pub const Timing = struct {
    pub const REPS: u32 = 4;
    pub const PLAIN_CELLS: u32 = 2;
    pub const Kind = enum { plain, copy, draft };
    pub const Round = struct { kind: Kind, drafts: u32 };

    block: u32,
    cell: u32 = 0,
    rep: u32 = 0,
    ticks: f32 = 0,
    plain: f32 = std.math.inf(f32),
    copies: [MAX_ROWS]f32 = @splat(std.math.inf(f32)),
    drafts: [MAX_ROWS]f32 = @splat(std.math.inf(f32)),

    pub fn cells(t: *const Timing) u32 {
        return PLAIN_CELLS + MAX_ROWS + @min(t.block, MAX_DRAFTS);
    }

    fn at(t: *const Timing) Round {
        if (t.cell < PLAIN_CELLS) return .{ .kind = .plain, .drafts = 0 };
        if (t.cell < PLAIN_CELLS + MAX_ROWS) return .{ .kind = .copy, .drafts = t.cell - PLAIN_CELLS };
        return .{ .kind = .draft, .drafts = t.cell + 1 - PLAIN_CELLS - MAX_ROWS };
    }

    pub fn next(t: *const Timing) ?Round {
        return if (t.cell < t.cells()) t.at() else null;
    }

    pub fn took(t: *Timing, ms: f32) void {
        const r = t.next() orelse return;
        if (t.rep > 0) switch (r.kind) {
            .plain => t.ticks += ms,
            .copy => if (std.math.isFinite(ms) and ms > 0) {
                t.copies[r.drafts] = @min(t.copies[r.drafts], ms);
            },
            .draft => if (std.math.isFinite(ms) and ms > 0) {
                t.drafts[r.drafts] = @min(t.drafts[r.drafts], ms);
            },
        };
        t.rep += 1;
        if (t.rep > REPS) {
            if (r.kind == .plain and std.math.isFinite(t.ticks) and t.ticks > 0) {
                t.plain = @min(t.plain, t.ticks / REPS);
            }
            t.ticks = 0;
            t.rep = 0;
            t.cell += 1;
        }
    }

    pub fn ladder(t: *const Timing) ?RoundLadder {
        if (t.next() != null) return null;
        const clamped_block = @min(t.block, MAX_DRAFTS);
        var l: RoundLadder = .{
            .plain = t.plain,
            .copies = t.copies,
            .drafts = t.drafts,
            .block = clamped_block,
        };
        var drafter: f32 = if (clamped_block == 0) 0 else std.math.inf(f32);
        for (1..clamped_block + 1) |k| drafter = @min(drafter, t.drafts[k] - t.copies[k]);
        l.drafts[0] = t.copies[0] + @max(drafter, 0);
        for ([_]f32{ l.plain, l.drafts[0] } ++ l.copies) |ms| if (!std.math.isFinite(ms)) return null;
        for (l.drafts[1 .. clamped_block + 1]) |ms| if (!std.math.isFinite(ms)) return null;
        return l;
    }
};

/// Per-request round chooser balancing `.plain`, `.copy(k)`, and `.draft(k)` by expected tokens/ms.
pub const RoundController = struct {
    ladder: RoundLadder,
    acc: RoundAcceptance,
    copy: CopyStats = .{},
    /// Tie of the draft choice only; the copy choice keeps `ROW_TIE`.
    draft_tie: f32 = ROW_TIE,

    pub const Round = struct { kind: Timing.Kind, drafts: u32 = 0 };

    pub fn drafted(c: *const RoundController, cap: u32) Choice {
        var p: [MAX_DRAFTS]f32 = undefined;
        const n = @min(cap, c.ladder.block, MAX_DRAFTS);
        c.acc.fill(p[0..n]);
        return chooseRowsTie(p[0..n], &c.ladder.draftCosts(), c.draft_tie);
    }

    pub fn copied(c: *const RoundController, suffix: u32, len: u32) Choice {
        return copyChoice(&c.copy, suffix, len, &c.ladder.copyCosts());
    }

    pub fn choose(c: *const RoundController, cap: u32, suffix: u32, copy_len: u32) Round {
        const d = c.drafted(cap);
        const k = c.copied(suffix, copy_len);
        if (k.rows > 1 and (d.rows == 1 or k.rate() >= d.rate())) {
            return .{ .kind = .copy, .drafts = k.rows - 1 };
        }
        if (d.rows > 1) return .{ .kind = .draft, .drafts = d.rows - 1 };
        return .{ .kind = .plain };
    }
};

pub const Controller = RoundController;

// ── MTP Depth Bounds (`engines/mlx/spec/mtp_depth_bounds.zig`) ───────────────

pub const DepthBoundsError = error{
    NotADepth,
    MinAboveMax,
};

/// Pure value-type range `[min, max]` for MTP draft-depth decisions (no process-global state).
pub const DepthBounds = struct {
    min: u32 = 1,
    /// `0` = no explicit max flag: the planner's own cap applies.
    max: u32 = 0,

    pub fn pinned(self: DepthBounds) ?u32 {
        return if (self.max != 0 and self.min == self.max) self.min else null;
    }

    pub fn validate(self: DepthBounds) DepthBoundsError!void {
        if (self.max != 0 and self.min > self.max) return DepthBoundsError.MinAboveMax;
    }

    pub fn parseDepth(text: []const u8, max_depth: u32) DepthBoundsError!u32 {
        const n = std.fmt.parseInt(u32, text, 10) catch return DepthBoundsError.NotADepth;
        if (n < 1 or n > max_depth) return DepthBoundsError.NotADepth;
        return n;
    }

    pub fn parseClamped(text: []const u8, max_depth: u32) DepthBoundsError!u32 {
        if (max_depth == 0) return DepthBoundsError.NotADepth;
        const n = std.fmt.parseInt(u32, text, 10) catch return DepthBoundsError.NotADepth;
        return std.math.clamp(n, 1, max_depth);
    }

    pub fn liftCap(self: DepthBounds, cap: u32, max_depth: u32) u32 {
        return @min(if (self.max != 0) @min(self.max, max_depth) else max_depth, @max(cap, self.min));
    }

    pub fn floorFor(self: DepthBounds, cap: u32) u32 {
        return @min(self.min, @max(cap, 1));
    }

    pub fn clampWidth(width: u32, lo: u32, hi: u32) u32 {
        return @min(@max(width, @min(lo, hi)), hi);
    }

    pub fn lookupCap(self: DepthBounds, base: u32) u32 {
        return if (self.max != 0) @min(base, self.max) else base;
    }

    pub fn plannerWidth(self: DepthBounds, width: u32, cap: u32) u32 {
        if (self.pinned()) |d| return @min(d, cap);
        if (width == 0) return 0;
        const hi = self.lookupCap(cap);
        return clampWidth(width, self.floorFor(hi), hi);
    }
};
