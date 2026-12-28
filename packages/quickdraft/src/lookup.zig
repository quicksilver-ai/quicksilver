// SPDX-License-Identifier: Apache-2.0

//! Single-owner suffix lookup, copy-ahead, and Prompt Lookup Decoding (PLD) for `quickdraft`.
//!
//! Consolidates:
//! - `mlx-serve` `engines/mlx/spec/mtp_lookup.zig`: lossless 4-gram `u128` hash table with
//!   bounded `CANDIDATES = 8` occurrence chain, `STRONG_SUFFIX = 16`, committed-only
//!   `tailAgreement()`, `match`, `matchBest`, and cost-gated `gate()`.
//! - `mlx-serve` `sdk/spec/pld_index.zig`: stateless backwards scan (`lastSite`), `PldLookup`,
//!   `ngramRepeatScore`, `tailMatchFraction`, `backedCopy`, and `tailWindow`.
//! - Deferred prompt indexing (`deferPrompt` / `flushDeferredPrompt`) so long prompts stay off
//!   the TTFT critical path, optional bounded token capacity (`max_tokens`), linked-list
//!   `TreeDraft` emission (`copyAheadTree`), and `Drafter` vtable integration.
//!
//! Only committed tokens are indexed in `SuffixIndex` (the pending anchor `t1` is passed
//! separately to `match` / `matchBest` / `copyAheadTree`).

const std = @import("std");
const tree_mod = @import("tree.zig");
const drafters_mod = @import("drafters.zig");

pub const NGRAM: usize = 4;
/// Shorter context matches land too few drafts to pay for their verify.
pub const MIN_SUFFIX: u32 = 8;
/// Keeps an ordinary lookup's verify at S <= 8, inside fused paths.
pub const MAX_DRAFT: u32 = 7;
/// S=16 verifies disproportionately slower than S=15 on legacy lookup gate.
pub const MAX_DRAFT_STRONG: u32 = 14;
/// A 16-token agreement marks a quoted/copied span.
pub const STRONG_SUFFIX: u32 = 16;
pub const SUFFIX_CAP: u32 = 64;
/// Longest copy a lookup drafts.
pub const MAX_COPY: usize = 16;
/// Maximum earlier occurrences `matchBest` compares per query.
pub const CANDIDATES: u32 = 8;
/// Per-draft MTP head cost, in `verifyCost` units; lookup drafts are free.
const MTP_DRAFT_COST: f32 = 0.75;

pub const LookupError = error{
    OutOfMemory,
    InvalidConfig,
    NgramLenTooLarge,
};

/// Relative verify cost over `rows` positions (cold prior for `gate` before measurements exist).
pub fn verifyCost(rows: u32) f32 {
    const r: f32 = @floatFromInt(rows);
    if (rows <= 8) return 11.4 + 2.6 * (r - 1);
    return 37.0 + 1.8 * (r - 9);
}

/// Fitted MTP round cost at `width` drafts, in `verifyCost` units.
pub fn mtpFitCost(width: u32) f32 {
    return verifyCost(width + 1) + MTP_DRAFT_COST * @as(f32, @floatFromInt(width));
}

/// Measured round latencies for `gate` (null until measured).
pub const LookupCosts = struct {
    /// An MTP round at the chain's width.
    mtp_ms: ?f32 = null,
    /// A lookup round, by draft count.
    lookup_ms: [MAX_DRAFT_STRONG + 1]?f32 = @splat(null),
};

/// Accepted drafts per round, smoothed.
pub fn emaStep(ema: f32, accepted: u32) f32 {
    return 0.7 * ema + 0.3 * @as(f32, @floatFromInt(accepted));
}

/// Pulls the lookup EMA back toward its prior on non-lookup rounds so lookups get retried.
pub fn driftStep(ema: f32) f32 {
    return 0.98 * ema + 0.02 * @as(f32, @floatFromInt(MAX_DRAFT));
}

/// Borrowed continuation match from `SuffixIndex`.
pub const SuffixMatch = struct {
    /// Borrowed slice into `SuffixIndex.toks` or `SuffixIndex.copy` (invalidated by subsequent mutating/copy calls).
    draft: []const u32,
    /// Where the draft starts in the index.
    start: usize = 0,
    /// Number of tokens the matched site and current tail agree on going back.
    /// `matchBest` stops counting at `SUFFIX_CAP`; a followed `Passage` counts on, replaced tokens included.
    suffix: u32,
};

/// The earlier passage a reply copies, followed past a single token the reply replaces, as a rename does.
/// Ported verbatim from `mlx-serve` `src/engines/mlx/spec/mtp_lookup.zig:Passage`.
pub const Passage = struct {
    /// Where in the index the reply's next token is expected. Null when it copies nothing.
    at: ?usize = null,
    suffix: u32 = 0,
    /// The last token that differed, until `SURE` after it agree: an insertion or a deletion does not get that far.
    changed: ?struct { old: u32, new: u32, agreed: u32 = 0 } = null,

    pub const SURE: u32 = 2;
    pub const Replaced = std.AutoHashMapUnmanaged(u32, u32);

    fn read(p: *const Passage, known: *const Replaced, old: u32) u32 {
        if (p.changed) |c| if (c.old == old) return c.new;
        return known.get(old) orelse old;
    }

    fn sure(p: *const Passage) bool {
        return if (p.changed) |c| c.agreed >= SURE else true;
    }

    /// The passage after the reply's token `id`.
    fn after(p: *const Passage, known: *const Replaced, toks: []const u32, id: u32) Passage {
        const at = p.at orelse return .{};
        if (at >= toks.len) return .{};
        const old = toks[at];
        var next: Passage = .{ .at = at + 1, .suffix = p.suffix + 1, .changed = p.changed };
        if (p.read(known, old) == id) {
            // The new token again where it always stood says nothing: after a deletion a run of it agrees too.
            if (next.changed) |*c| c.agreed += @intFromBool(old != c.new);
        } else {
            if (!p.sure()) return .{};
            // A replaced token that comes back as it was is known at once.
            next.changed = .{ .old = old, .new = id, .agreed = if (old == id) SURE else 0 };
        }
        return next;
    }
};

/// Result of a variable-order tail lookup (`lookupTail`, used by the `qd_ngram_*` C ABI).
pub const TailLookupMatch = struct {
    len: usize = 0,
    matched_order: u8 = 0,
    match_pos: usize = 0,
};

/// Optional configuration for `SuffixIndex`.
pub const SuffixIndexConfig = struct {
    /// Optional upper bound on retained committed tokens (`null` = unbounded, matching `mlx-serve`).
    /// When exceeded on `extend`/`flushDeferredPrompt`, retains the newest `max_tokens` tokens
    /// and rebuilds the 4-gram chain cleanly.
    max_tokens: ?usize = null,
    /// Minimum suffix agreement used by `Drafter` vtable calls (default `STRONG_SUFFIX`).
    vtable_min_suffix: u32 = STRONG_SUFFIX,
};

/// Single-owner 4-gram suffix index supporting O(1) latest/best continuation lookup,
/// committed-only `tailAgreement()`, deferred prompt indexing, optional bounded capacity,
/// linked-list `TreeDraft` emission, and variable-order `lookupTail` for C ABI compatibility.
pub const SuffixIndex = struct {
    allocator: std.mem.Allocator,
    cfg: SuffixIndexConfig = .{},
    toks: std.ArrayList(u32) = .empty,
    passage: Passage = .{},
    /// What the reply wrote in place of a token of the passages it copied.
    replaced: Passage.Replaced = .empty,
    copy: [MAX_COPY]u32 = undefined,
    /// 4-gram -> position of the token after its latest occurrence.
    next: std.AutoHashMapUnmanaged(u128, u32) = .empty,
    /// Position of the token after an earlier occurrence of the same 4-gram, by position of the later one.
    prev: std.ArrayList(u32) = .empty,
    /// Prompt tokens queued via `deferPrompt` and indexed lazily off the TTFT critical path.
    deferred_prompt: std.ArrayList(u32) = .empty,

    const none: u32 = std.math.maxInt(u32);

    pub fn init(allocator: std.mem.Allocator) SuffixIndex {
        return initWithConfig(allocator, .{});
    }

    pub fn initWithConfig(allocator: std.mem.Allocator, cfg: SuffixIndexConfig) SuffixIndex {
        return .{
            .allocator = allocator,
            .cfg = cfg,
        };
    }

    pub fn deinit(self: *SuffixIndex) void {
        self.replaced.deinit(self.allocator);
        self.toks.deinit(self.allocator);
        self.next.deinit(self.allocator);
        self.prev.deinit(self.allocator);
        self.deferred_prompt.deinit(self.allocator);
    }

    pub fn reset(self: *SuffixIndex) void {
        self.passage = .{};
        self.replaced.clearRetainingCapacity();
        self.toks.clearRetainingCapacity();
        self.next.clearRetainingCapacity();
        self.prev.clearRetainingCapacity();
        self.deferred_prompt.clearRetainingCapacity();
    }

    /// Total committed tokens known to the index (including any deferred prompt not yet hashed).
    pub fn len(self: *const SuffixIndex) usize {
        return self.toks.items.len + self.deferred_prompt.items.len;
    }

    pub fn hasDeferredPrompt(self: *const SuffixIndex) bool {
        return self.deferred_prompt.items.len > 0;
    }

    /// Append prompt tokens to the deferred queue for lazy indexing after first-token emission (off TTFT).
    pub fn deferPrompt(self: *SuffixIndex, prompt_ids: []const u32) LookupError!void {
        if (prompt_ids.len == 0) return;
        const slice = if (self.cfg.max_tokens) |cap| blk: {
            if (cap == 0) return;
            break :blk if (prompt_ids.len > cap) prompt_ids[prompt_ids.len - cap ..] else prompt_ids;
        } else prompt_ids;
        self.deferred_prompt.appendSlice(self.allocator, slice) catch return LookupError.OutOfMemory;
    }

    /// Index any queued deferred prompt tokens now. Idempotent when nothing is deferred.
    pub fn flushDeferredPrompt(self: *SuffixIndex) LookupError!void {
        if (self.deferred_prompt.items.len == 0) return;
        var taken = self.deferred_prompt;
        self.deferred_prompt = .empty;
        errdefer self.deferred_prompt = taken;
        try self.appendIndexed(taken.items);
        taken.deinit(self.allocator);
    }

    /// Append committed `u32` tokens (flushing any deferred prompt first).
    pub fn extend(self: *SuffixIndex, ids: []const u32) LookupError!void {
        try self.flushDeferredPrompt();
        try self.appendIndexed(ids);
    }

    /// Convenience helper for `i32` token slices (e.g. `TreeDraft` / C ABI callers).
    /// Allocates a temporary `u32` view up front so `extendI32` is all-or-nothing on OOM.
    pub fn extendI32(self: *SuffixIndex, ids: []const i32) LookupError!void {
        try self.flushDeferredPrompt();
        if (ids.len == 0) return;
        const u32_buf = self.allocator.alloc(u32, ids.len) catch return LookupError.OutOfMemory;
        defer self.allocator.free(u32_buf);
        for (ids, 0..) |tok, i| u32_buf[i] = @bitCast(tok);
        try self.appendIndexed(u32_buf);
    }

    fn appendIndexed(self: *SuffixIndex, ids: []const u32) LookupError!void {
        if (ids.len == 0) return;
        if (self.cfg.max_tokens) |cap| {
            if (cap == 0) {
                self.passage = .{};
                self.replaced.clearRetainingCapacity();
                self.toks.clearRetainingCapacity();
                self.next.clearRetainingCapacity();
                self.prev.clearRetainingCapacity();
                return;
            }
            const total = self.toks.items.len + ids.len;
            if (total > cap) {
                // Pre-reserve every container up front so bounded eviction + rebuild is atomic on OOM.
                self.toks.ensureTotalCapacity(self.allocator, cap) catch return LookupError.OutOfMemory;
                if (cap > NGRAM) {
                    self.prev.ensureTotalCapacity(self.allocator, cap) catch return LookupError.OutOfMemory;
                    self.next.ensureTotalCapacity(self.allocator, @intCast(cap - NGRAM)) catch return LookupError.OutOfMemory;
                }
                const drop = total - cap;
                if (drop >= self.toks.items.len) {
                    const keep_ids = ids[drop - self.toks.items.len ..];
                    self.toks.clearRetainingCapacity();
                    self.toks.appendSliceAssumeCapacity(keep_ids);
                } else {
                    const keep_old = self.toks.items.len - drop;
                    std.mem.copyForwards(u32, self.toks.items[0..keep_old], self.toks.items[drop..]);
                    self.toks.shrinkRetainingCapacity(keep_old);
                    self.toks.appendSliceAssumeCapacity(ids);
                }
                // Indices shifted on eviction: drop any stale passage cursor cleanly.
                self.passage = .{};
                self.replaced.clearRetainingCapacity();
                self.rebuildIndexAssumeCapacity();
                return;
            }
        }

        const new_len = self.toks.items.len + ids.len;
        self.toks.ensureUnusedCapacity(self.allocator, ids.len) catch return LookupError.OutOfMemory;
        if (new_len > NGRAM) {
            self.prev.ensureTotalCapacity(self.allocator, new_len) catch return LookupError.OutOfMemory;
            const new_grams = new_len - @max(self.toks.items.len, NGRAM);
            self.next.ensureUnusedCapacity(self.allocator, @intCast(new_grams)) catch return LookupError.OutOfMemory;
        }
        for (ids) |id| {
            try self.follow(id);
            self.toks.appendAssumeCapacity(id);
            const n = self.toks.items.len;
            if (n <= NGRAM) continue;
            const g = self.toks.items[n - 1 - NGRAM .. n - 1];
            const gop = self.next.getOrPutAssumeCapacity(key(g[0], g[1], g[2], g[3]));
            self.prev.resize(self.allocator, n) catch unreachable;
            self.prev.items[n - 1] = if (gop.found_existing) gop.value_ptr.* else none;
            gop.value_ptr.* = @intCast(n - 1);
        }
    }

    fn follow(self: *SuffixIndex, id: u32) LookupError!void {
        if (self.passage.at == null) return;
        self.passage = self.passage.after(&self.replaced, self.toks.items, id);
        const c = self.passage.changed orelse return;
        if (!self.passage.sure()) return;
        self.replaced.put(self.allocator, c.old, c.new) catch return LookupError.OutOfMemory;
        self.passage.changed = null;
    }

    /// Whether the committed reply copies an earlier passage that goes on.
    pub fn copying(self: *const SuffixIndex) bool {
        const at = self.passage.at orelse return false;
        return at < self.toks.items.len and self.passage.sure();
    }

    /// The reply's likely continuation after `t1` (not yet committed): that of the passage it copies,
    /// with the tokens it replaced there, or of an earlier occurrence that agrees `min_suffix` tokens
    /// back and is the passage from then on. Ask about the token that is committed next.
    /// Ported verbatim from `mlx-serve` `src/engines/mlx/spec/mtp_lookup.zig:Index.copyAfter`.
    pub fn copyAfter(self: *SuffixIndex, t1: u32, max_draft: u32, min_suffix: u32) ?SuffixMatch {
        const toks = self.toks.items;
        var p = self.passage.after(&self.replaced, toks, t1);
        if (p.at == null or p.at.? >= toks.len or !p.sure() or p.suffix < min_suffix) {
            const m = self.matchBest(t1, max_draft) orelse return null;
            if (m.suffix < min_suffix or m.start == 0 or m.suffix == 0) return null;
            self.passage = .{ .at = m.start - 1, .suffix = m.suffix - 1 };
            p = self.passage.after(&self.replaced, toks, t1);
        }
        const at = p.at orelse return null;
        if (at >= toks.len) return null;
        const from = toks[at..];
        const n = @min(from.len, max_draft, MAX_COPY);
        if (n == 0) return null;
        for (self.copy[0..n], from[0..n]) |*id, old| id.* = p.read(&self.replaced, old);
        return .{ .draft = self.copy[0..n], .start = at, .suffix = p.suffix };
    }

    /// Mutable variant of `copyAfter` that flushes any deferred prompt first.
    pub fn copyAfterFlush(self: *SuffixIndex, t1: u32, max_draft: u32, min_suffix: u32) LookupError!?SuffixMatch {
        try self.flushDeferredPrompt();
        return self.copyAfter(t1, max_draft, min_suffix);
    }

    fn rebuildIndexAssumeCapacity(self: *SuffixIndex) void {
        self.next.clearRetainingCapacity();
        self.prev.clearRetainingCapacity();
        const total = self.toks.items.len;
        if (total <= NGRAM) return;
        self.prev.resize(self.allocator, total) catch unreachable;
        @memset(self.prev.items, none);
        for (NGRAM + 1 .. total + 1) |n| {
            const g = self.toks.items[n - 1 - NGRAM .. n - 1];
            const gop = self.next.getOrPutAssumeCapacity(key(g[0], g[1], g[2], g[3]));
            self.prev.items[n - 1] = if (gop.found_existing) gop.value_ptr.* else none;
            gop.value_ptr.* = @intCast(n - 1);
        }
    }

    /// Continuation after the latest earlier occurrence of the last `NGRAM - 1`
    /// committed tokens plus `t1` (not yet committed).
    /// Note: callers using `deferPrompt` should call `flushDeferredPrompt()` (or `matchBestMut`) first.
    pub fn match(self: *const SuffixIndex, t1: u32, max_draft: u32) ?SuffixMatch {
        const toks = self.toks.items;
        if (toks.len < NGRAM - 1 or max_draft == 0) return null;
        const t = toks[toks.len - (NGRAM - 1) ..];
        const p: usize = self.next.get(key(t[0], t[1], t[2], t1)) orelse return null;
        const suffix = agreement(toks, p, t1);
        return .{ .draft = toks[p..@min(p + max_draft, toks.len)], .start = p, .suffix = suffix };
    }

    /// `match` over the last `CANDIDATES` occurrences of the 4-gram: the occurrence agreeing
    /// furthest back wins, breaking ties in favor of the latest occurrence.
    pub fn matchBest(self: *const SuffixIndex, t1: u32, max_draft: u32) ?SuffixMatch {
        return self.matchIn(self.toks.items, t1, max_draft);
    }

    /// Mutable variant of `matchBest` that flushes any deferred prompt before matching.
    pub fn matchBestFlush(self: *SuffixIndex, t1: u32, max_draft: u32) LookupError!?SuffixMatch {
        try self.flushDeferredPrompt();
        return self.matchBest(t1, max_draft);
    }

    /// How far back the newest committed tokens agree with their best earlier occurrence
    /// (`matchBest` with the newest committed token as `t1`): 0 when none or no continuation.
    pub fn tailAgreement(self: *const SuffixIndex) u32 {
        const toks = self.toks.items;
        if (toks.len < NGRAM) return 0;
        const m = self.matchIn(toks[0 .. toks.len - 1], toks[toks.len - 1], 1) orelse return 0;
        return if (m.draft.len > 0) m.suffix else 0;
    }

    /// Mutable variant of `tailAgreement` that flushes any deferred prompt first.
    pub fn tailAgreementFlush(self: *SuffixIndex) LookupError!u32 {
        try self.flushDeferredPrompt();
        return self.tailAgreement();
    }

    /// Extract the best copy-ahead continuation for `anchor_token` as a linked-list `TreeDraft`
    /// (`parent[i] = i - 1`, `isLinearChain() == true`). Flushes any deferred prompt first.
    /// Always resets `out_tree` to at least the 1-node anchor root; returns the match metadata
    /// when a match with `suffix >= min_suffix` and `draft.len > 0` was emitted, else `null`.
    pub fn copyAheadTree(
        self: *SuffixIndex,
        anchor_token: i32,
        max_draft: u32,
        min_suffix: u32,
        out_tree: *tree_mod.TreeDraft,
    ) (LookupError || tree_mod.TreeError)!?SuffixMatch {
        try self.flushDeferredPrompt();
        const clamped_max: u32 = @min(max_draft, @as(u32, @intCast(tree_mod.MAX_TREE_NODES - 1)));
        const t1: u32 = @bitCast(anchor_token);
        const m = self.copyAfter(t1, clamped_max, min_suffix) orelse {
            out_tree.reset(anchor_token);
            return null;
        };
        if (m.suffix < min_suffix or m.draft.len == 0) {
            out_tree.reset(anchor_token);
            return null;
        }
        var draft_i32: [tree_mod.MAX_TREE_NODES]i32 = undefined;
        for (m.draft, 0..) |tok, i| {
            draft_i32[i] = @bitCast(tok);
        }
        out_tree.* = try tree_mod.TreeDraft.fromLinearDraft(anchor_token, draft_i32[0..m.draft.len]);
        return m;
    }

    /// Variable-order longest-suffix lookup over the committed token stream (`min_order..=max_order`),
    /// excluding self-matches at the tail and preferring the latest occurrence with at least one
    /// continuation token. Used directly by the pinned `qd_ngram_*` C ABI.
    pub fn lookupTail(
        self: *const SuffixIndex,
        tail: []const i32,
        min_order: u8,
        max_order: u8,
        max_draft: usize,
        out_draft: []i32,
    ) TailLookupMatch {
        const toks = self.toks.items;
        const cap = @min(max_draft, out_draft.len);
        if (cap == 0 or toks.len <= min_order or tail.len < min_order or min_order == 0 or max_order < min_order) {
            return .{};
        }

        var query_u32_buf: [16]u32 = undefined;
        const hi_order: usize = @min(@as(usize, max_order), tail.len, query_u32_buf.len);
        if (hi_order < min_order) return .{};
        var ord: usize = hi_order;
        while (ord >= min_order) : (ord -= 1) {
            if (toks.len <= ord) continue;
            const query_i32 = tail[tail.len - ord ..];
            for (0..ord) |j| query_u32_buf[j] = @bitCast(query_i32[j]);
            const q = query_u32_buf[0..ord];

            // Searching `start_pos < toks.len - ord` excludes any trailing self-match and guarantees >= 1 continuation token.
            if (lastSite(toks, toks.len - ord, q)) |start_pos| {
                const draft_start = start_pos + ord;
                const take = @min(cap, toks.len - draft_start);
                if (take > 0) {
                    for (0..take) |j| {
                        out_draft[j] = @bitCast(toks[draft_start + j]);
                    }
                    return .{
                        .len = take,
                        .matched_order = @intCast(ord),
                        .match_pos = start_pos,
                    };
                }
            }
            if (ord == min_order) break;
        }
        return .{};
    }

    const vtable = drafters_mod.DrafterVTable{
        .kind = vtableKind,
        .draft = vtableDraft,
    };

    pub fn drafter(self: *SuffixIndex) drafters_mod.Drafter {
        return .{
            .ptr = @ptrCast(self),
            .vtable = &vtable,
        };
    }

    fn vtableKind(_: *anyopaque) drafters_mod.DrafterKind {
        return .ngram;
    }

    fn vtableDraft(ptr: *anyopaque, req: drafters_mod.DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void {
        const self: *SuffixIndex = @ptrCast(@alignCast(ptr));
        const max_draft: u32 = if (req.max_nodes > 1) @as(u32, req.max_nodes - 1) else 0;
        _ = try self.copyAheadTree(req.anchor_token, max_draft, self.cfg.vtable_min_suffix, out_tree);
    }

    fn matchIn(self: *const SuffixIndex, toks: []const u32, t1: u32, max_draft: u32) ?SuffixMatch {
        if (toks.len < NGRAM - 1 or max_draft == 0) return null;
        const t = toks[toks.len - (NGRAM - 1) ..];
        var p: usize = self.next.get(key(t[0], t[1], t[2], t1)) orelse return null;
        var best: ?SuffixMatch = null;
        var seen: u32 = 0;
        while (seen < CANDIDATES) : (seen += 1) {
            const suffix = agreement(toks, p, t1);
            if (best == null or suffix > best.?.suffix) {
                best = .{ .draft = toks[p..@min(p + max_draft, toks.len)], .start = p, .suffix = suffix };
            }
            if (suffix >= SUFFIX_CAP or p >= self.prev.items.len or self.prev.items[p] == none) break;
            p = self.prev.items[p];
        }
        return best;
    }

    fn agreement(toks: []const u32, p: usize, t1: u32) u32 {
        var suffix: u32 = 0;
        var a: usize = p;
        var b: usize = toks.len + 1;
        while (suffix < SUFFIX_CAP and a > 0) : (suffix += 1) {
            a -= 1;
            b -= 1;
            if (toks[a] != (if (b == toks.len) t1 else toks[b])) break;
        }
        return suffix;
    }

    fn key(a: u32, b: u32, c: u32, d: u32) u128 {
        return (@as(u128, a) << 96) | (@as(u128, b) << 64) | (@as(u128, c) << 32) | d;
    }
};

/// Draft length for a lookup match, or 0 to fall back to the model drafter (MTP):
/// matches `mlx-serve` `engines/mlx/spec/mtp_lookup.zig:gate` bit-for-bit.
pub fn gate(
    m: ?SuffixMatch,
    remaining: u32,
    lookup_ema: f32,
    mtp_ema: f32,
    mtp_width: u32,
    streak: bool,
    costs: LookupCosts,
) u32 {
    const got = m orelse return 0;
    if (got.suffix < MIN_SUFFIX) return 0;
    const cap = if (got.suffix >= STRONG_SUFFIX) MAX_DRAFT_STRONG else MAX_DRAFT;
    const sized: u32 = if (streak) cap else @as(u32, @intFromFloat(@ceil(@max(lookup_ema, 0)))) + 2;
    const k = @min(@min(cap, sized), @min(@as(u32, @intCast(got.draft.len)), remaining));
    if (k == 0) return 0;
    const kf: f32 = @floatFromInt(k);
    const lookup_fit = verifyCost(k + 1);
    const mtp_fit = mtpFitCost(mtp_width);
    const unit: f32 = if (costs.mtp_ms) |ms|
        ms / mtp_fit
    else if (costs.lookup_ms[k]) |ms|
        ms / lookup_fit
    else
        1;
    const lookup_cost = costs.lookup_ms[k] orelse lookup_fit * unit;
    const mtp_cost = costs.mtp_ms orelse mtp_fit * unit;
    const lookup_rate = ((if (streak) kf else @min(lookup_ema, kf)) + 1) / lookup_cost;
    return if (lookup_rate > (mtp_ema + 1) / mtp_cost) k else 0;
}

// ── Stateless PLD / Backwards Token-Scan Helpers (`sdk/spec/pld_index.zig`) ──

/// Find the latest starting index `i < limit` where `haystack[i .. i + needle.len]` equals `needle`.
/// Uses 16-lane SIMD first-token filtering on long scans.
pub fn lastSite(haystack: []const u32, limit: usize, needle: []const u32) ?usize {
    if (needle.len == 0 or limit == 0 or haystack.len < needle.len) return null;
    const max_start = @min(limit, haystack.len - needle.len + 1);
    if (max_start == 0) return null;

    const first = needle[0];
    const VEC_LEN = 16;
    const Vec = @Vector(VEC_LEN, u32);
    const first_vec: Vec = @splat(first);

    var end: usize = max_start;
    while (end >= VEC_LEN) {
        const base = end - VEC_LEN;
        const chunk: Vec = haystack[base..][0..VEC_LEN].*;
        const eq_mask: @Vector(VEC_LEN, bool) = chunk == first_vec;
        var bits: u16 = @bitCast(eq_mask);
        while (bits != 0) {
            const lane: usize = 15 - @as(usize, @clz(bits));
            bits &= ~(@as(u16, 1) << @as(u4, @intCast(lane)));
            const idx = base + lane;
            if (std.mem.eql(u32, haystack[idx .. idx + needle.len], needle)) return idx;
        }
        end = base;
    }

    var i: usize = end;
    while (i > 0) {
        i -= 1;
        if (haystack[i] == first and std.mem.eql(u32, haystack[i .. i + needle.len], needle)) {
            return i;
        }
    }
    return null;
}

/// Stateless Prompt Lookup Decoding slice scanner (`sdk/spec/pld_index.zig:PldLookup`).
pub const PldLookup = struct {
    committed: []const u32,
    key_len: u32,

    pub fn findMatch(self: PldLookup, query_key: []const u32, max_draft: u32) ?[]const u32 {
        if (query_key.len == 0 or max_draft == 0) return null;
        if (query_key.len != self.key_len) return null;
        if (self.committed.len <= query_key.len) return null;

        const i = lastSite(self.committed, self.committed.len - query_key.len, query_key) orelse return null;
        const draft_start = i + query_key.len;
        const take = @min(@as(usize, max_draft), self.committed.len - draft_start);
        if (take == 0) return null;
        return self.committed[draft_start .. draft_start + take];
    }
};

/// Ratio of distinct `ngram_len`-grams appearing at least twice to total distinct `ngram_len`-grams in `[0, 1]`.
pub fn ngramRepeatScore(allocator: std.mem.Allocator, tokens: []const u32, ngram_len: u32) LookupError!f32 {
    if (tokens.len < ngram_len or ngram_len == 0) return 0.0;
    if (ngram_len > 8) return LookupError.NgramLenTooLarge;

    const n: usize = tokens.len - ngram_len + 1;
    if (n == 0) return 0.0;

    var counts = std.AutoHashMap(u64, u32).init(allocator);
    defer counts.deinit();
    counts.ensureTotalCapacity(@intCast(n)) catch return LookupError.OutOfMemory;

    for (0..n) |i| {
        var h: u64 = 14695981039346656037;
        for (0..ngram_len) |j| {
            h ^= @as(u64, tokens[i + j]);
            h = h *% 1099511628211;
        }
        const gop = counts.getOrPut(h) catch return LookupError.OutOfMemory;
        if (gop.found_existing) gop.value_ptr.* += 1 else gop.value_ptr.* = 1;
    }

    var distinct: u32 = 0;
    var repeated: u32 = 0;
    var it = counts.iterator();
    while (it.next()) |e| {
        distinct += 1;
        if (e.value_ptr.* >= 2) repeated += 1;
    }
    if (distinct == 0) return 0.0;
    return @as(f32, @floatFromInt(repeated)) / @as(f32, @floatFromInt(distinct));
}

/// Fraction of the last `window` positions of `committed` whose trailing `key_len`-gram
/// also occurs strictly earlier in `committed`.
pub fn tailMatchFraction(committed: []const u32, window: usize, key_len: u32) f32 {
    const kl: usize = @intCast(key_len);
    if (kl == 0 or committed.len <= kl or window == 0) return 0.0;
    const last: usize = committed.len;
    const first: usize = if (last -| window > kl) last - window else kl;
    if (first >= last) return 0.0;

    var matched: usize = 0;
    for (first..last) |i| {
        if (lastSite(committed, i - kl, committed[i - kl .. i]) != null) matched += 1;
    }
    return @as(f32, @floatFromInt(matched)) / @as(f32, @floatFromInt(last - first));
}

/// A continuation copied from earlier in the stream, backed by `match` preceding tokens.
pub const BackedCopy = struct {
    draft: []const u32,
    match: usize,
};

const COPY_KEY: usize = 3;
const COPY_MAX_MATCH: usize = 64;

/// Exhaustive backwards 3-gram scan for the longest backed continuation (latest site on ties).
pub fn backedCopy(committed: []const u32, max_draft: usize, min_match: usize) ?BackedCopy {
    const n = committed.len;
    if (max_draft == 0 or n <= COPY_KEY) return null;
    var best_end: usize = 0;
    var best: usize = 0;
    const q = committed[n - COPY_KEY ..];
    var hi = n - COPY_KEY;
    while (lastSite(committed, hi, q)) |s| : (hi = s) {
        const end = s + COPY_KEY;
        var mlen: usize = COPY_KEY;
        while (mlen < COPY_MAX_MATCH and mlen < end and committed[end - 1 - mlen] == committed[n - 1 - mlen]) {
            mlen += 1;
        }
        if (mlen > best) {
            best = mlen;
            best_end = end;
            if (mlen == COPY_MAX_MATCH) break;
        }
    }
    if (best < min_match) return null;
    return .{ .draft = committed[best_end..@min(n, best_end + max_draft)], .match = best };
}

/// Copy the last `buf.len` tokens of `prompt ++ gen ++ {next}` (oldest first).
pub fn tailWindow(buf: []u32, prompt: []const u32, gen: []const u32, next: u32) void {
    const total = prompt.len + gen.len + 1;
    std.debug.assert(buf.len <= total);
    for (buf, total - buf.len..) |*c, i| {
        c.* = if (i < prompt.len)
            prompt[i]
        else if (i < prompt.len + gen.len)
            gen[i - prompt.len]
        else
            next;
    }
}
