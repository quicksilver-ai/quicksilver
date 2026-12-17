//! `RadixPrefixCache` — Compressed-Edge Token-Sequence Radix Prefix Cache backed by `quicksilver.kv.Ledger`.
//!
//! Maps page-aligned committed token sequences (`page_size` tokens per KV page) onto a compressed
//! radix tree of ledger-referenced physical KV page IDs with optional SSM/GDN checkpoint handles.
//!
//! Core invariants:
//! - Single page allocator (`B10`, `B11`): borrows `*kv.Ledger`. Every cached page in the tree
//!   holds an explicit ledger radix reference (`radix_refs`). Inserting reads committed full pages
//!   and tokens from the ledger (`B03`); eviction (`trim`) and `deinit` drop those refs directly
//!   via `ledger.releaseRadixPage` without ever exposing freeable raw page IDs.
//! - Compressed edges: multi-page runs live in a single tree node and split cleanly on page
//!   boundaries when a diverging sequence shares a prefix, without invalidating existing child
//!   node handles.
//! - Ref-counted pinning (`B04`, `B09`): `pinChain(leaf)` increments `pin_count` on every node
//!   along the path from `leaf` to root (exclusive). `node.pin_count == 0` iff neither `node` nor
//!   any descendant of `node` is pinned.
//! - Exact byte accounting:
//!     * `evictableBytes()`  = total resident bytes across all alive nodes.
//!     * `reclaimableBytes()` = total bytes across all alive nodes with `pin_count == 0`.
//!     * `reclaimableBytesFor(tokens)` = `reclaimableBytes()` minus unpinned bytes that `tokens`
//!       itself would match and pin upon restore (prevents self-crediting admission bugs).
//! - Deterministic LRU eviction: `trim` / `trimSummary` evicts unpinned leaf blocks in strict
//!   oldest-`last_access_tick` order (lowest node index tie-break), supporting tail-shrinking
//!   of compressed leaf edges.

const std = @import("std");
const kv = @import("quicksilver").kv;

const Allocator = std.mem.Allocator;

pub const Error = error{
    InvalidConfig,
    StaleHandle,
    InvalidState,
    ActiveLease,
    InvalidPage,
    SequenceTooLong,
    WrongThread,
    OutOfMemory,
};

pub const DEFAULT_BYTES_PER_PAGE: u64 = 4096;

pub const PrefixMatch = extern struct {
    /// Total matched prompt tokens (`matched_pages * page_size`).
    matched_tokens: u32 = 0,
    /// Number of matched full pages.
    matched_pages: u32 = 0,
    /// Deepest matched node index (0 if nothing matched).
    leaf_node: u32 = 0,
    /// Number of pages matched within `leaf_node` (equals `leaf_node.pages.len` when
    /// `exact_node_boundary == 1`, or `< leaf_node.pages.len` when match stopped mid-edge).
    edge_matched_pages: u32 = 0,
    /// 1 if the match ended cleanly on a node boundary (or root 0); 0 if mid-edge.
    exact_node_boundary: u8 = 1,
    _pad0: [7]u8 = .{ 0, 0, 0, 0, 0, 0, 0 },
    /// Optional SSM/GDN checkpoint handle attached to the deepest exact boundary (0 if none).
    ssm_checkpoint_id: u64 = 0,
};

pub const InsertResult = extern struct {
    leaf_node: u32 = 0,
    inserted_pages: u32 = 0,
    reused_pages: u32 = 0,
    matched_tokens: u32 = 0,
    inserted_bytes: u64 = 0,
};

pub const TrimResult = extern struct {
    freed_bytes: u64 = 0,
    freed_pages: u32 = 0,
    evicted_nodes: u32 = 0,
};

pub const RadixStats = extern struct {
    evictable_bytes: u64 = 0,
    reclaimable_bytes: u64 = 0,
    pinned_bytes: u64 = 0,
    max_bytes: u64 = 0,
    cached_pages: u32 = 0,
    alive_nodes: u32 = 0,
    page_size: u32 = 0,
    _pad0: u32 = 0,
};

pub const PeekResult = struct {
    matched_tokens: u32 = 0,
    matched_pages: u32 = 0,
    unpinned_matched_bytes: u64 = 0,
    ssm_checkpoint_id: u64 = 0,
};

const Node = struct {
    parent: u32 = 0,
    /// Hash of the first `page_size` tokens on this compressed edge for O(1) mismatch rejection.
    first_block_hash: u64 = 0,
    /// Owned compressed token sequence (`pages.items.len * page_size` tokens).
    tokens: std.ArrayListUnmanaged(i32) = .empty,
    /// Physical KV page IDs holding 1 ledger `radix_ref` each, 1-to-1 with `page_size` token blocks.
    pages: std.ArrayListUnmanaged(u32) = .empty,
    /// Children whose first block diverges after this edge.
    children: std.ArrayListUnmanaged(u32) = .empty,
    /// Total active pins on this node and its entire subtree.
    pin_count: u32 = 0,
    /// Cached byte footprint (`pages.len * bytes_per_page`).
    bytes: u64 = 0,
    /// Monotonic access tick for strict deterministic LRU ordering.
    last_access_tick: u64 = 0,
    /// Optional SSM/GDN checkpoint handle valid at the end of this edge (0 = none).
    ssm_checkpoint_id: u64 = 0,
    alive: bool = false,
};

fn mapLedgerError(err: kv.Error) Error {
    return switch (err) {
        error.StaleHandle => Error.StaleHandle,
        error.InvalidState => Error.InvalidState,
        error.ActiveLease => Error.ActiveLease,
        error.InvalidPage => Error.InvalidPage,
        error.SequenceTooLong => Error.SequenceTooLong,
        error.WrongThread => Error.WrongThread,
        error.OutOfMemory => Error.OutOfMemory,
        else => Error.InvalidConfig,
    };
}

pub const RadixPrefixCache = struct {
    allocator: Allocator,
    ledger: *kv.Ledger,
    page_size: u32,
    bytes_per_page: u64,
    max_bytes: u64,
    nodes: std.ArrayListUnmanaged(Node) = .empty,
    free_nodes: std.ArrayListUnmanaged(u32) = .empty,
    tick: u64 = 1,
    resident_bytes: u64 = 0,
    reclaimable_bytes: u64 = 0,
    cached_pages: u32 = 0,
    alive_nodes: u32 = 0,

    pub fn init(allocator: Allocator, ledger: *kv.Ledger) Error!RadixPrefixCache {
        return initWithConfig(allocator, ledger, ledger.config().bytes_per_page, 0);
    }

    pub fn initWithConfig(
        allocator: Allocator,
        ledger: *kv.Ledger,
        bytes_per_page: u64,
        max_bytes: u64,
    ) Error!RadixPrefixCache {
        const lcfg = ledger.config();
        const eff_bpp = if (bytes_per_page == 0) lcfg.bytes_per_page else bytes_per_page;
        if (lcfg.page_size == 0 or eff_bpp == 0) return Error.InvalidConfig;
        var self: RadixPrefixCache = .{
            .allocator = allocator,
            .ledger = ledger,
            .page_size = lcfg.page_size,
            .bytes_per_page = eff_bpp,
            .max_bytes = max_bytes,
        };
        // Sentinel root node at index 0 (never evicted, holds 0 pages).
        self.nodes.append(allocator, .{ .parent = 0, .alive = true }) catch return Error.OutOfMemory;
        return self;
    }

    pub fn deinit(self: *RadixPrefixCache) void {
        for (self.nodes.items[1..]) |*n| {
            if (n.alive) {
                for (n.pages.items) |pid| {
                    self.ledger.releaseRadixPage(pid) catch {};
                }
            }
            n.tokens.deinit(self.allocator);
            n.pages.deinit(self.allocator);
            n.children.deinit(self.allocator);
        }
        if (self.nodes.items.len > 0) {
            self.nodes.items[0].tokens.deinit(self.allocator);
            self.nodes.items[0].pages.deinit(self.allocator);
            self.nodes.items[0].children.deinit(self.allocator);
        }
        self.nodes.deinit(self.allocator);
        self.free_nodes.deinit(self.allocator);
    }

    fn hashBlock(toks: []const i32) u64 {
        return std.hash.Wyhash.hash(0x9e3779b97f4a7c15, std.mem.sliceAsBytes(toks));
    }

    fn allocNodeSlot(self: *RadixPrefixCache) Error!u32 {
        if (self.free_nodes.items.len > 0) {
            const id = self.free_nodes.pop().?;
            self.nodes.items[id] = .{};
            return id;
        }
        const id: u32 = @intCast(self.nodes.items.len);
        self.nodes.append(self.allocator, .{}) catch return Error.OutOfMemory;
        return id;
    }

    fn findChildByFirstBlock(self: *const RadixPrefixCache, parent_id: u32, first_blk: []const i32, first_hash: u64) ?u32 {
        const ps: usize = self.page_size;
        for (self.nodes.items[parent_id].children.items) |cid| {
            const cn = &self.nodes.items[cid];
            if (!cn.alive) continue;
            if (cn.first_block_hash == first_hash and cn.tokens.items.len >= ps and std.mem.eql(i32, cn.tokens.items[0..ps], first_blk)) {
                return cid;
            }
        }
        return null;
    }

    /// Count how many full `page_size` blocks match between `node_tokens` and `query_tokens`.
    fn matchingBlocks(self: *const RadixPrefixCache, node_tokens: []const i32, query_tokens: []const i32) usize {
        const ps: usize = self.page_size;
        const max_blks = @min(node_tokens.len / ps, query_tokens.len / ps);
        var matched: usize = 0;
        while (matched < max_blks) : (matched += 1) {
            const off = matched * ps;
            if (!std.mem.eql(i32, node_tokens[off .. off + ps], query_tokens[off .. off + ps])) {
                break;
            }
        }
        return matched;
    }

    /// Split compressed node `child_id` after `split_pages` blocks (`1 <= split_pages < pages.len`).
    /// Creates a new parent node `prefix_id` holding `0..split_pages`, and shrinks `child_id` in
    /// place to `split_pages..` so any caller holding `child_id` remains valid.
    fn splitNode(self: *RadixPrefixCache, child_id: u32, split_pages: usize) Error!u32 {
        const ps: usize = self.page_size;
        const orig_pages_len = self.nodes.items[child_id].pages.items.len;
        std.debug.assert(split_pages > 0 and split_pages < orig_pages_len);

        const split_tok_len = split_pages * ps;
        const orig_tokens = self.nodes.items[child_id].tokens.items;
        const orig_pages = self.nodes.items[child_id].pages.items;

        var prefix_tokens: std.ArrayListUnmanaged(i32) = .empty;
        errdefer prefix_tokens.deinit(self.allocator);
        prefix_tokens.appendSlice(self.allocator, orig_tokens[0..split_tok_len]) catch return Error.OutOfMemory;

        var prefix_pages: std.ArrayListUnmanaged(u32) = .empty;
        errdefer prefix_pages.deinit(self.allocator);
        prefix_pages.appendSlice(self.allocator, orig_pages[0..split_pages]) catch return Error.OutOfMemory;

        var suffix_tokens: std.ArrayListUnmanaged(i32) = .empty;
        errdefer suffix_tokens.deinit(self.allocator);
        suffix_tokens.appendSlice(self.allocator, orig_tokens[split_tok_len..]) catch return Error.OutOfMemory;

        var suffix_pages: std.ArrayListUnmanaged(u32) = .empty;
        errdefer suffix_pages.deinit(self.allocator);
        suffix_pages.appendSlice(self.allocator, orig_pages[split_pages..]) catch return Error.OutOfMemory;

        var prefix_children: std.ArrayListUnmanaged(u32) = .empty;
        errdefer prefix_children.deinit(self.allocator);
        prefix_children.ensureTotalCapacity(self.allocator, 2) catch return Error.OutOfMemory;
        prefix_children.appendAssumeCapacity(child_id);

        // Allocate the prefix node AFTER all slice allocations succeed.
        // Note: `allocNodeSlot` may reallocate `self.nodes.items`, so re-fetch pointers below.
        const prefix_id = try self.allocNodeSlot();

        const child = &self.nodes.items[child_id];
        const parent_id = child.parent;
        const orig_first_hash = child.first_block_hash;
        const orig_pins = child.pin_count;
        const orig_tick = child.last_access_tick;

        // Free original buffers on child and install suffix slices.
        child.tokens.deinit(self.allocator);
        child.pages.deinit(self.allocator);
        child.parent = prefix_id;
        child.tokens = suffix_tokens;
        child.pages = suffix_pages;
        child.first_block_hash = hashBlock(child.tokens.items[0..ps]);
        child.bytes = @as(u64, child.pages.items.len) * self.bytes_per_page;

        // Populate prefix node; inherits `child.pin_count` so subtree pin invariant stays exact.
        self.nodes.items[prefix_id] = .{
            .parent = parent_id,
            .first_block_hash = orig_first_hash,
            .tokens = prefix_tokens,
            .pages = prefix_pages,
            .children = prefix_children,
            .pin_count = orig_pins,
            .bytes = @as(u64, prefix_pages.items.len) * self.bytes_per_page,
            .last_access_tick = orig_tick,
            .ssm_checkpoint_id = 0,
            .alive = true,
        };

        // Replace `child_id` with `prefix_id` in `parent_id.children`.
        const p_children = &self.nodes.items[parent_id].children;
        for (p_children.items) |*cid| {
            if (cid.* == child_id) {
                cid.* = prefix_id;
                break;
            }
        }

        self.alive_nodes += 1;
        return prefix_id;
    }

    /// Pure read-only prefix inspection (no LRU mutation, no allocations, no splits).
    /// Also computes `unpinned_matched_bytes`: bytes currently unpinned that `tokens` would pin.
    pub fn peekPrefix(self: *const RadixPrefixCache, tokens: []const i32) PeekResult {
        const ps: usize = self.page_size;
        const total_query_pages = tokens.len / ps;
        if (total_query_pages == 0) return .{};

        var cur: u32 = 0;
        var page_off: usize = 0;
        var unpinned_matched_bytes: u64 = 0;
        var last_ssm: u64 = 0;

        while (page_off < total_query_pages) {
            const rem_toks = tokens[page_off * ps .. total_query_pages * ps];
            const first_blk = rem_toks[0..ps];
            const first_hash = hashBlock(first_blk);
            const cid = self.findChildByFirstBlock(cur, first_blk, first_hash) orelse break;
            const cn = &self.nodes.items[cid];
            const k = self.matchingBlocks(cn.tokens.items, rem_toks);
            if (k == 0) break;

            page_off += k;
            if (cn.pin_count == 0) {
                unpinned_matched_bytes +|= @as(u64, k) * self.bytes_per_page;
            }
            if (k < cn.pages.items.len) {
                break;
            }
            if (cn.ssm_checkpoint_id != 0) {
                last_ssm = cn.ssm_checkpoint_id;
            }
            cur = cid;
        }

        return .{
            .matched_tokens = @intCast(page_off * ps),
            .matched_pages = @intCast(page_off),
            .unpinned_matched_bytes = unpinned_matched_bytes,
            .ssm_checkpoint_id = last_ssm,
        };
    }

    /// Match the longest prefix of `tokens` at `page_size` granularity, copying matched ledger
    /// page IDs into `out_pages` (when non-null) and touching LRU timestamps along the matched path.
    /// Does not allocate or split edges; call `pinMatch` to split (if mid-edge) and pin.
    pub fn matchPrefix(self: *RadixPrefixCache, tokens: []const i32, out_pages: ?[]u32) PrefixMatch {
        const ps: usize = self.page_size;
        const max_pages = if (out_pages) |buf| @min(tokens.len / ps, buf.len) else tokens.len / ps;
        if (max_pages == 0) return .{};

        self.tick += 1;
        const now = self.tick;

        var cur: u32 = 0;
        var page_off: usize = 0;
        var last_ssm: u64 = 0;

        while (page_off < max_pages) {
            const rem_toks = tokens[page_off * ps .. max_pages * ps];
            const first_blk = rem_toks[0..ps];
            const first_hash = hashBlock(first_blk);
            const cid = self.findChildByFirstBlock(cur, first_blk, first_hash) orelse break;
            const cn = &self.nodes.items[cid];
            const k = self.matchingBlocks(cn.tokens.items, rem_toks);
            if (k == 0) break;

            cn.last_access_tick = now;
            if (out_pages) |buf| {
                @memcpy(buf[page_off .. page_off + k], cn.pages.items[0..k]);
            }
            page_off += k;

            if (k < cn.pages.items.len) {
                return .{
                    .matched_tokens = @intCast(page_off * ps),
                    .matched_pages = @intCast(page_off),
                    .leaf_node = cid,
                    .edge_matched_pages = @intCast(k),
                    .exact_node_boundary = 0,
                    .ssm_checkpoint_id = last_ssm,
                };
            }
            if (cn.ssm_checkpoint_id != 0) {
                last_ssm = cn.ssm_checkpoint_id;
            }
            cur = cid;
        }

        const edge_pages: u32 = if (cur == 0) 0 else @intCast(self.nodes.items[cur].pages.items.len);
        return .{
            .matched_tokens = @intCast(page_off * ps),
            .matched_pages = @intCast(page_off),
            .leaf_node = cur,
            .edge_matched_pages = edge_pages,
            .exact_node_boundary = 1,
            .ssm_checkpoint_id = last_ssm,
        };
    }

    /// Pin the exact prefix returned by `matchPrefix`. If the match stopped mid-edge, splits
    /// the edge first so ONLY the matched prefix pages are pinned (unmatched suffix remains
    /// unpinned and evictable). Returns the exact pinned leaf node ID.
    pub fn pinMatch(self: *RadixPrefixCache, m: PrefixMatch) Error!u32 {
        if (m.matched_pages == 0 or m.leaf_node == 0) return 0;
        if (m.leaf_node >= self.nodes.items.len or !self.nodes.items[m.leaf_node].alive) {
            return Error.StaleHandle;
        }
        var target = m.leaf_node;
        const node_pages = self.nodes.items[target].pages.items.len;
        if (m.exact_node_boundary == 0) {
            if (m.edge_matched_pages == 0 or m.edge_matched_pages > node_pages) {
                return Error.StaleHandle;
            }
            if (m.edge_matched_pages < node_pages) {
                target = try self.splitNode(target, m.edge_matched_pages);
            }
        }
        self.pinChain(target);
        return target;
    }

    /// Match `tokens` in the radix tree, pin the matched chain, and attach token-verified pages
    /// onto `seq_handle` through `Ledger.attachPrefix` (`B04`, `B11`, `E07`).
    /// Never exposes raw page IDs to callers; unpins automatically if attach fails or matches 0.
    pub fn attachPrefixToSeq(
        self: *RadixPrefixCache,
        seq_handle: kv.SeqHandle,
        tokens: []const i32,
        out_match: ?*PrefixMatch,
    ) Error!u32 {
        self.ledger.checkOwnerThread() catch |err| return mapLedgerError(err);
        const max_pages = tokens.len / self.page_size;
        if (max_pages == 0) {
            if (out_match) |o| o.* = .{};
            return 0;
        }

        const matched_buf = self.allocator.alloc(u32, max_pages) catch return Error.OutOfMemory;
        defer self.allocator.free(matched_buf);

        var m = self.matchPrefix(tokens, matched_buf);
        if (m.matched_pages == 0) {
            if (out_match) |o| o.* = m;
            return 0;
        }

        const pinned_leaf = try self.pinMatch(m);
        errdefer if (pinned_leaf != 0) self.unpinChain(pinned_leaf);

        const attached_tokens = self.ledger.attachPrefix(
            seq_handle,
            matched_buf[0..m.matched_pages],
            tokens,
        ) catch |err| return mapLedgerError(err);

        if (attached_tokens == 0) {
            if (pinned_leaf != 0) self.unpinChain(pinned_leaf);
            if (out_match) |o| o.* = .{};
            return 0;
        }

        m.leaf_node = pinned_leaf;
        m.matched_tokens = attached_tokens;
        m.matched_pages = attached_tokens / self.page_size;
        m.exact_node_boundary = 1;
        if (out_match) |o| o.* = m;
        return attached_tokens;
    }

    /// Insert full committed pages from a live sequence (`handle`) in the shared `Ledger`,
    /// clamped to `min(max_tokens, ledger.seqLen(handle))` (`B03`, `B11`).
    /// Reads both page IDs and committed tokens exclusively from the ledger and retains 1 ledger
    /// `radix_ref` per newly cached page.
    pub fn insertFromSeq(
        self: *RadixPrefixCache,
        handle: kv.SeqHandle,
        max_tokens: u32,
        ssm_checkpoint_id: u64,
    ) Error!InsertResult {
        self.ledger.checkOwnerThread() catch |err| return mapLedgerError(err);
        const ledger_len = self.ledger.seqLen(handle) catch |err| return mapLedgerError(err);
        const usable = @min(max_tokens, ledger_len);
        const full_pages: usize = usable / self.page_size;
        if (full_pages == 0) return .{};

        const donated = self.allocator.alloc(u32, full_pages) catch return Error.OutOfMemory;
        defer self.allocator.free(donated);

        const retained_n = self.ledger.retainCommittedPages(handle, usable, donated) catch |err| return mapLedgerError(err);
        if (retained_n == 0) return .{};

        return self.insertAdoptedPages(donated[0..retained_n], ssm_checkpoint_id);
    }

    /// Adopt pages whose ledger `radix_refs` were ALREADY retained by `Ledger.end(h, keep_len, out)`
    /// or `Ledger.retainCommittedPages(...)`. Releases redundant refs for already-cached prefixes
    /// (and releases all unadopted refs on error). Reads exact tokens from `Ledger.pageCommittedTokens`.
    pub fn insertAdoptedPages(
        self: *RadixPrefixCache,
        retained_page_ids: []const u32,
        ssm_checkpoint_id: u64,
    ) Error!InsertResult {
        self.ledger.checkOwnerThread() catch |err| return mapLedgerError(err);
        const full_pages = retained_page_ids.len;
        if (full_pages == 0) return .{};

        const ps: usize = self.page_size;
        var adopted_from: usize = full_pages; // pages [0..adopted_from) still owned by caller/temp on error
        errdefer for (retained_page_ids[0..adopted_from]) |pid| {
            self.ledger.releaseRadixPage(pid) catch {};
        };

        // Gather exact committed tokens directly from the ledger (B03, B11).
        const tok_buf = self.allocator.alloc(i32, full_pages * ps) catch return Error.OutOfMemory;
        defer self.allocator.free(tok_buf);
        for (retained_page_ids, 0..) |pid, i| {
            const ptoks = self.ledger.pageCommittedTokens(pid) orelse return Error.InvalidPage;
            if (ptoks.len != ps) return Error.InvalidPage;
            @memcpy(tok_buf[i * ps .. (i + 1) * ps], ptoks);
        }

        self.tick += 1;
        const now = self.tick;

        var cur: u32 = 0;
        var page_off: usize = 0;
        var reused: u32 = 0;

        while (page_off < full_pages) {
            const rem_toks = tok_buf[page_off * ps .. full_pages * ps];
            const first_blk = rem_toks[0..ps];
            const first_hash = hashBlock(first_blk);

            const cid_opt = self.findChildByFirstBlock(cur, first_blk, first_hash);
            if (cid_opt) |cid| {
                const k = self.matchingBlocks(self.nodes.items[cid].tokens.items, rem_toks);
                const cn_len = self.nodes.items[cid].pages.items.len;
                if (k < cn_len) {
                    const prefix_id = try self.splitNode(cid, k);
                    self.nodes.items[prefix_id].last_access_tick = now;
                    cur = prefix_id;
                    page_off += k;
                    reused += @intCast(k);
                    continue;
                }
                self.nodes.items[cid].last_access_tick = now;
                cur = cid;
                page_off += k;
                reused += @intCast(k);
                continue;
            }

            // No matching child: insert all remaining pages as ONE compressed edge node!
            const rem_pages = full_pages - page_off;
            var tok_copy: std.ArrayListUnmanaged(i32) = .empty;
            errdefer tok_copy.deinit(self.allocator);
            tok_copy.appendSlice(self.allocator, rem_toks) catch return Error.OutOfMemory;

            var page_copy: std.ArrayListUnmanaged(u32) = .empty;
            errdefer page_copy.deinit(self.allocator);
            page_copy.appendSlice(self.allocator, retained_page_ids[page_off..full_pages]) catch return Error.OutOfMemory;

            // Reserve parent's child list slot before allocating node slot so we never leave an orphan.
            self.nodes.items[cur].children.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
            const new_id = try self.allocNodeSlot();

            // Commit point: tree now owns radix_refs for retained_page_ids[page_off..full_pages].
            adopted_from = page_off;

            const edge_bytes = @as(u64, rem_pages) * self.bytes_per_page;
            self.nodes.items[new_id] = .{
                .parent = cur,
                .first_block_hash = first_hash,
                .tokens = tok_copy,
                .pages = page_copy,
                .children = .empty,
                .pin_count = 0,
                .bytes = edge_bytes,
                .last_access_tick = now,
                .ssm_checkpoint_id = ssm_checkpoint_id,
                .alive = true,
            };
            self.nodes.items[cur].children.appendAssumeCapacity(new_id);

            self.resident_bytes += edge_bytes;
            self.reclaimable_bytes += edge_bytes;
            self.cached_pages += @intCast(rem_pages);
            self.alive_nodes += 1;

            // Release redundant newly-retained refs for the already-cached prefix [0..page_off).
            for (retained_page_ids[0..page_off]) |pid| {
                self.ledger.releaseRadixPage(pid) catch {};
            }

            return .{
                .leaf_node = new_id,
                .inserted_pages = @intCast(rem_pages),
                .reused_pages = reused,
                .matched_tokens = @intCast(full_pages * ps),
                .inserted_bytes = edge_bytes,
            };
        }

        // Entire sequence matched existing nodes; release all newly-retained duplicate refs.
        for (retained_page_ids) |pid| {
            self.ledger.releaseRadixPage(pid) catch {};
        }
        if (cur != 0 and ssm_checkpoint_id != 0) {
            self.nodes.items[cur].ssm_checkpoint_id = ssm_checkpoint_id;
        }
        return .{
            .leaf_node = cur,
            .inserted_pages = 0,
            .reused_pages = reused,
            .matched_tokens = @intCast(full_pages * ps),
            .inserted_bytes = 0,
        };
    }

    /// Pin all alive nodes from `leaf_node` up to root (exclusive) so they cannot be evicted.
    pub fn pinChain(self: *RadixPrefixCache, leaf_node: u32) void {
        var cur = leaf_node;
        while (cur != 0 and cur < self.nodes.items.len) {
            const n = &self.nodes.items[cur];
            if (!n.alive) break;
            if (n.pin_count == 0) {
                self.reclaimable_bytes -|= n.bytes;
            }
            n.pin_count += 1;
            cur = n.parent;
        }
    }

    /// Unpin all alive nodes from `leaf_node` up to root (exclusive).
    pub fn unpinChain(self: *RadixPrefixCache, leaf_node: u32) void {
        var cur = leaf_node;
        while (cur != 0 and cur < self.nodes.items.len) {
            const n = &self.nodes.items[cur];
            if (!n.alive) break;
            if (n.pin_count > 0) {
                n.pin_count -= 1;
                if (n.pin_count == 0) {
                    self.reclaimable_bytes += n.bytes;
                }
            }
            cur = n.parent;
        }
    }

    /// Pick the oldest unpinned alive leaf node (lowest `last_access_tick`, lowest index tie-break).
    fn findLruLeaf(self: *const RadixPrefixCache) ?u32 {
        var best_idx: ?u32 = null;
        var best_tick: u64 = std.math.maxInt(u64);
        for (self.nodes.items[1..], 1..) |*n, idx| {
            if (!n.alive or n.pin_count > 0) continue;
            if (n.children.items.len > 0) continue;
            if (best_idx == null or n.last_access_tick < best_tick) {
                best_tick = n.last_access_tick;
                best_idx = @intCast(idx);
            }
        }
        return best_idx;
    }

    fn destroyLeafNode(self: *RadixPrefixCache, vic_id: u32) void {
        const vic = &self.nodes.items[vic_id];
        const parent_id = vic.parent;
        vic.alive = false;
        vic.tokens.deinit(self.allocator);
        vic.tokens = .empty;
        vic.pages.deinit(self.allocator);
        vic.pages = .empty;
        vic.children.deinit(self.allocator);
        vic.children = .empty;
        vic.bytes = 0;
        vic.ssm_checkpoint_id = 0;

        // Remove from parent's children list.
        const p_children = &self.nodes.items[parent_id].children;
        for (p_children.items, 0..) |cid, ci| {
            if (cid == vic_id) {
                _ = p_children.swapRemove(ci);
                break;
            }
        }

        if (self.alive_nodes > 0) self.alive_nodes -= 1;
        self.free_nodes.append(self.allocator, vic_id) catch {};
    }

    /// Evict unpinned leaf pages in strict LRU order until at least `want_bytes` have been freed
    /// (or no unpinned leaves remain), releasing each evicted page's ledger `radix_ref` directly.
    /// Never exposes raw physical page IDs to callers (`B11`).
    fn evictInternal(self: *RadixPrefixCache, want_bytes: u64) Error!TrimResult {
        self.ledger.checkOwnerThread() catch |err| return mapLedgerError(err);
        var res: TrimResult = .{};
        if (want_bytes == 0) return res;

        const ps: usize = self.page_size;
        while (res.freed_bytes < want_bytes) {
            const vic_id = self.findLruLeaf() orelse break;
            const vic = &self.nodes.items[vic_id];
            const remaining_bytes = want_bytes - res.freed_bytes;
            const need_pages_u64 = std.math.divCeil(u64, remaining_bytes, self.bytes_per_page) catch std.math.maxInt(u64);
            const take_pages: usize = @intCast(@min(need_pages_u64, @as(u64, vic.pages.items.len)));
            if (take_pages == 0) break;

            // Release ledger radix refs for evicted tail pages back-to-front.
            const keep_pages = vic.pages.items.len - take_pages;
            var i: usize = 0;
            while (i < take_pages) : (i += 1) {
                const pid = vic.pages.items[vic.pages.items.len - 1 - i];
                self.ledger.releaseRadixPage(pid) catch {};
            }

            const delta_bytes = @as(u64, take_pages) * self.bytes_per_page;
            self.resident_bytes -|= delta_bytes;
            self.reclaimable_bytes -|= delta_bytes;
            self.cached_pages -= @intCast(take_pages);
            res.freed_bytes += delta_bytes;
            res.freed_pages += @intCast(take_pages);

            if (keep_pages == 0) {
                self.destroyLeafNode(vic_id);
                res.evicted_nodes += 1;
            } else {
                // O(1) allocation-free shrink of compressed leaf edge; invalidate end-of-edge SSM checkpoint.
                vic.tokens.shrinkRetainingCapacity(keep_pages * ps);
                vic.pages.shrinkRetainingCapacity(keep_pages);
                vic.bytes -= delta_bytes;
                vic.ssm_checkpoint_id = 0;
            }
        }
        return res;
    }

    /// Evict unpinned leaf blocks in deterministic LRU order until at least `want_bytes` are freed
    /// (or all unpinned entries are evicted). Releases ledger refs directly and returns `freed_bytes`.
    pub fn trim(self: *RadixPrefixCache, want_bytes: u64) Error!u64 {
        return (try self.evictInternal(want_bytes)).freed_bytes;
    }

    /// Evict unpinned leaf blocks in deterministic LRU order up to `want_bytes`, returning the full
    /// `TrimResult` summary (`freed_bytes`, `freed_pages`, `evicted_nodes`).
    pub fn trimSummary(self: *RadixPrefixCache, want_bytes: u64) Error!TrimResult {
        return self.evictInternal(want_bytes);
    }

    /// Total resident cached bytes across all alive nodes (pinned + unpinned).
    pub fn evictableBytes(self: *const RadixPrefixCache) u64 {
        return self.resident_bytes;
    }

    /// Total bytes provably freeable right now (excludes all pinned nodes & their ancestors).
    pub fn reclaimableBytes(self: *const RadixPrefixCache) u64 {
        return self.reclaimable_bytes;
    }

    /// Total resident bytes pinned by active in-flight slots.
    pub fn pinnedBytes(self: *const RadixPrefixCache) u64 {
        return self.resident_bytes -| self.reclaimable_bytes;
    }

    /// Prompt-aware reclaimable bytes: excludes BOTH currently-pinned bytes AND any unpinned
    /// prefix bytes that `tokens` itself would match and pin upon restore.
    pub fn reclaimableBytesFor(self: *const RadixPrefixCache, tokens: []const i32) u64 {
        const peek = self.peekPrefix(tokens);
        return self.reclaimable_bytes -| peek.unpinned_matched_bytes;
    }

    /// Excess resident bytes above `max_bytes` (0 if `max_bytes == 0` or within budget).
    pub fn overBudgetBytes(self: *const RadixPrefixCache) u64 {
        if (self.max_bytes == 0) return 0;
        return self.resident_bytes -| self.max_bytes;
    }

    pub fn cachedPageCount(self: *const RadixPrefixCache) usize {
        return self.cached_pages;
    }

    pub fn aliveNodeCount(self: *const RadixPrefixCache) usize {
        return self.alive_nodes;
    }

    pub fn nodePinCount(self: *const RadixPrefixCache, node_id: u32) u32 {
        if (node_id == 0 or node_id >= self.nodes.items.len) return 0;
        if (!self.nodes.items[node_id].alive) return 0;
        return self.nodes.items[node_id].pin_count;
    }

    pub fn stats(self: *const RadixPrefixCache) RadixStats {
        return .{
            .evictable_bytes = self.evictableBytes(),
            .reclaimable_bytes = self.reclaimableBytes(),
            .pinned_bytes = self.pinnedBytes(),
            .max_bytes = self.max_bytes,
            .cached_pages = self.cached_pages,
            .alive_nodes = self.alive_nodes,
            .page_size = self.page_size,
        };
    }
};
