// SPDX-License-Identifier: Apache-2.0

//! `RadixPrefixCache` — Compressed-Edge Token-Sequence Radix Prefix Cache.
//!
//! Maps page-aligned token sequences (`page_size` tokens per KV page) onto a compressed radix
//! tree of physical KV page IDs with optional SSM/GDN checkpoint handles.
//!
//! Core invariants:
//! - Generation-tagged node handles (`qslifecycle.Handle` in `SlotTable(Node)`): evicted nodes
//!   retire their generation so stale handles never address a newly inserted node (#389).
//! - Per-holder pin handles (`qslifecycle.Handle` in `SlotTable(PinRecord)`): `pinChain` /
//!   `pinMatch` issue a fresh pin handle and `unpinChain` consumes it atomically, so a second
//!   unpin with the same handle returns `Error.StaleHandle` without decrementing a shared
//!   ancestor's `pin_count` (#388).
//! - Compressed edges: multi-page runs live in a single tree node and split cleanly on page
//!   boundaries when a diverging sequence shares a prefix, without invalidating existing child
//!   node handles or pin records pointing to them.
//! - Exact byte accounting:
//!     * `evictableBytes()`  = total resident bytes across all live nodes.
//!     * `reclaimableBytes()` = total bytes across all live nodes with `pin_count == 0`
//!                              (provably freeable by an eviction pass right now).
//!     * `reclaimableBytesFor(tokens)` = `reclaimableBytes()` minus the unpinned bytes that
//!       `tokens` itself would match and pin upon restore (prevents self-crediting admission bugs).
//! - Deterministic LRU eviction: `trim` / `evictLru` evicts unpinned leaf blocks in strict
//!   oldest-`last_access_tick` order (lowest slot tie-break), supporting tail-shrinking of
//!   compressed leaf edges so exact page counts are freed without over-evicting shared prefixes.

const std = @import("std");
const lifecycle = @import("qslifecycle");
const restore_point = @import("restore_point.zig");
const StateHandles = @import("state_handles.zig").StateHandles;
const Ledger = @import("ledger.zig").Ledger;

const Allocator = std.mem.Allocator;
pub const Handle = lifecycle.Handle;
const SlotTable = lifecycle.SlotTable;
pub const StateKinds = restore_point.StateKinds;
const RecurrentCheckpoint = restore_point.RecurrentCheckpoint;

pub const Error = error{
    InvalidConfig,
    StaleHandle,
    /// The cache has no `state_handles`, so it could not give the handle back.
    StateHandleUnsupported,
    OutOfMemory,
};

pub const PrefixMatch = extern struct {
    /// Deepest matched node handle (`Handle.invalid` if nothing matched).
    leaf_node: Handle = Handle.invalid,
    /// Optional SSM/GDN checkpoint handle attached to the deepest exact boundary (0 if none).
    ssm_checkpoint_id: u64 = 0,
    /// Total matched prompt tokens (`matched_pages * page_size`).
    matched_tokens: u32 = 0,
    /// Number of matched full pages.
    matched_pages: u32 = 0,
    /// Number of pages matched within `leaf_node` (equals `leaf_node.pages.len` when
    /// `exact_node_boundary == 1`, or `< leaf_node.pages.len` when match stopped mid-edge).
    edge_matched_pages: u32 = 0,
    /// 1 if the match ended cleanly on a node boundary (or empty match); 0 if mid-edge.
    exact_node_boundary: u8 = 1,
    _pad0: [3]u8 = .{ 0, 0, 0 },
};

pub const InsertResult = extern struct {
    leaf_node: Handle = Handle.invalid,
    inserted_bytes: u64 = 0,
    inserted_pages: u32 = 0,
    reused_pages: u32 = 0,
    matched_tokens: u32 = 0,
    _pad0: u32 = 0,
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
    /// Parent node handle (`Handle.invalid` when direct child of root).
    parent: Handle = Handle.invalid,
    /// Hash of the first `page_size` tokens on this compressed edge for O(1) mismatch rejection.
    first_block_hash: u64 = 0,
    /// Owned compressed token sequence (`pages.items.len * page_size` tokens).
    tokens: std.ArrayListUnmanaged(i32) = .empty,
    /// Owned physical KV page IDs corresponding 1-to-1 to blocks of `page_size` tokens.
    pages: std.ArrayListUnmanaged(u32) = .empty,
    /// Children whose first block diverges after this edge.
    children: std.ArrayListUnmanaged(Handle) = .empty,
    /// Total active pins on this node and its entire subtree.
    pin_count: u32 = 0,
    /// Cached byte footprint (`pages.len * bytes_per_page`).
    bytes: u64 = 0,
    /// Monotonic access tick for strict deterministic LRU ordering.
    last_access_tick: u64 = 0,
    /// Optional SSM/GDN checkpoint handle valid at the end of this edge (0 = none).
    ssm_checkpoint_id: u64 = 0,

    fn deinitBuffers(self: *Node, allocator: Allocator) void {
        self.tokens.deinit(allocator);
        self.pages.deinit(allocator);
        self.children.deinit(allocator);
    }
};

const PinRecord = struct {
    node: Handle,
};

/// Domain bit set in `Handle.slot` for per-holder pin handles so pin handles and node handles
/// are strictly disjoint even as raw `u64` C ABI values (`SlotTable.MAX_SLOTS` < 2^18).
const PIN_SLOT_TAG: u32 = 0x8000_0000;

fn encodePinHandle(raw: Handle) Handle {
    std.debug.assert(raw.isValid() and (raw.slot & PIN_SLOT_TAG) == 0);
    return .{ .slot = raw.slot | PIN_SLOT_TAG, .generation = raw.generation };
}

fn decodePinHandle(pin: Handle) ?Handle {
    if (!pin.isValid() or (pin.slot & PIN_SLOT_TAG) == 0) return null;
    return .{ .slot = pin.slot & ~PIN_SLOT_TAG, .generation = pin.generation };
}

pub const RadixPrefixCache = struct {
    allocator: Allocator,
    page_size: u32,
    bytes_per_page: u64,
    max_bytes: u64,
    nodes: SlotTable(Node) = .{},
    pins: SlotTable(PinRecord) = .{},
    root_children: std.ArrayListUnmanaged(Handle) = .empty,
    tick: u64 = 1,
    resident_bytes: u64 = 0,
    reclaimable_bytes: u64 = 0,
    cached_pages: u32 = 0,
    alive_nodes: u32 = 0,
    /// Declared model state kinds (no default; never inferred from cache entries).
    state_kinds: StateKinds,
    /// Counts the state handles in the nodes: the table of the ledger that owns the pages. Without it, the cache
    /// takes no state handle.
    state_handles: ?*StateHandles = null,

    pub fn init(
        allocator: Allocator,
        page_size: u32,
        bytes_per_page: u64,
        state_kinds: StateKinds,
    ) Error!RadixPrefixCache {
        return initWithConfig(allocator, page_size, bytes_per_page, 0, state_kinds);
    }

    /// A cache for the pages of `ledger`. It cannot hold more pages than the ledger has, and `Ledger.init` checked that
    /// the bytes of all of them fit into u64. So a page can be as large as the ledger allows.
    pub fn initForLedger(allocator: Allocator, ledger: *Ledger, max_bytes: u64) RadixPrefixCache {
        const cfg = ledger.config();
        return .{
            .allocator = allocator,
            .page_size = cfg.page_size,
            .bytes_per_page = cfg.bytes_per_page,
            .max_bytes = max_bytes,
            .state_kinds = cfg.state_kinds,
            .state_handles = &ledger.state_handles,
        };
    }

    pub fn initWithConfig(
        allocator: Allocator,
        page_size: u32,
        bytes_per_page: u64,
        max_bytes: u64,
        state_kinds: StateKinds,
    ) Error!RadixPrefixCache {
        if (page_size == 0 or bytes_per_page == 0 or !state_kinds.isValid()) return Error.InvalidConfig;
        // `cached_pages` is a u32. With this bound, no byte count of the cache can overflow.
        _ = std.math.mul(u64, std.math.maxInt(u32), bytes_per_page) catch return Error.InvalidConfig;
        return .{
            .allocator = allocator,
            .page_size = page_size,
            .bytes_per_page = bytes_per_page,
            .max_bytes = max_bytes,
            .state_kinds = state_kinds,
        };
    }

    pub fn deinit(self: *RadixPrefixCache) void {
        var it = self.nodes.liveIterator();
        while (it.next()) |entry| {
            self.setStateHandle(entry.value, 0);
            entry.value.deinitBuffers(self.allocator);
        }
        self.root_children.deinit(self.allocator);
        self.pins.deinit(self.allocator);
        self.nodes.deinit(self.allocator);
    }

    /// The only way to change the state handle of a node in the tree.
    fn setStateHandle(self: *RadixPrefixCache, node: *Node, state_handle: u64) void {
        const old = node.ssm_checkpoint_id;
        node.ssm_checkpoint_id = state_handle;
        if (self.state_handles) |table| {
            table.keep(state_handle);
            table.drop(old);
        }
    }

    fn hashBlock(toks: []const i32) u64 {
        return std.hash.Wyhash.hash(0x9e3779b97f4a7c15, std.mem.sliceAsBytes(toks));
    }

    fn childrenOf(self: *RadixPrefixCache, parent_handle: Handle) *std.ArrayListUnmanaged(Handle) {
        if (!parent_handle.isValid()) return &self.root_children;
        return &self.nodes.resolve(parent_handle).?.children;
    }

    fn childrenOfConst(self: *const RadixPrefixCache, parent_handle: Handle) []const Handle {
        if (!parent_handle.isValid()) return self.root_children.items;
        return self.nodes.resolve(parent_handle).?.children.items;
    }

    fn findChildByFirstBlock(
        self: *const RadixPrefixCache,
        parent_handle: Handle,
        first_blk: []const i32,
        first_hash: u64,
    ) ?Handle {
        const ps: usize = self.page_size;
        for (self.childrenOfConst(parent_handle)) |ch| {
            const cn = self.nodes.resolve(ch) orelse continue;
            if (cn.first_block_hash == first_hash and
                cn.tokens.items.len >= ps and
                std.mem.eql(i32, cn.tokens.items[0..ps], first_blk))
            {
                return ch;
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

    /// Split compressed node `child_handle` after `split_pages` blocks (`1 <= split_pages < pages.len`).
    /// Creates a new parent node `prefix_handle` holding `0..split_pages`, and shrinks `child_handle`
    /// in place to `split_pages..` so any caller holding `child_handle` (or a pin record referencing it)
    /// remains valid.
    fn splitNode(self: *RadixPrefixCache, child_handle: Handle, split_pages: usize) Error!Handle {
        const ps: usize = self.page_size;
        const child = self.nodes.resolve(child_handle) orelse return Error.StaleHandle;
        const orig_pages_len = child.pages.items.len;
        std.debug.assert(split_pages > 0 and split_pages < orig_pages_len);

        const split_tok_len = split_pages * ps;
        const orig_tokens = child.tokens.items;
        const orig_pages = child.pages.items;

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

        var prefix_children: std.ArrayListUnmanaged(Handle) = .empty;
        errdefer prefix_children.deinit(self.allocator);
        prefix_children.ensureTotalCapacity(self.allocator, 2) catch return Error.OutOfMemory;
        prefix_children.appendAssumeCapacity(child_handle);

        const parent_handle = child.parent;
        const orig_first_hash = child.first_block_hash;
        const orig_pins = child.pin_count;
        const orig_tick = child.last_access_tick;

        // Acquire the prefix node in `SlotTable(Node)` after all slice allocations succeed.
        // Slab pointers never move, so `child` stays valid across growth.
        const prefix_handle = self.nodes.acquire(self.allocator, .{
            .parent = parent_handle,
            .first_block_hash = orig_first_hash,
            .tokens = prefix_tokens,
            .pages = prefix_pages,
            .children = prefix_children,
            .pin_count = orig_pins,
            .bytes = @as(u64, prefix_pages.items.len) * self.bytes_per_page,
            .last_access_tick = orig_tick,
            .ssm_checkpoint_id = 0,
        }) catch return Error.OutOfMemory;

        // Free original buffers on child and install suffix slices.
        child.tokens.deinit(self.allocator);
        child.pages.deinit(self.allocator);
        child.parent = prefix_handle;
        child.tokens = suffix_tokens;
        child.pages = suffix_pages;
        child.first_block_hash = hashBlock(child.tokens.items[0..ps]);
        child.bytes = @as(u64, child.pages.items.len) * self.bytes_per_page;

        // Replace `child_handle` with `prefix_handle` in parent's children list.
        const p_children = self.childrenOf(parent_handle);
        for (p_children.items) |*ch| {
            if (Handle.eql(ch.*, child_handle)) {
                ch.* = prefix_handle;
                break;
            }
        }

        self.alive_nodes += 1;
        // Total `resident_bytes`, `reclaimable_bytes`, and `cached_pages` are invariant across split.
        return prefix_handle;
    }

    fn touchChain(self: *RadixPrefixCache, leaf: Handle, now: u64) void {
        var cur = leaf;
        while (cur.isValid()) {
            const n = self.nodes.resolve(cur) orelse break;
            n.last_access_tick = now;
            cur = n.parent;
        }
    }

    /// Pure read-only prefix inspection (no LRU mutation, no allocations, no splits).
    /// Also computes `unpinned_matched_bytes`: bytes currently unpinned that `tokens` would pin.
    /// Delegates final restored position to `restore_point.restorePoint`.
    pub fn peekPrefix(self: *const RadixPrefixCache, tokens: []const i32) PeekResult {
        const ps: usize = self.page_size;
        const total_query_pages = tokens.len / ps;
        if (total_query_pages == 0) return .{};

        var cur: Handle = Handle.invalid;
        var page_off: usize = 0;
        var unpinned_matched_bytes: u64 = 0;
        var last_ssm: u64 = 0;
        var last_ssm_pages: usize = 0;
        var last_ssm_unpinned_bytes: u64 = 0;

        while (page_off < total_query_pages) {
            const rem_toks = tokens[page_off * ps .. total_query_pages * ps];
            const first_blk = rem_toks[0..ps];
            const first_hash = hashBlock(first_blk);
            const ch = self.findChildByFirstBlock(cur, first_blk, first_hash) orelse break;
            const cn = self.nodes.resolve(ch) orelse break;
            const k = self.matchingBlocks(cn.tokens.items, rem_toks);
            if (k == 0) break;

            page_off += k;
            if (cn.pin_count == 0) {
                unpinned_matched_bytes +|= @as(u64, k) * self.bytes_per_page;
            }
            if (k < cn.pages.items.len) {
                // Stopped mid-edge.
                break;
            }
            if (cn.ssm_checkpoint_id != 0) {
                last_ssm = cn.ssm_checkpoint_id;
                last_ssm_pages = page_off;
                last_ssm_unpinned_bytes = unpinned_matched_bytes;
            }
            cur = ch;
        }

        const raw_tokens: u32 = @intCast(page_off * ps);
        const cp_buf = [_]RecurrentCheckpoint{.{
            .token_pos = @intCast(last_ssm_pages * ps),
            .state_handle = last_ssm,
        }};
        const cps: []const RecurrentCheckpoint = if (last_ssm != 0) &cp_buf else &.{};
        const rp = restore_point.restorePoint(self.state_kinds, raw_tokens, cps);
        if (rp.token_pos == 0) return .{};

        const truncated = rp.token_pos < raw_tokens;
        return .{
            .matched_tokens = rp.token_pos,
            .matched_pages = @intCast(rp.token_pos / self.page_size),
            .unpinned_matched_bytes = if (truncated) last_ssm_unpinned_bytes else unpinned_matched_bytes,
            .ssm_checkpoint_id = rp.recurrent_handle,
        };
    }

    /// Match the longest prefix of `tokens` at `page_size` granularity, copying matched physical
    /// page IDs into `out_pages` and touching LRU timestamps along the restored path.
    /// Delegates the final restored position to `restore_point.restorePoint` so KV and recurrent
    /// state always restore to the same position.
    /// Does not allocate or split edges; call `pinMatch` to split (if mid-edge) and pin.
    pub fn matchPrefix(self: *RadixPrefixCache, tokens: []const i32, out_pages: []u32) PrefixMatch {
        const ps: usize = self.page_size;
        const max_pages = @min(tokens.len / ps, out_pages.len);
        if (max_pages == 0) return .{};

        var cur: Handle = Handle.invalid;
        var page_off: usize = 0;
        var raw_leaf: Handle = Handle.invalid;
        var raw_edge_pages: usize = 0;
        var raw_exact: u8 = 1;
        var last_ssm: u64 = 0;
        var last_ssm_node: Handle = Handle.invalid;
        var last_ssm_pages: usize = 0;

        while (page_off < max_pages) {
            const rem_toks = tokens[page_off * ps .. max_pages * ps];
            const first_blk = rem_toks[0..ps];
            const first_hash = hashBlock(first_blk);
            const ch = self.findChildByFirstBlock(cur, first_blk, first_hash) orelse break;
            const cn = self.nodes.resolve(ch) orelse break;
            const k = self.matchingBlocks(cn.tokens.items, rem_toks);
            if (k == 0) break;

            @memcpy(out_pages[page_off .. page_off + k], cn.pages.items[0..k]);
            page_off += k;
            raw_leaf = ch;
            raw_edge_pages = k;

            if (k < cn.pages.items.len) {
                raw_exact = 0;
                break;
            }
            raw_exact = 1;
            if (cn.ssm_checkpoint_id != 0) {
                last_ssm = cn.ssm_checkpoint_id;
                last_ssm_node = ch;
                last_ssm_pages = page_off;
            }
            cur = ch;
        }

        const raw_tokens: u32 = @intCast(page_off * ps);
        const cp_buf = [_]RecurrentCheckpoint{.{
            .token_pos = @intCast(last_ssm_pages * ps),
            .state_handle = last_ssm,
        }};
        const cps: []const RecurrentCheckpoint = if (last_ssm != 0) &cp_buf else &.{};
        const rp = restore_point.restorePoint(self.state_kinds, raw_tokens, cps);
        if (rp.token_pos == 0) return .{};

        self.tick += 1;
        const now = self.tick;

        if (rp.token_pos < raw_tokens) {
            std.debug.assert(last_ssm_node.isValid() and rp.token_pos == last_ssm_pages * ps);
            self.touchChain(last_ssm_node, now);
            const ssm_edge_pages: u32 = @intCast(self.nodes.resolve(last_ssm_node).?.pages.items.len);
            return .{
                .leaf_node = last_ssm_node,
                .ssm_checkpoint_id = rp.recurrent_handle,
                .matched_tokens = rp.token_pos,
                .matched_pages = @intCast(last_ssm_pages),
                .edge_matched_pages = ssm_edge_pages,
                .exact_node_boundary = 1,
            };
        }

        self.touchChain(raw_leaf, now);
        return .{
            .leaf_node = raw_leaf,
            .ssm_checkpoint_id = rp.recurrent_handle,
            .matched_tokens = rp.token_pos,
            .matched_pages = @intCast(page_off),
            .edge_matched_pages = @intCast(raw_edge_pages),
            .exact_node_boundary = raw_exact,
        };
    }

    /// Pin the exact prefix returned by `matchPrefix`. If the match stopped mid-edge, splits
    /// the edge first so ONLY the matched prefix pages are pinned (unmatched suffix remains
    /// unpinned and evictable). Returns a per-holder pin `Handle` to be passed to `unpinChain`,
    /// or `Handle.invalid` when `m.matched_pages == 0` and `!m.leaf_node.isValid()`.
    pub fn pinMatch(self: *RadixPrefixCache, m: PrefixMatch) Error!Handle {
        if (m.matched_pages == 0) {
            if (!m.leaf_node.isValid()) return Handle.invalid;
            return Error.StaleHandle;
        }
        const node = self.nodes.resolve(m.leaf_node) orelse return Error.StaleHandle;
        var target = m.leaf_node;
        const node_pages = node.pages.items.len;
        if (m.exact_node_boundary == 0) {
            if (m.edge_matched_pages == 0 or m.edge_matched_pages > node_pages) {
                return Error.StaleHandle;
            }
            if (m.edge_matched_pages < node_pages) {
                target = try self.splitNode(target, m.edge_matched_pages);
            }
        }
        return self.pinChain(target);
    }

    /// Insert a page-aligned token prefix and its physical KV `page_ids` into the radix tree.
    /// Existing identical prefix blocks are reused (their original `page_id`s are preserved);
    /// diverging compressed edges are split cleanly on the divergence block boundary.
    pub fn insertPrefix(
        self: *RadixPrefixCache,
        tokens: []const i32,
        page_ids: []const u32,
    ) Error!InsertResult {
        return self.insertPrefixWithSsm(tokens, page_ids, 0);
    }

    /// Same as `insertPrefix`, optionally attaching an SSM/GDN checkpoint handle to the leaf. Without `state_handles`
    /// the cache refuses such a handle (`StateHandleUnsupported`).
    pub fn insertPrefixWithSsm(
        self: *RadixPrefixCache,
        tokens: []const i32,
        page_ids: []const u32,
        ssm_checkpoint_id: u64,
    ) Error!InsertResult {
        if (!self.state_kinds.hasRecurrent() and ssm_checkpoint_id != 0) {
            return Error.InvalidConfig;
        }
        const ps: usize = self.page_size;
        const full_pages = @min(tokens.len / ps, page_ids.len);
        if (ssm_checkpoint_id != 0) {
            const table = self.state_handles orelse return Error.StateHandleUnsupported;
            table.reserve(self.allocator) catch return Error.OutOfMemory;
        }
        if (full_pages == 0) return .{};

        self.tick += 1;
        const now = self.tick;

        var cur: Handle = Handle.invalid;
        var page_off: usize = 0;
        var reused: u32 = 0;

        while (page_off < full_pages) {
            const rem_toks = tokens[page_off * ps .. full_pages * ps];
            const first_blk = rem_toks[0..ps];
            const first_hash = hashBlock(first_blk);

            if (self.findChildByFirstBlock(cur, first_blk, first_hash)) |ch| {
                const cn = self.nodes.resolve(ch).?;
                const k = self.matchingBlocks(cn.tokens.items, rem_toks);
                const cn_len = cn.pages.items.len;
                if (k < cn_len) {
                    const prefix_handle = try self.splitNode(ch, k);
                    self.nodes.resolve(prefix_handle).?.last_access_tick = now;
                    cur = prefix_handle;
                    page_off += k;
                    reused += @intCast(k);
                    continue;
                }
                cn.last_access_tick = now;
                cur = ch;
                page_off += k;
                reused += @intCast(k);
                continue;
            }

            // No matching child: insert all remaining pages as ONE compressed edge node.
            const rem_pages = full_pages - page_off;
            var tok_copy: std.ArrayListUnmanaged(i32) = .empty;
            errdefer tok_copy.deinit(self.allocator);
            tok_copy.appendSlice(self.allocator, rem_toks) catch return Error.OutOfMemory;

            var page_copy: std.ArrayListUnmanaged(u32) = .empty;
            errdefer page_copy.deinit(self.allocator);
            page_copy.appendSlice(self.allocator, page_ids[page_off..full_pages]) catch return Error.OutOfMemory;

            // Reserve parent's child list slot before acquiring node so we never leave an orphan.
            const p_children = self.childrenOf(cur);
            p_children.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;

            const edge_bytes = @as(u64, rem_pages) * self.bytes_per_page;
            const new_handle = self.nodes.acquire(self.allocator, .{
                .parent = cur,
                .first_block_hash = first_hash,
                .tokens = tok_copy,
                .pages = page_copy,
                .children = .empty,
                .pin_count = 0,
                .bytes = edge_bytes,
                .last_access_tick = now,
            }) catch return Error.OutOfMemory;
            self.setStateHandle(self.nodes.resolve(new_handle).?, ssm_checkpoint_id);

            p_children.appendAssumeCapacity(new_handle);

            self.resident_bytes += edge_bytes;
            self.reclaimable_bytes += edge_bytes;
            self.cached_pages += @intCast(rem_pages);
            self.alive_nodes += 1;

            return .{
                .leaf_node = new_handle,
                .inserted_bytes = edge_bytes,
                .inserted_pages = @intCast(rem_pages),
                .reused_pages = reused,
                .matched_tokens = @intCast(full_pages * ps),
            };
        }

        // Entire sequence matched existing nodes.
        if (cur.isValid() and ssm_checkpoint_id != 0) {
            self.setStateHandle(self.nodes.resolve(cur).?, ssm_checkpoint_id);
        }
        return .{
            .leaf_node = cur,
            .inserted_bytes = 0,
            .inserted_pages = 0,
            .reused_pages = reused,
            .matched_tokens = @intCast(full_pages * ps),
        };
    }

    /// Pin all live nodes from `leaf_node` up to root (exclusive) so they cannot be evicted.
    /// Returns a fresh per-holder pin `Handle` (consumed by `unpinChain`), or `Error.StaleHandle`
    /// if `leaf_node` is invalid, evicted, or from an older generation.
    pub fn pinChain(self: *RadixPrefixCache, leaf_node: Handle) Error!Handle {
        if (self.nodes.resolve(leaf_node) == null) return Error.StaleHandle;
        const raw_pin = self.pins.acquire(self.allocator, .{ .node = leaf_node }) catch return Error.OutOfMemory;

        var cur = leaf_node;
        while (cur.isValid()) {
            const n = self.nodes.resolve(cur) orelse break;
            if (n.pin_count == 0) {
                self.reclaimable_bytes -|= n.bytes;
            }
            n.pin_count += 1;
            cur = n.parent;
        }
        return encodePinHandle(raw_pin);
    }

    /// Consume a per-holder pin `Handle` issued by `pinChain` or `pinMatch`, decrementing
    /// `pin_count` from the pinned node up to root (exclusive).
    /// Returns `Error.StaleHandle` (mutating nothing) if `pin_handle` was already unpinned,
    /// invalid, a node handle instead of a pin handle, or never issued by this cache.
    pub fn unpinChain(self: *RadixPrefixCache, pin_handle: Handle) Error!void {
        const raw_pin = decodePinHandle(pin_handle) orelse return Error.StaleHandle;
        const rec = self.pins.retireTake(raw_pin) orelse return Error.StaleHandle;

        var cur = rec.node;
        while (cur.isValid()) {
            const n = self.nodes.resolve(cur) orelse break;
            std.debug.assert(n.pin_count > 0);
            n.pin_count -= 1;
            if (n.pin_count == 0) {
                self.reclaimable_bytes += n.bytes;
            }
            cur = n.parent;
        }
    }

    /// Pick the oldest unpinned live leaf node (lowest `last_access_tick`, lowest slot tie-break).
    fn findLruLeaf(self: *const RadixPrefixCache) ?Handle {
        var best_handle: ?Handle = null;
        var best_tick: u64 = std.math.maxInt(u64);
        var it = self.nodes.liveIterator();
        while (it.next()) |entry| {
            const n = entry.value;
            if (n.pin_count > 0) continue;
            if (n.children.items.len > 0) continue;
            if (best_handle == null or n.last_access_tick < best_tick) {
                best_tick = n.last_access_tick;
                best_handle = entry.handle;
            }
        }
        return best_handle;
    }

    fn destroyLeafNode(self: *RadixPrefixCache, vic_handle: Handle) void {
        const vic = self.nodes.resolve(vic_handle) orelse return;
        std.debug.assert(vic.pin_count == 0);
        const parent_handle = vic.parent;
        self.setStateHandle(vic, 0);
        vic.deinitBuffers(self.allocator);
        vic.* = .{};

        // Remove from parent's children list.
        const p_children = self.childrenOf(parent_handle);
        for (p_children.items, 0..) |ch, ci| {
            if (Handle.eql(ch, vic_handle)) {
                _ = p_children.swapRemove(ci);
                break;
            }
        }

        if (self.alive_nodes > 0) self.alive_nodes -= 1;
        std.debug.assert(self.nodes.retire(vic_handle));
    }

    /// Evict unpinned leaf pages in strict LRU order until at least `want_bytes` have been freed
    /// (or no unpinned leaves remain). Optionally collects freed physical KV page IDs into
    /// `out_freed_pages` (capped at `out_freed_pages.len` when provided and `cap_by_buffer` is true).
    fn evictInternal(
        self: *RadixPrefixCache,
        want_bytes: u64,
        out_freed_pages: ?[]u32,
        cap_by_buffer: bool,
    ) TrimResult {
        var res: TrimResult = .{};
        if (want_bytes == 0) return res;

        const ps: usize = self.page_size;
        while (res.freed_bytes < want_bytes) {
            const buf_rem: usize = if (out_freed_pages) |buf|
                (if (@as(usize, res.freed_pages) < buf.len) buf.len - @as(usize, res.freed_pages) else 0)
            else
                std.math.maxInt(usize);
            if (cap_by_buffer and buf_rem == 0) break;

            const vic_handle = self.findLruLeaf() orelse break;
            const vic = self.nodes.resolve(vic_handle).?;
            const remaining_bytes = want_bytes - res.freed_bytes;
            const need_pages_u64 = std.math.divCeil(u64, remaining_bytes, self.bytes_per_page) catch std.math.maxInt(u64);
            var take_pages: usize = @intCast(@min(need_pages_u64, @as(u64, vic.pages.items.len)));
            if (cap_by_buffer) {
                take_pages = @min(take_pages, buf_rem);
            }
            if (take_pages == 0) break;

            // Pop `take_pages` from the tail of this compressed leaf edge (preserving prefix order).
            const keep_pages = vic.pages.items.len - take_pages;
            if (out_freed_pages) |buf| {
                var i: usize = 0;
                while (i < take_pages) : (i += 1) {
                    const dst = @as(usize, res.freed_pages) + i;
                    if (dst < buf.len) {
                        // Evict from tail back-to-front deterministically.
                        buf[dst] = vic.pages.items[vic.pages.items.len - 1 - i];
                    }
                }
            }

            const delta_bytes = @as(u64, take_pages) * self.bytes_per_page;
            self.resident_bytes -|= delta_bytes;
            self.reclaimable_bytes -|= delta_bytes;
            self.cached_pages -= @intCast(take_pages);
            res.freed_bytes += delta_bytes;
            res.freed_pages += @intCast(take_pages);

            if (keep_pages == 0) {
                self.destroyLeafNode(vic_handle);
                res.evicted_nodes += 1;
            } else {
                // O(1) allocation-free shrink of compressed leaf edge; invalidate end-of-edge SSM checkpoint.
                vic.tokens.shrinkRetainingCapacity(keep_pages * ps);
                vic.pages.shrinkRetainingCapacity(keep_pages);
                vic.bytes -= delta_bytes;
                self.setStateHandle(vic, 0);
            }
        }
        return res;
    }

    /// Evict unpinned leaf blocks in deterministic LRU order until at least `want_bytes` are freed
    /// (or all unpinned entries are evicted). Returns actual `freed_bytes`.
    pub fn trim(self: *RadixPrefixCache, want_bytes: u64) u64 {
        return self.evictInternal(want_bytes, null, false).freed_bytes;
    }

    /// Evict unpinned leaf blocks in deterministic LRU order up to `want_bytes`, returning the full
    /// `TrimResult` summary (`freed_bytes`, `freed_pages`, `evicted_nodes`).
    pub fn trimSummary(self: *RadixPrefixCache, want_bytes: u64) TrimResult {
        return self.evictInternal(want_bytes, null, false);
    }

    /// Evict unpinned leaf blocks up to `want_bytes` AND collect freed physical KV page IDs
    /// into `out_freed_pages` (never evicting more pages than `out_freed_pages` can hold,
    /// so no physical KV page ID is ever dropped).
    pub fn trimCollect(self: *RadixPrefixCache, want_bytes: u64, out_freed_pages: []u32) TrimResult {
        return self.evictInternal(want_bytes, out_freed_pages, true);
    }

    /// Evict up to `out_freed_pages.len` unpinned leaf blocks in deterministic LRU order.
    /// Returns the number of evicted physical page IDs written to `out_freed_pages`.
    pub fn evictLru(self: *RadixPrefixCache, out_freed_pages: []u32) usize {
        if (out_freed_pages.len == 0) return 0;
        const max_bytes = @as(u64, out_freed_pages.len) *| self.bytes_per_page;
        return self.evictInternal(max_bytes, out_freed_pages, true).freed_pages;
    }

    /// Total resident cached bytes across all live nodes (pinned + unpinned).
    pub fn evictableBytes(self: *const RadixPrefixCache) u64 {
        return self.resident_bytes;
    }

    /// Total bytes provably freeable right now (excludes all pinned nodes & their ancestors).
    pub fn reclaimableBytes(self: *const RadixPrefixCache) u64 {
        return self.reclaimable_bytes;
    }

    /// Total resident bytes pinned by active in-flight holders.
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

    pub fn activePinCount(self: *const RadixPrefixCache) usize {
        return self.pins.live_count;
    }

    pub fn nodePinCount(self: *const RadixPrefixCache, node_handle: Handle) u32 {
        const n = self.nodes.resolve(node_handle) orelse return 0;
        return n.pin_count;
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
