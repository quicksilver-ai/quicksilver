// SPDX-License-Identifier: Apache-2.0

//! Comprehensive headless unit tests for `quickbatch`:
//! - `RadixPrefixCache`: compressed edges, mid-edge split, longest match, generation-tagged node
//!   handles (#389), per-holder pin handles (#388), deterministic LRU eviction, tail-shrinking
//!   `trim`, and exact `evictable` vs `reclaimable` invariants.
//! - `SlotPool`: generation-tagged `Handle` lifecycle (#406), `maxInt(u32)` retirement & table
//!   growth, ref-counted KV pages, SSM/GDN checkpoint rollback on speculative rejection, and O(1)
//!   dense active-slot compaction.
//! - `Scheduler`: memory admission (`Bill.fitsAfterEviction`), restore-before-evict, chunked
//!   prefill + decode interleaving (count & wall-time share), priority/background fairness +
//!   anti-starvation, exclusive single-flight, handle-checked commits (including reused
//!   `request_id` rejection), B=64 saturated batch packing + cancellation, and 100% page/memory
//!   conservation.
//! - `c_abi`: pinned `@sizeOf`/`@offsetOf` assertions, `cabi_error.auditExports` /
//!   `auditHeaderDeclarations` / `auditNonExportModule`, `qb_last_error()` diagnostics, and full
//!   C ABI v2 functional round-trips.

const std = @import("std");
const cabi_error = @import("cabi_error");
const qb = @import("quickbatch");
const qc = @import("quickcache");
const c_abi = qb.c_abi;
const Handle = qb.Handle;

// ── 1. Radix Prefix Cache Tests ──────────────────────────────────────────────

test "quickbatch.radix_cache: compressed insert, mid-edge split, handle stability, and SSM checkpoints" {
    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
    defer cache.deinit();

    // Insert a 3-page compressed edge [1..12] -> pages [10, 11, 12] with SSM handle 0xA001.
    const p1 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const ins1 = try cache.insertPrefixWithSsm(&p1, &.{ 10, 11, 12 }, 0xA001);
    try std.testing.expect(ins1.leaf_node.isValid());
    try std.testing.expectEqual(@as(u32, 3), ins1.inserted_pages);
    try std.testing.expectEqual(@as(u32, 0), ins1.reused_pages);
    try std.testing.expectEqual(@as(u64, 3072), ins1.inserted_bytes);
    try std.testing.expectEqual(@as(usize, 1), cache.aliveNodeCount());

    // Pin p1 BEFORE splitting to verify existing leaf handle & pin handle stay valid across mid-edge split.
    const pin1 = try cache.pinChain(ins1.leaf_node);
    try std.testing.expect(pin1.isValid());
    try std.testing.expectEqual(@as(u64, 3072), cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 0), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 3072), cache.pinnedBytes());

    // Insert diverging p2 sharing page 0 [1,2,3,4], diverging at page 1 [90,91,92,93].
    // Must split p1's compressed edge into prefix([1..4], page 10) -> suffix([5..12], pages [11, 12])
    // AND inherit p1's pin_count onto the newly created prefix parent!
    const p2 = [_]i32{ 1, 2, 3, 4, 90, 91, 92, 93 };
    const ins2 = try cache.insertPrefixWithSsm(&p2, &.{ 999, 20 }, 0xB002);
    try std.testing.expectEqual(@as(u32, 1), ins2.reused_pages);
    try std.testing.expectEqual(@as(u32, 1), ins2.inserted_pages);
    try std.testing.expectEqual(@as(usize, 3), cache.aliveNodeCount());
    try std.testing.expectEqual(@as(usize, 4), cache.cachedPageCount());

    // Only p2's new unpinned leaf (page 20, 1024 bytes) is reclaimable; p1's prefix+suffix remain pinned!
    try std.testing.expectEqual(@as(u64, 4096), cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 1024), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 3072), cache.pinnedBytes());

    // Match p2: must reuse original page 10 (NOT 999) + page 20, and restore SSM 0xB002.
    var matched: [4]u32 = undefined;
    const m2 = cache.matchPrefix(&p2, &matched);
    try std.testing.expectEqual(@as(u32, 2), m2.matched_pages);
    try std.testing.expectEqual(@as(u32, 8), m2.matched_tokens);
    try std.testing.expectEqual(@as(u8, 1), m2.exact_node_boundary);
    try std.testing.expectEqual(@as(u64, 0xB002), m2.ssm_checkpoint_id);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20 }, matched[0..2]);

    // Match p1: still returns [10, 11, 12] and SSM 0xA001.
    const m1 = cache.matchPrefix(&p1, &matched);
    try std.testing.expectEqual(@as(u32, 3), m1.matched_pages);
    try std.testing.expectEqual(@as(u64, 0xA001), m1.ssm_checkpoint_id);
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12 }, matched[0..3]);

    // Unpinning original `pin1` (still valid across split!) must unpin BOTH suffix AND split prefix!
    try cache.unpinChain(pin1);
    try std.testing.expectEqual(@as(u64, 4096), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 0), cache.pinnedBytes());
    try std.testing.expectEqual(@as(usize, 0), cache.activePinCount());
}

test "quickbatch.radix_cache: mid-edge pinMatch splits so unmatched suffix stays reclaimable" {
    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 2048, 0, .attention_only);
    defer cache.deinit();

    // 3-page compressed edge [1..12] -> pages [1, 2, 3].
    const long_seq = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    _ = try cache.insertPrefix(&long_seq, &.{ 1, 2, 3 });

    // Query shares only first page [1,2,3,4], diverges on page 2.
    const query = [_]i32{ 1, 2, 3, 4, 77, 78, 79, 80 };
    var out_pages: [4]u32 = undefined;
    const m = cache.matchPrefix(&query, &out_pages);
    try std.testing.expectEqual(@as(u32, 1), m.matched_pages);
    try std.testing.expectEqual(@as(u8, 0), m.exact_node_boundary);
    try std.testing.expectEqual(@as(u32, 1), m.edge_matched_pages);
    try std.testing.expectEqual(@as(u32, 1), out_pages[0]);

    // Prompt-aware reclaimable bytes must withhold ONLY the 1 matched page (2048 B), leaving 4096 B!
    try std.testing.expectEqual(@as(u64, 6144), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 4096), cache.reclaimableBytesFor(&query));

    // `pinMatch` splits the edge and pins ONLY page 1; pages 2 and 3 remain reclaimable!
    const pin = try cache.pinMatch(m);
    try std.testing.expect(pin.isValid());
    try std.testing.expectEqual(@as(u64, 2048), cache.pinnedBytes());
    try std.testing.expectEqual(@as(u64, 4096), cache.reclaimableBytes());

    // Trim all reclaimable bytes: must evict pages 3 and 2 (tail-first) and keep pinned page 1.
    var freed: [4]u32 = undefined;
    const tr = cache.trimCollect(std.math.maxInt(u64), &freed);
    try std.testing.expectEqual(@as(u64, 4096), tr.freed_bytes);
    try std.testing.expectEqual(@as(u32, 2), tr.freed_pages);
    try std.testing.expectEqualSlices(u32, &.{ 3, 2 }, freed[0..2]);
    try std.testing.expectEqual(@as(usize, 1), cache.cachedPageCount());
    try std.testing.expectEqual(@as(u64, 0), cache.reclaimableBytes());

    try cache.unpinChain(pin);
    try std.testing.expectEqual(@as(u64, 2048), cache.trim(std.math.maxInt(u64)));
    try std.testing.expectEqual(@as(usize, 0), cache.cachedPageCount());
}

test "quickbatch.radix_cache: deterministic LRU order, partial leaf tail-trim, and reclaimableFor" {
    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 2, 1000, 0, .attention_only);
    defer cache.deinit();

    const a = [_]i32{ 1, 2, 3, 4, 5, 6 }; // 3 pages -> [10, 11, 12], older tick
    const b = [_]i32{ 9, 10, 11, 12 }; // 2 pages -> [20, 21], newer tick
    _ = try cache.insertPrefix(&a, &.{ 10, 11, 12 });
    _ = try cache.insertPrefix(&b, &.{ 20, 21 });

    // `reclaimableBytesFor(a)` must exclude all 3000 bytes of `a`, crediting only `b` (2000 bytes).
    try std.testing.expectEqual(@as(u64, 5000), cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 5000), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 2000), cache.reclaimableBytesFor(&a));
    try std.testing.expectEqual(@as(u64, 3000), cache.reclaimableBytesFor(&b));

    // Touch `a` so `b` becomes the LRU victim!
    var tmp: [4]u32 = undefined;
    _ = cache.matchPrefix(&a, &tmp);

    // Partial trim of 1000 bytes must tail-shrink `b` (evicting page 21 only, keeping page 20).
    var freed: [4]u32 = undefined;
    const t1 = cache.trimCollect(1000, &freed);
    try std.testing.expectEqual(@as(u64, 1000), t1.freed_bytes);
    try std.testing.expectEqual(@as(u32, 1), t1.freed_pages);
    try std.testing.expectEqual(@as(u32, 0), t1.evicted_nodes);
    try std.testing.expectEqual(@as(u32, 21), freed[0]);
    try std.testing.expectEqual(@as(usize, 4), cache.cachedPageCount());

    // Prefix [9, 10] of `b` still hits page 20!
    const mb = cache.matchPrefix(&b, &tmp);
    try std.testing.expectEqual(@as(u32, 1), mb.matched_pages);
    try std.testing.expectEqual(@as(u32, 20), tmp[0]);

    // Now `b` was touched more recently than `a`, so next trim evicts `a` first (pages 12, 11, 10).
    const t2 = cache.trimCollect(2500, &freed);
    try std.testing.expectEqual(@as(u64, 3000), t2.freed_bytes);
    try std.testing.expectEqual(@as(u32, 3), t2.freed_pages);
    try std.testing.expectEqual(@as(u32, 1), t2.evicted_nodes);
    try std.testing.expectEqualSlices(u32, &.{ 12, 11, 10 }, freed[0..3]);
}

test "quickbatch.radix_cache (#389): stale evicted node handle cannot pin or corrupt reused live node" {
    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 2, 1000, 0, .attention_only);
    defer cache.deinit();

    const a = [_]i32{ 1, 2 };
    const b = [_]i32{ 9, 10 };
    const ins_a = try cache.insertPrefix(&a, &.{10});
    var tmp: [2]u32 = undefined;
    const match_a = cache.matchPrefix(&a, &tmp);

    // Evict node A, freeing slot 0 in `SlotTable(Node)`.
    try std.testing.expectEqual(@as(u64, 1000), cache.trim(1000));

    // Insert node B, reusing table slot 0 at a bumped generation.
    const ins_b = try cache.insertPrefix(&b, &.{20});
    try std.testing.expectEqual(ins_a.leaf_node.slot, ins_b.leaf_node.slot);
    try std.testing.expect(ins_a.leaf_node.generation != ins_b.leaf_node.generation);
    try std.testing.expect(!Handle.eql(ins_a.leaf_node, ins_b.leaf_node));

    // Pin live node B.
    const pin_b = try cache.pinChain(ins_b.leaf_node);
    try std.testing.expectEqual(@as(u64, 1000), cache.pinnedBytes());

    // Stale handles from evicted node A and cross-domain handles (node -> unpinChain, pin -> pinChain)
    // must all fail with `StaleHandle` without disturbing B.
    try std.testing.expectError(error.StaleHandle, cache.pinChain(ins_a.leaf_node));
    try std.testing.expectError(error.StaleHandle, cache.pinMatch(match_a));
    try std.testing.expectError(error.StaleHandle, cache.unpinChain(ins_a.leaf_node));
    try std.testing.expectError(error.StaleHandle, cache.unpinChain(ins_b.leaf_node));
    try std.testing.expectError(error.StaleHandle, cache.pinChain(pin_b));
    try std.testing.expectError(error.StaleHandle, cache.pinChain(Handle.invalid));
    try std.testing.expectError(error.StaleHandle, cache.unpinChain(Handle.invalid));
    try std.testing.expectEqual(@as(u64, 1000), cache.pinnedBytes());
    try std.testing.expectEqual(@as(u32, 1), cache.nodePinCount(ins_b.leaf_node));

    // Cleanly unpin B.
    try cache.unpinChain(pin_b);
    try std.testing.expectEqual(@as(u64, 0), cache.pinnedBytes());
    try std.testing.expectEqual(@as(u64, 1000), cache.reclaimableBytes());
}

test "quickbatch.radix_cache (#388): double unpinChain refuses stale pin handle and preserves sibling ancestor pin" {
    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 2, 1000, 0, .attention_only);
    defer cache.deinit();

    // Shared parent P=[1,2] (page 10) with two sibling leaves A=[3,4] (page 20) and B=[9,9] (page 30).
    const sA = [_]i32{ 1, 2, 3, 4 };
    const sB = [_]i32{ 1, 2, 9, 9 };
    const insA = try cache.insertPrefix(&sA, &.{ 10, 20 });
    const insB = try cache.insertPrefix(&sB, &.{ 10, 30 });

    // Holder 1 pins and unpins A.
    const pinA = try cache.pinChain(insA.leaf_node);
    try cache.unpinChain(pinA);

    // Holder 2 pins B (pins B + shared parent P -> 2000 pinned, 1000 reclaimable for A).
    const pinB = try cache.pinChain(insB.leaf_node);
    try std.testing.expectEqual(@as(u64, 2000), cache.pinnedBytes());
    try std.testing.expectEqual(@as(u64, 1000), cache.reclaimableBytes());

    // Stale second unpin of A MUST fail with `StaleHandle` and MUST NOT touch shared parent P!
    try std.testing.expectError(error.StaleHandle, cache.unpinChain(pinA));
    try std.testing.expectEqual(@as(u64, 2000), cache.pinnedBytes());
    try std.testing.expectEqual(@as(u64, 1000), cache.reclaimableBytes());

    // Trim must evict ONLY unpinned A (page 20), NEVER shared parent P (page 10) or B (page 30)!
    var freed: [4]u32 = undefined;
    const tr = cache.trimCollect(std.math.maxInt(u64), &freed);
    try std.testing.expectEqual(@as(u32, 1), tr.freed_pages);
    try std.testing.expectEqual(@as(u32, 20), freed[0]);
    try std.testing.expectEqual(@as(u64, 2000), cache.pinnedBytes());

    // Two concurrent pin holders on the same leaf get distinct pin handles; unpinning one twice
    // cannot release the other holder's pin.
    const pinB2 = try cache.pinChain(insB.leaf_node);
    try std.testing.expect(!Handle.eql(pinB, pinB2));
    try std.testing.expectEqual(@as(u32, 2), cache.nodePinCount(insB.leaf_node));
    try cache.unpinChain(pinB);
    try std.testing.expectError(error.StaleHandle, cache.unpinChain(pinB));
    try std.testing.expectEqual(@as(u32, 1), cache.nodePinCount(insB.leaf_node));
    try std.testing.expectEqual(@as(u64, 2000), cache.pinnedBytes());

    try cache.unpinChain(pinB2);
    try std.testing.expectEqual(@as(u64, 0), cache.pinnedBytes());
    try std.testing.expectEqual(@as(u64, 2000), cache.reclaimableBytes());
}

// ── 2. Slot Pool & KV/SSM Page Manager Tests ─────────────────────────────────

test "quickbatch.slot_pool: strict lifecycle, speculative rollback, SSM restore, and O(1) compaction" {
    var pool = try qb.SlotPool.init(std.testing.allocator, .{
        .max_slots = 4,
        .total_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer pool.deinit();

    const prompt = [_]i32{ 10, 20, 30, 40 }; // 1 full page
    const s0 = try pool.acquire(100, &prompt, 16, 1, 0);
    const s1 = try pool.acquire(101, &prompt, 16, 1, 0);
    const s2 = try pool.acquire(102, &prompt, 16, 1, 0);
    try std.testing.expectEqual(@as(usize, 3), pool.activeSlots().len);
    try std.testing.expectEqual(@as(usize, 3), pool.prefillingSlots().len);
    try std.testing.expectEqual(@as(usize, 0), pool.decodingSlots().len);

    // Illegal transition: cannot release a `.prefilling` slot directly without `.finishing`.
    try std.testing.expectError(error.InvalidTransition, pool.release(s0));

    // Prefill s0 with SSM checkpoint at pos 4, transition to decoding.
    try pool.advancePrefill(s0, 4, 0x1111);
    try pool.transition(s0, .decoding);
    try std.testing.expectEqual(@as(usize, 2), pool.prefillingSlots().len);
    try std.testing.expectEqual(@as(usize, 1), pool.decodingSlots().len);
    try std.testing.expect(Handle.eql(s0, pool.decodingSlots()[0]));

    // Decode 6 speculative tokens onto s0 (kv_len: 4 -> 7 -> 10, crossing from 1 page -> 3 pages).
    try pool.appendDecodedTokens(s0, &.{ 50, 51, 52 }, 0x2222); // pos 7 (2 pages)
    try pool.appendDecodedTokens(s0, &.{ 53, 54, 55 }, 0x3333); // pos 10 (3 pages)
    const slot0 = try pool.getConst(s0);
    try std.testing.expectEqual(@as(u32, 10), slot0.kv_len);
    try std.testing.expectEqual(@as(usize, 3), slot0.pageTable().len);
    try std.testing.expectEqual(@as(u32, 13), pool.freePageCount());

    // Speculative rejection: reject last 3 tokens (kv_len 10 -> 7, pages 3 -> 2, SSM -> 0x2222).
    const rb1 = try pool.rewindSpeculative(s0, 3);
    try std.testing.expectEqual(@as(u32, 7), rb1.new_kv_len);
    try std.testing.expectEqual(@as(u32, 3), rb1.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rb1.freed_pages);
    try std.testing.expectEqual(@as(u32, 7), rb1.checkpoint_pos);
    try std.testing.expectEqual(@as(u64, 0x2222), rb1.restored_ssm_handle);
    try std.testing.expectEqual(@as(u32, 14), pool.freePageCount());
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40, 50, 51, 52 }, slot0.tokenHistory());

    // Reject 10 more tokens: must clamp safely at `prompt_len` (4), restoring SSM 0x1111 and 1 page!
    const rb2 = try pool.rewindSpeculative(s0, 10);
    try std.testing.expectEqual(@as(u32, 4), rb2.new_kv_len);
    try std.testing.expectEqual(@as(u32, 3), rb2.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rb2.freed_pages);
    try std.testing.expectEqual(@as(u32, 4), rb2.checkpoint_pos);
    try std.testing.expectEqual(@as(u64, 0x1111), rb2.restored_ssm_handle);
    try std.testing.expectEqual(@as(u32, 15), pool.freePageCount());

    // Test O(1) swap-remove compaction when releasing middle slot `s1` and `s0`.
    try pool.transition(s1, .finishing);
    try pool.release(s1);
    try std.testing.expectEqual(@as(usize, 2), pool.activeSlots().len);
    try std.testing.expectEqual(@as(usize, 1), pool.prefillingSlots().len);
    try std.testing.expect(Handle.eql(s2, pool.prefillingSlots()[0]));

    try pool.transition(s0, .finishing);
    try pool.release(s0);
    try pool.releaseImmediate(s2);
    try std.testing.expectEqual(@as(usize, 0), pool.activeSlots().len);
    try std.testing.expectEqual(@as(u32, 16), pool.freePageCount());

    // Re-acquiring bumps generation so stale handles are distinct and refused.
    const s_reused = try pool.acquire(200, &prompt, 4, 1, 0);
    try std.testing.expect(s_reused.generation >= 2);
    try std.testing.expect(!Handle.eql(s0, s_reused));
    try pool.releaseImmediate(s_reused);
}

test "quickbatch.slot_pool (#406): stale handle refused across reuse and maxInt(u32) retirement grows table" {
    var pool = try qb.SlotPool.init(std.testing.allocator, .{
        .max_slots = 2,
        .total_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer pool.deinit();

    const p = [_]i32{ 1, 2, 3, 4 };
    const h1 = try pool.acquire(101, &p, 4, 1, 0);
    try pool.transition(h1, .finishing);
    try pool.release(h1);

    // Reacquire reuses slot 0 with bumped generation -> h2 != h1.
    const h2 = try pool.acquire(202, &p, 4, 1, 0);
    try std.testing.expectEqual(h1.slot, h2.slot);
    try std.testing.expect(h1.generation != h2.generation);
    try std.testing.expect(!Handle.eql(h1, h2));

    // Every mutator & reader on stale h1 MUST fail with `StaleHandle` without mutating h2.
    try std.testing.expectError(error.StaleHandle, pool.get(h1));
    try std.testing.expectError(error.StaleHandle, pool.getConst(h1));
    try std.testing.expectError(error.StaleHandle, pool.transition(h1, .decoding));
    try std.testing.expectError(error.StaleHandle, pool.advancePrefill(h1, 4, 0x99));
    try std.testing.expectError(error.StaleHandle, pool.appendDecodedTokens(h1, &.{7}, 0));
    try std.testing.expectError(error.StaleHandle, pool.rollbackTo(h1, 0));
    try std.testing.expectError(error.StaleHandle, pool.rewindSpeculative(h1, 1));
    try std.testing.expectError(error.StaleHandle, pool.release(h1));
    try std.testing.expectError(error.StaleHandle, pool.releaseImmediate(h1));
    try std.testing.expectEqual(@as(u64, 202), (try pool.getConst(h2)).request_id);
    try std.testing.expectEqual(qb.SlotPhase.prefilling, (try pool.getConst(h2)).phase);

    // Retire slot 0 and slot 1 at `maxInt(u32)`: table grows past `max_slots` (slot index >= 2)
    // while keeping full live capacity (`max_slots == 2`) without wrapping generations.
    const h2_max = pool.slots.setGenerationForTest(h2, std.math.maxInt(u32));
    (try pool.get(h2_max)).handle = h2_max;
    try pool.releaseImmediate(h2_max);

    const h3 = try pool.acquire(303, &p, 4, 1, 0);
    try std.testing.expect(h3.slot != h2_max.slot);
    const h3_max = pool.slots.setGenerationForTest(h3, std.math.maxInt(u32));
    (try pool.get(h3_max)).handle = h3_max;
    try pool.releaseImmediate(h3_max);

    // Table now has 2 permanently retired slots; acquiring 2 simultaneous live slots MUST succeed
    // at table slot indices >= 2 (proving no `[h.slot]` indexing bounded by `max_slots`).
    const live_a = try pool.acquire(401, &p, 4, 1, 0);
    const live_b = try pool.acquire(402, &p, 4, 1, 0);
    try std.testing.expect(live_a.slot >= 2);
    try std.testing.expect(live_b.slot >= 2);
    try std.testing.expectError(error.PoolExhausted, pool.acquire(403, &p, 4, 1, 0));
    try pool.advancePrefill(live_a, 4, 0);
    try pool.transition(live_a, .decoding);
    try pool.releaseImmediate(live_a);
    try pool.releaseImmediate(live_b);
}

// ── 3. Scheduler: Admission, Interleaving, Priority, Exclusivity & B=64 ──────

test "quickbatch.scheduler: Bill.fitsAfterEviction credits ONLY reclaimable and restore-before-evict protects own prefix" {
    // Pure Bill unit invariant check (mirrors `admit.zig`).
    const pinned_bill: qb.Bill = .{
        .needed = 14_000,
        .available = 13_000,
        .evictable = 8_000,
        .reclaimable = 0,
        .chunk = 512,
    };
    try std.testing.expect(!pinned_bill.fits());
    try std.testing.expect(!pinned_bill.fitsAfterEviction());
    try std.testing.expectEqual(@as(u64, 0), pinned_bill.evictionCredit());
    try std.testing.expectEqual(@as(u64, 8_000), pinned_bill.pinnedResidentBytes());

    var rec_bill = pinned_bill;
    rec_bill.reclaimable = 2_000;
    try std.testing.expect(rec_bill.fitsAfterEviction());
    try std.testing.expectEqual(@as(u64, 6_000), rec_bill.pinnedResidentBytes());

    // Live scheduler restore-before-evict test:
    // Budget = 6 pages (6 * 1024 = 6144 B), page_size = 4.
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 4,
        .total_kv_pages = 6,
        .page_size = 4,
        .bytes_per_page = 1024,
        .memory_budget_bytes = 6 * 1024,
        .max_prefill_chunk_tokens = 64,
        .interleave_prefill_chunk_tokens = 64,
        .state_kinds = .hybrid,
    });
    defer sched.deinit();

    // Prompt A (2 pages = 8 tokens) runs and caches in radix_cache (OLDER tick!).
    const pa = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &pa, .max_new_tokens = 1 });
    const pa_pre = try sched.planNextStep();
    try sched.commitPrefill(pa_pre.items[0].slot_handle, 8, 0xAA);
    const pa_dec = try sched.planNextStep();
    try std.testing.expect(try sched.commitDecode(pa_dec.items[0].slot_handle, &.{100}, true, 0));

    // Prompt B (2 pages = 8 tokens, disjoint) runs and caches in radix_cache (NEWER tick!).
    const pb = [_]i32{ 91, 92, 93, 94, 95, 96, 97, 98 };
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &pb, .max_new_tokens = 1 });
    const pb_pre = try sched.planNextStep();
    try sched.commitPrefill(pb_pre.items[0].slot_handle, 8, 0xBB);
    const pb_dec = try sched.planNextStep();
    try std.testing.expect(try sched.commitDecode(pb_dec.items[0].slot_handle, &.{200}, true, 0));

    // Cache now holds 4 pages (A=2 oldest, B=2 newest); available = 2 pages (2048 B).
    try std.testing.expectEqual(@as(u64, 4096), sched.radix_cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 2048), sched.availableMemoryBytes());

    // Prompt A2 extends A by 3 more pages: 20 prompt + 1 new = 21 tokens -> 6 pages - 2 cached = 4 new (4096 B).
    // Available = 2048 B, reclaimableFor(A2) = 2048 B (ONLY B; A is excluded!) -> EVICT_AND_ADMIT!
    const pa2 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 };
    var bill_a2: qb.Bill = .{};
    const verdict = sched.checkAdmission(&pa2, 1, false, 0, &bill_a2);
    try std.testing.expectEqual(qb.AdmissionVerdict.evict_and_admit, verdict);
    try std.testing.expectEqual(@as(u64, 4096), bill_a2.needed);
    try std.testing.expectEqual(@as(u64, 2048), bill_a2.available);
    try std.testing.expectEqual(@as(u64, 4096), bill_a2.evictable);
    try std.testing.expectEqual(@as(u64, 2048), bill_a2.reclaimable); // A excluded, B credited!

    // Submit & plan A2: restore-before-evict MUST pin A (older!) and evict B (newer!), preserving A's 8-token hit + SSM 0xAA!
    try sched.submit(.{ .request_id = 3, .prompt_tokens = &pa2, .max_new_tokens = 1 });
    const plan = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, plan.stepKind());
    try std.testing.expectEqual(@as(u8, 1), plan.item_count);
    try std.testing.expectEqual(@as(u32, 2), plan.evicted_pages);
    try std.testing.expectEqual(@as(u64, 2048), plan.evicted_bytes);
    try std.testing.expectEqual(@as(u32, 8), plan.items[0].cache_restore_offset);
    try std.testing.expectEqual(@as(u32, 8), plan.items[0].token_offset);
    try std.testing.expectEqual(@as(u32, 12), plan.items[0].token_count);
    try std.testing.expectEqual(@as(u64, 0xAA), plan.items[0].ssm_checkpoint_handle);

    // Oversized request (> total 6-page budget) when idle must be refused cleanly.
    const huge: [32]i32 = @splat(5); // 8 pages > 6 pages
    try std.testing.expectError(error.RefusedMemory, sched.submit(.{
        .request_id = 99,
        .prompt_tokens = &huge,
        .max_new_tokens = 4,
    }));

    // Clean up and verify 100% page conservation.
    try std.testing.expect(sched.cancel(3));
    _ = sched.evictFromCache(std.math.maxInt(u64));
    const st = sched.stats();
    try std.testing.expectEqual(@as(u32, 6), st.free_pages);
    try std.testing.expectEqual(@as(u32, 0), st.cached_pages);
    try std.testing.expectEqual(@as(u64, 0), st.live_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 6 * 1024), st.available_memory_bytes);
}

test "quickbatch.scheduler (#406): stale slot handle rejected even after cancel and request_id reuse" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 2,
        .total_kv_pages = 32,
        .page_size = 4,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 64,
        .interleave_prefill_chunk_tokens = 64,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();

    const p = [_]i32{ 1, 2, 3, 4 };
    try sched.submit(.{ .request_id = 42, .prompt_tokens = &p, .max_new_tokens = 4 });
    const plan1 = try sched.planNextStep();
    const stale_h = plan1.items[0].slot_handle;
    try std.testing.expect(stale_h.isValid());

    // Cancel request 42, then submit a brand new request reusing request_id = 42 (and slot 0!).
    try std.testing.expect(sched.cancel(42));
    try sched.submit(.{ .request_id = 42, .prompt_tokens = &p, .max_new_tokens = 4 });
    const plan2 = try sched.planNextStep();
    const live_h = plan2.items[0].slot_handle;
    try std.testing.expect(!Handle.eql(stale_h, live_h));

    // Stale handle from the canceled request MUST fail with `StaleHandle` and never mutate the new slot.
    try std.testing.expectError(error.StaleHandle, sched.commitPrefill(stale_h, 4, 0));
    try std.testing.expectError(error.StaleHandle, sched.commitDecode(stale_h, &.{99}, false, 0));
    try std.testing.expectError(error.StaleHandle, sched.rollbackSpeculative(stale_h, 1));

    // Live handle still completes cleanly.
    try sched.commitPrefill(live_h, 4, 0);
    const dec_plan = try sched.planNextStep();
    try std.testing.expect(Handle.eql(live_h, dec_plan.items[0].slot_handle));
    try std.testing.expect(try sched.commitDecode(live_h, &.{100}, true, 0));

    // Post-completion stale handle also rejected.
    try std.testing.expectError(error.StaleHandle, sched.commitDecode(live_h, &.{101}, false, 0));
}

test "quickbatch.scheduler: chunked prefill + decode interleaving (count & wall-time decode share)" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 8,
        .total_kv_pages = 512,
        .page_size = 16,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 2048,
        .interleave_prefill_chunk_tokens = 512,
        .interleave_decode_rounds = 1,
        .max_interleave_decode_rounds = 4,
        .decode_share_bps = 5000, // 50% decode share -> decode_budget_ns == chunk_ns!
        .max_draft_tokens = 4,
        .batch_spec_max_slots = 1,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();

    // Seed a 16-token prompt into the radix cache so Request 2 enters `.decoding` immediately.
    const warm_p: [16]i32 = @splat(7);
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &warm_p, .max_new_tokens = 1 });
    const seed_pre = try sched.planNextStep();
    try sched.commitPrefill(seed_pre.items[0].slot_handle, 16, 0);
    const seed_dec = try sched.planNextStep();
    _ = try sched.commitDecode(seed_dec.items[0].slot_handle, &.{99}, true, 0);

    // Submit Request 2 (100% cache hit -> straight to `.decoding`, speculative enabled)
    // and Request 3 (1500-token cold prefill).
    const long_p: [1500]i32 = @splat(42);
    try sched.submit(.{
        .request_id = 2,
        .prompt_tokens = &warm_p,
        .max_new_tokens = 10,
        .speculative_enabled = true,
    });
    try sched.submit(.{
        .request_id = 3,
        .prompt_tokens = &long_p,
        .max_new_tokens = 4,
    });

    // Step 1: Both admit (Req 2 -> decoding, Req 3 -> prefilling). No decode owed yet -> prefill_chunk
    // capped at `interleave_prefill_chunk_tokens` (512, NOT 2048) because Req 2 is decoding!
    const p1 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, p1.stepKind());
    try std.testing.expectEqual(@as(u8, 1), p1.item_count);
    try std.testing.expectEqual(@as(u64, 3), p1.items[0].request_id);
    try std.testing.expectEqual(@as(u32, 512), p1.items[0].token_count);
    try sched.commitPrefill(p1.items[0].slot_handle, 512, 0);
    // Report chunk took 10ms -> at 50% share, decode_budget_ns = 10ms!
    sched.recordStepDuration(.prefill_chunk, 10_000_000);

    // Step 2: Interleaved decode_batch for Req 2 (B=1 -> speculative draft_width = 4!).
    const p2 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, p2.stepKind());
    try std.testing.expectEqual(@as(u8, 1), p2.item_count);
    try std.testing.expectEqual(@as(u64, 2), p2.items[0].request_id);
    try std.testing.expectEqual(@as(u16, 4), p2.items[0].draft_width);
    try std.testing.expectEqual(@as(u32, 5), p2.items[0].token_count);
    _ = try sched.commitDecode(p2.items[0].slot_handle, &.{101}, false, 0);
    // Decode tick took 4ms (< 10ms budget) -> wall-time share owes ANOTHER decode round!
    sched.recordStepDuration(.decode_batch, 4_000_000);

    // Step 3: Second interleaved decode round (4ms + 7ms = 11ms >= 10ms budget -> satisfies share!).
    const p3 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, p3.stepKind());
    _ = try sched.commitDecode(p3.items[0].slot_handle, &.{102}, false, 0);
    sched.recordStepDuration(.decode_batch, 7_000_000);

    // Step 4: Next prefill chunk of Req 3 (tokens 512..1024).
    const p4 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, p4.stepKind());
    try std.testing.expectEqual(@as(u32, 512), p4.items[0].token_offset);
    try std.testing.expectEqual(@as(u32, 512), p4.items[0].token_count);
    try sched.commitPrefill(p4.items[0].slot_handle, 512, 0);
}

test "quickbatch.scheduler: priority, anti-starvation aging, and exclusive non-HOL admission" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 2,
        .total_kv_pages = 256,
        .page_size = 8,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 128,
        .interleave_prefill_chunk_tokens = 128,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();
    sched.starvation_age_steps = 4;

    const p = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };

    // Submit exclusive Req 1, exclusive Req 2, and non-exclusive Req 3.
    // Req 1 and Req 3 MUST admit together (Req 2 held for exclusivity without HOL-blocking Req 3!).
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &p, .max_new_tokens = 2, .exclusive = true });
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &p, .max_new_tokens = 2, .exclusive = true });
    try sched.submit(.{ .request_id = 3, .prompt_tokens = &p, .max_new_tokens = 2, .exclusive = false });

    const plan1 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, plan1.stepKind());
    try std.testing.expectEqual(@as(u8, 2), plan1.item_count);
    try std.testing.expect(sched.slotForRequest(1) != null);
    try std.testing.expect(sched.slotForRequest(3) != null);
    try std.testing.expect(sched.slotForRequest(2) == null); // held for exclusivity

    // Cancel all three and test priority + anti-starvation aging.
    try std.testing.expect(sched.cancel(1));
    try std.testing.expect(sched.cancel(2));
    try std.testing.expect(sched.cancel(3));

    // Fill both slots with active requests, then queue a background request.
    try sched.submit(.{ .request_id = 10, .prompt_tokens = &p, .max_new_tokens = 10 });
    try sched.submit(.{ .request_id = 11, .prompt_tokens = &p, .max_new_tokens = 10 });
    const pre = try sched.planNextStep();
    for (pre.slice()) |item| {
        try sched.commitPrefill(item.slot_handle, item.token_count, 0);
    }

    try sched.submit(.{ .request_id = 20, .prompt_tokens = &p, .max_new_tokens = 2, .priority = .background });

    // Advance 5 steps (> starvation_age_steps = 4) while slots 10 & 11 decode.
    for (0..5) |_| {
        const dec = try sched.planNextStep();
        for (dec.slice()) |item| {
            _ = try sched.commitDecode(item.slot_handle, &.{1}, false, 0);
        }
    }

    // Now a fresh HIGH-priority request arrives, and slot 10 finishes freeing 1 slot.
    // Because Req 20 (background) exceeded `starvation_age_steps`, anti-starvation admits Req 20!
    try sched.submit(.{ .request_id = 21, .prompt_tokens = &p, .max_new_tokens = 2, .priority = .high });
    try std.testing.expect(sched.cancel(10));
    _ = try sched.planNextStep();
    try std.testing.expect(sched.slotForRequest(20) != null);
    try std.testing.expect(sched.slotForRequest(21) == null);
}

test "quickbatch.scheduler: B=64 saturated batch packing, deterministic order, cancellation, and zero page leaks" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 64,
        .total_kv_pages = 512,
        .page_size = 16,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 4096,
        .interleave_prefill_chunk_tokens = 1024,
        .max_draft_tokens = 4,
        .batch_spec_max_slots = 1,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();

    // Submit 70 requests (64 active + 6 queued), each with a distinct 16-token prompt.
    var prompts: [70][16]i32 = undefined;
    for (0..70) |i| {
        for (0..16) |j| {
            prompts[i][j] = @intCast(i * 100 + j + 1);
        }
        try sched.submit(.{
            .request_id = @intCast(i + 1),
            .prompt_tokens = &prompts[i],
            .max_new_tokens = 3,
            .speculative_enabled = true,
        });
    }
    try std.testing.expectEqual(@as(usize, 70), sched.pendingCount());

    // Plan prefill chunk: admits 64 slots, leaves 6 pending, packs all 64 * 16 = 1024 tokens in one chunk!
    const pre_plan = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, pre_plan.stepKind());
    try std.testing.expectEqual(@as(u8, 64), pre_plan.item_count);
    try std.testing.expectEqual(@as(u32, 1024), pre_plan.total_tokens);
    try std.testing.expectEqual(@as(usize, 6), sched.pendingCount());
    try std.testing.expectEqual(@as(usize, 64), sched.activeSlotCount());

    for (pre_plan.slice()) |item| {
        try sched.commitPrefill(item.slot_handle, item.token_count, 0);
    }

    // Saturated B=64 decode_batch: ascending `slot_handle.slot`, speculation automatically yielded (`draft_width == 0`)!
    const dec_plan = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, dec_plan.stepKind());
    try std.testing.expectEqual(@as(u8, 64), dec_plan.item_count);
    try std.testing.expectEqual(@as(u32, 64), dec_plan.total_tokens);
    for (dec_plan.slice(), 0..) |item, idx| {
        try std.testing.expectEqual(@as(u32, @intCast(idx)), item.slot_handle.slot);
        try std.testing.expectEqual(@as(u16, 0), item.draft_width);
        try std.testing.expectEqual(@as(u32, 1), item.token_count);
    }

    // Cancel 10 active decoding requests + 2 pending requests, plus duplicate/unknown cancel idempotence.
    for (1..11) |rid| {
        try std.testing.expect(sched.cancel(@intCast(rid)));
    }
    try std.testing.expect(!sched.cancel(1)); // idempotent
    try std.testing.expect(sched.cancel(65)); // pending
    try std.testing.expect(sched.cancel(66)); // pending
    try std.testing.expectEqual(@as(usize, 54), sched.activeSlotCount());
    try std.testing.expectEqual(@as(usize, 4), sched.pendingCount());

    // Drain remaining 4 pending + 54 active requests completely to idle.
    var guard: usize = 0;
    while (guard < 100) : (guard += 1) {
        const step = try sched.planNextStep();
        switch (step.stepKind()) {
            .idle => break,
            .prefill_chunk => {
                for (step.slice()) |item| {
                    try sched.commitPrefill(item.slot_handle, item.token_count, 0);
                }
            },
            .decode_batch => {
                for (step.slice()) |item| {
                    _ = try sched.commitDecode(item.slot_handle, &.{999}, false, 0);
                }
            },
        }
    }
    try std.testing.expect(guard < 100);
    try std.testing.expectEqual(@as(usize, 0), sched.activeSlotCount());
    try std.testing.expectEqual(@as(usize, 0), sched.pendingCount());

    // Evict entire radix cache and assert ZERO leaked KV pages and ZERO leaked memory bytes!
    _ = sched.evictFromCache(std.math.maxInt(u64));
    const st = sched.stats();
    try std.testing.expectEqual(@as(u32, 512), st.free_pages);
    try std.testing.expectEqual(@as(u32, 0), st.cached_pages);
    try std.testing.expectEqual(@as(u64, 0), st.live_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 0), st.evictable_cache_bytes);
    try std.testing.expectEqual(sched.effectiveMemoryBudget(), st.available_memory_bytes);
}

// ── 4. Pinned C ABI v2 Layout, Audits & End-to-End Functional Tests ──────────

test "quickbatch.c_abi: cabi_error auditExports, auditNonExportModule, and auditHeaderDeclarations" {
    const c_abi_src: [:0]const u8 = @embedFile("c_abi.zig");
    const report = try cabi_error.auditExports(std.testing.allocator, c_abi_src, .{
        .slot_ident = "Err",
        .getter_name = "qb_last_error",
        .expected_exports = c_abi.exported_symbols,
        .infallible_exports = c_abi.infallible_symbols,
        .forbid_at_export = true,
    });
    try std.testing.expect(report.getter_found);
    try std.testing.expectEqual(c_abi.exported_symbols.len, report.export_count);

    try cabi_error.auditNonExportModule(@embedFile("radix_cache.zig"));
    try cabi_error.auditNonExportModule(@embedFile("slot_pool.zig"));
    try cabi_error.auditNonExportModule(@embedFile("scheduler.zig"));
    try cabi_error.auditNonExportModule(@embedFile("root.zig"));

    const header_src = @embedFile("quickbatch_header");
    const header_count = try cabi_error.auditHeaderDeclarations(
        std.testing.allocator,
        header_src,
        "qb_",
        c_abi.exported_symbols,
    );
    try std.testing.expectEqual(c_abi.exported_symbols.len, header_count);
}

test "quickbatch.c_abi: pinned extern struct sizes and offsets match include/quickbatch.h" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(c_abi.QbVersion));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(c_abi.QbVersion, "abi_version"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(c_abi.QbVersion, "patch"));

    try std.testing.expectEqual(@as(usize, 40), @sizeOf(c_abi.QbBill));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbBill, "evictable"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(c_abi.QbBill, "reclaimable"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(c_abi.QbBill, "chunk"));

    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c_abi.QbPrefixMatch));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(c_abi.QbPrefixMatch, "leaf_node"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(c_abi.QbPrefixMatch, "ssm_checkpoint_id"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbPrefixMatch, "matched_tokens"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(c_abi.QbPrefixMatch, "exact_node_boundary"));

    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c_abi.QbInsertResult));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(c_abi.QbInsertResult, "leaf_node"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(c_abi.QbInsertResult, "inserted_bytes"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbInsertResult, "inserted_pages"));

    try std.testing.expectEqual(@as(usize, 16), @sizeOf(c_abi.QbTrimResult));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(c_abi.QbTrimResult, "evicted_nodes"));

    try std.testing.expectEqual(@as(usize, 48), @sizeOf(c_abi.QbRadixStats));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(c_abi.QbRadixStats, "page_size"));

    try std.testing.expectEqual(@as(usize, 24), @sizeOf(c_abi.QbRollbackResult));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbRollbackResult, "restored_ssm_handle"));

    try std.testing.expectEqual(@as(usize, 56), @sizeOf(c_abi.QbSlotInfo));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(c_abi.QbSlotInfo, "slot_handle"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(c_abi.QbSlotInfo, "request_id"));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(c_abi.QbSlotInfo, "kv_page_count"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(c_abi.QbSlotInfo, "phase"));

    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c_abi.QbSlotPoolStats));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(c_abi.QbSlotPoolStats, "page_size"));

    try std.testing.expectEqual(@as(usize, 72), @sizeOf(c_abi.QbSchedulerConfig));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(c_abi.QbSchedulerConfig, "bytes_per_page"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(c_abi.QbSchedulerConfig, "radix_max_bytes"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(c_abi.QbSchedulerConfig, "state_kinds"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(c_abi.QbSchedulerConfig, "abi_version"));

    try std.testing.expectEqual(@as(usize, 48), @sizeOf(c_abi.QbStepItem));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(c_abi.QbStepItem, "slot_handle"));
    try std.testing.expectEqual(@as(usize, 20), @offsetOf(c_abi.QbStepItem, "token_offset"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(c_abi.QbStepItem, "ssm_checkpoint_handle"));

    try std.testing.expectEqual(@as(usize, 3096), @sizeOf(c_abi.QbStepPlan));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbStepPlan, "evicted_bytes"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(c_abi.QbStepPlan, "items"));

    try std.testing.expectEqual(@as(usize, 64), @sizeOf(c_abi.QbSchedulerStats));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(c_abi.QbSchedulerStats, "available_memory_bytes"));

    if (@sizeOf(usize) == 8) {
        try std.testing.expectEqual(@as(usize, 40), @sizeOf(c_abi.QbSubmitRequest));
        try std.testing.expectEqual(@as(usize, 32), @offsetOf(c_abi.QbSubmitRequest, "transient_extra_bytes"));
    }
}

test "quickbatch.c_abi: end-to-end version, radix, slot pool, scheduler, stale handles, and qb_last_error" {
    var ver: c_abi.QbVersion = .{};
    try std.testing.expectEqual(c_abi.QB_ABI_VERSION, c_abi.qb_version(&ver));
    try std.testing.expectEqual(@as(u32, 3), ver.abi_version);
    try std.testing.expectEqualStrings("0.3.0", std.mem.span(c_abi.qb_version_string()));
    try std.testing.expectEqualStrings("", std.mem.span(c_abi.qb_last_error()));

    // Invalid state_kinds (0 or unknown) MUST be refused on radix/slot_pool create with clear diagnostic.
    try std.testing.expectEqual(@as(?*c_abi.QbRadixCache, null), c_abi.qb_radix_create(4, 2048, 0, 0));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "invalid state_kinds") != null);
    try std.testing.expectEqual(@as(?*c_abi.QbRadixCache, null), c_abi.qb_radix_create(4, 2048, 0, 99));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "invalid state_kinds") != null);

    // Radix C ABI round-trip + stale node / double-unpin error diagnostics (#388, #389).
    const rc = c_abi.qb_radix_create(4, 2048, 0, c_abi.QB_STATE_HYBRID) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_radix_destroy(rc);
    const toks = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const pids = [_]u32{ 10, 11 };
    var ins: c_abi.QbInsertResult = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_insert(rc, &toks, 8, &pids, 2, 0xCAFE, &ins));
    try std.testing.expectEqual(@as(u32, 2), ins.inserted_pages);
    try std.testing.expectEqual(@as(u64, 0), c_abi.qb_radix_reclaimable_for(rc, &toks, 8));

    var out_pages: [4]u32 = undefined;
    var m: c_abi.QbPrefixMatch = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_match(rc, &toks, 8, &out_pages, 4, &m));
    try std.testing.expectEqual(@as(u32, 2), m.matched_pages);
    try std.testing.expectEqual(@as(u64, 0xCAFE), m.ssm_checkpoint_id);

    var pin_h: u64 = c_abi.QB_HANDLE_INVALID;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_pin_match(rc, &m, &pin_h));
    try std.testing.expect(pin_h != c_abi.QB_HANDLE_INVALID);
    var rstats: c_abi.QbRadixStats = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_stats(rc, &rstats));
    try std.testing.expectEqual(@as(u64, 4096), rstats.pinned_bytes);

    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_unpin_chain(rc, pin_h));
    // Second unpin with same pin handle MUST fail with QB_ERR_STALE_HANDLE and set qb_last_error.
    try std.testing.expectEqual(c_abi.QB_ERR_STALE_HANDLE, c_abi.qb_radix_unpin_chain(rc, pin_h));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);

    var trim_res: c_abi.QbTrimResult = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_trim(rc, 4096, &out_pages, 4, &trim_res));
    try std.testing.expectEqual(@as(u32, 2), trim_res.freed_pages);
    try std.testing.expectEqualStrings("", std.mem.span(c_abi.qb_last_error()));

    // Pinning evicted node handle MUST fail with QB_ERR_STALE_HANDLE.
    try std.testing.expectEqual(c_abi.QB_ERR_STALE_HANDLE, c_abi.qb_radix_pin_chain(rc, ins.leaf_node.toU64(), &pin_h));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);

    // Slot Pool C ABI round-trip + stale handle rejection (#406).
    try std.testing.expectEqual(@as(?*c_abi.QbSlotPool, null), c_abi.qb_slot_pool_create(8, 32, 4, 1024, 0));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "invalid state_kinds") != null);
    const sp = c_abi.qb_slot_pool_create(8, 32, 4, 1024, c_abi.QB_STATE_HYBRID) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_slot_pool_destroy(sp);
    var sh: u64 = c_abi.QB_HANDLE_INVALID;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_acquire(sp, 77, &toks, 8, 8, 1, 0, &sh));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_advance_prefill(sp, sh, 8, 0xBEEF));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_transition(sp, sh, @intFromEnum(qb.SlotPhase.decoding)));
    const gen_toks = [_]i32{ 50, 51, 52 };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_append_tokens(sp, sh, &gen_toks, 3, 0xDEAD));
    var rb: c_abi.QbRollbackResult = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_rewind_speculative(sp, sh, 3, &rb));
    try std.testing.expectEqual(@as(u32, 8), rb.new_kv_len);
    try std.testing.expectEqual(@as(u64, 0xBEEF), rb.restored_ssm_handle);
    var dec_handles: [8]u64 = undefined;
    try std.testing.expectEqual(@as(u32, 1), c_abi.qb_slot_decoding_handles(sp, &dec_handles, 8));
    try std.testing.expectEqual(sh, dec_handles[0]);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_release(sp, sh));

    // Stale slot handle after release & reuse MUST return QB_ERR_STALE_HANDLE.
    var sh2: u64 = c_abi.QB_HANDLE_INVALID;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_acquire(sp, 78, &toks, 8, 8, 1, 0, &sh2));
    try std.testing.expect(sh != sh2);
    var sinfo: c_abi.QbSlotInfo = .{};
    try std.testing.expectEqual(c_abi.QB_ERR_STALE_HANDLE, c_abi.qb_slot_info(sp, sh, &sinfo));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_release(sp, sh2));

    // Scheduler C ABI round-trip + ABI v2 / invalid state_kinds refusal.
    var cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&cfg);
    cfg.max_batch_size = 8;
    cfg.total_kv_pages = 64;
    cfg.page_size = 4;
    // state_kinds defaults to 0 and must be explicitly declared (#1023).
    cfg.bytes_per_page = 4096;
    try std.testing.expectEqual(@as(?*c_abi.QbScheduler, null), c_abi.qb_scheduler_create(&cfg));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "invalid state_kinds") != null);
    // Old ABI v2 (or zeroed) caller must be refused with an explicit ABI mismatch diagnostic.
    cfg.state_kinds = .hybrid;
    cfg.abi_version = 2;
    try std.testing.expectEqual(@as(?*c_abi.QbScheduler, null), c_abi.qb_scheduler_create(&cfg));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "ABI version mismatch") != null);
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "QB_ABI_VERSION=3") != null);
    cfg.abi_version = c_abi.QB_ABI_VERSION;
    // bytes_per_page defaults to 0 and must be explicitly supplied (#306 P60).
    cfg.bytes_per_page = 0;
    try std.testing.expectEqual(@as(?*c_abi.QbScheduler, null), c_abi.qb_scheduler_create(&cfg));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
    cfg.bytes_per_page = 4096;
    const sched = c_abi.qb_scheduler_create(&cfg) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_scheduler_destroy(sched);
    try std.testing.expectEqualStrings("", std.mem.span(c_abi.qb_last_error()));

    var bill: c_abi.QbBill = .{};
    try std.testing.expectEqual(@intFromEnum(qb.AdmissionVerdict.admit), c_abi.qb_scheduler_check_admission(sched, &toks, 8, 4, 0, 0, &bill));
    const req: c_abi.QbSubmitRequest = .{
        .request_id = 500,
        .prompt_tokens = &toks,
        .prompt_len = 8,
        .max_new_tokens = 2,
        .priority = @intFromEnum(qb.Priority.high),
        .flags = qb.scheduler.SUBMIT_FLAG_SPECULATIVE,
    };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_submit(sched, &req));

    var plan: c_abi.QbStepPlan = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    try std.testing.expectEqual(@as(u8, @intFromEnum(qb.StepKind.prefill_chunk)), plan.kind);
    const slot_h = plan.items[0].slot_handle.toU64();
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_prefill(sched, slot_h, 8, 0x1234));

    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    try std.testing.expectEqual(@as(u8, @intFromEnum(qb.StepKind.decode_batch)), plan.kind);
    var finished: bool = false;
    const acc = [_]i32{ 90, 91 };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_decode(sched, slot_h, &acc, 2, false, 0, &finished));
    try std.testing.expect(finished);

    // Committing again on finished slot_handle MUST return QB_ERR_STALE_HANDLE.
    try std.testing.expectEqual(c_abi.QB_ERR_STALE_HANDLE, c_abi.qb_scheduler_commit_decode(sched, slot_h, &acc, 1, false, 0, &finished));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);

    var sstats: c_abi.QbSchedulerStats = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_stats(sched, &sstats));
    try std.testing.expectEqual(@as(u32, 0), sstats.active_slots);
    try std.testing.expectEqual(@as(u32, 2), sstats.cached_pages);

    // Null-argument safety checks & error clearing.
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_scheduler_plan_step(null, &plan));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_scheduler_cancel(null, 500));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
    try std.testing.expectEqual(c_abi.QB_ERR_NOT_FOUND, c_abi.qb_scheduler_cancel(sched, 99999));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
}

test "quickbatch (#306 P60, M37): real bytes_per_page binds bills and effective budget never exceeds pool size" {
    const a = std.testing.allocator;

    // bytes_per_page == 0 or invalid state_kinds (0) is rejected by SlotPool, RadixPrefixCache, and Scheduler.
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, qb.SlotPool.init(a, .{
        .max_slots = 4,
        .total_pages = 8,
        .page_size = 4,
        .bytes_per_page = 0,
        .state_kinds = .attention_only,
    }));
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, qb.SlotPool.init(a, .{
        .max_slots = 4,
        .total_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .unset,
    }));
    try std.testing.expectError(qb.radix_cache.Error.InvalidConfig, qb.RadixPrefixCache.init(a, 4, 0, .attention_only));
    try std.testing.expectError(qb.radix_cache.Error.InvalidConfig, qb.RadixPrefixCache.init(a, 4, 1024, .unset));
    try std.testing.expectError(qb.scheduler.Error.InvalidConfig, qb.Scheduler.init(a, .{
        .max_batch_size = 4,
        .total_kv_pages = 8,
        .page_size = 4,
        .bytes_per_page = 0,
        .state_kinds = .attention_only,
    }));
    try std.testing.expectError(qb.scheduler.Error.InvalidConfig, qb.Scheduler.init(a, .{
        .max_batch_size = 4,
        .total_kv_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .unset,
    }));

    // Real bytes_per_page (16384) binds admission bills and pool-derived budget; an inflated
    // memory_budget_bytes above total_kv_pages * bytes_per_page is clamped to pool size.
    var sched = try qb.Scheduler.init(a, .{
        .max_batch_size = 4,
        .total_kv_pages = 8,
        .page_size = 4,
        .bytes_per_page = 16384,
        .memory_budget_bytes = 1024 * 1024 * 1024, // inflated above pool (8 * 16384 = 131072)
        .state_kinds = .attention_only,
    });
    defer sched.deinit();
    try std.testing.expectEqual(@as(u64, 8 * 16384), sched.effectiveMemoryBudget());

    const prompt = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 }; // 2 pages
    const bill = sched.computeBill(&prompt, 4, false, 0); // 3 pages * 16384 = 49152
    try std.testing.expectEqual(@as(u64, 3 * 16384), bill.needed);
    try std.testing.expect(bill.fits());
}

// ── 5. Hybrid KV + Recurrent Restore Point Tests (#1023) ─────────────────────

/// Deterministic toy hybrid model (KV attention + nonlinear recurrent SSM state)
/// used to prove prefix-restored greedy generation matches a cold run token-for-token.
const ToyHybridModel = struct {
    const Checkpoint = struct {
        pos: u32,
        ssm: u64,
    };

    checkpoints: std.AutoHashMapUnmanaged(u64, Checkpoint) = .empty,
    next_handle: u64 = 1,

    fn deinit(self: *ToyHybridModel, alloc: std.mem.Allocator) void {
        self.checkpoints.deinit(alloc);
    }

    fn stepRecurrent(ssm: u64, tok: i32) u64 {
        const u: u64 = @bitCast(@as(i64, tok));
        const mixed = (ssm *% 0x9e3779b97f4a7c15) ^ (u *% 0xbf58476d1ce4e5b9) ^ (ssm >> 17);
        return mixed +% 0x517cc1b727220a95;
    }

    fn kvEntry(pos: u32, tok: i32) u64 {
        const u: u64 = @bitCast(@as(i64, tok));
        return (@as(u64, pos + 1) *% 0x2545f4914f6cdd1d) ^ (u *% 0x94d049bb133111eb);
    }

    fn greedyNextToken(kv: []const u64, ssm: u64) i32 {
        var attn: u64 = 0x123456789abcdef0;
        for (kv, 0..) |entry, idx| {
            attn = (attn *% 131) ^ entry ^ (@as(u64, idx) *% 17);
        }
        const combined = attn ^ (ssm *% 0x9e3779b97f4a7c15) ^ (ssm >> 11);
        return @intCast(@as(u32, @truncate(combined % 997)) + 1);
    }

    fn saveCheckpoint(self: *ToyHybridModel, alloc: std.mem.Allocator, pos: u32, ssm: u64) !u64 {
        const h = self.next_handle;
        self.next_handle += 1;
        try self.checkpoints.put(alloc, h, .{ .pos = pos, .ssm = ssm });
        return h;
    }

    fn runCold(prompt: []const i32, out_gen: []i32) void {
        var kv: [64]u64 = undefined;
        var ssm: u64 = 0;
        for (prompt, 0..) |tok, pos| {
            kv[pos] = kvEntry(@intCast(pos), tok);
            ssm = stepRecurrent(ssm, tok);
        }
        var len: usize = prompt.len;
        for (out_gen) |*slot| {
            const next = greedyNextToken(kv[0..len], ssm);
            slot.* = next;
            kv[len] = kvEntry(@intCast(len), next);
            ssm = stepRecurrent(ssm, next);
            len += 1;
        }
    }

    fn runScheduled(
        self: *ToyHybridModel,
        alloc: std.mem.Allocator,
        sched: *qb.Scheduler,
        request_id: u64,
        prompt: []const i32,
        out_gen: []i32,
        page_kv: *[64][4]u64,
        out_restore_kv: *u32,
        out_restore_ssm_pos: *u32,
    ) !void {
        try sched.submit(.{
            .request_id = request_id,
            .prompt_tokens = prompt,
            .max_new_tokens = @intCast(out_gen.len),
        });

        var ssm: u64 = 0;
        var ssm_pos: u32 = 0;
        var restored = false;
        var gen_idx: usize = 0;

        while (true) {
            const plan = try sched.planNextStep();
            switch (plan.stepKind()) {
                .idle => break,
                .prefill_chunk => {
                    const item = plan.items[0];
                    const slot = try sched.slot_pool.getConst(item.slot_handle);
                    if (!restored) {
                        restored = true;
                        out_restore_kv.* = item.kv_len;
                        if (item.ssm_checkpoint_handle != 0) {
                            const cp = self.checkpoints.get(item.ssm_checkpoint_handle).?;
                            ssm = cp.ssm;
                            ssm_pos = cp.pos;
                        } else {
                            ssm = 0;
                            ssm_pos = 0;
                        }
                        out_restore_ssm_pos.* = ssm_pos;
                    }
                    const start = item.token_offset;
                    const end = start + item.token_count;
                    // Run prefill on [start..end) and commit into scheduler.
                    for (start..end) |pos| {
                        ssm = stepRecurrent(ssm, prompt[pos]);
                    }
                    ssm_pos = end;
                    const cp_h = try self.saveCheckpoint(alloc, end, ssm);
                    try sched.commitPrefill(item.slot_handle, item.token_count, cp_h);
                    // Populate newly allocated physical KV pages for [start..end).
                    const pages = slot.pageTable();
                    for (start..end) |pos| {
                        const pid = pages[pos / 4];
                        page_kv[pid][pos % 4] = kvEntry(@intCast(pos), prompt[pos]);
                    }
                },
                .decode_batch => {
                    const item = plan.items[0];
                    const slot = try sched.slot_pool.getConst(item.slot_handle);
                    if (!restored) {
                        restored = true;
                        out_restore_kv.* = item.kv_len;
                        if (item.ssm_checkpoint_handle != 0) {
                            const cp = self.checkpoints.get(item.ssm_checkpoint_handle).?;
                            ssm = cp.ssm;
                            ssm_pos = cp.pos;
                        } else {
                            ssm = 0;
                            ssm_pos = 0;
                        }
                        out_restore_ssm_pos.* = ssm_pos;
                    }
                    // Gather KV from physical pages for 0..item.kv_len.
                    var kv_flat: [64]u64 = undefined;
                    const pages = slot.pageTable();
                    for (0..item.kv_len) |pos| {
                        kv_flat[pos] = page_kv[pages[pos / 4]][pos % 4];
                    }
                    const next = greedyNextToken(kv_flat[0..item.kv_len], ssm);
                    out_gen[gen_idx] = next;
                    gen_idx += 1;

                    const write_pos = item.kv_len;
                    ssm = stepRecurrent(ssm, next);
                    ssm_pos = write_pos + 1;
                    const cp_h = try self.saveCheckpoint(alloc, ssm_pos, ssm);
                    const finished = try sched.commitDecode(item.slot_handle, &.{next}, false, cp_h);
                    if (!finished) {
                        const updated = try sched.slot_pool.getConst(item.slot_handle);
                        const pid = updated.pageTable()[write_pos / 4];
                        page_kv[pid][write_pos % 4] = kvEntry(write_pos, next);
                    }
                },
            }
        }
    }
};

test "quickbatch (#1023): hybrid mid-edge prefix hit truncates KV to SSM checkpoint and matches cold greedy output" {
    const alloc = std.testing.allocator;
    var sched = try qb.Scheduler.init(alloc, .{
        .max_batch_size = 4,
        .total_kv_pages = 64,
        .page_size = 4,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 64,
        .interleave_prefill_chunk_tokens = 64,
        .state_kinds = .hybrid,
    });
    defer sched.deinit();

    var model: ToyHybridModel = .{};
    defer model.deinit(alloc);
    var page_kv: [64][4]u64 = std.mem.zeroes([64][4]u64);

    // 1. Seed 8-token prefix (2 pages) -> creates node A with SSM checkpoint at token 8.
    const p1 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var gen1: [1]i32 = undefined;
    var r_kv: u32 = 0;
    var r_ssm: u32 = 0;
    try model.runScheduled(alloc, &sched, 1, &p1, &gen1, &page_kv, &r_kv, &r_ssm);
    try std.testing.expectEqual(@as(u32, 0), r_kv);
    try std.testing.expectEqual(@as(u32, 0), r_ssm);

    // 2. Seed 16-token extension (4 pages) -> creates child node B (pages 2..4) with SSM checkpoint at token 16.
    const p2 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var gen2: [1]i32 = undefined;
    try model.runScheduled(alloc, &sched, 2, &p2, &gen2, &page_kv, &r_kv, &r_ssm);
    try std.testing.expectEqual(@as(u32, 8), r_kv);
    try std.testing.expectEqual(@as(u32, 8), r_ssm);

    // 3. Query P3 shares 12 tokens (all of node A + 1 page mid-edge inside node B), diverging at token 12.
    //    Deepest SSM checkpoint along the matched prefix is at token 8 (node A).
    //    After restore, BOTH KV length and recurrent-state position MUST equal 8 (never KV=12, SSM=8),
    //    and greedy generation MUST equal a cold (no-cache) run token-for-token!
    const p3 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 77, 78, 79, 80 };
    var cold_out: [6]i32 = undefined;
    ToyHybridModel.runCold(&p3, &cold_out);

    var cached_out: [6]i32 = undefined;
    try model.runScheduled(alloc, &sched, 3, &p3, &cached_out, &page_kv, &r_kv, &r_ssm);
    try std.testing.expectEqual(@as(u32, 8), r_kv);
    try std.testing.expectEqual(@as(u32, 8), r_ssm);
    try std.testing.expectEqualSlices(i32, &cold_out, &cached_out);

    // 4. Exact checkpointed node boundary match (all 16 tokens of P2) -> ZERO truncation, full 16 restored!
    var cold_p2: [6]i32 = undefined;
    ToyHybridModel.runCold(&p2, &cold_p2);
    var cached_p2: [6]i32 = undefined;
    try model.runScheduled(alloc, &sched, 4, &p2, &cached_p2, &page_kv, &r_kv, &r_ssm);
    try std.testing.expectEqual(@as(u32, 16), r_kv);
    try std.testing.expectEqual(@as(u32, 16), r_ssm);
    try std.testing.expectEqualSlices(i32, &cold_p2, &cached_p2);
}

test "quickbatch (#1023): hybrid rollback clamps KV length and pages to surviving SSM checkpoint" {
    var pool = try qb.SlotPool.init(std.testing.allocator, .{
        .max_slots = 4,
        .total_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer pool.deinit();

    const prompt = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 }; // 2 pages
    const h = try pool.acquire(1, &prompt, 16, 1, 0);
    try pool.advancePrefill(h, 8, 0x1111); // SSM checkpoint at pos 8
    try pool.transition(h, .decoding);

    // Append 4 tokens with no intermediate checkpoint at pos 10, then a checkpoint at pos 12.
    try pool.appendDecodedTokens(h, &.{ 9, 10 }, 0);
    try pool.appendDecodedTokens(h, &.{ 11, 12 }, 0x2222);
    try std.testing.expectEqual(@as(u32, 12), (try pool.getConst(h)).kv_len);
    try std.testing.expectEqual(@as(usize, 3), (try pool.getConst(h)).pageTable().len);

    // Roll back to target_kv_len = 10: latest surviving SSM checkpoint is at pos 8.
    // Both KV length and recurrent checkpoint position MUST restore to 8 (not KV=10, SSM=8)!
    const rb = try pool.rollbackTo(h, 10);
    try std.testing.expectEqual(@as(u32, 8), rb.new_kv_len);
    try std.testing.expectEqual(@as(u32, 8), rb.checkpoint_pos);
    try std.testing.expectEqual(@as(u64, 0x1111), rb.restored_ssm_handle);
    try std.testing.expectEqual(@as(u32, 4), rb.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rb.freed_pages);

    const s = try pool.getConst(h);
    try std.testing.expectEqual(@as(u32, 8), s.kv_len);
    try std.testing.expectEqual(@as(usize, 2), s.pageTable().len);
    try std.testing.expectEqual(@as(usize, 8), s.tokenHistory().len);
    try std.testing.expectEqual(@as(u64, 0x1111), s.ssm_state_handle);

    try pool.releaseImmediate(h);
}

test "quickbatch (#1023): pure restorePoint policy, zero-checkpoint hybrid miss, unpinned suffix, and C ABI v3 parity" {
    // 1. Pure restorePoint policy (zero quickbatch types in signature).
    const cps = [_]qb.RecurrentCheckpoint{
        .{ .token_pos = 4, .state_handle = 0x11 },
        .{ .token_pos = 8, .state_handle = 0 }, // zero handle ignored
        .{ .token_pos = 12, .state_handle = 0x33 },
    };
    const kv_rp = qb.restorePoint(.attention_only, 10, &cps);
    try std.testing.expectEqual(@as(u32, 10), kv_rp.token_pos);
    try std.testing.expectEqual(@as(u64, 0), kv_rp.recurrent_handle);

    const hyb_mid = qb.restorePoint(.hybrid, 10, &cps);
    try std.testing.expectEqual(@as(u32, 4), hyb_mid.token_pos);
    try std.testing.expectEqual(@as(u64, 0x11), hyb_mid.recurrent_handle);

    const hyb_exact = qb.restorePoint(.hybrid, 12, &cps);
    try std.testing.expectEqual(@as(u32, 12), hyb_exact.token_pos);
    try std.testing.expectEqual(@as(u64, 0x33), hyb_exact.recurrent_handle);

    const hyb_before = qb.restorePoint(.hybrid, 3, &cps);
    try std.testing.expectEqual(@as(u32, 0), hyb_before.token_pos);
    try std.testing.expectEqual(@as(u64, 0), hyb_before.recurrent_handle);

    // 2. Hybrid prefix hit BEFORE the first SSM checkpoint -> restores 0 (never KV-ahead-of-SSM),
    //    and un-restored suffix stays unpinned & reclaimable.
    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
    defer cache.deinit();

    const p_root = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 }; // 2 pages, checkpoint at token 8 only
    _ = try cache.insertPrefixWithSsm(&p_root, &.{ 10, 11 }, 0xA001);
    const p_ext = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    _ = try cache.insertPrefixWithSsm(&p_ext, &.{ 10, 11, 12, 13 }, 0xB002);

    // Query matching only 1 page (4 tokens) before first checkpoint at 8 -> restores 0!
    const q_before = [_]i32{ 1, 2, 3, 4, 99, 98, 97, 96 };
    var out_pages: [4]u32 = undefined;
    const m_zero = cache.matchPrefix(&q_before, &out_pages);
    try std.testing.expectEqual(@as(u32, 0), m_zero.matched_tokens);
    try std.testing.expectEqual(@as(u32, 0), m_zero.matched_pages);
    try std.testing.expectEqual(@as(u64, 0), m_zero.ssm_checkpoint_id);
    try std.testing.expectEqual(@as(u64, 4096), cache.reclaimableBytesFor(&q_before));

    // Query matching 3 pages (12 tokens: all of node A + 1 page of node B) -> truncates to 8 tokens,
    // pins ONLY node A (2048 B), and leaves node B's 2 pages (2048 B) reclaimable!
    const q_mid = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 77, 78, 79, 80 };
    try std.testing.expectEqual(@as(u64, 2048), cache.reclaimableBytesFor(&q_mid));
    const m_mid = cache.matchPrefix(&q_mid, &out_pages);
    try std.testing.expectEqual(@as(u32, 8), m_mid.matched_tokens);
    try std.testing.expectEqual(@as(u32, 2), m_mid.matched_pages);
    try std.testing.expectEqual(@as(u8, 1), m_mid.exact_node_boundary);
    try std.testing.expectEqual(@as(u64, 0xA001), m_mid.ssm_checkpoint_id);
    try std.testing.expectEqualSlices(u32, &.{ 10, 11 }, out_pages[0..2]);

    const pin_mid = try cache.pinMatch(m_mid);
    try std.testing.expectEqual(@as(u64, 2048), cache.pinnedBytes());
    try std.testing.expectEqual(@as(u64, 2048), cache.reclaimableBytes());
    try cache.unpinChain(pin_mid);

    // 3. Hybrid rollback clamping below `prompt_len` returns decoding slot cleanly to `.prefilling`.
    var pool = try qb.SlotPool.init(std.testing.allocator, .{
        .max_slots = 2,
        .total_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer pool.deinit();

    const prompt10 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const h = try pool.acquire(1, &prompt10, 8, 1, 0);
    try pool.advancePrefill(h, 8, 0xC001); // checkpoint at page boundary 8
    try pool.advancePrefill(h, 2, 0); // prompt finishes at 10 without a checkpoint
    try pool.transition(h, .decoding);
    try pool.appendDecodedTokens(h, &.{ 11, 12 }, 0xC002);

    const rb = try pool.rewindSpeculative(h, 2); // target=10 -> clamped to checkpoint at 8 (< prompt_len=10)
    try std.testing.expectEqual(@as(u32, 8), rb.new_kv_len);
    try std.testing.expectEqual(@as(u32, 8), rb.checkpoint_pos);
    try std.testing.expectEqual(@as(u64, 0xC001), rb.restored_ssm_handle);
    const s = try pool.getConst(h);
    try std.testing.expectEqual(qb.SlotPhase.prefilling, s.phase);
    try std.testing.expectEqual(@as(u32, 8), s.prefilled_tokens);
    try std.testing.expectEqual(@as(usize, 1), pool.prefillingSlots().len);
    try std.testing.expectEqual(@as(usize, 0), pool.decodingSlots().len);
    try pool.releaseImmediate(h);

    // 4. C ABI v3 round-trip: declared hybrid cache clamps mid-edge prefix match via qb_radix_match.
    const rc = c_abi.qb_radix_create(4, 1024, 0, c_abi.QB_STATE_HYBRID) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_radix_destroy(rc);
    const pids_a = [_]u32{ 10, 11 };
    const pids_b = [_]u32{ 10, 11, 12, 13 };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_insert(rc, &p_root, 8, &pids_a, 2, 0xA001, null));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_insert(rc, &p_ext, 16, &pids_b, 4, 0xB002, null));
    var cm: c_abi.QbPrefixMatch = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_match(rc, &q_mid, 16, &out_pages, 4, &cm));
    try std.testing.expectEqual(@as(u32, 8), cm.matched_tokens);
    try std.testing.expectEqual(@as(u32, 2), cm.matched_pages);
    try std.testing.expectEqual(@as(u64, 0xA001), cm.ssm_checkpoint_id);
}

test "quickbatch (#1023): unrelated SSM entry in cache must never alter another prefix's restore position" {
    const p12 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const unrelated = [_]i32{ 91, 92, 93, 94 };

    // Attention-only cache: 12-token prefix restores 12 tokens BOTH alone AND next to an unrelated SSM=77 entry.
    var cache_alone = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .attention_only);
    defer cache_alone.deinit();
    _ = try cache_alone.insertPrefix(&p12, &.{ 10, 11, 12 });
    var out_a: [4]u32 = undefined;
    const m_alone = cache_alone.matchPrefix(&p12, &out_a);

    // Attention-only cache: attempting to insert an unrelated SSM=77 entry is refused with InvalidConfig,
    // and the existing 12-token prefix still restores all 12 tokens unchanged.
    var cache_with_ssm = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .attention_only);
    defer cache_with_ssm.deinit();
    _ = try cache_with_ssm.insertPrefix(&p12, &.{ 10, 11, 12 });
    try std.testing.expectError(qb.radix_cache.Error.InvalidConfig, cache_with_ssm.insertPrefixWithSsm(&unrelated, &.{20}, 77));
    var out_b: [4]u32 = undefined;
    const m_with_ssm = cache_with_ssm.matchPrefix(&p12, &out_b);

    try std.testing.expectEqual(@as(u32, 12), m_alone.matched_tokens);
    try std.testing.expectEqual(m_alone.matched_tokens, m_with_ssm.matched_tokens);
    try std.testing.expectEqual(m_alone.matched_pages, m_with_ssm.matched_pages);

    // Hybrid cache: uncheckpointed 12-token prefix restores 0 tokens BOTH alone AND next to SSM=77.
    var hyb_alone = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
    defer hyb_alone.deinit();
    _ = try hyb_alone.insertPrefix(&p12, &.{ 10, 11, 12 });
    const mh_alone = hyb_alone.matchPrefix(&p12, &out_a);

    var hyb_with_ssm = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
    defer hyb_with_ssm.deinit();
    _ = try hyb_with_ssm.insertPrefix(&p12, &.{ 10, 11, 12 });
    _ = try hyb_with_ssm.insertPrefixWithSsm(&unrelated, &.{20}, 77);
    const mh_with_ssm = hyb_with_ssm.matchPrefix(&p12, &out_b);

    try std.testing.expectEqual(@as(u32, 0), mh_alone.matched_tokens);
    try std.testing.expectEqual(mh_alone.matched_tokens, mh_with_ssm.matched_tokens);
}

test "quickbatch (#1023): attention_only refuses non-zero SSM ids on all 4 entry points; hybrid attachPrefixPages refuses ssm=0" {
    const a = std.testing.allocator;
    const p4 = [_]i32{ 1, 2, 3, 4 };

    // 1. attention_only refuses non-zero SSM id on all 4 entry points (+ Scheduler + C ABI).
    var cache = try qb.RadixPrefixCache.initWithConfig(a, 4, 1024, 0, .attention_only);
    defer cache.deinit();
    try std.testing.expectError(qb.radix_cache.Error.InvalidConfig, cache.insertPrefixWithSsm(&p4, &.{10}, 77));
    try std.testing.expectEqual(@as(usize, 0), cache.cachedPageCount());

    var pool = try qb.SlotPool.init(a, .{
        .max_slots = 4,
        .total_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer pool.deinit();

    const pid = try pool.allocPage();
    defer pool.releasePage(pid) catch {};
    const h = try pool.acquire(1, &p4, 8, 1, 0);
    // Entry point 2: attachPrefixPages with ssm != 0 on attention_only -> InvalidConfig (atomic).
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, pool.attachPrefixPages(h, &.{pid}, 4, Handle.invalid, 0xA001));
    try std.testing.expectEqual(@as(u32, 0), (try pool.getConst(h)).kv_len);
    try std.testing.expectEqual(@as(u32, 1), pool.pageRefCount(pid));
    // Entry point 3: advancePrefill with ssm != 0 on attention_only -> InvalidConfig (atomic).
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, pool.advancePrefill(h, 4, 0xC001));
    try std.testing.expectEqual(@as(u32, 0), (try pool.getConst(h)).kv_len);
    // Valid attention_only prefill (ssm == 0), then transition to decoding.
    try pool.advancePrefill(h, 4, 0);
    try pool.transition(h, .decoding);
    // Entry point 4: appendDecodedTokens with ssm != 0 on attention_only -> InvalidConfig (atomic).
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, pool.appendDecodedTokens(h, &.{5}, 0xD001));
    try std.testing.expectEqual(@as(u32, 4), (try pool.getConst(h)).kv_len);
    try pool.releaseImmediate(h);

    // Scheduler commitPrefill / commitDecode map InvalidConfig (never InvalidPhase) on attention_only.
    var sched = try qb.Scheduler.init(a, .{
        .max_batch_size = 2,
        .total_kv_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 64,
        .interleave_prefill_chunk_tokens = 64,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &p4, .max_new_tokens = 4 });
    const pre = try sched.planNextStep();
    const sh = pre.items[0].slot_handle;
    try std.testing.expectError(qb.scheduler.Error.InvalidConfig, sched.commitPrefill(sh, 4, 0x55));
    try sched.commitPrefill(sh, 4, 0);
    const dec = try sched.planNextStep();
    try std.testing.expectError(qb.scheduler.Error.InvalidConfig, sched.commitDecode(dec.items[0].slot_handle, &.{9}, false, 0x66));
    try std.testing.expect(sched.cancel(1));

    // C ABI maps attention_only non-zero SSM id to QB_ERR_INVALID_ARG.
    const rc = c_abi.qb_radix_create(4, 1024, 0, c_abi.QB_STATE_ATTENTION_ONLY) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_radix_destroy(rc);
    const pids1 = [_]u32{10};
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_radix_insert(rc, &p4, 4, &pids1, 1, 77, null));
    const sp = c_abi.qb_slot_pool_create(2, 16, 4, 1024, c_abi.QB_STATE_ATTENTION_ONLY) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_slot_pool_destroy(sp);
    var csh: u64 = c_abi.QB_HANDLE_INVALID;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_acquire(sp, 1, &p4, 4, 4, 1, 0, &csh));
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_slot_advance_prefill(sp, csh, 4, 0xC001));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_advance_prefill(sp, csh, 4, 0));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_transition(sp, csh, @intFromEnum(qb.SlotPhase.decoding)));
    const tok5 = [_]i32{5};
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_slot_append_tokens(sp, csh, &tok5, 1, 0xD001));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_release(sp, csh));

    // 2. Hybrid attachPrefixPages refuses cached_tokens > 0 with ssm_checkpoint_handle == 0 (design test 4).
    var hpool = try qb.SlotPool.init(a, .{
        .max_slots = 2,
        .total_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer hpool.deinit();
    const hpid = try hpool.allocPage();
    defer hpool.releasePage(hpid) catch {};
    const hh = try hpool.acquire(2, &p4, 8, 1, 0);
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, hpool.attachPrefixPages(hh, &.{hpid}, 4, Handle.invalid, 0));
    try std.testing.expectEqual(@as(u32, 0), (try hpool.getConst(hh)).kv_len);
    try std.testing.expectEqual(@as(u32, 1), hpool.pageRefCount(hpid));
    try hpool.releaseImmediate(hh);

    // 3. Single owner of StateKinds / restorePoint across quickbatch and quickcache (#409 Step 2A).
    try std.testing.expect(qb.StateKinds == qc.StateKinds);
    try std.testing.expect(qb.RecurrentCheckpoint == qc.RecurrentCheckpoint);
    try std.testing.expect(qb.RestorePoint == qc.RestorePoint);
}
