//! Comprehensive headless unit & KV-validity tests for `quickbatch` on the shared `Ledger`
//! (`QB_ABI_VERSION` 2):
//! - `RadixPrefixCache`: compressed edges, mid-edge split, ledger `radix_refs` accounting,
//!   pin/unpin, deterministic LRU eviction releasing ledger refs directly (no raw page IDs),
//!   and exact `evictable` vs `reclaimable` invariants.
//! - `SlotPool`: strict lifecycle transitions with 64-bit `SeqHandle`s, single ledger allocator,
//!   SSM/GDN checkpoint rollback, and O(1) dense active-slot compaction.
//! - `Scheduler`: memory admission (`Bill.fitsAfterEviction`), restore-before-evict, chunked
//!   prefill + decode interleaving, priority/background fairness + anti-starvation, exclusive
//!   single-flight, `Ledger.planBind` pre-eviction, B=64 batch packing, and zero page leaks.
//! - `c_abi` v2: pinned `@sizeOf`/`@offsetOf` assertions, `qb_ledger_*`, `qb_lease_bind` /
//!   `qb_lease_complete` / `qb_lease_cancel`, `qb_radix_*`, `qb_slot_*`, and `qb_scheduler_*`.
//! - Defect-class regression tests named after FAILS row IDs: `B02`, `B03`, `B05`, `B07`, `B08`,
//!   `B10`, `B11`, `E02`, and `D02` (C ABI).

const std = @import("std");
const qb = @import("quickbatch");
const kv = qb.kv;
const c_abi = qb.c_abi;

const TEST_QUEUE_ID: u64 = 1;

/// Helper: bind a single sequence append in `ledger` and immediately complete `.ok`.
fn bindAndCommit(ledger: *kv.Ledger, seq: kv.SeqHandle, tokens: []const i32) !void {
    const lid = try ledger.bind(TEST_QUEUE_ID, &.{.{
        .seq = seq,
        .append = @intCast(tokens.len),
        .tokens = tokens,
    }}, .{});
    try ledger.complete(lid, .ok);
}

/// Helper: execute a planned prefill step against `ledger` and commit it in `sched`.
fn execPrefillPlan(ledger: *kv.Ledger, sched: *qb.Scheduler, plan: *const qb.StepPlan, ssm_handle: u64) !void {
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, plan.stepKind());
    for (plan.slice()) |item| {
        const h = item.seqHandle();
        const s = try sched.slot_pool.getConst(h);
        const start = item.token_offset;
        const toks = s.tokens.items[start .. start + item.token_count];
        try bindAndCommit(ledger, h, toks);
        try sched.commitPrefill(item.request_id, item.token_count, ssm_handle);
    }
}

// ── 1. Radix Prefix Cache Tests (Backed by Shared Ledger) ────────────────────

test "quickbatch.radix_cache: compressed insert, mid-edge split, handle stability, and SSM checkpoints" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, &ledger, 1024, 0);
    defer cache.deinit();

    // Commit a 3-page sequence [1..12] in the shared ledger and insert into radix with SSM 0xA001.
    const s1 = try ledger.open();
    const p1 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    try bindAndCommit(&ledger, s1, &p1);
    const p1_pages = try std.testing.allocator.dupe(u32, try ledger.seqPages(s1));
    defer std.testing.allocator.free(p1_pages);

    const ins1 = try cache.insertFromSeq(s1, 12, 0xA001);
    try std.testing.expectEqual(@as(u32, 3), ins1.inserted_pages);
    try std.testing.expectEqual(@as(u32, 0), ins1.reused_pages);
    try std.testing.expectEqual(@as(u64, 3072), ins1.inserted_bytes);
    try std.testing.expectEqual(@as(usize, 1), cache.aliveNodeCount());
    // Every cached page holds a real ledger radix_ref.
    for (p1_pages) |pid| {
        try std.testing.expectEqual(@as(u32, 1), try ledger.pageRadixRefs(pid));
    }
    _ = try ledger.end(s1, 0, null);

    // Pin p1 BEFORE splitting to verify existing leaf handle stays valid across mid-edge split.
    cache.pinChain(ins1.leaf_node);
    try std.testing.expectEqual(@as(u64, 3072), cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 0), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 3072), cache.pinnedBytes());

    // Commit diverging p2 sharing page 0 [1,2,3,4], diverging at page 1 [90,91,92,93].
    const s2 = try ledger.open();
    const p2 = [_]i32{ 1, 2, 3, 4, 90, 91, 92, 93 };
    try bindAndCommit(&ledger, s2, &p2);
    const p2_pages = try std.testing.allocator.dupe(u32, try ledger.seqPages(s2));
    defer std.testing.allocator.free(p2_pages);

    const ins2 = try cache.insertFromSeq(s2, 8, 0xB002);
    try std.testing.expectEqual(@as(u32, 1), ins2.reused_pages);
    try std.testing.expectEqual(@as(u32, 1), ins2.inserted_pages);
    try std.testing.expectEqual(@as(usize, 3), cache.aliveNodeCount());
    try std.testing.expectEqual(@as(usize, 4), cache.cachedPageCount());
    _ = try ledger.end(s2, 0, null);

    // Only p2's new unpinned leaf (1024 B) is reclaimable; p1's prefix+suffix remain pinned!
    try std.testing.expectEqual(@as(u64, 4096), cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 1024), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 3072), cache.pinnedBytes());

    // Match p2: must reuse original p1_pages[0] (NOT p2_pages[0]) + p2_pages[1], SSM 0xB002.
    var matched: [4]u32 = undefined;
    const m2 = cache.matchPrefix(&p2, &matched);
    try std.testing.expectEqual(@as(u32, 2), m2.matched_pages);
    try std.testing.expectEqual(@as(u32, 8), m2.matched_tokens);
    try std.testing.expectEqual(@as(u8, 1), m2.exact_node_boundary);
    try std.testing.expectEqual(@as(u64, 0xB002), m2.ssm_checkpoint_id);
    try std.testing.expectEqualSlices(u32, &.{ p1_pages[0], p2_pages[1] }, matched[0..2]);

    // Match p1: still returns p1_pages[0..3] and SSM 0xA001.
    const m1 = cache.matchPrefix(&p1, &matched);
    try std.testing.expectEqual(@as(u32, 3), m1.matched_pages);
    try std.testing.expectEqual(@as(u64, 0xA001), m1.ssm_checkpoint_id);
    try std.testing.expectEqualSlices(u32, p1_pages, matched[0..3]);

    // Unpinning original `ins1.leaf_node` must unpin BOTH suffix AND split prefix!
    cache.unpinChain(ins1.leaf_node);
    try std.testing.expectEqual(@as(u64, 4096), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 0), cache.pinnedBytes());

    // Trimming all bytes returns every page to ledger.free_pages.
    try std.testing.expectEqual(@as(u64, 4096), try cache.trim(std.math.maxInt(u64)));
    try std.testing.expectEqual(@as(u32, 16), ledger.stats().free_pages);
}

test "quickbatch.radix_cache: mid-edge pinMatch splits so unmatched suffix stays reclaimable" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 2048,
    });
    defer ledger.deinit();

    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, &ledger, 2048, 0);
    defer cache.deinit();

    const s1 = try ledger.open();
    const long_seq = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    try bindAndCommit(&ledger, s1, &long_seq);
    _ = try cache.insertFromSeq(s1, 12, 0);
    _ = try ledger.end(s1, 0, null);
    try std.testing.expectEqual(@as(u32, 5), ledger.stats().free_pages);

    // Query shares only first page [1,2,3,4], diverges on page 2.
    const query = [_]i32{ 1, 2, 3, 4, 77, 78, 79, 80 };
    var out_pages: [4]u32 = undefined;
    const m = cache.matchPrefix(&query, &out_pages);
    try std.testing.expectEqual(@as(u32, 1), m.matched_pages);
    try std.testing.expectEqual(@as(u8, 0), m.exact_node_boundary);
    try std.testing.expectEqual(@as(u32, 1), m.edge_matched_pages);

    try std.testing.expectEqual(@as(u64, 6144), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 4096), cache.reclaimableBytesFor(&query));

    // `pinMatch` splits the edge and pins ONLY page 0; pages 1 and 2 remain reclaimable!
    const leaf = try cache.pinMatch(m);
    try std.testing.expect(leaf != 0);
    try std.testing.expectEqual(@as(u64, 2048), cache.pinnedBytes());
    try std.testing.expectEqual(@as(u64, 4096), cache.reclaimableBytes());

    // Trim all reclaimable bytes: must evict 2 tail pages directly back to ledger and keep pinned page 0.
    const tr = try cache.trimSummary(std.math.maxInt(u64));
    try std.testing.expectEqual(@as(u64, 4096), tr.freed_bytes);
    try std.testing.expectEqual(@as(u32, 2), tr.freed_pages);
    try std.testing.expectEqual(@as(usize, 1), cache.cachedPageCount());
    try std.testing.expectEqual(@as(u32, 7), ledger.stats().free_pages);

    cache.unpinChain(leaf);
    try std.testing.expectEqual(@as(u64, 2048), try cache.trim(std.math.maxInt(u64)));
    try std.testing.expectEqual(@as(usize, 0), cache.cachedPageCount());
    try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
}

test "quickbatch.radix_cache: deterministic LRU order, partial leaf tail-trim, and reclaimableFor" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 2,
        .bytes_per_page = 1000,
    });
    defer ledger.deinit();

    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, &ledger, 1000, 0);
    defer cache.deinit();

    const a = [_]i32{ 1, 2, 3, 4, 5, 6 }; // 3 pages, older tick
    const b = [_]i32{ 9, 10, 11, 12 }; // 2 pages, newer tick
    const sa = try ledger.open();
    try bindAndCommit(&ledger, sa, &a);
    _ = try cache.insertFromSeq(sa, 6, 0);
    _ = try ledger.end(sa, 0, null);

    const sb = try ledger.open();
    try bindAndCommit(&ledger, sb, &b);
    _ = try cache.insertFromSeq(sb, 4, 0);
    _ = try ledger.end(sb, 0, null);

    try std.testing.expectEqual(@as(u64, 5000), cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 5000), cache.reclaimableBytes());
    try std.testing.expectEqual(@as(u64, 2000), cache.reclaimableBytesFor(&a));
    try std.testing.expectEqual(@as(u64, 3000), cache.reclaimableBytesFor(&b));
    try std.testing.expectEqual(@as(u32, 3), ledger.stats().free_pages);

    // Touch `a` so `b` becomes the LRU victim!
    _ = cache.matchPrefix(&a, null);

    // Partial trim of 1000 bytes must tail-shrink `b` (evicting 1 page back to ledger).
    const t1 = try cache.trimSummary(1000);
    try std.testing.expectEqual(@as(u64, 1000), t1.freed_bytes);
    try std.testing.expectEqual(@as(u32, 1), t1.freed_pages);
    try std.testing.expectEqual(@as(u32, 0), t1.evicted_nodes);
    try std.testing.expectEqual(@as(usize, 4), cache.cachedPageCount());
    try std.testing.expectEqual(@as(u32, 4), ledger.stats().free_pages);

    // Prefix [9, 10] of `b` still hits 1 page!
    const mb = cache.matchPrefix(&b, null);
    try std.testing.expectEqual(@as(u32, 1), mb.matched_pages);

    // Now `b` was touched more recently than `a`, so next trim evicts `a` first (3 pages).
    const t2 = try cache.trimSummary(2500);
    try std.testing.expectEqual(@as(u64, 3000), t2.freed_bytes);
    try std.testing.expectEqual(@as(u32, 3), t2.freed_pages);
    try std.testing.expectEqual(@as(u32, 1), t2.evicted_nodes);
    try std.testing.expectEqual(@as(u32, 7), ledger.stats().free_pages);
}

// ── 2. Slot Pool & SSM Checkpoint Tests (Backed by Shared Ledger) ────────────

test "quickbatch.slot_pool: strict lifecycle, speculative rollback, SSM restore, and O(1) compaction" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var pool = try qb.SlotPool.init(std.testing.allocator, &ledger, .{
        .max_slots = 4,
        .bytes_per_page = 1024,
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

    // Bind & commit prefill on ledger, then advancePrefill with SSM checkpoint at pos 4.
    try bindAndCommit(&ledger, s0, &prompt);
    try pool.advancePrefill(s0, 4, 0x1111);
    try pool.transition(s0, .decoding);
    try std.testing.expectEqual(@as(usize, 2), pool.prefillingSlots().len);
    try std.testing.expectEqual(@as(usize, 1), pool.decodingSlots().len);
    try std.testing.expect(pool.decodingSlots()[0].eql(s0));

    // Bind & commit 6 speculative tokens onto s0 (len: 4 -> 7 -> 10, 1 page -> 3 pages).
    try bindAndCommit(&ledger, s0, &.{ 50, 51, 52 });
    try pool.appendDecodedTokens(s0, &.{ 50, 51, 52 }, 0x2222);
    try bindAndCommit(&ledger, s0, &.{ 53, 54, 55 });
    try pool.appendDecodedTokens(s0, &.{ 53, 54, 55 }, 0x3333);

    const info0 = try pool.slotInfo(s0);
    try std.testing.expectEqual(@as(u32, 10), info0.kv_len);
    try std.testing.expectEqual(@as(u32, 3), info0.kv_page_count);
    try std.testing.expectEqual(@as(u32, 13), pool.freePageCount());

    // Speculative rejection: reject last 3 tokens (kv_len 10 -> 7, pages 3 -> 2, SSM -> 0x2222).
    const rb1 = try pool.rewindSpeculative(s0, 3);
    try std.testing.expectEqual(@as(u32, 7), rb1.new_kv_len);
    try std.testing.expectEqual(@as(u32, 3), rb1.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rb1.freed_pages);
    try std.testing.expectEqual(@as(u32, 7), rb1.checkpoint_pos);
    try std.testing.expectEqual(@as(u64, 0x2222), rb1.restored_ssm_handle);
    try std.testing.expectEqual(@as(u32, 14), pool.freePageCount());
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40, 50, 51, 52 }, (try pool.getConst(s0)).tokenHistory());

    // Reject 10 more tokens: must clamp safely at `prompt_len` (4), restoring SSM 0x1111 and 1 page!
    const rb2 = try pool.rewindSpeculative(s0, 10);
    try std.testing.expectEqual(@as(u32, 4), rb2.new_kv_len);
    try std.testing.expectEqual(@as(u32, 3), rb2.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rb2.freed_pages);
    try std.testing.expectEqual(@as(u32, 4), rb2.checkpoint_pos);
    try std.testing.expectEqual(@as(u64, 0x1111), rb2.restored_ssm_handle);
    try std.testing.expectEqual(@as(u32, 15), pool.freePageCount());

    // Test O(1) swap-remove compaction when releasing s1, s0, s2.
    try pool.transition(s1, .finishing);
    _ = try pool.release(s1);
    try std.testing.expectEqual(@as(usize, 2), pool.activeSlots().len);
    try std.testing.expectEqual(@as(usize, 1), pool.prefillingSlots().len);
    try std.testing.expect(pool.prefillingSlots()[0].eql(s2));

    try pool.transition(s0, .finishing);
    _ = try pool.release(s0);
    _ = try pool.releaseImmediate(s2);
    try std.testing.expectEqual(@as(usize, 0), pool.activeSlots().len);
    try std.testing.expectEqual(@as(u32, 16), pool.freePageCount());

    // Re-acquiring increments generation so stale handles are rejected.
    const s_reused = try pool.acquire(200, &prompt, 4, 1, 0);
    try std.testing.expect(s_reused.generation >= 2);
    _ = try pool.releaseImmediate(s_reused);
}

// ── 3. Scheduler: Admission, Interleaving, Priority, Exclusivity & B=64 ──────

test "quickbatch.scheduler: Bill.fitsAfterEviction credits ONLY reclaimable and restore-before-evict protects own prefix" {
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

    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 6,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.init(std.testing.allocator, &ledger, .{
        .max_batch_size = 4,
        .bytes_per_page = 1024,
        .memory_budget_bytes = 6 * 1024,
        .max_prefill_chunk_tokens = 64,
        .interleave_prefill_chunk_tokens = 64,
    });
    defer sched.deinit();

    // Prompt A (2 pages = 8 tokens) runs and caches in radix_cache (OLDER tick!).
    const pa = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &pa, .max_new_tokens = 1 });
    const p1 = try sched.planNextStep();
    try execPrefillPlan(&ledger, &sched, &p1, 0xAA);
    _ = try sched.planNextStep();
    try std.testing.expect(try sched.commitDecode(1, &.{100}, true, 0));

    // Prompt B (2 pages = 8 tokens, disjoint) runs and caches in radix_cache (NEWER tick!).
    const pb = [_]i32{ 91, 92, 93, 94, 95, 96, 97, 98 };
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &pb, .max_new_tokens = 1 });
    const p2 = try sched.planNextStep();
    try execPrefillPlan(&ledger, &sched, &p2, 0xBB);
    _ = try sched.planNextStep();
    try std.testing.expect(try sched.commitDecode(2, &.{200}, true, 0));

    try std.testing.expectEqual(@as(u64, 4096), sched.radix_cache.evictableBytes());
    try std.testing.expectEqual(@as(u64, 2048), sched.availableMemoryBytes());

    const pa2 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22 };
    var bill_a2: qb.Bill = .{};
    const verdict = sched.checkAdmission(&pa2, 1, false, 0, &bill_a2);
    try std.testing.expectEqual(qb.AdmissionVerdict.evict_and_admit, verdict);
    try std.testing.expectEqual(@as(u64, 4096), bill_a2.needed);
    try std.testing.expectEqual(@as(u64, 2048), bill_a2.available);
    try std.testing.expectEqual(@as(u64, 4096), bill_a2.evictable);
    try std.testing.expectEqual(@as(u64, 2048), bill_a2.reclaimable);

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

    const huge: [32]i32 = @splat(5);
    try std.testing.expectError(error.RefusedMemory, sched.submit(.{
        .request_id = 99,
        .prompt_tokens = &huge,
        .max_new_tokens = 4,
    }));

    try std.testing.expect(sched.cancel(3));
    _ = sched.evictFromCache(std.math.maxInt(u64));
    const st = sched.stats();
    try std.testing.expectEqual(@as(u32, 6), st.free_pages);
    try std.testing.expectEqual(@as(u32, 0), st.cached_pages);
    try std.testing.expectEqual(@as(u64, 0), st.live_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 6 * 1024), st.available_memory_bytes);
}

test "quickbatch.scheduler: chunked prefill + decode interleaving (count & wall-time decode share)" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 8,
        .num_pages = 512,
        .page_size = 16,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.init(std.testing.allocator, &ledger, .{
        .max_batch_size = 8,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 2048,
        .interleave_prefill_chunk_tokens = 512,
        .interleave_decode_rounds = 1,
        .max_interleave_decode_rounds = 4,
        .decode_share_bps = 5000,
        .max_draft_tokens = 4,
        .batch_spec_max_slots = 1,
    });
    defer sched.deinit();

    const warm_p: [16]i32 = @splat(7);
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &warm_p, .max_new_tokens = 1 });
    const pw = try sched.planNextStep();
    try execPrefillPlan(&ledger, &sched, &pw, 0);
    _ = try sched.planNextStep();
    _ = try sched.commitDecode(1, &.{99}, true, 0);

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

    const p1 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, p1.stepKind());
    try std.testing.expectEqual(@as(u8, 1), p1.item_count);
    try std.testing.expectEqual(@as(u64, 3), p1.items[0].request_id);
    try std.testing.expectEqual(@as(u32, 512), p1.items[0].token_count);
    try execPrefillPlan(&ledger, &sched, &p1, 0);
    sched.recordStepDuration(.prefill_chunk, 10_000_000);

    const p2 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, p2.stepKind());
    try std.testing.expectEqual(@as(u8, 1), p2.item_count);
    try std.testing.expectEqual(@as(u64, 2), p2.items[0].request_id);
    try std.testing.expectEqual(@as(u16, 4), p2.items[0].draft_width);
    try std.testing.expectEqual(@as(u32, 5), p2.items[0].token_count);
    try bindAndCommit(&ledger, p2.items[0].seqHandle(), &.{101});
    _ = try sched.commitDecode(2, &.{101}, false, 0);
    sched.recordStepDuration(.decode_batch, 4_000_000);

    const p3 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, p3.stepKind());
    try bindAndCommit(&ledger, p3.items[0].seqHandle(), &.{102});
    _ = try sched.commitDecode(2, &.{102}, false, 0);
    sched.recordStepDuration(.decode_batch, 7_000_000);

    const p4 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, p4.stepKind());
    try std.testing.expectEqual(@as(u32, 512), p4.items[0].token_offset);
    try std.testing.expectEqual(@as(u32, 512), p4.items[0].token_count);
    try execPrefillPlan(&ledger, &sched, &p4, 0);
}

test "quickbatch.scheduler: priority, anti-starvation aging, and exclusive non-HOL admission" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 256,
        .page_size = 8,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.init(std.testing.allocator, &ledger, .{
        .max_batch_size = 2,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 128,
        .interleave_prefill_chunk_tokens = 128,
    });
    defer sched.deinit();
    sched.starvation_age_steps = 4;

    const p = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };

    try sched.submit(.{ .request_id = 1, .prompt_tokens = &p, .max_new_tokens = 2, .exclusive = true });
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &p, .max_new_tokens = 2, .exclusive = true });
    try sched.submit(.{ .request_id = 3, .prompt_tokens = &p, .max_new_tokens = 2, .exclusive = false });

    const plan1 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, plan1.stepKind());
    try std.testing.expectEqual(@as(u8, 2), plan1.item_count);
    try std.testing.expect(sched.slotForRequest(1) != null);
    try std.testing.expect(sched.slotForRequest(3) != null);
    try std.testing.expect(sched.slotForRequest(2) == null);

    try std.testing.expect(sched.cancel(1));
    try std.testing.expect(sched.cancel(2));
    try std.testing.expect(sched.cancel(3));

    try sched.submit(.{ .request_id = 10, .prompt_tokens = &p, .max_new_tokens = 10 });
    try sched.submit(.{ .request_id = 11, .prompt_tokens = &p, .max_new_tokens = 10 });
    const p10 = try sched.planNextStep();
    try execPrefillPlan(&ledger, &sched, &p10, 0);

    try sched.submit(.{ .request_id = 20, .prompt_tokens = &p, .max_new_tokens = 2, .priority = .background });

    for (0..5) |_| {
        const dp = try sched.planNextStep();
        for (dp.slice()) |it| {
            try bindAndCommit(&ledger, it.seqHandle(), &.{1});
            _ = try sched.commitDecode(it.request_id, &.{1}, false, 0);
        }
    }

    try sched.submit(.{ .request_id = 21, .prompt_tokens = &p, .max_new_tokens = 2, .priority = .high });
    try std.testing.expect(sched.cancel(10));
    _ = try sched.planNextStep();
    try std.testing.expect(sched.slotForRequest(20) != null);
    try std.testing.expect(sched.slotForRequest(21) == null);
}

test "quickbatch.scheduler: B=64 saturated batch packing, deterministic order, cancellation, and zero page leaks" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 64,
        .num_pages = 512,
        .page_size = 16,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.init(std.testing.allocator, &ledger, .{
        .max_batch_size = 64,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 4096,
        .interleave_prefill_chunk_tokens = 1024,
        .max_draft_tokens = 4,
        .batch_spec_max_slots = 1,
    });
    defer sched.deinit();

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

    const pre_plan = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, pre_plan.stepKind());
    try std.testing.expectEqual(@as(u8, 64), pre_plan.item_count);
    try std.testing.expectEqual(@as(u32, 1024), pre_plan.total_tokens);
    try std.testing.expectEqual(@as(usize, 6), sched.pendingCount());
    try std.testing.expectEqual(@as(usize, 64), sched.activeSlotCount());
    try execPrefillPlan(&ledger, &sched, &pre_plan, 0);

    const dec_plan = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, dec_plan.stepKind());
    try std.testing.expectEqual(@as(u8, 64), dec_plan.item_count);
    try std.testing.expectEqual(@as(u32, 64), dec_plan.total_tokens);
    for (dec_plan.slice(), 0..) |item, idx| {
        try std.testing.expectEqual(@as(u32, @intCast(idx)), item.seqHandle().slot);
        try std.testing.expectEqual(@as(u16, 0), item.draft_width);
        try std.testing.expectEqual(@as(u32, 1), item.token_count);
    }

    for (1..11) |rid| {
        try std.testing.expect(sched.cancel(@intCast(rid)));
    }
    try std.testing.expect(!sched.cancel(1));
    try std.testing.expect(sched.cancel(65));
    try std.testing.expect(sched.cancel(66));
    try std.testing.expectEqual(@as(usize, 54), sched.activeSlotCount());
    try std.testing.expectEqual(@as(usize, 4), sched.pendingCount());

    var guard: usize = 0;
    while (guard < 100) : (guard += 1) {
        const step = try sched.planNextStep();
        switch (step.stepKind()) {
            .idle => break,
            .prefill_chunk => try execPrefillPlan(&ledger, &sched, &step, 0),
            .decode_batch => {
                for (step.slice()) |item| {
                    try bindAndCommit(&ledger, item.seqHandle(), &.{999});
                    _ = try sched.commitDecode(item.request_id, &.{999}, false, 0);
                }
            },
        }
    }
    try std.testing.expect(guard < 100);
    try std.testing.expectEqual(@as(usize, 0), sched.activeSlotCount());
    try std.testing.expectEqual(@as(usize, 0), sched.pendingCount());

    _ = sched.evictFromCache(std.math.maxInt(u64));
    const st = sched.stats();
    try std.testing.expectEqual(@as(u32, 512), st.free_pages);
    try std.testing.expectEqual(@as(u32, 0), st.cached_pages);
    try std.testing.expectEqual(@as(u64, 0), st.live_reserved_bytes);
    try std.testing.expectEqual(@as(u64, 0), st.evictable_cache_bytes);
    try std.testing.expectEqual(sched.effectiveMemoryBudget(), st.available_memory_bytes);
}

// ── 4. FAILS-ID Defect-Class Regression Tests (B02..B11, E02, D02) ───────────

test "B02: pages are allocated at Phase-1 bind before execute, never during commit" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.init(std.testing.allocator, &ledger, .{
        .max_batch_size = 4,
        .max_prefill_chunk_tokens = 16,
        .interleave_prefill_chunk_tokens = 16,
    });
    defer sched.deinit();

    const prompt = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 }; // 2 pages
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &prompt, .max_new_tokens = 4 });
    const plan = try sched.planNextStep();
    const seq = plan.items[0].seqHandle();

    // Committing prefill WITHOUT binding & completing a lease MUST fail (no pages allocated at commit!).
    try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
    try std.testing.expectError(error.InvalidPhase, sched.commitPrefill(1, 8, 0));
    try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);

    // Phase-1 bind allocates BOTH pages BEFORE execution/completion.
    const lid = try ledger.bind(TEST_QUEUE_ID, &.{.{
        .seq = seq,
        .append = 8,
        .tokens = &prompt,
    }}, .{});
    try std.testing.expectEqual(@as(u32, 6), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(usize, 2), (try ledger.seqPages(seq)).len);
    // Still uncommitted before lease completion -> commitPrefill still refuses.
    try std.testing.expectError(error.InvalidPhase, sched.commitPrefill(1, 8, 0));

    // Complete lease -> now commitPrefill succeeds without allocating any new pages.
    try ledger.complete(lid, .ok);
    const free_before_commit = ledger.stats().free_pages;
    try sched.commitPrefill(1, 8, 0);
    try std.testing.expectEqual(free_before_commit, ledger.stats().free_pages);
}

test "B03: page-aligned EOS inserts no unwritten page into radix cache" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.init(std.testing.allocator, &ledger, .{
        .max_batch_size = 4,
        .max_prefill_chunk_tokens = 16,
        .interleave_prefill_chunk_tokens = 16,
    });
    defer sched.deinit();

    // 3-token prompt (< 1 full page of 4 tokens).
    const prompt = [_]i32{ 10, 20, 30 };
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &prompt, .max_new_tokens = 4 });
    const plan = try sched.planNextStep();
    try execPrefillPlan(&ledger, &sched, &plan, 0);
    const seq = sched.slotForRequest(1).?;
    try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq));

    // Sampled EOS token `99` would make prompt+accepted == 4 (page-aligned!),
    // but token `99` was NEVER bound/written to KV in the ledger!
    // Old quickbatch incremented kv_len to 4 and inserted a full page with an unwritten slot 3.
    try std.testing.expect(try sched.commitDecode(1, &.{99}, true, 0));

    // Radix cache MUST contain 0 pages (ledger committed len was 3 < page_size 4).
    try std.testing.expectEqual(@as(usize, 0), sched.radix_cache.cachedPageCount());
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().radix_pages);
    try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
}

test "B05: rollback into shared prefix page triggers copy-on-write on next bind" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.init(std.testing.allocator, &ledger, .{
        .max_batch_size = 4,
        .max_prefill_chunk_tokens = 16,
        .interleave_prefill_chunk_tokens = 16,
    });
    defer sched.deinit();

    // Request 1 commits 2 full pages [1..8] into radix_cache.
    const p_shared = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &p_shared, .max_new_tokens = 1 });
    const p1 = try sched.planNextStep();
    try execPrefillPlan(&ledger, &sched, &p1, 0);
    _ = try sched.planNextStep();
    try std.testing.expect(try sched.commitDecode(1, &.{100}, true, 0));
    try std.testing.expectEqual(@as(usize, 2), sched.radix_cache.cachedPageCount());

    // Request 2 hits both shared pages, then rolls back into the middle of shared page 1 (len 8 -> 6).
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &p_shared, .max_new_tokens = 4 });
    _ = try sched.planNextStep();
    const s2 = sched.slotForRequest(2).?;
    const orig_page1 = (try ledger.seqPages(s2))[1];
    try std.testing.expect(try ledger.pageRefs(orig_page1) >= 2);

    const rb = try sched.slot_pool.rollbackTo(s2, 6);
    try std.testing.expectEqual(@as(u32, 6), rb.new_kv_len);
    // Page 1 is still shared with radix_cache.
    try std.testing.expectEqual(orig_page1, (try ledger.seqPages(s2))[1]);
    try std.testing.expect(try ledger.pageRefs(orig_page1) >= 2);

    // Next bind writing continuation [77, 88] into positions 6..8 MUST copy-on-write page 1!
    const lid = try ledger.bind(TEST_QUEUE_ID, &.{.{
        .seq = s2,
        .append = 2,
        .tokens = &.{ 77, 88 },
    }}, .{});
    const view = ledger.leaseView(lid).?;
    try std.testing.expectEqual(@as(usize, 1), view.cow_copies.len);
    try std.testing.expectEqual(orig_page1, view.cow_copies[0].src_page);
    try std.testing.expect(view.cow_copies[0].dst_page != orig_page1);
    try std.testing.expectEqual(@as(u32, 2), view.cow_copies[0].copy_tokens);
    try ledger.complete(lid, .ok);

    // Original radix page still retains original tokens [5, 6, 7, 8], untouched by s2's write!
    try std.testing.expectEqualSlices(i32, &.{ 5, 6, 7, 8 }, ledger.pageCommittedTokens(orig_page1).?);
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4, 5, 6, 77, 88 }, try ledger.seqTokens(s2));
}

test "B07: cancel mid-step keeps pages draining until lease completes, preventing premature reuse" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 1, // only 1 slot to prove ending slot cannot be re-acquired mid-flight!
        .num_pages = 2,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.init(std.testing.allocator, &ledger, .{
        .max_batch_size = 1,
        .max_prefill_chunk_tokens = 16,
        .interleave_prefill_chunk_tokens = 16,
    });
    defer sched.deinit();

    const p1 = [_]i32{ 1, 2, 3, 4, 5, 6, 7 }; // 7 prompt + 1 max_new = 8 tokens (all 2 pages)
    try sched.submit(.{ .request_id = 9, .prompt_tokens = &p1, .max_new_tokens = 1 });
    const plan = try sched.planNextStep();
    const s9 = plan.items[0].seqHandle();

    // Bind lease (step is now in flight on GPU; both pages pinned).
    const lid = try ledger.bind(TEST_QUEUE_ID, &.{.{
        .seq = s9,
        .append = 7,
        .tokens = &p1,
    }}, .{});
    const pages_in_flight = try std.testing.allocator.dupe(u32, try ledger.seqPages(s9));
    defer std.testing.allocator.free(pages_in_flight);

    // Cancel request 9 WHILE lease is open!
    try std.testing.expect(sched.cancel(9));
    try std.testing.expectEqual(kv.SeqState.ending, try ledger.seqState(s9));
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 2), ledger.stats().draining_pages);
    try std.testing.expectEqual(@as(u64, 0), sched.availableMemoryBytes());
    for (pages_in_flight) |pid| {
        try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(pid));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(pid));
    }

    // Submit request 10 while request 9's lease is STILL open: MUST NOT admit or steal pages!
    const p2 = [_]i32{ 9, 10, 11, 12 };
    try sched.submit(.{ .request_id = 10, .prompt_tokens = &p2, .max_new_tokens = 1 });
    const idle_plan = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.idle, idle_plan.stepKind());
    try std.testing.expect(sched.slotForRequest(10) == null);

    // Once the in-flight lease completes, draining pages recycle and request 10 admits on gen+1!
    try ledger.complete(lid, .ok);
    try std.testing.expectEqual(@as(u32, 2), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().draining_pages);
    try std.testing.expectEqual(@as(u64, 2048), sched.availableMemoryBytes());

    const plan10 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, plan10.stepKind());
    const s10 = plan10.items[0].seqHandle();
    try std.testing.expectEqual(s9.slot, s10.slot);
    try std.testing.expectEqual(s9.generation + 1, s10.generation);
}

test "B08: stale SeqHandle refused across SlotPool and C ABI, and max generation retires without wrap" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 1,
        .num_pages = 4,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var pool = try qb.SlotPool.init(std.testing.allocator, &ledger, .{ .max_slots = 1 });
    defer pool.deinit();

    const p = [_]i32{ 1, 2, 3, 4 };
    const h1 = try pool.acquire(1, &p, 4, 1, 0);
    _ = try pool.releaseImmediate(h1);

    // Re-acquire same physical slot 0 -> generation bumped to 2.
    const h2 = try pool.acquire(2, &p, 4, 1, 0);
    try std.testing.expectEqual(h1.slot, h2.slot);
    try std.testing.expectEqual(@as(u32, 2), h2.generation);

    // Stale h1 MUST be refused everywhere (SlotPool & Ledger).
    try std.testing.expectError(error.StaleHandle, pool.transition(h1, .decoding));
    try std.testing.expectError(error.StaleHandle, pool.advancePrefill(h1, 4, 0));
    try std.testing.expectError(error.StaleHandle, pool.rollbackTo(h1, 0));
    try std.testing.expectError(error.StaleHandle, pool.slotInfo(h1));
    try std.testing.expectError(error.StaleHandle, pool.releaseImmediate(h1));
    try std.testing.expectError(error.StaleHandle, ledger.bind(TEST_QUEUE_ID, &.{.{ .seq = h1, .append = 0 }}, .{}));

    // Max generation retirement: bump h2 to maxInt(u32), end it -> slot permanently retired, never wraps!
    const h_max = try ledger.setSlotGenerationForTest(h2, std.math.maxInt(u32));
    // Update pool's recorded handle to match the test hook, then release.
    pool.slots[h_max.slot].handle = h_max;
    _ = try pool.releaseImmediate(h_max);
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().retired_slots);
    try std.testing.expectEqual(@as(u32, 0), pool.freeSlotCount());
    try std.testing.expectError(error.PoolExhausted, pool.acquire(3, &p, 4, 1, 0));
}

test "B10: single shared Ledger across Scheduler, RadixPrefixCache, and external borrower (no second allocator)" {
    // Compile-time structural proofs that the second page allocator and caller kv_len copies are deleted.
    try std.testing.expect(!@hasDecl(qb.SlotPool, "allocPage"));
    try std.testing.expect(!@hasDecl(qb.SlotPool, "releasePage"));
    try std.testing.expect(!@hasDecl(qb.SlotPool, "ensurePagesForLen"));
    try std.testing.expect(!@hasField(qb.Slot, "kv_pages"));
    try std.testing.expect(!@hasField(qb.Slot, "kv_len"));
    try std.testing.expect(!@hasField(qb.StepItem, "kv_len"));

    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 6,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.init(std.testing.allocator, &ledger, .{
        .max_batch_size = 2,
        .max_prefill_chunk_tokens = 16,
        .interleave_prefill_chunk_tokens = 16,
    });
    defer sched.deinit();

    // External consumer opens a sequence directly on the SAME ledger and binds 2 pages.
    const ext_seq = try ledger.open();
    try bindAndCommit(&ledger, ext_seq, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    // Scheduler immediately sees 4 free pages (NOT 6!), proving one shared allocator.
    try std.testing.expectEqual(@as(u32, 4), sched.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 4), sched.slot_pool.freePageCount());

    // Ending ext_seq immediately returns its 2 pages to Scheduler's view.
    _ = try ledger.end(ext_seq, 0, null);
    try std.testing.expectEqual(@as(u32, 6), sched.stats().free_pages);
}

test "B11: radix entries hold real ledger refs and trim releases refs without exposing raw page IDs" {
    // Compile-time proof that trimCollect / evictLru (returning raw page IDs) are deleted.
    try std.testing.expect(!@hasDecl(qb.RadixPrefixCache, "trimCollect"));
    try std.testing.expect(!@hasDecl(qb.RadixPrefixCache, "evictLru"));
    try std.testing.expect(!@hasDecl(qb.RadixPrefixCache, "insertPrefix"));

    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 4,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var cache = try qb.RadixPrefixCache.initWithConfig(std.testing.allocator, &ledger, 1024, 0);
    defer cache.deinit();

    // Sequence 1 commits 2 pages and inserts them into radix, then ends.
    const s1 = try ledger.open();
    const toks1 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try bindAndCommit(&ledger, s1, &toks1);
    const p1_ids = try std.testing.allocator.dupe(u32, try ledger.seqPages(s1));
    defer std.testing.allocator.free(p1_ids);

    const ins = try cache.insertFromSeq(s1, 8, 0);
    try std.testing.expectEqual(@as(u32, 2), ins.inserted_pages);
    _ = try ledger.end(s1, 0, null);

    // Because radix holds real ledger refs, s1's pages are NOT freed when s1 ends!
    try std.testing.expectEqual(@as(u32, 2), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 2), ledger.stats().radix_pages);
    for (p1_ids) |pid| {
        try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(pid));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(pid));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pageRadixRefs(pid));
    }

    // Sequence 2 allocates 2 pages: MUST get distinct free pages, NEVER s1's cached pages!
    const s2 = try ledger.open();
    try bindAndCommit(&ledger, s2, &.{ 91, 92, 93, 94, 95, 96, 97, 98 });
    for (try ledger.seqPages(s2)) |pid2| {
        try std.testing.expect(pid2 != p1_ids[0] and pid2 != p1_ids[1]);
    }
    _ = try ledger.end(s2, 0, null);

    // Trim returns bytes only and drops ledger radix_refs directly back to free_pages.
    const freed_bytes = try cache.trim(2048);
    try std.testing.expectEqual(@as(u64, 2048), freed_bytes);
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().radix_pages);
    try std.testing.expectEqual(@as(u32, 4), ledger.stats().free_pages);
}

test "E02: full prefix hit rewind(prompt_len - 1) + re-prefill triggers COW and leaves reader A untouched" {
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.init(std.testing.allocator, &ledger, .{
        .max_batch_size = 4,
        .max_prefill_chunk_tokens = 16,
        .interleave_prefill_chunk_tokens = 16,
    });
    defer sched.deinit();

    // Prompt A (2 full pages = 8 tokens) runs and caches in radix_cache, staying active in decoding.
    const prompt = [_]i32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &prompt, .max_new_tokens = 4 });
    const plan_a = try sched.planNextStep();
    try execPrefillPlan(&ledger, &sched, &plan_a, 0);
    const seq_a = sched.slotForRequest(1).?;
    const a_page1 = (try ledger.seqPages(seq_a))[1];

    // Prompt B submits the exact same 8-token prompt -> 100% prefix hit (shared pages with A & radix).
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &prompt, .max_new_tokens = 4 });
    _ = try sched.planNextStep();
    const seq_b = sched.slotForRequest(2).?;
    try std.testing.expectEqual(a_page1, (try ledger.seqPages(seq_b))[1]);
    try std.testing.expectEqual(@as(u32, 3), try ledger.pageRefs(a_page1)); // A + B + radix

    // Engine E02 path: full prefix hit rewinds B to prompt_len - 1 (7), moving B back to
    // prefilling so the scheduler plans the 1-token tail re-prefill, and Ledger.bind COWs page 1.
    const rb = try sched.rollbackTo(2, 7);
    try std.testing.expectEqual(@as(u32, 7), rb.new_kv_len);
    const plan_b = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, plan_b.stepKind());
    try std.testing.expectEqual(@as(u8, 1), plan_b.item_count);
    try std.testing.expectEqual(@as(u32, 7), plan_b.items[0].token_offset);
    try std.testing.expectEqual(@as(u32, 1), plan_b.items[0].token_count);

    const lid = try ledger.bind(TEST_QUEUE_ID, &.{.{
        .seq = seq_b,
        .append = 1,
        .tokens = &.{80},
    }}, .{});
    const view = ledger.leaseView(lid).?;
    // Ledger MUST emit COW copy of [page_start=4, write_pos=7) (3 tokens) to a private page for B!
    try std.testing.expectEqual(@as(usize, 1), view.cow_copies.len);
    try std.testing.expectEqual(a_page1, view.cow_copies[0].src_page);
    try std.testing.expect(view.cow_copies[0].dst_page != a_page1);
    try std.testing.expectEqual(@as(u32, 3), view.cow_copies[0].copy_tokens);
    try ledger.complete(lid, .ok);
    try sched.commitPrefill(2, 1, 0);

    // Sequence A still holds its untouched original page; B now holds its own private copy.
    try std.testing.expectEqual(a_page1, (try ledger.seqPages(seq_a))[1]);
    try std.testing.expect((try ledger.seqPages(seq_b))[1] != a_page1);
}

// ── 5. Pinned C ABI v2 Layout, External Leases, & D02 Functional Tests ───────

test "quickbatch.c_abi: pinned extern struct sizes and offsets match include/quickbatch.h (ABI v2)" {
    try std.testing.expectEqual(@as(u32, 2), c_abi.QB_ABI_VERSION);

    try std.testing.expectEqual(@as(usize, 16), @sizeOf(c_abi.QbVersion));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(c_abi.QbLedgerConfig));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(c_abi.QbLedgerConfig, "bytes_per_page"));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(c_abi.QbLedgerStats));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(c_abi.QbLedgerStats, "bytes_per_page"));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(c_abi.QbCowCopy));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c_abi.QbLeaseOut));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(c_abi.QbBill));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c_abi.QbPrefixMatch));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(c_abi.QbInsertResult));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(c_abi.QbTrimResult));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(c_abi.QbRadixStats));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(c_abi.QbRollbackResult));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(c_abi.QbSlotInfo));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(c_abi.QbSlotInfo, "seq_handle"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(c_abi.QbSlotInfo, "kv_page_count"));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(c_abi.QbSlotPoolStats));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(c_abi.QbSchedulerConfig));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(c_abi.QbSchedulerConfig, "bytes_per_page"));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(c_abi.QbStepItem));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(c_abi.QbStepItem, "seq_handle"));
    try std.testing.expectEqual(@as(usize, 2584), @sizeOf(c_abi.QbStepPlan));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(c_abi.QbSchedulerStats));

    if (@sizeOf(usize) == 8) {
        try std.testing.expectEqual(@as(usize, 24), @sizeOf(c_abi.QbBindItem));
        try std.testing.expectEqual(@as(usize, 64), @sizeOf(c_abi.QbLeaseBuffers));
        try std.testing.expectEqual(@as(usize, 40), @sizeOf(c_abi.QbSubmitRequest));
    }
}

test "quickbatch.c_abi: end-to-end ABI v2 ledger, lease bind/complete, radix, slot pool, and scheduler" {
    var ver: c_abi.QbVersion = .{};
    try std.testing.expectEqual(@as(u32, 2), c_abi.qb_version(&ver));
    try std.testing.expectEqual(@as(u32, 2), ver.abi_version);
    try std.testing.expectEqualStrings("0.3.0", std.mem.span(c_abi.qb_version_string()));

    // Create ONE shared ledger.
    var lcfg: c_abi.QbLedgerConfig = undefined;
    c_abi.qb_ledger_config_default(&lcfg);
    lcfg.max_slots = 8;
    lcfg.num_pages = 32;
    lcfg.page_size = 4;
    lcfg.bytes_per_page = 2048;
    const ledger = c_abi.qb_ledger_create(&lcfg) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_ledger_destroy(ledger);

    // 1. Standalone Radix + Ledger C ABI round-trip (zero raw page IDs exposed).
    {
        const rc = c_abi.qb_radix_create(ledger, 2048, 0) orelse return error.TestUnexpectedResult;
        defer c_abi.qb_radix_destroy(rc);

        var seq1: u64 = 0;
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_open(ledger, &seq1));
        const toks = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };

        // queue_id == 0 must be refused without locking queue.
        const bad_item = [_]c_abi.QbBindItem{.{ .seq_handle = seq1, .tokens = &toks, .append = 8 }};
        var lout: c_abi.QbLeaseOut = .{};
        try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_lease_bind(ledger, 0, &bad_item, 1, null, &lout));

        // Buffer-too-small dry-run reports exact required sizes with zero ledger mutation.
        try std.testing.expectEqual(c_abi.QB_ERR_BUFFER_TOO_SMALL, c_abi.qb_lease_bind(ledger, 7, &bad_item, 1, null, &lout));
        try std.testing.expectEqual(@as(u64, 0), lout.lease_id);
        try std.testing.expectEqual(@as(u32, 2), lout.block_table_count);
        try std.testing.expectEqual(@as(u32, 8), lout.slot_mapping_count);
        try std.testing.expectEqual(@as(u32, 1), lout.seq_lens_count);

        // Bind with properly sized copy-out buffers on queue 7.
        var bt: [4]i32 = undefined;
        var sm: [8]i32 = undefined;
        var sl: [2]i32 = undefined;
        var cows: [2]c_abi.QbCowCopy = undefined;
        var bufs: c_abi.QbLeaseBuffers = .{
            .block_tables = &bt,
            .block_tables_cap = 4,
            .slot_mapping = &sm,
            .slot_mapping_cap = 8,
            .seq_lens = &sl,
            .seq_lens_cap = 2,
            .cow_copies = &cows,
            .cow_copies_cap = 2,
        };
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_bind(ledger, 7, &bad_item, 1, &bufs, &lout));
        try std.testing.expect(lout.lease_id != 0);
        try std.testing.expectEqual(@as(i32, 8), sl[0]);

        // Different queue_id (8 != 7) must be refused with QB_ERR_WRONG_QUEUE.
        var lout2: c_abi.QbLeaseOut = .{};
        try std.testing.expectEqual(c_abi.QB_ERR_WRONG_QUEUE, c_abi.qb_lease_bind(ledger, 8, &bad_item, 1, &bufs, &lout2));

        // qb_ledger_close must refuse while lease is active!
        try std.testing.expectEqual(c_abi.QB_ERR_ACTIVE_LEASE, c_abi.qb_ledger_close(ledger));

        // Complete lease (idempotent).
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_complete(ledger, lout.lease_id, true));
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_complete(ledger, lout.lease_id, true));

        // Insert committed pages from seq1 into radix, end seq1, and attach onto seq2.
        var ins: c_abi.QbInsertResult = .{};
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_insert(rc, seq1, 8, 0xCAFE, &ins));
        try std.testing.expectEqual(@as(u32, 2), ins.inserted_pages);
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_end(ledger, seq1));

        var seq2: u64 = 0;
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_open(ledger, &seq2));
        var m: c_abi.QbPrefixMatch = .{};
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_attach(rc, seq2, &toks, 8, &m));
        try std.testing.expectEqual(@as(u32, 2), m.matched_pages);
        try std.testing.expectEqual(@as(u64, 0xCAFE), m.ssm_checkpoint_id);
        var seq2_len: u32 = 0;
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_seq_len(ledger, seq2, &seq2_len));
        try std.testing.expectEqual(@as(u32, 8), seq2_len);

        var rstats: c_abi.QbRadixStats = .{};
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_stats(rc, &rstats));
        try std.testing.expectEqual(@as(u64, 4096), rstats.pinned_bytes);
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_unpin_chain(rc, m.leaf_node));
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_end(ledger, seq2));

        var trim_res: c_abi.QbTrimResult = .{};
        const freed = c_abi.qb_radix_trim(rc, 4096, &trim_res);
        try std.testing.expectEqual(@as(u64, 4096), freed);
        try std.testing.expectEqual(@as(u32, 2), trim_res.freed_pages);
    }

    // 2. Slot Pool C ABI round-trip with u64 handles + QB_ERR_STALE_HANDLE.
    {
        const sp = c_abi.qb_slot_pool_create(ledger, 4, 2048) orelse return error.TestUnexpectedResult;
        defer c_abi.qb_slot_pool_destroy(sp);

        const toks = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
        var h: u64 = 0;
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_acquire(sp, 77, &toks, 8, 8, 1, 0, &h));

        // Bind & complete prefill on shared ledger before advancing prefill.
        const bi = [_]c_abi.QbBindItem{.{ .seq_handle = h, .tokens = &toks, .append = 8 }};
        var bt: [4]i32 = undefined;
        var sm: [8]i32 = undefined;
        var sl: [1]i32 = undefined;
        var bufs: c_abi.QbLeaseBuffers = .{
            .block_tables = &bt,
            .block_tables_cap = 4,
            .slot_mapping = &sm,
            .slot_mapping_cap = 8,
            .seq_lens = &sl,
            .seq_lens_cap = 1,
        };
        var lout: c_abi.QbLeaseOut = .{};
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_bind(ledger, 7, &bi, 1, &bufs, &lout));
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_complete(ledger, lout.lease_id, true));

        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_advance_prefill(sp, h, 8, 0xBEEF));
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_transition(sp, h, @intFromEnum(qb.SlotPhase.decoding)));

        const gen_toks = [_]i32{ 50, 51, 52 };
        const bi2 = [_]c_abi.QbBindItem{.{ .seq_handle = h, .tokens = &gen_toks, .append = 3 }};
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_bind(ledger, 7, &bi2, 1, &bufs, &lout));
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_complete(ledger, lout.lease_id, true));
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_append_tokens(sp, h, &gen_toks, 3, 0xDEAD));

        var rb: c_abi.QbRollbackResult = .{};
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_rewind_speculative(sp, h, 3, &rb));
        try std.testing.expectEqual(@as(u32, 8), rb.new_kv_len);
        try std.testing.expectEqual(@as(u64, 0xBEEF), rb.restored_ssm_handle);

        var dec_handles: [4]u64 = undefined;
        try std.testing.expectEqual(@as(u32, 1), c_abi.qb_slot_decoding_handles(sp, &dec_handles, 4));
        try std.testing.expectEqual(h, dec_handles[0]);

        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_release(sp, h));
        // Stale handle refused with QB_ERR_STALE_HANDLE.
        var sinfo: c_abi.QbSlotInfo = .{};
        try std.testing.expectEqual(c_abi.QB_ERR_STALE_HANDLE, c_abi.qb_slot_info(sp, h, &sinfo));
    }

    // 3. Scheduler C ABI round-trip borrowing the same ledger.
    {
        var scfg: c_abi.QbSchedulerConfig = undefined;
        c_abi.qb_scheduler_config_default(&scfg);
        scfg.max_batch_size = 8;
        const sched = c_abi.qb_scheduler_create(ledger, &scfg) orelse return error.TestUnexpectedResult;
        defer c_abi.qb_scheduler_destroy(sched);

        const toks = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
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

        // Bind & complete prefill on shared ledger using plan.items[0].seq_handle!
        const bi = [_]c_abi.QbBindItem{.{ .seq_handle = plan.items[0].seq_handle, .tokens = &toks, .append = 8 }};
        var bt: [4]i32 = undefined;
        var sm: [8]i32 = undefined;
        var sl: [1]i32 = undefined;
        var bufs: c_abi.QbLeaseBuffers = .{
            .block_tables = &bt,
            .block_tables_cap = 4,
            .slot_mapping = &sm,
            .slot_mapping_cap = 8,
            .seq_lens = &sl,
            .seq_lens_cap = 1,
        };
        var lout: c_abi.QbLeaseOut = .{};
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_bind(ledger, 7, &bi, 1, &bufs, &lout));
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_complete(ledger, lout.lease_id, true));
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_prefill(sched, 500, 8, 0x1234));

        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
        try std.testing.expectEqual(@as(u8, @intFromEnum(qb.StepKind.decode_batch)), plan.kind);
        var finished: bool = false;
        const acc = [_]i32{ 90, 91 };
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_decode(sched, 500, &acc, 2, false, 0, &finished));
        try std.testing.expect(finished);

        var sstats: c_abi.QbSchedulerStats = .{};
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_stats(sched, &sstats));
        try std.testing.expectEqual(@as(u32, 0), sstats.active_slots);
        try std.testing.expectEqual(@as(u32, 2), sstats.cached_pages);

        try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_scheduler_plan_step(null, &plan));
        try std.testing.expect(!c_abi.qb_scheduler_cancel(null, 500));
    }

    // All borrowers destroyed & leases completed -> ledger close succeeds cleanly with 32 free pages.
    var lstats: c_abi.QbLedgerStats = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_stats(ledger, &lstats));
    try std.testing.expectEqual(@as(u32, 32), lstats.free_pages);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_close(ledger));
}

test "D02: out-of-order qb_lease_complete (N+1 ok, N failed) holds len at N start and marks seq failed" {
    var lcfg: c_abi.QbLedgerConfig = undefined;
    c_abi.qb_ledger_config_default(&lcfg);
    lcfg.max_slots = 2;
    lcfg.num_pages = 8;
    lcfg.page_size = 4;
    const ledger = c_abi.qb_ledger_create(&lcfg) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_ledger_destroy(ledger);

    var seq: u64 = 0;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_open(ledger, &seq));

    var bt: [8]i32 = undefined;
    var sm: [8]i32 = undefined;
    var sl: [2]i32 = undefined;
    var bufs: c_abi.QbLeaseBuffers = .{
        .block_tables = &bt,
        .block_tables_cap = 8,
        .slot_mapping = &sm,
        .slot_mapping_cap = 8,
        .seq_lens = &sl,
        .seq_lens_cap = 2,
    };

    // Bind lease 0 (tokens [1, 2]) and complete OK -> committed len = 2.
    const t0 = [_]i32{ 1, 2 };
    const bi0 = [_]c_abi.QbBindItem{.{ .seq_handle = seq, .tokens = &t0, .append = 2 }};
    var lo0: c_abi.QbLeaseOut = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_bind(ledger, 1, &bi0, 1, &bufs, &lo0));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_complete(ledger, lo0.lease_id, true));

    // Bind lease N (tokens [3]) and lease N+1 (tokens [4]) back-to-back.
    const t1 = [_]i32{3};
    const t2 = [_]i32{4};
    const bi1 = [_]c_abi.QbBindItem{.{ .seq_handle = seq, .tokens = &t1, .append = 1 }};
    const bi2 = [_]c_abi.QbBindItem{.{ .seq_handle = seq, .tokens = &t2, .append = 1 }};
    var lo1: c_abi.QbLeaseOut = .{};
    var lo2: c_abi.QbLeaseOut = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_bind(ledger, 1, &bi1, 1, &bufs, &lo1));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_bind(ledger, 1, &bi2, 1, &bufs, &lo2));

    // Complete N+1 OK FIRST: len MUST stay at 2 (cannot advance past uncompleted N).
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_complete(ledger, lo2.lease_id, true));
    var cur_len: u32 = 0;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_seq_len(ledger, seq, &cur_len));
    try std.testing.expectEqual(@as(u32, 2), cur_len);

    // Now complete N FAILED: len MUST STILL remain at 2, and seq transitions to `.failed`!
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_complete(ledger, lo1.lease_id, false));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_seq_len(ledger, seq, &cur_len));
    try std.testing.expectEqual(@as(u32, 2), cur_len);

    var lstats: c_abi.QbLedgerStats = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_stats(ledger, &lstats));
    try std.testing.expectEqual(@as(u32, 1), lstats.failed_slots);

    // Further binds on the failed sequence are refused; ending it with keep_len=0 succeeds cleanly.
    var lo3: c_abi.QbLeaseOut = .{};
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_STATE, c_abi.qb_lease_bind(ledger, 1, &bi2, 1, &bufs, &lo3));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_end(ledger, seq));

    // Also verify qb_lease_cancel rolls back an unsubmitted trailing lease cleanly.
    var seq_c: u64 = 0;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_open(ledger, &seq_c));
    const bic = [_]c_abi.QbBindItem{.{ .seq_handle = seq_c, .tokens = &t0, .append = 2 }};
    var loc: c_abi.QbLeaseOut = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_bind(ledger, 1, &bic, 1, &bufs, &loc));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_lease_cancel(ledger, loc.lease_id));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_seq_len(ledger, seq_c, &cur_len));
    try std.testing.expectEqual(@as(u32, 0), cur_len);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_end(ledger, seq_c));

    // Owner-thread check + release/claim handoff via C ABI.
    const ThreadCtx = struct {
        l: *c_abi.QbLedger,
        open_rc_before: i32 = 0,
        claim_rc: i32 = 0,
        open_rc_after: i32 = 0,
        release_rc: i32 = 0,
        fn runCheckBlocked(ctx: *@This()) void {
            var tmp: u64 = 0;
            ctx.open_rc_before = c_abi.qb_ledger_open(ctx.l, &tmp);
            // Lock-free atomic stats remain readable from non-owner threads.
            var st: c_abi.QbLedgerStats = .{};
            std.debug.assert(c_abi.qb_ledger_stats(ctx.l, &st) == c_abi.QB_OK);
        }
        fn runHandoff(ctx: *@This()) void {
            ctx.claim_rc = c_abi.qb_ledger_claim_owner(ctx.l);
            var tmp: u64 = 0;
            ctx.open_rc_after = c_abi.qb_ledger_open(ctx.l, &tmp);
            if (ctx.open_rc_after == c_abi.QB_OK) {
                _ = c_abi.qb_ledger_end(ctx.l, tmp);
            }
            ctx.release_rc = c_abi.qb_ledger_release_owner(ctx.l);
        }
    };
    var tctx: ThreadCtx = .{ .l = ledger };
    const t1_thr = try std.Thread.spawn(.{}, ThreadCtx.runCheckBlocked, .{&tctx});
    t1_thr.join();
    try std.testing.expectEqual(c_abi.QB_ERR_WRONG_THREAD, tctx.open_rc_before);

    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_release_owner(ledger));
    const t2_thr = try std.Thread.spawn(.{}, ThreadCtx.runHandoff, .{&tctx});
    t2_thr.join();
    try std.testing.expectEqual(c_abi.QB_OK, tctx.claim_rc);
    try std.testing.expectEqual(c_abi.QB_OK, tctx.open_rc_after);
    try std.testing.expectEqual(c_abi.QB_OK, tctx.release_rc);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_claim_owner(ledger));

    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_close(ledger));
}
