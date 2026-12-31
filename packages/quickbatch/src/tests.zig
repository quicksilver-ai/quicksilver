// SPDX-License-Identifier: Apache-2.0

//! Comprehensive headless unit tests for `quickbatch`:
//! - `RadixPrefixCache`: compressed edges, mid-edge split, longest match, generation-tagged node
//!   handles (#389), per-holder pin handles (#388), deterministic LRU eviction, tail-shrinking
//!   `trim`, and exact `evictable` vs `reclaimable` invariants.
//! - `SlotPool`: generation-tagged `Handle` lifecycle (#406), `maxInt(u32)` retirement & table
//!   growth, ref-counted KV pages, SSM/GDN checkpoint rollback on speculative rejection, and O(1)
//!   dense active-slot compaction.
//! - `Scheduler`: memory admission (`fit`), restore-before-evict, chunked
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

// ── 2. Slot Pool & KV/SSM Page Manager Tests ─────────────────────────────────

/// 16 pages of 4 tokens for a hybrid model. A pool with its own ledger takes no state handle, so these tests share one.
fn hybridLedger(max_slots: u16) !qc.Ledger {
    return qc.Ledger.init(std.testing.allocator, .{ .max_slots = max_slots, .num_pages = 16, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .hybrid });
}

fn poolOnLedger(ledger: *qc.Ledger) !qb.SlotPool {
    const cfg = ledger.config();
    var pool = try qb.SlotPool.initWithLedger(std.testing.allocator, .{
        .max_slots = @intCast(cfg.max_slots),
        .total_pages = cfg.num_pages,
        .page_size = cfg.page_size,
        .bytes_per_page = cfg.bytes_per_page,
        .state_kinds = cfg.state_kinds,
    }, ledger);
    pool.allow_host_commit = true;
    return pool;
}

test "quickbatch.slot_pool: strict lifecycle, speculative rollback, SSM restore, and O(1) compaction" {
    var ledger = try hybridLedger(4);
    defer ledger.deinit();
    var pool = try poolOnLedger(&ledger);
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
    try std.testing.expectEqual(@as(u32, 10), try pool.kvLen(s0));
    try std.testing.expectEqual(@as(usize, 3), (try pool.pageTable(s0)).len);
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

test "quickbatch.scheduler: admission credits ONLY reclaimable and restore-before-evict protects own prefix" {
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
    try std.testing.expect(try sched.cancel(3));
    _ = try sched.evictFromCache(std.math.maxInt(u64));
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
    try std.testing.expect(try sched.cancel(42));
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

/// Runs `prompt` as request 1 to its end, so that its full pages are cached. Then gives the first prompt part of the
/// same prompt as request 2.
fn firstPartOfRepeatedPrompt(kinds: qc.StateKinds, prompt: []const i32) !qb.StepItem {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 4,
        .total_kv_pages = 64,
        .page_size = 4,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 64,
        .interleave_prefill_chunk_tokens = 64,
        .state_kinds = kinds,
    });
    defer sched.deinit();
    const prompt_state: u64 = if (kinds == .hybrid) 0xAA else 0;
    const answer_state: u64 = if (kinds == .hybrid) 0xAB else 0;

    try sched.submit(.{ .request_id = 1, .prompt_tokens = prompt, .max_new_tokens = 1 });
    const prefill = try sched.planNextStep();
    try sched.commitPrefill(prefill.items[0].slot_handle, @intCast(prompt.len), prompt_state);
    const decode = try sched.planNextStep();
    try std.testing.expect(try sched.commitDecode(decode.items[0].slot_handle, &.{99}, true, answer_state));

    try sched.submit(.{ .request_id = 2, .prompt_tokens = prompt, .max_new_tokens = 2 });
    const again = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, again.stepKind());
    try std.testing.expectEqual(@as(u32, 1), again.item_count);
    return again.items[0];
}

test "quickbatch.scheduler: a cached prompt still runs its last token" {
    const prompt = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 };

    // The whole prompt of 8 tokens is cached (2 pages of 4). The first new token needs the logits of the last
    // prompt token, so that token must run.
    const part = try firstPartOfRepeatedPrompt(.attention_only, prompt[0..8]);
    try std.testing.expectEqual(@as(u32, 4), part.token_offset);
    try std.testing.expectEqual(@as(u32, 4), part.token_count);
    try std.testing.expectEqual(@as(u32, 4), part.cache_restore_offset);

    for ([_]qc.StateKinds{ .attention_only, .hybrid }) |kinds| {
        for (1..prompt.len + 1) |len| {
            const p = try firstPartOfRepeatedPrompt(kinds, prompt[0..len]);
            try std.testing.expect(p.token_count > 0);
            try std.testing.expectEqual(@as(u32, @intCast(len)), p.token_offset + p.token_count);
        }
    }
}

test "quickbatch.scheduler: running the last page of a cached prompt again loses no page" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 2,
        .total_kv_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 64,
        .interleave_prefill_chunk_tokens = 64,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();

    const prompt = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    for (1..4) |id| {
        try sched.submit(.{ .request_id = id, .prompt_tokens = &prompt, .max_new_tokens = 1 });
        const prefill = try sched.planNextStep();
        const item = prefill.items[0];
        try std.testing.expectEqual(@as(u32, if (id == 1) 0 else 4), item.token_offset);
        try sched.commitPrefill(item.slot_handle, item.token_count, 0);
        const decode = try sched.planNextStep();
        try std.testing.expect(try sched.commitDecode(decode.items[0].slot_handle, &.{99}, true, 0));

        // The cache holds the 2 prompt pages once, and every other page is free.
        const st = sched.stats();
        try std.testing.expectEqual(@as(u32, 2), st.cached_pages);
        try std.testing.expectEqual(@as(u32, 14), st.free_pages);
        try std.testing.expectEqual(@as(u64, 0), st.live_reserved_bytes);
    }

    _ = try sched.evictFromCache(std.math.maxInt(u64));
    try std.testing.expectEqual(@as(u32, 16), sched.stats().free_pages);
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
        .interleave_min_pause_ms = 0, // every chunk beside a decoding slot has the smallest size
        .interleave_max_pause_ms = 0,
        .max_draft_tokens = 4,
        .batch_spec_max_slots = 1,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();

    // Request 2 (speculative enabled) runs its prompt and one decode round alone, so it is decoding.
    const short_p: [16]i32 = @splat(7);
    try sched.submit(.{
        .request_id = 2,
        .prompt_tokens = &short_p,
        .max_new_tokens = 10,
        .speculative_enabled = true,
    });
    const seed_pre = try sched.planNextStep();
    try sched.commitPrefill(seed_pre.items[0].slot_handle, 16, 0);
    const seed_dec = try sched.planNextStep();
    try std.testing.expect(!try sched.commitDecode(seed_dec.items[0].slot_handle, &.{99}, false, 0));

    // Then Request 3 arrives with a 1500-token cold prefill.
    const long_p: [1500]i32 = @splat(42);
    try sched.submit(.{
        .request_id = 3,
        .prompt_tokens = &long_p,
        .max_new_tokens = 4,
    });

    // Step 1: Req 3 is admitted (Req 2 decoding, Req 3 prefilling). No decode owed yet -> prefill_chunk
    // capped at `interleave_prefill_chunk_tokens` (512, NOT 2048) because Req 2 is decoding!
    const p1 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, p1.stepKind());
    try std.testing.expectEqual(@as(u8, 1), p1.item_count);
    try std.testing.expectEqual(@as(u64, 3), p1.items[0].request_id);
    try std.testing.expectEqual(@as(u32, 512), p1.items[0].token_count);
    try sched.commitPrefill(p1.items[0].slot_handle, 512, 0);
    // Report chunk took 10ms -> at 50% share, decode_budget_ns = 10ms!
    sched.recordStepDuration(.prefill_chunk, 512, 10_000_000);

    // Step 2: Interleaved decode_batch for Req 2 (B=1 -> speculative draft_width = 4!).
    const p2 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, p2.stepKind());
    try std.testing.expectEqual(@as(u8, 1), p2.item_count);
    try std.testing.expectEqual(@as(u64, 2), p2.items[0].request_id);
    try std.testing.expectEqual(@as(u16, 4), p2.items[0].draft_width);
    try std.testing.expectEqual(@as(u32, 5), p2.items[0].token_count);
    _ = try sched.commitDecode(p2.items[0].slot_handle, &.{101}, false, 0);
    // Decode tick took 4ms (< 10ms budget) -> wall-time share owes ANOTHER decode round!
    sched.recordStepDuration(.decode_batch, 5, 4_000_000);

    // Step 3: Second interleaved decode round (4ms + 7ms = 11ms >= 10ms budget -> satisfies share!).
    const p3 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, p3.stepKind());
    _ = try sched.commitDecode(p3.items[0].slot_handle, &.{102}, false, 0);
    sched.recordStepDuration(.decode_batch, 5, 7_000_000);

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
    try std.testing.expect(try sched.cancel(1));
    try std.testing.expect(try sched.cancel(2));
    try std.testing.expect(try sched.cancel(3));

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
    try std.testing.expect(try sched.cancel(10));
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
    try std.testing.expectEqual(@as(u32, 64), pre_plan.item_count);
    try std.testing.expectEqual(@as(u32, 1024), pre_plan.total_tokens);
    try std.testing.expectEqual(@as(usize, 6), sched.pendingCount());
    try std.testing.expectEqual(@as(usize, 64), sched.activeSlotCount());

    for (pre_plan.slice()) |item| {
        try sched.commitPrefill(item.slot_handle, item.token_count, 0);
    }

    // Saturated B=64 decode_batch: ascending `slot_handle.slot`, speculation automatically yielded (`draft_width == 0`)!
    const dec_plan = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, dec_plan.stepKind());
    try std.testing.expectEqual(@as(u32, 64), dec_plan.item_count);
    try std.testing.expectEqual(@as(u32, 64), dec_plan.total_tokens);
    for (dec_plan.slice(), 0..) |item, idx| {
        try std.testing.expectEqual(@as(u32, @intCast(idx)), item.slot_handle.slot);
        try std.testing.expectEqual(@as(u16, 0), item.draft_width);
        try std.testing.expectEqual(@as(u32, 1), item.token_count);
    }

    // Cancel 10 active decoding requests + 2 pending requests, plus duplicate/unknown cancel idempotence.
    for (1..11) |rid| {
        try std.testing.expect(try sched.cancel(@intCast(rid)));
    }
    try std.testing.expect(!(try sched.cancel(1))); // idempotent
    try std.testing.expect(try sched.cancel(65)); // pending
    try std.testing.expect(try sched.cancel(66)); // pending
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
    _ = try sched.evictFromCache(std.math.maxInt(u64));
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

    try std.testing.expectEqual(@as(usize, 80), @sizeOf(c_abi.QbSchedulerConfig));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(c_abi.QbSchedulerConfig, "bytes_per_page"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(c_abi.QbSchedulerConfig, "radix_max_bytes"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(c_abi.QbSchedulerConfig, "state_kinds"));
    try std.testing.expectEqual(@as(usize, 68), @offsetOf(c_abi.QbSchedulerConfig, "abi_version"));
    try std.testing.expectEqual(@as(usize, 76), @offsetOf(c_abi.QbSchedulerConfig, "interleave_max_pause_ms"));

    try std.testing.expectEqual(@as(usize, 48), @sizeOf(c_abi.QbStepItem));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(c_abi.QbStepItem, "slot_handle"));
    try std.testing.expectEqual(@as(usize, 20), @offsetOf(c_abi.QbStepItem, "token_offset"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(c_abi.QbStepItem, "ssm_checkpoint_handle"));

    try std.testing.expectEqual(@as(usize, 8), @offsetOf(c_abi.QbStepPlan, "item_count"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(c_abi.QbStepPlan, "evicted_bytes"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(c_abi.QbStepPlan, "items"));

    try std.testing.expectEqual(@as(usize, 64), @sizeOf(c_abi.QbSchedulerStats));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(c_abi.QbSchedulerStats, "available_memory_bytes"));

    if (@sizeOf(usize) == 8) {
        try std.testing.expectEqual(@as(usize, 40), @sizeOf(c_abi.QbStepPlan));
        try std.testing.expectEqual(@as(usize, 40), @sizeOf(c_abi.QbSubmitRequest));
        try std.testing.expectEqual(@as(usize, 32), @offsetOf(c_abi.QbSubmitRequest, "transient_extra_bytes"));
    }
}

test "quickbatch.c_abi: end-to-end version, radix, slot pool, scheduler, stale handles, and qb_last_error" {
    var ver: c_abi.QbVersion = .{};
    try std.testing.expectEqual(c_abi.QB_ABI_VERSION, c_abi.qb_version(&ver));
    try std.testing.expectEqual(@as(u32, 7), ver.abi_version);
    try std.testing.expectEqualStrings("0.5.0", std.mem.span(c_abi.qb_version_string()));
    try std.testing.expectEqualStrings("", std.mem.span(c_abi.qb_last_error()));

    // Invalid state_kinds (0 or unknown) MUST be refused on radix/slot_pool create with clear diagnostic.
    try std.testing.expectEqual(@as(?*c_abi.QbRadixCache, null), c_abi.qb_radix_create(4, 2048, 0, 0));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "invalid state_kinds") != null);
    try std.testing.expectEqual(@as(?*c_abi.QbRadixCache, null), c_abi.qb_radix_create(4, 2048, 0, 99));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "invalid state_kinds") != null);

    // Radix C ABI round-trip + stale node / double-unpin error diagnostics (#388, #389).
    const rc = c_abi.qb_radix_create(4, 2048, 0, c_abi.QB_STATE_ATTENTION_ONLY) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_radix_destroy(rc);
    const toks = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const pids = [_]u32{ 10, 11 };
    var ins: c_abi.QbInsertResult = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_insert(rc, &toks, 8, &pids, 2, 0, &ins));
    try std.testing.expectEqual(@as(u32, 2), ins.inserted_pages);
    try std.testing.expectEqual(@as(u64, 0), c_abi.qb_radix_reclaimable_for(rc, &toks, 8));

    var out_pages: [4]u32 = undefined;
    var m: c_abi.QbPrefixMatch = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_match(rc, &toks, 8, &out_pages, 4, &m));
    try std.testing.expectEqual(@as(u32, 2), m.matched_pages);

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
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_trim(rc, 4096, &trim_res));
    try std.testing.expectEqual(@as(u32, 2), trim_res.freed_pages);
    try std.testing.expectEqual(@as(u64, 4096), trim_res.freed_bytes);
    try std.testing.expectEqualStrings("", std.mem.span(c_abi.qb_last_error()));

    // Pinning evicted node handle MUST fail with QB_ERR_STALE_HANDLE.
    try std.testing.expectEqual(c_abi.QB_ERR_STALE_HANDLE, c_abi.qb_radix_pin_chain(rc, ins.leaf_node.toU64(), &pin_h));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);

    // Slot Pool C ABI round-trip + stale handle rejection (#406).
    try std.testing.expectEqual(@as(?*c_abi.QbSlotPool, null), c_abi.qb_slot_pool_create(8, 32, 4, 1024, 0));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "invalid state_kinds") != null);
    const sp = c_abi.qb_slot_pool_create(8, 32, 4, 1024, c_abi.QB_STATE_ATTENTION_ONLY) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_slot_pool_destroy(sp);
    var sh: u64 = c_abi.QB_HANDLE_INVALID;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_acquire(sp, 77, &toks, 8, 8, 1, 0, &sh));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_advance_prefill(sp, sh, 8, 0));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_transition(sp, sh, @backingInt(qb.SlotPhase.decoding)));
    const gen_toks = [_]i32{ 50, 51, 52 };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_append_tokens(sp, sh, &gen_toks, 3, 0));
    var rb: c_abi.QbRollbackResult = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_rewind_speculative(sp, sh, 3, &rb));
    try std.testing.expectEqual(@as(u32, 8), rb.new_kv_len);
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
    // Old ABI v4 (or zeroed) caller must be refused with an explicit ABI mismatch diagnostic.
    cfg.state_kinds = .hybrid;
    cfg.abi_version = 4;
    try std.testing.expectEqual(@as(?*c_abi.QbScheduler, null), c_abi.qb_scheduler_create(&cfg));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "ABI version mismatch") != null);
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "QB_ABI_VERSION=7") != null);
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
    try std.testing.expectEqual(@backingInt(qb.AdmissionVerdict.admit), c_abi.qb_scheduler_check_admission(sched, &toks, 8, 4, 0, 0, &bill));
    const req: c_abi.QbSubmitRequest = .{
        .request_id = 500,
        .prompt_tokens = &toks,
        .prompt_len = 8,
        .max_new_tokens = 2,
        .priority = @backingInt(qb.Priority.high),
        .flags = qb.scheduler.SUBMIT_FLAG_SPECULATIVE,
    };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_submit(sched, &req));

    var plan: c_abi.QbStepPlan = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    try std.testing.expectEqual(@as(u8, @backingInt(qb.StepKind.prefill_chunk)), plan.kind);
    const slot_h = plan.items[0].slot_handle.toU64();
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_prefill(sched, slot_h, 8, 0x1234));

    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    try std.testing.expectEqual(@as(u8, @backingInt(qb.StepKind.decode_batch)), plan.kind);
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
    try std.testing.expectError(qc.radix_cache.Error.InvalidConfig, qc.RadixPrefixCache.init(a, 4, 0, .attention_only));
    try std.testing.expectError(qc.radix_cache.Error.InvalidConfig, qc.RadixPrefixCache.init(a, 4, 1024, .unset));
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

    // A page so large that the bytes of all pages do not fit into u64 is refused, by the C ABI too.
    const attention = c_abi.QB_STATE_ATTENTION_ONLY;
    for ([_]u64{ 1 << 63, std.math.maxInt(u64) }) |huge| {
        if (c_abi.qb_radix_create(4, huge, 0, attention)) |rc| {
            c_abi.qb_radix_destroy(rc);
            return error.TestHugePageAccepted;
        }
        try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
        if (c_abi.qb_ledger_create(4, 8, 4, huge, attention)) |led| {
            _ = c_abi.qb_ledger_destroy(led);
            return error.TestHugePageAccepted;
        }
        try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
        try std.testing.expectError(qb.scheduler.Error.InvalidConfig, qb.Scheduler.init(a, .{
            .max_batch_size = 4,
            .total_kv_pages = 8,
            .page_size = 4,
            .bytes_per_page = huge,
            .state_kinds = .attention_only,
        }));
    }
    // The largest page that is accepted: a ledger of 8 pages, and a cache that may hold maxInt(u32) pages.
    const largest = std.math.maxInt(u64) / 8;
    var led = try qc.Ledger.init(a, .{ .max_slots = 1, .num_pages = 8, .page_size = 4, .bytes_per_page = largest, .state_kinds = .attention_only });
    led.deinit();
    try std.testing.expectError(qc.Error.InvalidConfig, qc.Ledger.init(a, .{ .max_slots = 1, .num_pages = 8, .page_size = 4, .bytes_per_page = largest + 1, .state_kinds = .attention_only }));
    const largest_cached = std.math.maxInt(u64) / std.math.maxInt(u32);
    var rc = try qc.RadixPrefixCache.init(a, 4, largest_cached, .attention_only);
    rc.deinit();
    try std.testing.expectError(qc.radix_cache.Error.InvalidConfig, qc.RadixPrefixCache.init(a, 4, largest_cached + 1, .attention_only));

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
    try std.testing.expectEqual(qb.AdmissionVerdict.admit, sched.checkAdmission(&prompt, 4, false, 0, null));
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
                    const pages = try sched.slot_pool.pageTable(item.slot_handle);
                    for (start..end) |pos| {
                        const pid = pages[pos / 4];
                        page_kv[pid][pos % 4] = kvEntry(@intCast(pos), prompt[pos]);
                    }
                },
                .decode_batch => {
                    const item = plan.items[0];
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
                    const pages = try sched.slot_pool.pageTable(item.slot_handle);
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
                        const pid = (try sched.slot_pool.pageTable(item.slot_handle))[write_pos / 4];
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

    // 4. The whole of P2 is cached. Its last token must run, so the checkpoint at 16 is too far: 8 is restored.
    var cold_p2: [6]i32 = undefined;
    ToyHybridModel.runCold(&p2, &cold_p2);
    var cached_p2: [6]i32 = undefined;
    try model.runScheduled(alloc, &sched, 4, &p2, &cached_p2, &page_kv, &r_kv, &r_ssm);
    try std.testing.expectEqual(@as(u32, 8), r_kv);
    try std.testing.expectEqual(@as(u32, 8), r_ssm);
    try std.testing.expectEqualSlices(i32, &cold_p2, &cached_p2);

    // 5. One more token after P2: the checkpoint at 16 is an exact node boundary, so all 16 tokens are restored.
    const p5 = p2 ++ [_]i32{77};
    var cold_p5: [6]i32 = undefined;
    ToyHybridModel.runCold(&p5, &cold_p5);
    var cached_p5: [6]i32 = undefined;
    try model.runScheduled(alloc, &sched, 5, &p5, &cached_p5, &page_kv, &r_kv, &r_ssm);
    try std.testing.expectEqual(@as(u32, 16), r_kv);
    try std.testing.expectEqual(@as(u32, 16), r_ssm);
    try std.testing.expectEqualSlices(i32, &cold_p5, &cached_p5);
}

test "quickbatch (#1023): hybrid rollback clamps KV length and pages to surviving SSM checkpoint" {
    var ledger = try hybridLedger(4);
    defer ledger.deinit();
    var pool = try poolOnLedger(&ledger);
    defer pool.deinit();

    const prompt = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 }; // 2 pages
    const h = try pool.acquire(1, &prompt, 16, 1, 0);
    try pool.advancePrefill(h, 8, 0x1111); // SSM checkpoint at pos 8
    try pool.transition(h, .decoding);

    // Append 4 tokens with no intermediate checkpoint at pos 10, then a checkpoint at pos 12.
    try pool.appendDecodedTokens(h, &.{ 9, 10 }, 0);
    try pool.appendDecodedTokens(h, &.{ 11, 12 }, 0x2222);
    try std.testing.expectEqual(@as(u32, 12), try pool.kvLen(h));
    try std.testing.expectEqual(@as(usize, 3), (try pool.pageTable(h)).len);

    // Roll back to target_kv_len = 10: latest surviving SSM checkpoint is at pos 8.
    // Both KV length and recurrent checkpoint position MUST restore to 8 (not KV=10, SSM=8)!
    const rb = try pool.rollbackTo(h, 10);
    try std.testing.expectEqual(@as(u32, 8), rb.new_kv_len);
    try std.testing.expectEqual(@as(u32, 8), rb.checkpoint_pos);
    try std.testing.expectEqual(@as(u64, 0x1111), rb.restored_ssm_handle);
    try std.testing.expectEqual(@as(u32, 4), rb.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rb.freed_pages);

    const s = try pool.getConst(h);
    try std.testing.expectEqual(@as(u32, 8), try pool.kvLen(h));
    try std.testing.expectEqual(@as(usize, 2), (try pool.pageTable(h)).len);
    try std.testing.expectEqual(@as(usize, 8), s.tokenHistory().len);
    try std.testing.expectEqual(@as(u64, 0x1111), try pool.ssmStateHandle(h));

    try pool.releaseImmediate(h);
}

test "quickbatch (#1023): pure restorePoint policy, zero-checkpoint hybrid miss, and unpinned suffix" {
    // 1. Pure restorePoint policy (zero quickbatch types in signature).
    const cps = [_]qc.RecurrentCheckpoint{
        .{ .token_pos = 4, .state_handle = 0x11 },
        .{ .token_pos = 8, .state_handle = 0 }, // zero handle ignored
        .{ .token_pos = 12, .state_handle = 0x33 },
    };
    const kv_rp = qc.restorePoint(.attention_only, 10, &cps);
    try std.testing.expectEqual(@as(u32, 10), kv_rp.token_pos);
    try std.testing.expectEqual(@as(u64, 0), kv_rp.recurrent_handle);

    const hyb_mid = qc.restorePoint(.hybrid, 10, &cps);
    try std.testing.expectEqual(@as(u32, 4), hyb_mid.token_pos);
    try std.testing.expectEqual(@as(u64, 0x11), hyb_mid.recurrent_handle);

    const hyb_exact = qc.restorePoint(.hybrid, 12, &cps);
    try std.testing.expectEqual(@as(u32, 12), hyb_exact.token_pos);
    try std.testing.expectEqual(@as(u64, 0x33), hyb_exact.recurrent_handle);

    const hyb_before = qc.restorePoint(.hybrid, 3, &cps);
    try std.testing.expectEqual(@as(u32, 0), hyb_before.token_pos);
    try std.testing.expectEqual(@as(u64, 0), hyb_before.recurrent_handle);

    // 2. Hybrid prefix hit BEFORE the first SSM checkpoint -> restores 0 (never KV-ahead-of-SSM),
    //    and un-restored suffix stays unpinned & reclaimable.
    var ledger = try hybridLedger(2);
    defer ledger.deinit();
    var cache = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
    defer cache.deinit();
    cache.state_handles = &ledger.state_handles;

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
    var pool = try poolOnLedger(&ledger);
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
}

test "quickbatch.slot_pool: attachPrefixPages attaches all cached tokens or changes nothing" {
    var pool = try qb.SlotPool.init(std.testing.allocator, .{
        .max_slots = 4,
        .total_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer pool.deinit();
    const cached = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const seed = try pool.acquire(99, &cached, 4, 1, 0);
    try pool.advancePrefill(seed, 8, 0);
    var pids: [2]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 2), try pool.ledger.retainCommittedPages(try pool.seqHandle(seed), 8, &pids));
    defer for (pids) |pid| pool.ledger.releaseRadixPage(pid) catch {};
    try pool.releaseImmediate(seed);

    // The second page differs from the prompt, so only the first one would match.
    const h = try pool.acquire(1, &.{ 1, 2, 3, 4, 5, 6, 7, 99 }, 4, 1, 0);
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, pool.attachPrefixPages(h, &pids, 8, Handle.invalid, 0));
    try std.testing.expectEqual(@as(u32, 0), try pool.kvLen(h));
    try std.testing.expectEqual(@as(u32, 1), pool.pageRefCount(pids[0]));
    // The slot is still fresh: the part that matches can be attached.
    try pool.attachPrefixPages(h, pids[0..1], 4, Handle.invalid, 0);
    try std.testing.expectEqual(@as(u32, 4), try pool.kvLen(h));
    try std.testing.expectEqual(@as(u32, 2), pool.pageRefCount(pids[0]));
    try pool.releaseImmediate(h);
    try std.testing.expectEqual(@as(u32, 1), pool.pageRefCount(pids[0]));
}

test "quickbatch (#1023): attention_only refuses non-zero SSM ids on all 4 entry points; hybrid attachPrefixPages refuses ssm=0" {
    const a = std.testing.allocator;
    const p4 = [_]i32{ 1, 2, 3, 4 };

    // 1. attention_only refuses non-zero SSM id on all 4 entry points (+ Scheduler + C ABI).
    var cache = try qc.RadixPrefixCache.initWithConfig(a, 4, 1024, 0, .attention_only);
    defer cache.deinit();
    try std.testing.expectError(qc.radix_cache.Error.InvalidConfig, cache.insertPrefixWithSsm(&p4, &.{10}, 77));
    try std.testing.expectEqual(@as(usize, 0), cache.cachedPageCount());

    var pool = try qb.SlotPool.init(a, .{
        .max_slots = 4,
        .total_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer pool.deinit();

    // Commit one real full page into the pool's ledger (no anonymous allocPage, P04).
    const seed_h = try pool.acquire(99, &p4, 4, 1, 0);
    try pool.advancePrefill(seed_h, 4, 0);
    var seed_pids: [1]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 1), try pool.ledger.retainCommittedPages(try pool.seqHandle(seed_h), 4, &seed_pids));
    const pid = seed_pids[0];
    defer pool.ledger.releaseRadixPage(pid) catch {};
    try pool.releaseImmediate(seed_h);

    const h = try pool.acquire(1, &p4, 8, 1, 0);
    // Entry point 2: attachPrefixPages with ssm != 0 on attention_only -> InvalidConfig (atomic).
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, pool.attachPrefixPages(h, &.{pid}, 4, Handle.invalid, 0xA001));
    try std.testing.expectEqual(@as(u32, 0), try pool.kvLen(h));
    try std.testing.expectEqual(@as(u32, 1), pool.pageRefCount(pid));
    // Entry point 3: advancePrefill with ssm != 0 on attention_only -> InvalidConfig (atomic).
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, pool.advancePrefill(h, 4, 0xC001));
    try std.testing.expectEqual(@as(u32, 0), try pool.kvLen(h));
    // Valid attention_only prefill (ssm == 0), then transition to decoding.
    try pool.advancePrefill(h, 4, 0);
    try pool.transition(h, .decoding);
    // Entry point 4: appendDecodedTokens with ssm != 0 on attention_only -> InvalidConfig (atomic).
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, pool.appendDecodedTokens(h, &.{5}, 0xD001));
    try std.testing.expectEqual(@as(u32, 4), try pool.kvLen(h));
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
    try std.testing.expect(try sched.cancel(1));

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
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_transition(sp, csh, @backingInt(qb.SlotPhase.decoding)));
    const tok5 = [_]i32{5};
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_slot_append_tokens(sp, csh, &tok5, 1, 0xD001));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_release(sp, csh));

    // 2. Hybrid attachPrefixPages refuses cached_tokens > 0 with ssm_checkpoint_handle == 0 (design test 4).
    var hledger = try hybridLedger(2);
    defer hledger.deinit();
    var hpool = try poolOnLedger(&hledger);
    defer hpool.deinit();
    const hseed = try hpool.acquire(98, &p4, 4, 1, 0);
    try hpool.advancePrefill(hseed, 4, 0xBEEF);
    var hseed_pids: [1]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 1), try hpool.ledger.retainCommittedPages(try hpool.seqHandle(hseed), 4, &hseed_pids));
    const hpid = hseed_pids[0];
    defer hpool.ledger.releaseRadixPage(hpid) catch {};
    try hpool.releaseImmediate(hseed);

    const hh = try hpool.acquire(2, &p4, 8, 1, 0);
    try std.testing.expectError(qb.slot_pool.Error.InvalidConfig, hpool.attachPrefixPages(hh, &.{hpid}, 4, Handle.invalid, 0));
    try std.testing.expectEqual(@as(u32, 0), try hpool.kvLen(hh));
    try std.testing.expectEqual(@as(u32, 1), hpool.pageRefCount(hpid));
    try hpool.releaseImmediate(hh);

    // 3. Single owner of StateKinds / RecurrentCheckpoint across quickbatch.slot_pool and quickcache (#409 Step 2A/2B).
    try std.testing.expect(qb.slot_pool.StateKinds == qc.StateKinds);
    try std.testing.expect(qb.slot_pool.SsmCheckpoint == qc.RecurrentCheckpoint);
}

test "quickbatch (#409 Step 2B): no compatibility re-exports of radix_cache or restore_point remain" {
    try std.testing.expect(!@hasDecl(qb, "radix_cache"));
    try std.testing.expect(!@hasDecl(qb, "RadixPrefixCache"));
    try std.testing.expect(!@hasDecl(qb, "PrefixMatch"));
    try std.testing.expect(!@hasDecl(qb, "InsertResult"));
    try std.testing.expect(!@hasDecl(qb, "TrimResult"));
    try std.testing.expect(!@hasDecl(qb, "RadixStats"));
    try std.testing.expect(!@hasDecl(qb, "PeekResult"));
    try std.testing.expect(!@hasDecl(qb, "restore_point"));
    try std.testing.expect(!@hasDecl(qb, "restorePoint"));
    try std.testing.expect(!@hasDecl(qb, "StateKinds"));
    try std.testing.expect(!@hasDecl(qb, "RecurrentCheckpoint"));
    try std.testing.expect(!@hasDecl(qb, "RestorePoint"));
}

test "quickbatch (#409 Step 3): Slot and SlotPool carry zero duplicate KV/page-allocator fields" {
    try std.testing.expect(!@hasField(qb.Slot, "kv_len"));
    try std.testing.expect(!@hasField(qb.Slot, "kv_pages"));
    try std.testing.expect(!@hasField(qb.Slot, "ssm_checkpoints"));
    try std.testing.expect(!@hasField(qb.Slot, "ssm_state_handle"));
    try std.testing.expect(!@hasField(qb.SlotPool, "free_page_stack"));
    try std.testing.expect(!@hasField(qb.SlotPool, "free_page_top"));
    try std.testing.expect(!@hasField(qb.SlotPool, "page_refcounts"));
    try std.testing.expect(!@hasDecl(qb.SlotPool, "allocPage"));
    try std.testing.expect(!@hasDecl(qb.SlotPool, "retainPage"));
    try std.testing.expect(!@hasDecl(qb.SlotPool, "releasePage"));
}

test "quickbatch (#409 Step 3, B10/B11): shared Ledger across Scheduler, SlotPool, RadixPrefixCache, and external leases" {
    const a = std.testing.allocator;
    var ledger = try qc.Ledger.init(a, .{
        .max_slots = 4,
        .num_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();
    try ledger.bindQueue(42);

    // Config drift against shared ledger is refused.
    try std.testing.expectError(qb.scheduler.Error.InvalidConfig, qb.Scheduler.initWithLedger(a, .{
        .max_batch_size = 4,
        .total_kv_pages = 16,
        .page_size = 8, // mismatch vs ledger's 4
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    }, &ledger));
    try std.testing.expectError(qb.scheduler.Error.InvalidConfig, qb.Scheduler.initWithLedger(a, .{
        .max_batch_size = 4,
        .total_kv_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid, // mismatch vs ledger's attention_only
    }, &ledger));

    {
        var sched = try qb.Scheduler.initWithLedger(a, .{
            .max_batch_size = 4,
            .total_kv_pages = 16,
            .page_size = 4,
            .bytes_per_page = 1024,
            .max_prefill_chunk_tokens = 64,
            .interleave_prefill_chunk_tokens = 64,
            .state_kinds = .attention_only,
        }, &ledger);
        defer sched.deinit();

        const p1 = [_]i32{ 10, 20, 30, 40, 50, 60, 70, 80 }; // 2 full pages
        try sched.submit(.{ .request_id = 1, .prompt_tokens = &p1, .max_new_tokens = 2 });
        const pre1 = try sched.planNextStep();
        const sh1 = pre1.items[0].slot_handle;
        const seq1 = try sched.slot_pool.seqHandle(sh1);

        // Drive prefill externally through Ledger.bind + complete (as KvPool + Step.bindKv do).
        const tok1 = try ledger.bind(42, &.{.{ .seq = seq1, .append = 8, .tokens = &p1 }}, .{});
        try ledger.complete(tok1, .ok);
        try sched.commitPrefill(sh1, 8, 0);

        // No double-append; pages match ledger; radix holds 1 radix_ref per full page (B11).
        try std.testing.expectEqual(@as(u32, 8), try ledger.seqLen(seq1));
        const pages1 = try sched.slot_pool.pageTable(sh1);
        try std.testing.expectEqual(@as(usize, 2), pages1.len);
        const pid0 = pages1[0];
        const pid1 = pages1[1];
        try std.testing.expectEqual(@as(u32, 1), try ledger.pageRadixRefs(pid0));
        try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(pid0)); // seq1 + radix
        try std.testing.expectEqual(@as(u32, 1), try ledger.pageRadixRefs(pid1));

        // Borrowed shared ledger: commitDecode WITHOUT an external executor lease MUST fail
        // with InvalidPhase and leave seqLen unchanged (host never fabricates a GPU commit).
        const dec1 = try sched.planNextStep();
        try std.testing.expectError(qb.scheduler.Error.InvalidPhase, sched.commitDecode(dec1.items[0].slot_handle, &.{90}, true, 0));
        try std.testing.expectEqual(@as(u32, 8), try ledger.seqLen(seq1));

        // Drive decode token 90 externally through Ledger.bind(42, ...) + complete, then commitDecode.
        const tok_dec1 = try ledger.bind(42, &.{.{ .seq = seq1, .append = 1, .tokens = &.{90} }}, .{});
        try ledger.complete(tok_dec1, .ok);
        try std.testing.expect(try sched.commitDecode(dec1.items[0].slot_handle, &.{90}, true, 0));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(pid0));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pageRadixRefs(pid0));
        try std.testing.expectEqual(@as(u32, 14), ledger.stats().free_pages);

        // Request 2 restores p1 from radix via Ledger.attachPrefixWithCheckpoint -> refs == 2.
        const p2 = [_]i32{ 10, 20, 30, 40, 50, 60, 70, 80, 91, 92, 93, 94 };
        try sched.submit(.{ .request_id = 2, .prompt_tokens = &p2, .max_new_tokens = 2 });
        const pre2 = try sched.planNextStep();
        const sh2 = pre2.items[0].slot_handle;
        const seq2 = try sched.slot_pool.seqHandle(sh2);
        try std.testing.expectEqual(@as(u32, 8), pre2.items[0].kv_len);
        try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(pid0));

        // Hold an external read-only lease pinning pid0/pid1, end seq2 via cancel (B07), then
        // evict radix cache -> pid0/pid1 MUST transition to `.draining` (never freed while pinned!).
        const pin_tok = try ledger.bind(42, &.{.{ .seq = seq2, .append = 0 }}, .{});
        try std.testing.expect(try sched.cancel(2));
        _ = try sched.evictFromCache(std.math.maxInt(u64));
        try std.testing.expectEqual(@as(u32, 0), try ledger.pageRadixRefs(pid0));
        try std.testing.expectEqual(qc.PageState.draining, try ledger.pageState(pid0));
        try std.testing.expectEqual(@as(u32, 14), ledger.stats().free_pages);

        // Complete the pinned lease -> draining pages return cleanly to free_pages!
        try ledger.complete(pin_tok, .ok);
        try std.testing.expectEqual(qc.PageState.free, try ledger.pageState(pid0));
        try std.testing.expectEqual(@as(u32, 16), ledger.stats().free_pages);
    }

    // After Scheduler.deinit on a borrowed Ledger, 100% of pages and slots are free and clean.
    try std.testing.expectEqual(@as(u32, 16), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().live_slots);
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().radix_pages);
}

test "quickbatch (#409 Step 3, B08/B09): owner-thread refusal and ledger.end failure leaves slot intact" {
    const a = std.testing.allocator;
    var ledger = try qc.Ledger.init(a, .{
        .max_slots = 4,
        .num_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    var sched = try qb.Scheduler.initWithLedger(a, .{
        .max_batch_size = 4,
        .total_kv_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 64,
        .interleave_prefill_chunk_tokens = 64,
        .state_kinds = .attention_only,
    }, &ledger);
    defer sched.deinit();

    const p = [_]i32{ 1, 2, 3, 4 };
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &p, .max_new_tokens = 4 });
    const plan = try sched.planNextStep();
    const sh = plan.items[0].slot_handle;
    const seq = try sched.slot_pool.seqHandle(sh);

    // B09: cross-thread mutators on both Scheduler and SlotPool fail with WrongThread without mutating state.
    const Probe = struct {
        sched: *qb.Scheduler,
        sh: Handle,
        submit_wrong: bool = false,
        cancel_wrong: bool = false,
        evict_wrong: bool = false,
        pool_release_wrong: bool = false,
        fn run(self: *@This()) void {
            const p_other = [_]i32{ 5, 6, 7, 8 };
            self.submit_wrong = (self.sched.submit(.{ .request_id = 99, .prompt_tokens = &p_other, .max_new_tokens = 2 }) == error.WrongThread);
            self.cancel_wrong = (self.sched.cancel(1) == error.WrongThread);
            self.evict_wrong = (self.sched.evictFromCache(1024) == error.WrongThread);
            self.pool_release_wrong = (self.sched.slot_pool.releaseImmediate(self.sh) == error.WrongThread);
        }
    };
    var probe: Probe = .{ .sched = &sched, .sh = sh };
    const th = try std.Thread.spawn(.{}, Probe.run, .{&probe});
    th.join();
    try std.testing.expect(probe.submit_wrong);
    try std.testing.expect(probe.cancel_wrong);
    try std.testing.expect(probe.evict_wrong);
    try std.testing.expect(probe.pool_release_wrong);
    // Slot 1 is still active and untouched after failed wrong-thread cancel/release.
    try std.testing.expectEqual(@as(usize, 1), sched.activeSlotCount());
    try std.testing.expect(sched.slotForRequest(1) != null);

    // B08: if ledger.end fails (e.g. sequence was already ended externally -> StaleHandle),
    // releaseImmediate / cancel propagates the error instead of swallowing it and intentionally
    // keeps the slot intact (caller must not break ledger ownership; deinit reclaims on teardown).
    _ = try ledger.end(seq, 0, null);
    try std.testing.expectError(qb.scheduler.Error.StaleHandle, sched.cancel(1));
    try std.testing.expectEqual(@as(usize, 1), sched.activeSlotCount());
    try std.testing.expect(sched.slotForRequest(1) != null);
}

test "quickbatch (#409 Step 3): borrowed unbound ledger refuses host commit and never claims queue 1" {
    const a = std.testing.allocator;
    var ledger = try qc.Ledger.init(a, .{
        .max_slots = 2,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    var pool = try qb.SlotPool.initWithLedger(a, .{
        .max_slots = 2,
        .total_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    }, &ledger);
    defer pool.deinit();

    const p = [_]i32{ 1, 2, 3, 4 };
    const h = try pool.acquire(1, &p, 4, 1, 0);
    // Host advancePrefill without an executor commit on a borrowed ledger MUST fail cleanly
    // and MUST NOT bind queue 1 on the shared ledger.
    try std.testing.expectError(qb.slot_pool.Error.InvalidTransition, pool.advancePrefill(h, 4, 0));
    try std.testing.expectEqual(@as(u32, 0), try pool.kvLen(h));
    try ledger.bindQueue(2);

    // Once the real executor binds & completes on queue 2, advancePrefill succeeds.
    const seq = try pool.seqHandle(h);
    const tok = try ledger.bind(2, &.{.{ .seq = seq, .append = 4, .tokens = &p }}, .{});
    try ledger.complete(tok, .ok);
    try pool.advancePrefill(h, 4, 0);
    try std.testing.expectEqual(@as(u32, 4), try pool.kvLen(h));
    try pool.releaseImmediate(h);
}

test "quickbatch.c_abi (#225 Lane C): shared QbLedger, *_create_with_ledger, and ABI v4 qb_radix_trim" {
    // 1. qb_ledger_create validates state_kinds & config; qb_ledger_destroy(null) returns QB_OK.
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_destroy(null));
    try std.testing.expectEqual(@as(?*c_abi.QbLedger, null), c_abi.qb_ledger_create(4, 16, 4, 1024, 0));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "invalid state_kinds") != null);
    try std.testing.expectEqual(@as(?*c_abi.QbLedger, null), c_abi.qb_ledger_create(4, 0, 4, 1024, c_abi.QB_STATE_ATTENTION_ONLY));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);

    const led = c_abi.qb_ledger_create(4, 16, 4, 1024, c_abi.QB_STATE_ATTENTION_ONLY) orelse return error.TestUnexpectedResult;
    var led_destroyed = false;
    defer if (!led_destroyed) {
        _ = c_abi.qb_ledger_destroy(led);
    };
    try std.testing.expectEqualStrings("", std.mem.span(c_abi.qb_last_error()));

    // 2. qb_slot_pool_create_with_ledger refuses null ledger and max_slots > ledger.max_slots.
    try std.testing.expectEqual(@as(?*c_abi.QbSlotPool, null), c_abi.qb_slot_pool_create_with_ledger(null, 2));
    try std.testing.expectEqual(@as(?*c_abi.QbSlotPool, null), c_abi.qb_slot_pool_create_with_ledger(led, 5));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);

    // 3. qb_scheduler_create_with_ledger refuses null ledger, old ABI v4, and mismatched geometry.
    var cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&cfg);
    cfg.max_batch_size = 2;
    cfg.total_kv_pages = 16;
    cfg.page_size = 4;
    cfg.bytes_per_page = 1024;
    cfg.state_kinds = .attention_only;

    try std.testing.expectEqual(@as(?*c_abi.QbScheduler, null), c_abi.qb_scheduler_create_with_ledger(&cfg, null));
    cfg.abi_version = 4;
    try std.testing.expectEqual(@as(?*c_abi.QbScheduler, null), c_abi.qb_scheduler_create_with_ledger(&cfg, led));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "QB_ABI_VERSION=7") != null);
    cfg.abi_version = c_abi.QB_ABI_VERSION;
    cfg.total_kv_pages = 32; // mismatch vs ledger's 16 pages
    try std.testing.expectEqual(@as(?*c_abi.QbScheduler, null), c_abi.qb_scheduler_create_with_ledger(&cfg, led));
    cfg.total_kv_pages = 16;

    // 4. Shared QbLedger across C-ABI slot pool and scheduler shares one underlying slot/page table,
    //    refuses premature qb_ledger_destroy while any borrower is live (zero UAF), and survives
    //    destroying both borrowing handles.
    const sp = c_abi.qb_slot_pool_create_with_ledger(led, 2) orelse return error.TestUnexpectedResult;
    const sched = c_abi.qb_scheduler_create_with_ledger(&cfg, led) orelse return error.TestUnexpectedResult;

    const p = [_]i32{ 1, 2, 3, 4 };
    var sh_sp: u64 = c_abi.QB_HANDLE_INVALID;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_acquire(sp, 10, &p, 4, 4, 1, 0, &sh_sp));
    // Borrowed shared ledger refuses unbacked host commit (allow_host_commit = false).
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_STATE, c_abi.qb_slot_advance_prefill(sp, sh_sp, 4, 0));

    // Premature qb_ledger_destroy while sp + sched borrow led MUST fail closed with QB_ERR_INVALID_STATE
    // and non-empty qb_last_error(), leaving led alive and all borrowers intact.
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_STATE, c_abi.qb_ledger_destroy(led));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "borrower(s) are still live") != null);

    // Commit a 4-token (1-page) lease on the shared ledger, then verify BOTH C-ABI borrowers
    // (`sp` and `sched`) observe the same live page count and `advance_prefill` accepts it.
    const raw_led = c_abi.unwrapLedgerForTest(led);
    const sp_zig = c_abi.unwrapSlotPoolForTest(sp);
    try std.testing.expectEqual(@as(u32, 1), raw_led.stats().live_slots);
    try raw_led.bindQueue(2);
    const seq = try sp_zig.seqHandle(qb.Handle.fromU64(sh_sp));
    const tok = try raw_led.bind(2, &.{.{ .seq = seq, .append = 4, .tokens = &p }}, .{});
    try raw_led.complete(tok, .ok);

    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_advance_prefill(sp, sh_sp, 4, 0));
    var spstats: c_abi.QbSlotPoolStats = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_pool_stats(sp, &spstats));
    try std.testing.expectEqual(@as(u32, 15), spstats.free_pages);
    var sstats: c_abi.QbSchedulerStats = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_stats(sched, &sstats));
    try std.testing.expectEqual(@as(u32, 15), sstats.free_pages);

    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_release(sp, sh_sp));
    try std.testing.expectEqual(@as(u32, 0), raw_led.stats().live_slots);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_stats(sched, &sstats));
    try std.testing.expectEqual(@as(u32, 16), sstats.free_pages);

    // Destroy scheduler only; sp still borrows led so qb_ledger_destroy MUST still refuse!
    c_abi.qb_scheduler_destroy(sched);
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_STATE, c_abi.qb_ledger_destroy(led));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_pool_stats(sp, &spstats));
    try std.testing.expectEqual(@as(u32, 16), spstats.free_pages);

    // Destroy final borrower; shared ledger remains valid until qb_ledger_destroy(led) succeeds.
    c_abi.qb_slot_pool_destroy(sp);
    try std.testing.expectEqual(@as(u32, 16), raw_led.stats().free_pages);

    // Off-owner-thread create_with_ledger and qb_ledger_destroy MUST fail closed and leave led intact.
    const ThreadProbe = struct {
        led: *c_abi.QbLedger,
        cfg: c_abi.QbSchedulerConfig,
        sp_null: bool = false,
        sched_null: bool = false,
        destroy_rc: c_int = 0,
        err_nonempty: bool = false,

        fn run(self: *@This()) void {
            self.sp_null = (c_abi.qb_slot_pool_create_with_ledger(self.led, 2) == null);
            self.sched_null = (c_abi.qb_scheduler_create_with_ledger(&self.cfg, self.led) == null);
            self.destroy_rc = c_abi.qb_ledger_destroy(self.led);
            self.err_nonempty = (std.mem.span(c_abi.qb_last_error()).len > 0);
        }
    };
    var tprobe: ThreadProbe = .{ .led = led, .cfg = cfg };
    const th = try std.Thread.spawn(.{}, ThreadProbe.run, .{&tprobe});
    th.join();
    try std.testing.expect(tprobe.sp_null);
    try std.testing.expect(tprobe.sched_null);
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_STATE, tprobe.destroy_rc);
    try std.testing.expect(tprobe.err_nonempty);
    try std.testing.expectEqual(@as(u32, 16), raw_led.stats().free_pages);

    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_ledger_destroy(led));
    led_destroyed = true;
    try std.testing.expectEqualStrings("", std.mem.span(c_abi.qb_last_error()));

    // 5. ABI v4 qb_radix_trim returns QbTrimResult (freed_bytes/pages/nodes) without out_freed_pages.
    const rc = c_abi.qb_radix_create(4, 1024, 0, c_abi.QB_STATE_ATTENTION_ONLY) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_radix_destroy(rc);
    const pids = [_]u32{7};
    var ins: c_abi.QbInsertResult = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_insert(rc, &p, 4, &pids, 1, 0, &ins));
    var trim_res: c_abi.QbTrimResult = .{};
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_radix_trim(null, 1024, &trim_res));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_trim(rc, 1024, &trim_res));
    try std.testing.expectEqual(@as(u64, 1024), trim_res.freed_bytes);
    try std.testing.expectEqual(@as(u32, 1), trim_res.freed_pages);
    try std.testing.expectEqual(@as(u32, 1), trim_res.evicted_nodes);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_radix_trim(rc, 1024, null));
}

test "quickbatch.scheduler: a budget that is used up admits nothing, and narrowing never widens" {
    const base: qb.SchedulerConfig = .{ .total_kv_pages = 16, .bytes_per_page = 1024, .state_kinds = .attention_only };
    const capped = base.withPostWeightBudget(100 * 1024, 80 * 1024, 12 * 1024);
    const p = [_]i32{ 1, 2, 3, 4 };
    var bad: usize = 0;
    // The weights and the scratch memory leave nothing: more than the total, and exactly the total.
    for ([_]qb.SchedulerConfig{
        base.withPostWeightBudget(100 * 1024, 90 * 1024, 12 * 1024),
        base.withPostWeightBudget(100 * 1024, 88 * 1024, 12 * 1024),
        capped.withPostWeightBudget(100 * 1024, 90 * 1024, 12 * 1024),
    }, 0..) |cfg, i| {
        var sched = try qb.Scheduler.init(std.testing.allocator, cfg);
        defer sched.deinit();
        const verdict = sched.checkAdmission(&p, 4, false, 0, null);
        const submitted = if (sched.submit(.{ .request_id = 1, .prompt_tokens = &p, .max_new_tokens = 4 })) true else |_| false;
        if (verdict == .refuse and !submitted and sched.effectiveMemoryBudget() == 0) continue;
        std.debug.print("case {d}: {t}, submitted {}, budget {d}\n", .{ i, verdict, submitted, sched.effectiveMemoryBudget() });
        bad += 1;
    }
    // The same through the C interface.
    var c_cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&c_cfg);
    c_cfg.total_kv_pages = 16;
    c_cfg.bytes_per_page = 1024;
    c_cfg.state_kinds = .attention_only;
    c_abi.qb_scheduler_config_apply_post_weight_budget(&c_cfg, 100 * 1024, 90 * 1024, 12 * 1024);
    const sched = c_abi.qb_scheduler_create(&c_cfg) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_scheduler_destroy(sched);
    var st: c_abi.QbSchedulerStats = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_stats(sched, &st));
    if (st.available_memory_bytes != 0) {
        std.debug.print("C interface: {d} bytes available\n", .{st.available_memory_bytes});
        bad += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

/// Request 1 (13 pages) runs and request 2 (14 pages) waits for its memory until it counts as old. The budget is 20 pages.
fn schedulerWithOldHeldRequest() !qb.Scheduler {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 4,
        .total_kv_pages = 40,
        .page_size = 4,
        .bytes_per_page = 1024,
        .memory_budget_bytes = 20 * 1024,
        .max_prefill_chunk_tokens = 64,
        .interleave_prefill_chunk_tokens = 64,
        .state_kinds = .attention_only,
    });
    errdefer sched.deinit();
    sched.held_drain_steps = 2;
    const a: [32]i32 = @splat(7);
    const b: [48]i32 = @splat(9);
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &a, .max_new_tokens = 20, .skip_prefix_cache = true });
    const first = try sched.planNextStep();
    try sched.commitPrefill(first.items[0].slot_handle, 32, 0);
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &b, .max_new_tokens = 8, .skip_prefix_cache = true });
    for (0..3) |_| {
        const plan = try sched.planNextStep();
        for (plan.slice()) |item| _ = try sched.commitDecode(item.slot_handle, &.{1}, false, 0);
    }
    try std.testing.expect(sched.slotForRequest(2) == null);
    return sched;
}

test "quickbatch.scheduler (#1858): requests pass an old large one only while all fit together" {
    var sched = try schedulerWithOldHeldRequest();
    defer sched.deinit();
    const c: [8]i32 = @splat(3);
    // 2 pages each: 14 + 2 + 2 pages fit into the budget.
    try sched.submit(.{ .request_id = 3, .prompt_tokens = c[0..4], .max_new_tokens = 4, .skip_prefix_cache = true });
    try sched.submit(.{ .request_id = 4, .prompt_tokens = c[0..4], .max_new_tokens = 4, .skip_prefix_cache = true });
    _ = try sched.planNextStep();
    try std.testing.expect(sched.slotForRequest(3) != null);
    try std.testing.expect(sched.slotForRequest(4) != null);
    // 3 pages: they fit now (13 + 2 + 2 + 3), but not beside the old one (14 + 2 + 2 + 3).
    try sched.submit(.{ .request_id = 5, .prompt_tokens = &c, .max_new_tokens = 4, .skip_prefix_cache = true });
    _ = try sched.planNextStep();
    try std.testing.expect(sched.slotForRequest(5) == null);
    // The old one waited only for request 1.
    try std.testing.expect(try sched.cancel(1));
    _ = try sched.planNextStep();
    try std.testing.expect(sched.slotForRequest(2) != null);
    try std.testing.expect(sched.slotForRequest(5) == null);
}

test "quickbatch.scheduler (#1858): a request that would keep an old large one waiting stays behind it" {
    var sched = try schedulerWithOldHeldRequest();
    defer sched.deinit();
    const c: [20]i32 = @splat(3);
    try sched.submit(.{ .request_id = 3, .prompt_tokens = &c, .max_new_tokens = 8, .skip_prefix_cache = true }); // 7 pages
    for (0..4) |_| _ = try sched.planNextStep(); // Request 3 is old now too, but behind request 2.
    try std.testing.expect(sched.slotForRequest(3) == null);
    try std.testing.expect(try sched.cancel(1));
    _ = try sched.planNextStep();
    try std.testing.expect(sched.slotForRequest(2) != null);
    try std.testing.expect(sched.slotForRequest(3) == null);
    // Request 3 goes before a newcomer that does not fit beside it (7 + 14 pages).
    const d: [48]i32 = @splat(5);
    try sched.submit(.{ .request_id = 4, .prompt_tokens = &d, .max_new_tokens = 8, .skip_prefix_cache = true });
    try std.testing.expect(try sched.cancel(2));
    _ = try sched.planNextStep();
    try std.testing.expect(sched.slotForRequest(3) != null);
    try std.testing.expect(sched.slotForRequest(4) == null);
}

/// An 80-page request waits for memory (100 pages) while pairs of 4-page requests keep arriving. Of each pair, the one
/// that put its prompt into the cache ends first; three of the others are always running. Returns the step in which
/// the large request got a slot.
fn stepsUntilLargeRuns(same_prompt_in_pair: bool) !?usize {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 8,
        .total_kv_pages = 100,
        .page_size = 16,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();
    const large: [1200]i32 = @splat(1);
    var pair: u64 = 0;
    var ends_first: u64 = 0;
    var keeps_running: [4]u64 = @splat(0);
    for (0..400) |step| {
        if (step % 4 == 0) {
            for (0..2) |i| {
                const second = i == 1 and !same_prompt_in_pair;
                const prompt: [48]i32 = @splat(@intCast(2 + 2 * pair + @intFromBool(second)));
                try sched.submit(.{ .request_id = 2 + 2 * pair + i, .prompt_tokens = &prompt, .max_new_tokens = 16 });
            }
            pair += 1;
        }
        if (step == 16) try sched.submit(.{ .request_id = 1, .prompt_tokens = &large, .max_new_tokens = 80 });

        const plan = try sched.planNextStep();
        if (sched.slotForRequest(1) != null) return step;
        if (plan.stepKind() == .prefill_chunk and plan.item_count == 2) {
            ends_first = plan.items[0].request_id;
            keeps_running[(pair - 1) % 4] = plan.items[1].request_id;
        }
        for (plan.slice()) |item| switch (plan.stepKind()) {
            .prefill_chunk => try sched.commitPrefill(item.slot_handle, item.token_count, 0),
            .decode_batch => _ = try sched.commitDecode(item.slot_handle, &.{0}, false, 0),
            .idle => {},
        };
        if (step % 4 == 3) {
            _ = try sched.cancel(ends_first);
            if (pair > 3) _ = try sched.cancel(keeps_running[pair % 4]);
        }
    }
    return null;
}

test "quickbatch.scheduler (#1858): requests with the same prompt do not keep an old large one waiting" {
    try std.testing.expect(try stepsUntilLargeRuns(false) != null);
    try std.testing.expect(try stepsUntilLargeRuns(true) != null);
}

test "quickbatch.scheduler: a rollback into the prompt does not make used memory count as free" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .total_kv_pages = 100,
        .page_size = 16,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer sched.deinit();
    const prompt: [48]i32 = @splat(7);
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &prompt, .max_new_tokens = 16 });
    const slot = (try sched.planNextStep()).items[0].slot_handle;
    // The only checkpoint is after the first page, so a rejected token sends the request back to it.
    try sched.commitPrefill(slot, 16, 1);
    try sched.commitPrefill(slot, 32, 0);
    _ = try sched.commitDecode(slot, &.{ 1, 2 }, false, 0);
    var s = sched.stats();
    try std.testing.expect(s.available_memory_bytes <= @as(u64, s.free_pages) * 1024);
    try std.testing.expectEqual(@as(u32, 16), (try sched.rollbackSpeculative(slot, 1)).new_kv_len);
    try sched.commitPrefill(slot, 32, 0);
    s = sched.stats();
    try std.testing.expect(s.available_memory_bytes <= @as(u64, s.free_pages) * 1024);
}

test "quickbatch.scheduler: a rollback into the prompt finds its pages in a full pool" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 2,
        .total_kv_pages = 8,
        .page_size = 16,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer sched.deinit();
    // Two requests with the same prompt fill the pool. The only checkpoint of each is after its first page.
    const prompt: [48]i32 = @splat(7);
    for (1..3) |id| try sched.submit(.{ .request_id = id, .prompt_tokens = &prompt, .max_new_tokens = 16 });
    const plan = try sched.planNextStep();
    try std.testing.expectEqual(@as(u8, 2), plan.item_count);
    for (plan.slice()) |item| {
        try sched.commitPrefill(item.slot_handle, 16, item.request_id);
        try sched.commitPrefill(item.slot_handle, 32, 0);
    }
    for (plan.slice()) |item| _ = try sched.commitDecode(item.slot_handle, &.{ 1, 2 }, false, 0);

    const slot = plan.items[0].slot_handle;
    try std.testing.expectEqual(@as(u32, 16), (try sched.rollbackSpeculative(slot, 1)).new_kv_len);
    try sched.commitPrefill(slot, 32, 0);
    const answer: [16]i32 = @splat(3);
    try std.testing.expect(try sched.commitDecode(slot, &answer, false, 0));
    try std.testing.expect(try sched.commitDecode(plan.items[1].slot_handle, answer[0..14], false, 0));
}

test "quickbatch.scheduler: a request that can never fit is refused, also with a cached prefix" {
    var cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&cfg);
    cfg.total_kv_pages = 8;
    cfg.page_size = 4;
    cfg.bytes_per_page = 1024;
    cfg.state_kinds = .attention_only;
    const sched = c_abi.qb_scheduler_create(&cfg) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_scheduler_destroy(sched);

    // Request 1 runs, and its 4 prompt pages are cached. The long prompts start with the same 4 pages.
    var prompt: [32]i32 = undefined;
    for (&prompt, 1..) |*t, i| t.* = @intCast(i);
    var req: c_abi.QbSubmitRequest = .{ .request_id = 1, .prompt_tokens = &prompt, .prompt_len = 16, .max_new_tokens = 4, .priority = @backingInt(qb.Priority.normal), .flags = 0 };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_submit(sched, &req));
    var plan: c_abi.QbStepPlan = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_prefill(sched, plan.items[0].slot_handle.toU64(), 16, 0));

    // 9 pages of 8. Only 5 of them are new.
    try std.testing.expectEqual(@backingInt(qb.AdmissionVerdict.refuse), c_abi.qb_scheduler_check_admission(sched, &prompt, 32, 4, 0, 0, null));
    req = .{ .request_id = 2, .prompt_tokens = &prompt, .prompt_len = 32, .max_new_tokens = 4, .priority = @backingInt(qb.Priority.normal), .flags = 0 };
    try std.testing.expect(c_abi.qb_scheduler_submit(sched, &req) != c_abi.QB_OK);

    // Exactly 8 pages wait for request 1 and then run.
    req = .{ .request_id = 3, .prompt_tokens = &prompt, .prompt_len = 28, .max_new_tokens = 4, .priority = @backingInt(qb.Priority.normal), .flags = 0 };
    try std.testing.expectEqual(@backingInt(qb.AdmissionVerdict.hold_for_memory), c_abi.qb_scheduler_check_admission(sched, &prompt, 28, 4, 0, 0, null));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_submit(sched, &req));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    try std.testing.expectEqual(@as(u64, 1), plan.items[0].request_id);
    try std.testing.expect(c_abi.qb_scheduler_cancel(sched, 1) >= 0);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    try std.testing.expectEqual(@as(u64, 3), plan.items[0].request_id);
}

test "quickbatch.scheduler: a stream of short prompts does not keep a long one waiting for a slot" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 3,
        .total_kv_pages = 64,
        .page_size = 4,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 16,
        .interleave_prefill_chunk_tokens = 16,
        .boundary_max_tail = 4,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();
    const p: [40]i32 = @splat(5);
    // Request 1 stays in prefill, so short prompts count as boundary requests. Requests 2 and 3 are short.
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &p, .max_new_tokens = 4, .skip_prefix_cache = true });
    for (2..4) |id| try sched.submit(.{ .request_id = id, .prompt_tokens = p[0..4], .max_new_tokens = 4, .skip_prefix_cache = true });
    _ = try sched.planNextStep();
    try std.testing.expectEqual(@as(usize, 3), sched.activeSlotCount());

    // Request 1000 is long. In every step one short request ends and the next one arrives.
    try sched.submit(.{ .request_id = 1000, .prompt_tokens = p[0..20], .max_new_tokens = 4, .skip_prefix_cache = true });
    var steps: u64 = 0;
    while (sched.slotForRequest(1000) == null) : (steps += 1) {
        try std.testing.expect(steps <= sched.starvation_age_steps);
        try sched.submit(.{ .request_id = steps + 4, .prompt_tokens = p[0..4], .max_new_tokens = 4, .skip_prefix_cache = true });
        try std.testing.expect(try sched.cancel(steps + 2));
        _ = try sched.planNextStep();
    }
    // Before that, the short ones ran. The long one stops no short one that has a slot and fits.
    try std.testing.expect(steps > 1);
    try std.testing.expect(try sched.cancel(steps + 2));
    _ = try sched.planNextStep();
    try std.testing.expect(sched.slotForRequest(steps + 3) != null);
}

/// Commits all of `plan`, with one new token for each request that decodes.
fn commitPlan(sched: *qb.Scheduler, plan: *const qb.StepPlan) !void {
    for (plan.slice()) |item| switch (plan.stepKind()) {
        .idle => unreachable,
        .prefill_chunk => try sched.commitPrefill(item.slot_handle, item.token_count, 0),
        .decode_batch => _ = try sched.commitDecode(item.slot_handle, &.{7}, false, 0),
    };
}

const stream_prompt: [131_072]i32 = @splat(5);

const Stream = struct {
    prompt_len: usize,
    priority: qb.Priority = .normal,
    /// The prompts of the stream that are not done yet. One that is done is replaced before the next step.
    waiting: usize,

    fn refill(self: Stream, sched: *qb.Scheduler, others_in_prompt: usize, next_id: *u64) !void {
        while (sched.pendingCount() + sched.slot_pool.prefilling_count < self.waiting + others_in_prompt) : (next_id.* += 1) {
            try sched.submit(.{ .request_id = next_id.*, .prompt_tokens = stream_prompt[0..self.prompt_len], .max_new_tokens = 1, .priority = self.priority, .skip_prefix_cache = true });
        }
    }
};

/// Request 2, a prompt of 20000 tokens, runs against a stream of others. It has to go first again and again.
fn expectLongPromptGoesOn(stream: Stream, long_priority: qb.Priority, with_decoder: bool) !void {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 8,
        .total_kv_pages = 8192,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();
    if (with_decoder) {
        try sched.submit(.{ .request_id = 1, .prompt_tokens = stream_prompt[0..16], .max_new_tokens = 10_000, .skip_prefix_cache = true });
        try commitPlan(&sched, &try sched.planNextStep());
    }
    try sched.submit(.{ .request_id = 2, .prompt_tokens = stream_prompt[0..20_000], .max_new_tokens = 100, .priority = long_priority, .skip_prefix_cache = true });

    const limit = sched.starvation_age_steps + @max(sched.cfg.interleave_decode_rounds, sched.cfg.max_interleave_decode_rounds);
    var next_id: u64 = 3;
    var steps_since_first: u64 = 0;
    var stream_steps: usize = 0;
    while (true) {
        try stream.refill(&sched, 1, &next_id);
        const plan = try sched.planNextStep();
        steps_since_first += 1;
        if (plan.stepKind() == .prefill_chunk) {
            if (plan.items[0].request_id == 2) {
                steps_since_first = 0;
                if ((plan.items[0].flags & qb.scheduler.STEP_ITEM_FLAG_LAST_PREFILL_CHUNK) != 0) break;
            } else stream_steps += 1;
        }
        try std.testing.expect(steps_since_first <= limit);
        try commitPlan(&sched, &plan);
    }
    // The stream had most of the turns.
    try std.testing.expect(stream_steps > 100);
}

test "quickbatch.scheduler: a stream of short prompts does not stop a long one" {
    try expectLongPromptGoesOn(.{ .prompt_len = 1024, .waiting = 1 }, .normal, true);
    try expectLongPromptGoesOn(.{ .prompt_len = 1024, .waiting = 2 }, .normal, false);
}

test "quickbatch.scheduler: one leftover token per step does not count as a turn" {
    try expectLongPromptGoesOn(.{ .prompt_len = 1023, .waiting = 1 }, .normal, true);
}

test "quickbatch.scheduler: a stream of a higher priority does not stop a prompt" {
    try expectLongPromptGoesOn(.{ .prompt_len = 1024, .waiting = 1, .priority = .high }, .normal, true);
    try expectLongPromptGoesOn(.{ .prompt_len = 1024, .waiting = 1, .priority = .normal }, .background, true);
}

test "quickbatch.scheduler: a request that waits for the memory of a long prompt runs in the end" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{ .bytes_per_page = 1024, .state_kinds = .attention_only });
    defer sched.deinit();
    // 1257 and 3132 of 4096 pages.
    try sched.submit(.{ .request_id = 1, .prompt_tokens = stream_prompt[0..20_000], .max_new_tokens = 100, .skip_prefix_cache = true });
    try commitPlan(&sched, &try sched.planNextStep());
    try sched.submit(.{ .request_id = 2, .prompt_tokens = stream_prompt[0..50_000], .max_new_tokens = 100, .skip_prefix_cache = true });
    var next_id: u64 = 3;
    var steps: usize = 0;
    while (sched.slotForRequest(2) == null) : (steps += 1) {
        try std.testing.expect(steps < 2000);
        // Requests 1 and 2 count as prompts as long as request 1 has a prompt to do.
        const first = sched.slotForRequest(1);
        const in_prompt = if (first) |h| (try sched.slot_pool.getConst(h)).phase == .prefilling else false;
        try (Stream{ .prompt_len = 1024, .waiting = 2 }).refill(&sched, 1 + @as(usize, @intFromBool(in_prompt)), &next_id);
        try commitPlan(&sched, &try sched.planNextStep());
    }
}

test "quickbatch.scheduler: a short prompt goes before a long one that runs for many steps" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{ .total_kv_pages = 16_384, .bytes_per_page = 1024, .state_kinds = .attention_only });
    defer sched.deinit();
    try sched.submit(.{ .request_id = 1, .prompt_tokens = stream_prompt[0..16], .max_new_tokens = 10_000, .skip_prefix_cache = true });
    try commitPlan(&sched, &try sched.planNextStep());
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &stream_prompt, .max_new_tokens = 100, .skip_prefix_cache = true });
    for (0..100) |_| try commitPlan(&sched, &try sched.planNextStep());
    try sched.submit(.{ .request_id = 3, .prompt_tokens = stream_prompt[0..1000], .max_new_tokens = 100, .skip_prefix_cache = true });
    var plan = try sched.planNextStep();
    if (plan.stepKind() == .decode_batch) {
        try commitPlan(&sched, &plan);
        plan = try sched.planNextStep();
    }
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, plan.stepKind());
    try std.testing.expectEqual(@as(u64, 3), plan.items[0].request_id);
    try std.testing.expectEqual(@as(u32, 1), plan.item_count); // the 24 tokens that are left are too few for the long one
}

test "quickbatch.scheduler: long prompts of the same length finish in the order of arrival" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{ .max_batch_size = 16, .total_kv_pages = 16_384, .bytes_per_page = 1024, .state_kinds = .attention_only });
    defer sched.deinit();
    for (1..17) |id| try sched.submit(.{ .request_id = id, .prompt_tokens = stream_prompt[0..8192], .max_new_tokens = 1000, .skip_prefix_cache = true });
    var next_done: u64 = 1;
    while (next_done < 17) {
        const plan = try sched.planNextStep();
        if (plan.stepKind() == .prefill_chunk) for (plan.slice()) |item| {
            try std.testing.expectEqual(next_done, item.request_id);
            if ((item.flags & qb.scheduler.STEP_ITEM_FLAG_LAST_PREFILL_CHUNK) != 0) next_done += 1;
        };
        try commitPlan(&sched, &plan);
    }
}

test "quickbatch.scheduler: pages that a running step still uses are not free" {
    const a = std.testing.allocator;
    var ledger = try qc.Ledger.init(a, .{ .max_slots = 4, .num_pages = 8, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .attention_only });
    defer ledger.deinit();
    try ledger.bindQueue(42);
    var sched = try qb.Scheduler.initWithLedger(a, .{
        .max_batch_size = 4,
        .total_kv_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    }, &ledger);
    defer sched.deinit();
    var prompt: [24]i32 = undefined;
    for (&prompt, 1..) |*t, i| t.* = @intCast(i);

    // Request 1 is cancelled while the step for its 6 prompt pages runs.
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &prompt, .max_new_tokens = 4 });
    const seq1 = try sched.slot_pool.seqHandle((try sched.planNextStep()).items[0].slot_handle);
    const running = try ledger.bind(42, &.{.{ .seq = seq1, .append = 24, .tokens = &prompt }}, .{});
    try std.testing.expect(try sched.cancel(1));
    try std.testing.expectEqual(@as(u64, 2 * 1024), sched.availableMemoryBytes());

    // Request 2 needs 3 pages. It waits, although no request is active, and runs when the step is done.
    try sched.submit(.{ .request_id = 2, .prompt_tokens = prompt[0..8], .max_new_tokens = 4 });
    _ = try sched.planNextStep();
    try std.testing.expect(sched.slotForRequest(2) == null);
    try ledger.complete(running, .ok);
    try std.testing.expectEqual(@as(u64, 8 * 1024), sched.availableMemoryBytes());
    const sh2 = (try sched.planNextStep()).items[0].slot_handle;
    const seq2 = try sched.slot_pool.seqHandle(sh2);

    // Its 2 prompt pages are cached. A step still reads them when they are evicted.
    try ledger.complete(try ledger.bind(42, &.{.{ .seq = seq2, .append = 8, .tokens = prompt[0..8] }}, .{}), .ok);
    try sched.commitPrefill(sh2, 8, 0);
    const reading = try ledger.bind(42, &.{.{ .seq = seq2, .append = 0 }}, .{});
    try std.testing.expect(try sched.cancel(2));
    const evicted = try sched.evictFromCache(std.math.maxInt(u64));
    try std.testing.expectEqual(@as(u64, 0), evicted.freed_bytes);
    try std.testing.expectEqual(@as(u32, 0), sched.stats().cached_pages);
    try std.testing.expectEqual(@as(u64, 6 * 1024), sched.availableMemoryBytes());
    try ledger.complete(reading, .ok);
    try std.testing.expectEqual(@as(u64, 8 * 1024), sched.availableMemoryBytes());
}

test "quickbatch.scheduler: check_admission holds a request behind an old one" {
    var sched = try schedulerWithOldHeldRequest();
    defer sched.deinit();
    const p: [24]i32 = @splat(3);
    // 13 of 20 pages are in use, and the old request needs 14. So 6 pages may pass it, but not 7.
    try std.testing.expectEqual(qb.AdmissionVerdict.admit, sched.checkAdmission(p[0..20], 4, true, 0, null));
    try std.testing.expectEqual(qb.AdmissionVerdict.hold_for_memory, sched.checkAdmission(&p, 4, true, 0, null));
}

test "quickbatch.scheduler: a request that fits only without a copy of its prompt runs alone" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{ .total_kv_pages = 8, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .attention_only });
    defer sched.deinit();
    sched.held_drain_steps = 2;
    const p: [24]i32 = @splat(3);
    // Each needs all 8 pages, so the second one waits, becomes old and then runs.
    for (1..3) |id| try sched.submit(.{ .request_id = id, .prompt_tokens = &p, .max_new_tokens = 8 });
    var steps: usize = 0;
    while (sched.pendingCount() + sched.activeSlotCount() > 0) : (steps += 1) {
        try std.testing.expect(steps < 100);
        try commitPlan(&sched, &try sched.planNextStep());
    }
}

test "quickbatch.scheduler: a rollback into cached pages is refused and changes nothing" {
    for ([_]qb.scheduler.StateKinds{ .attention_only, .hybrid }) |kinds| {
        var sched = try qb.Scheduler.init(std.testing.allocator, .{ .total_kv_pages = 16, .page_size = 4, .bytes_per_page = 1024, .state_kinds = kinds });
        defer sched.deinit();
        const p: [12]i32 = @splat(3);
        try sched.submit(.{ .request_id = 1, .prompt_tokens = &p, .max_new_tokens = 8 });
        const slot = (try sched.planNextStep()).items[0].slot_handle;
        try sched.commitPrefill(slot, 4, if (kinds == .hybrid) 1 else 0);
        try sched.commitPrefill(slot, 8, if (kinds == .hybrid) 2 else 0);
        const before = sched.stats();
        try std.testing.expectError(error.InvalidRollback, sched.slot_pool.rollbackTo(slot, 11));
        try std.testing.expectEqual(@as(u32, 12), try sched.slot_pool.kvLen(slot));
        try std.testing.expectEqual(before, sched.stats());
    }
}

test "quickbatch.scheduler: more decode rounds than their upper bound are refused" {
    for ([_]u32{ 8, 9 }) |rounds| {
        var sched = qb.Scheduler.init(std.testing.allocator, .{ .bytes_per_page = 1024, .state_kinds = .attention_only, .interleave_decode_rounds = rounds }) catch |err| {
            try std.testing.expectEqual(error.InvalidConfig, err);
            try std.testing.expectEqual(@as(u32, 9), rounds);
            continue;
        };
        sched.deinit();
        try std.testing.expectEqual(@as(u32, 8), rounds);
    }
}

test "quickbatch.scheduler: a wrong configuration is refused before anything is allocated" {
    const good: qb.SchedulerConfig = .{ .bytes_per_page = 1024, .state_kinds = .attention_only };
    var bad: [4]qb.SchedulerConfig = @splat(good);
    bad[0].max_batch_size = 65535;
    bad[1].max_prefill_chunk_tokens = 0;
    bad[2].decode_share_bps = 9001;
    bad[3].interleave_decode_rounds = 9;
    for (bad) |cfg| try std.testing.expectError(error.InvalidConfig, qb.Scheduler.init(std.testing.failing_allocator, cfg));

    var cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&cfg);
    cfg.bytes_per_page = 1024;
    cfg.state_kinds = .attention_only;
    cfg.max_batch_size = 65535;
    try std.testing.expectEqual(@as(?*c_abi.QbScheduler, null), c_abi.qb_scheduler_create(&cfg));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
}

/// Submits `n` requests with the numbers 1..n. Each has its own prompt of 4 tokens and wants 4 more.
fn submitMany(sched: *qb.Scheduler, n: usize) !void {
    for (1..n + 1) |id| {
        const token: i32 = @intCast(id);
        try sched.submit(.{ .request_id = id, .prompt_tokens = &.{ token, 0, 0, 0 }, .max_new_tokens = 4, .speculative_enabled = true });
    }
}

test "quickbatch.scheduler: one plan holds every running request, also far more than 64" {
    const n = 1000;
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = n,
        .total_kv_pages = n,
        .page_size = 8,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 4 * n,
        .max_draft_tokens = 2,
        .batch_spec_max_slots = n,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();
    try submitMany(&sched, n + 1);

    const prompts = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, prompts.stepKind());
    try std.testing.expectEqual(@as(u32, n), prompts.item_count);
    try std.testing.expectEqual(@as(u32, 4 * n), prompts.total_tokens);
    try std.testing.expectEqual(@as(usize, 1), sched.pendingCount());
    for (prompts.slice(), 1..) |item, id| {
        try std.testing.expectEqual(@as(u64, id), item.request_id);
        try sched.commitPrefill(item.slot_handle, item.token_count, 0);
    }

    const answers = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, answers.stepKind());
    try std.testing.expectEqual(@as(u32, n), answers.item_count);
    try std.testing.expectEqual(@as(u32, 3 * n), answers.total_tokens);
    // A commit does not change the plan, also if it ends the request. So an engine can run the plan in groups.
    var groups = std.mem.window(qb.StepItem, answers.slice(), 16, 16);
    var slot: u32 = 0;
    while (groups.next()) |group| {
        for (group) |item| {
            try std.testing.expectEqual(slot, item.slot_handle.slot);
            try std.testing.expectEqual(@as(u16, 2), item.draft_width);
            try std.testing.expect(try sched.commitDecode(item.slot_handle, &.{7}, true, 0));
            slot += 1;
        }
    }
    try std.testing.expectEqual(@as(u32, n), slot);
    try std.testing.expectEqual(@as(usize, 0), sched.activeSlotCount());
    try std.testing.expectEqual(@as(u64, n + 1), (try sched.planNextStep()).items[0].request_id);
}

test "quickbatch.scheduler: with one page as the whole memory of a request, the budget alone decides how many run" {
    // The memory of one slot of a large model with a context of 256K: more than 4 GiB.
    const slot_bytes: u64 = 5_688_000_000;
    var ledger = try qc.Ledger.init(std.testing.allocator, .{
        .max_slots = 1000,
        .num_pages = 1000,
        .page_size = 262_144,
        .bytes_per_page = slot_bytes,
        .state_kinds = .hybrid,
        .contiguous_mode = true,
    });
    defer ledger.deinit();
    var sched = try qb.Scheduler.initWithLedger(std.testing.allocator, .{
        .max_batch_size = 1000,
        .total_kv_pages = 1000,
        .page_size = 262_144,
        .bytes_per_page = slot_bytes,
        .memory_budget_bytes = 72 * slot_bytes + slot_bytes / 2,
        .state_kinds = .hybrid,
    }, &ledger);
    defer sched.deinit();
    sched.slot_pool.allow_host_commit = true;
    try submitMany(&sched, 100);

    const plan = try sched.planNextStep();
    try std.testing.expectEqual(@as(u32, 72), plan.item_count);
    try std.testing.expectEqual(@as(usize, 28), sched.pendingCount());
    try std.testing.expectEqual(slot_bytes / 2, sched.availableMemoryBytes());

    // The memory of a request that ends goes to the next one, in the same slot.
    const slot = plan.items[5].slot_handle.slot;
    try std.testing.expect(try sched.cancel(plan.items[5].request_id));
    _ = try sched.planNextStep();
    try std.testing.expectEqual(@as(usize, 27), sched.pendingCount());
    try std.testing.expectEqual(slot, sched.slotForRequest(73).?.slot);
}

const Replay = struct { last_first_token_s: f64, longest_pause_s: f64 };

/// Runs `n` prompts of 16K that arrive together, with the step times of a 35B model on an M5 Ultra instead of the
/// model. A prefill step takes 62 ms and 52.4 us for each token, a decode step 4.5 ms and 1.2 ms for each request.
/// The times for prefill come from the measured runs with 1 and 8 requests.
fn replay(n: u32, max_pause_ms: u32) !Replay {
    const prompt_len = 16_384;
    const context = 32_768;
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = @intCast(n),
        .total_kv_pages = n,
        .page_size = context,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 16_384,
        .interleave_prefill_chunk_tokens = 2048,
        .interleave_min_pause_ms = @min(150, max_pause_ms),
        .interleave_max_pause_ms = max_pause_ms,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();
    const prompt = try std.testing.allocator.alloc(i32, prompt_len);
    defer std.testing.allocator.free(prompt);
    @memset(prompt, 3);
    for (1..n + 1) |id| try sched.submit(.{ .request_id = id, .prompt_tokens = prompt, .max_new_tokens = 1024 });

    var out: Replay = .{ .last_first_token_s = 0, .longest_pause_s = 0 };
    var clock_s: f64 = 0;
    while (true) {
        const plan = try sched.planNextStep();
        const decoding = sched.stats().decoding_slots;
        const seconds: f64 = switch (plan.stepKind()) {
            .idle => return out,
            .prefill_chunk => 0.062 + 52.4e-6 * @as(f64, @floatFromInt(plan.total_tokens)),
            .decode_batch => 0.0045 + 0.0012 * @as(f64, @floatFromInt(plan.item_count)),
        };
        clock_s += seconds;
        for (plan.slice()) |item| switch (plan.stepKind()) {
            .prefill_chunk => {
                try sched.commitPrefill(item.slot_handle, item.token_count, 0);
                if ((item.flags & qb.scheduler.STEP_ITEM_FLAG_LAST_PREFILL_CHUNK) != 0) out.last_first_token_s = clock_s;
                if (decoding > 0) out.longest_pause_s = @max(out.longest_pause_s, seconds);
            },
            else => _ = try sched.commitDecode(item.slot_handle, &.{7}, false, 0),
        };
        sched.recordStepDuration(plan.stepKind(), plan.total_tokens, @intFromFloat(seconds * 1e9));
    }
}

test "quickbatch.scheduler: prompts that arrive together get larger parts while few requests decode" {
    // With only the smallest parts, the replay tracks the model times (at n=16, fixing the decode-budget
    // half-step overshoot trims the pre-fix 28.98 s down to ~27.99 s by avoiding extra 23 ms decode steps).
    for ([_]u32{ 1, 2, 4, 8, 16 }, [_]f64{ 0.92, 2.70, 6.42, 13.73, 27.99 }) |n, measured_s| {
        const smallest = try replay(n, 0);
        try std.testing.expectApproxEqRel(measured_s, smallest.last_first_token_s, 0.03);
        const by_rule = try replay(n, 1000);
        if (n == 1) try std.testing.expectEqual(smallest, by_rule) else {
            try std.testing.expect(by_rule.last_first_token_s < 0.8 * smallest.last_first_token_s);
        }
        if (n == 8) try std.testing.expect(by_rule.last_first_token_s <= 10);
        try std.testing.expect(by_rule.longest_pause_s <= 1);
    }
}

test "quickbatch.scheduler: the size of a prompt part follows the slots, and a short rest does not make it small" {
    const largest = 16_384;
    const smallest = 2048;
    var bad: qb.SchedulerConfig = .{ .bytes_per_page = 1024, .state_kinds = .attention_only, .interleave_min_pause_ms = 1001 };
    try std.testing.expectError(error.InvalidConfig, qb.Scheduler.init(std.testing.allocator, bad));
    bad.interleave_max_pause_ms = 1001;
    var good = try qb.Scheduler.init(std.testing.allocator, bad);
    good.deinit();

    for ([_]u32{ 0, 1, 15 }) |decoding| {
        var sched = try qb.Scheduler.init(std.testing.allocator, .{
            .max_batch_size = 16,
            .total_kv_pages = 16,
            .page_size = 8,
            .bytes_per_page = 1024,
            .max_prefill_chunk_tokens = largest,
            .interleave_prefill_chunk_tokens = smallest,
            .state_kinds = .attention_only,
        });
        defer sched.deinit();
        try submitMany(&sched, 16);
        const plan = try sched.planNextStep();
        for (plan.slice()[0..decoding]) |item| try sched.commitPrefill(item.slot_handle, item.token_count, 0);
        const size = struct {
            fn of(s: *const qb.Scheduler) u64 {
                var bill: qb.Bill = .{};
                _ = s.checkAdmission(&.{1}, 1, true, 0, &bill);
                return bill.chunk;
            }
        }.of;

        // Nothing is measured yet.
        try std.testing.expectEqual(@as(u64, if (decoding == 0) largest else smallest), size(&sched));
        sched.recordStepDuration(.prefill_chunk, largest, 920_000_000);
        // Active-only slots: decoding=15 -> pause=203 ms -> fitting=3615 -> nearest multiple is 2 * smallest (4096).
        try std.testing.expectEqual(@as(u64, if (decoding == 15) 2 * smallest else largest), size(&sched));
        // The rest of a prompt: 670 us for a token, but it is only 100 tokens.
        sched.recordStepDuration(.prefill_chunk, 100, 67_000_000);
        try std.testing.expectEqual(@as(u64, ([_]u32{ largest, 7 * smallest, 2 * smallest })[@min(decoding, 2)]), size(&sched));
        // A machine that is ten times slower gets there in a few steps.
        for (0..4) |_| sched.recordStepDuration(.prefill_chunk, largest, 9_200_000_000);
        try std.testing.expectEqual(@as(u64, if (decoding == 0) largest else smallest), size(&sched));
        sched.recordStepDuration(.prefill_chunk, std.math.maxInt(u32), std.math.maxInt(u64));
        try std.testing.expectEqual(@as(u64, if (decoding == 0) largest else smallest), size(&sched));
    }
}

test "quickbatch.scheduler: the items of a plan stay as they are while the next step is planned" {
    var sched = try qb.Scheduler.init(std.testing.allocator, .{ .max_batch_size = 2, .total_kv_pages = 8, .page_size = 8, .bytes_per_page = 1024, .state_kinds = .attention_only });
    defer sched.deinit();
    try submitMany(&sched, 6);
    var last: ?qb.StepPlan = null;
    var last_items: [2]qb.StepItem = undefined;
    var kinds: [3]u32 = @splat(0);
    while (true) {
        const plan = try sched.planNextStep();
        // The tokens of the last step go out now: its items still name its requests, although those are done and others
        // have their slots.
        if (last) |l| try std.testing.expectEqualSlices(qb.StepItem, last_items[0..l.item_count], l.slice());
        kinds[plan.kind] += 1;
        if (plan.stepKind() == .idle) break;
        @memcpy(last_items[0..plan.item_count], plan.slice());
        last = plan;
        for (plan.slice()) |item| switch (plan.stepKind()) {
            .prefill_chunk => try sched.commitPrefill(item.slot_handle, item.token_count, 0),
            .decode_batch => _ = try sched.commitDecode(item.slot_handle, &.{7}, true, 0),
            .idle => unreachable,
        };
    }
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 3 }, &kinds);
}

test "quickbatch.scheduler: a plan that fails does not cost the items of the last one" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var sched = try qb.Scheduler.init(failing.allocator(), .{ .max_batch_size = 2, .total_kv_pages = 8, .page_size = 8, .bytes_per_page = 1024, .state_kinds = .attention_only });
    defer sched.deinit();
    try submitMany(&sched, 1);
    const plan = try sched.planNextStep();
    const copy = plan.items[0];
    try sched.commitPrefill(copy.slot_handle, copy.token_count, 0);
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &.{ 5, 6 }, .max_new_tokens = 1 });

    failing.fail_index = failing.alloc_index;
    try std.testing.expectError(error.OutOfMemory, sched.planNextStep());
    try std.testing.expect(failing.has_induced_failure);
    failing.fail_index = std.math.maxInt(usize);

    const next = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, next.stepKind());
    try std.testing.expectEqualSlices(qb.StepItem, &.{copy}, plan.slice());
}

test "quickbatch.scheduler: the short rest of a prompt goes into the part before it" {
    const prompt: [32_768]i32 = @splat(3);
    // One request decodes and one prompt is in work, so a part may take the middle of the two pauses: 575 ms. By the
    // measured step, those are 10240 tokens, and 1 s is more than the largest part.
    const Row = struct { len: u32, max_pause_ms: u32 = 1000, decoding: bool = true, first: u32 };
    for ([_]Row{
        .{ .len = 10_240 + 2047, .first = 10_240 + 2047 },
        .{ .len = 10_240 + 2048, .first = 10_240 },
        // The rest would make the pause longer than the longest one: 575 ms, then 650 ms.
        .{ .len = 10_240 + 2047, .max_pause_ms = 575, .first = 10_240 },
        // 400 ms are 6144 tokens, and 650 ms are 11576.
        .{ .len = 6144 + 100, .max_pause_ms = 650, .first = 6144 + 100 },
        // Nobody decodes: the largest part, and the text of a request that runs alone does not change.
        .{ .len = 16_384 + 100, .decoding = false, .first = 16_384 },
    }) |row| {
        var sched = try qb.Scheduler.init(std.testing.allocator, .{
            .max_batch_size = 2,
            .total_kv_pages = 2,
            .page_size = 65_536,
            .bytes_per_page = 1024,
            .max_prefill_chunk_tokens = 16_384,
            .interleave_prefill_chunk_tokens = 2048,
            .interleave_min_pause_ms = if (row.max_pause_ms == 575) 575 else 150,
            .interleave_max_pause_ms = row.max_pause_ms,
            .state_kinds = .attention_only,
        });
        defer sched.deinit();
        if (row.decoding) {
            try submitMany(&sched, 1);
            for (0..2) |_| {
                const plan = try sched.planNextStep();
                if (plan.stepKind() == .prefill_chunk) try sched.commitPrefill(plan.items[0].slot_handle, 4, 0) else _ = try sched.commitDecode(plan.items[0].slot_handle, &.{7}, false, 0);
            }
        }
        sched.recordStepDuration(.prefill_chunk, 16_384, 920_000_000);
        sched.decode_budget_ns = 0; // go on with the prompt at once
        try sched.submit(.{ .request_id = 2, .prompt_tokens = prompt[0..row.len], .max_new_tokens = 4 });
        const plan = try sched.planNextStep();
        try std.testing.expectEqual(qb.StepKind.prefill_chunk, plan.stepKind());
        try std.testing.expectEqual(row.first, plan.total_tokens);
    }

    // What is left over in a step goes to a prompt that it finishes, not to the start of a long one.
    var sched = try qb.Scheduler.init(std.testing.allocator, .{ .max_batch_size = 3, .total_kv_pages = 3, .page_size = 65_536, .bytes_per_page = 1024, .max_prefill_chunk_tokens = 16_384, .interleave_prefill_chunk_tokens = 2048, .boundary_max_tail = 0, .state_kinds = .attention_only });
    defer sched.deinit();
    for ([_]u32{ 16_284, 5000, 60 }, 1..) |len, id| try sched.submit(.{ .request_id = id, .prompt_tokens = prompt[0..len], .max_new_tokens = 4 });
    const plan = try sched.planNextStep();
    try std.testing.expectEqual(@as(u32, 2), plan.item_count);
    try std.testing.expectEqual(@as(u64, 1), plan.items[0].request_id);
    try std.testing.expectEqual(@as(u64, 3), plan.items[1].request_id);
}

test "quickbatch.scheduler: only as many requests run as the engine has places for" {
    var ledger = try qc.Ledger.init(std.testing.allocator, .{ .max_slots = 8, .num_pages = 8, .page_size = 8, .bytes_per_page = 1024, .state_kinds = .attention_only });
    defer ledger.deinit();
    var sched = try qb.Scheduler.initWithLedger(std.testing.allocator, .{ .max_batch_size = 8, .total_kv_pages = 8, .page_size = 8, .bytes_per_page = 1024, .state_kinds = .attention_only }, &ledger);
    defer sched.deinit();
    try std.testing.expectError(error.InvalidConfig, sched.setReadyPlaces(9));

    try sched.setReadyPlaces(0);
    try submitMany(&sched, 8);
    for (0..100) |_| try std.testing.expectEqual(qb.StepKind.idle, (try sched.planNextStep()).stepKind());

    // The requests start in the order of their arrival, as many as there are places.
    try sched.setReadyPlaces(1);
    const first = (try sched.planNextStep()).items[0];
    try std.testing.expectEqual(@as(u64, 1), first.request_id);
    try std.testing.expectEqual(@as(usize, 1), sched.activeSlotCount());
    try sched.setReadyPlaces(4);
    _ = try sched.planNextStep();
    try std.testing.expectEqual(@as(usize, 4), sched.activeSlotCount());
    try std.testing.expect(sched.slotForRequest(4) != null);

    // A lower number ends no request, and nothing new starts until fewer run.
    try sched.setReadyPlaces(3);
    _ = try sched.planNextStep();
    try std.testing.expectEqual(@as(usize, 4), sched.activeSlotCount());
    try std.testing.expect(try sched.cancel(4));
    _ = try sched.planNextStep();
    try std.testing.expectEqual(@as(usize, 3), sched.activeSlotCount());

    // A cancelled request has its place until its step is done.
    const seq = try sched.slot_pool.seqHandle(first.slot_handle);
    const lease = try ledger.bind(42, &.{.{ .seq = seq, .append = 4, .tokens = &.{ 1, 0, 0, 0 } }}, .{});
    try std.testing.expect(try sched.cancel(1));
    _ = try sched.planNextStep();
    try std.testing.expectEqual(@as(usize, 2), sched.activeSlotCount());
    try ledger.complete(lease, .ok);
    _ = try sched.planNextStep();
    try std.testing.expectEqual(@as(usize, 3), sched.activeSlotCount());
    try std.testing.expect(sched.slotForRequest(5) != null);

    var cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&cfg);
    cfg.bytes_per_page = 1024;
    cfg.state_kinds = .attention_only;
    const c_sched = c_abi.qb_scheduler_create(&cfg) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_scheduler_destroy(c_sched);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_set_ready_places(c_sched, 64));
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_scheduler_set_ready_places(c_sched, 65));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
}

test "quickbatch.scheduler: a create without memory gives everything back" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(a: std.mem.Allocator) !void {
            var ledger = try qc.Ledger.init(a, .{ .max_slots = 2, .num_pages = 4, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .attention_only });
            defer ledger.deinit();
            const cfg: qb.SchedulerConfig = .{ .max_batch_size = 2, .total_kv_pages = 4, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .attention_only };
            var sched = qb.Scheduler.initWithLedger(a, cfg, &ledger) catch |err| {
                try std.testing.expect(!ledger.has_scheduler);
                return err;
            };
            sched.deinit();
            var own = try qb.Scheduler.init(a, cfg);
            own.deinit();
        }
    }.run, .{});
}

/// A scheduler with 4 pages and 2 slots on a shared ledger. Request 1 is done, and its prompt of 2 pages is cached.
fn schedulerWithCachedPrompt(ledger: *qc.Ledger) !qb.Scheduler {
    var sched = try qb.Scheduler.initWithLedger(std.testing.allocator, .{ .max_batch_size = 2, .total_kv_pages = 4, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .attention_only }, ledger);
    errdefer sched.deinit();
    sched.slot_pool.allow_host_commit = true;
    try sched.submit(.{ .request_id = 1, .prompt_tokens = &@as([8]i32, @splat(5)), .max_new_tokens = 1 });
    for (0..2) |_| try commitPlan(&sched, &try sched.planNextStep());
    try std.testing.expectEqual(@as(usize, 0), sched.activeSlotCount());
    try std.testing.expectEqual(@as(u32, 2), sched.stats().cached_pages);
    return sched;
}

test "quickbatch.scheduler: a request waits for a sequence of a shared ledger and costs no cached page meanwhile" {
    var ledger = try qc.Ledger.init(std.testing.allocator, .{ .max_slots = 2, .num_pages = 4, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .attention_only });
    defer ledger.deinit();
    var sched = try schedulerWithCachedPrompt(&ledger);
    defer sched.deinit();
    const others = [_]qc.SeqHandle{ try ledger.open(), try ledger.open() };
    // It needs all 4 pages, so the cached ones must go before it starts.
    try sched.submit(.{ .request_id = 2, .prompt_tokens = &@as([12]i32, @splat(6)), .max_new_tokens = 4 });
    try std.testing.expectEqual(qb.StepKind.idle, (try sched.planNextStep()).stepKind());
    try std.testing.expectEqual(@as(u32, 2), sched.stats().cached_pages);
    for (others) |seq| _ = try ledger.end(seq, 0, null);
    try std.testing.expectEqual(@as(u64, 2), (try sched.planNextStep()).items[0].request_id);
}

test "quickbatch.scheduler: a request that cannot start for another reason gives an error that names it" {
    {
        var ledger = try qc.Ledger.init(std.testing.allocator, .{ .max_slots = 2, .num_pages = 4, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .attention_only });
        defer ledger.deinit();
        var sched = try schedulerWithCachedPrompt(&ledger);
        defer sched.deinit();
        try ledger.abandonFaulted();
        try sched.submit(.{ .request_id = 2, .prompt_tokens = &.{6}, .max_new_tokens = 1 });
        try std.testing.expectError(error.InvalidPhase, sched.planNextStep());
        try std.testing.expectEqual(@as(usize, 1), sched.pendingCount());
    }
    {
        var ledger = try qc.Ledger.init(std.testing.allocator, .{ .max_slots = 2, .num_pages = 4, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .attention_only });
        defer ledger.deinit();
        var sched = try schedulerWithCachedPrompt(&ledger);
        defer sched.deinit();
        // The cache still names a page that the ledger does not hold any more, so its prefix cannot be attached.
        for (ledger.pages, 0..) |page, id| if (page.radix_refs > 0) try ledger.releaseRadixPage(@intCast(id));
        try sched.submit(.{ .request_id = 2, .prompt_tokens = &@as([9]i32, @splat(5)), .max_new_tokens = 1 });
        try std.testing.expectError(error.InvalidPhase, sched.planNextStep());
        try std.testing.expectEqual(@as(usize, 1), sched.pendingCount());
        try std.testing.expectEqual(@as(usize, 0), sched.activeSlotCount());
        try std.testing.expectEqual(@as(usize, 0), sched.radix_cache.activePinCount());
    }
}

test "quickbatch.slot_pool: a commit without memory takes neither the tokens nor the state handle" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    const a = failing.allocator();
    var failures: usize = 0;
    for (0..20) |n| {
        var ledger = try qc.Ledger.init(a, .{ .max_slots = 2, .num_pages = 16, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .hybrid });
        defer ledger.deinit();
        var pool = try qb.SlotPool.initWithLedger(a, .{ .max_slots = 2, .total_pages = 16, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .hybrid }, &ledger);
        defer pool.deinit();
        pool.allow_host_commit = true;
        const h = try pool.acquire(1, &.{ 1, 2, 3, 4 }, 40, 1, 0);

        // Allocation `n` of each commit fails. Then the same commit works.
        for ([_]u32{ 4, 24 }, 1..) |end, state| {
            failing.fail_index = failing.alloc_index + n;
            const commit = if (state == 1) pool.advancePrefill(h, 4, state) else pool.appendDecodedTokens(h, &@as([20]i32, @splat(7)), state);
            failing.fail_index = std.math.maxInt(usize);
            if (commit) |_| {} else |err| {
                failures += 1;
                try std.testing.expectEqual(error.OutOfMemory, err);
                try std.testing.expectEqual(end - if (state == 1) @as(u32, 4) else 20, try pool.kvLen(h));
                try std.testing.expect(!ledger.state_handles.isKnown(state));
                if (state == 1) try pool.advancePrefill(h, 4, state) else try pool.appendDecodedTokens(h, &@as([20]i32, @splat(7)), state);
            }
            try std.testing.expectEqual(end, try pool.kvLen(h));
            try std.testing.expect(ledger.state_handles.isKnown(state));
            if (state == 1) try pool.transition(h, .decoding);
        }
        // The same for a handle that is refused.
        try std.testing.expectError(error.DuplicateStateHandle, pool.appendDecodedTokens(h, &.{7}, 1));
        try std.testing.expectEqual(@as(u32, 24), try pool.kvLen(h));
        try pool.releaseImmediate(h);
    }
    // More than the two allocations for the handle itself.
    try std.testing.expect(failures > 4);
}

test "quickbatch.c_abi: state handles come back once, a known one is refused, and an object on its own takes none" {
    const p = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var out: [4]u64 = undefined;
    var cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&cfg);
    cfg.total_kv_pages = 16;
    cfg.page_size = 4;
    cfg.bytes_per_page = 1024;
    cfg.state_kinds = .hybrid;
    const sched = c_abi.qb_scheduler_create(&cfg) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_scheduler_destroy(sched);
    const req: c_abi.QbSubmitRequest = .{ .request_id = 1, .prompt_tokens = &p, .prompt_len = 8, .max_new_tokens = 4, .priority = 1, .flags = 0 };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_submit(sched, &req));
    var plan: c_abi.QbStepPlan = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    const slot = plan.items[0].slot_handle.toU64();
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_prefill(sched, slot, 8, 11));
    try std.testing.expectEqual(c_abi.QB_ERR_DUPLICATE_ID, c_abi.qb_scheduler_commit_decode(sched, slot, &p, 1, false, 11, null));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_decode(sched, slot, &p, 1, false, 12, null));

    // The cache still keeps the state after the prompt. The one after the first answer token is free.
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_cancel(sched, 1));
    try std.testing.expectEqual(@as(u32, 1), c_abi.qb_scheduler_take_released_states(sched, &out, 4));
    try std.testing.expectEqual(@as(u64, 12), out[0]);
    try std.testing.expectEqual(@as(u32, 0), c_abi.qb_scheduler_take_released_states(sched, &out, 4));
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_evict_cache(sched, 1, null));
    try std.testing.expectEqual(@as(u32, 1), c_abi.qb_scheduler_take_released_states(sched, &out, 4));
    try std.testing.expectEqual(@as(u64, 11), out[0]);
    try std.testing.expectEqual(@as(u32, 0), c_abi.qb_scheduler_take_released_states(sched, null, 4));
    try std.testing.expect(std.mem.span(c_abi.qb_last_error()).len > 0);

    const rc = c_abi.qb_radix_create(4, 1024, 0, c_abi.QB_STATE_HYBRID) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_radix_destroy(rc);
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_radix_insert(rc, &p, 8, &[_]u32{ 1, 2 }, 2, 13, null));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "takes no state handle") != null);
    const sp = c_abi.qb_slot_pool_create(2, 16, 4, 1024, c_abi.QB_STATE_HYBRID) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_slot_pool_destroy(sp);
    var h: u64 = c_abi.QB_HANDLE_INVALID;
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_acquire(sp, 1, &p, 8, 4, 1, 0, &h));
    try std.testing.expectEqual(c_abi.QB_ERR_INVALID_ARG, c_abi.qb_slot_advance_prefill(sp, h, 8, 13));
    try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "takes no state handle") != null);
    var info: c_abi.QbSlotInfo = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_info(sp, h, &info));
    try std.testing.expectEqual(@as(u32, 0), info.kv_len);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_slot_release(sp, h));
}

test "quickbatch.c_abi: after a scheduler is gone, its shared ledger gives the state handles back" {
    const raw = c_abi.qb_ledger_create(4, 16, 4, 1024, c_abi.QB_STATE_HYBRID) orelse return error.TestUnexpectedResult;
    defer std.debug.assert(c_abi.qb_ledger_destroy(raw) == c_abi.QB_OK);
    const ledger = c_abi.unwrapLedgerForTest(raw);
    var cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&cfg);
    cfg.max_batch_size = 4;
    cfg.total_kv_pages = 16;
    cfg.page_size = 4;
    cfg.bytes_per_page = 1024;
    cfg.state_kinds = .hybrid;
    const sched = c_abi.qb_scheduler_create_with_ledger(&cfg, raw) orelse return error.TestUnexpectedResult;
    const p = [_]i32{ 1, 2, 3, 4 };
    const req: c_abi.QbSubmitRequest = .{ .request_id = 1, .prompt_tokens = &p, .prompt_len = 4, .max_new_tokens = 4, .priority = 1, .flags = 0 };
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_submit(sched, &req));
    var plan: c_abi.QbStepPlan = .{};
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(sched, &plan));
    const seq: qc.SeqHandle = for (ledger.slots) |s| {
        if (s.state == .live) break .{ .slot = s.slot, .generation = s.generation };
    } else return error.TestUnexpectedResult;
    try ledger.complete(try ledger.bind(42, &.{.{ .seq = seq, .append = 4, .tokens = &p }}, .{}), .ok);
    try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_commit_prefill(sched, plan.items[0].slot_handle.toU64(), 4, 11));
    c_abi.qb_scheduler_destroy(sched);

    var out: [4]u64 = undefined;
    try std.testing.expectEqual(@as(u32, 1), c_abi.qb_ledger_take_released_states(raw, &out, 4));
    try std.testing.expectEqual(@as(u64, 11), out[0]);
    try std.testing.expectEqual(@as(u32, 0), c_abi.qb_ledger_take_released_states(raw, &out, 4));
}

test "quickbatch.c_abi: a ledger has one scheduler at a time" {
    const ledger = c_abi.qb_ledger_create(4, 16, 4, 1024, c_abi.QB_STATE_ATTENTION_ONLY) orelse return error.TestUnexpectedResult;
    defer std.debug.assert(c_abi.qb_ledger_destroy(ledger) == c_abi.QB_OK);
    var cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&cfg);
    cfg.max_batch_size = 4;
    cfg.total_kv_pages = 16;
    cfg.page_size = 4;
    cfg.bytes_per_page = 1024;
    cfg.state_kinds = .attention_only;
    for (0..2) |_| {
        const first = c_abi.qb_scheduler_create_with_ledger(&cfg, ledger) orelse return error.TestUnexpectedResult;
        defer c_abi.qb_scheduler_destroy(first);
        for (0..2) |_| {
            try std.testing.expectEqual(@as(?*c_abi.QbScheduler, null), c_abi.qb_scheduler_create_with_ledger(&cfg, ledger));
            try std.testing.expect(std.mem.indexOf(u8, std.mem.span(c_abi.qb_last_error()), "another scheduler uses this ledger") != null);
        }
        // The refused ones changed nothing.
        const req: c_abi.QbSubmitRequest = .{ .request_id = 1, .prompt_tokens = &[_]i32{ 1, 2 }, .prompt_len = 2, .max_new_tokens = 1, .priority = 1, .flags = 0 };
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_submit(first, &req));
        var plan: c_abi.QbStepPlan = .{};
        try std.testing.expectEqual(c_abi.QB_OK, c_abi.qb_scheduler_plan_step(first, &plan));
        try std.testing.expectEqual(@as(u8, 1), plan.item_count);
    }
}

/// The copies of the recurrent state that an engine holds: those it gave to the scheduler and did not get back.
const StateCopies = struct {
    held: std.AutoHashMapUnmanaged(u64, void) = .empty,
    last: u64 = 0,

    fn new(self: *StateCopies) !u64 {
        self.last += 1;
        try self.held.put(std.testing.allocator, self.last, {});
        return self.last;
    }

    fn expectHeld(self: *const StateCopies, handle: u64) !void {
        try std.testing.expect(handle == 0 or self.held.contains(handle));
    }

    /// Frees what the scheduler gives back. Then its table must be equal to a count over all places that keep a handle.
    fn takeBack(self: *StateCopies, sched: *qb.Scheduler) !void {
        var out: [3]u64 = undefined;
        while (true) {
            const n = try sched.takeReleasedStates(&out);
            for (out[0..n]) |handle| try std.testing.expect(self.held.remove(handle));
            if (n < out.len) break;
        }
        var places: std.AutoHashMapUnmanaged(u64, u32) = .empty;
        defer places.deinit(std.testing.allocator);
        for (sched.ledger.slots) |seq| {
            for (seq.recurrent_checkpoints.items) |cp| (try places.getOrPutValue(std.testing.allocator, cp.state_handle, 0)).value_ptr.* += 1;
        }
        var nodes = sched.radix_cache.nodes.liveIterator();
        while (nodes.next()) |node| {
            if (node.value.ssm_checkpoint_id != 0) (try places.getOrPutValue(std.testing.allocator, node.value.ssm_checkpoint_id, 0)).value_ptr.* += 1;
        }
        const table = &sched.ledger.state_handles.places;
        try std.testing.expectEqual(places.count(), table.count());
        try std.testing.expectEqual(places.count(), self.held.count());
        var entries = table.iterator();
        while (entries.next()) |entry| {
            try self.expectHeld(entry.key_ptr.*);
            try std.testing.expectEqual(places.get(entry.key_ptr.*), entry.value_ptr.*);
        }
    }
};

/// Plans one step and commits all of it, on a hybrid model with a checkpoint now and then, and with `rollbacks` also
/// with rejected tokens. `held` is a new request that `checkAdmission` would hold. Returns false if there is nothing to do.
fn runRandomStep(sched: *qb.Scheduler, rand: std.Random, copies: *StateCopies, rollbacks: bool, held: ?u64) !bool {
    const active = sched.activeSlotCount();
    const plan = try sched.planNextStep();
    try copies.takeBack(sched);
    try expectMemoryCounts(sched);
    // It can only run if another request of the queue started in the same step, for example the old one before it.
    if (held) |id| if (sched.slotForRequest(id) != null) try std.testing.expect(sched.activeSlotCount() > active + 1);
    // `admitPending` left these waiting for their memory. `checkAdmission` says the same.
    if (sched.slot_pool.freeSlotCount() > 0) for (sched.pending.items) |req| {
        if ((req.flags & qb.scheduler.SUBMIT_FLAG_EXCLUSIVE) != 0) continue;
        const skip_cache = (req.flags & qb.scheduler.SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;
        try std.testing.expectEqual(qb.AdmissionVerdict.hold_for_memory, sched.checkAdmission(req.prompt_tokens, req.max_new_tokens, skip_cache, 0, null));
    };
    for (plan.slice()) |item| {
        try copies.expectHeld(item.ssm_checkpoint_handle);
        const state: u64 = if (sched.cfg.state_kinds == .hybrid and rand.boolean()) try copies.new() else 0;
        switch (plan.stepKind()) {
            .idle => unreachable,
            .prefill_chunk => try sched.commitPrefill(item.slot_handle, item.token_count, state),
            .decode_batch => {
                const rejected = rollbacks and rand.uintLessThan(u8, 4) == 0 and
                    (try sched.slot_pool.getConst(item.slot_handle)).remainingDecode() > 2;
                if (rejected) {
                    _ = try sched.commitDecode(item.slot_handle, &.{ 7, 7 }, false, state);
                    try copies.expectHeld((try sched.rollbackSpeculative(item.slot_handle, 1)).restored_ssm_handle);
                } else _ = try sched.commitDecode(item.slot_handle, &.{7}, false, state);
            },
        }
        try copies.takeBack(sched);
        try expectMemoryCounts(sched);
    }
    return plan.stepKind() != .idle;
}

fn expectMemoryCounts(sched: *qb.Scheduler) !void {
    const page_bytes = sched.cfg.bytes_per_page;
    try std.testing.expect(sched.availableMemoryBytes() <= sched.slot_pool.freePageCount() * page_bytes);
    for (sched.slot_pool.activeSlots()) |h| {
        const s = try sched.slot_pool.getConst(h);
        // The pages of the request, and the pages that its pin keeps in the cache although it has its own.
        const pages = try sched.slot_pool.pageTable(h);
        var kept: u64 = pages.len;
        if (s.prefix_pin.isValid()) {
            kept += s.shared_prefix_pages;
            for (pages[0..@min(pages.len, s.shared_prefix_pages)]) |page| {
                if (sched.slot_pool.radixPageRefCount(page) > 0) kept -= 1;
            }
        }
        const skip_cache = (s.flags & qb.scheduler.SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;
        try std.testing.expect(kept * page_bytes <= sched.heldBytes(s.full_bytes, s.prompt_len, skip_cache));
    }
}

test "quickbatch.scheduler: every accepted request runs in the end" {
    for (0..200) |seed| {
        errdefer std.debug.print("seed {d}\n", .{seed});
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        var sched = try qb.Scheduler.init(std.testing.allocator, .{
            .max_batch_size = rand.intRangeAtMost(u16, 1, 4),
            .total_kv_pages = rand.intRangeAtMost(u32, 3, 16),
            .page_size = 4,
            .bytes_per_page = 1024,
            .max_prefill_chunk_tokens = 16,
            .interleave_prefill_chunk_tokens = 8,
            .boundary_max_tail = 8,
            .state_kinds = if (seed % 2 == 0) .attention_only else .hybrid,
        });
        defer sched.deinit();
        var copies: StateCopies = .{};
        defer copies.held.deinit(std.testing.allocator);
        for (1..80) |id| {
            // Few different tokens, so that many prompts share a prefix.
            var prompt: [48]i32 = @splat(rand.intRangeAtMost(i32, 1, 2));
            const len = rand.intRangeAtMost(usize, 1, prompt.len);
            prompt[len - 1] = 3;
            const req: qb.SubmitRequest = .{
                .request_id = id,
                .prompt_tokens = prompt[0..len],
                .max_new_tokens = rand.intRangeAtMost(u32, 1, 12),
                .priority = rand.enumValue(qb.Priority),
                .exclusive = rand.uintLessThan(u8, 8) == 0,
                .skip_prefix_cache = rand.uintLessThan(u8, 4) == 0,
            };
            if (rand.uintLessThan(u8, 6) == 0) _ = try sched.cancel(rand.intRangeAtMost(u64, 1, id));
            const verdict = sched.checkAdmission(req.prompt_tokens, req.max_new_tokens, req.skip_prefix_cache, 0, null);
            sched.submit(req) catch |err| {
                if (err != error.RefusedMemory) return err;
                try std.testing.expectEqual(qb.AdmissionVerdict.refuse, verdict);
            };
            _ = try runRandomStep(&sched, rand, &copies, true, if (verdict == .hold_for_memory) id else null);
            if (rand.uintLessThan(u8, 8) == 0) _ = try sched.evictFromCache(1);
        }
        var steps: usize = 0;
        while (try runRandomStep(&sched, rand, &copies, false, null)) : (steps += 1) if (steps == 4000) break;
        try std.testing.expectEqual(@as(usize, 0), sched.pendingCount());
        try std.testing.expectEqual(@as(usize, 0), sched.activeSlotCount());
        try std.testing.expectEqual(@as(u64, 0), sched.stats().live_reserved_bytes);
        // Without requests and without a cache, every copy comes back.
        _ = try sched.evictFromCache(std.math.maxInt(u64));
        try copies.takeBack(&sched);
        try std.testing.expectEqual(@as(u32, 0), copies.held.count());
    }
}

test "#1028: SchedulerConfig.withPostWeightBudget narrows KV budget by weights + scratch" {
    const base: qb.SchedulerConfig = .{
        .total_kv_pages = 16,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    };
    // 100 KiB total - (80 KiB weights + 12 KiB scratch) = 8 KiB remaining.
    const narrowed = base.withPostWeightBudget(100 * 1024, 80 * 1024, 12 * 1024);
    try std.testing.expectEqual(@as(u64, 8192), narrowed.memory_budget_bytes);

    // Narrow-only: never widens an existing tighter memory_budget_bytes.
    const tighter = narrowed.withPostWeightBudget(200 * 1024, 80 * 1024, 12 * 1024);
    try std.testing.expectEqual(@as(u64, 8192), tighter.memory_budget_bytes);

    // Zero total budget is a no-op.
    const unchanged = narrowed.withPostWeightBudget(0, 80 * 1024, 12 * 1024);
    try std.testing.expectEqual(@as(u64, 8192), unchanged.memory_budget_bytes);

    // C ABI export `qb_scheduler_config_apply_post_weight_budget` wires through to Scheduler.
    var c_cfg: c_abi.QbSchedulerConfig = undefined;
    c_abi.qb_scheduler_config_default(&c_cfg);
    c_cfg.total_kv_pages = 16;
    c_cfg.bytes_per_page = 1024;
    c_cfg.state_kinds = .attention_only;
    c_abi.qb_scheduler_config_apply_post_weight_budget(&c_cfg, 100 * 1024, 80 * 1024, 12 * 1024);
    try std.testing.expectEqual(@as(u64, 8192), c_cfg.memory_budget_bytes);
    const sched = c_abi.qb_scheduler_create(&c_cfg) orelse return error.TestUnexpectedResult;
    defer c_abi.qb_scheduler_destroy(sched);
}

test "quickbatch.scheduler: decode interleave half-step guard prevents budget overshoot and honors decode_share_bps=0" {
    // Case A: B=15 decoding, 1 prefilling. Prefill chunk takes 144 ms at 25% decode_share_bps
    // -> decode_budget_ns = 48 ms. Each B=15 decode step takes 23 ms.
    // Step 1 (mandatory): spent=23 ms -> 23 + 11.5 = 34.5 < 48 -> grant step 2.
    // Step 2: spent=46 ms -> 46 + 11.5 = 57.5 >= 48 -> STOP (do NOT launch 3rd step at 69 ms!).
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 16,
        .total_kv_pages = 2048,
        .page_size = 16,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 16_384,
        .interleave_prefill_chunk_tokens = 2048,
        .interleave_decode_rounds = 1,
        .max_interleave_decode_rounds = 8,
        .decode_share_bps = 2500,
        .interleave_min_pause_ms = 0,
        .interleave_max_pause_ms = 0,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();

    const short_p: [16]i32 = @splat(1);
    for (1..16) |id| {
        try sched.submit(.{ .request_id = id, .prompt_tokens = &short_p, .max_new_tokens = 64, .skip_prefix_cache = true });
    }
    const seed_pre = try sched.planNextStep();
    try std.testing.expectEqual(@as(u32, 15), seed_pre.item_count);
    for (seed_pre.slice()) |item| try sched.commitPrefill(item.slot_handle, item.token_count, 0);
    const seed_dec = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, seed_dec.stepKind());
    for (seed_dec.slice()) |item| _ = try sched.commitDecode(item.slot_handle, &.{7}, false, 0);

    const long_p: [16_384]i32 = @splat(2);
    try sched.submit(.{ .request_id = 16, .prompt_tokens = &long_p, .max_new_tokens = 4, .skip_prefix_cache = true });

    // Chunk 1 -> 144 ms -> decode_budget_ns = 48 ms.
    const c1 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, c1.stepKind());
    try sched.commitPrefill(c1.items[0].slot_handle, c1.items[0].token_count, 0);
    sched.recordStepDuration(.prefill_chunk, c1.total_tokens, 144_000_000);

    // 2 decode steps of 23 ms each (46 ms spent); 3rd step would overshoot to 69 ms (+44%).
    for (0..2) |_| {
        const d = try sched.planNextStep();
        try std.testing.expectEqual(qb.StepKind.decode_batch, d.stepKind());
        for (d.slice()) |item| _ = try sched.commitDecode(item.slot_handle, &.{7}, false, 0);
        sched.recordStepDuration(.decode_batch, d.total_tokens, 23_000_000);
    }

    // Must return to prefill_chunk after 2 decode rounds, not overshoot into a 3rd.
    const c2 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, c2.stepKind());
    try sched.commitPrefill(c2.items[0].slot_handle, c2.items[0].token_count, 0);

    // Case B: When half-step fits (16 ms steps into 48 ms budget), runs 3 steps (48 ms exact), then stops.
    sched.recordStepDuration(.prefill_chunk, c2.total_tokens, 144_000_000);
    for (0..3) |_| {
        const d = try sched.planNextStep();
        try std.testing.expectEqual(qb.StepKind.decode_batch, d.stepKind());
        for (d.slice()) |item| _ = try sched.commitDecode(item.slot_handle, &.{7}, false, 0);
        sched.recordStepDuration(.decode_batch, d.total_tokens, 16_000_000);
    }
    const c3 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, c3.stepKind());
    try sched.commitPrefill(c3.items[0].slot_handle, c3.items[0].token_count, 0);

    // Case C: Mandatory interleave_decode_rounds (1) still runs even if budget (10 ms) < last_step (23 ms).
    sched.recordStepDuration(.prefill_chunk, c3.total_tokens, 30_000_000); // 10 ms budget
    const d_mand = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.decode_batch, d_mand.stepKind());
    for (d_mand.slice()) |item| _ = try sched.commitDecode(item.slot_handle, &.{7}, false, 0);
    sched.recordStepDuration(.decode_batch, d_mand.total_tokens, 23_000_000);
    const c4 = try sched.planNextStep();
    try std.testing.expectEqual(qb.StepKind.prefill_chunk, c4.stepKind());

    // Case D: decode_share_bps == 0 NEVER runs more than interleave_decode_rounds rounds.
    for ([_]u32{ 0, 1, 2 }) |rounds| {
        var zero_sched = try qb.Scheduler.init(std.testing.allocator, .{
            .max_batch_size = 4,
            .total_kv_pages = 2048,
            .page_size = 16,
            .bytes_per_page = 1024,
            .max_prefill_chunk_tokens = 16_384,
            .interleave_prefill_chunk_tokens = 2048,
            .interleave_decode_rounds = rounds,
            .max_interleave_decode_rounds = 8,
            .decode_share_bps = 0,
            .interleave_min_pause_ms = 0,
            .interleave_max_pause_ms = 0,
            .state_kinds = .attention_only,
        });
        defer zero_sched.deinit();

        try zero_sched.submit(.{ .request_id = 1, .prompt_tokens = &short_p, .max_new_tokens = 32, .skip_prefix_cache = true });
        const s_pre = try zero_sched.planNextStep();
        try zero_sched.commitPrefill(s_pre.items[0].slot_handle, s_pre.items[0].token_count, 0);
        const s_dec = try zero_sched.planNextStep();
        try std.testing.expectEqual(qb.StepKind.decode_batch, s_dec.stepKind());
        _ = try zero_sched.commitDecode(s_dec.items[0].slot_handle, &.{7}, false, 0);
        try zero_sched.submit(.{ .request_id = 2, .prompt_tokens = &long_p, .max_new_tokens = 4, .skip_prefix_cache = true });

        const p_step = try zero_sched.planNextStep();
        try std.testing.expectEqual(qb.StepKind.prefill_chunk, p_step.stepKind());
        try zero_sched.commitPrefill(p_step.items[0].slot_handle, p_step.items[0].token_count, 0);
        zero_sched.recordStepDuration(.prefill_chunk, p_step.total_tokens, 1_000_000_000);

        var dec_rounds: u32 = 0;
        while (true) {
            const nxt = try zero_sched.planNextStep();
            if (nxt.stepKind() != .decode_batch) {
                try std.testing.expectEqual(qb.StepKind.prefill_chunk, nxt.stepKind());
                break;
            }
            dec_rounds += 1;
            for (nxt.slice()) |item| _ = try zero_sched.commitDecode(item.slot_handle, &.{7}, false, 0);
            zero_sched.recordStepDuration(.decode_batch, nxt.total_tokens, 1_000_000);
        }
        try std.testing.expectEqual(rounds, dec_rounds);
    }
}

test "quickbatch.scheduler: promptPiece rounds fitting tokens to nearest multiple of smallest" {
    const chunkSize = struct {
        fn of(s: *const qb.Scheduler) u64 {
            var bill: qb.Bill = .{};
            _ = s.checkAdmission(&.{1}, 1, true, 0, &bill);
            return bill.chunk;
        }
    }.of;

    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 16,
        .total_kv_pages = 16,
        .page_size = 8,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 16_384,
        .interleave_prefill_chunk_tokens = 2048,
        .interleave_min_pause_ms = 150,
        .interleave_max_pause_ms = 1000,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();

    // 16 active slots: 15 decoding, 1 prefilling, 0 pending -> pause_ms = 150 + 850 * 1 / 16 = 203 ms.
    try submitMany(&sched, 16);
    const plan = try sched.planNextStep();
    for (plan.slice()[0..15]) |item| try sched.commitPrefill(item.slot_handle, item.token_count, 0);

    // Rate such that tokensIn(203 ms) == 3938 -> nearest multiple of 2048 is 4096 (NOT floored 2048).
    sched.recordStepDuration(.prefill_chunk, 16_384, 844_570_000);
    try std.testing.expectEqual(@as(u64, 4096), chunkSize(&sched));

    // Exact midpoint (fitting = 3072 = 2048 + 1024) rounds up to 4096; below midpoint (3071) rounds down to 2048.
    var mid = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 2,
        .total_kv_pages = 2,
        .page_size = 8,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 16_384,
        .interleave_prefill_chunk_tokens = 2048,
        .interleave_min_pause_ms = 1000,
        .interleave_max_pause_ms = 1000,
        .state_kinds = .attention_only,
    });
    defer mid.deinit();
    try submitMany(&mid, 2);
    const mp = try mid.planNextStep();
    try mid.commitPrefill(mp.items[0].slot_handle, mp.items[0].token_count, 0);
    // At pause = 1000 ms, recording (3071 tokens in 1000 ms) gives fitting = 3071 -> 2048.
    mid.recordStepDuration(.prefill_chunk, 3071, 1_000_000_000);
    try std.testing.expectEqual(@as(u64, 2048), chunkSize(&mid));

    var mid_up = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 2,
        .total_kv_pages = 2,
        .page_size = 8,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 16_384,
        .interleave_prefill_chunk_tokens = 2048,
        .interleave_min_pause_ms = 1000,
        .interleave_max_pause_ms = 1000,
        .state_kinds = .attention_only,
    });
    defer mid_up.deinit();
    try submitMany(&mid_up, 2);
    const mup = try mid_up.planNextStep();
    try mid_up.commitPrefill(mup.items[0].slot_handle, mup.items[0].token_count, 0);
    mid_up.recordStepDuration(.prefill_chunk, 3072, 1_000_000_000);
    try std.testing.expectEqual(@as(u64, 4096), chunkSize(&mid_up));

    // Clamp to max_prefill_chunk_tokens when nearest multiple exceeds non-multiple max_prefill_chunk_tokens.
    var clamped = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 2,
        .total_kv_pages = 2,
        .page_size = 8,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 3500,
        .interleave_prefill_chunk_tokens = 2048,
        .interleave_min_pause_ms = 1000,
        .interleave_max_pause_ms = 1000,
        .state_kinds = .attention_only,
    });
    defer clamped.deinit();
    try submitMany(&clamped, 2);
    const cp = try clamped.planNextStep();
    try clamped.commitPrefill(cp.items[0].slot_handle, cp.items[0].token_count, 0);
    clamped.recordStepDuration(.prefill_chunk, 3200, 1_000_000_000);
    try std.testing.expectEqual(@as(u64, 3500), chunkSize(&clamped));
}

test "quickbatch.scheduler: promptPiece counts pending requests during a burst within pause bounds" {
    const chunkSize = struct {
        fn of(s: *const qb.Scheduler) u64 {
            var bill: qb.Bill = .{};
            _ = s.checkAdmission(&.{1}, 1, true, 0, &bill);
            return bill.chunk;
        }
    }.of;

    // 32-request burst hitting a 16-slot server: 15 decoding, 1 prefilling, 16 waiting in pending.
    // prompts = 1 + 16 = 17, decoding = 15 -> pause_ms = 150 + 850 * 17 / 32 = 601 ms.
    // At 16384 / 920 ms, fitting = 10703 -> nearest multiple of 2048 = 10240 (NOT 2048!).
    var sched = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 16,
        .total_kv_pages = 16,
        .page_size = 8,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 16_384,
        .interleave_prefill_chunk_tokens = 2048,
        .interleave_min_pause_ms = 150,
        .interleave_max_pause_ms = 1000,
        .state_kinds = .attention_only,
    });
    defer sched.deinit();

    try submitMany(&sched, 32);
    const plan = try sched.planNextStep();
    try std.testing.expectEqual(@as(usize, 16), sched.pendingCount());
    for (plan.slice()[0..15]) |item| try sched.commitPrefill(item.slot_handle, item.token_count, 0);

    sched.recordStepDuration(.prefill_chunk, 16_384, 920_000_000);
    try std.testing.expectEqual(@as(u64, 10_240), chunkSize(&sched));

    // Exact upper bound: even with a massive pending queue, pause never exceeds interleave_max_pause_ms (500 ms).
    var bounded = try qb.Scheduler.init(std.testing.allocator, .{
        .max_batch_size = 16,
        .total_kv_pages = 16,
        .page_size = 8,
        .bytes_per_page = 1024,
        .max_prefill_chunk_tokens = 16_384,
        .interleave_prefill_chunk_tokens = 2048,
        .interleave_min_pause_ms = 150,
        .interleave_max_pause_ms = 500,
        .state_kinds = .attention_only,
    });
    defer bounded.deinit();
    try submitMany(&bounded, 1000);
    const bp = try bounded.planNextStep();
    for (bp.slice()[0..15]) |item| try bounded.commitPrefill(item.slot_handle, item.token_count, 0);
    // At 16384 / 920 ms, 500 ms -> fitting = 8904 -> nearest multiple of 2048 = 8192 (bounded by max_pause_ms!).
    bounded.recordStepDuration(.prefill_chunk, 16_384, 920_000_000);
    try std.testing.expectEqual(@as(u64, 8192), chunkSize(&bounded));
}
