// SPDX-License-Identifier: Apache-2.0

//! Standalone headless CPU unit tests for `packages/quickcache`:
//! - `restore_point`: pure single-owner restore position policy (`StateKinds`, `restorePoint`)
//! - `ledger`: required `StateKinds` (no default; `.unset` refused), `.attention_only` refusal
//!   of non-zero recurrent checkpoints, `.hybrid` prefix attach clamping, `.hybrid` rewind clamping,
//!   and sequence lifecycle cleanup
//! - `recurrent_slot`: double-buffered speculative decode accept / reject / partial-accept recompute

const std = @import("std");
const qc = @import("quickcache");
const Handle = @import("qslifecycle").Handle;

test "quickcache.restore_point: attention_only vs hybrid clamping and zero-handle skip" {
    const cps = [_]qc.RecurrentCheckpoint{
        .{ .token_pos = 4, .state_handle = 0x11 },
        .{ .token_pos = 8, .state_handle = 0 },
        .{ .token_pos = 12, .state_handle = 0x33 },
    };

    const attn = qc.restorePoint(.attention_only, 10, &cps);
    try std.testing.expectEqual(@as(u32, 10), attn.token_pos);
    try std.testing.expectEqual(@as(u64, 0), attn.recurrent_handle);

    const hyb_mid = qc.restorePoint(.hybrid, 10, &cps);
    try std.testing.expectEqual(@as(u32, 4), hyb_mid.token_pos);
    try std.testing.expectEqual(@as(u64, 0x11), hyb_mid.recurrent_handle);

    const hyb_exact = qc.restorePoint(.hybrid, 12, &cps);
    try std.testing.expectEqual(@as(u32, 12), hyb_exact.token_pos);
    try std.testing.expectEqual(@as(u64, 0x33), hyb_exact.recurrent_handle);

    const hyb_before = qc.restorePoint(.hybrid, 3, &cps);
    try std.testing.expectEqual(@as(u32, 0), hyb_before.token_pos);
    try std.testing.expectEqual(@as(u64, 0), hyb_before.recurrent_handle);

    const hyb_empty = qc.restorePoint(.hybrid, 16, &.{});
    try std.testing.expectEqual(@as(u32, 0), hyb_empty.token_pos);
    try std.testing.expectEqual(@as(u64, 0), hyb_empty.recurrent_handle);
}

test "quickcache.ledger: state_kinds has no default (.unset refused) and attention_only refuses checkpoints" {
    const a = std.testing.allocator;

    try std.testing.expectError(qc.Error.InvalidConfig, qc.Ledger.init(a, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .unset,
    }));

    var ledger = try qc.Ledger.init(a, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    const s1 = try ledger.open();
    const t8 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const tok = try ledger.bind(1, &.{.{ .seq = s1, .append = 8, .tokens = &t8 }}, .{});
    try ledger.complete(tok, .ok);

    // attention_only refuses recording a recurrent checkpoint.
    try std.testing.expectError(qc.Error.InvalidConfig, ledger.recordRecurrentCheckpoint(s1, 8, 0xA001));
    try std.testing.expectEqual(@as(u64, 0), try ledger.seqRecurrentHandle(s1));

    var donated: [2]u32 = undefined;
    const end_res = try ledger.end(s1, 8, &donated);
    try std.testing.expectEqual(@as(u32, 2), end_res.donated_pages);

    // attention_only refuses non-zero checkpoint on attachPrefixWithCheckpoint.
    const s2 = try ledger.open();
    try std.testing.expectError(
        qc.Error.InvalidConfig,
        ledger.attachPrefixWithCheckpoint(s2, &donated, &t8, .{ .token_pos = 8, .state_handle = 0xA001 }),
    );
    try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(s2));

    // Null checkpoint on attention_only attaches full token-verified prefix (8 tokens).
    const attached = try ledger.attachPrefix(s2, &donated, &t8);
    try std.testing.expectEqual(@as(u32, 8), attached);
    try std.testing.expectEqual(@as(u32, 8), try ledger.seqLen(s2));

    _ = try ledger.end(s2, 0, null);
    for (donated) |pid| try ledger.releaseRadixPage(pid);
    try ledger.close();
}

test "quickcache.ledger: hybrid attachPrefixWithCheckpoint clamps KV pages to recurrent checkpoint and refuses misaligned" {
    const a = std.testing.allocator;
    var ledger = try qc.Ledger.init(a, .{
        .max_slots = 4,
        .num_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer ledger.deinit();

    // Seed 3 full committed pages (12 tokens) and donate to radix cache.
    const s_seed = try ledger.open();
    const t12 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const l_seed = try ledger.bind(1, &.{.{ .seq = s_seed, .append = 12, .tokens = &t12 }}, .{});
    try ledger.complete(l_seed, .ok);
    try ledger.recordRecurrentCheckpoint(s_seed, 8, 0xA001);
    try ledger.recordRecurrentCheckpoint(s_seed, 12, 0xB002);
    try std.testing.expectEqual(@as(u64, 0xA001), try ledger.seqRecurrentHandleAt(s_seed, 8));
    try std.testing.expectEqual(@as(u64, 0xB002), try ledger.seqRecurrentHandle(s_seed));

    var donated: [3]u32 = undefined;
    const end_seed = try ledger.end(s_seed, 12, &donated);
    try std.testing.expectEqual(@as(u32, 3), end_seed.donated_pages);

    // 1. Hybrid attach without checkpoint returns 0 and attaches zero pages (never KV-ahead-of-SSM).
    const s_no_cp = try ledger.open();
    try std.testing.expectEqual(@as(u32, 0), try ledger.attachPrefix(s_no_cp, &donated, &t12));
    try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(s_no_cp));
    try std.testing.expectEqual(@as(usize, 0), (try ledger.seqPages(s_no_cp)).len);
    _ = try ledger.end(s_no_cp, 0, null);

    // 2. Hybrid attach with non-page-aligned checkpoint is refused atomically.
    const s_bad = try ledger.open();
    try std.testing.expectError(
        qc.Error.InvalidArgument,
        ledger.attachPrefixWithCheckpoint(s_bad, &donated, &t12, .{ .token_pos = 6, .state_handle = 0xBAD1 }),
    );
    try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(s_bad));
    _ = try ledger.end(s_bad, 0, null);

    // 3. Hybrid attach where 3 pages (12 tokens) verify, but deepest checkpoint is at token 8:
    //    clamps BOTH KV pages and sequence length to 8 (only 2 pages retained, page 2 untouched!).
    const s_clamped = try ledger.open();
    const rp = try ledger.attachPrefixWithCheckpoint(
        s_clamped,
        &donated,
        &t12,
        .{ .token_pos = 8, .state_handle = 0xA001 },
    );
    try std.testing.expectEqual(@as(u32, 8), rp.token_pos);
    try std.testing.expectEqual(@as(u64, 0xA001), rp.recurrent_handle);
    try std.testing.expectEqual(@as(u32, 8), try ledger.seqLen(s_clamped));
    try std.testing.expectEqual(@as(usize, 2), (try ledger.seqPages(s_clamped)).len);
    try std.testing.expectEqual(@as(u64, 0xA001), try ledger.seqRecurrentHandle(s_clamped));
    try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(donated[0]));
    try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(donated[1]));
    try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(donated[2])); // unattached suffix page!

    // 4. Exact boundary attach (checkpoint at 12, all 3 pages match) -> zero truncation.
    const s_exact = try ledger.open();
    const rp_exact = try ledger.attachPrefixWithCheckpoint(
        s_exact,
        &donated,
        &t12,
        .{ .token_pos = 12, .state_handle = 0xB002 },
    );
    try std.testing.expectEqual(@as(u32, 12), rp_exact.token_pos);
    try std.testing.expectEqual(@as(u64, 0xB002), rp_exact.recurrent_handle);
    try std.testing.expectEqual(@as(usize, 3), (try ledger.seqPages(s_exact)).len);

    _ = try ledger.end(s_clamped, 0, null);
    _ = try ledger.end(s_exact, 0, null);
    for (donated) |pid| try ledger.releaseRadixPage(pid);
    try ledger.close();
}

test "quickcache.ledger: hybrid rewind clamps KV length, pages, and checkpoints to surviving checkpoint" {
    const a = std.testing.allocator;
    var ledger = try qc.Ledger.init(a, .{
        .max_slots = 4,
        .num_pages = 16,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer ledger.deinit();

    const s = try ledger.open();
    const t8 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const t4 = [_]i32{ 9, 10, 11, 12 };
    const l1 = try ledger.bind(1, &.{.{ .seq = s, .append = 8, .tokens = &t8 }}, .{});
    try ledger.complete(l1, .ok);
    try ledger.recordRecurrentCheckpoint(s, 8, 0x1111);

    const l2 = try ledger.bind(1, &.{.{ .seq = s, .append = 4, .tokens = &t4 }}, .{});
    try ledger.complete(l2, .ok);
    try ledger.recordRecurrentCheckpoint(s, 12, 0x2222);

    // Rewind to target_len = 10: latest surviving checkpoint is at 8 -> clamps KV to 8 and frees page 2!
    const rw = try ledger.rewind(s, 10);
    try std.testing.expectEqual(@as(u32, 8), rw.new_len);
    try std.testing.expectEqual(@as(u32, 4), rw.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rw.freed_pages);
    try std.testing.expectEqual(@as(u64, 0x1111), rw.recurrent_handle);
    try std.testing.expectEqual(@as(u32, 8), try ledger.seqLen(s));
    try std.testing.expectEqual(@as(usize, 2), (try ledger.seqPages(s)).len);
    try std.testing.expectEqual(@as(u64, 0x1111), try ledger.seqRecurrentHandle(s));
    try std.testing.expectEqual(@as(usize, 1), (try ledger.seqRecurrentCheckpoints(s)).len);

    // Rewind below earliest checkpoint (target_len = 4) -> clamps to 0 and clears checkpoints!
    const rw0 = try ledger.rewind(s, 4);
    try std.testing.expectEqual(@as(u32, 0), rw0.new_len);
    try std.testing.expectEqual(@as(u32, 8), rw0.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 2), rw0.freed_pages);
    try std.testing.expectEqual(@as(u64, 0), rw0.recurrent_handle);
    try std.testing.expectEqual(@as(usize, 0), (try ledger.seqRecurrentCheckpoints(s)).len);

    _ = try ledger.end(s, 0, null);
    try ledger.close();
}

test "quickcache.recurrent_slot: standalone double-buffered round accept and reject" {
    const a = std.testing.allocator;
    var b0 = [_]u8{ 1, 2, 3, 4 };
    var b1 = [_]u8{ 0, 0, 0, 0 };

    const CopyCtx = struct {
        copies: usize = 0,
        fn copy(raw: *anyopaque, _: usize, src: qc.StateBuffer, dst: qc.StateBuffer) qc.Error!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            @memcpy(dst.host_bytes.?, src.host_bytes.?);
            self.copies += 1;
        }
    };
    var cctx: CopyCtx = .{};
    const cb: qc.CopyCallback = .{ .ctx = @ptrCast(&cctx), .copyFn = CopyCtx.copy };

    var slot = try qc.RecurrentStateSlot.init(a, &.{
        .{ qc.StateBuffer.fromHostSlice(&b0, 1), qc.StateBuffer.fromHostSlice(&b1, 2) },
    });
    defer slot.deinit();

    try slot.beginRound(0, 1);
    const prov = try slot.prepareProvisional(0, cb);
    try std.testing.expectEqual(@as(usize, 1), cctx.copies);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, prov.host_bytes.?);
    prov.host_bytes.?[0] = 99;
    try slot.applyVerdict(0, 1, true);
    try std.testing.expectEqual(@as(u8, 99), (try slot.committedBuffer(0)).host_bytes.?[0]);

    // Reject round leaves committed buffer untouched.
    try slot.beginRound(0, 2);
    const prov2 = try slot.prepareProvisional(0, cb);
    prov2.host_bytes.?[0] = 42;
    try slot.applyVerdict(0, 2, false);
    try std.testing.expectEqual(@as(u8, 99), (try slot.committedBuffer(0)).host_bytes.?[0]);
}

test "quickcache.ledger: recordRecurrentCheckpoint refuses token_pos > seq.len" {
    const a = std.testing.allocator;
    var ledger = try qc.Ledger.init(a, .{
        .max_slots = 2,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer ledger.deinit();

    const s = try ledger.open();
    const t8 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const l = try ledger.bind(1, &.{.{ .seq = s, .append = 8, .tokens = &t8 }}, .{});
    try ledger.complete(l, .ok);
    try ledger.recordRecurrentCheckpoint(s, 8, 0x1111);

    // Recording past committed seq.len (8) MUST fail with InvalidArgument and leave state untouched.
    try std.testing.expectError(qc.Error.InvalidArgument, ledger.recordRecurrentCheckpoint(s, 9, 0xBAD1));
    try std.testing.expectEqual(@as(u64, 0x1111), try ledger.seqRecurrentHandle(s));
    try std.testing.expectEqual(@as(usize, 1), (try ledger.seqRecurrentCheckpoints(s)).len);

    _ = try ledger.end(s, 0, null);
    try ledger.close();
}

test "quickcache.ledger: ending a hybrid sequence clears checkpoints before slot reuse" {
    const a = std.testing.allocator;
    // max_slots = 1 forces the second open() to reuse the exact same slot index.
    var ledger = try qc.Ledger.init(a, .{
        .max_slots = 1,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer ledger.deinit();

    const s1 = try ledger.open();
    const t4 = [_]i32{ 1, 2, 3, 4 };
    const l1 = try ledger.bind(1, &.{.{ .seq = s1, .append = 4, .tokens = &t4 }}, .{});
    try ledger.complete(l1, .ok);
    try ledger.recordRecurrentCheckpoint(s1, 4, 0xCAFE);
    try std.testing.expectEqual(@as(u64, 0xCAFE), try ledger.seqRecurrentHandle(s1));
    _ = try ledger.end(s1, 0, null);

    // Reused slot MUST start with zero checkpoints and recurrent_handle == 0.
    const s2 = try ledger.open();
    try std.testing.expectEqual(s1.slot, s2.slot);
    try std.testing.expect(s2.generation > s1.generation);
    try std.testing.expectEqual(@as(u64, 0), try ledger.seqRecurrentHandle(s2));
    try std.testing.expectEqual(@as(usize, 0), (try ledger.seqRecurrentCheckpoints(s2)).len);

    // Appending without recording a checkpoint and rewinding MUST clamp to 0 (never reuse s1's 0xCAFE).
    const l2 = try ledger.bind(1, &.{.{ .seq = s2, .append = 4, .tokens = &t4 }}, .{});
    try ledger.complete(l2, .ok);
    const rw = try ledger.rewind(s2, 4);
    try std.testing.expectEqual(@as(u32, 0), rw.new_len);
    try std.testing.expectEqual(@as(u64, 0), rw.recurrent_handle);
    try std.testing.expectEqual(@as(u64, 0), try ledger.seqRecurrentHandle(s2));

    _ = try ledger.end(s2, 0, null);
    try ledger.close();
}

test "quickcache.ledger: out-of-order recordRecurrentCheckpoint maintains sorted order for rewind" {
    const a = std.testing.allocator;
    var ledger = try qc.Ledger.init(a, .{
        .max_slots = 2,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .hybrid,
    });
    defer ledger.deinit();

    const s = try ledger.open();
    const t12 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const l = try ledger.bind(1, &.{.{ .seq = s, .append = 12, .tokens = &t12 }}, .{});
    try ledger.complete(l, .ok);

    // Record out of order: 12, then 8, then 4 (exercises both middle insert and front insert).
    try ledger.recordRecurrentCheckpoint(s, 12, 0x3333);
    try ledger.recordRecurrentCheckpoint(s, 8, 0x2222);
    try ledger.recordRecurrentCheckpoint(s, 4, 0x1111);

    const cps = try ledger.seqRecurrentCheckpoints(s);
    try std.testing.expectEqual(@as(usize, 3), cps.len);
    try std.testing.expectEqual(@as(u32, 4), cps[0].token_pos);
    try std.testing.expectEqual(@as(u32, 8), cps[1].token_pos);
    try std.testing.expectEqual(@as(u32, 12), cps[2].token_pos);
    // Latest handle tracks deepest position (12 -> 0x3333), not last-inserted (4 -> 0x1111).
    try std.testing.expectEqual(@as(u64, 0x3333), try ledger.seqRecurrentHandle(s));

    // Rewinding to 10 pops only pos 12, landing cleanly on pos 8 (0x2222) with [4, 8] remaining.
    const rw = try ledger.rewind(s, 10);
    try std.testing.expectEqual(@as(u32, 8), rw.new_len);
    try std.testing.expectEqual(@as(u64, 0x2222), rw.recurrent_handle);
    const cps_after = try ledger.seqRecurrentCheckpoints(s);
    try std.testing.expectEqual(@as(usize, 2), cps_after.len);
    try std.testing.expectEqual(@as(u32, 4), cps_after[0].token_pos);
    try std.testing.expectEqual(@as(u32, 8), cps_after[1].token_pos);

    _ = try ledger.end(s, 0, null);
    try ledger.close();
}

// ── 1. Radix Prefix Cache Tests ──────────────────────────────────────────────

test "quickcache.radix_cache: compressed insert, mid-edge split, handle stability, and SSM checkpoints" {
    var cache = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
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

test "quickcache.radix_cache: mid-edge pinMatch splits so unmatched suffix stays reclaimable" {
    var cache = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 2048, 0, .attention_only);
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

test "quickcache.radix_cache: deterministic LRU order, partial leaf tail-trim, and reclaimableFor" {
    var cache = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 2, 1000, 0, .attention_only);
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

test "quickcache.radix_cache (#389): stale evicted node handle cannot pin or corrupt reused live node" {
    var cache = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 2, 1000, 0, .attention_only);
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

test "quickcache.radix_cache (#388): double unpinChain refuses stale pin handle and preserves sibling ancestor pin" {
    var cache = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 2, 1000, 0, .attention_only);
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


test "quickcache (#1023): unrelated SSM entry in cache must never alter another prefix's restore position" {
    const p12 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const unrelated = [_]i32{ 91, 92, 93, 94 };

    // Attention-only cache: 12-token prefix restores 12 tokens BOTH alone AND next to an unrelated SSM=77 entry.
    var cache_alone = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .attention_only);
    defer cache_alone.deinit();
    _ = try cache_alone.insertPrefix(&p12, &.{ 10, 11, 12 });
    var out_a: [4]u32 = undefined;
    const m_alone = cache_alone.matchPrefix(&p12, &out_a);

    // Attention-only cache: attempting to insert an unrelated SSM=77 entry is refused with InvalidConfig,
    // and the existing 12-token prefix still restores all 12 tokens unchanged.
    var cache_with_ssm = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .attention_only);
    defer cache_with_ssm.deinit();
    _ = try cache_with_ssm.insertPrefix(&p12, &.{ 10, 11, 12 });
    try std.testing.expectError(qc.radix_cache.Error.InvalidConfig, cache_with_ssm.insertPrefixWithSsm(&unrelated, &.{20}, 77));
    var out_b: [4]u32 = undefined;
    const m_with_ssm = cache_with_ssm.matchPrefix(&p12, &out_b);

    try std.testing.expectEqual(@as(u32, 12), m_alone.matched_tokens);
    try std.testing.expectEqual(m_alone.matched_tokens, m_with_ssm.matched_tokens);
    try std.testing.expectEqual(m_alone.matched_pages, m_with_ssm.matched_pages);

    // Hybrid cache: uncheckpointed 12-token prefix restores 0 tokens BOTH alone AND next to SSM=77.
    var hyb_alone = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
    defer hyb_alone.deinit();
    _ = try hyb_alone.insertPrefix(&p12, &.{ 10, 11, 12 });
    const mh_alone = hyb_alone.matchPrefix(&p12, &out_a);

    var hyb_with_ssm = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
    defer hyb_with_ssm.deinit();
    _ = try hyb_with_ssm.insertPrefix(&p12, &.{ 10, 11, 12 });
    _ = try hyb_with_ssm.insertPrefixWithSsm(&unrelated, &.{20}, 77);
    const mh_with_ssm = hyb_with_ssm.matchPrefix(&p12, &out_b);

    try std.testing.expectEqual(@as(u32, 0), mh_alone.matched_tokens);
    try std.testing.expectEqual(mh_alone.matched_tokens, mh_with_ssm.matched_tokens);
}

test "Ledger (#409 K11): single-pool binding checkBindPool and bindPool" {
    const alloc = std.testing.allocator;
    var led = try qc.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 4,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer led.deinit();

    // checkBindPool is read-only: rejects queue 0, succeeds for queue 10 without mutating state.
    try std.testing.expectError(qc.Error.InvalidArgument, led.checkBindPool(0));
    try led.checkBindPool(10);
    try std.testing.expect(!led.queue_bound);
    try std.testing.expect(!led.pool_bound);

    // bindPool rejects queue 0 or pool 0 without mutating state.
    try std.testing.expectError(qc.Error.InvalidArgument, led.bindPool(0, 1));
    try std.testing.expectError(qc.Error.InvalidArgument, led.bindPool(10, 0));
    try std.testing.expect(!led.queue_bound);
    try std.testing.expect(!led.pool_bound);

    // First valid bindPool binds both queue and pool_id.
    try led.bindPool(10, 101);
    try std.testing.expect(led.queue_bound);
    try std.testing.expectEqual(@as(u64, 10), led.bound_queue_id);
    try std.testing.expect(led.pool_bound);
    try std.testing.expectEqual(@as(u64, 101), led.bound_pool_id);

    // Idempotent for exact same (queue, pool_id); rejects different queue or different pool_id.
    try led.bindPool(10, 101);
    try std.testing.expectError(qc.Error.WrongQueue, led.bindPool(20, 101));
    try std.testing.expectError(qc.Error.WrongQueue, led.checkBindPool(20));
    try std.testing.expectError(qc.Error.InvalidState, led.bindPool(10, 102));
    try std.testing.expectError(qc.Error.InvalidState, led.checkBindPool(10));

    // Closed ledger rejects bindPool and checkBindPool.
    var led2 = try qc.Ledger.init(alloc, .{
        .max_slots = 2,
        .num_pages = 2,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
    });
    defer led2.deinit();
    try led2.close();
    try std.testing.expectError(qc.Error.InvalidState, led2.checkBindPool(10));
    try std.testing.expectError(qc.Error.InvalidState, led2.bindPool(10, 201));

    try led.close();
}
