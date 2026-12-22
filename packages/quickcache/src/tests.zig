// SPDX-License-Identifier: Apache-2.0

//! Standalone headless CPU unit tests for `packages/quickcache`:
//! - `restore_point`: pure single-owner restore position policy (`StateKinds`, `restorePoint`)
//! - `ledger`: required `StateKinds` (no default; `.unset` refused), `.attention_only` refusal
//!   of non-zero recurrent checkpoints, `.hybrid` prefix attach clamping, `.hybrid` rewind clamping,
//!   and sequence lifecycle cleanup
//! - `recurrent_slot`: double-buffered speculative decode accept / reject / partial-accept recompute

const std = @import("std");
const qc = @import("quickcache");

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
