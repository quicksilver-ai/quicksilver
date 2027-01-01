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

test "quickcache.restore_point: a restore leaves the last prompt token" {
    try std.testing.expectEqual(@as(u32, 0), qc.maxRestoreTokens(0));
    try std.testing.expectEqual(@as(u32, 0), qc.maxRestoreTokens(1));
    try std.testing.expectEqual(@as(u32, 7), qc.maxRestoreTokens(8));
}

fn captureTurn(snap: *qc.TurnSnapshot, slot: u32, key: u64, prefix: []const u32) !u64 {
    const handle = try snap.beginCapture(slot, key, prefix);
    try snap.finishCapture(handle);
    return handle;
}

test "quickcache.turn_snapshot: the capture point leaves at least one token to run" {
    const at = qc.TurnSnapshot.capturePoint;
    try std.testing.expectEqual(@as(u32, 7), at(10, 7));
    try std.testing.expectEqual(@as(u32, 9), at(10, 0));
    try std.testing.expectEqual(@as(u32, 9), at(10, 10));
    try std.testing.expectEqual(@as(u32, 9), at(10, 11));
    try std.testing.expectEqual(@as(u32, 0), at(1, 0));
    try std.testing.expectEqual(@as(u32, 0), at(0, 0));
}

test "quickcache.turn_snapshot: only a prompt that continues the kept tokens is a hit" {
    var snap = qc.TurnSnapshot.init(std.testing.allocator);
    defer snap.deinit();
    const history = [_]u32{ 1, 2, 3, 4 };
    const next = [_]u32{ 1, 2, 3, 4, 9 };
    try std.testing.expectEqual(null, snap.take(&next, 0));

    const handle = try captureTurn(&snap, 2, 5, &history);
    // The first turn still runs in the slot.
    try std.testing.expectEqual(null, snap.take(&next, 5));
    try std.testing.expectEqual(null, snap.keptSlot());
    try std.testing.expect(snap.release(2, true));
    try std.testing.expectEqual(@as(?u32, 2), snap.keptSlot());

    try std.testing.expectEqual(null, snap.take(&next, 6)); // another key
    try std.testing.expectEqual(null, snap.take(&history, 5)); // no token after the history
    try std.testing.expectEqual(null, snap.take(history[0..3], 5));
    try std.testing.expectEqual(null, snap.take(&.{ 1, 2, 3, 5, 9 }, 5));
    try std.testing.expectEqual(null, snap.take(&.{ 0, 2, 3, 4, 9 }, 5));

    // The misses changed nothing.
    const hit = snap.take(&next, 5).?;
    try std.testing.expectEqual(@as(u32, 2), hit.slot);
    try std.testing.expectEqual(@as(u32, 4), hit.point.token_pos);
    try std.testing.expectEqual(handle, hit.point.recurrent_handle);
    // One slot cannot serve two requests.
    try std.testing.expectEqual(null, snap.take(&next, 5));
    // The second turn made no copy. The first one is still right for the slot.
    try std.testing.expect(snap.release(2, true));
    try std.testing.expect(snap.take(&next, 5) != null);
}

test "quickcache.turn_snapshot: a second turn moves the restore point" {
    var snap = qc.TurnSnapshot.init(std.testing.allocator);
    defer snap.deinit();
    const first = try captureTurn(&snap, 0, 0, &.{ 1, 2 });
    try std.testing.expect(snap.release(0, true));
    try std.testing.expect(snap.take(&.{ 1, 2, 3, 4 }, 0) != null);
    const second = try captureTurn(&snap, 0, 0, &.{ 1, 2, 3 });
    try std.testing.expect(second != first);
    try std.testing.expect(snap.release(0, true));
    try std.testing.expectEqual(null, snap.take(&.{ 1, 2, 4 }, 0));
    try std.testing.expectEqual(@as(u32, 3), snap.take(&.{ 1, 2, 3, 5 }, 0).?.point.token_pos);
}

test "quickcache.turn_snapshot: every failure ends without a snapshot" {
    const a = std.testing.allocator;
    var snap = qc.TurnSnapshot.init(a);
    defer snap.deinit();
    const history = [_]u32{ 1, 2, 3 };
    const next = [_]u32{ 1, 2, 3, 4 };

    // Cancelled or failed.
    _ = try captureTurn(&snap, 0, 0, &history);
    try std.testing.expect(!snap.release(0, false));
    try std.testing.expectEqual(null, snap.take(&next, 0));

    // Cancelled after a hit, before a new copy.
    _ = try captureTurn(&snap, 0, 0, &history);
    try std.testing.expect(snap.release(0, true));
    try std.testing.expect(snap.take(&next, 0) != null);
    try std.testing.expect(!snap.release(0, false));
    try std.testing.expectEqual(null, snap.take(&next, 0));

    // The copy never finished.
    const open = try snap.beginCapture(0, 0, &history);
    try std.testing.expect(!snap.release(0, true));
    try std.testing.expectEqual(null, snap.take(&next, 0));
    try std.testing.expectError(qc.Error.InvalidState, snap.finishCapture(open));

    // A late report about an older copy.
    _ = try snap.beginCapture(0, 0, &history);
    try std.testing.expectError(qc.Error.StaleHandle, snap.finishCapture(open));
    try std.testing.expect(!snap.release(0, true));

    // A refused copy also ends the previous snapshot.
    _ = try captureTurn(&snap, 0, 0, &history);
    try std.testing.expect(snap.release(0, true));
    try std.testing.expectError(qc.Error.InvalidArgument, snap.beginCapture(0, 0, &.{}));
    try std.testing.expectEqual(null, snap.take(&next, 0));

    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var no_memory = qc.TurnSnapshot.init(failing.allocator());
    defer no_memory.deinit();
    try std.testing.expectError(qc.Error.OutOfMemory, no_memory.beginCapture(0, 0, &history));
    try std.testing.expect(!no_memory.release(0, true));
}

test "quickcache.turn_snapshot: two slots share the one copy" {
    var snap = qc.TurnSnapshot.init(std.testing.allocator);
    defer snap.deinit();
    _ = try captureTurn(&snap, 0, 0, &.{ 1, 2 });
    // The copy of slot 1 replaces the one of slot 0, which still runs.
    _ = try captureTurn(&snap, 1, 0, &.{ 7, 8 });
    try std.testing.expect(!snap.release(0, true));
    try std.testing.expect(snap.release(1, true));
    try std.testing.expectEqual(null, snap.take(&.{ 1, 2, 3 }, 0));
    // Another slot does not matter, the kept one does.
    snap.evict(0);
    try std.testing.expectEqual(@as(?u32, 1), snap.keptSlot());
    snap.evict(1);
    try std.testing.expectEqual(null, snap.take(&.{ 7, 8, 9 }, 0));
}

test "quickcache.turn_snapshot: trim returns the host bytes" {
    var snap = qc.TurnSnapshot.init(std.testing.allocator);
    defer snap.deinit();
    try std.testing.expectEqual(@as(usize, 0), snap.trim());
    _ = try captureTurn(&snap, 0, 0, &(@as([100]u32, @splat(1))));
    try std.testing.expect(snap.release(0, true));
    try std.testing.expectEqual(@as(usize, 400), snap.hostBytes());
    try std.testing.expectEqual(@as(usize, 400), snap.trim());
    try std.testing.expectEqual(@as(usize, 0), snap.hostBytes());
    try std.testing.expectEqual(null, snap.keptSlot());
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
    var handles: qc.StateHandles = .{};
    defer handles.deinit(std.testing.allocator);
    var cache = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
    defer cache.deinit();
    cache.state_handles = &handles;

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

    var handles: qc.StateHandles = .{};
    defer handles.deinit(std.testing.allocator);
    var hyb_with_ssm = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
    defer hyb_with_ssm.deinit();
    hyb_with_ssm.state_handles = &handles;
    _ = try hyb_with_ssm.insertPrefix(&p12, &.{ 10, 11, 12 });
    _ = try hyb_with_ssm.insertPrefixWithSsm(&unrelated, &.{20}, 77);
    const mh_with_ssm = hyb_with_ssm.matchPrefix(&p12, &out_b);

    try std.testing.expectEqual(@as(u32, 0), mh_alone.matched_tokens);
    try std.testing.expectEqual(mh_alone.matched_tokens, mh_with_ssm.matched_tokens);
}

fn expectReleased(ledger: *qc.Ledger, expected: []const u64) !void {
    var out: [8]u64 = undefined;
    const n = try ledger.takeReleasedStates(&out);
    std.mem.sort(u64, out[0..n], {}, std.sort.asc(u64));
    try std.testing.expectEqualSlices(u64, expected, out[0..n]);
}

fn hybridLedger() !qc.Ledger {
    return qc.Ledger.init(std.testing.allocator, .{ .max_slots = 4, .num_pages = 16, .page_size = 4, .bytes_per_page = 1024, .state_kinds = .hybrid });
}

const twelve = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };

fn sequenceOfTwelve(ledger: *qc.Ledger) !qc.SeqHandle {
    const seq = try ledger.open();
    try ledger.complete(try ledger.bind(1, &.{.{ .seq = seq, .append = 12, .tokens = &twelve }}, .{}), .ok);
    return seq;
}

test "quickcache.ledger: each way in which a sequence forgets a state handle gives it back" {
    var ledger = try hybridLedger();
    defer ledger.deinit();
    const first = try sequenceOfTwelve(&ledger);
    try ledger.recordRecurrentCheckpoint(first, 4, 1);
    try ledger.recordRecurrentCheckpoint(first, 12, 3);
    try ledger.recordRecurrentCheckpoint(first, 8, 2);
    try expectReleased(&ledger, &.{});

    // Another copy at the same position. The same one again changes nothing.
    try ledger.recordRecurrentCheckpoint(first, 12, 4);
    try ledger.recordRecurrentCheckpoint(first, 12, 4);
    try expectReleased(&ledger, &.{3});
    // A known handle at another position or in another sequence is refused, and so is one that waits here.
    const other = try sequenceOfTwelve(&ledger);
    try std.testing.expectError(error.DuplicateStateHandle, ledger.recordRecurrentCheckpoint(first, 8, 4));
    try std.testing.expectError(error.DuplicateStateHandle, ledger.recordRecurrentCheckpoint(other, 12, 4));
    _ = try ledger.rewind(first, 11);
    try std.testing.expectError(error.DuplicateStateHandle, ledger.recordRecurrentCheckpoint(other, 12, 4));
    try expectReleased(&ledger, &.{4});
    try ledger.recordRecurrentCheckpoint(other, 12, 4);

    // A restored request keeps the handle too, after the first request is gone.
    var pages: [2]u32 = undefined;
    _ = try ledger.end(first, 8, &pages);
    try expectReleased(&ledger, &.{ 1, 2 });
    const restored = try ledger.open();
    _ = try ledger.attachWholePrefix(restored, &pages, twelve[0..8], .{ .token_pos = 8, .state_handle = 5 });
    try expectReleased(&ledger, &.{});
    _ = try ledger.end(restored, 0, null);
    _ = try ledger.end(other, 0, null);
    try expectReleased(&ledger, &.{ 4, 5 });
    for (pages) |page| try ledger.releaseRadixPage(page);
}

test "quickcache.ledger: a state handle comes back when the step that can read it is done, and not after a fault" {
    for ([_]bool{ false, true }) |fault| {
        var ledger = try hybridLedger();
        defer ledger.deinit();
        const seq = try sequenceOfTwelve(&ledger);
        try ledger.recordRecurrentCheckpoint(seq, 12, 1);
        const step = try ledger.bind(1, &.{.{ .seq = seq, .append = 0 }}, .{});
        _ = try ledger.end(seq, 0, null);
        try expectReleased(&ledger, &.{});
        if (fault) try ledger.abandonFaulted() else try ledger.complete(step, .ok);
        try expectReleased(&ledger, if (fault) &.{} else &.{1});
    }
}

test "quickcache.radix_cache: each way in which the cache forgets a state handle gives it back" {
    var ledger = try hybridLedger();
    defer ledger.deinit();
    {
        var cache = try qc.RadixPrefixCache.initWithConfig(std.testing.allocator, 4, 1024, 0, .hybrid);
        defer cache.deinit();
        try std.testing.expectError(error.StateHandleUnsupported, cache.insertPrefixWithSsm(&twelve, &.{ 1, 2, 3 }, 1));
        try std.testing.expectEqual(@as(usize, 0), cache.cachedPageCount());
        cache.state_handles = &ledger.state_handles;

        _ = try cache.insertPrefixWithSsm(&twelve, &.{ 1, 2, 3 }, 1);
        _ = try cache.insertPrefixWithSsm(&twelve, &.{ 1, 2, 3 }, 1);
        _ = try cache.insertPrefix(&twelve, &.{ 1, 2, 3 });
        try expectReleased(&ledger, &.{});
        // A newer copy for the same prompt, then a split, which moves the handle with the end of the prompt.
        _ = try cache.insertPrefixWithSsm(&twelve, &.{ 1, 2, 3 }, 2);
        try expectReleased(&ledger, &.{1});
        _ = try cache.insertPrefixWithSsm(twelve[0..4], &.{1}, 3);
        try expectReleased(&ledger, &.{});
        // The last page goes, then the rest of that entry, then the first entry.
        _ = cache.trim(1024);
        try expectReleased(&ledger, &.{2});
        _ = cache.trim(1024);
        try expectReleased(&ledger, &.{});
        _ = cache.trim(1024);
        try expectReleased(&ledger, &.{3});
        _ = try cache.insertPrefixWithSsm(&twelve, &.{ 1, 2, 3 }, 4);
    }
    try expectReleased(&ledger, &.{4});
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

    // checkBindPool is read-only: rejects queue 0 and a pool with another page size, succeeds for queue 10 without mutating state.
    try std.testing.expectError(qc.Error.InvalidArgument, led.checkBindPool(0, 1024));
    try std.testing.expectError(qc.Error.InvalidConfig, led.checkBindPool(10, 1023));
    try std.testing.expectError(qc.Error.InvalidConfig, led.checkBindPool(10, 2048));
    try led.checkBindPool(10, 1024);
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
    try std.testing.expectError(qc.Error.WrongQueue, led.checkBindPool(20, 1024));
    try std.testing.expectError(qc.Error.InvalidState, led.bindPool(10, 102));
    try std.testing.expectError(qc.Error.InvalidState, led.checkBindPool(10, 1024));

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
    try std.testing.expectError(qc.Error.InvalidState, led2.checkBindPool(10, 1024));
    try std.testing.expectError(qc.Error.InvalidState, led2.bindPool(10, 201));

    try led.close();
}

test "kv ledger P07/P08: close refuses active lease, closed ledger refuses ops, idempotent complete" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const toks = [_]i32{ 10, 11, 12, 13 };
    const lid = try ledger.bind(1, &.{.{ .seq = h, .append = 4, .tokens = &toks }}, .{});
    try std.testing.expectEqual(@as(u32, 1), ledger.activeLeaseCount());
    // P08: close refuses while any lease is open.
    try std.testing.expectError(kv.Error.ActiveLease, ledger.close());

    // Invalid/unknown lease tokens rejected, and lease-id exhaustion (`maxInt(u64)`) refuses bind without mutating state.
    try std.testing.expect(lid.isValid());
    try std.testing.expectError(kv.Error.InvalidLease, ledger.complete(kv.LeaseToken.invalid, .ok));
    try std.testing.expectError(kv.Error.InvalidLease, ledger.complete(.{ .id = lid.id + 1 }, .ok));
    {
        var exh = try kv.Ledger.init(std.testing.allocator, .{ .max_slots = 1, .num_pages = 2, .page_size = 4, .bytes_per_page = 4096, .state_kinds = .attention_only });
        defer exh.deinit();
        const hx = try exh.open();
        try exh.setNextLeaseIdForTest(std.math.maxInt(kv.LeaseId));
        try std.testing.expectError(kv.Error.InvalidLease, exh.bind(1, &.{.{ .seq = hx, .append = 4, .tokens = &toks }}, .{}));
        try std.testing.expectEqual(@as(u32, 2), exh.stats().free_pages);
        try std.testing.expectEqual(@as(u32, 0), try exh.seqPendingLen(hx));
        _ = try exh.end(hx, 0, null);
    }

    // Complete once, then verify idempotency on second complete.
    try ledger.complete(lid, .ok);
    try ledger.complete(lid, .ok);
    try ledger.complete(lid, .failed);
    try std.testing.expectEqual(@as(u32, 0), ledger.activeLeaseCount());
    try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h));

    // Keep h live and h_empty open, close the ledger, and verify closed ledger refuses all mutating ops.
    const h_empty = try ledger.open();
    var donated: [1]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 1), try ledger.retainCommittedPages(h, 4, &donated));
    try ledger.close();
    try std.testing.expectError(kv.Error.InvalidState, ledger.open());
    try std.testing.expectError(kv.Error.InvalidState, ledger.bind(1, &.{.{ .seq = h }}, .{}));
    try std.testing.expectError(kv.Error.InvalidState, ledger.planBind(&.{.{ .seq = h }}, .{}, null));
    try std.testing.expectError(kv.Error.InvalidState, ledger.rewind(h, 0));
    try std.testing.expectError(kv.Error.InvalidState, ledger.attachPrefix(h_empty, &donated, &toks));
    try std.testing.expectError(kv.Error.InvalidState, ledger.retainCommittedPages(h, 4, &donated));
    try std.testing.expectError(kv.Error.InvalidState, ledger.retainRadixPage(donated[0]));
    try ledger.releaseRadixPage(donated[0]);
    _ = try ledger.end(h, 0, null);
    _ = try ledger.end(h_empty, 0, null);
}

test "kv ledger P11/B08: SeqHandle generation rejects stale reuse and retires at maxInt(u32) (immediate and via ending)" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    const h1 = try ledger.open();
    const h_other = try ledger.open();
    try std.testing.expectEqual(@as(u32, 0), h1.slot);
    try std.testing.expectEqual(@as(u32, 1), h1.generation);
    try std.testing.expect(h1.isValid());
    try std.testing.expect(kv.SeqHandle.eql(h1, kv.SeqHandle.fromU64(h1.toU64())));
    try std.testing.expectError(kv.Error.PoolExhausted, ledger.open());

    const end1 = try ledger.end(h1, 0, null);
    try std.testing.expect(end1.finalized);
    // Old handle is permanently stale while free and after slot reuse.
    try std.testing.expectError(kv.Error.StaleHandle, ledger.seqLen(h1));
    try std.testing.expectError(kv.Error.StaleHandle, ledger.bind(1, &.{.{ .seq = h1 }}, .{}));

    const h2 = try ledger.open();
    try std.testing.expectEqual(@as(u32, 0), h2.slot);
    try std.testing.expectEqual(@as(u32, 2), h2.generation);
    try std.testing.expectError(kv.Error.StaleHandle, ledger.seqLen(h1));
    try std.testing.expectError(kv.Error.StaleHandle, ledger.end(h1, 0, null));

    // Case A: Generation maxInt(u32) immediate retirement on end().
    const h_max = try ledger.setSlotGenerationForTest(h2, std.math.maxInt(u32));
    const end_max = try ledger.end(h_max, 0, null);
    try std.testing.expect(end_max.finalized);
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().retired_slots);
    try std.testing.expectError(kv.Error.PoolExhausted, ledger.open());
    try std.testing.expectError(kv.Error.StaleHandle, ledger.seqLen(h_max));

    // Case B: Generation maxInt(u32) retirement when the LAST open lease completes in `.ending`.
    const h_end_max = try ledger.setSlotGenerationForTest(h_other, std.math.maxInt(u32));
    const t2 = [_]i32{ 5, 6 };
    const lid = try ledger.bind(1, &.{.{ .seq = h_end_max, .append = 2, .tokens = &t2 }}, .{});
    const end_pending = try ledger.end(h_end_max, 0, null);
    try std.testing.expect(!end_pending.finalized);
    try std.testing.expectEqual(kv.SeqState.ending, try ledger.seqState(h_end_max));
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().retired_slots);
    // Double end while already `.ending` is rejected.
    try std.testing.expectError(kv.Error.InvalidState, ledger.end(h_end_max, 0, null));
    try ledger.complete(lid, .ok);
    try std.testing.expectEqual(@as(u32, 2), ledger.stats().retired_slots);
    try std.testing.expectError(kv.Error.PoolExhausted, ledger.open());
    try std.testing.expectError(kv.Error.StaleHandle, ledger.seqState(h_end_max));
}

test "kv ledger S03/S04/C02: auto-bind queue affinity, pipelined pending-len reads, completion-only len advance" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    // queue_id == 0 is refused by both bindQueue and bind WITHOUT locking the queue;
    // then the first valid bind(0xAAA1) locks the ledger to 0xAAA1 and refuses any different queue.
    const h1 = try ledger.open();
    const t1 = [_]i32{ 1, 2, 3, 4 };
    try std.testing.expectError(kv.Error.InvalidArgument, ledger.bindQueue(0));
    try std.testing.expectError(kv.Error.InvalidArgument, ledger.bind(0, &.{.{ .seq = h1, .append = 4, .tokens = &t1 }}, .{}));
    const l1 = try ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 4, .tokens = &t1 }}, .{});
    try std.testing.expectError(kv.Error.WrongQueue, ledger.bindQueue(0xBBB2));
    try std.testing.expectError(kv.Error.WrongQueue, ledger.bind(0xBBB2, &.{.{ .seq = h1 }}, .{}));
    try std.testing.expectError(kv.Error.InvalidArgument, ledger.bind(0, &.{.{ .seq = h1 }}, .{}));
    try ledger.bindQueue(0xAAA1); // idempotent on the auto-bound queue

    // Committed len is still 0 until completion; pending_len is 4.
    try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h1));
    try std.testing.expectEqual(@as(u32, 4), try ledger.seqPendingLen(h1));
    const v1 = ledger.leaseView(l1.id).?;
    try std.testing.expectEqualSlices(i32, &.{4}, v1.seq_lens);
    try std.testing.expectEqual(@as(usize, 4), v1.slot_mapping.len);

    // Second lease on the SAME sequence before l1 completes reads len (0) + earlier pending writes (4) = 4 (read-only)
    // and appends at start_pos=4 (effective_len=6).
    const l1_ro = try ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 0 }}, .{});
    const v1_ro = ledger.leaseView(l1_ro.id).?;
    try std.testing.expectEqualSlices(i32, &.{4}, v1_ro.seq_lens);
    try std.testing.expectEqual(@as(u32, 4), v1_ro.entries[0].start_pos);

    // Area 6 ruling (Rev 2.8 §4.2): writing bind (append > 0) is refused with `ActiveLease` while
    // any tail lease on `h1` is non-terminal (`l1` or `l1_ro`), then succeeds once terminal.
    const t1_more = [_]i32{ 5, 6 };
    try std.testing.expectError(kv.Error.ActiveLease, ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 2, .tokens = &t1_more }}, .{}));

    try ledger.complete(l1, .ok);
    try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h1));
    // Still refused while read-only tail lease `l1_ro` is non-terminal.
    try std.testing.expectError(kv.Error.ActiveLease, ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 2, .tokens = &t1_more }}, .{}));
    try ledger.complete(l1_ro, .ok);

    const l1_next = try ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 2, .tokens = &t1_more }}, .{});
    const v1_next = ledger.leaseView(l1_next.id).?;
    try std.testing.expectEqualSlices(i32, &.{6}, v1_next.seq_lens);
    try std.testing.expectEqual(@as(u32, 4), v1_next.entries[0].start_pos);
    try ledger.complete(l1_next, .ok);
    try std.testing.expectEqual(@as(u32, 6), try ledger.seqLen(h1));
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4, 5, 6 }, try ledger.seqTokens(h1));

    // S04/C02: freeing h1's pages and opening h2 starts h2 at ledger len=0 (cannot read h1's tokens).
    const p0 = (try ledger.seqPages(h1))[0];
    _ = try ledger.end(h1, 0, null);
    const h2 = try ledger.open();
    try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h2));
    const l2 = try ledger.bind(0xAAA1, &.{.{ .seq = h2, .append = 0 }}, .{});
    const v2 = ledger.leaseView(l2.id).?;
    try std.testing.expectEqualSlices(i32, &.{0}, v2.seq_lens);
    try std.testing.expectEqual(@as(usize, 0), v2.block_tables.len);
    try ledger.complete(l2, .ok);

    // Next append on h2 reuses physical memory cleanly and only exposes h2's 1 newly written token.
    const t2 = [_]i32{99};
    const l3 = try ledger.bind(0xAAA1, &.{.{ .seq = h2, .append = 1, .tokens = &t2 }}, .{});
    const v3 = ledger.leaseView(l3.id).?;
    try std.testing.expect(v3.block_tables[0] >= 0);
    _ = p0;
    try std.testing.expectEqualSlices(i32, &.{1}, v3.seq_lens);
    try ledger.complete(l3, .ok);
    _ = try ledger.end(h2, 0, null);
}

test "kv ledger S05: rewind is shrink-only, releases tail pages, refuses open lease" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const toks = [_]i32{ 10, 20, 30, 40, 50, 60 };
    const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 6, .tokens = &toks }}, .{});
    // Cannot rewind while a lease is open.
    try std.testing.expectError(kv.Error.ActiveLease, ledger.rewind(h, 0));
    try ledger.complete(l1, .ok);
    try std.testing.expectEqual(@as(u32, 6), try ledger.seqLen(h));
    try std.testing.expectEqual(@as(usize, 2), (try ledger.seqPages(h)).len);

    // Growing via rewind is refused (S05).
    try std.testing.expectError(kv.Error.InvalidRewind, ledger.rewind(h, 7));

    // Speculative reject rewind 6 -> 3 drops trailing page 1 cleanly.
    const rw = try ledger.rewind(h, 3);
    try std.testing.expectEqual(@as(u32, 3), rw.new_len);
    try std.testing.expectEqual(@as(u32, 3), rw.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rw.freed_pages);
    try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(h));
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30 }, try ledger.seqTokens(h));
    try std.testing.expectEqual(@as(usize, 1), (try ledger.seqPages(h)).len);
    _ = try ledger.end(h, 0, null);
}

test "kv ledger S09: lease owns independent table memory across interleaved steps" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 16,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    const ha = try ledger.open();
    const hb = try ledger.open();
    const ta = [_]i32{ 1, 2, 3, 4, 5 };
    const tb = [_]i32{ 10, 20 };

    const la = try ledger.bind(1, &.{.{ .seq = ha, .append = 5, .tokens = &ta }}, .{});
    const lb = try ledger.bind(1, &.{.{ .seq = hb, .append = 2, .tokens = &tb }}, .{});

    const va = ledger.leaseView(la.id).?;
    const vb = ledger.leaseView(lb.id).?;
    try std.testing.expect(va.block_tables.ptr != vb.block_tables.ptr);
    try std.testing.expect(va.slot_mapping.ptr != vb.slot_mapping.ptr);
    try std.testing.expect(va.seq_lens.ptr != vb.seq_lens.ptr);
    try std.testing.expectEqual(@as(u32, 2), va.max_pages);
    try std.testing.expectEqual(@as(u32, 1), vb.max_pages);

    // Completing la early leaves lb's tables untouched and valid.
    try ledger.complete(la, .ok);
    const vb_after = ledger.leaseView(lb.id).?;
    try std.testing.expectEqualSlices(i32, &.{2}, vb_after.seq_lens);
    try std.testing.expectEqual(@as(usize, 2), vb_after.slot_mapping.len);
    try ledger.complete(lb, .ok);
    _ = try ledger.end(ha, 0, null);
    _ = try ledger.end(hb, 0, null);
}

test "kv ledger C01: contiguous_mode caps sequences to one page and pins until complete" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 2,
        .page_size = 8,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
        .contiguous_mode = true,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const t5 = [_]i32{ 1, 2, 3, 4, 5 };
    const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 5, .tokens = &t5 }}, .{});
    const pid = (try ledger.seqPages(h))[0];
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(pid));

    // Area 6 Rule 1: a second writing bind while `l1` is non-terminal is refused with ActiveLease.
    const t4 = [_]i32{ 6, 7, 8, 9 };
    try std.testing.expectError(kv.Error.ActiveLease, ledger.bind(1, &.{.{ .seq = h, .append = 4, .tokens = &t4 }}, .{}));

    try ledger.complete(l1, .ok);
    try std.testing.expectEqual(@as(u32, 0), try ledger.pagePins(pid));

    // Appending 4 more exceeds contiguous capacity 8 -> refused without mutating state.
    try std.testing.expectError(kv.Error.SequenceTooLong, ledger.bind(1, &.{.{ .seq = h, .append = 4, .tokens = &t4 }}, .{}));

    // Appending 3 more fits capacity 8 in the same single page.
    const t3 = [_]i32{ 6, 7, 8 };
    const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 3, .tokens = &t3 }}, .{});
    try std.testing.expectEqual(@as(usize, 1), (try ledger.seqPages(h)).len);
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(pid));

    try ledger.complete(l2, .ok);
    try std.testing.expectEqual(@as(u32, 0), try ledger.pagePins(pid));
    try std.testing.expectEqual(@as(u32, 8), try ledger.seqLen(h));
    _ = try ledger.end(h, 0, null);
}

test "kv ledger E02/B05: copy-on-write on shared page preserves peer/radix page and rolls back cleanly on cancel" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    // Seed 2 full committed pages [0..8) and donate them to radix.
    const ha = try ledger.open();
    const prompt = [_]i32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    const la = try ledger.bind(1, &.{.{ .seq = ha, .append = 8, .tokens = &prompt }}, .{});
    try ledger.complete(la, .ok);
    var donated: [2]u32 = undefined;
    const end_a = try ledger.end(ha, 8, &donated);
    try std.testing.expectEqual(@as(u32, 2), end_a.donated_pages);
    try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(donated[1]));

    // B attaches full prefix (E02) and rewinds to 7 (last token inside shared page 1), or B05 mid-page rewind to 6.
    const hb = try ledger.open();
    const attached = try ledger.attachPrefix(hb, &donated, &prompt);
    try std.testing.expectEqual(@as(u32, 8), attached);
    try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(donated[1]));

    _ = try ledger.rewind(hb, 6);
    // Page 1 is still shared with radix (refs == 2) until B actually writes into it.
    try std.testing.expectEqual(donated[1], (try ledger.seqPages(hb))[1]);
    try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(donated[1]));

    // Bind 2 new tokens on B -> MUST copy-on-write donated[1] (copy_tokens == 2) to a fresh private page!
    const new_toks = [_]i32{ 77, 88 };
    const lb_cancel = try ledger.bind(1, &.{.{ .seq = hb, .append = 2, .tokens = &new_toks }}, .{});
    const vc = ledger.leaseView(lb_cancel.id).?;
    try std.testing.expectEqual(@as(usize, 1), vc.cow_copies.len);
    try std.testing.expectEqual(donated[1], vc.cow_copies[0].src_page);
    const dst_cancel = vc.cow_copies[0].dst_page;
    try std.testing.expect(dst_cancel != donated[1]);
    try std.testing.expectEqual(@as(u32, 2), vc.cow_copies[0].copy_tokens);
    // Both src and dst are pinned; radix page retains its original committed tokens!
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(donated[1]));
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(dst_cancel));
    try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(donated[1]));
    try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(dst_cancel));
    try std.testing.expectEqualSlices(i32, &.{ 14, 15, 16, 17 }, ledger.pageCommittedTokens(donated[1]).?);

    // Cancelling the unsubmitted trailing step restores shared page donated[1] and frees dst_cancel!
    try ledger.complete(lb_cancel, .cancelled);
    try std.testing.expectEqual(donated[1], (try ledger.seqPages(hb))[1]);
    try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(donated[1]));
    try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(dst_cancel));
    try std.testing.expectEqual(@as(u32, 6), try ledger.seqLen(hb));

    // Re-bind and complete OK -> B now owns private page dst_ok with updated tokens, while radix page is untouched!
    const lb_ok = try ledger.bind(1, &.{.{ .seq = hb, .append = 2, .tokens = &new_toks }}, .{});
    const vok = ledger.leaseView(lb_ok.id).?;
    try std.testing.expectEqual(@as(usize, 1), vok.cow_copies.len);
    const dst_ok = vok.cow_copies[0].dst_page;
    try ledger.complete(lb_ok, .ok);
    try std.testing.expectEqual(dst_ok, (try ledger.seqPages(hb))[1]);
    try std.testing.expectEqualSlices(i32, &.{ 10, 11, 12, 13, 14, 15, 77, 88 }, try ledger.seqTokens(hb));
    try std.testing.expectEqualSlices(i32, &.{ 14, 15, 16, 17 }, ledger.pageCommittedTokens(donated[1]).?);

    _ = try ledger.end(hb, 0, null);
    for (donated) |pid| try ledger.releaseRadixPage(pid);
    try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);

    // Same-batch dual-COW: A and B are the ONLY two holders of shared page P (refs == 2 after radix release);
    // both rewind mid-page and bind in ONE batch -> BOTH must COW off P into distinct dst pages,
    // P enters draining while pinned, cancel restores P.refs == 2, and ok recycles P cleanly!
    {
        const h_seed = try ledger.open();
        const t4 = [_]i32{ 1, 2, 3, 4 };
        const l_seed = try ledger.bind(1, &.{.{ .seq = h_seed, .append = 4, .tokens = &t4 }}, .{});
        try ledger.complete(l_seed, .ok);
        var shared: [1]u32 = undefined;
        _ = try ledger.end(h_seed, 4, &shared);
        const p = shared[0];

        const sa = try ledger.open();
        const sb = try ledger.open();
        try std.testing.expectEqual(@as(u32, 4), try ledger.attachPrefix(sa, &shared, &t4));
        try std.testing.expectEqual(@as(u32, 4), try ledger.attachPrefix(sb, &shared, &t4));
        try ledger.releaseRadixPage(p); // Now ONLY sa and sb hold p (refs == 2)
        try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(p));
        _ = try ledger.rewind(sa, 2);
        _ = try ledger.rewind(sb, 2);

        const ta = [_]i32{ 101, 102 };
        const tb = [_]i32{ 201, 202 };
        const l_cancel = try ledger.bind(1, &.{
            .{ .seq = sa, .append = 2, .tokens = &ta },
            .{ .seq = sb, .append = 2, .tokens = &tb },
        }, .{});
        const vc2 = ledger.leaseView(l_cancel.id).?;
        try std.testing.expectEqual(@as(usize, 2), vc2.cow_copies.len);
        try std.testing.expectEqual(p, vc2.cow_copies[0].src_page);
        try std.testing.expectEqual(p, vc2.cow_copies[1].src_page);
        try std.testing.expect(vc2.cow_copies[0].dst_page != p);
        try std.testing.expect(vc2.cow_copies[1].dst_page != p);
        try std.testing.expect(vc2.cow_copies[0].dst_page != vc2.cow_copies[1].dst_page);
        try std.testing.expectEqual(@as(u32, 2), vc2.cow_copies[0].copy_tokens);
        try std.testing.expectEqual(@as(u32, 2), vc2.cow_copies[1].copy_tokens);
        try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(p));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(p));

        // Cancel restores p back to .held with refs == 2 and recycles both dst pages.
        try ledger.complete(l_cancel, .cancelled);
        try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(p));
        try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(p));
        try std.testing.expectEqual(p, (try ledger.seqPages(sa))[0]);
        try std.testing.expectEqual(p, (try ledger.seqPages(sb))[0]);

        // Re-bind and complete OK -> both sequences have distinct private pages and p is recycled free.
        const l_ok = try ledger.bind(1, &.{
            .{ .seq = sa, .append = 2, .tokens = &ta },
            .{ .seq = sb, .append = 2, .tokens = &tb },
        }, .{});
        try ledger.complete(l_ok, .ok);
        try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(p));
        try std.testing.expect((try ledger.seqPages(sa))[0] != (try ledger.seqPages(sb))[0]);
        try std.testing.expectEqualSlices(i32, &.{ 1, 2, 101, 102 }, try ledger.seqTokens(sa));
        try std.testing.expectEqualSlices(i32, &.{ 1, 2, 201, 202 }, try ledger.seqTokens(sb));
        _ = try ledger.end(sa, 0, null);
        _ = try ledger.end(sb, 0, null);
        try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
    }

    // Explicit `draining -> held` undo: radix evicts `src` while B's COW lease is open (`src` becomes `.draining`
    // with refs==0, pins==1), then B's trailing lease is `.cancelled` -> `src` returns `.draining -> .held`!
    {
        const hs = try ledger.open();
        const t4 = [_]i32{ 21, 22, 23, 24 };
        const ls = try ledger.bind(1, &.{.{ .seq = hs, .append = 4, .tokens = &t4 }}, .{});
        try ledger.complete(ls, .ok);
        var rp: [1]u32 = undefined;
        _ = try ledger.end(hs, 4, &rp);
        const src = rp[0];

        const hb2 = try ledger.open();
        try std.testing.expectEqual(@as(u32, 4), try ledger.attachPrefix(hb2, &rp, &t4));
        _ = try ledger.rewind(hb2, 2);
        const t_add = [_]i32{ 91, 92 };
        const lb2 = try ledger.bind(1, &.{.{ .seq = hb2, .append = 2, .tokens = &t_add }}, .{});
        const dst = ledger.leaseView(lb2.id).?.cow_copies[0].dst_page;
        // Radix releases its ref on `src` while lb2 pins `src` -> `src` transitions `held -> draining`!
        try ledger.releaseRadixPage(src);
        try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(src));
        try std.testing.expectEqual(@as(u32, 0), try ledger.pageRefs(src));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(src));
        try std.testing.expectEqual(@as(u32, 1), ledger.stats().draining_pages);

        // Trailing `.cancelled` executes cow_undo: `src` moves `draining -> held` (refs==1, pins==0) and `dst` frees!
        try ledger.complete(lb2, .cancelled);
        try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(src));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(src));
        try std.testing.expectEqual(@as(u32, 0), try ledger.pagePins(src));
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().draining_pages);
        try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(dst));
        try std.testing.expectEqual(src, (try ledger.seqPages(hb2))[0]);
        _ = try ledger.end(hb2, 0, null);
        try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
    }
}

test "kv ledger E07/B03: end(keep_len) donates only full committed pages under min(keep_len,len) and attachPrefix verifies tokens" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    // B03: Sequence has 7 committed tokens (1 full page + 3 tokens in partial page 1).
    // Even if caller passes keep_len=8 (e.g., counting an unfed sampled token), only 1 full page (4 tokens) is donated!
    const h1 = try ledger.open();
    const toks7 = [_]i32{ 1, 2, 3, 4, 5, 6, 7 };
    const l1 = try ledger.bind(1, &.{.{ .seq = h1, .append = 7, .tokens = &toks7 }}, .{});
    try ledger.complete(l1, .ok);
    var donated1: [2]u32 = undefined;
    const end1 = try ledger.end(h1, 8, &donated1);
    try std.testing.expectEqual(@as(u32, 1), end1.donated_pages);
    try std.testing.expectEqual(@as(u32, 4), end1.donated_tokens);
    try ledger.releaseRadixPage(donated1[0]);

    // E07: Turn 1 wrote 8 tokens (2 full pages), including accepted drafts [5,6,7,8] after EOS at token 5.
    // Even if turn 1 donates both pages (keep_len=8), turn 2 with diverging token 6 reuses ONLY page 0 (4 tokens)!
    const h2 = try ledger.open();
    const turn1 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const l2 = try ledger.bind(1, &.{.{ .seq = h2, .append = 8, .tokens = &turn1 }}, .{});
    try ledger.complete(l2, .ok);
    var donated2: [2]u32 = undefined;
    const end2 = try ledger.end(h2, 8, &donated2);
    try std.testing.expectEqual(@as(u32, 2), end2.donated_pages);

    const h3 = try ledger.open();
    const turn2 = [_]i32{ 1, 2, 3, 4, 5, 999, 7, 8 };
    const matched = try ledger.attachPrefix(h3, &donated2, &turn2);
    try std.testing.expectEqual(@as(u32, 4), matched);
    try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h3));
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4 }, try ledger.seqTokens(h3));

    _ = try ledger.end(h3, 0, null);
    for (donated2) |pid| try ledger.releaseRadixPage(pid);
    try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
}

test "kv ledger B02/B07/B10/B11: bind allocates pre-execute, cancel mid-step drains until unpin, radix refs stay live" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 4,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    // B02: Pages are allocated at bind time BEFORE execution.
    const h = try ledger.open();
    try std.testing.expectEqual(@as(u32, 4), ledger.stats().free_pages);
    const t4 = [_]i32{ 1, 2, 3, 4 };
    const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 4, .tokens = &t4 }}, .{});
    try std.testing.expectEqual(@as(u32, 3), ledger.stats().free_pages);
    const p0 = (try ledger.seqPages(h))[0];
    try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(p0));
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(p0));

    // B07: Cancel (end with keep_len=0) while l1 is in flight -> seq enters ending, p0 enters draining (not free!).
    // Cannot donate while open lease exists.
    var dummy: [1]u32 = undefined;
    try std.testing.expectError(kv.Error.ActiveLease, ledger.end(h, 4, &dummy));
    const end_res = try ledger.end(h, 0, null);
    try std.testing.expect(!end_res.finalized);
    try std.testing.expectEqual(kv.SeqState.ending, try ledger.seqState(h));
    try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(p0));
    try std.testing.expectEqual(@as(u32, 3), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().draining_pages);
    // New bind on ending handle is refused.
    try std.testing.expectError(kv.Error.InvalidState, ledger.bind(1, &.{.{ .seq = h }}, .{}));

    // Completing l1 drops pin -> p0 returns to free_pages AND slot transitions ending -> free with bumped gen!
    try ledger.complete(l1, .ok);
    try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(p0));
    try std.testing.expectEqual(@as(u32, 4), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().draining_pages);
    try std.testing.expectError(kv.Error.StaleHandle, ledger.seqState(h));

    // B11: Radix cannot retain a free or uncommitted page; valid radix refs keep pages alive across sequence end.
    try std.testing.expectError(kv.Error.InvalidPage, ledger.retainRadixPage(p0));
    const h2 = try ledger.open();
    const l2 = try ledger.bind(1, &.{.{ .seq = h2, .append = 4, .tokens = &t4 }}, .{});
    try ledger.complete(l2, .ok);
    var rpages: [1]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 1), try ledger.retainCommittedPages(h2, 4, &rpages));
    try ledger.retainRadixPage(rpages[0]);
    try std.testing.expectEqual(@as(u32, 2), try ledger.pageRadixRefs(rpages[0]));
    _ = try ledger.end(h2, 0, null);
    try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(rpages[0]));
    try ledger.releaseRadixPage(rpages[0]);
    try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(rpages[0]));
    try ledger.releaseRadixPage(rpages[0]);
    try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(rpages[0]));
}

test "kv ledger D02: out-of-order completion advances len strictly in bind order and failed writer poisons sequence" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    // Case 1: Area 6 Rule 1 refuses overlapping writer (`Error.ActiveLease`); read-only `l2`
    // completing OK before writer `l1` fails keeps len at 0 and poisons sequence to `.failed`.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 1, 2 };
        const t2 = [_]i32{ 3, 4 };
        const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        try std.testing.expectError(kv.Error.ActiveLease, ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{}));
        const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 0 }}, .{});

        try ledger.complete(l2, .ok);
        // l1 is still open at head -> len MUST remain 0.
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));

        try ledger.complete(l1, .failed);
        try std.testing.expectEqual(kv.SeqState.failed, try ledger.seqState(h));
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));
        try std.testing.expectEqual(@as(usize, 0), (try ledger.seqTokens(h)).len);
        // Failed sequence refuses further binds and refuses prefix donation (keep_len > 0); end(h, 0, null) succeeds.
        try std.testing.expectError(kv.Error.InvalidState, ledger.bind(1, &.{.{ .seq = h }}, .{}));
        var dummy: [1]u32 = undefined;
        try std.testing.expectError(kv.Error.InvalidState, ledger.end(h, 4, &dummy));
        const er = try ledger.end(h, 0, null);
        try std.testing.expectEqual(@as(u32, 0), er.donated_pages);
        try std.testing.expect(er.finalized);
    }

    // Case 2: trailing reader `l2` completes OK before writer `l1` completes OK -> len advances
    // only once `l1` completes, then next writer `l3` is admitted and advances len cleanly.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 10, 20 };
        const t2 = [_]i32{ 30, 40 };
        const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 0 }}, .{});

        try ledger.complete(l2, .ok);
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));
        try ledger.complete(l1, .ok);
        try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(h));
        const l3 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{});
        try ledger.complete(l3, .ok);
        try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h));
        try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40 }, try ledger.seqTokens(h));
        _ = try ledger.end(h, 0, null);
    }

    // Case 3: `.cancelled` on a NON-TAIL writing lease poisons the sequence to `.failed` so later lease adds nothing.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 1, 2 };
        const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 0 }}, .{});

        try ledger.complete(l1, .cancelled);
        try std.testing.expectEqual(kv.SeqState.failed, try ledger.seqState(h));
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));
        try ledger.complete(l2, .ok);
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));
        _ = try ledger.end(h, 0, null);
    }

    // Case 4: `.failed` READ-ONLY lease (`append == 0`) leaves the sequence `.live`.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 7, 8 };
        const lw = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        try ledger.complete(lw, .ok);
        const lro = try ledger.bind(1, &.{.{ .seq = h, .append = 0 }}, .{});
        try ledger.complete(lro, .failed);
        try std.testing.expectEqual(kv.SeqState.live, try ledger.seqState(h));
        try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(h));
        // Sequence remains usable for subsequent writes.
        const t2 = [_]i32{ 9, 10 };
        const lw2 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{});
        try ledger.complete(lw2, .ok);
        try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h));
        _ = try ledger.end(h, 0, null);
    }
}

test "kv ledger T01: owner-thread check enforced on all mutations and owner-gated handoff" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const t2 = [_]i32{ 1, 2 };
    const lid = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{});

    // Rogue thread gets WrongThread on EVERY mutating operation AND cannot steal ownership via claim/release.
    const RogueCtx = struct {
        ledger: *kv.Ledger,
        h: kv.SeqHandle,
        lid: kv.LeaseToken,
        observed_live: u32 = 0,
        open_err: ?kv.Error = null,
        bind_err: ?kv.Error = null,
        complete_err: ?kv.Error = null,
        end_err: ?kv.Error = null,
        rewind_err: ?kv.Error = null,
        release_err: ?kv.Error = null,
        claim_err: ?kv.Error = null,
        fn run(c: *@This()) void {
            c.observed_live = c.ledger.statsAtomic().live_slots;
            if (c.ledger.open()) |_| {} else |e| c.open_err = e;
            if (c.ledger.bind(1, &.{.{ .seq = c.h }}, .{})) |_| {} else |e| c.bind_err = e;
            if (c.ledger.complete(c.lid, .ok)) {} else |e| c.complete_err = e;
            if (c.ledger.end(c.h, 0, null)) |_| {} else |e| c.end_err = e;
            if (c.ledger.rewind(c.h, 0)) |_| {} else |e| c.rewind_err = e;
            if (c.ledger.releaseOwnerForHandoff()) {} else |e| c.release_err = e;
            if (c.ledger.claimOwnerThread()) {} else |e| c.claim_err = e;
        }
    };
    var rctx: RogueCtx = .{ .ledger = &ledger, .h = h, .lid = lid };
    const thr1 = try std.Thread.spawn(.{}, RogueCtx.run, .{&rctx});
    thr1.join();

    try std.testing.expectEqual(@as(u32, 1), rctx.observed_live);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.open_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.bind_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.complete_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.end_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.rewind_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.release_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.claim_err.?);

    // Owner cannot hand off while a lease is active.
    try std.testing.expectError(kv.Error.ActiveLease, ledger.releaseOwnerForHandoff());
    try ledger.complete(lid, .ok);
    // Rogue still cannot steal even with 0 active leases!
    const StealCtx = struct {
        ledger: *kv.Ledger,
        err: ?kv.Error = null,
        fn run(c: *@This()) void {
            if (c.ledger.claimOwnerThread()) {} else |e| c.err = e;
        }
    };
    var sctx: StealCtx = .{ .ledger = &ledger };
    const thr2 = try std.Thread.spawn(.{}, StealCtx.run, .{&sctx});
    thr2.join();
    try std.testing.expectEqual(kv.Error.WrongThread, sctx.err.?);

    // Owner explicitly releases for handoff -> worker thread claims -> worker mutates -> original thread is rejected.
    try ledger.releaseOwnerForHandoff();
    try std.testing.expectError(kv.Error.WrongThread, ledger.open());
    const WorkerCtx = struct {
        ledger: *kv.Ledger,
        h: kv.SeqHandle,
        ok: bool = false,
        fn run(c: *@This()) void {
            c.ledger.claimOwnerThread() catch return;
            _ = c.ledger.rewind(c.h, 1) catch return;
            _ = c.ledger.end(c.h, 0, null) catch return;
            c.ledger.releaseOwnerForHandoff() catch return;
            c.ok = true;
        }
    };
    var wctx: WorkerCtx = .{ .ledger = &ledger, .h = h };
    const thr3 = try std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx});
    thr3.join();
    try std.testing.expect(wctx.ok);
    try ledger.claimOwnerThread();
}

test "kv ledger attachPrefix refusals: draining, uncommitted, duplicate, non-empty seq, contiguous >1 page" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    // 1. Page without committed tokens (live uncommitted page) rejected.
    const h_uncomm = try ledger.open();
    const t4 = [_]i32{ 1, 2, 3, 4 };
    const l_uncomm = try ledger.bind(1, &.{.{ .seq = h_uncomm, .append = 4, .tokens = &t4 }}, .{});
    const p_uncomm = (try ledger.seqPages(h_uncomm))[0];
    const h_dst = try ledger.open();
    try std.testing.expectError(kv.Error.InvalidPage, ledger.attachPrefix(h_dst, &.{p_uncomm}, &t4));

    // 2. Draining page rejected.
    _ = try ledger.end(h_uncomm, 0, null);
    try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(p_uncomm));
    try std.testing.expectError(kv.Error.InvalidPage, ledger.attachPrefix(h_dst, &.{p_uncomm}, &t4));
    try ledger.complete(l_uncomm, .ok);

    // Seed a valid donated page.
    const h_src = try ledger.open();
    const l_src = try ledger.bind(1, &.{.{ .seq = h_src, .append = 4, .tokens = &t4 }}, .{});
    try ledger.complete(l_src, .ok);
    var donated: [1]u32 = undefined;
    _ = try ledger.end(h_src, 4, &donated);
    const p_ok = donated[0];

    // 3. Duplicate physical page in page_ids rejected.
    const t8 = [_]i32{ 1, 2, 3, 4, 1, 2, 3, 4 };
    try std.testing.expectError(kv.Error.InvalidPage, ledger.attachPrefix(h_dst, &.{ p_ok, p_ok }, &t8));

    // 4. Non-empty sequence (`len != 0`) rejected.
    try std.testing.expectEqual(@as(u32, 4), try ledger.attachPrefix(h_dst, &.{p_ok}, &t4));
    try std.testing.expectError(kv.Error.InvalidState, ledger.attachPrefix(h_dst, &.{p_ok}, &t4));
    _ = try ledger.end(h_dst, 0, null);
    try ledger.releaseRadixPage(p_ok);

    // 5. Contiguous mode with >1 candidate page rejected with SequenceTooLong.
    var contig = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 2,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
        .contiguous_mode = true,
    });
    defer contig.deinit();
    const hc = try contig.open();
    try std.testing.expectError(kv.Error.SequenceTooLong, contig.attachPrefix(hc, &.{ 0, 1 }, &t8));
    _ = try contig.end(hc, 0, null);
}

test "kv ledger R01/R02, planBind and Phase1 OOM sweeps (multi-item COW bind, end donation, attachPrefix)" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 3,
        .page_size = 4,
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    const h1 = try ledger.open();
    const h2 = try ledger.open();
    const t4 = [_]i32{ 1, 2, 3, 4 };
    const t8 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };

    // planBind reports exact new_pages / cow_count / fits_free_pages read-only (works with empty dry-run tokens too).
    const plan_over = try ledger.planBind(&.{
        .{ .seq = h1, .append = 8 },
        .{ .seq = h2, .append = 8 },
    }, .{}, null);
    try std.testing.expectEqual(@as(u32, 4), plan_over.new_pages);
    try std.testing.expectEqual(@as(u32, 0), plan_over.cow_count);
    try std.testing.expect(!plan_over.fits_free_pages);

    // OutOfPages on item 2 leaves item 1 completely untouched (all-or-nothing Phase 1).
    try std.testing.expectError(kv.Error.OutOfPages, ledger.bind(1, &.{
        .{ .seq = h1, .append = 8, .tokens = &t8 },
        .{ .seq = h2, .append = 8, .tokens = &t8 },
    }, .{}));
    try std.testing.expectEqual(@as(u32, 3), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 0), try ledger.seqPendingLen(h1));
    try std.testing.expectEqual(@as(u32, 0), ledger.activeLeaseCount());

    // Replay BindOptions: pad_max_pages=4 pads block_tables with -1; max_pages_limit=1 rejects 2-page seq.
    try std.testing.expectError(kv.Error.SequenceTooLong, ledger.bind(1, &.{.{ .seq = h1, .append = 8, .tokens = &t8 }}, .{ .max_pages_limit = 1 }));
    const plan_rep = try ledger.planBind(&.{.{ .seq = h1, .append = 4, .tokens = &t4 }}, .{ .pad_max_pages = 4, .max_pages_limit = 4 }, null);
    try std.testing.expect(plan_rep.fits_free_pages);
    try std.testing.expectEqual(@as(u32, 4), plan_rep.table_max_pages);
    const l_rep = try ledger.bind(1, &.{.{ .seq = h1, .append = 4, .tokens = &t4 }}, .{ .pad_max_pages = 4, .max_pages_limit = 4 });
    const vr = ledger.leaseView(l_rep.id).?;
    try std.testing.expectEqual(@as(u32, 4), vr.max_pages);
    try std.testing.expectEqual(@as(usize, 4), vr.block_tables.len);
    try std.testing.expect(vr.block_tables[0] >= 0);
    try std.testing.expectEqualSlices(i32, &.{ -1, -1, -1 }, vr.block_tables[1..4]);
    try ledger.complete(l_rep, .ok);
    _ = try ledger.end(h1, 0, null);
    _ = try ledger.end(h2, 0, null);

    // OOM sweep 1: multi-item bind with COW (verifies planBind cow_count==1, zero leaked pages/refs/pins on OOM).
    var fail_idx: usize = 0;
    while (fail_idx < 48) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 10000 });
        var oom_l = try kv.Ledger.init(fa.allocator(), .{ .max_slots = 4, .num_pages = 8, .page_size = 4, .bytes_per_page = 4096, .state_kinds = .attention_only });
        defer oom_l.deinit();

        const hs = try oom_l.open();
        const ls = try oom_l.bind(1, &.{.{ .seq = hs, .append = 4, .tokens = &t4 }}, .{});
        try oom_l.complete(ls, .ok);
        var rp: [1]u32 = undefined;
        _ = try oom_l.end(hs, 4, &rp);

        const s1 = try oom_l.open();
        const s2 = try oom_l.open();
        _ = try oom_l.attachPrefix(s1, &rp, &t4);
        _ = try oom_l.rewind(s1, 2);
        var cow_flags: [2]bool = undefined;
        const p_before = try oom_l.planBind(&.{
            .{ .seq = s1, .append = 2 },
            .{ .seq = s2, .append = 4 },
        }, .{}, &cow_flags);
        try std.testing.expectEqual(@as(u32, 1), p_before.cow_count);
        try std.testing.expectEqual(@as(u32, 2), p_before.new_pages);
        try std.testing.expect(cow_flags[0]);
        try std.testing.expect(!cow_flags[1]);

        // Arm failure at offset `fail_idx` from current allocation count.
        fa.fail_index = fa.alloc_index + fail_idx;
        const t2 = [_]i32{ 55, 66 };
        const res = oom_l.bind(1, &.{
            .{ .seq = s1, .append = 2, .tokens = &t2 },
            .{ .seq = s2, .append = 4, .tokens = &t4 },
        }, .{});
        fa.fail_index = std.math.maxInt(usize);
        if (res) |lid| {
            try oom_l.complete(lid, .ok);
            _ = try oom_l.end(s1, 0, null);
            _ = try oom_l.end(s2, 0, null);
            try oom_l.releaseRadixPage(rp[0]);
            break;
        } else |err| {
            try std.testing.expectEqual(kv.Error.OutOfMemory, err);
            try std.testing.expectEqual(@as(u32, 7), oom_l.stats().free_pages);
            try std.testing.expectEqual(@as(u32, 0), oom_l.activeLeaseCount());
            try std.testing.expectEqual(@as(u32, 2), try oom_l.pageRefs(rp[0]));
            try std.testing.expectEqual(@as(u32, 0), try oom_l.pagePins(rp[0]));
            _ = try oom_l.end(s1, 0, null);
            _ = try oom_l.end(s2, 0, null);
            try oom_l.releaseRadixPage(rp[0]);
        }
    }

    // OOM sweep 2: end(keep_len > 0) multi-page donation & attachPrefix OOM rollback.
    fail_idx = 0;
    while (fail_idx < 32) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 10000 });
        var oom_l = try kv.Ledger.init(fa.allocator(), .{ .max_slots = 4, .num_pages = 8, .page_size = 4, .bytes_per_page = 4096, .state_kinds = .attention_only });
        defer oom_l.deinit();

        const hs = try oom_l.open();
        const ls = try oom_l.bind(1, &.{.{ .seq = hs, .append = 8, .tokens = &t8 }}, .{});
        try oom_l.complete(ls, .ok);

        var donated: [2]u32 = undefined;
        fa.fail_index = fa.alloc_index + fail_idx;
        const end_res = oom_l.end(hs, 8, &donated);
        fa.fail_index = std.math.maxInt(usize);
        if (end_res) |er| {
            try std.testing.expectEqual(@as(u32, 2), er.donated_pages);
            // Also sweep attachPrefix OOM on the donated 2 pages.
            var afail: usize = 0;
            while (afail < 16) : (afail += 1) {
                const hd = try oom_l.open();
                fa.fail_index = fa.alloc_index + afail;
                const ares = oom_l.attachPrefix(hd, &donated, &t8);
                fa.fail_index = std.math.maxInt(usize);
                if (ares) |n| {
                    try std.testing.expectEqual(@as(u32, 8), n);
                    _ = try oom_l.end(hd, 0, null);
                    break;
                } else |err| {
                    try std.testing.expectEqual(kv.Error.OutOfMemory, err);
                    try std.testing.expectEqual(@as(u32, 0), try oom_l.seqLen(hd));
                    try std.testing.expectEqual(@as(u32, 1), try oom_l.pageRefs(donated[0]));
                    _ = try oom_l.end(hd, 0, null);
                }
            }
            for (donated) |pid| try oom_l.releaseRadixPage(pid);
            break;
        } else |err| {
            try std.testing.expectEqual(kv.Error.OutOfMemory, err);
            // Sequence remains live with zero leaked radix refs!
            try std.testing.expectEqual(kv.SeqState.live, try oom_l.seqState(hs));
            try std.testing.expectEqual(@as(u32, 0), oom_l.stats().radix_pages);
            _ = try oom_l.end(hs, 0, null);
        }
    }
}

test "kv ledger (#2339): a step that is not larger than one before allocates nothing" {
    const kv = qc;
    var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var ledger = try kv.Ledger.init(fa.allocator(), .{ .max_slots = 2, .num_pages = 16, .page_size = 4, .bytes_per_page = 4096, .state_kinds = .attention_only });
    defer ledger.deinit();
    const a = try ledger.open();
    const b = try ledger.open();
    const prompt = [_]i32{ 1, 2, 3, 4, 5, 6 };
    try ledger.complete(try ledger.bind(1, &.{
        .{ .seq = a, .append = 6, .tokens = &prompt },
        .{ .seq = b, .append = 6, .tokens = &prompt },
    }, .{}), .ok);
    // Two leases at once, so that there are tables for two.
    const wa = try ledger.bind(1, &.{.{ .seq = a, .append = 1, .tokens = &.{7} }}, .{});
    const wb = try ledger.bind(1, &.{.{ .seq = b, .append = 1, .tokens = &.{7} }}, .{});
    try ledger.complete(wa, .ok);
    try ledger.complete(wb, .ok);

    // From here on, every allocation and every growth fails.
    fa.fail_index = fa.alloc_index;
    fa.resize_fail_index = fa.resize_index;
    for ([_]i32{ 8, 9, 10 }) |t| {
        const la = try ledger.bind(1, &.{.{ .seq = a, .append = 1, .tokens = &.{t} }}, .{});
        const lb = try ledger.bind(1, &.{.{ .seq = b, .append = 1, .tokens = &.{-t} }}, .{});
        try ledger.complete(lb, .ok);
        try ledger.complete(la, .ok);
    }
    // The tokens of a step that is cancelled are gone, also if a reader is open.
    try ledger.complete(try ledger.bind(1, &.{.{ .seq = a, .append = 1, .tokens = &.{99} }}, .{}), .cancelled);
    const step = try ledger.bind(1, &.{.{ .seq = a, .append = 1, .tokens = &.{11} }}, .{});
    const reader = try ledger.bind(1, &.{.{ .seq = a }}, .{});
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, try ledger.seqTokens(a));
    try ledger.complete(reader, .ok);
    try ledger.complete(step, .ok);
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 }, try ledger.seqTokens(a));
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4, 5, 6, 7, -8, -9, -10 }, try ledger.seqTokens(b));

    fa.fail_index = std.math.maxInt(usize);
    fa.resize_fail_index = std.math.maxInt(usize);
    _ = try ledger.end(a, 0, null);
    _ = try ledger.end(b, 0, null);
}

test "kv ledger (#2339): the tables of an open lease do not change when others complete and bind" {
    const kv = qc;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{ .max_slots = 3, .num_pages = 16, .page_size = 4, .bytes_per_page = 4096, .state_kinds = .attention_only });
    defer ledger.deinit();
    var seqs: [3]kv.SeqHandle = undefined;
    for (&seqs) |*s| s.* = try ledger.open();
    const t = [_]i32{ 1, 2, 3 };

    // `held` takes used tables, not fresh ones.
    try ledger.complete(try ledger.bind(1, &.{.{ .seq = seqs[0], .append = 3, .tokens = &t }}, .{}), .ok);
    const held = try ledger.bind(1, &.{.{ .seq = seqs[1], .append = 3, .tokens = &t }}, .{});
    const view = ledger.leaseView(held.id).?;
    const pid: i32 = @intCast((try ledger.seqPages(seqs[1]))[0]);

    var other = try ledger.bind(1, &.{.{ .seq = seqs[2], .append = 3, .tokens = &t }}, .{});
    for (0..4) |i| {
        const now = ledger.leaseView(held.id).?;
        const next = ledger.leaseView(other.id).?;
        try std.testing.expectEqual(view.slot_mapping.ptr, now.slot_mapping.ptr);
        try std.testing.expect(now.slot_mapping.ptr != next.slot_mapping.ptr);
        try std.testing.expect(now.block_tables.ptr != next.block_tables.ptr);
        try std.testing.expect(now.seq_lens.ptr != next.seq_lens.ptr);
        try std.testing.expect(now.entries.ptr != next.entries.ptr);
        try std.testing.expect(now.pinned_pages.ptr != next.pinned_pages.ptr);
        try std.testing.expectEqualSlices(i32, &.{ pid * 4, pid * 4 + 1, pid * 4 + 2 }, now.slot_mapping);
        try std.testing.expectEqualSlices(i32, &.{pid}, now.block_tables);
        try std.testing.expectEqualSlices(i32, &.{3}, now.seq_lens);
        try std.testing.expect(now.entries[0].seq.eql(seqs[1]));
        try std.testing.expectEqualSlices(u32, &.{@intCast(pid)}, now.pinned_pages);
        try ledger.complete(other, .ok);
        // A larger step and a smaller one take the tables that are free.
        const n: u32 = if (i % 2 == 0) 3 else 1;
        other = try ledger.bind(1, &.{
            .{ .seq = seqs[0], .append = n, .tokens = t[0..n] },
            .{ .seq = seqs[2], .append = n, .tokens = t[0..n] },
        }, .{});
    }
    try ledger.complete(held, .ok);
    try ledger.complete(other, .ok);
    for (seqs) |s| _ = try ledger.end(s, 0, null);
}

test "kv ledger #225 P2: LeaseToken capability and abandonFaulted quarantine" {
    const kv = qc;

    // 1. Active leases across live writing (with COW), live read-only, ending (draining), and idle seq.
    {
        var ledger = try kv.Ledger.init(std.testing.allocator, .{
            .max_slots = 6,
            .num_pages = 10,
            .page_size = 4,
            .bytes_per_page = 4096,
            .state_kinds = .attention_only,
        });
        defer ledger.deinit();

        try std.testing.expect(!ledger.isFaulted());

        // Seed a committed radix page `radix_pid` shared via prefix attach.
        const h_seed = try ledger.open();
        const t_seed = [_]i32{ 1, 2, 3, 4 };
        const tok_seed = try ledger.bind(1, &.{.{ .seq = h_seed, .append = 4, .tokens = &t_seed }}, .{});
        try std.testing.expect(tok_seed.isValid());
        try std.testing.expect(tok_seed.eql(tok_seed));
        try ledger.complete(tok_seed, .ok);
        var donated: [1]u32 = undefined;
        const end_seed = try ledger.end(h_seed, 4, &donated);
        try std.testing.expectEqual(@as(u32, 1), end_seed.donated_pages);
        const radix_pid = donated[0];

        // h_live_write attaches radix_pid, rewinds mid-page to trigger COW + tail allocation.
        const h_live_write = try ledger.open();
        try std.testing.expectEqual(@as(u32, 4), try ledger.attachPrefix(h_live_write, &donated, &t_seed));
        _ = try ledger.rewind(h_live_write, 2);

        // h_ending opens with 1 page, then enters `.ending` while tok1 pins it.
        const h_ending = try ledger.open();
        const t_end_init = [_]i32{ 10, 11, 12, 13 };
        const tok_end_init = try ledger.bind(1, &.{.{ .seq = h_ending, .append = 4, .tokens = &t_end_init }}, .{});
        try ledger.complete(tok_end_init, .ok);
        const ending_pid = (try ledger.seqPages(h_ending))[0];

        // h_live_ro has 1 committed page, bound read-only by tok2.
        const h_live_ro = try ledger.open();
        const t_ro_init = [_]i32{ 20, 21, 22, 23 };
        const tok_ro_init = try ledger.bind(1, &.{.{ .seq = h_live_ro, .append = 4, .tokens = &t_ro_init }}, .{});
        try ledger.complete(tok_ro_init, .ok);
        const ro_pid = (try ledger.seqPages(h_live_ro))[0];

        // h_idle has 1 committed page and NO active lease.
        const h_idle = try ledger.open();
        const t_idle = [_]i32{ 30, 31, 32, 33 };
        const tok_idle = try ledger.bind(1, &.{.{ .seq = h_idle, .append = 4, .tokens = &t_idle }}, .{});
        try ledger.complete(tok_idle, .ok);
        const idle_pid = (try ledger.seqPages(h_idle))[0];

        // h_empty has len == 0 and NO active lease, so post-fault attachPrefix proves the
        // `self.faulted` check (rather than `seq.len != 0`).
        const h_empty = try ledger.open();

        // Active lease 1: writing on h_live_write (COW off radix_pid + 1 tail page) and reading h_ending.
        const t_w = [_]i32{ 40, 41, 42, 43 };
        const tok1 = try ledger.bind(1, &.{
            .{ .seq = h_live_write, .append = 4, .tokens = &t_w },
            .{ .seq = h_ending, .append = 0 },
        }, .{});
        const v1 = ledger.leaseView(tok1.id).?;
        try std.testing.expectEqual(@as(usize, 1), v1.cow_copies.len);
        const cow_dst_pid = v1.cow_copies[0].dst_page;
        const tail_pid = (try ledger.seqPages(h_live_write))[1];

        // Transition h_ending to `.ending` mid-step (ending_pid becomes `.draining`, pinned by tok1).
        const er_end = try ledger.end(h_ending, 0, null);
        try std.testing.expect(!er_end.finalized);
        try std.testing.expectEqual(kv.SeqState.ending, try ledger.seqState(h_ending));
        try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(ending_pid));

        // Active lease 2: read-only on h_live_ro.
        const tok2 = try ledger.bind(1, &.{.{ .seq = h_live_ro, .append = 0 }}, .{});
        try std.testing.expectEqual(@as(u32, 2), ledger.activeLeaseCount());

        // Rogue thread cannot fault the ledger (owner-thread enforced, zero mutation).
        const RogueFault = struct {
            l: *kv.Ledger,
            err: ?kv.Error = null,
            fn run(c: *@This()) void {
                if (c.l.abandonFaulted()) {} else |e| c.err = e;
            }
        };
        var rf: RogueFault = .{ .l = &ledger };
        const th = try std.Thread.spawn(.{}, RogueFault.run, .{&rf});
        th.join();
        try std.testing.expectEqual(kv.Error.WrongThread, rf.err.?);
        try std.testing.expect(!ledger.isFaulted());
        try std.testing.expectEqual(@as(u32, 2), ledger.activeLeaseCount());

        const free_before_fault = ledger.stats().free_pages;
        const pinned_before_fault = ledger.stats().pinned_pages;
        try std.testing.expectEqual(@as(u32, 5), pinned_before_fault); // radix_pid, cow_dst_pid, tail_pid, ending_pid, ro_pid

        // Owner thread abandons the faulted ledger.
        try ledger.abandonFaulted();
        try std.testing.expect(ledger.isFaulted());
        try std.testing.expectEqual(@as(u32, 0), ledger.activeLeaseCount());
        try std.testing.expect(ledger.leaseView(tok1.id) == null);
        try std.testing.expect(ledger.leaseView(tok2.id) == null);

        // Active-leased live sequences become `.failed`; `.ending` sequence finalized cleanly; idle seq untouched.
        try std.testing.expectEqual(kv.SeqState.failed, try ledger.seqState(h_live_write));
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqOpenLeaseCount(h_live_write));
        try std.testing.expectEqual(try ledger.seqLen(h_live_write), try ledger.seqPendingLen(h_live_write));
        try std.testing.expectEqual(kv.SeqState.failed, try ledger.seqState(h_live_ro));
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqOpenLeaseCount(h_live_ro));
        try std.testing.expectError(kv.Error.StaleHandle, ledger.seqState(h_ending));
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().ending_slots);
        try std.testing.expectEqual(kv.SeqState.live, try ledger.seqState(h_idle));

        // Quarantined pages retain their pins and are NEVER returned to free_pages.
        try std.testing.expectEqual(free_before_fault, ledger.stats().free_pages);
        try std.testing.expectEqual(pinned_before_fault, ledger.stats().pinned_pages);
        try std.testing.expectEqual(ledger.stats().pinned_pages, ledger.statsAtomic().pinned_pages);
        try std.testing.expectEqual(@as(u32, 0), ledger.statsAtomic().active_leases);
        for ([_]u32{ radix_pid, cow_dst_pid, tail_pid, ending_pid, ro_pid }) |pid| {
            try std.testing.expect((try ledger.pagePins(pid)) > 0);
        }

        // Idempotent second abandonFaulted() is a no-op.
        try ledger.abandonFaulted();

        // Faulted ledger refuses all new work / donations with InvalidState.
        try std.testing.expectError(kv.Error.InvalidState, ledger.open());
        try std.testing.expectError(kv.Error.InvalidState, ledger.bindQueue(1));
        try std.testing.expectError(kv.Error.InvalidState, ledger.planBind(&.{.{ .seq = h_idle }}, .{}, null));
        try std.testing.expectError(kv.Error.InvalidState, ledger.bind(1, &.{.{ .seq = h_idle }}, .{}));
        try std.testing.expectError(kv.Error.InvalidState, ledger.rewind(h_idle, 0));
        try std.testing.expectError(kv.Error.InvalidState, ledger.attachPrefix(h_empty, &donated, &t_seed));
        var tmp_donated: [1]u32 = undefined;
        try std.testing.expectError(kv.Error.InvalidState, ledger.retainCommittedPages(h_idle, 4, &tmp_donated));
        try std.testing.expectError(kv.Error.InvalidState, ledger.retainRadixPage(radix_pid));
        try std.testing.expectError(kv.Error.InvalidState, ledger.end(h_idle, 4, &tmp_donated));

        // Late Step completions on previously issued tokens are idempotent no-ops (without unpinning),
        // while bogus/unissued tokens still fail with InvalidLease and rogue threads still fail with WrongThread.
        try ledger.complete(tok1, .ok);
        try ledger.complete(tok2, .failed);
        try ledger.complete(tok1, .cancelled);
        try std.testing.expectError(kv.Error.InvalidLease, ledger.complete(kv.LeaseToken.invalid, .ok));
        try std.testing.expectError(kv.Error.InvalidLease, ledger.complete(.{ .id = tok2.id + 1 }, .ok));
        const RogueComplete = struct {
            l: *kv.Ledger,
            tok: kv.LeaseToken,
            err: ?kv.Error = null,
            fn run(c: *@This()) void {
                if (c.l.complete(c.tok, .ok)) {} else |e| c.err = e;
            }
        };
        var rc: RogueComplete = .{ .l = &ledger, .tok = tok1 };
        const th2 = try std.Thread.spawn(.{}, RogueComplete.run, .{&rc});
        th2.join();
        try std.testing.expectEqual(kv.Error.WrongThread, rc.err.?);
        try std.testing.expectEqual(free_before_fault, ledger.stats().free_pages);
        try std.testing.expectEqual(pinned_before_fault, ledger.stats().pinned_pages);

        // Clean teardown after fault: pinned pages move to `.draining` (quarantined, NOT recycled),
        // idle unpinned page recycles, radix release quarantines radix_pid, close() & deinit() succeed leak-free.
        _ = try ledger.end(h_live_write, 0, null);
        _ = try ledger.end(h_live_ro, 0, null);
        try ledger.releaseRadixPage(radix_pid);
        try std.testing.expectEqual(free_before_fault, ledger.stats().free_pages);
        for ([_]u32{ radix_pid, cow_dst_pid, tail_pid, ending_pid, ro_pid }) |pid| {
            try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(pid));
            try std.testing.expect((try ledger.pagePins(pid)) > 0);
        }

        _ = try ledger.end(h_idle, 0, null);
        _ = try ledger.end(h_empty, 0, null);
        try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(idle_pid));
        try std.testing.expectEqual(free_before_fault + 1, ledger.stats().free_pages);

        try ledger.close();
    }

    // 2. abandonFaulted() with zero active leases still faults the ledger cleanly.
    {
        var empty = try kv.Ledger.init(std.testing.allocator, .{
            .max_slots = 2,
            .num_pages = 2,
            .page_size = 4,
            .bytes_per_page = 4096,
            .state_kinds = .attention_only,
        });
        defer empty.deinit();

        try empty.abandonFaulted();
        try std.testing.expect(empty.isFaulted());
        try std.testing.expectError(kv.Error.InvalidState, empty.open());
        try empty.close();
    }
}

fn applyInPlaceRecurrentStepForTest(state: []u8, tok: u32) void {
    var carry: u32 = tok *% 0x9E37_79B1 +% 0x85EB_CA6B;
    for (state, 0..) |*b, idx| {
        const cur: u32 = b.*;
        const mixed = ((cur *% 33) ^ carry ^ @as(u32, @intCast(idx * 17))) +% (tok & 0xFF);
        b.* = @truncate(mixed ^ (mixed >> 8));
        carry = (carry *% 1664525) +% 1013904223 ^ @as(u32, b.*);
    }
}

test "RecurrentStateSlot: enforces non-aliasing, backing storage, and matching sizes" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qc.RecurrentStateSlot;
    const StateBuffer = qc.StateBuffer;
    var b0: [32]u8 = @splat(0x11);
    var b1: [32]u8 = @splat(0x22);
    var b_small: [16]u8 = @splat(0x33);

    try std.testing.expectError(qc.Error.InvalidConfig, RecurrentStateSlot.init(a, &.{}));

    try std.testing.expectError(
        qc.Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{
            StateBuffer.fromHostSlice(&b0, 1),
            StateBuffer.fromHostSlice(&b_small, 2),
        }}),
    );

    try std.testing.expectError(
        qc.Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{ .{ .nbytes = 0 }, .{ .nbytes = 0 } }}),
    );

    try std.testing.expectError(
        qc.Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{
            StateBuffer.fromHostSlice(&b0, 1),
            StateBuffer.fromHostSlice(&b0, 2),
        }}),
    );
    try std.testing.expectError(
        qc.Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{
            StateBuffer.fromHostSlice(&b0, 7),
            StateBuffer.fromHostSlice(&b1, 7),
        }}),
    );

    var b2: [32]u8 = @splat(0x44);
    try std.testing.expectError(
        qc.Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{
            .{ StateBuffer.fromHostSlice(&b0, 1), StateBuffer.fromHostSlice(&b1, 2) },
            .{ StateBuffer.fromHostSlice(&b2, 3), StateBuffer.fromHostSlice(&b1, 4) },
        }),
    );

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&b0, 1), StateBuffer.fromHostSlice(&b1, 2) },
    });
    defer slot.deinit();
    try std.testing.expectEqual(@as(usize, 1), slot.laneCount());
}

test "RecurrentStateSlot: reject restores committed state bit-for-bit" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qc.RecurrentStateSlot;
    const StateBuffer = qc.StateBuffer;
    var b0: [64]u8 = undefined;
    var b1: [64]u8 = @splat(0xEE);
    for (&b0, 0..) |*byte, i| byte.* = @truncate(i * 7 + 3);
    const initial_snapshot = b0;

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&b0, 10), StateBuffer.fromHostSlice(&b1, 11) },
    });
    defer slot.deinit();

    try slot.beginRound(0, 1);
    const prov = try slot.prepareProvisional(0, null);
    try std.testing.expectEqualSlices(u8, &initial_snapshot, prov.host_bytes.?);

    applyInPlaceRecurrentStepForTest(prov.host_bytes.?, 999);
    try std.testing.expect(!std.mem.eql(u8, &initial_snapshot, prov.host_bytes.?));

    try slot.applyVerdict(0, 1, false);
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(?u64, null), try slot.pendingRound(0));
    try std.testing.expect(!(try slot.isProvisionalSeeded(0)));
    try std.testing.expectEqualSlices(u8, &initial_snapshot, (try slot.committedBuffer(0)).host_bytes.?);
}

test "RecurrentStateSlot: partial accept recomputes j accepted tokens from committed into provisional and matches plain decode bit-for-bit" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qc.RecurrentStateSlot;
    const StateBuffer = qc.StateBuffer;
    var ref_state: [64]u8 = undefined;
    for (&ref_state, 0..) |*byte, i| byte.* = @truncate((i * 19 + 11) ^ 0x5A);

    var buf_a: [64]u8 = ref_state;
    var buf_b: [64]u8 = @splat(0xCC);

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&buf_a, 200), StateBuffer.fromHostSlice(&buf_b, 201) },
    });
    defer slot.deinit();

    const drafted = [_]u32{ 101, 202, 303, 404 };
    const accepted_count: usize = 2;

    // Plain reference advances ONLY through the 2 accepted tokens.
    for (drafted[0..accepted_count]) |tok| {
        applyInPlaceRecurrentStepForTest(&ref_state, tok);
    }

    // Speculative draft advances provisional through ALL 4 drafted tokens (diverging on tokens 3 & 4).
    try slot.beginRound(0, 7);
    const prov = try slot.prepareProvisional(0, null);
    for (drafted) |tok| {
        applyInPlaceRecurrentStepForTest(prov.host_bytes.?, tok);
    }
    try std.testing.expect(!std.mem.eql(u8, &ref_state, prov.host_bytes.?));

    const RecomputeCtx = struct {
        tokens: []const u32,
        fail: bool = false,
        fn run(ctx: *anyopaque, _: usize, dst: StateBuffer, n_acc: usize) qc.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.fail) return qc.Error.InvalidState;
            for (self.tokens[0..n_acc]) |tok| {
                applyInPlaceRecurrentStepForTest(dst.host_bytes.?, tok);
            }
        }
    };

    // Failure during recompute leaves committed intact, round pending, and provisional_seeded cleared.
    var fail_ctx: RecomputeCtx = .{ .tokens = &drafted, .fail = true };
    try std.testing.expectError(
        qc.Error.InvalidState,
        slot.recomputePartialAccept(0, 7, accepted_count, null, .{
            .ctx = @ptrCast(&fail_ctx),
            .recomputeFn = RecomputeCtx.run,
        }),
    );
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(?u64, 7), try slot.pendingRound(0));
    try std.testing.expect(!(try slot.isProvisionalSeeded(0)));
    // Unseeded full-accept is now refused after failed recompute.
    try std.testing.expectError(qc.Error.InvalidState, slot.applyVerdict(0, 7, true));

    // Succeeding partial-accept recomputes 2 accepted tokens from committed into provisional and flips.
    var ok_ctx: RecomputeCtx = .{ .tokens = &drafted, .fail = false };
    try slot.recomputePartialAccept(0, 7, accepted_count, null, .{
        .ctx = @ptrCast(&ok_ctx),
        .recomputeFn = RecomputeCtx.run,
    });
    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(?u64, null), try slot.pendingRound(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);
}

test "RecurrentStateSlot: reject then accept across four rounds matches plain decode bit-for-bit" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qc.RecurrentStateSlot;
    const StateBuffer = qc.StateBuffer;
    var ref_state: [64]u8 = undefined;
    for (&ref_state, 0..) |*byte, i| byte.* = @truncate((i * 13 + 5) ^ 0xA5);

    var buf_a: [64]u8 = ref_state;
    var buf_b: [64]u8 = @splat(0xDE);

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&buf_a, 100), StateBuffer.fromHostSlice(&buf_b, 101) },
    });
    defer slot.deinit();

    try slot.beginRound(0, 1);
    const prov1_a = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStepForTest(prov1_a.host_bytes.?, 42);
    const prov1_b = try slot.prepareProvisional(0, null);
    try std.testing.expectEqual(prov1_a.buffer_id, prov1_b.buffer_id);
    applyInPlaceRecurrentStepForTest(prov1_b.host_bytes.?, 77);
    try slot.applyVerdict(0, 1, false);
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);

    applyInPlaceRecurrentStepForTest(&ref_state, 314);
    try slot.beginRound(0, 2);
    const prov2 = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStepForTest(prov2.host_bytes.?, 314);
    try slot.applyVerdict(0, 2, true);
    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);

    try slot.beginRound(0, 3);
    const prov3 = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStepForTest(prov3.host_bytes.?, 8888);
    try slot.applyVerdict(0, 3, false);
    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);

    applyInPlaceRecurrentStepForTest(&ref_state, 271);
    try slot.beginRound(0, 4);
    const prov4 = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStepForTest(prov4.host_bytes.?, 271);
    try slot.applyVerdict(0, 4, true);
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);
}

test "RecurrentStateSlot: per-lane independence in batch of 2 and depth=1 ActiveLease guard" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qc.RecurrentStateSlot;
    const StateBuffer = qc.StateBuffer;
    var l0_a: [32]u8 = @splat(0x10);
    var l0_b: [32]u8 = @splat(0xAA);
    var l1_a: [32]u8 = @splat(0x20);
    var l1_b: [32]u8 = @splat(0xBB);

    var expected_l0: [32]u8 = l0_a;
    applyInPlaceRecurrentStepForTest(&expected_l0, 55);
    const expected_l1: [32]u8 = l1_a;

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&l0_a, 1), StateBuffer.fromHostSlice(&l0_b, 2) },
        .{ StateBuffer.fromHostSlice(&l1_a, 3), StateBuffer.fromHostSlice(&l1_b, 4) },
    });
    defer slot.deinit();

    try slot.beginRound(0, 10);
    try std.testing.expectError(qc.Error.ActiveLease, slot.beginRound(0, 11));
    try slot.beginRound(1, 10);
    const p0 = try slot.prepareProvisional(0, null);
    const p1 = try slot.prepareProvisional(1, null);
    applyInPlaceRecurrentStepForTest(p0.host_bytes.?, 55);
    applyInPlaceRecurrentStepForTest(p1.host_bytes.?, 66);

    try std.testing.expectError(qc.Error.InvalidArgument, slot.applyBatchVerdicts(10, &.{
        .{ .lane = 0, .accepted = true },
        .{ .lane = 0, .accepted = false },
    }));
    try slot.applyBatchVerdicts(10, &.{
        .{ .lane = 0, .accepted = true },
        .{ .lane = 1, .accepted = false },
    });

    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(1));
    try std.testing.expectEqualSlices(u8, &expected_l0, (try slot.committedBuffer(0)).host_bytes.?);
    try std.testing.expectEqualSlices(u8, &expected_l1, (try slot.committedBuffer(1)).host_bytes.?);
}
