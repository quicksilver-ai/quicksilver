// SPDX-License-Identifier: Apache-2.0
//! Headless tests for `#1056` (single memory & residency budget owner):
//! - D1: `DeviceFacts.ledger` is the sole owner of `budget`, `reserved`, `wired`,
//!   `wired_unreserved`, `wired_limit`, and `epoch`; `HoldContext` holds no separate budget.
//! - D2: `Buffer.allocCoveredWithHoldContext` and `MemoryLedger.setReclaimHook` are deleted.
//! - D4 + N2: macOS unified-memory OS headroom floor (`total - min(32 GiB, total / 8)`)
//!   governs both `ledger.budgetBytes()` and `setWiredLimit`.
//! - D5 + N1: public raw residency APIs are deleted; `SafetensorsFile.makeResident(dev, wraps)`
//!   wires admitted shards with `charged = true` (zero double-count against `reserved`,
//!   bounded by `wired_limit`, underflow-safe regardless of drop order).
//! - N3: `wiredHeadroom()` stops futile `SlabPool` trims when `reserved` fills the budget.

const std = @import("std");
const qs = @import("quicksilver");
const qd = qs.quickdevice;
const hal = qs.backend;
const Error = qs.Error;

fn makeUnifiedProfile(
    alloc: std.mem.Allocator,
    page_size: u64,
    max_buf: u64,
    total_mem: ?u64,
    working_set: ?u64,
) !qd.DeviceProfile {
    var p: qd.DeviceProfile = .{};
    errdefer p.deinit(alloc);
    try p.setField(alloc, .os, .macos, .host);
    try p.setField(alloc, .unified_memory, true, .host);
    try p.setField(alloc, .page_size, page_size, .host);
    try p.setField(alloc, .max_buffer_bytes, max_buf, .host);
    if (total_mem) |t| try p.setField(alloc, .total_memory_bytes, t, .host);
    if (working_set) |ws| try p.setField(alloc, .recommended_working_set_bytes, ws, .host);
    return p;
}

fn buildSafetensors(alloc: std.mem.Allocator, header_json: []const u8, payload: []const u8) ![]align(std.heap.page_size_min) u8 {
    const total = 8 + header_json.len + payload.len;
    const buf = try alloc.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total);
    std.mem.writeInt(u64, buf[0..8], @intCast(header_json.len), .little);
    @memcpy(buf[8 .. 8 + header_json.len], header_json);
    @memcpy(buf[8 + header_json.len .. total], payload);
    return buf;
}

test "#1056 (D1/D2/D5): comptime API surface locks" {
    comptime {
        if (@hasDecl(qs.Context, "makeBufferResident")) @compileError("Context.makeBufferResident must be deleted");
        if (@hasDecl(qs.Context, "evictBufferResident")) @compileError("Context.evictBufferResident must be deleted");
        if (@hasDecl(qs.Stream, "makeBufferResident")) @compileError("Stream.makeBufferResident must be deleted");
        if (@hasDecl(qs.Buffer, "allocCoveredWithHoldContext")) @compileError("Buffer.allocCoveredWithHoldContext must be deleted");
        if (@hasDecl(qs.MemoryLedger, "setReclaimHook")) @compileError("MemoryLedger.setReclaimHook must be deleted");
        if (@hasField(qs.MemoryLedger, "reclaim_fn")) @compileError("MemoryLedger.reclaim_fn must be deleted");
        if (@hasField(qs.HoldContext, "residency_budget_bytes")) @compileError("HoldContext.residency_budget_bytes must be deleted");
        if (@hasField(qs.HoldContext, "resident_bytes")) @compileError("HoldContext.resident_bytes must be deleted");
        if (@hasField(qs.HoldContext, "residency_epoch")) @compileError("HoldContext.residency_epoch must be deleted");
        if (@hasField(qs.LedgerSnapshot, "active")) @compileError("LedgerSnapshot.active must be deleted");
        if (@hasField(qs.LedgerSnapshot, "cached")) @compileError("LedgerSnapshot.cached must be deleted");
        if (@hasField(qs.LedgerSnapshot, "peak")) @compileError("LedgerSnapshot.peak must be deleted");
    }
}

test "#1056 (D1): single inequality reserved + wired_unreserved <= budget (never 2x)" {
    const UNIT: u64 = 4096;
    const BUDGET: u64 = 100 * UNIT;
    var led = qs.MemoryLedger.init(BUDGET);
    defer led.deinit();

    // 1. Reserving 60% caps unreserved wiring at 40%.
    var r60 = try led.admit(60 * UNIT);
    try std.testing.expectEqual(@as(u64, 40 * UNIT), led.wiredHeadroom());
    try std.testing.expect(!led.tryReserveWired(40 * UNIT + 1, false));
    try std.testing.expect(led.tryReserveWired(40 * UNIT, false));
    try std.testing.expectEqual(@as(u64, 0), led.wiredHeadroom());
    try std.testing.expect(!led.tryReserveWired(1, false));

    const snap1 = led.snapshot();
    try std.testing.expectEqual(BUDGET, snap1.budget);
    try std.testing.expectEqual(@as(u64, 60 * UNIT), snap1.reserved);
    try std.testing.expectEqual(@as(u64, 40 * UNIT), snap1.wired);
    try std.testing.expectEqual(@as(u64, 40 * UNIT), snap1.wired_unreserved);

    // Release reserved bumps epoch and immediately restores headroom.
    const ep_before = led.currentEpoch();
    r60.release();
    try std.testing.expect(led.currentEpoch() > ep_before);
    try std.testing.expectEqual(@as(u64, 60 * UNIT), led.wiredHeadroom());
    led.releaseWired(40 * UNIT, false);
    try std.testing.expectEqual(BUDGET, led.wiredHeadroom());

    // 2. Symmetric direction: wiring 60% unreserved caps `admit` at 40%.
    try std.testing.expect(led.tryReserveWired(60 * UNIT, false));
    try std.testing.expectError(Error.MemoryBudgetExceeded, led.admit(40 * UNIT + 1));
    var r40 = try led.admit(40 * UNIT);
    try std.testing.expectEqual(@as(u64, 0), led.wiredHeadroom());
    r40.release();
    led.releaseWired(60 * UNIT, false);
    try std.testing.expectEqual(@as(u64, 0), led.reservedBytes());
    try std.testing.expectEqual(@as(u64, 0), led.wiredBytes());
}

test "#1056 (D4 + N2): macOS unified OS headroom floor and setWiredLimit consistency" {
    const alloc = std.testing.allocator;
    const gib: u64 = 1024 * 1024 * 1024;
    const mib: u64 = 1024 * 1024;

    // 1. 512 GiB M5 Ultra: ws=500 GiB -> capped to 512 - 32 = 480 GiB.
    {
        var p = try makeUnifiedProfile(alloc, 16384, 256 * gib, 512 * gib, 500 * gib);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.budgetBytes());
        try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.wiredLimit());
        // N2: setWiredLimit(budget) succeeds; setWiredLimit(raw ws 500 GiB) refuses.
        _ = try f.ledger.setWiredLimit(480 * gib);
        try std.testing.expectError(Error.MemoryBudgetExceeded, f.ledger.setWiredLimit(500 * gib));
    }

    // 2. 512 GiB with user-narrowed ws=400 GiB -> respects narrower ws=400 GiB.
    {
        var p = try makeUnifiedProfile(alloc, 16384, 256 * gib, 512 * gib, 400 * gib);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 400 * gib), f.ledger.budgetBytes());
    }

    // 3. 128 GiB macOS unified: headroom = 128 / 8 = 16 GiB -> budget = 112 GiB.
    {
        var p = try makeUnifiedProfile(alloc, 16384, 64 * gib, 128 * gib, 120 * gib);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 112 * gib), f.ledger.budgetBytes());
    }

    // 4. 32 GiB macOS unified: headroom = 32 / 8 = 4 GiB -> budget = 28 GiB.
    {
        var p = try makeUnifiedProfile(alloc, 16384, 16 * gib, 32 * gib, 30 * gib);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 28 * gib), f.ledger.budgetBytes());
    }

    // 5. Tiny test profile (total=64 MiB, ws=60 MiB): total - total/8 = 56 MiB < ws,
    //    so the min(ws, 512 MiB) floor clamp MUST hold budget at 60 MiB.
    {
        var p = try makeUnifiedProfile(alloc, 16384, 64 * mib, 64 * mib, 60 * mib);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 60 * mib), f.ledger.budgetBytes());
    }

    // 6. Synthetic profile with no total_memory_bytes -> uses ws directly.
    {
        var p = try makeUnifiedProfile(alloc, 16384, 64 * mib, null, 128 * mib);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 128 * mib), f.ledger.budgetBytes());
    }

    // 7. Missing recommended_working_set_bytes -> budget == 0 (fail-closed).
    {
        var p = try makeUnifiedProfile(alloc, 16384, 64 * mib, 128 * gib, null);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 0), f.ledger.budgetBytes());
        try std.testing.expectError(Error.MemoryBudgetExceeded, f.ledger.admit(1));
        try std.testing.expect(!f.ledger.tryReserveWired(1, false));
    }
}

test "#1056 (N1): charged=true wrapped shard wiring has zero double-count, honors wired_limit, and drops safely in any order" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    const Spy = struct {
        wraps: usize = 0,
        adds: usize = 0,
        rems: usize = 0,
        commits: usize = 0,

        fn wrapNoCopy(dev_raw: *anyopaque, aligned_ptr: *anyopaque, _: usize) Error!*anyopaque {
            const st: *@This() = @ptrCast(@alignCast(dev_raw));
            st.wraps += 1;
            return aligned_ptr;
        }
        fn bufRel(_: *anyopaque) void {}
        fn resAdd(q: *anyopaque, _: *anyopaque) void {
            const st: *@This() = @ptrCast(@alignCast(q));
            st.adds += 1;
        }
        fn resRem(q: *anyopaque, _: *anyopaque) void {
            const st: *@This() = @ptrCast(@alignCast(q));
            st.rems += 1;
        }
        fn resCommit(q: *anyopaque) void {
            const st: *@This() = @ptrCast(@alignCast(q));
            st.commits += 1;
        }
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Build a 2-page (~24 KiB) shard so it splits into 2 x 16 KiB windows under max_buf = 16 KiB.
    const pay = try alloc.alloc(u8, 20000);
    defer alloc.free(pay);
    @memset(pay, 0x42);
    const hdr =
        \\{"w0":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]},"w1":{"dtype":"U8","shape":[2048],"data_offsets":[16384,18432]}}
    ;
    const sf_bytes = try buildSafetensors(alloc, hdr, pay);
    defer alloc.free(sf_bytes);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "shard.safetensors", .data = sf_bytes });
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/shard.safetensors", .{&tmp.sub_path});
    defer alloc.free(path);

    // Budget = 40 KiB (< 2 * 32 KiB, so double-counting reserved + wired would fail!).
    var prof = try makeUnifiedProfile(alloc, PG, PG, null, 40 * 1024);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var spy: Spy = .{};
    var vt = hal.stubVTable(.metal);
    vt.bufferWrapHostNoCopy = Spy.wrapNoCopy;
    vt.bufferRelease = Spy.bufRel;
    vt.residencyAdd = Spy.resAdd;
    vt.residencyRemove = Spy.resRem;
    vt.residencyCommit = Spy.resCommit;

    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&spy),
        .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = PG },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };

    const hc = try qs.HoldContext.createForQueue(@ptrCast(&spy), Spy.resAdd, Spy.resRem, Spy.resCommit, &facts.ledger);
    defer hc.destroy();
    var wraps = qs.WrapCache.initWithVTableAndHoldContext(alloc, &vt, hc);
    var wraps_deinited = false;
    defer if (!wraps_deinited) wraps.deinit();

    // 1. Admitted shard wires both 16 KiB windows with charged=true (no double-count!).
    var sf = try qs.SafetensorsFile.open(alloc, dev, path);
    var sf_deinited = false;
    defer if (!sf_deinited) sf.deinit(null);
    const admitted_bytes = facts.ledger.reservedBytes();
    try std.testing.expectEqual(@as(u64, sf_bytes.len), admitted_bytes);
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());

    const n_wrapped = try sf.makeResident(dev, &wraps);
    try std.testing.expectEqual(@as(usize, 2), n_wrapped);
    try std.testing.expectEqual(@as(usize, 2), spy.adds);
    try std.testing.expectEqual(@as(usize, 1), spy.commits);
    try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.snapshot().wired_unreserved);

    // 2. Lower wired_limit to 1 page -> syncWiredToLedger unwires 1 window.
    _ = try facts.ledger.setWiredLimit(PG);
    hc.syncWiredToLedger();
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(usize, 1), spy.rems);

    // 3. Drop SafetensorsFile (releasing reserved) BEFORE dropping WrapEntry -> zero underflow!
    sf.deinit(null);
    sf_deinited = true;
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes());
    wraps.deinit();
    wraps_deinited = true;
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.snapshot().wired_unreserved);
    try std.testing.expectEqual(@as(usize, 2), spy.rems);

    // 4. Starting with wired_limit = 1 page: makeResident wraps both windows, wires only 1.
    var wraps2 = qs.WrapCache.initWithVTableAndHoldContext(alloc, &vt, hc);
    defer wraps2.deinit();
    var sf2 = try qs.SafetensorsFile.open(alloc, dev, path);
    defer sf2.deinit(null);
    const adds_before = spy.adds;
    const n2 = try sf2.makeResident(dev, &wraps2);
    try std.testing.expectEqual(@as(usize, 2), n2);
    try std.testing.expectEqual(adds_before + 1, spy.adds);
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes());
    // Both tensors remain usable via wrapTensor even though window 2 was not wired.
    _ = try sf2.wrapTensor(dev, &wraps2, "w0");
    _ = try sf2.wrapTensor(dev, &wraps2, "w1");
}

test "#1056 (N3): wiredHeadroom prevents futile SlabPool trim when reserved fills budget" {
    const alloc = std.testing.allocator;
    const SLAB: usize = 64 * 1024;

    const FakePool = struct {
        var dev_raw: u8 = 0;
        var q_raw: u8 = 0;
        var adds: std.atomic.Value(usize) = .init(0);
        var rems: std.atomic.Value(usize) = .init(0);
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) Error!hal.RawBuffer {
            const s = std.heap.c_allocator.alloc(u8, len) catch return Error.OutOfMemory;
            return .{ .raw = @ptrCast(s.ptr), .host_ptr = s.ptr, .len = len, .domain = domain };
        }
        fn bufRel(_: *anyopaque) void {}
        fn resAdd(_: *anyopaque, _: *anyopaque) void {
            _ = adds.fetchAdd(1, .monotonic);
        }
        fn resRem(_: *anyopaque, _: *anyopaque) void {
            _ = rems.fetchAdd(1, .monotonic);
        }
        fn resCommit(_: *anyopaque) void {}
    };
    FakePool.adds.store(0, .release);
    FakePool.rems.store(0, .release);

    var vt = hal.stubVTable(.metal);
    vt.bufferAlloc = FakePool.bufAlloc;
    vt.bufferRelease = FakePool.bufRel;
    vt.residencyAdd = FakePool.resAdd;
    vt.residencyRemove = FakePool.resRem;
    vt.residencyCommit = FakePool.resCommit;

    var prof = try makeUnifiedProfile(alloc, 16384, 16 * SLAB, null, 10 * SLAB);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&FakePool.dev_raw),
        .info = .{ .backend = .metal, .has_unified_memory = true },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    const queue: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&FakePool.q_raw) };
    const hc = try qs.HoldContext.createForQueue(queue.raw, FakePool.resAdd, FakePool.resRem, FakePool.resCommit, &facts.ledger);
    defer hc.destroy();

    var pool = try qs.SlabPool.initWithHoldContext(alloc, dev, queue, hc);
    defer pool.deinit();

    // Pool one idle wired 64 KiB slab.
    const pb1 = try pool.acquireForGpu(SLAB);
    defer std.heap.c_allocator.free(pb1.buf.ptr.?[0..pb1.buf.len]);
    try std.testing.expect(pb1.buf.isResident());
    pool.release(pb1);

    // Reserve 9 * SLAB -> only 1 * SLAB of budget remains for unreserved wiring (`wiredHeadroom == 0`).
    var res9 = try facts.ledger.admit(9 * SLAB);
    defer res9.release();
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredHeadroom());

    // Acquiring 2 * SLAB cannot fit even if pb1 were trimmed -> MUST NOT evict pb1!
    const rems_before = FakePool.rems.load(.acquire);
    const pb2 = try pool.acquireExactIdle(2 * SLAB);
    defer std.heap.c_allocator.free(pb2.buf.ptr.?[0..pb2.buf.len]);
    try std.testing.expect(!pb2.buf.isResident());
    try std.testing.expectEqual(rems_before, FakePool.rems.load(.acquire));
    try std.testing.expectEqual(@as(u64, SLAB), facts.ledger.wiredBytes());

    // Acquiring 1 * SLAB CAN fit by trimming idle pb1 -> evicts pb1 and wires pb3.
    const pb3 = try pool.acquireExactIdle(SLAB);
    defer std.heap.c_allocator.free(pb3.buf.ptr.?[0..pb3.buf.len]);
    try std.testing.expect(pb3.buf.isResident());
    try std.testing.expectEqual(rems_before + 1, FakePool.rems.load(.acquire));
    try std.testing.expectEqual(@as(u64, SLAB), facts.ledger.wiredBytes());
    pool.release(pb3);
    pool.release(pb2);

    // Charged weight windows filling a lowered `wired_limit` MUST NOT trigger futile idle-slab trim:
    // Release `res9`, pool one idle wired slab (`pb_idle`), wire 2 * SLAB of charged weight windows,
    // and lower `wired_limit` to 3 * SLAB (2 * SLAB charged + 1 * SLAB idle = 3 * SLAB), so
    // `wiredUnreservedCap() == 1 * SLAB`. Requesting 2 * SLAB cannot fit even if `pb_idle` were
    // evicted -> `pb_idle` MUST stay wired (0 removes, `wiredBytes == 3 * SLAB`).
    res9.release();
    const pb_idle = try pool.acquireForGpu(SLAB);
    defer if (!pb_idle.from_pool) std.heap.c_allocator.free(pb_idle.buf.ptr.?[0..pb_idle.buf.len]);
    try std.testing.expect(pb_idle.buf.isResident());
    pool.release(pb_idle);
    try std.testing.expect(facts.ledger.tryReserveWired(2 * SLAB, true));
    defer facts.ledger.releaseWired(2 * SLAB, true);
    _ = try facts.ledger.setWiredLimit(3 * SLAB);
    try std.testing.expectEqual(@as(u64, SLAB), facts.ledger.wiredUnreservedCap());
    try std.testing.expectEqual(@as(u64, 3 * SLAB), facts.ledger.wiredBytes());
    const rems_before_charged = FakePool.rems.load(.acquire);
    const pb4 = try pool.acquireExactIdle(2 * SLAB);
    defer std.heap.c_allocator.free(pb4.buf.ptr.?[0..pb4.buf.len]);
    try std.testing.expect(!pb4.buf.isResident());
    try std.testing.expectEqual(rems_before_charged, FakePool.rems.load(.acquire));
    try std.testing.expectEqual(@as(u64, 3 * SLAB), facts.ledger.wiredBytes());
    pool.release(pb4);
}

test "#1056 (D1/D5): two Contexts share one DeviceFacts ceiling and late drop conserves ledger.wired" {
    const alloc = std.testing.allocator;
    const SLAB: usize = 64 * 1024;

    const MockCtx = struct {
        var dev_raw: u8 = 0;
        var stream_raw_1: u8 = 0;
        var stream_raw_2: u8 = 0;
        var stream_seq: usize = 0;
        var buf_seq: usize = 0;

        fn devRel(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) Error!*anyopaque {
            stream_seq += 1;
            return if ((stream_seq & 1) == 1) @ptrCast(&stream_raw_1) else @ptrCast(&stream_raw_2);
        }
        fn streamRel(_: *anyopaque) void {}
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) Error!hal.RawBuffer {
            buf_seq += 1;
            return .{ .raw = @ptrFromInt(0x20000 + buf_seq * 64), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufRel(_: *anyopaque) void {}
        fn resAdd(_: *anyopaque, _: *anyopaque) void {}
        fn resRem(_: *anyopaque, _: *anyopaque) void {}
        fn resCommit(_: *anyopaque) void {}
    };
    MockCtx.stream_seq = 0;
    MockCtx.buf_seq = 0;

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = MockCtx.devRel;
    vt.streamCreate = MockCtx.streamCreate;
    vt.streamRelease = MockCtx.streamRel;
    vt.bufferAlloc = MockCtx.bufAlloc;
    vt.bufferRelease = MockCtx.bufRel;
    vt.residencyAdd = MockCtx.resAdd;
    vt.residencyRemove = MockCtx.resRem;
    vt.residencyCommit = MockCtx.resCommit;

    var prof = try makeUnifiedProfile(alloc, 16384, 16 * SLAB, null, 2 * SLAB);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    const dev1: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&MockCtx.dev_raw),
        .info = .{ .backend = .metal, .has_unified_memory = true },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    const dev2 = dev1;
    var ctx1 = try qs.Context.initFromDeviceAndStream(alloc, dev1, try dev1.createStream());
    var ctx2 = try qs.Context.initFromDeviceAndStream(alloc, dev2, try dev2.createStream());

    // Native Contexts inherit the device ceiling (never maxInt!).
    try std.testing.expectEqual(@as(u64, 2 * SLAB), ctx1.holdContext().budgetBytes());
    try std.testing.expectEqual(@as(u64, 2 * SLAB), ctx2.holdContext().budgetBytes());

    var b1 = try ctx1.allocBuffer(SLAB);
    var b2 = try ctx2.allocBuffer(SLAB);
    var b3 = try ctx2.allocBuffer(SLAB);
    try std.testing.expect(b1.tryMakeResident());
    try std.testing.expect(b2.tryMakeResident());
    try std.testing.expect(!b3.tryMakeResident()); // shared 2*SLAB ceiling reached across ctx1 + ctx2!
    try std.testing.expectEqual(@as(u64, 2 * SLAB), facts.ledger.wiredBytes());

    // Retain b1's hold across ctx1.deinit() so BufferHold.drop runs AFTER ctx1's owner gate closes.
    const late_hold = b1.ownerHold().?;
    late_hold.retain();
    b1.deinit();
    ctx1.deinit();
    // Hold is still alive, so ledger still accounts for b1 until the last ref drops.
    try std.testing.expectEqual(@as(u64, 2 * SLAB), facts.ledger.wiredBytes());
    late_hold.release();
    // Late drop after owner teardown MUST still release wired bytes on the shared DeviceFacts.ledger!
    try std.testing.expectEqual(@as(u64, SLAB), facts.ledger.wiredBytes());

    // Freed headroom lets ctx2 wire b3!
    try std.testing.expect(b3.tryMakeResident());
    try std.testing.expectEqual(@as(u64, 2 * SLAB), facts.ledger.wiredBytes());

    b3.deinit();
    b2.deinit();
    ctx2.deinit();
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.snapshot().wired_unreserved);
}
