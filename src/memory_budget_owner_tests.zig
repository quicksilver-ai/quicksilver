// SPDX-License-Identifier: Apache-2.0
//! Headless tests for `#1056` (single memory & residency budget owner):
//! - D1: `DeviceFacts.ledger` is the sole owner of `budget`, `reserved`, `wired`,
//!   `wired_unreserved`, `wired_limit`, and `epoch`; `HoldContext` holds no separate budget.
//! - D2: `Buffer.allocCoveredWithHoldContext` and `MemoryLedger.setReclaimHook` are deleted.
//! - D4 + N2: macOS unified-memory OS headroom floor (`total - min(32 GiB, total / 8)`)
//!   governs both `ledger.budgetBytes()` and `setWiredLimit`.
//! - D5 + N1: public raw residency APIs are deleted; `SafetensorsFile.makeResident()`
//!   wires admitted shards with `charged = true` (zero double-count against `reserved`,
//!   bounded by `wired_limit`, underflow-safe regardless of drop order).
//! - N3: `wiredHeadroom()` stops futile `MemPool` trims when `reserved` fills the budget.

const std = @import("std");
const qs = @import("quicksilver");
const quickweights = @import("quickweights");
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
    var r60 = try led.lease(60 * UNIT, .device);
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

    // 2. Symmetric direction: wiring 60% unreserved caps `lease` at 40%.
    try std.testing.expect(led.tryReserveWired(60 * UNIT, false));
    try std.testing.expectError(Error.MemoryBudgetExceeded, led.lease(40 * UNIT + 1, .device));
    var r40 = try led.lease(40 * UNIT, .device);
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
        try std.testing.expectError(Error.MemoryBudgetExceeded, f.ledger.lease(1, .device));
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
    const Noop = struct {
        fn rel(_: *anyopaque) void {}
    };
    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = Noop.rel;
    vt.streamRelease = Noop.rel;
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
    const queue: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&spy) };

    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, queue);
    var ctx_deinited = false;
    defer if (!ctx_deinited) ctx.deinit();

    // 1. Admitted shard rounds to 2 * PG (#1121 N1) and wires both 16 KiB windows without double-count!
    var sf = try quickweights.SafetensorsFile.open(alloc, &ctx, path);
    var sf_deinited = false;
    defer if (!sf_deinited) sf.deinit();
    const admitted_bytes = facts.ledger.reservedBytes();
    try std.testing.expectEqual(@as(u64, 2 * PG), admitted_bytes);
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());

    const n_wrapped = try sf.wire();
    try std.testing.expectEqual(@as(usize, 2), n_wrapped);
    try std.testing.expectEqual(@as(usize, 2), spy.adds);
    try std.testing.expectEqual(@as(usize, 1), spy.commits);
    try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.snapshot().wired_unreserved);

    // 2. Lower wired_limit to 1 page -> syncWiredToLedger unwires 1 window.
    _ = try facts.ledger.setWiredLimit(PG);
    ctx.holdContext().syncWiredToLedger();
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(usize, 1), spy.rems);

    // 3. Retain in-flight GPU refs to both wrapped windows across `sf.deinit()` (#1121 M33):
    //    `MappedBacking` keeps the mmap AND `reserved` (`2 * PG`) alive until the last in-flight
    //    `GpuHold` drops (preventing use-after-munmap and premature budget reuse), then releases both!
    const t0_inflight = try sf.wrapTensor("w0");
    const t1_inflight = try sf.wrapTensor("w1");
    const h0 = t0_inflight.owner.?;
    const h1 = t1_inflight.owner.?;
    h0.retain();
    h1.retain();

    sf.deinit();
    sf_deinited = true;
    try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes());
    h0.release();
    h1.release();
    ctx.deinit();
    ctx_deinited = true;
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.snapshot().wired_unreserved);
    try std.testing.expectEqual(@as(usize, 2), spy.rems);

    // 4. Starting with wired_limit = 1 page: wire wraps both windows, wires only 1.
    var ctx2 = try qs.Context.initFromDeviceAndStream(alloc, dev, queue);
    defer ctx2.deinit();
    var sf2 = try quickweights.SafetensorsFile.open(alloc, &ctx2, path);
    defer sf2.deinit();
    const adds_before = spy.adds;
    const n2 = try sf2.wire();
    try std.testing.expectEqual(@as(usize, 2), n2);
    try std.testing.expectEqual(adds_before + 1, spy.adds);
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes());
    // Both tensors remain usable via wrapTensor even though window 2 was not wired.
    _ = try sf2.wrapTensor("w0");
    _ = try sf2.wrapTensor("w1");
}

test "#1056 (N3): wiredHeadroom prevents futile MemPool trim when reserved fills budget" {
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

    // Two-limit profile (#1028): alloc_ceiling = 14 * SLAB (enough for allocations),
    // wired_ceiling = 10 * SLAB (tight residency limit).
    var prof = try makeUnifiedProfile(alloc, 16384, 16 * SLAB, 16 * SLAB, 10 * SLAB);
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

    var pool = try qs.MemPool.initWithHoldContext(alloc, dev, queue, hc);
    defer pool.deinit();

    // Pool one idle wired 64 KiB slab.
    const pb1 = try pool.acquireForGpu(SLAB);
    defer std.heap.c_allocator.free(pb1.buf.ptr.?[0..pb1.buf.len]);
    try std.testing.expect(pb1.buf.isWired());
    pool.release(pb1);

    // Reserve + wire 9 * SLAB of charged weights -> wired = 10 * SLAB (`wiredLimitHeadroom == 0`,
    // only 1 * SLAB of idle wired slabs exist in pool).
    var res9 = try facts.ledger.lease(9 * SLAB, .device);
    defer res9.release();
    try std.testing.expect(facts.ledger.tryReserveWired(9 * SLAB, true));
    var res9_wired = true;
    defer if (res9_wired) facts.ledger.releaseWired(9 * SLAB, true);
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredLimitHeadroom());

    // Acquiring 2 * SLAB cannot fit in wired_limit even if pb1 (1 * SLAB) were trimmed -> MUST NOT evict pb1!
    const rems_before = FakePool.rems.load(.acquire);
    const pb2 = try pool.acquireExactIdle(2 * SLAB);
    defer std.heap.c_allocator.free(pb2.buf.ptr.?[0..pb2.buf.len]);
    try std.testing.expect(!pb2.buf.isWired());
    try std.testing.expectEqual(rems_before, FakePool.rems.load(.acquire));
    try std.testing.expectEqual(@as(u64, 10 * SLAB), facts.ledger.wiredBytes());

    // Acquiring 1 * SLAB CAN fit by trimming idle pb1 -> evicts pb1 and wires pb3.
    const pb3 = try pool.acquireExactIdle(SLAB);
    defer std.heap.c_allocator.free(pb3.buf.ptr.?[0..pb3.buf.len]);
    try std.testing.expect(pb3.buf.isWired());
    try std.testing.expectEqual(rems_before + 1, FakePool.rems.load(.acquire));
    try std.testing.expectEqual(@as(u64, 10 * SLAB), facts.ledger.wiredBytes());
    pool.release(pb3);
    pool.release(pb2);

    // Charged weight windows filling a lowered `wired_limit` MUST NOT trigger futile idle-slab trim:
    // Release `res9`, pool one idle wired slab (`pb_idle`), wire 2 * SLAB of charged weight windows,
    // and lower `wired_limit` to 3 * SLAB (2 * SLAB charged + 1 * SLAB idle = 3 * SLAB).
    // Requesting 2 * SLAB cannot fit even if `pb_idle` were evicted -> `pb_idle` MUST stay wired
    // (0 removes, `wiredBytes == 3 * SLAB`).
    facts.ledger.releaseWired(9 * SLAB, true);
    res9_wired = false;
    res9.release();
    const pb_idle = try pool.acquireForGpu(SLAB);
    defer if (!pb_idle.from_pool) std.heap.c_allocator.free(pb_idle.buf.ptr.?[0..pb_idle.buf.len]);
    try std.testing.expect(pb_idle.buf.isWired());
    pool.release(pb_idle);
    try std.testing.expect(facts.ledger.tryReserveWired(2 * SLAB, true));
    defer facts.ledger.releaseWired(2 * SLAB, true);
    _ = try facts.ledger.setWiredLimit(3 * SLAB);
    try std.testing.expectEqual(@as(u64, 3 * SLAB), facts.ledger.wiredBytes());
    const rems_before_charged = FakePool.rems.load(.acquire);
    const pb4 = try pool.acquireExactIdle(2 * SLAB);
    defer std.heap.c_allocator.free(pb4.buf.ptr.?[0..pb4.buf.len]);
    try std.testing.expect(!pb4.buf.isWired());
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

    // Two-limit profile (#1028): alloc_ceiling = 3.5 * SLAB (allows allocating b1, b2, b3),
    // wired_ceiling = 2 * SLAB (only 2 slabs can be wired simultaneously across ctx1 + ctx2).
    var prof = try makeUnifiedProfile(alloc, 16384, 16 * SLAB, 4 * SLAB, 2 * SLAB);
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
    try std.testing.expect(b1.wire());
    try std.testing.expect(b2.wire());
    try std.testing.expect(!b3.wire()); // shared 2*SLAB ceiling reached across ctx1 + ctx2!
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
    try std.testing.expect(b3.wire());
    try std.testing.expectEqual(@as(u64, 2 * SLAB), facts.ledger.wiredBytes());

    b3.deinit();
    b2.deinit();
    ctx2.deinit();
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.snapshot().wired_unreserved);
}

const WeightsCloseSpy = struct {
    wrap_calls: usize = 0,
    fail_on_wrap_call: usize = 0,
    alloc_calls: usize = 0,
    release_calls: usize = 0,
    adds: usize = 0,
    rems: usize = 0,
    commits: usize = 0,
    uncommitted_removes: usize = 0,
    released_before_commit: usize = 0,
    last_event_was_commit: bool = false,
    released_while_resident: usize = 0,
    resident_set: std.AutoHashMapUnmanaged(usize, void) = .empty,
    allocated_slices: std.ArrayListUnmanaged([]u8) = .empty,

    fn deinit(self: *@This(), a: std.mem.Allocator) void {
        self.resident_set.deinit(a);
        for (self.allocated_slices.items) |s| std.heap.c_allocator.free(s);
        self.allocated_slices.deinit(a);
    }

    fn noopRel(_: *anyopaque) void {}

    fn wrapNoCopy(dev_raw: *anyopaque, ptr: *anyopaque, len: usize) Error!*anyopaque {
        _ = len;
        const s: *@This() = @ptrCast(@alignCast(dev_raw));
        s.wrap_calls += 1;
        if (s.fail_on_wrap_call != 0 and s.wrap_calls == s.fail_on_wrap_call) {
            return Error.BufferWrapFailed;
        }
        return ptr;
    }

    fn bufAlloc(dev_raw: *anyopaque, len: usize, domain: qs.MemoryDomain) Error!hal.RawBuffer {
        const s: *@This() = @ptrCast(@alignCast(dev_raw));
        const mem = std.heap.c_allocator.alloc(u8, len) catch return Error.OutOfMemory;
        s.allocated_slices.append(std.testing.allocator, mem) catch {
            std.heap.c_allocator.free(mem);
            return Error.OutOfMemory;
        };
        s.alloc_calls += 1;
        return .{ .raw = @ptrCast(mem.ptr), .host_ptr = mem.ptr, .len = len, .domain = domain };
    }

    fn bufRelease(raw: *anyopaque) void {
        if (g_spy) |s| {
            s.release_calls += 1;
            if (s.resident_set.contains(@intFromPtr(raw))) {
                s.released_while_resident += 1;
            }
            if (s.uncommitted_removes > 0) {
                s.released_before_commit += 1;
            }
        }
    }

    fn resAdd(q_raw: *anyopaque, buf_raw: *anyopaque) void {
        const s: *@This() = @ptrCast(@alignCast(q_raw));
        s.adds += 1;
        s.last_event_was_commit = false;
        s.resident_set.put(std.testing.allocator, @intFromPtr(buf_raw), {}) catch {};
    }

    fn resRem(q_raw: *anyopaque, buf_raw: *anyopaque) void {
        const s: *@This() = @ptrCast(@alignCast(q_raw));
        s.rems += 1;
        s.uncommitted_removes += 1;
        s.last_event_was_commit = false;
        _ = s.resident_set.remove(@intFromPtr(buf_raw));
    }

    fn resCommit(q_raw: *anyopaque) void {
        const s: *@This() = @ptrCast(@alignCast(q_raw));
        s.commits += 1;
        s.uncommitted_removes = 0;
        s.last_event_was_commit = true;
    }

    var g_spy: ?*@This() = null;
};

test "#395/#1121 P1: comptime API surface locks single-owner deinit() and unified GpuHold/Lease" {
    comptime {
        if (@hasDecl(quickweights.SafetensorsFile, "close")) @compileError("SafetensorsFile.close must be renamed to deinit() (#1121 D4)");
        if (@hasDecl(quickweights.SafetensorsFile, "parseBufferForDevice")) @compileError("SafetensorsFile.parseBufferForDevice must be replaced by parseBufferForContext()");
        if (@hasDecl(quickweights.ShardedSafetensors, "close")) @compileError("ShardedSafetensors.close must be renamed to deinit() (#1121 D4)");
        if (@hasDecl(quickweights.ShardedSafetensors, "deinitWithWraps")) @compileError("ShardedSafetensors.deinitWithWraps must be replaced by deinit()");
        if (@hasDecl(quickweights.ShardedSafetensors, "parseFromBuffersForDevice")) @compileError("ShardedSafetensors.parseFromBuffersForDevice must be replaced by parseFromBuffersForContext()");
        if (!@hasDecl(quickweights.SafetensorsFile, "deinit")) @compileError("SafetensorsFile.deinit must exist");
        if (!@hasDecl(quickweights.ShardedSafetensors, "deinit")) @compileError("ShardedSafetensors.deinit must exist");

        // #1121 P1 retired names must not exist on public surfaces.
        if (@hasDecl(qs, "Reservation")) @compileError("qs.Reservation must be replaced by qs.Lease");
        if (@hasDecl(qs, "BufferCharge")) @compileError("qs.BufferCharge must be replaced by qs.Lease");
        if (@hasDecl(qs.device_facts, "Reservation")) @compileError("device_facts.Reservation must be replaced by Lease");
        if (@hasDecl(qs.device_facts, "BufferCharge")) @compileError("device_facts.BufferCharge must be replaced by Lease");
        if (@hasDecl(qs.buffer, "BufferHold")) @compileError("buffer.BufferHold must be unified into GpuHold");
        if (@hasDecl(qs.buffer, "WrapEntry")) @compileError("buffer.WrapEntry must be unified into GpuHold");
        if (@hasDecl(qs.Buffer, "markResident")) @compileError("Buffer.markResident must be deleted");

        // #1121 P1 canonical primitives must be exported.
        if (!@hasDecl(qs, "Lease")) @compileError("qs.Lease must exist");
        if (!@hasDecl(qs, "LeaseDomain")) @compileError("qs.LeaseDomain must exist");
        if (!@hasDecl(qs, "GpuHold")) @compileError("qs.GpuHold must exist");
        if (!@hasDecl(qs, "MappedBacking")) @compileError("qs.MappedBacking must exist");
        if (!@hasDecl(qs, "ResidencyPolicy")) @compileError("qs.ResidencyPolicy must exist");
        if (!@hasDecl(qs, "ResidencyState")) @compileError("qs.ResidencyState must exist");
        if (!@hasDecl(qs, "EvictResult")) @compileError("qs.EvictResult must exist");
        if (!@hasDecl(qs.Buffer, "evict")) @compileError("Buffer.evict must exist");
    }
}

test "#395 (W02/W04): Context-bound close() evicts wraps, commits residency before release, and prevents stale address reuse" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    var spy: WeightsCloseSpy = .{};
    defer spy.deinit(alloc);
    WeightsCloseSpy.g_spy = &spy;
    defer WeightsCloseSpy.g_spy = null;

    var prof = try makeUnifiedProfile(alloc, PG, PG, 64 * 1024 * 1024, 64 * 1024 * 1024);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = WeightsCloseSpy.noopRel;
    vt.streamRelease = WeightsCloseSpy.noopRel;
    vt.bufferWrapHostNoCopy = WeightsCloseSpy.wrapNoCopy;
    vt.bufferRelease = WeightsCloseSpy.bufRelease;
    vt.residencyAdd = WeightsCloseSpy.resAdd;
    vt.residencyRemove = WeightsCloseSpy.resRem;
    vt.residencyCommit = WeightsCloseSpy.resCommit;
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&spy),
        .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = PG },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    const queue: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&spy) };
    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, queue);
    defer ctx.deinit();

    const hdr0 =
        \\{"w0":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ;
    const hdr1 =
        \\{"w1":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ;
    const pay = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const buf0 = try buildSafetensors(alloc, hdr0, &pay);
    defer alloc.free(buf0);
    const buf1 = try buildSafetensors(alloc, hdr1, &pay);
    defer alloc.free(buf1);

    const bufs = [_][]align(std.heap.page_size_min) const u8{ buf0, buf1 };
    var sharded = try quickweights.ShardedSafetensors.parseFromBuffersForContext(alloc, &ctx, &bufs);

    // W02: wireAll -> deinit() evicts both wraps and commits residency strictly before release.
    try std.testing.expectEqual(@as(usize, 2), try sharded.wireAll());
    try std.testing.expectEqual(@as(usize, 2), ctx.wraps.count());
    try std.testing.expectEqual(@as(usize, 2), spy.wrap_calls);
    try std.testing.expectEqual(@as(usize, 2), spy.adds);
    try std.testing.expectEqual(@as(usize, 0), spy.rems);

    sharded.deinit();
    sharded.deinit(); // idempotent

    try std.testing.expectEqual(@as(usize, 0), ctx.wraps.count());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(usize, 2), spy.rems);
    try std.testing.expectEqual(@as(usize, 2), spy.release_calls);
    try std.testing.expectEqual(@as(usize, 0), spy.released_while_resident);
    try std.testing.expectEqual(@as(usize, 0), spy.released_before_commit);
    try std.testing.expect(spy.last_event_was_commit);

    // W04: re-mounting a mapping at the EXACT same host addresses must wrap fresh (no stale WrapCache hit).
    var sharded2 = try quickweights.ShardedSafetensors.parseFromBuffersForContext(alloc, &ctx, &bufs);
    defer sharded2.deinit();
    const wraps_before = spy.wrap_calls;
    _ = try sharded2.wrapTensor("w0");
    try std.testing.expectEqual(wraps_before + 1, spy.wrap_calls);
    try std.testing.expectEqual(@as(usize, 1), ctx.wraps.count());
}

test "#395 (W06): partial failure in wireAll and multi-window wire rolls back wraps and residency" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    var spy: WeightsCloseSpy = .{ .fail_on_wrap_call = 2 };
    defer spy.deinit(alloc);
    WeightsCloseSpy.g_spy = &spy;
    defer WeightsCloseSpy.g_spy = null;

    var prof = try makeUnifiedProfile(alloc, PG, PG, 64 * 1024 * 1024, 64 * 1024 * 1024);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = WeightsCloseSpy.noopRel;
    vt.streamRelease = WeightsCloseSpy.noopRel;
    vt.bufferWrapHostNoCopy = WeightsCloseSpy.wrapNoCopy;
    vt.bufferRelease = WeightsCloseSpy.bufRelease;
    vt.residencyAdd = WeightsCloseSpy.resAdd;
    vt.residencyRemove = WeightsCloseSpy.resRem;
    vt.residencyCommit = WeightsCloseSpy.resCommit;
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&spy),
        .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = PG },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    const queue: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&spy) };
    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, queue);
    defer ctx.deinit();

    // Case A: multi-shard partial failure on 2nd shard in wireAll().
    const hdr0 =
        \\{"w0":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ;
    const hdr1 =
        \\{"w1":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ;
    const pay = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const buf0 = try buildSafetensors(alloc, hdr0, &pay);
    defer alloc.free(buf0);
    const buf1 = try buildSafetensors(alloc, hdr1, &pay);
    defer alloc.free(buf1);

    const bufs = [_][]align(std.heap.page_size_min) const u8{ buf0, buf1 };
    var sharded = try quickweights.ShardedSafetensors.parseFromBuffersForContext(alloc, &ctx, &bufs);
    defer sharded.deinit();

    try std.testing.expectError(Error.BufferWrapFailed, sharded.wireAll());
    try std.testing.expectEqual(@as(usize, 0), ctx.wraps.count());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(usize, 1), spy.adds);
    try std.testing.expectEqual(@as(usize, 1), spy.rems);
    try std.testing.expectEqual(@as(usize, 1), spy.release_calls);
    try std.testing.expectEqual(@as(usize, 0), spy.released_while_resident);
    try std.testing.expectEqual(@as(usize, 0), spy.released_before_commit);
    try std.testing.expect(spy.last_event_was_commit);

    // Case B: single-shard multi-window partial failure on 2nd page window in SafetensorsFile.wire().
    const hdr_multi =
        \\{"w0":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"w1":{"dtype":"F32","shape":[4],"data_offsets":[16384,16400]}}
    ;
    const pad_pay = try alloc.alloc(u8, PG + 16);
    defer alloc.free(pad_pay);
    @memset(pad_pay, 0);
    const buf_multi = try buildSafetensors(alloc, hdr_multi, pad_pay);
    defer alloc.free(buf_multi);

    spy.wrap_calls = 0;
    spy.fail_on_wrap_call = 2;
    spy.adds = 0;
    spy.rems = 0;
    spy.release_calls = 0;
    spy.last_event_was_commit = false;

    var sf_multi = try quickweights.SafetensorsFile.parseBufferForContext(alloc, &ctx, buf_multi, false);
    defer sf_multi.deinit();

    try std.testing.expectError(Error.BufferWrapFailed, sf_multi.wire());
    try std.testing.expectEqual(@as(usize, 0), ctx.wraps.count());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());
    try std.testing.expectEqual(@as(usize, 1), spy.adds);
    try std.testing.expectEqual(@as(usize, 1), spy.rems);
    try std.testing.expectEqual(@as(usize, 1), spy.release_calls);
    try std.testing.expectEqual(@as(usize, 0), spy.released_while_resident);
    try std.testing.expectEqual(@as(usize, 0), spy.released_before_commit);
    try std.testing.expect(spy.last_event_was_commit);
}

test "#395 (W08): AlignedWeightArena.deinit() automatically evicts residency and commits before release" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    var spy: WeightsCloseSpy = .{};
    defer spy.deinit(alloc);
    WeightsCloseSpy.g_spy = &spy;
    defer WeightsCloseSpy.g_spy = null;

    var prof = try makeUnifiedProfile(alloc, PG, 64 * 1024 * 1024, 64 * 1024 * 1024, 64 * 1024 * 1024);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = WeightsCloseSpy.noopRel;
    vt.streamRelease = WeightsCloseSpy.noopRel;
    vt.bufferAlloc = WeightsCloseSpy.bufAlloc;
    vt.bufferRelease = WeightsCloseSpy.bufRelease;
    vt.residencyAdd = WeightsCloseSpy.resAdd;
    vt.residencyRemove = WeightsCloseSpy.resRem;
    vt.residencyCommit = WeightsCloseSpy.resCommit;
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&spy),
        .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 64 * 1024 * 1024 },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    const queue: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&spy) };
    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, queue);
    defer ctx.deinit();

    const raw_w = [_]u8{ 0, 0, 0x80, 0x3F, 0, 0, 0, 0x40 }; // [1.0f, 2.0f]
    const shape = [_]i32{2};

    // Case A: idle slab is wired+auto-committed on creation and evicted+committed strictly before bufferRelease on arena.deinit().
    var arena = quickweights.AlignedWeightArena.initWithContext(alloc, &ctx);
    arena.next_slab_bytes = PG;
    _ = try arena.copyAligned(&raw_w, &shape, .float32);
    try std.testing.expectEqual(@as(usize, 1), spy.adds);
    try std.testing.expectEqual(@as(usize, 1), spy.commits);
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes());

    arena.deinit();
    try std.testing.expectEqual(@as(usize, 1), spy.rems);
    try std.testing.expectEqual(@as(usize, 1), spy.release_calls);
    try std.testing.expectEqual(@as(usize, 0), spy.released_while_resident);
    try std.testing.expectEqual(@as(usize, 0), spy.released_before_commit);
    try std.testing.expect(spy.last_event_was_commit);
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());

    // Case B: in-flight GPU ref defers eviction+release across arena.deinit(), then evicts before release on drop.
    var arena2 = quickweights.AlignedWeightArena.initWithContext(alloc, &ctx);
    arena2.next_slab_bytes = PG;
    const t_aligned = try arena2.copyAligned(&raw_w, &shape, .float32);
    const in_flight = t_aligned.owner.?;
    in_flight.retain();

    arena2.deinit();
    try std.testing.expectEqual(@as(usize, 1), spy.rems);
    try std.testing.expectEqual(@as(usize, 1), spy.release_calls);
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes());

    in_flight.release();
    try std.testing.expectEqual(@as(usize, 2), spy.rems);
    try std.testing.expectEqual(@as(usize, 2), spy.release_calls);
    try std.testing.expectEqual(@as(usize, 0), spy.released_while_resident);
    try std.testing.expectEqual(@as(usize, 0), spy.released_before_commit);
    try std.testing.expect(spy.last_event_was_commit);
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());
}

test "#1121 P1 (M18): Context.deinit evicts cached resident wraps before bufferRelease" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    var spy: WeightsCloseSpy = .{};
    defer spy.deinit(alloc);
    WeightsCloseSpy.g_spy = &spy;
    defer WeightsCloseSpy.g_spy = null;

    var prof = try makeUnifiedProfile(alloc, PG, 64 * 1024 * 1024, 64 * 1024 * 1024, 64 * 1024 * 1024);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = WeightsCloseSpy.noopRel;
    vt.streamRelease = WeightsCloseSpy.noopRel;
    vt.bufferWrapHostNoCopy = WeightsCloseSpy.wrapNoCopy;
    vt.bufferRelease = WeightsCloseSpy.bufRelease;
    vt.residencyAdd = WeightsCloseSpy.resAdd;
    vt.residencyRemove = WeightsCloseSpy.resRem;
    vt.residencyCommit = WeightsCloseSpy.resCommit;
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&spy),
        .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 64 * 1024 * 1024 },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    const queue: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&spy) };
    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, queue);

    const page_mem = try alloc.alignedAlloc(u8, .fromByteUnits(PG), PG);
    defer alloc.free(page_mem);
    @memset(page_mem, 0);

    const res = try ctx.wraps.wrapAndWire(dev, page_mem.ptr, PG, null);
    try std.testing.expect(res.wired);
    ctx.commitResidency();
    try std.testing.expectEqual(@as(usize, 1), spy.adds);
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes());

    // Context.deinit() MUST evict cached resident wraps and commit strictly before bufferRelease.
    ctx.deinit();
    try std.testing.expectEqual(@as(usize, 1), spy.rems);
    try std.testing.expectEqual(@as(usize, 1), spy.release_calls);
    try std.testing.expectEqual(@as(usize, 0), spy.released_while_resident);
    try std.testing.expectEqual(@as(usize, 0), spy.released_before_commit);
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());
}

test "#1121 P1 (M33): MappedBacking defers munmap and Lease release across in-flight holds (single and sharded)" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    var spy: WeightsCloseSpy = .{};
    defer spy.deinit(alloc);
    WeightsCloseSpy.g_spy = &spy;
    defer WeightsCloseSpy.g_spy = null;

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = WeightsCloseSpy.noopRel;
    vt.streamRelease = WeightsCloseSpy.noopRel;
    vt.bufferWrapHostNoCopy = WeightsCloseSpy.wrapNoCopy;
    vt.bufferRelease = WeightsCloseSpy.bufRelease;
    vt.residencyAdd = WeightsCloseSpy.resAdd;
    vt.residencyRemove = WeightsCloseSpy.resRem;
    vt.residencyCommit = WeightsCloseSpy.resCommit;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pay0 = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    const pay1 = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01, 0x02 };
    const hdr0 =
        \\{"w0":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    ;
    const hdr1 =
        \\{"w1":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    ;
    const b0 = try buildSafetensors(alloc, hdr0, &pay0);
    defer alloc.free(b0);
    const b1 = try buildSafetensors(alloc, hdr1, &pay1);
    defer alloc.free(b1);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "single.safetensors", .data = b0 });
    try tmp.dir.createDirPath(std.testing.io, "sharded");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded/s0.safetensors", .data = b0 });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded/s1.safetensors", .data = b1 });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "sharded/model.safetensors.index.json",
        .data =
        \\{"weight_map":{"w0":"s0.safetensors","w1":"s1.safetensors"}}
        ,
    });
    const single_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/single.safetensors", .{&tmp.sub_path});
    defer alloc.free(single_path);
    const sharded_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/sharded", .{&tmp.sub_path});
    defer alloc.free(sharded_dir);

    // 1. Single-file reload while CB holds wrapped window:
    //    Start with 2*PG ceiling to exercise unbacked WrapCache -> MappedBacking lease handoff
    //    (proving `attachBackingIfMissingLocked` releases the duplicate unbacked lease so reserved
    //    drops back to 1*PG), then narrow to 1*PG so reload refuses until in_flight drops.
    {
        var prof = try makeUnifiedProfile(alloc, PG, 64 * 1024 * 1024, null, 2 * PG);
        defer prof.deinit(alloc);
        const facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(facts);
        const dev: qs.Device = .{
            .vt = &vt,
            .raw = @ptrCast(&spy),
            .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 64 * 1024 * 1024 },
            .env = try qs.config.snapshot(),
            .facts = facts,
        };
        var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, .{ .vt = &vt, .raw = @ptrCast(&spy) });
        defer ctx.deinit();

        var sf = try quickweights.SafetensorsFile.open(alloc, &ctx, single_path);
        var sf_closed = false;
        defer if (!sf_closed) sf.deinit();
        try std.testing.expectEqual(@as(u64, PG), facts.ledger.reservedBytes());
        // Simulate prior unbacked WrapCache hit on the same address, then SafetensorsFile.wrapTensor
        // attaches MappedBacking onto the cached entry and releases the duplicate unbacked lease!
        _ = try ctx.wraps.wrapExternal(dev, @ptrCast(sf.data.ptr), sf.data.len);
        try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.reservedBytes());
        const t0 = try sf.wrapTensor("w0");
        try std.testing.expectEqual(@as(u64, PG), facts.ledger.reservedBytes());
        _ = facts.ledger.setAllocLimitReturningPrevious(PG);
        const in_flight = t0.owner.?;
        in_flight.retain();

        sf.deinit();
        sf_closed = true;
        // Mapping and Lease remain live while in_flight holds the wrapped window.
        try std.testing.expectEqual(@as(u64, PG), facts.ledger.reservedBytes());
        try std.testing.expectEqualSlices(u8, &pay0, @as([*]const u8, @ptrCast(t0.hostPtr().?))[0..pay0.len]);
        // Reload while in-flight refuses cleanly with MemoryBudgetExceeded.
        try std.testing.expectError(Error.MemoryBudgetExceeded, quickweights.SafetensorsFile.open(alloc, &ctx, single_path));

        // Dropping the in-flight GPU hold unmaps and releases Lease -> reload succeeds.
        in_flight.release();
        try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
        var reloaded = try quickweights.SafetensorsFile.open(alloc, &ctx, single_path);
        defer reloaded.deinit();
        try std.testing.expectEqualSlices(u8, &pay0, reloaded.getBytes("w0").?);
    }

    // 2. Multi-shard ShardedSafetensors: in-flight hold on shard 0 keeps shared MappedBacking
    //    (both shards + cumulative 2 * PG Lease) alive until completion.
    {
        var prof = try makeUnifiedProfile(alloc, PG, 64 * 1024 * 1024, null, 2 * PG);
        defer prof.deinit(alloc);
        const facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(facts);
        const dev: qs.Device = .{
            .vt = &vt,
            .raw = @ptrCast(&spy),
            .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 64 * 1024 * 1024 },
            .env = try qs.config.snapshot(),
            .facts = facts,
        };
        var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, .{ .vt = &vt, .raw = @ptrCast(&spy) });
        defer ctx.deinit();

        var sharded = try quickweights.ShardedSafetensors.openDir(alloc, &ctx, sharded_dir);
        try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.reservedBytes());
        const t0 = try sharded.wrapTensor("w0");
        const h0 = t0.owner.?;
        h0.retain();

        sharded.deinit();
        try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.reservedBytes());
        try std.testing.expectEqualSlices(u8, &pay0, @as([*]const u8, @ptrCast(t0.hostPtr().?))[0..pay0.len]);
        try std.testing.expectError(Error.MemoryBudgetExceeded, quickweights.ShardedSafetensors.openDir(alloc, &ctx, sharded_dir));

        h0.release();
        try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
        var reloaded = try quickweights.ShardedSafetensors.openDir(alloc, &ctx, sharded_dir);
        defer reloaded.deinit();
        try std.testing.expectEqualSlices(u8, &pay1, reloaded.getBytes("w1").?);
    }
}

test "#1121 P1 (N1): page-rounded admission overflow maps to MemoryBudgetExceeded with 0 mmaps" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr =
        \\{"w":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    ;
    const pay = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const st_bytes = try buildSafetensors(alloc, hdr, &pay);
    defer alloc.free(st_bytes);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ovf.safetensors", .data = st_bytes });
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/ovf.safetensors", .{&tmp.sub_path});
    defer alloc.free(path);

    // Use maxInt(u64) budget so an un-rounded size (`maxInt(u64) - 4`) would PASS budget admission
    // and invoke `mapFn`; only `alignUpChecked` overflow rejects it with `MemoryBudgetExceeded` and 0 mmaps.
    var prof = try makeUnifiedProfile(alloc, PG, std.math.maxInt(u64), null, std.math.maxInt(u64));
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    const vt = hal.stubVTable(.metal);
    var ctx = try qs.Context.initForTest(alloc, &vt, facts);
    defer ctx.deinit();

    const OvfHooks = struct {
        var map_calls: usize = 0;
        fn mapFn(_: *const @import("fsopen").File, _: usize) @import("fsopen").Error!@import("fsopen").MappedFile {
            map_calls += 1;
            return error.Io;
        }
        fn sizeOvf(_: ?*anyopaque, _: usize, _: u64) u64 {
            return std.math.maxInt(u64) - 4;
        }
    };
    OvfHooks.map_calls = 0;
    quickweights.weights.setTestHooks(.{ .map_fn = OvfHooks.mapFn, .size_override_fn = OvfHooks.sizeOvf });
    defer quickweights.weights.resetTestHooks();

    try std.testing.expectError(Error.MemoryBudgetExceeded, quickweights.SafetensorsFile.open(alloc, &ctx, path));
    try std.testing.expectEqual(@as(usize, 0), OvfHooks.map_calls);
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());

    // Round-after-hook order check (#1121 review finding 4): override returns a non-page-multiple
    // size `PG + 137` (larger than file.size); admission MUST round AFTER the hook to `2 * PG`
    // for both SafetensorsFile.open and ShardedSafetensors.openDir (kills round-before-hook mutant).
    const NonPageHook = struct {
        fn override(_: ?*anyopaque, _: usize, _: u64) u64 {
            return PG + 137;
        }
    };
    quickweights.weights.setTestHooks(.{ .size_override_fn = NonPageHook.override });

    {
        var sf = try quickweights.SafetensorsFile.open(alloc, &ctx, path);
        defer sf.deinit();
        try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.reservedBytes());
    }
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());

    try tmp.dir.createDirPath(std.testing.io, "sharded_round");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded_round/s0.safetensors", .data = st_bytes });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded_round/s1.safetensors", .data = st_bytes });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "sharded_round/model.safetensors.index.json",
        .data =
        \\{"weight_map":{"w0":"s0.safetensors","w1":"s1.safetensors"}}
        ,
    });
    // Rewrite s0/s1 with distinct tensor names matching weight_map.
    const hdr_w0 =
        \\{"w0":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    ;
    const hdr_w1 =
        \\{"w1":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    ;
    const b_w0 = try buildSafetensors(alloc, hdr_w0, &pay);
    defer alloc.free(b_w0);
    const b_w1 = try buildSafetensors(alloc, hdr_w1, &pay);
    defer alloc.free(b_w1);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded_round/s0.safetensors", .data = b_w0 });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded_round/s1.safetensors", .data = b_w1 });
    const sharded_round_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/sharded_round", .{&tmp.sub_path});
    defer alloc.free(sharded_round_dir);

    {
        var sharded = try quickweights.ShardedSafetensors.openDir(alloc, &ctx, sharded_round_dir);
        defer sharded.deinit();
        try std.testing.expectEqual(@as(u64, 4 * PG), facts.ledger.reservedBytes());
    }
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
}

test "#1121 P1 (D5): discrete LeaseDomain.host_mapped is independent of VRAM and residencyAdd==null is 0-charge no-op" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;
    const gib: u64 = 1024 * 1024 * 1024;

    var prof: qd.DeviceProfile = .{};
    defer prof.deinit(alloc);
    try prof.setField(alloc, .os, .linux, .host);
    try prof.setField(alloc, .vendor, .nvidia, .host);
    try prof.setField(alloc, .unified_memory, false, .host);
    try prof.setField(alloc, .page_size, PG, .host);
    try prof.setField(alloc, .max_buffer_bytes, 24 * gib, .host);
    try prof.setField(alloc, .total_memory_bytes, 24 * gib, .host);
    try prof.setField(alloc, .recommended_working_set_bytes, 21 * gib, .host);

    // 128 GiB host RAM -> host_mapped_budget = 128 - 16 = 112 GiB, distinct from 21 GiB VRAM budget.
    const facts = try qs.device_facts.initForTestWithHostMemory(&prof, 128 * gib);
    defer qs.device_facts.deinitForTest(facts);

    try std.testing.expectEqual(@as(u64, 21 * gib), facts.ledger.budgetBytes());
    try std.testing.expectEqual(@as(u64, 112 * gib), facts.ledger.hostMappedBudgetBytes());

    const MockDiscrete = struct {
        var seq: usize = 0;
        fn noopRel(_: *anyopaque) void {}
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) Error!hal.RawBuffer {
            seq += 1;
            return .{ .raw = @ptrFromInt(0x40000 + seq * 64), .host_ptr = null, .len = len, .domain = domain };
        }
    };
    MockDiscrete.seq = 0;

    var vt = hal.stubVTable(.cuda);
    vt.deviceRelease = MockDiscrete.noopRel;
    vt.streamRelease = MockDiscrete.noopRel;
    vt.bufferAlloc = MockDiscrete.bufAlloc;
    vt.bufferRelease = MockDiscrete.noopRel;
    // Discrete CUDA: residencyAdd == null -> wire is 0-charge no-op.
    try std.testing.expect(vt.residencyAdd == null);

    var dummy: u8 = 0;
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .cuda, .has_unified_memory = false, .max_buffer_bytes = 24 * gib },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, .{ .vt = &vt, .raw = @ptrCast(&dummy) });
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr =
        \\{"w":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    ;
    const pay = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const st_bytes = try buildSafetensors(alloc, hdr, &pay);
    defer alloc.free(st_bytes);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "disc.safetensors", .data = st_bytes });
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/disc.safetensors", .{&tmp.sub_path});
    defer alloc.free(path);

    const hdr_d0 =
        \\{"w0":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    ;
    const hdr_d1 =
        \\{"w1":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    ;
    const bd0 = try buildSafetensors(alloc, hdr_d0, &pay);
    defer alloc.free(bd0);
    const bd1 = try buildSafetensors(alloc, hdr_d1, &pay);
    defer alloc.free(bd1);
    try tmp.dir.createDirPath(std.testing.io, "disc_sharded");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "disc_sharded/s0.safetensors", .data = bd0 });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "disc_sharded/s1.safetensors", .data = bd1 });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "disc_sharded/model.safetensors.index.json",
        .data =
        \\{"weight_map":{"w0":"s0.safetensors","w1":"s1.safetensors"}}
        ,
    });
    const sharded_disc_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/disc_sharded", .{&tmp.sub_path});
    defer alloc.free(sharded_disc_dir);

    // 1. SafetensorsFile.open charges host_mapped_reserved ONLY (0 VRAM reserved).
    var sf = try quickweights.SafetensorsFile.open(alloc, &ctx, path);
    var sf_closed = false;
    defer if (!sf_closed) sf.deinit();
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.hostMappedReservedBytes());

    // 1b. ShardedSafetensors.openDir also charges host_mapped_reserved ONLY (0 VRAM reserved).
    var sharded_disc = try quickweights.ShardedSafetensors.openDir(alloc, &ctx, sharded_disc_dir);
    var sharded_disc_closed = false;
    defer if (!sharded_disc_closed) sharded_disc.deinit();
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(u64, 3 * PG), facts.ledger.hostMappedReservedBytes());

    // 2. Policy=.never device buffers charge VRAM reserved ONLY (host_mapped_reserved unchanged) and bind ctx.holdContext().
    var kv_lease = try facts.ledger.lease(2 * PG, .device);
    errdefer kv_lease.release();
    var kv_k = try ctx.allocBufferWithPolicy(2048, .never, &kv_lease);
    errdefer kv_k.deinit();
    var kv_v = try ctx.allocBufferWithPolicy(2048, .never, &kv_lease);
    kv_lease.release();
    var kv_closed = false;
    defer if (!kv_closed) {
        kv_v.deinit();
        kv_k.deinit();
    };
    try std.testing.expectEqual(ctx.holdContext(), kv_k.ownerHold().?.ctx);
    try std.testing.expectEqual(qs.ResidencyPolicy.never, kv_k.hold.?.policy);
    try std.testing.expectEqual(@as(u64, 4096), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(u64, 3 * PG), facts.ledger.hostMappedReservedBytes());

    // 3. Buffer wire on residencyAdd == null is a 0-charge no-op (while buffer alloc itself is leased).
    var b = try ctx.allocBuffer(PG);
    var b_closed = false;
    defer if (!b_closed) b.deinit();
    try std.testing.expect(!b.wire());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());
    const ev = b.evict();
    try std.testing.expect(!ev.was_wired);
    try std.testing.expect(ev.safe_to_purge);

    b.deinit();
    b_closed = true;
    kv_v.deinit();
    kv_k.deinit();
    kv_closed = true;
    sharded_disc.deinit();
    sharded_disc_closed = true;
    sf.deinit();
    sf_closed = true;
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.hostMappedReservedBytes());

    // 4. Discrete GPU with unprobed host RAM (host_memory_bytes == 0) MUST fail closed to 0
    //    instead of silently falling back to VRAM (`profile.total_memory_bytes`).
    const facts_no_host = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts_no_host);
    try std.testing.expectEqual(@as(u64, 21 * gib), facts_no_host.ledger.budgetBytes());
    try std.testing.expectEqual(@as(u64, 0), facts_no_host.ledger.hostMappedBudgetBytes());
    const dev_no_host: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .cuda, .has_unified_memory = false, .max_buffer_bytes = 24 * gib },
        .env = try qs.config.snapshot(),
        .facts = facts_no_host,
    };
    var ctx_no_host = try qs.Context.initFromDeviceAndStream(alloc, dev_no_host, .{ .vt = &vt, .raw = @ptrCast(&dummy) });
    defer ctx_no_host.deinit();
    try std.testing.expectError(Error.MemoryBudgetExceeded, quickweights.SafetensorsFile.open(alloc, &ctx_no_host, path));
}

test "#1121 P1 (M06/G2): Buffer.evict EvictResult, ResidencyPolicy.never, and ResidencyState.denied_tracked" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    var spy: WeightsCloseSpy = .{};
    defer spy.deinit(alloc);
    WeightsCloseSpy.g_spy = &spy;
    defer WeightsCloseSpy.g_spy = null;

    var prof = try makeUnifiedProfile(alloc, PG, 64 * 1024 * 1024, 64 * 1024 * 1024, 64 * 1024 * 1024);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = WeightsCloseSpy.noopRel;
    vt.streamRelease = WeightsCloseSpy.noopRel;
    vt.bufferAlloc = WeightsCloseSpy.bufAlloc;
    vt.bufferRelease = WeightsCloseSpy.bufRelease;
    vt.residencyAdd = WeightsCloseSpy.resAdd;
    vt.residencyRemove = WeightsCloseSpy.resRem;
    vt.residencyCommit = WeightsCloseSpy.resCommit;
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&spy),
        .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 64 * 1024 * 1024 },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, .{ .vt = &vt, .raw = @ptrCast(&spy) });
    defer ctx.deinit();

    // 1. Unwired buffer -> was_wired=false, safe_to_purge=true.
    var b1 = try ctx.allocBuffer(PG);
    defer b1.deinit();
    try std.testing.expectEqual(qs.EvictResult{ .was_wired = false, .safe_to_purge = true }, b1.evict());

    // 2. Wired buffer while owner open -> was_wired=true, safe_to_purge=true; idempotent second call -> was_wired=false.
    try std.testing.expect(b1.wire());
    try std.testing.expectEqual(qs.ResidencyState.wired, b1.hold.?.residency_slot.state.load(.acquire));
    try std.testing.expectEqual(qs.EvictResult{ .was_wired = true, .safe_to_purge = true }, b1.evict());
    try std.testing.expectEqual(qs.ResidencyState.unwired, b1.hold.?.residency_slot.state.load(.acquire));
    try std.testing.expectEqual(qs.EvictResult{ .was_wired = false, .safe_to_purge = true }, b1.evict());

    // 3. syncWiredToLedger LIFO unwire transitions .wired -> .denied_tracked, and grow transitions back -> .wired.
    try std.testing.expect(b1.wire());
    _ = try facts.ledger.setWiredLimit(0);
    ctx.holdContext().syncWiredToLedger();
    try std.testing.expectEqual(qs.ResidencyState.denied_tracked, b1.hold.?.residency_slot.state.load(.acquire));
    try std.testing.expect(!b1.isWired());
    _ = try facts.ledger.setWiredLimit(64 * 1024 * 1024);
    ctx.holdContext().syncWiredToLedger();
    try std.testing.expectEqual(qs.ResidencyState.wired, b1.hold.?.residency_slot.state.load(.acquire));
    try std.testing.expect(b1.isWired());

    // 4. ResidencyPolicy.never on allocBufferWithPolicy refuses wiring unconditionally.
    var lease = try facts.ledger.lease(PG, .device);
    defer lease.release();
    var cov = try ctx.allocBufferWithPolicy(PG, .never, &lease);
    defer cov.deinit();
    try std.testing.expectEqual(ctx.holdContext(), cov.ownerHold().?.ctx);
    try std.testing.expectEqual(qs.ResidencyPolicy.never, cov.hold.?.policy);
    try std.testing.expect(!cov.wire());
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes()); // only b1

    // 5. Wired buffer evicted AFTER closeOwner() -> was_wired=true, safe_to_purge=false.
    var ctx2 = try qs.Context.initFromDeviceAndStream(alloc, dev, .{ .vt = &vt, .raw = @ptrCast(&spy) });
    defer ctx2.deinit();
    var b2 = try ctx2.allocBuffer(PG);
    defer b2.deinit();
    try std.testing.expect(b2.wire());
    ctx2.holdContext().closeOwner();
    try std.testing.expectEqual(qs.EvictResult{ .was_wired = true, .safe_to_purge = false }, b2.evict());
}

test "#1121 P1 (M08): WrapCache.deinit drops entries strictly outside WrapCache.mu" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    const LockSpy = struct {
        var wraps_ptr: ?*qs.WrapCache = null;
        var rem_calls: usize = 0;
        var rel_calls: usize = 0;
        var rem_saw_locked: usize = 0;
        var rel_saw_locked: usize = 0;

        fn probeUnlocked(saw_locked: *usize) void {
            const w = wraps_ptr orelse return;
            if (std.c.pthread_mutex_trylock(&w.mu) == .SUCCESS) {
                _ = std.c.pthread_mutex_unlock(&w.mu);
            } else {
                saw_locked.* += 1;
            }
        }

        fn wrapNoCopy(_: *anyopaque, ptr: *anyopaque, _: usize) Error!*anyopaque {
            return ptr;
        }
        fn bufRelease(_: *anyopaque) void {
            rel_calls += 1;
            probeUnlocked(&rel_saw_locked);
        }
        fn resAdd(_: *anyopaque, _: *anyopaque) void {}
        fn resRem(_: *anyopaque, _: *anyopaque) void {
            rem_calls += 1;
            probeUnlocked(&rem_saw_locked);
        }
        fn resCommit(_: *anyopaque) void {}
    };
    LockSpy.wraps_ptr = null;
    LockSpy.rem_calls = 0;
    LockSpy.rel_calls = 0;
    LockSpy.rem_saw_locked = 0;
    LockSpy.rel_saw_locked = 0;
    defer LockSpy.wraps_ptr = null;

    var prof = try makeUnifiedProfile(alloc, PG, 64 * 1024 * 1024, 64 * 1024 * 1024, 64 * 1024 * 1024);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var vt = hal.stubVTable(.metal);
    vt.bufferWrapHostNoCopy = LockSpy.wrapNoCopy;
    vt.bufferRelease = LockSpy.bufRelease;
    vt.residencyAdd = LockSpy.resAdd;
    vt.residencyRemove = LockSpy.resRem;
    vt.residencyCommit = LockSpy.resCommit;

    var dummy: u8 = 0;
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 64 * 1024 * 1024 },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    const hc = try qs.HoldContext.createForQueue(&dummy, LockSpy.resAdd, LockSpy.resRem, LockSpy.resCommit, &facts.ledger);
    defer hc.destroy();

    const page_mem = try alloc.alignedAlloc(u8, .fromByteUnits(PG), PG);
    defer alloc.free(page_mem);
    @memset(page_mem, 0);

    var wraps = qs.WrapCache.initWithVTableAndHoldContext(alloc, &vt, hc);
    LockSpy.wraps_ptr = &wraps;
    const res = try wraps.wrapAndWire(dev, page_mem.ptr, PG, null);
    try std.testing.expect(res.wired);

    // On unmodified main, WrapCache.deinit holds `wraps.mu` across `hold.release()`, so
    // `pthread_mutex_trylock(&wraps.mu)` returns `.BUSY` inside both `residencyRemove` and
    // `bufferRelease`. After M08 fix, both callbacks run strictly outside `wraps.mu`.
    wraps.deinit();
    try std.testing.expectEqual(@as(usize, 1), LockSpy.rem_calls);
    try std.testing.expectEqual(@as(usize, 1), LockSpy.rel_calls);
    try std.testing.expectEqual(@as(usize, 0), LockSpy.rem_saw_locked);
    try std.testing.expectEqual(@as(usize, 0), LockSpy.rel_saw_locked);
}

test "#1121 P2 (M24 + discrete AlignedWeightArena): CUDA warmSpecsImpl requests unified_shared and discrete copyAligned uses copyFromHost" {
    const alloc = std.testing.allocator;
    const PG: usize = 4096;

    const CudaSpy = struct {
        var alloc_domains: [8]qs.MemoryDomain = @splat(.device_local);
        var alloc_count: usize = 0;
        var h2d_calls: usize = 0;
        var last_h2d_off: usize = 0;
        var last_h2d_bytes: [16]u8 = @splat(0);
        var backing: [262144]u8 align(4096) = @splat(0xEE);

        fn reset() void {
            alloc_count = 0;
            h2d_calls = 0;
            last_h2d_off = 0;
            @memset(&last_h2d_bytes, 0);
            @memset(&backing, 0xEE);
        }

        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) Error!hal.RawBuffer {
            if (alloc_count < alloc_domains.len) {
                alloc_domains[alloc_count] = domain;
            }
            alloc_count += 1;
            return .{
                .raw = @ptrFromInt(0x80000 + alloc_count * 64),
                .host_ptr = if (domain == .unified_shared) @ptrCast(&backing) else null,
                .len = len,
                .domain = domain,
            };
        }
        fn bufRelease(_: *anyopaque) void {}
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, dst_len: usize, dst_off: usize, src: []const u8) Error!void {
            if (dst_off + src.len > dst_len) return Error.InvalidShape;
            h2d_calls += 1;
            last_h2d_off = dst_off;
            const n = @min(src.len, last_h2d_bytes.len);
            @memcpy(last_h2d_bytes[0..n], src[0..n]);
        }
    };
    CudaSpy.reset();

    var prof: qd.DeviceProfile = .{};
    defer prof.deinit(alloc);
    try prof.setField(alloc, .page_size, PG, .host);
    try prof.setField(alloc, .total_memory_bytes, 24 * 1024 * 1024 * 1024, .host);
    try prof.setField(alloc, .max_buffer_bytes, 24 * 1024 * 1024 * 1024, .host);
    try prof.setField(alloc, .recommended_working_set_bytes, 21 * 1024 * 1024 * 1024, .host);
    try prof.setField(alloc, .unified_memory, false, .host);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var vt = hal.stubVTable(.cuda);
    vt.bufferAlloc = CudaSpy.bufAlloc;
    vt.bufferRelease = CudaSpy.bufRelease;
    vt.copyH2D = CudaSpy.copyH2D;

    var ctx = try qs.Context.initForTest(alloc, &vt, facts);
    defer ctx.deinit();
    // Match real built-in CUDA (`src/backend/cuda.zig:78`): discrete VRAM (`has_unified_memory = false`).
    ctx.dev.info.has_unified_memory = false;

    // 1. M24: MemPool.warmSpecsImpl on CUDA MUST allocate `.unified_shared` and fault every 4 KiB page.
    const pool = try ctx.createPool(alloc);
    defer pool.deinit();
    const specs = [_]qs.MemPool.WarmSpec{.{ .bytes = 65536, .count = 1 }};
    const warmed = pool.warmSpecs(&specs, 256 * 1024);
    try std.testing.expectEqual(@as(usize, 65536), warmed);
    try std.testing.expectEqual(@as(usize, 1), CudaSpy.alloc_count);
    try std.testing.expectEqual(qs.MemoryDomain.unified_shared, CudaSpy.alloc_domains[0]);
    // Page 0 and page 1 (4 KiB offset, strictly below 16 KiB Apple page stride) were both touched.
    try std.testing.expectEqual(@as(u8, 0), CudaSpy.backing[0]);
    try std.testing.expectEqual(@as(u8, 0), CudaSpy.backing[4096]);

    // 2. Discrete AlignedWeightArena allocates `.device_local` and uploads via `copyFromHost` (`host_ptr == null`).
    var warena = quickweights.AlignedWeightArena.initWithContext(alloc, &ctx);
    warena.next_slab_bytes = PG;
    defer warena.deinit();
    const payload = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    const t = try warena.copyAligned(&payload, &.{2}, .float32);
    try std.testing.expect(t.hostPtr() == null);
    try std.testing.expectEqual(@as(usize, 0), t.byteOffset());
    try std.testing.expectEqual(@as(usize, 2), CudaSpy.alloc_count);
    try std.testing.expectEqual(qs.MemoryDomain.device_local, CudaSpy.alloc_domains[1]);
    try std.testing.expectEqual(@as(usize, 1), CudaSpy.h2d_calls);
    try std.testing.expectEqualSlices(u8, &payload, CudaSpy.last_h2d_bytes[0..payload.len]);
}

test "#1121 P3: inline GpuHold(.external) single drop order, wireTracked auto-rewire, and MemoryLedger wired_limit ownership" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    const OrderSpy = struct {
        var events: [16]u8 = @splat(0);
        var count: usize = 0;

        fn push(code: u8) void {
            if (count < events.len) {
                events[count] = code;
                count += 1;
            }
        }
        fn resAdd(_: *anyopaque, _: *anyopaque) void {
            push('A');
        }
        fn resRem(_: *anyopaque, _: *anyopaque) void {
            push('R');
        }
        fn resCommit(_: *anyopaque) void {
            push('C');
        }
        var next_buf_id: usize = 0xD000_0000;
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) Error!hal.RawBuffer {
            next_buf_id += 0x1000;
            return .{ .raw = @ptrFromInt(next_buf_id), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufRelease(_: *anyopaque) void {
            push('B');
        }
        fn extDtor(_: ?*anyopaque) callconv(.c) void {
            push('D');
        }
        fn ownerDrop(ctx_ptr: ?*anyopaque) void {
            push('O');
            const c: *InlineBox = @ptrCast(@alignCast(ctx_ptr.?));
            std.heap.c_allocator.destroy(c);
        }

        const InlineBox = struct {
            gpu_hold: qs.buffer.GpuHold,
        };
    };
    OrderSpy.count = 0;

    var prof: qd.DeviceProfile = .{};
    defer prof.deinit(alloc);
    try prof.setField(alloc, .page_size, PG, .host);
    try prof.setField(alloc, .total_memory_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .recommended_working_set_bytes, 4 * PG, .host);
    try prof.setField(alloc, .unified_memory, true, .host);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var vt = hal.stubVTable(.metal);
    vt.bufferAlloc = OrderSpy.bufAlloc;
    vt.residencyAdd = OrderSpy.resAdd;
    vt.residencyRemove = OrderSpy.resRem;
    vt.residencyCommit = OrderSpy.resCommit;
    vt.bufferRelease = OrderSpy.bufRelease;

    var ctx = try qs.Context.initForTest(alloc, &vt, facts);
    defer ctx.deinit();

    // 1. MemoryLedger single-owner explicit wired_limit parity (no Runtime shadow atomic):
    //    first call returns 0; over-budget call refuses without mutating; reset restores budget + prev==0.
    try std.testing.expectEqual(@as(u64, 4 * PG), facts.ledger.wiredLimit());
    try std.testing.expectEqual(@as(u64, 0), try facts.ledger.setWiredLimitReturningExplicit(0));
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredLimit());
    try std.testing.expectError(Error.MemoryBudgetExceeded, facts.ledger.setWiredLimitReturningExplicit(5 * PG));
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredLimit());

    // 2. Inline GpuHold(.external): wireTracked under limit=0 enters .denied_tracked; raising limit
    //    auto-wires via syncWiredToLedger; release runs exact order: R -> C -> B -> D -> O.
    const box = try std.heap.c_allocator.create(OrderSpy.InlineBox);
    const fake_raw: *anyopaque = @ptrFromInt(0xCAFE_0000);
    box.* = .{
        .gpu_hold = qs.buffer.GpuHold.initExternalInline(
            &vt,
            fake_raw,
            PG,
            ctx.holdContext(),
            .allow,
            @ptrFromInt(0xBEEF_0000),
            OrderSpy.extDtor,
            OrderSpy.ownerDrop,
            @ptrCast(box),
        ),
    };

    try std.testing.expect(!box.gpu_hold.wireTracked());
    try std.testing.expectEqual(qs.ResidencyState.denied_tracked, box.gpu_hold.residency_slot.state.load(.acquire));

    try std.testing.expectEqual(@as(u64, 0), try facts.ledger.setWiredLimitReturningExplicit(2 * PG));
    ctx.holdContext().syncWiredToLedger();
    try std.testing.expect(box.gpu_hold.isWired());
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.wiredBytes());

    // Reset events before release so we assert the exact drop sequence: R -> C -> B -> D -> O.
    OrderSpy.count = 0;
    box.gpu_hold.hold.release();
    try std.testing.expectEqualStrings("RCBDO", OrderSpy.events[0..OrderSpy.count]);
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.wiredBytes());

    // 3. resetWiredLimitToDefault restores budget and resets explicit return to 0.
    try std.testing.expectEqual(@as(u64, 2 * PG), try facts.ledger.setWiredLimitReturningExplicit(PG));
    facts.ledger.resetWiredLimitToDefault();
    try std.testing.expectEqual(@as(u64, 4 * PG), facts.ledger.wiredLimit());
    try std.testing.expectEqual(@as(u64, 0), try facts.ledger.setWiredLimitReturningExplicit(2 * PG));

    // 4. Buffer.evictAtOwnerTeardown works both before closeOwner() (live gate) and after closeOwner()
    //    (direct owner-teardown eviction + commit).
    var live_buf = try ctx.allocBuffer(PG);
    defer live_buf.deinit();
    try std.testing.expect(live_buf.wire());
    OrderSpy.count = 0;
    live_buf.evictAtOwnerTeardown();
    try std.testing.expect(!live_buf.isWired());
    try std.testing.expectEqualStrings("RC", OrderSpy.events[0..OrderSpy.count]);

    var closed_ctx = try qs.Context.initForTest(alloc, &vt, facts);
    defer closed_ctx.deinit();
    var td_buf = try closed_ctx.allocBuffer(PG);
    defer td_buf.deinit();
    try std.testing.expect(td_buf.wire());
    closed_ctx.holdContext().closeOwner();
    OrderSpy.count = 0;
    td_buf.evictAtOwnerTeardown();
    try std.testing.expect(!td_buf.isWired());
    try std.testing.expectEqualStrings("RC", OrderSpy.events[0..OrderSpy.count]);
}

test "#1028: two-limit alloc_ceiling vs wired_ceiling table with 4..32 GiB macOS reserve" {
    const alloc = std.testing.allocator;
    const gib: u64 = 1024 * 1024 * 1024;
    const mib: u64 = 1024 * 1024;

    // 1. 16 GiB Mac: 4 GiB OS reserve floor -> alloc_ceiling = 12 GiB.
    {
        // Stock ws (~10.7 GiB) < 12 GiB: wired_ceiling = ws, alloc_ceiling = 12 GiB.
        const stock_ws = 10956 * mib;
        var p = try makeUnifiedProfile(alloc, 16384, 8 * gib, 16 * gib, stock_ws);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 12 * gib), f.ledger.allocCeilingBytes());
        try std.testing.expectEqual(@as(u64, 12 * gib), f.ledger.effectiveAllocLimitBytes());
        try std.testing.expectEqual(stock_ws, f.ledger.budgetBytes());
        try std.testing.expectEqual(stock_ws, f.ledger.wiredLimit());
    }
    {
        // Raised iogpu.wired_limit_mb (15 GiB) -> both ceilings clamp to 12 GiB.
        var p = try makeUnifiedProfile(alloc, 16384, 8 * gib, 16 * gib, 15 * gib);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 12 * gib), f.ledger.allocCeilingBytes());
        try std.testing.expectEqual(@as(u64, 12 * gib), f.ledger.budgetBytes());
    }

    // 2. 64 GiB Mac: 8 GiB reserve -> alloc_ceiling = 56 GiB; stock ws = 48 GiB.
    {
        var p = try makeUnifiedProfile(alloc, 16384, 32 * gib, 64 * gib, 48 * gib);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 56 * gib), f.ledger.allocCeilingBytes());
        try std.testing.expectEqual(@as(u64, 48 * gib), f.ledger.budgetBytes());
    }

    // 3. 128 GiB Mac: 16 GiB reserve -> alloc_ceiling = 112 GiB; stock ws = 96 GiB.
    {
        var p = try makeUnifiedProfile(alloc, 16384, 64 * gib, 128 * gib, 96 * gib);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 112 * gib), f.ledger.allocCeilingBytes());
        try std.testing.expectEqual(@as(u64, 96 * gib), f.ledger.budgetBytes());
    }

    // 4. 512 GiB Mac (m512, wired_limit_mb=512000 = 500 GiB): 32 GiB reserve -> both 480 GiB.
    {
        var p = try makeUnifiedProfile(alloc, 16384, 256 * gib, 512 * gib, 500 * gib);
        defer p.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.allocCeilingBytes());
        try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.budgetBytes());
    }
}

test "#1028: PS-5 Buffer.alloc and PS-4 unbacked wrap fail with OutOfMemory BEFORE backend calls" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    var spy: WeightsCloseSpy = .{};
    defer spy.deinit(alloc);
    WeightsCloseSpy.g_spy = &spy;
    defer WeightsCloseSpy.g_spy = null;

    // Small fake ceiling: 3 * PG (48 KiB), never near real RAM.
    var prof = try makeUnifiedProfile(alloc, PG, 64 * PG, null, 3 * PG);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = WeightsCloseSpy.noopRel;
    vt.streamRelease = WeightsCloseSpy.noopRel;
    vt.bufferAlloc = WeightsCloseSpy.bufAlloc;
    vt.bufferWrapHostNoCopy = WeightsCloseSpy.wrapNoCopy;
    vt.bufferRelease = WeightsCloseSpy.bufRelease;
    vt.residencyAdd = WeightsCloseSpy.resAdd;
    vt.residencyRemove = WeightsCloseSpy.resRem;
    vt.residencyCommit = WeightsCloseSpy.resCommit;

    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&spy),
        .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 64 * PG },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, .{ .vt = &vt, .raw = @ptrCast(&spy) });
    defer ctx.deinit();

    // 1. PS-5: alloc 2*PG succeeds; second 2*PG fails with OutOfMemory BEFORE bufferAlloc is called!
    var b1 = try ctx.allocBuffer(2 * PG);
    try std.testing.expectEqual(@as(usize, 1), spy.alloc_calls);
    try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.allocHeadroom());

    try std.testing.expectError(Error.OutOfMemory, ctx.allocBuffer(2 * PG));
    try std.testing.expectEqual(@as(usize, 1), spy.alloc_calls); // ZERO backend alloc on OOM!
    try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.reservedBytes());

    // 2. PS-4: unbacked WrapCache.wrapExternal takes remaining 1*PG; next 1*PG fails BEFORE wrapNoCopy!
    const host_pages = try alloc.alignedAlloc(u8, .fromByteUnits(PG), 2 * PG);
    defer alloc.free(host_pages);
    @memset(host_pages, 0);

    _ = try ctx.wraps.wrapExternal(dev, host_pages.ptr, PG);
    try std.testing.expectEqual(@as(usize, 1), spy.wrap_calls);
    try std.testing.expectEqual(@as(u64, 3 * PG), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.allocHeadroom());

    try std.testing.expectError(Error.OutOfMemory, ctx.wraps.wrapExternal(dev, host_pages.ptr + PG, PG));
    try std.testing.expectEqual(@as(usize, 1), spy.wrap_calls); // ZERO backend wrap on OOM!

    try std.testing.expectError(Error.OutOfMemory, qs.buffer.wrapHostRange(dev, host_pages.ptr + PG, PG, .round_out));
    try std.testing.expectEqual(@as(usize, 1), spy.wrap_calls);

    // 3. Releasing b1 restores 2*PG headroom so subsequent alloc succeeds.
    b1.deinit();
    try std.testing.expectEqual(@as(u64, PG), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.allocHeadroom());
    var b2 = try ctx.allocBuffer(2 * PG);
    defer b2.deinit();
    try std.testing.expectEqual(@as(usize, 2), spy.alloc_calls);
}

test "#1028: MemPool evicts idle slabs on allocHeadroom miss and fails cleanly when live fills ceiling" {
    const alloc = std.testing.allocator;
    const SLAB: usize = 64 * 1024;

    var spy: WeightsCloseSpy = .{};
    defer spy.deinit(alloc);
    WeightsCloseSpy.g_spy = &spy;
    defer WeightsCloseSpy.g_spy = null;

    // Small fake ceiling: 3 * SLAB (192 KiB).
    var prof = try makeUnifiedProfile(alloc, 16384, 16 * SLAB, null, 3 * SLAB);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = WeightsCloseSpy.noopRel;
    vt.streamRelease = WeightsCloseSpy.noopRel;
    vt.bufferAlloc = WeightsCloseSpy.bufAlloc;
    vt.bufferRelease = WeightsCloseSpy.bufRelease;
    vt.residencyAdd = WeightsCloseSpy.resAdd;
    vt.residencyRemove = WeightsCloseSpy.resRem;
    vt.residencyCommit = WeightsCloseSpy.resCommit;

    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&spy),
        .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 16 * SLAB },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    const queue: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&spy) };
    const hc = try qs.HoldContext.createForQueue(queue.raw, WeightsCloseSpy.resAdd, WeightsCloseSpy.resRem, WeightsCloseSpy.resCommit, &facts.ledger);
    defer hc.destroy();

    var pool = try qs.MemPool.initWithHoldContext(alloc, dev, queue, hc);
    defer pool.deinit();

    // 1. Pool two idle 1*SLAB slabs (occupies 2*SLAB of 3*SLAB ceiling).
    const s1 = try pool.acquireForGpu(SLAB);
    const s2 = try pool.acquireForGpu(SLAB);
    pool.release(s1);
    pool.release(s2);
    try std.testing.expectEqual(@as(u64, 2 * SLAB), facts.ledger.reservedBytes());
    try std.testing.expectEqual(@as(usize, 2 * SLAB), pool.pooledBytes());

    // 2. Acquire 2*SLAB (miss in 128 KiB class): pool MUST evict an idle 64 KiB slab so 2*SLAB fits!
    const s_big = try pool.acquireForGpu(2 * SLAB);
    try std.testing.expectEqual(@as(usize, 2 * SLAB), s_big.capacity);
    try std.testing.expect(facts.ledger.reservedBytes() <= 3 * SLAB);

    // 3. While s_big (2*SLAB) is LIVE, requesting another 2*SLAB cannot fit even after draining idle slabs -> OutOfMemory before bufferAlloc!
    const allocs_before_oom = spy.alloc_calls;
    try std.testing.expectError(Error.OutOfMemory, pool.acquireForGpu(2 * SLAB));
    try std.testing.expectEqual(allocs_before_oom, spy.alloc_calls);
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    // 4. Releasing s_big puts it in pool; acquiring exact 3*SLAB evicts s_big and succeeds!
    pool.release(s_big);
    const s_exact = try pool.acquireExactIdle(3 * SLAB);
    try std.testing.expectEqual(@as(u64, 3 * SLAB), facts.ledger.reservedBytes());
    pool.release(s_exact);
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
}

test "#1028: Stock-compatible clamping in setAllocLimitReturningPrevious and setWiredLimitWithRawCap" {
    const alloc = std.testing.allocator;
    const gib: u64 = 1024 * 1024 * 1024;

    var p = try makeUnifiedProfile(alloc, 16384, 256 * gib, 512 * gib, 500 * gib);
    defer p.deinit(alloc);
    const f = try qs.device_facts.initForTest(&p);
    defer qs.device_facts.deinitForTest(f);

    // Hardware ceilings on 512 GiB (ws = 500 GiB): alloc_ceiling = 480 GiB, wired_ceiling = 480 GiB.
    try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.allocCeilingBytes());
    try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.effectiveAllocLimitBytes());

    // 1. mlx_set_memory_limit semantics: accepts any u64, returns previous configured, clamps internally <= alloc_ceiling.
    try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.setAllocLimitReturningPrevious(16 * gib));
    try std.testing.expectEqual(@as(u64, 16 * gib), f.ledger.effectiveAllocLimitBytes());
    // Attempting to raise above alloc_ceiling (e.g. 1000 GiB) succeeds & returns 16 GiB, but stays clamped to 480 GiB!
    try std.testing.expectEqual(@as(u64, 16 * gib), f.ledger.setAllocLimitReturningPrevious(1000 * gib));
    try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.effectiveAllocLimitBytes());
    try std.testing.expectEqual(@as(u64, 1000 * gib), f.ledger.configuredAllocLimitBytes()); // what mlx_get_memory_limit returns
    // Next call sees the stored 1000 GiB as previous configured value (Stock MLX parity).
    try std.testing.expectEqual(@as(u64, 1000 * gib), f.ledger.setAllocLimitReturningPrevious(64 * gib));
    try std.testing.expectEqual(@as(u64, 64 * gib), f.ledger.effectiveAllocLimitBytes());
    f.ledger.resetAllocLimitToDefault();
    try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.effectiveAllocLimitBytes());

    // 2. mlx_set_wired_limit semantics: refuses > raw_ws (500 GiB); accepts & clamps (480 GiB, 500 GiB] to 480 GiB.
    try std.testing.expectError(Error.MemoryBudgetExceeded, f.ledger.setWiredLimitWithRawCap(500 * gib + 1, 500 * gib));
    const r1 = try f.ledger.setWiredLimitWithRawCap(490 * gib, 500 * gib);
    try std.testing.expectEqual(@as(u64, 0), r1.prev);
    try std.testing.expect(r1.clamped);
    try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.wiredLimit());

    const r2 = try f.ledger.setWiredLimitWithRawCap(400 * gib, 500 * gib);
    try std.testing.expectEqual(@as(u64, 490 * gib), r2.prev);
    try std.testing.expect(!r2.clamped);
    try std.testing.expectEqual(@as(u64, 400 * gib), f.ledger.wiredLimit());

    // 3. External qsrv budget (`setExternalBudget`) is narrow-only and holds even if mlx_set_memory_limit widens.
    try std.testing.expectEqual(@as(u64, 200 * gib), f.ledger.setExternalBudget(200 * gib));
    try std.testing.expectEqual(@as(u64, 200 * gib), f.ledger.effectiveAllocLimitBytes());
    _ = f.ledger.setAllocLimitReturningPrevious(480 * gib);
    try std.testing.expectEqual(@as(u64, 200 * gib), f.ledger.effectiveAllocLimitBytes());
    // Attempting to widen external budget above hardware alloc_ceiling (480 GiB) clamps to 480 GiB.
    try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.setExternalBudget(600 * gib));
    try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.setExternalBudget(0));

    // 4. MLX v0.33.0 `set_memory_limit(0)` parity: stores 0 (next call returns 0), does NOT
    //    hard-refuse allocations (stays bounded by min(alloc_ceiling, external_budget)).
    try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.setAllocLimitReturningPrevious(0));
    try std.testing.expectEqual(@as(u64, 480 * gib), f.ledger.effectiveAllocLimitBytes());
    var l0 = try f.ledger.lease(16384, .device);
    l0.release();
    try std.testing.expectEqual(@as(u64, 0), f.ledger.setAllocLimitReturningPrevious(64 * gib));
    try std.testing.expectEqual(@as(u64, 64 * gib), f.ledger.effectiveAllocLimitBytes());
}

test "#1028 (review #1 & #3): WrapCache host-OOM leaks 0 lease bytes; small MemPool miss waits for in-flight GPU drop" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;
    const SLAB: usize = 64 * 1024;

    var spy: WeightsCloseSpy = .{};
    defer spy.deinit(alloc);
    WeightsCloseSpy.g_spy = &spy;
    defer WeightsCloseSpy.g_spy = null;

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = WeightsCloseSpy.noopRel;
    vt.streamRelease = WeightsCloseSpy.noopRel;
    vt.bufferAlloc = WeightsCloseSpy.bufAlloc;
    vt.bufferWrapHostNoCopy = WeightsCloseSpy.wrapNoCopy;
    vt.bufferRelease = WeightsCloseSpy.bufRelease;
    vt.residencyAdd = WeightsCloseSpy.resAdd;
    vt.residencyRemove = WeightsCloseSpy.resRem;
    vt.residencyCommit = WeightsCloseSpy.resCommit;

    // Part A (review #1): Failing host allocator in WrapCache must release `wrap_lease` (0 leaked bytes).
    {
        var prof = try makeUnifiedProfile(alloc, PG, 16 * PG, null, 4 * PG);
        defer prof.deinit(alloc);
        const facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(facts);

        const dev: qs.Device = .{
            .vt = &vt,
            .raw = @ptrCast(&spy),
            .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 16 * PG },
            .env = try qs.config.snapshot(),
            .facts = facts,
        };
        const queue: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&spy) };
        const hc = try qs.HoldContext.createForQueue(queue.raw, WeightsCloseSpy.resAdd, WeightsCloseSpy.resRem, WeightsCloseSpy.resCommit, &facts.ledger);
        defer hc.destroy();

        var fail_alloc = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 0 });
        var wraps = qs.buffer.WrapCache.initWithVTableAndHoldContext(fail_alloc.allocator(), &vt, hc);
        defer wraps.deinit();

        const host_page = try alloc.alignedAlloc(u8, .fromByteUnits(PG), PG);
        defer alloc.free(host_page);
        @memset(host_page, 0);

        try std.testing.expectError(Error.OutOfMemory, wraps.wrapExternal(dev, host_page.ptr, PG));
        try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
    }

    // Part B (review #3): Small miss (< 16 MiB) near ceiling waits once for in-flight GPU completion
    // that drops a dead buffer, then succeeds instead of returning spurious OutOfMemory.
    {
        var prof = try makeUnifiedProfile(alloc, PG, 16 * SLAB, null, 2 * SLAB);
        defer prof.deinit(alloc);
        const facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(facts);

        const dev: qs.Device = .{
            .vt = &vt,
            .raw = @ptrCast(&spy),
            .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 16 * SLAB },
            .env = try qs.config.snapshot(),
            .facts = facts,
        };
        const queue: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&spy) };
        const hc = try qs.HoldContext.createForQueue(queue.raw, WeightsCloseSpy.resAdd, WeightsCloseSpy.resRem, WeightsCloseSpy.resCommit, &facts.ledger);
        defer hc.destroy();

        var pool = try qs.MemPool.initWithHoldContext(alloc, dev, queue, hc);
        defer pool.deinit();

        // Fill ceiling (2 * SLAB): s_live (1 * SLAB) stays checked out; s_dead (1 * SLAB) is held
        // only by an in-flight GPU completion handler and returned to the pool.
        const s_live = try pool.acquireForGpu(SLAB);
        const s_dead = try pool.acquireForGpu(SLAB);
        const dead_hold = s_dead.buf.ownerHold().?;
        try std.testing.expect(hc.beginHandler() != null);
        dead_hold.retain();
        pool.release(s_dead);

        // Background thread completes the in-flight CB, dropping dead_hold and calling endHandler().
        const Completer = struct {
            hc: *qs.HoldContext,
            h: *qs.lifecycle.hold.Hold,
            fn run(self: @This()) void {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = 15 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&ts, null);
                self.h.release();
                self.hc.endHandler();
            }
        };
        const th = try std.Thread.spawn(.{}, Completer.run, .{Completer{ .hc = hc, .h = dead_hold }});

        // Request a small 1.5*SLAB miss (64 KiB < 96 KiB < 16 MiB): cannot reuse 64 KiB bucket,
        // hits OutOfMemory on first try, waits for in-flight completion to drop s_dead, and succeeds!
        // Wait: ceiling is 2*SLAB and s_live holds 1*SLAB, so requesting 1*SLAB via acquireExactIdle
        // (small miss bypassing buckets) fits cleanly once s_dead drops!
        const s_next = try pool.acquireExactIdle(SLAB);
        th.join();

        try std.testing.expectEqual(@as(usize, SLAB), s_next.capacity);
        try std.testing.expect(pool.backpressureWaitCount() >= 1);
        pool.release(s_next);
        pool.release(s_live);
        pool.clearCache();
        try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
    }
}

test "#1028 (follow-up): process external budget narrows Context before load and WrapCache retires sub-spans without double-count" {
    const alloc = std.testing.allocator;
    const PG: usize = 16384;

    var spy: WeightsCloseSpy = .{};
    defer spy.deinit(alloc);
    WeightsCloseSpy.g_spy = &spy;
    defer WeightsCloseSpy.g_spy = null;

    var vt = hal.stubVTable(.metal);
    vt.deviceRelease = WeightsCloseSpy.noopRel;
    vt.streamRelease = WeightsCloseSpy.noopRel;
    vt.bufferAlloc = WeightsCloseSpy.bufAlloc;
    vt.bufferWrapHostNoCopy = WeightsCloseSpy.wrapNoCopy;
    vt.bufferRelease = WeightsCloseSpy.bufRelease;
    vt.residencyAdd = WeightsCloseSpy.resAdd;
    vt.residencyRemove = WeightsCloseSpy.resRem;
    vt.residencyCommit = WeightsCloseSpy.resCommit;

    // 1. Pre-load narrowing: setProcessExternalBudget(2*PG) narrows fresh Context on 16*PG device
    //    via Context.initFromDeviceAndStream -> Context.applyMemoryBudget BEFORE any load/alloc.
    {
        _ = qs.device_facts.setProcessExternalBudget(2 * PG);
        defer _ = qs.device_facts.setProcessExternalBudget(0);

        var prof = try makeUnifiedProfile(alloc, PG, 64 * PG, null, 16 * PG);
        defer prof.deinit(alloc);
        const facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(facts);

        const dev: qs.Device = .{
            .vt = &vt,
            .raw = @ptrCast(&spy),
            .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 64 * PG },
            .env = try qs.config.snapshot(),
            .facts = facts,
        };
        var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, .{ .vt = &vt, .raw = @ptrCast(&spy) });
        defer ctx.deinit();

        try std.testing.expectEqual(@as(u64, 2 * PG), ctx.holdContext().effectiveAllocLimitBytes());
        // Over-budget allocation (3*PG > 2*PG external budget) refuses BEFORE backend bufferAlloc!
        const allocs_before = spy.alloc_calls;
        try std.testing.expectError(Error.OutOfMemory, ctx.allocBuffer(3 * PG));
        try std.testing.expectEqual(allocs_before, spy.alloc_calls);
        try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());

        // Clearing budget restores full 16*PG device ceiling.
        try std.testing.expectEqual(@as(u64, 16 * PG), ctx.applyMemoryBudget(0));
        var ok_buf = try ctx.allocBuffer(3 * PG);
        defer ok_buf.deinit();
        try std.testing.expectEqual(allocs_before + 1, spy.alloc_calls);
        try std.testing.expectEqual(@as(u64, 13 * PG), ctx.holdContext().allocHeadroom());
    }

    // 2. Later #2: WrapCache enclosing span transfers retired sub-span leases (zero double-count
    //    near ceiling). Ceiling = 4*PG: wrap [0..2*PG), then enclosing [0..4*PG) MUST succeed!
    {
        var prof = try makeUnifiedProfile(alloc, PG, 64 * PG, null, 4 * PG);
        defer prof.deinit(alloc);
        const facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(facts);

        const dev: qs.Device = .{
            .vt = &vt,
            .raw = @ptrCast(&spy),
            .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 64 * PG },
            .env = try qs.config.snapshot(),
            .facts = facts,
        };
        var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, .{ .vt = &vt, .raw = @ptrCast(&spy) });
        var ctx_closed = false;
        defer if (!ctx_closed) ctx.deinit();

        const host_mem = try alloc.alignedAlloc(u8, .fromByteUnits(PG), 4 * PG);
        defer alloc.free(host_mem);
        @memset(host_mem, 0);

        _ = try ctx.wraps.wrapExternal(dev, host_mem.ptr, 2 * PG);
        try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.reservedBytes());

        // Enclosing 4*PG wrap retires [0..2*PG) and leases only the net 2*PG delta,
        // succeeding right at the 4*PG ceiling with reserved == 4*PG (not 6*PG!).
        _ = try ctx.wraps.wrapExternal(dev, host_mem.ptr, 4 * PG);
        try std.testing.expectEqual(@as(u64, 4 * PG), facts.ledger.reservedBytes());
        try std.testing.expectEqual(@as(u64, 0), facts.ledger.allocHeadroom());

        ctx.deinit();
        ctx_closed = true;
        try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
    }

    // 3. Partial invalidateRange after retiring a sub-span must keep the still-live retired
    //    sub-span's lease accounted (never failing open to 0 bytes).
    {
        var prof = try makeUnifiedProfile(alloc, PG, 64 * PG, null, 8 * PG);
        defer prof.deinit(alloc);
        const facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(facts);

        const dev: qs.Device = .{
            .vt = &vt,
            .raw = @ptrCast(&spy),
            .info = .{ .backend = .metal, .has_unified_memory = true, .max_buffer_bytes = 64 * PG },
            .env = try qs.config.snapshot(),
            .facts = facts,
        };
        var ctx = try qs.Context.initFromDeviceAndStream(alloc, dev, .{ .vt = &vt, .raw = @ptrCast(&spy) });
        var ctx_closed = false;
        defer if (!ctx_closed) ctx.deinit();

        const host_mem = try alloc.alignedAlloc(u8, .fromByteUnits(PG), 4 * PG);
        defer alloc.free(host_mem);
        @memset(host_mem, 0);

        _ = try ctx.wraps.wrapExternal(dev, host_mem.ptr, 2 * PG);
        try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.reservedBytes());

        _ = try ctx.wraps.wrapExternal(dev, host_mem.ptr, 4 * PG);
        try std.testing.expectEqual(@as(u64, 4 * PG), facts.ledger.reservedBytes());

        // Evict only the enclosing [0..4*PG) span via non-overlapping tail [2*PG..4*PG):
        // the retired [0..2*PG) MTLBuffer stays alive, so reserved must remain 2*PG (not 0).
        ctx.wraps.invalidateRange(host_mem.ptr + 2 * PG, 2 * PG);
        try std.testing.expectEqual(@as(u64, 2 * PG), facts.ledger.reservedBytes());

        ctx.deinit();
        ctx_closed = true;
        try std.testing.expectEqual(@as(u64, 0), facts.ledger.reservedBytes());
    }
}
