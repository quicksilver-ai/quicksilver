// SPDX-License-Identifier: Apache-2.0
//! Headless unit and mutant test suite for #306 Slice B (page-size facts, single wrap owner,
//! page-window shard chunking, span checks, cumulative ledger admission, KvPool allocCovered,
//! plugin 0/1/2 GPU join, standalone profile refusal, and mutants R05/R06/N02/N09/N10).

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const qs = @import("quicksilver");
const qd = qs.quickdevice;
const hal = qs.backend;
const Error = qs.Error;

fn makeProfile(
    alloc: std.mem.Allocator,
    page_size: ?u64,
    max_buf: ?u64,
    working_set: ?u64,
) !qd.DeviceProfile {
    var p: qd.DeviceProfile = .{};
    errdefer p.deinit(alloc);
    if (page_size) |ps| try p.setField(alloc, .page_size, ps, .host);
    if (max_buf) |mb| try p.setField(alloc, .max_buffer_bytes, mb, .host);
    if (working_set) |ws| try p.setField(alloc, .recommended_working_set_bytes, ws, .host);
    return p;
}

fn buildSafetensors(
    alloc: std.mem.Allocator,
    header_json: []const u8,
    payload: []const u8,
) ![]align(std.heap.page_size_min) u8 {
    const total = 8 + header_json.len + payload.len;
    const buf = try alloc.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total);
    std.mem.writeInt(u64, buf[0..8], header_json.len, .little);
    @memcpy(buf[8 .. 8 + header_json.len], header_json);
    @memcpy(buf[8 + header_json.len .. total], payload);
    return buf;
}

test "Slice B (P03, P04, P06, M06): contract mock VTable at 4 KiB, 16 KiB, and 64 KiB page sizes" {
    const alloc = std.testing.allocator;

    const ContractState = struct {
        expected_page: usize,
        expected_max_buf: u64,
        mapping_start: usize,
        mapping_end: usize,
        wrap_calls: usize = 0,
        last_base: usize = 0,
        last_len: usize = 0,

        fn wrapNoCopy(dev_raw: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) Error!*anyopaque {
            const st: *@This() = @ptrCast(@alignCast(dev_raw));
            const base = @intFromPtr(aligned_ptr);
            // Contract: backend MUST receive exact page-aligned ptr and len, <= max_buffer_bytes.
            if ((base & (st.expected_page - 1)) != 0) return Error.BufferWrapFailed;
            if (aligned_len == 0 or (aligned_len & (st.expected_page - 1)) != 0) return Error.BufferWrapFailed;
            if (aligned_len > st.expected_max_buf) return Error.BufferWrapFailed;
            if (base < st.mapping_start or base + aligned_len > st.mapping_end) return Error.BufferWrapFailed;
            st.wrap_calls += 1;
            st.last_base = base;
            st.last_len = aligned_len;
            return aligned_ptr;
        }
        fn noopRel(_: *anyopaque) void {}
    };

    inline for (.{ 4096, 16384, 65536 }) |page_sz| {
        const backing = try alloc.alignedAlloc(u8, .fromByteUnits(page_sz), page_sz * 4);
        defer alloc.free(backing);
        @memset(backing, 0xAB);

        var prof = try makeProfile(alloc, page_sz, page_sz * 2, page_sz * 8);
        defer prof.deinit(alloc);
        const facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(facts);

        var st: ContractState = .{
            .expected_page = page_sz,
            .expected_max_buf = page_sz * 2,
            .mapping_start = @intFromPtr(backing.ptr),
            .mapping_end = @intFromPtr(backing.ptr) + backing.len,
        };
        var vt = hal.stubVTable(.metal);
        vt.bufferWrapHostNoCopy = ContractState.wrapNoCopy;
        vt.bufferRelease = ContractState.noopRel;

        const dev: qs.Device = .{
            .vt = &vt,
            .raw = @ptrCast(&st),
            .info = .{ .backend = .metal, .has_unified_memory = true },
            .env = try qs.config.snapshot(),
            .facts = facts,
        };

        // Unaligned interior slice within page 1 -> rounds strictly to [page 1, page 2) inside mapping.
        const view = try qs.Buffer.wrapExternalNoCopy(dev, @ptrCast(backing.ptr + page_sz + 137), 512);
        try std.testing.expectEqual(@as(usize, 1), st.wrap_calls);
        try std.testing.expectEqual(@intFromPtr(backing.ptr) + page_sz, st.last_base);
        try std.testing.expectEqual(@as(usize, page_sz), st.last_len);
        try std.testing.expectEqual(@as(usize, 137), view.byte_offset);
        qs.Buffer.releaseRaw(&vt, view.mtl_buf);

        // Over max_buffer_bytes (3 pages > 2 pages) refuses BEFORE calling backend.
        try std.testing.expectError(
            Error.BufferWrapFailed,
            qs.buffer.wrapHostRange(dev, @ptrCast(backing.ptr), page_sz * 3, .round_out),
        );
        try std.testing.expectEqual(@as(usize, 1), st.wrap_calls);

        // WrapCache routes through wrapHostRange using exact dev.pageSize().
        var wraps = qs.WrapCache.initWithVTable(alloc, &vt);
        defer wraps.deinit();
        const w1 = try wraps.wrapExternal(dev, @ptrCast(backing.ptr + 16), page_sz - 16);
        try std.testing.expectEqual(@as(usize, 2), st.wrap_calls);
        try std.testing.expectEqual(@as(usize, page_sz), st.last_len);
        try std.testing.expectEqual(@as(usize, 16), w1.byte_offset);
        // Same page hits cache (0 extra backend wraps).
        const w2 = try wraps.wrapExternal(dev, @ptrCast(backing.ptr + 64), 32);
        try std.testing.expectEqual(@as(usize, 2), st.wrap_calls);
        try std.testing.expectEqual(w1.mtl_buf, w2.mtl_buf);
    }
}

test "Slice B (P15, P16, P17, P19): 4 KiB-aligned parseFromBuffers under fake 64 KiB page & span refusal by name" {
    const alloc = std.testing.allocator;
    const fake_page: usize = 65536;

    // Allocate 256 KiB aligned to 64 KiB, then sub-slice at +16384 so data.ptr satisfies
    // page_size_min on both 4 KiB and 16 KiB hosts while NOT being 64 KiB-aligned!
    // This reproduces the exact P15/P16 overflow if chunks don't start at alignDown(ptr, page).
    const sub_off: usize = 16384;
    const backing = try alloc.alignedAlloc(u8, .fromByteUnits(fake_page), fake_page * 4);
    defer alloc.free(backing);
    @memset(backing, 0);

    const hdr =
        \\{"t_win0":{"dtype":"U8","shape":[64],"data_offsets":[0,64]},"t_win1":{"dtype":"U8","shape":[64],"data_offsets":[65536,65600]}}
    ;
    const payload_len: usize = 65600;
    const total_len = 8 + hdr.len + payload_len;
    const unaligned_slice: []align(std.heap.page_size_min) u8 = @alignCast(backing[sub_off .. sub_off + total_len]);
    std.mem.writeInt(u64, unaligned_slice[0..8], hdr.len, .little);
    @memcpy(unaligned_slice[8 .. 8 + hdr.len], hdr);
    @memset(unaligned_slice[8 + hdr.len .. total_len], 0x5E);

    const WrapSpy = struct {
        max_seen_len: usize = 0,
        wrap_calls: usize = 0,
        fn wrapNoCopy(dev_raw: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) Error!*anyopaque {
            const st: *@This() = @ptrCast(@alignCast(dev_raw));
            if ((@intFromPtr(aligned_ptr) & (fake_page - 1)) != 0) return Error.BufferWrapFailed;
            if ((aligned_len & (fake_page - 1)) != 0) return Error.BufferWrapFailed;
            if (aligned_len > fake_page) return Error.BufferWrapFailed;
            st.wrap_calls += 1;
            if (aligned_len > st.max_seen_len) st.max_seen_len = aligned_len;
            return aligned_ptr;
        }
        fn noopRel(_: *anyopaque) void {}
    };

    var prof = try makeProfile(alloc, fake_page, fake_page, fake_page * 16);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    var spy: WrapSpy = .{};
    var vt = hal.stubVTable(.metal);
    vt.bufferWrapHostNoCopy = WrapSpy.wrapNoCopy;
    vt.bufferRelease = WrapSpy.noopRel;

    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&spy),
        .info = .{ .backend = .metal, .has_unified_memory = true },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };

    const bufs = [_][]align(std.heap.page_size_min) const u8{unaligned_slice};
    var sharded = try qs.ShardedSafetensors.parseFromBuffersForDevice(alloc, dev, &bufs);
    defer sharded.deinit();

    var wraps = qs.WrapCache.initWithVTable(alloc, &vt);
    defer wraps.deinit();
    const n_res = try sharded.makeAllShardsResident(dev, &wraps, null, null);
    try std.testing.expectEqual(@as(usize, 2), n_res);
    try std.testing.expectEqual(@as(usize, fake_page), spy.max_seen_len);

    const t0 = try sharded.wrapTensor(dev, &wraps, "t_win0");
    const t1 = try sharded.wrapTensor(dev, &wraps, "t_win1");
    try std.testing.expectEqual(@as(usize, 2), spy.wrap_calls); // reused cached windows
    try std.testing.expect(t0.mtl_buf != t1.mtl_buf);

    // Now test a tensor straddling a 64 KiB boundary whose page-rounded span is 128 KiB > max_buffer_bytes (64 KiB).
    // Span check MUST refuse at parse time AND name the offending tensor.
    const bad_hdr =
        \\{"layers.0.huge_straddler":{"dtype":"U8","shape":[8192],"data_offsets":[45000,53192]}}
    ;
    const bad_total = 8 + bad_hdr.len + 53192;
    const bad_slice: []align(std.heap.page_size_min) u8 = @alignCast(backing[sub_off .. sub_off + bad_total]);
    std.mem.writeInt(u64, bad_slice[0..8], bad_hdr.len, .little);
    @memcpy(bad_slice[8 .. 8 + bad_hdr.len], bad_hdr);
    @memset(bad_slice[8 + bad_hdr.len .. bad_total], 0x33);

    try std.testing.expectError(
        Error.BufferWrapFailed,
        qs.SafetensorsFile.parseBufferForDevice(alloc, dev, bad_slice, false),
    );
    try std.testing.expect(std.mem.indexOf(u8, qs.weights.lastWeightError(), "layers.0.huge_straddler") != null);
}

test "Slice B (P14, D5, D6): unknown facts refuse, and openHostReadOnly returns NotAdmitted on GPU wrap" {
    const alloc = std.testing.allocator;
    var vt = hal.stubVTable(.metal);
    var dummy: u8 = 0;

    // 1. Device with no facts (`facts == null`) refuses pageSize/maxBufferBytes/ledger/wrap/Arena/KvPool.
    const bare_dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .metal },
        .env = try qs.config.snapshot(),
        .facts = null,
    };
    var buf_mem: [4096]u8 align(4096) = @splat(0);
    try std.testing.expectError(Error.DeviceProfileMismatch, bare_dev.pageSize());
    try std.testing.expectError(Error.DeviceProfileMismatch, bare_dev.maxBufferBytes());
    try std.testing.expectError(Error.DeviceProfileMismatch, bare_dev.ledger());
    try std.testing.expectError(Error.DeviceProfileMismatch, qs.buffer.wrapHostRange(bare_dev, &buf_mem, 64, .round_out));
    try std.testing.expectError(Error.DeviceProfileMismatch, qs.Arena.init(bare_dev, 4096));

    // 2. Profile with missing page_size or missing max_buffer_bytes or missing working set refuses.
    {
        var p_no_page = try makeProfile(alloc, null, 65536, 65536);
        defer p_no_page.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p_no_page);
        defer qs.device_facts.deinitForTest(f);
        const d: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{}, .env = try qs.config.snapshot(), .facts = f };
        try std.testing.expectError(Error.DeviceProfileMismatch, qs.buffer.wrapHostRange(d, &buf_mem, 64, .round_out));
    }
    {
        var p_no_max = try makeProfile(alloc, 16384, null, 65536);
        defer p_no_max.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p_no_max);
        defer qs.device_facts.deinitForTest(f);
        const d: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{}, .env = try qs.config.snapshot(), .facts = f };
        try std.testing.expectError(Error.DeviceProfileMismatch, qs.buffer.wrapHostRange(d, &buf_mem, 64, .round_out));
    }
    {
        var p_no_ws = try makeProfile(alloc, 16384, 65536, null);
        defer p_no_ws.deinit(alloc);
        const f = try qs.device_facts.initForTest(&p_no_ws);
        defer qs.device_facts.deinitForTest(f);
        try std.testing.expectError(Error.MemoryBudgetExceeded, f.ledger.admit(4096));
    }

    // 3. D6: path-opened unadmitted file (`openHostReadOnly`) allows CPU `getBytes` but refuses GPU wrap/makeResident.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr =
        \\{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ;
    const pay = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const st_bytes = try buildSafetensors(alloc, hdr, &pay);
    defer alloc.free(st_bytes);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "host_only.safetensors", .data = st_bytes });
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/host_only.safetensors", .{&tmp.sub_path});
    defer alloc.free(path);

    var prof_ok = try makeProfile(alloc, 16384, 65536, 1024 * 1024);
    defer prof_ok.deinit(alloc);
    const facts_ok = try qs.device_facts.initForTest(&prof_ok);
    defer qs.device_facts.deinitForTest(facts_ok);
    const dev_ok: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{}, .env = try qs.config.snapshot(), .facts = facts_ok };
    var wraps = qs.WrapCache.initWithVTable(alloc, &vt);
    defer wraps.deinit();

    var sf_host = try qs.SafetensorsFile.openHostReadOnly(alloc, path);
    defer sf_host.deinit(null);
    try std.testing.expectEqualSlices(u8, &pay, sf_host.getBytes("w").?);
    try std.testing.expectError(Error.NotAdmitted, sf_host.wrapTensor(dev_ok, &wraps, "w"));
    try std.testing.expectError(Error.NotAdmitted, sf_host.makeResident(dev_ok, &wraps, null, null));
}

test "Slice B (P25, P50, R6, P1-4): cumulative admission across target + draft + KvPool, reclaim hook, and allocCovered excess" {
    const alloc = std.testing.allocator;
    const page: usize = 16384;

    const AllocMock = struct {
        round_extra: usize = 0,
        alloc_calls: usize = 0,
        release_calls: usize = 0,

        fn bufAlloc(dev_raw: *anyopaque, len: usize, domain: hal.MemoryDomain) Error!hal.RawBuffer {
            const st: *@This() = @ptrCast(@alignCast(dev_raw));
            st.alloc_calls += 1;
            const actual = qs.types.alignUp(len, page) + st.round_extra;
            return .{ .raw = @ptrFromInt(0x10000 + st.alloc_calls * 64), .host_ptr = null, .len = actual, .domain = domain };
        }
        fn bufRel(raw: *anyopaque) void {
            _ = raw;
        }
    };

    var st: AllocMock = .{};
    var vt = hal.stubVTable(.metal);
    vt.bufferAlloc = AllocMock.bufAlloc;
    vt.bufferRelease = AllocMock.bufRel;

    // Prepare target (4096 B) and draft (4096 B) safetensors files on disk.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pay_big = try alloc.alloc(u8, 4096);
    defer alloc.free(pay_big);
    @memset(pay_big, 0x11);
    const hdr =
        \\{"w":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]}}
    ;
    const sf_bytes = try buildSafetensors(alloc, hdr, pay_big);
    defer alloc.free(sf_bytes);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "target.safetensors", .data = sf_bytes });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "draft.safetensors", .data = sf_bytes });
    const target_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/target.safetensors", .{&tmp.sub_path});
    defer alloc.free(target_path);
    const draft_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/draft.safetensors", .{&tmp.sub_path});
    defer alloc.free(draft_path);

    // Budget fits target + draft + 1-layer KvPool (2 * 16384 = 32768), NOT a second KvPool.
    const budget: u64 = sf_bytes.len * 2 + 32768 + 1024;
    var prof = try makeProfile(alloc, page, 64 * 1024 * 1024, budget);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&st),
        .info = .{ .backend = .metal, .has_unified_memory = false },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };

    const led = try dev.ledger();
    var target = try qs.SafetensorsFile.open(alloc, dev, target_path);
    errdefer target.deinit(null);
    var draft = try qs.SafetensorsFile.open(alloc, dev, draft_path);
    errdefer draft.deinit(null);
    try std.testing.expectEqual(@as(u64, sf_bytes.len * 2), led.snapshot().reserved);

    // KvPool: 1 layer, 4 pages * 16 slots * 2 heads * 8 dim * 2B = 2048 B -> covered = 16384 B per K/V -> 32768 B total.
    var kv = try qs.ext.KvPool.init(alloc, dev, .{
        .num_layers = 1,
        .num_pages = 4,
        .page_size = 16,
        .num_kv_heads = 2,
        .head_dim = 8,
        .dtype = .bfloat16,
    });
    errdefer kv.deinit();
    try std.testing.expectEqual(@as(u64, sf_bytes.len * 2 + 32768), led.snapshot().reserved);

    // Second KvPool exceeds budget and MUST refuse without allocating any backend buffers.
    const allocs_before = st.alloc_calls;
    const ReclaimSpy = struct {
        var calls: usize = 0;
        var snap_inside_hook: u64 = 0;
        fn hook(ctx: ?*anyopaque, _: u64) void {
            const l: *qs.MemoryLedger = @ptrCast(@alignCast(ctx.?));
            calls += 1;
            // Proves ledger.mu is NOT held during the reclaim callback (no deadlock).
            snap_inside_hook = l.snapshot().reserved;
        }
    };
    ReclaimSpy.calls = 0;
    led.setReclaimHook(ReclaimSpy.hook, @ptrCast(led));
    defer led.setReclaimHook(null, null);

    try std.testing.expectError(Error.MemoryBudgetExceeded, qs.ext.KvPool.init(alloc, dev, .{
        .num_layers = 1,
        .num_pages = 4,
        .page_size = 16,
        .num_kv_heads = 2,
        .head_dim = 8,
        .dtype = .bfloat16,
    }));
    try std.testing.expectEqual(@as(usize, 1), ReclaimSpy.calls);
    try std.testing.expectEqual(sf_bytes.len * 2 + 32768, ReclaimSpy.snap_inside_hook);
    try std.testing.expectEqual(allocs_before, st.alloc_calls);

    // Deinit everything -> ledger reserved returns to exact 0.
    kv.deinit();
    draft.deinit(null);
    target.deinit(null);
    try std.testing.expectEqual(@as(u64, 0), led.snapshot().reserved);

    // R6 / P1-4: Buffer.allocCovered with backend rounding up adds excess to ledger.reserved in ALL build modes.
    st.round_extra = page * 2;
    var res = try led.admit(page);
    defer res.release();
    var covered_buf = try qs.Buffer.allocCovered(dev, 100, &res);
    // Covered draw was 1 page (16384), backend returned 3 pages (49152) -> excess +2 pages added to reserved.
    try std.testing.expectEqual(@as(u64, page * 3), led.snapshot().reserved);
    // Double release of exhausted reservation is a safe no-op.
    res.release();
    res.release();
    try std.testing.expectEqual(@as(u64, page * 3), led.snapshot().reserved);
    // Buffer deinit drops the full 3-page BufferCharge back to 0.
    covered_buf.deinit();
    try std.testing.expectEqual(@as(u64, 0), led.snapshot().reserved);
}

test "Slice B (N8, P1-1, B-1, P1-2, P1-3): standalone refusal, plugin 0/1/2 GPU join, join key round-trip, and dev.info parity" {
    const alloc = std.testing.allocator;

    // 1. N8: standalone YAML profile is refused as a runtime Device source.
    var standalone = try qd.parseProfileYaml(alloc,
        \\schema_version: 1
        \\device_id: synth-standalone
        \\vendor: apple
        \\page_size: 16384
        \\max_buffer_bytes: 65536
        \\recommended_working_set_bytes: 65536
        \\
    );
    defer standalone.deinit(alloc);
    try std.testing.expect(standalone.standalone);
    try std.testing.expectError(Error.DeviceProfileMismatch, qs.device_facts.initForTest(&standalone));

    // 2. P1-3: built-in Metal & CUDA join keys built via quickdevice formatter match via parseJoinKey.
    {
        var m_info: qs.DeviceInfo = .{ .backend = .metal };
        m_info.observation.registry_id = 0x10000042a;
        var kbuf: [64]u8 = undefined;
        const mkey = qs.device_facts.formatBuiltInJoinKey(&kbuf, &m_info).?;
        const parsed = qd.parseJoinKey(mkey).?;
        try std.testing.expectEqual(@as(u64, 0x10000042a), parsed.metal_registry);

        var c_info: qs.DeviceInfo = .{ .backend = .cuda };
        const raw_pci = "0000:01:00.0";
        @memcpy(c_info.pci_bus_id_buf[0..raw_pci.len], raw_pci);
        c_info.pci_bus_id_len = raw_pci.len;
        const ckey = qs.device_facts.formatBuiltInJoinKey(&kbuf, &c_info).?;
        const cparsed = qd.parseJoinKey(ckey).?;
        try std.testing.expectEqual(@as(u8, 1), cparsed.pci_bus_id.bus);
        try std.testing.expect(qd.joinKeysEqual(ckey, "pci:0000:01:00.0"));
    }

    // 3. P1-1 & B-1: plugin join with 0, 1, and 2 GPUs of the vendor.
    const cards_0 = [_]qd.probe.LinuxDrmCard{};
    const cards_1 = [_]qd.probe.LinuxDrmCard{
        .{ .card_index = 0, .pci_slot = "0000:01:00.0", .pci_vendor = 0x10de, .vram_bytes = 0 },
    };
    const cards_2 = [_]qd.probe.LinuxDrmCard{
        .{ .card_index = 0, .pci_slot = "0000:01:00.0", .pci_vendor = 0x10de, .vram_bytes = 0 },
        .{ .card_index = 1, .pci_slot = "0000:02:00.0", .pci_vendor = 0x10de, .vram_bytes = 0 },
    };
    const cpu_info: qd.probe.CpuInfoParsed = .{};

    var host_0 = try qd.probe.buildLinuxHostProbeWithMem(alloc, cpu_info, "Linux 6.8", "560.35", .x86_64, 64 * 1024 * 1024 * 1024, &cards_0);
    defer host_0.deinit(alloc);
    var host_1 = try qd.probe.buildLinuxHostProbeWithMem(alloc, cpu_info, "Linux 6.8", "560.35", .x86_64, 64 * 1024 * 1024 * 1024, &cards_1);
    defer host_1.deinit(alloc);
    var host_2 = try qd.probe.buildLinuxHostProbeWithMem(alloc, cpu_info, "Linux 6.8", "560.35", .x86_64, 64 * 1024 * 1024 * 1024, &cards_2);
    defer host_2.deinit(alloc);

    const report: qd.ProbeReport = .{ .total_memory_bytes = 24 * 1024 * 1024 * 1024 };

    // 0 NVIDIA GPUs -> refuse.
    try std.testing.expectError(
        Error.DeviceProfileMismatch,
        qs.device_facts.matchPluginProfile(alloc, &host_0, .cuda, report, 0),
    );
    // 2 NVIDIA GPUs -> refuse citing #305 ABI join key.
    try std.testing.expectError(
        Error.DeviceProfileMismatch,
        qs.device_facts.matchPluginProfile(alloc, &host_2, .cuda, report, 2),
    );
    try std.testing.expect(std.mem.indexOf(u8, qs.device_facts.lastJoinError(), "#305") != null);

    // Exactly 1 NVIDIA GPU -> joins cleanly, fills missing capacity facts with `.plugin` / `.derived`.
    var joined_1 = try qs.device_facts.matchPluginProfile(alloc, &host_1, .cuda, report, 1);
    defer joined_1.profile.deinit(alloc);
    try std.testing.expectEqual(qd.Origin.plugin, joined_1.profile.provenance.total_memory_bytes);
    try std.testing.expectEqual(@as(u64, 24 * 1024 * 1024 * 1024), joined_1.profile.total_memory_bytes);
    try std.testing.expectEqual(@as(u64, 24 * 1024 * 1024 * 1024), joined_1.profile.max_buffer_bytes);
    try std.testing.expectEqual(qd.derivedWorkingSet(24 * 1024 * 1024 * 1024), joined_1.profile.recommended_working_set_bytes);

    // 4. P1-2: Device.initForTest fills dev.info.max_buffer_bytes & recommended_working_set_bytes from joined profile.
    const facts_1 = try qs.device_facts.initForTest(&joined_1.profile);
    defer qs.device_facts.deinitForTest(facts_1);
    var vt = hal.stubVTable(.cuda);
    var dev_1 = try qs.Device.initForTest(&vt, facts_1);
    defer dev_1.deinit();
    try std.testing.expectEqual(joined_1.profile.max_buffer_bytes, dev_1.info.max_buffer_bytes);
    try std.testing.expectEqual(joined_1.profile.recommended_working_set_bytes, dev_1.info.recommended_working_set_bytes);
    try std.testing.expectEqual(joined_1.profile.total_memory_bytes, dev_1.info.memory_size_bytes);
}

test "Slice B Mutants (R05, R06, N02, N09, N10): zero maps on refusal, size overflow, swap between admit & map, FIFO refusal, zero fd leak" {
    const FdCounter = struct {
        fn countOpenFds() !usize {
            const dir_path: [*:0]const u8 = if (comptime builtin.os.tag == .macos) "/dev/fd" else "/proc/self/fd";
            const c_dir = std.c.opendir(dir_path) orelse return error.OpenFdDirFailed;
            defer _ = std.c.closedir(c_dir);
            var count: usize = 0;
            while (std.c.readdir(c_dir)) |_| {
                count += 1;
            }
            return count;
        }
    };
    const countOpenFds = FdCounter.countOpenFds;
    const alloc = std.testing.allocator;
    const page: usize = 16384;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const hdr_small =
        \\{"a":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}}
    ;
    const pay_small: [16]u8 = @splat(0x42);
    const buf_small = try buildSafetensors(alloc, hdr_small, &pay_small);
    defer alloc.free(buf_small);

    const hdr_large =
        \\{"a":{"dtype":"U8","shape":[8192],"data_offsets":[0,8192]}}
    ;
    const pay_large = try alloc.alloc(u8, 8192);
    defer alloc.free(pay_large);
    @memset(pay_large, 0x99);
    const buf_large = try buildSafetensors(alloc, hdr_large, pay_large);
    defer alloc.free(buf_large);

    try tmp.dir.createDirPath(std.testing.io, "sharded");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded/s1.safetensors", .data = buf_small });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded/s2.safetensors", .data = buf_small });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "sharded/model.safetensors.index.json",
        .data =
        \\{"weight_map":{"a":"s1.safetensors","b":"s2.safetensors"}}
        ,
    });
    // Rewrite s2 with tensor "b" so index passes on accepted opens.
    const hdr_b =
        \\{"b":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}}
    ;
    const buf_b = try buildSafetensors(alloc, hdr_b, &pay_small);
    defer alloc.free(buf_b);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded/s2.safetensors", .data = buf_b });
    const sharded_dir = try std.fmt.allocPrint(alloc, "{s}/sharded", .{root});
    defer alloc.free(sharded_dir);

    var vt = hal.stubVTable(.metal);
    var dummy: u8 = 0;

    const MapCounter = struct {
        var calls: usize = 0;
        fn mapFn(file: *const fsopen.File, len: usize) fsopen.Error!fsopen.MappedFile {
            calls += 1;
            return fsopen.mapFileReadOnly(file, len);
        }
    };
    defer qs.weights.resetTestHooks();

    // R05 + N10 (refused): tiny budget -> openDir refuses with MemoryBudgetExceeded, 0 map calls, 0 leaked fds.
    {
        var prof_tiny = try makeProfile(alloc, page, 64 * 1024 * 1024, 16);
        defer prof_tiny.deinit(alloc);
        const facts_tiny = try qs.device_facts.initForTest(&prof_tiny);
        defer qs.device_facts.deinitForTest(facts_tiny);
        const dev_tiny: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{}, .env = try qs.config.snapshot(), .facts = facts_tiny };

        MapCounter.calls = 0;
        qs.weights.setTestHooks(.{ .map_fn = MapCounter.mapFn });
        const fds_before = try countOpenFds();
        try std.testing.expectError(Error.MemoryBudgetExceeded, qs.ShardedSafetensors.openDir(alloc, dev_tiny, sharded_dir));
        const fds_after = try countOpenFds();
        try std.testing.expectEqual(@as(usize, 0), MapCounter.calls);
        try std.testing.expectEqual(fds_before, fds_after);
    }

    // R05 cumulative sum boundary: budget >= max(s1, s2) but < s1 + s2 MUST refuse with
    // MemoryBudgetExceeded, 0 mmaps, 0 fd leaks, and 0 ledger bytes reserved (kills single-shard admit mutant).
    {
        const max_shard: u64 = @max(buf_small.len, buf_b.len);
        const sum_shards: u64 = @as(u64, buf_small.len) + @as(u64, buf_b.len);
        const between_budget: u64 = sum_shards - 1;
        try std.testing.expect(between_budget >= max_shard);
        try std.testing.expect(between_budget < sum_shards);

        var prof_between = try makeProfile(alloc, page, 64 * 1024 * 1024, between_budget);
        defer prof_between.deinit(alloc);
        const facts_between = try qs.device_facts.initForTest(&prof_between);
        defer qs.device_facts.deinitForTest(facts_between);
        const dev_between: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{}, .env = try qs.config.snapshot(), .facts = facts_between };

        MapCounter.calls = 0;
        qs.weights.setTestHooks(.{ .map_fn = MapCounter.mapFn });
        const fds_before = try countOpenFds();
        try std.testing.expectError(Error.MemoryBudgetExceeded, qs.ShardedSafetensors.openDir(alloc, dev_between, sharded_dir));
        const fds_after = try countOpenFds();
        try std.testing.expectEqual(@as(usize, 0), MapCounter.calls);
        try std.testing.expectEqual(fds_before, fds_after);
        try std.testing.expectEqual(@as(u64, 0), (try dev_between.ledger()).snapshot().reserved);

        // Positive control at exact cumulative sum: succeeds, reserves sum_shards, releases on deinit.
        var prof_exact = try makeProfile(alloc, page, 64 * 1024 * 1024, sum_shards);
        defer prof_exact.deinit(alloc);
        const facts_exact = try qs.device_facts.initForTest(&prof_exact);
        defer qs.device_facts.deinitForTest(facts_exact);
        const dev_exact: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{}, .env = try qs.config.snapshot(), .facts = facts_exact };

        MapCounter.calls = 0;
        var sharded = try qs.ShardedSafetensors.openDir(alloc, dev_exact, sharded_dir);
        try std.testing.expectEqual(@as(usize, 2), MapCounter.calls);
        try std.testing.expectEqual(sum_shards, (try dev_exact.ledger()).snapshot().reserved);
        sharded.deinit();
        try std.testing.expectEqual(@as(u64, 0), (try dev_exact.ledger()).snapshot().reserved);
    }

    // R06: overflowing shard sizes are refused before any map.
    {
        try std.testing.expectError(
            Error.MemoryBudgetExceeded,
            qs.weights.sumShardSizesChecked(&.{ std.math.maxInt(u64) - 8, 16 }),
        );
        var prof_ok = try makeProfile(alloc, page, 64 * 1024 * 1024, 64 * 1024 * 1024);
        defer prof_ok.deinit(alloc);
        const facts_ok = try qs.device_facts.initForTest(&prof_ok);
        defer qs.device_facts.deinitForTest(facts_ok);
        const dev_ok: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{}, .env = try qs.config.snapshot(), .facts = facts_ok };

        const OverflowOverride = struct {
            fn override(_: ?*anyopaque, idx: usize, _: u64) u64 {
                return if (idx == 0) std.math.maxInt(u64) - 8 else 32;
            }
        };
        MapCounter.calls = 0;
        qs.weights.setTestHooks(.{
            .map_fn = MapCounter.mapFn,
            .size_override_fn = OverflowOverride.override,
        });
        try std.testing.expectError(Error.MemoryBudgetExceeded, qs.ShardedSafetensors.openDir(alloc, dev_ok, sharded_dir));
        try std.testing.expectEqual(@as(usize, 0), MapCounter.calls);
    }

    // N02 + N10 (accepted): rename a larger file over the shard between admit and map ->
    // mapped length MUST equal the originally admitted size (exact same fd), and fd count is unchanged.
    {
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "swap_target.safetensors", .data = buf_small });
        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "swap_larger.safetensors", .data = buf_large });
        const target_z = try std.fmt.allocPrintSentinel(alloc, "{s}/swap_target.safetensors", .{root}, 0);
        defer alloc.free(target_z);
        const larger_z = try std.fmt.allocPrintSentinel(alloc, "{s}/swap_larger.safetensors", .{root}, 0);
        defer alloc.free(larger_z);

        const SwapCtx = struct {
            src_z: [*:0]const u8,
            dst_z: [*:0]const u8,
            swapped: bool = false,
            fn onAfterAdmit(raw: ?*anyopaque) void {
                const self: *@This() = @ptrCast(@alignCast(raw.?));
                const rc = std.c.rename(self.src_z, self.dst_z);
                self.swapped = (rc == 0);
            }
        };
        var swap_ctx: SwapCtx = .{ .src_z = larger_z.ptr, .dst_z = target_z.ptr };

        var prof_ok = try makeProfile(alloc, page, 64 * 1024 * 1024, 64 * 1024 * 1024);
        defer prof_ok.deinit(alloc);
        const facts_ok = try qs.device_facts.initForTest(&prof_ok);
        defer qs.device_facts.deinitForTest(facts_ok);
        const dev_ok: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{}, .env = try qs.config.snapshot(), .facts = facts_ok };

        MapCounter.calls = 0;
        qs.weights.setTestHooks(.{
            .map_fn = MapCounter.mapFn,
            .after_admit_fn = SwapCtx.onAfterAdmit,
            .after_admit_ctx = @ptrCast(&swap_ctx),
        });
        const fds_before = try countOpenFds();
        var sf = try qs.SafetensorsFile.open(alloc, dev_ok, target_z);
        const fds_after_open = try countOpenFds();
        try std.testing.expect(swap_ctx.swapped);
        try std.testing.expectEqual(@as(usize, 1), MapCounter.calls);
        try std.testing.expectEqual(buf_small.len, sf.data.len);
        try std.testing.expectEqualSlices(u8, &pay_small, sf.getBytes("a").?);
        try std.testing.expectEqual(fds_before, fds_after_open);
        sf.deinit(null);
        try std.testing.expectEqual(@as(u64, 0), (try dev_ok.ledger()).snapshot().reserved);
    }

    // N09: FIFO shard is refused without blocking and with 0 maps.
    {
        const fifo_z = try std.fmt.allocPrintSentinel(alloc, "{s}/pipe.safetensors", .{root}, 0);
        defer alloc.free(fifo_z);
        const mkfifo_rc = (struct {
            extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
        }).mkfifo(fifo_z.ptr, 0o600);
        try std.testing.expectEqual(@as(c_int, 0), mkfifo_rc);

        var prof_ok = try makeProfile(alloc, page, 64 * 1024 * 1024, 64 * 1024 * 1024);
        defer prof_ok.deinit(alloc);
        const facts_ok = try qs.device_facts.initForTest(&prof_ok);
        defer qs.device_facts.deinitForTest(facts_ok);
        const dev_ok: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{}, .env = try qs.config.snapshot(), .facts = facts_ok };

        MapCounter.calls = 0;
        qs.weights.setTestHooks(.{ .map_fn = MapCounter.mapFn });
        const fds_before = try countOpenFds();
        try std.testing.expectError(Error.InvalidShape, qs.SafetensorsFile.open(alloc, dev_ok, fifo_z));
        const fds_after = try countOpenFds();
        try std.testing.expectEqual(@as(usize, 0), MapCounter.calls);
        try std.testing.expectEqual(fds_before, fds_after);
    }
}

test "Slice B (P1-1): synthetic cuda:plugin-0 join never inherits another vendor's GPU capacity" {
    const alloc = std.testing.allocator;
    const gib: u64 = 1024 * 1024 * 1024;
    const nvidia_total: u64 = 24 * gib;

    // Case 1: Host has a discrete 8 GiB AMD card in DRM (so host_profile = gpus[0] with 8 GiB)
    // plus an NVIDIA GPU visible only via CUDA (cuda_count_override = 1, 24 GiB report).
    {
        var amd: qd.DeviceProfile = .{};
        defer amd.deinit(alloc);
        try amd.setField(alloc, .os, .linux, .host);
        try amd.setField(alloc, .arch, .x86_64, .host);
        try amd.setField(alloc, .cpu_cores, 16, .host);
        try amd.setField(alloc, .page_size, 4096, .host);
        try amd.setField(alloc, .vendor, .amd, .host);
        try amd.setField(alloc, .unified_memory, false, .host);
        try amd.setField(alloc, .total_memory_bytes, 8 * gib, .host);
        try amd.setField(alloc, .max_buffer_bytes, 8 * gib, .host);
        try amd.setField(alloc, .recommended_working_set_bytes, 7 * gib, .host);
        try amd.setField(alloc, .vram_gb, 8, .derived);

        var gpu_list = [_]qd.ProbedGpu{.{
            .id = "pci:0000:03:00.0",
            .profile = amd,
        }};
        const host: qd.HostProbe = .{
            .host_profile = amd,
            .gpus = &gpu_list,
            .vendor_gpu_counts = .{ .amd = 1, .nvidia = 0 },
        };

        var joined = try qs.device_facts.matchPluginProfile(
            alloc,
            &host,
            .cuda,
            .{ .total_memory_bytes = nvidia_total },
            1,
        );
        defer joined.profile.deinit(alloc);

        try std.testing.expectEqualStrings("cuda:plugin-0", joined.join_key_buf[0..joined.join_key_len]);
        try std.testing.expectEqual(qd.Vendor.nvidia, joined.profile.vendor);
        try std.testing.expectEqual(@as(u64, 4096), joined.profile.page_size);
        try std.testing.expectEqual(nvidia_total, joined.profile.total_memory_bytes);
        try std.testing.expectEqual(qd.Origin.plugin, joined.profile.provenance.total_memory_bytes);
        try std.testing.expectEqual(nvidia_total, joined.profile.max_buffer_bytes);
        try std.testing.expectEqual(qd.profile.derivedWorkingSet(nvidia_total), joined.profile.recommended_working_set_bytes);
        try std.testing.expect(!joined.profile.provenance.max_buffer_bytes.isProbed());
        try std.testing.expect(!joined.profile.provenance.recommended_working_set_bytes.isProbed());
        try std.testing.expect(!joined.profile.unified_memory);
    }

    // Case 2: Host has a 128 GiB unified-memory AMD APU in DRM plus an NVIDIA 24 GiB plugin.
    // Must NEVER adopt the APU's host RAM or unified_memory=true.
    {
        var apu: qd.DeviceProfile = .{};
        defer apu.deinit(alloc);
        try apu.setField(alloc, .os, .linux, .host);
        try apu.setField(alloc, .arch, .x86_64, .host);
        try apu.setField(alloc, .page_size, 4096, .host);
        try apu.setField(alloc, .vendor, .amd, .host);
        try apu.setField(alloc, .unified_memory, true, .host);
        try apu.setField(alloc, .total_memory_bytes, 128 * gib, .host);
        try apu.setField(alloc, .max_buffer_bytes, 128 * gib, .host);
        try apu.setField(alloc, .recommended_working_set_bytes, 112 * gib, .host);

        var gpu_list = [_]qd.ProbedGpu{.{
            .id = "pci:0000:c5:00.0",
            .profile = apu,
        }};
        const host: qd.HostProbe = .{
            .host_profile = apu,
            .gpus = &gpu_list,
            .vendor_gpu_counts = .{ .amd = 1, .nvidia = 0 },
        };

        var joined = try qs.device_facts.matchPluginProfile(
            alloc,
            &host,
            .cuda,
            .{ .total_memory_bytes = nvidia_total },
            1,
        );
        defer joined.profile.deinit(alloc);

        try std.testing.expectEqual(nvidia_total, joined.profile.total_memory_bytes);
        try std.testing.expectEqual(qd.Origin.plugin, joined.profile.provenance.total_memory_bytes);
        try std.testing.expectEqual(qd.profile.derivedWorkingSet(nvidia_total), joined.profile.recommended_working_set_bytes);
        try std.testing.expect(!joined.profile.unified_memory);
    }
}

test "Slice B Track B (#306): MemoryLedger updates active and peak across admit, draw excess, and release" {
    var led = qs.MemoryLedger.init(1024 * 1024);
    defer led.deinit();

    const s0 = led.snapshot();
    try std.testing.expectEqual(@as(u64, 0), s0.reserved);
    try std.testing.expectEqual(@as(u64, 0), s0.active);
    try std.testing.expectEqual(@as(u64, 0), s0.peak);

    var r1 = try led.admit(4096);
    errdefer r1.release();
    const s1 = led.snapshot();
    try std.testing.expectEqual(@as(u64, 4096), s1.reserved);
    try std.testing.expectEqual(@as(u64, 4096), s1.active);
    try std.testing.expectEqual(@as(u64, 4096), s1.peak);

    var r2 = try led.admit(8192);
    errdefer r2.release();
    const s2 = led.snapshot();
    try std.testing.expectEqual(@as(u64, 12288), s2.reserved);
    try std.testing.expectEqual(@as(u64, 12288), s2.active);
    try std.testing.expectEqual(@as(u64, 12288), s2.peak);

    // Backend rounding excess during draw must raise both active and peak.
    var charge = try r2.draw(8192, 8192 + 2048);
    errdefer charge.release();
    const s3 = led.snapshot();
    try std.testing.expectEqual(@as(u64, 14336), s3.reserved);
    try std.testing.expectEqual(@as(u64, 14336), s3.active);
    try std.testing.expectEqual(@as(u64, 14336), s3.peak);

    // Releasing r1 drops reserved and active while preserving high-water peak.
    r1.release();
    const s4 = led.snapshot();
    try std.testing.expectEqual(@as(u64, 10240), s4.reserved);
    try std.testing.expectEqual(@as(u64, 10240), s4.active);
    try std.testing.expectEqual(@as(u64, 14336), s4.peak);

    // Releasing remaining charge drops reserved and active to 0 while peak stays at high-water mark.
    charge.release();
    r2.release();
    const s5 = led.snapshot();
    try std.testing.expectEqual(@as(u64, 0), s5.reserved);
    try std.testing.expectEqual(@as(u64, 0), s5.active);
    try std.testing.expectEqual(@as(u64, 14336), s5.peak);
}

test "Slice B Track B (#306): wrapHostRange .exact checks maxBufferBytes without requiring pageSize" {
    const alloc = std.testing.allocator;
    const Mock = struct {
        last_base: usize = 0,
        last_len: usize = 0,
        fn wrapNoCopy(dev_raw: *anyopaque, host_ptr: *const anyopaque, len: usize) Error!*anyopaque {
            const st: *@This() = @ptrCast(@alignCast(dev_raw));
            st.last_base = @intFromPtr(host_ptr);
            st.last_len = len;
            return @ptrFromInt(0xCAFE0000);
        }
    };
    var st: Mock = .{};
    var vt = hal.stubVTable(.metal);
    vt.bufferWrapHostNoCopy = Mock.wrapNoCopy;

    // Profile with max_buffer_bytes present, page_size missing.
    var prof = try makeProfile(alloc, null, 64 * 1024, 128 * 1024);
    defer prof.deinit(alloc);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&st),
        .info = .{},
        .env = try qs.config.snapshot(),
        .facts = facts,
    };

    var buf_mem: [128]u8 align(std.heap.page_size_min) = @splat(0);
    // .round_out still refuses missing page_size.
    try std.testing.expectError(Error.DeviceProfileMismatch, qs.buffer.wrapHostRange(dev, &buf_mem, 128, .round_out));
    // .exact succeeds without querying page_size and enforces max_buffer_bytes.
    const view = try qs.buffer.wrapHostRange(dev, &buf_mem, 128, .exact);
    try std.testing.expectEqual(@intFromPtr(&buf_mem), st.last_base);
    try std.testing.expectEqual(@as(usize, 128), st.last_len);
    try std.testing.expectEqual(@as(usize, 0), view.byte_offset);
    try std.testing.expectError(Error.BufferWrapFailed, qs.buffer.wrapHostRange(dev, &buf_mem, 64 * 1024 + 1, .exact));
}
