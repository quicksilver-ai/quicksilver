//! Headless unit tests for the test-only fake-device HAL harness (`src/backend/fake.zig`, #307),
//! wired into `zig build test` by `build.zig` (`fake-test` step). The harness is imported
//! directly by this test module and is never exported from `src/root.zig`.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const qd = @import("quickdevice");
const fake = @import("fake.zig");
const types = qs.types;
const hal = qs.backend;
const Error = types.Error;

fn makeDev(preset: fake.Preset) !*fake.FakeDevice {
    return fake.FakeDevice.createPreset(std.testing.allocator, preset);
}

fn makeDevCfg(cfg: fake.FakeConfig) !*fake.FakeDevice {
    return fake.FakeDevice.create(std.testing.allocator, cfg);
}

fn catalogById(id: []const u8) *const qd.CatalogEntry {
    for (&qd.probe.CATALOG) |*entry| {
        if (std.mem.eql(u8, entry.device_id, id)) return entry;
    }
    unreachable;
}

test "fake: not exported from the public library root" {
    try std.testing.expect(!@hasDecl(qs, "fake"));
}

test "fake: presets derive DeviceInfo from quickdevice fixtures and catalog entries" {
    // Apple M5 preset agrees with the quickdevice apple10 fixture.
    {
        const d = try makeDev(.metal_m5);
        defer d.destroy();
        const src = fake.Preset.metal_m5.source();
        try std.testing.expect(!fake.Preset.metal_m5.provisional());
        var prof = try qd.parseProfileYaml(std.testing.allocator, src.yaml.?);
        defer prof.deinit(std.testing.allocator);
        try std.testing.expectEqual(qd.Vendor.apple, d.profile.vendor);
        try std.testing.expectEqualStrings(prof.device_id, d.profile.device_id);
        try std.testing.expectEqualStrings(prof.gpu_family, d.profile.gpu_family);
        try std.testing.expectEqual(prof.unified_memory, d.profile.unified_memory);
        try std.testing.expectEqualStrings(prof.driver_version, d.profile.driver_version);
        try std.testing.expectEqual(prof.hasFeature("nax_bf16"), d.profile.hasFeature("nax_bf16"));
        try std.testing.expectEqual(hal.BackendKind.metal, d.info.backend);
        try std.testing.expect(d.info.has_unified_memory);
        try std.testing.expectEqual(hal.MatrixAccel.apple_nax, d.info.matrix_accel);
        try std.testing.expectEqual(@as(u16, 4), d.info.apiMajor());
        try std.testing.expectEqual(@as(u16, 1), d.info.apiMinor());
        try std.testing.expectEqual(@as(u32, 32), d.info.warp_size);
        try std.testing.expectEqual(@as(u32, 32 * 1024), d.info.shared_mem_per_block_bytes);
        try std.testing.expectEqual(@as(u32, 1024), d.info.max_threads_per_block);
        try std.testing.expectEqualStrings("apple-m5", d.info.name());
        // Memory size comes from the quickdevice catalog entry (Apple M5 default_vram_gb).
        const entry = catalogById("apple-m5");
        try std.testing.expectEqual(@as(u64, @as(u64, entry.default_vram_gb) * 1024 * 1024 * 1024), d.info.max_buffer_bytes);
        try std.testing.expectEqual(fake.PageSize.p16k, d.config.page_size);
    }

    // RDNA 4 preset agrees with the quickdevice gfx1201 fixture and catalog entry.
    {
        const d = try makeDev(.rdna4_discrete);
        defer d.destroy();
        const src = fake.Preset.rdna4_discrete.source();
        var prof = try qd.parseProfileYaml(std.testing.allocator, src.yaml.?);
        defer prof.deinit(std.testing.allocator);
        try std.testing.expectEqual(qd.Vendor.amd, d.profile.vendor);
        try std.testing.expectEqualStrings(prof.device_id, d.profile.device_id);
        try std.testing.expectEqualStrings("gfx1201", d.profile.gpu_family);
        try std.testing.expectEqual(prof.unified_memory, d.profile.unified_memory);
        try std.testing.expect(!d.info.has_unified_memory);
        try std.testing.expectEqualStrings("ROCm 6.10", d.profile.driver_version);
        try std.testing.expectEqual(@as(u16, 6), d.info.apiMajor());
        try std.testing.expectEqual(@as(u16, 10), d.info.apiMinor());
        try std.testing.expectEqual(hal.BackendKind.rdna4_hsa, d.info.backend);
        try std.testing.expectEqual(hal.MatrixAccel.amd_rdna4_wmma, d.info.matrix_accel);
        try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024 * 1024), d.info.max_buffer_bytes);
        try std.testing.expectEqual(@as(u32, 64 * 1024), d.info.shared_mem_per_block_bytes);
        try std.testing.expectEqual(@as(u32, 32), d.info.warp_size);
    }

    // CUDA discrete preset comes from the quickdevice catalog (RTX 5090 entry).
    {
        const d = try makeDev(.cuda_discrete);
        defer d.destroy();
        const entry = catalogById("nvidia-rtx-5090");
        try std.testing.expectEqual(hal.BackendKind.cuda, d.info.backend);
        try std.testing.expectEqualStrings(entry.gpu_family, d.profile.gpu_family);
        try std.testing.expectEqualStrings(entry.device_id, d.profile.device_id);
        try std.testing.expectEqual(entry.unified_memory, d.info.has_unified_memory);
        try std.testing.expectEqual(entry.shared_mem_kb * 1024, d.info.shared_mem_per_block_bytes);
        try std.testing.expectEqual(entry.max_threads_per_group, d.info.max_threads_per_block);
        try std.testing.expectEqual(@as(u64, @as(u64, entry.default_vram_gb) * 1024 * 1024 * 1024), d.info.max_buffer_bytes);
        try std.testing.expectEqual(hal.MatrixAccel.nvidia_wmma, d.info.matrix_accel);
        try std.testing.expectEqual(@as(u16, 13), d.info.apiMajor());
        try std.testing.expectEqual(@as(u16, 0), d.info.apiMinor());
    }

    // Provisional presets (GB10, Strix Halo): marked provisional until quickdevice ships catalog entries.
    {
        try std.testing.expect(fake.Preset.cuda_gb10.provisional());
        try std.testing.expect(fake.Preset.rdna_strix_halo.provisional());
        const gb = try makeDev(.cuda_gb10);
        defer gb.destroy();
        try std.testing.expectEqual(hal.BackendKind.cuda, gb.info.backend);
        try std.testing.expectEqualStrings("sm_121", gb.profile.gpu_family);
        try std.testing.expect(gb.info.has_unified_memory);
        try std.testing.expectEqual(hal.MatrixAccel.nvidia_wmma, gb.info.matrix_accel);
        try std.testing.expectEqual(@as(u16, 13), gb.info.apiMajor());
        try std.testing.expectEqual(@as(u32, 48 * 1024), gb.info.shared_mem_per_block_bytes);
        try std.testing.expectEqual(@as(u64, 137438953472), gb.info.max_buffer_bytes);
        try std.testing.expectEqual(@as(u64, 120259084288), gb.info.recommended_working_set_bytes);

        const sh = try makeDev(.rdna_strix_halo);
        defer sh.destroy();
        try std.testing.expectEqual(hal.BackendKind.hip, sh.info.backend);
        try std.testing.expectEqualStrings("gfx1151", sh.profile.gpu_family);
        try std.testing.expect(sh.info.has_unified_memory);
        try std.testing.expectEqual(hal.MatrixAccel.none, sh.info.matrix_accel); // RDNA 3.5 is WMMA v1
        try std.testing.expectEqual(@as(u16, 6), sh.info.apiMajor());
        try std.testing.expectEqual(@as(u16, 4), sh.info.apiMinor());
        try std.testing.expectEqual(@as(u32, 64 * 1024), sh.info.shared_mem_per_block_bytes);
        try std.testing.expectEqual(@as(u32, 32), sh.info.warp_size);
    }
}

test "fake: catalog lookup is exact and provisional presets own their inputs until quickdevice lands entries" {
    // Fail as soon as quickdevice ships an sm_121 or gfx1151 catalog entry, forcing removal
    // of the fake-owned provisional YAML presets.
    for (&qd.probe.CATALOG) |entry| {
        try std.testing.expect(!std.mem.eql(u8, entry.gpu_family, "sm_121"));
        try std.testing.expect(!std.mem.eql(u8, entry.gpu_family, "gfx1151"));
    }

    // No unparsed (dead) keys in the provisional YAMLs: every key must be one
    // parseProfileYaml understands.
    const parsed_keys = [_][]const u8{
        "schema_version",       "name",            "device_id",             "chip",
        "vendor",               "arch",            "os",                    "gpu_family",
        "gpu_cores",            "cpu_cores",       "vram_gb",               "unified_memory",
        "memory_bandwidth_gbs", "shared_mem_kb",   "max_threads_per_group", "runtime_abi",
        "driver_version",       "os_version",      "endpoints",             "add_endpoints",
        "remove_endpoints",     "remove_features", "features",              "add_features",
        "tags",                 "add_tags",        "overrides",
    };
    for ([_]fake.Preset{ .cuda_gb10, .rdna_strix_halo }) |preset| {
        const yaml = preset.source().yaml.?;
        var lines = std.mem.tokenizeScalar(u8, yaml, '\n');
        while (lines.next()) |line_raw| {
            const line = std.mem.trim(u8, line_raw, " \t\r");
            if (line.len == 0) continue;
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse return error.TestUnexpectedResult;
            const key = line[0..colon];
            var known = false;
            for (parsed_keys) |k| {
                if (std.mem.eql(u8, key, k)) {
                    known = true;
                    break;
                }
            }
            try std.testing.expect(known);
        }
    }

    // GB10/Strix Halo profile fields all survive parsing (no dropped keys).
    {
        const gb = try makeDev(.cuda_gb10);
        defer gb.destroy();
        try std.testing.expectEqual(@as(u32, 48), gb.profile.gpu_cores);
        try std.testing.expectEqual(@as(u32, 20), gb.profile.cpu_cores);
        try std.testing.expectEqual(@as(u32, 273), gb.profile.memory_bandwidth_gbs);
        try std.testing.expectEqual(@as(u32, 48), gb.profile.shared_mem_kb);
        try std.testing.expectEqual(@as(u32, 1024), gb.profile.max_threads_per_group);
        try std.testing.expectEqualStrings("qs-1", gb.profile.runtime_abi);
    }

    // Exact device_id lookup: a chip display string is not a catalog id and fails loudly.
    {
        const bad = fake.FakeConfig{ .source = .{ .catalog_id = "RTX 5090" } };
        try std.testing.expectError(Error.InvalidShape, fake.FakeDevice.create(std.testing.allocator, bad));

        const good = fake.FakeConfig{ .source = .{ .catalog_id = "nvidia-rtx-5090", .driver_version = "CUDA 13.0" } };
        const d = try makeDevCfg(good);
        defer d.destroy();
        const entry = catalogById("nvidia-rtx-5090");
        try std.testing.expectEqualStrings(entry.device_id, d.profile.device_id);
        try std.testing.expectEqual(hal.BackendKind.cuda, d.info.backend);
        try std.testing.expectEqual(@as(u64, @as(u64, entry.default_vram_gb) * 1024 * 1024 * 1024), d.info.max_buffer_bytes);
    }
}

test "fake: contract drift guard against shipped Metal and CUDA backends" {
    // CUDA: optional hook null-ness matches qs.backend.cuda.vtable exactly.
    {
        const d = try makeDev(.cuda_discrete);
        defer d.destroy();
        const fvt = d.vtable();
        const rvt = &qs.backend.cuda.vtable;
        try std.testing.expectEqual(rvt.cmdBeginComputeConcurrent == null, fvt.cmdBeginComputeConcurrent == null);
        try std.testing.expectEqual(rvt.encSetBuffers == null, fvt.encSetBuffers == null);
        try std.testing.expectEqual(rvt.encReplayBatch == null, fvt.encReplayBatch == null);
        try std.testing.expectEqual(rvt.graphInstantiate == null, fvt.graphInstantiate == null);
        try std.testing.expectEqual(rvt.graphLaunch == null, fvt.graphLaunch == null);
        try std.testing.expectEqual(rvt.graphRelease == null, fvt.graphRelease == null);
        // bufferWrapHostNoCopy error matches the real CUDA backend (both UnsupportedOperation).
        try std.testing.expectError(Error.UnsupportedOperation, rvt.bufferWrapHostNoCopy(@ptrFromInt(0x10), @ptrFromInt(0x10000), 0x10000));
        try std.testing.expectError(Error.UnsupportedOperation, fvt.bufferWrapHostNoCopy(@ptrCast(d), @ptrFromInt(0x10000), 0x10000));
        // Contract provisional flags: Metal and CUDA mirror shipped backends; HIP and RDNA4 are provisional (#310).
        try std.testing.expectEqual(rvt.kind, fvt.kind);
        try std.testing.expect(!d.contract.provisional);
        try std.testing.expect(!fake.contractFor(.metal).provisional);
        try std.testing.expect(!fake.contractFor(.cuda).provisional);
        try std.testing.expect(fake.contractFor(.hip).provisional);
        try std.testing.expect(fake.contractFor(.rdna4_hsa).provisional);
    }
    // HIP and RDNA4 presets carry the provisional flag.
    {
        const sh = try makeDev(.rdna_strix_halo);
        defer sh.destroy();
        try std.testing.expect(sh.contract.provisional);
        const r4 = try makeDev(.rdna4_discrete);
        defer r4.destroy();
        try std.testing.expect(r4.contract.provisional);
    }
    // Metal: optional hook null-ness matches the shipped Metal vtable on macOS.
    if (builtin.os.tag == .macos) {
        const d = try makeDev(.metal_m5);
        defer d.destroy();
        const fvt = d.vtable();
        const rvt = &qs.backend.metal.vtable;
        try std.testing.expectEqual(rvt.cmdBeginComputeConcurrent == null, fvt.cmdBeginComputeConcurrent == null);
        try std.testing.expectEqual(rvt.encSetBuffers == null, fvt.encSetBuffers == null);
        try std.testing.expectEqual(rvt.encReplayBatch == null, fvt.encReplayBatch == null);
        try std.testing.expectEqual(rvt.graphInstantiate == null, fvt.graphInstantiate == null);
        try std.testing.expectEqual(rvt.graphLaunch == null, fvt.graphLaunch == null);
        try std.testing.expectEqual(rvt.graphRelease == null, fvt.graphRelease == null);
        try std.testing.expectEqual(rvt.kind, fvt.kind);
        try std.testing.expect(!d.contract.provisional);
    }
}

test "fake: contract parity with each real backend's rules" {
    // CUDA presets: no wraps, no host_pinned, device_local host_ptr == null even on unified GB10,
    // no optional hooks, cuda_c only.
    for ([_]fake.Preset{ .cuda_gb10, .cuda_discrete }) |preset| {
        const d = try makeDev(preset);
        defer d.destroy();
        const vt = d.vtable();
        const dev_raw: *anyopaque = @ptrCast(d);

        try std.testing.expectError(Error.UnsupportedOperation, vt.bufferWrapHostNoCopy(dev_raw, @ptrFromInt(0x10000), 0x10000));
        try std.testing.expectError(Error.UnsupportedOperation, vt.bufferAlloc(dev_raw, 64, .host_pinned));
        const rb = try vt.bufferAlloc(dev_raw, 64, .device_local);
        try std.testing.expectEqual(@as(?[*]u8, null), rb.host_ptr);
        vt.bufferRelease(rb.raw);
        try std.testing.expect(vt.encReplayBatch == null);
        try std.testing.expect(vt.encSetBuffers == null);
        try std.testing.expect(vt.graphInstantiate == null);
        try std.testing.expect(vt.graphLaunch == null);
        try std.testing.expect(vt.graphRelease == null);
        try std.testing.expect(vt.cmdBeginComputeConcurrent == null);
        try std.testing.expectError(Error.UnsupportedOperation, vt.kernelCompile(dev_raw, .msl, "x", "x", .fast));
        try std.testing.expectError(Error.UnsupportedOperation, vt.kernelCompile(dev_raw, .metallib, "x", "x", .fast));
        // CUDA accepts cuda_c and ptx (.fast); ptx refuses .precise; both refuse embedded NUL bytes.
        const ck = try vt.kernelCompile(dev_raw, .cuda_c, "x", "x", .fast);
        vt.kernelRelease(ck.raw);
        const ck_precise = try vt.kernelCompile(dev_raw, .cuda_c, "x", "x", .precise);
        vt.kernelRelease(ck_precise.raw);
        const ck_ptx = try vt.kernelCompile(dev_raw, .ptx, ".version 8.0", "x", .fast);
        vt.kernelRelease(ck_ptx.raw);
        try std.testing.expectError(Error.PipelineCompileFailed, vt.kernelCompile(dev_raw, .ptx, ".version 8.0", "x", .precise));
        try std.testing.expectError(Error.PipelineCompileFailed, vt.kernelCompile(dev_raw, .cuda_c, "a\x00b", "x", .fast));
        try std.testing.expectError(Error.PipelineCompileFailed, vt.kernelCompile(dev_raw, .ptx, "a\x00b", "x", .fast));
    }

    // Metal preset: wraps allowed, deferred waits, replay batch and concurrent encode hooks present, no native graphs.
    {
        const d = try makeDev(.metal_m5);
        defer d.destroy();
        const vt = d.vtable();
        const dev_raw: *anyopaque = @ptrCast(d);
        try std.testing.expect(vt.encReplayBatch != null);
        try std.testing.expect(vt.encSetBuffers != null);
        try std.testing.expect(vt.cmdBeginComputeConcurrent != null);
        try std.testing.expect(vt.graphInstantiate == null);
        const rb = try vt.bufferAlloc(dev_raw, 64, .device_local);
        try std.testing.expectEqual(hal.MemoryDomain.unified_shared, rb.domain); // Metal buffers are always unified
        try std.testing.expect(rb.host_ptr != null);
        vt.bufferRelease(rb.raw);
        try std.testing.expectError(Error.UnsupportedOperation, vt.kernelCompile(dev_raw, .cuda_c, "x", "x", .fast));
        // Metal accepts msl and metallib; metallib refuses .precise.
        const ck_msl = try vt.kernelCompile(dev_raw, .msl, "kernel void k() {}", "k", .precise);
        vt.kernelRelease(ck_msl.raw);
        const ck_ml = try vt.kernelCompile(dev_raw, .metallib, "MTLB", "k", .fast);
        vt.kernelRelease(ck_ml.raw);
        try std.testing.expectError(Error.PipelineCompileFailed, vt.kernelCompile(dev_raw, .metallib, "MTLB", "k", .precise));
    }

    // HIP (Strix Halo): wraps allowed, unified host pointer visible for device_local on unified memory.
    {
        const d = try makeDev(.rdna_strix_halo);
        defer d.destroy();
        const vt = d.vtable();
        const dev_raw: *anyopaque = @ptrCast(d);
        try std.testing.expect(vt.encReplayBatch == null);
        try std.testing.expect(vt.graphInstantiate == null);
        const rb = try vt.bufferAlloc(dev_raw, 64, .device_local);
        try std.testing.expect(rb.host_ptr != null);
        vt.bufferRelease(rb.raw);
        try std.testing.expectError(Error.UnsupportedOperation, vt.kernelCompile(dev_raw, .cuda_c, "x", "x", .fast));
        const ck = try vt.kernelCompile(dev_raw, .hip_c, "x", "x", .fast);
        vt.kernelRelease(ck.raw);
    }

    // RDNA 4: no wraps on discrete VRAM, device_local host_ptr == null, hsaco only; hsaco refuses .precise.
    {
        const d = try makeDev(.rdna4_discrete);
        defer d.destroy();
        const vt = d.vtable();
        const dev_raw: *anyopaque = @ptrCast(d);
        try std.testing.expectError(Error.UnsupportedOperation, vt.bufferWrapHostNoCopy(dev_raw, @ptrFromInt(0x10000), 0x4000));
        const rb = try vt.bufferAlloc(dev_raw, 64, .device_local);
        try std.testing.expectEqual(@as(?[*]u8, null), rb.host_ptr);
        vt.bufferRelease(rb.raw);
        try std.testing.expectError(Error.UnsupportedOperation, vt.kernelCompile(dev_raw, .hip_c, "x", "x", .fast));
        const ck = try vt.kernelCompile(dev_raw, .hsaco, "x", "x", .fast);
        vt.kernelRelease(ck.raw);
        try std.testing.expectError(Error.PipelineCompileFailed, vt.kernelCompile(dev_raw, .hsaco, "x", "x", .precise));
    }
}

test "fake: buffer alloc, memory domains, copy semantics and bounds" {
    for (fake.Preset.all) |preset| {
        const d = try makeDev(preset);
        defer d.destroy();
        const vt = d.vtable();
        {
            var dev = try qs.Device.initWithVTable(&vt);
            defer dev.deinit();
            var stream = try dev.createStream();
            defer stream.deinit();

            var buf = try qs.Buffer.alloc(dev, 256);
            defer buf.deinit();
            if (preset == .metal_m5 or preset == .cuda_gb10 or preset == .rdna_strix_halo) {
                try std.testing.expect(buf.ptr != null);
            } else {
                try std.testing.expect(buf.ptr == null);
                try std.testing.expectEqual(hal.MemoryDomain.device_local, buf.domain);
            }

            const pattern = "quick";
            try buf.copyFromHost(stream, 0, pattern);
            var readback: [5]u8 = @splat(0);
            try buf.copyToHost(stream, &readback, 0);
            try std.testing.expectEqualStrings(pattern, &readback);

            try buf.copyFromHost(stream, 8, "silver");
            var tail: [6]u8 = @splat(0);
            try buf.copyToHost(stream, &tail, 8);
            try std.testing.expectEqualStrings("silver", &tail);
            try buf.copyToHost(stream, &readback, 0);
            try std.testing.expectEqualStrings(pattern, &readback);

            try std.testing.expectError(Error.InvalidShape, buf.copyFromHost(stream, 254, "abc"));
            var big4: [4]u8 = undefined;
            try std.testing.expectError(Error.InvalidShape, buf.copyToHost(stream, &big4, 254));
            try std.testing.expectError(Error.InvalidShape, buf.copyFromHost(stream, 300, ""));
            if (preset == .metal_m5) {
                // Mirror metal.zig bufferAlloc: len == 0 allocates 16 bytes.
                const z = try vt.bufferAlloc(dev.raw, 0, .unified_shared);
                try std.testing.expectEqual(@as(usize, 16), z.len);
                try std.testing.expect(z.host_ptr != null);
                vt.bufferRelease(z.raw);
            } else {
                try std.testing.expectError(Error.InvalidShape, qs.Buffer.alloc(dev, 0));
            }
        }
        try std.testing.expectEqual(@as(usize, 5), d.copies.items.len);
        try std.testing.expect(d.isClean());
    }
}

test "fake: wrap alignment enforced on 4 KiB, 16 KiB and 64 KiB pages" {
    const pages = [_]fake.PageSize{ .p4k, .p16k, .p64k };
    inline for (pages) |page| {
        var cfg = fake.Preset.metal_m5.config();
        cfg.page_size = page;
        const d = try makeDevCfg(cfg);
        defer d.destroy();
        const vt = d.vtable();
        const page_bytes = comptime page.bytes();

        const mem = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(page_bytes), page_bytes * 2);
        defer std.testing.allocator.free(mem);
        const base: *anyopaque = @ptrCast(mem.ptr);

        const wrapped_ok = try vt.bufferWrapHostNoCopy(@ptrCast(d), base, page_bytes);
        const retained = vt.bufferRetain(wrapped_ok) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(wrapped_ok, retained);
        vt.bufferRelease(retained);
        vt.bufferRelease(wrapped_ok);

        const bad_ptr: *anyopaque = @ptrCast(mem.ptr + 64);
        try std.testing.expectError(Error.BufferWrapFailed, vt.bufferWrapHostNoCopy(@ptrCast(d), bad_ptr, page_bytes));
        try std.testing.expectError(Error.BufferWrapFailed, vt.bufferWrapHostNoCopy(@ptrCast(d), base, page_bytes + 64));
        try std.testing.expectError(Error.BufferWrapFailed, vt.bufferWrapHostNoCopy(@ptrCast(d), base, 0));
        try std.testing.expectError(Error.BufferWrapFailed, vt.bufferWrapHostNoCopy(@ptrCast(d), base, page_bytes / 2));
    }
}

test "fake: refcount release and leak reporting (isClean false on leak)" {
    var cfg = fake.Preset.cuda_gb10.config();
    cfg.page_size = .p4k;
    const d = try makeDevCfg(cfg);
    defer d.destroy();
    const vt = d.vtable();
    const dev_raw: *anyopaque = @ptrCast(d);

    const rb = try vt.bufferAlloc(dev_raw, 128, .device_local);
    const r1 = vt.bufferRetain(rb.raw).?;
    const r2 = vt.bufferRetain(r1).?;
    try std.testing.expectEqual(rb.raw, r2);
    vt.bufferRelease(r2);
    try std.testing.expectEqual(@as(usize, 1), d.buffer_tbl.live);
    vt.bufferRelease(r1);
    try std.testing.expectEqual(@as(usize, 1), d.buffer_tbl.live);
    vt.bufferRelease(rb.raw);
    try std.testing.expectEqual(@as(usize, 0), d.buffer_tbl.live);
    try std.testing.expectEqual(@as(usize, 0), d.bytes_allocated);
    try std.testing.expect(d.isClean());

    // Leaking a buffer, a command and an event must make isClean() false, then clean up.
    const leak_buf = try vt.bufferAlloc(dev_raw, 64, .device_local);
    const stream = try vt.streamCreate(dev_raw);
    const leak_cmd = try vt.cmdBegin(stream, false);
    const leak_ev = try vt.eventCreate(dev_raw);
    try std.testing.expect(!d.isClean());
    vt.bufferRelease(leak_buf.raw);
    vt.cmdRelease(leak_cmd);
    vt.eventRelease(leak_ev);
    vt.streamRelease(stream);
    try std.testing.expect(d.isClean());
}

test "fake: shared memory slot != 0 is refused on CUDA fakes (matches cuda.zig setShared)" {
    const d = try makeDev(.cuda_discrete);
    defer d.destroy();
    const vt = d.vtable();
    const dev_raw: *anyopaque = @ptrCast(d);
    {
        const stream = try vt.streamCreate(dev_raw);
        defer vt.streamRelease(stream);
        const cmd = try vt.cmdBegin(stream, false);
        const enc = try vt.cmdBeginCompute(cmd);
        vt.encSetSharedMem(enc, 64, 1); // slot != 0 -> UnsupportedOperation
        vt.encEnd(enc);
        try std.testing.expectError(Error.UnsupportedOperation, vt.cmdCommitAsync(cmd));
        vt.cmdRelease(cmd);

        // slot 0 within the limit is accepted.
        const cmd2 = try vt.cmdBegin(stream, false);
        const enc2 = try vt.cmdBeginCompute(cmd2);
        vt.encSetSharedMem(enc2, 64, 0);
        vt.encEnd(enc2);
        try vt.cmdCommitAsync(cmd2);
        _ = try vt.cmdWait(cmd2);
    }
    try std.testing.expect(d.isClean());

    // Metal accepts any slot index (no slot != 0 restriction).
    const m = try makeDev(.metal_m5);
    defer m.destroy();
    const mvt = m.vtable();
    const mraw: *anyopaque = @ptrCast(m);
    {
        const stream = try mvt.streamCreate(mraw);
        defer mvt.streamRelease(stream);
        const cmd = try mvt.cmdBegin(stream, false);
        const enc = try mvt.cmdBeginCompute(cmd);
        mvt.encSetSharedMem(enc, 64, 1);
        mvt.encEnd(enc);
        try mvt.cmdCommitAsync(cmd);
        _ = try mvt.cmdWait(cmd);
    }
    try std.testing.expect(m.isClean());
}

test "fake: slot reuse aliasing - stale handle never touches the new object" {
    const d = try makeDev(.cuda_gb10);
    defer d.destroy();
    const vt = d.vtable();
    const dev_raw: *anyopaque = @ptrCast(d);
    {
        const stream = try vt.streamCreate(dev_raw);
        defer vt.streamRelease(stream);

        // Alloc A, release A, then alloc B: B must reuse the same table slot with a bumped gen.
        const a = try vt.bufferAlloc(dev_raw, 64, .device_local);
        const a_handle = @intFromPtr(a.raw);
        const a_idx = a_handle & 0xFFFFF;
        const a_gen: u16 = @intCast((a_handle >> 48) & 0xFFFF);
        vt.bufferRelease(a.raw);
        try std.testing.expectEqual(@as(usize, 0), d.buffer_tbl.live);

        const b = try vt.bufferAlloc(dev_raw, 64, .device_local);
        const b_handle = @intFromPtr(b.raw);
        const b_idx = b_handle & 0xFFFFF;
        const b_gen: u16 = @intCast((b_handle >> 48) & 0xFFFF);
        try std.testing.expectEqual(a_idx, b_idx);
        try std.testing.expect(b_gen != a_gen);
        try vt.copyH2D(stream, b.raw, 0, "new!");
        try std.testing.expectEqual(@as(usize, 1), d.buffer_tbl.live);
        try std.testing.expectEqual(@as(usize, 0), d.violations.items.len);
        try std.testing.expect(fake.orphanViolationCount() == 0);

        // Error-returning call with stale A: refused and records a violation, B untouched.
        try std.testing.expectError(Error.InvalidShape, vt.copyH2D(stream, a.raw, 0, "oops"));
        try std.testing.expectEqual(@as(usize, 1), d.violations.items.len);
        try std.testing.expectEqual(fake.ViolationKind.use_after_release, d.violations.items[0].kind);
        var out: [4]u8 = undefined;
        try vt.copyD2H(stream, &out, b.raw, 0);
        try std.testing.expectEqualStrings("new!", &out);
        try std.testing.expect(!d.isClean());
        d.clearViolations();
        try std.testing.expectEqual(@as(usize, 0), d.violations.items.len);

        // encoder setBuffer with stale A: marks command failed, violation recorded.
        {
            const cmd = try vt.cmdBegin(stream, false);
            defer vt.cmdRelease(cmd);
            const enc = try vt.cmdBeginCompute(cmd);
            vt.encSetBuffer(enc, a.raw, 0, 0);
            vt.encEnd(enc);
            try std.testing.expectEqual(@as(usize, 1), d.violations.items.len);
            try std.testing.expectEqual(fake.ViolationKind.use_after_release, d.violations.items[0].kind);
            try std.testing.expectError(Error.InvalidShape, vt.cmdCommitAsync(cmd));
        }
        d.clearViolations();
        try std.testing.expectEqual(@as(usize, 0), d.violations.items.len);

        // Void release of stale A: records a violation and must not release B.
        vt.bufferRelease(a.raw);
        try std.testing.expectEqual(@as(usize, 1), d.violations.items.len);
        try std.testing.expectEqual(fake.ViolationKind.double_release, d.violations.items[0].kind);
        try std.testing.expectEqual(@as(usize, 1), d.buffer_tbl.live);
        try vt.copyD2H(stream, &out, b.raw, 0);
        try std.testing.expectEqualStrings("new!", &out);
        d.clearViolations();
        vt.bufferRelease(b.raw);
        try std.testing.expectEqual(@as(usize, 0), d.buffer_tbl.live);
    }
    try std.testing.expect(d.isClean());
}

test "fake: wrong-tag and unknown-device handles record violations; registry overflow fails loudly" {
    const d = try makeDev(.cuda_gb10);
    defer d.destroy();
    const vt = d.vtable();
    const dev_raw: *anyopaque = @ptrCast(d);
    {
        const stream = try vt.streamCreate(dev_raw);
        defer vt.streamRelease(stream);
        const ev = try vt.eventCreate(dev_raw);
        defer vt.eventRelease(ev);

        // Wrong tag (event handle used where a buffer is expected) -> invalid_handle violation.
        try std.testing.expectError(Error.InvalidShape, vt.copyH2D(stream, ev, 0, "ab"));
        try std.testing.expectEqual(fake.ViolationKind.invalid_handle, d.violations.items[d.violations.items.len - 1].kind);
        try std.testing.expect(!d.isClean());
        d.clearViolations();

        // Unknown-device handle: valid tag and slot index, serial with no registered device.
        // (Tag must match the table's tag so lookup does not report cross_device first.)
        const unknown_buf: *anyopaque = @ptrFromInt((0x1) | (@as(usize, 1) << 20) | (0x7FFFF << 28) | (@as(usize, 1) << 48));
        try std.testing.expectError(Error.InvalidShape, vt.copyH2D(stream, unknown_buf, 0, "ab"));
        try std.testing.expect(fake.orphanViolationCount() > 0);
        try std.testing.expect(!d.isClean());
        d.clearViolations();

        // resolveCmd / resolveStream invalid handles in setters and release paths.
        vt.streamRelease(@ptrFromInt(0x42));
        try std.testing.expect(fake.orphanViolationCount() > 0);
        d.clearViolations();
        vt.cmdRelease(unknown_buf);
        try std.testing.expect(fake.orphanViolationCount() > 0);
        d.clearViolations();
        const cmd = try vt.cmdBegin(stream, false);
        const enc = try vt.cmdBeginCompute(cmd);
        const bad_enc: *anyopaque = @ptrFromInt(0x4);
        vt.encSetBuffer(bad_enc, ev, 0, 0);
        try std.testing.expect(fake.orphanViolationCount() > 0);
        vt.encEnd(enc);
        vt.cmdRelease(cmd);
        d.clearViolations();
    }
    try std.testing.expect(d.isClean());

    // Registry overflow: fill g_devices (32 slots), the 33rd device fails loudly.
    var extra: [32]?*fake.FakeDevice = @splat(null);
    defer for (&extra) |*e| {
        if (e.*) |x| x.destroy();
    };
    // d occupies 1 slot; add up to 31 more, then the next must fail.
    var created: usize = 0;
    while (created < 31) : (created += 1) {
        extra[created] = fake.FakeDevice.createPreset(std.testing.allocator, .cuda_discrete) catch break;
    }
    try std.testing.expectEqual(@as(usize, 31), created);
    try std.testing.expectError(Error.OutOfMemory, fake.FakeDevice.createPreset(std.testing.allocator, .cuda_discrete));
    try std.testing.expect(d.isClean());
}

test "fake: double release and use after release are deterministic violations" {
    const d = try makeDev(.cuda_gb10);
    defer d.destroy();
    const vt = d.vtable();
    const dev_raw: *anyopaque = @ptrCast(d);

    const rb = try vt.bufferAlloc(dev_raw, 64, .device_local);
    const stream = try vt.streamCreate(dev_raw);
    vt.bufferRelease(rb.raw);
    // double release
    vt.bufferRelease(rb.raw);
    try std.testing.expectEqual(@as(usize, 1), d.violations.items.len);
    try std.testing.expectEqual(fake.ViolationKind.double_release, d.violations.items[0].kind);
    try std.testing.expect(!d.isClean());
    // use after release on copy
    try std.testing.expectError(Error.InvalidShape, vt.copyH2D(stream, rb.raw, 0, "ab"));
    try std.testing.expectEqual(@as(usize, 2), d.violations.items.len);
    try std.testing.expectEqual(fake.ViolationKind.use_after_release, d.violations.items[1].kind);
    d.clearViolations();
    vt.streamRelease(stream);
    try std.testing.expect(d.isClean());

    // Recreate stream for remaining handle checks.
    const stream2 = try vt.streamCreate(dev_raw);
    // event double release and use after release
    const ev = try vt.eventCreate(dev_raw);
    vt.eventRelease(ev);
    vt.eventRelease(ev);
    try std.testing.expectEqual(fake.ViolationKind.double_release, d.violations.items[0].kind);
    d.clearViolations();
    _ = vt.eventValue(ev);
    try std.testing.expectEqual(fake.ViolationKind.use_after_release, d.violations.items[0].kind);
    d.clearViolations();

    // kernel and graph handles
    const k = try vt.kernelCompile(dev_raw, .cuda_c, "x", "x", .fast);
    vt.kernelRelease(k.raw);
    vt.kernelRelease(k.raw);
    try std.testing.expectEqual(fake.ViolationKind.double_release, d.violations.items[0].kind);
    d.clearViolations();

    const g = try d.instantiateGraph(0);
    d.releaseGraph(g);
    d.releaseGraph(g);
    try std.testing.expectEqual(fake.ViolationKind.double_release, d.violations.items[0].kind);
    d.clearViolations();
    try std.testing.expectError(Error.InvalidShape, d.launchGraph(stream2, g, 0));
    try std.testing.expectEqual(fake.ViolationKind.use_after_release, d.violations.items[0].kind);
    d.clearViolations();

    // stream double release
    vt.streamRelease(stream2);
    vt.streamRelease(stream2);
    try std.testing.expectEqual(fake.ViolationKind.double_release, d.violations.items[0].kind);
    d.clearViolations();
    try std.testing.expect(d.isClean());
}

test "fake: timeline rules per backend contract and hold/release epochs" {
    // CUDA: single producer, wait-time value check (UnsupportedOperation at cmdWaitEvent).
    {
        const d = try makeDev(.cuda_gb10);
        defer d.destroy();
        const vt = d.vtable();
        var dev: qs.Device = .{ .vt = &vt, .raw = @ptrCast(d), .info = d.info };
        var s1 = try dev.createStream();
        defer s1.deinit();
        var s2 = try dev.createStream();
        defer s2.deinit();
        var ev = try dev.createEvent();
        defer ev.deinit();

        var bad = try qs.CommandBuffer.begin(s2, false);
        try std.testing.expectError(Error.UnsupportedOperation, bad.waitSharedEvent(ev, 5));
        bad.release();

        var c1 = try qs.CommandBuffer.begin(s1, false);
        try c1.signalSharedEvent(ev, 5);
        _ = try c1.commitAndWait();
        try std.testing.expectEqual(@as(u64, 5), ev.signaledValue());

        // Other stream cannot wait or signal a timeline owned by stream 1.
        var w2 = try qs.CommandBuffer.begin(s2, false);
        try std.testing.expectError(Error.UnsupportedOperation, w2.waitSharedEvent(ev, 5));
        w2.release();
        var sg2 = try qs.CommandBuffer.begin(s2, false);
        try std.testing.expectError(Error.UnsupportedOperation, sg2.signalSharedEvent(ev, 9));
        sg2.release();
        // Waiting for a future value fails immediately on the producer stream.
        var w1 = try qs.CommandBuffer.begin(s1, false);
        try std.testing.expectError(Error.UnsupportedOperation, w1.waitSharedEvent(ev, 9));
        w1.release();
    }

    // Metal: deferred waits checked at commit (SharedEventOpFailed), cross-stream allowed.
    {
        const d = try makeDev(.metal_m5);
        defer d.destroy();
        const vt = d.vtable();
        var dev: qs.Device = .{ .vt = &vt, .raw = @ptrCast(d), .info = d.info };
        var s1 = try dev.createStream();
        defer s1.deinit();
        var s2 = try dev.createStream();
        defer s2.deinit();
        var ev = try dev.createEvent();
        defer ev.deinit();

        var bad = try qs.CommandBuffer.begin(s2, false);
        try bad.waitSharedEvent(ev, 5);
        try std.testing.expectError(Error.SharedEventOpFailed, bad.commitAndWait());

        var c1 = try qs.CommandBuffer.begin(s1, false);
        try c1.signalSharedEvent(ev, 5);
        _ = try c1.commitAndWait();
        var c2 = try qs.CommandBuffer.begin(s2, false);
        try c2.waitSharedEvent(ev, 5);
        try c2.signalSharedEvent(ev, 9);
        _ = try c2.commitAndWait();
        try std.testing.expectEqual(@as(u64, 9), ev.signaledValue());

        // CPU signal is monotonic; lower values are ignored.
        ev.signalCpu(12);
        ev.signalCpu(3);
        try std.testing.expectEqual(@as(u64, 12), ev.signaledValue());
    }

    // Command signals are monotonic (a lower GPU signal never lowers the event).
    {
        const d = try makeDev(.metal_m5);
        defer d.destroy();
        const vt = d.vtable();
        var dev: qs.Device = .{ .vt = &vt, .raw = @ptrCast(d), .info = d.info };
        var s = try dev.createStream();
        defer s.deinit();
        var ev = try dev.createEvent();
        defer ev.deinit();
        ev.signalCpu(12);
        var c = try qs.CommandBuffer.begin(s, false);
        try c.signalSharedEvent(ev, 5);
        _ = try c.commitAndWait();
        try std.testing.expectEqual(@as(u64, 12), ev.signaledValue());
    }

    // Controllable async epoch: signal stays held until releaseHeld().
    {
        var cfg = fake.Preset.cuda_gb10.config();
        cfg.hold_commits = true;
        const d = try makeDevCfg(cfg);
        defer d.destroy();
        const vt = d.vtable();
        var dev: qs.Device = .{ .vt = &vt, .raw = @ptrCast(d), .info = d.info };
        var s = try dev.createStream();
        defer s.deinit();
        const ev_raw = try vt.eventCreate(@ptrCast(d));
        defer vt.eventRelease(ev_raw);
        var c = try qs.CommandBuffer.begin(s, false);
        try c.signalSharedEvent(.{ .vt = &vt, .raw = ev_raw, .owned = false }, 7);
        _ = try c.commitAndWait();
        try std.testing.expectEqual(@as(u64, 0), vt.eventValue(ev_raw));
        try std.testing.expectEqual(@as(usize, 1), d.releaseHeld());
        try std.testing.expectEqual(@as(u64, 7), vt.eventValue(ev_raw));
    }
}

test "fake: kernel compile, dispatch, threadgroup limit, barrier and replay batch" {
    const d = try makeDev(.metal_m5);
    defer d.destroy();
    const vt = d.vtable();
    {
        var dev: qs.Device = .{ .vt = &vt, .raw = @ptrCast(d), .info = d.info };
        var stream = try dev.createStream();
        defer stream.deinit();

        var k = try dev.compileKernel(.msl, "kernel void k() {}", "k", .fast);
        defer k.deinit();
        try std.testing.expectEqual(@as(usize, 1), d.kernels.items.len);
        try std.testing.expectEqualStrings("k", d.kernels.items[0].fnName());
        try std.testing.expectEqual(hal.KernelLanguage.msl, d.kernels.items[0].lang);

        var b = try qs.Buffer.alloc(dev, 64);
        defer b.deinit();

        var cb = try qs.CommandBuffer.begin(stream, false);
        var enc = try cb.beginCompute();
        enc.setPipeline(k);
        try enc.setBuffer(b.raw, 0, 0);
        enc.memoryBarrierBuffers();
        try enc.dispatchThreadgroups(.{ 2, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectEqual(@as(usize, 1), d.dispatches.items.len);
        try std.testing.expectEqual(@as(usize, 1), d.barriers.items.len);
        try std.testing.expect(d.dispatches.items[0].use_threadgroups);

        // Threadgroup larger than max_threads_per_block is refused (by the encoder before the backend call).
        var cb_big = try qs.CommandBuffer.begin(stream, false);
        var enc_big = try cb_big.beginCompute();
        enc_big.setPipeline(k);
        try std.testing.expectError(Error.ThreadgroupSizeExceeded, enc_big.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 32, 2 }));
        enc_big.end();
        cb_big.release();

        // Direct backend launch with an oversized threadgroup (bypassing the encoder) fails on commit.
        var cb_dir = try qs.CommandBuffer.begin(stream, false);
        var enc_dir = try cb_dir.beginCompute();
        enc_dir.setPipeline(k);
        vt.encLaunchBlocks(enc_dir.raw.?, .{ 1, 1, 1 }, .{ 32, 32, 2 });
        enc_dir.end();
        try std.testing.expectError(Error.ThreadgroupSizeExceeded, cb_dir.commitAndWait());

        // Replay batch: valid recording, then each validation failure.
        const cmd_good = [_]hal.ReplayCmd{.{
            .pso = k.raw,
            .binding_start = 0,
            .binding_count = 1,
            .barrier_before = 1,
            .use_threadgroups = 1,
            .grid = .{ 4, 1, 1 },
            .tg = .{ 32, 1, 1 },
            .tgmem_len = 0,
            .tgmem_idx = 0,
        }};
        const bind_good = [_]hal.ReplayBind{.{
            .mtl_buf = b.raw,
            .offset_or_len = 0,
            .bytes_pool_off = 0,
            .patch_id = 0,
            .slot = 0,
            .kind = 0,
        }};
        var cb2 = try qs.CommandBuffer.begin(stream, false);
        var enc2 = try cb2.beginCompute();
        const enc2_raw: *anyopaque = enc2.raw.?;
        try vt.encReplayBatch.?(enc2_raw, &cmd_good, 1, &bind_good, 1, null, 0, null, 0, 1);
        try std.testing.expectError(Error.InvalidShape, vt.encReplayBatch.?(enc2_raw, &cmd_good, 1, &bind_good, 1, null, 0, null, 0, 9));
        const cmd_bad_bind = [_]hal.ReplayCmd{.{ .pso = k.raw, .binding_start = 1, .binding_count = 1, .barrier_before = 0, .use_threadgroups = 1, .grid = .{ 1, 1, 1 }, .tg = .{ 1, 1, 1 }, .tgmem_len = 0, .tgmem_idx = 0 }};
        try std.testing.expectError(Error.InvalidShape, vt.encReplayBatch.?(enc2_raw, &cmd_bad_bind, 1, &bind_good, 1, null, 0, null, 0, 0));
        var bind_patch = bind_good;
        bind_patch[0].kind = 2;
        try std.testing.expectError(Error.InvalidShape, vt.encReplayBatch.?(enc2_raw, &cmd_good, 1, &bind_patch, 1, null, 0, null, 0, 0));
        // Valid patch buffer, then stale (released) and out-of-bounds patch buffers refuse.
        const patch_ok = [_]hal.ReplayPatchTensor{.{ .mtl_buf = b.raw, .byte_offset = 8 }};
        try vt.encReplayBatch.?(enc2_raw, &cmd_good, 1, &bind_patch, 1, null, 0, &patch_ok, 1, 0);
        var patch_oob = [_]hal.ReplayPatchTensor{.{ .mtl_buf = b.raw, .byte_offset = b.len + 1 }};
        try std.testing.expectError(Error.InvalidShape, vt.encReplayBatch.?(enc2_raw, &cmd_good, 1, &bind_patch, 1, null, 0, &patch_oob, 1, 0));
        var b_stale = try qs.Buffer.alloc(dev, 64);
        const stale_raw = b_stale.raw;
        b_stale.deinit();
        var patch_stale = [_]hal.ReplayPatchTensor{.{ .mtl_buf = stale_raw, .byte_offset = 0 }};
        try std.testing.expectError(Error.InvalidShape, vt.encReplayBatch.?(enc2_raw, &cmd_good, 1, &bind_patch, 1, null, 0, &patch_stale, 1, 0));
        d.clearViolations();
        patch_oob[0].mtl_buf = null;
        try std.testing.expectError(Error.InvalidShape, vt.encReplayBatch.?(enc2_raw, &cmd_good, 1, &bind_patch, 1, null, 0, &patch_oob, 1, 0));
        var bind_slot = bind_good;
        bind_slot[0].slot = types.MAX_METAL_BUFFERS;
        try std.testing.expectError(Error.BufferSlotOverflow, vt.encReplayBatch.?(enc2_raw, &cmd_good, 1, &bind_slot, 1, null, 0, null, 0, 0));
        // Threadgroup over limit and shared mem over limit in replay batch.
        var cmd_big_tg = cmd_good;
        cmd_big_tg[0].tg = .{ 32, 32, 2 };
        try std.testing.expectError(Error.ThreadgroupSizeExceeded, vt.encReplayBatch.?(enc2_raw, &cmd_big_tg, 1, &bind_good, 1, null, 0, null, 0, 0));
        var cmd_big_sm = cmd_good;
        cmd_big_sm[0].tgmem_len = d.info.shared_mem_per_block_bytes + 1;
        try std.testing.expectError(Error.InvalidShape, vt.encReplayBatch.?(enc2_raw, &cmd_big_sm, 1, &bind_good, 1, null, 0, null, 0, 0));
        enc2.end();
        _ = try cb2.commitAndWait();

        // Replay batch refuses a kernel from another device.
        const other = try makeDev(.metal_m5);
        defer other.destroy();
        const other_vt = other.vtable();
        var other_dev: qs.Device = .{ .vt = &other_vt, .raw = @ptrCast(other), .info = other.info };
        var k_other = try other_dev.compileKernel(.msl, "x", "k2", .fast);
        defer k_other.deinit();
        var cmd_x = cmd_good;
        cmd_x[0].pso = k_other.raw;
        var cb3 = try qs.CommandBuffer.begin(stream, false);
        var enc3 = try cb3.beginCompute();
        try std.testing.expectError(Error.UnsupportedOperation, vt.encReplayBatch.?(enc3.raw.?, &cmd_x, 1, &bind_good, 1, null, 0, null, 0, 0));
        enc3.end();
        cb3.release();

        try std.testing.expectEqual(@as(usize, 3), d.dispatches.items.len);
    }
    try std.testing.expect(d.isClean());
}

test "fake: deterministic fault injection covers every hook and one-shot consumption" {
    const d = try makeDev(.rdna_strix_halo);
    defer d.destroy();
    const vt = d.vtable();
    const dev_raw: *anyopaque = @ptrCast(d);
    {
        d.fail_next_alloc = Error.OutOfMemory;
        try std.testing.expectError(Error.OutOfMemory, vt.bufferAlloc(dev_raw, 64, .unified_shared));
        try std.testing.expect(d.fail_next_alloc == null);
        const rb = try vt.bufferAlloc(dev_raw, 64, .unified_shared);
        defer vt.bufferRelease(rb.raw);

        {
            const mem = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(types.APPLE_PAGE_SIZE), types.APPLE_PAGE_SIZE);
            defer std.testing.allocator.free(mem);
            d.fail_next_wrap = Error.BufferWrapFailed;
            try std.testing.expectError(Error.BufferWrapFailed, vt.bufferWrapHostNoCopy(dev_raw, @ptrCast(mem.ptr), types.APPLE_PAGE_SIZE));
            try std.testing.expect(d.fail_next_wrap == null);
            const w = try vt.bufferWrapHostNoCopy(dev_raw, @ptrCast(mem.ptr), types.APPLE_PAGE_SIZE);
            vt.bufferRelease(w);
        }

        d.fail_next_stream_create = Error.QueueCreateFailed;
        try std.testing.expectError(Error.QueueCreateFailed, vt.streamCreate(dev_raw));
        const stream = try vt.streamCreate(dev_raw);
        defer vt.streamRelease(stream);

        d.fail_next_event_create = Error.SharedEventCreateFailed;
        try std.testing.expectError(Error.SharedEventCreateFailed, vt.eventCreate(dev_raw));
        const ev = try vt.eventCreate(dev_raw);
        defer vt.eventRelease(ev);

        d.fail_next_compile = Error.PipelineCompileFailed;
        try std.testing.expectError(Error.PipelineCompileFailed, vt.kernelCompile(dev_raw, .hip_c, "x", "x", .fast));
        const ck = try vt.kernelCompile(dev_raw, .hip_c, "x", "x", .fast);
        defer vt.kernelRelease(ck.raw);

        d.fail_next_copy = Error.CommandBufferExecutionFailed;
        try std.testing.expectError(Error.CommandBufferExecutionFailed, vt.copyH2D(stream, rb.raw, 0, "ab"));
        try vt.copyH2D(stream, rb.raw, 0, "ab");
        d.fail_next_copy = Error.CommandBufferExecutionFailed;
        var out: [2]u8 = undefined;
        try std.testing.expectError(Error.CommandBufferExecutionFailed, vt.copyD2H(stream, &out, rb.raw, 0));
        try vt.copyD2H(stream, &out, rb.raw, 0);
        try std.testing.expectEqualStrings("ab", &out);

        d.fail_next_cmd_begin = Error.CommandBufferBeginFailed;
        try std.testing.expectError(Error.CommandBufferBeginFailed, vt.cmdBegin(stream, false));
        const cmd = try vt.cmdBegin(stream, false);
        d.fail_next_cmd_signal = Error.SharedEventOpFailed;
        try std.testing.expectError(Error.SharedEventOpFailed, vt.cmdSignalEvent(cmd, ev, 1));
        try vt.cmdSignalEvent(cmd, ev, 1);
        d.fail_next_event_wait = Error.SharedEventOpFailed;
        try std.testing.expectError(Error.SharedEventOpFailed, vt.cmdWaitEvent(cmd, ev, 1));
        d.fail_next_begin_compute = Error.EncoderBeginFailed;
        try std.testing.expectError(Error.EncoderBeginFailed, vt.cmdBeginCompute(cmd));
        const enc = try vt.cmdBeginCompute(cmd);
        vt.encEnd(enc);
        d.fail_next_commit = Error.CommandBufferCommitFailed;
        try std.testing.expectError(Error.CommandBufferCommitFailed, vt.cmdCommitAsync(cmd));
        try std.testing.expect(d.fail_next_commit == null);
        try vt.cmdCommitAsync(cmd);
        d.fail_next_sync = Error.CommandBufferExecutionFailed;
        try std.testing.expectError(Error.CommandBufferExecutionFailed, vt.cmdWait(cmd));

        // Commit fault inside cmdCommitAndWait still disposes the command.
        const cmd2 = try vt.cmdBegin(stream, false);
        d.fail_next_commit = Error.CommandBufferCommitFailed;
        try std.testing.expectError(Error.CommandBufferCommitFailed, vt.cmdCommitAndWait(cmd2));

        // fail_next_commit is consumed even when the command already failed.
        const cmd3 = try vt.cmdBegin(stream, false);
        const enc3 = try vt.cmdBeginCompute(cmd3);
        vt.encSetKernel(enc3, ck.raw);
        vt.encSetBuffer(enc3, rb.raw, 9999, 0); // out-of-bounds offset marks the command failed
        vt.encEnd(enc3);
        d.fail_next_commit = Error.CommandBufferCommitFailed;
        try std.testing.expectError(Error.CommandBufferCommitFailed, vt.cmdCommitAsync(cmd3));
        try std.testing.expect(d.fail_next_commit == null);
        try std.testing.expectError(Error.InvalidShape, vt.cmdCommitAsync(cmd3));
        vt.cmdRelease(cmd3);

        // Native graph fault hooks.
        d.fail_next_graph_instantiate = Error.OutOfMemory;
        try std.testing.expectError(Error.OutOfMemory, d.instantiateGraph(0));
        const g = try d.instantiateGraph(0);
        d.fail_next_graph_launch = Error.CommandBufferExecutionFailed;
        try std.testing.expectError(Error.CommandBufferExecutionFailed, d.launchGraph(stream, g, 0));
        try d.launchGraph(stream, g, 0);
        d.releaseGraph(g);
    }
    try std.testing.expect(d.isClean());

    // Replay batch fault hook on the Metal preset.
    {
        const m = try makeDev(.metal_m5);
        defer m.destroy();
        const mvt = m.vtable();
        const mraw: *anyopaque = @ptrCast(m);
        {
            const mstream = try mvt.streamCreate(mraw);
            defer mvt.streamRelease(mstream);
            const mbuf = try mvt.bufferAlloc(mraw, 64, .unified_shared);
            defer mvt.bufferRelease(mbuf.raw);
            const mk = try mvt.kernelCompile(mraw, .msl, "x", "x", .fast);
            defer mvt.kernelRelease(mk.raw);
            const mcmd = try mvt.cmdBegin(mstream, false);
            const menc = try mvt.cmdBeginCompute(mcmd);
            const rcmd = [_]hal.ReplayCmd{.{ .pso = mk.raw, .binding_start = 0, .binding_count = 1, .barrier_before = 0, .use_threadgroups = 1, .grid = .{ 1, 1, 1 }, .tg = .{ 1, 1, 1 }, .tgmem_len = 0, .tgmem_idx = 0 }};
            const rbind = [_]hal.ReplayBind{.{ .mtl_buf = mbuf.raw, .offset_or_len = 0, .bytes_pool_off = 0, .patch_id = 0, .slot = 0, .kind = 0 }};
            m.fail_next_replay_batch = Error.EncoderBeginFailed;
            try std.testing.expectError(Error.EncoderBeginFailed, mvt.encReplayBatch.?(menc, &rcmd, 1, &rbind, 1, null, 0, null, 0, 0));
            try mvt.encReplayBatch.?(menc, &rcmd, 1, &rbind, 1, null, 0, null, 0, 0);
            mvt.encEnd(menc);
            try mvt.cmdCommitAsync(mcmd);
            _ = try mvt.cmdWait(mcmd);
        }
        try std.testing.expect(m.isClean());
    }
}

test "fake: alloc limits, page-rounded budget and cross-device copy refusal" {
    // > max_buffer_bytes is refused.
    {
        const d = try makeDev(.cuda_discrete);
        defer d.destroy();
        const vt = d.vtable();
        const dev_raw: *anyopaque = @ptrCast(d);
        try std.testing.expectError(Error.BufferAllocFailed, vt.bufferAlloc(dev_raw, d.info.max_buffer_bytes + 1, .device_local));
    }

    // Budget counts the page-rounded allocation length: with a 16 KiB page, a 12 KiB budget
    // refuses even a 1 KiB request (page-rounded to 16 KiB); a 16 KiB budget fits exactly one page.
    {
        var cfg = fake.Preset.metal_m5.config();
        cfg.alloc_budget_bytes = 12 * 1024;
        const m = try makeDevCfg(cfg);
        defer m.destroy();
        const mvt = m.vtable();
        try std.testing.expectError(Error.BufferAllocFailed, mvt.bufferAlloc(@ptrCast(m), 1024, .unified_shared));

        cfg.alloc_budget_bytes = 16 * 1024;
        const m2 = try makeDevCfg(cfg);
        defer m2.destroy();
        const mvt2 = m2.vtable();
        const fit = try mvt2.bufferAlloc(@ptrCast(m2), 1024, .unified_shared);
        try std.testing.expectError(Error.BufferAllocFailed, mvt2.bufferAlloc(@ptrCast(m2), 1, .unified_shared));
        mvt2.bufferRelease(fit.raw);
    }

    // Cross-device buffer copy refused.
    {
        const a = try makeDev(.cuda_gb10);
        defer a.destroy();
        const b = try makeDev(.cuda_gb10);
        defer b.destroy();
        const va = a.vtable();
        const vb = b.vtable();
        const sa = try va.streamCreate(@ptrCast(a));
        defer va.streamRelease(sa);
        const buf_b = try vb.bufferAlloc(@ptrCast(b), 64, .device_local);
        defer vb.bufferRelease(buf_b.raw);
        try std.testing.expectError(Error.UnsupportedOperation, va.copyH2D(sa, buf_b.raw, 0, "ab"));
        var out: [2]u8 = undefined;
        try std.testing.expectError(Error.UnsupportedOperation, va.copyD2H(sa, &out, buf_b.raw, 0));
    }
}

test "fake: uncommitted cmdWait disposes the command (matches real CUDA)" {
    const d = try makeDev(.cuda_gb10);
    defer d.destroy();
    const vt = d.vtable();
    const dev_raw: *anyopaque = @ptrCast(d);
    {
        const stream = try vt.streamCreate(dev_raw);
        defer vt.streamRelease(stream);
        const cmd = try vt.cmdBegin(stream, false);
        const disposed_before = d.disposed_cmds;
        try std.testing.expectError(Error.CommandBufferExecutionFailed, vt.cmdWait(cmd));
        try std.testing.expectEqual(@as(usize, 0), d.cmd_tbl.live);
        try std.testing.expectEqual(disposed_before + 1, d.disposed_cmds);
    }
    try std.testing.expect(d.isClean());
}

test "fake: native graph hook helpers record instantiate, launch, release" {
    const d = try makeDev(.cuda_discrete);
    defer d.destroy();
    const vt = d.vtable();
    const dev_raw: *anyopaque = @ptrCast(d);
    {
        const stream = try vt.streamCreate(dev_raw);
        defer vt.streamRelease(stream);

        // VTable graph hooks stay null (no preset implements native graphs yet).
        try std.testing.expect(vt.graphInstantiate == null and vt.graphLaunch == null and vt.graphRelease == null);

        const g = try d.instantiateGraph(0x1234);
        try d.launchGraph(stream, g, 0x5678);
        try d.launchGraph(stream, g, 0x9abc);
        d.releaseGraph(g);
        try std.testing.expectEqual(@as(usize, 4), d.graphs.items.len);
        try std.testing.expectEqual(fake.GraphKind.instantiate, d.graphs.items[0].kind);
        try std.testing.expectEqual(@as(usize, 0x1234), d.graphs.items[0].patch_tensors);
        try std.testing.expectEqual(fake.GraphKind.launch, d.graphs.items[1].kind);
        try std.testing.expectEqual(@as(usize, 0x5678), d.graphs.items[1].patch_tensors);
        try std.testing.expectEqual(fake.GraphKind.launch, d.graphs.items[2].kind);
        try std.testing.expectEqual(fake.GraphKind.release, d.graphs.items[3].kind);
    }
    try std.testing.expect(d.isClean());
}

test "fake: WrapCache, Arena, PipelineCache and ReplayGraph run on all presets with per-backend hooks" {
    for (fake.Preset.all) |preset| {
        const d = try makeDev(preset);
        defer d.destroy();
        const vt = d.vtable();
        const cfg = d.info;
        {
            var dev = try qs.Device.initWithVTable(&vt);
            defer dev.deinit();
            var stream = try dev.createStream();
            defer stream.deinit();

            // WrapCache: only backends that support host wraps.
            if (preset == .metal_m5 or preset == .rdna_strix_halo) {
                var wraps = qs.WrapCache.initWithVTable(std.testing.allocator, &vt);
                defer wraps.deinit();
                const mem = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(types.APPLE_PAGE_SIZE), types.APPLE_PAGE_SIZE);
                defer std.testing.allocator.free(mem);
                const v1 = try wraps.wrapExternal(dev, @ptrCast(mem.ptr), 512);
                const v2 = try wraps.wrapExternal(dev, @ptrCast(mem.ptr + 256), 512);
                try std.testing.expectEqual(v1.mtl_buf, v2.mtl_buf);
                try std.testing.expectEqual(@as(usize, 1), wraps.count());
                wraps.invalidateRange(@ptrCast(mem.ptr), 512);
                try std.testing.expectEqual(@as(usize, 0), wraps.count());
            } else {
                var wraps = qs.WrapCache.initWithVTable(std.testing.allocator, &vt);
                defer wraps.deinit();
                const mem = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(types.APPLE_PAGE_SIZE), types.APPLE_PAGE_SIZE);
                defer std.testing.allocator.free(mem);
                try std.testing.expectError(Error.UnsupportedOperation, wraps.wrapExternal(dev, @ptrCast(mem.ptr), 512));
                try std.testing.expectEqual(@as(usize, 0), wraps.count());
            }

            // Arena: capacity rounds up to 16 KiB, allocates from the preset's default domain.
            {
                var arena = try qs.Arena.init(dev, 512);
                defer arena.deinit();
                try std.testing.expect(arena.capacity() >= types.APPLE_PAGE_SIZE);
                const t = try arena.allocTensor(&.{ 4, 4 }, .float32);
                try std.testing.expectEqual(@as(usize, 0), t.byte_offset);
                const t2 = try arena.allocTensor(&.{ 8, 8 }, .bfloat16);
                try std.testing.expectEqual(@as(usize, qs.arena.ARENA_ALIGN), t2.byte_offset);
                try std.testing.expectError(Error.ArenaOutOfMemory, arena.allocTensor(&.{ 1024, 1024 }, .float32));
                if (cfg.has_unified_memory) {
                    try std.testing.expect(t.host_ptr != null);
                } else {
                    try std.testing.expect(t.host_ptr == null);
                }
            }

            // PipelineCache: compiles once per key and releases on deinit.
            {
                var pipes = qs.PipelineCache.init(std.testing.allocator);
                defer pipes.deinit();
                const lang: hal.KernelLanguage = switch (cfg.backend) {
                    .metal => .msl,
                    .cuda => .cuda_c,
                    .hip => .hip_c,
                    .rdna4_hsa => .hsaco,
                };
                const kernels_before = d.kernels.items.len;
                const p1 = try pipes.getOrCompileLang(dev, lang, "kernel source", "kern", .fast);
                const p2 = try pipes.getOrCompileLang(dev, lang, "kernel source", "kern", .fast);
                try std.testing.expectEqual(p1.raw, p2.raw);
                try std.testing.expectEqual(@as(usize, 1), pipes.count());
                try std.testing.expectEqual(kernels_before + 1, d.kernels.items.len);
            }

            // ReplayGraph: capture one dispatch and replay it. Metal uses the baked batch path;
            // CUDA/HIP/RDNA4 fall back to per-command replay (encReplayBatch and encSetBuffers null).
            {
                var g = qs.ReplayGraph.init(std.testing.allocator);
                defer g.deinit();
                const lang: hal.KernelLanguage = switch (cfg.backend) {
                    .metal => .msl,
                    .cuda => .cuda_c,
                    .hip => .hip_c,
                    .rdna4_hsa => .hsaco,
                };
                var k = try dev.compileKernel(lang, "kernel", "kern", .fast);
                defer k.deinit();
                var b = try qs.Buffer.alloc(dev, 64);
                defer b.deinit();

                var cb = try qs.CommandBuffer.begin(stream, false);
                var enc = try cb.beginCompute();
                enc.attachRecorder(&g);
                enc.setPipeline(k);
                try enc.setBuffer(b.raw, 0, 0);
                try enc.dispatchThreadgroups(.{ 2, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
                try std.testing.expectEqual(@as(usize, 1), g.cmdCount());
                try g.bakeReplayBatch();
                try std.testing.expectEqual(vt.encReplayBatch != null, g.baked_valid);

                const before = d.dispatches.items.len;
                var cb2 = try qs.CommandBuffer.begin(stream, false);
                var enc2 = try cb2.beginCompute();
                try g.replay(&enc2, &.{});
                enc2.end();
                _ = try cb2.commitAndWait();
                try std.testing.expectEqual(before + 1, d.dispatches.items.len);
            }
        }
        try std.testing.expect(d.isClean());
    }
}

test "fake: 64 KiB page refuses 16 KiB wrap bounds and accepts aligned 64 KiB" {
    const mem = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(types.APPLE_PAGE_SIZE), types.APPLE_PAGE_SIZE);
    defer std.testing.allocator.free(mem);
    var mcfg = fake.Preset.metal_m5.config();
    mcfg.page_size = .p64k;
    const m = try makeDevCfg(mcfg);
    defer m.destroy();
    const mvt = m.vtable();
    try std.testing.expectError(Error.BufferWrapFailed, mvt.bufferWrapHostNoCopy(@ptrCast(m), @ptrCast(mem.ptr), types.APPLE_PAGE_SIZE));
    const mem64 = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(64 * 1024), 64 * 1024);
    defer std.testing.allocator.free(mem64);
    const h = try mvt.bufferWrapHostNoCopy(@ptrCast(m), @ptrCast(mem64.ptr), 64 * 1024);
    mvt.bufferRelease(h);
    try std.testing.expect(m.isClean());
}

test "fake: SlabPool acquires, reuses and releases without leaks on non-Metal presets" {
    // Metal SlabPool residency/purge hooks call Metal C helpers directly (pool.zig), so the
    // Metal preset path stays with the H1/H5 follow-ups; every other preset runs the full VTable.
    for ([_]fake.Preset{ .cuda_gb10, .cuda_discrete, .rdna_strix_halo, .rdna4_discrete }) |preset| {
        const d = try makeDev(preset);
        defer d.destroy();
        const vt = d.vtable();
        {
            var dev = try qs.Device.initWithVTable(&vt);
            defer dev.deinit();
            var stream = try dev.createStream();
            defer stream.deinit();

            var pool = try qs.SlabPool.init(std.testing.allocator, dev, stream);
            defer pool.deinit();

            const p1 = try pool.acquire(8192);
            try std.testing.expect(!p1.from_pool);
            try std.testing.expectEqual(@as(usize, 8192), p1.capacity);
            pool.release(p1, 0);
            try std.testing.expectEqual(@as(usize, 8192), pool.pooledBytes());

            const p2 = try pool.acquire(8192);
            try std.testing.expect(p2.from_pool);
            try std.testing.expectEqual(p1.buf.raw, p2.buf.raw);
            pool.release(p2, 0);
            pool.clearCache();
            try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
        }
        try std.testing.expect(d.isClean());
    }
}
