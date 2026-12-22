//! Shared helpers for the GPU tests (NAX and residency-set gates, BF16/F32 tolerance helpers, guarded outputs).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");

pub const RequireNaxMode = enum { optional, required };

pub fn parseRequireNaxValue(raw: ?[]const u8) !RequireNaxMode {
    const val = raw orelse return .optional;
    if (val.len == 0) return .optional;
    const enabled = qs.qsenv.parseBool01(val) catch |err| {
        std.debug.print("[quicksilver] invalid QS_REQUIRE_NAX='{s}' (expected '0' or '1')\n", .{val});
        return err;
    };
    return if (enabled) .required else .optional;
}

pub fn requireNaxFromEnv() !RequireNaxMode {
    const raw = if (std.c.getenv("QS_REQUIRE_NAX")) |p| std.mem.span(p) else null;
    return parseRequireNaxValue(raw);
}

pub fn checkOptionalNaxSectionWithMode(supports_nax: bool, mode: RequireNaxMode, test_label: []const u8) !bool {
    if (supports_nax) return true;
    switch (mode) {
        .required => {
            std.debug.print("[quicksilver] FAIL {s}: QS_REQUIRE_NAX=1 requires Metal 4.0 NAX support, but device reports supportsNax()=false\n", .{test_label});
            return error.NaxRequired;
        },
        .optional => {
            std.debug.print("[quicksilver] Skipping NAX section of {s} (Metal 4.0 NAX unavailable)\n", .{test_label});
            return false;
        },
    }
}

pub fn checkOptionalNaxSection(info: qs.backend.DeviceInfo, test_label: []const u8) !bool {
    const mode = try requireNaxFromEnv();
    return checkOptionalNaxSectionWithMode(info.supportsNax(), mode, test_label);
}

pub fn requireNax(info: qs.backend.DeviceInfo, test_label: []const u8) !void {
    if (!try checkOptionalNaxSection(info, test_label)) {
        return error.SkipZigTest;
    }
}

pub const HOST_DEPENDENT_TSV: []const u8 = @embedFile("parity_host_dependent.tsv");

/// Look up the recording GPU family (e.g. `"M5"`) for a `kind=gpu_test` row in
/// `scripts/abi/parity-host-dependent.tsv`. Returns `null` if the test is not listed.
pub fn lookupHostRecordedFamily(tsv: []const u8, full_test_name: []const u8) ?[]const u8 {
    var saw_header = false;
    var lines = std.mem.splitScalar(u8, tsv, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        if (!saw_header) {
            saw_header = true;
            continue;
        }
        var cols = std.mem.splitScalar(u8, line, '\t');
        const kind = cols.next() orelse continue;
        const id = cols.next() orelse continue;
        const device = cols.next() orelse continue;
        _ = cols.next() orelse continue;
        if (cols.next() != null) continue;
        if (std.mem.eql(u8, kind, "gpu_test") and std.mem.eql(u8, id, full_test_name)) {
            return device;
        }
    }
    return null;
}

/// Gate a GPU test whose recorded bit-exact constants belong to one GPU family listed in
/// `scripts/abi/parity-host-dependent.tsv` (`kind=gpu_test`). Fails closed with
/// `error.HostRecordedTestUnlisted` if the test is missing from the table, runs bit-exact
/// only on the exact recorded chip family (e.g. `"M5"`), and returns `error.SkipZigTest`
/// with a named reason on every other GPU (M1-M4, M6+, Apple Paravirtual, etc.).
pub fn requireRecordedHostFamilyInTsv(
    tsv: []const u8,
    info: qs.backend.DeviceInfo,
    full_test_name: []const u8,
) !void {
    const want_family = lookupHostRecordedFamily(tsv, full_test_name) orelse {
        std.debug.print("[quicksilver] FAIL {s}: missing kind=gpu_test entry in parity-host-dependent.tsv\n", .{full_test_name});
        return error.HostRecordedTestUnlisted;
    };
    const actual_family = info.appleChipFamily();
    if (actual_family != null and std.mem.eql(u8, actual_family.?, want_family)) {
        return;
    }
    std.debug.print(
        "[quicksilver] Skipping host-recorded test {s} (recorded on {s}, host is {s} [{s}])\n",
        .{ full_test_name, want_family, actual_family orelse "other", info.name() },
    );
    return error.SkipZigTest;
}

pub fn requireRecordedHostFamily(info: qs.backend.DeviceInfo, full_test_name: []const u8) !void {
    return requireRecordedHostFamilyInTsv(HOST_DEPENDENT_TSV, info, full_test_name);
}

pub fn checkResidencySetsWithMode(
    supported: bool,
    mode: RequireNaxMode,
    test_label: []const u8,
    dev_name: []const u8,
) !void {
    if (supported) return;
    switch (mode) {
        .required => {
            std.debug.print("[quicksilver] FAIL {s}: QS_REQUIRE_NAX=1 requires MTLResidencySet support, but device '{s}' lacks it\n", .{ test_label, dev_name });
            return error.ResidencySetUnsupported;
        },
        .optional => {
            std.debug.print("[quicksilver] Skipping {s} (MTLResidencySet unsupported on device '{s}')\n", .{ test_label, dev_name });
            return error.SkipZigTest;
        },
    }
}

/// Single owner of the `MTLResidencySet` capability gate for residency-set GPU tests.
/// Probes `MTLDevice` directly (independent of `qs_queue_create`) so:
/// - non-macOS, dynamic Metal plugins, macOS < 15, or GPUs without Metal 3
///   `MTLResidencySet` support (e.g. Apple Paravirtual Apple5 GPU) skip loudly with
///   a reason (unless `QS_REQUIRE_NAX=1`, which fails closed);
/// - Metal 3 / Apple Silicon macOS 15+ hardware never skips: if `qs_queue_create`
///   fails to create `QsQueueState.rs`, the test still fails hard.
pub fn requireResidencySets(test_label: []const u8) !void {
    const builtin = @import("builtin");
    if (comptime builtin.os.tag != .macos) {
        std.debug.print("[quicksilver] Skipping {s} (MTLResidencySet requires macOS 15+)\n", .{test_label});
        return error.SkipZigTest;
    }
    if (qs.BackendRegistry.isDynamicallyLoaded(.metal)) {
        std.debug.print("[quicksilver] Skipping {s} (dynamic Metal plugin does not expose internal test probes)\n", .{test_label});
        return error.SkipZigTest;
    }
    var dev = try qs.Device.initBackend(.metal);
    defer dev.deinit();
    const mode = try requireNaxFromEnv();
    try checkResidencySetsWithMode(
        qs.backend.metal.supportsResidencySetsForTest(dev.raw),
        mode,
        test_label,
        dev.info.name(),
    );
}

pub fn handleMissingDeviceWithMode(err: anyerror, mode: RequireNaxMode) anyerror {
    return switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => switch (mode) {
            .required => err,
            .optional => error.SkipZigTest,
        },
        else => err,
    };
}

pub fn handleMissingDevice(err: anyerror) anyerror {
    const mode = requireNaxFromEnv() catch |env_err| return env_err;
    return handleMissingDeviceWithMode(err, mode);
}

pub fn lcgNext(state: *u64) u32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return @intCast(state.* >> 32);
}

pub fn randUniform(state: *u64, lo: f32, hi: f32) f32 {
    const u: f32 = @as(f32, @floatFromInt(lcgNext(state) & 0x00ff_ffff)) / 16777216.0;
    return lo + (hi - lo) * u;
}

pub fn fusionBufSlot(comptime root: anytype, comptime name: []const u8) u32 {
    return comptime blk: {
        const kg_fusion = @import("quickgroup_fusion");
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown fusion buffer operand: " ++ name);
    };
}

pub fn fusionParamsSlot(comptime root: anytype) u32 {
    return comptime blk: {
        const kg_fusion = @import("quickgroup_fusion");
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}

test "requireRecordedHostFamily runs only on recorded chip family and skips all others" {
    const makeInfo = struct {
        fn call(name: []const u8, arch: []const u8) qs.backend.DeviceInfo {
            var obs: qs.capability.QdObservation = .{};
            obs.setName(name);
            obs.setArchName(arch);
            return qs.backend.DeviceInfo.fromMetalObservation(obs);
        }
    }.call;

    const listed_tests = [_][]const u8{
        "gpu_tests.sdpa.test.gpu: #667 qs_elem_slice5b layer_norm (qs_ln_f32, qs_ln_f16, qs_ln_bf16, affine + null weight/bias) bit-exact vs Stock MLX 0.33.0",
        "gpu_tests.sdpa.test.gpu: #667 qs_elem_slice5b masked SDPA (bf16, mlx_bf16, mlx_f32, mlx_2pass_{1,2}_bf16) bit-exact vs Stock MLX 0.33.0",
        "gpu_tests.mlx_compat.test.gpu: #667 qs_elem_slice4b threefry_gen normal (mlx_random_normal) exact vs Stock MLX 0.33.0",
    };
    const m5_max = makeInfo("Apple M5 Max", "applegpu_g17s");
    const m5_base = makeInfo("Apple M5", "applegpu_g17g");
    const non_m5_hosts = [_]qs.backend.DeviceInfo{
        makeInfo("Apple M4 Max", "applegpu_g16s"),
        makeInfo("Apple M3 Max", "applegpu_g15s"),
        makeInfo("Apple M2 Max", "applegpu_g14s"),
        makeInfo("Apple M1 Max", "applegpu_g13s"),
        makeInfo("Apple M6 Max", "applegpu_g18s"),
        makeInfo("Apple A19", "applegpu_g17p"),
        makeInfo("Apple Paravirtual device", ""),
        makeInfo("Apple Paravirtual device", "paravirtual"),
        blk: {
            var cuda_m5 = makeInfo("NVIDIA GPU", "applegpu_g17s");
            cuda_m5.backend = .cuda;
            break :blk cuda_m5;
        },
    };

    for (listed_tests) |full_name| {
        try std.testing.expectEqualStrings("M5", lookupHostRecordedFamily(HOST_DEPENDENT_TSV, full_name).?);
        try requireRecordedHostFamily(m5_max, full_name);
        try requireRecordedHostFamily(m5_base, full_name);
        for (non_m5_hosts) |host| {
            try std.testing.expectError(error.SkipZigTest, requireRecordedHostFamily(host, full_name));
        }
    }

    // Unlisted tests fail closed even on M5.
    try std.testing.expectError(
        error.HostRecordedTestUnlisted,
        requireRecordedHostFamily(m5_max, "gpu_tests.sdpa.test.gpu: unlisted_host_recorded_test"),
    );
    // Parity rows in the same TSV must not match gpu_test lookups.
    try std.testing.expect(lookupHostRecordedFamily(HOST_DEPENDENT_TSV, "mlx_log2") == null);
}
