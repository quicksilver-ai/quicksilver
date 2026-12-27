//! Shared helpers for the GPU tests (NAX and residency-set gates, BF16/F32 tolerance helpers, guarded outputs).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const quickmlx = @import("quickmlx");
const test_operands = @import("test_operands.zig");
const llm_ref = @import("llm_ref.zig");

pub const Fp32SubnormalMode = enum {
    ftz,
    ieee_subnormals,
};

/// Classify a 4-word GPU FP32 subnormal probe result (`mul2 = a * 2.0f`, `eq0 = (a == 0.0f)`,
/// `gt0 = (a > 0.0f)`, `rcp = 1.0f / b` where `a = 0x0000_0001` and `b = 0x7E96_7699`).
/// Fails closed with `error.MixedFp32SubnormalBehavior` if mul, compare, and reciprocal disagree.
pub fn classifyFp32SubnormalProbe(mul2: u32, eq0: u32, gt0: u32, rcp: u32) !Fp32SubnormalMode {
    const mul_ftz = (mul2 == 0);
    const mul_ieee = (mul2 == 0x0000_0002);
    const cmp_ftz = (eq0 == 1 and gt0 == 0);
    const cmp_ieee = (eq0 == 0 and gt0 == 1);
    const rcp_ftz = (rcp == 0);
    const rcp_ieee = ((rcp & 0x7F80_0000) == 0 and (rcp & 0x007F_FFFF) != 0);
    if (mul_ftz and cmp_ftz and rcp_ftz) return .ftz;
    if (mul_ieee and cmp_ieee and rcp_ieee) return .ieee_subnormals;
    return error.MixedFp32SubnormalBehavior;
}

var cached_fp32_subnormal_mode: ?Fp32SubnormalMode = null;

const FP32_SUBNORMAL_PROBE_MSL =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void qs_probe_fp32_subnormals(
    \\    device const uint *in_bits [[buffer(0)]],
    \\    device uint *out_bits [[buffer(1)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\    if (gid != 0u) return;
    \\    float a = as_type<float>(in_bits[0]);
    \\    float b = as_type<float>(in_bits[1]);
    \\    out_bits[0] = as_type<uint>(a * 2.0f);
    \\    out_bits[1] = (a == 0.0f) ? 1u : 0u;
    \\    out_bits[2] = (a > 0.0f) ? 1u : 0u;
    \\    out_bits[3] = as_type<uint>(1.0f / b);
    \\}
;

/// Single-owner live GPU probe of Metal FP32 subnormal execution (`ftz` vs `ieee_subnormals`).
/// Probes mul, compare (`== 0` / `> 0`), and reciprocal separately in both `.mlx_safe` and `.fast`
/// math modes, prints the probe result once per suite run, caches it, and fails closed if any
/// operation or math mode disagrees.
pub fn probeFp32SubnormalMode(ctx: *qs.Context, tt: anytype) !Fp32SubnormalMode {
    if (cached_fp32_subnormal_mode) |mode| return mode;

    var pipe_safe = try ctx.dev.compileKernel(.msl, FP32_SUBNORMAL_PROBE_MSL, "qs_probe_fp32_subnormals", .mlx_safe);
    defer pipe_safe.deinit();
    var pipe_fast = try ctx.dev.compileKernel(.msl, FP32_SUBNORMAL_PROBE_MSL, "qs_probe_fp32_subnormals", .fast);
    defer pipe_fast.deinit();

    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x50B0_0001 });
    defer case.deinit();

    const probe_in = [_]u32{ 0x0000_0001, 0x7E96_7699 };
    const in_op = try case.input("fp32_probe_in", .uint32, &.{2}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = &probe_in },
    });
    const out_safe = try case.output("fp32_probe_safe", .uint32, &.{4}, .{ .layout = .packed_no_contract });
    const out_fast = try case.output("fp32_probe_fast", .uint32, &.{4}, .{ .layout = .packed_no_contract });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pipe_safe);
    try enc.setTensorReadOnly(in_op.tensor, 0);
    try enc.setTensor(out_safe.tensor, 1);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    try enc.bindPipeline(tt, pipe_fast);
    try enc.setTensorReadOnly(in_op.tensor, 0);
    try enc.setTensor(out_fast.tensor, 1);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    const s_got = try out_safe.logical(u32);
    const f_got = try out_fast.logical(u32);
    try out_safe.expectEqual(u32, s_got);
    try out_fast.expectEqual(u32, f_got);
    try case.finish();

    const s_mode = classifyFp32SubnormalProbe(s_got[0], s_got[1], s_got[2], s_got[3]) catch |err| {
        std.debug.print(
            "[quicksilver] FAIL GPU FP32 subnormal probe (mixed in .mlx_safe, device={s}): mul2=0x{x:0>8}, eq0={d}, gt0={d}, rcp=0x{x:0>8}\n",
            .{ ctx.dev.info.name(), s_got[0], s_got[1], s_got[2], s_got[3] },
        );
        return err;
    };
    const f_mode = classifyFp32SubnormalProbe(f_got[0], f_got[1], f_got[2], f_got[3]) catch |err| {
        std.debug.print(
            "[quicksilver] FAIL GPU FP32 subnormal probe (mixed in .fast, device={s}): mul2=0x{x:0>8}, eq0={d}, gt0={d}, rcp=0x{x:0>8}\n",
            .{ ctx.dev.info.name(), f_got[0], f_got[1], f_got[2], f_got[3] },
        );
        return err;
    };
    if (s_mode != f_mode) {
        std.debug.print(
            "[quicksilver] FAIL GPU FP32 subnormal probe (.mlx_safe={s} != .fast={s}, device={s}): safe=[mul2=0x{x:0>8}, eq0={d}, gt0={d}, rcp=0x{x:0>8}] fast=[mul2=0x{x:0>8}, eq0={d}, gt0={d}, rcp=0x{x:0>8}]\n",
            .{ @tagName(s_mode), @tagName(f_mode), ctx.dev.info.name(), s_got[0], s_got[1], s_got[2], s_got[3], f_got[0], f_got[1], f_got[2], f_got[3] },
        );
        return error.MixedFp32SubnormalBehavior;
    }

    std.debug.print(
        "[quicksilver] GPU FP32 subnormal mode: {s} (device={s}, safe=[mul2=0x{x:0>8}, eq0={d}, gt0={d}, rcp=0x{x:0>8}], fast=[mul2=0x{x:0>8}, eq0={d}, gt0={d}, rcp=0x{x:0>8}])\n",
        .{ @tagName(s_mode), ctx.dev.info.name(), s_got[0], s_got[1], s_got[2], s_got[3], f_got[0], f_got[1], f_got[2], f_got[3] },
    );
    cached_fp32_subnormal_mode = s_mode;
    return s_mode;
}

/// Exact IEEE-754 f32 sort key under the probed GPU FP32 subnormal mode (NaN last, ±0 tied,
/// subnormals either flushed to ±0 on `.ftz` or preserving strict IEEE order on `.ieee_subnormals`).
pub fn floatToSortKeyForMode(bits: u32, mode: Fp32SubnormalMode) u32 {
    return switch (mode) {
        .ftz => quickmlx.mlx.floatToSortKey(@bitCast(bits)),
        .ieee_subnormals => blk: {
            if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) break :blk 0xFFFF_FFFF;
            if ((bits & 0x7FFF_FFFF) == 0) break :blk 0x8000_0000;
            break :blk if ((bits & 0x8000_0000) != 0) ~bits else (bits ^ 0x8000_0000);
        },
    };
}

/// Exact MLX NaN-first argmax comparator under the probed GPU FP32 subnormal mode.
pub fn argmaxBetterForMode(cand_v: f32, cand_i: usize, best_v: f32, best_i: usize, mode: Fp32SubnormalMode) bool {
    return switch (mode) {
        .ftz => llm_ref.argmaxBetterMlx(cand_v, cand_i, best_v, best_i),
        .ieee_subnormals => blk: {
            const c_nan = std.math.isNan(cand_v);
            const b_nan = std.math.isNan(best_v);
            if (c_nan) break :blk !b_nan or (cand_i < best_i);
            if (b_nan) break :blk false;
            if (cand_v > best_v) break :blk true;
            if (cand_v < best_v) break :blk false;
            break :blk cand_i < best_i;
        },
    };
}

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

/// Fail-closed residency membership assertion (#392, #528):
/// - When the device supports Metal 3 `MTLResidencySet` (all Apple Silicon macOS 15+ hardware),
///   `residencyContainsForTest` MUST return a non-null bool equal to `want` (never silently pass).
/// - When the device does not support residency sets (e.g. paravirtual CI VM or dynamic Metal
///   plugin without internal test probes), `residencyContainsForTest` MUST return `null`.
pub fn expectResidencyContains(dev_raw: *anyopaque, queue_raw: *anyopaque, buf_raw: *anyopaque, want: bool) !void {
    if (qs.backend.metal.supportsResidencySetsForTest(dev_raw)) {
        const is_res = qs.backend.metal.residencyContainsForTest(queue_raw, buf_raw) orelse
            return error.TestUnexpectedResult;
        try std.testing.expectEqual(want, is_res);
    } else {
        try std.testing.expectEqual(@as(?bool, null), qs.backend.metal.residencyContainsForTest(queue_raw, buf_raw));
    }
}

pub const SdpaRef = struct {
    want: []u16,
    floors: []f32,

    pub fn deinit(self: SdpaRef, allocator: std.mem.Allocator) void {
        allocator.free(self.want);
        allocator.free(self.floors);
    }
};

/// Independent f64 host reference + analytical per-element BF16 error floors (`denseAttentionFloor`)
/// for 4D GQA SDPA `[B, HQ, SQ, D] x [B, HKV, SK, D] -> [B, HQ, SQ, D]`.
pub fn computeSdpaRefBf16(
    allocator: std.mem.Allocator,
    q_s: []const u16,
    k_s: []const u16,
    v_s: []const u16,
    B: usize,
    HQ: usize,
    HKV: usize,
    SQ: usize,
    SK: usize,
    D: usize,
    scale: f32,
    is_causal: bool,
    causal_off: u32,
    bf16_weights: bool,
) !SdpaRef {
    const total = B * HQ * SQ * D;
    const out = try allocator.alloc(u16, total);
    errdefer allocator.free(out);
    const floors = try allocator.alloc(f32, total);
    errdefer allocator.free(floors);
    const scores = try allocator.alloc(f64, SK);
    defer allocator.free(scores);
    const gqa = HQ / HKV;
    const scale_f64: f64 = scale;

    for (0..B) |b| {
        for (0..HQ) |hq| {
            const hkv = hq / gqa;
            for (0..SQ) |sq| {
                const max_k = if (is_causal) @min(SK, @as(usize, causal_off) + sq + 1) else SK;
                var m_max: f64 = -std.math.inf(f64);
                var dot_sum_max: f64 = 0.0;
                for (0..max_k) |sk| {
                    var dot: f64 = 0.0;
                    var dot_abs: f64 = 0.0;
                    const q_base = ((b * HQ + hq) * SQ + sq) * D;
                    const k_base = ((b * HKV + hkv) * SK + sk) * D;
                    for (0..D) |di| {
                        const qv: f64 = qs.bf16ToF32(q_s[q_base + di]);
                        const kv: f64 = qs.bf16ToF32(k_s[k_base + di]);
                        dot += qv * kv;
                        dot_abs += @abs(qv * kv);
                    }
                    if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
                    scores[sk] = dot * scale_f64;
                    if (scores[sk] > m_max) m_max = scores[sk];
                }
                var l_sum: f64 = 0.0;
                for (0..max_k) |sk| {
                    scores[sk] = @exp(scores[sk] - m_max);
                    l_sum += scores[sk];
                }
                const o_base = ((b * HQ + hq) * SQ + sq) * D;
                for (0..D) |di| {
                    var acc: f64 = 0.0;
                    var sum_abs_v: f64 = 0.0;
                    var max_abs_v: f64 = 0.0;
                    for (0..max_k) |sk| {
                        const v_base = ((b * HKV + hkv) * SK + sk) * D;
                        const vv: f64 = qs.bf16ToF32(v_s[v_base + di]);
                        acc += (scores[sk] / l_sum) * vv;
                        const av = @abs(vv);
                        sum_abs_v += av;
                        if (av > max_abs_v) max_abs_v = av;
                    }
                    out[o_base + di] = qs.f32ToBf16(@floatCast(acc));
                    floors[o_base + di] = test_operands.attentionWeightsFloor(
                        max_k,
                        D,
                        scale,
                        dot_sum_max,
                        sum_abs_v,
                        0.0,
                        max_abs_v,
                        bf16_weights,
                    );
                }
            }
        }
    }
    return .{ .want = out, .floors = floors };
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
        "packages.quickmlx.test.gpu.sdpa.test.gpu: #667 qs_elem_slice5b layer_norm (qs_ln_f32, qs_ln_f16, qs_ln_bf16, affine + null weight/bias) bit-exact vs Stock MLX 0.33.0",
        "packages.quickmlx.test.gpu.sdpa.test.gpu: #667 qs_elem_slice5b masked SDPA (bf16, mlx_bf16, mlx_f32, mlx_2pass_{1,2}_bf16) bit-exact vs Stock MLX 0.33.0",
        "packages.quickmlx.test.gpu.mlx_compat.test.gpu: #667 qs_elem_slice4b threefry_gen normal (mlx_random_normal) exact vs Stock MLX 0.33.0",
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
        requireRecordedHostFamily(m5_max, "packages.groups.ops.test.gpu.sdpa.test.gpu: unlisted_host_recorded_test"),
    );
    // Parity rows in the same TSV must not match gpu_test lookups.
    try std.testing.expect(lookupHostRecordedFamily(HOST_DEPENDENT_TSV, "mlx_log2") == null);
}

test "classifyFp32SubnormalProbe accepts pure ftz/ieee and fails closed on mixed behavior" {
    try std.testing.expectEqual(Fp32SubnormalMode.ftz, try classifyFp32SubnormalProbe(0, 1, 0, 0));
    try std.testing.expectEqual(Fp32SubnormalMode.ieee_subnormals, try classifyFp32SubnormalProbe(2, 0, 1, 0x006D_6B0D));

    // Mixed behavior across mul, compare, and reciprocal must fail closed.
    try std.testing.expectError(error.MixedFp32SubnormalBehavior, classifyFp32SubnormalProbe(0, 0, 1, 0));
    try std.testing.expectError(error.MixedFp32SubnormalBehavior, classifyFp32SubnormalProbe(2, 1, 0, 0x006D_6B0D));
    try std.testing.expectError(error.MixedFp32SubnormalBehavior, classifyFp32SubnormalProbe(0, 1, 0, 0x006D_6B0D));
    try std.testing.expectError(error.MixedFp32SubnormalBehavior, classifyFp32SubnormalProbe(2, 0, 1, 0));
    try std.testing.expectError(error.MixedFp32SubnormalBehavior, classifyFp32SubnormalProbe(0, 1, 1, 0));
    try std.testing.expectError(error.MixedFp32SubnormalBehavior, classifyFp32SubnormalProbe(0, 0, 0, 0));
    try std.testing.expectError(error.MixedFp32SubnormalBehavior, classifyFp32SubnormalProbe(3, 0, 1, 0x006D_6B0D));
    try std.testing.expectError(error.MixedFp32SubnormalBehavior, classifyFp32SubnormalProbe(2, 0, 1, 0x3F80_0000));

    // Mode-dependent IEEE-754 sort-key and argmax ordering on +/-subnormal vs +/-0.
    const pos_sub_bits: u32 = 0x0000_0001;
    const neg_sub_bits: u32 = 0x8000_0001;
    const pos_zero_bits: u32 = 0x0000_0000;
    const neg_zero_bits: u32 = 0x8000_0000;
    try std.testing.expectEqual(@as(u32, 0x8000_0000), floatToSortKeyForMode(pos_sub_bits, .ftz));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), floatToSortKeyForMode(neg_sub_bits, .ftz));
    try std.testing.expect(floatToSortKeyForMode(neg_sub_bits, .ieee_subnormals) < floatToSortKeyForMode(neg_zero_bits, .ieee_subnormals));
    try std.testing.expectEqual(floatToSortKeyForMode(neg_zero_bits, .ieee_subnormals), floatToSortKeyForMode(pos_zero_bits, .ieee_subnormals));
    try std.testing.expect(floatToSortKeyForMode(pos_zero_bits, .ieee_subnormals) < floatToSortKeyForMode(pos_sub_bits, .ieee_subnormals));

    const pos_sub: f32 = @bitCast(pos_sub_bits);
    const neg_sub: f32 = @bitCast(neg_sub_bits);
    try std.testing.expect(!argmaxBetterForMode(pos_sub, 1, 0.0, 0, .ftz));
    try std.testing.expect(!argmaxBetterForMode(0.0, 1, neg_sub, 0, .ftz));
    try std.testing.expect(argmaxBetterForMode(pos_sub, 1, 0.0, 0, .ieee_subnormals));
    try std.testing.expect(argmaxBetterForMode(0.0, 1, neg_sub, 0, .ieee_subnormals));
    try std.testing.expect(argmaxBetterForMode(std.math.nan(f32), 1, pos_sub, 0, .ieee_subnormals));
}

/// Round-to-nearest-even matching Metal `rint(float)`.
inline fn rintF32(v: f32) f32 {
    const f = @floor(v);
    const d = v - f;
    if (d > 0.5) return f + 1.0;
    if (d < 0.5) return f;
    return if (@mod(f, 2.0) != 0.0) f + 1.0 else f;
}

/// Fast SIMD host Q4-G64 reference + analytical per-element Higham/quantization floors.
/// - `quantize_int8 = false`: BF16-activation Q4-G64 (`qmm_nax_staged` stages dequantized weights in BF16,
///   so weight rounding contributes ≤ `BF16_1ULP_REL · Σ|x·w|` and accumulation adds `2·γ_K · Σ|x·w|`).
/// - `quantize_int8 = true`: group-64 symmetric INT8 activation quantization matching
///   `qs_q4_g64_mlx_quantize_rows_bf16` (`rint(v * (127 / amax))`); fast-math reciprocal tie-breaks
///   contribute at most 1 INT8 LSB (`(1/127) · Σ|x·w|`) plus `2·γ_K · Σ|x·w|`.
pub fn hostRefQ4G64(
    allocator: std.mem.Allocator,
    x_bf16: []const u16,
    w_q: []const u32,
    scales: []const u16,
    biases: []const u16,
    out: []u16,
    floors: []f32,
    M: usize,
    N: usize,
    K: usize,
    quantize_int8: bool,
) !void {
    @setRuntimeSafety(false);
    const ng64 = K / 64;
    const k_words = K / 8;
    const Vec8 = @Vector(8, f32);
    const floor_coeff: f64 = 2.0 * @as(f64, test_operands.fp32Gamma(K)) +
        (if (quantize_int8) (1.0 / 127.0) else @as(f64, test_operands.BF16_1ULP_REL));

    const x_f = try allocator.alloc(f32, M * K);
    defer allocator.free(x_f);
    for (0..M) |m| {
        const x_row_in = x_bf16[m * K ..][0..K];
        const x_row_out = x_f[m * K ..][0..K];
        if (!quantize_int8) {
            for (0..K) |k| x_row_out[k] = qs.bf16ToF32(x_row_in[k]);
        } else {
            for (0..ng64) |g| {
                const base = g * 64;
                var amax: f32 = 0.0;
                for (0..64) |j| {
                    const av = @abs(qs.bf16ToF32(x_row_in[base + j]));
                    if (av > amax) amax = av;
                }
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                const deq_s: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                for (0..64) |j| {
                    const qv = rintF32(qs.bf16ToF32(x_row_in[base + j]) * inv);
                    x_row_out[base + j] = qv * deq_s;
                }
            }
        }
    }

    const w_row = try allocator.alloc(f32, K);
    defer allocator.free(w_row);
    for (0..N) |n| {
        for (0..ng64) |g| {
            const s_val = qs.bf16ToF32(scales[n * ng64 + g]);
            const b_val = qs.bf16ToF32(biases[n * ng64 + g]);
            const base_k = g * 64;
            for (0..8) |w_off| {
                const word = w_q[n * k_words + g * 8 + w_off];
                inline for (0..8) |nib_i| {
                    const q: f32 = @floatFromInt((word >> @as(u5, @intCast(nib_i * 4))) & 0xF);
                    w_row[base_k + w_off * 8 + nib_i] = q * s_val + b_val;
                }
            }
        }
        for (0..M) |m| {
            const xr = x_f[m * K ..][0..K];
            var v_acc: Vec8 = @splat(0.0);
            var v_abs: Vec8 = @splat(0.0);
            var k: usize = 0;
            while (k < K) : (k += 8) {
                const xv: Vec8 = xr[k..][0..8].*;
                const wv: Vec8 = w_row[k..][0..8].*;
                v_acc = @mulAdd(Vec8, xv, wv, v_acc);
                v_abs += @abs(xv * wv);
            }
            out[m * N + n] = qs.f32ToBf16(@reduce(.Add, v_acc));
            floors[m * N + n] = @floatCast(floor_coeff * @as(f64, @reduce(.Add, v_abs)));
        }
    }
}
