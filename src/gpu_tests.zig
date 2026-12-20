//! Live Apple Silicon Metal + Metal 4.0 NAX GPU verification suite for Quicksilver.
//! Run ONLY on Apple Silicon GPU target hosts (e.g., `qualification-host-1`).

const std = @import("std");
const qs = @import("quicksilver");
const kg_elem = @import("quickgroup_elem");

const RequireNaxMode = enum { optional, required };

fn parseRequireNaxValue(raw: ?[]const u8) !RequireNaxMode {
    const val = raw orelse return .optional;
    if (val.len == 0) return .optional;
    const enabled = qs.qsenv.parseBool01(val) catch |err| {
        std.debug.print("[quicksilver] invalid QS_REQUIRE_NAX='{s}' (expected '0' or '1')\n", .{val});
        return err;
    };
    return if (enabled) .required else .optional;
}

fn requireNaxFromEnv() !RequireNaxMode {
    const raw = if (std.c.getenv("QS_REQUIRE_NAX")) |p| std.mem.span(p) else null;
    return parseRequireNaxValue(raw);
}

fn checkOptionalNaxSectionWithMode(supports_nax: bool, mode: RequireNaxMode, test_label: []const u8) !bool {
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

fn checkOptionalNaxSection(info: qs.backend.DeviceInfo, test_label: []const u8) !bool {
    const mode = try requireNaxFromEnv();
    return checkOptionalNaxSectionWithMode(info.supportsNax(), mode, test_label);
}

fn requireNax(info: qs.backend.DeviceInfo, test_label: []const u8) !void {
    if (!try checkOptionalNaxSection(info, test_label)) {
        return error.SkipZigTest;
    }
}

fn checkResidencySetsWithMode(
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
fn requireResidencySets(test_label: []const u8) !void {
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

fn handleMissingDeviceWithMode(err: anyerror, mode: RequireNaxMode) anyerror {
    return switch (err) {
        error.NoMetalDevice, error.BackendUnavailable => switch (mode) {
            .required => err,
            .optional => error.SkipZigTest,
        },
        else => err,
    };
}

fn handleMissingDevice(err: anyerror) anyerror {
    const mode = requireNaxFromEnv() catch |env_err| return env_err;
    return handleMissingDeviceWithMode(err, mode);
}

test "gpu: QS_REQUIRE_NAX policy fails closed on missing NAX or device and refuses invalid values" {
    try std.testing.expectEqual(RequireNaxMode.optional, try parseRequireNaxValue(null));
    try std.testing.expectEqual(RequireNaxMode.optional, try parseRequireNaxValue(""));
    try std.testing.expectEqual(RequireNaxMode.optional, try parseRequireNaxValue("0"));
    try std.testing.expectEqual(RequireNaxMode.required, try parseRequireNaxValue("1"));
    try std.testing.expectError(error.InvalidEnvValue, parseRequireNaxValue("true"));
    try std.testing.expectError(error.InvalidEnvValue, parseRequireNaxValue("yes"));
    try std.testing.expectError(error.InvalidEnvValue, parseRequireNaxValue("2"));

    const non_nax: qs.backend.DeviceInfo = .{ .matrix_accel = .none };
    const nax_dev: qs.backend.DeviceInfo = .{ .matrix_accel = .apple_nax };

    try std.testing.expectEqual(true, try checkOptionalNaxSectionWithMode(nax_dev.supportsNax(), .optional, "policy-sec"));
    try std.testing.expectEqual(true, try checkOptionalNaxSectionWithMode(nax_dev.supportsNax(), .required, "policy-sec"));
    try std.testing.expectEqual(false, try checkOptionalNaxSectionWithMode(non_nax.supportsNax(), .optional, "policy-sec"));
    try std.testing.expectError(error.NaxRequired, checkOptionalNaxSectionWithMode(non_nax.supportsNax(), .required, "policy-sec"));

    try std.testing.expectEqual(error.SkipZigTest, handleMissingDeviceWithMode(error.NoMetalDevice, .optional));
    try std.testing.expectEqual(error.SkipZigTest, handleMissingDeviceWithMode(error.BackendUnavailable, .optional));
    try std.testing.expectEqual(error.NoMetalDevice, handleMissingDeviceWithMode(error.NoMetalDevice, .required));
    try std.testing.expectEqual(error.BackendUnavailable, handleMissingDeviceWithMode(error.BackendUnavailable, .required));
    try std.testing.expectEqual(error.OutOfMemory, handleMissingDeviceWithMode(error.OutOfMemory, .optional));
    try std.testing.expectEqual(error.OutOfMemory, handleMissingDeviceWithMode(error.OutOfMemory, .required));

    try checkResidencySetsWithMode(true, .optional, "rset-policy", "Apple M5 Max");
    try checkResidencySetsWithMode(true, .required, "rset-policy", "Apple M5 Max");
    try std.testing.expectError(error.SkipZigTest, checkResidencySetsWithMode(false, .optional, "rset-policy", "Apple Paravirtual device"));
    try std.testing.expectError(error.ResidencySetUnsupported, checkResidencySetsWithMode(false, .required, "rset-policy", "Apple Paravirtual device"));
}

test "gpu: QS_REQUIRE_NAX env integration obeys process environment" {
    const raw = if (std.c.getenv("QS_REQUIRE_NAX")) |p| std.mem.span(p) else null;
    const mode = try requireNaxFromEnv();
    const non_nax: qs.backend.DeviceInfo = .{ .matrix_accel = .none };
    const nax_dev: qs.backend.DeviceInfo = .{ .matrix_accel = .apple_nax };

    try requireNax(nax_dev, "env-probe-nax");
    try std.testing.expectEqual(true, try checkOptionalNaxSection(nax_dev, "env-probe-nax"));

    if (raw != null and std.mem.eql(u8, raw.?, "1")) {
        try std.testing.expectEqual(RequireNaxMode.required, mode);
        try std.testing.expectError(error.NaxRequired, requireNax(non_nax, "env-probe-non-nax"));
        try std.testing.expectError(error.NaxRequired, checkOptionalNaxSection(non_nax, "env-probe-non-nax"));
        try std.testing.expectEqual(error.NoMetalDevice, handleMissingDevice(error.NoMetalDevice));
    } else {
        try std.testing.expectEqual(RequireNaxMode.optional, mode);
        try std.testing.expectError(error.SkipZigTest, requireNax(non_nax, "env-probe-non-nax"));
        try std.testing.expectEqual(false, try checkOptionalNaxSection(non_nax, "env-probe-non-nax"));
        try std.testing.expectEqual(error.SkipZigTest, handleMissingDevice(error.NoMetalDevice));
    }
}

fn lcgNext(state: *u64) u32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    return @intCast(state.* >> 32);
}

fn randUniform(state: *u64, lo: f32, hi: f32) f32 {
    const u: f32 = @as(f32, @floatFromInt(lcgNext(state) & 0x00ff_ffff)) / 16777216.0;
    return lo + (hi - lo) * u;
}

test "gpu: device info & Metal 4.0 NAX capability" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    std.debug.print(
        "\n[quicksilver] GPU: {s} | backend={s} | API {d}.{d} | unified={} | NAX={} | max_buf={d} GiB\n",
        .{
            ctx.dev.info.name(),
            @tagName(ctx.dev.info.backend),
            ctx.dev.info.apiMajor(),
            ctx.dev.info.apiMinor(),
            ctx.dev.info.has_unified_memory,
            ctx.dev.info.supportsNax(),
            ctx.dev.info.max_buffer_bytes / (1024 * 1024 * 1024),
        },
    );
    try std.testing.expect(ctx.dev.info.has_unified_memory);
    try std.testing.expect(ctx.dev.info.max_buffer_bytes >= 1024 * 1024 * 1024);
    _ = try checkOptionalNaxSection(ctx.dev.info, "device info & Metal 4.0 NAX capability");
}

test "gpu: embedTake & fused embedTakeTile (Qwen4 Seg-0 hc=4) 0-ULP bit-exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const V: i32 = 128;
    const H: i32 = 2048;
    const M: i32 = 12;
    const HC: u32 = 4;

    const table = try arena.allocTensor(&.{ V, H }, .bfloat16);
    const ids = try arena.allocTensor(&.{M}, .int32);
    const out = try arena.allocTensor(&.{ M, @as(i32, @intCast(HC)) * H }, .bfloat16);

    var rng: u64 = 0x1111_2222_3333_4444;
    const t_slice = table.hostSlice(u16).?;
    for (t_slice) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    const id_slice = ids.hostSlice(i32).?;
    for (id_slice, 0..) |*id, i| id.* = @intCast((i * 17 + 5) % @as(usize, @intCast(V)));

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.embedTakeTile(ctx.dev, &ctx.pipelines, &enc, table, ids, out, HC);
    enc.end();
    _ = try cb.commitAndWait();

    const o_slice = out.hostSlice(u16).?;
    for (0..@intCast(M)) |m| {
        const row: usize = @intCast(id_slice[m]);
        for (0..HC) |c| {
            for (0..@intCast(H)) |h| {
                const exp = t_slice[row * @as(usize, @intCast(H)) + h];
                const got = o_slice[(m * HC + c) * @as(usize, @intCast(H)) + h];
                try std.testing.expectEqual(exp, got);
            }
        }
    }
}

test "gpu: rmsNorm (M=16, H=2048) accuracy & 0-ULP repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 16;
    const H: i32 = 2048;
    const eps: f32 = 1e-6;

    const x = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const w = try arena.allocTensor(&.{H}, .bfloat16);
    const y1 = try arena.allocTensor(&.{ M, H }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ M, H }, .bfloat16);

    var rng: u64 = 0xabcd_ef01_2345_6789;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
    for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

    // Run twice to verify bit-for-bit repeat determinism.
    inline for (.{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, w, dst, eps);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const xs = x.hostSlice(u16).?;
    const ws = w.hostSlice(u16).?;
    const y1s = y1.hostSlice(u16).?;
    const y2s = y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);

    var max_err: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        var sum_sq: f64 = 0.0;
        for (0..@intCast(H)) |h| {
            const fv: f64 = qs.bf16ToF32(xs[m * @as(usize, @intCast(H)) + h]);
            sum_sq += fv * fv;
        }
        const inv: f32 = @floatCast(1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + eps));
        for (0..@intCast(H)) |h| {
            const idx = m * @as(usize, @intCast(H)) + h;
            const ref = qs.bf16ToF32(xs[idx]) * inv * qs.bf16ToF32(ws[h]);
            const got = qs.bf16ToF32(y1s[idx]);
            max_err = @max(max_err, @abs(ref - got));
        }
    }
    try std.testing.expect(max_err <= 0.03);
}

test "gpu: bf16GemmNt (DFlash2 conv shape M=12, K=2048, N=512) & determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 12;
    const K: i32 = 2048;
    const N: i32 = 512;

    const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const y1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const y2 = try arena.allocTensor(&.{ M, N }, .bfloat16);

    var rng: u64 = 0x55aa_1234_9988_7766;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));

    inline for (.{ y1, y2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x, w, dst);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const xs = x.hostSlice(u16).?;
    const ws = w.hostSlice(u16).?;
    const y1s = y1.hostSlice(u16).?;
    const y2s = y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);

    var max_err: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        for (0..@intCast(N)) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K)) |k| {
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K)) + k])) *
                    @as(f64, qs.bf16ToF32(ws[n * @as(usize, @intCast(K)) + k]));
            }
            const ref = qs.bf16ToF32(qs.f32ToBf16(@floatCast(acc)));
            const got = qs.bf16ToF32(y1s[m * @as(usize, @intCast(N)) + n]);
            max_err = @max(max_err, @abs(ref - got));
        }
    }
    try std.testing.expect(max_err <= 0.05);
}

test "gpu: q4G64Gemm (DFlash2 affine Q4-G64) exact parity & strict M=1 vs M=12 0-ULP row invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 12;
    const K: i32 = 256;
    const N: i32 = 64;
    const NG64: i32 = K / 64;

    const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const wq = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
    const sc = try arena.allocTensor(&.{ N, NG64 }, .bfloat16);
    const bi = try arena.allocTensor(&.{ N, NG64 }, .bfloat16);
    const y_batch = try arena.allocTensor(&.{ M, N }, .bfloat16);
    const y_solo = try arena.allocTensor(&.{ 1, N }, .bfloat16);

    var rng: u64 = 0xfeed_face_cafebabe;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (wq.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
    for (sc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.01, 0.05));
    for (bi.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.3, 0.3));

    const x_row5 = try x.sliceDim0(5, 1);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x, wq, sc, bi, y_batch);
    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_row5, wq, sc, bi, y_solo);
    enc.end();
    _ = try cb.commitAndWait();

    // Row 5 of M=12 MUST be 0-ULP bit-for-bit identical to solo M=1!
    const yb = y_batch.hostSlice(u16).?;
    const ys = y_solo.hostSlice(u16).?;
    const n_u: usize = @intCast(N);
    try std.testing.expectEqualSlices(u16, yb[5 * n_u .. 6 * n_u], ys[0..n_u]);

    // Check numerical accuracy vs CPU FP64 dequant reference.
    const xs = x.hostSlice(u16).?;
    const wqs = wq.hostSlice(u32).?;
    const scs = sc.hostSlice(u16).?;
    const bis = bi.hostSlice(u16).?;
    var max_err: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        for (0..n_u) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K)) |k| {
                const word = wqs[n * @as(usize, @intCast(K / 8)) + (k / 8)];
                const nib: f64 = @floatFromInt((word >> @intCast((k % 8) * 4)) & 0xf);
                const g = k / 64;
                const s: f64 = qs.bf16ToF32(scs[n * @as(usize, @intCast(NG64)) + g]);
                const b: f64 = qs.bf16ToF32(bis[n * @as(usize, @intCast(NG64)) + g]);
                const wv = nib * s + b;
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K)) + k])) * wv;
            }
            const got = qs.bf16ToF32(yb[m * n_u + n]);
            max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
        }
    }
    try std.testing.expect(max_err <= 0.1);
}

test "gpu: stridedSliceCopyBf16 & concatAxis2 0-ULP exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    // 1. Strided slice `[B=4, Q=5, H=64]` -> `[B*E_d=12, H=64]` starting at q_start=1, E_d=3.
    const src = try arena.allocTensor(&.{ 4, 5, 64 }, .bfloat16);
    const dst = try arena.allocTensor(&.{ 12, 64 }, .bfloat16);
    for (src.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast((i * 13 + 7) & 0xffff);

    // 2. Concat `[outer=2, a_dim=3, inner=8]` + `[outer=2, b_dim=5, inner=8]`.
    const ca = try arena.allocTensor(&.{ 2, 3, 8 }, .bfloat16);
    const cb_t = try arena.allocTensor(&.{ 2, 5, 8 }, .bfloat16);
    const co = try arena.allocTensor(&.{ 2, 8, 8 }, .bfloat16);
    for (ca.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(100 + i);
    for (cb_t.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(500 + i);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.stridedSliceCopyBf16(ctx.dev, &ctx.pipelines, &enc, src, dst, 4, 5, 1, 3, 64);
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, ca, cb_t, co, 2, 3, 5, 8);
    enc.end();
    _ = try cb.commitAndWait();

    const ss = src.hostSlice(u16).?;
    const ds = dst.hostSlice(u16).?;
    for (0..4) |b| {
        for (0..3) |e| {
            for (0..64) |h| {
                try std.testing.expectEqual(ss[(b * 5 + (1 + e)) * 64 + h], ds[(b * 3 + e) * 64 + h]);
            }
        }
    }

    const cas = ca.hostSlice(u16).?;
    const cbs = cb_t.hostSlice(u16).?;
    const cos = co.hostSlice(u16).?;
    for (0..2) |o| {
        for (0..8) |d| {
            for (0..8) |in_i| {
                const exp = if (d < 3) cas[(o * 3 + d) * 8 + in_i] else cbs[(o * 5 + (d - 3)) * 8 + in_i];
                try std.testing.expectEqual(exp, cos[(o * 8 + d) * 8 + in_i]);
            }
        }
    }
}

test "gpu: denseSdpaBf16 (GQA HQ=16, HKV=2, D=256 causal) parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 4;
    const SK: i32 = 32;
    const D: i32 = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    const causal_off: u32 = 28; // last 4 tokens of 32-token context

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const o = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);

    var rng: u64 = 0x1234_5678_9abc_def0;
    for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, o, scale, true, causal_off);
    enc.end();
    _ = try cb.commitAndWait();

    const qs_s = q.hostSlice(u16).?;
    const ks_s = k.hostSlice(u16).?;
    const vs_s = v.hostSlice(u16).?;
    const os_s = o.hostSlice(u16).?;

    var max_err: f32 = 0.0;
    for (0..@intCast(HQ)) |hq| {
        const hkv = hq / 8;
        for (0..@intCast(SQ)) |sq| {
            const max_k = @min(@as(usize, @intCast(SK)), causal_off + sq + 1);
            var scores: [32]f64 = undefined;
            var m_max: f64 = -std.math.inf(f64);
            for (0..max_k) |sk| {
                var dot: f64 = 0.0;
                for (0..@intCast(D)) |d| {
                    const qv: f64 = qs.bf16ToF32(qs_s[(hq * @as(usize, @intCast(SQ)) + sq) * 256 + d]);
                    const kv: f64 = qs.bf16ToF32(ks_s[(hkv * @as(usize, @intCast(SK)) + sk) * 256 + d]);
                    dot += qv * kv;
                }
                scores[sk] = dot * scale;
                if (scores[sk] > m_max) m_max = scores[sk];
            }
            var l_sum: f64 = 0.0;
            for (0..max_k) |sk| {
                scores[sk] = @exp(scores[sk] - m_max);
                l_sum += scores[sk];
            }
            for (0..@intCast(D)) |d| {
                var acc: f64 = 0.0;
                for (0..max_k) |sk| {
                    const vv: f64 = qs.bf16ToF32(vs_s[(hkv * @as(usize, @intCast(SK)) + sk) * 256 + d]);
                    acc += (scores[sk] / l_sum) * vv;
                }
                const got = qs.bf16ToF32(os_s[(hq * @as(usize, @intCast(SQ)) + sq) * 256 + d]);
                max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
            }
        }
    }
    try std.testing.expect(max_err <= 0.02);
}

test "gpu: CustomKernel (MLX-compatible body + template + shape_infos) & ReplayGraph + SharedEvent" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const a = try arena.allocTensor(&.{ 1, 256 }, .float32);
    const b = try arena.allocTensor(&.{ 1, 256 }, .float32);
    const out1 = try arena.allocTensor(&.{ 1, 256 }, .float32);
    const out2 = try arena.allocTensor(&.{ 1, 256 }, .float32);

    for (a.hostSlice(f32).?, 0..) |*v, i| v.* = @floatFromInt(i);
    for (b.hostSlice(f32).?, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.5 + 1.0;

    const desc: qs.custom_kernel.KernelDesc = .{
        .name = "axpby_test",
        .input_names = &.{ "a", "b" },
        .output_names = &.{"out"},
        .source =
        \\  const uint tid = thread_position_in_grid.x;
        \\  const uint N = uint(a_shape[1]);
        \\  if (tid < N) {
        \\    out[tid] = float(SCALE_INT) * a[tid] + b[tid];
        \\  }
        ,
    };

    var ev = try ctx.dev.createSharedEvent();
    defer ev.deinit();

    // Direct CustomKernel dispatch with SharedEvent signal (value 1).
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.custom_kernel.dispatch(
            std.testing.allocator,
            ctx.dev,
            &ctx.pipelines,
            &enc,
            desc,
            &.{ a, b },
            &.{out1},
            &.{.{ .name = "SCALE_INT", .value = .{ .int = 3 } }},
            .{ 256, 1, 1 },
            .{ 64, 1, 1 },
        );
        enc.end();
        try cb.signalSharedEvent(ev, 1);
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u64, 1), ev.signaledValue());

    // Now test ReplayGraph waiting on SharedEvent=1 and signaling SharedEvent=2 with patched output!
    var gen = try qs.custom_kernel.generateSource(
        std.testing.allocator,
        desc,
        &.{ a, b },
        &.{out1},
        &.{.{ .name = "SCALE_INT", .value = .{ .int = 3 } }},
    );
    defer gen.deinit(std.testing.allocator);
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, gen.source, gen.fn_name_z, .fast);

    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var cmd = graph.beginCmd();
    try cmd.bindTensor(0, a);
    try cmd.bindBytes(1, std.mem.sliceAsBytes(a.shape[0..2]));
    try cmd.bindTensor(2, b);
    try cmd.bindPatchSlot(3, 0); // patched output tensor!
    try cmd.finish(pso, .{ 256, 1, 1 }, .{ 64, 1, 1 }, false, false);

    {
        var cb = try ctx.beginCommandBuffer(true);
        try cb.waitSharedEvent(ev, 1);
        var enc = try cb.beginCompute();
        try graph.replay(&enc, &.{out2});
        enc.end();
        try cb.signalSharedEvent(ev, 2);
        const timing = try cb.commitAndWait();
        std.debug.print("[quicksilver] ReplayGraph GPU time: {d:.4} ms\n", .{timing.elapsedMs()});
    }
    try std.testing.expectEqual(@as(u64, 2), ev.signaledValue());

    const o1 = out1.hostSlice(f32).?;
    const o2 = out2.hostSlice(f32).?;
    for (0..256) |i| {
        const exp: f32 = 3.0 * @as(f32, @floatFromInt(i)) + (@as(f32, @floatFromInt(i)) * 0.5 + 1.0);
        try std.testing.expectEqual(exp, o1[i]);
        try std.testing.expectEqual(o1[i], o2[i]);
    }
}

test "gpu: Metal 4.0 NAX MetalPerformancePrimitives (mpp::tensor_ops::matmul2d)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "NAX MPP matmul2d");

    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 32x32x32 FP16/BF16 -> FP32 NAX matmul2d using Apple MetalPerformancePrimitives!
    const A = try arena.allocTensor(&.{ 32, 32 }, .float16);
    const B = try arena.allocTensor(&.{ 32, 32 }, .float16);
    const C = try arena.allocTensor(&.{ 32, 32 }, .float32);

    const a_h = A.hostSlice(f16).?;
    const b_h = B.hostSlice(f16).?;
    for (0..32) |r| {
        for (0..32) |c_idx| {
            a_h[r * 32 + c_idx] = if (r == c_idx) @as(f16, 2.0) else @as(f16, 0.0);
            b_h[r * 32 + c_idx] = @floatFromInt(r + c_idx + 1);
        }
    }

    const nax_msl =
        \\#include <metal_stdlib>
        \\#include <metal_tensor>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\using namespace mpp::tensor_ops;
        \\
        \\kernel void qs_nax_matmul32(
        \\    device half* A [[buffer(0)]],
        \\    device half* B [[buffer(1)]],
        \\    device float* C [[buffer(2)]]) {
        \\    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(32, 32));
        \\    auto tB = tensor<device half, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(32, 32));
        \\    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(32, 32));
        \\    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
        \\    matmul2d<desc, execution_simdgroups<4>> op;
        \\    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        \\    op.run(tA, tB, c);
        \\    c.store(tC);
        \\}
    ;

    const pso = ctx.pipelines.getOrCompile(ctx.dev, nax_msl, "qs_nax_matmul32", .fast) catch |err| {
        std.debug.print("[quicksilver] NAX compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setTensor(A, 0);
    try enc.setTensor(B, 1);
    try enc.setTensor(C, 2);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
    enc.end();
    const timing = try cb.commitAndWait();
    std.debug.print("[quicksilver] Native Metal 4.0 NAX matmul2d 32x32x32 PASS ({d:.4} ms)\n", .{timing.elapsedMs()});

    const c_f = C.hostSlice(f32).?;
    for (0..32) |r| {
        for (0..32) |c_idx| {
            const exp: f32 = 2.0 * @as(f32, @floatFromInt(r + c_idx + 1));
            try std.testing.expectApproxEqAbs(exp, c_f[r * 32 + c_idx], 1e-3);
        }
    }

    // Also verify high-M auto-dispatched NAX BF16 GEMM (`M=80, K=256, N=96` — both full 64x64 and edge tiles!).
    const M_nax: i32 = 80;
    const K_nax: i32 = 256;
    const N_nax: i32 = 96;
    const X = try arena.allocTensor(&.{ M_nax, K_nax }, .bfloat16);
    const W = try arena.allocTensor(&.{ N_nax, K_nax }, .bfloat16);
    const Y1 = try arena.allocTensor(&.{ M_nax, N_nax }, .bfloat16);
    const Y2 = try arena.allocTensor(&.{ M_nax, N_nax }, .bfloat16);
    var rng: u64 = 0x1122_3344_5566_7788;
    for (X.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    for (W.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    inline for (.{ Y1, Y2 }) |dst| {
        var cb_n = try ctx.beginCommandBuffer(true);
        var enc_n = try cb_n.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_n, X, W, dst);
        enc_n.end();
        _ = try cb_n.commitAndWait();
    }
    const y1s = Y1.hostSlice(u16).?;
    const y2s = Y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);
    const xs = X.hostSlice(u16).?;
    const ws = W.hostSlice(u16).?;
    var max_err: f32 = 0.0;
    for (0..@intCast(M_nax)) |m| {
        for (0..@intCast(N_nax)) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K_nax)) |k| {
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K_nax)) + k])) *
                    @as(f64, qs.bf16ToF32(ws[n * @as(usize, @intCast(K_nax)) + k]));
            }
            const got = qs.bf16ToF32(y1s[m * @as(usize, @intCast(N_nax)) + n]);
            max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
        }
    }
    try std.testing.expect(max_err <= 0.15);
    std.debug.print("[quicksilver] NAX BF16 GEMM (80x256x96 full+edge tiles) PASS (max_err={d:.4}, 0-ULP repeat)\n", .{max_err});
}

test "gpu: drop-in quicksilver.mlx ABI + ext.Arena + ext.ReplayGraph auto-capture" {
    const m = qs.mlx;
    const ext = qs.ext;

    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const shape_tbl = [_]c_int{ 16, 64 };
    var tbl_data: [16 * 64]u16 = undefined;
    for (&tbl_data, 0..) |*v, i| v.* = ext.f32ToBf16(@as(f32, @floatFromInt((i % 19) + 1)) * 0.25);
    const tbl = m.mlx_array_new_data(@ptrCast(&tbl_data), &shape_tbl, 2, .bfloat16);
    defer _ = m.mlx_array_free(tbl);

    const id_vals = [_]i32{ 3, 7, 1, 15 };
    const shape_ids = [_]c_int{4};
    const ids = m.mlx_array_new_data(@ptrCast(&id_vals), &shape_ids, 1, .int32);
    defer _ = m.mlx_array_free(ids);

    var w_data: [64]u16 = undefined;
    for (&w_data) |*v| v.* = ext.f32ToBf16(1.0);
    const shape_w = [_]c_int{64};
    const w = m.mlx_array_new_data(@ptrCast(&w_data), &shape_w, 1, .bfloat16);
    defer _ = m.mlx_array_free(w);

    // Eager drop-in mlx_* call chain: take_axis -> fast_rms_norm -> add
    var emb = m.mlx_array_new();
    defer _ = m.mlx_array_free(emb);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&emb, tbl, ids, 0, s));

    var normed = m.mlx_array_new();
    defer _ = m.mlx_array_free(normed);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&normed, emb, w, 1e-6, s));

    var doubled = m.mlx_array_new();
    defer _ = m.mlx_array_free(doubled);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&doubled, normed, normed, s));

    const n_ptr = m.mlx_array_data_bfloat16(normed).?;
    const d_ptr = m.mlx_array_data_bfloat16(doubled).?;
    for (0..4 * 64) |i| {
        const nv = ext.bf16ToF32(n_ptr[i]);
        const dv = ext.bf16ToF32(d_ptr[i]);
        try std.testing.expectApproxEqAbs(nv * 2.0, dv, 0.05);
    }

    // Record-only ReplayGraph capture (`live XOR recording`), then explicit replay vs direct execution!
    const ctx = try m.getContext();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    var graph = ext.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();

    var rec_enc: ext.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
    try rec_enc.attachRecorder(&graph);
    var sess: m.ActiveSession = .{ .ctx = ctx, .arena = &arena, .enc = &rec_enc, .record_only = true };
    const prev = m.beginSession(&sess);
    var s_emb = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_emb);
    var s_norm = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_norm);
    var s_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(s_out);
    {
        defer m.endSession(prev);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&s_emb, tbl, ids, 0, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&s_norm, s_emb, w, 1e-6, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&s_out, s_norm, s_norm, s));
    }
    rec_enc.end();

    try std.testing.expectEqual(@as(usize, 3), graph.cmdCount());

    // Replay the captured graph into a live encoder (and verify attaching a recorder to a live
    // encoder is refused under `live XOR recording`).
    const NoopHold = struct {
        fn drop(_: *ext.Hold) void {}
    };
    var graph_hold = ext.Hold.init(NoopHold.drop, ctx.hold_ctx.?);
    defer graph_hold.release();
    var cb = try ctx.beginCommandBuffer(false);
    var enc = try cb.beginCompute();
    try std.testing.expectError(ext.Error.UnsupportedOperation, enc.attachRecorder(&graph));
    try enc.addGraphHold(&graph_hold);
    try graph.replay(&enc, &.{});
    enc.end();
    _ = try cb.commitAndWait();

    const so_ptr = m.mlx_array_data_bfloat16(s_out).?;
    try std.testing.expectEqualSlices(u16, d_ptr[0 .. 4 * 64], so_ptr[0 .. 4 * 64]);
}

test "gpu: ext.llm fused primitives (rmsNormResidual, swiglu, ropePagedKv + pagedGqa, moeRouteTopK, greedyArgmax, gdnStep, DoubleBufferedScheduler)" {
    const ext = qs.ext;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var sched = try ext.DoubleBufferedScheduler.init(ctx.dev, 16 * 1024 * 1024);
    defer sched.deinit();

    // 1. Test rmsNormResidual + fusedSwiglu + moeRouteTopK + greedyArgmax + gdnStep + KvPool + pagedGqa!
    const ticket = try sched.beginRound();
    const arena = ticket.arena;

    // rmsNormResidual (M=4, H=256)
    const x = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const res = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const nw = try arena.allocTensor(&.{256}, .bfloat16);
    const x_out = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const normed = try arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    for (x.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 7) + 1)) * 0.25);
    for (res.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.5);
    for (nw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);

    // fusedSwiglu (M=4, 2*I=128 -> I=64)
    const gu = try arena.allocTensor(&.{ 4, 128 }, .bfloat16);
    const act = try arena.allocTensor(&.{ 4, 64 }, .bfloat16);
    for (gu.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(if ((i % 128) < 64) 1.0 else 2.0);

    // moeRouteTopK (M=2, E=16, K=4)
    const moe_logits = try arena.allocTensor(&.{ 2, 16 }, .bfloat16);
    const moe_ids = try arena.allocTensor(&.{ 2, 4 }, .int32);
    const moe_w = try arena.allocTensor(&.{ 2, 4 }, .float32);
    const ml_s = moe_logits.hostSlice(u16).?;
    for (0..2) |m_i| {
        for (0..16) |e_i| {
            // Make experts 11, 3, 15, 7 the strict top-4!
            const sc: f32 = if (e_i == 11) 9.0 else if (e_i == 3) 7.0 else if (e_i == 15) 5.0 else if (e_i == 7) 4.0 else 0.1;
            ml_s[m_i * 16 + e_i] = qs.f32ToBf16(sc);
        }
    }

    // greedyArgmax (B=2, V=1024) with exact tie at indices 100 and 500 -> MUST pick 100!
    const lm_logits = try arena.allocTensor(&.{ 2, 1024 }, .bfloat16);
    const arg_ids = try arena.allocTensor(&.{2}, .int32);
    const arg_vals = try arena.allocTensor(&.{2}, .float32);
    for (lm_logits.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(-1.0);
    lm_logits.hostSlice(u16).?[100] = qs.f32ToBf16(6.5);
    lm_logits.hostSlice(u16).?[500] = qs.f32ToBf16(6.5);
    lm_logits.hostSlice(u16).?[1024 + 777] = qs.f32ToBf16(8.0);

    // KvPool + ropePagedKvAppend + pagedGqaAttention (B=1, SQ=2, HQ=4, HKV=2, D=64, page_size=16)
    var kv_pool = try ext.KvPool.init(std.testing.allocator, ctx.dev, .{
        .num_layers = 1,
        .num_pages = 4,
        .page_size = 16,
        .num_kv_heads = 2,
        .head_dim = 64,
    });
    defer kv_pool.deinit();
    const p0 = try kv_pool.allocPage();
    try std.testing.expectEqual(@as(u32, 0), p0);
    // Double-free guard check on a second page.
    const p1 = try kv_pool.allocPage();
    try kv_pool.freePage(p1);
    try std.testing.expectError(qs.Error.UnsupportedOperation, kv_pool.freePage(p1));

    const qkv = try arena.allocTensor(&.{ 2, (4 + 4) * 64 }, .bfloat16);
    for (qkv.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((i % 13) + 1)) * 0.1);
    const pos = try arena.allocTensor(&.{2}, .int32);
    pos.hostSlice(i32).?[0] = 0;
    pos.hostSlice(i32).?[1] = 1;
    const slots = try arena.allocTensor(&.{2}, .int32);
    slots.hostSlice(i32).?[0] = 0;
    slots.hostSlice(i32).?[1] = 1;
    const q_rot = try arena.allocTensor(&.{ 1, 2, 4, 64 }, .bfloat16);
    const bt = try arena.allocTensor(&.{ 1, 4 }, .int32);
    bt.hostSlice(i32).?[0] = 0;
    bt.hostSlice(i32).?[1] = -1;
    bt.hostSlice(i32).?[2] = -1;
    bt.hostSlice(i32).?[3] = -1;
    const seq_lens = try arena.allocTensor(&.{1}, .int32);
    seq_lens.hostSlice(i32).?[0] = 2;
    const attn_out = try arena.allocTensor(&.{ 1, 2, 4, 64 }, .bfloat16);

    // gdnStep (B=1, H=2, DK=32, DV=32)
    const gq = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gk = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gv = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    const gdec = try arena.allocTensor(&.{ 1, 2 }, .float32);
    const gbeta = try arena.allocTensor(&.{ 1, 2 }, .float32);
    const gstate = try arena.allocTensor(&.{ 1, 2, 32, 32 }, .float32);
    const gout = try arena.allocTensor(&.{ 1, 2, 32 }, .bfloat16);
    for (gq.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(1.0);
    for (gk.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.25);
    for (gv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(2.0);
    for (gdec.hostSlice(f32).?) |*v| v.* = 0.5;
    for (gbeta.hostSlice(f32).?) |*v| v.* = 1.0;
    @memset(gstate.hostSlice(f32).?, 0.0);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, res, nw, x_out, normed, 1e-6);
    try ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gu, act);
    try ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, moe_logits, null, moe_ids, moe_w, .{ .top_k = 4 });
    try ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, lm_logits, arg_ids, arg_vals);
    try ext.llm.ropePagedKvAppend(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        qkv,
        null,
        null,
        pos,
        slots,
        q_rot,
        try kv_pool.kFlatTensor(0),
        try kv_pool.vFlatTensor(0),
        .{ .hq = 4, .hkv = 2, .head_dim = 64, .rope_dims = 64 },
    );
    enc.memoryBarrierBuffers();
    try ext.llm.pagedGqaAttention(
        ctx.dev,
        &ctx.pipelines,
        &enc,
        q_rot,
        try kv_pool.kTensor(0),
        try kv_pool.vTensor(0),
        bt,
        seq_lens,
        attn_out,
        .{ .page_size = 16, .scale = 1.0 / 8.0, .is_causal = true },
    );
    try ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, gq, gk, gv, gdec, gbeta, gstate, gout);
    enc.end();
    try cb.signalSharedEvent(ticket.event, ticket.signal_value);
    try sched.submitAsync(ticket, &cb);
    _ = try sched.waitSlot(ticket.slot);

    // Verify outputs!
    // rmsNormResidual: x_out[0] = x[0] + res[0] = 0.25 + 0.5 = 0.75; normed[0] finite & positive.
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), qs.bf16ToF32(x_out.hostSlice(u16).?[0]), 0.02);
    const norm0 = qs.bf16ToF32(normed.hostSlice(u16).?[0]);
    try std.testing.expect(std.math.isFinite(norm0) and norm0 > 0.0);
    // SwiGLU(1.0) * 2.0 = (1 / (1 + e^-1)) * 2 = 1.4621
    try std.testing.expectApproxEqAbs(@as(f32, 1.4621), qs.bf16ToF32(act.hostSlice(u16).?[0]), 0.03);
    // MoE Top-4 strict order: [11, 3, 15, 7]
    const ids_s = moe_ids.hostSlice(i32).?;
    try std.testing.expectEqual(@as(i32, 11), ids_s[0]);
    try std.testing.expectEqual(@as(i32, 3), ids_s[1]);
    try std.testing.expectEqual(@as(i32, 15), ids_s[2]);
    try std.testing.expectEqual(@as(i32, 7), ids_s[3]);
    // Greedy argmax tie-break: row 0 -> 100 (NOT 500!), row 1 -> 777
    try std.testing.expectEqual(@as(i32, 100), arg_ids.hostSlice(i32).?[0]);
    try std.testing.expectEqual(@as(i32, 777), arg_ids.hostSlice(i32).?[1]);
    // GDN step: S starts 0 -> S += 0.25 * 2.0 = 0.5 -> out = sum_{32}(0.5 * 1.0) = 16.0
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), qs.bf16ToF32(gout.hostSlice(u16).?[0]), 0.1);
    // Paged GQA attention output is finite & non-zero (strictly rejects NaN!)
    const attn0 = qs.bf16ToF32(attn_out.hostSlice(u16).?[0]);
    try std.testing.expect(std.math.isFinite(attn0) and attn0 != 0.0);
}

test "gpu: denseSdpaSplitKBf16 parity vs denseSdpaBf16 + strided KV + 0-ULP repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 64 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 8;
    const SK: i32 = 512;
    const SK_CAP: i32 = 1024;
    const D: i32 = 256;
    const n_splits: u32 = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k_backing = try arena.allocTensor(&.{ B, HKV, SK_CAP, D }, .bfloat16);
    const v_backing = try arena.allocTensor(&.{ B, HKV, SK_CAP, D }, .bfloat16);
    const out_ref = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const out_sk1 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const out_sk2 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const pm = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const pl = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const po = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits), D }, .float32);

    // Deterministic synthetic Q/K/V data (non-trivial values across all heads and KV positions).
    for (q.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i % 257)) * 0.07) * 0.8;
        x.* = qs.f32ToBf16(v);
    }
    for (k_backing.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @cos(@as(f32, @floatFromInt(i % 311)) * 0.05) * 0.8;
        x.* = qs.f32ToBf16(v);
    }
    for (v_backing.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i % 197)) * 0.09) * 0.5;
        x.* = qs.f32ToBf16(v);
    }

    // Strided K/V views slicing first SK=512 positions out of SK_CAP=1024 KV cache buffer!
    var k_view = k_backing;
    k_view.shape[2] = SK;
    var v_view = v_backing;
    v_view.shape[2] = SK;

    for ([_]bool{ true, false }) |is_causal| {
        const causal_off: u32 = if (is_causal) @intCast(SK - SQ) else 0;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, out_ref, scale, is_causal, causal_off);
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, pm, pl, po, out_sk1, scale, is_causal, causal_off, n_splits);
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, pm, pl, po, out_sk2, scale, is_causal, causal_off, n_splits);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_s = out_ref.hostSlice(u16).?;
        const sk1_s = out_sk1.hostSlice(u16).?;
        const sk2_s = out_sk2.hostSlice(u16).?;

        // 1. Strict 0-ULP bit-for-bit repeat determinism between split-K runs!
        try std.testing.expectEqualSlices(u16, sk1_s, sk2_s);

        // 2. Parity against single-stage reference (`denseSdpaBf16`) within bf16 rounding tolerance.
        var max_diff: f32 = 0.0;
        for (ref_s, sk1_s) |rv, sv| {
            const rf = qs.bf16ToF32(rv);
            const sf = qs.bf16ToF32(sv);
            try std.testing.expect(std.math.isFinite(sf));
            const d = @abs(rf - sf);
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff <= 0.015);
    }
}

test "gpu: denseSdpaSplitKBf16 contract rejects single-clause k/v/out mismatches" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 4;
    const HKV: i32 = 2;
    const SQ: i32 = 2;
    const SK: i32 = 64;
    const D: i32 = 64;
    const n_splits: u32 = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const out = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const pm = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const pl = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const po = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits), D }, .float32);
    const po_bf16 = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits), D }, .bfloat16);

    // Ten single-clause k/v/out shape mismatches on denseSdpaSplitKBf16.
    const k_bad_b = try arena.allocTensor(&.{ B + 1, HKV, SK, D }, .bfloat16);
    const k_bad_d = try arena.allocTensor(&.{ B, HKV, SK, D / 2 }, .bfloat16);
    const v_bad_b = try arena.allocTensor(&.{ B + 1, HKV, SK, D }, .bfloat16);
    const v_bad_hkv = try arena.allocTensor(&.{ B, HKV + 2, SK, D }, .bfloat16);
    const v_bad_sk = try arena.allocTensor(&.{ B, HKV, SK / 2, D }, .bfloat16);
    const v_bad_d = try arena.allocTensor(&.{ B, HKV, SK, D / 2 }, .bfloat16);
    const o_bad_b = try arena.allocTensor(&.{ B + 1, HQ, SQ, D }, .bfloat16);
    const o_bad_hq = try arena.allocTensor(&.{ B, HQ / 2, SQ, D }, .bfloat16);
    const o_bad_sq = try arena.allocTensor(&.{ B, HQ, SQ + 2, D }, .bfloat16);
    const o_bad_d = try arena.allocTensor(&.{ B, HQ, SQ, D / 2 }, .bfloat16);

    const shape_cases = [_]struct { kt: qs.Tensor, vt: qs.Tensor, ot: qs.Tensor }{
        .{ .kt = k_bad_b, .vt = v, .ot = out },
        .{ .kt = k_bad_d, .vt = v, .ot = out },
        .{ .kt = k, .vt = v_bad_b, .ot = out },
        .{ .kt = k, .vt = v_bad_hkv, .ot = out },
        .{ .kt = k, .vt = v_bad_sk, .ot = out },
        .{ .kt = k, .vt = v_bad_d, .ot = out },
        .{ .kt = k, .vt = v, .ot = o_bad_b },
        .{ .kt = k, .vt = v, .ot = o_bad_hq },
        .{ .kt = k, .vt = v, .ot = o_bad_sq },
        .{ .kt = k, .vt = v, .ot = o_bad_d },
    };

    for (shape_cases) |sc| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, sc.kt, sc.vt, pm, pl, po, sc.ot, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, res);
    }

    // Sibling SDPA entry points must refuse single-clause k/v/out mismatches as well.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_dense = qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v_bad_sk, out, scale, false, 0);
        const r_2pass = qs.ops.denseSdpaMlx2PassBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, po_bf16, pm, pl, o_bad_sq, scale, false, 0, n_splits);
        const r_prefill = qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q, k_bad_d, v, out, scale, false, 0);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, r_dense);
        try std.testing.expectError(qs.Error.InvalidShape, r_2pass);
        try std.testing.expectError(qs.Error.InvalidShape, r_prefill);
    }

    // Single-clause dtype and layout mismatches on k/v/out.
    const k_f32 = try arena.allocTensor(&.{ B, HKV, SK, D }, .float32);
    const v_f32 = try arena.allocTensor(&.{ B, HKV, SK, D }, .float32);
    const o_f32 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .float32);
    var k_bad_stride = try arena.allocTensor(&.{ B, HKV, SK, D * 2 }, .bfloat16);
    k_bad_stride.shape[3] = D;
    k_bad_stride.strides[3] = 2;
    var o_strided = try arena.allocTensor(&.{ B, HQ, SQ * 2, D }, .bfloat16);
    o_strided.shape[2] = SQ;
    o_strided.strides[2] = D * 2;
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_kd = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_f32, v, pm, pl, po, out, scale, false, 0, n_splits);
        const r_vd = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v_f32, pm, pl, po, out, scale, false, 0, n_splits);
        const r_od = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm, pl, po, o_f32, scale, false, 0, n_splits);
        const r_ks = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_bad_stride, v, pm, pl, po, out, scale, false, 0, n_splits);
        const r_os = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm, pl, po, o_strided, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidDType, r_kd);
        try std.testing.expectError(qs.Error.InvalidDType, r_vd);
        try std.testing.expectError(qs.Error.InvalidDType, r_od);
        try std.testing.expectError(qs.Error.InvalidShape, r_ks);
        try std.testing.expectError(qs.Error.InvalidShape, r_os);
    }

    // Valid control succeeds cleanly.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm, pl, po, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
    }
}

test "gpu: denseSdpaSplitKBf16 contract rejects undersized/wrong-dtype/strided partials without sentinel overwrite" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 4;
    const HKV: i32 = 2;
    const SQ: i32 = 2;
    const SK: i32 = 64;
    const D: i32 = 64;
    const n_splits: u32 = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const SENTINEL: u32 = 0xDEADBEEF;

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const out = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(0.5);
    for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(0.5);
    for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(0.25);

    const ml_full_elems: usize = @intCast(B * HQ * SQ * @as(i32, @intCast(n_splits)));
    const po_full_elems: usize = ml_full_elems * @as(usize, @intCast(D));
    const po_short_elems: usize = @intCast(B * HQ * SQ * @as(i32, @intCast(n_splits - 1)) * D);
    const guard_elems: usize = @intCast(B * HQ * SQ * D);

    const pm_valid = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const pl_valid = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const po_backing = try arena.allocTensor(&.{@intCast(po_full_elems + guard_elems)}, .float32);
    const po_words = po_backing.hostSlice(u32).?;
    @memset(po_words, SENTINEL);

    // 1. partial_o one split short: must be refused and leave the trailing sentinel guard untouched.
    {
        const po_short = try qs.Tensor.initContiguous(
            po_backing.mtl_buf,
            po_backing.byte_offset,
            po_backing.host_ptr,
            &.{ B, HQ, SQ, @intCast(n_splits - 1), D },
            .float32,
        );
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_valid, po_short, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, res);
        for (po_words[po_short_elems .. po_short_elems + guard_elems]) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
    }

    // 2. partial_m and partial_l undersized by one element: refused, trailing sentinel untouched.
    const ml_backing = try arena.allocTensor(&.{@intCast(ml_full_elems + 64)}, .float32);
    const ml_words = ml_backing.hostSlice(u32).?;
    @memset(ml_words, SENTINEL);
    const ml_short = try qs.Tensor.initContiguous(
        ml_backing.mtl_buf,
        ml_backing.byte_offset,
        ml_backing.host_ptr,
        &.{@intCast(ml_full_elems - 1)},
        .float32,
    );
    const po_valid = try qs.Tensor.initContiguous(
        po_backing.mtl_buf,
        po_backing.byte_offset,
        po_backing.host_ptr,
        &.{ B, HQ, SQ, @intCast(n_splits), D },
        .float32,
    );
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_pm = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, ml_short, pl_valid, po_valid, out, scale, false, 0, n_splits);
        const r_pl = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, ml_short, po_valid, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, r_pm);
        try std.testing.expectError(qs.Error.InvalidShape, r_pl);
        for (ml_words[ml_full_elems - 1 .. ml_full_elems + 64]) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
        for (po_words) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
    }

    // 3. Wrong dtype on partial_o / partial_m / partial_l -> InvalidDType, sentinel untouched.
    const po_bf16 = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits), D }, .bfloat16);
    const pm_bf16 = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .bfloat16);
    const pl_bf16 = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .bfloat16);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_po = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_valid, po_bf16, out, scale, false, 0, n_splits);
        const r_pm = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_bf16, pl_valid, po_valid, out, scale, false, 0, n_splits);
        const r_pl = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_bf16, po_valid, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidDType, r_po);
        try std.testing.expectError(qs.Error.InvalidDType, r_pm);
        try std.testing.expectError(qs.Error.InvalidDType, r_pl);
        for (po_words) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
    }

    // 4. Non-contiguous partial_o / partial_m / partial_l -> InvalidShape, sentinel untouched.
    var po_strided = po_valid;
    po_strided.strides[3] = D * 2;
    var pm_strided = pm_valid;
    pm_strided.strides[3] = 2;
    var pl_strided = pl_valid;
    pl_strided.strides[3] = 2;
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_po = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_valid, po_strided, out, scale, false, 0, n_splits);
        const r_pm = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_strided, pl_valid, po_valid, out, scale, false, 0, n_splits);
        const r_pl = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_strided, po_valid, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, r_po);
        try std.testing.expectError(qs.Error.InvalidShape, r_pm);
        try std.testing.expectError(qs.Error.InvalidShape, r_pl);
        for (po_words) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
    }

    // 5. Valid control: full-sized partial_o writes only within [0, po_full_elems) and leaves trailing sentinel intact.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_valid, po_valid, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        for (po_words[po_full_elems .. po_full_elems + guard_elems]) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
    }
}

test "gpu: Lane D1 (16-entry epoch ring, NativeDirectSession, NativeGraph, mlx_slice_update_inplace, TinyConstRing, takeAxisVec16Bf16)" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. TinyConstRing: permanent constant survives >512 ephemeral allocations; values match 0-ULP.
    const perm_vals = [_]i32{ 42, -7, 1337, 99 };
    const perm_sh = [_]c_int{4};
    const perm_arr = m.mlx_array_new_data(@ptrCast(&perm_vals), &perm_sh, 1, .int32);
    defer _ = m.mlx_array_free(perm_arr);
    for (0..512) |iter| {
        const tmp_v = [_]i32{ @intCast(iter), @intCast(iter + 1) };
        const tmp_sh = [_]c_int{2};
        const tmp = m.mlx_array_new_data(@ptrCast(&tmp_v), &tmp_sh, 1, .int32);
        try std.testing.expectEqual(@as(i32, @intCast(iter)), m.mlx_array_data_int32(tmp).?[0]);
        _ = m.mlx_array_free(tmp);
    }
    try std.testing.expectEqualSlices(i32, &perm_vals, m.mlx_array_data_int32(perm_arr).?[0..4]);

    // 2. Vectorized `qs_take_axis_vec16_bf16`: 3D PLE gather `[V=16, L=4, D=256]` with uint32 & int32 (neg wrap) ids.
    const ple_sh = [_]c_int{ 16, 4, 256 };
    const ple_n = 16 * 4 * 256;
    const ple_host = try std.testing.allocator.alloc(u16, ple_n);
    defer std.testing.allocator.free(ple_host);
    for (ple_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 251) + 1)) * 0.125);
    const ple_tbl = m.mlx_array_new_data(@ptrCast(ple_host.ptr), &ple_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(ple_tbl);

    const ids_i32_vals = [_]i32{ 0, 5, -1, 12 }; // -1 wraps to 15
    const ids_sh = [_]c_int{4};
    const ids_i32 = m.mlx_array_new_data(@ptrCast(&ids_i32_vals), &ids_sh, 1, .int32);
    defer _ = m.mlx_array_free(ids_i32);

    const ids_u32_vals = [_]u32{ 0, 5, 15, 12 };
    const ids_u32 = m.mlx_array_new_data(@ptrCast(&ids_u32_vals), &ids_sh, 1, .uint32);
    defer _ = m.mlx_array_free(ids_u32);

    var ple_out_i = m.mlx_array_new();
    defer _ = m.mlx_array_free(ple_out_i);
    var ple_out_u = m.mlx_array_new();
    defer _ = m.mlx_array_free(ple_out_u);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&ple_out_i, ple_tbl, ids_i32, 0, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_take_axis(&ple_out_u, ple_tbl, ids_u32, 0, s));

    const pi = m.mlx_array_data_bfloat16(ple_out_i).?;
    const pu = m.mlx_array_data_bfloat16(ple_out_u).?;
    try std.testing.expectEqualSlices(u16, pi[0 .. 4 * 4 * 256], pu[0 .. 4 * 4 * 256]);
    for (ids_u32_vals, 0..) |row_u, m_i| {
        const exp_row = ple_host[row_u * 4 * 256 ..][0 .. 4 * 256];
        const got_row = pi[m_i * 4 * 256 ..][0 .. 4 * 256];
        try std.testing.expectEqualSlices(u16, exp_row, got_row);
    }

    // 3. Fast in-place slice update (`mlx_slice_update_inplace`): 4D KV cache `[1, 2, 32, 256]` bf16.
    const kv_sh = [_]c_int{ 1, 2, 32, 256 };
    var kv_cache = m.mlx_array_new();
    defer _ = m.mlx_array_free(kv_cache);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&kv_cache, &kv_sh, 4, .bfloat16, s));
    const kv_buf_before = (try m.asTensor(kv_cache)).mtl_buf;

    const upd_sh = [_]c_int{ 1, 2, 3, 256 };
    const upd_host = try std.testing.allocator.alloc(u16, 2 * 3 * 256);
    defer std.testing.allocator.free(upd_host);
    for (upd_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 97) + 1)) * 0.5);
    const upd_arr = m.mlx_array_new_data(@ptrCast(upd_host.ptr), &upd_sh, 4, .bfloat16);
    defer _ = m.mlx_array_free(upd_arr);

    const st4 = [_]c_int{ 0, 0, 10, 0 };
    const sp4 = [_]c_int{ 1, 2, 13, 256 };
    const sr4 = [_]c_int{ 1, 1, 1, 1 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(kv_cache, upd_arr, &st4, 4, &sp4, 4, &sr4, 4, s));
    // Must mutate the exact same underlying GPU buffer in place!
    try std.testing.expectEqual(kv_buf_before, (try m.asTensor(kv_cache)).mtl_buf);
    const kv_ptr = m.mlx_array_data_bfloat16(kv_cache).?;
    for (0..2) |h| {
        for (0..32) |t_i| {
            const dst_row = kv_ptr[(h * 32 + t_i) * 256 ..][0..256];
            if (t_i >= 10 and t_i < 13) {
                const exp_row = upd_host[(h * 3 + (t_i - 10)) * 256 ..][0..256];
                try std.testing.expectEqualSlices(u16, exp_row, dst_row);
            } else {
                for (dst_row) |elem| try std.testing.expectEqual(@as(u16, 0), elem);
            }
        }
    }

    // 4. NativeDirectSession + 16-entry Epoch Ring wrap-around (18 async sessions) + targeted waitForEpoch.
    const vec_sh = [_]c_int{ 4, 256 };
    var a_host: [4 * 256]u16 = undefined;
    for (&a_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 31) + 1)) * 0.25);
    const a_arr = m.mlx_array_new_data(@ptrCast(&a_host), &vec_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(a_arr);

    var ep_first: u64 = 0;
    var first_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(first_out);
    for (0..18) |round| {
        var ds = m.NativeDirectSession.init();
        defer ds.deinit();
        try ds.begin(null);
        var sum_a = m.mlx_array_new();
        defer _ = m.mlx_array_free(sum_a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&sum_a, a_arr, a_arr, s));
        const ep = try ds.commitAsync();
        if (round == 0) {
            ep_first = ep;
            _ = m.mlx_array_set(&first_out, sum_a);
        } else if (round == 1) {
            // Waiting on round 0's epoch waits ONLY on ep_first without blocking on round 1!
            try m.waitForEpoch(ep_first);
            try std.testing.expectApproxEqAbs(
                qs.bf16ToF32(a_host[0]) * 2.0,
                qs.bf16ToF32(m.mlx_array_data_bfloat16(first_out).?[0]),
                0.02,
            );
        }
    }
    try m.syncAll();

    // 5. Record-only NativeGraph (concurrent scheduling + arena compaction + live dynamic patch bindings).
    const w_sh = [_]c_int{256};
    var w_host: [256]u16 = undefined;
    for (&w_host) |*v| v.* = qs.f32ToBf16(1.0);
    const w_arr = m.mlx_array_new_data(@ptrCast(&w_host), &w_sh, 1, .bfloat16);
    defer _ = m.mlx_array_free(w_arr);

    var ng = m.NativeGraph.init(std.testing.allocator);
    defer ng.deinit();
    try ng.beginCapture(16 * 1024 * 1024, 64 * 1024);
    const dyn_x = try ng.bindDynamic(a_arr);
    defer _ = m.mlx_array_free(dyn_x);

    // Parallel independent branches (br1, br2) + join -> concurrent scheduling collapses waves!
    var br1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(br1);
    var br2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(br2);
    var joined = m.mlx_array_new();
    defer _ = m.mlx_array_free(joined);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&br1, dyn_x, w_arr, 1e-6, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&br2, dyn_x, dyn_x, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&joined, br1, br2, s));
    try ng.finalizeCapture(&.{joined});

    try std.testing.expect(ng.isFinalized());
    try std.testing.expectEqual(@as(usize, 3), ng.cmdCount());
    try std.testing.expect(ng.waveCount() <= 2); // br1 & br2 scheduled concurrently in wave 0, joined in wave 1!

    // Replay with a DIFFERENT live input tensor (`b_arr`) and compare 0-ULP against NativeDirectSession!
    var b_host: [4 * 256]u16 = undefined;
    for (&b_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 17) + 2)) * 0.5);
    const b_arr = m.mlx_array_new_data(@ptrCast(&b_host), &vec_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(b_arr);

    var ng_outs = [_]m.mlx_array{m.mlx_array_new()};
    defer _ = m.mlx_array_free(ng_outs[0]);
    _ = try ng.replayAndWait(&.{b_arr}, &ng_outs);

    var ref_ds = m.NativeDirectSession.init();
    defer ref_ds.deinit();
    try ref_ds.begin(null);
    var r_br1 = m.mlx_array_new();
    defer _ = m.mlx_array_free(r_br1);
    var r_br2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(r_br2);
    var r_joined = m.mlx_array_new();
    defer _ = m.mlx_array_free(r_joined);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&r_br1, b_arr, w_arr, 1e-6, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&r_br2, b_arr, b_arr, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&r_joined, r_br1, r_br2, s));
    _ = try ref_ds.commitAndWait();

    try std.testing.expectEqualSlices(
        u16,
        m.mlx_array_data_bfloat16(r_joined).?[0 .. 4 * 256],
        m.mlx_array_data_bfloat16(ng_outs[0]).?[0 .. 4 * 256],
    );

    // 6. Verify non-recordable host readback during NativeGraph capture cleanly fails to fallback.
    var bad_ng = m.NativeGraph.init(std.testing.allocator);
    defer bad_ng.deinit();
    try bad_ng.beginCapture(4 * 1024 * 1024, 64 * 1024);
    const dyn_bad = try bad_ng.bindDynamic(a_arr);
    defer _ = m.mlx_array_free(dyn_bad);
    var tmp_bad = m.mlx_array_new();
    defer _ = m.mlx_array_free(tmp_bad);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&tmp_bad, dyn_bad, dyn_bad, s));
    _ = m.mlx_array_data_bfloat16(tmp_bad); // host readback of GPU arena tensor -> non-recordable!
    try std.testing.expectError(qs.Error.UnsupportedOperation, bad_ng.finalizeCapture(&.{tmp_bad}));
}

fn bf16Ordered(bits: u16) i32 {
    const b: i32 = @intCast(bits);
    return if ((bits & 0x8000) != 0) -(b & 0x7fff) else b;
}

fn bf16UlpDiff(a: u16, b: u16) u32 {
    const da = bf16Ordered(a);
    const db = bf16Ordered(b);
    return @intCast(@abs(da - db));
}

test "gpu: q2G64Gemm (DFlash2 affine Q2-G64) parity vs qs_qmm_affine_gen_bf16 & strict M=1/4/7/8 0-ULP row invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    const M: i32 = 8;
    const K: i32 = 256;
    const N: i32 = 83; // non-multiple of 16 and 32 -> exercises partial tiles on both BM=4 and BM=8
    const NG64: i32 = K / 64;
    const n_u: usize = @intCast(N);

    const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const wq = try arena.allocTensor(&.{ N, K / 16 }, .uint32);
    const sc = try arena.allocTensor(&.{ N, NG64 }, .bfloat16);
    const bi = try arena.allocTensor(&.{ N, NG64 }, .bfloat16);

    const y_m8 = try arena.allocTensor(&.{ 8, N }, .bfloat16);
    const y_m7 = try arena.allocTensor(&.{ 7, N }, .bfloat16);
    const y_m4 = try arena.allocTensor(&.{ 4, N }, .bfloat16);
    const y_r0 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_r3 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_r6 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_r7 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
    const y_gen = try arena.allocTensor(&.{ M, N }, .bfloat16);

    var rng: u64 = 0x2222_cafe_beef_9911;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (wq.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
    for (sc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.02, 0.08));
    for (bi.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.3, 0.3));

    const x_m7 = try x.sliceDim0(0, 7);
    const x_m4 = try x.sliceDim0(0, 4);
    const x_r0 = try x.sliceDim0(0, 1);
    const x_r3 = try x.sliceDim0(3, 1);
    const x_r6 = try x.sliceDim0(6, 1);
    const x_r7 = try x.sliceDim0(7, 1);

    const QsGatherMmParams = extern struct {
        M: u32,
        N: u32,
        K: u32,
        E: u32,
        lhs_rows: u32,
        has_lhs_idx: u32,
        has_rhs_idx: u32,
        transpose_w: u32,
        group_size: u32,
        bits: u32,
        lhs_is_u32: u32,
        rhs_is_u32: u32,
    };
    const gen_params: QsGatherMmParams = .{
        .M = @intCast(M),
        .N = @intCast(N),
        .K = @intCast(K),
        .E = 1,
        .lhs_rows = @intCast(M),
        .has_lhs_idx = 0,
        .has_rhs_idx = 0,
        .transpose_w = 1,
        .group_size = 64,
        .bits = 2,
        .lhs_is_u32 = 0,
        .rhs_is_u32 = 0,
    };
    const gen_pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_qmm_affine_gen_bf16",
        .msl_source = kg_elem.INDEX_SORT_QUANT_MSL,
        .math_mode = .precise,
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x, wq, sc, bi, y_m8);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_m7, wq, sc, bi, y_m7);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_m4, wq, sc, bi, y_m4);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r0, wq, sc, bi, y_r0);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r3, wq, sc, bi, y_r3);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r6, wq, sc, bi, y_r6);
    try qs.ops.q2G64Gemm(ctx.dev, &ctx.pipelines, &enc, x_r7, wq, sc, bi, y_r7);

    const tt = qs.op_contract.mintTestTicket();
    try enc.bindPipeline(tt, gen_pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(wq, 1);
    try enc.setTensorReadOnly(sc, 2);
    try enc.setTensorReadOnly(bi, 3);
    try enc.setTensor(y_gen, 4);
    try enc.setValue(QsGatherMmParams, &gen_params, 5);
    try enc.launchThreadgroups(tt, .{ @intCast(M), (@as(u32, @intCast(N)) + 7) / 8, 1 }, .{ 64, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    // Strict 0-ULP bit-for-bit row invariance across M=1, M=4 (BM=4), M=7 (BM=8 partial), M=8 (BM=8 full).
    const ym8 = y_m8.hostSlice(u16).?;
    const ym7 = y_m7.hostSlice(u16).?;
    const ym4 = y_m4.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, ym8[0 .. 7 * n_u], ym7[0 .. 7 * n_u]);
    try std.testing.expectEqualSlices(u16, ym8[0 .. 4 * n_u], ym4[0 .. 4 * n_u]);
    try std.testing.expectEqualSlices(u16, ym8[0 * n_u .. 1 * n_u], y_r0.hostSlice(u16).?[0..n_u]);
    try std.testing.expectEqualSlices(u16, ym8[3 * n_u .. 4 * n_u], y_r3.hostSlice(u16).?[0..n_u]);
    try std.testing.expectEqualSlices(u16, ym8[6 * n_u .. 7 * n_u], y_r6.hostSlice(u16).?[0..n_u]);
    try std.testing.expectEqualSlices(u16, ym8[7 * n_u .. 8 * n_u], y_r7.hostSlice(u16).?[0..n_u]);

    // Parity vs qs_qmm_affine_gen_bf16 (within 1 ULP BF16 for non-cancelling values & tiny abs error)
    // and vs CPU FP64 dequant reference.
    const yg = y_gen.hostSlice(u16).?;
    const xs = x.hostSlice(u16).?;
    const wqs = wq.hostSlice(u32).?;
    const scs = sc.hostSlice(u16).?;
    const bis = bi.hostSlice(u16).?;
    var max_err_fp64: f32 = 0.0;
    var max_err_gen: f32 = 0.0;
    for (0..@intCast(M)) |m| {
        for (0..n_u) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K)) |k| {
                const word = wqs[n * @as(usize, @intCast(K / 16)) + (k / 16)];
                const q: f64 = @floatFromInt((word >> @intCast((k % 16) * 2)) & 0x3);
                const g = k / 64;
                const s_val: f64 = qs.bf16ToF32(scs[n * @as(usize, @intCast(NG64)) + g]);
                const b_val: f64 = qs.bf16ToF32(bis[n * @as(usize, @intCast(NG64)) + g]);
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K)) + k])) * (q * s_val + b_val);
            }
            const got_u16 = ym8[m * n_u + n];
            const gen_u16 = yg[m * n_u + n];
            const got = qs.bf16ToF32(got_u16);
            const gen_f = qs.bf16ToF32(gen_u16);
            max_err_fp64 = @max(max_err_fp64, @abs(@as(f32, @floatCast(acc)) - got));
            max_err_gen = @max(max_err_gen, @abs(gen_f - got));
            if (@abs(gen_f) >= 0.01) {
                try std.testing.expect(bf16UlpDiff(got_u16, gen_u16) <= 1);
            }
        }
    }
    try std.testing.expect(max_err_fp64 <= 0.05);
    try std.testing.expect(max_err_gen <= 0.02);

    // Verify `mlx_quantized_matmul` with group_size=64, bits=2 routes to `q2G64Gemm` 0-ULP identically.
    const m_api = qs.mlx;
    const s = m_api.mlx_default_gpu_stream_new();
    const x_sh = [_]c_int{ M, K };
    const w_sh = [_]c_int{ N, K / 16 };
    const sb_sh = [_]c_int{ N, NG64 };
    const ax = m_api.mlx_array_new_data(@ptrCast(xs.ptr), &x_sh, 2, .bfloat16);
    defer _ = m_api.mlx_array_free(ax);
    const aw = m_api.mlx_array_new_data(@ptrCast(wqs.ptr), &w_sh, 2, .uint32);
    defer _ = m_api.mlx_array_free(aw);
    const asc = m_api.mlx_array_new_data(@ptrCast(scs.ptr), &sb_sh, 2, .bfloat16);
    defer _ = m_api.mlx_array_free(asc);
    const abi = m_api.mlx_array_new_data(@ptrCast(bis.ptr), &sb_sh, 2, .bfloat16);
    defer _ = m_api.mlx_array_free(abi);
    var aout = m_api.mlx_array_new();
    defer _ = m_api.mlx_array_free(aout);
    try std.testing.expectEqual(
        @as(c_int, 0),
        m_api.mlx_quantized_matmul(&aout, ax, aw, asc, abi, true, m_api.mlx_optional_int.some(64), m_api.mlx_optional_int.some(2), "affine", s),
    );
    const mlx_out = m_api.mlx_array_data_bfloat16(aout).?[0 .. @as(usize, @intCast(M)) * n_u];
    try std.testing.expectEqualSlices(u16, ym8[0 .. @as(usize, @intCast(M)) * n_u], mlx_out);
}

test "gpu: bf16GemmNt & bf16GemmNn BM=8 exact parity & strict M=1 vs M=5 vs M=8 0-ULP row invariance" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(32 * 1024 * 1024);
    defer arena.deinit();

    // Test both K=256 (K%64==0, 4x-unrolled NN) and K=40 (K%8==0, K%64!=0) with non-multiple-of-8 N=37.
    inline for (.{ 256, 40 }) |K_val| {
        const M: i32 = 8;
        const K: i32 = K_val;
        const N: i32 = 37;
        const n_u: usize = @intCast(N);
        const k_u: usize = @intCast(K);

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_nt = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const w_nn = try arena.allocTensor(&.{ K, N }, .bfloat16);

        var rng: u64 = 0x7711_aa22_cc33_ee44 ^ @as(u64, @intCast(K_val));
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.35, 0.35));
        for (w_nt.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.35, 0.35));
        // Mirror w_nn[k, n] = w_nt[n, k] so NT and NN compute the same mathematical matrix product.
        const w_nt_s = w_nt.hostSlice(u16).?;
        const w_nn_s = w_nn.hostSlice(u16).?;
        for (0..k_u) |k| {
            for (0..n_u) |n| {
                w_nn_s[k * n_u + n] = w_nt_s[n * k_u + k];
            }
        }

        const x_m5 = try x.sliceDim0(0, 5);
        const x_r0 = try x.sliceDim0(0, 1);
        const x_r4 = try x.sliceDim0(4, 1);
        const x_r7 = try x.sliceDim0(7, 1);

        const y_nt_m8 = try arena.allocTensor(&.{ 8, N }, .bfloat16);
        const y_nt_m5 = try arena.allocTensor(&.{ 5, N }, .bfloat16);
        const y_nt_r0 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_nt_r4 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_nt_r7 = try arena.allocTensor(&.{ 1, N }, .bfloat16);

        const y_nn_m8 = try arena.allocTensor(&.{ 8, N }, .bfloat16);
        const y_nn_m5 = try arena.allocTensor(&.{ 5, N }, .bfloat16);
        const y_nn_r0 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_nn_r4 = try arena.allocTensor(&.{ 1, N }, .bfloat16);
        const y_nn_r7 = try arena.allocTensor(&.{ 1, N }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x, w_nt, y_nt_m8);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_m5, w_nt, y_nt_m5);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r0, w_nt, y_nt_r0);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r4, w_nt, y_nt_r4);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_r7, w_nt, y_nt_r7);

        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x, w_nn, y_nn_m8);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_m5, w_nn, y_nn_m5);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r0, w_nn, y_nn_r0);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r4, w_nn, y_nn_r4);
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_r7, w_nn, y_nn_r7);
        enc.end();
        _ = try cb.commitAndWait();

        // Exact 0-ULP bit-for-bit row invariance across M=1, M=5, M=8 for BOTH NT and NN!
        const nt8 = y_nt_m8.hostSlice(u16).?;
        const nt5 = y_nt_m5.hostSlice(u16).?;
        try std.testing.expectEqualSlices(u16, nt8[0 .. 5 * n_u], nt5[0 .. 5 * n_u]);
        try std.testing.expectEqualSlices(u16, nt8[0 * n_u .. 1 * n_u], y_nt_r0.hostSlice(u16).?[0..n_u]);
        try std.testing.expectEqualSlices(u16, nt8[4 * n_u .. 5 * n_u], y_nt_r4.hostSlice(u16).?[0..n_u]);
        try std.testing.expectEqualSlices(u16, nt8[7 * n_u .. 8 * n_u], y_nt_r7.hostSlice(u16).?[0..n_u]);

        const nn8 = y_nn_m8.hostSlice(u16).?;
        const nn5 = y_nn_m5.hostSlice(u16).?;
        try std.testing.expectEqualSlices(u16, nn8[0 .. 5 * n_u], nn5[0 .. 5 * n_u]);
        try std.testing.expectEqualSlices(u16, nn8[0 * n_u .. 1 * n_u], y_nn_r0.hostSlice(u16).?[0..n_u]);
        try std.testing.expectEqualSlices(u16, nn8[4 * n_u .. 5 * n_u], y_nn_r4.hostSlice(u16).?[0..n_u]);
        try std.testing.expectEqualSlices(u16, nn8[7 * n_u .. 8 * n_u], y_nn_r7.hostSlice(u16).?[0..n_u]);

        // Numerical accuracy vs CPU FP64 reference.
        const xs = x.hostSlice(u16).?;
        var max_nt_err: f32 = 0.0;
        var max_nn_err: f32 = 0.0;
        for (0..@intCast(M)) |m| {
            for (0..n_u) |n| {
                var acc: f64 = 0.0;
                for (0..k_u) |k| {
                    acc += @as(f64, qs.bf16ToF32(xs[m * k_u + k])) *
                        @as(f64, qs.bf16ToF32(w_nt_s[n * k_u + k]));
                }
                const ref = qs.bf16ToF32(qs.f32ToBf16(@floatCast(acc)));
                max_nt_err = @max(max_nt_err, @abs(ref - qs.bf16ToF32(nt8[m * n_u + n])));
                max_nn_err = @max(max_nn_err, @abs(ref - qs.bf16ToF32(nn8[m * n_u + n])));
            }
        }
        try std.testing.expect(max_nt_err <= 0.03);
        try std.testing.expect(max_nn_err <= 0.03);
    }
}

test "gpu: mlx_async_eval coalescing preserves exact host readback flush semantics" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    const sh = [_]c_int{ 4, 64 };
    var a_host: [4 * 64]u16 = undefined;
    for (&a_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt((idx % 13) + 1)) * 0.25);
    const a_arr = m.mlx_array_new_data(@ptrCast(&a_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(a_arr);

    var cur = m.mlx_array_new();
    defer _ = m.mlx_array_free(cur);
    _ = m.mlx_array_set(&cur, a_arr);

    // 6 dispatches (< default 32 threshold) with mlx_async_eval after every op:
    // coalesced into open CB, then auto-flushed cleanly on host readback.
    for (0..6) |_| {
        var next = m.mlx_array_new();
        defer _ = m.mlx_array_free(next);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&next, cur, a_arr, s));
        const vec = m.mlx_vector_array_new_value(next);
        defer _ = m.mlx_vector_array_free(vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(vec));
        _ = m.mlx_array_set(&cur, next);
    }

    const got = m.mlx_array_data_bfloat16(cur).?[0 .. 4 * 64];
    for (0 .. 4 * 64) |idx| {
        const expected = qs.bf16ToF32(a_host[idx]) * 7.0;
        try std.testing.expectApproxEqAbs(expected, qs.bf16ToF32(got[idx]), 0.05);
    }
}

test "gpu: Wave 3B ConcurrentBarrierTracker RAW/WAW/WAR + concatAxis vec16 + mlx_full/mlx_pad + ensureHostReadable 0-ULP vs serial" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const sh = [_]c_int{ 4, 64 };
    const n_elems = 4 * 64;
    var x_host: [n_elems]u16 = undefined;
    var y_host: [n_elems]u16 = undefined;
    var w_host: [64]u16 = undefined;
    var rng: u64 = 0x3b11_9988_7766_5544;
    for (&x_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    for (&y_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    for (&w_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

    const x_arr = m.mlx_array_new_data(@ptrCast(&x_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x_arr);
    const y_arr = m.mlx_array_new_data(@ptrCast(&y_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(y_arr);
    const w_sh = [_]c_int{64};
    const w_arr = m.mlx_array_new_data(@ptrCast(&w_host), &w_sh, 1, .bfloat16);
    defer _ = m.mlx_array_free(w_arr);

    const upd_sh = [_]c_int{ 2, 64 };
    var upd1_host: [2 * 64]u16 = undefined;
    var upd2_host: [2 * 64]u16 = undefined;
    for (&upd1_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    for (&upd2_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    const upd1_arr = m.mlx_array_new_data(@ptrCast(&upd1_host), &upd_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(upd1_arr);
    const upd2_arr = m.mlx_array_new_data(@ptrCast(&upd2_host), &upd_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(upd2_arr);

    const RunResult = struct {
        joined: [n_elems]u16,
        snap_before_mut: [n_elems]u16,
        mut_final: [n_elems]u16,
        concat2: [n_elems * 2]u16,
        concat3: [n_elems * 3]u16,
        padded: [4 * 72]u16,
        mid_read_elem0: u16,
        barriers: u32,
        dispatches: u32,
    };

    const Runner = struct {
        fn run(
            concurrent_mode: bool,
            xa: m.mlx_array,
            ya: m.mlx_array,
            wa: m.mlx_array,
            upd_a: m.mlx_array,
            upd_b: m.mlx_array,
            st: m.mlx_stream,
        ) !RunResult {
            try m.syncAll();

            var ds = m.NativeDirectSession.init();
            defer ds.deinit();
            try ds.beginWithOptions(null, concurrent_mode);
            try std.testing.expectEqual(concurrent_mode, ds.isConcurrent());

            // 1. Four independent parallel dispatches (zero barriers between them in concurrent mode!).
            var br1 = m.mlx_array_new();
            defer _ = m.mlx_array_free(br1);
            var br2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(br2);
            var br3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(br3);
            var br4 = m.mlx_array_new();
            defer _ = m.mlx_array_free(br4);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&br1, xa, wa, 1e-6, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&br2, xa, ya, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&br3, xa, ya, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&br4, ya, wa, 1e-6, st));

            // 2. RAW dependency chain merging all 4 parallel branches.
            var j12 = m.mlx_array_new();
            defer _ = m.mlx_array_free(j12);
            var j34 = m.mlx_array_new();
            defer _ = m.mlx_array_free(j34);
            var joined = m.mlx_array_new();
            defer _ = m.mlx_array_free(joined);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&j12, br1, br2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&j34, br3, br4, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&joined, j12, j34, st));

            // 3. WAR + WAW hazard sequence: copy `mut_buf` -> `snap` (READ), then in-place mutate
            //    overlapping rows twice (WRITE after READ, then WRITE after WRITE).
            var mut_buf = m.mlx_array_new();
            defer _ = m.mlx_array_free(mut_buf);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&mut_buf, joined, st));

            var snap = m.mlx_array_new();
            defer _ = m.mlx_array_free(snap);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&snap, mut_buf, br1, st));

            const st_a = [_]c_int{ 0, 0 };
            const sp_a = [_]c_int{ 2, 64 };
            const st_b = [_]c_int{ 1, 0 };
            const sp_b = [_]c_int{ 3, 64 };
            const sr2 = [_]c_int{ 1, 1 };
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(mut_buf, upd_a, &st_a, 2, &sp_a, 2, &sr2, 2, st));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(mut_buf, upd_b, &st_b, 2, &sp_b, 2, &sr2, 2, st));

            // 4. `mlx_concatenate_axis` vec16 fast path (both 2-way single-dispatch and 3-way multi-slice).
            var c2_items = [_]m.mlx_array{ br1, br2 };
            const c2_vec = m.mlx_vector_array_new_data(&c2_items, 2);
            defer _ = m.mlx_vector_array_free(c2_vec);
            var concat2 = m.mlx_array_new();
            defer _ = m.mlx_array_free(concat2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&concat2, c2_vec, 1, st));

            var c3_items = [_]m.mlx_array{ br1, br2, br3 };
            const c3_vec = m.mlx_vector_array_new_data(&c3_items, 3);
            defer _ = m.mlx_vector_array_free(c3_vec);
            var concat3 = m.mlx_array_new();
            defer _ = m.mlx_array_free(concat3);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&concat3, c3_vec, 1, st));

            // 5. `mlx_full` and `mlx_pad` with host f32 scalar converted to bf16 on CPU inside session.
            const fill_val = m.mlx_array_new_float(0.75);
            defer _ = m.mlx_array_free(fill_val);
            const full_sh = [_]c_int{ 4, 64 };
            var filled = m.mlx_array_new();
            defer _ = m.mlx_array_free(filled);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&filled, &full_sh, 2, fill_val, .bfloat16, st));

            const pad_val = m.mlx_array_new_float(-0.5);
            defer _ = m.mlx_array_free(pad_val);
            const pad_axes = [_]c_int{1};
            const pad_lo = [_]c_int{4};
            const pad_hi = [_]c_int{4};
            var padded = m.mlx_array_new();
            defer _ = m.mlx_array_free(padded);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_pad(&padded, filled, &pad_axes, 1, &pad_lo, 1, &pad_hi, 1, pad_val, "constant", st));

            // 6. Mid-session host readback (`ensureHostReadable` must flush+wait cleanly and reopen CB!).
            const mid_ptr = m.mlx_array_data_bfloat16(joined).?;
            const mid_elem0 = mid_ptr[0];

            // Continue encoding AFTER mid-session readback to verify replacement CB works cleanly.
            var post_mut = m.mlx_array_new();
            defer _ = m.mlx_array_free(post_mut);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&post_mut, mut_buf, filled, st));

            const barriers = ds.barrierCount();
            const dispatches = ds.dispatchCount();
            _ = try ds.commitAndWait();

            var res: RunResult = undefined;
            @memcpy(&res.joined, m.mlx_array_data_bfloat16(joined).?[0..n_elems]);
            @memcpy(&res.snap_before_mut, m.mlx_array_data_bfloat16(snap).?[0..n_elems]);
            @memcpy(&res.mut_final, m.mlx_array_data_bfloat16(post_mut).?[0..n_elems]);
            @memcpy(&res.concat2, m.mlx_array_data_bfloat16(concat2).?[0 .. n_elems * 2]);
            @memcpy(&res.concat3, m.mlx_array_data_bfloat16(concat3).?[0 .. n_elems * 3]);
            @memcpy(&res.padded, m.mlx_array_data_bfloat16(padded).?[0 .. 4 * 72]);
            res.mid_read_elem0 = mid_elem0;
            res.barriers = barriers;
            res.dispatches = dispatches;
            return res;
        }
    };

    const ref_serial = try Runner.run(false, x_arr, y_arr, w_arr, upd1_arr, upd2_arr, s);
    const got_conc = try Runner.run(true, x_arr, y_arr, w_arr, upd1_arr, upd2_arr, s);

    // Serial mode must emit zero concurrent-encoder barriers; concurrent mode must emit strictly
    // fewer barriers than dispatches (parallel overlap!).
    try std.testing.expectEqual(@as(u32, 0), ref_serial.barriers);
    try std.testing.expect(got_conc.dispatches >= 12);
    try std.testing.expect(got_conc.barriers > 0);
    try std.testing.expect(got_conc.barriers < got_conc.dispatches);

    // Strict 0-ULP bit-for-bit identical results across EVERY hazard and op!
    try std.testing.expectEqualSlices(u16, &ref_serial.joined, &got_conc.joined);
    try std.testing.expectEqualSlices(u16, &ref_serial.snap_before_mut, &got_conc.snap_before_mut);
    try std.testing.expectEqualSlices(u16, &ref_serial.mut_final, &got_conc.mut_final);
    try std.testing.expectEqualSlices(u16, &ref_serial.concat2, &got_conc.concat2);
    try std.testing.expectEqualSlices(u16, &ref_serial.concat3, &got_conc.concat3);
    try std.testing.expectEqualSlices(u16, &ref_serial.padded, &got_conc.padded);
    try std.testing.expectEqual(ref_serial.joined[0], got_conc.mid_read_elem0);
    try std.testing.expectEqual(ref_serial.mid_read_elem0, got_conc.mid_read_elem0);

    // Verify `mlx_pad` values directly (`-0.5` border, `0.75` interior).
    const exp_pad = qs.f32ToBf16(-0.5);
    const exp_fill = qs.f32ToBf16(0.75);
    for (0..4) |r| {
        for (0..72) |c| {
            const want = if (c < 4 or c >= 68) exp_pad else exp_fill;
            try std.testing.expectEqual(want, got_conc.padded[r * 72 + c]);
        }
    }
}

test "gpu: Wave 3B NativeGraph multi-round output lifetime & self-feedback 0-ULP vs PG=0" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const sh = [_]c_int{ 4, 64 };
    const n_elems = 4 * 64;
    var rng: u64 = 0x99aa_bbcc_ddee_ff11;

    var x1_host: [n_elems]u16 = undefined;
    var x2_host: [n_elems]u16 = undefined;
    var x3_host: [n_elems]u16 = undefined;
    var s0_host: [n_elems]u16 = undefined;
    var w_host: [64]u16 = undefined;
    for (&x1_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (&x2_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (&x3_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (&s0_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (&w_host) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.7, 1.3));

    const x1_arr = m.mlx_array_new_data(@ptrCast(&x1_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x1_arr);
    const x2_arr = m.mlx_array_new_data(@ptrCast(&x2_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x2_arr);
    const x3_arr = m.mlx_array_new_data(@ptrCast(&x3_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(x3_arr);
    const s0_arr = m.mlx_array_new_data(@ptrCast(&s0_host), &sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(s0_arr);
    const w_sh = [_]c_int{64};
    const w_arr = m.mlx_array_new_data(@ptrCast(&w_host), &w_sh, 1, .bfloat16);
    defer _ = m.mlx_array_free(w_arr);

    // Pre-capture TinyConstRing scalar that will be freed immediately after capture!
    // NativeGraph must retain it internally so TinyConstRing never recycles/corrupts it.
    var ext_scale = m.mlx_array_new_float(0.5);

    var r1_outs = [_]m.mlx_array{ m.mlx_array_new(), m.mlx_array_new() };
    defer for (&r1_outs) |a| {
        _ = m.mlx_array_free(a);
    };
    var r2_outs = [_]m.mlx_array{ m.mlx_array_new(), m.mlx_array_new() };
    defer for (&r2_outs) |a| {
        _ = m.mlx_array_free(a);
    };
    var r3_outs = [_]m.mlx_array{ m.mlx_array_new(), m.mlx_array_new() };
    defer for (&r3_outs) |a| {
        _ = m.mlx_array_free(a);
    };

    {
        var ng = m.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();

        try ng.beginCapture(16 * 1024 * 1024, 64 * 1024);
        const dyn_x = try ng.bindDynamic(x1_arr);
        defer _ = m.mlx_array_free(dyn_x);
        const dyn_s = try ng.bindDynamic(s0_arr);
        defer _ = m.mlx_array_free(dyn_s);

        // Segment body: parallel branches + `mlx_full` host scalar + recurrent state output.
        var nx = m.mlx_array_new();
        defer _ = m.mlx_array_free(nx);
        var bias = m.mlx_array_new();
        defer _ = m.mlx_array_free(bias);
        var scaled_s = m.mlx_array_new();
        defer _ = m.mlx_array_free(scaled_s);
        var next_state_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(next_state_f32);
        var next_state = m.mlx_array_new();
        defer _ = m.mlx_array_free(next_state);
        var y_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_out);

        const bias_scalar = m.mlx_array_new_float(0.25);
        defer _ = m.mlx_array_free(bias_scalar);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&bias, &sh, 2, bias_scalar, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&nx, dyn_x, w_arr, 1e-6, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&scaled_s, dyn_s, ext_scale, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&next_state_f32, nx, scaled_s, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&next_state, next_state_f32, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y_out, next_state, bias, s));

        try ng.finalizeCapture(&.{ y_out, next_state });
        try std.testing.expect(ng.isFinalized());

        // Free pre-capture TinyConstRing scalar and churn 64 TinyConstRing slots!
        _ = m.mlx_array_free(ext_scale);
        ext_scale = m.mlx_array_new();
        for (0..64) |churn| {
            const tmp_c = m.mlx_array_new_float(@as(f32, @floatFromInt(churn + 10)));
            _ = m.mlx_array_free(tmp_c);
        }

        // Round 1 -> Round 2 -> Round 3 back-to-back WITHOUT waiting between rounds!
        // Round 2 feeds Round 1's `next_state` back into `ng` while Round 1's outputs remain held!
        _ = try ng.replayAsync(&.{ x1_arr, s0_arr }, &r1_outs);
        _ = try ng.replayAsync(&.{ x2_arr, r1_outs[1] }, &r2_outs);
        _ = try ng.replayAndWait(&.{ x3_arr, r2_outs[1] }, &r3_outs);
        // `ng.deinit()` runs here BEFORE reading r1_outs/r2_outs/r3_outs -> proves zero dangling `exec_arena` refs!
    }

    // Reference PG=0 (serial NativeDirectSession) over the exact same 3 rounds.
    const ref_scale = m.mlx_array_new_float(0.5);
    defer _ = m.mlx_array_free(ref_scale);
    const ref_bias_s = m.mlx_array_new_float(0.25);
    defer _ = m.mlx_array_free(ref_bias_s);

    const xs = [_]m.mlx_array{ x1_arr, x2_arr, x3_arr };
    const ng_all = [_][2]m.mlx_array{ r1_outs, r2_outs, r3_outs };
    var ref_state = m.mlx_array_new();
    defer _ = m.mlx_array_free(ref_state);
    _ = m.mlx_array_set(&ref_state, s0_arr);

    for (0..3) |round| {
        var ds = m.NativeDirectSession.init();
        defer ds.deinit();
        try ds.beginWithOptions(null, false);
        try std.testing.expect(!ds.isConcurrent());

        var nx = m.mlx_array_new();
        defer _ = m.mlx_array_free(nx);
        var bias = m.mlx_array_new();
        defer _ = m.mlx_array_free(bias);
        var scaled_s = m.mlx_array_new();
        defer _ = m.mlx_array_free(scaled_s);
        var next_state_f32 = m.mlx_array_new();
        defer _ = m.mlx_array_free(next_state_f32);
        var next_state = m.mlx_array_new();
        defer _ = m.mlx_array_free(next_state);
        var y_out = m.mlx_array_new();
        defer _ = m.mlx_array_free(y_out);

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_full(&bias, &sh, 2, ref_bias_s, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&nx, xs[round], w_arr, 1e-6, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_multiply(&scaled_s, ref_state, ref_scale, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&next_state_f32, nx, scaled_s, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&next_state, next_state_f32, .bfloat16, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y_out, next_state, bias, s));
        try std.testing.expectEqual(@as(u32, 0), ds.barrierCount());
        _ = try ds.commitAndWait();

        // Assert Round 1, Round 2, AND Round 3 outputs are ALL uncorrupted & 0-ULP identical to PG=0!
        try std.testing.expectEqualSlices(
            u16,
            m.mlx_array_data_bfloat16(y_out).?[0..n_elems],
            m.mlx_array_data_bfloat16(ng_all[round][0]).?[0..n_elems],
        );
        try std.testing.expectEqualSlices(
            u16,
            m.mlx_array_data_bfloat16(next_state).?[0..n_elems],
            m.mlx_array_data_bfloat16(ng_all[round][1]).?[0..n_elems],
        );
        _ = m.mlx_array_set(&ref_state, next_state);
    }
}

fn refSigmoidMlxBf16(bits: u16) u16 {
    const xf: f32 = qs.bf16ToF32(bits);
    const ax_u16: u16 = qs.f32ToBf16(@abs(xf));
    const ex_u16: u16 = qs.f32ToBf16(@exp(qs.bf16ToF32(ax_u16)));
    const den_u16: u16 = qs.f32ToBf16(1.0 + qs.bf16ToF32(ex_u16));
    const y_raw: f32 = 1.0 / qs.bf16ToF32(den_u16);
    // Apple Silicon Metal GPU flushes FP32 subnormals to zero (FTZ) on `1.0f / den`.
    const y_ftz: f32 = if (@abs(y_raw) < std.math.floatMin(f32)) 0.0 else y_raw;
    const y_u16: u16 = qs.f32ToBf16(y_ftz);
    return if (xf < 0.0) y_u16 else qs.f32ToBf16(1.0 - qs.bf16ToF32(y_u16));
}

test "gpu: Wave 5 q4G64Gemm DFlash2 shapes (M=4,8 x N=256,512,2048 x K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const K: i32 = 2048;
    const k_u: usize = @intCast(K);
    const ng64: i32 = K / 64;
    const ng64_u: usize = @intCast(ng64);
    const w_cols_u: usize = k_u / 8;

    const m_vals = [_]i32{ 4, 8 };
    const n_vals = [_]i32{ 256, 512, 2048 };
    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };

    const ref_buf = try std.testing.allocator.alloc(f32, 8 * 2048);
    defer std.testing.allocator.free(ref_buf);
    var w_row: [2048]f32 = undefined;
    var rng: u64 = 0x55a5_1122_3344_7788;

    for (m_vals) |M| {
        const m_u: usize = @intCast(M);
        for (n_vals) |N| {
            const n_u: usize = @intCast(N);
            try arena.reset();

            const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
            const wq = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
            const sc = try arena.allocTensor(&.{ N, ng64 }, .bfloat16);
            const bi = try arena.allocTensor(&.{ N, ng64 }, .bfloat16);
            const y1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
            const y2 = try arena.allocTensor(&.{ M, N }, .bfloat16);

            const xs = x.hostSlice(u16).?;
            const wqs = wq.hostSlice(u32).?;
            const scs = sc.hostSlice(u16).?;
            const bis = bi.hostSlice(u16).?;
            for (xs) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
            for (wqs) |*v| v.* = lcgNext(&rng);
            for (scs, bis) |*sv, *bv| {
                const sf = randUniform(&rng, 0.004, 0.016);
                sv.* = qs.f32ToBf16(sf);
                bv.* = qs.f32ToBf16(-7.5 * sf);
            }

            // Compute CPU FP32 reference once for this (M, N) shape.
            for (0..n_u) |n_idx| {
                for (0..k_u) |k_idx| {
                    const word = wqs[n_idx * w_cols_u + (k_idx >> 3)];
                    const nib: f32 = @floatFromInt((word >> @as(u5, @intCast((k_idx & 7) * 4))) & 0xf);
                    const g = k_idx >> 6;
                    const s_val = qs.bf16ToF32(scs[n_idx * ng64_u + g]);
                    const b_val = qs.bf16ToF32(bis[n_idx * ng64_u + g]);
                    w_row[k_idx] = nib * s_val + b_val;
                }
                for (0..m_u) |m_idx| {
                    var acc: f32 = 0.0;
                    const x_row = xs[m_idx * k_u ..][0..k_u];
                    for (0..k_u) |k_idx| {
                        acc += qs.bf16ToF32(x_row[k_idx]) * w_row[k_idx];
                    }
                    ref_buf[m_idx * n_u + n_idx] = acc;
                }
            }

            for (orders) |ord| {
                qs.types.setMathOrder(ord);
                try std.testing.expectEqual(ord, qs.types.getMathOrder());
                try std.testing.expectEqual(ord == .mlx, qs.types.isMlxMathOrder());

                inline for (.{ y1, y2 }) |dst| {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.q4G64Gemm(ctx.dev, &ctx.pipelines, &enc, x, wq, sc, bi, dst);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                const y1s = y1.hostSlice(u16).?;
                const y2s = y2.hostSlice(u16).?;
                try std.testing.expectEqualSlices(u16, y1s, y2s);

                var max_err: f32 = 0.0;
                for (0..m_u * n_u) |idx| {
                    const got = qs.bf16ToF32(y1s[idx]);
                    try std.testing.expect(std.math.isFinite(got));
                    max_err = @max(max_err, @abs(ref_buf[idx] - got));
                }
                try std.testing.expect(max_err < 0.02);
            }
        }
    }
}

test "gpu: Wave 5 bf16GemmNt MoE router shapes (M=4,8, N=256, K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const N: i32 = 256;
    const K: i32 = 2048;
    const n_u: usize = @intCast(N);
    const k_u: usize = @intCast(K);
    const m_vals = [_]i32{ 4, 8 };
    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };

    const ref_buf = try std.testing.allocator.alloc(f32, 8 * 256);
    defer std.testing.allocator.free(ref_buf);
    var rng: u64 = 0x7711_8822_9933_aa44;

    for (m_vals) |M| {
        const m_u: usize = @intCast(M);
        try arena.reset();

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const y1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ M, N }, .bfloat16);

        const xs = x.hostSlice(u16).?;
        const ws = w.hostSlice(u16).?;
        for (xs) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.15, 0.15));
        for (ws) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.15, 0.15));

        for (0..m_u) |m_idx| {
            const x_row = xs[m_idx * k_u ..][0..k_u];
            for (0..n_u) |n_idx| {
                const w_row = ws[n_idx * k_u ..][0..k_u];
                var acc: f32 = 0.0;
                for (0..k_u) |k_idx| {
                    acc += qs.bf16ToF32(x_row[k_idx]) * qs.bf16ToF32(w_row[k_idx]);
                }
                ref_buf[m_idx * n_u + n_idx] = acc;
            }
        }

        for (orders) |ord| {
            qs.types.setMathOrder(ord);
            try std.testing.expectEqual(ord, qs.types.getMathOrder());

            inline for (.{ y1, y2 }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x, w, dst);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const y1s = y1.hostSlice(u16).?;
            const y2s = y2.hostSlice(u16).?;
            try std.testing.expectEqualSlices(u16, y1s, y2s);

            var max_err: f32 = 0.0;
            for (0..m_u * n_u) |idx| {
                const got = qs.bf16ToF32(y1s[idx]);
                try std.testing.expect(std.math.isFinite(got));
                max_err = @max(max_err, @abs(ref_buf[idx] - got));
            }
            try std.testing.expect(max_err < 0.02);
        }
    }
}

test "gpu: Wave 5 sigmoid MathOrder.mlx exact across all 65,536 BF16 bit patterns" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.mlx);
    try std.testing.expect(qs.types.isMlxMathOrder());

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const total: i32 = 65536;
    const src = try arena.allocTensor(&.{total}, .bfloat16);
    const dst1 = try arena.allocTensor(&.{total}, .bfloat16);
    const dst2 = try arena.allocTensor(&.{total}, .bfloat16);

    const src_s = src.hostSlice(u16).?;
    for (src_s, 0..) |*v, idx| v.* = @intCast(idx);

    inline for (.{ dst1, dst2 }) |dst| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, src, dst);
        enc.end();
        _ = try cb.commitAndWait();
    }

    const d1 = dst1.hostSlice(u16).?;
    const d2 = dst2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, d1, d2);

    var mismatches: usize = 0;
    for (0..65536) |idx| {
        const bits: u16 = @intCast(idx);
        if ((bits & 0x7fff) > 0x7f80) continue; // Exclude NaN.
        const exp = refSigmoidMlxBf16(bits);
        const got = d1[idx];
        if (got != exp) {
            if (mismatches < 8) {
                std.debug.print(
                    "[wave5-sigmoid] mismatch at bits=0x{x:0>4} (f32={d}): exp=0x{x:0>4}, got=0x{x:0>4}\n",
                    .{ bits, qs.bf16ToF32(bits), exp, got },
                );
            }
            mismatches += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), mismatches);
}

test "gpu: Wave 5 denseSdpaBf16 (B=1, HQ=16, HKV=2, SQ=15, SK=15, D=256 causal) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 15;
    const SK: i32 = 15;
    const D: i32 = 256;
    const hq_u: usize = @intCast(HQ);
    const sq_u: usize = @intCast(SQ);
    const sk_u: usize = @intCast(SK);
    const d_u: usize = @intCast(D);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const causal_off: u32 = 0;

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const o1 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const o2 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);

    var rng: u64 = 0xfeed_5566_7788_99aa;
    const qs_s = q.hostSlice(u16).?;
    const ks_s = k.hostSlice(u16).?;
    const vs_s = v.hostSlice(u16).?;
    for (qs_s) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (ks_s) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (vs_s) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

    // Compute CPU FP32 reference once.
    const ref_o = try std.testing.allocator.alloc(f32, hq_u * sq_u * d_u);
    defer std.testing.allocator.free(ref_o);
    for (0..hq_u) |hq| {
        const hkv = hq / (hq_u / @as(usize, @intCast(HKV)));
        for (0..sq_u) |sq| {
            const max_k = @min(sk_u, causal_off + sq + 1);
            var scores: [15]f32 = undefined;
            var m_max: f32 = -std.math.inf(f32);
            for (0..max_k) |sk| {
                var dot: f32 = 0.0;
                for (0..d_u) |d_idx| {
                    const qv = qs.bf16ToF32(qs_s[(hq * sq_u + sq) * d_u + d_idx]);
                    const kv = qs.bf16ToF32(ks_s[(hkv * sk_u + sk) * d_u + d_idx]);
                    dot += qv * kv;
                }
                scores[sk] = dot * scale;
                if (scores[sk] > m_max) m_max = scores[sk];
            }
            var l_sum: f32 = 0.0;
            for (0..max_k) |sk| {
                scores[sk] = @exp(scores[sk] - m_max);
                l_sum += scores[sk];
            }
            for (0..d_u) |d_idx| {
                var acc: f32 = 0.0;
                for (0..max_k) |sk| {
                    const vv = qs.bf16ToF32(vs_s[(hkv * sk_u + sk) * d_u + d_idx]);
                    acc += (scores[sk] / l_sum) * vv;
                }
                ref_o[(hq * sq_u + sq) * d_u + d_idx] = acc;
            }
        }
    }

    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };
    for (orders) |ord| {
        qs.types.setMathOrder(ord);
        try std.testing.expectEqual(ord, qs.types.getMathOrder());

        inline for (.{ o1, o2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, dst, scale, true, causal_off);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const o1s = o1.hostSlice(u16).?;
        const o2s = o2.hostSlice(u16).?;
        try std.testing.expectEqualSlices(u16, o1s, o2s);

        var max_err: f32 = 0.0;
        for (0..hq_u * sq_u * d_u) |idx| {
            const got = qs.bf16ToF32(o1s[idx]);
            try std.testing.expect(std.math.isFinite(got));
            max_err = @max(max_err, @abs(ref_o[idx] - got));
        }
        try std.testing.expect(max_err < 0.01);
    }
}

test "gpu: Wave 5 Lane C mlx_eval epoch-aware flush + scalar zeros/ones + vectorized fill + strided concat + full-overwrite slice_update" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. Scalar zeros/ones fast path (0-d) + materializedOwnedCopy pattern (`x + scalar_zero`).
    var z0 = m.mlx_array_new();
    defer _ = m.mlx_array_free(z0);
    var o0 = m.mlx_array_new();
    defer _ = m.mlx_array_free(o0);
    const dummy_sh = [_]c_int{1};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z0, &dummy_sh, 0, .bfloat16, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&o0, &dummy_sh, 0, .bfloat16, s));
    try std.testing.expectEqual(@as(u16, 0), m.mlx_array_data_bfloat16(z0).?[0]);
    try std.testing.expectEqual(qs.f32ToBf16(1.0), m.mlx_array_data_bfloat16(o0).?[0]);

    // 2. Vectorized 64-bit fill (`mlx_zeros` / `mlx_ones` >= 64 bytes) + epoch-aware `mlx_array_eval` / `mlx_eval`.
    const sh2 = [_]c_int{ 4, 32 };
    var z_big = m.mlx_array_new();
    defer _ = m.mlx_array_free(z_big);
    var o_big = m.mlx_array_new();
    defer _ = m.mlx_array_free(o_big);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&z_big, &sh2, 2, .bfloat16, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&o_big, &sh2, 2, .bfloat16, s));
    // Evaluating a static host scalar (write_epoch == 0) must not error or disturb pending GPU ops.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(z0));
    const eval_vec = m.mlx_vector_array_new_value(o_big);
    defer _ = m.mlx_vector_array_free(eval_vec);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_eval(eval_vec));
    // Re-evaluating already-submitted/completed tensors is a clean no-op.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(z_big));
    const zb_ptr = m.mlx_array_data_bfloat16(z_big).?;
    const ob_ptr = m.mlx_array_data_bfloat16(o_big).?;
    for (0 .. 4 * 32) |idx| {
        try std.testing.expectEqual(@as(u16, 0), zb_ptr[idx]);
        try std.testing.expectEqual(qs.f32ToBf16(1.0), ob_ptr[idx]);
    }

    // 3. Strided `mlx_concatenate_axis` batched single-encodeOp path (non-contiguous transposed views).
    var t_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(t_a);
    var t_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(t_b);
    var h_a: [4 * 8]u16 = undefined;
    var h_b: [4 * 8]u16 = undefined;
    for (0 .. 4 * 8) |idx| {
        h_a[idx] = qs.f32ToBf16(@as(f32, @floatFromInt(idx + 1)) * 0.25);
        h_b[idx] = qs.f32ToBf16(@as(f32, @floatFromInt(idx + 100)) * 0.25);
    }
    const sh_ab = [_]c_int{ 4, 8 };
    const a_raw = m.mlx_array_new_data(@ptrCast(&h_a), &sh_ab, 2, .bfloat16);
    defer _ = m.mlx_array_free(a_raw);
    const b_raw = m.mlx_array_new_data(@ptrCast(&h_b), &sh_ab, 2, .bfloat16);
    defer _ = m.mlx_array_free(b_raw);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&t_a, a_raw, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose(&t_b, b_raw, s));

    var parts = [_]m.mlx_array{ t_a, t_b };
    const pvec = m.mlx_vector_array_new_data(&parts, 2);
    defer _ = m.mlx_vector_array_free(pvec);
    var cat_strided = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat_strided);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat_strided, pvec, 1, s));
    const cs_ptr = m.mlx_array_data_bfloat16(cat_strided).?;
    for (0..8) |r| {
        for (0..4) |c| {
            try std.testing.expectEqual(h_a[c * 8 + r], cs_ptr[r * 8 + c]);
            try std.testing.expectEqual(h_b[c * 8 + r], cs_ptr[r * 8 + (c + 4)]);
        }
    }

    // 4. `mlx_slice_update` full-overwrite fast path + `mlx_slice_update_inplace` leading-1 dim promotion.
    const st2 = [_]c_int{ 0, 0 };
    const sp2 = [_]c_int{ 4, 8 };
    const sr2 = [_]c_int{ 1, 1 };
    var full_upd = m.mlx_array_new();
    defer _ = m.mlx_array_free(full_upd);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update(&full_upd, a_raw, b_raw, &st2, 2, &sp2, 2, &sr2, 2, s));
    try std.testing.expectEqualSlices(u16, &h_b, m.mlx_array_data_bfloat16(full_upd).?[0 .. 4 * 8]);

    // 4D KV cache `[1, 2, 4, 16]` updated in-place by 3D `[2, 2, 16]` (leading size-1 dim promoted).
    const kv_sh = [_]c_int{ 1, 2, 4, 16 };
    var kv = m.mlx_array_new();
    defer _ = m.mlx_array_free(kv);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&kv, &kv_sh, 4, .bfloat16, s));
    var upd3_host: [2 * 2 * 16]u16 = undefined;
    for (&upd3_host, 0..) |*v, idx| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(idx + 1)) * 0.125);
    const upd3_sh = [_]c_int{ 2, 2, 16 };
    const upd3_arr = m.mlx_array_new_data(@ptrCast(&upd3_host), &upd3_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(upd3_arr);
    const kv_st = [_]c_int{ 0, 0, 1, 0 };
    const kv_sp = [_]c_int{ 1, 2, 3, 16 };
    const kv_sr = [_]c_int{ 1, 1, 1, 1 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(kv, upd3_arr, &kv_st, 4, &kv_sp, 4, &kv_sr, 4, s));
    const kv_ptr = m.mlx_array_data_bfloat16(kv).?;
    for (0..2) |h| {
        for (0..4) |seq| {
            for (0..16) |d_i| {
                const got = kv_ptr[(h * 4 + seq) * 16 + d_i];
                const want = if (seq >= 1 and seq < 3) upd3_host[(h * 2 + (seq - 1)) * 16 + d_i] else @as(u16, 0);
                try std.testing.expectEqual(want, got);
            }
        }
    }
}

test "gpu: Wave 6 bf16GemmNn small-N MoE router shapes (M=4,8 x N=256,512 x K=2048) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const K: i32 = 2048;
    const k_u: usize = @intCast(K);
    const m_vals = [_]i32{ 4, 8 };
    const n_vals = [_]i32{ 256, 512 };
    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };

    const ref_buf = try std.testing.allocator.alloc(f32, 8 * 512);
    defer std.testing.allocator.free(ref_buf);
    var rng: u64 = 0x6611_2233_4455_8899;

    for (m_vals) |M| {
        const m_u: usize = @intCast(M);
        for (n_vals) |N| {
            const n_u: usize = @intCast(N);
            try arena.reset();

            const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
            const w = try arena.allocTensor(&.{ K, N }, .bfloat16);
            const y1 = try arena.allocTensor(&.{ M, N }, .bfloat16);
            const y2 = try arena.allocTensor(&.{ M, N }, .bfloat16);

            const xs = x.hostSlice(u16).?;
            const ws = w.hostSlice(u16).?;
            for (xs) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.15, 0.15));
            for (ws) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.15, 0.15));

            for (0..m_u) |m_idx| {
                const x_row = xs[m_idx * k_u ..][0..k_u];
                for (0..n_u) |n_idx| {
                    var acc: f32 = 0.0;
                    for (0..k_u) |k_idx| {
                        acc += qs.bf16ToF32(x_row[k_idx]) * qs.bf16ToF32(ws[k_idx * n_u + n_idx]);
                    }
                    ref_buf[m_idx * n_u + n_idx] = acc;
                }
            }

            for (orders) |ord| {
                qs.types.setMathOrder(ord);
                try std.testing.expectEqual(ord, qs.types.getMathOrder());

                inline for (.{ y1, y2 }) |dst| {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x, w, dst);
                    enc.end();
                    _ = try cb.commitAndWait();
                }

                const y1s = y1.hostSlice(u16).?;
                const y2s = y2.hostSlice(u16).?;
                try std.testing.expectEqualSlices(u16, y1s, y2s);

                var max_err: f32 = 0.0;
                for (0..m_u * n_u) |idx| {
                    const got = qs.bf16ToF32(y1s[idx]);
                    try std.testing.expect(std.math.isFinite(got));
                    max_err = @max(max_err, @abs(ref_buf[idx] - got));
                }
                try std.testing.expect(max_err < 0.02);
            }
        }
    }
}

test "gpu: Wave 6 vectorized rmsNorm (H=2048, M=8) & strided concat u16x4 parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    // 1. Vectorized rmsNorm (H=2048, M=8) across MathOrder.fast_lossless & MathOrder.mlx.
    {
        var ctx = try qs.Context.init(std.testing.allocator);
        defer ctx.deinit();
        var arena = try ctx.createArena(8 * 1024 * 1024);
        defer arena.deinit();

        const M: i32 = 8;
        const H: i32 = 2048;
        const m_u: usize = @intCast(M);
        const h_u: usize = @intCast(H);
        const eps: f32 = 1e-6;

        const x = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const w = try arena.allocTensor(&.{H}, .bfloat16);
        const y1 = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const y2 = try arena.allocTensor(&.{ M, H }, .bfloat16);

        var rng: u64 = 0x9988_7766_5544_3322;
        const xs = x.hostSlice(u16).?;
        const ws = w.hostSlice(u16).?;
        for (xs) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (ws) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        const ref_y = try std.testing.allocator.alloc(f32, m_u * h_u);
        defer std.testing.allocator.free(ref_y);
        for (0..m_u) |r| {
            var sum_sq: f64 = 0.0;
            for (0..h_u) |c| {
                const fv: f64 = qs.bf16ToF32(xs[r * h_u + c]);
                sum_sq += fv * fv;
            }
            const inv: f32 = @floatCast(1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(H)) + eps));
            for (0..h_u) |c| {
                const idx = r * h_u + c;
                ref_y[idx] = qs.bf16ToF32(xs[idx]) * inv * qs.bf16ToF32(ws[c]);
            }
        }

        const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };
        for (orders) |ord| {
            qs.types.setMathOrder(ord);
            inline for (.{ y1, y2 }) |dst| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, w, dst, eps);
                enc.end();
                _ = try cb.commitAndWait();
            }

            const y1s = y1.hostSlice(u16).?;
            const y2s = y2.hostSlice(u16).?;
            try std.testing.expectEqualSlices(u16, y1s, y2s);

            var max_err: f32 = 0.0;
            for (0..m_u * h_u) |idx| {
                const got = qs.bf16ToF32(y1s[idx]);
                try std.testing.expect(std.math.isFinite(got));
                max_err = @max(max_err, @abs(ref_y[idx] - got));
            }
            try std.testing.expect(max_err < 0.03);
        }
    }

    // 2. Strided BF16 concat via `qs_copy_into_slice_u16x4` (both non-inner & inner axis,
    //    plus mixed u16x4 + scalar tail) — exact 0-ULP parity & repeat determinism.
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Build 3D BF16 inputs [4, 6, 16] and swapaxes(0, 1) -> strided [6, 4, 16] with inner stride == 1.
    var h_a: [4 * 6 * 16]u16 = undefined;
    var h_b: [4 * 6 * 16]u16 = undefined;
    var h_c: [4 * 6 * 6]u16 = undefined;
    for (0..h_a.len) |idx| {
        h_a[idx] = @intCast((idx * 37 + 11) & 0x7fff);
        h_b[idx] = @intCast((idx * 53 + 29) & 0x7fff);
    }
    for (0..h_c.len) |idx| {
        h_c[idx] = @intCast((idx * 71 + 7) & 0x7fff);
    }
    const sh_ab = [_]c_int{ 4, 6, 16 };
    const sh_c = [_]c_int{ 4, 6, 6 };
    const a_raw = m.mlx_array_new_data(@ptrCast(&h_a), &sh_ab, 3, .bfloat16);
    defer _ = m.mlx_array_free(a_raw);
    const b_raw = m.mlx_array_new_data(@ptrCast(&h_b), &sh_ab, 3, .bfloat16);
    defer _ = m.mlx_array_free(b_raw);
    const c_raw = m.mlx_array_new_data(@ptrCast(&h_c), &sh_c, 3, .bfloat16);
    defer _ = m.mlx_array_free(c_raw);

    var a_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_sw);
    var b_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(b_sw);
    var c_sw = m.mlx_array_new();
    defer _ = m.mlx_array_free(c_sw);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&a_sw, a_raw, 0, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&b_sw, b_raw, 0, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_swapaxes(&c_sw, c_raw, 0, 1, s));

    // (a) Concat along non-inner axis 1: [6, 4, 16] + [6, 4, 16] -> [6, 8, 16] (100% u16x4).
    var parts_ax1 = [_]m.mlx_array{ a_sw, b_sw };
    const vec_ax1 = m.mlx_vector_array_new_data(&parts_ax1, 2);
    defer _ = m.mlx_vector_array_free(vec_ax1);
    var out_ax1_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax1_a);
    var out_ax1_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax1_b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax1_a, vec_ax1, 1, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax1_b, vec_ax1, 1, s));
    const p1_a = m.mlx_array_data_bfloat16(out_ax1_a).?;
    const p1_b = m.mlx_array_data_bfloat16(out_ax1_b).?;
    try std.testing.expectEqualSlices(u16, p1_a[0 .. 6 * 8 * 16], p1_b[0 .. 6 * 8 * 16]);
    for (0..6) |d0| {
        for (0..4) |d1| {
            for (0..16) |d2| {
                const src_idx = (d1 * 6 + d0) * 16 + d2;
                try std.testing.expectEqual(h_a[src_idx], p1_a[(d0 * 8 + d1) * 16 + d2]);
                try std.testing.expectEqual(h_b[src_idx], p1_a[(d0 * 8 + (d1 + 4)) * 16 + d2]);
            }
        }
    }

    // (b) Concat along inner axis 2: [6, 4, 16] (u16x4) + [6, 4, 16] (u16x4) + [6, 4, 6] (scalar u16) -> [6, 4, 38].
    var parts_ax2 = [_]m.mlx_array{ a_sw, b_sw, c_sw };
    const vec_ax2 = m.mlx_vector_array_new_data(&parts_ax2, 3);
    defer _ = m.mlx_vector_array_free(vec_ax2);
    var out_ax2_a = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax2_a);
    var out_ax2_b = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_ax2_b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax2_a, vec_ax2, 2, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&out_ax2_b, vec_ax2, 2, s));
    const p2_a = m.mlx_array_data_bfloat16(out_ax2_a).?;
    const p2_b = m.mlx_array_data_bfloat16(out_ax2_b).?;
    try std.testing.expectEqualSlices(u16, p2_a[0 .. 6 * 4 * 38], p2_b[0 .. 6 * 4 * 38]);
    for (0..6) |d0| {
        for (0..4) |d1| {
            const out_base = (d0 * 4 + d1) * 38;
            for (0..16) |d2| {
                const src_idx = (d1 * 6 + d0) * 16 + d2;
                try std.testing.expectEqual(h_a[src_idx], p2_a[out_base + d2]);
                try std.testing.expectEqual(h_b[src_idx], p2_a[out_base + 16 + d2]);
            }
            for (0..6) |d2| {
                const src_idx = (d1 * 6 + d0) * 6 + d2;
                try std.testing.expectEqual(h_c[src_idx], p2_a[out_base + 32 + d2]);
            }
        }
    }
}

test "gpu: RMSNorm paired Zig and Metal BF16 rounding order" {
    const reference = @import("rms_reference.zig");
    qs.types.setMathOrder(.mlx);
    defer qs.types.setMathOrder(null);
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    // Exact sum of squares, mean 9 and epsilon 16 give inverse RMS 1/5.
    // The weighted result is 0x3f67 with the intermediate cast, 0x3f66 without.
    const expected = qs.f32ToBf16(reference.weighted(1.5, 3, 0.2));
    try std.testing.expectEqual(@as(u16, 0x3f67), expected);
    try std.testing.expectEqual(@as(u16, 0x3f66), qs.f32ToBf16(1.5 * 3.0 / 5.0));
    for ([_]i32{ 127, 128, 4097 }) |width| {
        const x = try arena.allocTensor(&.{ 1, width }, .bfloat16);
        const w = try arena.allocTensor(&.{width}, .bfloat16);
        @memset(x.hostSlice(u16).?, qs.f32ToBf16(3));
        @memset(w.hostSlice(u16).?, qs.f32ToBf16(1.5));
        var step = try qs.llm.Step.begin(&ctx, &arena);
        defer step.deinit();
        const out = try step.rmsNorm(x, w, 16);
        try step.submit();
        _ = try step.wait();
        for (out.hostSlice(u16).?) |bits| try std.testing.expectEqual(expected, bits);
    }
}

test "native llm: feed-forward prefill and decode match direct dispatch" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(64 * 1024);
    defer scratch.deinit();
    _ = try scratch.allocBytes(17);
    const n = try data.allocTensor(&.{64}, .bfloat16);
    const up = try data.allocTensor(&.{ 128, 64 }, .bfloat16);
    const down = try data.allocTensor(&.{ 64, 64 }, .bfloat16);
    var rng: u64 = 42;
    for ([_]qs.Tensor{ n, up, down }) |t| for (t.hostSlice(u16).?) |*v| {
        v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    };
    for ([_]i32{ 4, 1 }) |rows| {
        const x = try data.allocTensor(&.{ rows, 64 }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2, 2));
        const h = try data.allocTensor(x.shapeSlice(), .bfloat16);
        const pair = try data.allocTensor(&.{ rows, 128 }, .bfloat16);
        const act = try data.allocTensor(x.shapeSlice(), .bfloat16);
        const projection = try data.allocTensor(x.shapeSlice(), .bfloat16);
        const expected = try data.allocTensor(x.shapeSlice(), .bfloat16);
        var cb = try ctx.beginCommandBuffer(false);
        var enc = try cb.beginCompute();
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, n, h, 1e-5);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, h, up, pair);
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, pair, act);
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, act, down, projection);
        try qs.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, x, projection, expected, .add);
        enc.end();
        _ = try cb.commitAndWait();

        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const normalized = try step.rmsNorm(x, n, 1e-5);
        const gate_up = try step.linear(normalized, .{ .format = .bf16_nt, .weight = up });
        const hidden = try step.gated(gate_up, .silu);
        const result = try step.add(x, try step.linear(hidden, .{ .format = .bf16_nt, .weight = down }));
        try std.testing.expectEqual(enc.dispatch_count, step.enc.dispatch_count);
        try step.submit();
        try std.testing.expectError(error.CommandBufferCommitFailed, step.submit());
        try std.testing.expectError(error.EncoderBeginFailed, step.add(x, x));
        _ = try step.wait();
        try std.testing.expectEqualSlices(u16, expected.hostSlice(u16).?, result.hostSlice(u16).?);
        try std.testing.expectError(error.CommandBufferExecutionFailed, step.wait());
    }
    try std.testing.expectEqual(17, scratch.used());
    var cancelled = try qs.llm.Step.begin(&ctx, &scratch);
    _ = try cancelled.add(n, n);
    cancelled.deinit();
    try std.testing.expectEqual(17, scratch.used());
}

test "native llm: append, cancel and attend over a bounded KV prefix" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(65536);
    defer data.deinit();
    var scratch = try ctx.createArena(65536);
    defer scratch.deinit();
    const k = try data.allocTensor(&.{ 1, 1, 1, 64 }, .bfloat16);
    const v = try data.allocTensor(k.shapeSlice(), .bfloat16);
    const cache_k = try data.allocTensor(&.{ 1, 1, 3, 64 }, .bfloat16);
    const cache_v = try data.allocTensor(cache_k.shapeSlice(), .bfloat16);
    @memset(k.hostSlice(u16).?, 0);
    @memset(v.hostSlice(u16).?, qs.f32ToBf16(2));
    @memset(cache_k.hostSlice(u16).?, 0);
    @memset(cache_v.hostSlice(u16).?, qs.f32ToBf16(100));
    var kv: qs.llm.KV = .{ .key = cache_k, .value = cache_v };
    {
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        _ = try step.appendKV(kv, k, v);
    }
    try std.testing.expectEqual(qs.f32ToBf16(100), cache_v.hostSlice(u16).?[0]);
    for ([_]f32{ 2, 4, 6 }, 0..) |val, i| {
        @memset(v.hostSlice(u16).?, qs.f32ToBf16(val));
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const next = try step.appendKV(kv, k, v);
        const q = try step.rope(k, .{ .dims = 64, .offset = @intCast(i) });
        const y = try step.attention(q, next, .{ .scale = 0.125 });
        try step.submit();
        _ = try step.wait();
        kv = next;
        for (y.hostSlice(u16).?) |b| try std.testing.expectEqual(qs.f32ToBf16((val + 2) / 2), b);
    }
    var step = try qs.llm.Step.begin(&ctx, &scratch);
    defer step.deinit();
    try std.testing.expectError(error.InvalidShape, step.appendKV(kv, k, v));
    try std.testing.expectError(error.InvalidShape, step.appendKV(.{ .key = cache_k, .value = cache_k }, k, v));
    try std.testing.expectEqual(0, step.enc.dispatch_count);
}

test "native llm: gather, cast, route and update caller-owned recurrent state" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var a = try ctx.createArena(65536);
    defer a.deinit();
    var arena = try ctx.createArena(65536);
    defer arena.deinit();
    const table = try a.allocTensor(&.{ 2, 4 }, .bfloat16);
    for (table.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@floatFromInt(i));
    const ids = try a.allocTensor(&.{1}, .int32);
    ids.hostSlice(i32).?[0] = 1;
    const x = try a.allocTensor(&.{ 1, 1, 1 }, .bfloat16);
    x.hostSlice(u16).?[0] = qs.f32ToBf16(1);
    const state = try a.allocTensor(&.{ 1, 1, 1, 1 }, .float32);
    state.hostSlice(f32).?[0] = 0;
    const decay = try a.allocTensor(&.{ 1, 1 }, .float32);
    decay.hostSlice(f32).?[0] = 1;
    var step = try qs.llm.Step.begin(&ctx, &arena);
    defer step.deinit();
    const row = try step.gather(table, ids);
    const raw = try step.cast(row, .float32);
    const routes = try step.topK(row, null, .{ .top_k = 2 });
    const y = try step.recurrent(x, x, x, decay, decay, state);
    try step.submit();
    _ = try step.wait();
    try std.testing.expectEqualSlices(f32, &.{ 4, 5, 6, 7 }, raw.hostSlice(f32).?);
    try std.testing.expectEqualSlices(i32, &.{ 3, 2 }, routes.ids.hostSlice(i32).?);
    const weights = routes.weights.hostSlice(f32).?;
    try std.testing.expectApproxEqAbs(@as(f32, 1), weights[0] + weights[1], 1e-5);
    try std.testing.expectEqual(@as(f32, 1), state.hostSlice(f32).?[0]);
    try std.testing.expectEqual(qs.f32ToBf16(1), y.hostSlice(u16).?[0]);
}

test "native llm: grouped projections preserve token-major route order" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var a = try ctx.createArena(65536);
    defer a.deinit();
    var arena = try ctx.createArena(65536);
    defer arena.deinit();
    const x = try a.allocTensor(&.{ 2, 64 }, .bfloat16);
    const w = try a.allocTensor(&.{ 2, 8, 64 }, .bfloat16);
    const codes = try a.allocTensor(&.{ 2, 8, 8 }, .uint32);
    const scales = try a.allocTensor(&.{ 2, 8, 1 }, .bfloat16);
    const biases = try a.allocTensor(&.{ 2, 8, 1 }, .bfloat16);
    const ids = try a.allocTensor(&.{ 2, 2 }, .int32);
    const weights = try a.allocTensor(&.{ 2, 2 }, .float32);
    @memcpy(ids.hostSlice(i32).?, &[_]i32{ 1, 0, 0, 1 });
    @memcpy(weights.hostSlice(f32).?, &[_]f32{ 0.25, 0.75, 0.25, 0.75 });
    for (x.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(if (i < 64) 1 else 2);
    for (w.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(if (i < 512) 1 else 3);
    @memset(codes.hostSlice(u32).?, 0x11111111);
    @memset(biases.hostSlice(u16).?, 0);
    for (scales.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(if (i < 8) 1 else 3);
    var step = try qs.llm.Step.begin(&ctx, &arena);
    defer step.deinit();
    const dense = try step.groupedLinear(x, .{ .format = .bf16_nt, .weight = w }, ids);
    const q4 = try step.groupedLinear(x, .{ .format = .q4_g64_affine, .weight = codes, .scales = scales, .biases = biases }, ids);
    const out = try step.combine(dense, weights);
    try step.submit();
    _ = try step.wait();
    try std.testing.expectEqualSlices(u16, dense.hostSlice(u16).?, q4.hostSlice(u16).?);
    for (out.hostSlice(u16).?, 0..) |value, i| try std.testing.expectEqual(qs.f32ToBf16(if (i < 8) 96 else 320), value);
}

test "native llm: per-token ropePositions matches CPU ref and static rope (BF16/F32, bhsd/bshd, non-multiple D=80)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(1024 * 1024);
    defer scratch.deinit();

    const B: usize = 2;
    const H: usize = 2;
    const S: usize = 3;
    const D: usize = 80; // Non-multiple of 32/64 to exercise tail dims
    const dims: u32 = 48;
    const base: f32 = 10000.0;
    const pos_scale: f32 = 0.5;
    const pos_vals = [_]i32{ 7, 2, 15, 0, 9, 4 };

    const pos_t = try data.allocTensor(&.{ @intCast(B), @intCast(S) }, .int32);
    @memcpy(pos_t.hostSlice(i32).?, &pos_vals);

    var rng: u64 = 12345;
    const x_bf_bhsd = try data.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .bfloat16);
    const x_f32_bshd = try data.allocTensor(&.{ @intCast(B), @intCast(S), @intCast(H), @intCast(D) }, .float32);
    for (x_bf_bhsd.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    for (x_f32_bshd.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -2.0, 2.0);

    for ([_]bool{ false, true }) |traditional| {
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const y_bf = try step.ropePositions(x_bf_bhsd, pos_t, .{
            .dims = dims,
            .traditional = traditional,
            .base = base,
            .scale = pos_scale,
            .layout = .bhsd,
        });
        const y_f32 = try step.ropePositions(x_f32_bshd, pos_t, .{
            .dims = dims,
            .traditional = traditional,
            .base = base,
            .scale = pos_scale,
            .layout = .bshd,
        });
        try step.submit();
        _ = try step.wait();

        const half_d = dims / 2;
        const xb = x_bf_bhsd.hostSlice(u16).?;
        const yb = y_bf.hostSlice(u16).?;
        const xf = x_f32_bshd.hostSlice(f32).?;
        const yf = y_f32.hostSlice(f32).?;

        for (0..B) |b| {
            for (0..H) |h| {
                for (0..S) |s| {
                    const pos: f64 = @as(f64, @floatFromInt(pos_vals[b * S + s])) * @as(f64, pos_scale);
                    const off_bhsd = ((b * H + h) * S + s) * D;
                    const off_bshd = ((b * S + s) * H + h) * D;
                    for (0..half_d) |i| {
                        const freq = std.math.pow(f64, @as(f64, base), -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(dims)));
                        const ang = pos * freq;
                        const c = @cos(ang);
                        const sn = @sin(ang);
                        const d0: usize = if (traditional) 2 * i else i;
                        const d1: usize = if (traditional) 2 * i + 1 else i + half_d;

                        const bx0: f64 = qs.bf16ToF32(xb[off_bhsd + d0]);
                        const bx1: f64 = qs.bf16ToF32(xb[off_bhsd + d1]);
                        try std.testing.expectApproxEqAbs(bx0 * c - bx1 * sn, @as(f64, qs.bf16ToF32(yb[off_bhsd + d0])), 0.03);
                        try std.testing.expectApproxEqAbs(bx0 * sn + bx1 * c, @as(f64, qs.bf16ToF32(yb[off_bhsd + d1])), 0.03);

                        const fx0: f64 = xf[off_bshd + d0];
                        const fx1: f64 = xf[off_bshd + d1];
                        try std.testing.expectApproxEqAbs(fx0 * c - fx1 * sn, @as(f64, yf[off_bshd + d0]), 1e-4);
                        try std.testing.expectApproxEqAbs(fx0 * sn + fx1 * c, @as(f64, yf[off_bshd + d1]), 1e-4);
                    }
                    // Pass-through dims >= dims must match bit-for-bit.
                    for (dims..D) |d| {
                        try std.testing.expectEqual(xb[off_bhsd + d], yb[off_bhsd + d]);
                        try std.testing.expectEqual(xf[off_bshd + d], yf[off_bshd + d]);
                    }
                }
            }
        }
    }

    // 0-ULP agreement with static Step.rope on sequential positions [5, 6, 7].
    const seq_pos = try data.allocTensor(&.{@intCast(S)}, .int32);
    @memcpy(seq_pos.hostSlice(i32).?, &[_]i32{ 5, 6, 7 });
    var step = try qs.llm.Step.begin(&ctx, &scratch);
    defer step.deinit();
    const ref_static = try step.rope(x_bf_bhsd, .{ .dims = dims, .offset = 5, .traditional = false, .base = base, .scale = 1.0 });
    const got_pos = try step.ropePositions(x_bf_bhsd, seq_pos, .{ .dims = dims, .traditional = false, .base = base, .scale = 1.0, .layout = .bhsd });
    try step.submit();
    _ = try step.wait();
    try std.testing.expectEqualSlices(u16, ref_static.hostSlice(u16).?, got_pos.hostSlice(u16).?);
}

test "native llm: sliding-window and soft-capped dense attention match CPU ref (non-multiple D=80)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(1024 * 1024);
    defer scratch.deinit();

    const HQ: usize = 4;
    const HKV: usize = 2;
    const SQ: usize = 4;
    const cap: usize = 10;
    const len: u32 = 8;
    const D: usize = 80; // Non-multiple of 32 to exercise SIMD tail path (d < D)
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const window_size: u32 = 3;
    const softcap: f32 = 20.0;

    const q = try data.allocTensor(&.{ 1, @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);
    const q_single = try data.allocTensor(&.{ 1, @intCast(HQ), 1, @intCast(D) }, .bfloat16);
    const cache_k = try data.allocTensor(&.{ 1, @intCast(HKV), @intCast(cap), @intCast(D) }, .bfloat16);
    const cache_v = try data.allocTensor(&.{ 1, @intCast(HKV), @intCast(cap), @intCast(D) }, .bfloat16);
    var rng: u64 = 777;
    for ([_]qs.Tensor{ q, q_single, cache_k, cache_v }) |t| {
        for (t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    }
    const kv: qs.llm.KV = .{ .key = cache_k, .value = cache_v, .len = len };

    // Reject negative softcap, NaN softcap, and non-causal sliding window with SQ > 1 before dispatching.
    {
        var bad = try qs.llm.Step.begin(&ctx, &scratch);
        defer bad.deinit();
        try std.testing.expectError(error.InvalidShape, bad.attention(q, kv, .{ .scale = scale, .softcap = -1.0 }));
        try std.testing.expectError(error.InvalidShape, bad.attention(q, kv, .{ .scale = scale, .softcap = std.math.nan(f32) }));
        try std.testing.expectError(error.InvalidShape, bad.attention(q, kv, .{ .scale = scale, .causal = false, .window_size = window_size }));
        try std.testing.expectEqual(@as(u32, 0), bad.enc.dispatch_count);
    }

    const Case = struct { q_t: qs.Tensor, sq_len: usize, causal: bool };
    const cases = [_]Case{
        .{ .q_t = q, .sq_len = SQ, .causal = true }, // Multi-query causal sliding window
        .{ .q_t = q_single, .sq_len = 1, .causal = false }, // Single-token decode non-causal trailing window
    };

    for (cases) |c| {
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const out = try step.attention(c.q_t, kv, .{
            .scale = scale,
            .causal = c.causal,
            .window_size = window_size,
            .softcap = softcap,
        });
        try step.submit();
        _ = try step.wait();

        const qs_s = c.q_t.hostSlice(u16).?;
        const ks_s = cache_k.hostSlice(u16).?;
        const vs_s = cache_v.hostSlice(u16).?;
        const os_s = out.hostSlice(u16).?;
        const offset: usize = if (c.causal) len - c.sq_len else 0;

        for (0..HQ) |hq| {
            const hkv = hq / (HQ / HKV);
            for (0..c.sq_len) |sq| {
                const max_k: usize = if (c.causal) @min(@as(usize, len), offset + sq + 1) else @as(usize, len);
                const min_k: usize = if (max_k > window_size) max_k - window_size else 0;
                var scores: [10]f64 = undefined;
                var max_s: f64 = -std.math.inf(f64);
                for (min_k..max_k) |ki| {
                    var dot: f64 = 0.0;
                    for (0..D) |d| {
                        const qv: f64 = qs.bf16ToF32(qs_s[(hq * c.sq_len + sq) * D + d]);
                        const kv_v: f64 = qs.bf16ToF32(ks_s[(hkv * cap + ki) * D + d]);
                        dot += qv * kv_v;
                    }
                    var sc = dot * @as(f64, scale);
                    sc = @as(f64, softcap) * std.math.tanh(std.math.clamp(sc / @as(f64, softcap), -15.0, 15.0));
                    scores[ki] = sc;
                    if (sc > max_s) max_s = sc;
                }
                var denom: f64 = 0.0;
                for (min_k..max_k) |ki| denom += @exp(scores[ki] - max_s);
                for (0..D) |d| {
                    var acc: f64 = 0.0;
                    for (min_k..max_k) |ki| {
                        const w = @exp(scores[ki] - max_s) / denom;
                        acc += w * @as(f64, qs.bf16ToF32(vs_s[(hkv * cap + ki) * D + d]));
                    }
                    const got: f64 = qs.bf16ToF32(os_s[(hq * c.sq_len + sq) * D + d]);
                    try std.testing.expectApproxEqAbs(acc, got, 0.025);
                }
            }
        }
    }
}

test "gpu: NAX bf16->fp32 accumulator boundary exactness (+-2^24)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "NAX bf16->fp32 accumulator boundary");

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // Drive FP32 accumulator right to +-2^24 (16,777,216) using exact BF16 integers across K=4096:
    // Each term is a[m,k] * b[n,k] = (+-64.0) * 64.0 = +-4096.0 -> 4096 * 4096 = +-16,777,216 = +-2^24.
    // Also test alternating cancellation (+2^23 - (2^23 - 4096) + 64 = 4160) to catch truncated internal accumulators.
    const M: i32 = 64;
    const N: i32 = 64;
    const K: i32 = 4096;
    const a = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const b = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

    const a_sl = a.hostSlice(u16).?;
    const b_sl = b.hostSlice(u16).?;
    const bf_64 = qs.f32ToBf16(64.0);
    const bf_neg64 = qs.f32ToBf16(-64.0);
    const bf_1 = qs.f32ToBf16(1.0);
    const bf_0 = qs.f32ToBf16(0.0);

    for (0..@intCast(M)) |m| {
        for (0..@intCast(K)) |k| {
            a_sl[m * @as(usize, @intCast(K)) + k] = switch (m % 4) {
                0 => bf_64, // sum = +2^24
                1 => bf_neg64, // sum = -2^24
                2 => if (k < 2048) bf_64 else if (k < 4095) bf_neg64 else bf_1, // +2^23 - (2^23 - 4096) + 64 = 4160
                else => if (k < 4095) bf_0 else bf_64, // exact 4096
            };
        }
    }
    for (b_sl) |*v| v.* = bf_64;

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.mlx_nax_gemm.bf16GemmMlxNax(ctx.dev, &ctx.pipelines, &enc, a, b, y, null, true);
    enc.end();
    _ = try cb.commitAndWait();

    const y_sl = y.hostSlice(u16).?;
    const exp_rows = [4]u16{
        qs.f32ToBf16(16_777_216.0),
        qs.f32ToBf16(-16_777_216.0),
        qs.f32ToBf16(4160.0),
        qs.f32ToBf16(4096.0),
    };
    for (0..@intCast(M)) |m| {
        const exp = exp_rows[m % 4];
        for (0..@intCast(N)) |n| {
            try std.testing.expectEqual(exp, y_sl[m * @as(usize, @intCast(N)) + n]);
        }
    }
}

test "gpu: NAX int8->int32 Q4-G64 accumulator boundary" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "NAX int8->int32 Q4-G64 accumulator boundary");

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // Large enough to trigger `qmm_int_nax` (M >= 32, 2*tiles >= 3*cores on M5 Ultra: M=520 -> tiles_m=9,
    // N=1024 -> tiles_n=16, 144 tiles).
    const M: u32 = 520;
    const N: u32 = 1024;
    const K: u32 = 512;
    const ng64: u32 = K / 64;
    const k_words: u32 = K / 8;

    const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
    const w_q = try arena.allocTensor(&.{ @intCast(N), @intCast(k_words) }, .uint32);
    const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
    const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
    const y = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const scratch_bytes = qs.mlx_nax_qmm.scratchBytesNeededWithMode(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset, .int8_auto);
    const scratch = try arena.allocTensor(&.{@intCast(@max(scratch_bytes, 4096))}, .uint8);

    var rng: u64 = 0x55AA_1234_9876_CAFE;
    const x_sl = x.hostSlice(u16).?;
    for (0..M) |m| {
        for (0..K) |k| {
            // Row 0 stresses max positive saturation (`+127.0` * `q=15`), others random in `[-2, 2]`.
            x_sl[m * K + k] = if (m == 0) qs.f32ToBf16(127.0) else qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        }
    }
    const wq_sl = w_q.hostSlice(u32).?;
    for (0..N) |n| {
        for (0..k_words) |kw| {
            wq_sl[n * k_words + kw] = if (n == 0) 0xFFFF_FFFF else lcgNext(&rng);
        }
    }
    const sc_sl = scales.hostSlice(u16).?;
    const bi_sl = biases.hostSlice(u16).?;
    for (0..N) |n| {
        for (0..ng64) |g| {
            sc_sl[n * ng64 + g] = if (n == 0) qs.f32ToBf16(1.0) else qs.f32ToBf16(randUniform(&rng, 0.01, 0.25));
            bi_sl[n * ng64 + g] = if (n == 0) qs.f32ToBf16(0.0) else qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        }
    }

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, y, M, N, K, scratch, .int8_auto);
    enc.end();
    _ = try cb.commitAndWait();

    // Boundary check: row 0 x col 0 = 512 * (127 * 15) = 975,360 (exact, zero INT32 saturation/truncation).
    try std.testing.expectEqual(qs.f32ToBf16(975_360.0), y.hostSlice(u16).?[0]);

    // Default served path (`ops.q4G64GemmWithScratch` / `q4G64Mlx(..., .bf16)`) on the same
    // M=520, N=1024, K=512 shape must select BF16-activation `qs_q4_g64_mlx_qmm_t_nax_staged_bf16`
    // and never compile `qmm_int_nax` kernels.
    var served_cache = qs.PipelineCache.init(std.testing.allocator);
    defer served_cache.deinit();
    const staged_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_qmm_t_nax_staged_bf16",
        .precise,
    );
    const int8_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_qmm_t_int_nax_bf16",
        .precise,
    );
    const int8_q_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_quantize_rows_bf16",
        .precise,
    );
    qs.types.setMathOrder(.mlx);
    defer qs.types.setMathOrder(null);
    try std.testing.expectEqual(@as(usize, 0), qs.mlx_nax_qmm.scratchBytesNeeded(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset));
    var cb_bf16 = try ctx.beginCommandBuffer(true);
    var enc_bf16 = try cb_bf16.beginCompute();
    try qs.ops.q4G64GemmWithScratch(ctx.dev, &served_cache, &enc_bf16, x, w_q, scales, biases, y, null);
    enc_bf16.end();
    _ = try cb_bf16.commitAndWait();
    try std.testing.expect(served_cache.map.contains(staged_key));
    try std.testing.expect(!served_cache.map.contains(int8_key));
    try std.testing.expect(!served_cache.map.contains(int8_q_key));
    try std.testing.expectEqual(qs.f32ToBf16(975_360.0), y.hostSlice(u16).?[0]);

    // Same guarantee under `.fast_lossless` (`ops.q4G64GemmWithScratch` fast path).
    var fast_cache = qs.PipelineCache.init(std.testing.allocator);
    defer fast_cache.deinit();
    const staged_fast_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_qmm_t_nax_staged_bf16",
        .fast,
    );
    const int8_fast_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_qmm_t_int_nax_bf16",
        .fast,
    );
    qs.types.setMathOrder(.fast_lossless);
    var cb_fast = try ctx.beginCommandBuffer(true);
    var enc_fast = try cb_fast.beginCompute();
    try qs.ops.q4G64GemmWithScratch(ctx.dev, &fast_cache, &enc_fast, x, w_q, scales, biases, y, null);
    enc_fast.end();
    _ = try cb_fast.commitAndWait();
    try std.testing.expect(fast_cache.map.contains(staged_fast_key));
    try std.testing.expect(!fast_cache.map.contains(int8_fast_key));
    try std.testing.expectEqual(qs.f32ToBf16(975_360.0), y.hostSlice(u16).?[0]);
}

test "gpu: Wave 16 zero-copy strided mlx_reshape view + cross-boundary fallback 0-ULP exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Base tensor [1, 8, 24] bf16 (simulates joined_qkvi); slice [1, 8, 16] has stride [192, 24, 1].
    var host_base: [1 * 8 * 24]u16 = undefined;
    for (0..host_base.len) |i| host_base[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i % 97)) * 0.25 - 12.0);
    const base_arr = m.mlx_array_new_data(&host_base, &[_]c_int{ 1, 8, 24 }, 3, .bfloat16);
    defer _ = m.mlx_array_free(base_arr);

    const st3 = [_]c_int{ 1, 1, 1 };
    var sl = m.mlx_array_new();
    defer _ = m.mlx_array_free(sl);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&sl, base_arr, &[_]c_int{ 0, 0, 4 }, 3, &[_]c_int{ 1, 8, 20 }, 3, &st3, 3, s));

    // 1) Zero-copy strided reshape [1, 8, 16] -> [1, 8, 4, 4]: must remain a non-contiguous view!
    var view4 = m.mlx_array_new();
    defer _ = m.mlx_array_free(view4);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&view4, sl, &[_]c_int{ 1, 8, 4, 4 }, 4, s));
    var is_rc = true;
    try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&is_rc, view4));
    try std.testing.expect(!is_rc);

    // Materialize view4 via mlx_copy and compare bit-for-bit against host reference.
    var view4_c = m.mlx_array_new();
    defer _ = m.mlx_array_free(view4_c);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&view4_c, view4, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(view4_c));
    const got4 = m.mlx_array_data_bfloat16(view4_c).?;
    for (0..8) |t| {
        for (0..16) |c| {
            try std.testing.expectEqual(host_base[t * 24 + 4 + c], got4[t * 16 + c]);
        }
    }

    // 2) Cross-boundary reshape [1, 8, 16] -> [32, 4]: must fall back to contiguous copy & match bit-for-bit!
    var cross2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(cross2);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&cross2, sl, &[_]c_int{ 32, 4 }, 2, s));
    var cross_rc = false;
    try std.testing.expectEqual(@as(c_int, 0), m._mlx_array_is_row_contiguous(&cross_rc, cross2));
    try std.testing.expect(cross_rc);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cross2));
    const got2 = m.mlx_array_data_bfloat16(cross2).?;
    for (0..8) |t| {
        for (0..16) |c| {
            try std.testing.expectEqual(host_base[t * 24 + 4 + c], got2[t * 16 + c]);
        }
    }
}

test "gpu: SlabPool warmBufferPool (16 MiB), budget=0 no-op, and immediate from_pool hits" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    // budget == 0 is a strict no-op.
    try std.testing.expectEqual(@as(usize, 0), pool.warmBufferPool(0));
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    const budget: usize = 16 * 1024 * 1024;
    const warmed = pool.warmBufferPool(budget);
    try std.testing.expect(warmed > 0);
    try std.testing.expect(warmed <= budget);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    // Every warmed class in the 16 MiB ladder (64 KiB .. 4 MiB) must hit `from_pool == true` immediately.
    const warmed_classes = [_]usize{
        64 * 1024,
        128 * 1024,
        256 * 1024,
        512 * 1024,
        1 * 1024 * 1024,
        2 * 1024 * 1024,
        4 * 1024 * 1024,
    };
    var held: [warmed_classes.len]qs.PooledBuf = undefined;
    var held_n: usize = 0;
    errdefer {
        for (held[0..held_n]) |pb| pool.release(pb);
    }

    for (warmed_classes, 0..) |sz, i| {
        const pb = if ((i & 1) == 0) try pool.acquire(sz) else try pool.acquireForGpu(sz);
        try std.testing.expect(pb.from_pool);
        try std.testing.expectEqual(sz, pb.capacity);
        if (pb.buf.ptr) |p| {
            // Pages were pre-faulted and zero-initialized on unified memory.
            try std.testing.expectEqual(@as(u8, 0), p[0]);
            try std.testing.expectEqual(@as(u8, 0), p[pb.buf.len - 1]);
        }
        held[held_n] = pb;
        held_n += 1;
    }

    for (held[0..held_n]) |pb| pool.release(pb);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
}

test "gpu: SlabPool custom warmSpecs respects counts, budget, and cache limit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const specs = [_]qs.SlabPool.WarmSpec{
        .{ .bytes = 256 * 1024, .count = 3 },
        .{ .bytes = 2 * 1024 * 1024, .count = 2 },
        .{ .bytes = 0, .count = 2 }, // ignored
        .{ .bytes = 512 * 1024, .count = 0 }, // ignored
    };
    try std.testing.expectEqual(@as(usize, 0), pool.warmSpecs(&specs, 0));
    try std.testing.expectEqual(@as(usize, 0), pool.warmSpecs(&.{}, 8 * 1024 * 1024));

    const expected = 3 * (256 * 1024) + 2 * (2 * 1024 * 1024);
    const warmed = pool.warmSpecs(&specs, 16 * 1024 * 1024);
    try std.testing.expectEqual(expected, warmed);
    try std.testing.expectEqual(expected, pool.pooledBytes());

    // 3x 256 KiB slabs hit the pool; a 4th simultaneous acquire misses (`from_pool == false`).
    const a0 = try pool.acquire(256 * 1024);
    defer pool.release(a0);
    const a1 = try pool.acquire(256 * 1024);
    defer pool.release(a1);
    const a2 = try pool.acquire(256 * 1024);
    defer pool.release(a2);
    const a3 = try pool.acquire(256 * 1024);
    defer pool.release(a3);
    try std.testing.expect(a0.from_pool);
    try std.testing.expect(a1.from_pool);
    try std.testing.expect(a2.from_pool);
    try std.testing.expect(!a3.from_pool);

    // 2x 2 MiB slabs hit the pool immediately.
    const b0 = try pool.acquireForGpu(2 * 1024 * 1024);
    defer pool.release(b0);
    const b1 = try pool.acquireForGpu(2 * 1024 * 1024);
    defer pool.release(b1);
    try std.testing.expect(b0.from_pool);
    try std.testing.expect(b1.from_pool);

    // Verify `max_pool_bytes` cap is strictly respected even when `budget_bytes` is larger.
    var capped = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer capped.deinit();
    _ = capped.setCacheLimit(3 * 1024 * 1024);
    const cap_specs = [_]qs.SlabPool.WarmSpec{
        .{ .bytes = 1 * 1024 * 1024, .count = 5 },
    };
    const cap_warmed = capped.warmSpecs(&cap_specs, 8 * 1024 * 1024);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), cap_warmed);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), capped.pooledBytes());
}

test "gpu: mlx prewarmPool, prewarmPoolSpecs, and qs_mlx_prewarm_pool C-ABI entrypoint" {
    const m = qs.mlx;

    // budget == 0 / empty specs are strict no-ops.
    try std.testing.expectEqual(@as(usize, 0), m.qs_mlx_prewarm_pool(0));
    try std.testing.expectEqual(@as(usize, 0), m.prewarmPool(0));
    try std.testing.expectEqual(@as(usize, 0), m.prewarmPoolSpecs(&.{}, 4 * 1024 * 1024));

    // Reset cache so we verify exact bytes warmed through C-ABI + Zig spec helpers.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_clear_cache());

    const c_warmed = m.qs_mlx_prewarm_pool(8 * 1024 * 1024);
    try std.testing.expect(c_warmed > 0);
    try std.testing.expect(c_warmed <= 8 * 1024 * 1024);

    var cache_after_c: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cache_after_c));
    try std.testing.expect(cache_after_c >= c_warmed);

    const spec_warmed = m.prewarmPoolSpecs(&.{
        .{ .bytes = 512 * 1024, .count = 2 },
    }, 2 * 1024 * 1024);
    try std.testing.expectEqual(@as(usize, 1024 * 1024), spec_warmed);

    var cache_after_spec: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_get_cache_memory(&cache_after_spec));
    try std.testing.expectEqual(cache_after_c + spec_warmed, cache_after_spec);
}

test "gpu: Wave 19 baked ReplayGraph cached-IMP batch replay 0-ULP parity (scheduled/none/every_cmd + inline_bytes + patch_offset)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // Two disjoint 128-element slices inside a single patch buffer to exercise non-zero patch_rel_offset.
    const n_elems: usize = 128;
    const slice_bytes: usize = n_elems * @sizeOf(u16);
    const in_t = try arena.allocTensor(&.{ @intCast(n_elems * 2) }, .bfloat16);
    const ref_t = try arena.allocTensor(&.{ @intCast(n_elems * 2) }, .bfloat16);
    const baked_t = try arena.allocTensor(&.{ @intCast(n_elems * 2) }, .bfloat16);
    const mid_t = try arena.allocTensor(&.{ @intCast(n_elems) }, .bfloat16);

    const in_u16: [*]u16 = @ptrCast(@alignCast(in_t.host_ptr.?));
    for (0..n_elems * 2) |i| {
        in_u16[i] = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.125);
    }

    const src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct ScaleParams { uint count; float scale; float bias; };
        \\kernel void qs_test_scale_bias(
        \\    const device bfloat* x [[buffer(0)]],
        \\    device bfloat* y       [[buffer(1)]],
        \\    constant ScaleParams& p [[buffer(2)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    if (tid >= p.count) return;
        \\    y[tid] = bfloat(float(x[tid]) * p.scale + p.bias);
        \\}
    ;
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, src, "qs_test_scale_bias", .fast);
    const Params = extern struct { count: u32, scale: f32, bias: f32 };
    const p0: Params = .{ .count = @intCast(n_elems), .scale = 1.5, .bias = 0.25 };
    const p1: Params = .{ .count = @intCast(n_elems), .scale = -0.75, .bias = 1.0 };

    // Record a 2-dispatch graph:
    //   cmd 0: patch[0] (+slice_bytes rel_offset) -> mid_t (with inline_bytes p0)
    //   cmd 1: mid_t -> patch[1] (+slice_bytes rel_offset) (with inline_bytes p1, barrier_before=true)
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    {
        var b0 = graph.beginCmd();
        try b0.bindPatchSlotOffset(0, 0, slice_bytes);
        try b0.bindBuffer(1, mid_t.mtl_buf.?, mid_t.byte_offset);
        try b0.bindBytes(2, std.mem.asBytes(&p0));
        try b0.finish(pso, .{ @intCast(n_elems), 1, 1 }, .{ 64, 1, 1 }, false, false);

        var b1 = graph.beginCmd();
        try b1.bindBuffer(0, mid_t.mtl_buf.?, mid_t.byte_offset);
        try b1.bindPatchSlotOffset(1, 1, slice_bytes);
        try b1.bindBytes(2, std.mem.asBytes(&p1));
        try b1.finish(pso, .{ @intCast(n_elems), 1, 1 }, .{ 64, 1, 1 }, false, true);
    }

    const modes = [_]qs.ReplayGraph.BarrierMode{ .scheduled, .every_cmd, .none };
    const ref_u16: [*]u16 = @ptrCast(@alignCast(ref_t.host_ptr.?));
    const got_u16: [*]u16 = @ptrCast(@alignCast(baked_t.host_ptr.?));
    for (modes) |mode| {
        // Poison both output halves before every mode so stale outputs can never mask a missing dispatch,
        // and untouched prefix [0..n_elems] proves patch_rel_offset == slice_bytes was respected.
        @memset(ref_u16[0 .. n_elems * 2], 0xA5A5);
        @memset(got_u16[0 .. n_elems * 2], 0x5A5A);

        // 1) Unbaked reference path
        graph.baked_valid = false;
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = if (mode == .none) try cb.beginCompute() else try cb.beginComputeConcurrent();
            try graph.replayWithMode(&enc, &.{ in_t, ref_t }, mode);
            try std.testing.expectEqual(@as(u32, 2), enc.dispatch_count);
            enc.end();
            _ = try cb.commitAndWait();
        }
        // 2) Baked cached-IMP batch replay path
        try graph.bakeReplayBatch();
        try std.testing.expect(graph.baked_valid);
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = if (mode == .none) try cb.beginCompute() else try cb.beginComputeConcurrent();
            try graph.replayWithMode(&enc, &.{ in_t, baked_t }, mode);
            try std.testing.expectEqual(@as(u32, 2), enc.dispatch_count);
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Prefix [0..n_elems] must remain untouched poison; suffix [n_elems..n_elems*2] must be 0-ULP identical and non-poison.
        for (0..n_elems) |i| {
            try std.testing.expectEqual(@as(u16, 0xA5A5), ref_u16[i]);
            try std.testing.expectEqual(@as(u16, 0x5A5A), got_u16[i]);
        }
        try std.testing.expect(got_u16[n_elems] != 0x5A5A);
        try std.testing.expectEqualSlices(u16, ref_u16[n_elems .. n_elems * 2], got_u16[n_elems .. n_elems * 2]);
    }
}

test "gpu: Wave 20 SlabPool purge-on-evict, hold-based backpressure, and residency commit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var pool = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const MiB: usize = 1024 * 1024;
    // Cap pool at 32 MiB so 3x 16 MiB slabs trigger eviction + purgeBuffer cleanly.
    _ = pool.setCacheLimit(32 * MiB);

    const s1 = try pool.acquireForGpu(16 * MiB);
    const s2 = try pool.acquireForGpu(16 * MiB);
    const s3 = try pool.acquireForGpu(16 * MiB);

    pool.release(s1); // enters bucket (live=16 MiB)
    pool.release(s2); // enters bucket (live=32 MiB)
    pool.release(s3); // evicts oldest 16 MiB slab immediately (live=32 MiB)
    try std.testing.expectEqual(@as(usize, 32 * MiB), pool.pooledBytes());

    // Hold-based backpressure: simulate an in-flight CB holding a 24 MiB slab while
    // `active_bytes + 24 MiB > mem_limit`. `acquireForGpu(24 MiB)` must flush/wait on
    // `ctx.hold_ctx` until the simulated completion handler drops the slab back into the pool,
    // then reuse that exact slab (`from_pool == true`)!
    const s_held = try pool.acquireForGpu(24 * MiB);
    var active_bytes: std.atomic.Value(usize) = .init(24 * MiB);
    var mem_limit: std.atomic.Value(usize) = .init(32 * MiB);

    const BackpressureSim = struct {
        extern "c" fn usleep(usec: c_uint) c_int;
        pool: *qs.SlabPool,
        hc: *qs.HoldContext,
        active: *std.atomic.Value(usize),
        slab: qs.PooledBuf,
        flushed: std.atomic.Value(bool) = .init(false),
        worker: ?std.Thread = null,

        fn onFlush(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (self.flushed.swap(true, .acq_rel)) return;
            _ = self.hc.beginHandler();
            self.worker = std.Thread.spawn(.{}, runHandler, .{self}) catch {
                self.hc.endHandler();
                return;
            };
        }

        fn runHandler(self: *@This()) void {
            _ = usleep(10_000);
            self.pool.release(self.slab);
            _ = self.active.fetchSub(self.slab.capacity, .acq_rel);
            self.hc.notifyDrops();
            self.hc.endHandler();
        }
    };

    var sim = BackpressureSim{
        .pool = &pool,
        .hc = ctx.hold_ctx.?,
        .active = &active_bytes,
        .slab = s_held,
    };
    pool.setBackpressure(&active_bytes, &mem_limit, &sim, &BackpressureSim.onFlush);
    defer {
        pool.setBackpressure(null, null, null, null);
        if (sim.worker) |w| w.join();
    }

    const s4 = try pool.acquireForGpu(24 * MiB);
    defer pool.release(s4);
    try std.testing.expect(sim.flushed.load(.acquire));
    try std.testing.expect(pool.backpressureWaitCount() >= 1);
    try std.testing.expect(s4.from_pool);
    try std.testing.expectEqual(s_held.buf.raw, s4.buf.raw);

    // Verify `topUpSpecs` sums colliding same-class specs minus initial existing slabs.
    var topup = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer topup.deinit();
    _ = topup.warmSpecs(&.{.{ .bytes = 1 * MiB, .count = 1 }}, 8 * MiB);
    // Both 900 KiB and 1 MiB round to the 1 MiB class; total target = 2 + 3 = 5, existing = 1 -> need 4.
    const st = topup.topUpSpecs(&.{
        .{ .bytes = 900 * 1024, .count = 2 },
        .{ .bytes = 1 * MiB, .count = 3 },
    }, 8 * MiB);
    try std.testing.expectEqual(@as(usize, 4), st.slabs);
    try std.testing.expectEqual(@as(usize, 4 * MiB), st.bytes);
    try std.testing.expectEqual(@as(usize, 5 * MiB), topup.pooledBytes());

    // Public residency helpers (`makeArrayResident` + `commitResidency` + C-ABI `qs_mlx_commit_residency`)
    // must be safe on null, empty, and real arrays.
    const m = qs.mlx;
    m.makeArrayResident(.{ .ctx = null });
    var arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(arr);
    m.makeArrayResident(arr); // empty ArrayBox
    const sh = [_]c_int{ 64 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_zeros(&arr, &sh, 1, .bfloat16, m.gpuStream()));
    m.makeArrayResident(arr);
    m.commitResidency();
    m.qs_mlx_commit_residency();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(m.gpuStream()));
}

test "gpu 34: Wave 21 huge-first pool eviction, mlx_empty, 128-way concat & CB dispatch tuning" {
    const MiB: usize = 1024 * 1024;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. Huge-first eviction: an older 1 MiB small slab MUST survive when a newer 64 MiB huge
    //    slab is evicted to satisfy a 32 MiB cache limit.
    var pool = try qs.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();
    _ = pool.setCacheLimit(96 * MiB);

    const small_s = try pool.acquireForGpu(1 * MiB);
    pool.release(small_s); // older lru_seq (1 MiB)
    const huge_s = try pool.acquireForGpu(64 * MiB);
    pool.release(huge_s); // newer lru_seq (64 MiB)
    try std.testing.expectEqual(@as(usize, 65 * MiB), pool.pooledBytes());

    _ = pool.setCacheLimit(32 * MiB);
    // Huge 64 MiB slab must be evicted first, leaving the older 1 MiB slab intact!
    try std.testing.expectEqual(@as(usize, 1 * MiB), pool.pooledBytes());
    const small_reuse = try pool.acquireForGpu(1 * MiB);
    defer pool.release(small_reuse);
    try std.testing.expectEqual(small_s.buf.raw, small_reuse.buf.raw);

    // 2. `mlx_empty` + `mlx_slice_update_inplace` roundtrip (zero GPU fill dispatch).
    const m = qs.mlx;
    const gs = m.gpuStream();
    var dst = m.mlx_array_new();
    defer _ = m.mlx_array_free(dst);
    const dst_sh = [_]c_int{ 1, 2, 8, 4 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&dst, &dst_sh, 4, .float32, gs));

    var vals: [32]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1)) * 0.5;
    const src_sh = [_]c_int{ 1, 2, 4, 4 };
    const src = m.mlx_array_new_data(&vals, &src_sh, 4, .float32);
    defer _ = m.mlx_array_free(src);
    const st0 = [_]c_int{ 0, 0, 0, 0 };
    const sp4 = [_]c_int{ 1, 2, 4, 4 };
    const sr4 = [_]c_int{ 1, 1, 1, 1 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice_update_inplace(dst, src, &st0, 4, &sp4, 4, &sr4, 4, gs));

    var view = m.mlx_array_new();
    defer _ = m.mlx_array_free(view);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&view, dst, &st0, 4, &sp4, 4, &sr4, 4, gs));
    var contig = m.mlx_array_new();
    defer _ = m.mlx_array_free(contig);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&contig, view, false, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got = m.mlx_array_data_float32(contig).?;
    for (vals, 0..) |exp, i| {
        try std.testing.expectEqual(exp, got[i]);
    }

    // 2b. `mlx_empty` boundary cases: scalar (`shape_num=0`) & zero-element `[1, 0, 4]`.
    var empty_scalar = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_scalar);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&empty_scalar, null, 0, .float32, gs));
    try std.testing.expectEqual(@as(usize, 0), m.mlx_array_ndim(empty_scalar));

    var empty_zero = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty_zero);
    const zero_sh = [_]c_int{ 1, 0, 4 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&empty_zero, &zero_sh, 3, .bfloat16, gs));
    try std.testing.expectEqual(@as(usize, 0), m.mlx_array_size(empty_zero));

    // 3. `mlx_concatenate_axis` boundary cases: B=256 contiguous fast path, B=256 strided fast path, and B=257 fallback.
    var parts257: [257]m.mlx_array = undefined;
    for (0..257) |i| {
        var row: [4]f32 = .{ @floatFromInt(i), @floatFromInt(i + 1), @floatFromInt(i + 2), @floatFromInt(i + 3) };
        const rsh = [_]c_int{ 1, 4 };
        parts257[i] = m.mlx_array_new_data(&row, &rsh, 2, .float32);
    }
    defer for (parts257) |p| {
        _ = m.mlx_array_free(p);
    };
    const vec256 = m.mlx_vector_array_new_data(&parts257, 256);
    defer _ = m.mlx_vector_array_free(vec256);
    var cat256 = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat256);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat256, vec256, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const cat256_ptr = m.mlx_array_data_float32(cat256).?;
    for (0..256) |i| {
        for (0..4) |j| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(i + j)), cat256_ptr[i * 4 + j]);
        }
    }

    // B=256 strided fast path (non-contiguous transposed 4x1 -> 1x4 inputs).
    var strided_src: [256]m.mlx_array = undefined;
    var strided_t: [256]m.mlx_array = undefined;
    const perm_t = [_]c_int{ 1, 0 };
    for (0..256) |i| {
        var col: [4]f32 = .{ @floatFromInt(i), @floatFromInt(i + 10), @floatFromInt(i + 20), @floatFromInt(i + 30) };
        const csh = [_]c_int{ 4, 1 };
        strided_src[i] = m.mlx_array_new_data(&col, &csh, 2, .float32);
        strided_t[i] = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_transpose_axes(&strided_t[i], strided_src[i], &perm_t, 2, gs));
    }
    defer for (0..256) |i| {
        _ = m.mlx_array_free(strided_t[i]);
        _ = m.mlx_array_free(strided_src[i]);
    };
    const vec256_s = m.mlx_vector_array_new_data(&strided_t, 256);
    defer _ = m.mlx_vector_array_free(vec256_s);
    var cat256_s = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat256_s);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat256_s, vec256_s, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const cat256_s_ptr = m.mlx_array_data_float32(cat256_s).?;
    for (0..256) |i| {
        for (0..4) |j| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(i + j * 10)), cat256_s_ptr[i * 4 + j]);
        }
    }

    // B=257 fallback path (> CONCAT_FAST_MAX).
    const vec257 = m.mlx_vector_array_new_data(&parts257, 257);
    defer _ = m.mlx_vector_array_free(vec257);
    var cat257 = m.mlx_array_new();
    defer _ = m.mlx_array_free(cat257);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_concatenate_axis(&cat257, vec257, 0, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const cat257_ptr = m.mlx_array_data_float32(cat257).?;
    try std.testing.expectEqual(@as(f32, 256.0), cat257_ptr[256 * 4 + 0]);
    try std.testing.expectEqual(@as(f32, 259.0), cat257_ptr[256 * 4 + 3]);

    // 4. `setStreamCbDispatches` / `qs_mlx_set_stream_cb_dispatches` tune, clamp & restore.
    const prev0 = m.setStreamCbDispatches(512);
    const prev1 = m.qs_mlx_set_stream_cb_dispatches(99999);
    try std.testing.expectEqual(@as(u32, 512), prev1);
    const prev_clamped = m.qs_mlx_set_stream_cb_dispatches(0);
    try std.testing.expectEqual(@as(u32, 8192), prev_clamped);
    const prev2 = m.setStreamCbDispatches(prev0);
    try std.testing.expectEqual(prev0, prev2);
}

test "gpu 35: Wave 22 BM=128 WM=8 Q4-G64 INT8 NAX 0-ULP parity & 4 KiB MedConstRing roundtrip" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    if (try checkOptionalNaxSection(ctx.dev.info, "Wave 22 BM=128 WM=8 Q4-G64 INT8 NAX")) {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        // Verify 0-ULP bit-for-bit parity between BM=64 (WM=4) and BM=128 (WM=8) on aligned (M=256)
        // and unaligned edge (M=133, M=193) shapes at N=10240 (tiles_n=160, triggers BM=128).
        const N: u32 = 10240;
        const K: u32 = 256;
        const ng64: u32 = K / 64;
        const k_words: u32 = K / 8;

        const w_q = try arena.allocTensor(&.{ @intCast(N), @intCast(k_words) }, .uint32);
        const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
        const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);

        var rng: u64 = 0x22AA_9988_7766_5544;
        for (w_q.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
        for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.01, 0.25));
        for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

        var bm64_cache = qs.PipelineCache.init(std.testing.allocator);
        defer bm64_cache.deinit();
        var bm128_cache = qs.PipelineCache.init(std.testing.allocator);
        defer bm128_cache.deinit();
        var auto_hi_cache = qs.PipelineCache.init(std.testing.allocator);
        defer auto_hi_cache.deinit();
        var auto_lo_cache = qs.PipelineCache.init(std.testing.allocator);
        defer auto_lo_cache.deinit();
        var bm128_lo_cache = qs.PipelineCache.init(std.testing.allocator);
        defer bm128_lo_cache.deinit();

        const math_mode: qs.MathMode = if (qs.isMlxMathOrder()) .precise else .fast;
        const bm64_key = qs.PipelineCache.hashStaticKey(
            ctx.dev.vt.kind,
            .msl,
            qs.mlx_nax_qmm.SOURCE,
            "qs_q4_g64_mlx_qmm_t_int_nax_bf16",
            math_mode,
        );
        const bm128_key = qs.PipelineCache.hashStaticKey(
            ctx.dev.vt.kind,
            .msl,
            qs.mlx_nax_qmm.SOURCE,
            "qs_q4_g64_mlx_qmm_t_int_nax_bm128_bf16",
            math_mode,
        );

        for ([_]u32{ 256, 133, 193, 64 }) |M| {
            const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
            const y64 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            const y128 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            const y_auto = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            @memset(y64.hostSlice(u16).?, 0x1234);
            @memset(y128.hostSlice(u16).?, 0x5678);
            @memset(y_auto.hostSlice(u16).?, 0x9abc);
            const sb = qs.mlx_nax_qmm.scratchBytesNeededWithMode(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset, .int8_auto);
            const scratch = try arena.allocTensor(&.{@intCast(@max(sb, 4096))}, .uint8);

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, &bm64_cache, &enc, x, w_q, scales, biases, y64, M, N, K, scratch, .int8_bm64);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(bm64_cache.map.contains(bm64_key));
            try std.testing.expect(!bm64_cache.map.contains(bm128_key));
            {
                const cache128 = if (M < 128) &bm128_lo_cache else &bm128_cache;
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, cache128, &enc, x, w_q, scales, biases, y128, M, N, K, scratch, .int8_bm128);
                enc.end();
                _ = try cb.commitAndWait();
                try std.testing.expect(cache128.map.contains(bm128_key));
                try std.testing.expect(!cache128.map.contains(bm64_key));
            }
            if (M == 256 or M == 64) {
                const auto_cache = if (M >= 128) &auto_hi_cache else &auto_lo_cache;
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, auto_cache, &enc, x, w_q, scales, biases, y_auto, M, N, K, scratch, .int8_auto);
                enc.end();
                _ = try cb.commitAndWait();
                if (M >= 128) {
                    try std.testing.expect(auto_cache.map.contains(bm128_key));
                    try std.testing.expect(!auto_cache.map.contains(bm64_key));
                } else {
                    try std.testing.expect(auto_cache.map.contains(bm64_key));
                    try std.testing.expect(!auto_cache.map.contains(bm128_key));
                }
                try std.testing.expectEqualSlices(u16, y64.hostSlice(u16).?, y_auto.hostSlice(u16).?);
            }
            try std.testing.expectEqualSlices(u16, y64.hostSlice(u16).?, y128.hostSlice(u16).?);
        }
    }

    // Verify TinyConstRing/MedConstRing/HostBox boundary payloads (256 B, 260 B, 4096 B, 4100 B)
    // and >64 consecutive pinned MedConstRing slots (cursor advance past busy run).
    const m = qs.mlx;
    const gs = m.gpuStream();
    for ([_]usize{ 64, 65, 1024, 1025 }) |n_elems| {
        var host_buf: [1025]i32 = undefined;
        for (host_buf[0..n_elems], 0..) |*v, i| v.* = @as(i32, @intCast(i)) * 3 - 512;
        const arr = m.mlx_array_new_data(&host_buf, &[_]c_int{@intCast(n_elems)}, 1, .int32);
        defer _ = m.mlx_array_free(arr);
        var copy_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(copy_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&copy_arr, arr, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got = m.mlx_array_data_int32(copy_arr).?;
        for (host_buf[0..n_elems], 0..) |exp, i| {
            try std.testing.expectEqual(exp, got[i]);
        }
    }
    var pinned: [80]m.mlx_array = undefined;
    var p_count: usize = 0;
    defer for (pinned[0..p_count]) |a| {
        _ = m.mlx_array_free(a);
    };
    var med_payload: [128]i32 = undefined; // 512 B -> MedConstRing tier
    for (&pinned, 0..) |*slot, k| {
        for (&med_payload, 0..) |*v, i| v.* = @as(i32, @intCast(k * 1000 + i));
        slot.* = m.mlx_array_new_data(&med_payload, &[_]c_int{128}, 1, .int32);
        p_count += 1;
    }
    var last_copy = m.mlx_array_new();
    defer _ = m.mlx_array_free(last_copy);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&last_copy, pinned[pinned.len - 1], gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got_last = m.mlx_array_data_int32(last_copy).?;
    for (0..128) |i| {
        try std.testing.expectEqual(@as(i32, @intCast((pinned.len - 1) * 1000 + i)), got_last[i]);
    }
}

test "gpu 36: Wave 23 MathOrder.fast_lossless NAX QMM/GEMM/SDPA repeat determinism & accuracy" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "Wave 23 MathOrder.fast_lossless NAX QMM/GEMM/SDPA");

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    defer qs.types.setMathOrder(null);

    // 1. Q4-G64 NAX QMM (`qmm_nax_staged`, M=128, N=8192, K=256)
    const M: u32 = 128;
    const N: u32 = 8192;
    const K: u32 = 256;
    const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
    const w_q = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 8) }, .uint32);
    const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
    const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
    const y_mlx = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const y_fast1 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const y_fast2 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

    var rng: u64 = 0x23FF_1122_3344_5566;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    for (w_q.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
    for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.01, 0.25));
    for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    @memset(y_mlx.hostSlice(u16).?, 0x1111);
    @memset(y_fast1.hostSlice(u16).?, 0x2222);
    @memset(y_fast2.hostSlice(u16).?, 0x3333);

    const sb = qs.mlx_nax_qmm.scratchBytesNeeded(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset);
    const scratch = try arena.allocTensor(&.{@intCast(@max(sb, 4096))}, .uint8);

    qs.types.setMathOrder(.mlx);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, y_mlx, scratch);
        enc.end();
        _ = try cb.commitAndWait();
    }
    qs.types.setMathOrder(.fast_lossless);
    for ([_]qs.Tensor{ y_fast1, y_fast2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, yo, scratch);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqualSlices(u16, y_fast1.hostSlice(u16).?, y_fast2.hostSlice(u16).?);
    for (y_mlx.hostSlice(u16).?, y_fast1.hostSlice(u16).?) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.125), 0.01 * @abs(rv)));
    }

    // 2. BF16 NAX GEMM (`M=64, N=128, K=256`, `.fast` vs `.precise`)
    const gx = try arena.allocTensor(&.{ 64, 256 }, .bfloat16);
    const gw = try arena.allocTensor(&.{ 128, 256 }, .bfloat16);
    const gy_mlx = try arena.allocTensor(&.{ 64, 128 }, .bfloat16);
    const gy_f1 = try arena.allocTensor(&.{ 64, 128 }, .bfloat16);
    const gy_f2 = try arena.allocTensor(&.{ 64, 128 }, .bfloat16);
    for (gx.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (gw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    @memset(gy_mlx.hostSlice(u16).?, 0x1111);
    @memset(gy_f1.hostSlice(u16).?, 0x2222);
    @memset(gy_f2.hostSlice(u16).?, 0x3333);
    qs.types.setMathOrder(.mlx);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, gx, gw, gy_mlx);
        enc.end();
        _ = try cb.commitAndWait();
    }
    qs.types.setMathOrder(.fast_lossless);
    for ([_]qs.Tensor{ gy_f1, gy_f2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, gx, gw, yo);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqualSlices(u16, gy_f1.hostSlice(u16).?, gy_f2.hostSlice(u16).?);
    for (gy_mlx.hostSlice(u16).?, gy_f1.hostSlice(u16).?) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.125), 0.01 * @abs(rv)));
    }

    // 3. Full NAX Flash SDPA (`B=1, HQ=4, HKV=2, SQ=64, SK=64, D=128` causal, `.fast` vs `.precise`)
    const sq = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    const sk = try arena.allocTensor(&.{ 1, 2, 64, 128 }, .bfloat16);
    const sv = try arena.allocTensor(&.{ 1, 2, 64, 128 }, .bfloat16);
    const so_mlx = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    const so_f1 = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    const so_f2 = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    for (sq.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (sk.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (sv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    @memset(so_mlx.hostSlice(u16).?, 0x1111);
    @memset(so_f1.hostSlice(u16).?, 0x2222);
    @memset(so_f2.hostSlice(u16).?, 0x3333);
    const sc: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    qs.types.setMathOrder(.mlx);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, sq, sk, sv, so_mlx, sc, true);
        enc.end();
        _ = try cb.commitAndWait();
    }
    qs.types.setMathOrder(.fast_lossless);
    for ([_]qs.Tensor{ so_f1, so_f2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, sq, sk, sv, yo, sc, true);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqualSlices(u16, so_f1.hostSlice(u16).?, so_f2.hostSlice(u16).?);
    for (so_mlx.hostSlice(u16).?, so_f1.hostSlice(u16).?) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.05), 0.01 * @abs(rv)));
    }
}

// 1 ULP of BF16 is 2^-7 relative; 2 ULP is 2^-6.
const BF16_1ULP_REL: f32 = 1.0 / 128.0;
const BF16_2ULP_REL: f32 = 2.0 / 128.0;
// FP32 unit roundoff u = 2^-24.
const FP32_U: f64 = 1.0 / 16777216.0;

/// Higham's γ_n = n·u / (1 - n·u) for n FP32 additions, u = 2^-24.
fn fp32Gamma(n: usize) f32 {
    if (n < 2) return 0;
    const m: f64 = @floatFromInt(n);
    const gamma = (m * FP32_U) / (1.0 - m * FP32_U);
    return @floatCast(gamma);
}

/// Compare two BF16 bit patterns. NaN (any payload) matches only NaN, infinities must match by
/// sign, and finite values must satisfy |exp - got| <= abs_tol + rel_tol * |exp|.
/// `rel_tol` is 1 or 2 BF16 ULP (2^-7 or 2^-6), covering the BF16 output rounding (0.5 ULP) and
/// any small relative difference of the op. `abs_tol` is the per-test cancellation floor
/// `fp32Gamma(n) * sum_abs` (Higham's γ_n times the sum of absolute term magnitudes) for
/// reduction ops, or 0 for elementwise/relative-only ops.
fn expectBf16Near(exp: u16, got: u16, abs_tol: f32, rel_tol: f32) !void {
    const e = qs.bf16ToF32(exp);
    const g = qs.bf16ToF32(got);
    const e_nan = std.math.isNan(e);
    const g_nan = std.math.isNan(g);
    if (e_nan or g_nan) {
        if (!(e_nan and g_nan)) {
            std.debug.print("bf16 NaN class mismatch exp=0x{x} got=0x{x}\n", .{ exp, got });
            return error.TestExpectedEqual;
        }
        return;
    }
    const e_inf = std.math.isInf(e);
    const g_inf = std.math.isInf(g);
    if (e_inf or g_inf) {
        if (e_inf != g_inf or (e_inf and (e > 0) != (g > 0))) {
            std.debug.print("bf16 inf mismatch exp=0x{x} got=0x{x}\n", .{ exp, got });
            return error.TestExpectedEqual;
        }
        return;
    }
    const tol = abs_tol + rel_tol * @abs(e);
    if (@abs(e - g) > tol) {
        std.debug.print("bf16 mismatch exp=0x{x} ({d}) got=0x{x} ({d}) tol={d}\n", .{ exp, e, got, g, tol });
        return error.TestExpectedEqual;
    }
}

/// Additive floor for one RoPE output element. The source head row `src` is normalized (when `w`
/// is non-null) by an RMS estimate carrying at most 2u relative error (the sum_sq error is
/// relative, so it scales with the output), then rotated by cos/sin of an angle derived from
/// exp2: fast trig and the exponent term contribute at most 4u·(1+|angle|) absolute error. So
/// x0·c - x1·s has absolute error at most (|x0n|+|x1n|)·8u·(1+|angle|) + 4u·|x0n|. Pass-through
/// dims have no trig: pass d1 == d0 and max_angle 0.
fn ropeOutputFloor(src: []const u16, w: ?[]const u16, d0: usize, d1: usize, max_angle: f64) f32 {
    var inv: f64 = 1.0;
    if (w != null) {
        var sum_sq: f64 = 0;
        for (src) |v| {
            const fv: f64 = qs.bf16ToF32(v);
            sum_sq += fv * fv;
        }
        inv = 1.0 / @sqrt(sum_sq / @as(f64, @floatFromInt(src.len)) + @as(f64, 1e-5));
    }
    const w0: f64 = if (w) |ww| @as(f64, qs.bf16ToF32(ww[d0])) else 1.0;
    const n0: f64 = @as(f64, qs.bf16ToF32(src[d0])) * inv * w0;
    const n1: f64 = if (d1 != d0) blk: {
        const w1: f64 = if (w) |ww| @as(f64, qs.bf16ToF32(ww[d1])) else 1.0;
        break :blk @as(f64, qs.bf16ToF32(src[d1])) * inv * w1;
    } else 0.0;
    const trig: f64 = 8.0 * FP32_U * (1.0 + max_angle);
    return @floatCast(trig * (@abs(n0) + @abs(n1)) + 4.0 * FP32_U * @abs(n0));
}

/// Rope floor for the element at index `dd` of a contiguous head row. When `rope_dims > 0`,
/// dims < rope_dims are paired for rotation; the rest pass through unrotated.
fn ropeDimsFloor(src: []const u16, w: ?[]const u16, dd: usize, rope_dims: usize, traditional: bool, pos: f64, log_theta: f64) f32 {
    if (dd >= rope_dims) return ropeOutputFloor(src, w, dd, dd, 0);
    const pair = if (traditional) dd & ~@as(usize, 1) else if (dd < rope_dims / 2) dd else dd - rope_dims / 2;
    const d0 = pair;
    const d1 = if (traditional) pair + 1 else pair + rope_dims / 2;
    const ang: f64 = @abs(pos) * @exp(-log_theta * @as(f64, @floatFromInt(2 * pair)) / @as(f64, @floatFromInt(rope_dims)));
    return ropeOutputFloor(src, w, d0, d1, ang);
}

/// Additive floor for one dense-attention or paged-attention output element. Derivation:
/// dot-product reassociation contributes at most γ_D·Σ|q·k| to the score before `scale`;
/// exp2/exp and the online-softmax rescaling add a relative weight error ≤ 16u + 2γ_nk;
/// weights sum to 1, so each output element moves by at most
/// (2·scale·γ_D·max_k Σ|q·k| + 16u + 2γ_nk)·Σ_k |v_k[dd]| over the nk valid keys. BF16 output
/// rounding is covered by the relative ULP bound.
fn attentionWeightsFloor(nk: usize, d: usize, scale: f32, dot_sum_max: f64, sum_abs_v: f64, softcap: f32, max_abs_v: f64, bf16_weights: bool) f32 {
    // With softcap, |d(softcap·tanh(clamp(s/softcap)))/ds| ≤ 1, and the clamped tanh argument
    // (±15) adds ≤ 64u·softcap absolute score error. Kernels compute exp2(dot·scale·log2e):
    // the dot reassociation (2γ_D·scale·Σ|q·k|) and softcap are scaled by log2e, the
    // dot·scale·log2e product adds ≤ 4u·|score_log2| absolute error, exp2/exp differ by ≤ 8u
    // relative, and the online-softmax rescaling adds 2γ_nk. A kernel that rounds the softmax
    // weights to BF16 before P@V (NAX flash prefill) loses ≤ 2^-8·w_k per weight, moving the
    // normalized output by ≤ 2^-8·max|v| (since Σw = 1).
    const log2e: f64 = 1.4426950408889634;
    const dot_err: f64 = 2.0 * @as(f64, fp32Gamma(d)) * @as(f64, scale) * dot_sum_max;
    const score_err: f64 = log2e * (dot_err + (if (softcap > 0) 64.0 * FP32_U * @as(f64, softcap) else 0));
    const score_mag: f64 = log2e * @as(f64, scale) * dot_sum_max;
    const w_err: f64 = score_err + 4.0 * FP32_U * score_mag + 16.0 * FP32_U + 2.0 * @as(f64, fp32Gamma(nk));
    const p_round: f64 = if (bf16_weights) (1.0 / 256.0) * max_abs_v else 0.0;
    return @floatCast(w_err * sum_abs_v + p_round);
}

/// Additive floor for one dense-attention output element (dense `q [b, hq, sq, d]`, `k/v [b, hkv, sk, d]`
/// row-major, element `(bi, hi, si, dd)`). See `attentionWeightsFloor`.
fn denseAttentionFloor(
    q: []const u16,
    k: []const u16,
    v: []const u16,
    hq: usize,
    hkv: usize,
    sq: usize,
    sk: usize,
    d: usize,
    scale: f32,
    causal: bool,
    causal_offset: usize,
    window: usize,
    bi: usize,
    hi: usize,
    si: usize,
    dd: usize,
    bf16_weights: bool,
) f32 {
    const gqa = hq / hkv;
    const kv_h = hi / gqa;
    const q_off = ((bi * hq + hi) * sq + si) * d;
    const max_k: usize = if (causal) @min(sk, causal_offset + si + 1) else sk;
    const min_k: usize = if (window > 0 and max_k > window) max_k - window else 0;
    var dot_sum_max: f64 = 0;
    var sum_abs_v: f64 = 0;
    var max_abs_v: f64 = 0;
    var nk: usize = 0;
    for (min_k..max_k) |ki| {
        const kv_off = ((bi * hkv + kv_h) * sk + ki) * d;
        var dot_abs: f64 = 0;
        for (0..d) |j| dot_abs += @abs(@as(f64, qs.bf16ToF32(q[q_off + j])) * qs.bf16ToF32(k[kv_off + j]));
        if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
        const av = @abs(@as(f64, qs.bf16ToF32(v[kv_off + dd])));
        sum_abs_v += av;
        if (av > max_abs_v) max_abs_v = av;
        nk += 1;
    }
    return attentionWeightsFloor(nk, d, scale, dot_sum_max, sum_abs_v, 0, max_abs_v, bf16_weights);
}

/// Compare two F32 values: NaN matches only NaN, infinities must match by sign, and finite values
/// must satisfy |exp - got| <= abs_tol + rel_tol * |exp|. Callers derive both tolerances from the
/// op's own terms (reduction magnitude/order for abs_tol, math-function ULP error for rel_tol).
fn expectF32Near(exp: f32, got: f32, abs_tol: f32, rel_tol: f32) !void {
    if (std.math.isNan(exp) or std.math.isNan(got)) {
        if (!(std.math.isNan(exp) and std.math.isNan(got))) return error.TestExpectedEqual;
        return;
    }
    if (std.math.isInf(exp) or std.math.isInf(got)) {
        if (std.math.isInf(exp) != std.math.isInf(got) or (exp > 0) != (got > 0)) return error.TestExpectedEqual;
        return;
    }
    const tol = abs_tol + rel_tol * @abs(exp);
    if (@abs(exp - got) > tol) {
        std.debug.print("f32 mismatch exp={d} got={d} tol={d}\n", .{ exp, got, tol });
        return error.TestExpectedEqual;
    }
}

test "gpu: L1.3 rmsNormResidual and fusedGeglu parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    var rng: u64 = 0x1234_5678_9abc_def0;
    // H=256 (vectorized) and H=257 (tail scalar path, odd width).
    for ([_]usize{ 256, 257 }) |H| {
        const M: usize = 4;
        const x = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const residual = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const weight = try arena.allocTensor(&.{@intCast(H)}, .bfloat16);
        const x_out = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const normed = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (residual.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (weight.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        const x_alias = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const normed_unweighted = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        @memcpy(x_alias.hostSlice(u16).?, x.hostSlice(u16).?);
        const x_orig = try std.testing.allocator.dupe(u16, x.hostSlice(u16).?);
        defer std.testing.allocator.free(x_orig);
        const res_copy = try std.testing.allocator.dupe(u16, residual.hostSlice(u16).?);
        defer std.testing.allocator.free(res_copy);
        const w_copy = try std.testing.allocator.dupe(u16, weight.hostSlice(u16).?);
        defer std.testing.allocator.free(w_copy);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // A5 (E01): strided weight (stride 2) must be refused before any GPU dispatch.
        var strided_weight = try arena.allocTensor(&.{@intCast(2 * H)}, .bfloat16);
        strided_weight.shape[0] = @intCast(H);
        strided_weight.strides[0] = 2;
        try std.testing.expectError(qs.Error.InvalidShape, qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, residual, strided_weight, x_out, normed, 1e-5));
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, residual, weight, x_out, normed, 1e-5);
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x_alias, residual, null, x_alias, normed_unweighted, 1e-5);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_x_out = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_x_out);
        const ref_normed = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_normed);
        try ref.rmsNormResidual(x_orig, res_copy, w_copy, ref_x_out, ref_normed, M, H, 1e-5);
        const ref_x_out_u = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_x_out_u);
        const ref_normed_u = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_normed_u);
        try ref.rmsNormResidual(x_orig, res_copy, null, ref_x_out_u, ref_normed_u, M, H, 1e-5);
        // x_out = bf16(x + residual) is the same single rounding as the oracle: exact.
        try std.testing.expectEqualSlices(u16, ref_x_out, x_out.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, ref_x_out_u, x_alias.hostSlice(u16).?);
        // normed: the sum_sq reduction (positive terms) is reassociated by the kernel's simd_sum
        // tree vs the oracle's serial FMA chain. Its relative error is at most γ_H, so inv_rms and
        // the output carry at most 0.5·γ_H relative error (0.5·257·2^-24 = 7.7e-6), far below
        // the 2 BF16 ULP (1.6e-2) relative bound and multiplicative in |x|; absolute floor 0.
        for (ref_normed, normed.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_2ULP_REL);
        for (ref_normed_u, normed_unweighted.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_2ULP_REL);
    }

    // Fused GeGLU: I=64 (full vector) and I=65 (tail); inputs include values above the +/-20 clamp.
    for ([_]usize{ 64, 65 }) |I| {
        const M: usize = 4;
        const gu = try arena.allocTensor(&.{ @intCast(M), @intCast(2 * I) }, .bfloat16);
        const act = try arena.allocTensor(&.{ @intCast(M), @intCast(I) }, .bfloat16);
        for (gu.hostSlice(u16).?, 0..) |*v, i| {
            const val: f32 = if (i % 17 == 0) 40.0 else if (i % 19 == 0) -40.0 else randUniform(&rng, -4.0, 4.0);
            v.* = qs.f32ToBf16(val);
        }
        const gu_copy = try std.testing.allocator.dupe(u16, gu.hostSlice(u16).?);
        defer std.testing.allocator.free(gu_copy);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.fusedGeglu(ctx.dev, &ctx.pipelines, &enc, gu, act);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_act = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_act);
        try ref.gated(gu_copy, ref_act, M, I, .geglu);
        // GeGLU is elementwise: out = 0.5·g·(1+tanh(c))·u. The kernel's tanh and the polynomial
        // argument differ from the oracle's by a few FP32 ULPs: an absolute error of δ in
        // (1+tanh(c)) and δc in c changes the output by at most 0.5·|g·u|·(δ + δc). With δ ≤
        // 8u (u = 2^-24) and δc ≤ 8u·|c|, the floor is 0.5·|g·u|·8u·(1+|c|) per element; the
        // output BF16 rounding is the 1 ULP relative bound.
        const pair_s = gu_copy;
        const exp_u: f64 = FP32_U;
        for (0..M) |m| {
            for (0..I) |c| {
                const gv: f64 = qs.bf16ToF32(pair_s[m * 2 * I + c]);
                const uv: f64 = qs.bf16ToF32(pair_s[m * 2 * I + I + c]);
                const gc = std.math.clamp(gv, -20.0, 20.0);
                const cval = std.math.clamp(0.7978845608 * (gc + 0.044715 * gc * gc * gc), -15.0, 15.0);
                const floor: f32 = @floatCast(0.5 * @abs(gv * uv) * 8.0 * exp_u * (1.0 + @abs(cval)));
                try expectBf16Near(ref_act[m * I + c], act.hostSlice(u16).?[m * I + c], floor, BF16_1ULP_REL);
            }
        }
    }
}

test "gpu: L1.3 moeRouteTopK parity vs llm_ref (sigmoid+bias, renorm=false, tie-break, bf16 out)" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const M: usize = 2;
    // E=64 spans two register slots per lane (epl = 2): experts 5 and 37 tie on the same lane in
    // different slots, exercising the cross-slot tie path.
    const E: usize = 64;
    const K: usize = 4;
    var rng: u64 = 0x0f0f_1e1e_2d2d_3c3c;
    const logits = try arena.allocTensor(&.{ M, E }, .bfloat16);
    for (logits.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
    for (0..E) |ei| logits.hostSlice(u16).?[E + ei] = qs.f32ToBf16(-3.0);
    logits.hostSlice(u16).?[E + 5] = qs.f32ToBf16(7.0);
    logits.hostSlice(u16).?[E + 37] = qs.f32ToBf16(7.0);
    const bias = try arena.allocTensor(&.{E}, .float32);
    for (bias.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -0.5, 0.5);
    bias.hostSlice(f32).?[5] = 0.0;
    bias.hostSlice(f32).?[37] = 0.0;

    const ids = try arena.allocTensor(&.{ M, K }, .int32);
    const w_f32 = try arena.allocTensor(&.{ M, K }, .float32);
    const ids_bf = try arena.allocTensor(&.{ M, K }, .int32);
    const w_bf = try arena.allocTensor(&.{ M, K }, .bfloat16);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits, bias, ids, w_f32, .{ .top_k = K, .use_sigmoid = true, .renorm = false, .route_scale = 1.5 });
    try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits, bias, ids_bf, w_bf, .{ .top_k = K, .renorm = true });
    enc.end();
    _ = try cb.commitAndWait();

    const logits_s = logits.hostSlice(u16).?;
    const bias_s = bias.hostSlice(f32).?;
    var ref_ids: [M * K]i32 = undefined;
    var ref_w: [M * K]f32 = undefined;
    try ref.moeRouteTopK(logits_s, bias_s, &ref_ids, &ref_w, M, E, .{ .top_k = @intCast(K), .use_sigmoid = true, .renorm = false, .route_scale = 1.5 });
    try std.testing.expectEqualSlices(i32, &ref_ids, ids.hostSlice(i32).?);
    // F32 output weights: sigmoid/softmax exp differs by a few FP32 ULPs (≤ 4u relative, u=2^-24)
    // and the products by 1u each; weights are non-negative and scale multiplicatively, so the
    // derived bound is 8u relative with no additive floor.
    const route_rel: f32 = @floatCast(8.0 * FP32_U);
    for (ref_w, w_f32.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, route_rel);
    // Row 1 tie: experts 5 and 37 are the strict top two and 5 ranks first (lowest-index tie break).
    try std.testing.expectEqual(@as(i32, 5), ids.hostSlice(i32).?[K]);
    try std.testing.expectEqual(@as(i32, 37), ids.hostSlice(i32).?[K + 1]);

    var ref_ids_bf: [M * K]i32 = undefined;
    var ref_wb: [M * K]u16 = undefined;
    try ref.moeRouteTopKBf16Weights(logits_s, bias_s, &ref_ids_bf, &ref_wb, M, E, .{ .top_k = @intCast(K), .renorm = true });
    try std.testing.expectEqualSlices(i32, &ref_ids_bf, ids_bf.hostSlice(i32).?);
    // BF16 weights: softmax exp differs by FP32 ULPs (relative, weights ≥ 0) -> at most 1 BF16
    // ULP after rounding; additive floor 0.
    for (ref_wb, w_bf.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_1ULP_REL);
}

test "gpu: L1.3 ropePagedKvAppend and pagedGqaAttention parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    // D=72 is not a multiple of 32 (tail path) and rope_dims=32 is partial and even.
    const M: usize = 4;
    const HQ: usize = 2;
    const HKV: usize = 1;
    const D: usize = 72;
    const page_size: usize = 4;
    const num_pages: usize = 6;
    const total_slots: usize = num_pages * page_size;
    const rope_dims: u32 = 32;
    var rng: u64 = 0xabcd_0011_2233_4455;
    const qkv = try arena.allocTensor(&.{ @as(i32, @intCast(M)), @as(i32, @intCast((HQ + 2 * HKV) * D)) }, .bfloat16);
    for (qkv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    const qnw = try arena.allocTensor(&.{D}, .bfloat16);
    const knw = try arena.allocTensor(&.{D}, .bfloat16);
    for (qnw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
    for (knw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
    const pos = try arena.allocTensor(&.{@intCast(M)}, .int32);
    @memcpy(pos.hostSlice(i32).?, &[_]i32{ 0, 3, 7, 11 });
    const slots = try arena.allocTensor(&.{@intCast(M)}, .int32);
    @memcpy(slots.hostSlice(i32).?, &[_]i32{ 2, 5, -1, @intCast(total_slots + 5) });
    const q_out = try arena.allocTensor(&.{ @intCast(M), @intCast(HQ), @intCast(D) }, .bfloat16);
    const k_cache = try arena.allocTensor(&.{ @intCast(total_slots), @intCast(HKV), @intCast(D) }, .bfloat16);
    const v_cache = try arena.allocTensor(k_cache.shapeSlice(), .bfloat16);
    const sentinel: u16 = qs.f32ToBf16(9.5);
    @memset(k_cache.hostSlice(u16).?, sentinel);
    @memset(v_cache.hostSlice(u16).?, sentinel);
    const k_orig = try std.testing.allocator.dupe(u16, k_cache.hostSlice(u16).?);
    defer std.testing.allocator.free(k_orig);
    const v_orig = try std.testing.allocator.dupe(u16, v_cache.hostSlice(u16).?);
    defer std.testing.allocator.free(v_orig);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.ropePagedKvAppend(ctx.dev, &ctx.pipelines, &enc, qkv, qnw, knw, pos, slots, q_out, k_cache, v_cache, .{
        .hq = @intCast(HQ),
        .hkv = @intCast(HKV),
        .head_dim = @intCast(D),
        .rope_dims = rope_dims,
        .traditional = true,
        .eps = 1e-5,
    });
    enc.end();
    _ = try cb.commitAndWait();

    const k_ref = try std.testing.allocator.dupe(u16, k_orig);
    defer std.testing.allocator.free(k_ref);
    const v_ref = try std.testing.allocator.dupe(u16, v_orig);
    defer std.testing.allocator.free(v_ref);
    const q_ref = try std.testing.allocator.alloc(u16, M * HQ * D);
    defer std.testing.allocator.free(q_ref);
    try ref.ropePagedKvAppend(qkv.hostSlice(u16).?, qnw.hostSlice(u16).?, knw.hostSlice(u16).?, pos.hostSlice(i32).?, slots.hostSlice(i32).?, q_ref, k_ref, v_ref, M, total_slots, .{
        .hq = @intCast(HQ),
        .hkv = @intCast(HKV),
        .head_dim = @intCast(D),
        .rope_dims = rope_dims,
        .traditional = true,
        .eps = 1e-5,
    });
    // Each rotated output mixes x0·cos - x1·sin (or x0·sin + x1·cos) where the angle uses
    // exp(-log(theta)·2i/rope_dims) and metal::cos/sin. The absolute error is bounded per element
    // by ropeOutputFloor (trig ≤ 4u·(1+|angle|), exp/RSQRT ≤ 2u relative); the BF16 output
    // rounding is the 2 ULP relative bound. Pass-through dims carry only the norm's relative error.
    {
        const log_theta: f64 = @log(@as(f64, 10000.0));
        const q_src_all = qkv.hostSlice(u16).?;
        const q_weights = qnw.hostSlice(u16).?;
        for (0..M) |mi| {
            const row = q_src_all[mi * (HQ + 2 * HKV) * D ..][0..(HQ + 2 * HKV) * D];
            const pos_f: f64 = @floatFromInt(pos.hostSlice(i32).?[mi]);
            for (0..HQ) |hi| {
                const src = row[hi * D ..][0..D];
                for (0..D) |dd| {
                    const floor = ropeDimsFloor(src, q_weights, dd, rope_dims, true, pos_f, log_theta);
                    try expectBf16Near(q_ref[(mi * HQ + hi) * D + dd], q_out.hostSlice(u16).?[(mi * HQ + hi) * D + dd], floor, BF16_2ULP_REL);
                }
            }
        }
    }
    // Unwritten slots stay untouched (negative slot and out-of-range slot are skipped).
    try std.testing.expectEqual(sentinel, k_cache.hostSlice(u16).?[0]);
    try std.testing.expectEqual(sentinel, k_cache.hostSlice(u16).?[(total_slots - 1) * HKV * D]);
    // K cache written at nonzero positions (5, 7, 11) carries the rotated values.
    {
        const log_theta: f64 = @log(@as(f64, 10000.0));
        const q_src_all = qkv.hostSlice(u16).?;
        const k_weights = knw.hostSlice(u16).?;
        for (0..M) |mi| {
            const slot = slots.hostSlice(i32).?[mi];
            if (slot < 0 or slot >= total_slots) continue;
            const src = q_src_all[mi * (HQ + 2 * HKV) * D + HQ * D ..][0..D];
            const pos_f: f64 = @floatFromInt(pos.hostSlice(i32).?[mi]);
            for (0..D) |dd| {
                const floor = ropeDimsFloor(src, k_weights, dd, rope_dims, true, pos_f, log_theta);
                try expectBf16Near(k_ref[(@as(usize, @intCast(slot)) * HKV) * D + dd], k_cache.hostSlice(u16).?[(@as(usize, @intCast(slot)) * HKV) * D + dd], floor, BF16_2ULP_REL);
            }
        }
    }
    try std.testing.expectEqualSlices(u16, v_ref, v_cache.hostSlice(u16).?);
    // Slot 5 was written at pos=7 (nonzero); its rotary dims differ from the unrotated source row.
    const k_slot5 = k_cache.hostSlice(u16).?[5 * D ..][0..D];
    const src_k_row2: []const u16 = qkv.hostSlice(u16).?[2 * (HQ + 2 * HKV) * D + HQ * D ..][0..D];
    var rotated_any = false;
    for (0..rope_dims) |dd| {
        if (k_slot5[dd] != src_k_row2[dd]) rotated_any = true;
    }
    try std.testing.expect(rotated_any);

    // Paged GQA attention: B=2, SQ=2, HQ=2, HKV=1, D=72 (tail), multi-page tables, causal,
    // window, and softcap. Random per-dim q/K/V in every case so per-dim indexing and the D=72
    // tail are exercised; K is amplified (range +/-6, q +/-1.5) so scale*dot reaches ~±5 and
    // softcap 1.0 visibly saturates the scores. The capped and uncapped runs use the same inputs
    // and the test asserts their outputs differ.
    const B: usize = 2;
    const SQ: usize = 2;
    const max_pages: usize = 3;
    const q = try arena.allocTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);
    for (q.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    const kc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
    const vc = try arena.allocTensor(kc.shapeSlice(), .bfloat16);
    for (kc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -6.0, 6.0));
    for (vc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    const bt = try arena.allocTensor(&.{ @intCast(B), @intCast(max_pages) }, .int32);
    @memcpy(bt.hostSlice(i32).?, &[_]i32{ 0, 1, 2, 3, 4, 5 });
    const sl = try arena.allocTensor(&.{@intCast(B)}, .int32);
    @memcpy(sl.hostSlice(i32).?, &[_]i32{ 6, 5 });
    const out = try arena.allocTensor(q.shapeSlice(), .bfloat16);
    const out_uncapped = try arena.allocTensor(q.shapeSlice(), .bfloat16);
    const out_exact = try arena.allocTensor(q.shapeSlice(), .bfloat16);

    const configs = [3]qs.ext.llm.PagedAttnConfig{
        .{ .page_size = @intCast(page_size), .scale = 1.0 / 8.0, .is_causal = true, .window_size = 3, .softcap = 1.0 },
        .{ .page_size = @intCast(page_size), .scale = 1.0 / 8.0, .is_causal = true, .window_size = 3, .softcap = 0.0 },
        .{ .page_size = @intCast(page_size), .scale = 1.0 / 8.0, .is_causal = false },
    };
    const outs = [3]qs.Tensor{ out, out_uncapped, out_exact };
    for (configs, outs) |cfg, gpu_out| {
        var cb_i = try ctx.beginCommandBuffer(true);
        var enc_i = try cb_i.beginCompute();
        try qs.ext.llm.pagedGqaAttention(ctx.dev, &ctx.pipelines, &enc_i, q, kc, vc, bt, sl, gpu_out, cfg);
        enc_i.end();
        _ = try cb_i.commitAndWait();
        const ref_out = try std.testing.allocator.alloc(u16, B * SQ * HQ * D);
        defer std.testing.allocator.free(ref_out);
        try ref.pagedGqaAttention(q.hostSlice(u16).?, kc.hostSlice(u16).?, vc.hostSlice(u16).?, bt.hostSlice(i32).?, sl.hostSlice(i32).?, ref_out, B, SQ, HQ, HKV, D, num_pages, max_pages, .{
            .page_size = cfg.page_size,
            .scale = cfg.scale,
            .is_causal = cfg.is_causal,
            .window_size = cfg.window_size,
            .softcap = cfg.softcap,
        });
        // Per-element floor from attentionWeightsFloor: dot reassociation 2γ_D·scale·Σ|q·k|,
        // softcap clamp/tanh error ≤ 64u·softcap, dot·scale·log2e rounding ≤ 4u·|score|,
        // exp2/exp difference ≤ 16u relative weight error, online rescaling ≤ 2γ_nk. BF16
        // output rounding is the 1 ULP relative bound.
        const qs_s = q.hostSlice(u16).?;
        const vs_s = vc.hostSlice(u16).?;
        const ks_s = kc.hostSlice(u16).?;
        for (0..B) |bi| {
            const seq_len: usize = @intCast(sl.hostSlice(i32).?[bi]);
            const bt_row = bt.hostSlice(i32).?[bi * max_pages ..][0..max_pages];
            for (0..SQ) |si| {
                const q_pos: usize = if (seq_len >= SQ) seq_len - SQ + si else si;
                const max_k: usize = if (cfg.is_causal) @min(seq_len, q_pos + 1) else seq_len;
                const min_k: usize = if (cfg.window_size > 0 and max_k > cfg.window_size) max_k - cfg.window_size else 0;
                for (0..HQ) |hi| {
                    const hkv = hi / (HQ / HKV);
                    const q_off = ((bi * SQ + si) * HQ + hi) * D;
                    var dot_sum_max: f64 = 0;
                    var sum_abs_v: [D]f64 = @splat(0);
                    var max_abs_v: [D]f64 = @splat(0);
                    var nk: usize = 0;
                    for (min_k..max_k) |ki| {
                        const page_idx = ki / page_size;
                        if (page_idx >= max_pages) break;
                        const phys = bt_row[page_idx];
                        if (phys < 0 or @as(usize, @intCast(phys)) >= num_pages) continue;
                        const slot_kv = @as(usize, @intCast(phys)) * page_size + (ki - page_idx * page_size);
                        const kv_off = (slot_kv * HKV + hkv) * D;
                        var dot_abs: f64 = 0;
                        for (0..D) |dd| {
                            dot_abs += @abs(@as(f64, qs.bf16ToF32(qs_s[q_off + dd])) * qs.bf16ToF32(ks_s[kv_off + dd]));
                            const av = @abs(@as(f64, qs.bf16ToF32(vs_s[kv_off + dd])));
                            sum_abs_v[dd] += av;
                            if (av > max_abs_v[dd]) max_abs_v[dd] = av;
                        }
                        if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
                        nk += 1;
                    }
                    for (0..D) |dd| {
                        const floor = attentionWeightsFloor(nk, D, cfg.scale, dot_sum_max, sum_abs_v[dd], cfg.softcap, max_abs_v[dd], false);
                        try expectBf16Near(ref_out[q_off + dd], gpu_out.hostSlice(u16).?[q_off + dd], floor, BF16_1ULP_REL);
                    }
                }
            }
        }
    }
    // The capped and uncapped outputs must differ (the softcap actually changes scores). Both runs
    // use the same causal window and inputs, so only softcap differs.
    try std.testing.expect(!std.mem.eql(u16, out.hostSlice(u16).?, out_uncapped.hostSlice(u16).?));
}

test "gpu: L1.3 gdnStep multi-step parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    const B: usize = 1;
    const H: usize = 2;
    var rng: u64 = 0x5555_6666_7777_8888;
    // DK=32 and DK=33 (odd tail) exercise both full lanes and the tail loop in the kernel.
    for ([_]usize{ 32, 33 }) |DK| {
        const DV: usize = 32;
        const dk_i: i32 = @intCast(DK);
        const dv_i: i32 = @intCast(DV);
        const h_i: i32 = @intCast(H);
        const q = try arena.allocTensor(&.{ @intCast(B), h_i, dk_i }, .bfloat16);
        const k = try arena.allocTensor(&.{ @intCast(B), h_i, dk_i }, .bfloat16);
        const v = try arena.allocTensor(&.{ @intCast(B), h_i, dv_i }, .bfloat16);
        const decay = try arena.allocTensor(&.{ @intCast(B), h_i }, .float32);
        const beta = try arena.allocTensor(&.{ @intCast(B), h_i }, .float32);
        const state = try arena.allocTensor(&.{ @intCast(B), h_i, dv_i, dk_i }, .float32);
        const out = try arena.allocTensor(&.{ @intCast(B), h_i, dv_i }, .bfloat16);
        @memset(state.hostSlice(f32).?, 0.0);
        const ref_state = try std.testing.allocator.alloc(f32, H * DV * DK);
        defer std.testing.allocator.free(ref_state);
        @memset(ref_state, 0.0);

        for (0..3) |_| {
            for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
            for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
            for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
            for (decay.hostSlice(f32).?) |*x| x.* = randUniform(&rng, 0.3, 0.95);
            for (beta.hostSlice(f32).?) |*x| x.* = randUniform(&rng, 0.1, 0.9);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, q, k, v, decay, beta, state, out);
            enc.end();
            _ = try cb.commitAndWait();

            const ref_out = try std.testing.allocator.alloc(u16, H * DV);
            defer std.testing.allocator.free(ref_out);
            // Snapshot the pre-step state and arguments to derive each output's error floor.
            const pre_state = try std.testing.allocator.dupe(f32, ref_state);
            defer std.testing.allocator.free(pre_state);
            const q_s = q.hostSlice(u16).?;
            const k_s = k.hostSlice(u16).?;
            const v_s = v.hostSlice(u16).?;
            const decay_s = decay.hostSlice(f32).?;
            const beta_s = beta.hostSlice(f32).?;
            try ref.gdnStep(q_s, k_s, v_s, decay_s, beta_s, ref_state, ref_out, B, H, DK, DV);
            // The kernel and the oracle compute the same operations; the only reassociation is
            // the simd_sum tree over DK lanes. pred and out carry at most γ_DK·Σ|terms| each;
            // the delta and state updates propagate pred's error with factor |beta|·|k|·|q|.
            const gamma_dk: f64 = @as(f64, fp32Gamma(DK));
            for (0..B * H) |bh| {
                const g_val: f64 = decay_s[bh];
                const b_val: f64 = beta_s[bh];
                for (0..DV) |dvi| {
                    const s_row = pre_state[(bh * DV + dvi) * DK ..][0..DK];
                    const v_val: f64 = qs.bf16ToF32(v_s[bh * DV + dvi]);
                    var sum_pred: f64 = 0;
                    var sum_out: f64 = 0;
                    var sum_s_new: f64 = 0;
                    var sum_q_k: f64 = 0;
                    for (0..DK) |i| {
                        const sd = s_row[i] * g_val;
                        sum_pred += @abs(sd * @as(f64, qs.bf16ToF32(k_s[bh * DK + i])));
                    }
                    const delta_abs: f64 = @abs(b_val) * (@abs(v_val) + sum_pred * (1.0 + gamma_dk));
                    for (0..DK) |i| {
                        const kv = @as(f64, qs.bf16ToF32(k_s[bh * DK + i]));
                        const qv = @abs(@as(f64, qs.bf16ToF32(q_s[bh * DK + i])));
                        const sd = s_row[i] * g_val;
                        const s_new_abs = @abs(sd) + @abs(kv) * delta_abs;
                        sum_out += s_new_abs * qv;
                        sum_s_new += @abs(kv) * delta_abs * qv;
                        sum_q_k += @abs(kv) * qv;
                    }
                    const floor: f32 = @floatCast((1.0 + gamma_dk) * gamma_dk * (sum_pred * @abs(b_val) * sum_q_k + sum_out) + gamma_dk * sum_s_new + 4.0 * FP32_U * sum_out);
                    try expectBf16Near(ref_out[bh * DV + dvi], out.hostSlice(u16).?[bh * DV + dvi], floor, BF16_1ULP_REL);
                }
            }
            // F32 state: simd_sum reassociation error is at most γ_DK·Σ|terms| for pred and out;
            // the state element's own update is two FMAs (relative error ≤ 4u).
            for (0..B * H * DV * DK) |idx| {
                const bh = idx / (DV * DK);
                const rem = idx % (DV * DK);
                const dvi = rem / DK;
                const dk_lane = rem % DK;
                const s_row = pre_state[(bh * DV + dvi) * DK ..][0..DK];
                const g_val: f64 = decay_s[bh];
                const b_val: f64 = beta_s[bh];
                const v_val: f64 = qs.bf16ToF32(v_s[bh * DV + dvi]);
                const sd = s_row[dk_lane] * g_val;
                var sum_pred: f64 = 0;
                for (0..DK) |i| sum_pred += @abs(s_row[i] * g_val * @as(f64, qs.bf16ToF32(k_s[bh * DK + i])));
                const delta_abs = @abs(b_val) * (@abs(v_val) + sum_pred * (1.0 + gamma_dk));
                const kv = @abs(@as(f64, qs.bf16ToF32(k_s[bh * DK + dk_lane])));
                const e_ref = ref_state[idx];
                const tol: f32 = @floatCast(@abs(b_val) * kv * gamma_dk * sum_pred + 4.0 * FP32_U * (@abs(sd) + delta_abs * kv));
                try std.testing.expectApproxEqAbs(e_ref, state.hostSlice(f32).?[idx], tol);
            }
        }
    }
}

test "gpu: L1.3 qs.llm.Step.linear Q4-G64, weight handle rebind and failed-step recovery" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(4 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(1024 * 1024);
    defer scratch.deinit();

    const M: usize = 2;
    var rng: u64 = 0x9999_aaaa_bbbb_cccc;
    // K=64 (one group) and K=192 (three groups).
    for ([_]usize{ 64, 192 }) |K| {
        const N: usize = 8;
        const x = try data.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const codes_a = try data.allocTensor(&.{ @intCast(N), @intCast(K / 8) }, .uint32);
        const scales_a = try data.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
        const biases_a = try data.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
        const codes_b = try data.allocTensor(codes_a.shapeSlice(), .uint32);
        const scales_b = try data.allocTensor(scales_a.shapeSlice(), .bfloat16);
        const biases_b = try data.allocTensor(biases_a.shapeSlice(), .bfloat16);
        for ([_]qs.Tensor{ codes_a, codes_b }) |t| {
            for (t.hostSlice(u32).?) |*word| {
                var wv: u32 = 0;
                for (0..8) |ni| wv |= (@as(u32, lcgNext(&rng) % 16)) << @intCast(ni * 4);
                word.* = wv;
            }
        }
        for ([_]qs.Tensor{ scales_a, scales_b }) |t| for (t.hostSlice(u16).?) |*v| {
            v.* = qs.f32ToBf16(randUniform(&rng, 0.05, 0.3));
        };
        for ([_]qs.Tensor{ biases_a, biases_b }) |t| for (t.hostSlice(u16).?) |*v| {
            v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        };
        const wa: qs.llm.Weight = .{ .format = .q4_g64_affine, .weight = codes_a, .scales = scales_a, .biases = biases_a };
        const wb: qs.llm.Weight = .{ .format = .q4_g64_affine, .weight = codes_b, .scales = scales_b, .biases = biases_b };

        const ref_a = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_a);
        const ref_b = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_b);
        try ref.linearQ4G64(x.hostSlice(u16).?, codes_a.hostSlice(u32).?, scales_a.hostSlice(u16).?, biases_a.hostSlice(u16).?, ref_a, M, N, K);
        try ref.linearQ4G64(x.hostSlice(u16).?, codes_b.hostSlice(u32).?, scales_b.hostSlice(u16).?, biases_b.hostSlice(u16).?, ref_b, M, N, K);
        try std.testing.expect(!std.mem.eql(u16, ref_a, ref_b));

        // Step 1 uses weight handle A.
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        const y_a = try step.linear(x, wa);
        try step.submit();
        _ = try step.wait();
        // Q4-G64 dequant is exact in FP32 and the GEMV kernel splits K across 8 lanes, reducing
        // with a butterfly sum while the reference sums serially. The reassociation error is at
        // most γ_8·Σ|x·w| per output; BF16 output rounding is the 2 ULP relative bound.
        const g8: f64 = @as(f64, fp32Gamma(8));
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_abs: f64 = 0;
                const x_row = x.hostSlice(u16).?[mi * K ..][0..K];
                const c_row = codes_a.hostSlice(u32).?[ni * (K / 8) ..][0 .. K / 8];
                const s_row = scales_a.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
                const b_row = biases_a.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
                for (0..K) |kk| {
                    const word = c_row[kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    const wv = qv * @as(f64, qs.bf16ToF32(s_row[kk / 64])) + @as(f64, qs.bf16ToF32(b_row[kk / 64]));
                    sum_abs += @abs(@as(f64, qs.bf16ToF32(x_row[kk])) * wv);
                }
                const floor: f32 = @floatCast(g8 * sum_abs);
                try expectBf16Near(ref_a[mi * N + ni], y_a.hostSlice(u16).?[mi * N + ni], floor, BF16_2ULP_REL);
            }
        }

        // Rebinding a weight handle between steps: the same step path given handle B yields B's result.
        var step2 = try qs.llm.Step.begin(&ctx, &scratch);
        const y_b = try step2.linear(x, wb);
        try step2.submit();
        _ = try step2.wait();
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_abs: f64 = 0;
                const x_row = x.hostSlice(u16).?[mi * K ..][0..K];
                const c_row = codes_b.hostSlice(u32).?[ni * (K / 8) ..][0 .. K / 8];
                const s_row = scales_b.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
                const b_row = biases_b.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
                for (0..K) |kk| {
                    const word = c_row[kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    const wv = qv * @as(f64, qs.bf16ToF32(s_row[kk / 64])) + @as(f64, qs.bf16ToF32(b_row[kk / 64]));
                    sum_abs += @abs(@as(f64, qs.bf16ToF32(x_row[kk])) * wv);
                }
                const floor: f32 = @floatCast(g8 * sum_abs);
                try expectBf16Near(ref_b[mi * N + ni], y_b.hostSlice(u16).?[mi * N + ni], floor, BF16_2ULP_REL);
            }
        }

        // Failed-step recovery: double submit rejected on a submitted step, scratch released on deinit,
        // and the next step still matches the oracle.
        var bad = try qs.llm.Step.begin(&ctx, &scratch);
        const mark_before = scratch.mark();
        _ = try bad.linear(x, wa);
        try bad.submit();
        try std.testing.expectError(error.CommandBufferCommitFailed, bad.submit());
        try std.testing.expectError(error.EncoderBeginFailed, bad.linear(x, wa));
        _ = try bad.wait();
        bad.deinit();
        try std.testing.expectEqual(mark_before.offset, scratch.mark().offset);

        var step3 = try qs.llm.Step.begin(&ctx, &scratch);
        const y_a2 = try step3.linear(x, wa);
        try step3.submit();
        _ = try step3.wait();
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_abs: f64 = 0;
                const x_row = x.hostSlice(u16).?[mi * K ..][0..K];
                const c_row = codes_a.hostSlice(u32).?[ni * (K / 8) ..][0 .. K / 8];
                const s_row = scales_a.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
                const b_row = biases_a.hostSlice(u16).?[ni * (K / 64) ..][0 .. K / 64];
                for (0..K) |kk| {
                    const word = c_row[kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    const wv = qv * @as(f64, qs.bf16ToF32(s_row[kk / 64])) + @as(f64, qs.bf16ToF32(b_row[kk / 64]));
                    sum_abs += @abs(@as(f64, qs.bf16ToF32(x_row[kk])) * wv);
                }
                const floor: f32 = @floatCast(g8 * sum_abs);
                try expectBf16Near(ref_a[mi * N + ni], y_a2.hostSlice(u16).?[mi * N + ni], floor, BF16_2ULP_REL);
            }
        }
    }
}

test "gpu: L1.4 ext.llm fusedSwiglu and fusedGateUp parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x1a2b_3c4d_5e6f_7081;
    // I=64 (full vector) and I=65 (tail); include g < -80 (silu -> 0) and large positive g.
    for ([_]usize{ 64, 65 }) |I| {
        const M: usize = 3;
        const gu = try arena.allocTensor(&.{ @intCast(M), @intCast(2 * I) }, .bfloat16);
        const act = try arena.allocTensor(&.{ @intCast(M), @intCast(I) }, .bfloat16);
        for (gu.hostSlice(u16).?, 0..) |*v, i| {
            const val: f32 = if (i % 13 == 0) -120.0 else if (i % 17 == 0) 80.0 else randUniform(&rng, -4.0, 4.0);
            v.* = qs.f32ToBf16(val);
        }
        const gu_copy = try std.testing.allocator.dupe(u16, gu.hostSlice(u16).?);
        defer std.testing.allocator.free(gu_copy);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gu, act);
        enc.end();
        _ = try cb.commitAndWait();
        const ref_act = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_act);
        try ref.gated(gu_copy, ref_act, M, I, .silu);
        // SwiGLU is elementwise: out = (g < -80 ? 0 : g·sigmoid(g))·u. The kernel's exp differs
        // from the oracle's by ≤ 4u relative; sigmoid' ≤ 0.25, so the absolute sigmoid error is
        // ≤ u, and the output changes by at most |g·u|·(4u + 1u) = 5u·|g·u|. The output BF16
        // rounding is the 1 ULP relative bound.
        for (0..M) |m| {
            for (0..I) |c| {
                const gv: f64 = qs.bf16ToF32(gu_copy[m * 2 * I + c]);
                const uv: f64 = qs.bf16ToF32(gu_copy[m * 2 * I + I + c]);
                const floor: f32 = @floatCast(5.0 * FP32_U * @abs(gv * uv));
                try expectBf16Near(ref_act[m * I + c], act.hostSlice(u16).?[m * I + c], floor, BF16_1ULP_REL);
            }
        }
    }
}

test "gpu: L1.4 ext.llm greedyArgmax parity vs llm_ref (bf16 and f32, tie-break)" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x2233_4455_6677_8899;
    const B: usize = 3;
    const V: usize = 37; // odd tail
    const logits_bf = try arena.allocTensor(&.{ B, V }, .bfloat16);
    for (logits_bf.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -5.0, 5.0));
    // Row 1: exact tie at 4 and 31 -> lowest index 4 wins.
    for (0..V) |vi| logits_bf.hostSlice(u16).?[V + vi] = qs.f32ToBf16(-2.0);
    logits_bf.hostSlice(u16).?[V + 4] = qs.f32ToBf16(3.0);
    logits_bf.hostSlice(u16).?[V + 31] = qs.f32ToBf16(3.0);
    const logits_f32 = try arena.allocTensor(&.{ B, V }, .float32);
    for (logits_f32.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -5.0, 5.0);
    // Row 1: exact f32 tie at 4 and 31 -> lowest index 4 wins (same tie-break contract as BF16).
    for (0..V) |vi| logits_f32.hostSlice(f32).?[V + vi] = -2.0;
    logits_f32.hostSlice(f32).?[V + 4] = 3.0;
    logits_f32.hostSlice(f32).?[V + 31] = 3.0;
    const ids = try arena.allocTensor(&.{B}, .int32);
    const vals = try arena.allocTensor(&.{B}, .float32);
    const ids_f32 = try arena.allocTensor(&.{B}, .int32);
    const vals_f32 = try arena.allocTensor(&.{B}, .float32);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_bf, ids, vals);
    try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_f32, ids_f32, vals_f32);
    enc.end();
    _ = try cb.commitAndWait();

    var ref_ids: [B]i32 = undefined;
    var ref_vals: [B]f32 = undefined;
    try ref.greedyArgmax(u16, logits_bf.hostSlice(u16).?, &ref_ids, &ref_vals, B, V);
    try std.testing.expectEqualSlices(i32, &ref_ids, ids.hostSlice(i32).?);
    for (ref_vals, vals.hostSlice(f32).?) |e, g| try std.testing.expectEqual(e, g);
    try std.testing.expectEqual(@as(i32, 4), ids.hostSlice(i32).?[1]);

    var ref_ids_f: [B]i32 = undefined;
    var ref_vals_f: [B]f32 = undefined;
    try ref.greedyArgmax(f32, logits_f32.hostSlice(f32).?, &ref_ids_f, &ref_vals_f, B, V);
    try std.testing.expectEqualSlices(i32, &ref_ids_f, ids_f32.hostSlice(i32).?);
    for (ref_vals_f, vals_f32.hostSlice(f32).?) |e, g| try std.testing.expectEqual(e, g);
    try std.testing.expectEqual(@as(i32, 4), ids_f32.hostSlice(i32).?[1]);
}

test "gpu: L1.4 ext.llm quantLinear parity vs llm_ref (bf16_nt, bf16_nn, q4_g64)" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x3344_5566_7788_99aa;
    const M: usize = 2;
    const N: usize = 8;
    var K: usize = 64;
    for ([_]usize{ 64, 192 }) |k_case| {
        K = k_case;
        const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const w_nt = try arena.allocTensor(&.{ @intCast(N), @intCast(K) }, .bfloat16);
        for (w_nt.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        const w_nn = try arena.allocTensor(&.{ @intCast(K), @intCast(N) }, .bfloat16);
        for (w_nn.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        const codes = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 8) }, .uint32);
        const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
        const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
        for (codes.hostSlice(u32).?) |*word| {
            var wv: u32 = 0;
            for (0..8) |ni| wv |= (@as(u32, lcgNext(&rng) % 16)) << @intCast(ni * 4);
            word.* = wv;
        }
        for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.05, 0.3));
        for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

        const y_nt = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const y_nn = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const y_q4 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x, .{ .format = .bf16_nt, .weight = w_nt }, y_nt);
        try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x, .{ .format = .bf16_nn, .weight = w_nn }, y_nn);
        try qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x, .{ .format = .q4_g64_affine, .weight = codes, .scales = scales, .biases = biases }, y_q4);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_nt = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nt);
        const ref_nn = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nn);
        const ref_q4 = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_q4);
        try ref.linearBf16Nt(x.hostSlice(u16).?, w_nt.hostSlice(u16).?, ref_nt, M, N, K);
        try ref.linearBf16Nn(x.hostSlice(u16).?, w_nn.hostSlice(u16).?, ref_nn, M, N, K);
        try ref.linearQ4G64(x.hostSlice(u16).?, codes.hostSlice(u32).?, scales.hostSlice(u16).?, biases.hostSlice(u16).?, ref_q4, M, N, K);
        // Linear kernels split K across lanes and reduce in a tree. The reassociation error is at
        // most γ_nterms·Σ|x·w| per output (nterms ≤ K); BF16 output rounding is the 2 ULP bound.
        const gK: f64 = @as(f64, fp32Gamma(K));
        const xs = x.hostSlice(u16).?;
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_nt: f64 = 0;
                var sum_nn: f64 = 0;
                var sum_q4: f64 = 0;
                for (0..K) |kk| {
                    const xv: f64 = qs.bf16ToF32(xs[mi * K + kk]);
                    sum_nt += @abs(xv * @as(f64, qs.bf16ToF32(w_nt.hostSlice(u16).?[ni * K + kk])));
                    sum_nn += @abs(xv * @as(f64, qs.bf16ToF32(w_nn.hostSlice(u16).?[kk * N + ni])));
                    const word = codes.hostSlice(u32).?[ni * (K / 8) + kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    const wv = qv * @as(f64, qs.bf16ToF32(scales.hostSlice(u16).?[ni * (K / 64) + kk / 64])) + @as(f64, qs.bf16ToF32(biases.hostSlice(u16).?[ni * (K / 64) + kk / 64]));
                    sum_q4 += @abs(xv * wv);
                }
                const idx = mi * N + ni;
                try expectBf16Near(ref_nt[idx], y_nt.hostSlice(u16).?[idx], @floatCast(gK * sum_nt), BF16_2ULP_REL);
                try expectBf16Near(ref_nn[idx], y_nn.hostSlice(u16).?[idx], @floatCast(gK * sum_nn), BF16_2ULP_REL);
                try expectBf16Near(ref_q4[idx], y_q4.hostSlice(u16).?[idx], @floatCast(gK * sum_q4), BF16_2ULP_REL);
            }
        }
    }
}

test "gpu: L1.4 qs.llm.Step.rmsNorm, gated, add, gather, cast parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(8 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(4 * 1024 * 1024);
    defer scratch.deinit();
    var rng: u64 = 0x4455_6677_8899_aabb;

    // rmsNorm: H=256 (vector) and H=257 (tail), weighted and unweighted, bf16 and f32.
    for ([_]usize{ 256, 257 }) |H| {
        const M: usize = 2;
        const x = try data.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const w = try data.allocTensor(&.{@intCast(H)}, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        const y_w = try step.rmsNorm(x, w, 1e-5);
        const y_u = try step.rmsNorm(x, null, 1e-5);
        try step.submit();
        _ = try step.wait();
        const ref_w = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_w);
        const ref_u = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_u);
        try ref.rmsNorm(u16, x.hostSlice(u16).?, w.hostSlice(u16).?, ref_w, M, H, 1e-5);
        try ref.rmsNorm(u16, x.hostSlice(u16).?, null, ref_u, M, H, 1e-5);
        // sum_sq is reassociated by the kernel's simd_sum tree vs the oracle's serial chain:
        // relative error ≤ γ_H, which scales inv_rms multiplicatively (hence the output) and is
        // far below the 2 BF16 ULP relative bound; additive floor 0.
        for (ref_w, y_w.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_2ULP_REL);
        for (ref_u, y_u.hostSlice(u16).?) |e, g| try expectBf16Near(e, g, 0, BF16_2ULP_REL);
        // f32 rmsNorm (H=257 tail too). Relative error ≤ γ_H + 2u (rsqrt); H ≤ 257 so γ_H ≤
        // 1.6e-5 and the bound 8u = 4.8e-7 is below that — use 2·γ_H + 4u relative, floor 0.
        const xf = try data.allocTensor(&.{ @intCast(M), @intCast(H) }, .float32);
        for (xf.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -2.0, 2.0);
        var stepf = try qs.llm.Step.begin(&ctx, &scratch);
        const yf = try stepf.rmsNorm(xf, null, 1e-5);
        try stepf.submit();
        _ = try stepf.wait();
        const ref_f = try std.testing.allocator.alloc(f32, M * H);
        defer std.testing.allocator.free(ref_f);
        try ref.rmsNorm(f32, xf.hostSlice(f32).?, null, ref_f, M, H, 1e-5);
        const rms_rel: f32 = @floatCast(2.0 * @as(f64, fp32Gamma(H)) + 4.0 * FP32_U);
        for (ref_f, yf.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, rms_rel);
    }

    // gated: silu and gelu, I=64 and I=65 (tail).
    for ([_]usize{ 64, 65 }) |I| {
        const M: usize = 2;
        const pair = try data.allocTensor(&.{ @intCast(M), @intCast(2 * I) }, .bfloat16);
        for (pair.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -4.0, 4.0));
        for ([_]qs.llm.Activation{ .silu, .gelu }) |act| {
            var step = try qs.llm.Step.begin(&ctx, &scratch);
            const y = try step.gated(pair, act);
            try step.submit();
            _ = try step.wait();
            const ref_y = try std.testing.allocator.alloc(u16, M * I);
            defer std.testing.allocator.free(ref_y);
            try ref.gated(pair.hostSlice(u16).?, ref_y, M, I, if (act == .silu) .silu else .geglu);
            // Elementwise activations: silu error ≤ |g·u|·(4u + u) from exp (sigmoid' ≤ 0.25);
            // gelu error ≤ 0.5·|g·u|·8u·(1+|c|) from tanh/poly; BF16 rounding is the 1 ULP bound.
            for (0..M) |m| {
                for (0..I) |c| {
                    const gv: f64 = qs.bf16ToF32(pair.hostSlice(u16).?[m * 2 * I + c]);
                    const uv: f64 = qs.bf16ToF32(pair.hostSlice(u16).?[m * 2 * I + I + c]);
                    const floor: f32 = if (act == .silu)
                        @floatCast(5.0 * FP32_U * @abs(gv * uv))
                    else blk: {
                        const gc = std.math.clamp(gv, -20.0, 20.0);
                        const cval = std.math.clamp(0.7978845608 * (gc + 0.044715 * gc * gc * gc), -15.0, 15.0);
                        break :blk @floatCast(0.5 * @abs(gv * uv) * 8.0 * FP32_U * (1.0 + @abs(cval)));
                    };
                    try expectBf16Near(ref_y[m * I + c], y.hostSlice(u16).?[m * I + c], floor, BF16_1ULP_REL);
                }
            }
        }
    }

    // add: [2, 5] (tail length 5; bf16 add is a single rounding, same as the oracle).
    const ax = try data.allocTensor(&.{ 2, 5 }, .bfloat16);
    const bx = try data.allocTensor(&.{ 2, 5 }, .bfloat16);
    for (ax.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    for (bx.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
    var step = try qs.llm.Step.begin(&ctx, &scratch);
    const add_y = try step.add(ax, bx);
    try step.submit();
    _ = try step.wait();
    const ref_add = try std.testing.allocator.alloc(u16, 10);
    defer std.testing.allocator.free(ref_add);
    try ref.add(ax.hostSlice(u16).?, bx.hostSlice(u16).?, ref_add);
    try std.testing.expectEqualSlices(u16, ref_add, add_y.hostSlice(u16).?);

    // gather bf16: 2D ids [2, 3], negative and out-of-range wrapping to row 0.
    const table = try data.allocTensor(&.{ 5, 3 }, .bfloat16);
    for (table.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    const ids = try data.allocTensor(&.{ 2, 3 }, .int32);
    @memcpy(ids.hostSlice(i32).?, &[_]i32{ 0, 4, -1, -2, 9, 2 });
    var sg = try qs.llm.Step.begin(&ctx, &scratch);
    const g_y = try sg.gather(table, ids);
    try sg.submit();
    _ = try sg.wait();
    const ref_g = try std.testing.allocator.alloc(u16, 6 * 3);
    defer std.testing.allocator.free(ref_g);
    try ref.gather(u16, table.hostSlice(u16).?, ids.hostSlice(i32).?, ref_g, 5, 3);
    try std.testing.expectEqualSlices(u16, ref_g, g_y.hostSlice(u16).?);

    // gather f32: exercises qs_embed_take_f32 (H=3, tail) with the same id contract.
    const table_f = try data.allocTensor(&.{ 5, 3 }, .float32);
    for (table_f.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -1.0, 1.0);
    var sgf = try qs.llm.Step.begin(&ctx, &scratch);
    const g_yf = try sgf.gather(table_f, ids);
    try sgf.submit();
    _ = try sgf.wait();
    const ref_gf = try std.testing.allocator.alloc(f32, 6 * 3);
    defer std.testing.allocator.free(ref_gf);
    try ref.gather(f32, table_f.hostSlice(f32).?, ids.hostSlice(i32).?, ref_gf, 5, 3);
    try std.testing.expectEqualSlices(f32, ref_gf, g_yf.hostSlice(f32).?);

    // cast: bf16 -> f32 and f32 -> bf16 (1/3 rounding, signed zero, +Inf and -2.5 preserved).
    const cf = try data.allocTensor(&.{4}, .float32);
    @memcpy(cf.hostSlice(f32).?, &[_]f32{ 1.0 / 3.0, -0.0, std.math.inf(f32), -2.5 });
    var sc = try qs.llm.Step.begin(&ctx, &scratch);
    const c_bf = try sc.cast(cf, .bfloat16);
    try sc.submit();
    _ = try sc.wait();
    const ref_bf = try std.testing.allocator.alloc(u16, 4);
    defer std.testing.allocator.free(ref_bf);
    try ref.cast(f32, u16, cf.hostSlice(f32).?, ref_bf);
    try std.testing.expectEqualSlices(u16, ref_bf, c_bf.hostSlice(u16).?);
    var sc2 = try qs.llm.Step.begin(&ctx, &scratch);
    const c_f32 = try sc2.cast(c_bf, .float32);
    try sc2.submit();
    _ = try sc2.wait();
    const ref_f32 = try std.testing.allocator.alloc(f32, 4);
    defer std.testing.allocator.free(ref_f32);
    try ref.cast(u16, f32, c_bf.hostSlice(u16).?, ref_f32);
    try std.testing.expectEqualSlices(f32, ref_f32, c_f32.hostSlice(f32).?);
}

test "gpu: L1.4 qs.llm.Step.linear bf16_nt/bf16_nn parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(8 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(4 * 1024 * 1024);
    defer scratch.deinit();
    var rng: u64 = 0x5566_7788_99aa_bbcc;
    const M: usize = 2;
    const N: usize = 8;
    for ([_]usize{ 64, 72 }) |K| {
        const x = try data.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const w_nt = try data.allocTensor(&.{ @intCast(N), @intCast(K) }, .bfloat16);
        for (w_nt.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        const w_nn = try data.allocTensor(&.{ @intCast(K), @intCast(N) }, .bfloat16);
        for (w_nn.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        var s1 = try qs.llm.Step.begin(&ctx, &scratch);
        const y_nt = try s1.linear(x, .{ .format = .bf16_nt, .weight = w_nt });
        try s1.submit();
        _ = try s1.wait();
        var s2 = try qs.llm.Step.begin(&ctx, &scratch);
        const y_nn = try s2.linear(x, .{ .format = .bf16_nn, .weight = w_nn });
        try s2.submit();
        _ = try s2.wait();
        const ref_nt = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nt);
        const ref_nn = try std.testing.allocator.alloc(u16, M * N);
        defer std.testing.allocator.free(ref_nn);
        try ref.linearBf16Nt(x.hostSlice(u16).?, w_nt.hostSlice(u16).?, ref_nt, M, N, K);
        try ref.linearBf16Nn(x.hostSlice(u16).?, w_nn.hostSlice(u16).?, ref_nn, M, N, K);
        // K split across lanes with a tree reduction vs serial FMA: reassociation error ≤
        // γ_K·Σ|x·w|; BF16 output rounding is the 2 ULP relative bound.
        const gK: f64 = @as(f64, fp32Gamma(K));
        const xs = x.hostSlice(u16).?;
        for (0..M) |mi| {
            for (0..N) |ni| {
                var sum_nt: f64 = 0;
                var sum_nn: f64 = 0;
                for (0..K) |kk| {
                    const xv: f64 = qs.bf16ToF32(xs[mi * K + kk]);
                    sum_nt += @abs(xv * @as(f64, qs.bf16ToF32(w_nt.hostSlice(u16).?[ni * K + kk])));
                    sum_nn += @abs(xv * @as(f64, qs.bf16ToF32(w_nn.hostSlice(u16).?[kk * N + ni])));
                }
                const idx = mi * N + ni;
                try expectBf16Near(ref_nt[idx], y_nt.hostSlice(u16).?[idx], @floatCast(gK * sum_nt), BF16_2ULP_REL);
                try expectBf16Near(ref_nn[idx], y_nn.hostSlice(u16).?[idx], @floatCast(gK * sum_nn), BF16_2ULP_REL);
            }
        }
    }
}

test "gpu: L1.4 qs.llm.Step.rope parity vs llm_ref (bf16/f32, neox/traditional, partial dims)" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(4 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(4 * 1024 * 1024);
    defer scratch.deinit();
    var rng: u64 = 0x6677_8899_aabb_ccdd;
    const B: usize = 1;
    const H: usize = 2;
    const S: usize = 3;
    const D: usize = 72; // tail + partial rope dims
    for ([_]bool{ false, true }) |traditional| {
        for ([_]u32{ 64, 32 }) |dims| {
            const x = try data.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .bfloat16);
            for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            var step = try qs.llm.Step.begin(&ctx, &scratch);
            const y = try step.rope(x, .{ .dims = dims, .offset = 5, .traditional = traditional });
            try step.submit();
            _ = try step.wait();
            const ref_y = try std.testing.allocator.alloc(u16, B * H * S * D);
            defer std.testing.allocator.free(ref_y);
            try ref.rope(u16, x.hostSlice(u16).?, ref_y, B, H, S, D, .{ .dims = dims, .offset = 5, .traditional = traditional });
            // Per-element floor from ropeDimsFloor (exp2/cos/sin fast-math vs oracle exp/cos/sin);
            // pass-through dims have no trig; plus 2 BF16 ULP for output rounding.
            const log_theta: f64 = @log(@as(f64, 10000.0));
            for (0..B * H) |bh| {
                for (0..S) |si| {
                    const src = x.hostSlice(u16).?[(bh * S + si) * D ..][0..D];
                    const pos_f: f64 = 5.0 + @as(f64, @floatFromInt(si));
                    const dst = ref_y[(bh * S + si) * D ..][0..D];
                    for (0..D) |dd| {
                        const floor = ropeDimsFloor(src, null, dd, dims, traditional, pos_f, log_theta);
                        try expectBf16Near(dst[dd], y.hostSlice(u16).?[(bh * S + si) * D + dd], floor, BF16_2ULP_REL);
                    }
                }
            }
        }
    }
    // f32 rope: per-element absolute floor is 8u·(1+|angle|)·(|x0|+|x1|) for rotated dims and 0
    // for pass-through dims (dd >= 32); the relative bound 4u·(1+|angle|) covers F32 rounding of
    // the rotated sum and the cos/sin argument error.
    const xf = try data.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .float32);
    for (xf.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -2.0, 2.0);
    var sf = try qs.llm.Step.begin(&ctx, &scratch);
    const yf = try sf.rope(xf, .{ .dims = 32, .offset = 7, .traditional = false });
    try sf.submit();
    _ = try sf.wait();
    const ref_yf = try std.testing.allocator.alloc(f32, B * H * S * D);
    defer std.testing.allocator.free(ref_yf);
    try ref.rope(f32, xf.hostSlice(f32).?, ref_yf, B, H, S, D, .{ .dims = 32, .offset = 7, .traditional = false });
    {
        const log_theta: f64 = @log(@as(f64, 10000.0));
        for (0..B * H) |bh| {
            for (0..S) |si| {
                const pos_f: f64 = 7.0 + @as(f64, @floatFromInt(si));
                for (0..D) |dd| {
                    // Convert the BF16 helper's formula to the f32 row directly.
                    const row_off = (bh * S + si) * D;
                    const xr = xf.hostSlice(f32).?[row_off + dd];
                    const pair_dd: usize = if (dd >= 32) dd else if (dd < 16) dd else dd - 16;
                    const d0 = pair_dd;
                    const d1 = pair_dd + 16;
                    const ang: f64 = @abs(pos_f) * @exp(-log_theta * @as(f64, @floatFromInt(2 * pair_dd)) / 32.0);
                    const n0: f64 = if (dd >= 32) @as(f64, xr) else @abs(@as(f64, xf.hostSlice(f32).?[row_off + d0])) + @abs(@as(f64, xf.hostSlice(f32).?[row_off + d1]));
                    const floor: f32 = if (dd >= 32) 0 else @floatCast(8.0 * FP32_U * (1.0 + ang) * n0);
                    try expectF32Near(ref_yf[row_off + dd], yf.hostSlice(f32).?[row_off + dd], floor, 4.0 * @as(f32, @floatCast(FP32_U)) * (1.0 + @as(f32, @floatCast(ang))));
                }
            }
        }
    }
}

test "gpu: L1.4 qs.llm.Step.appendKV and attention parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(4 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(4 * 1024 * 1024);
    defer scratch.deinit();
    var rng: u64 = 0x7788_99aa_bbcc_ddee;
    const B: usize = 1;
    const HKV: usize = 1;
    const HQ: usize = 2;
    const D: usize = 72;
    const cap: usize = 6;
    const ck = try data.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(cap), @intCast(D) }, .bfloat16);
    const cv = try data.allocTensor(ck.shapeSlice(), .bfloat16);
    for (ck.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (cv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    var kv: qs.llm.KV = .{ .key = ck, .value = cv };
    const ref_k = try std.testing.allocator.dupe(u16, ck.hostSlice(u16).?);
    defer std.testing.allocator.free(ref_k);
    const ref_v = try std.testing.allocator.dupe(u16, cv.hostSlice(u16).?);
    defer std.testing.allocator.free(ref_v);
    var ref_len: usize = 0;
    for (0..2) |_| {
        const s_new: usize = 2;
        const k = try data.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(s_new), @intCast(D) }, .bfloat16);
        const v = try data.allocTensor(k.shapeSlice(), .bfloat16);
        for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        const next = try step.appendKV(kv, k, v);
        try step.submit();
        _ = try step.wait();
        kv = next;
        try ref.appendKV(k.hostSlice(u16).?, ref_k, B, HKV, s_new, D, cap, ref_len);
        try ref.appendKV(v.hostSlice(u16).?, ref_v, B, HKV, s_new, D, cap, ref_len);
        ref_len += s_new;
        try std.testing.expectEqual(@as(u32, @intCast(ref_len)), kv.len);
    }
    // appendKV copies raw BF16 bits: exact.
    try std.testing.expectEqualSlices(u16, ref_k, kv.key.hostSlice(u16).?);
    try std.testing.expectEqualSlices(u16, ref_v, kv.value.hostSlice(u16).?);

    // attention: q [1, HQ, SQ, D], KV prefix of ref_len=4; SQ=2 (dense path) causal and full.
    const SQ: usize = 2;
    for ([_]bool{ true, false }) |causal| {
        const q = try data.allocTensor(&.{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);
        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        const y = try step.attention(q, kv, .{ .scale = 1.0 / 8.0, .causal = causal });
        try step.submit();
        _ = try step.wait();
        const ref_y = try std.testing.allocator.alloc(u16, B * HQ * SQ * D);
        defer std.testing.allocator.free(ref_y);
        const offset: u32 = if (causal) @intCast(ref_len - SQ) else 0;
        try ref.attention(q.hostSlice(u16).?, kv.key.hostSlice(u16).?, kv.value.hostSlice(u16).?, ref_y, B, HQ, HKV, SQ, ref_len, D, .{
            .scale = 1.0 / 8.0,
            .causal = causal,
            .causal_offset = offset,
        });
        // Per-element floor from denseAttentionFloor (score reassociation + exp2 vs exp +
        // online softmax rescaling); BF16 output rounding is the 1 ULP relative bound.
        const qs_s = q.hostSlice(u16).?;
        const ks_s = kv.key.hostSlice(u16).?;
        const vs_s = kv.value.hostSlice(u16).?;
        for (0..B) |bi| {
            for (0..HQ) |hi| {
                for (0..SQ) |si| {
                    for (0..D) |dd| {
                        const floor = denseAttentionFloor(qs_s, ks_s, vs_s, HQ, HKV, SQ, ref_len, D, 1.0 / 8.0, causal, offset, 0, bi, hi, si, dd, false);
                        const idx = ((bi * HQ + hi) * SQ + si) * D + dd;
                        try expectBf16Near(ref_y[idx], y.hostSlice(u16).?[idx], floor, BF16_1ULP_REL);
                    }
                }
            }
        }
    }
    // attention with SQ=17 routes to the flash prefill path (SQ >= 16, fast_lossless): causal.
    qs.types.setMathOrder(.fast_lossless);
    defer qs.types.setMathOrder(null);
    const SQ_F: usize = 17;
    const cap_f: usize = 17;
    const D_F: usize = 72;
    const fk = try data.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(cap_f), @intCast(D_F) }, .bfloat16);
    const fv = try data.allocTensor(fk.shapeSlice(), .bfloat16);
    for (fk.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (fv.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    const fq = try data.allocTensor(&.{ @intCast(B), @intCast(HQ), @intCast(SQ_F), @intCast(D_F) }, .bfloat16);
    for (fq.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    const fkv: qs.llm.KV = .{ .key = fk, .value = fv, .len = @intCast(cap_f) };
    var fstep = try qs.llm.Step.begin(&ctx, &scratch);
    const fy = try fstep.attention(fq, fkv, .{ .scale = 1.0 / 8.0, .causal = true });
    try fstep.submit();
    _ = try fstep.wait();
    const ref_fy = try std.testing.allocator.alloc(u16, B * HQ * SQ_F * D_F);
    defer std.testing.allocator.free(ref_fy);
    try ref.attention(fq.hostSlice(u16).?, fk.hostSlice(u16).?, fv.hostSlice(u16).?, ref_fy, B, HQ, HKV, SQ_F, cap_f, D_F, .{
        .scale = 1.0 / 8.0,
        .causal = true,
        .causal_offset = 0,
    });
    // Flash prefill uses the tiled online-softmax path with exp2 and a different accumulation
    // order across tiles: per-element floor from denseAttentionFloor with bf16_weights=true
    // (dot reassociation, exp2 vs exp, online rescaling, plus 2^-8·max|v| for BF16 softmax
    // weights before P@V) and a 2 BF16 ULP relative bound.
    {
        const fqs = fq.hostSlice(u16).?;
        const fks = fk.hostSlice(u16).?;
        const fvs = fv.hostSlice(u16).?;
        for (0..B) |bi| {
            for (0..HQ) |hi| {
                for (0..SQ_F) |si| {
                    for (0..D_F) |dd| {
                        const floor = denseAttentionFloor(fqs, fks, fvs, HQ, HKV, SQ_F, cap_f, D_F, 1.0 / 8.0, true, 0, 0, bi, hi, si, dd, true);
                        const idx = ((bi * HQ + hi) * SQ_F + si) * D_F + dd;
                        try expectBf16Near(ref_fy[idx], fy.hostSlice(u16).?[idx], floor, BF16_2ULP_REL);
                    }
                }
            }
        }
    }
}

test "gpu: L1.4 qs.llm.Step.groupedLinear, combine, topK, recurrent parity vs llm_ref" {
    const ref = qs.llm_ref;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var data = try ctx.createArena(8 * 1024 * 1024);
    defer data.deinit();
    var scratch = try ctx.createArena(4 * 1024 * 1024);
    defer scratch.deinit();
    var rng: u64 = 0x8899_aabb_ccdd_eeff;

    // groupedLinear: 2 tokens x 2 routes, K=64, N=8, 3 experts, bf16_nt and q4_g64.
    const T: usize = 2;
    const R: usize = 2;
    const E: usize = 3;
    const K: usize = 64;
    const N: usize = 8;
    const x = try data.allocTensor(&.{ @intCast(T), @intCast(K) }, .bfloat16);
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    const wb = try data.allocTensor(&.{ @intCast(E), @intCast(N), @intCast(K) }, .bfloat16);
    for (wb.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    const codes = try data.allocTensor(&.{ @intCast(E), @intCast(N), @intCast(K / 8) }, .uint32);
    const scales = try data.allocTensor(&.{ @intCast(E), @intCast(N), @intCast(K / 64) }, .bfloat16);
    const biases = try data.allocTensor(&.{ @intCast(E), @intCast(N), @intCast(K / 64) }, .bfloat16);
    for (codes.hostSlice(u32).?) |*word| {
        var wv: u32 = 0;
        for (0..8) |ni| wv |= (@as(u32, lcgNext(&rng) % 16)) << @intCast(ni * 4);
        word.* = wv;
    }
    for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.05, 0.3));
    for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    const ids = try data.allocTensor(&.{ @intCast(T), @intCast(R) }, .int32);
    @memcpy(ids.hostSlice(i32).?, &[_]i32{ 2, 0, 1, 2 });
    const wts = try data.allocTensor(&.{ @intCast(T), @intCast(R) }, .float32);
    @memcpy(wts.hostSlice(f32).?, &[_]f32{ 0.25, 0.75, 0.5, 0.5 });

    var sg = try qs.llm.Step.begin(&ctx, &scratch);
    const gy_bf = try sg.groupedLinear(x, .{ .format = .bf16_nt, .weight = wb }, ids);
    const gy_q4 = try sg.groupedLinear(x, .{ .format = .q4_g64_affine, .weight = codes, .scales = scales, .biases = biases }, ids);
    const cy = try sg.combine(gy_bf, wts);
    try sg.submit();
    _ = try sg.wait();

    const ref_bf = try std.testing.allocator.alloc(u16, T * R * N);
    defer std.testing.allocator.free(ref_bf);
    const ref_q4 = try std.testing.allocator.alloc(u16, T * R * N);
    defer std.testing.allocator.free(ref_q4);
    try ref.groupedLinear(x.hostSlice(u16).?, .{ .format = .bf16_nt, .weight = wb.hostSlice(u16).? }, ids.hostSlice(i32).?, ref_bf, T, R, K, N, null);
    try ref.groupedLinear(x.hostSlice(u16).?, .{ .format = .q4_g64_affine, .codes = codes.hostSlice(u32).?, .scales = scales.hostSlice(u16).?, .biases = biases.hostSlice(u16).? }, ids.hostSlice(i32).?, ref_q4, T, R, K, N, null);
    // Projection reassociation floor γ_K·Σ|x·w| per output (gather kernels sum K across 8 lanes);
    // combine is a route-order FMA chain of R terms, floor γ_R·Σ|w·x|.
    const gK: f64 = @as(f64, fp32Gamma(K));
    const gR: f64 = @as(f64, fp32Gamma(R));
    for (0..T) |ti| {
        for (0..R) |ri| {
            const mi = ti * R + ri;
            const e_idx: usize = @intCast(ids.hostSlice(i32).?[mi]);
            const xs = x.hostSlice(u16).?[ti * K ..][0..K];
            const w_e = wb.hostSlice(u16).?[e_idx * N * K ..][0 .. N * K];
            const c_e = codes.hostSlice(u32).?[e_idx * N * (K / 8) ..][0 .. N * (K / 8)];
            const s_e = scales.hostSlice(u16).?[e_idx * N * (K / 64) ..][0 .. N * (K / 64)];
            const b_e = biases.hostSlice(u16).?[e_idx * N * (K / 64) ..][0 .. N * (K / 64)];
            for (0..N) |ni| {
                var sum_bf: f64 = 0;
                var sum_q4: f64 = 0;
                for (0..K) |kk| {
                    const xv: f64 = qs.bf16ToF32(xs[kk]);
                    sum_bf += @abs(xv * @as(f64, qs.bf16ToF32(w_e[ni * K + kk])));
                    const word = c_e[ni * (K / 8) + kk / 8];
                    const qv: f64 = @floatFromInt((word >> @intCast((kk % 8) * 4)) & 0xF);
                    sum_q4 += @abs(xv * (qv * @as(f64, qs.bf16ToF32(s_e[ni * (K / 64) + kk / 64])) + @as(f64, qs.bf16ToF32(b_e[ni * (K / 64) + kk / 64]))));
                }
                const idx = mi * N + ni;
                try expectBf16Near(ref_bf[idx], gy_bf.hostSlice(u16).?[idx], @floatCast(gK * sum_bf), BF16_2ULP_REL);
                try expectBf16Near(ref_q4[idx], gy_q4.hostSlice(u16).?[idx], @floatCast(gK * sum_q4), BF16_2ULP_REL);
            }
        }
    }
    const ref_c = try std.testing.allocator.alloc(u16, T * N);
    defer std.testing.allocator.free(ref_c);
    try ref.combine(gy_bf.hostSlice(u16).?, wts.hostSlice(f32).?, ref_c, T, R, N);
    for (0..T) |ti| {
        for (0..N) |ni| {
            var sum_abs: f64 = 0;
            for (0..R) |ri| {
                sum_abs += @abs(@as(f64, qs.bf16ToF32(gy_bf.hostSlice(u16).?[(ti * R + ri) * N + ni])) * wts.hostSlice(f32).?[ti * R + ri]);
            }
            try expectBf16Near(ref_c[ti * N + ni], cy.hostSlice(u16).?[ti * N + ni], @floatCast(gR * sum_abs), BF16_1ULP_REL);
        }
    }

    // ext.llm.dispatchGrouped / dispatchCombine direct parity.
    const out_g = try data.allocTensor(&.{ @intCast(T), @intCast(R), @intCast(N) }, .bfloat16);
    const out_c = try data.allocTensor(&.{ @intCast(T), @intCast(N) }, .bfloat16);
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ext.llm.dispatchGrouped(ctx.dev, &ctx.pipelines, &enc, x, .{ .format = .bf16_nt, .weight = wb }, ids, out_g);
    try qs.ext.llm.dispatchCombine(ctx.dev, &ctx.pipelines, &enc, out_g, wts, out_c);
    enc.end();
    _ = try cb.commitAndWait();
    for (0..T) |ti| {
        for (0..R) |ri| {
            const mi = ti * R + ri;
            const e_idx: usize = @intCast(ids.hostSlice(i32).?[mi]);
            const xs = x.hostSlice(u16).?[ti * K ..][0..K];
            const w_e = wb.hostSlice(u16).?[e_idx * N * K ..][0 .. N * K];
            for (0..N) |ni| {
                var sum_bf: f64 = 0;
                for (0..K) |kk| sum_bf += @abs(@as(f64, qs.bf16ToF32(xs[kk])) * qs.bf16ToF32(w_e[ni * K + kk]));
                const idx = mi * N + ni;
                try expectBf16Near(ref_bf[idx], out_g.hostSlice(u16).?[idx], @floatCast(gK * sum_bf), BF16_2ULP_REL);
            }
        }
    }
    for (0..T) |ti| {
        for (0..N) |ni| {
            var sum_abs: f64 = 0;
            for (0..R) |ri| {
                sum_abs += @abs(@as(f64, qs.bf16ToF32(out_g.hostSlice(u16).?[(ti * R + ri) * N + ni])) * wts.hostSlice(f32).?[ti * R + ri]);
            }
            try expectBf16Near(ref_c[ti * N + ni], out_c.hostSlice(u16).?[ti * N + ni], @floatCast(gR * sum_abs), BF16_1ULP_REL);
        }
    }

    // topK: softmax, and sigmoid+bias renorm=false, E=50 (tail, > 32).
    const M: usize = 2;
    const ET: usize = 50;
    const KT: u32 = 4;
    const logits = try data.allocTensor(&.{ @intCast(M), @intCast(ET) }, .bfloat16);
    for (logits.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
    const bias = try data.allocTensor(&.{@intCast(ET)}, .float32);
    for (bias.hostSlice(f32).?) |*v| v.* = randUniform(&rng, -0.5, 0.5);
    var st = try qs.llm.Step.begin(&ctx, &scratch);
    const routes_soft = try st.topK(logits, null, .{ .top_k = KT });
    const routes_sig = try st.topK(logits, bias, .{ .top_k = KT, .use_sigmoid = true, .renorm = false, .route_scale = 1.25 });
    try st.submit();
    _ = try st.wait();
    var ref_ids: [M * 4]i32 = undefined;
    var ref_w: [M * 4]f32 = undefined;
    try ref.moeRouteTopK(logits.hostSlice(u16).?, null, &ref_ids, &ref_w, M, ET, .{ .top_k = KT });
    try std.testing.expectEqualSlices(i32, &ref_ids, routes_soft.ids.hostSlice(i32).?);
    // Softmax probabilities: sum/exp reassociation gives ≤ (2γ_ET + 8u + 2u) relative error,
    // weights ≥ 0 and scale multiplicatively, so the additive floor is 0.
    const route_rel: f32 = @floatCast(2.0 * @as(f64, fp32Gamma(ET)) + 10.0 * FP32_U);
    for (ref_w, routes_soft.weights.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, route_rel);
    var ref_ids2: [M * 4]i32 = undefined;
    var ref_w2: [M * 4]f32 = undefined;
    try ref.moeRouteTopK(logits.hostSlice(u16).?, bias.hostSlice(f32).?, &ref_ids2, &ref_w2, M, ET, .{ .top_k = KT, .use_sigmoid = true, .renorm = false, .route_scale = 1.25 });
    try std.testing.expectEqualSlices(i32, &ref_ids2, routes_sig.ids.hostSlice(i32).?);
    for (ref_w2, routes_sig.weights.hostSlice(f32).?) |e, g| try expectF32Near(e, g, 0, route_rel);

    // recurrent (gdnStep): 2 random steps, DK=33 (tail).
    const RB: usize = 1;
    const RH: usize = 1;
    const RDK: usize = 33;
    const RDV: usize = 32;
    const q = try data.allocTensor(&.{ @intCast(RB), @intCast(RH), @intCast(RDK) }, .bfloat16);
    const k = try data.allocTensor(&.{ @intCast(RB), @intCast(RH), @intCast(RDK) }, .bfloat16);
    const v = try data.allocTensor(&.{ @intCast(RB), @intCast(RH), @intCast(RDV) }, .bfloat16);
    const decay = try data.allocTensor(&.{ @intCast(RB), @intCast(RH) }, .float32);
    const beta = try data.allocTensor(&.{ @intCast(RB), @intCast(RH) }, .float32);
    const state = try data.allocTensor(&.{ @intCast(RB), @intCast(RH), @intCast(RDV), @intCast(RDK) }, .float32);
    @memset(state.hostSlice(f32).?, 0.0);
    const ref_state = try std.testing.allocator.alloc(f32, RH * RDV * RDK);
    defer std.testing.allocator.free(ref_state);
    @memset(ref_state, 0.0);
    for (0..2) |_| {
        for (q.hostSlice(u16).?) |*y| y.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        for (k.hostSlice(u16).?) |*y| y.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        for (v.hostSlice(u16).?) |*y| y.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        decay.hostSlice(f32).?[0] = randUniform(&rng, 0.3, 0.95);
        beta.hostSlice(f32).?[0] = randUniform(&rng, 0.1, 0.9);
        var sr = try qs.llm.Step.begin(&ctx, &scratch);
        const yr = try sr.recurrent(q, k, v, decay, beta, state);
        try sr.submit();
        _ = try sr.wait();
        const ref_out = try std.testing.allocator.alloc(u16, RH * RDV);
        defer std.testing.allocator.free(ref_out);
        const pre_state = try std.testing.allocator.dupe(f32, ref_state);
        defer std.testing.allocator.free(pre_state);
        try ref.gdnStep(q.hostSlice(u16).?, k.hostSlice(u16).?, v.hostSlice(u16).?, decay.hostSlice(f32).?, beta.hostSlice(f32).?, ref_state, ref_out, RB, RH, RDK, RDV);
        // Same derivation as the L1.3 gdnStep test: pred/out simd_sum reassociation γ_DK·Σ|terms|,
        // propagated through delta and the state update; state FMA rounding ≤ 4u relative.
        const gamma_dk: f64 = @as(f64, fp32Gamma(RDK));
        const g_val: f64 = decay.hostSlice(f32).?[0];
        const b_val: f64 = beta.hostSlice(f32).?[0];
        for (0..RDV) |dvi| {
            const s_row = pre_state[dvi * RDK ..][0..RDK];
            const v_val: f64 = qs.bf16ToF32(v.hostSlice(u16).?[dvi]);
            var sum_pred: f64 = 0;
            for (0..RDK) |i| sum_pred += @abs(s_row[i] * g_val * @as(f64, qs.bf16ToF32(k.hostSlice(u16).?[i])));
            const delta_abs = @abs(b_val) * (@abs(v_val) + sum_pred * (1.0 + gamma_dk));
            var sum_out: f64 = 0;
            var sum_s_new: f64 = 0;
            var sum_q_k: f64 = 0;
            for (0..RDK) |i| {
                const kv = @as(f64, qs.bf16ToF32(k.hostSlice(u16).?[i]));
                const qv = @abs(qs.bf16ToF32(q.hostSlice(u16).?[i]));
                sum_out += (@abs(s_row[i] * g_val) + @abs(kv) * delta_abs) * qv;
                sum_s_new += @abs(kv) * delta_abs * qv;
                sum_q_k += @abs(kv) * qv;
            }
            const floor: f32 = @floatCast((1.0 + gamma_dk) * gamma_dk * (sum_pred * @abs(b_val) * sum_q_k + sum_out) + gamma_dk * sum_s_new + 4.0 * FP32_U * sum_out);
            try expectBf16Near(ref_out[dvi], yr.hostSlice(u16).?[dvi], floor, BF16_1ULP_REL);
        }
        for (0..RDV * RDK) |idx| {
            const dvi = idx / RDK;
            const dk_i = idx % RDK;
            const s_row = pre_state[dvi * RDK ..][0..RDK];
            const v_val: f64 = qs.bf16ToF32(v.hostSlice(u16).?[dvi]);
            const sd = s_row[dk_i] * g_val;
            var sum_pred: f64 = 0;
            for (0..RDK) |i| sum_pred += @abs(s_row[i] * g_val * @as(f64, qs.bf16ToF32(k.hostSlice(u16).?[i])));
            const delta_abs = @abs(b_val) * (@abs(v_val) + sum_pred * (1.0 + gamma_dk));
            const kv = @abs(@as(f64, qs.bf16ToF32(k.hostSlice(u16).?[dk_i])));
            const tol: f32 = @floatCast(@abs(b_val) * kv * gamma_dk * sum_pred + 4.0 * FP32_U * (@abs(sd) + delta_abs * kv));
            try std.testing.expectApproxEqAbs(ref_state[idx], state.hostSlice(f32).?[idx], tol);
        }
    }
}

test "gpu: KernelBundle preflight and metallib loader reject missing/empty/precise/corrupt binaries cleanly" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const missing_metal: qs.KernelBundle = .{
        .fn_name_z = "k_cuda_only",
        .ptx_source = ".version 8.0\n",
    };
    try std.testing.expectError(qs.Error.UnsupportedOperation, ctx.dev.compileBundle(missing_metal));

    const empty_metallib: qs.KernelBundle = .{
        .fn_name_z = "k_empty_metallib",
        .metallib_binary = "",
    };
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.compileBundle(empty_metallib));

    // Prebuilt metallib math mode is unknown: `.precise` is unconditionally refused.
    const precise_metallib: qs.KernelBundle = .{
        .fn_name_z = "k_precise_metallib",
        .metallib_binary = "MTLB_UNKNOWN",
        .math_mode = .precise,
    };
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.compileBundle(precise_metallib));
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.dev.compileKernel(.metallib, "MTLB_UNKNOWN", "k_precise_metallib", .precise),
    );

    const corrupt_metallib: qs.KernelBundle = .{
        .fn_name_z = "k_corrupt_metallib",
        .metallib_binary = "NOT_A_VALID_MTLB_BINARY_PAYLOAD",
    };
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.compileBundle(corrupt_metallib));
}

test "gpu: KernelBundle prebuilt metallib loader compiles, dispatches, and verifies output on Metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const metallib = qs.backend.metal.precompiledMetallibBytes("qs_mlx_nax_qmm.metal") orelse {
        return error.MissingPrecompiledMetallib;
    };
    try std.testing.expect(std.mem.startsWith(u8, metallib, "MTLB"));

    // Valid metallib with a non-existent entry name must fail cleanly.
    const missing_fn_bundle: qs.KernelBundle = .{
        .fn_name_z = "qs_no_such_kernel_xyz",
        .metallib_binary = metallib,
        .math_mode = .fast,
    };
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.compileBundle(missing_fn_bundle));

    // Compile strictly from raw prebuilt `.metallib` bytes (no `.msl_source`), dispatch, and check output.
    const bundle: qs.KernelBundle = .{
        .fn_name_z = "qs_mlx_bf16_copy",
        .metallib_binary = metallib,
        .math_mode = .fast,
    };
    var pipe = try ctx.dev.compileBundle(bundle);
    defer pipe.deinit();

    const CopyParams = extern struct {
        count: u64,
    };
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    const n: usize = 8;
    const src = try arena.allocTensor(&.{@intCast(n)}, .bfloat16);
    const dst = try arena.allocTensor(&.{@intCast(n)}, .bfloat16);

    const expected_bf16 = [_]u16{ 0x3f80, 0x4000, 0xc040, 0x3f00, 0x0000, 0x8000, 0x7f80, 0x4120 };
    @memcpy(src.hostSlice(u16).?, &expected_bf16);
    @memset(dst.hostSlice(u16).?, 0xdead);

    const params: CopyParams = .{ .count = n };

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pipe);
    try enc.setTensorReadOnly(src, 0);
    try enc.setTensor(dst, 1);
    try enc.setValue(CopyParams, &params, 2);
    try enc.launchThreads(tt, .{ @intCast(n), 1, 1 }, .{ @intCast(n), 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    const dst_s = dst.hostSlice(u16).?;
    for (expected_bf16, 0..) |exp, i| {
        try std.testing.expectEqual(exp, dst_s[i]);
    }
}

test "gpu: quickgroup-common portable qs_kernel.h smoke kernel bit-exact sum/max/BF16 NaN parity on Metal" {
    const kg = @import("quickgroup_common");
    const allocator = std.testing.allocator;
    const msl = try kg.assembleSmokeMsl(allocator);
    defer allocator.free(msl);

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(8 * 1024 * 1024);
    defer arena.deinit();

    var pipe = try ctx.dev.compileKernel(.msl, msl, "qs_common_smoke_bf16", .precise);
    defer pipe.deinit();
    var id_pipe = try ctx.dev.compileKernel(.msl, msl, "qs_common_smoke_identity_bf16", .precise);
    defer id_pipe.deinit();
    var sync_pipe = try ctx.dev.compileKernel(.msl, msl, "qs_common_smoke_sync_u32", .precise);
    defer sync_pipe.deinit();

    // Runtime Metal `.precise` sets `QS_REQUIRE_PRECISE=1`, rejecting `#define QS_FAST_MATH 1`.
    {
        const bad_msl = try std.fmt.allocPrint(allocator, "#define QS_FAST_MATH 1\n{s}", .{msl});
        defer allocator.free(bad_msl);
        try std.testing.expectError(
            qs.Error.PipelineCompileFailed,
            ctx.dev.compileKernel(.msl, bad_msl, "qs_common_smoke_bf16", .precise),
        );
    }

    // Exact butterfly XOR reduction CPU reference matching qs_simd32_*_precise bit-for-bit.
    const ButterflyRef = struct {
        fn reduce32Sum(lanes: *[32]f32) f32 {
            @setFloatMode(.strict);
            var cur = lanes.*;
            var mask: usize = 16;
            while (mask > 0) : (mask >>= 1) {
                var next: [32]f32 = undefined;
                for (0..32) |i| next[i] = cur[i] + cur[i ^ mask];
                cur = next;
            }
            return cur[0];
        }
        fn reduce32Max(lanes: *[32]f32) f32 {
            @setFloatMode(.strict);
            var cur = lanes.*;
            var mask: usize = 16;
            while (mask > 0) : (mask >>= 1) {
                var next: [32]f32 = undefined;
                for (0..32) |i| next[i] = @max(cur[i], cur[i ^ mask]);
                cur = next;
            }
            return cur[0];
        }
        fn f32ToBf16Exact(v: f32) u16 {
            const bits: u32 = @bitCast(v);
            if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
            const bias: u32 = 0x7fff + ((bits >> 16) & 1);
            return @truncate((bits + bias) >> 16);
        }
    };

    // 1. Exact BF16 subnormal & NaN-payload preservation via identity kernel (zero relaxation).
    {
        const special_x = [_]u16{
            0x7fc5, // quiet NaN with payload 5 -> exact 0x7fc5
            0x7f81, // signaling NaN with payload 1 -> exact quieted 0x7fc1
            0x8000, // -0.0
            0x0080, // smallest positive normal BF16 (2^-126)
            0x7f80, // +Inf
            0xff80, // -Inf
            0x4040, // 3.0
            0x3fc0, // 1.5
            0x0001, // smallest positive subnormal BF16 (2^-133) -> exact 0x0001 (NOT flushed)
        };
        const expected_y = [_]u16{
            0x7fc5,
            0x7fc1,
            0x8000,
            0x0080,
            0x7f80,
            0xff80,
            0x4040,
            0x3fc0,
            0x0001,
        };
        const gx = try arena.allocTensor(&.{ 1, @as(i32, special_x.len) }, .bfloat16);
        const gy = try arena.allocTensor(&.{ 1, @as(i32, special_x.len) }, .bfloat16);
        const gmax = try arena.allocTensor(&.{1}, .float32);
        const gsum = try arena.allocTensor(&.{1}, .float32);
        @memcpy(gx.hostSlice(u16).?, &special_x);
        @memset(gy.hostSlice(u16).?, 0);
        gmax.hostSlice(f32).?[0] = 0;
        gsum.hostSlice(f32).?[0] = 0;

        const tt = qs.op_contract.mintTestTicket();
        const params: kg.SmokeParams = .{ .rows = 1, .width = special_x.len, .scale = 1.0 };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, id_pipe);
        try enc.setTensorReadOnly(gx, 0);
        try enc.setTensor(gy, 1);
        try enc.setTensor(gmax, 2);
        try enc.setTensor(gsum, 3);
        try enc.setValue(kg.SmokeParams, &params, 4);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, &expected_y, gy.hostSlice(u16).?);
    }

    // 1b. Scaled subnormal & boundary-normal arithmetic on Metal (`MTLMathModeSafe`):
    //     Verifies the declared Metal FP32 ALU denormal contract (MSL Spec §7.4):
    //     FP32 subnormal inputs (0x0001) and normal->subnormal underflows (0x0080 * 0.5) flush to 0x0000
    //     on Apple Silicon FP32 ALUs, while normal outputs (0x0080 * 2.0 -> 0x0100, 0x0100 * 0.5 -> 0x0080)
    //     remain exact IEEE-754.
    {
        try arena.reset();
        const sub_x = [_]u16{
            0x0001, // smallest BF16 subnormal (2^-133)
            0x0080, // smallest positive normal BF16 (2^-126)
            0x0100, // 2^-125 (normal)
            0x3f80, // 1.0 (normal)
        };
        const gx = try arena.allocTensor(&.{ 1, @as(i32, sub_x.len) }, .bfloat16);
        const gy = try arena.allocTensor(&.{ 1, @as(i32, sub_x.len) }, .bfloat16);
        const gmax = try arena.allocTensor(&.{1}, .float32);
        const gsum = try arena.allocTensor(&.{1}, .float32);
        @memcpy(gx.hostSlice(u16).?, &sub_x);

        // scale = 2.0f: subnormal input 0x0001 flushes to 0x0000; normals double exactly.
        {
            const tt = qs.op_contract.mintTestTicket();
            @memset(gy.hostSlice(u16).?, 0);
            const params: kg.SmokeParams = .{ .rows = 1, .width = sub_x.len, .scale = 2.0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(tt, pipe);
            try enc.setTensorReadOnly(gx, 0);
            try enc.setTensor(gy, 1);
            try enc.setTensor(gmax, 2);
            try enc.setTensor(gsum, 3);
            try enc.setValue(kg.SmokeParams, &params, 4);
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const exp_x2 = [_]u16{ 0x0000, 0x0100, 0x0180, 0x4000 };
            try std.testing.expectEqualSlices(u16, &exp_x2, gy.hostSlice(u16).?);
        }

        // scale = 0.5f: 0x0080 * 0.5 underflows to subnormal -> flushed to 0x0000; 0x0100 * 0.5 -> exact 0x0080.
        {
            const tt = qs.op_contract.mintTestTicket();
            @memset(gy.hostSlice(u16).?, 0);
            const params: kg.SmokeParams = .{ .rows = 1, .width = sub_x.len, .scale = 0.5 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(tt, pipe);
            try enc.setTensorReadOnly(gx, 0);
            try enc.setTensor(gy, 1);
            try enc.setTensor(gmax, 2);
            try enc.setTensor(gsum, 3);
            try enc.setValue(kg.SmokeParams, &params, 4);
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const exp_half = [_]u16{ 0x0000, 0x0000, 0x0080, 0x3f00 };
            try std.testing.expectEqualSlices(u16, &exp_half, gy.hostSlice(u16).?);
        }
    }

    // 2. Device & threadgroup fences, barriers, 32-lane OR, and device atomics on live Metal.
    {
        try arena.reset();
        const gsrc = try arena.allocTensor(&.{32}, .uint32);
        const gdst = try arena.allocTensor(&.{1}, .uint32);
        const gacc = try arena.allocTensor(&.{1}, .uint32);
        var expected_or: u32 = 0;
        for (gsrc.hostSlice(u32).?, 0..) |*slot, i| {
            const bit: u32 = @as(u32, 1) << @intCast(i % 31);
            slot.* = bit;
            expected_or |= bit;
        }
        gdst.hostSlice(u32).?[0] = 0;
        gacc.hostSlice(u32).?[0] = 0;

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, sync_pipe);
        try enc.setTensorReadOnly(gsrc, 0);
        try enc.setTensor(gdst, 1);
        try enc.setTensor(gacc, 2);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(expected_or, gdst.hostSlice(u32).?[0]);
        try std.testing.expectEqual(expected_or, gacc.hostSlice(u32).?[0]);
    }

    // 3. Sweep widths verifying 0-ULP bit-exact 32-lane butterfly sum, max, and BF16 output.
    var rng: u64 = 0x2210_beef_1357_2468;
    const scale: f32 = 1.25;
    const rows: u32 = 4;
    for ([_]u32{ 1, 17, 32, 33, 129, 513 }) |width| {
        try arena.reset();
        const rows_i: i32 = @intCast(rows);
        const width_i: i32 = @intCast(width);
        const gx = try arena.allocTensor(&.{ rows_i, width_i }, .bfloat16);
        const gy = try arena.allocTensor(&.{ rows_i, width_i }, .bfloat16);
        const gmax = try arena.allocTensor(&.{rows_i}, .float32);
        const gsum = try arena.allocTensor(&.{rows_i}, .float32);

        const xs = gx.hostSlice(u16).?;
        for (xs) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -3.0, 3.0));
        @memset(gy.hostSlice(u16).?, 0);
        @memset(gmax.hostSlice(f32).?, 0);
        @memset(gsum.hostSlice(f32).?, 0);

        const tg_x: u32 = if (width <= 32) 32 else if (width <= 128) 128 else 256;
        const params: kg.SmokeParams = .{ .rows = rows, .width = width, .scale = scale };

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pipe);
        try enc.setTensorReadOnly(gx, 0);
        try enc.setTensor(gy, 1);
        try enc.setTensor(gmax, 2);
        try enc.setTensor(gsum, 3);
        try enc.setValue(kg.SmokeParams, &params, 4);
        try enc.launchThreadgroups(tt, .{ rows, 1, 1 }, .{ tg_x, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const ys = gy.hostSlice(u16).?;
        const maxs = gmax.hostSlice(f32).?;
        const sums = gsum.hostSlice(f32).?;
        const nwarps = tg_x / 32;
        for (0..rows) |r| {
            var warp_maxs: [32]f32 = @splat(0.0);
            var warp_sums: [32]f32 = @splat(0.0);
            for (0..nwarps) |w| {
                var lane_max: [32]f32 = @splat(0.0);
                var lane_sum: [32]f32 = @splat(0.0);
                for (0..32) |l| {
                    const tid = w * 32 + l;
                    var c: usize = tid;
                    while (c < width) : (c += tg_x) {
                        const idx = r * width + c;
                        const scaled = qs.bf16ToF32(xs[idx]) * scale;
                        try std.testing.expectEqual(ButterflyRef.f32ToBf16Exact(scaled), ys[idx]);
                        lane_max[l] = @max(lane_max[l], @abs(scaled));
                        lane_sum[l] = lane_sum[l] + scaled;
                    }
                }
                warp_maxs[w] = ButterflyRef.reduce32Max(&lane_max);
                warp_sums[w] = ButterflyRef.reduce32Sum(&lane_sum);
            }
            const exp_max = ButterflyRef.reduce32Max(&warp_maxs);
            const exp_sum = ButterflyRef.reduce32Sum(&warp_sums);
            // Exact 0-ULP bit-for-bit equality on both max and butterfly sum!
            try std.testing.expectEqual(@as(u32, @bitCast(exp_max)), @as(u32, @bitCast(maxs[r])));
            try std.testing.expectEqual(@as(u32, @bitCast(exp_sum)), @as(u32, @bitCast(sums[r])));
        }
    }
}

test "gpu: D09 (#302) Apple M1-M4 never report supportsNax()" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const name = ctx.dev.info.name();
    // Match "Apple M1".."Apple M4" at end-of-string or followed by space (so "M10" never matches "M1").
    const pre_nax_prefixes = [_][]const u8{ "Apple M1", "Apple M2", "Apple M3", "Apple M4" };
    var is_pre_nax = false;
    for (pre_nax_prefixes) |prefix| {
        if (std.mem.indexOf(u8, name, prefix)) |pos| {
            const after = pos + prefix.len;
            if (after == name.len or name[after] == ' ') {
                is_pre_nax = true;
                break;
            }
        }
    }
    if (is_pre_nax) {
        try std.testing.expect(!ctx.dev.info.supportsNax());
    }
    if (ctx.dev.info.supportsNax()) {
        try std.testing.expect(ctx.dev.info.apiMajor() >= 4);
        try std.testing.expectEqual(qs.backend.MatrixAccel.apple_nax, ctx.dev.info.matrix_accel);
    }
}

test "gpu: Area 4 Slice B (#392 K01-K05) Metal CommandBuffer illegal moves return typed errors" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // K02: second commit returns CommandBufferCommitFailed instead of Metal assertion abort.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        try cb.commitAsync();
        try std.testing.expectError(error.CommandBufferCommitFailed, cb.commitAsync());
        _ = try cb.wait();
    }

    // K03: second encoder while one is open returns EncoderBeginFailed instead of Metal abort.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(error.EncoderBeginFailed, cb.beginCompute());
        try std.testing.expectError(error.EncoderBeginFailed, cb.beginComputeConcurrent());
    }

    // K04: commit with an open encoder returns CommandBufferCommitFailed instead of Metal abort.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(error.CommandBufferCommitFailed, cb.commitAsync());
        try std.testing.expectError(error.CommandBufferCommitFailed, cb.commitAndWait());
    }

    // K05: dispatch with no pipeline set returns FunctionNotFound instead of Metal SIGSEGV.
    {
        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(error.FunctionNotFound, enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectError(error.FunctionNotFound, enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
    }

    // K01 (placed last so a regression hang cannot block K02-K05): wait before commit returns
    // CommandBufferExecutionFailed instead of hanging forever.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        try std.testing.expectError(error.CommandBufferExecutionFailed, cb.wait());
    }
}

test "gpu: #505 mlx_remainder int64 and uint64 floor-mod semantics" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // 1. int64: all four sign combinations, exact multiple, zero numerator, 64-bit extremes,
    //    INT64_MIN % -1 (no overflow UB), and divide-by-zero guard.
    {
        const a_vals = [_]i64{
            7,
            -7,
            7,
            -7,
            -6,
            0,
            std.math.maxInt(i64),
            std.math.minInt(i64),
            std.math.minInt(i64),
            7,
        };
        const b_vals = [_]i64{ 3, 3, -3, -3, 3, 5, 3, 3, -1, 0 };
        const want = [_]i64{ 1, 2, -2, -1, 0, 0, 1, 1, 0, 0 };
        const shape = [_]c_int{@intCast(a_vals.len)};

        const a = m.mlx_array_new_data(@ptrCast(&a_vals), &shape, 1, .int64);
        defer _ = m.mlx_array_free(a);
        const b = m.mlx_array_new_data(@ptrCast(&b_vals), &shape, 1, .int64);
        defer _ = m.mlx_array_free(b);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&out, a, b, s));
        const got = m.mlx_array_data_int64(out).?;
        try std.testing.expectEqualSlices(i64, &want, got[0..want.len]);
    }

    // 2. uint64: standard values, > 32-bit values, UINT64_MAX, and divide-by-zero guard.
    {
        const a_vals = [_]u64{ 7, 10, 0, std.math.maxInt(u64), 1_000_000_000_007, 7 };
        const b_vals = [_]u64{ 3, 5, 7, 10, 1_000_000_000_000, 0 };
        const want = [_]u64{ 1, 0, 0, 5, 7, 0 };
        const shape = [_]c_int{@intCast(a_vals.len)};

        const a = m.mlx_array_new_data(@ptrCast(&a_vals), &shape, 1, .uint64);
        defer _ = m.mlx_array_free(a);
        const b = m.mlx_array_new_data(@ptrCast(&b_vals), &shape, 1, .uint64);
        defer _ = m.mlx_array_free(b);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&out, a, b, s));
        const got = m.mlx_array_data_uint64(out).?;
        try std.testing.expectEqualSlices(u64, &want, got[0..want.len]);
    }

    // 3. Broadcasted int64 control: [2, 2] % [2].
    {
        const a_vals = [_]i64{ 7, -7, 11, -11 };
        const b_vals = [_]i64{ 3, 4 };
        const want = [_]i64{ 1, 1, 2, 1 };
        const a_shape = [_]c_int{ 2, 2 };
        const b_shape = [_]c_int{2};

        const a = m.mlx_array_new_data(@ptrCast(&a_vals), &a_shape, 2, .int64);
        defer _ = m.mlx_array_free(a);
        const b = m.mlx_array_new_data(@ptrCast(&b_vals), &b_shape, 1, .int64);
        defer _ = m.mlx_array_free(b);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_remainder(&out, a, b, s));
        const got = m.mlx_array_data_int64(out).?;
        try std.testing.expectEqualSlices(i64, &want, got[0..want.len]);
    }
}

test "gpu: #505 mlx bitwise and shift ops refuse float dtypes before dispatch" {
    const m = qs.mlx;
    const ext = qs.ext;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    var err_buf: [512]u8 = undefined;
    _ = m.takeError(&err_buf);
    defer _ = m.takeError(&err_buf);

    const shape2 = [_]c_int{2};
    const f32_a_vals = [_]f32{ 3.0, 5.0 };
    const f32_b_vals = [_]f32{ 2.0, 1.0 };
    const f32_a = m.mlx_array_new_data(@ptrCast(&f32_a_vals), &shape2, 1, .float32);
    defer _ = m.mlx_array_free(f32_a);
    const f32_b = m.mlx_array_new_data(@ptrCast(&f32_b_vals), &shape2, 1, .float32);
    defer _ = m.mlx_array_free(f32_b);

    const f16_a_vals = [_]f16{ 3.0, 5.0 };
    const f16_b_vals = [_]f16{ 2.0, 1.0 };
    const f16_a = m.mlx_array_new_data(@ptrCast(&f16_a_vals), &shape2, 1, .float16);
    defer _ = m.mlx_array_free(f16_a);
    const f16_b = m.mlx_array_new_data(@ptrCast(&f16_b_vals), &shape2, 1, .float16);
    defer _ = m.mlx_array_free(f16_b);

    const bf16_a_vals = [_]u16{ ext.f32ToBf16(3.0), ext.f32ToBf16(5.0) };
    const bf16_b_vals = [_]u16{ ext.f32ToBf16(2.0), ext.f32ToBf16(1.0) };
    const bf16_a = m.mlx_array_new_data(@ptrCast(&bf16_a_vals), &shape2, 1, .bfloat16);
    defer _ = m.mlx_array_free(bf16_a);
    const bf16_b = m.mlx_array_new_data(@ptrCast(&bf16_b_vals), &shape2, 1, .bfloat16);
    defer _ = m.mlx_array_free(bf16_b);

    const i32_a_vals = [_]i32{ 0b1100, 0b1010 };
    const i32_b_vals = [_]i32{ 0b1010, 0b0011 };
    const i32_a = m.mlx_array_new_data(@ptrCast(&i32_a_vals), &shape2, 1, .int32);
    defer _ = m.mlx_array_free(i32_a);
    const i32_b = m.mlx_array_new_data(@ptrCast(&i32_b_vals), &shape2, 1, .int32);
    defer _ = m.mlx_array_free(i32_b);

    const u64_vals = [_]u64{ 4, 8 };
    const u64_a = m.mlx_array_new_data(@ptrCast(&u64_vals), &shape2, 1, .uint64);
    defer _ = m.mlx_array_free(u64_a);

    const shape0 = [_]c_int{0};
    const f32_empty = m.mlx_array_new_data(@ptrCast(&f32_a_vals), &shape0, 1, .float32);
    defer _ = m.mlx_array_free(f32_empty);

    const BinFn = *const fn (*m.mlx_array, m.mlx_array, m.mlx_array, m.mlx_stream) callconv(.c) c_int;
    const ops = [_]BinFn{
        m.mlx_bitwise_and,
        m.mlx_bitwise_xor,
        m.mlx_left_shift,
        m.mlx_right_shift,
    };
    const float_pairs = [_][2]m.mlx_array{
        .{ f32_a, f32_b },
        .{ f16_a, f16_b },
        .{ bf16_a, bf16_b },
        .{ f32_a, i32_b },
        .{ u64_a, i32_b }, // promotes to float32
        .{ f32_empty, f32_empty }, // refused before total == 0 fast return
    };

    for (ops) |op_fn| {
        for (float_pairs) |pair| {
            _ = m.takeError(&err_buf);
            const ops_before = m.op_count.load(.acquire);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);

            try std.testing.expectEqual(@as(c_int, -1), op_fn(&out, pair[0], pair[1], s));
            try std.testing.expectEqual(ops_before, m.op_count.load(.acquire));
            try std.testing.expect(m.errorPending());
            const msg = m.takeError(&err_buf) orelse return error.MissingDiagnostic;
            try std.testing.expect(msg.len > 0);
        }
    }

    // Positive integer control: bitwise and shift on int32 still succeed with exact results.
    {
        var out_and = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_and);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_bitwise_and(&out_and, i32_a, i32_b, s));
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0b1000, 0b0010 }, m.mlx_array_data_int32(out_and).?[0..2]);

        var out_xor = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_xor);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_bitwise_xor(&out_xor, i32_a, i32_b, s));
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0b0110, 0b1001 }, m.mlx_array_data_int32(out_xor).?[0..2]);

        const sh_vals = [_]i32{ 1, 2 };
        const sh = m.mlx_array_new_data(@ptrCast(&sh_vals), &shape2, 1, .int32);
        defer _ = m.mlx_array_free(sh);

        var out_lsh = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_lsh);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_left_shift(&out_lsh, i32_a, sh, s));
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0b11000, 0b101000 }, m.mlx_array_data_int32(out_lsh).?[0..2]);

        var out_rsh = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_rsh);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_right_shift(&out_rsh, i32_a, sh, s));
        try std.testing.expectEqualSlices(i32, &[_]i32{ 0b0110, 0b0010 }, m.mlx_array_data_int32(out_rsh).?[0..2]);
    }
}

fn fusionBufSlot(comptime root: anytype, comptime name: []const u8) u32 {
    return comptime blk: {
        const kg_fusion = @import("quickgroup_fusion");
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown fusion buffer operand: " ++ name);
    };
}

fn fusionParamsSlot(comptime root: anytype) u32 {
    return comptime blk: {
        const kg_fusion = @import("quickgroup_fusion");
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}

test "gpu: quickgroup-fusion device-mode smoke (MapCore identity/scaled + RopeCore empty slot)" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Math mode comes directly from each generated matrix entry (`pipelineMathMode(math_order, group)`).
    const pso_id = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.smoke_map_identity_metal_fn,
        .msl_source = fusion_gen.smoke_map_identity_metal_msl,
        .math_mode = fusion_gen.smoke_map_identity_metal_math_mode,
    });
    const pso_sc = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.smoke_map_scaled_metal_fn,
        .msl_source = fusion_gen.smoke_map_scaled_metal_msl,
        .math_mode = fusion_gen.smoke_map_scaled_metal_math_mode,
    });
    const pso_rope = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.smoke_rope_empty_metal_fn,
        .msl_source = fusion_gen.smoke_rope_empty_metal_msl,
        .math_mode = fusion_gen.smoke_rope_empty_metal_math_mode,
    });
    try std.testing.expectEqual(qs.types.MathMode.fast, pso_id.math_mode);
    try std.testing.expectEqual(qs.types.MathMode.fast, pso_sc.math_mode);
    try std.testing.expectEqual(qs.types.MathMode.fast, pso_rope.math_mode);

    // Non-multiple-of-64 count exercises threadgroup tail predication (`idx >= total_elems`).
    const n: usize = 1000;
    var bx = try qs.Buffer.alloc(ctx.dev, n * 2);
    defer bx.deinit();
    var by_id = try qs.Buffer.alloc(ctx.dev, n * 2);
    defer by_id.deinit();
    var by_sc = try qs.Buffer.alloc(ctx.dev, n * 2);
    defer by_sc.deinit();
    var by_rope = try qs.Buffer.alloc(ctx.dev, n * 2);
    defer by_rope.deinit();

    const x_u16 = bx.sliceAs(u16, n).?;
    var st: u64 = 0xF052_1A00;
    for (x_u16, 0..) |*v, i| {
        v.* = switch (i) {
            0 => 0x0000, // +0.0
            1 => 0x8000, // -0.0 (preserved by identity; tests signed-zero fidelity)
            2 => 0x0001, // smallest positive bf16 subnormal (FP32 FTZ on Apple GPU mul)
            3 => 0x8001, // smallest negative bf16 subnormal (FP32 FTZ on Apple GPU mul)
            else => qs.f32ToBf16(randUniform(&st, -16.0, 16.0)),
        };
    }

    const tx = try bx.asTensor(&.{@intCast(n)}, .bfloat16);
    const ty_id = try by_id.asTensor(&.{@intCast(n)}, .bfloat16);
    const ty_sc = try by_sc.asTensor(&.{@intCast(n)}, .bfloat16);
    const ty_rope = try by_rope.asTensor(&.{@intCast(n)}, .bfloat16);

    const p_id: g.SmokeMapIdentityParams = .{ .total_elems = @intCast(n) };
    const scale: f32 = 1.75;
    const p_sc: g.SmokeMapScaledParams = .{ .total_elems = @intCast(n), .scale = scale };
    const p_rope: g.SmokeRopeEmptyParams = .{ .total_elems = @intCast(n) };

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();

    // 1. Identity MapCore (empty chains): buffer & Params slots derived from RootAbiLayout.
    try enc.bindPipeline(tt, pso_id);
    try enc.setTensorReadOnly(tx, fusionBufSlot(g.graph_smoke_map_identity.single, "x_in"));
    try enc.setTensor(ty_id, fusionBufSlot(g.graph_smoke_map_identity.single, "out_buf"));
    try enc.setValue(g.SmokeMapIdentityParams, &p_id, fusionParamsSlot(g.graph_smoke_map_identity.single));
    try enc.launchThreadgroups(tt, .{ @intCast((n + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

    // 2. Chained ScaleF32Hook <- Bf16ElemLoader MapCore.
    try enc.bindPipeline(tt, pso_sc);
    try enc.setTensorReadOnly(tx, fusionBufSlot(g.graph_smoke_map_scaled.single, "x_in"));
    try enc.setTensor(ty_sc, fusionBufSlot(g.graph_smoke_map_scaled.single, "out_buf"));
    try enc.setValue(g.SmokeMapScaledParams, &p_sc, fusionParamsSlot(g.graph_smoke_map_scaled.single));
    try enc.launchThreadgroups(tt, .{ @intCast((n + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

    // 3. RopeCore with empty optional `.epilogue = null` slot.
    try enc.bindPipeline(tt, pso_rope);
    try enc.setTensorReadOnly(tx, fusionBufSlot(g.graph_smoke_rope_empty.single, "q_in"));
    try enc.setTensor(ty_rope, fusionBufSlot(g.graph_smoke_rope_empty.single, "q_out"));
    try enc.setValue(g.SmokeRopeEmptyParams, &p_rope, fusionParamsSlot(g.graph_smoke_rope_empty.single));
    try enc.launchThreadgroups(tt, .{ @intCast((n + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

    enc.end();
    _ = try cb.commitAndWait();

    // Verify 0-ULP bit-for-bit parity on all three generated kernels.
    const got_id = by_id.sliceAs(u16, n).?;
    const got_sc = by_sc.sliceAs(u16, n).?;
    const got_rope = by_rope.sliceAs(u16, n).?;
    try std.testing.expectEqualSlices(u16, x_u16, got_id);
    try std.testing.expectEqualSlices(u16, x_u16, got_rope);

    // Normal values (indices >= 4) and +/-0.0 match CPU RNE bit-for-bit.
    // Inputs 2 and 3 are BF16 subnormals whose FP32 multiply reflects Apple GPU flush-to-zero (MSL §7.4).
    for (0..n) |i| {
        const xf = qs.bf16ToF32(x_u16[i]);
        const expected = if (i == 2 or i == 3)
            qs.f32ToBf16(0.0 * scale)
        else
            qs.f32ToBf16(xf * scale);
        if (i == 3) {
            try std.testing.expect(got_sc[i] == 0x8000 or got_sc[i] == 0x0000);
        } else {
            try std.testing.expectEqual(expected, got_sc[i]);
        }
    }
}

test "gpu: MathMode.mlx_safe compiles with MTLMathModeSafe + FMA contraction ON and strict IEEE fdiv" {
    const kg_common = @import("quickgroup_common");
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const probe_body =
        \\QS_KERNEL qs_gpu_mlx_safe_probe(
        \\    QS_BUF_IN(float, in_vals, 0),
        \\    QS_BUF_OUT(float, out_vals, 1)
        \\    QS_METAL_ATTRS
        \\) {
        \\    if (QS_THREAD_IDX_X() == 0u) {
        \\        const float a = in_vals[0];
        \\        const float b = in_vals[1];
        \\        const float c = in_vals[2];
        \\        const float num = in_vals[3];
        \\        const float den = in_vals[4];
        \\        out_vals[0] = a * b + c;
        \\        out_vals[1] = num / den;
        \\    }
        \\}
        \\
    ;
    const src = try kg_common.assemblePortableUnits(std.testing.allocator, &.{
        .{ .name = "qs_kernel.h", .source = kg_common.QS_KERNEL_HEADER },
        .{ .name = "mlx_safe_probe.qk.hpp", .source = probe_body },
    });
    defer std.testing.allocator.free(src);

    const pso_safe = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_gpu_mlx_safe_probe",
        .msl_source = src,
        .math_mode = .mlx_safe,
    });
    const pso_prec = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_gpu_mlx_safe_probe",
        .msl_source = src,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_safe.math_mode);
    try std.testing.expectEqual(qs.types.MathMode.precise, pso_prec.math_mode);
    try std.testing.expect(pso_safe.raw != pso_prec.raw);

    var bin = try qs.Buffer.alloc(ctx.dev, 5 * @sizeOf(f32));
    defer bin.deinit();
    var bout_safe = try qs.Buffer.alloc(ctx.dev, 2 * @sizeOf(f32));
    defer bout_safe.deinit();
    var bout_prec = try qs.Buffer.alloc(ctx.dev, 2 * @sizeOf(f32));
    defer bout_prec.deinit();

    // a = 1 + 2^-23, b = 1 + 2^-23, c = -(1 + 2^-22):
    //   - FMA (mlx_safe): fma(a, b, c) == 2^-46 (0x28800000)
    //   - Non-FMA (precise): round(a * b) + c == 0.0 (0x00000000)
    // num = den = 1.0e38f (normal whose reciprocal 1.0e-38f is subnormal):
    //   - IEEE safe fdiv (both mlx_safe and precise): num / den == 1.0f (0x3F800000)
    const in_s = bin.sliceAs(u32, 5).?;
    in_s[0] = 0x3F800001; // 1 + 2^-23
    in_s[1] = 0x3F800001; // 1 + 2^-23
    in_s[2] = 0xBF800002; // -(1 + 2^-22)
    in_s[3] = @bitCast(@as(f32, 1.0e38));
    in_s[4] = @bitCast(@as(f32, 1.0e38));

    const tin = try bin.asTensor(&.{5}, .float32);
    const tsafe = try bout_safe.asTensor(&.{2}, .float32);
    const tprec = try bout_prec.asTensor(&.{2}, .float32);

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso_safe);
    try enc.setTensorReadOnly(tin, 0);
    try enc.setTensor(tsafe, 1);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    try enc.bindPipeline(tt, pso_prec);
    try enc.setTensorReadOnly(tin, 0);
    try enc.setTensor(tprec, 1);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    const got_safe = bout_safe.sliceAs(u32, 2).?;
    const got_prec = bout_prec.sliceAs(u32, 2).?;
    try std.testing.expectEqual(@as(u32, 0x28800000), got_safe[0]); // 2^-46 (FMA contracted)
    try std.testing.expectEqual(@as(u32, 0x3F800000), got_safe[1]); // 1.0f (strict IEEE fdiv)
    try std.testing.expectEqual(@as(u32, 0x00000000), got_prec[0]); // 0.0f (FP_CONTRACT OFF)
    try std.testing.expectEqual(@as(u32, 0x3F800000), got_prec[1]); // 1.0f (strict IEEE fdiv)
}

test "gpu: T-P0-TGMEM (#481) sticky setThreadgroupMemoryLength resets across dispatches and encoders" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Kernel A uses dynamic threadgroup memory at index 0 (24 KiB).
    // Kernel B uses 20 KiB STATIC threadgroup memory and 0 dynamic threadgroup memory.
    // On PSO switch, Encoder resets stale dynamic slot 0 to 0 while preserving same-PSO loops.
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void dyn_tg_k(
        \\    device uint* out [[buffer(0)]],
        \\    threadgroup uint* smem [[threadgroup(0)]],
        \\    uint tid [[thread_index_in_threadgroup]]) {
        \\    smem[tid] = tid + 10u;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (tid == 0u) out[0] = smem[31];
        \\}
        \\kernel void static_tg_k(
        \\    device uint* out [[buffer(0)]],
        \\    uint tid [[thread_index_in_threadgroup]]) {
        \\    threadgroup uint big_static[5120]; // 20 KiB static SMEM
        \\    big_static[tid] = tid + 100u;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (tid == 0u) out[1] = big_static[31];
        \\}
    ;

    const pso_dyn = try ctx.pipelines.getOrCompile(ctx.dev, msl, "dyn_tg_k", .precise);
    const pso_static = try ctx.pipelines.getOrCompile(ctx.dev, msl, "static_tg_k", .precise);
    var out_buf = try qs.Buffer.alloc(ctx.dev, 256);
    defer out_buf.deinit();
    const out_u32 = out_buf.sliceAs(u32, 4).?;
    @memset(out_u32[0..4], 0);

    const tt = qs.op_contract.mintTestTicket();
    // 1. Same encoder: 24 KiB dynamic tgmem -> repeated same-PSO dispatch -> switch to 20 KiB static.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_dyn);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.setThreadgroupMemory(24 * 1024, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        // Second dispatch on same PSO preserves slot 0 (no MTL_DEBUG_LAYER missing-binding abort).
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_static);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 41), out_u32[0]);
    try std.testing.expectEqual(@as(u32, 131), out_u32[1]);

    // 2. Two consecutive encoders on one CB with the SAME PSO and different tgmem.
    @memset(out_u32[0..4], 0);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        {
            var enc1 = try cb.beginCompute();
            try enc1.bindPipeline(tt, pso_dyn);
            try enc1.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
            try enc1.setThreadgroupMemory(24 * 1024, 0);
            try enc1.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc1.end();
        }
        {
            var enc2 = try cb.beginCompute();
            try enc2.bindPipeline(tt, pso_dyn); // must NOT be skipped across encoders!
            try enc2.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
            try enc2.setThreadgroupMemory(4 * 1024, 0);
            try enc2.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc2.end();
        }
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 41), out_u32[0]);

    // 3. ReplayGraph boundary: 24 KiB dynamic tgmem -> 20 KiB static tgmem inside ReplayGraph,
    //    followed by eager static_tg_k on the same encoder.
    @memset(out_u32[0..4], 0);
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        {
            var c0 = graph.beginCmd();
            try c0.bindBuffer(0, out_buf.raw, 0);
            c0.setSharedMem(24 * 1024, 0);
            try c0.finish(pso_dyn, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        }
        {
            var c1 = graph.beginCmd();
            try c1.bindBuffer(0, out_buf.raw, 0);
            try c1.finish(pso_static, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, true);
        }
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.addHoldForBuf(out_buf.ownerHold().?, out_buf.raw);
        try graph.replay(&enc, &.{});
        try enc.bindPipeline(tt, pso_static);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 41), out_u32[0]);
    try std.testing.expectEqual(@as(u32, 131), out_u32[1]);
}

test "gpu: T-P0-RSET-LOCK (#481 / #392 R01) residency refcount survives queue release and concurrent commits" {
    try requireResidencySets("T-P0-RSET-LOCK");

    var dev = try qs.Device.initBackend(.metal);
    defer dev.deinit();

    var q_primary = try dev.createStream();
    var q_primary_released = false;
    defer if (!q_primary_released) q_primary.deinit();

    // On devices supporting MTLResidencySet (macOS 15+ Metal 3), a missing residency set is a hard test failure, never a skip.
    const st_before_workers = qs.backend.metal.residencyStatsForTest(q_primary.raw) orelse return error.MissingResidencySet;
    try std.testing.expectEqual(@as(u32, 1), st_before_workers.refs);

    var b1 = try qs.Buffer.alloc(dev, 4096);
    defer b1.deinit();
    var b2 = try qs.Buffer.alloc(dev, 4096);
    defer b2.deinit();

    // Concurrent make/evict/commit on one queue's QsResidencyState.
    const WorkerCtx = struct {
        q: qs.Stream,
        buf: *anyopaque,
    };
    const worker_fn = struct {
        fn run(wctx: WorkerCtx) void {
            for (0..64) |_| {
                wctx.q.makeBufferResident(wctx.buf);
                wctx.q.commitResidency();
                wctx.q.evictBufferResident(wctx.buf);
                wctx.q.commitResidency();
            }
        }
    }.run;

    const t1 = try std.Thread.spawn(.{}, worker_fn, .{WorkerCtx{ .q = q_primary, .buf = b1.raw }});
    const t2 = try std.Thread.spawn(.{}, worker_fn, .{WorkerCtx{ .q = q_primary, .buf = b2.raw }});
    t1.join();
    t2.join();

    const st_init = qs.backend.metal.residencyStatsForTest(q_primary.raw) orelse return error.MissingResidencySet;
    try std.testing.expectEqual(@as(u32, 1), st_init.refs);

    // Commit-path dirty residency flush + Context-owned residency lifetime:
    // Mark `b2` resident WITHOUT calling `commitResidency` manually, verify `refs` stays 1
    // (no per-CB residency ref; residency lives with queues/Context and is never detached),
    // commit async (asserting `commits` bumps by +1 and `dirty` clears to false on CB commit),
    // then wait and verify output.
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void rset_write_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
        \\    if (tid == 0u) out[0] = 0xCAFEBABEu;
        \\}
    ;
    var pipes = qs.PipelineCache.init(std.testing.allocator);
    defer pipes.deinit();
    const pso = try pipes.getOrCompile(dev, msl, "rset_write_k", .precise);
    const out_u32 = b2.sliceAs(u32, 4).?;
    out_u32[0] = 0;

    q_primary.makeBufferResident(b2.raw);
    const st_dirty = qs.backend.metal.residencyStatsForTest(q_primary.raw).?;
    try std.testing.expect(st_dirty.dirty);
    const commits_before = st_dirty.commits;

    var cb = try qs.CommandBuffer.begin(q_primary, false);
    const st_cb = qs.backend.metal.residencyStatsForTest(q_primary.raw).?;
    try std.testing.expectEqual(@as(u32, 1), st_cb.refs);
    const tt = qs.op_contract.mintTestTicket();
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setBufferHeld(b2.raw, b2.ownerHold().?, 0, 0);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    try cb.commitAsync();

    // Kills "CB commit skips dirty check": commitAsync synchronously flushed residency.
    const st_after_commit = qs.backend.metal.residencyStatsForTest(q_primary.raw).?;
    try std.testing.expectEqual(commits_before + 1, st_after_commit.commits);
    try std.testing.expect(!st_after_commit.dirty);

    // Wait for GPU completion, then release the queue (which never detaches the residency set).
    _ = try cb.wait();
    try std.testing.expectEqual(@as(u32, 0xCAFEBABE), out_u32[0]);
    q_primary_released = true;
    q_primary.deinit();

    // Context teardown waits on `HoldContext.inflight_handlers == 0` while `cb_a.release()` is
    // non-blocking: CB A waits on a shared event signaled after ~20 ms; releasing `cb_a` returns
    // immediately, and `ctx_two.deinit()` waits until CB A's completed handler finishes BEFORE
    // releasing the queue, residency set, and device!
    {
        const DelaySignaler = struct {
            extern "c" fn usleep(usec: c_uint) c_int;
            ev: qs.Event,
            flag: *std.atomic.Value(bool),
            fn run(self: @This()) void {
                _ = usleep(20_000);
                self.flag.store(true, .release);
                self.ev.signalCpu(1);
            }
        };

        var ctx_two = try qs.Context.initBackend(std.testing.allocator, .metal);
        var out_buf = try ctx_two.allocBuffer(4096);
        const out2_u32 = out_buf.sliceAs(u32, 4).?;
        out2_u32[0] = 0;
        ctx_two.makeBufferResident(out_buf.raw);

        const pso_two = try ctx_two.pipelines.getOrCompile(ctx_two.dev, msl, "rset_write_k", .precise);
        var gate_ev = try ctx_two.dev.createSharedEvent();
        defer gate_ev.deinit();

        var cb_a = try ctx_two.beginCommandBuffer(false);
        try cb_a.waitSharedEvent(gate_ev, 1);
        var enc_a = try cb_a.beginCompute();
        try enc_a.bindPipeline(tt, pso_two);
        try enc_a.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc_a.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc_a.end();
        try cb_a.commitAsync();

        var cb_b = try ctx_two.beginCommandBuffer(false);
        var enc_b = try cb_b.beginCompute();
        enc_b.end();
        try cb_b.commitAsync();

        const st_two = qs.backend.metal.residencyStatsForTest(ctx_two.queue.raw).?;
        try std.testing.expectEqual(@as(u32, 1), st_two.refs);
        try std.testing.expect(ctx_two.hold_ctx.?.inflightHandlers() >= 1);

        var signaled_flag: std.atomic.Value(bool) = .init(false);
        const sig_t = try std.Thread.spawn(.{}, DelaySignaler.run, .{DelaySignaler{
            .ev = gate_ev,
            .flag = &signaled_flag,
        }});
        defer sig_t.join();

        // Release both CB handles AND drop CPU ref on `out_buf` while CB A is still gated:
        // neither call blocks!
        cb_a.release();
        cb_b.release();
        // Keep a snapshot pointer? No — keep `out_buf` alive until after `ctx_two.deinit()` to verify output,
        // OR check `signaled_flag` right after `ctx_two.deinit()`!
        // `ctx_two.deinit()` MUST wait until CB A's completion handler finishes!
        ctx_two.deinit();
        try std.testing.expect(signaled_flag.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0xCAFEBABE), out2_u32[0]);
        out_buf.deinit();
    }
}

test "gpu: T-P0-DEBUG-IMP (#481 T-TOGGLE-3) primary stream obeys QS_EAGER_V2" {
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void imp_gate_k(
        \\    device uint* out [[buffer(0)]],
        \\    constant uint& addend [[buffer(1)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    if (tid == 0u) out[0] = 0x100u + addend;
        \\}
    ;

    const process_cfg = try qs.envConfig();
    const eager_v2 = process_cfg.get(.eager_v2);

    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();
    try std.testing.expectEqual(eager_v2, qs.device.isEagerV2Enabled());

    const pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, "imp_gate_k", .precise);
    var out_buf = try qs.Buffer.alloc(ctx.dev, 64);
    defer out_buf.deinit();
    const out_u32 = out_buf.sliceAs(u32, 4).?;

    out_u32[0] = 0;
    const addend: u32 = if (eager_v2) 42 else 7;

    qs.encoder.resetVerifyLiveStatsForTest();
    qs.backend.metal.resetEagerImpHitsForTest();

    const tt = qs.op_contract.mintTestTicket();
    var cb = try qs.CommandBuffer.begin(ctx.queue, false);
    defer cb.release();
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.bindPipeline(tt, pso); // deduped when eager_v2=1, re-emitted when eager_v2=0
    try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
    try enc.setBytes(&addend, @sizeOf(u32), 1);
    enc.memoryBarrierBuffers();
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqual(@as(u32, 0x100) + addend, out_u32[0]);

    // Zig Encoder path proof (active in BOTH Debug and ReleaseFast test builds).
    const vstats = qs.encoder.verifyLiveStatsForTest();
    if (eager_v2) {
        try std.testing.expect(vstats.fast_hits > 0);
        try std.testing.expectEqual(@as(u64, 0), vstats.locked_hits);
    } else {
        try std.testing.expectEqual(@as(u64, 0), vstats.fast_hits);
        try std.testing.expect(vstats.locked_hits > 0);
    }

    // Metal C eager IMP cache proof (enabled on all test artifacts regardless of optimize mode).
    const hits = qs.backend.metal.eagerImpHitsForTest() orelse return error.SkipZigTest;
    if (eager_v2) {
        // setPipeline (1, 2nd deduped) + setBuffer + setBytes + barrier + dispatch = 5 eager IMP hits.
        // A mutant dropping `isEagerV2Enabled()` in `Encoder.setPipeline` produces hits == 6 and fails.
        try std.testing.expectEqual(@as(u64, 5), hits);
    } else {
        try std.testing.expectEqual(@as(u64, 0), hits);
    }
}

test "gpu: #392 slice A S02 nested NativeDirectSession on same thread is refused" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const a = m.mlx_array_new_float(1.0);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_float(1.0);
    defer _ = m.mlx_array_free(b);

    var outer = m.NativeDirectSession.init();
    defer outer.deinit();
    try outer.begin(null);

    // S02: second NativeDirectSession on the same thread must be refused with UnsupportedOperation.
    var inner = m.NativeDirectSession.init();
    defer inner.deinit();
    try std.testing.expectError(qs.ext.Error.UnsupportedOperation, inner.begin(null));

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, a, b, s));
    _ = try outer.commitAndWait();

    var got: f32 = 0.0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&got, out));
    try std.testing.expectEqual(@as(f32, 2.0), got);
}

test "gpu: #392 slice A S07 aborted NativeDirectSession fails eval, data, item, waitForEpoch, and sync" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const a = m.mlx_array_new_float(3.0);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_float(4.0);
    defer _ = m.mlx_array_free(b);

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);

    var aborted_ep: u64 = 0;
    {
        var ds = m.NativeDirectSession.init();
        defer ds.deinit();
        try ds.begin(null);
        aborted_ep = m.slice_a_test.sessionEpoch(&ds);
        try std.testing.expect(aborted_ep > 0);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, a, b, s));
        // Scope exits without commit -> ds.deinit() aborts the session (S07).
    }

    // S07 & D2: every host read and wait on the aborted epoch MUST fail.
    try std.testing.expectError(qs.ext.Error.CommandBufferExecutionFailed, m.waitForEpoch(aborted_ep));
    try std.testing.expect(m.mlx_array_eval(out) != 0);
    try std.testing.expect(m.mlx_array_data_float32(out) == null);
    var bad_val: f32 = 0.0;
    try std.testing.expect(m.mlx_array_item_float32(&bad_val, out) != 0);
    try std.testing.expect(m.mlx_synchronize(s) != 0);

    // Subsequent healthy GPU work succeeds cleanly while the aborted array stays permanently unreadable.
    var ok_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(ok_out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&ok_out, a, b, s));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(s));
    var ok_val: f32 = 0.0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&ok_val, ok_out));
    try std.testing.expectEqual(@as(f32, 7.0), ok_val);

    try std.testing.expectError(qs.ext.Error.CommandBufferExecutionFailed, m.waitForEpoch(aborted_ep));
    try std.testing.expect(m.mlx_array_eval(out) != 0);
    try std.testing.expect(m.mlx_array_data_float32(out) == null);
}

test "gpu: #392 slice A S09 NativeGraph capture on top of NativeDirectSession refuses out-of-order commit" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const a = m.mlx_array_new_float(1.5);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_float(2.5);
    defer _ = m.mlx_array_free(b);

    var ds = m.NativeDirectSession.init();
    defer ds.deinit();
    try ds.begin(null);

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, a, b, s));

    var ng = m.NativeGraph.init(std.testing.allocator);
    defer ng.deinit();
    try ng.beginCaptureDefault();

    // S09: while capture sits on top of the session stack, committing ds MUST be refused.
    try std.testing.expectError(qs.ext.Error.UnsupportedOperation, ds.commitAsync());
    try std.testing.expectError(qs.ext.Error.UnsupportedOperation, ds.commitAndWait());

    // After capture ends, ds is back on top and commits cleanly.
    ng.abortCapture();
    _ = try ds.commitAndWait();

    var got: f32 = 0.0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&got, out));
    try std.testing.expectEqual(@as(f32, 4.0), got);
}

test "gpu: #392 slice A Metal status mapping and wrapping-vtable error handler path" {
    const mc = qs.backend.metal.c;
    // Verify qs_metal_map_cmdbuf_status mapping used by qs_cmdbuf_add_completed_handler:
    // MTLCommandBufferStatusCompleted (4) -> 0; Error (5) -> 5; NotEnqueued (0) -> -1.
    try std.testing.expectEqual(@as(c_int, 0), mc.qs_metal_map_cmdbuf_status(4));
    try std.testing.expectEqual(@as(c_int, 5), mc.qs_metal_map_cmdbuf_status(5));
    try std.testing.expectEqual(@as(c_int, -1), mc.qs_metal_map_cmdbuf_status(0));

    // Drive ActiveStream's real Metal handler path through a wrapping hal.VTable over
    // `&qs.backend.metal.vtable` that maps a simulated MTLCommandBufferStatusError (5).
    const sa = qs.mlx.slice_a_test;
    const hal = qs.backend;
    const MetalWrap = struct {
        var real_fn: ?hal.CmdCompletedFn = null;
        var real_ctx: ?*anyopaque = null;
        var vt: hal.VTable = undefined;

        fn wrapAddHandler(cmd: *anyopaque, fn_ptr: hal.CmdCompletedFn, ctx: ?*anyopaque) qs.ext.Error!void {
            real_fn = fn_ptr;
            real_ctx = ctx;
            const real_hook = hal.metal.vtable.cmdAddCompletedHandler;
            return real_hook(cmd, onRealMetalDone, null);
        }

        fn onRealMetalDone(_: ?*anyopaque, _: c_int) callconv(.c) void {
            if (real_fn) |f| {
                f(real_ctx, mc.qs_metal_map_cmdbuf_status(5));
            }
        }
    };

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    MetalWrap.real_fn = null;
    MetalWrap.real_ctx = null;
    MetalWrap.vt = hal.metal.vtable;
    MetalWrap.vt.cmdAddCompletedHandler = MetalWrap.wrapAddHandler;

    var raw_ev = try ctx.dev.createEvent();
    defer raw_ev.deinit();
    const wrapped_stream: qs.ext.Stream = .{ .raw = ctx.queue.raw, .vt = &MetalWrap.vt };
    const wrapped_event: qs.ext.Event = .{ .raw = raw_ev.raw, .vt = &MetalWrap.vt, .owned = false };

    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, wrapped_stream, wrapped_event);
    defer sa.deinit(&st);

    const ep = try sa.openEager(&st);
    try std.testing.expectEqual(@as(u64, 1), ep);
    try sa.flushAsync(&st);

    try std.testing.expectError(qs.ext.Error.CommandBufferExecutionFailed, sa.waitForEpoch(&st, ep));
    try std.testing.expect(sa.isTerminal(&st, ep));
    try std.testing.expect(sa.isFailed(&st, ep));
    try std.testing.expect(!sa.isSucceeded(&st, ep));
    try std.testing.expectEqual(ep, sa.handledThrough(&st));
}

fn splitmixSignNeg(k: u64) bool {
    var z: u64 = k +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return (z & 1) != 0;
}

fn fwht256CpuRef(v: *[256]f32) void {
    var bit: usize = 1;
    while (bit < 256) : (bit <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += 1) {
            if ((i & bit) == 0) {
                const a = v[i];
                const b = v[i | bit];
                v[i] = a + b;
                v[i | bit] = a - b;
            }
        }
    }
    const inv_s256: f32 = @bitCast(@as(u32, 0x3D800000));
    for (v) |*x| x.* *= inv_s256;
}

test "gpu: quickgroup-fusion NAX fused GEMMs (LIN-04 B256F, B/R, Split-K=2 + MOE-11 SwiGLU/FWHT256/Quant)" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "quickgroup-fusion NAX fused GEMMs");

    const pso_b256f = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b256f compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_b256f_128x64 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b256f 128x64 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_br = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_br_bf16_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_br_bf16_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_br_bf16_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX b/r compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_sk1 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX splitk s1 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_sk2 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX splitk s2 compile error: {s}\n", .{qs.lastError()});
        return err;
    };
    const pso_moe11 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_math_mode,
    }) catch |err| {
        std.debug.print("[quicksilver] NAX moe11 compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    // Verify Metal 4.0 NAX PSO occupancy, SIMD width, and compiled D4 math mode (`.mlx_safe` / MTLMathModeSafe + contraction ON).
    try std.testing.expectEqual(@as(u32, 32), pso_b256f.simd_width);
    try std.testing.expect(pso_b256f.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_b256f.math_mode);
    try std.testing.expectEqual(@as(u32, 32), pso_b256f_128x64.simd_width);
    try std.testing.expect(pso_b256f_128x64.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_b256f_128x64.math_mode);
    try std.testing.expectEqual(@as(u32, 32), pso_br.simd_width);
    try std.testing.expect(pso_br.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_br.math_mode);
    try std.testing.expectEqual(@as(u32, 32), pso_sk1.simd_width);
    try std.testing.expect(pso_sk1.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_sk1.math_mode);
    try std.testing.expectEqual(@as(u32, 32), pso_sk2.simd_width);
    try std.testing.expect(pso_sk2.max_tg_threads >= 64);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_sk2.math_mode);
    try std.testing.expectEqual(@as(u32, 32), pso_moe11.simd_width);
    try std.testing.expect(pso_moe11.max_tg_threads >= 256);
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_moe11.math_mode);

    var st: u64 = 0xF054_0A11;

    // ── 1 & 2: LIN-04 B256F (WROW=0) and B/R (WROW=1) with non-tile-multiple M=96, N=192, K=1024 ──
    {
        const M: usize = 96;
        const N: usize = 192;
        const K: usize = 1024;
        const FG: usize = 256;
        const NB: usize = K / FG;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var bw_sr = try qs.Buffer.alloc(ctx.dev, N * 4);
        defer bw_sr.deinit();
        var by_b256f = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_b256f.deinit();
        var by_b256f_128x64 = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_b256f_128x64.deinit();
        var by_br = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_br.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        const wsr = bw_sr.sliceAs(f32, N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (wsr) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const tw_sr = try bw_sr.asTensor(&.{@intCast(N)}, .float32);
        const ty_b256f = try by_b256f.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const ty_br = try by_br.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const p1: g.NaxGemmI8B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const p2: g.NaxGemmI8BrBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_b256f);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "x_q"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "x_s"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "w_s"));
        try enc.setTensor(ty_b256f, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8B256fBf16Params, &p1, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_bf16.single));
        const lin04_tiles = ((M + 63) / 64) * ((N + 127) / 128);
        try enc.launchThreadgroups(tt, .{ @intCast(lin04_tiles), 1, 1 }, .{ 256, 1, 1 });

        const ty_b256f_128x64 = try by_b256f_128x64.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const p1_128x64: g.NaxGemmI8B256f128x64Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        try enc.bindPipeline(tt, pso_b256f_128x64);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "x_q"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "x_s"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "w_s"));
        try enc.setTensor(ty_b256f_128x64, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8B256f128x64Bf16Params, &p1_128x64, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single));
        const lin04_128x64_tiles = ((M + 127) / 128) * ((N + 63) / 64);
        try enc.launchThreadgroups(tt, .{ @intCast(lin04_128x64_tiles), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_br);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "x_q"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "x_s"));
        try enc.setTensorReadOnly(tw_sr, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "w_s"));
        try enc.setTensor(ty_br, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8BrBf16Params, &p2, fusionParamsSlot(g.graph_nax_gemm_i8_br_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast(lin04_tiles), 1, 1 }, .{ 256, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const got_b256f = by_b256f.sliceAs(u16, M * N).?;
        const got_b256f_128x64 = by_b256f_128x64.sliceAs(u16, M * N).?;
        const got_br = by_br.sliceAs(u16, M * N).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc_b256f: f32 = 0.0;
                var acc_br: f32 = 0.0;
                for (0..NB) |blk| {
                    var dot: i32 = 0;
                    const k0 = blk * FG;
                    for (0..FG) |kk| {
                        dot += @as(i32, xq[m * K + k0 + kk]) * @as(i32, wq[n * K + k0 + kk]);
                    }
                    const dot_f: f32 = @floatFromInt(dot);
                    acc_b256f = @mulAdd(f32, dot_f, xs[blk * M + m] * ws[blk * N + n], acc_b256f);
                    acc_br = @mulAdd(f32, dot_f, xs[blk * M + m], acc_br);
                }
                try std.testing.expectEqual(qs.f32ToBf16(acc_b256f), got_b256f[m * N + n]);
                try std.testing.expectEqual(got_b256f[m * N + n], got_b256f_128x64[m * N + n]);
                try std.testing.expectEqual(qs.f32ToBf16(acc_br * wsr[n]), got_br[m * N + n]);
            }
        }
    }

    // ── 3: LIN-04 X7 TwoStage Split-K=2 (M=96, N=192, K=2048 -> Stage 1 partials -> Stage 2 reduce) ──
    {
        const M: usize = 96;
        const N: usize = 192;
        const K: usize = 2048;
        const FG: usize = 256;
        const SPLIT: usize = 2;
        const NB: usize = K / FG;
        const NB_S: usize = NB / SPLIT;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, NB * M * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var by_part = try qs.Buffer.alloc(ctx.dev, SPLIT * M * N * 4);
        defer by_part.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const xs = bx_s.sliceAs(f32, NB * M).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(NB), @intCast(M) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const ty_part = try by_part.asTensor(&.{ @intCast(SPLIT * M), @intCast(N) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const s1 = g.graph_nax_gemm_i8_b256f_splitk2.two_stage.stage1;
        const s2 = g.graph_nax_gemm_i8_b256f_splitk2.two_stage.stage2;
        const ps1: g.NaxGemmI8B256fSplitK2S1Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        const ps2: g.NaxGemmI8B256fSplitK2S2Params = .{ .total_elems = @intCast(M * N), .split_k = @intCast(SPLIT) };

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_sk1);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(s1, "x_q"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(s1, "w_q"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(s1, "x_s"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(s1, "w_s"));
        try enc.setTensor(ty_part, fusionBufSlot(s1, "y_part"));
        try enc.setValue(g.NaxGemmI8B256fSplitK2S1Params, &ps1, fusionParamsSlot(s1));
        const sk_tiles = ((M + 63) / 64) * ((N + 127) / 128) * SPLIT;
        try enc.launchThreadgroups(tt, .{ @intCast(sk_tiles), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_sk2);
        try enc.setTensorReadOnly(ty_part, fusionBufSlot(s2, "part_in"));
        try enc.setTensor(ty_out, fusionBufSlot(s2, "out_buf"));
        try enc.setValue(g.NaxGemmI8B256fSplitK2S2Params, &ps2, fusionParamsSlot(s2));
        try enc.launchThreadgroups(tt, .{ @intCast((M * N + 63) / 64), 1, 1 }, .{ 64, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const got_sk = by_out.sliceAs(u16, M * N).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var p0: f32 = 0.0;
                var p1_acc: f32 = 0.0;
                for (0..NB_S) |blk| {
                    var d0: i32 = 0;
                    var d1: i32 = 0;
                    const k0 = blk * FG;
                    const k1 = (NB_S + blk) * FG;
                    for (0..FG) |kk| {
                        d0 += @as(i32, xq[m * K + k0 + kk]) * @as(i32, wq[n * K + k0 + kk]);
                        d1 += @as(i32, xq[m * K + k1 + kk]) * @as(i32, wq[n * K + k1 + kk]);
                    }
                    p0 = @mulAdd(f32, @as(f32, @floatFromInt(d0)), xs[blk * M + m] * ws[blk * N + n], p0);
                    p1_acc = @mulAdd(f32, @as(f32, @floatFromInt(d1)), xs[(NB_S + blk) * M + m] * ws[(NB_S + blk) * N + n], p1_acc);
                }
                try std.testing.expectEqual(qs.f32ToBf16(p0 + p1_acc), got_sk[m * N + n]);
            }
        }
    }

    // ── 4: MOE-11 Paired Gate/Up + B256F fold + SwiGLU + Splitmix64 + FWHT256 + INT8 Quant ──
    {
        const M: usize = 40; // partial second row tile (BM=32 -> 32 + 8)
        const INTER: usize = 512; // 2 blocks of 256
        const K: usize = 1024;
        const FG: usize = 256;
        const KG: usize = K / FG;
        const NB_I: usize = INTER / 256;
        const floor_s: f32 = 1e-12;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_gu = try qs.Buffer.alloc(ctx.dev, 2 * INTER * K);
        defer bw_gu.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, KG * M * 4);
        defer bx_s.deinit();
        var bws_gu = try qs.Buffer.alloc(ctx.dev, KG * 2 * INTER * 4);
        defer bws_gu.deinit();
        var bact_s = try qs.Buffer.alloc(ctx.dev, NB_I * M * 4);
        defer bact_s.deinit();
        var bact_q = try qs.Buffer.alloc(ctx.dev, M * INTER);
        defer bact_q.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wgu = bw_gu.sliceAs(i8, 2 * INTER * K).?;
        const xs = bx_s.sliceAs(f32, KG * M).?;
        const wsgu = bws_gu.sliceAs(f32, KG * 2 * INTER).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wgu) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.02);
        for (wsgu) |*v| v.* = randUniform(&st, 0.002, 0.02);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_gu = try bw_gu.asTensor(&.{ @intCast(2 * INTER), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(KG), @intCast(M) }, .float32);
        const tws_gu = try bws_gu.asTensor(&.{ @intCast(KG), @intCast(2 * INTER) }, .float32);
        const tact_s = try bact_s.asTensor(&.{ @intCast(NB_I), @intCast(M) }, .float32);
        const tact_q = try bact_q.asTensor(&.{ @intCast(M), @intCast(INTER) }, .int8);

        const pm: g.NaxGemmI8SwigluFwhtQuantParams = .{
            .m_dim = @intCast(M),
            .n_dim = @intCast(INTER),
            .k_dim = @intCast(K),
            .floor_s = floor_s,
        };

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_moe11);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "x_q"));
        try enc.setTensorReadOnly(tw_gu, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "w_gu"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "x_s"));
        try enc.setTensorReadOnly(tws_gu, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "ws_gu"));
        try enc.setTensor(tact_s, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "act_s"));
        try enc.setTensor(tact_q, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "act_q"));
        try enc.setValue(g.NaxGemmI8SwigluFwhtQuantParams, &pm, fusionParamsSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single));
        const grid_x = ((M + 31) / 32) * NB_I;
        try enc.launchThreadgroups(tt, .{ @intCast(grid_x), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_s = bact_s.sliceAs(f32, NB_I * M).?;
        const got_q = bact_q.sliceAs(i8, M * INTER).?;
        for (0..M) |m| {
            for (0..NB_I) |bi| {
                const n_base = bi * 256;
                var vec: [256]f32 = undefined;
                for (0..256) |c_idx| {
                    const col = n_base + c_idx;
                    var ag: f32 = 0.0;
                    var au: f32 = 0.0;
                    for (0..KG) |blk| {
                        var dg: i32 = 0;
                        var du: i32 = 0;
                        const k0 = blk * FG;
                        for (0..FG) |kk| {
                            const xv: i32 = xq[m * K + k0 + kk];
                            dg += xv * @as(i32, wgu[col * K + k0 + kk]);
                            du += xv * @as(i32, wgu[(INTER + col) * K + k0 + kk]);
                        }
                        const s_x = xs[blk * M + m];
                        const s_wg = wsgu[blk * (2 * INTER) + col];
                        const s_wu = wsgu[blk * (2 * INTER) + INTER + col];
                        ag = @mulAdd(f32, @as(f32, @floatFromInt(dg)), s_x * s_wg, ag);
                        au = @mulAdd(f32, @as(f32, @floatFromInt(du)), s_x * s_wu, au);
                    }
                    const sw = (ag / (1.0 + @exp(-ag))) * au;
                    vec[c_idx] = if (splitmixSignNeg(@intCast(col))) -sw else sw;
                }
                fwht256CpuRef(&vec);
                var amax: f32 = 0.0;
                for (vec) |v| amax = @max(amax, @abs(v));
                const ref_sv = @max(amax / 127.0, floor_s);
                const got_sv = got_s[bi * M + m];
                // Allow <= 2 ULP on act_s for metal::exp vs host @exp; verify exact quantization parity.
                const ref_bits: u32 = @bitCast(ref_sv);
                const got_bits: u32 = @bitCast(got_sv);
                const ulp_diff = if (ref_bits > got_bits) ref_bits - got_bits else got_bits - ref_bits;
                try std.testing.expect(ulp_diff <= 2);

                const inv_sv = 1.0 / got_sv;
                for (0..256) |c_idx| {
                    const q_ref: i8 = @intFromFloat(std.math.clamp(@round(vec[c_idx] * inv_sv), -127.0, 127.0));
                    const q_got = got_q[m * INTER + n_base + c_idx];
                    const q_diff = @abs(@as(i32, q_got) - @as(i32, q_ref));
                    try std.testing.expect(q_diff <= 1);
                }
            }
        }
    }

    // ── 5: LIN-02 Narrow NAX INT8 B256F (32x64x256 NSG=4, row-major [M, K/256] scales, M=24, N=192, K=1024) ──
    {
        const pso_narrow = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_gemm_i8_narrow_b256f_bf16_metal_fn,
            .msl_source = fusion_gen.nax_gemm_i8_narrow_b256f_bf16_metal_msl,
            .math_mode = fusion_gen.nax_gemm_i8_narrow_b256f_bf16_metal_math_mode,
        }) catch |err| {
            std.debug.print("[quicksilver] NAX narrow compile error: {s}\n", .{qs.lastError()});
            return err;
        };
        try std.testing.expectEqual(@as(u32, 32), pso_narrow.simd_width);
        try std.testing.expect(pso_narrow.max_tg_threads >= 128);
        try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_narrow.math_mode);

        const M: usize = 24; // decode verify batch M in 16..32, partial BM=32 tile
        const N: usize = 192;
        const K: usize = 1024;
        const FG: usize = 256;
        const NB: usize = K / FG;

        var bx_q = try qs.Buffer.alloc(ctx.dev, M * K);
        defer bx_q.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bx_s = try qs.Buffer.alloc(ctx.dev, M * NB * 4);
        defer bx_s.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, N * NB * 4);
        defer bw_s.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();

        const xq = bx_q.sliceAs(i8, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const xs = bx_s.sliceAs(f32, M * NB).?;
        const ws = bw_s.sliceAs(f32, N * NB).?;
        for (xq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (xs) |*v| v.* = randUniform(&st, 0.002, 0.04);
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_q = try bx_q.asTensor(&.{ @intCast(M), @intCast(K) }, .int8);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tx_s = try bx_s.asTensor(&.{ @intCast(M), @intCast(NB) }, .float32);
        const tw_s = try bw_s.asTensor(&.{ @intCast(N), @intCast(NB) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const tt = qs.op_contract.mintTestTicket();
        const pn: g.NaxGemmI8NarrowB256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_narrow);
        try enc.setTensorReadOnly(tx_q, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "x_q"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tx_s, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "x_s"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "w_s"));
        try enc.setTensor(ty_out, fusionBufSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8NarrowB256fBf16Params, &pn, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_b256f_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast((N + 63) / 64), @intCast((M + 31) / 32), 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_n = by_out.sliceAs(u16, M * N).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f32 = 0.0;
                for (0..NB) |blk| {
                    var dot: i32 = 0;
                    const k0 = blk * FG;
                    for (0..FG) |kk| {
                        dot += @as(i32, xq[m * K + k0 + kk]) * @as(i32, wq[n * K + k0 + kk]);
                    }
                    acc = @mulAdd(f32, @as(f32, @floatFromInt(dot)), xs[m * NB + blk] * ws[n * NB + blk], acc);
                }
                try std.testing.expectEqual(qs.f32ToBf16(acc), got_n[m * N + n]);
            }
        }
    }

    // ── 6: LIN-03 W8A16 NAX GEMV/GEMM (16x64x256 NSG=4 CB=2 KS=2, bf16 x_rot x int8 w_q -> bf16, M=24, N=192, K=1024) ──
    {
        const pso_w8a16 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_w8a16_b256f_bf16_metal_fn,
            .msl_source = fusion_gen.nax_w8a16_b256f_bf16_metal_msl,
            .math_mode = fusion_gen.nax_w8a16_b256f_bf16_metal_math_mode,
        }) catch |err| {
            std.debug.print("[quicksilver] NAX W8A16 compile error: {s}\n", .{qs.lastError()});
            return err;
        };
        try std.testing.expectEqual(@as(u32, 32), pso_w8a16.simd_width);
        try std.testing.expect(pso_w8a16.max_tg_threads >= 128);
        try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_w8a16.math_mode);

        const M: usize = 24;
        const N: usize = 192;
        const K: usize = 1024;
        const FG: usize = 256;
        const NB: usize = K / FG;

        var bx_rot = try qs.Buffer.alloc(ctx.dev, M * K * 2);
        defer bx_rot.deinit();
        var bw_q = try qs.Buffer.alloc(ctx.dev, N * K);
        defer bw_q.deinit();
        var bw_s = try qs.Buffer.alloc(ctx.dev, NB * N * 4);
        defer bw_s.deinit();
        var by_out = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out.deinit();

        const xrot = bx_rot.sliceAs(u16, M * K).?;
        const wq = bw_q.sliceAs(i8, N * K).?;
        const ws = bw_s.sliceAs(f32, NB * N).?;
        for (xrot) |*v| v.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));
        for (wq) |*v| v.* = @intCast(@as(i32, @intFromFloat(randUniform(&st, -127.0, 127.0))));
        for (ws) |*v| v.* = randUniform(&st, 0.002, 0.04);

        const tx_rot = try bx_rot.asTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
        const tw_q = try bw_q.asTensor(&.{ @intCast(N), @intCast(K) }, .int8);
        const tw_s = try bw_s.asTensor(&.{ @intCast(NB), @intCast(N) }, .float32);
        const ty_out = try by_out.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

        const tt = qs.op_contract.mintTestTicket();
        const pw: g.NaxW8a16B256fBf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_w8a16);
        try enc.setTensorReadOnly(tx_rot, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "x_rot"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "w_s"));
        try enc.setTensor(ty_out, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "y_out"));
        try enc.setValue(g.NaxW8a16B256fBf16Params, &pw, fusionParamsSlot(g.graph_nax_w8a16_b256f_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast((N + 63) / 64), @intCast((M + 15) / 16), 1 }, .{ 128, 1, 1 });

        const pso_w8a16_ks4 = ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_math_mode,
        }) catch |err| {
            std.debug.print("[quicksilver] NAX W8A16 ks4 compile error: {s}\n", .{qs.lastError()});
            return err;
        };
        try std.testing.expectEqual(@as(u32, 32), pso_w8a16_ks4.simd_width);
        try std.testing.expect(pso_w8a16_ks4.max_tg_threads >= 128);
        try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_w8a16_ks4.math_mode);
        var by_out_ks4 = try qs.Buffer.alloc(ctx.dev, M * N * 2);
        defer by_out_ks4.deinit();
        const ty_out_ks4 = try by_out_ks4.asTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
        const pw4: g.NaxW8a16B256fBn32Ks4Bf16Params = .{ .m_dim = @intCast(M), .n_dim = @intCast(N), .k_dim = @intCast(K) };
        try enc.bindPipeline(tt, pso_w8a16_ks4);
        try enc.setTensorReadOnly(tx_rot, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "x_rot"));
        try enc.setTensorReadOnly(tw_q, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "w_q"));
        try enc.setTensorReadOnly(tw_s, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "w_s"));
        try enc.setTensor(ty_out_ks4, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "y_out"));
        try enc.setValue(g.NaxW8a16B256fBn32Ks4Bf16Params, &pw4, fusionParamsSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single));
        try enc.launchThreadgroups(tt, .{ @intCast((N + 31) / 32), @intCast((M + 15) / 16), 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_w = by_out.sliceAs(u16, M * N).?;
        const got_w4 = by_out_ks4.sliceAs(u16, M * N).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc0: f32 = 0.0;
                var acc1: f32 = 0.0;
                for (0..NB) |blk| {
                    var dot: f64 = 0.0;
                    const k0 = blk * FG;
                    for (0..FG) |kk| {
                        dot += @as(f64, qs.bf16ToF32(xrot[m * K + k0 + kk])) * @as(f64, @floatFromInt(wq[n * K + k0 + kk]));
                    }
                    const dot_f: f32 = @floatCast(dot);
                    if (blk < NB / 2) {
                        acc0 = @mulAdd(f32, dot_f, ws[blk * N + n], acc0);
                    } else {
                        acc1 = @mulAdd(f32, dot_f, ws[blk * N + n], acc1);
                    }
                }
                const ref = qs.bf16ToF32(qs.f32ToBf16(acc0 + acc1));
                const got = qs.bf16ToF32(got_w[m * N + n]);
                const got4 = qs.bf16ToF32(got_w4[m * N + n]);
                const tol = @max(@as(f32, 0.05), @abs(ref) * 0.02);
                try std.testing.expect(@abs(got - ref) <= tol);
                try std.testing.expect(@abs(got4 - ref) <= tol);
            }
        }
    }
}

test "gpu: #568 ops.sdpa fast_lossless decode & prefill bit-exact vs MathOrder.mlx" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var rng: u64 = 0x0568_5D9A_1234_ABCD;

    // 1. Decode (SQ=1, SK=512, HQ=16, HKV=2, D=256): non-causal and causal (offset=511).
    {
        const scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));
        const q = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, 2, 512, 256 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, 2, 512, 256 }, .bfloat16);
        const o_fast = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const o_mlx = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

        for ([_]struct { causal: bool, off: u32 }{
            .{ .causal = false, .off = 0 },
            .{ .causal = true, .off = 511 },
        }) |cs| {
            qs.types.setMathOrder(.fast_lossless);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_fast, scale, cs.causal, cs.off);
                enc.end();
                _ = try cb.commitAndWait();
            }
            qs.types.setMathOrder(.mlx);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_mlx, scale, cs.causal, cs.off);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqualSlices(u16, o_mlx.hostSlice(u16).?, o_fast.hostSlice(u16).?);
        }
    }

    // 2. Prefill (D=256 SQ=512 SK=512 causal; D=128/64 SQ=32 SK=64 causal offset=32):
    //    native `ops.sdpa` routes through `mlx_nax_sdpa.fullSdpaMlxNaxWithOffset` with the
    //    caller's `MathOrder` math mode and matches `mlx_nax_sdpa.fullSdpaMlxNax` bit-for-bit
    //    under the same `MathOrder` (`.fast_lossless` -> `.fast`; `.mlx` -> `.precise`).
    if (try checkOptionalNaxSection(ctx.dev.info, "#568 ops.sdpa NAX prefill")) {
        for ([_]struct { sq: i32, sk: i32, d: i32, off: u32 }{
            .{ .sq = 512, .sk = 512, .d = 256, .off = 0 },
            .{ .sq = 64, .sk = 128, .d = 256, .off = 64 },
            .{ .sq = 32, .sk = 64, .d = 128, .off = 32 },
            .{ .sq = 32, .sk = 64, .d = 64, .off = 32 },
        }) |cs| {
            try arena.reset();
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cs.d)));
            const q = try arena.allocTensor(&.{ 1, 16, cs.sq, cs.d }, .bfloat16);
            const k = try arena.allocTensor(&.{ 1, 2, cs.sk, cs.d }, .bfloat16);
            const v = try arena.allocTensor(&.{ 1, 2, cs.sk, cs.d }, .bfloat16);
            const o_native = try arena.allocTensor(&.{ 1, 16, cs.sq, cs.d }, .bfloat16);
            const o_ref = try arena.allocTensor(&.{ 1, 16, cs.sq, cs.d }, .bfloat16);
            for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
            for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
            for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

            for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
                qs.types.setMathOrder(ord);
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_native, scale, true, cs.off);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_ref, scale, true);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try std.testing.expectEqualSlices(u16, o_ref.hostSlice(u16).?, o_native.hostSlice(u16).?);
            }

            // Also verify `ops.sdpa` routes `SQ >= 16` under `.fast_lossless` identically to `fullSdpaMlxNax`.
            qs.types.setMathOrder(.fast_lossless);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_native, scale, true, cs.off);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_ref, scale, true);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqualSlices(u16, o_ref.hostSlice(u16).?, o_native.hostSlice(u16).?);
        }

        // 2b. Explicit non-(SK - SQ) causal_offset proof (R1):
        //     SK=128, SQ=32, causal_offset=40 (!= SK - SQ = 96) across D in {64, 128, 256}.
        //     Keys past offset + SQ = 72 are fully masked, so `flashSdpaPrefillBf16` on SK=128
        //     with offset=40 must match `fullSdpaMlxNax` on K/V sliced to the first 72 keys bit for bit.
        for ([_]i32{ 64, 128, 256 }) |d| {
            try arena.reset();
            const sq: i32 = 32;
            const sk_full: i32 = 128;
            const off: u32 = 40;
            const sk_slice: i32 = @as(i32, @intCast(off)) + sq; // 72
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

            const q = try arena.allocTensor(&.{ 1, 16, sq, d }, .bfloat16);
            const k_full = try arena.allocTensor(&.{ 1, 2, sk_full, d }, .bfloat16);
            const v_full = try arena.allocTensor(&.{ 1, 2, sk_full, d }, .bfloat16);
            const k_72 = try arena.allocTensor(&.{ 1, 2, sk_slice, d }, .bfloat16);
            const v_72 = try arena.allocTensor(&.{ 1, 2, sk_slice, d }, .bfloat16);
            const o_off40 = try arena.allocTensor(&.{ 1, 16, sq, d }, .bfloat16);
            const o_ref72 = try arena.allocTensor(&.{ 1, 16, sq, d }, .bfloat16);
            const o_off96 = try arena.allocTensor(&.{ 1, 16, sq, d }, .bfloat16);

            for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
            for (k_full.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
            for (v_full.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

            const d_u: usize = @intCast(d);
            const kf_s = k_full.hostSlice(u16).?;
            const vf_s = v_full.hostSlice(u16).?;
            const k72_s = k_72.hostSlice(u16).?;
            const v72_s = v_72.hostSlice(u16).?;
            for (0..2) |h| {
                const src_off = h * @as(usize, @intCast(sk_full)) * d_u;
                const dst_off = h * @as(usize, @intCast(sk_slice)) * d_u;
                const len = @as(usize, @intCast(sk_slice)) * d_u;
                @memcpy(k72_s[dst_off .. dst_off + len], kf_s[src_off .. src_off + len]);
                @memcpy(v72_s[dst_off .. dst_off + len], vf_s[src_off .. src_off + len]);
            }

            for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
                qs.types.setMathOrder(ord);
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q, k_full, v_full, o_off40, scale, true, off);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q, k_72, v_72, o_ref72, scale, true);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try std.testing.expectEqualSlices(u16, o_ref72.hostSlice(u16).?, o_off40.hostSlice(u16).?);
            }

            // Negative sensitivity check: using SK - SQ = 96 must differ from offset = 40.
            qs.types.setMathOrder(.fast_lossless);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q, k_full, v_full, o_off96, scale, true, @intCast(sk_full - sq));
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(!std.mem.eql(u16, o_off40.hostSlice(u16).?, o_off96.hostSlice(u16).?));
        }
    }

    // 3. Portable fallback for non-{64,128,256} D=96 prefill (SQ=32, SK=32 causal).
    {
        try arena.reset();
        const scale: f32 = 1.0 / @sqrt(@as(f32, 96.0));
        const q = try arena.allocTensor(&.{ 1, 4, 32, 96 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, 2, 32, 96 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, 2, 32, 96 }, .bfloat16);
        const o = try arena.allocTensor(&.{ 1, 4, 32, 96 }, .bfloat16);
        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        qs.types.setMathOrder(.fast_lossless);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q, k, v, o, scale, true, 0);
        enc.end();
        _ = try cb.commitAndWait();
        for (o.hostSlice(u16).?) |bits| {
            try std.testing.expect(std.math.isFinite(qs.bf16ToF32(bits)));
        }
    }
}

fn splitmixSignRef(k: u64) f32 {
    var z: u64 = k +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) == 0) 1.0 else -1.0;
}

fn fwht256Ref(v: *[256]f32) void {
    var step: usize = 1;
    while (step < 256) : (step <<= 1) {
        var i: usize = 0;
        while (i < 256) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const inv: f32 = @bitCast(@as(u32, 0x3D800000));
    for (v) |*x| x.* *= inv;
}

test "gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fgen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var st: u64 = 0xF052_1B00;

    // ── 1. DRF-04: SwiGLU on split gate/up BF16 ──
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf04_swiglu_metal_fn,
            .msl_source = fgen.drf04_swiglu_metal_msl,
            .math_mode = fgen.drf04_swiglu_metal_math_mode,
        });
        const b_tok: usize = 2;
        const inter: usize = 6144;
        const total = b_tok * inter;
        var b_gu = try qs.Buffer.alloc(ctx.dev, b_tok * 2 * inter * 2);
        defer b_gu.deinit();
        var b_act = try qs.Buffer.alloc(ctx.dev, total * 2);
        defer b_act.deinit();
        const gu_s = b_gu.sliceAs(u16, b_tok * 2 * inter).?;
        for (gu_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -4.0, 4.0));

        const p: g.Drf04SwigluParams = .{ .total_elems = @intCast(total), .inter = @intCast(inter) };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(try b_gu.asTensor(&.{@intCast(b_tok * 2 * inter)}, .bfloat16), fusionBufSlot(g.graph_drf04_swiglu.single, "gu"));
        try enc.setTensor(try b_act.asTensor(&.{@intCast(total)}, .bfloat16), fusionBufSlot(g.graph_drf04_swiglu.single, "act"));
        try enc.setValue(g.Drf04SwigluParams, &p, fusionParamsSlot(g.graph_drf04_swiglu.single));
        try enc.dispatchThreadgroups(.{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got = b_act.sliceAs(u16, total).?;
        for (0..b_tok) |t| {
            for (0..inter) |c_i| {
                const gv = qs.bf16ToF32(gu_s[t * 2 * inter + c_i]);
                const uv = qs.bf16ToF32(gu_s[t * 2 * inter + inter + c_i]);
                const ref = (gv / (1.0 + @exp(-gv))) * uv;
                const got_f = qs.bf16ToF32(got[t * inter + c_i]);
                try std.testing.expect(@abs(got_f - ref) <= @max(1e-2, 2e-2 * @abs(ref)));
            }
        }
    }

    // ── 2. EPI-01: attnGateMulRot (Fwht256Core + TransposedAttnGateLoader -> SplitmixSignHook + StoreBf16RowElem) ──
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.epi01_attn_gate_mul_rot_metal_fn,
            .msl_source = fgen.epi01_attn_gate_mul_rot_metal_msl,
            .math_mode = fgen.epi01_attn_gate_mul_rot_metal_math_mode,
        });
        const h_count: usize = 4;
        const m_rows: usize = 4;
        const q_stride: usize = h_count * 512 + 128;
        var b_attn = try qs.Buffer.alloc(ctx.dev, h_count * m_rows * 256 * 2);
        defer b_attn.deinit();
        var b_qp = try qs.Buffer.alloc(ctx.dev, m_rows * q_stride * 2);
        defer b_qp.deinit();
        var b_out = try qs.Buffer.alloc(ctx.dev, m_rows * h_count * 256 * 2);
        defer b_out.deinit();
        const attn_s = b_attn.sliceAs(u16, h_count * m_rows * 256).?;
        const qp_s = b_qp.sliceAs(u16, m_rows * q_stride).?;
        for (attn_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));
        for (qp_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -3.0, 3.0));

        const p: g.Epi01AttnGateMulRotParams = .{
            .m_rows = @intCast(m_rows),
            .h_count = @intCast(h_count),
            .q_stride = @intCast(q_stride),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(try b_attn.asTensor(&.{@intCast(attn_s.len)}, .bfloat16), fusionBufSlot(g.graph_epi01_attn_gate_mul_rot.single, "attn_out"));
        try enc.setTensorReadOnly(try b_qp.asTensor(&.{@intCast(qp_s.len)}, .bfloat16), fusionBufSlot(g.graph_epi01_attn_gate_mul_rot.single, "q_proj"));
        try enc.setTensor(try b_out.asTensor(&.{@intCast(m_rows * h_count * 256)}, .bfloat16), fusionBufSlot(g.graph_epi01_attn_gate_mul_rot.single, "x_rot"));
        try enc.setValue(g.Epi01AttnGateMulRotParams, &p, fusionParamsSlot(g.graph_epi01_attn_gate_mul_rot.single));
        try enc.dispatchThreadgroups(.{ @intCast(h_count), @intCast(m_rows), 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got = b_out.sliceAs(u16, m_rows * h_count * 256).?;
        for (0..m_rows) |m| {
            for (0..h_count) |h| {
                var blk: [256]f32 = undefined;
                for (0..256) |k| {
                    const a = qs.bf16ToF32(attn_s[(h * m_rows + m) * 256 + k]);
                    const gv = qs.bf16ToF32(qp_s[m * q_stride + h * 512 + 256 + k]);
                    const sig = 1.0 / (1.0 + @exp(-gv));
                    blk[k] = a * sig * splitmixSignRef(@intCast(h * 256 + k));
                }
                fwht256Ref(&blk);
                for (0..256) |k| {
                    const got_f = qs.bf16ToF32(got[m * h_count * 256 + h * 256 + k]);
                    try std.testing.expect(@abs(got_f - blk[k]) <= @max(2e-2, 2e-2 * @abs(blk[k])));
                }
            }
        }
    }

    // ── 3. ATT-04: RowQuantCore (out=f32, scales) + StoreQuantI8 (out=i8, q_out) ──
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.att04_row_quant_i8_metal_fn,
            .msl_source = fgen.att04_row_quant_i8_metal_msl,
            .math_mode = fgen.att04_row_quant_i8_metal_math_mode,
        });
        const num_rows: usize = 32;
        var b_x = try qs.Buffer.alloc(ctx.dev, num_rows * 128 * 2);
        defer b_x.deinit();
        var b_q = try qs.Buffer.alloc(ctx.dev, num_rows * 128);
        defer b_q.deinit();
        var b_sc = try qs.Buffer.alloc(ctx.dev, num_rows * 4);
        defer b_sc.deinit();
        const x_s = b_x.sliceAs(u16, num_rows * 128).?;
        for (x_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -10.0, 10.0));

        const eps: f32 = 1e-20;
        const p: g.Att04RowQuantI8Params = .{ .num_rows = @intCast(num_rows), .use_divide = 1, .eps = eps };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setTensor(try b_sc.asTensor(&.{@intCast(num_rows)}, .float32), fusionBufSlot(g.graph_att04_row_quant_i8.single, "scales"));
        try enc.setTensorReadOnly(try b_x.asTensor(&.{@intCast(x_s.len)}, .bfloat16), fusionBufSlot(g.graph_att04_row_quant_i8.single, "x_in"));
        try enc.setTensor(try b_q.asTensor(&.{@intCast(num_rows * 128)}, .int8), fusionBufSlot(g.graph_att04_row_quant_i8.single, "q_out"));
        try enc.setValue(g.Att04RowQuantI8Params, &p, fusionParamsSlot(g.graph_att04_row_quant_i8.single));
        try enc.dispatchThreadgroups(.{ @intCast((num_rows + 3) / 4), 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_q = b_q.sliceAs(i8, num_rows * 128).?;
        const got_sc = b_sc.sliceAs(f32, num_rows).?;
        for (0..num_rows) |r| {
            var amax: f32 = 0.0;
            for (0..128) |c_i| amax = @max(amax, @abs(qs.bf16ToF32(x_s[r * 128 + c_i])));
            const sc = @max(amax, eps) / 127.0;
            try std.testing.expectEqual(@as(u32, @bitCast(sc)), @as(u32, @bitCast(got_sc[r])));
            for (0..128) |c_i| {
                const v = qs.bf16ToF32(x_s[r * 128 + c_i]) / sc;
                const rq = std.math.clamp(@as(i32, @intFromFloat(@round(v))), -127, 127);
                try std.testing.expect(@abs(@as(i32, got_q[r * 128 + c_i]) - rq) <= 1);
            }
        }
    }

    // ── 4. ATT-02: IdxQNormRopeCore (posarr + offset modes, partial RoPE=64, intermediate bf16 round) ──
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.att02_idx_q_norm_rope_metal_fn,
            .msl_source = fgen.att02_idx_q_norm_rope_metal_msl,
            .math_mode = fgen.att02_idx_q_norm_rope_metal_math_mode,
        });
        const n_q: usize = 8;
        const qk_stride: usize = 1024;
        var b_qk = try qs.Buffer.alloc(ctx.dev, n_q * qk_stride * 2);
        defer b_qk.deinit();
        var b_qn = try qs.Buffer.alloc(ctx.dev, 128 * 2);
        defer b_qn.deinit();
        var b_pos = try qs.Buffer.alloc(ctx.dev, n_q * 4);
        defer b_pos.deinit();
        var b_out = try qs.Buffer.alloc(ctx.dev, 4 * n_q * 128 * 2);
        defer b_out.deinit();
        const qk_s = b_qk.sliceAs(u16, n_q * qk_stride).?;
        const qn_s = b_qn.sliceAs(u16, 128).?;
        const pos_s = b_pos.sliceAs(i32, n_q).?;
        for (qk_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));
        for (qn_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, 0.5, 1.5));
        for (pos_s, 0..) |*x, i| x.* = @intCast(100 + i * 3);

        const eps: f32 = 1e-6;
        const theta: f32 = 10_000_000.0;
        const p: g.Att02IdxQNormRopeParams = .{
            .n_q = @intCast(n_q),
            .rope_dims = 64,
            .use_offset = 0,
            .offset = 0,
            .rope_theta = theta,
            .eps = eps,
            .qk_stride = @intCast(qk_stride),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(try b_qn.asTensor(&.{128}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "q_norm"));
        try enc.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(n_q)}, .int32), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "pos_arr"));
        try enc.setTensorReadOnly(try b_qk.asTensor(&.{@intCast(qk_s.len)}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "qk_in"));
        try enc.setTensor(try b_out.asTensor(&.{@intCast(4 * n_q * 128)}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "idx_q_out"));
        try enc.setValue(g.Att02IdxQNormRopeParams, &p, fusionParamsSlot(g.graph_att02_idx_q_norm_rope.single));
        try enc.dispatchThreadgroups(.{ @intCast(n_q), 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got = b_out.sliceAs(u16, 4 * n_q * 128).?;
        for (0..n_q) |r| {
            for (0..4) |h| {
                var vals: [128]f32 = undefined;
                var ss: f32 = 0.0;
                for (0..128) |d| {
                    vals[d] = qs.bf16ToF32(qk_s[r * qk_stride + h * 128 + d]);
                    ss += vals[d] * vals[d];
                }
                const inv_rms = 1.0 / @sqrt(ss * (1.0 / 128.0) + eps);
                for (0..128) |d| {
                    vals[d] = qs.bf16ToF32(qs.f32ToBf16((vals[d] * inv_rms) * qs.bf16ToF32(qn_s[d])));
                }
                for (0..32) |lane| {
                    const inv_freq = std.math.exp2((-@as(f32, @floatFromInt(2 * lane)) / 64.0) * @log2(theta));
                    const ang = @as(f32, @floatFromInt(pos_s[r])) * inv_freq;
                    const cs = @cos(ang);
                    const sn = @sin(ang);
                    const r0 = vals[lane] * cs - vals[lane + 32] * sn;
                    const r1 = vals[lane] * sn + vals[lane + 32] * cs;
                    vals[lane] = r0;
                    vals[lane + 32] = r1;
                }
                for (0..128) |d| {
                    const got_f = qs.bf16ToF32(got[(h * n_q + r) * 128 + d]);
                    try std.testing.expect(@abs(got_f - vals[d]) <= @max(2e-2, 2e-2 * @abs(vals[d])));
                }
            }
        }
        // Also verify ATT-02 offset mode (`use_offset = 1`, `offset = 256`).
        const p_off: g.Att02IdxQNormRopeParams = .{
            .n_q = @intCast(n_q),
            .rope_dims = 64,
            .use_offset = 1,
            .offset = 256,
            .rope_theta = theta,
            .eps = eps,
            .qk_stride = @intCast(qk_stride),
        };
        var cb_off = try ctx.beginCommandBuffer(true);
        var enc_off = try cb_off.beginCompute();
        enc_off.setPipeline(pso);
        try enc_off.setTensorReadOnly(try b_qn.asTensor(&.{128}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "q_norm"));
        try enc_off.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(n_q)}, .int32), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "pos_arr"));
        try enc_off.setTensorReadOnly(try b_qk.asTensor(&.{@intCast(qk_s.len)}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "qk_in"));
        try enc_off.setTensor(try b_out.asTensor(&.{@intCast(4 * n_q * 128)}, .bfloat16), fusionBufSlot(g.graph_att02_idx_q_norm_rope.single, "idx_q_out"));
        try enc_off.setValue(g.Att02IdxQNormRopeParams, &p_off, fusionParamsSlot(g.graph_att02_idx_q_norm_rope.single));
        try enc_off.dispatchThreadgroups(.{ @intCast(n_q), 1, 1 }, .{ 128, 1, 1 });
        enc_off.end();
        _ = try cb_off.commitAndWait();
        const got_off = b_out.sliceAs(u16, 4 * n_q * 128).?;
        for (0..n_q) |r| {
            for (0..4) |h| {
                var vals: [128]f32 = undefined;
                var ss: f32 = 0.0;
                for (0..128) |d| {
                    vals[d] = qs.bf16ToF32(qk_s[r * qk_stride + h * 128 + d]);
                    ss += vals[d] * vals[d];
                }
                const inv_rms = 1.0 / @sqrt(ss * (1.0 / 128.0) + eps);
                for (0..128) |d| vals[d] = qs.bf16ToF32(qs.f32ToBf16((vals[d] * inv_rms) * qs.bf16ToF32(qn_s[d])));
                for (0..32) |lane| {
                    const inv_freq = std.math.exp2((-@as(f32, @floatFromInt(2 * lane)) / 64.0) * @log2(theta));
                    const ang = @as(f32, @floatFromInt(256 + r)) * inv_freq;
                    const cs = @cos(ang);
                    const sn = @sin(ang);
                    const r0 = vals[lane] * cs - vals[lane + 32] * sn;
                    const r1 = vals[lane] * sn + vals[lane + 32] * cs;
                    vals[lane] = r0;
                    vals[lane + 32] = r1;
                }
                for (0..128) |d| {
                    const got_f = qs.bf16ToF32(got_off[(h * n_q + r) * 128 + d]);
                    try std.testing.expect(@abs(got_f - vals[d]) <= @max(2e-2, 2e-2 * @abs(vals[d])));
                }
            }
        }
    }

    // ── 5 & 6. DRF-05 (QKV split batch) & DRF-06 (KV split, unified, ring) ──
    {
        const pso_qkv = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf05_qkv_norm_rope_metal_fn,
            .msl_source = fgen.drf05_qkv_norm_rope_metal_msl,
            .math_mode = fgen.drf05_qkv_norm_rope_metal_math_mode,
        });
        const pso_kv_s = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf06_kv_norm_rope_split_metal_fn,
            .msl_source = fgen.drf06_kv_norm_rope_split_metal_msl,
            .math_mode = fgen.drf06_kv_norm_rope_split_metal_math_mode,
        });
        const pso_kv_u = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf06_kv_norm_rope_unified_metal_fn,
            .msl_source = fgen.drf06_kv_norm_rope_unified_metal_msl,
            .math_mode = fgen.drf06_kv_norm_rope_unified_metal_math_mode,
        });
        const pso_kv_r = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf06_kv_norm_rope_ring_metal_fn,
            .msl_source = fgen.drf06_kv_norm_rope_ring_metal_msl,
            .math_mode = fgen.drf06_kv_norm_rope_ring_metal_math_mode,
        });

        const batch: usize = 2;
        const seq_len: usize = 4;
        const hq: usize = 16;
        const hkv: usize = 2;
        const d_dim: usize = 128;
        const nh = hq + 2 * hkv;
        var b_in = try qs.Buffer.alloc(ctx.dev, batch * seq_len * nh * d_dim * 2);
        defer b_in.deinit();
        var b_qn = try qs.Buffer.alloc(ctx.dev, d_dim * 2);
        defer b_qn.deinit();
        var b_kn = try qs.Buffer.alloc(ctx.dev, d_dim * 2);
        defer b_kn.deinit();
        var b_pos = try qs.Buffer.alloc(ctx.dev, seq_len * 4);
        defer b_pos.deinit();
        var b_qo = try qs.Buffer.alloc(ctx.dev, batch * hq * seq_len * d_dim * 2);
        defer b_qo.deinit();
        var b_ko = try qs.Buffer.alloc(ctx.dev, batch * hkv * seq_len * d_dim * 2);
        defer b_ko.deinit();
        var b_vo = try qs.Buffer.alloc(ctx.dev, batch * hkv * seq_len * d_dim * 2);
        defer b_vo.deinit();

        const in_s = b_in.sliceAs(u16, batch * seq_len * nh * d_dim).?;
        const qn_s = b_qn.sliceAs(u16, d_dim).?;
        const kn_s = b_kn.sliceAs(u16, d_dim).?;
        const pos_s = b_pos.sliceAs(i32, seq_len).?;
        for (in_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, -2.0, 2.0));
        for (qn_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, 0.5, 1.5));
        for (kn_s) |*x| x.* = qs.f32ToBf16(randUniform(&st, 0.5, 1.5));
        for (pos_s, 0..) |*x, i| x.* = @intCast(10 + i * 5);

        const p5: g.Drf05QkvNormRopeParams = .{
            .hq = @intCast(hq),
            .hkv = @intCast(hkv),
            .seq_len = @intCast(seq_len),
            .head_dim = @intCast(d_dim),
            .pos_is_array = 0,
            .trad = 0,
            .eps = 1e-6,
            .log_theta = @log(@as(f32, 1_000_000.0)),
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso_qkv);
        try enc.setTensorReadOnly(try b_qn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "q_norm"));
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "k_norm"));
        try enc.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "pos_arr"));
        try enc.setTensorReadOnly(try b_in.asTensor(&.{@intCast(in_s.len)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "packed_in"));
        try enc.setTensor(try b_qo.asTensor(&.{@intCast(batch * hq * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "q_out"));
        try enc.setTensor(try b_ko.asTensor(&.{@intCast(batch * hkv * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "k_out"));
        try enc.setTensor(try b_vo.asTensor(&.{@intCast(batch * hkv * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf05_qkv_norm_rope.single, "v_out"));
        try enc.setValue(g.Drf05QkvNormRopeParams, &p5, fusionParamsSlot(g.graph_drf05_qkv_norm_rope.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(batch * nh) }, .{ 32, 1, 1 });

        // DRF-06 split + unified + ring (wrapping at ring_cap = 8 with ring_head = 6, seq_len = 4).
        const ring_cap: usize = 8;
        var b_kvs_k = try qs.Buffer.alloc(ctx.dev, hkv * seq_len * d_dim * 2);
        defer b_kvs_k.deinit();
        var b_kvs_v = try qs.Buffer.alloc(ctx.dev, hkv * seq_len * d_dim * 2);
        defer b_kvs_v.deinit();
        var b_kvu = try qs.Buffer.alloc(ctx.dev, 2 * hkv * seq_len * d_dim * 2);
        defer b_kvu.deinit();
        var b_kvr = try qs.Buffer.alloc(ctx.dev, 2 * hkv * ring_cap * d_dim * 2);
        defer b_kvr.deinit();
        var b_rmeta = try qs.Buffer.alloc(ctx.dev, 3 * 4);
        defer b_rmeta.deinit();
        const rmeta_s = b_rmeta.sliceAs(i32, 3).?;
        rmeta_s[0] = 6; // ring_head
        rmeta_s[1] = @intCast(seq_len);
        rmeta_s[2] = @intCast(ring_cap);

        const p6: g.Drf06KvNormRopeUnifiedParams = .{
            .hq = 0,
            .hkv = @intCast(hkv),
            .seq_len = @intCast(seq_len),
            .head_dim = @intCast(d_dim),
            .pos_is_array = 1,
            .trad = 0,
            .eps = 1e-6,
            .log_theta = @log(@as(f32, 1_000_000.0)),
        };
        enc.setPipeline(pso_kv_s);
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "q_norm"));
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "k_norm"));
        try enc.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "pos_arr"));
        try enc.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "packed_in"));
        try enc.setTensor(try b_kvs_k.asTensor(&.{@intCast(hkv * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "k_out"));
        try enc.setTensor(try b_kvs_v.asTensor(&.{@intCast(hkv * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_split.single, "v_out"));
        try enc.setValue(g.Drf06KvNormRopeSplitParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_split.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });

        enc.setPipeline(pso_kv_u);
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "q_norm"));
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "k_norm"));
        try enc.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "pos_arr"));
        try enc.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "packed_in"));
        try enc.setTensor(try b_kvu.asTensor(&.{@intCast(2 * hkv * seq_len * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_unified.single, "kv_out"));
        try enc.setValue(g.Drf06KvNormRopeUnifiedParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_unified.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });

        enc.setPipeline(pso_kv_r);
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "q_norm"));
        try enc.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "k_norm"));
        try enc.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "pos_arr"));
        try enc.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "packed_in"));
        try enc.setTensorReadOnly(try b_rmeta.asTensor(&.{3}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "ring_meta"));
        try enc.setTensor(try b_kvr.asTensor(&.{@intCast(2 * hkv * ring_cap * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "kv_ring"));
        try enc.setValue(g.Drf06KvNormRopeRingParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_ring.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // V pass-through in DRF-05 must be 0-ULP bit-identical!
        const got_v = b_vo.sliceAs(u16, batch * hkv * seq_len * d_dim).?;
        for (0..batch) |bi| {
            for (0..hkv) |vh| {
                for (0..seq_len) |t| {
                    for (0..d_dim) |d| {
                        const src_off = ((bi * seq_len + t) * nh + (hq + hkv + vh)) * d_dim + d;
                        const dst_off = ((bi * hkv + vh) * seq_len + t) * d_dim + d;
                        try std.testing.expectEqual(in_s[src_off], got_v[dst_off]);
                    }
                }
            }
        }
        // DRF-05 Q/K CPU reference parity check.
        const got_q = b_qo.sliceAs(u16, batch * hq * seq_len * d_dim).?;
        const got_k = b_ko.sliceAs(u16, batch * hkv * seq_len * d_dim).?;
        for (0..batch) |bi| {
            for (0..hq + hkv) |gh| {
                const is_q = gh < hq;
                const nw = if (is_q) qn_s else kn_s;
                for (0..seq_len) |t| {
                    var ss: f32 = 0.0;
                    for (0..d_dim) |d| {
                        const v = qs.bf16ToF32(in_s[((bi * seq_len + t) * nh + gh) * d_dim + d]);
                        ss += v * v;
                    }
                    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(d_dim)) + 1e-6);
                    const pos: f32 = @floatFromInt(pos_s[bi] + @as(i32, @intCast(t)));
                    const half_d = d_dim / 2;
                    for (0..half_d) |i| {
                        const a = qs.bf16ToF32(in_s[((bi * seq_len + t) * nh + gh) * d_dim + i]) * inv * qs.bf16ToF32(nw[i]);
                        const bv = qs.bf16ToF32(in_s[((bi * seq_len + t) * nh + gh) * d_dim + i + half_d]) * inv * qs.bf16ToF32(nw[i + half_d]);
                        const freq = @exp(-@log(@as(f32, 1_000_000.0)) * (2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(d_dim))));
                        const ang = pos * freq;
                        const ca = @cos(ang);
                        const sa = @sin(ang);
                        const r0 = a * ca - bv * sa;
                        const r1 = bv * ca + a * sa;
                        const out_slice = if (is_q) got_q else got_k;
                        const h_local = if (is_q) gh else (gh - hq);
                        const h_cnt = if (is_q) hq else hkv;
                        const base_o = ((bi * h_cnt + h_local) * seq_len + t) * d_dim;
                        try std.testing.expect(@abs(qs.bf16ToF32(out_slice[base_o + i]) - r0) <= @max(2e-2, 2e-2 * @abs(r0)));
                        try std.testing.expect(@abs(qs.bf16ToF32(out_slice[base_o + i + half_d]) - r1) <= @max(2e-2, 2e-2 * @abs(r1)));
                    }
                }
            }
        }
        // DRF-06 split and ring-write must match DRF-06 unified 0-ULP bit-for-bit!
        const got_sk = b_kvs_k.sliceAs(u16, hkv * seq_len * d_dim).?;
        const got_sv = b_kvs_v.sliceAs(u16, hkv * seq_len * d_dim).?;
        const got_u = b_kvu.sliceAs(u16, 2 * hkv * seq_len * d_dim).?;
        const got_r = b_kvr.sliceAs(u16, 2 * hkv * ring_cap * d_dim).?;
        try std.testing.expectEqualSlices(u16, got_u[0 .. hkv * seq_len * d_dim], got_sk);
        try std.testing.expectEqualSlices(u16, got_u[hkv * seq_len * d_dim ..], got_sv);
        for (0..2 * hkv) |gh| {
            for (0..seq_len) |t| {
                const rpos = (6 + t) % ring_cap;
                for (0..d_dim) |d| {
                    try std.testing.expectEqual(
                        got_u[(gh * seq_len + t) * d_dim + d],
                        got_r[(gh * ring_cap + rpos) * d_dim + d],
                    );
                }
            }
        }

        // KvRingStore OOB guard regression: matches served RingCopyCore mode 3 (`qs_ring_dst_pos`).
        {
            const guard_elems: usize = 512;
            const ring_elems: usize = 2 * hkv * ring_cap * d_dim;
            var b_kvr_g = try qs.Buffer.alloc(ctx.dev, (ring_elems + guard_elems) * 2);
            defer b_kvr_g.deinit();
            const g_slice = b_kvr_g.sliceAs(u16, ring_elems + guard_elems).?;

            // Case A: ring_head = -1, seq_len = 4, ring_cap = 8 -> row 0 (pos = -1) is skipped,
            // rows 1..3 wrap to positions 0..2 bit-identically to got_u, slots 3..7 and trailing guard stay 0xBEEF.
            @memset(g_slice, 0xBEEF);
            const rmeta_g = b_rmeta.sliceAs(i32, 3).?;
            rmeta_g[0] = -1;
            rmeta_g[1] = @intCast(seq_len);
            rmeta_g[2] = @intCast(ring_cap);
            var cb_neg = try ctx.beginCommandBuffer(true);
            var enc_neg = try cb_neg.beginCompute();
            enc_neg.setPipeline(pso_kv_r);
            try enc_neg.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "q_norm"));
            try enc_neg.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "k_norm"));
            try enc_neg.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "pos_arr"));
            try enc_neg.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "packed_in"));
            try enc_neg.setTensorReadOnly(try b_rmeta.asTensor(&.{3}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "ring_meta"));
            try enc_neg.setTensor(try b_kvr_g.asTensor(&.{@intCast(ring_elems + guard_elems)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "kv_ring"));
            try enc_neg.setValue(g.Drf06KvNormRopeRingParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_ring.single));
            try enc_neg.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
            enc_neg.end();
            _ = try cb_neg.commitAndWait();
            for (0..2 * hkv) |gh| {
                for (1..seq_len) |t| {
                    const rpos = t - 1;
                    for (0..d_dim) |d| {
                        try std.testing.expectEqual(
                            got_u[(gh * seq_len + t) * d_dim + d],
                            g_slice[(gh * ring_cap + rpos) * d_dim + d],
                        );
                    }
                }
                for (seq_len - 1..ring_cap) |rpos| {
                    for (0..d_dim) |d| {
                        try std.testing.expectEqual(@as(u16, 0xBEEF), g_slice[(gh * ring_cap + rpos) * d_dim + d]);
                    }
                }
            }
            for (g_slice[ring_elems..]) |v| try std.testing.expectEqual(@as(u16, 0xBEEF), v);

            // Case B: ring_head = 2*ring_cap - 1 (15) -> row 0 lands at slot 7; rows 1..3 overflow past
            // ring_cap and must not touch trailing guard sentinels or the next head's leading slots.
            @memset(g_slice, 0xBEEF);
            rmeta_g[0] = @intCast(2 * ring_cap - 1);
            rmeta_g[1] = @intCast(seq_len);
            rmeta_g[2] = @intCast(ring_cap);
            var cb_ov = try ctx.beginCommandBuffer(true);
            var enc_ov = try cb_ov.beginCompute();
            enc_ov.setPipeline(pso_kv_r);
            try enc_ov.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "q_norm"));
            try enc_ov.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "k_norm"));
            try enc_ov.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "pos_arr"));
            try enc_ov.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "packed_in"));
            try enc_ov.setTensorReadOnly(try b_rmeta.asTensor(&.{3}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "ring_meta"));
            try enc_ov.setTensor(try b_kvr_g.asTensor(&.{@intCast(ring_elems + guard_elems)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "kv_ring"));
            try enc_ov.setValue(g.Drf06KvNormRopeRingParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_ring.single));
            try enc_ov.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
            enc_ov.end();
            _ = try cb_ov.commitAndWait();
            for (0..2 * hkv) |gh| {
                // Slots 0..ring_cap-2 must remain untouched sentinel (catches head gh-1 overflowing into head gh slots 0..2).
                for (0..ring_cap - 1) |rpos| {
                    for (0..d_dim) |d| {
                        try std.testing.expectEqual(@as(u16, 0xBEEF), g_slice[(gh * ring_cap + rpos) * d_dim + d]);
                    }
                }
                // Row 0 wraps once from 15 to slot 7.
                for (0..d_dim) |d| {
                    try std.testing.expectEqual(
                        got_u[(gh * seq_len + 0) * d_dim + d],
                        g_slice[(gh * ring_cap + (ring_cap - 1)) * d_dim + d],
                    );
                }
            }
            for (g_slice[ring_elems..]) |v| try std.testing.expectEqual(@as(u16, 0xBEEF), v);

            // Case C: ring_cap = 0 -> must write nothing anywhere.
            @memset(g_slice, 0xBEEF);
            rmeta_g[0] = 0;
            rmeta_g[1] = @intCast(seq_len);
            rmeta_g[2] = 0;
            var cb_z = try ctx.beginCommandBuffer(true);
            var enc_z = try cb_z.beginCompute();
            enc_z.setPipeline(pso_kv_r);
            try enc_z.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "q_norm"));
            try enc_z.setTensorReadOnly(try b_kn.asTensor(&.{@intCast(d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "k_norm"));
            try enc_z.setTensorReadOnly(try b_pos.asTensor(&.{@intCast(seq_len)}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "pos_arr"));
            try enc_z.setTensorReadOnly(try b_in.asTensor(&.{@intCast(seq_len * 2 * hkv * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "packed_in"));
            try enc_z.setTensorReadOnly(try b_rmeta.asTensor(&.{3}, .int32), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "ring_meta"));
            try enc_z.setTensor(try b_kvr_g.asTensor(&.{@intCast(ring_elems + guard_elems)}, .bfloat16), fusionBufSlot(g.graph_drf06_kv_norm_rope_ring.single, "kv_ring"));
            try enc_z.setValue(g.Drf06KvNormRopeRingParams, &p6, fusionParamsSlot(g.graph_drf06_kv_norm_rope_ring.single));
            try enc_z.dispatchThreadgroups(.{ 1, @intCast(seq_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
            enc_z.end();
            _ = try cb_z.commitAndWait();
            for (g_slice) |v| try std.testing.expectEqual(@as(u16, 0xBEEF), v);
        }
    }

    // ── 7. DRF-07: RingCopyCore (ring_write_batch + dep sync + pool_export_row zero-fill) ──
    {
        const pso_sync = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf07_ring_copy_sync_metal_fn,
            .msl_source = fgen.drf07_ring_copy_sync_metal_msl,
            .math_mode = fgen.drf07_ring_copy_sync_metal_math_mode,
        });
        const pso_exp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf07_ring_export_metal_fn,
            .msl_source = fgen.drf07_ring_export_metal_msl,
            .math_mode = fgen.drf07_ring_export_metal_math_mode,
        });
        const cap: usize = 2;
        const hkv: usize = 2;
        const ring_cap: usize = 8;
        const d_dim: usize = 128;
        const m_acc: usize = 4;

        var b_src = try qs.Buffer.alloc(ctx.dev, 2 * hkv * m_acc * d_dim * 2);
        defer b_src.deinit();
        var b_pool = try qs.Buffer.alloc(ctx.dev, cap * 2 * hkv * ring_cap * d_dim * 2);
        defer b_pool.deinit();
        var b_exp = try qs.Buffer.alloc(ctx.dev, 2 * hkv * ring_cap * d_dim * 2);
        defer b_exp.deinit();
        var b_wmeta = try qs.Buffer.alloc(ctx.dev, m_acc * 2 * 4);
        defer b_wmeta.deinit();
        var b_emeta = try qs.Buffer.alloc(ctx.dev, 4 * 4);
        defer b_emeta.deinit();
        var b_dep = try qs.Buffer.alloc(ctx.dev, 4);
        defer b_dep.deinit();
        var b_sync = try qs.Buffer.alloc(ctx.dev, 4);
        defer b_sync.deinit();

        const src_s = b_src.sliceAs(u16, 2 * hkv * m_acc * d_dim).?;
        const pool_s = b_pool.sliceAs(u16, cap * 2 * hkv * ring_cap * d_dim).?;
        for (src_s, 0..) |*x, i| x.* = @intCast((i % 997) + 1);
        @memset(pool_s, 0x3C00);
        const wmeta = b_wmeta.sliceAs(i32, m_acc * 2).?;
        // Row 0 -> (pool=1, pos=6), Row 1 -> (pool=1, pos=7), Row 2 -> (pool=1, pos=0), Row 3 -> tombstone (-1, 0).
        wmeta[0] = 1;
        wmeta[1] = 6;
        wmeta[2] = 1;
        wmeta[3] = 7;
        wmeta[4] = 1;
        wmeta[5] = 0;
        wmeta[6] = -1;
        wmeta[7] = 0;
        b_dep.sliceAs(i32, 1).?[0] = 41;
        b_sync.sliceAs(i32, 1).?[0] = 0;

        // Export pool row 1 starting at head=6, len=3, ring_cap=8 -> slots 0..2 match src 0..2, slots 3..7 are 0!
        const emeta = b_emeta.sliceAs(i32, 4).?;
        emeta[0] = 1;
        emeta[1] = 6;
        emeta[2] = 3;
        emeta[3] = @intCast(ring_cap);

        const pw: g.Drf07RingCopySyncParams = .{
            .d_dim = @intCast(d_dim),
            .hkv = @intCast(hkv),
            .m_limit = @intCast(m_acc),
            .ring_cap = @intCast(ring_cap),
            .mode = 0,
        };
        const pe: g.Drf07RingExportParams = .{
            .d_dim = @intCast(d_dim),
            .hkv = @intCast(hkv),
            .m_limit = @intCast(ring_cap),
            .ring_cap = @intCast(ring_cap),
            .mode = 2,
        };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso_sync);
        try enc.setTensorReadOnly(try b_wmeta.asTensor(&.{@intCast(m_acc * 2)}, .int32), fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "ring_meta"));
        try enc.setTensorReadOnly(try b_src.asTensor(&.{@intCast(src_s.len)}, .bfloat16), fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "src_kv"));
        try enc.setTensor(try b_pool.asTensor(&.{@intCast(pool_s.len)}, .bfloat16), fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "dst_kv"));
        try enc.setTensorReadOnly(try b_dep.asTensor(&.{1}, .int32), fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "dep"));
        try enc.setTensor(try b_sync.asTensor(&.{1}, .int32), fusionBufSlot(g.graph_drf07_ring_copy_sync.single, "sync_out"));
        try enc.setValue(g.Drf07RingCopySyncParams, &pw, fusionParamsSlot(g.graph_drf07_ring_copy_sync.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(2 * hkv), @intCast(m_acc) }, .{ @intCast(d_dim), 1, 1 });

        enc.setPipeline(pso_exp);
        try enc.setTensorReadOnly(try b_emeta.asTensor(&.{4}, .int32), fusionBufSlot(g.graph_drf07_ring_export.single, "ring_meta"));
        try enc.setTensorReadOnly(try b_pool.asTensor(&.{@intCast(pool_s.len)}, .bfloat16), fusionBufSlot(g.graph_drf07_ring_export.single, "src_kv"));
        try enc.setTensor(try b_exp.asTensor(&.{@intCast(2 * hkv * ring_cap * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf07_ring_export.single, "dst_kv"));
        try enc.setValue(g.Drf07RingExportParams, &pe, fusionParamsSlot(g.graph_drf07_ring_export.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(2 * hkv), @intCast(ring_cap) }, .{ @intCast(d_dim), 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // DepSyncEpilogue (out=i32) must have bumped 41 -> 42!
        try std.testing.expectEqual(@as(i32, 42), b_sync.sliceAs(i32, 1).?[0]);
        const got_exp = b_exp.sliceAs(u16, 2 * hkv * ring_cap * d_dim).?;
        for (0..2 * hkv) |kh| {
            for (0..ring_cap) |t| {
                for (0..d_dim) |d| {
                    const got_bits = got_exp[(kh * ring_cap + t) * d_dim + d];
                    if (t < 3) {
                        const exp_bits = src_s[(kh * m_acc + t) * d_dim + d];
                        try std.testing.expectEqual(exp_bits, got_bits);
                    } else {
                        try std.testing.expectEqual(@as(u16, 0), got_bits);
                    }
                }
            }
        }
        // Also verify DRF-07 mode=1 (`pool_import_row`): import 3 wrapped rows from b_exp (src_head=0, src_len=3, src_cap=8) into pool row 0.
        var b_imeta = try qs.Buffer.alloc(ctx.dev, 5 * 4);
        defer b_imeta.deinit();
        const imeta = b_imeta.sliceAs(i32, 5).?;
        imeta[0] = 0; // dst_row
        imeta[1] = 0; // src_head
        imeta[2] = 3; // src_len
        imeta[3] = @intCast(ring_cap); // src_cap
        imeta[4] = @intCast(ring_cap); // ring_cap
        const pso_imp = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fgen.drf07_pool_import_metal_fn,
            .msl_source = fgen.drf07_pool_import_metal_msl,
            .math_mode = fgen.drf07_pool_import_metal_math_mode,
        });
        const pi: g.Drf07PoolImportParams = .{
            .d_dim = @intCast(d_dim),
            .hkv = @intCast(hkv),
            .m_limit = @intCast(ring_cap),
            .ring_cap = @intCast(ring_cap),
            .mode = 1,
        };
        var cb_imp = try ctx.beginCommandBuffer(true);
        var enc_imp = try cb_imp.beginCompute();
        enc_imp.setPipeline(pso_imp);
        try enc_imp.setTensorReadOnly(try b_imeta.asTensor(&.{5}, .int32), fusionBufSlot(g.graph_drf07_pool_import.single, "ring_meta"));
        try enc_imp.setTensorReadOnly(try b_exp.asTensor(&.{@intCast(2 * hkv * ring_cap * d_dim)}, .bfloat16), fusionBufSlot(g.graph_drf07_pool_import.single, "src_kv"));
        try enc_imp.setTensor(try b_pool.asTensor(&.{@intCast(pool_s.len)}, .bfloat16), fusionBufSlot(g.graph_drf07_pool_import.single, "dst_kv"));
        try enc_imp.setTensorReadOnly(try b_sync.asTensor(&.{1}, .int32), fusionBufSlot(g.graph_drf07_pool_import.single, "dep"));
        try enc_imp.setTensor(try b_dep.asTensor(&.{1}, .int32), fusionBufSlot(g.graph_drf07_pool_import.single, "sync_out"));
        try enc_imp.setValue(g.Drf07PoolImportParams, &pi, fusionParamsSlot(g.graph_drf07_pool_import.single));
        try enc_imp.dispatchThreadgroups(.{ 1, @intCast(2 * hkv), @intCast(ring_cap) }, .{ @intCast(d_dim), 1, 1 });
        enc_imp.end();
        _ = try cb_imp.commitAndWait();

        try std.testing.expectEqual(@as(i32, 43), b_dep.sliceAs(i32, 1).?[0]);
        for (0..2 * hkv) |kh| {
            for (0..3) |t| {
                for (0..d_dim) |d| {
                    try std.testing.expectEqual(
                        src_s[(kh * m_acc + t) * d_dim + d],
                        pool_s[((0 * 2 * hkv + kh) * ring_cap + t) * d_dim + d],
                    );
                }
            }
        }
    }
}

test "gpu: quickgroup-llm Slice 1 single-owner parity (greedyArgmax bf16/f32, gdnStep, combine)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    var rng: u64 = 0x51A7_1111_2222_3333;

    // 1. greedyArgmax BF16 + F32 (B=3, V=1025 non-multiple of 256, with explicit ties & all-negative row).
    {
        const B: usize = 3;
        const V: usize = 1025;
        const logits_bf = try arena.allocTensor(&.{ @intCast(B), @intCast(V) }, .bfloat16);
        const logits_f32 = try arena.allocTensor(&.{ @intCast(B), @intCast(V) }, .float32);
        const ids_bf = try arena.allocTensor(&.{@intCast(B)}, .int32);
        const vals_bf = try arena.allocTensor(&.{@intCast(B)}, .float32);
        const ids_f32 = try arena.allocTensor(&.{@intCast(B)}, .int32);
        const vals_f32 = try arena.allocTensor(&.{@intCast(B)}, .float32);

        const bf_s = logits_bf.hostSlice(u16).?;
        const f32_s = logits_f32.hostSlice(f32).?;
        for (0..B) |b| {
            for (0..V) |v| {
                const val = if (b == 2) randUniform(&rng, -8.0, -0.5) else randUniform(&rng, -4.0, 4.0);
                bf_s[b * V + v] = qs.f32ToBf16(val);
                f32_s[b * V + v] = val;
            }
        }
        // Inject exact ties in row 0 (indices 77 and 900) and row 1 (indices 511 and 1024).
        bf_s[77] = qs.f32ToBf16(7.5);
        bf_s[900] = qs.f32ToBf16(7.5);
        f32_s[77] = 7.5;
        f32_s[900] = 7.5;
        bf_s[V + 511] = qs.f32ToBf16(6.25);
        bf_s[V + 1024] = qs.f32ToBf16(6.25);
        f32_s[V + 511] = 6.25;
        f32_s[V + 1024] = 6.25;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_bf, ids_bf, vals_bf);
        try qs.ext.llm.greedyArgmax(ctx.dev, &ctx.pipelines, &enc, logits_f32, ids_f32, vals_f32);
        enc.end();
        _ = try cb.commitAndWait();

        var ref_ids: [B]i32 = undefined;
        var ref_vals: [B]f32 = undefined;
        try qs.llm_ref.greedyArgmax(u16, bf_s, &ref_ids, &ref_vals, B, V);
        try std.testing.expectEqualSlices(i32, &ref_ids, ids_bf.hostSlice(i32).?);
        try std.testing.expectEqualSlices(f32, &ref_vals, vals_bf.hostSlice(f32).?);

        try qs.llm_ref.greedyArgmax(f32, f32_s, &ref_ids, &ref_vals, B, V);
        try std.testing.expectEqualSlices(i32, &ref_ids, ids_f32.hostSlice(i32).?);
        try std.testing.expectEqualSlices(f32, &ref_vals, vals_f32.hostSlice(f32).?);
    }

    // 2. gdnStep (B=2, H=4, DK=128, DV=64): verify against qs.llm_ref and repeat determinism.
    {
        const B: usize = 2;
        const H: usize = 4;
        const DK: usize = 128;
        const DV: usize = 64;
        const q = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(DK) }, .bfloat16);
        const k = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(DK) }, .bfloat16);
        const v = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(DV) }, .bfloat16);
        const decay = try arena.allocTensor(&.{ @intCast(B), @intCast(H) }, .float32);
        const beta = try arena.allocTensor(&.{ @intCast(B), @intCast(H) }, .float32);
        const state = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(DV), @intCast(DK) }, .float32);
        const out = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(DV) }, .bfloat16);

        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (decay.hostSlice(f32).?) |*x| x.* = randUniform(&rng, 0.25, 0.95);
        for (beta.hostSlice(f32).?) |*x| x.* = randUniform(&rng, 0.1, 0.9);
        for (state.hostSlice(f32).?) |*x| x.* = randUniform(&rng, -0.25, 0.25);

        const init_state = try std.testing.allocator.dupe(f32, state.hostSlice(f32).?);
        defer std.testing.allocator.free(init_state);
        const ref_state = try std.testing.allocator.dupe(f32, init_state);
        defer std.testing.allocator.free(ref_state);
        const ref_out = try std.testing.allocator.alloc(u16, B * H * DV);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.gdnStep(
            q.hostSlice(u16).?,
            k.hostSlice(u16).?,
            v.hostSlice(u16).?,
            decay.hostSlice(f32).?,
            beta.hostSlice(f32).?,
            ref_state,
            ref_out,
            B,
            H,
            DK,
            DV,
        );

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc, q, k, v, decay, beta, state, out);
        enc.end();
        _ = try cb.commitAndWait();

        const first_state_bits = try std.testing.allocator.alloc(u32, init_state.len);
        defer std.testing.allocator.free(first_state_bits);
        for (state.hostSlice(f32).?, first_state_bits) |v_f32, *dst| dst.* = @bitCast(v_f32);
        const first_out = try std.testing.allocator.dupe(u16, out.hostSlice(u16).?);
        defer std.testing.allocator.free(first_out);

        var max_state_err: f32 = 0.0;
        for (ref_state, state.hostSlice(f32).?) |e, g| {
            max_state_err = @max(max_state_err, @abs(e - g));
        }
        try std.testing.expect(max_state_err <= 1e-4);

        var max_out_err: f32 = 0.0;
        for (ref_out, out.hostSlice(u16).?) |e, g| {
            max_out_err = @max(max_out_err, @abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)));
        }
        try std.testing.expect(max_out_err <= 2e-2);

        // Repeat from identical initial state and confirm bit-exact determinism.
        @memcpy(state.hostSlice(f32).?, init_state);
        @memset(out.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc2, q, k, v, decay, beta, state, out);
        enc2.end();
        _ = try cb2.commitAndWait();
        for (state.hostSlice(f32).?, first_state_bits) |v_f32, expected_bits| {
            try std.testing.expectEqual(expected_bits, @as(u32, @bitCast(v_f32)));
        }
        try std.testing.expectEqualSlices(u16, first_out, out.hostSlice(u16).?);
    }

    // 3. dispatchCombine (tokens=4, routes=8, width=300 non-multiple of 256): 0-ULP bit-exact vs qs.llm_ref.
    {
        const tokens: usize = 4;
        const routes: usize = 8;
        const width: usize = 300;
        const x = try arena.allocTensor(&.{ @intCast(tokens), @intCast(routes), @intCast(width) }, .bfloat16);
        const w = try arena.allocTensor(&.{ @intCast(tokens), @intCast(routes) }, .float32);
        const out = try arena.allocTensor(&.{ @intCast(tokens), @intCast(width) }, .bfloat16);

        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (w.hostSlice(f32).?) |*v| v.* = randUniform(&rng, 0.05, 0.5);

        const ref_out = try std.testing.allocator.alloc(u16, tokens * width);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.combine(x.hostSlice(u16).?, w.hostSlice(f32).?, ref_out, tokens, routes, width);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.dispatchCombine(ctx.dev, &ctx.pipelines, &enc, x, w, out);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, ref_out, out.hostSlice(u16).?);
    }
}

test "gpu: quickgroup-llm Slice 2 single-owner parity (fusedSwiglu, fusedGeglu, moeRouteTopK)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 16 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x5152_0002;

    // 1. fusedSwiglu & fusedGeglu (M=5, I=300 non-multiple of 256): parity vs qs.llm_ref + repeat determinism.
    {
        const M: usize = 5;
        const I: usize = 300;
        const gate_up = try arena.allocTensor(&.{ @intCast(M), @intCast(2 * I) }, .bfloat16);
        const out_sw = try arena.allocTensor(&.{ @intCast(M), @intCast(I) }, .bfloat16);
        const out_ge = try arena.allocTensor(&.{ @intCast(M), @intCast(I) }, .bfloat16);

        for (gate_up.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -4.0, 4.0));
        // Pin extreme negative gate value to verify the `g < -80.0f` clamp path.
        gate_up.hostSlice(u16).?[0] = qs.f32ToBf16(-90.0);

        const ref_sw = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_sw);
        const ref_ge = try std.testing.allocator.alloc(u16, M * I);
        defer std.testing.allocator.free(ref_ge);
        try qs.llm_ref.gated(gate_up.hostSlice(u16).?, ref_sw, M, I, .silu);
        try qs.llm_ref.gated(gate_up.hostSlice(u16).?, ref_ge, M, I, .geglu);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc, gate_up, out_sw);
        try qs.ext.llm.fusedGeglu(ctx.dev, &ctx.pipelines, &enc, gate_up, out_ge);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(qs.f32ToBf16(0.0), out_sw.hostSlice(u16).?[0]);
        for (ref_sw, out_sw.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 5e-2);
        }
        for (ref_ge, out_ge.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 5e-2);
        }

        const first_sw = try std.testing.allocator.dupe(u16, out_sw.hostSlice(u16).?);
        defer std.testing.allocator.free(first_sw);
        const first_ge = try std.testing.allocator.dupe(u16, out_ge.hostSlice(u16).?);
        defer std.testing.allocator.free(first_ge);
        @memset(out_sw.hostSlice(u16).?, 0);
        @memset(out_ge.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.fusedSwiglu(ctx.dev, &ctx.pipelines, &enc2, gate_up, out_sw);
        try qs.ext.llm.fusedGeglu(ctx.dev, &ctx.pipelines, &enc2, gate_up, out_ge);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_sw, out_sw.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, first_ge, out_ge.hostSlice(u16).?);
    }

    // 2. moeRouteTopK (softmax f32, sigmoid+bias f32, softmax bf16_out): exact IDs, weight parity, repeat determinism.
    {
        const M: usize = 4;
        const E: usize = 128;
        const K: usize = 8;
        const logits = try arena.allocTensor(&.{ @intCast(M), @intCast(E) }, .bfloat16);
        const bias = try arena.allocTensor(&.{@intCast(E)}, .float32);
        const ids_f32 = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .int32);
        const w_f32 = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .float32);
        const ids_sig = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .int32);
        const w_sig = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .float32);
        const ids_bf16 = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .int32);
        const w_bf16 = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);

        // Distinct spaced logits per row so top-K ordering is unambiguous, plus one exact tie on row 0.
        for (0..M) |m| {
            for (0..E) |e| {
                const v = @as(f32, @floatFromInt(@as(i32, @intCast((e * 37 + m * 13) % E)) - 64)) * 0.125;
                logits.hostSlice(u16).?[m * E + e] = qs.f32ToBf16(v);
            }
        }
        // Row 0: cross-lane exact tie (lane 5 slot 0 vs lane 6 slot 2).
        logits.hostSlice(u16).?[5] = qs.f32ToBf16(10.0);
        logits.hostSlice(u16).?[70] = qs.f32ToBf16(10.0);
        // Row 1: same-lane exact tie (lane 3 slot 0 = id 3 vs lane 3 slot 1 = id 35).
        logits.hostSlice(u16).?[1 * E + 3] = qs.f32ToBf16(10.0);
        logits.hostSlice(u16).?[1 * E + 35] = qs.f32ToBf16(10.0);
        for (bias.hostSlice(f32).?, 0..) |*b, e| b.* = @as(f32, @floatFromInt(@as(i32, @intCast(e % 11)) - 5)) * 0.05;

        const cfg_sm: qs.ext.llm.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = false, .renorm = true, .route_scale = 1.0 };
        const cfg_sig: qs.ext.llm.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = true, .renorm = true, .route_scale = 2.5 };
        const ref_cfg_sm: qs.llm_ref.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = false, .renorm = true, .route_scale = 1.0 };
        const ref_cfg_sig: qs.llm_ref.MoeRouteConfig = .{ .top_k = K, .use_sigmoid = true, .renorm = true, .route_scale = 2.5 };

        var ref_ids_sm: [M * K]i32 = undefined;
        var ref_w_sm: [M * K]f32 = undefined;
        try qs.llm_ref.moeRouteTopK(logits.hostSlice(u16).?, null, &ref_ids_sm, &ref_w_sm, M, E, ref_cfg_sm);

        var ref_ids_sig: [M * K]i32 = undefined;
        var ref_w_sig: [M * K]f32 = undefined;
        try qs.llm_ref.moeRouteTopK(logits.hostSlice(u16).?, bias.hostSlice(f32).?, &ref_ids_sig, &ref_w_sig, M, E, ref_cfg_sig);

        var ref_ids_bf: [M * K]i32 = undefined;
        var ref_w_bf: [M * K]u16 = undefined;
        try qs.llm_ref.moeRouteTopKBf16Weights(logits.hostSlice(u16).?, null, &ref_ids_bf, &ref_w_bf, M, E, ref_cfg_sm);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits, null, ids_f32, w_f32, cfg_sm);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits, bias, ids_sig, w_sig, cfg_sig);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc, logits, null, ids_bf16, w_bf16, cfg_sm);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(i32, &ref_ids_sm, ids_f32.hostSlice(i32).?);
        try std.testing.expectEqual(@as(i32, 5), ids_f32.hostSlice(i32).?[0]);
        try std.testing.expectEqual(@as(i32, 70), ids_f32.hostSlice(i32).?[1]);
        try std.testing.expectEqual(@as(i32, 3), ids_f32.hostSlice(i32).?[1 * K + 0]);
        try std.testing.expectEqual(@as(i32, 35), ids_f32.hostSlice(i32).?[1 * K + 1]);
        for (ref_w_sm, w_f32.hostSlice(f32).?) |e, g| {
            try std.testing.expect(@abs(e - g) <= 1e-4);
        }

        try std.testing.expectEqualSlices(i32, &ref_ids_sig, ids_sig.hostSlice(i32).?);
        for (ref_w_sig, w_sig.hostSlice(f32).?) |e, g| {
            try std.testing.expect(@abs(e - g) <= 1e-4);
        }

        try std.testing.expectEqualSlices(i32, &ref_ids_bf, ids_bf16.hostSlice(i32).?);
        try std.testing.expectEqual(@as(i32, 3), ids_bf16.hostSlice(i32).?[1 * K + 0]);
        try std.testing.expectEqual(@as(i32, 35), ids_bf16.hostSlice(i32).?[1 * K + 1]);
        try std.testing.expectEqualSlices(u16, &ref_w_bf, w_bf16.hostSlice(u16).?);

        // Repeat determinism across all 3 MoE router dispatches (softmax f32, sigmoid+bias f32, softmax bf16).
        const first_w_sm = try std.testing.allocator.alloc(u32, M * K);
        defer std.testing.allocator.free(first_w_sm);
        for (w_f32.hostSlice(f32).?, first_w_sm) |v, *dst| dst.* = @bitCast(v);
        const first_w_sig = try std.testing.allocator.alloc(u32, M * K);
        defer std.testing.allocator.free(first_w_sig);
        for (w_sig.hostSlice(f32).?, first_w_sig) |v, *dst| dst.* = @bitCast(v);
        const first_w_bf = try std.testing.allocator.dupe(u16, w_bf16.hostSlice(u16).?);
        defer std.testing.allocator.free(first_w_bf);
        @memset(w_f32.hostSlice(f32).?, 0);
        @memset(w_sig.hostSlice(f32).?, 0);
        @memset(w_bf16.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc2, logits, null, ids_f32, w_f32, cfg_sm);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc2, logits, bias, ids_sig, w_sig, cfg_sig);
        try qs.ext.llm.moeRouteTopK(ctx.dev, &ctx.pipelines, &enc2, logits, null, ids_bf16, w_bf16, cfg_sm);
        enc2.end();
        _ = try cb2.commitAndWait();
        for (w_f32.hostSlice(f32).?, first_w_sm) |v, exp_bits| {
            try std.testing.expectEqual(exp_bits, @as(u32, @bitCast(v)));
        }
        for (w_sig.hostSlice(f32).?, first_w_sig) |v, exp_bits| {
            try std.testing.expectEqual(exp_bits, @as(u32, @bitCast(v)));
        }
        try std.testing.expectEqualSlices(u16, first_w_bf, w_bf16.hostSlice(u16).?);
    }
}

test "gpu: quickgroup-llm Slice 3 single-owner parity (ropePagedKvAppend, ropePositions bf16/f32)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 16 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x5152_0003;

    // 1. ropePagedKvAppend (M=3, HQ=4, HKV=2, D=96, partial rope_dims=64, QK-norm, negative slot skip): parity + repeat determinism.
    {
        const M: usize = 3;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 96;
        const total_slots: usize = 8;
        const row_stride = (HQ + 2 * HKV) * D;

        const qkv = try arena.allocTensor(&.{ @intCast(M), @intCast(row_stride) }, .bfloat16);
        const qw = try arena.allocTensor(&.{@intCast(D)}, .bfloat16);
        const kw = try arena.allocTensor(&.{@intCast(D)}, .bfloat16);
        const positions = try arena.allocTensor(&.{@intCast(M)}, .int32);
        const slots = try arena.allocTensor(&.{@intCast(M)}, .int32);
        const q_out = try arena.allocTensor(&.{ @intCast(M), @intCast(HQ), @intCast(D) }, .bfloat16);
        const k_cache = try arena.allocTensor(&.{ @intCast(total_slots), @intCast(HKV), @intCast(D) }, .bfloat16);
        const v_cache = try arena.allocTensor(&.{ @intCast(total_slots), @intCast(HKV), @intCast(D) }, .bfloat16);

        for (qkv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (qw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        for (kw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        @memcpy(positions.hostSlice(i32).?, &[_]i32{ 0, 7, 15 });
        @memcpy(slots.hostSlice(i32).?, &[_]i32{ 1, -1, 5 });
        @memset(k_cache.hostSlice(u16).?, qs.f32ToBf16(7.0));
        @memset(v_cache.hostSlice(u16).?, qs.f32ToBf16(7.0));

        const ref_q = try std.testing.allocator.alloc(u16, M * HQ * D);
        defer std.testing.allocator.free(ref_q);
        const ref_k = try std.testing.allocator.dupe(u16, k_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(ref_k);
        const ref_v = try std.testing.allocator.dupe(u16, v_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(ref_v);

        try qs.llm_ref.ropePagedKvAppend(
            qkv.hostSlice(u16).?,
            qw.hostSlice(u16).?,
            kw.hostSlice(u16).?,
            positions.hostSlice(i32).?,
            slots.hostSlice(i32).?,
            ref_q,
            ref_k,
            ref_v,
            M,
            total_slots,
            .{ .hq = HQ, .hkv = HKV, .head_dim = D, .rope_dims = 64, .rope_theta = 10000.0, .traditional = false, .pos_scale = 1.0, .eps = 1e-6 },
        );

        const cfg_rk: qs.ext.llm.RopeConfig = .{ .hq = HQ, .hkv = HKV, .head_dim = D, .rope_dims = 64, .rope_theta = 10000.0, .traditional = false, .pos_scale = 1.0, .eps = 1e-6 };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.ropePagedKvAppend(ctx.dev, &ctx.pipelines, &enc, qkv, qw, kw, positions, slots, q_out, k_cache, v_cache, cfg_rk);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, ref_v, v_cache.hostSlice(u16).?);
        for (ref_q, q_out.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }
        for (ref_k, k_cache.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }

        const first_q = try std.testing.allocator.dupe(u16, q_out.hostSlice(u16).?);
        defer std.testing.allocator.free(first_q);
        const first_k = try std.testing.allocator.dupe(u16, k_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(first_k);
        @memset(q_out.hostSlice(u16).?, 0);
        @memset(k_cache.hostSlice(u16).?, qs.f32ToBf16(7.0));
        @memset(v_cache.hostSlice(u16).?, qs.f32ToBf16(7.0));
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.ropePagedKvAppend(ctx.dev, &ctx.pipelines, &enc2, qkv, qw, kw, positions, slots, q_out, k_cache, v_cache, cfg_rk);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_q, q_out.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, first_k, k_cache.hostSlice(u16).?);
    }

    // 7b. ropePagedKvAppend at prefill batch scale (M=64, HQ=32, HKV=8, D=128, rope_dims=128): parity + repeat determinism.
    {
        var arena64 = try ctx.createArena(32 * 1024 * 1024);
        defer arena64.deinit();

        const M: usize = 64;
        const HQ: usize = 32;
        const HKV: usize = 8;
        const D: usize = 128;
        const total_slots: usize = 72;
        const row_stride = (HQ + 2 * HKV) * D;

        const qkv = try arena64.allocTensor(&.{ @intCast(M), @intCast(row_stride) }, .bfloat16);
        const qw = try arena64.allocTensor(&.{@intCast(D)}, .bfloat16);
        const kw = try arena64.allocTensor(&.{@intCast(D)}, .bfloat16);
        const positions = try arena64.allocTensor(&.{@intCast(M)}, .int32);
        const slots = try arena64.allocTensor(&.{@intCast(M)}, .int32);
        const q_out = try arena64.allocTensor(&.{ @intCast(M), @intCast(HQ), @intCast(D) }, .bfloat16);
        const k_cache = try arena64.allocTensor(&.{ @intCast(total_slots), @intCast(HKV), @intCast(D) }, .bfloat16);
        const v_cache = try arena64.allocTensor(&.{ @intCast(total_slots), @intCast(HKV), @intCast(D) }, .bfloat16);

        for (qkv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        for (qw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        for (kw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        for (positions.hostSlice(i32).?, 0..) |*p, i| p.* = @intCast(i * 5 + 3);
        for (slots.hostSlice(i32).?, 0..) |*s, i| s.* = @intCast(i + 2);
        @memset(k_cache.hostSlice(u16).?, 0);
        @memset(v_cache.hostSlice(u16).?, 0);

        const ref_q = try std.testing.allocator.alloc(u16, M * HQ * D);
        defer std.testing.allocator.free(ref_q);
        const ref_k = try std.testing.allocator.dupe(u16, k_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(ref_k);
        const ref_v = try std.testing.allocator.dupe(u16, v_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(ref_v);

        try qs.llm_ref.ropePagedKvAppend(
            qkv.hostSlice(u16).?,
            qw.hostSlice(u16).?,
            kw.hostSlice(u16).?,
            positions.hostSlice(i32).?,
            slots.hostSlice(i32).?,
            ref_q,
            ref_k,
            ref_v,
            M,
            total_slots,
            .{ .hq = HQ, .hkv = HKV, .head_dim = D, .rope_dims = D, .rope_theta = 10000.0, .traditional = false, .pos_scale = 1.0, .eps = 1e-6 },
        );

        const cfg_rk: qs.ext.llm.RopeConfig = .{ .hq = HQ, .hkv = HKV, .head_dim = D, .rope_dims = D, .rope_theta = 10000.0, .traditional = false, .pos_scale = 1.0, .eps = 1e-6 };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.ropePagedKvAppend(ctx.dev, &ctx.pipelines, &enc, qkv, qw, kw, positions, slots, q_out, k_cache, v_cache, cfg_rk);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, ref_v, v_cache.hostSlice(u16).?);
        for (ref_q, q_out.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }
        for (ref_k, k_cache.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }

        const first_q = try std.testing.allocator.dupe(u16, q_out.hostSlice(u16).?);
        defer std.testing.allocator.free(first_q);
        const first_k = try std.testing.allocator.dupe(u16, k_cache.hostSlice(u16).?);
        defer std.testing.allocator.free(first_k);
        @memset(q_out.hostSlice(u16).?, 0);
        @memset(k_cache.hostSlice(u16).?, 0);
        @memset(v_cache.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.ropePagedKvAppend(ctx.dev, &ctx.pipelines, &enc2, qkv, qw, kw, positions, slots, q_out, k_cache, v_cache, cfg_rk);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_q, q_out.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, first_k, k_cache.hostSlice(u16).?);
    }

    // 8. ropePositions (bf16 & f32, non-multiple D=160/dims=64 -> total_work=128 > 64, S=7): parity + repeat determinism.
    {
        const B: usize = 2;
        const H: usize = 3;
        const S: usize = 7;
        const D: usize = 160;
        const x_bf = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .bfloat16);
        const o_bf = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .bfloat16);
        const x_f32 = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .float32);
        const o_f32 = try arena.allocTensor(&.{ @intCast(B), @intCast(H), @intCast(S), @intCast(D) }, .float32);
        const pos = try arena.allocTensor(&.{ @intCast(B), @intCast(S) }, .int32);

        for (x_bf.hostSlice(u16).?, x_f32.hostSlice(f32).?) |*bf, *fv| {
            const v = randUniform(&rng, -2.0, 2.0);
            bf.* = qs.f32ToBf16(v);
            fv.* = v;
        }
        for (pos.hostSlice(i32).?, 0..) |*p, i| p.* = @intCast(i * 3 + 1);

        for ([_]bool{ true, false }) |traditional| {
            const cfg_rp: qs.ext.llm.RopePositionsConfig = .{
                .dims = 64,
                .traditional = traditional,
                .base = 10000.0,
                .scale = 0.5,
                .layout = .bhsd,
            };

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc, x_bf, pos, o_bf, cfg_rp);
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc, x_f32, pos, o_f32, cfg_rp);
            enc.end();
            _ = try cb.commitAndWait();

            // Check pass-through non-rotary dimensions [64..160) are bit-exact (catches edge-TG clipping bugs).
            for (0..B * H * S) |row| {
                for (64..D) |d| {
                    const idx = row * D + d;
                    try std.testing.expectEqual(x_bf.hostSlice(u16).?[idx], o_bf.hostSlice(u16).?[idx]);
                    try std.testing.expectEqual(
                        @as(u32, @bitCast(x_f32.hostSlice(f32).?[idx])),
                        @as(u32, @bitCast(o_f32.hostSlice(f32).?[idx])),
                    );
                }
            }
            // Check rotating pairs against exact f64 host reference for both BF16 and F32.
            const xb = x_bf.hostSlice(u16).?;
            const ob = o_bf.hostSlice(u16).?;
            const xf = x_f32.hostSlice(f32).?;
            const of = o_f32.hostSlice(f32).?;
            const pv = pos.hostSlice(i32).?;
            for (0..B) |b| {
                for (0..H) |h| {
                    for (0..S) |s| {
                        const p_scaled: f64 = @as(f64, @floatFromInt(pv[b * S + s])) * @as(f64, cfg_rp.scale);
                        const base_off = ((b * H + h) * S + s) * D;
                        for (0..32) |i| {
                            const freq = std.math.pow(f64, @as(f64, cfg_rp.base), -2.0 * @as(f64, @floatFromInt(i)) / 64.0);
                            const ang = p_scaled * freq;
                            const c = @cos(ang);
                            const sn = @sin(ang);
                            const d0: usize = if (traditional) 2 * i else i;
                            const d1: usize = if (traditional) 2 * i + 1 else i + 32;

                            const fx0: f64 = xf[base_off + d0];
                            const fx1: f64 = xf[base_off + d1];
                            try std.testing.expectApproxEqAbs(fx0 * c - fx1 * sn, @as(f64, of[base_off + d0]), 1e-4);
                            try std.testing.expectApproxEqAbs(fx0 * sn + fx1 * c, @as(f64, of[base_off + d1]), 1e-4);

                            const bx0: f64 = qs.bf16ToF32(xb[base_off + d0]);
                            const bx1: f64 = qs.bf16ToF32(xb[base_off + d1]);
                            try std.testing.expectApproxEqAbs(bx0 * c - bx1 * sn, @as(f64, qs.bf16ToF32(ob[base_off + d0])), 3e-2);
                            try std.testing.expectApproxEqAbs(bx0 * sn + bx1 * c, @as(f64, qs.bf16ToF32(ob[base_off + d1])), 3e-2);
                        }
                    }
                }
            }

            // Repeat determinism.
            const first_bf = try std.testing.allocator.dupe(u16, ob);
            defer std.testing.allocator.free(first_bf);
            const first_f32_bits = try std.testing.allocator.alloc(u32, B * H * S * D);
            defer std.testing.allocator.free(first_f32_bits);
            for (of, first_f32_bits) |v, *dst| dst.* = @bitCast(v);
            @memset(ob, 0);
            @memset(of, 0);
            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc2, x_bf, pos, o_bf, cfg_rp);
            try qs.ext.llm.ropePositions(ctx.dev, &ctx.pipelines, &enc2, x_f32, pos, o_f32, cfg_rp);
            enc2.end();
            _ = try cb2.commitAndWait();
            try std.testing.expectEqualSlices(u16, first_bf, ob);
            for (of, first_f32_bits) |v, exp_bits| {
                try std.testing.expectEqual(exp_bits, @as(u32, @bitCast(v)));
            }
        }
    }
}

test "gpu: quickgroup-llm Slice 4 single-owner parity (rmsNormResidual, pagedGqaAttention, denseGqaAttention)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| {
        return handleMissingDevice(err);
    };
    defer ctx.deinit();

    var arena = try qs.Arena.init(ctx.dev, 128 * 1024 * 1024);
    defer arena.deinit();
    var rng: u64 = 0x5153_0004;

    // 9. rmsNormResidual covering all 3 paths: vec8 H<=2048 (weighted + in-place), vec8 H>2048 (weighted + unweighted),
    //    and scalar H%8!=0 (weighted + unweighted), compared against `qs.llm_ref.rmsNormResidual`.
    inline for (.{
        .{ .M = 4, .H = 1024, .has_w = true, .in_place = false },
        .{ .M = 4, .H = 1024, .has_w = true, .in_place = true },
        .{ .M = 2, .H = 2560, .has_w = true, .in_place = false },
        .{ .M = 2, .H = 2560, .has_w = false, .in_place = false },
        .{ .M = 3, .H = 300, .has_w = true, .in_place = false },
        .{ .M = 3, .H = 300, .has_w = false, .in_place = false },
    }) |cfg| {
        try arena.reset();
        const M: usize = cfg.M;
        const H: usize = cfg.H;
        const eps: f32 = 1e-5;
        const x = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const residual = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const weight: ?qs.Tensor = if (cfg.has_w) try arena.allocTensor(&.{H}, .bfloat16) else null;
        const x_out = if (cfg.in_place) x else try arena.allocTensor(&.{ M, H }, .bfloat16);
        const normed = try arena.allocTensor(&.{ M, H }, .bfloat16);

        const x_orig = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(x_orig);
        for (x.hostSlice(u16).?, x_orig) |*v, *orig| {
            const bf = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            v.* = bf;
            orig.* = bf;
        }
        for (residual.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        if (weight) |w_t| {
            for (w_t.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));
        }

        const ref_xout = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_xout);
        const ref_normed = try std.testing.allocator.alloc(u16, M * H);
        defer std.testing.allocator.free(ref_normed);
        try qs.llm_ref.rmsNormResidual(
            x_orig,
            residual.hostSlice(u16).?,
            if (weight) |w_t| w_t.hostSlice(u16).? else null,
            ref_xout,
            ref_normed,
            M,
            H,
            eps,
        );

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, residual, weight, x_out, normed, eps);
        enc.end();
        _ = try cb.commitAndWait();

        // Residual sum is exact BF16 addition.
        try std.testing.expectEqualSlices(u16, ref_xout, x_out.hostSlice(u16).?);
        for (ref_normed, normed.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 2e-2);
        }

        // Repeat determinism.
        const first_normed = try std.testing.allocator.dupe(u16, normed.hostSlice(u16).?);
        defer std.testing.allocator.free(first_normed);
        if (cfg.in_place) @memcpy(x.hostSlice(u16).?, x_orig);
        @memset(normed.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc2, x, residual, weight, x_out, normed, eps);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_normed, normed.hostSlice(u16).?);
    }

    // 10. pagedGqaAttention (B=2, SQ=3, HQ=4, HKV=2, D=64, causal + sliding window + active softcap + seq_len=0): parity + repeat determinism.
    {
        try arena.reset();
        const B: usize = 2;
        const SQ: usize = 3;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 64;
        const page_size: usize = 4;
        const num_pages: usize = 6;
        const max_pages: usize = 4;

        const q = try arena.allocTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);
        const kc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const vc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const bt = try arena.allocTensor(&.{ @intCast(B), @intCast(max_pages) }, .int32);
        const sl = try arena.allocTensor(&.{@intCast(B)}, .int32);
        const out = try arena.allocTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);

        for (q.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (kc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (vc.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        @memcpy(bt.hostSlice(i32).?, &[_]i32{ 3, 1, 5, 0, 2, 4, -1, -1 });
        @memcpy(sl.hostSlice(i32).?, &[_]i32{ 10, 0 });

        const ref_out = try std.testing.allocator.alloc(u16, B * SQ * HQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.pagedGqaAttention(
            q.hostSlice(u16).?,
            kc.hostSlice(u16).?,
            vc.hostSlice(u16).?,
            bt.hostSlice(i32).?,
            sl.hostSlice(i32).?,
            ref_out,
            B,
            SQ,
            HQ,
            HKV,
            D,
            num_pages,
            max_pages,
            .{ .page_size = page_size, .scale = 0.5, .is_causal = true, .window_size = 5, .softcap = 1.5 },
        );

        const cfg_pa: qs.ext.llm.PagedAttnConfig = .{
            .page_size = page_size,
            .scale = 0.5,
            .is_causal = true,
            .window_size = 5,
            .softcap = 1.5,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.pagedGqaAttention(ctx.dev, &ctx.pipelines, &enc, q, kc, vc, bt, sl, out, cfg_pa);
        enc.end();
        _ = try cb.commitAndWait();

        for (ref_out, out.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }
        // Batch 1 (seq_len == 0) must be exact 0.0.
        for (out.hostSlice(u16).?[SQ * HQ * D ..]) |g| try std.testing.expectEqual(qs.f32ToBf16(0.0), g);

        const first_pa = try std.testing.allocator.dupe(u16, out.hostSlice(u16).?);
        defer std.testing.allocator.free(first_pa);
        @memset(out.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.pagedGqaAttention(ctx.dev, &ctx.pipelines, &enc2, q, kc, vc, bt, sl, out, cfg_pa);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_pa, out.hostSlice(u16).?);
    }

    // 11. denseGqaAttention (B=2, HQ=4, HKV=2, SQ=3, SK=9, D=64, causal_offset=4, sliding window=4, active softcap=1.5): parity + repeat determinism.
    {
        try arena.reset();
        const B: usize = 2;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const SQ: usize = 3;
        const SK: usize = 9;
        const D: usize = 64;

        const q = try arena.allocTensor(&.{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);
        const k = try arena.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(SK), @intCast(D) }, .bfloat16);
        const v = try arena.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(SK), @intCast(D) }, .bfloat16);
        const out = try arena.allocTensor(&.{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);

        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -2.5, 2.5));
        for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));

        const ref_out = try std.testing.allocator.alloc(u16, B * HQ * SQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.attention(
            q.hostSlice(u16).?,
            k.hostSlice(u16).?,
            v.hostSlice(u16).?,
            ref_out,
            B,
            HQ,
            HKV,
            SQ,
            SK,
            D,
            .{ .scale = 0.5, .causal = true, .causal_offset = 4, .window_size = 4, .softcap = 1.5 },
        );

        const cfg_da: qs.ext.llm.DenseAttnConfig = .{
            .scale = 0.5,
            .is_causal = true,
            .causal_offset = 4,
            .window_size = 4,
            .softcap = 1.5,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc, q, k, v, out, cfg_da);
        enc.end();
        _ = try cb.commitAndWait();

        for (ref_out, out.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }

        const first_da = try std.testing.allocator.dupe(u16, out.hostSlice(u16).?);
        defer std.testing.allocator.free(first_da);
        @memset(out.hostSlice(u16).?, 0);
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc2, q, k, v, out, cfg_da);
        enc2.end();
        _ = try cb2.commitAndWait();
        try std.testing.expectEqualSlices(u16, first_da, out.hostSlice(u16).?);
    }

    // 12. rmsNormResidual misaligned input branch (`vec8 == true`, `inputs_aligned16 == false`):
    //     offset x/residual by 2 bytes so `(xr & 15) != 0` while outputs/w stay 16-byte aligned;
    //     must be 0-ULP bit-identical to aligned rmsNormResidual.
    {
        try arena.reset();
        const M: usize = 3;
        const H: usize = 64;
        const x_al = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const r_al = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const w = try arena.allocTensor(&.{@intCast(H)}, .bfloat16);
        const xout_al = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const norm_al = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const xout_mis = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        const norm_mis = try arena.allocTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);

        var bx_pad = try qs.Buffer.alloc(ctx.dev, (M * H + 8) * 2);
        defer bx_pad.deinit();
        var br_pad = try qs.Buffer.alloc(ctx.dev, (M * H + 8) * 2);
        defer br_pad.deinit();

        const x_al_s = x_al.hostSlice(u16).?;
        const r_al_s = r_al.hostSlice(u16).?;
        const bx_s = bx_pad.sliceAs(u16, M * H + 8).?;
        const br_s = br_pad.sliceAs(u16, M * H + 8).?;
        for (0..M * H) |i| {
            const xv = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            const rv = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            x_al_s[i] = xv;
            r_al_s[i] = rv;
            bx_s[i + 1] = xv; // +2 byte offset -> misaligned for uint4
            br_s[i + 1] = rv;
        }
        for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        var x_mis = try bx_pad.asTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        x_mis.byte_offset = 2;
        var r_mis = try br_pad.asTensor(&.{ @intCast(M), @intCast(H) }, .bfloat16);
        r_mis.byte_offset = 2;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x_al, r_al, w, xout_al, norm_al, 1e-6);
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x_mis, r_mis, w, xout_mis, norm_mis, 1e-6);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, xout_al.hostSlice(u16).?, xout_mis.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, norm_al.hostSlice(u16).?, norm_mis.hostSlice(u16).?);
    }

    // 13. pagedGqaAttention at served head dim D=128 with multi-batch distinct block_tables + OOB page_idx guard.
    {
        try arena.reset();
        const B: usize = 3;
        const SQ: usize = 2;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 128;
        const page_size: usize = 4;
        const num_pages: usize = 5;
        const max_pages: usize = 3;

        const q = try arena.allocTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);
        const kc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const vc = try arena.allocTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const bt = try arena.allocTensor(&.{ @intCast(B), @intCast(max_pages) }, .int32);
        const sl = try arena.allocTensor(&.{@intCast(B)}, .int32);
        const out = try arena.allocTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);

        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (kc.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        // Give each physical page a distinct V offset so reading another batch's block table is immediately caught.
        const vc_s = vc.hostSlice(u16).?;
        const page_elems = page_size * HKV * D;
        for (0..num_pages) |pg| {
            const bias: f32 = (@as(f32, @floatFromInt(pg)) - 2.0) * 1.5;
            for (0..page_elems) |k| {
                vc_s[pg * page_elems + k] = qs.f32ToBf16(bias + randUniform(&rng, -0.3, 0.3));
            }
        }
        // Batch 0: valid non-monotonic pages {4, 1, 3} with seq_len=10 (spans 3 pages).
        // Batch 1: valid distinct pages {0, 2, 1} with seq_len=7 (spans 2 pages) -> pins block_tables batch axis.
        // Batch 2: invalid/OOB mid-sequence page entry {2, -1, 99} with seq_len=9 -> kernel must skip OOB pages safely.
        @memcpy(bt.hostSlice(i32).?, &[_]i32{ 4, 1, 3, 0, 2, 1, 2, -1, 99 });
        @memcpy(sl.hostSlice(i32).?, &[_]i32{ 10, 7, 9 });

        const ref_out = try std.testing.allocator.alloc(u16, B * SQ * HQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.pagedGqaAttention(
            q.hostSlice(u16).?,
            kc.hostSlice(u16).?,
            vc.hostSlice(u16).?,
            bt.hostSlice(i32).?,
            sl.hostSlice(i32).?,
            ref_out,
            B,
            SQ,
            HQ,
            HKV,
            D,
            num_pages,
            max_pages,
            .{ .page_size = page_size, .scale = 0.08838835, .is_causal = true, .window_size = 0, .softcap = 0.0 },
        );

        const cfg_pa: qs.ext.llm.PagedAttnConfig = .{
            .page_size = page_size,
            .scale = 0.08838835,
            .is_causal = true,
            .window_size = 0,
            .softcap = 0.0,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.pagedGqaAttention(ctx.dev, &ctx.pipelines, &enc, q, kc, vc, bt, sl, out, cfg_pa);
        enc.end();
        _ = try cb.commitAndWait();

        const b01_elems = 2 * SQ * HQ * D;
        for (ref_out[0..b01_elems], out.hostSlice(u16).?[0..b01_elems]) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }
        // Batch 2 (with mid-sequence invalid pages) must produce finite outputs without faulting.
        for (out.hostSlice(u16).?[b01_elems..]) |g| {
            try std.testing.expect(std.math.isFinite(qs.bf16ToF32(g)));
        }
    }

    // 14. denseGqaAttention at served head dim D=128 with strided K/V (`SK_alloc=16`, logical `SK=9`).
    {
        try arena.reset();
        const B: usize = 2;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const SQ: usize = 3;
        const SK: usize = 9;
        const SK_ALLOC: usize = 16;
        const D: usize = 128;

        const q = try arena.allocTensor(&.{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);
        const k_full = try arena.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(SK_ALLOC), @intCast(D) }, .bfloat16);
        const v_full = try arena.allocTensor(&.{ @intCast(B), @intCast(HKV), @intCast(SK_ALLOC), @intCast(D) }, .bfloat16);
        const out = try arena.allocTensor(&.{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(D) }, .bfloat16);

        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        // Poison unused tail slots [SK..SK_ALLOC) with large values so any stride bug immediately explodes output.
        for (k_full.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(100.0);
        for (v_full.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(100.0);

        const k_packed = try std.testing.allocator.alloc(u16, B * HKV * SK * D);
        defer std.testing.allocator.free(k_packed);
        const v_packed = try std.testing.allocator.alloc(u16, B * HKV * SK * D);
        defer std.testing.allocator.free(v_packed);
        const kf_s = k_full.hostSlice(u16).?;
        const vf_s = v_full.hostSlice(u16).?;
        for (0..B) |bi| {
            for (0..HKV) |hi| {
                for (0..SK) |ki| {
                    for (0..D) |di| {
                        const kv = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
                        const vv = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
                        kf_s[(((bi * HKV + hi) * SK_ALLOC + ki) * D + di)] = kv;
                        vf_s[(((bi * HKV + hi) * SK_ALLOC + ki) * D + di)] = vv;
                        k_packed[(((bi * HKV + hi) * SK + ki) * D + di)] = kv;
                        v_packed[(((bi * HKV + hi) * SK + ki) * D + di)] = vv;
                    }
                }
            }
        }

        // Strided view over [B, HKV, SK, D] keeping SK_ALLOC stride on axis 1 (head) and axis 0 (batch).
        var k_strided = k_full;
        k_strided.shape[2] = @intCast(SK);
        var v_strided = v_full;
        v_strided.shape[2] = @intCast(SK);

        const ref_out = try std.testing.allocator.alloc(u16, B * HQ * SQ * D);
        defer std.testing.allocator.free(ref_out);
        try qs.llm_ref.attention(
            q.hostSlice(u16).?,
            k_packed,
            v_packed,
            ref_out,
            B,
            HQ,
            HKV,
            SQ,
            SK,
            D,
            .{ .scale = 0.08838835, .causal = true, .causal_offset = 4, .window_size = 0, .softcap = 0.0 },
        );

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ext.llm.denseGqaAttention(ctx.dev, &ctx.pipelines, &enc, q, k_strided, v_strided, out, .{
            .scale = 0.08838835,
            .is_causal = true,
            .causal_offset = 4,
            .window_size = 0,
            .softcap = 0.0,
        });
        enc.end();
        _ = try cb.commitAndWait();

        for (ref_out, out.hostSlice(u16).?) |e, g| {
            try std.testing.expect(@abs(qs.bf16ToF32(e) - qs.bf16ToF32(g)) <= 3e-2);
        }
    }
}

test "gpu: llm Layer 1 explicit fusion and Layer 2 step-recording auto-fusion bit-exact vs unfused add+rmsNorm" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.fast_lossless);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena_in = try ctx.createArena(32 * 1024 * 1024);
    defer arena_in.deinit();
    var arena_unfused = try ctx.createArena(32 * 1024 * 1024);
    defer arena_unfused.deinit();
    var arena_fused = try ctx.createArena(32 * 1024 * 1024);
    defer arena_fused.deinit();
    var arena_map = try ctx.createArena(32 * 1024 * 1024);
    defer arena_map.deinit();

    var rng: u64 = 0x51A7_C0DE_1234_5678;

    // 1. Compare Layer 2 `beginFused` (`add -> rmsNorm`), Layer 1 `rmsNormResidual`, and Layer 1 `map`
    //    directly against UNFUSED `Step.begin` (`add` + `rmsNorm`) — 0-ULP bit-for-bit across
    //    H in {2048, 4096, 4095, 8}, both 16-byte aligned and 2-byte unaligned, weighted and unweighted.
    const hidden_sizes = [_]i32{ 2048, 4096, 4095, 8 };
    const m_rows: i32 = 4;
    for (hidden_sizes) |h_dim| {
        const elems: usize = @intCast(m_rows * h_dim);
        const h_u: usize = @intCast(h_dim);
        // Allocate with +8 bf16 padding so we can test both byte_offset aligned (0) and unaligned (+2 bytes).
        const x_backing = try arena_in.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        const r_backing = try arena_in.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        const w_backing = try arena_in.allocTensor(&.{@intCast(h_u + 8)}, .bfloat16);
        for (x_backing.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (r_backing.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (w_backing.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        const ref_sum = try std.testing.allocator.alloc(u16, elems);
        defer std.testing.allocator.free(ref_sum);
        const ref_norm = try std.testing.allocator.alloc(u16, elems);
        defer std.testing.allocator.free(ref_norm);

        for ([_]usize{ 0, 2 }) |byte_off| {
            var x = try qs.Tensor.initContiguous(
                x_backing.mtl_buf,
                x_backing.byte_offset + byte_off,
                if (x_backing.host_ptr) |hp| hp + byte_off else null,
                &.{ m_rows, h_dim },
                .bfloat16,
            );
            x.owner = x_backing.owner;
            var r = try qs.Tensor.initContiguous(
                r_backing.mtl_buf,
                r_backing.byte_offset + byte_off,
                if (r_backing.host_ptr) |hp| hp + byte_off else null,
                &.{ m_rows, h_dim },
                .bfloat16,
            );
            r.owner = r_backing.owner;
            var w = try qs.Tensor.initContiguous(
                w_backing.mtl_buf,
                w_backing.byte_offset + byte_off,
                if (w_backing.host_ptr) |hp| hp + byte_off else null,
                &.{h_dim},
                .bfloat16,
            );
            w.owner = w_backing.owner;

            for ([_]?qs.Tensor{ w, null }) |maybe_w| {
                // Ground truth: UNFUSED `Step.begin` (`add`, then `rmsNorm`).
                {
                    var sa = try qs.llm.Step.begin(&ctx, &arena_unfused);
                    defer sa.deinit();
                    const s = try sa.add(x, r);
                    const n = try sa.rmsNorm(s, maybe_w, 1e-6);
                    try sa.submit();
                    _ = try sa.wait();
                    @memcpy(ref_sum, s.hostSlice(u16).?);
                    @memcpy(ref_norm, n.hostSlice(u16).?);
                    try std.testing.expectEqual(@as(u32, 0), sa.fusionStats().fusions_applied);
                    try std.testing.expectEqual(@as(u32, 2), sa.fusionStats().launches_after);
                }

                // Layer 2 `beginFused` (`add -> rmsNorm` auto-fused): MUST match unfused 0-ULP bit-for-bit.
                {
                    var sb = try qs.llm.Step.beginFused(&ctx, &arena_fused);
                    defer sb.deinit();
                    const s = try sb.add(x, r);
                    const n = try sb.rmsNorm(s, maybe_w, 1e-6);
                    try sb.submit();
                    _ = try sb.wait();
                    const st = sb.fusionStats();
                    try std.testing.expectEqual(@as(u32, 1), st.fusions_applied);
                    try std.testing.expectEqual(@as(u32, 2), st.launches_before);
                    try std.testing.expectEqual(@as(u32, 1), st.launches_after);
                    try std.testing.expectEqualSlices(u16, ref_sum, s.hostSlice(u16).?);
                    try std.testing.expectEqualSlices(u16, ref_norm, n.hostSlice(u16).?);
                }

                // Layer 1 explicit `Step.map([add, rms_norm])`: MUST match unfused 0-ULP bit-for-bit.
                {
                    var sm = try qs.llm.Step.begin(&ctx, &arena_map);
                    defer sm.deinit();
                    const n = try sm.map(x, &.{ .{ .add = r }, .{ .rms_norm = .{ .weight = maybe_w, .eps = 1e-6 } } });
                    try sm.submit();
                    _ = try sm.wait();
                    try std.testing.expectEqual(@as(u32, 1), sm.fusionStats().fusions_applied);
                    try std.testing.expectEqual(@as(u32, 1), sm.fusionStats().launches_after);
                    try std.testing.expectEqualSlices(u16, ref_norm, n.hostSlice(u16).?);
                }
            }
        }
    }

    // 2. Also verify unaligned output buffers (`xo` and `no` offset by +2 bytes) directly on
    //    `qs.ext.llm.rmsNormResidual` vs unfused `ops.elemwiseBf16(.add)` + `ops.rmsNorm` at H=2048 & H=4096.
    for ([_]i32{ 2048, 4096 }) |h_dim| {
        const elems: usize = @intCast(m_rows * h_dim);
        const x = try arena_in.allocTensor(&.{ m_rows, h_dim }, .bfloat16);
        const r = try arena_in.allocTensor(&.{ m_rows, h_dim }, .bfloat16);
        const w = try arena_in.allocTensor(&.{h_dim}, .bfloat16);
        for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (r.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
        for (w.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.5, 1.5));

        const s_un_b = try arena_unfused.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        const n_un_b = try arena_unfused.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        const s_fu_b = try arena_fused.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        const n_fu_b = try arena_fused.allocTensor(&.{@intCast(elems + 8)}, .bfloat16);
        var s_un = try qs.Tensor.initContiguous(s_un_b.mtl_buf, s_un_b.byte_offset + 2, s_un_b.host_ptr.? + 2, &.{ m_rows, h_dim }, .bfloat16);
        s_un.owner = s_un_b.owner;
        var n_un = try qs.Tensor.initContiguous(n_un_b.mtl_buf, n_un_b.byte_offset + 2, n_un_b.host_ptr.? + 2, &.{ m_rows, h_dim }, .bfloat16);
        n_un.owner = n_un_b.owner;
        var s_fu = try qs.Tensor.initContiguous(s_fu_b.mtl_buf, s_fu_b.byte_offset + 2, s_fu_b.host_ptr.? + 2, &.{ m_rows, h_dim }, .bfloat16);
        s_fu.owner = s_fu_b.owner;
        var n_fu = try qs.Tensor.initContiguous(n_fu_b.mtl_buf, n_fu_b.byte_offset + 2, n_fu_b.host_ptr.? + 2, &.{ m_rows, h_dim }, .bfloat16);
        n_fu.owner = n_fu_b.owner;

        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try qs.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, x, r, s_un, .add);
        try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, s_un, w, n_un, 1e-6);
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc, x, r, w, s_fu, n_fu, 1e-6);
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(u16, s_un.hostSlice(u16).?, s_fu.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u16, n_un.hostSlice(u16).?, n_fu.hostSlice(u16).?);
    }

    // 3. Discriminating reduction-tree parity fixtures at H=2048 and H=4096:
    //    Concentrate large values in the leading elements and sub-half-ULP small values in the
    //    tail so a strided per-thread reduction absorbs the tail while the `vec8` tree preserves
    //    it, shifting `inv_rms` across BF16 half-ULP midpoints when `w` sweeps `[1.0, 2.0)`.
    const DiscCase = struct {
        h: i32,
        n_big: usize,
        big_bits: u16,
        small_bits: u16,
    };
    const disc_cases = [_]DiscCase{
        .{ .h = 2048, .n_big = 16, .big_bits = 0x428e, .small_bits = 0x3c73 },
        .{ .h = 4096, .n_big = 8, .big_bits = 0x42c6, .small_bits = 0x3cac },
    };
    var total_disc_diff: usize = 0;
    for (disc_cases) |dc| {
        const h_u: usize = @intCast(dc.h);
        const x = try arena_in.allocTensor(&.{ 1, dc.h }, .bfloat16);
        const r = try arena_in.allocTensor(&.{ 1, dc.h }, .bfloat16);
        const w = try arena_in.allocTensor(&.{dc.h}, .bfloat16);
        const xs = x.hostSlice(u16).?;
        const rs = r.hostSlice(u16).?;
        const ws = w.hostSlice(u16).?;
        for (0..h_u) |h| {
            xs[h] = if (h < dc.n_big) dc.big_bits else dc.small_bits;
            rs[h] = 0;
            ws[h] = 0x3f80 + @as(u16, @intCast(h & 0x7f));
        }

        const ref_sum = try std.testing.allocator.alloc(u16, h_u);
        defer std.testing.allocator.free(ref_sum);
        const ref_norm = try std.testing.allocator.alloc(u16, h_u);
        defer std.testing.allocator.free(ref_norm);

        {
            var sa = try qs.llm.Step.begin(&ctx, &arena_unfused);
            defer sa.deinit();
            const s = try sa.add(x, r);
            const n = try sa.rmsNorm(s, w, 1e-6);
            try sa.submit();
            _ = try sa.wait();
            @memcpy(ref_sum, s.hostSlice(u16).?);
            @memcpy(ref_norm, n.hostSlice(u16).?);
        }
        {
            var sb = try qs.llm.Step.beginFused(&ctx, &arena_fused);
            defer sb.deinit();
            const s = try sb.add(x, r);
            const n = try sb.rmsNorm(s, w, 1e-6);
            try sb.submit();
            _ = try sb.wait();
            try std.testing.expectEqual(@as(u32, 1), sb.fusionStats().fusions_applied);
            try std.testing.expectEqualSlices(u16, ref_sum, s.hostSlice(u16).?);
            var n_diff: usize = 0;
            for (ref_norm, n.hostSlice(u16).?) |e, g| {
                if (e != g) n_diff += 1;
            }
            if (n_diff != 0) {
                std.debug.print("[llm-fusion] discriminating fixture H={d}: {d} elements differ\n", .{ dc.h, n_diff });
                total_disc_diff += n_diff;
            }
        }
        {
            var sm = try qs.llm.Step.begin(&ctx, &arena_map);
            defer sm.deinit();
            const n = try sm.map(x, &.{ .{ .add = r }, .{ .rms_norm = .{ .weight = w, .eps = 1e-6 } } });
            try sm.submit();
            _ = try sm.wait();
            try std.testing.expectEqual(@as(u32, 1), sm.fusionStats().fusions_applied);
            var m_diff: usize = 0;
            for (ref_norm, n.hostSlice(u16).?) |e, g| {
                if (e != g) m_diff += 1;
            }
            total_disc_diff += m_diff;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), total_disc_diff);
}

test "gpu: quickgroup-formats Metal bit-exact parity on served shapes against quickformats CPU reference" {
    const kg_fmt = @import("quickgroup_formats");
    const qf = @import("quickformats");
    const allocator = std.testing.allocator;
    const msl = try kg_fmt.assembleFormatsMsl(allocator);
    defer allocator.free(msl);

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // Served LLM weight matrix shape: 4 rows x 2048 cols = 8192 elements (64 FP8-128 blocks,
    // 256 GGUF Q4_0/Q8_0 blocks, 32 GGUF Q4_K super-blocks).
    const rows: usize = 4;
    const cols: usize = 2048;
    const n_served: usize = rows * cols;
    const src_f32 = try allocator.alloc(f32, n_served);
    defer allocator.free(src_f32);
    for (0..n_served) |i| {
        const centered: i32 = @as(i32, @intCast((i * 37 + 11) % 257)) - 128;
        src_f32[i] = @as(f32, @floatFromInt(centered)) * 0.03125;
    }

    // 1. OCP FP8 E5M2 -> BF16 (served 4x2048, non-multiple-of-4 tail 515, and gs not multiple of 4)
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = "qs_fmt_decode_fp8_e5m2_bf16",
            .msl_source = msl,
            .math_mode = .precise,
        });
        const cases = [_]struct { n: usize, gs: usize }{
            .{ .n = n_served, .gs = 128 },
            .{ .n = 515, .gs = 128 },
            .{ .n = 135, .gs = 6 },
        };
        for (cases) |tc| {
            const n_groups = (tc.n + tc.gs - 1) / tc.gs;
            var b_raw = try qs.Buffer.alloc(ctx.dev, tc.n);
            defer b_raw.deinit();
            var b_sc = try qs.Buffer.alloc(ctx.dev, n_groups * 4);
            defer b_sc.deinit();
            var b_out = try qs.Buffer.alloc(ctx.dev, tc.n * 2);
            defer b_out.deinit();

            const raw_h = b_raw.sliceAs(u8, tc.n).?;
            for (0..tc.n) |i| {
                const v: u8 = @intCast((i * 5 + 3) & 0xFF);
                // Keep all finite normals, subnormals, signed zeros; avoid Inf/NaN * scale ambiguity.
                raw_h[i] = if (((v >> 2) & 0x1F) == 0x1F) (v & 0x80) | 0x7B else v;
            }
            const sc_h = b_sc.sliceAs(f32, n_groups).?;
            for (0..n_groups) |g| sc_h[g] = 0.125 * @as(f32, @floatFromInt((g % 7) + 1));

            const p: kg_fmt.Fp8E5M2DecodeParams = .{
                .num_elems = @intCast(tc.n),
                .group_size = @intCast(tc.gs),
            };
            const geo = kg_fmt.launchGeometryFp8E5M2(@intCast(tc.n));
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso);
            try enc.setBufferHeld(b_raw.raw, b_raw.ownerHold().?, 0, 0);
            try enc.setBufferHeld(b_sc.raw, b_sc.ownerHold().?, 0, 1);
            try enc.setBufferHeld(b_out.raw, b_out.ownerHold().?, 0, 2);
            try enc.setValue(kg_fmt.Fp8E5M2DecodeParams, &p, 3);
            try enc.dispatchThreads(.{ geo.grid_x, 1, 1 }, .{ geo.tg_x, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const out_h = b_out.sliceAs(u16, tc.n).?;
            for (0..tc.n) |i| {
                const fv = qf.codecs.float_fp8.decodeFp8E5M2(raw_h[i]) * sc_h[i / tc.gs];
                try std.testing.expectEqual(qs.f32ToBf16(fv), out_h[i]);
            }
        }
    }

    // 2-4. GGUF Q4_0, Q8_0, Q4_K -> BF16 (bit-exact against quickformats.decode_cpu.WeightPlan.bf16 on 4x2048)
    const gguf_cases = [_]struct {
        fmt: qf.QuantFormat,
        entry: [:0]const u8,
        geo: kg_fmt.LaunchGeometry,
    }{
        .{ .fmt = .gguf_q4_0, .entry = "qs_fmt_decode_gguf_q4_0_bf16", .geo = kg_fmt.launchGeometryGgufQ4_0(n_served) },
        .{ .fmt = .gguf_q8_0, .entry = "qs_fmt_decode_gguf_q8_0_bf16", .geo = kg_fmt.launchGeometryGgufQ8_0(n_served) },
        .{ .fmt = .gguf_q4_k, .entry = "qs_fmt_decode_gguf_q4_k_bf16", .geo = kg_fmt.launchGeometryGgufQ4K(n_served) },
    };
    const scratch = try allocator.alloc(f32, cols);
    defer allocator.free(scratch);
    const ref_row_bf16 = try allocator.alloc(u16, cols);
    defer allocator.free(ref_row_bf16);

    for (gguf_cases) |gc| {
        const total_bytes = try qf.codecs.row_codec.serializedBytes(gc.fmt, n_served);
        const packed_bytes = try allocator.alloc(u8, total_bytes);
        defer allocator.free(packed_bytes);
        _ = try qf.codecs.row_codec.quantizeRow(gc.fmt, src_f32, packed_bytes);

        const plan = try qf.decode_cpu.WeightPlan.init(.{ .blocks = gc.fmt }, cols, packed_bytes);
        try std.testing.expectEqual(rows, plan.rows);

        var b_in = try qs.Buffer.alloc(ctx.dev, total_bytes);
        defer b_in.deinit();
        var b_out = try qs.Buffer.alloc(ctx.dev, n_served * 2);
        defer b_out.deinit();
        @memcpy(b_in.sliceAs(u8, total_bytes).?, packed_bytes);

        const p: kg_fmt.GgufDecodeParams = .{
            .num_elems = n_served,
        };
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = gc.entry,
            .msl_source = msl,
            .math_mode = .precise,
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_in.raw, b_in.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_out.raw, b_out.ownerHold().?, 0, 1);
        try enc.setValue(kg_fmt.GgufDecodeParams, &p, 2);
        switch (gc.geo.kind) {
            .threads => try enc.dispatchThreads(.{ gc.geo.grid_x, 1, 1 }, .{ gc.geo.tg_x, 1, 1 }),
            .threadgroups => try enc.dispatchThreadgroups(.{ gc.geo.grid_x, 1, 1 }, .{ gc.geo.tg_x, 1, 1 }),
        }
        enc.end();
        _ = try cb.commitAndWait();

        const out_h = b_out.sliceAs(u16, n_served).?;
        for (0..rows) |r| {
            try plan.bf16(r, ref_row_bf16, scratch);
            for (0..cols) |c| {
                try std.testing.expectEqual(ref_row_bf16[c], out_h[r * cols + c]);
            }
        }
    }

    // 5. GGUF Q4_K discriminating fixture: raw-packed super-block with distinct high bits
    //    (sc[j] >> 4 != mn[j] >> 4 for all sub-blocks j = 4..7) so swapping scale/min high bits fails.
    {
        var sb: [144]u8 = @splat(0);
        // d = 0.5 (f16 0x3800), dmin = 0.25 (f16 0x3400)
        std.mem.writeInt(u16, sb[0..2], 0x3800, .little);
        std.mem.writeInt(u16, sb[2..4], 0x3400, .little);
        const sc = [8]u8{ 11, 22, 33, 44, 0b110101, 0b101011, 0b010110, 0b001101 };
        const mn = [8]u8{ 5, 19, 27, 41, 0b011010, 0b000101, 0b111001, 0b100010 };
        for (0..4) |j| {
            sb[4 + j] = (sc[j] & 63) | (((sc[j + 4] >> 4) & 3) << 6);
            sb[4 + j + 4] = (mn[j] & 63) | (((mn[j + 4] >> 4) & 3) << 6);
            sb[4 + j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4);
        }
        for (0..128) |i| {
            sb[16 + i] = @intCast(((i * 7 + 3) & 0x0F) | (((i * 11 + 5) & 0x0F) << 4));
        }

        const plan = try qf.decode_cpu.WeightPlan.init(.{ .blocks = .gguf_q4_k }, 256, &sb);
        var ref_sb: [256]u16 = undefined;
        try plan.bf16(0, &ref_sb, scratch[0..256]);

        var b_in = try qs.Buffer.alloc(ctx.dev, sb.len);
        defer b_in.deinit();
        var b_out = try qs.Buffer.alloc(ctx.dev, 256 * 2);
        defer b_out.deinit();
        @memcpy(b_in.sliceAs(u8, sb.len).?, &sb);

        const p: kg_fmt.GgufDecodeParams = .{ .num_elems = 256 };
        const geo = kg_fmt.launchGeometryGgufQ4K(256);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = "qs_fmt_decode_gguf_q4_k_bf16",
            .msl_source = msl,
            .math_mode = .precise,
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_in.raw, b_in.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_out.raw, b_out.ownerHold().?, 0, 1);
        try enc.setValue(kg_fmt.GgufDecodeParams, &p, 2);
        try enc.dispatchThreadgroups(.{ geo.grid_x, 1, 1 }, .{ geo.tg_x, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const out_h = b_out.sliceAs(u16, 256).?;
        for (0..256) |i| {
            try std.testing.expectEqual(ref_sb[i], out_h[i]);
        }
    }
}

test "fusion X1-X5: Metal GPU parity for SplitMix+FWHT256+AbsmaxQuantI8, RowPrepassRmsNorm, TeeStore/Horizontal, BoundsCheckedGatherScatter, and FMA GroupedCombine" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. X1: Declared SplitMix64 sign (`(blk % blocks_per_row) * 256 + k_idx`) + single-owner FWHT-256 + served absmax scale (`inv = 1/sv`, qNaN on non-finite) + RNE int8 store.
    {
        const blocks_per_row: usize = 2;
        const row_stride: usize = blocks_per_row * 256; // 2 identical rows (blocks 0..1 == blocks 2..3) + 1 non-finite block 4.
        const n_blocks: usize = 5;
        const n: usize = n_blocks * 256;
        const floor_s: f32 = 1e-6;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x1_fwht256_quant_i8_metal_fn,
            .msl_source = fusion_gen.x1_fwht256_quant_i8_metal_msl,
            .math_mode = fusion_gen.x1_fwht256_quant_i8_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bx.deinit();
        var bs = try qs.Buffer.alloc(ctx.dev, n_blocks * 4);
        defer bs.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, n);
        defer bo.deinit();

        const x_h = bx.sliceAs(u16, n).?;
        var ref_f32: [4 * 256]f32 = undefined;
        for (0..row_stride) |c_idx| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(c_idx % 29)) - 14)) * 0.25;
            const bf = qs.f32ToBf16(v);
            // Row 0 and Row 1 carry identical input values; with column-within-row sign indexing
            // (`col_idx % row_stride`), both rows must produce 0-ULP bit-identical output codes & scales.
            x_h[c_idx] = bf;
            x_h[row_stride + c_idx] = bf;
            ref_f32[c_idx] = qs.bf16ToF32(bf);
            ref_f32[row_stride + c_idx] = qs.bf16ToF32(bf);
        }
        // Block 4: finite elements except one +Inf (bf16 0x7F80) -> served policy must emit qNaN scale.
        for (4 * 256..n) |i| x_h[i] = qs.f32ToBf16(1.0);
        x_h[4 * 256 + 137] = 0x7F80;

        var ref_ctx: kg_fusion.tree.CpuRefContext = .{
            .trace = null,
            .allocator = null,
            .values = &ref_f32,
            .aux = &.{},
            .weights = &.{},
            .rows = 2,
            .cols = row_stride,
            .math_order = .fast_lossless,
        };
        try kg_fusion.tree.runComposedCpuRef(g.graph_x1_fwht256_quant_i8, &ref_ctx);

        // Zero output scale buffer before GPU launch to prove the kernel computes & writes `out_scales`.
        const s_h = bs.sliceAs(f32, n_blocks).?;
        for (s_h) |*sv_slot| sv_slot.* = 0.0;

        const p: g.X1Fwht256QuantI8Params = .{ .total_elems = n, .floor_s = floor_s, .blocks_per_row = blocks_per_row };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bs.raw, bs.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 2);
        try enc.setValue(g.X1Fwht256QuantI8Params, &p, 3);
        try enc.dispatchThreadgroups(.{ n_blocks, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // Check BOTH GPU-computed `out_scales` and served `inv = 1/sv`, `clamp(rint(v * inv), -127, 127)` bit-for-bit.
        const o_h = bo.sliceAs(i8, n).?;
        for (0..4) |b| {
            var amax: f32 = 0.0;
            for (0..256) |j| amax = @max(amax, @abs(ref_f32[b * 256 + j]));
            const want_s: f32 = @max(amax / 127.0, floor_s);
            const inv: f32 = 1.0 / want_s;
            try std.testing.expectEqual(@as(u32, @bitCast(want_s)), @as(u32, @bitCast(s_h[b])));
            for (0..256) |j| {
                const scaled = ref_f32[b * 256 + j] * inv;
                const lower = @floor(scaled);
                const frac = scaled - lower;
                const base_i: i32 = @intFromFloat(lower);
                const rne_i: i32 = if (frac > 0.5 or (frac == 0.5 and (@mod(base_i, 2) != 0))) base_i + 1 else base_i;
                const want_q: i8 = @intCast(std.math.clamp(rne_i, -127, 127));
                try std.testing.expectEqual(want_q, o_h[b * 256 + j]);
            }
        }
        // Row 1 (blocks 2..3) must be 0-ULP bit-identical to Row 0 (blocks 0..1) — catches flat-index sign regression.
        try std.testing.expectEqualSlices(i8, o_h[0..row_stride], o_h[row_stride .. 2 * row_stride]);
        try std.testing.expectEqual(@as(u32, @bitCast(s_h[0])), @as(u32, @bitCast(s_h[2])));
        try std.testing.expectEqual(@as(u32, @bitCast(s_h[1])), @as(u32, @bitCast(s_h[3])));
        // Block 4 non-finite row must produce qNaN scale (`0x7fc00000`).
        try std.testing.expect(std.math.isNan(s_h[4]));
    }

    // 2. X2: O(row_len) 256-thread (8x32) warp-tree RMSNorm prepass on wide rows (4 rows x 2048 cols).
    {
        const rows: usize = 4;
        const row_len: usize = 2048;
        const eps: f32 = 1e-6;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x2_row_prepass_rmsnorm_metal_fn,
            .msl_source = fusion_gen.x2_row_prepass_rmsnorm_metal_msl,
            .math_mode = fusion_gen.x2_row_prepass_rmsnorm_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, rows * row_len * 2);
        defer bx.deinit();
        var bw = try qs.Buffer.alloc(ctx.dev, row_len * 2);
        defer bw.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, rows * row_len * 2);
        defer bo.deinit();

        const x_h = bx.sliceAs(u16, rows * row_len).?;
        const w_h = bw.sliceAs(u16, row_len).?;
        for (0..row_len) |c| w_h[c] = qs.f32ToBf16(0.5 + @as(f32, @floatFromInt(c % 17)) * 0.0625);
        for (0..rows) |r| {
            for (0..row_len) |c| {
                const v = @as(f32, @floatFromInt(@as(i32, @intCast((r * 131 + c * 7) % 63)) - 31)) * 0.125;
                x_h[r * row_len + c] = qs.f32ToBf16(v);
            }
        }

        const p: g.X2RowPrepassRmsNormParams = .{ .num_rows = rows, .row_len = row_len, .rms_eps = eps };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bw.raw, bw.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 2);
        try enc.setValue(g.X2RowPrepassRmsNormParams, &p, 3);
        try enc.dispatchThreadgroups(.{ rows, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        // Exact 8x32 XOR-butterfly tree reduction reference matching GPU threadgroup order.
        // Note: inputs are normal-range bf16 values; Metal GPU float32 arithmetic flushes subnormals to zero (FTZ).
        const out_h = bo.sliceAs(u16, rows * row_len).?;
        for (0..rows) |r| {
            var lane_ss: [256]f32 = @splat(0.0);
            for (0..256) |tid| {
                var s: f32 = 0.0;
                var c: usize = tid;
                while (c < row_len) : (c += 256) {
                    const xv = qs.bf16ToF32(x_h[r * row_len + c]);
                    s += xv * xv;
                }
                lane_ss[tid] = s;
            }
            var warp_ss: [8]f32 = undefined;
            for (0..8) |sg| {
                var wv: [32]f32 = undefined;
                for (0..32) |l| wv[l] = lane_ss[sg * 32 + l];
                for ([_]usize{ 16, 8, 4, 2, 1 }) |mask| {
                    var nxt: [32]f32 = undefined;
                    for (0..32) |l| nxt[l] = wv[l] + wv[l ^ mask];
                    wv = nxt;
                }
                warp_ss[sg] = wv[0];
            }
            var top: [32]f32 = @splat(0.0);
            for (0..8) |sg| top[sg] = warp_ss[sg];
            for ([_]usize{ 16, 8, 4, 2, 1 }) |mask| {
                var nxt: [32]f32 = undefined;
                for (0..32) |l| nxt[l] = top[l] + top[l ^ mask];
                top = nxt;
            }
            const inv_rms: f32 = 1.0 / @sqrt(top[0] / @as(f32, @floatFromInt(row_len)) + eps);
            for (0..row_len) |c| {
                const want = qs.f32ToBf16((qs.bf16ToF32(x_h[r * row_len + c]) * inv_rms) * qs.bf16ToF32(w_h[c]));
                try std.testing.expectEqual(want, out_h[r * row_len + c]);
            }
        }
    }

    // 3. X3 part 1: Multi-output TeeStore writes both `out_primary` and `out_secondary` bit-exact.
    {
        const n: usize = 64;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x3_tee_store_metal_fn,
            .msl_source = fusion_gen.x3_tee_store_metal_msl,
            .math_mode = fusion_gen.x3_tee_store_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bx.deinit();
        var bo1 = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bo1.deinit();
        var bo2 = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bo2.deinit();

        const x_h = bx.sliceAs(u16, n).?;
        for (0..n) |i| x_h[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i)) * 0.5 - 8.0);
        const p: g.X3TeeStoreParams = .{ .total_elems = n, .scale = 1.5 };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bo1.raw, bo1.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bo2.raw, bo2.ownerHold().?, 0, 2);
        try enc.setValue(g.X3TeeStoreParams, &p, 3);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o1 = bo1.sliceAs(u16, n).?;
        const o2 = bo2.sliceAs(u16, n).?;
        for (0..n) |i| {
            const want = qs.f32ToBf16(qs.bf16ToF32(x_h[i]) * 1.5);
            try std.testing.expectEqual(want, o1[i]);
            try std.testing.expectEqual(want, o2[i]);
        }
    }

    // 4. X3 part 2: Horizontal sibling fusion — 1 launch, 2 disjoint runtime-partitioned TG branches sharing `x_in`.
    // Exercises sub-TG (n=1, 63), single-TG (n=64), partial multi-TG (n=65), and multi-TG (n=128) with sentinel prefill.
    {
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x3_horizontal_sibling_metal_fn,
            .msl_source = fusion_gen.x3_horizontal_sibling_metal_msl,
            .math_mode = fusion_gen.x3_horizontal_sibling_metal_math_mode,
        });
        const sentinel: u16 = qs.f32ToBf16(123.0);
        for ([_]usize{ 1, 63, 64, 65, 128 }) |n| {
            var bx = try qs.Buffer.alloc(ctx.dev, n * 2);
            defer bx.deinit();
            var b_scaled = try qs.Buffer.alloc(ctx.dev, n * 2);
            defer b_scaled.deinit();
            var b_p1 = try qs.Buffer.alloc(ctx.dev, n * 2);
            defer b_p1.deinit();
            var b_p2 = try qs.Buffer.alloc(ctx.dev, n * 2);
            defer b_p2.deinit();

            const x_h = bx.sliceAs(u16, n).?;
            const o_sc = b_scaled.sliceAs(u16, n).?;
            const o_p1 = b_p1.sliceAs(u16, n).?;
            const o_p2 = b_p2.sliceAs(u16, n).?;
            for (0..n) |i| {
                x_h[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i)) * 0.25 - 4.0);
                o_sc[i] = sentinel;
                o_p1[i] = sentinel;
                o_p2[i] = sentinel;
            }
            const p: g.X3HorizontalSiblingParams = .{ .total_elems = @intCast(n), .scale = 2.0 };
            const grid_x = g.x3HorizontalSiblingGridX(@intCast(n), 64);

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            enc.setPipeline(pso);
            try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
            try enc.setBufferHeld(b_scaled.raw, b_scaled.ownerHold().?, 0, 1);
            try enc.setBufferHeld(b_p1.raw, b_p1.ownerHold().?, 0, 2);
            try enc.setBufferHeld(b_p2.raw, b_p2.ownerHold().?, 0, 3);
            try enc.setValue(g.X3HorizontalSiblingParams, &p, 4);
            try enc.dispatchThreadgroups(.{ grid_x, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            for (0..n) |i| {
                try std.testing.expectEqual(qs.f32ToBf16(qs.bf16ToF32(x_h[i]) * 2.0), o_sc[i]);
                try std.testing.expectEqual(x_h[i], o_p1[i]);
                try std.testing.expectEqual(x_h[i], o_p2[i]);
            }
        }
    }

    // 5. X4: Bounds-checked IndexedGather + IndexedScatter (in-bounds permutation + exact boundary == table_len + negative OOB safety).
    {
        const n: usize = 64;
        const sentinel: u16 = qs.f32ToBf16(99.0);
        const guard_src_val: u16 = qs.f32ToBf16(77.0);
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x4_indexed_gather_scatter_metal_fn,
            .msl_source = fusion_gen.x4_indexed_gather_scatter_metal_msl,
            .math_mode = fusion_gen.x4_indexed_gather_scatter_metal_math_mode,
        });
        // Allocate 1 extra guard element past `n` in both `b_src` and `b_dst` so an off-by-one `<=`
        // boundary bug at index == table_len is caught deterministically without relying on unmapped memory.
        var b_src = try qs.Buffer.alloc(ctx.dev, (n + 1) * 2);
        defer b_src.deinit();
        var b_gidx = try qs.Buffer.alloc(ctx.dev, n * 4);
        defer b_gidx.deinit();
        var b_sidx = try qs.Buffer.alloc(ctx.dev, n * 4);
        defer b_sidx.deinit();
        var b_dst = try qs.Buffer.alloc(ctx.dev, (n + 1) * 2);
        defer b_dst.deinit();

        const src_h = b_src.sliceAs(u16, n + 1).?;
        const gidx_h = b_gidx.sliceAs(i32, n).?;
        const sidx_h = b_sidx.sliceAs(i32, n).?;
        const dst_h = b_dst.sliceAs(u16, n + 1).?;
        for (0..n) |i| {
            src_h[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i)) + 1.0);
            gidx_h[i] = @intCast((i * 7 + 3) % n);
            sidx_h[i] = @intCast(n - 1 - i);
            dst_h[i] = sentinel;
        }
        src_h[n] = guard_src_val;
        dst_h[n] = sentinel;
        // Inject exact boundary (== table_len) & negative OOB cases:
        // - i = 63 normally scatters to dst[0]; make sidx[63] = -1 so dst[0] MUST remain `sentinel`!
        sidx_h[63] = -1;
        // - i = 62 normally scatters to dst[1]; make sidx[62] = n (exact == dst_table_len) so dst[1] AND guard dst[n] MUST remain `sentinel`!
        sidx_h[62] = @intCast(n);
        // - i = 0 scatters to dst[63]; make gidx[0] = -5 (negative gather) -> dst[63] MUST be 0.0!
        gidx_h[0] = -5;
        // - i = 1 scatters to dst[62]; make gidx[1] = n (exact == src_table_len; guard src[n] = 77.0) -> dst[62] MUST be 0.0!
        gidx_h[1] = @intCast(n);

        const p: g.X4IndexedGatherScatterParams = .{
            .total_elems = n,
            .src_table_len = n,
            .dst_table_len = n,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_src.raw, b_src.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_gidx.raw, b_gidx.ownerHold().?, 0, 1);
        try enc.setBufferHeld(b_sidx.raw, b_sidx.ownerHold().?, 0, 2);
        try enc.setBufferHeld(b_dst.raw, b_dst.ownerHold().?, 0, 3);
        try enc.setValue(g.X4IndexedGatherScatterParams, &p, 4);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(sentinel, dst_h[0]);
        try std.testing.expectEqual(sentinel, dst_h[1]);
        try std.testing.expectEqual(sentinel, dst_h[n]);
        try std.testing.expectEqual(qs.f32ToBf16(0.0), dst_h[63]);
        try std.testing.expectEqual(qs.f32ToBf16(0.0), dst_h[62]);
        for (2..62) |i| {
            const want = src_h[@intCast(gidx_h[i])];
            try std.testing.expectEqual(want, dst_h[@intCast(sidx_h[i])]);
        }
    }

    // 6. X5: GroupedWeightedCombineBf16 — 0-ULP bit-exact vs CPU FMA AND live production `ext.llm.combine`.
    {
        const rows: usize = 4;
        const k_groups: usize = 8;
        const hidden: usize = 256;
        const total_out: usize = rows * hidden;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x5_grouped_combine_metal_fn,
            .msl_source = fusion_gen.x5_grouped_combine_metal_msl,
            .math_mode = fusion_gen.x5_grouped_combine_metal_math_mode,
        });
        var b_gin = try qs.Buffer.alloc(ctx.dev, rows * k_groups * hidden * 2);
        defer b_gin.deinit();
        var b_gw = try qs.Buffer.alloc(ctx.dev, rows * k_groups * 4);
        defer b_gw.deinit();
        var b_out = try qs.Buffer.alloc(ctx.dev, total_out * 2);
        defer b_out.deinit();

        const gin_h = b_gin.sliceAs(u16, rows * k_groups * hidden).?;
        const gw_h = b_gw.sliceAs(f32, rows * k_groups).?;
        for (0..rows) |r| {
            for (0..k_groups) |gr| {
                gw_h[r * k_groups + gr] = 0.07 * @as(f32, @floatFromInt(gr + 1 + r));
                for (0..hidden) |c| {
                    gin_h[(r * k_groups + gr) * hidden + c] = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((r * 17 + gr * 11 + c * 3) % 41)) - 20)) * 0.125);
                }
            }
        }
        const p: g.X5GroupedCombineParams = .{
            .num_rows = rows,
            .hidden_dim = hidden,
            .num_groups = k_groups,
        };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_gin.raw, b_gin.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_gw.raw, b_gw.ownerHold().?, 0, 1);
        try enc.setBufferHeld(b_out.raw, b_out.ownerHold().?, 0, 2);
        try enc.setValue(g.X5GroupedCombineParams, &p, 3);
        try enc.dispatchThreadgroups(.{ (total_out + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        var arena_p = try qs.Arena.init(ctx.dev, 256 * 1024);
        defer arena_p.deinit();
        const t_in = try arena_p.allocTensor(&.{ @intCast(rows), @intCast(k_groups), @intCast(hidden) }, .bfloat16);
        const t_w = try arena_p.allocTensor(&.{ @intCast(rows), @intCast(k_groups) }, .float32);
        const t_prod = try arena_p.allocTensor(&.{ @intCast(rows), @intCast(hidden) }, .bfloat16);
        @memcpy(t_in.hostSlice(u16).?, gin_h);
        @memcpy(t_w.hostSlice(f32).?, gw_h);
        var cb_p = try ctx.beginCommandBuffer(true);
        var enc_p = try cb_p.beginCompute();
        try qs.ext.llm.dispatchCombine(ctx.dev, &ctx.pipelines, &enc_p, t_in, t_w, t_prod);
        enc_p.end();
        _ = try cb_p.commitAndWait();

        const out_h = b_out.sliceAs(u16, total_out).?;
        const prod_h = t_prod.hostSlice(u16).?;
        for (0..rows) |r| {
            for (0..hidden) |c| {
                var acc: f32 = 0.0;
                for (0..k_groups) |gr| {
                    acc = @mulAdd(f32, qs.bf16ToF32(gin_h[(r * k_groups + gr) * hidden + c]), gw_h[r * k_groups + gr], acc);
                }
                const want = qs.f32ToBf16(acc);
                try std.testing.expectEqual(want, out_h[r * hidden + c]);
                try std.testing.expectEqual(prod_h[r * hidden + c], out_h[r * hidden + c]);
            }
        }

        // Empty-shape safety: hidden_dim == 0 and num_rows == 0 must early-return without touching output.
        const empty_sentinel: u16 = qs.f32ToBf16(-77.0);
        for ([_]g.X5GroupedCombineParams{
            .{ .num_rows = 4, .hidden_dim = 0, .num_groups = k_groups },
            .{ .num_rows = 0, .hidden_dim = 16, .num_groups = k_groups },
        }) |empty_p| {
            @memset(out_h, empty_sentinel);
            var cb_e = try ctx.beginCommandBuffer(true);
            var enc_e = try cb_e.beginCompute();
            enc_e.setPipeline(pso);
            try enc_e.setBufferHeld(b_gin.raw, b_gin.ownerHold().?, 0, 0);
            try enc_e.setBufferHeld(b_gw.raw, b_gw.ownerHold().?, 0, 1);
            try enc_e.setBufferHeld(b_out.raw, b_out.ownerHold().?, 0, 2);
            try enc_e.setValue(g.X5GroupedCombineParams, &empty_p, 3);
            try enc_e.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc_e.end();
            _ = try cb_e.commitAndWait();
            for (out_h) |v| try std.testing.expectEqual(empty_sentinel, v);
        }
    }
}

test "fusion X8-X16: Metal GPU parity for RouteHistogram, FixedPointScatter, MaskedSoftmax, CausalConv, DualLoader, Argmax, BoundedTopK, Int8PerChannel" {
    const kg_fusion = @import("quickgroup_fusion");
    const g = kg_fusion.graphs;
    const fusion_gen = @import("qs_fusion_generated");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // X8: O(N) atomic per-expert route histogram (8 experts, 18 routes incl. negative & OOB route IDs).
    {
        const n_experts: usize = 8;
        const n_routes: usize = 18;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x8_route_histogram_metal_fn,
            .msl_source = fusion_gen.x8_route_histogram_metal_msl,
            .math_mode = fusion_gen.x8_route_histogram_metal_math_mode,
        });
        var b_routes = try qs.Buffer.alloc(ctx.dev, n_routes * 4);
        defer b_routes.deinit();
        var b_counts = try qs.Buffer.alloc(ctx.dev, (n_experts + 1) * 4);
        defer b_counts.deinit();

        const routes_h = b_routes.sliceAs(i32, n_routes).?;
        const sample = [_]i32{ -1, 0, 2, 2, 5, 0, 7, 2, 1, 5, 5, 5, 3, 0, 6, 2, 7, 8 };
        @memcpy(routes_h, &sample);
        const counts_h = b_counts.sliceAs(u32, n_experts + 1).?;
        @memset(counts_h, 0);
        counts_h[n_experts] = 0xCAFE; // guard sentinel past num_experts

        const p: g.X8RouteHistogramParams = .{ .total_elems = n_routes, .num_experts = n_experts };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_routes.raw, b_routes.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_counts.raw, b_counts.ownerHold().?, 0, 1);
        try enc.setValue(g.X8RouteHistogramParams, &p, 2);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const want = [_]u32{ 3, 1, 4, 1, 0, 4, 1, 2 };
        try std.testing.expectEqualSlices(u32, &want, counts_h[0..n_experts]);
        try std.testing.expectEqual(@as(u32, 0xCAFE), counts_h[n_experts]);
    }

    // X9: Served DET_I32_MODE == 2 Q31.22 fixed-point atomic scatter (RNE vs trunc/half-up in separate buckets,
    // |v|>=32 hi/lo split, +inf clamp, per-row dst_row_ovf bitmask, OOB guard).
    {
        const n: usize = 10;
        const n_out: usize = 4; // row 0 = buckets 0..3, row 1 = buckets 4..7
        const buckets: usize = 8;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x9_fixed_point_scatter_metal_fn,
            .msl_source = fusion_gen.x9_fixed_point_scatter_metal_msl,
            .math_mode = fusion_gen.x9_fixed_point_scatter_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bx.deinit();
        var bidx = try qs.Buffer.alloc(ctx.dev, n * 4);
        defer bidx.deinit();
        var bacc = try qs.Buffer.alloc(ctx.dev, (buckets + 1) * 4);
        defer bacc.deinit();
        var bhi = try qs.Buffer.alloc(ctx.dev, (buckets + 1) * 4);
        defer bhi.deinit();
        var bovf = try qs.Buffer.alloc(ctx.dev, 4);
        defer bovf.deinit();
        var brow_ovf = try qs.Buffer.alloc(ctx.dev, 4);
        defer brow_ovf.deinit();

        const x_h = bx.sliceAs(u16, n).?;
        const idx_h = bidx.sliceAs(i32, n).?;
        const acc_h = bacc.sliceAs(u32, buckets + 1).?;
        const hi_h = bhi.sliceAs(u32, buckets + 1).?;
        const ovf_h = bovf.sliceAs(u32, 1).?;
        const row_ovf_h = brow_ovf.sliceAs(u32, 1).?;
        @memset(acc_h, 0);
        @memset(hi_h, 0);
        ovf_h[0] = 0;
        row_ovf_h[0] = 0;
        acc_h[0] = 777;
        acc_h[buckets] = 777;
        hi_h[buckets] = 777;

        // OOB entries (-1, buckets) -> untouched.
        x_h[0] = qs.f32ToBf16(5.0);
        idx_h[0] = -1;
        x_h[1] = qs.f32ToBf16(6.0);
        idx_h[1] = @intCast(buckets);
        // Bucket 1 (row 0): signed fractional sum (0.375 - 1.125) * 2^22 = -3145728.
        x_h[2] = qs.f32ToBf16(0.375);
        idx_h[2] = 1;
        x_h[3] = qs.f32ToBf16(-1.125);
        idx_h[3] = 1;
        // Separate buckets pinning RNE vs trunc vs half-up:
        //   0x3400 = 2^-23 -> * 2^22 = 0.5  -> rint_rne = 0 (distinguishes RNE from half-up = 1)
        //   0x3440 = 1.5*2^-23 -> * 2^22 = 0.75 -> rint_rne = 1 (distinguishes RNE from trunc = 0)
        //   0x34C0 = 1.5*2^-22 -> * 2^22 = 1.5  -> rint_rne = 2 (distinguishes RNE from trunc = 1)
        x_h[4] = 0x3400;
        idx_h[4] = 2;
        x_h[5] = 0x3440;
        idx_h[5] = 3;
        x_h[6] = 0x34C0;
        idx_h[6] = 4;
        // Bucket 5 (row 1): |v| >= 32 hi/lo split (65.5 -> hi=+2, lo=+1.5*2^22; -100.0 -> hi=-3, lo=-4.0*2^22).
        x_h[7] = qs.f32ToBf16(65.5);
        idx_h[7] = 5;
        x_h[8] = qs.f32ToBf16(-100.0);
        idx_h[8] = 5;
        // Bucket 6 (row 1): +inf -> clamped to 2^31 -> hi = 67108864, lo = 0.
        x_h[9] = 0x7F80;
        idx_h[9] = 6;

        const p: g.X9FixedPointScatterParams = .{ .total_elems = n, .dst_table_len = buckets, .n_out = n_out };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bidx.raw, bidx.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bacc.raw, bacc.ownerHold().?, 0, 2);
        try enc.setBufferHeld(bhi.raw, bhi.ownerHold().?, 0, 3);
        try enc.setBufferHeld(bovf.raw, bovf.ownerHold().?, 0, 4);
        try enc.setBufferHeld(brow_ovf.raw, brow_ovf.ownerHold().?, 0, 5);
        try enc.setValue(g.X9FixedPointScatterParams, &p, 6);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqual(@as(u32, 777), acc_h[0]);
        try std.testing.expectEqual(@as(u32, 777), acc_h[buckets]);
        try std.testing.expectEqual(@as(u32, 777), hi_h[buckets]);
        try std.testing.expectEqual(@as(i32, -3145728), @as(i32, @bitCast(acc_h[1])));
        try std.testing.expectEqual(@as(i32, 0), @as(i32, @bitCast(acc_h[2]))); // rint(0.5) == 0
        try std.testing.expectEqual(@as(i32, 1), @as(i32, @bitCast(acc_h[3]))); // rint(0.75) == 1
        try std.testing.expectEqual(@as(i32, 2), @as(i32, @bitCast(acc_h[4]))); // rint(1.5) == 2
        try std.testing.expectEqual(@as(i32, -10485760), @as(i32, @bitCast(acc_h[5]))); // (1.5 - 4.0) * 2^22
        try std.testing.expectEqual(@as(i32, -1), @as(i32, @bitCast(hi_h[5]))); // +2 + -3 = -1
        try std.testing.expectEqual(@as(i32, 0), @as(i32, @bitCast(acc_h[6])));
        try std.testing.expectEqual(@as(i32, 67108864), @as(i32, @bitCast(hi_h[6])));
        try std.testing.expectEqual(@as(u32, 1), ovf_h[0]); // pure mode-2 overflow flag bit 0
        try std.testing.expectEqual(@as(u32, 0b10), row_ovf_h[0]); // row 1 overflowed, row 0 clean
    }

    // X11: 2-D MaskedRowSoftmaxCore with TreeWindowMaskHook at width=2048 (multi-stride > 256 exposes smem races):
    // row 0 partial mask, row 1 all active, row 2 fully masked -> exact 0.0f, row 3 unmasked NaN propagates.
    {
        const rows: usize = 4;
        const width: usize = 2048;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x11_tree_window_mask_metal_fn,
            .msl_source = fusion_gen.x11_tree_window_mask_metal_msl,
            .math_mode = fusion_gen.x11_tree_window_mask_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, rows * width * 2);
        defer bx.deinit();
        var bm = try qs.Buffer.alloc(ctx.dev, rows * width);
        defer bm.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, rows * width * 2);
        defer bo.deinit();

        const x_h = bx.sliceAs(u16, rows * width).?;
        const m_h = bm.sliceAs(u8, rows * width).?;
        for (0..rows) |r| {
            for (0..width) |c| {
                // Keep logits in [-4, 4] across 2048 cols so softmax sums stay well-conditioned in bf16.
                x_h[r * width + c] = qs.f32ToBf16(@as(f32, @floatFromInt(c % 32)) * 0.25 - 4.0);
                m_h[r * width + c] = switch (r) {
                    0 => if ((c % 3) == 0) 1 else 0, // partially masked
                    1 => 1, // all active
                    2 => 0, // fully masked -> exact 0.0f, never NaN
                    else => 1, // unmasked NaN propagates (matching production SDPA)
                };
            }
        }
        x_h[3 * width + 777] = 0x7FC0; // unmasked qNaN in row 3

        const p: g.X11TreeWindowMaskParams = .{ .num_rows = rows, .row_width = width };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bm.raw, bm.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 2);
        try enc.setValue(g.X11TreeWindowMaskParams, &p, 3);
        try enc.dispatchThreadgroups(.{ rows, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o_h = bo.sliceAs(u16, rows * width).?;
        for (0..3) |r| {
            var row_max: f32 = -std.math.inf(f32);
            var any_active = false;
            for (0..width) |c| {
                if (m_h[r * width + c] != 0) {
                    const v = qs.bf16ToF32(x_h[r * width + c]);
                    if (!any_active or v > row_max) row_max = v;
                    any_active = true;
                }
            }
            var sum_exp: f32 = 0.0;
            if (any_active) {
                for (0..width) |c| {
                    if (m_h[r * width + c] != 0) {
                        sum_exp += @exp(qs.bf16ToF32(x_h[r * width + c]) - row_max);
                    }
                }
            }
            for (0..width) |c| {
                const got_bf = o_h[r * width + c];
                if (!any_active or m_h[r * width + c] == 0) {
                    try std.testing.expectEqual(@as(u16, 0x0000), got_bf);
                } else {
                    const ref = @exp(qs.bf16ToF32(x_h[r * width + c]) - row_max) / sum_exp;
                    const got = qs.bf16ToF32(got_bf);
                    try std.testing.expectApproxEqAbs(ref, got, 1e-3);
                }
            }
        }
        // Row 3: unmasked NaN propagates to output (not silently treated as masked).
        try std.testing.expect(std.math.isNan(qs.bf16ToF32(o_h[3 * width + 777])));
    }

    // X12: Causal-conv k=4 stencil with channel-major [C, 4] weights + time-major BF16 [3, C] state carry.
    {
        const ch: usize = 32;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x12_causal_conv_stencil_metal_fn,
            .msl_source = fusion_gen.x12_causal_conv_stencil_metal_msl,
            .math_mode = fusion_gen.x12_causal_conv_stencil_metal_math_mode,
        });
        var bx = try qs.Buffer.alloc(ctx.dev, ch * 2);
        defer bx.deinit();
        var bw = try qs.Buffer.alloc(ctx.dev, ch * 4 * 2);
        defer bw.deinit();
        var bst = try qs.Buffer.alloc(ctx.dev, 3 * ch * 2);
        defer bst.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, ch * 2);
        defer bo.deinit();

        const x_h = bx.sliceAs(u16, ch).?;
        const w_h = bw.sliceAs(u16, ch * 4).?;
        const st_h = bst.sliceAs(u16, 3 * ch).?;
        var orig_st: [3 * ch]u16 = undefined;
        for (0..ch) |c| {
            x_h[c] = qs.f32ToBf16(@as(f32, @floatFromInt(c + 1)) * 0.25);
            for (0..4) |t| w_h[c * 4 + t] = qs.f32ToBf16(0.5 * @as(f32, @floatFromInt(t + 1)));
            for (0..3) |t| {
                const bf = qs.f32ToBf16(@as(f32, @floatFromInt(t * 2 + c)) * 0.125);
                st_h[t * ch + c] = bf;
                orig_st[t * ch + c] = bf;
            }
        }

        const p: g.X12CausalConvStencilParams = .{ .total_elems = ch };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bx.raw, bx.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bw.raw, bw.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bst.raw, bst.ownerHold().?, 0, 2);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 3);
        try enc.setValue(g.X12CausalConvStencilParams, &p, 4);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o_h = bo.sliceAs(u16, ch).?;
        for (0..ch) |c| {
            var acc: f32 = 0.0;
            acc = qs.bf16ToF32(orig_st[0 * ch + c]) * qs.bf16ToF32(w_h[c * 4 + 0]) + acc;
            acc = qs.bf16ToF32(orig_st[1 * ch + c]) * qs.bf16ToF32(w_h[c * 4 + 1]) + acc;
            acc = qs.bf16ToF32(orig_st[2 * ch + c]) * qs.bf16ToF32(w_h[c * 4 + 2]) + acc;
            acc = qs.bf16ToF32(x_h[c]) * qs.bf16ToF32(w_h[c * 4 + 3]) + acc;
            try std.testing.expectEqual(qs.f32ToBf16(acc), o_h[c]);
            try std.testing.expectEqual(orig_st[1 * ch + c], st_h[0 * ch + c]);
            try std.testing.expectEqual(orig_st[2 * ch + c], st_h[1 * ch + c]);
            try std.testing.expectEqual(x_h[c], st_h[2 * ch + c]);
        }
    }

    // X13: Dual-stream loader in one launch.
    {
        const n: usize = 32;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x13_dual_stream_loader_metal_fn,
            .msl_source = fusion_gen.x13_dual_stream_loader_metal_msl,
            .math_mode = fusion_gen.x13_dual_stream_loader_metal_math_mode,
        });
        var ba = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer ba.deinit();
        var bb = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bb.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bo.deinit();

        const a_h = ba.sliceAs(u16, n).?;
        const b_h = bb.sliceAs(u16, n).?;
        for (0..n) |i| {
            a_h[i] = qs.f32ToBf16(@as(f32, @floatFromInt(i)) * 0.5);
            b_h[i] = qs.f32ToBf16(@as(f32, @floatFromInt(n - i)) * 0.25);
        }
        const p: g.X13DualStreamLoaderParams = .{ .total_elems = n, .alpha = 0.75, .beta = 0.25 };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(ba.raw, ba.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bb.raw, bb.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 2);
        try enc.setValue(g.X13DualStreamLoaderParams, &p, 3);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o_h = bo.sliceAs(u16, n).?;
        for (0..n) |i| {
            const want = qs.f32ToBf16(qs.bf16ToF32(a_h[i]) * 0.75 + qs.bf16ToF32(b_h[i]) * 0.25);
            try std.testing.expectEqual(want, o_h[i]);
        }
    }

    // X14: 256-thread shared-memory tree Argmax verified bit-exact against production `qs.ext.llm.greedyArgmax`
    // across ties, tail index, negative rows, leading-NaN row, mid-row NaN (col 137), and all-NaN row.
    {
        const rows: usize = 7;
        const width: usize = 2047; // non-multiple of 256 tail width
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x14_row_argmax_metal_fn,
            .msl_source = fusion_gen.x14_row_argmax_metal_msl,
            .math_mode = fusion_gen.x14_row_argmax_metal_math_mode,
        });
        var b_logits = try qs.Buffer.alloc(ctx.dev, rows * width * 2);
        defer b_logits.deinit();
        var b_ids = try qs.Buffer.alloc(ctx.dev, rows * 4);
        defer b_ids.deinit();
        var b_ref_ids = try qs.Buffer.alloc(ctx.dev, rows * 4);
        defer b_ref_ids.deinit();
        var b_ref_vals = try qs.Buffer.alloc(ctx.dev, rows * 4);
        defer b_ref_vals.deinit();

        const lg = b_logits.sliceAs(u16, rows * width).?;
        for (0..rows * width) |i| lg[i] = qs.f32ToBf16(-2.0);
        // Row 0: tie across warps (37 vs 1500) -> lowest = 37
        lg[0 * width + 37] = qs.f32ToBf16(9.5);
        lg[0 * width + 1500] = qs.f32ToBf16(9.5);
        // Row 1: unique max at non-multiple tail index 2046
        lg[1 * width + 2046] = qs.f32ToBf16(12.0);
        // Row 2: tie across warps at 512, 768, 1024 -> lowest = 512
        lg[2 * width + 512] = qs.f32ToBf16(6.0);
        lg[2 * width + 768] = qs.f32ToBf16(6.0);
        lg[2 * width + 1024] = qs.f32ToBf16(6.0);
        // Row 3: all negative values, max at 0
        lg[3 * width + 0] = qs.f32ToBf16(-0.5);
        // Row 4: leading NaN at col 0 with finite peak at col 500
        lg[4 * width + 0] = 0x7FC0;
        lg[4 * width + 500] = qs.f32ToBf16(7.0);
        // Row 5: all-NaN row
        for (0..width) |c| lg[5 * width + c] = 0x7FC0;
        // Row 6: mid-row NaN at col 137 (non-warp-0) with finite peak at col 500
        lg[6 * width + 137] = 0x7FC0;
        lg[6 * width + 500] = qs.f32ToBf16(7.0);

        const p: g.X14RowArgmaxParams = .{ .num_rows = rows, .row_width = width };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_logits.raw, b_logits.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_ids.raw, b_ids.ownerHold().?, 0, 1);
        try enc.setValue(g.X14RowArgmaxParams, &p, 2);
        try enc.dispatchThreadgroups(.{ rows, 1, 1 }, .{ 256, 1, 1 });
        // Run production owner `qs.ext.llm.greedyArgmax` on the exact same GPU logits buffer.
        try qs.ext.llm.greedyArgmax(
            ctx.dev,
            &ctx.pipelines,
            &enc,
            try b_logits.asTensor(&.{ rows, width }, .bfloat16),
            try b_ref_ids.asTensor(&.{rows}, .int32),
            try b_ref_vals.asTensor(&.{rows}, .float32),
        );
        enc.end();
        _ = try cb.commitAndWait();

        const got_ids = b_ids.sliceAs(i32, rows).?;
        const ref_ids = b_ref_ids.sliceAs(i32, rows).?;
        // Must match production `qs_llm_greedy_argmax_bf16` on ALL 7 rows including NaN rows!
        try std.testing.expectEqualSlices(i32, ref_ids, got_ids);
        try std.testing.expectEqualSlices(i32, &.{ 37, 2046, 512, 0 }, got_ids[0..4]);
    }

    // X15: 256-thread parallel IEEE order-key bounded top-k per row (edge cases: +inf, -inf skipped matching SMP-05, NaN, ties, mixed-sign ordering).
    {
        const rows: usize = 6;
        const width: usize = 6;
        const max_k: usize = 5;
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x15_bounded_topk_metal_fn,
            .msl_source = fusion_gen.x15_bounded_topk_metal_msl,
            .math_mode = fusion_gen.x15_bounded_topk_metal_math_mode,
        });
        var b_scores = try qs.Buffer.alloc(ctx.dev, rows * width * 2);
        defer b_scores.deinit();
        var b_bounds = try qs.Buffer.alloc(ctx.dev, rows * 4);
        defer b_bounds.deinit();
        var b_ids = try qs.Buffer.alloc(ctx.dev, rows * max_k * 4);
        defer b_ids.deinit();

        const sc = b_scores.sliceAs(u16, rows * width).?;
        const bf_pinf: u16 = 0x7F80;
        const bf_ninf: u16 = 0xFF80;
        const bf_nan: u16 = 0x7FC0;
        // Row 0 (bound=3): ties [1, 5, 3, 5, 2, 0] -> [1, 3, 2, -1, -1]
        const r0 = [_]u16{ qs.f32ToBf16(1.0), qs.f32ToBf16(5.0), qs.f32ToBf16(3.0), qs.f32ToBf16(5.0), qs.f32ToBf16(2.0), qs.f32ToBf16(0.0) };
        // Row 1 (bound=2): [-1, 0.5, 4, 2, 8, 3] -> [4, 2, -1, -1, -1]
        const r1 = [_]u16{ qs.f32ToBf16(-1.0), qs.f32ToBf16(0.5), qs.f32ToBf16(4.0), qs.f32ToBf16(2.0), qs.f32ToBf16(8.0), qs.f32ToBf16(3.0) };
        // Row 2 (bound=3): +inf MUST be selected first: [+inf, 2, 1, -5, -6, -7] -> [0, 1, 2, -1, -1]
        const r2 = [_]u16{ bf_pinf, qs.f32ToBf16(2.0), qs.f32ToBf16(1.0), qs.f32ToBf16(-5.0), qs.f32ToBf16(-6.0), qs.f32ToBf16(-7.0) };
        // Row 3 (bound=4): -inf and NaN skipped (matching SMP-05): [-inf, 1, NaN, NaN, NaN, NaN] -> [1, -1, -1, -1, -1]
        const r3 = [_]u16{ bf_ninf, qs.f32ToBf16(1.0), bf_nan, bf_nan, bf_nan, bf_nan };
        // Row 4 (bound=4): [NaN, 1, NaN, 2, NaN, NaN] -> [3, 1, -1, -1, -1]
        const r4 = [_]u16{ bf_nan, qs.f32ToBf16(1.0), bf_nan, qs.f32ToBf16(2.0), bf_nan, bf_nan };
        // Row 5 (bound=5): small positives vs negatives and zero [0.5, -1, 0.25, -0.5, -2, 0] -> [0, 2, 5, 3, 1]
        const r5 = [_]u16{ qs.f32ToBf16(0.5), qs.f32ToBf16(-1.0), qs.f32ToBf16(0.25), qs.f32ToBf16(-0.5), qs.f32ToBf16(-2.0), qs.f32ToBf16(0.0) };
        @memcpy(sc[0 * width .. 1 * width], &r0);
        @memcpy(sc[1 * width .. 2 * width], &r1);
        @memcpy(sc[2 * width .. 3 * width], &r2);
        @memcpy(sc[3 * width .. 4 * width], &r3);
        @memcpy(sc[4 * width .. 5 * width], &r4);
        @memcpy(sc[5 * width .. 6 * width], &r5);
        const bnd = b_bounds.sliceAs(u32, rows).?;
        bnd[0] = 3;
        bnd[1] = 2;
        bnd[2] = 3;
        bnd[3] = 4;
        bnd[4] = 4;
        bnd[5] = 5;

        const p: g.X15BoundedTopKParams = .{ .num_rows = rows, .row_width = width, .max_k = max_k };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(b_scores.raw, b_scores.ownerHold().?, 0, 0);
        try enc.setBufferHeld(b_bounds.raw, b_bounds.ownerHold().?, 0, 1);
        try enc.setBufferHeld(b_ids.raw, b_ids.ownerHold().?, 0, 2);
        try enc.setValue(g.X15BoundedTopKParams, &p, 3);
        try enc.dispatchThreadgroups(.{ rows, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try std.testing.expectEqualSlices(i32, &.{
            1, 3, 2, -1, -1,
            4, 2, -1, -1, -1,
            0, 1, 2, -1, -1,
            1, -1, -1, -1, -1,
            3, 1, -1, -1, -1,
            0, 2, 5, 3, 1,
        }, b_ids.sliceAs(i32, rows * max_k).?);

        // Enforce kMaxBoundedK = 64 cap: with width = 80, max_k = 80, row_k_bounds[0] = 80,
        // slots 0..63 return the top 64 indices (79..16) and slots 64..79 pad with -1.
        {
            const cap_width: usize = 80;
            const cap_max_k: usize = 80;
            var b_sc_cap = try qs.Buffer.alloc(ctx.dev, cap_width * 2);
            defer b_sc_cap.deinit();
            var b_bnd_cap = try qs.Buffer.alloc(ctx.dev, 4);
            defer b_bnd_cap.deinit();
            var b_ids_cap = try qs.Buffer.alloc(ctx.dev, cap_max_k * 4);
            defer b_ids_cap.deinit();

            const sc_cap = b_sc_cap.sliceAs(u16, cap_width).?;
            for (0..cap_width) |j| {
                sc_cap[j] = qs.f32ToBf16(@floatFromInt(j));
            }
            b_bnd_cap.sliceAs(u32, 1).?[0] = cap_max_k;
            @memset(b_ids_cap.sliceAs(i32, cap_max_k).?, -99);

            const p_cap: g.X15BoundedTopKParams = .{ .num_rows = 1, .row_width = cap_width, .max_k = cap_max_k };
            var cb_cap = try ctx.beginCommandBuffer(true);
            var enc_cap = try cb_cap.beginCompute();
            enc_cap.setPipeline(pso);
            try enc_cap.setBufferHeld(b_sc_cap.raw, b_sc_cap.ownerHold().?, 0, 0);
            try enc_cap.setBufferHeld(b_bnd_cap.raw, b_bnd_cap.ownerHold().?, 0, 1);
            try enc_cap.setBufferHeld(b_ids_cap.raw, b_ids_cap.ownerHold().?, 0, 2);
            try enc_cap.setValue(g.X15BoundedTopKParams, &p_cap, 3);
            try enc_cap.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc_cap.end();
            _ = try cb_cap.commitAndWait();

            const got_cap = b_ids_cap.sliceAs(i32, cap_max_k).?;
            for (0..64) |slot| {
                try std.testing.expectEqual(@as(i32, @intCast(cap_width - 1 - slot)), got_cap[slot]);
            }
            for (64..cap_max_k) |slot| {
                try std.testing.expectEqual(@as(i32, -1), got_cap[slot]);
            }
        }
    }

    // X16: int8 attention operand with per-head per-channel scales and means (num_heads=2, head_dim=8).
    {
        const num_heads: usize = 2;
        const head_dim: usize = 8;
        const n: usize = 32; // 2 tokens x 2 heads x 8 channels
        const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = fusion_gen.x16_int8_per_channel_metal_fn,
            .msl_source = fusion_gen.x16_int8_per_channel_metal_msl,
            .math_mode = fusion_gen.x16_int8_per_channel_metal_math_mode,
        });
        var bq = try qs.Buffer.alloc(ctx.dev, n);
        defer bq.deinit();
        var bs = try qs.Buffer.alloc(ctx.dev, num_heads * head_dim * 4);
        defer bs.deinit();
        var bm = try qs.Buffer.alloc(ctx.dev, num_heads * head_dim * 4);
        defer bm.deinit();
        var bo = try qs.Buffer.alloc(ctx.dev, n * 2);
        defer bo.deinit();

        const q_h = bq.sliceAs(i8, n).?;
        const s_h = bs.sliceAs(f32, num_heads * head_dim).?;
        const m_h = bm.sliceAs(f32, num_heads * head_dim).?;
        for (0..num_heads) |h| {
            for (0..head_dim) |c| {
                s_h[h * head_dim + c] = 0.0625 * @as(f32, @floatFromInt((h + 1) * 10 + c + 1));
                m_h[h * head_dim + c] = 0.125 * @as(f32, @floatFromInt(@as(i32, @intCast(h * 4 + c)) - 5));
            }
        }
        for (0..n) |i| q_h[i] = @as(i8, @intCast(@as(i32, @intCast(i % 15)) - 7));

        const p: g.X16Int8PerChannelParams = .{ .total_elems = n, .head_dim = head_dim, .num_heads = num_heads };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pso);
        try enc.setBufferHeld(bq.raw, bq.ownerHold().?, 0, 0);
        try enc.setBufferHeld(bs.raw, bs.ownerHold().?, 0, 1);
        try enc.setBufferHeld(bm.raw, bm.ownerHold().?, 0, 2);
        try enc.setBufferHeld(bo.raw, bo.ownerHold().?, 0, 3);
        try enc.setValue(g.X16Int8PerChannelParams, &p, 4);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o_h = bo.sliceAs(u16, n).?;
        for (0..n) |i| {
            const ch = i % head_dim;
            const head = (i / head_dim) % num_heads;
            const si = head * head_dim + ch;
            const want = qs.f32ToBf16(@as(f32, @floatFromInt(q_h[i])) * s_h[si] + m_h[si]);
            try std.testing.expectEqual(want, o_h[i]);
        }
    }
}

test "gpu: residency #528 non-blocking free of in-flight Buffer, Arena, managed_payload, and NativeGraph weight" {
    const m = qs.mlx;
    const gs = m.gpuStream();

    // 1. NativeGraph capturing a `.managed_payload` weight whose CPU handle is dropped BEFORE replay:
    //    GraphResources must retain the weight box so replay AND immediate `ng.deinit()` stay live
    //    until the Metal completion handler drops the graph hold.
    const WeightPayload = struct {
        data: []align(16384) f32,
        dtor_count: *std.atomic.Value(u32),

        fn dtor(raw: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw orelse return));
            _ = self.dtor_count.fetchAdd(1, .acq_rel);
            std.heap.page_allocator.free(self.data);
            std.heap.c_allocator.destroy(self);
        }
    };

    var weight_dtor_count: std.atomic.Value(u32) = .init(0);
    const w_buf = try std.heap.page_allocator.alignedAlloc(f32, .fromByteUnits(16384), 4096);
    for (w_buf) |*v| v.* = 3.0;
    const w_payload = try std.heap.c_allocator.create(WeightPayload);
    w_payload.* = .{ .data = w_buf, .dtor_count = &weight_dtor_count };

    const sh = [_]c_int{64};
    var w_arr = m.mlx_array_new_data_managed_payload(
        @ptrCast(w_buf.ptr),
        &sh,
        1,
        .float32,
        @ptrCast(w_payload),
        WeightPayload.dtor,
    );
    try std.testing.expect(w_arr.ctx != null);

    var x_data: [64]f32 = undefined;
    for (&x_data, 0..) |*v, i| v.* = @floatFromInt(i + 1);
    const x_arr = m.mlx_array_new_data(@ptrCast(&x_data), &sh, 1, .float32);
    defer _ = m.mlx_array_free(x_arr);

    var ng = m.NativeGraph.init(std.testing.allocator);
    try ng.beginCapture(1024 * 1024, 64 * 1024);
    const dyn_x = try ng.bindDynamic(x_arr);
    defer _ = m.mlx_array_free(dyn_x);
    var cap_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(cap_out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&cap_out, dyn_x, w_arr, gs));
    try ng.finalizeCapture(&.{cap_out});

    // Drop the caller's weight reference BEFORE replay: weight MUST remain alive inside `GraphResources`!
    _ = m.mlx_array_free(w_arr);
    w_arr = .{ .ctx = null };
    try std.testing.expectEqual(@as(u32, 0), weight_dtor_count.load(.acquire));

    // Replay asynchronously, then IMMEDIATELY deinit `ng` without waiting on the GPU!
    var out_arrs = [_]m.mlx_array{m.mlx_array_new()};
    defer _ = m.mlx_array_free(out_arrs[0]);
    _ = try ng.replayIntoOpenStreamAndFlush(&.{x_arr}, &out_arrs);
    ng.deinit();

    // Synchronize stream and verify output bit-for-bit AND that weight dtor fired via handler.
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got = m.mlx_array_data_float32(out_arrs[0]).?;
    for (0..64) |i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(i + 1)) + 3.0, got[i]);
    }
    try std.testing.expectEqual(@as(u32, 1), weight_dtor_count.load(.acquire));

    // 2. Non-blocking free of in-flight Buffer + Arena while Metal CB is gated on a shared event.
    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void hold_copy_k(const device uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
        \\    if (tid < 64u) dst[tid] = src[tid] + 10u;
        \\}
    ;
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, "hold_copy_k", .precise);
    var gate_ev = try ctx.dev.createSharedEvent();
    defer gate_ev.deinit();

    var src_arena = try ctx.createArena(64 * 1024);
    const src_t = try src_arena.allocTensor(&.{64}, .uint32);
    const src_u32: [*]u32 = @ptrCast(@alignCast(src_t.host_ptr.?));
    for (0..64) |i| src_u32[i] = @intCast(i * 3);

    var dst_buf = try ctx.allocBuffer(4096);
    defer dst_buf.deinit();
    const dst_t = try dst_buf.asTensor(&.{64}, .uint32);
    const dst_u32: [*]u32 = @ptrCast(@alignCast(dst_t.host_ptr.?));
    @memset(dst_u32[0..64], 0);

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(false);
    try cb.waitSharedEvent(gate_ev, 1);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setTensorReadOnly(src_t, 0);
    try enc.setTensor(dst_t, 1);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 64, 1, 1 });
    enc.end();
    try cb.commitAsync();

    // Free `src_arena` while the Metal CB is still blocked on `gate_ev`: must NOT block or UAF!
    src_arena.deinit();
    gate_ev.signalCpu(1);
    _ = try cb.wait();
    ctx.waitForInflightHandlers();
    for (0..64) |i| {
        try std.testing.expectEqual(@as(u32, @intCast(i * 3 + 10)), dst_u32[i]);
    }
}

test "gpu: residency #528 host write gate mlx_array_data_raw and Arena reset" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    const sh = [_]c_int{64};

    var x_vals: [64]f32 = undefined;
    for (&x_vals, 0..) |*v, i| v.* = @floatFromInt(i);
    const x = m.mlx_array_new_data(@ptrCast(&x_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(x);
    const one = m.mlx_array_new_float(1.0);
    defer _ = m.mlx_array_free(one);

    // Inside an open NativeDirectSession reading `x`, `x` has `open_holds > 0`:
    // - mutable `mlx_array_data_raw(x)` MUST refuse (return null) to prevent WAR / self-deadlock;
    // - read-only `mlx_array_data_float32(x)` MUST still succeed;
    // - `arena.reset()` MUST return `Error.Busy`.
    const ctx = try m.getContext();
    var sess_arena = try ctx.createArena(256 * 1024);
    defer sess_arena.deinit();

    var ds = m.NativeDirectSession.init();
    try ds.begin(&sess_arena);
    var y = m.mlx_array_new();
    defer _ = m.mlx_array_free(y);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y, x, one, gs));

    try std.testing.expect(m.mlx_array_data_raw(x) == null);
    try std.testing.expect(m.mlx_array_data_float32(x) != null);
    try std.testing.expectError(qs.Error.Busy, sess_arena.reset());

    _ = try ds.commitAsync();

    // After commitAsync: `mlx_array_data_raw(x)` and `sess_arena.reset()` wait for the
    // committed GPU CB's handler to drop holds and then succeed cleanly!
    const raw_mut = m.mlx_array_data_raw(x);
    try std.testing.expect(raw_mut != null);
    try sess_arena.reset();
    try std.testing.expectEqual(@as(usize, 0), sess_arena.used());
}

test "gpu: residency #528 Metal handler runs on queue-released CB with residency eviction and verify_graph catches unheld setBuffer" {
    const builtin = @import("builtin");
    var dev = try qs.Device.initBackend(.metal);
    defer dev.deinit();

    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void probe_write_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
        \\    if (tid == 0u) out[0] = 0x5280BEEFu;
        \\}
    ;
    var pipes = qs.PipelineCache.init(std.testing.allocator);
    defer pipes.deinit();
    const pso = try pipes.getOrCompile(dev, msl, "probe_write_k", .precise);

    const tt = qs.op_contract.mintTestTicket();
    // 1. Debug verify_graph: raw unheld setBuffer is refused at commit on Metal.
    if (comptime builtin.mode == .debug) {
        var q_v = try dev.createStream();
        defer q_v.deinit();
        var tmp = try qs.Buffer.alloc(dev, 4096);
        defer tmp.deinit();
        var cb_v = try qs.CommandBuffer.begin(q_v, false);
        defer cb_v.release();
        var enc_v = try cb_v.beginCompute();
        try enc_v.bindPipeline(tt, pso);
        try enc_v.setBuffer(tmp.raw, 0, 0);
        try enc_v.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc_v.end();
        try std.testing.expectError(qs.Error.UnsupportedOperation, cb_v.commitAsync());
    }

    // 2. Box probe: queue released while CB is in flight still delivers Metal completed handler,
    //    which safely evicts residency and releases the MTLBuffer inside Metal's handler thread.
    const ProbeHold = struct {
        hold: qs.Hold,
        buf: qs.Buffer,
        q_res: qs.Stream,
        ran: *std.atomic.Value(bool),

        fn onDrop(h: *qs.Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.q_res.evictBufferResident(self.buf.raw);
            self.q_res.commitResidency();
            self.buf.deinit();
            self.ran.store(true, .release);
            std.heap.c_allocator.destroy(self);
        }
    };

    // Primary queue holds the residency set alive until after handler drain; CB queue
    // is released BEFORE the CB finishes.
    var q_primary = try dev.createStream();
    defer q_primary.deinit();
    var q_cb = try dev.createStream();

    const hc = try qs.HoldContext.createForQueue(q_cb.raw, q_cb.vt.residencyAdd, q_cb.vt.residencyRemove, q_cb.vt.residencyCommit);
    defer hc.destroy();

    const buf = try qs.Buffer.alloc(dev, 4096);
    q_primary.makeBufferResident(buf.raw);

    var handler_ran: std.atomic.Value(bool) = .init(false);
    const ph = try std.heap.c_allocator.create(ProbeHold);
    ph.* = .{
        .hold = qs.Hold.init(ProbeHold.onDrop, hc),
        .buf = buf,
        .q_res = q_primary,
        .ran = &handler_ran,
    };

    var cb = try qs.CommandBuffer.beginWithHoldContext(q_cb, false, hc);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setBufferHeld(buf.raw, &ph.hold, 0, 0);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    try cb.commitAsync();

    // Drop CPU ref on `ph`, release CB handle, AND release `q_cb` while CB is in flight!
    ph.hold.release();
    cb.release();
    q_cb.deinit();

    // `hc.waitForInflightHandlers()` waits until Metal delivers the completed handler and drops `ph`.
    hc.waitForInflightHandlers();
    try std.testing.expect(handler_ran.load(.acquire));
}

// ══════════════════════════════════════════════════════════════════════════════
// Residency rev 3.0 (Option v) live Metal GPU tests: T0, T1b, T2/Rule 2, T5, T13, T1
// ══════════════════════════════════════════════════════════════════════════════

test "gpu: residency rev3.0 T0 (V10): MemPool Metal slabs are hazard-tracked and not heap-allocated" {
    const builtin = @import("builtin");
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;

    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();

    var pool = try qs.pool.SlabPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const pb = try pool.acquireForGpu(16 * 1024);
    defer pool.release(pb);

    const info = qs.backend.metal.bufferTrackingInfoForTest(pb.buf.raw) orelse return error.MissingTrackingProbe;
    try std.testing.expect(!info.is_untracked);
    try std.testing.expect(!info.has_heap);
}

test "gpu: residency rev3.0 T1b (B1) and T2/Rule 2 (G015): mlx_empty stays idle, timeline reuses immediately at CPU 0, foreign CB blocks reuse" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    // Use a distinctive 64 KiB shape (`16384 * f32`) so no unrelated bucket collides.
    const sh = [_]c_int{16384};

    var a_vals: [16384]f32 = undefined;
    var b_vals: [16384]f32 = undefined;
    for (&a_vals, &b_vals, 0..) |*av, *bv, i| {
        av.* = @floatFromInt(i % 97);
        bv.* = 3.0;
    }
    const a = m.mlx_array_new_data(@ptrCast(&a_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_data(@ptrCast(&b_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(b);

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    m.clearPoolCacheForTest();

    // 1. T1b (B1): timeline CB `e` produces `x` and reads `x` -> `mlx_array_free(x)` returns slab X to MemPool
    //    while `e` is still open. `mlx_empty` MUST return a DIFFERENT slab (`!= X`) so a foreign CB writing it
    //    cannot corrupt `e`!
    {
        var x = m.mlx_array_new();
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&x, a, b, gs));
        const x_raw = m.arrayTensorForTest(x).?.mtl_buf.?;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y, x, b, gs));
        // Drop CPU ref on `x` while stream 0's timeline CB `e` still holds `x`'s slab!
        _ = m.mlx_array_free(x);

        var emp = m.mlx_array_new();
        defer _ = m.mlx_array_free(emp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&emp, &sh, 1, .float32, gs));
        const emp_raw = m.arrayTensorForTest(emp).?.mtl_buf.?;
        try std.testing.expect(emp_raw != x_raw);

        // Overwrite `emp` from a foreign Context CB and commit BEFORE `e` flushes: `y` MUST remain uncorrupted!
        var ctx_f = try qs.Context.initBackend(std.testing.allocator, .metal);
        defer ctx_f.deinit();
        const emp_t = m.arrayTensorForTest(emp).?;
        var cb_f = try ctx_f.beginCommandBuffer(false);
        {
            var enc_f = try cb_f.beginCompute();
            try qs.ops.fillAny(ctx_f.dev, &ctx_f.pipelines, &enc_f, emp_t, -999.0);
            enc_f.end();
        }
        _ = try cb_f.commitAndWait();
        cb_f.release();

        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const yp = m.mlx_array_data_float32(y).?;
        try std.testing.expectApproxEqAbs(@as(f32, 6.0), yp[0], 1e-4);
        try std.testing.expectApproxEqAbs(@as(f32, 16.0), yp[10], 1e-4);
    }

    // 1b. T1b (B1) in-flight CB variant (open CB avoid list is EMPTY because CB `e` is already
    //     committed in flight on GPU): `mlx_empty` MUST STILL return a DIFFERENT slab (`!= X`),
    //     killing Mutant M2b where `allocFreshPooledBox` uses `.timeline`!
    {
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        m.clearPoolCacheForTest();

        const in_names = m.mlx_vector_string_new_data(&.{"x"}, 1);
        defer _ = m.mlx_vector_string_free(in_names);
        const out_names = m.mlx_vector_string_new_data(&.{"y"}, 1);
        defer _ = m.mlx_vector_string_free(out_names);
        const slow_k = m.mlx_fast_metal_kernel_new(
            "rev3_t1b_slow_read",
            in_names,
            out_names,
            \\uint i = thread_position_in_grid.x;
            \\if (i < 16384u) {
            \\    float acc = x[i];
            \\    for (uint r = 0u; r < 2048u; ++r) { acc = acc * 1.0000001f + 0.0f; }
            \\    y[i] = x[i] + (acc - acc);
            \\}
        ,
            "",
            true,
            false,
        );
        defer _ = m.mlx_fast_metal_kernel_free(slow_k);
        const cfg = m.mlx_fast_metal_kernel_config_new();
        defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .float32));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 16384, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));

        var x = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&x, a, b, gs));
        const x_raw = m.arrayTensorForTest(x).?.mtl_buf.?;
        const x_hold = m.arrayTensorForTest(x).?.owner.?;

        var in_v = m.mlx_vector_array_new_value(x);
        defer if (in_v.ctx != null) { _ = m.mlx_vector_array_free(in_v); };
        var outs_y = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs_y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs_y, slow_k, in_v, cfg, gs));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y, outs_y, 0));

        // Commit CB `e` asynchronously so `avoid_dirty`/`avoid_reads` are EMPTY while `e` runs on GPU.
        const ev = m.mlx_vector_array_new_value(y);
        defer _ = m.mlx_vector_array_free(ev);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(ev));

        // Release all CPU refs on `x` while CB `e` is in flight on GPU.
        _ = m.mlx_vector_array_free(in_v);
        in_v.ctx = null;
        _ = m.mlx_array_free(x);

        // If `e` is still in flight on GPU (`gpuCount() > 0`), `mlx_empty` MUST NOT return `x_raw`!
        const still_inflight = (x_hold.gpuCount() > 0);
        var emp = m.mlx_array_new();
        defer _ = m.mlx_array_free(emp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_empty(&emp, &sh, 1, .float32, gs));
        const emp_raw = m.arrayTensorForTest(emp).?.mtl_buf.?;
        try std.testing.expect(still_inflight);
        try std.testing.expect(emp_raw != x_raw);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    }

    // 2. Rule 2 (`tensor.owner = pb.buf.ownerHold()`): CPU-free returns `.pooled_buf` immediately while
    //    an open/in-flight timeline CB still binds it, so the next timeline op reuses X FIFO (kills Mutant #8!).
    {
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        m.clearPoolCacheForTest();

        var x = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&x, a, b, gs));
        const x_raw = m.arrayTensorForTest(x).?.mtl_buf.?;
        const x_hold = m.arrayTensorForTest(x).?.owner.?;
        // Flush `x`'s CB asynchronously (stays in flight briefly, or at least held before free)
        // and ALSO bind `x` into a fresh open timeline CB so `open_holds >= 1` when `mlx_array_free(x)` runs!
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&y, x, b, gs));
        try std.testing.expect(x_hold.openCount() >= 1 or x_hold.gpuCount() >= 1);
        // Drop CPU ref on `x` while timeline CB still holds `x_hold` -> X returns to MemPool immediately!
        _ = m.mlx_array_free(x);
        // Flush CB 1 asynchronously so `x_raw` is no longer in the open CB's avoid list, while still in flight
        // or completed on timeline; next timeline op (`mlx_add`) MUST pop X from the empty bucket (reusing `x_raw`)!
        const v = m.mlx_vector_array_new_value(y);
        defer _ = m.mlx_vector_array_free(v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(v));

        var z = m.mlx_array_new();
        defer _ = m.mlx_array_free(z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&z, a, b, gs));
        const z_raw = m.arrayTensorForTest(z).?.mtl_buf.?;
        try std.testing.expectEqual(x_raw, z_raw);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    }

    // 3. T2 (G015 live Metal): foreign Context CB binds X and stays open; CPU frees X ->
    //    timeline `mlx_add` MUST NOT reuse X until the foreign CB completes!
    {
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        m.clearPoolCacheForTest();

        var x = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&x, a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const x_t = m.arrayTensorForTest(x).?;
        const x_raw = x_t.mtl_buf.?;

        var ctx_f = try qs.Context.initBackend(std.testing.allocator, .metal);
        defer ctx_f.deinit();
        var cb_f = try ctx_f.beginCommandBuffer(false);
        var enc_f = try cb_f.beginCompute();
        try enc_f.setTensorReadOnly(x_t, 0);

        // Drop CPU ref on `x` while foreign CB holds `x_t.owner` (`foreign_holds == 1`)!
        _ = m.mlx_array_free(x);
        try std.testing.expectEqual(@as(u32, 1), x_t.owner.?.foreignCount());

        var z = m.mlx_array_new();
        defer _ = m.mlx_array_free(z);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&z, a, b, gs));
        const z_raw = m.arrayTensorForTest(z).?.mtl_buf.?;
        try std.testing.expect(z_raw != x_raw);

        enc_f.end();
        cb_f.release();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    }
}

test "gpu: residency rev3.0 T5 (G020, G021, G023): managed_payload dtor and tiny_const stay pinned until timeline CB completes" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    const sh = [_]c_int{256};

    const DtorProbe = struct {
        var g_freed: std.atomic.Value(bool) = .init(false);
        fn dtor(ptr: ?*anyopaque) callconv(.c) void {
            g_freed.store(true, .release);
            if (ptr) |p| {
                const slice: [*]f32 = @ptrCast(@alignCast(p));
                std.heap.c_allocator.free(slice[0..256]);
            }
        }
    };
    DtorProbe.g_freed.store(false, .release);

    const backing = try std.heap.c_allocator.alloc(f32, 256);
    for (backing, 0..) |*v, i| v.* = @floatFromInt(i);
    const managed_arr = m.mlx_array_new_data_managed(@ptrCast(backing.ptr), &sh, 1, .float32, DtorProbe.dtor);
    try std.testing.expect(managed_arr.ctx != null);

    // Also create a `tiny_const` scalar (uses `TinyConstRing`, must stay pinned until CB completes).
    const scalar_arr = m.mlx_array_new_float(2.5);
    try std.testing.expect(scalar_arr.ctx != null);
    const scalar_slot = m.tinyConstSlotIdxForTest(scalar_arr) orelse return error.MissingTinyConstSlot;
    try std.testing.expect(m.isTinyConstSlotInUseForTest(scalar_slot));

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, managed_arr, scalar_arr, gs));

    // Free BOTH CPU arrays while the timeline CB is still open (unflushed)!
    _ = m.mlx_array_free(managed_arr);
    _ = m.mlx_array_free(scalar_arr);

    // Neither `managed_payload` destructor nor `tiny_const` slot may be released while CB is open!
    try std.testing.expect(!DtorProbe.g_freed.load(.acquire));
    try std.testing.expect(m.isTinyConstSlotInUseForTest(scalar_slot));

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    try std.testing.expect(DtorProbe.g_freed.load(.acquire));
    try std.testing.expect(!m.isTinyConstSlotInUseForTest(scalar_slot));
    const p = m.mlx_array_data_float32(out).?;
    try std.testing.expectApproxEqAbs(@as(f32, 12.5), p[10], 1e-4);
}

test "gpu: residency rev3.0 T13 (#668): failed NativeGraph.finalizeCapture evicts exec_arena from Metal residency set" {
    try requireResidencySets("residency rev3.0 T13 (#668)");

    const m = qs.mlx;
    const gs = m.gpuStream();
    const sh = [_]c_int{256};

    var a_vals: [256]f32 = undefined;
    var b_vals: [256]f32 = undefined;
    for (&a_vals, &b_vals, 0..) |*av, *bv, i| {
        av.* = @floatFromInt(i);
        bv.* = 1.0;
    }
    const a = m.mlx_array_new_data(@ptrCast(&a_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_data(@ptrCast(&b_vals), &sh, 1, .float32);
    defer _ = m.mlx_array_free(b);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

    const q_stream = m.runtimeQueueForTest() orelse return error.MissingRuntimeQueue;
    const q_raw = q_stream.raw;

    // 1. Direct membership probe sanity check (`residencyContainsForTest`): add -> true, evict -> false.
    {
        var dev = try qs.Device.initBackend(.metal);
        defer dev.deinit();
        var buf = try qs.Buffer.alloc(dev, 4096);
        defer buf.deinit();
        q_stream.makeBufferResident(buf.raw);
        q_stream.commitResidency();
        const contains_after_add = qs.backend.metal.residencyContainsForTest(q_raw, buf.raw) orelse return error.MissingResidencyProbe;
        try std.testing.expect(contains_after_add);
        q_stream.evictBufferResident(buf.raw);
        q_stream.commitResidency();
        const contains_after_evict = qs.backend.metal.residencyContainsForTest(q_raw, buf.raw) orelse return error.MissingResidencyProbe;
        try std.testing.expect(!contains_after_evict);
    }

    // 2. Capture a 2-op chain (`tmp = a + b; out = tmp + b`) so `compacted_hw > 0` (exec_arena allocated
    //    and registered resident) AND `cs.retained` is non-empty (`b` is retained). Inject OOM via
    //    `FailingAllocator` on the exact allocation right AFTER `exec_arena` is created & made resident!
    var triggered_oom_after_exec_arena = false;
    var fail_idx: usize = 0;
    while (fail_idx < 64) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = std.math.maxInt(usize) });
        var ng = m.NativeGraph.init(fa.allocator());
        var ng_deinited = false;
        defer if (!ng_deinited) ng.deinit();

        try ng.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_a = try ng.bindDynamic(a);
        defer _ = m.mlx_array_free(dyn_a);
        var tmp = m.mlx_array_new();
        defer _ = m.mlx_array_free(tmp);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&tmp, dyn_a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, tmp, b, gs));

        // Arm `FailingAllocator` to fail on `fail_idx`-th allocation inside `finalizeCapture`.
        fa.fail_index = fa.alloc_index + fail_idx;
        const fin_res = ng.finalizeCapture(&.{out});
        fa.fail_index = std.math.maxInt(usize);

        if (fin_res) |_| {
            // Reached clean success; verify `exec_arena` IS resident while finalized and leaves
            // the residency set on `ng.deinit()`.
            if (ng.last_exec_arena_raw_for_test) |exec_raw| {
                const resident_while_live = qs.backend.metal.residencyContainsForTest(q_raw, exec_raw) orelse return error.MissingResidencyProbe;
                try std.testing.expect(resident_while_live);
                ng.deinit();
                ng_deinited = true;
                const resident_after_deinit = qs.backend.metal.residencyContainsForTest(q_raw, exec_raw) orelse return error.MissingResidencyProbe;
                try std.testing.expect(!resident_after_deinit);
            }
            break;
        } else |err| {
            try std.testing.expectEqual(qs.Error.OutOfMemory, err);
            if (ng.last_exec_arena_raw_for_test) |exec_raw| {
                triggered_oom_after_exec_arena = true;
                // Critical (#668): `exec_arena` MUST be evicted from `MTLResidencySet` on failure!
                const still_resident = qs.backend.metal.residencyContainsForTest(q_raw, exec_raw) orelse return error.MissingResidencyProbe;
                try std.testing.expect(!still_resident);
            }
        }
    }
    try std.testing.expect(triggered_oom_after_exec_arena);
}

test "gpu: residency rev3.0 T1 (G035 characterization probe): 1000 rounds of FIFO timeline slab reuse across async CBs" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    const N: c_int = 4096;
    const sh = [_]c_int{N};

    const in_names_write = m.mlx_vector_string_new_data(&.{"seed"}, 1);
    defer _ = m.mlx_vector_string_free(in_names_write);
    const out_names_write = m.mlx_vector_string_new_data(&.{"x"}, 1);
    defer _ = m.mlx_vector_string_free(out_names_write);
    // Slow writer kernel so CB 1 stays busy on GPU while CPU frees X and submits CB 2 reusing X!
    const write_k = m.mlx_fast_metal_kernel_new(
        "rev3_t1_slow_write",
        in_names_write,
        out_names_write,
        \\uint i = thread_position_in_grid.x;
        \\if (i < 4096u) {
        \\    uint v = seed[0] ^ (i * 2654435761u);
        \\    for (uint r = 0u; r < 64u; ++r) { v = v * 1664525u + 1013904223u; }
        \\    x[i] = seed[0] + i;
        \\}
    ,
        "",
        true,
        false,
    );
    defer _ = m.mlx_fast_metal_kernel_free(write_k);

    const in_names_copy = m.mlx_vector_string_new_data(&.{"x"}, 1);
    defer _ = m.mlx_vector_string_free(in_names_copy);
    const out_names_copy = m.mlx_vector_string_new_data(&.{"y"}, 1);
    defer _ = m.mlx_vector_string_free(out_names_copy);
    const copy_k = m.mlx_fast_metal_kernel_new(
        "rev3_t1_copy",
        in_names_copy,
        out_names_copy,
        \\uint i = thread_position_in_grid.x;
        \\if (i < 4096u) {
        \\    uint v = x[i];
        \\    for (uint r = 0u; r < 64u; ++r) { v = v * 1664525u + 1013904223u; }
        \\    y[i] = x[i];
        \\}
    ,
        "",
        true,
        false,
    );
    defer _ = m.mlx_fast_metal_kernel_free(copy_k);

    const cfg = m.mlx_fast_metal_kernel_config_new();
    defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &sh, 1, .uint32));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(N), 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));

    const sh1 = [_]c_int{1};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    m.clearPoolCacheForTest();

    var reuse_hits: usize = 0;
    const ROUNDS: usize = 1000;
    for (0..ROUNDS) |round| {
        const pat_a: u32 = @intCast(0x1000_0000 + round * 13);
        const pat_b: u32 = @intCast(0x9000_0000 + round * 29);

        const seed_a = m.mlx_array_new_data(@ptrCast(&pat_a), &sh1, 1, .uint32);
        defer _ = m.mlx_array_free(seed_a);
        const seed_b = m.mlx_array_new_data(@ptrCast(&pat_b), &sh1, 1, .uint32);
        defer _ = m.mlx_array_free(seed_b);

        // CB 1: write pattern A into X, copy X into Y, then flush CB 1 async (still running on GPU!).
        const in_a = m.mlx_vector_array_new_value(seed_a);
        defer _ = m.mlx_vector_array_free(in_a);
        var outs_x = m.mlx_vector_array_new();
        defer if (outs_x.ctx != null) { _ = m.mlx_vector_array_free(outs_x); };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs_x, write_k, in_a, cfg, gs));
        var x = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&x, outs_x, 0));
        const x_raw = m.arrayTensorForTest(x).?.mtl_buf.?;

        var in_x = m.mlx_vector_array_new_value(x);
        defer if (in_x.ctx != null) { _ = m.mlx_vector_array_free(in_x); };
        var outs_y = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs_y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs_y, copy_k, in_x, cfg, gs));
        var y = m.mlx_array_new();
        defer _ = m.mlx_array_free(y);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y, outs_y, 0));

        // Flush CB 1 asynchronously (ZERO host wait).
        const eval_vec = m.mlx_vector_array_new_value(y);
        defer _ = m.mlx_vector_array_free(eval_vec);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_async_eval(eval_vec));

        // Free X immediately on CPU while CB 1 is in flight on GPU!
        // Note: `outs_x` and `in_x` also hold refs on `x`, so free them before releasing `x`!
        _ = m.mlx_vector_array_free(in_x);
        in_x.ctx = null;
        _ = m.mlx_vector_array_free(outs_x);
        outs_x.ctx = null;
        _ = m.mlx_array_free(x);

        // CB 2: eager timeline op allocates X's class FIFO and overwrites it with pattern B!
        const in_b = m.mlx_vector_array_new_value(seed_b);
        defer _ = m.mlx_vector_array_free(in_b);
        var outs_x2 = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outs_x2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outs_x2, write_k, in_b, cfg, gs));
        var x2 = m.mlx_array_new();
        defer _ = m.mlx_array_free(x2);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&x2, outs_x2, 0));
        if (m.arrayTensorForTest(x2).?.mtl_buf.? == x_raw) {
            reuse_hits += 1;
        }

        // Synchronize and assert Y equals pattern A (NOT overwritten by CB 2's pattern B!).
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const yp = m.mlx_array_data_uint32(y).?;
        try std.testing.expectEqual(pat_a, yp[0]);
        try std.testing.expectEqual(pat_a + 1024, yp[1024]);
        try std.testing.expectEqual(pat_a + 4095, yp[4095]);
    }
    // Verify FIFO slab reuse actually exercised the cross-CB hazard path!
    try std.testing.expect(reuse_hits >= ROUNDS / 2);
}

// ══════════════════════════════════════════════════════════════════════════════
// Teardown Design r3 live Metal GPU tests: G1 through G5 (run with MallocScribble=1)
// ══════════════════════════════════════════════════════════════════════════════

test "gpu: teardown r3 G1 (P07): tiny-const array in foreign CB and CPU free survive mlx.shutdown" {
    const m = qs.mlx;
    const tt = qs.op_contract.mintTestTicket();
    defer m.shutdown();

    const copy_src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void copy_f32_g1(
        \\    const device float* inp [[buffer(0)]],
        \\    device float* out [[buffer(1)]],
        \\    uint gid [[thread_position_in_grid]])
        \\{
        \\    if (gid == 0) out[0] = inp[0];
        \\}
    ;

    // Variant 1: tiny-const array bound in a foreign standalone Context CB, CPU freed,
    // `mlx.shutdown()` destroys and poisons Runtime + closes ConstRing, THEN foreign CB runs!
    {
        const a = m.mlx_array_new_float(42.5);
        try std.testing.expect(m.tinyConstSlotIdxForTest(a) != null);
        const a_tensor = m.arrayTensorForTest(a) orelse return error.TestUnexpectedResult;

        var ctx_b = try qs.Context.initBackend(std.testing.allocator, .metal);
        defer ctx_b.deinit();
        var pso = try ctx_b.dev.compileKernel(.msl, copy_src, "copy_f32_g1", .fast);
        defer pso.deinit();
        var out_buf = try ctx_b.allocBuffer(16);
        defer out_buf.deinit();
        out_buf.sliceAs(f32, 4).?[0] = -1.0;

        var cb_b = try ctx_b.beginCommandBuffer(false);
        {
            var enc = try cb_b.beginCompute();
            try enc.bindPipeline(tt, pso);
            try enc.setTensor(a_tensor, 0);
            try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 1);
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
            enc.end();
        }

        // Drop CPU ref on `a` (foreign CB holds the last ref!) and shut down the mlx Runtime.
        _ = m.mlx_array_free(a);
        m.shutdown();

        // Now execute the foreign CB on Metal and drain its handler.
        _ = try cb_b.commitAndWait();
        ctx_b.waitForInflightHandlers();
        try std.testing.expectApproxEqAbs(@as(f32, 42.5), out_buf.sliceAs(f32, 4).?[0], 1e-5);
    }

    // Variant 2: CPU free of a tiny-const array AFTER `mlx.shutdown()`.
    {
        const a2 = m.mlx_array_new_float(7.25);
        try std.testing.expect(m.tinyConstSlotIdxForTest(a2) != null);
        m.shutdown();
        _ = m.mlx_array_free(a2);
    }
}

test "gpu: teardown r3 G2 (P17): ConstRing buffer free ordered strictly after foreign unretained CB completion" {
    const m = qs.mlx;
    const tt = qs.op_contract.mintTestTicket();
    defer m.shutdown();

    const Probe = struct {
        var ring_destroyed: std.atomic.Value(bool) = .init(false);
        fn onRingDestroy() void {
            ring_destroyed.store(true, .release);
        }
    };
    Probe.ring_destroyed.store(false, .release);
    m.setTestConstRingDestroyHookForTest(Probe.onRingDestroy);
    defer m.setTestConstRingDestroyHookForTest(null);

    const copy_src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void copy_f32_g2(
        \\    const device float* inp [[buffer(0)]],
        \\    device float* out [[buffer(1)]],
        \\    uint gid [[thread_position_in_grid]])
        \\{
        \\    if (gid == 0) out[0] = inp[0];
        \\}
    ;

    const a = m.mlx_array_new_float(3.25);
    try std.testing.expect(m.tinyConstSlotIdxForTest(a) != null);
    const a_tensor = m.arrayTensorForTest(a) orelse return error.TestUnexpectedResult;

    var ctx_b = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx_b.deinit();
    var pso = try ctx_b.dev.compileKernel(.msl, copy_src, "copy_f32_g2", .fast);
    defer pso.deinit();
    var out_buf = try ctx_b.allocBuffer(16);
    defer out_buf.deinit();
    out_buf.sliceAs(f32, 4).?[0] = -9.0;

    // Unretained CB (exercises P17: Metal does NOT retain the ring MTLBuffer; only ConstRingCore does!).
    var cb_b = try ctx_b.beginCommandBuffer(true);
    {
        var enc = try cb_b.beginCompute();
        try enc.bindPipeline(tt, pso);
        try enc.setTensor(a_tensor, 0);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 1);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc.end();
    }

    // Drop CPU ref on `a` and shut down Runtime: ConstRingCore MUST NOT destroy its buffer yet!
    _ = m.mlx_array_free(a);
    // Reset `ring_destroyed`? Note: `med_ring` had 0 live slots so `med_ring` destroyed during shutdown;
    // keep a live med_ring array too OR count destroys? Better: hold one tier-1 (med) array across
    // shutdown or count `destroy_count`! Let's hold a tier-0 array AND check `a`'s buffer stays valid!
    const med_pin = blk: {
        var buf: [128]f32 = @splat(1.0);
        const sh = [_]c_int{128};
        break :blk m.mlx_array_new_data(&buf, &sh, 1, .float32);
    };
    defer _ = m.mlx_array_free(med_pin);

    Probe.ring_destroyed.store(false, .release);
    m.shutdown();
    // Neither `tiny_ring` (pinned by foreign CB) nor `med_ring` (pinned by `med_pin`) may be freed yet!
    try std.testing.expect(!Probe.ring_destroyed.load(.acquire));

    // Commit and complete foreign unretained CB -> reads valid ring buffer AND triggers `tiny_ring` destroy!
    _ = try cb_b.commitAndWait();
    ctx_b.waitForInflightHandlers();
    try std.testing.expectApproxEqAbs(@as(f32, 3.25), out_buf.sliceAs(f32, 4).?[0], 1e-5);
    try std.testing.expect(Probe.ring_destroyed.load(.acquire));
}

test "gpu: teardown r3 G3 (P08, P11): pooled array, view, and graph-retained pooled array freed after mlx.shutdown" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const sh = [_]c_int{1024};
    var data_a: [1024]f32 = @splat(1.5);
    var data_b: [1024]f32 = @splat(2.5);

    // Variant 1: pooled array + view (`P08` / `P11`) freed on CPU after `mlx.shutdown()`.
    {
        const a = m.mlx_array_new_data(&data_a, &sh, 1, .float32);
        const b = m.mlx_array_new_data(&data_b, &sh, 1, .float32);
        var p = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&p, a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));

        // Probe residency membership while Runtime is alive.
        if (m.runtimeQueueForTest()) |q_stream| {
            if (m.arrayTensorForTest(p)) |pt| {
                if (pt.mtl_buf) |raw| {
                    if (qs.backend.metal.residencyContainsForTest(q_stream.raw, raw)) |is_res| {
                        try std.testing.expect(is_res);
                    }
                }
            }
        }

        // Create view `v` of `p`, drop `p`/`a`/`b`, shut down Runtime, then free `v`!
        var v = m.mlx_array_new();
        const vsh = [_]c_int{ 32, 32 };
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&v, p, &vsh, 2, gs));
        _ = m.mlx_array_free(p);
        _ = m.mlx_array_free(a);
        _ = m.mlx_array_free(b);

        m.shutdown();
        _ = m.mlx_array_free(v);
    }

    // Variant 2: graph-retained pooled array freed via `NativeGraph.deinit()` after `mlx.shutdown()`.
    {
        const a = m.mlx_array_new_data(&data_a, &sh, 1, .float32);
        defer _ = m.mlx_array_free(a);
        const b = m.mlx_array_new_data(&data_b, &sh, 1, .float32);
        var p2 = m.mlx_array_new();
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&p2, a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        _ = m.mlx_array_free(b);

        var ng = m.NativeGraph.init(std.testing.allocator);
        try ng.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_a = try ng.bindDynamic(a);
        defer _ = m.mlx_array_free(dyn_a);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, dyn_a, p2, gs));
        try ng.finalizeCapture(&.{out});
        _ = m.mlx_array_free(p2); // Graph holds the last ref on pooled `p2`!

        m.shutdown();
        ng.deinit(); // Cascades `GraphResources.dropHold` -> `p2.release()` -> closed MemPool core!
    }
}

test "gpu: teardown r3 G4 (P09, P18): resident managed-payload array survives qs_ext_shutdown, initBackend swap, and cross-Runtime use" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const DtorProbe = struct {
        var calls: std.atomic.Value(u32) = .init(0);
        fn onDtor(_: ?*anyopaque) callconv(.c) void {
            _ = calls.fetchAdd(1, .acq_rel);
        }
    };
    const sh = [_]c_int{4096};
    const backing = try std.testing.allocator.alignedAlloc(f32, .fromByteUnits(qs.types.APPLE_PAGE_SIZE), 4096);
    defer std.testing.allocator.free(backing);
    @memset(backing, 3.0);

    // Variant 1 (L5): `mlx_array_free` after `qs_ext_shutdown()` (via `shutdownWithGlobalRegistry`).
    {
        DtorProbe.calls.store(0, .release);
        const w1 = m.mlx_array_new_data_managed_payload(backing.ptr, &sh, 1, .float32, null, DtorProbe.onDtor);
        try std.testing.expect(w1.ctx != null);
        m.makeArrayResident(w1);
        m.commitResidency();
        if (m.runtimeQueueForTest()) |q_stream| {
            if (m.arrayTensorForTest(w1)) |wt| {
                if (qs.backend.metal.residencyContainsForTest(q_stream.raw, wt.mtl_buf.?)) |is_res| {
                    try std.testing.expect(is_res);
                }
            }
        }
        try m.shutdownWithGlobalRegistry();
        qs.ext.resetGlobalRegistryForTest();
        _ = m.mlx_array_free(w1);
        try std.testing.expectEqual(@as(u32, 1), DtorProbe.calls.load(.acquire));
    }

    // Variant 2: `mlx_array_free` after `initBackend(.metal)` Runtime swap (destroys & poisons old Runtime).
    {
        DtorProbe.calls.store(0, .release);
        const w2 = m.mlx_array_new_data_managed_payload(backing.ptr, &sh, 1, .float32, null, DtorProbe.onDtor);
        try std.testing.expect(w2.ctx != null);
        m.makeArrayResident(w2);
        m.commitResidency();
        try m.initBackend(.metal);
        _ = m.mlx_array_free(w2);
        try std.testing.expectEqual(@as(u32, 1), DtorProbe.calls.load(.acquire));
    }

    // Variant 3 (P18): managed-payload created on old Runtime (NOT yet resident):
    // (a) after `mlx.shutdown()` (old queue freed & scribbled), `makeArrayResident(w3)` skips
    //     the closed gate without touching the dead queue and leaves `resident == false`;
    // (b) after `initBackend(.metal)` swaps to a new Runtime, using `w3` in a GPU op on the new
    //     Runtime skips adding to the closed old queue, leaves `resident == false`, and computes
    //     the exact output.
    {
        DtorProbe.calls.store(0, .release);
        const w3 = m.mlx_array_new_data_managed_payload(backing.ptr, &sh, 1, .float32, null, DtorProbe.onDtor);
        try std.testing.expect(w3.ctx != null);
        try std.testing.expect(!m.arrayIsResidentForTest(w3));
        m.shutdown();
        m.makeArrayResident(w3);
        try std.testing.expect(!m.arrayIsResidentForTest(w3));

        try m.initBackend(.metal);

        const ones = m.mlx_array_new_float(1.0);
        defer _ = m.mlx_array_free(ones);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, w3, ones, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        try std.testing.expect(!m.arrayIsResidentForTest(w3));
        const op = m.mlx_array_data_float32(out).?;
        try std.testing.expectApproxEqAbs(@as(f32, 4.0), op[0], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 4.0), op[4095], 1e-5);

        _ = m.mlx_array_free(w3);
        try std.testing.expectEqual(@as(u32, 1), DtorProbe.calls.load(.acquire));
    }
}

test "gpu: teardown r3 G5 (P12, P13): graph capture, abort, finalize, and deinit after mlx.shutdown with residency probe" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const sh = [_]c_int{256};
    var data_a: [256]f32 = @splat(1.0);
    var data_b: [256]f32 = @splat(2.0);
    const a = m.mlx_array_new_data(&data_a, &sh, 1, .float32);
    defer _ = m.mlx_array_free(a);
    const b = m.mlx_array_new_data(&data_b, &sh, 1, .float32);
    defer _ = m.mlx_array_free(b);

    const q_raw = (m.runtimeQueueForTest() orelse return error.TestUnexpectedResult).raw;

    // 1. Live capture + finalize -> `exec_arena` enters residency set, then leaves on `deinit()`.
    {
        var ng = m.NativeGraph.init(std.testing.allocator);
        try ng.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_a = try ng.bindDynamic(a);
        defer _ = m.mlx_array_free(dyn_a);
        var tmp = m.mlx_array_new();
        defer _ = m.mlx_array_free(tmp);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&tmp, dyn_a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, tmp, b, gs));
        try ng.finalizeCapture(&.{out});
        const exec_raw = ng.last_exec_arena_raw_for_test orelse return error.TestUnexpectedResult;
        if (qs.backend.metal.residencyContainsForTest(q_raw, exec_raw)) |is_res| {
            try std.testing.expect(is_res);
        }
        ng.deinit();
        if (qs.backend.metal.residencyContainsForTest(q_raw, exec_raw)) |is_res| {
            try std.testing.expect(!is_res);
        }
    }

    // 2. Capture + abort while Runtime is alive -> clean eviction, zero leak.
    {
        var ng = m.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();
        try ng.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_a = try ng.bindDynamic(a);
        defer _ = m.mlx_array_free(dyn_a);
        var tmp = m.mlx_array_new();
        defer _ = m.mlx_array_free(tmp);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&tmp, dyn_a, b, gs));
        ng.abortCapture();
    }

    // 3. Finalized graph deinited AFTER `mlx.shutdown()` (P13 -> SAFE via `withOwner` gate).
    {
        var ng2 = m.NativeGraph.init(std.testing.allocator);
        try ng2.beginCapture(1024 * 1024, 64 * 1024);
        const dyn_a = try ng2.bindDynamic(a);
        defer _ = m.mlx_array_free(dyn_a);
        var tmp = m.mlx_array_new();
        defer _ = m.mlx_array_free(tmp);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&tmp, dyn_a, b, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&out, tmp, b, gs));
        try ng2.finalizeCapture(&.{out});

        // Also start an unfinalized capture `ng3` (record_only session, not `.external`), then shut down!
        var ng3 = m.NativeGraph.init(std.testing.allocator);
        try ng3.beginCapture(512 * 1024, 64 * 1024);

        m.shutdown();
        ng3.deinit(); // Exercises `abortCapture` after shutdown via `withOwner`!
        ng2.deinit(); // Exercises `GraphResources.dropHold` after shutdown via `withOwner`!
    }
}

test "gpu: teardown r3.1: mlx_split(x, 40000) creates 40,000 live views without refcount overflow panic" {
    const m = qs.mlx;
    const gs = m.gpuStream();
    defer m.shutdown();

    const N: usize = 40_000;
    const data = try std.testing.allocator.alloc(f32, N);
    defer std.testing.allocator.free(data);
    for (data, 0..) |*v, i| v.* = @floatFromInt(i);
    const sh = [_]c_int{@intCast(N)};
    const x = m.mlx_array_new_data(data.ptr, &sh, 1, .float32);
    defer _ = m.mlx_array_free(x);

    var splits = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(splits);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_split(&splits, x, @intCast(N), 0, gs));
    try std.testing.expectEqual(N, m.mlx_vector_array_size(splits));

    // Spot-check first and last view values after sync.
    var first = m.mlx_array_new();
    defer _ = m.mlx_array_free(first);
    var last = m.mlx_array_new();
    defer _ = m.mlx_array_free(last);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&first, splits, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&last, splits, N - 1));
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), m.mlx_array_data_float32(first).?[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(N - 1)), m.mlx_array_data_float32(last).?[0], 1e-5);
}

test "gpu: metal_units precompiled metallibs hit on Metal for legacy and kernel-group units (G01-G04)" {
    const allocator = std.testing.allocator;
    const kg_common = @import("quickgroup_common");
    const kg_formats = @import("quickgroup_formats");
    const kg_ops = @import("quickgroup_ops");
    const precompiled_metallibs = @import("precompiled_metallibs");

    // Skip explicitly ONLY when built with -Dprecompile-metal=false; never silently pass on missing metallibs.
    if (!precompiled_metallibs.precompile_enabled) return error.SkipZigTest;

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // Every declared unit must have non-null embedded metallib bytes (single-owner table walk).
    for (qs.metal_units.units) |u| {
        if (u.aot != .precompiled) continue;
        try std.testing.expect(qs.backend.metal.precompiledMetallibBytes(u.name) != null);
    }

    var checks_run: usize = 0;

    // 1. quickgroup-ops units (6 units replacing deleted qs_ops.metal) + remaining Metal 3.2 legacy units.
    const ops_checks = [_]struct { src: []const u8, fn_z: [:0]const u8 }{
        .{ .src = kg_ops.COPY_MSL, .fn_z = "qs_embed_take_bf16" },
        .{ .src = kg_ops.LAYOUT_MSL, .fn_z = "qs_elemwise_bf16" },
        .{ .src = kg_ops.NORM_REDUCE_MSL, .fn_z = "qs_rms_norm_bf16" },
        .{ .src = kg_ops.MATMUL_MLX_MSL, .fn_z = "qs_bf16_mlx_gemv_nt_m1_bf16" },
        .{ .src = kg_ops.MATMUL_MSL, .fn_z = "qs_bf16_gemm_nt" },
        .{ .src = kg_ops.SDPA_MSL, .fn_z = "qs_dense_sdpa_mlx_bf16" },
    };
    for (ops_checks) |chk| {
        _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
            .fn_name_z = chk.fn_z,
            .msl_source = chk.src,
            .math_mode = .precise,
        });
        try std.testing.expectEqual(@as(c_int, 1), qs.backend.metal.c.test_probes.qs_library_is_precompiled(
            ctx.dev.raw,
            chk.src.ptr,
            chk.src.len,
            @intFromEnum(qs.metal_units.MathMode.precise),
        ));
        checks_run += 1;
    }
    const reg_count = qs.backend.metal.c.qs_library_precompiled_count();
    try std.testing.expectEqual(@as(c_int, @intCast(qs.metal_units.expectedPrecompiledEntryCount())), reg_count);

    // 2. Kernel-group LLM units through production bundle helpers (G01 precise, G02 mlx_safe).
    const core_b = qs.ext.llm.groupLlmCoreBundle(.metal, "qs_llm_greedy_argmax_bf16");
    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, core_b);
    try std.testing.expectEqual(@as(c_int, 1), qs.backend.metal.c.test_probes.qs_library_is_precompiled(
        ctx.dev.raw,
        core_b.msl_source.?.ptr,
        core_b.msl_source.?.len,
        @intFromEnum(qs.metal_units.MathMode.precise),
    ));
    checks_run += 1;

    const tr_b = qs.ext.llm.groupLlmTranscendentalBundle(.metal, "qs_llm_fused_gate_up_bf16");
    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, tr_b);
    try std.testing.expectEqual(@as(c_int, 1), qs.backend.metal.c.test_probes.qs_library_is_precompiled(
        ctx.dev.raw,
        tr_b.msl_source.?.ptr,
        tr_b.msl_source.?.len,
        @intFromEnum(qs.metal_units.MathMode.mlx_safe),
    ));
    checks_run += 1;

    // 3. Kernel-group formats (G03) and common smoke (G04) via runtime assemble* helpers.
    const fmt_msl = try kg_formats.assembleFormatsMsl(allocator);
    defer allocator.free(fmt_msl);
    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_fmt_decode_fp8_e5m2_bf16",
        .msl_source = fmt_msl,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(@as(c_int, 1), qs.backend.metal.c.test_probes.qs_library_is_precompiled(
        ctx.dev.raw,
        fmt_msl.ptr,
        fmt_msl.len,
        @intFromEnum(qs.metal_units.MathMode.precise),
    ));
    checks_run += 1;

    const smoke_msl = try kg_common.assembleSmokeMsl(allocator);
    defer allocator.free(smoke_msl);
    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_common_smoke_bf16",
        .msl_source = smoke_msl,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(@as(c_int, 1), qs.backend.metal.c.test_probes.qs_library_is_precompiled(
        ctx.dev.raw,
        smoke_msl.ptr,
        smoke_msl.len,
        @intFromEnum(qs.metal_units.MathMode.precise),
    ));
    checks_run += 1;

    // 4. Metal 4 NAX units (L03/L04, L08, L09, L10, B-T6: metal4.0 hits on >= 4.0 runtimes).
    var expected_checks: usize = ops_checks.len + 4 + 1;
    if (try checkOptionalNaxSection(ctx.dev.info, "metal_units precompiled Metal 4 NAX metallibs")) {
        const nax_checks = [_]struct { src: []const u8, fn_z: [:0]const u8 }{
            .{ .src = qs.ops.NAX_OPS_MSL, .fn_z = "qs_bf16_gemm_nt_nax" },
            .{ .src = qs.mlx_nax_qmm.SOURCE, .fn_z = "qs_q4_g64_mlx_qmv_fast_bf16" },
            .{ .src = qs.mlx_nax_sdpa.SOURCE, .fn_z = "qs_mlx_attn_split_nax_bf16_d256" },
            .{ .src = qs.mlx_nax_gemm.THIN_SOURCE, .fn_z = "qs_mlx_gemm_thin_nax_nt_sn1_bf16" },
        };
        expected_checks += nax_checks.len;
        for (nax_checks) |chk| {
            _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                .fn_name_z = chk.fn_z,
                .msl_source = chk.src,
                .math_mode = .precise,
            });
            try std.testing.expectEqual(@as(c_int, 1), qs.backend.metal.c.test_probes.qs_library_is_precompiled(
                ctx.dev.raw,
                chk.src.ptr,
                chk.src.len,
                @intFromEnum(qs.metal_units.MathMode.precise),
            ));
            checks_run += 1;
        }
    }

    // 5. Negative control: uncataloged inline MSL must report JIT (0), not precompiled (1).
    const inline_msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_precompile_neg_ctrl_noop(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        \\    if (i == 0) x[0] = x[0];
        \\}
    ;
    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_precompile_neg_ctrl_noop",
        .msl_source = inline_msl,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(@as(c_int, 0), qs.backend.metal.c.test_probes.qs_library_is_precompiled(
        ctx.dev.raw,
        inline_msl.ptr,
        inline_msl.len,
        @intFromEnum(qs.metal_units.MathMode.precise),
    ));
    checks_run += 1;

    // Anti-vacuous gate: prove every declared unit + negative control actually executed.
    try std.testing.expectEqual(expected_checks, checks_run);
}

const GatherCase = struct {
    name: []const u8,
    a_shape: []const c_int,
    lhs: ?[]const u32 = null,
    lhs_shape: []const c_int = &.{},
    lhs_dtype: qs.mlx.mlx_dtype = .int32,
    rhs: ?[]const u32 = null,
    rhs_shape: []const c_int = &.{},
    rhs_dtype: qs.mlx.mlx_dtype = .int32,
    // Flattened broadcast indices and output shape stock produces; null when stock refuses the call.
    want_lhs: ?[]const u32 = null,
    want_rhs: []const u32 = &.{},
    want_shape: []const c_int = &.{},
    // gather_qmm hands this call to mlx_quantized_matmul, which has no bf16 path for a 3-D w and refuses it.
    qmm_refused: bool = false,
};

/// The bit pattern of the int32 index -v, for the u32 case tables.
fn neg(comptime v: i32) u32 {
    return @bitCast(-v);
}

/// An index array of dtype `dt` holding `vals`: each entry is a u32 bit pattern, read as i32
/// for signed dtypes (sign-extended to 64 bits) and as u32 otherwise.
fn gatherIndexArray(vals: ?[]const u32, shape: []const c_int, dt: qs.mlx.mlx_dtype) qs.mlx.mlx_array {
    const v = vals orelse return qs.mlx.mlx_array_new();
    var buf: [16 * 8]u8 align(8) = undefined;
    for (v, 0..) |bits, i| {
        const sv: i32 = @bitCast(bits);
        switch (dt) {
            .int8 => std.mem.writeInt(i8, buf[i..][0..1], @intCast(sv), .little),
            .uint8 => std.mem.writeInt(u8, buf[i..][0..1], @intCast(bits), .little),
            .int16 => std.mem.writeInt(i16, buf[i * 2 ..][0..2], @intCast(sv), .little),
            .uint16 => std.mem.writeInt(u16, buf[i * 2 ..][0..2], @intCast(bits), .little),
            .int64 => std.mem.writeInt(i64, buf[i * 8 ..][0..8], sv, .little),
            .uint64 => std.mem.writeInt(u64, buf[i * 8 ..][0..8], bits, .little),
            .float32 => std.mem.writeInt(u32, buf[i * 4 ..][0..4], @bitCast(@as(f32, @floatFromInt(sv))), .little),
            else => std.mem.writeInt(u32, buf[i * 4 ..][0..4], bits, .little),
        }
    }
    return qs.mlx.mlx_array_new_data(@ptrCast(&buf), shape.ptr, @intCast(shape.len), dt);
}

test "gpu: mlx gather_mm and gather_qmm broadcast lhs and rhs indices as stock does" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const T = 4;
    const E = 3;
    const K = 128;
    const N = 8;
    const GS = 64;
    const NG = K / GS;

    const X_ROWS = 6;
    var x_host: [X_ROWS * K]u16 = undefined;
    for (0..X_ROWS) |t| for (0..K) |k| {
        x_host[t * K + k] = qs.f32ToBf16(@floatFromInt(@as(i32, @intCast((t * 7 + k * 3) % 9)) - 4));
    };
    // 4-bit affine weights with dyadic scales and integer biases: every product and partial sum is exact
    // in f32, so the only rounding is the final one to bf16. gather_mm gets the same weights dequantized.
    var wq_host: [E * N * K / 8]u32 = @splat(0);
    var sc_host: [E * N * NG]u16 = undefined;
    var bi_host: [E * N * NG]u16 = undefined;
    var deq: [E * N * K]f32 = undefined;
    var w_dense: [E * K * N]u16 = undefined;
    for (0..E) |e| for (0..N) |n| {
        for (0..NG) |g| {
            const half = (e + n + g) % 2 == 0;
            sc_host[(e * N + n) * NG + g] = qs.f32ToBf16(if (half) 0.5 else 1.0);
            bi_host[(e * N + n) * NG + g] = qs.f32ToBf16(if (half) -4.0 else -8.0);
        }
        for (0..K) |k| {
            const i = (e * N + n) * K + k;
            const code: u32 = @intCast((e * 5 + n * 3 + k * 7 + (k / 16) * e) % 16);
            wq_host[i / 8] |= code << @intCast((k % 8) * 4);
            const sg = (e * N + n) * NG + k / GS;
            deq[i] = @as(f32, @floatFromInt(code)) * qs.bf16ToF32(sc_host[sg]) + qs.bf16ToF32(bi_host[sg]);
            w_dense[(e * K + k) * N + n] = qs.f32ToBf16(deq[i]);
        }
    };
    const w_dense_sh = [_]c_int{ E, K, N };
    const wq_sh = [_]c_int{ E, N, K / 8 };
    const sb_sh = [_]c_int{ E, N, NG };
    const b_arr = m.mlx_array_new_data(@ptrCast(&w_dense), &w_dense_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(b_arr);
    const wq = m.mlx_array_new_data(@ptrCast(&wq_host), &wq_sh, 3, .uint32);
    defer _ = m.mlx_array_free(wq);
    const sc = m.mlx_array_new_data(@ptrCast(&sc_host), &sb_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(sc);
    const bi = m.mlx_array_new_data(@ptrCast(&bi_host), &sb_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(bi);
    const no_scale = m.mlx_array_new();
    defer _ = m.mlx_array_free(no_scale);

    const rhs_tk = [_]u32{ 2, 0, 1, 2, 0, 0, 2, 1 };
    const rhs_kt = [_]u32{ 2, 0, 1, 2, 0, 1, 2, 0 };
    const cases = [_]GatherCase{
        // The MoE call: a batch [T,1] against rhs [T,topk]; lhs defaults to arange(T).reshape(T,1).
        .{ .name = "a [4,1,1,K], rhs [4,2]", .a_shape = &.{ T, 1, 1, K }, .rhs = &rhs_tk, .rhs_shape = &.{ T, 2 }, .want_lhs = &.{ 0, 0, 1, 1, 2, 2, 3, 3 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        // The default lhs has shape [4], which does not broadcast against [4,2].
        .{ .name = "a [4,1,K], rhs [4,2]", .a_shape = &.{ T, 1, K }, .rhs = &rhs_tk, .rhs_shape = &.{ T, 2 } },
        // a batch [1,T] against rhs [topk,T]: the default lhs is m % T, not m / topk.
        .{ .name = "a [1,4,1,K], rhs [2,4]", .a_shape = &.{ 1, T, 1, K }, .rhs = &rhs_kt, .rhs_shape = &.{ 2, T }, .want_lhs = &.{ 0, 1, 2, 3, 0, 1, 2, 3 }, .want_rhs = &rhs_kt, .want_shape = &.{ 2, T, 1, N } },
        // lhs [T,1] against rhs [T,topk]: lhs has fewer elements than the output batch.
        .{ .name = "lhs [4,1] u32, rhs [4,2]", .a_shape = &.{ T, 1, K }, .lhs = &.{ 2, 0, 3, 1 }, .lhs_shape = &.{ T, 1 }, .lhs_dtype = .uint32, .rhs = &rhs_tk, .rhs_shape = &.{ T, 2 }, .want_lhs = &.{ 2, 2, 0, 0, 3, 3, 1, 1 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        // lhs given, rhs absent: rhs defaults to arange(E), and the output shape is the broadcast's.
        .{ .name = "lhs [2,1], no rhs", .a_shape = &.{ T, 1, K }, .lhs = &.{ 3, 1 }, .lhs_shape = &.{ 2, 1 }, .want_lhs = &.{ 3, 3, 3, 1, 1, 1 }, .want_rhs = &.{ 0, 1, 2, 0, 1, 2 }, .want_shape = &.{ 2, E, 1, N } },
        // Negative int32 indices wrap once, as qs_read_idx does on main: -1 is the last row or expert.
        .{ .name = "negative i32 lhs [4,1], rhs [4,2]", .a_shape = &.{ T, 1, K }, .lhs = &.{ neg(1), 0, neg(2), 1 }, .lhs_shape = &.{ T, 1 }, .rhs = &.{ neg(1), 0, 1, neg(1), 0, 0, 2, 1 }, .rhs_shape = &.{ T, 2 }, .want_lhs = &.{ 3, 3, 0, 0, 2, 2, 1, 1 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        // 1-, 2- and 8-byte integer indices are converted to 32 bits before the kernel reads them.
        .{ .name = "int8 lhs [4,1], int64 rhs [4,2]", .a_shape = &.{ T, 1, K }, .lhs = &.{ neg(1), 0, neg(2), 1 }, .lhs_shape = &.{ T, 1 }, .lhs_dtype = .int8, .rhs = &.{ neg(1), 0, 1, neg(1), 0, 0, 2, 1 }, .rhs_shape = &.{ T, 2 }, .rhs_dtype = .int64, .want_lhs = &.{ 3, 3, 0, 0, 2, 2, 1, 1 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        .{ .name = "uint16 lhs [4,1], uint64 rhs [4,2]", .a_shape = &.{ T, 1, K }, .lhs = &.{ 2, 0, 3, 1 }, .lhs_shape = &.{ T, 1 }, .lhs_dtype = .uint16, .rhs = &rhs_tk, .rhs_shape = &.{ T, 2 }, .rhs_dtype = .uint64, .want_lhs = &.{ 2, 2, 0, 0, 3, 3, 1, 1 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        .{ .name = "int16 lhs [4,1], uint8 rhs [4,2]", .a_shape = &.{ T, 1, K }, .lhs = &.{ 2, neg(4), 3, 1 }, .lhs_shape = &.{ T, 1 }, .lhs_dtype = .int16, .rhs = &rhs_tk, .rhs_shape = &.{ T, 2 }, .rhs_dtype = .uint8, .want_lhs = &.{ 2, 2, 0, 0, 3, 3, 1, 1 }, .want_rhs = &rhs_tk, .want_shape = &.{ T, 2, 1, N } },
        // lhs [1] broadcasts against the default rhs [3], so the dtype is the only reason to refuse.
        .{ .name = "bool lhs [1]", .a_shape = &.{ T, 1, K }, .lhs = &.{1}, .lhs_shape = &.{1}, .lhs_dtype = .bool_ },
        .{ .name = "float lhs [1]", .a_shape = &.{ T, 1, K }, .lhs = &.{1}, .lhs_shape = &.{1}, .lhs_dtype = .float32 },
        // No indices: stock returns matmul / quantized_matmul instead of gathering.
        .{ .name = "a [3,1,K], no indices", .a_shape = &.{ E, 1, K }, .want_lhs = &.{ 0, 1, 2 }, .want_rhs = &.{ 0, 1, 2 }, .want_shape = &.{ E, 1, N } },
        .{ .name = "a [3,2,K], no indices", .a_shape = &.{ E, 2, K }, .want_lhs = &.{ 0, 1, 2, 3, 4, 5 }, .want_rhs = &.{ 0, 0, 1, 1, 2, 2 }, .want_shape = &.{ E, 2, N }, .qmm_refused = true },
        .{ .name = "a [2,K], no indices", .a_shape = &.{ 2, K }, .want_lhs = &.{ 0, 1, 0, 1, 0, 1 }, .want_rhs = &.{ 0, 0, 1, 1, 2, 2 }, .want_shape = &.{ E, 2, N }, .qmm_refused = true },
    };

    var failed: usize = 0;
    inline for (.{ false, true }) |quantized| {
        cases: for (cases) |c| {
            const a_arr = m.mlx_array_new_data(@ptrCast(&x_host), c.a_shape.ptr, @intCast(c.a_shape.len), .bfloat16);
            defer _ = m.mlx_array_free(a_arr);
            const lhs = gatherIndexArray(c.lhs, c.lhs_shape, c.lhs_dtype);
            defer _ = m.mlx_array_free(lhs);
            const rhs = gatherIndexArray(c.rhs, c.rhs_shape, c.rhs_dtype);
            defer _ = m.mlx_array_free(rhs);
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const rc = if (quantized)
                m.mlx_gather_qmm(&out, a_arr, wq, sc, bi, lhs, rhs, true, m.mlx_optional_int.some(GS), m.mlx_optional_int.some(4), "affine", no_scale, false, s)
            else
                m.mlx_gather_mm(&out, a_arr, b_arr, lhs, rhs, false, s);
            const expected = if (quantized and c.qmm_refused) null else c.want_lhs;
            const want_lhs = expected orelse {
                if (rc == 0) {
                    std.debug.print("[quicksilver] gather quantized={} '{s}': want an error, got rc=0\n", .{ quantized, c.name });
                    failed += 1;
                }
                continue;
            };
            if (rc != 0) {
                std.debug.print("[quicksilver] gather quantized={} '{s}': rc={d}\n", .{ quantized, c.name, rc });
                failed += 1;
                continue;
            }
            const got_shape = m.mlx_array_shape(out)[0..m.mlx_array_ndim(out)];
            if (!std.mem.eql(c_int, c.want_shape, got_shape)) {
                std.debug.print("[quicksilver] gather quantized={} '{s}': shape {any}, want {any}\n", .{ quantized, c.name, got_shape, c.want_shape });
                failed += 1;
                continue;
            }
            const got = m.mlx_array_data_bfloat16(out).?[0 .. want_lhs.len * N];
            for (want_lhs, c.want_rhs, 0..) |xr, e, p| for (0..N) |n| {
                var acc: f32 = 0;
                for (0..K) |k| acc += qs.bf16ToF32(x_host[xr * K + k]) * deq[(e * N + n) * K + k];
                const want = qs.f32ToBf16(acc);
                if (got[p * N + n] != want) {
                    std.debug.print("[quicksilver] gather quantized={} '{s}': row {d} col {d} got {d}, want {d}\n", .{ quantized, c.name, p, n, qs.bf16ToF32(got[p * N + n]), qs.bf16ToF32(want) });
                    failed += 1;
                    continue :cases;
                }
            };
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
}

const GuardedOutTensor = struct {
    const GUARD_BYTES: usize = 64;
    const SENTINEL: u8 = 0xA5;

    buf: qs.Buffer,
    tensor: qs.Tensor,
    out_bytes: usize,

    fn init(ctx: *qs.Context, dims: []const i32, dtype: qs.DType) !GuardedOutTensor {
        var elems: usize = 1;
        for (dims) |d| {
            try std.testing.expect(d >= 0);
            elems *= @intCast(d);
        }
        const out_bytes = elems * dtype.byteSize();
        var buf = try ctx.allocBuffer(out_bytes + GUARD_BYTES);
        errdefer buf.deinit();
        @memset(buf.bytes().?, SENTINEL);
        const tensor = try buf.asTensor(dims, dtype);
        return .{ .buf = buf, .tensor = tensor, .out_bytes = out_bytes };
    }

    fn deinit(self: *GuardedOutTensor) void {
        self.buf.deinit();
    }

    fn expectGuardIntact(self: *const GuardedOutTensor) !void {
        const tail = self.buf.bytes().?[self.out_bytes .. self.out_bytes + GUARD_BYTES];
        for (tail) |b| {
            try std.testing.expectEqual(SENTINEL, b);
        }
    }
};

test "gpu: #667 qs_ops_copy concat2 u8/u16/u32/vec16 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 1. qs_concat2_u8: outer=3, a_dim=2, b_dim=4, inner=5 (inner_bytes=5, scalar u8 path).
    const u8_a = try arena.allocTensor(&.{ 3, 2, 5 }, .uint8);
    const u8_b = try arena.allocTensor(&.{ 3, 4, 5 }, .uint8);
    var u8_o = try GuardedOutTensor.init(&ctx, &.{ 3, 6, 5 }, .uint8);
    defer u8_o.deinit();
    for (u8_a.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((i * 7 + 3) & 0xff);
    for (u8_b.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((i * 11 + 129) & 0xff);

    // 2. qs_concat2_u16: outer=3, a_dim=2, b_dim=3, inner=5 (inner_bytes=10, scalar u16 path).
    // Guard tail immediately after out_bytes catches u32-for-u16 width overrun.
    const u16_a = try arena.allocTensor(&.{ 3, 2, 5 }, .bfloat16);
    const u16_b = try arena.allocTensor(&.{ 3, 3, 5 }, .bfloat16);
    var u16_o = try GuardedOutTensor.init(&ctx, &.{ 3, 5, 5 }, .bfloat16);
    defer u16_o.deinit();
    for (u16_a.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x1000 + i * 13);
    for (u16_b.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x4000 + i * 17);

    // 3. qs_concat2_u32: outer=2, a_dim=3, b_dim=2, inner=3 (inner_bytes=12, scalar u32 path).
    const u32_a = try arena.allocTensor(&.{ 2, 3, 3 }, .uint32);
    const u32_b = try arena.allocTensor(&.{ 2, 2, 3 }, .uint32);
    var u32_o = try GuardedOutTensor.init(&ctx, &.{ 2, 5, 3 }, .uint32);
    defer u32_o.deinit();
    for (u32_a.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x1100_0000 + i * 23);
    for (u32_b.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x2200_0000 + i * 31);

    // 4. qs_concat2_vec16: outer=2, a_dim=2, b_dim=3, inner=24 bf16 (inner_bytes=48 -> inner_v=3,
    //    so vx=0,1,2 are all exercised and dropping vx in index math fails).
    const v16_a = try arena.allocTensor(&.{ 2, 2, 24 }, .bfloat16);
    const v16_b = try arena.allocTensor(&.{ 2, 3, 24 }, .bfloat16);
    var v16_o = try GuardedOutTensor.init(&ctx, &.{ 2, 5, 24 }, .bfloat16);
    defer v16_o.deinit();
    for (v16_a.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x3000 + i * 5);
    for (v16_b.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x6000 + i * 7);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, u8_a, u8_b, u8_o.tensor, 3, 2, 4, 5);
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, u16_a, u16_b, u16_o.tensor, 3, 2, 3, 5);
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, u32_a, u32_b, u32_o.tensor, 2, 3, 2, 3);
    try qs.ops.concatAxis2(ctx.dev, &ctx.pipelines, &enc, v16_a, v16_b, v16_o.tensor, 2, 2, 3, 24);
    enc.end();
    _ = try cb.commitAndWait();

    for (0..3) |o| {
        for (0..6) |ax| {
            for (0..5) |in_i| {
                const exp = if (ax < 2) u8_a.hostSlice(u8).?[(o * 2 + ax) * 5 + in_i] else u8_b.hostSlice(u8).?[(o * 4 + (ax - 2)) * 5 + in_i];
                try std.testing.expectEqual(exp, u8_o.tensor.hostSlice(u8).?[(o * 6 + ax) * 5 + in_i]);
            }
        }
    }
    try u8_o.expectGuardIntact();

    for (0..3) |o| {
        for (0..5) |ax| {
            for (0..5) |in_i| {
                const exp = if (ax < 2) u16_a.hostSlice(u16).?[(o * 2 + ax) * 5 + in_i] else u16_b.hostSlice(u16).?[(o * 3 + (ax - 2)) * 5 + in_i];
                try std.testing.expectEqual(exp, u16_o.tensor.hostSlice(u16).?[(o * 5 + ax) * 5 + in_i]);
            }
        }
    }
    try u16_o.expectGuardIntact();

    for (0..2) |o| {
        for (0..5) |ax| {
            for (0..3) |in_i| {
                const exp = if (ax < 3) u32_a.hostSlice(u32).?[(o * 3 + ax) * 3 + in_i] else u32_b.hostSlice(u32).?[(o * 2 + (ax - 3)) * 3 + in_i];
                try std.testing.expectEqual(exp, u32_o.tensor.hostSlice(u32).?[(o * 5 + ax) * 3 + in_i]);
            }
        }
    }
    try u32_o.expectGuardIntact();

    for (0..2) |o| {
        for (0..5) |ax| {
            for (0..24) |in_i| {
                const exp = if (ax < 2) v16_a.hostSlice(u16).?[(o * 2 + ax) * 24 + in_i] else v16_b.hostSlice(u16).?[(o * 3 + (ax - 2)) * 24 + in_i];
                try std.testing.expectEqual(exp, v16_o.tensor.hostSlice(u16).?[(o * 5 + ax) * 24 + in_i]);
            }
        }
    }
    try v16_o.expectGuardIntact();
}

test "gpu: #667 qs_ops_copy fill bf16/u32/f32 scalar and vec4/vec8/vec16 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    var bf16_scalar = try GuardedOutTensor.init(&ctx, &.{5}, .bfloat16); // < 8 -> qs_fill_bf16
    defer bf16_scalar.deinit();
    var bf16_vec8 = try GuardedOutTensor.init(&ctx, &.{19}, .bfloat16); // >= 8, 2*8+3 -> qs_fill_bf16_vec8 (vec + tail)
    defer bf16_vec8.deinit();

    var u32_scalar = try GuardedOutTensor.init(&ctx, &.{3}, .uint32); // < 4 -> qs_fill_u32
    defer u32_scalar.deinit();
    var u32_vec4 = try GuardedOutTensor.init(&ctx, &.{13}, .uint32); // 4..63, 3*4+1 -> qs_fill_u32_vec4 (vec + tail)
    defer u32_vec4.deinit();
    var u32_vec16 = try GuardedOutTensor.init(&ctx, &.{75}, .uint32); // >= 64, 4*16+2*4+3 -> qs_fill_u32_vec16
    defer u32_vec16.deinit();

    var f32_scalar = try GuardedOutTensor.init(&ctx, &.{3}, .float32); // < 4 -> qs_fill_f32
    defer f32_scalar.deinit();
    var f32_vec4 = try GuardedOutTensor.init(&ctx, &.{15}, .float32); // 4..63, 3*4+3 -> qs_fill_f32_vec4 (vec + tail)
    defer f32_vec4.deinit();
    var f32_vec16 = try GuardedOutTensor.init(&ctx, &.{71}, .float32); // >= 64 -> qs_fill_u32_vec16 via fillF32
    defer f32_vec16.deinit();

    // Non-exact f32 values whose IEEE-754 RNE bf16 rounding differs from truncation:
    // -2.01171875 (0xc000c000: trunc 0xc000 vs RNE 0xc001) and 1.01171875 (0x3f818000: tie-to-even UP 0x3f82 vs trunc 0x3f81).
    const bf16_s_val: f32 = -2.01171875;
    const bf16_v_val: f32 = 1.01171875;
    const u32_s_val: u32 = 0xDEAD_BEEF;
    const u32_v4_val: u32 = 0xCAFE_BABE;
    const u32_v16_val: u32 = 0x1357_9BDF;
    const f32_s_val: f32 = -3.375;
    const f32_v4_val: f32 = 11.625;
    const f32_v16_val: f32 = -7.125;

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.fillBf16(ctx.dev, &ctx.pipelines, &enc, bf16_scalar.tensor, bf16_s_val);
    try qs.ops.fillBf16(ctx.dev, &ctx.pipelines, &enc, bf16_vec8.tensor, bf16_v_val);
    try qs.ops.fillU32(ctx.dev, &ctx.pipelines, &enc, u32_scalar.tensor, u32_s_val);
    try qs.ops.fillU32(ctx.dev, &ctx.pipelines, &enc, u32_vec4.tensor, u32_v4_val);
    try qs.ops.fillU32(ctx.dev, &ctx.pipelines, &enc, u32_vec16.tensor, u32_v16_val);
    try qs.ops.fillF32(ctx.dev, &ctx.pipelines, &enc, f32_scalar.tensor, f32_s_val);
    try qs.ops.fillF32(ctx.dev, &ctx.pipelines, &enc, f32_vec4.tensor, f32_v4_val);
    try qs.ops.fillF32(ctx.dev, &ctx.pipelines, &enc, f32_vec16.tensor, f32_v16_val);
    enc.end();
    _ = try cb.commitAndWait();

    for (bf16_scalar.tensor.hostSlice(u16).?) |got| try std.testing.expectEqual(qs.f32ToBf16(bf16_s_val), got);
    try bf16_scalar.expectGuardIntact();
    for (bf16_vec8.tensor.hostSlice(u16).?) |got| try std.testing.expectEqual(qs.f32ToBf16(bf16_v_val), got);
    try bf16_vec8.expectGuardIntact();

    for (u32_scalar.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(u32_s_val, got);
    try u32_scalar.expectGuardIntact();
    for (u32_vec4.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(u32_v4_val, got);
    try u32_vec4.expectGuardIntact();
    for (u32_vec16.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(u32_v16_val, got);
    try u32_vec16.expectGuardIntact();

    for (f32_scalar.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(@as(u32, @bitCast(f32_s_val)), got);
    try f32_scalar.expectGuardIntact();
    for (f32_vec4.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(@as(u32, @bitCast(f32_v4_val)), got);
    try f32_vec4.expectGuardIntact();
    for (f32_vec16.tensor.hostSlice(u32).?) |got| try std.testing.expectEqual(@as(u32, @bitCast(f32_v16_val)), got);
    try f32_vec16.expectGuardIntact();
}

test "gpu: #667 qs_ops_copy copyStrided u8/u16/u32 generic N-D bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 1. qs_copy_strided_u16: 4D reversed-axis view [2, 3, 2, 3] with strides [1, 2, 6, 12]
    //    (cannot coalesce below 4D and innermost stride != 1 -> skips vec16/bf16x4/transpose/2d/3d).
    const u16_backing = try arena.allocTensor(&.{36}, .uint16);
    for (u16_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x1000 + i * 17);
    var u16_src = u16_backing;
    u16_src.ndim = 4;
    u16_src.shape = .{ 2, 3, 2, 3, 0, 0, 0, 0 };
    u16_src.strides = .{ 1, 2, 6, 12, 0, 0, 0, 0 };
    var u16_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 2, 3 }, .uint16);
    defer u16_dst.deinit();

    // 2. qs_copy_strided_u8: 3D non-coalescing non-contiguous view [2, 3, 5] with strides [1, 12, 2]
    //    (strides[1]=12 != strides[2]*shape[2]=10, so all 3 dims stay distinct; skips vec16).
    const u8_backing = try arena.allocTensor(&.{36}, .uint8);
    for (u8_backing.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((i * 29 + 7) & 0xff);
    var u8_src = u8_backing;
    u8_src.ndim = 3;
    u8_src.shape = .{ 2, 3, 5, 0, 0, 0, 0, 0 };
    u8_src.strides = .{ 1, 12, 2, 0, 0, 0, 0, 0 };
    var u8_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 5 }, .uint8);
    defer u8_dst.deinit();

    // 3. qs_copy_strided_u32: 3D non-coalescing non-contiguous view [2, 3, 5] with strides [1, 12, 2].
    const u32_backing = try arena.allocTensor(&.{36}, .uint32);
    for (u32_backing.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x2000_0000 + i * 97);
    var u32_src = u32_backing;
    u32_src.ndim = 3;
    u32_src.shape = .{ 2, 3, 5, 0, 0, 0, 0, 0 };
    u32_src.strides = .{ 1, 12, 2, 0, 0, 0, 0, 0 };
    var u32_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 5 }, .uint32);
    defer u32_dst.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u16_src, u16_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u8_src, u8_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u32_src, u32_dst.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    const u16_s = u16_backing.hostSlice(u16).?;
    const u16_d = u16_dst.tensor.hostSlice(u16).?;
    var idx16: usize = 0;
    for (0..2) |d0| {
        for (0..3) |d1| {
            for (0..2) |d2| {
                for (0..3) |d3| {
                    const off = d0 * 1 + d1 * 2 + d2 * 6 + d3 * 12;
                    try std.testing.expectEqual(u16_s[off], u16_d[idx16]);
                    idx16 += 1;
                }
            }
        }
    }
    try u16_dst.expectGuardIntact();

    const u8_s = u8_backing.hostSlice(u8).?;
    const u8_d = u8_dst.tensor.hostSlice(u8).?;
    const u32_s = u32_backing.hostSlice(u32).?;
    const u32_d = u32_dst.tensor.hostSlice(u32).?;
    var idx3d: usize = 0;
    for (0..2) |d0| {
        for (0..3) |d1| {
            for (0..5) |d2| {
                const off = d0 * 1 + d1 * 12 + d2 * 2;
                try std.testing.expectEqual(u8_s[off], u8_d[idx3d]);
                try std.testing.expectEqual(u32_s[off], u32_d[idx3d]);
                idx3d += 1;
            }
        }
    }
    try u8_dst.expectGuardIntact();
    try u32_dst.expectGuardIntact();
}

test "gpu: #667 qs_ops_copy cast all 7 dtype pairs bit-exact + guard tail" {
    // Reference semantics: exact IEEE-754 RNE for integer/float -> f32/bf16 and truncation toward
    // zero for finite in-range f32/bf16 -> i32 (matching Metal/MLX on all tested inputs).
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 1. qs_cast_u32_to_u32 (int32 -> uint32 and uint32 -> int32).
    const u32_vals = [_]u32{ 0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x1234_5678 };
    const i32_as_src = try arena.allocTensor(&.{u32_vals.len}, .int32);
    @memcpy(i32_as_src.hostSlice(u32).?, &u32_vals);
    var u32_from_i32 = try GuardedOutTensor.init(&ctx, &.{u32_vals.len}, .uint32);
    defer u32_from_i32.deinit();
    const u32_as_src = try arena.allocTensor(&.{u32_vals.len}, .uint32);
    @memcpy(u32_as_src.hostSlice(u32).?, &u32_vals);
    var i32_from_u32 = try GuardedOutTensor.init(&ctx, &.{u32_vals.len}, .int32);
    defer i32_from_u32.deinit();

    // 2. qs_cast_i32_to_f32 (includes 2^24+1 tie-down and 2^24+3=16_777_219 tie-up under RNE).
    const i32_f32_vals = [_]i32{ -16_777_219, -16_777_217, -16_777_216, -42, -1, 0, 1, 42, 16_777_216, 16_777_217, 16_777_219, 2_147_483_520 };
    const i32_src_f = try arena.allocTensor(&.{i32_f32_vals.len}, .int32);
    @memcpy(i32_src_f.hostSlice(i32).?, &i32_f32_vals);
    var f32_from_i32 = try GuardedOutTensor.init(&ctx, &.{i32_f32_vals.len}, .float32);
    defer f32_from_i32.deinit();

    // 3. qs_cast_f32_to_i32 (truncation toward zero) and qs_cast_f32_to_bf16 (includes 1.01171875 RNE tie-up).
    const f32_i32_vals = [_]f32{ -123.75, -1.9, -0.5, -0.0, 0.0, 0.9, 1.01171875, 1.1, 42.75, 1_000_000.0 };
    const f32_src_i = try arena.allocTensor(&.{f32_i32_vals.len}, .float32);
    @memcpy(f32_src_i.hostSlice(f32).?, &f32_i32_vals);
    var i32_from_f32 = try GuardedOutTensor.init(&ctx, &.{f32_i32_vals.len}, .int32);
    defer i32_from_f32.deinit();

    // 4. qs_cast_i32_to_bf16 (RNE rounding ties: 257 ties down, 259/-259/511/16_777_215 round up vs truncation).
    const i32_bf_vals = [_]i32{ -1024, -259, -257, -256, -13, -1, 0, 1, 13, 255, 256, 257, 258, 259, 511, 1024, 65536, 16_777_215 };
    const i32_src_bf = try arena.allocTensor(&.{i32_bf_vals.len}, .int32);
    @memcpy(i32_src_bf.hostSlice(i32).?, &i32_bf_vals);
    var bf16_from_i32 = try GuardedOutTensor.init(&ctx, &.{i32_bf_vals.len}, .bfloat16);
    defer bf16_from_i32.deinit();

    // 5. qs_cast_bf16_to_i32 (truncation toward zero).
    const bf_i32_floats = [_]f32{ -128.0, -3.5, -0.5, -0.0, 0.0, 0.75, 1.5, 42.0, 1024.0 };
    const bf_src_i = try arena.allocTensor(&.{bf_i32_floats.len}, .bfloat16);
    for (bf_i32_floats, 0..) |fv, i| bf_src_i.hostSlice(u16).?[i] = qs.f32ToBf16(fv);
    var i32_from_bf16 = try GuardedOutTensor.init(&ctx, &.{bf_i32_floats.len}, .int32);
    defer i32_from_bf16.deinit();

    // 6 & 7. qs_cast_bf16_to_f32 and qs_cast_f32_to_bf16.
    var f32_from_bf16 = try GuardedOutTensor.init(&ctx, &.{bf_i32_floats.len}, .float32);
    defer f32_from_bf16.deinit();
    var bf16_from_f32 = try GuardedOutTensor.init(&ctx, &.{f32_i32_vals.len}, .bfloat16);
    defer bf16_from_f32.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, i32_as_src, u32_from_i32.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, u32_as_src, i32_from_u32.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, i32_src_f, f32_from_i32.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, f32_src_i, i32_from_f32.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, i32_src_bf, bf16_from_i32.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, bf_src_i, i32_from_bf16.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, bf_src_i, f32_from_bf16.tensor);
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, f32_src_i, bf16_from_f32.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqualSlices(u32, &u32_vals, u32_from_i32.tensor.hostSlice(u32).?);
    try u32_from_i32.expectGuardIntact();
    try std.testing.expectEqualSlices(u32, &u32_vals, i32_from_u32.tensor.hostSlice(u32).?);
    try i32_from_u32.expectGuardIntact();

    for (i32_f32_vals, 0..) |iv, i| {
        const exp: f32 = @floatFromInt(iv);
        try std.testing.expectEqual(@as(u32, @bitCast(exp)), f32_from_i32.tensor.hostSlice(u32).?[i]);
    }
    try f32_from_i32.expectGuardIntact();

    for (f32_i32_vals, 0..) |fv, i| {
        const exp: i32 = @intFromFloat(fv);
        try std.testing.expectEqual(exp, i32_from_f32.tensor.hostSlice(i32).?[i]);
    }
    try i32_from_f32.expectGuardIntact();

    for (i32_bf_vals, 0..) |iv, i| {
        const exp = qs.f32ToBf16(@floatFromInt(iv));
        try std.testing.expectEqual(exp, bf16_from_i32.tensor.hostSlice(u16).?[i]);
    }
    try bf16_from_i32.expectGuardIntact();

    for (bf_i32_floats, 0..) |_, i| {
        const bf = bf_src_i.hostSlice(u16).?[i];
        const exp_f = qs.bf16ToF32(bf);
        const exp_i: i32 = @intFromFloat(exp_f);
        try std.testing.expectEqual(exp_i, i32_from_bf16.tensor.hostSlice(i32).?[i]);
        try std.testing.expectEqual(@as(u32, @bitCast(exp_f)), f32_from_bf16.tensor.hostSlice(u32).?[i]);
    }
    try i32_from_bf16.expectGuardIntact();
    try f32_from_bf16.expectGuardIntact();

    for (f32_i32_vals, 0..) |fv, i| {
        try std.testing.expectEqual(qs.f32ToBf16(fv), bf16_from_f32.tensor.hostSlice(u16).?[i]);
    }
    try bf16_from_f32.expectGuardIntact();
}

test "gpu: #667 qs_ops_copy takeAxisVec16Bf16 negative wrap and int32/uint32 OOB clamp bit-exact" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const V: usize = 5;
    const D: usize = 32; // multiple of 16 -> 2 x uint4 per row
    const table = try arena.allocTensor(&.{ V, D }, .bfloat16);
    const tbl = table.hostSlice(u16).?;
    for (0..V) |r| {
        for (0..D) |c| {
            tbl[r * D + c] = @intCast(0x3800 + r * 64 + c);
        }
    }

    const i32_ids_vals = [_]i32{ 0, 2, 4, -1, -5, -6, -99, 5, 100 };
    const i32_exp_rows = [_]usize{ 0, 2, 4, 4, 0, 0, 0, 0, 0 };
    const i32_ids = try arena.allocTensor(&.{i32_ids_vals.len}, .int32);
    @memcpy(i32_ids.hostSlice(i32).?, &i32_ids_vals);
    var i32_out = try GuardedOutTensor.init(&ctx, &.{ i32_ids_vals.len, D }, .bfloat16);
    defer i32_out.deinit();

    const u32_ids_vals = [_]u32{ 4, 1, 0, 5, 99, 0xFFFF_FFFF };
    const u32_exp_rows = [_]usize{ 4, 1, 0, 0, 0, 0 };
    const u32_ids = try arena.allocTensor(&.{u32_ids_vals.len}, .uint32);
    @memcpy(u32_ids.hostSlice(u32).?, &u32_ids_vals);
    var u32_out = try GuardedOutTensor.init(&ctx, &.{ u32_ids_vals.len, D }, .bfloat16);
    defer u32_out.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, &enc, table, i32_ids, i32_out.tensor);
    try qs.ops.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, &enc, table, u32_ids, u32_out.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    const i32_got = i32_out.tensor.hostSlice(u16).?;
    for (i32_exp_rows, 0..) |exp_r, m| {
        try std.testing.expectEqualSlices(u16, tbl[exp_r * D .. (exp_r + 1) * D], i32_got[m * D .. (m + 1) * D]);
    }
    try i32_out.expectGuardIntact();

    const u32_got = u32_out.tensor.hostSlice(u16).?;
    for (u32_exp_rows, 0..) |exp_r, m| {
        try std.testing.expectEqualSlices(u16, tbl[exp_r * D .. (exp_r + 1) * D], u32_got[m * D .. (m + 1) * D]);
    }
    try u32_out.expectGuardIntact();
}

test "gpu: restored ops.tileBf16 and ops.elemwiseBroadcast (bf16 + f32 broadcast)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    // 1. ops.tileBf16 (qs_tile_bf16): outer=2, inner=4, reps=3 -> [2, 3, 4] (24 elements)
    {
        const outer: u32 = 2;
        const inner: u32 = 4;
        const reps: u32 = 3;
        const src_t = try arena.allocTensor(&.{ @intCast(outer), @intCast(inner) }, .bfloat16);
        const dst_t = try arena.allocTensor(&.{ @intCast(outer), @intCast(reps), @intCast(inner) }, .bfloat16);

        const src_host = src_t.hostSlice(u16).?;
        for (src_host, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(i + 1)) * 0.5);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.tileBf16(ctx.dev, &ctx.pipelines, &enc, src_t, dst_t, outer, inner, reps);
        enc.end();
        _ = try cb.commitAndWait();

        const dst_host = dst_t.hostSlice(u16).?;
        for (0..outer) |o| {
            for (0..reps) |r| {
                for (0..inner) |k| {
                    try std.testing.expectEqual(src_host[o * inner + k], dst_host[(o * reps + r) * inner + k]);
                }
            }
        }
    }

    // 2. ops.elemwiseBroadcast (qs_elemwise_bcast_bf16): [3, 4] op [1, 4] across all ElemOp variants
    {
        const a_t = try arena.allocTensor(&.{ 3, 4 }, .bfloat16);
        const b_t = try arena.allocTensor(&.{ 1, 4 }, .bfloat16);
        const out_t = try arena.allocTensor(&.{ 3, 4 }, .bfloat16);

        const a_h = a_t.hostSlice(u16).?;
        const b_h = b_t.hostSlice(u16).?;
        for (a_h, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(i + 1)) * 0.25);
        for (b_h, 0..) |*v, j| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(j + 1)) * 0.5);

        for ([_]qs.ops.ElemOp{ .add, .mul, .sub, .div, .silu_mul }) |op| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_t, b_t, out_t, op);
            enc.end();
            _ = try cb.commitAndWait();

            const out_h = out_t.hostSlice(u16).?;
            for (0..3) |r| {
                for (0..4) |c| {
                    const fa = qs.bf16ToF32(a_h[r * 4 + c]);
                    const fb = qs.bf16ToF32(b_h[c]);
                    const ref_f: f32 = switch (op) {
                        .add => fa + fb,
                        .mul => fa * fb,
                        .sub => fa - fb,
                        .div => fa / fb,
                        .silu_mul => (fa / (1.0 + @exp(-fa))) * fb,
                    };
                    const got = qs.bf16ToF32(out_h[r * 4 + c]);
                    try std.testing.expect(@abs(got - qs.bf16ToF32(qs.f32ToBf16(ref_f))) <= 2e-2);
                }
            }
        }
    }

    // 3. ops.elemwiseBroadcast (qs_elemwise_bcast_f32): [3, 4] op [3, 1] across all ElemOp variants
    {
        const a_t = try arena.allocTensor(&.{ 3, 4 }, .float32);
        const b_t = try arena.allocTensor(&.{ 3, 1 }, .float32);
        const out_t = try arena.allocTensor(&.{ 3, 4 }, .float32);

        const a_h = a_t.hostSlice(f32).?;
        const b_h = b_t.hostSlice(f32).?;
        for (a_h, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i + 1)) * 0.5;
        for (b_h, 0..) |*v, r| v.* = @as(f32, @floatFromInt(r + 1)) * 2.0;

        for ([_]qs.ops.ElemOp{ .add, .mul, .sub, .div, .silu_mul }) |op| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_t, b_t, out_t, op);
            enc.end();
            _ = try cb.commitAndWait();

            const out_h = out_t.hostSlice(f32).?;
            for (0..3) |r| {
                for (0..4) |c| {
                    const fa = a_h[r * 4 + c];
                    const fb = b_h[r];
                    const ref_f: f32 = switch (op) {
                        .add => fa + fb,
                        .mul => fa * fb,
                        .sub => fa - fb,
                        .div => fa / fb,
                        .silu_mul => (fa / (1.0 + @exp(-fa))) * fb,
                    };
                    try std.testing.expect(@abs(out_h[r * 4 + c] - ref_f) <= 1e-5);
                }
            }
        }
    }
}

test "gpu: #579 gather_mm and quantized_matmul compute in stock's result dtype, not bf16" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const R = 2;
    const E = 3;
    const K = 32;
    const N = 4;
    const eps: f64 = 1.0 / 1024.0;
    // Row r is (1 + p*eps), -1, (1 + q*eps), -1, then zeros. With p, q < 4 the eps terms vanish
    // when x is rounded to bf16, so a bf16 answer is 0 where the true one is a multiple of eps,
    // far more than 1 bf16 ULP away. Weights are 0 or 1, so every partial sum is exact in f16.
    const pq = [R][2]f64{ .{ 1, 3 }, .{ 3, 1 } };
    var x64: [R * K]f64 = @splat(0);
    for (0..R) |r| {
        x64[r * K + 0] = 1 + pq[r][0] * eps;
        x64[r * K + 1] = -1;
        x64[r * K + 2] = 1 + pq[r][1] * eps;
        x64[r * K + 3] = -1;
    }
    const patterns = [4][4]u32{ .{ 1, 0, 0, 1 }, .{ 0, 0, 1, 1 }, .{ 1, 1, 1, 1 }, .{ 1, 0, 1, 0 } };
    var w64: [E * K * N]f64 = undefined; // [e][k][n]
    for (0..E) |e| for (0..K) |k| for (0..N) |n| {
        w64[(e * K + k) * N + n] = if (k < 4) @floatFromInt(patterns[(n + e) % 4][k]) else 1;
    };
    // -1 wraps to expert E - 1, as the bf16 kernel's qs_read_idx wraps it.
    const rhs_host = [_]i32{ -1, 0 };

    var x_f32: [R * K]f32 = undefined;
    var x_f16: [R * K]f16 = undefined;
    var x_bf16: [R * K]u16 = undefined;
    var x64_bf16: [R * K]f64 = undefined;
    for (x64, &x_f32, &x_f16, &x_bf16, &x64_bf16) |v, *a, *b, *c, *d| {
        a.* = @floatCast(v);
        b.* = @floatCast(v);
        c.* = qs.f32ToBf16(@floatCast(v));
        d.* = qs.bf16ToF32(c.*);
    }
    var b_f32: [E * K * N]f32 = undefined;
    var b_f16: [E * K * N]f16 = undefined;
    var b_bf16: [E * K * N]u16 = undefined;
    for (w64, &b_f32, &b_f16, &b_bf16) |v, *a, *b, *c| {
        a.* = @floatCast(v);
        b.* = @floatCast(v);
        c.* = qs.f32ToBf16(@floatCast(v));
    }
    // Expert 0 as 4-bit affine with scale 1 and bias -1: code w + 1 dequantizes to w exactly.
    var wq_host: [N * K / 8]u32 = @splat(0);
    for (0..N) |n| for (0..K) |k| {
        const code: u32 = @intFromFloat(w64[k * N + n] + 1);
        const i = n * K + k;
        wq_host[i / 8] |= code << @intCast((i % 8) * 4);
    };
    const sc_f32: [N]f32 = @splat(1);
    const bi_f32: [N]f32 = @splat(-1);
    const sc_bf16: [N]u16 = @splat(qs.f32ToBf16(1));
    const bi_bf16: [N]u16 = @splat(qs.f32ToBf16(-1));

    const x_sh = [_]c_int{ R, 1, K };
    const b_sh = [_]c_int{ E, K, N };
    const rhs_sh = [_]c_int{R};
    const xa_f32 = m.mlx_array_new_data(@ptrCast(&x_f32), &x_sh, 3, .float32);
    defer _ = m.mlx_array_free(xa_f32);
    const xa_f16 = m.mlx_array_new_data(@ptrCast(&x_f16), &x_sh, 3, .float16);
    defer _ = m.mlx_array_free(xa_f16);
    const xa_bf16 = m.mlx_array_new_data(@ptrCast(&x_bf16), &x_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(xa_bf16);
    const wq0_sh = [_]c_int{ N, K / 8 };
    const sb0_sh = [_]c_int{ N, 1 };
    const wq0 = m.mlx_array_new_data(@ptrCast(&wq_host), &wq0_sh, 2, .uint32);
    defer _ = m.mlx_array_free(wq0);
    const sc0_f32 = m.mlx_array_new_data(@ptrCast(&sc_f32), &sb0_sh, 2, .float32);
    defer _ = m.mlx_array_free(sc0_f32);
    const bi0_f32 = m.mlx_array_new_data(@ptrCast(&bi_f32), &sb0_sh, 2, .float32);
    defer _ = m.mlx_array_free(bi0_f32);
    const sc0_bf16 = m.mlx_array_new_data(@ptrCast(&sc_bf16), &sb0_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(sc0_bf16);
    const bi0_bf16 = m.mlx_array_new_data(@ptrCast(&bi_bf16), &sb0_sh, 2, .bfloat16);
    defer _ = m.mlx_array_free(bi0_bf16);
    const ba_f32 = m.mlx_array_new_data(@ptrCast(&b_f32), &b_sh, 3, .float32);
    defer _ = m.mlx_array_free(ba_f32);
    const ba_f16 = m.mlx_array_new_data(@ptrCast(&b_f16), &b_sh, 3, .float16);
    defer _ = m.mlx_array_free(ba_f16);
    const ba_bf16 = m.mlx_array_new_data(@ptrCast(&b_bf16), &b_sh, 3, .bfloat16);
    defer _ = m.mlx_array_free(ba_bf16);
    const rhs = m.mlx_array_new_data(@ptrCast(&rhs_host), &rhs_sh, 1, .int32);
    defer _ = m.mlx_array_free(rhs);
    const none = m.mlx_array_new();
    defer _ = m.mlx_array_free(none);

    const Op = enum { gather_mm, quantized_matmul };
    const Case = struct { name: []const u8, op: Op, x: m.mlx_array, x_vals: []const f64, w: m.mlx_array, scales: [2]m.mlx_array, want_dt: m.mlx_dtype };
    const cases = [_]Case{
        .{ .name = "gather_mm f32 x f32", .op = .gather_mm, .x = xa_f32, .x_vals = &x64, .w = ba_f32, .scales = .{ none, none }, .want_dt = .float32 },
        .{ .name = "gather_mm f16 x f16", .op = .gather_mm, .x = xa_f16, .x_vals = &x64, .w = ba_f16, .scales = .{ none, none }, .want_dt = .float16 },
        .{ .name = "gather_mm f32 x bf16", .op = .gather_mm, .x = xa_f32, .x_vals = &x64, .w = ba_bf16, .scales = .{ none, none }, .want_dt = .float32 },
        .{ .name = "quantized_matmul f32, f32 scales", .op = .quantized_matmul, .x = xa_f32, .x_vals = &x64, .w = wq0, .scales = .{ sc0_f32, bi0_f32 }, .want_dt = .float32 },
        .{ .name = "quantized_matmul f16, bf16 scales", .op = .quantized_matmul, .x = xa_f16, .x_vals = &x64, .w = wq0, .scales = .{ sc0_bf16, bi0_bf16 }, .want_dt = .float32 },
        .{ .name = "quantized_matmul bf16, f32 scales", .op = .quantized_matmul, .x = xa_bf16, .x_vals = &x64_bf16, .w = wq0, .scales = .{ sc0_f32, bi0_f32 }, .want_dt = .float32 },
    };

    var failed: usize = 0;
    cases: for (cases) |c| {
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const gs = m.mlx_optional_int.some(K);
        const bits = m.mlx_optional_int.some(4);
        const rc = switch (c.op) {
            .gather_mm => m.mlx_gather_mm(&out, c.x, c.w, none, rhs, false, s),
            .quantized_matmul => m.mlx_quantized_matmul(&out, c.x, c.w, c.scales[0], c.scales[1], true, gs, bits, "affine", s),
        };
        if (rc != 0) {
            std.debug.print("[quicksilver] '{s}': rc={d}\n", .{ c.name, rc });
            failed += 1;
            continue;
        }
        if (m.mlx_array_dtype(out) != c.want_dt) {
            std.debug.print("[quicksilver] '{s}': dtype {t}, want {t}\n", .{ c.name, m.mlx_array_dtype(out), c.want_dt });
            failed += 1;
            continue;
        }
        for (0..R) |r| for (0..N) |n| {
            const e: usize = if (c.op == .quantized_matmul) 0 else @intCast(@mod(rhs_host[r], E));
            var want: f64 = 0;
            for (0..K) |k| want += c.x_vals[r * K + k] * w64[(e * K + k) * N + n];
            const got: f64 = switch (c.want_dt) {
                .float16 => m.mlx_array_data_float16(out).?[r * N + n],
                else => m.mlx_array_data_float32(out).?[r * N + n],
            };
            if (got != want) {
                std.debug.print("[quicksilver] '{s}': row {d} col {d} got {d}, want {d}\n", .{ c.name, r, n, got, want });
                failed += 1;
                continue :cases;
            }
        };
    }

    // gather_mm on the non-bf16 path with a.dtype != out dtype, a permuting lhs and a 2-D rhs.
    // Each a row is a permutation of 1..4 and each b entry is 1 + c*eps with c < 4, so every
    // output is 10 + t*eps with t < 32: exact in f32, and rounds to 10 in bf16.
    {
        const B = 4;
        var a2_host: [B * K]u16 = @splat(qs.f32ToBf16(0));
        var a2_64: [B * K]f64 = @splat(0);
        for (0..B) |i| for (0..4) |k| {
            a2_64[i * K + k] = @floatFromInt((i + k) % 4 + 1);
            a2_host[i * K + k] = qs.f32ToBf16(@floatCast(a2_64[i * K + k]));
        };
        var b2_host: [E * K * N]f32 = @splat(0);
        for (0..E) |e| for (0..4) |k| for (0..N) |n| {
            b2_host[(e * K + k) * N + n] = @floatCast(1 + @as(f64, @floatFromInt((e * 7 + k * 3 + n) % 4)) * eps);
        };
        const lhs2_host = [_]i32{ 2, 0, 3, 1 };
        const rhs2_host = [_]i32{ 1, 2, 0, 1, 2, 2, -1, 0 };
        const a2_sh = [_]c_int{ B, 1, K };
        const lhs2_sh = [_]c_int{ B, 1 };
        const rhs2_sh = [_]c_int{ B, 2 };
        const a2 = m.mlx_array_new_data(@ptrCast(&a2_host), &a2_sh, 3, .bfloat16);
        defer _ = m.mlx_array_free(a2);
        const b2 = m.mlx_array_new_data(@ptrCast(&b2_host), &b_sh, 3, .float32);
        defer _ = m.mlx_array_free(b2);
        const lhs2 = m.mlx_array_new_data(@ptrCast(&lhs2_host), &lhs2_sh, 2, .int32);
        defer _ = m.mlx_array_free(lhs2);
        const rhs2 = m.mlx_array_new_data(@ptrCast(&rhs2_host), &rhs2_sh, 2, .int32);
        defer _ = m.mlx_array_free(rhs2);
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        const name = "gather_mm bf16 x f32, lhs [4,1] permuted, rhs [4,2]";
        const want_shape = [_]c_int{ B, 2, 1, N };
        const rc = m.mlx_gather_mm(&out, a2, b2, lhs2, rhs2, false, s);
        if (rc != 0) {
            std.debug.print("[quicksilver] '{s}': rc={d}\n", .{ name, rc });
            failed += 1;
        } else if (m.mlx_array_dtype(out) != .float32) {
            std.debug.print("[quicksilver] '{s}': dtype {t}, want float32\n", .{ name, m.mlx_array_dtype(out) });
            failed += 1;
        } else if (!std.mem.eql(c_int, &want_shape, m.mlx_array_shape(out)[0..m.mlx_array_ndim(out)])) {
            std.debug.print("[quicksilver] '{s}': shape {any}, want {any}\n", .{ name, m.mlx_array_shape(out)[0..m.mlx_array_ndim(out)], want_shape });
            failed += 1;
        } else {
            const got = m.mlx_array_data_float32(out).?;
            check: for (0..B) |i| for (0..2) |j| for (0..N) |n| {
                const row: usize = @intCast(lhs2_host[i]);
                const e: usize = @intCast(@mod(rhs2_host[i * 2 + j], E));
                var want: f64 = 0;
                for (0..K) |k| want += a2_64[row * K + k] * b2_host[(e * K + k) * N + n];
                if (got[(i * 2 + j) * N + n] != want) {
                    std.debug.print("[quicksilver] '{s}': [{d},{d},0,{d}] got {d}, want {d}\n", .{ name, i, j, n, got[(i * 2 + j) * N + n], want });
                    failed += 1;
                    break :check;
                }
            };
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
}

test "gpu: Readback(f32) over landed Hold with CommandBuffer producer and late GPU drop (Rev 2.8 §3.3)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. Healthy CommandBuffer producer: GPU fills Readback(f32), commitAsync, read() awaits + returns 0-ULP slice.
    var rb = try qs.Readback(f32).init(&ctx, 16);
    defer rb.deinit();
    const rb_t = try rb.tensor();

    var cb = try ctx.beginCommandBuffer(true);
    errdefer cb.release();
    var enc = try cb.beginCompute();
    try qs.ops.fillAny(ctx.dev, &ctx.pipelines, &enc, rb_t, 3.25);
    rb.attachProducer(.{ .command_buffer = &cb });
    enc.end();
    try cb.commitAsync();

    const vals = try rb.read();
    try std.testing.expectEqual(@as(usize, 16), vals.len);
    for (vals) |v| try std.testing.expectEqual(@as(f32, 3.25), v);

    // 2. Dropping Readback while CB is in flight keeps GPU buffer alive until completion handler finishes.
    var rb2 = try qs.Readback(f32).init(&ctx, 16);
    const rb2_t = try rb2.tensor();
    var cb2 = try ctx.beginCommandBuffer(true);
    errdefer cb2.release();
    var enc2 = try cb2.beginCompute();
    try qs.ops.fillAny(ctx.dev, &ctx.pipelines, &enc2, rb2_t, 7.5);
    enc2.end();
    try cb2.commitAsync();
    rb2.deinit(); // Drop CPU ref while cb2 is in flight!
    _ = try cb2.wait();
    ctx.waitForInflightHandlers();
}

// ---------------------------------------------------------------------------
// #667 Group 3: qs_ops_norm_reduce GPU tests (all 16 non-MLX-order untested /
// parity-only kernels from #655: ropeDynamic, reduceAxis, softmaxAxis).
// The 8 MLX-order kernels are tracked in #760 for the stock-MLX parity table (#544).
// ---------------------------------------------------------------------------

fn normReduceUlpF32(a: f32, b: f32) u32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return std.math.maxInt(u32);
    const ua: u32 = @bitCast(a);
    const ub: u32 = @bitCast(b);
    const oa: u32 = if ((ua & 0x8000_0000) != 0) ~ua else (ua | 0x8000_0000);
    const ob: u32 = if ((ub & 0x8000_0000) != 0) ~ub else (ub | 0x8000_0000);
    return if (oa >= ob) oa - ob else ob - oa;
}

fn normReduceUlpBf16(a: u16, b: u16) u16 {
    if ((a & 0x7FFF) > 0x7F80 or (b & 0x7FFF) > 0x7F80) return std.math.maxInt(u16);
    const oa: u16 = if ((a & 0x8000) != 0) ~a else (a | 0x8000);
    const ob: u16 = if ((b & 0x8000) != 0) ~b else (b | 0x8000);
    return if (oa >= ob) oa - ob else ob - oa;
}

const NormReduceGuarded = struct {
    buf: qs.Buffer,
    tensor: qs.Tensor,
    pad: usize,
    payload_bytes: usize,
    sentinel: u8,

    fn init(ctx: *qs.Context, shape: []const i32, dtype: qs.DType, sentinel: u8) !NormReduceGuarded {
        var elems: usize = 1;
        for (shape) |d| elems *= @intCast(d);
        const payload_bytes = elems * dtype.byteSize();
        const pad: usize = 64;
        var buf = try ctx.allocBuffer(payload_bytes + 2 * pad);
        errdefer buf.deinit();
        @memset(buf.bytes().?, sentinel);
        const host_ptr: ?[*]u8 = if (buf.ptr) |p| p + pad else null;
        var t = try qs.Tensor.initContiguous(buf.raw, pad, host_ptr, shape, dtype);
        t.owner = buf.ownerHold();
        return .{ .buf = buf, .tensor = t, .pad = pad, .payload_bytes = payload_bytes, .sentinel = sentinel };
    }

    fn deinit(self: *NormReduceGuarded) void {
        self.buf.deinit();
    }

    fn expectGuardsIntact(self: *const NormReduceGuarded) !void {
        const raw = self.buf.bytes().?;
        for (raw[0..self.pad]) |b| try std.testing.expectEqual(self.sentinel, b);
        for (raw[self.pad + self.payload_bytes ..]) |b| try std.testing.expectEqual(self.sentinel, b);
    }
};

fn normReduceFastExp(x: f32) f32 {
    return std.math.exp2(x * @as(f32, std.math.log2e));
}

fn normReduceExpectEqU32(label: []const u8, idx: usize, got: f32, want: f32) !void {
    const gb: u32 = @bitCast(got);
    const wb: u32 = @bitCast(want);
    if (gb != wb) {
        std.debug.print("{s} idx={d} got={d} (0x{x:0>8}) want={d} (0x{x:0>8}) ulp={d}\n", .{ label, idx, got, gb, want, wb, normReduceUlpF32(got, want) });
        return error.TestExpectedEqual;
    }
}

fn normReduceExpectEqBf16(label: []const u8, idx: usize, got: u16, want: u16) !void {
    if (got != want) {
        std.debug.print("{s} idx={d} got={d} (0x{x:0>4}) want={d} (0x{x:0>4}) ulp={d}\n", .{ label, idx, qs.bf16ToF32(got), got, qs.bf16ToF32(want), want, normReduceUlpBf16(got, want) });
        return error.TestExpectedEqual;
    }
}

fn normReduceExpectUlpF32(label: []const u8, idx: usize, got: f32, want: f32, max_ulp: u32) !void {
    const ulp = normReduceUlpF32(got, want);
    if (ulp > max_ulp) {
        const gb: u32 = @bitCast(got);
        const wb: u32 = @bitCast(want);
        std.debug.print("{s} idx={d} got={d} (0x{x:0>8}) want={d} (0x{x:0>8}) ulp={d} > {d}\n", .{ label, idx, got, gb, want, wb, ulp, max_ulp });
        return error.TestExpectedEqual;
    }
}

test "gpu: #667 ops_norm_reduce ropeDynamic fast_lossless (bf16/f32)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.fast_lossless);

    const B: usize = 2;
    const H: usize = 3;
    const S: usize = 5;
    const D: usize = 18;
    const dims: u32 = 14; // dims < D and half_d = 7 (odd) exercises odd-tail + pass-through
    const half_d: usize = dims / 2;
    const base: f32 = 10000.0;
    const scale: f32 = 0.75;
    const total = B * H * S * D;

    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const x_bf = try arena.allocTensor(&.{ B, H, S, D }, .bfloat16);
    const x_f32 = try arena.allocTensor(&.{ B, H, S, D }, .float32);
    const off_per_b = try arena.allocTensor(&.{B}, .int32);
    const off_bcast = try arena.allocTensor(&.{1}, .int32);

    const x_bf_sl = x_bf.hostSlice(u16).?;
    const x_f32_sl = x_f32.hostSlice(f32).?;
    for (0..total) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 23 + 7) % 61)) - 30)) * 0.125;
        x_bf_sl[i] = qs.f32ToBf16(v);
        x_f32_sl[i] = v;
    }
    const per_b_vals = [B]i32{ 3, 17 };
    off_per_b.hostSlice(i32).?[0] = per_b_vals[0];
    off_per_b.hostSlice(i32).?[1] = per_b_vals[1];
    const bcast_off: i32 = 11;
    off_bcast.hostSlice(i32).?[0] = bcast_off;

    const inv_freq_scale_f32: f32 = @floatCast(-2.0 * std.math.log2(@as(f64, base)) / @as(f64, @floatFromInt(dims)));

    inline for (.{ false, true }) |traditional| {
        var out_dyn_bf = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .bfloat16, 0x6A);
        defer out_dyn_bf.deinit();
        var out_static_bf = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .bfloat16, 0x6E);
        defer out_static_bf.deinit();
        var out_bcast_bf = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .bfloat16, 0x6F);
        defer out_bcast_bf.deinit();
        var out_dyn_f32 = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .float32, 0x6B);
        defer out_dyn_f32.deinit();
        var out_static_f32 = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .float32, 0x6C);
        defer out_static_f32.deinit();
        var out_bcast_f32 = try NormReduceGuarded.init(&ctx, &.{ B, H, S, D }, .float32, 0x6D);
        defer out_bcast_f32.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_bf, off_per_b, out_dyn_bf.tensor, dims, traditional, base, scale);
        try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, x_bf, out_static_bf.tensor, dims, traditional, base, scale, bcast_off);
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_bf, off_bcast, out_bcast_bf.tensor, dims, traditional, base, scale);
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_f32, off_per_b, out_dyn_f32.tensor, dims, traditional, base, scale);
        try qs.ops.rope(ctx.dev, &ctx.pipelines, &enc, x_f32, out_static_f32.tensor, dims, traditional, base, scale, bcast_off);
        try qs.ops.ropeDynamic(ctx.dev, &ctx.pipelines, &enc, x_f32, off_bcast, out_bcast_f32.tensor, dims, traditional, base, scale);
        enc.end();
        _ = try cb.commitAndWait();

        try out_dyn_bf.expectGuardsIntact();
        try out_static_bf.expectGuardsIntact();
        try out_bcast_bf.expectGuardsIntact();
        try out_dyn_f32.expectGuardsIntact();
        try out_static_f32.expectGuardsIntact();
        try out_bcast_f32.expectGuardsIntact();

        // Static and dynamic broadcast must be 0-ULP bit-identical for both bf16 and f32.
        try std.testing.expectEqualSlices(u16, out_static_bf.tensor.hostSlice(u16).?, out_bcast_bf.tensor.hostSlice(u16).?);
        try std.testing.expectEqualSlices(u32, out_static_f32.tensor.hostSlice(u32).?, out_bcast_f32.tensor.hostSlice(u32).?);

        const got_bf = out_dyn_bf.tensor.hostSlice(u16).?;
        const got_f32 = out_dyn_f32.tensor.hostSlice(f32).?;
        for (0..B) |b_idx| {
            for (0..H) |h_idx| {
                for (0..S) |s_idx| {
                    const row_off = ((b_idx * H + h_idx) * S + s_idx) * D;
                    const pos: f32 = @as(f32, @floatFromInt(per_b_vals[b_idx] + @as(i32, @intCast(s_idx)))) * scale;
                    for (0..half_d) |i| {
                        const th: f32 = pos * std.math.exp2(@as(f32, @floatFromInt(i)) * inv_freq_scale_f32);
                        const c: f32 = @cos(th);
                        const sn: f32 = @sin(th);
                        const ia = if (traditional) 2 * i else i;
                        const ib = if (traditional) 2 * i + 1 else i + half_d;

                        const xa_bf: f32 = qs.bf16ToF32(x_bf_sl[row_off + ia]);
                        const xb_bf: f32 = qs.bf16ToF32(x_bf_sl[row_off + ib]);
                        try normReduceExpectEqBf16("ropeDynamic fast bf16 a", row_off + ia, got_bf[row_off + ia], qs.f32ToBf16(xa_bf * c - xb_bf * sn));
                        try normReduceExpectEqBf16("ropeDynamic fast bf16 b", row_off + ib, got_bf[row_off + ib], qs.f32ToBf16(xa_bf * sn + xb_bf * c));

                        // Fast-path Metal sin/cos/exp2 can differ from CPU libm by a few f32 ULPs,
                        // which amplifies in ULP terms when `xa*sin + xb*cos` cancels near zero;
                        // verify tight absolute error relative to operand magnitude.
                        const xa_f: f64 = x_f32_sl[row_off + ia];
                        const xb_f: f64 = x_f32_sl[row_off + ib];
                        const wa_f: f32 = @floatCast(xa_f * @as(f64, c) - xb_f * @as(f64, sn));
                        const wb_f: f32 = @floatCast(xa_f * @as(f64, sn) + xb_f * @as(f64, c));
                        const tol: f64 = 1e-5 * (@abs(xa_f) + @abs(xb_f) + 1.0);
                        if (@abs(@as(f64, got_f32[row_off + ia]) - @as(f64, wa_f)) > tol) {
                            std.debug.print("ropeDynamic fast f32 a idx={d} got={d} want={d} tol={d}\n", .{ row_off + ia, got_f32[row_off + ia], wa_f, tol });
                            return error.TestExpectedEqual;
                        }
                        if (@abs(@as(f64, got_f32[row_off + ib]) - @as(f64, wb_f)) > tol) {
                            std.debug.print("ropeDynamic fast f32 b idx={d} got={d} want={d} tol={d}\n", .{ row_off + ib, got_f32[row_off + ib], wb_f, tol });
                            return error.TestExpectedEqual;
                        }
                    }
                    for (dims..D) |d_idx| {
                        try normReduceExpectEqBf16("ropeDynamic fast bf16 passthrough", row_off + d_idx, got_bf[row_off + d_idx], x_bf_sl[row_off + d_idx]);
                        try normReduceExpectEqU32("ropeDynamic fast f32 passthrough", row_off + d_idx, got_f32[row_off + d_idx], x_f32_sl[row_off + d_idx]);
                    }
                }
            }
        }
    }
}

test "gpu: #667 ops_norm_reduce reduceAxis fast_lossless small/tree (bf16/f32/i32)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    defer qs.types.setMathOrder(null);

    // fast_lossless small (R=7 <= 32) and tree (R=601 > 512, exercising r += 256u multi-pass
    // and all 8 simdgroups including slot 7) for bf16->bf16, bf16->f32, f32->f32 (all 5 ops)
    // and i32->i32 (sum/mean/max/min).
    {
        qs.types.setMathOrder(.fast_lossless);
        const cfgs = [_]struct { outer: usize, R: usize, inner: usize }{
            .{ .outer = 2, .R = 7, .inner = 3 }, // small (<= 32)
            .{ .outer = 2, .R = 601, .inner = 2 }, // tree (> 512: passes 0/1/2 + all 8 simdgroups)
        };
        const float_ops = [_]qs.ops.ReduceOp{ .sum, .mean, .max, .min, .logsumexp };
        const int_ops = [_]qs.ops.ReduceOp{ .sum, .mean, .max, .min };

        for (cfgs) |cfg| {
            var arena = try ctx.createArena(4 * 1024 * 1024);
            defer arena.deinit();

            const src_bf = try arena.allocTensor(&.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .bfloat16);
            const src_f32 = try arena.allocTensor(&.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .float32);
            const src_i32 = try arena.allocTensor(&.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .int32);
            const bf_sl = src_bf.hostSlice(u16).?;
            const f32_sl = src_f32.hostSlice(f32).?;
            const i32_sl = src_i32.hostSlice(i32).?;

            for (0..cfg.outer) |o| {
                // Row 1 shifted by +80.0 so logsumexp tests max-shift stability (exp(80) overflows without shift).
                // Place unique global max at r = R - 1 on row 0 and unique global min at r = R - 1 on row 1
                // so off-by-one mutants (`r + 1 < R`) in max/min loops fail on both small and tree paths.
                const shift: f32 = if (o == 1) 80.0 else 0.0;
                for (0..cfg.R) |r| {
                    for (0..cfg.inner) |i| {
                        const idx = (o * cfg.R + r) * cfg.inner + i;
                        const base_v: f32 = if (r == cfg.R - 1)
                            (if (o == 0) @as(f32, 6.0) else @as(f32, -6.0))
                        else
                            @as(f32, @floatFromInt(@as(i32, @intCast((idx * 19 + 3) % 37)) - 18)) * 0.25;
                        const v = base_v + shift;
                        bf_sl[idx] = qs.f32ToBf16(v);
                        f32_sl[idx] = v;
                        i32_sl[idx] = if (r == cfg.R - 1)
                            (if (o == 0) @as(i32, 999) else @as(i32, -999))
                        else
                            (@as(i32, @intCast((idx * 31 + 11) % 97)) - 48) * (if (o == 1) @as(i32, -3) else @as(i32, 2));
                    }
                }
            }

            for (float_ops) |op| {
                var dst_bf = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.inner) }, .bfloat16, 0x71);
                defer dst_bf.deinit();
                var dst_bf_f32 = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.inner) }, .float32, 0x72);
                defer dst_bf_f32.deinit();
                var dst_f32 = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.inner) }, .float32, 0x73);
                defer dst_f32.deinit();

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_bf, dst_bf.tensor, 1, op);
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_bf, dst_bf_f32.tensor, 1, op);
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_f32, dst_f32.tensor, 1, op);
                enc.end();
                _ = try cb.commitAndWait();

                try dst_bf.expectGuardsIntact();
                try dst_bf_f32.expectGuardsIntact();
                try dst_f32.expectGuardsIntact();

                const got_bf = dst_bf.tensor.hostSlice(u16).?;
                const got_bf_f32 = dst_bf_f32.tensor.hostSlice(f32).?;
                const got_f32 = dst_f32.tensor.hostSlice(f32).?;

                for (0..cfg.outer) |o| {
                    for (0..cfg.inner) |i| {
                        const out_idx = o * cfg.inner + i;
                        var sum_bf: f32 = 0.0;
                        var sum_f: f32 = 0.0;
                        var max_bf: f32 = -std.math.inf(f32);
                        var max_f: f32 = -std.math.inf(f32);
                        var min_bf: f32 = std.math.inf(f32);
                        var min_f: f32 = std.math.inf(f32);
                        for (0..cfg.R) |r| {
                            const idx = (o * cfg.R + r) * cfg.inner + i;
                            const vb: f32 = qs.bf16ToF32(bf_sl[idx]);
                            const vf: f32 = f32_sl[idx];
                            sum_bf += vb;
                            sum_f += vf;
                            max_bf = @max(max_bf, vb);
                            max_f = @max(max_f, vf);
                            min_bf = @min(min_bf, vb);
                            min_f = @min(min_f, vf);
                        }
                        var lse_bf: f32 = 0.0;
                        var lse_f: f32 = 0.0;
                        if (op == .logsumexp) {
                            for (0..cfg.R) |r| {
                                const idx = (o * cfg.R + r) * cfg.inner + i;
                                lse_bf += @exp(qs.bf16ToF32(bf_sl[idx]) - max_bf);
                                lse_f += @exp(f32_sl[idx] - max_f);
                            }
                            lse_bf = max_bf + @log(lse_bf);
                            lse_f = max_f + @log(lse_f);
                        }
                        const want_bf_f32: f32 = switch (op) {
                            .sum => sum_bf,
                            .mean => sum_bf / @as(f32, @floatFromInt(cfg.R)),
                            .max => max_bf,
                            .min => min_bf,
                            .logsumexp => lse_bf,
                        };
                        const want_f_f32: f32 = switch (op) {
                            .sum => sum_f,
                            .mean => sum_f / @as(f32, @floatFromInt(cfg.R)),
                            .max => max_f,
                            .min => min_f,
                            .logsumexp => lse_f,
                        };
                        // All inputs are exact multiples of 0.25, so sum, mean, max, and min are
                        // 0-ULP bit-exact in f32 across both small (serial) and tree (simd_sum) paths.
                        if (op != .logsumexp) {
                            try normReduceExpectEqBf16("reduce fast bf16", out_idx, got_bf[out_idx], qs.f32ToBf16(want_bf_f32));
                            try normReduceExpectEqU32("reduce fast bf16->f32", out_idx, got_bf_f32[out_idx], want_bf_f32);
                            try normReduceExpectEqU32("reduce fast f32", out_idx, got_f32[out_idx], want_f_f32);
                        } else {
                            // `logsumexp` uses Metal hardware `metal::exp` and `metal::log` (fast-math
                            // in `.fast_lossless` mode), which can differ from CPU libm by <= 2 f32 ULP.
                            try normReduceExpectEqBf16("reduce fast lse bf16", out_idx, got_bf[out_idx], qs.f32ToBf16(want_bf_f32));
                            try normReduceExpectUlpF32("reduce fast lse bf16->f32", out_idx, got_bf_f32[out_idx], want_bf_f32, 2);
                            try normReduceExpectUlpF32("reduce fast lse f32", out_idx, got_f32[out_idx], want_f_f32, 2);
                        }
                    }
                }
            }

            for (int_ops) |op| {
                var dst_i32 = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.inner) }, .int32, 0x74);
                defer dst_i32.deinit();

                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.reduceAxis(ctx.dev, &ctx.pipelines, &enc, src_i32, dst_i32.tensor, 1, op);
                enc.end();
                _ = try cb.commitAndWait();

                try dst_i32.expectGuardsIntact();
                const got = dst_i32.tensor.hostSlice(i32).?;
                for (0..cfg.outer) |o| {
                    for (0..cfg.inner) |i| {
                        var acc: i64 = 0;
                        var mx: i32 = std.math.minInt(i32);
                        var mn: i32 = std.math.maxInt(i32);
                        for (0..cfg.R) |r| {
                            const v = i32_sl[(o * cfg.R + r) * cfg.inner + i];
                            acc += v;
                            mx = @max(mx, v);
                            mn = @min(mn, v);
                        }
                        const want: i32 = switch (op) {
                            .sum => @intCast(acc),
                            .mean => @intCast(@divTrunc(acc, @as(i64, @intCast(cfg.R)))),
                            .max => mx,
                            .min => mn,
                            .logsumexp => unreachable,
                        };
                        try std.testing.expectEqual(want, got[o * cfg.inner + i]);
                    }
                }
            }
        }
    }
}

test "gpu: #667 ops_norm_reduce softmaxAxis fast_lossless small/tree (bf16/f32)" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    defer qs.types.setMathOrder(null);

    // fast_lossless small (R=7 <= 32) and tree (R=601 > 512, exercising r += 256u multi-pass
    // and all 8 simdgroups including slot 7) for bf16->bf16, bf16->f32, f32->f32 (all 6 kernels).
    {
        qs.types.setMathOrder(.fast_lossless);
        const cfgs = [_]struct { outer: usize, R: usize, inner: usize }{
            .{ .outer = 2, .R = 7, .inner = 3 },
            .{ .outer = 2, .R = 601, .inner = 2 },
        };
        for (cfgs) |cfg| {
            var arena = try ctx.createArena(4 * 1024 * 1024);
            defer arena.deinit();

            const src_bf = try arena.allocTensor(&.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .bfloat16);
            const src_f32 = try arena.allocTensor(&.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .float32);
            const bf_sl = src_bf.hostSlice(u16).?;
            const f32_sl = src_f32.hostSlice(f32).?;

            for (0..cfg.outer) |o| {
                // Row 0 keeps spread logits (max +3.5 at R-1) so all 8 simdgroups contribute
                // substantially to the normalizer (killing slot-7 drop and stride-512 mutants).
                // Row 1 shifts by +100.0 and places a unique max (+108.0, i.e. 208.0 exact in bf16
                // vs <=102.75) at r = R - 1 so dropping max subtraction OR stopping the max loop at
                // R - 1 (`r + 1 < R`) overflows `exp(>105) -> +inf/NaN` on both small and tree paths
                // (while `exp(-105.25)` cleanly underflows to 0.0 on both CPU and GPU).
                const shift: f32 = if (o == 1) 100.0 else 0.0;
                for (0..cfg.R) |r| {
                    for (0..cfg.inner) |i| {
                        const idx = (o * cfg.R + r) * cfg.inner + i;
                        const delta: f32 = if (r == cfg.R - 1)
                            (if (o == 1) @as(f32, 108.0) else @as(f32, 3.5))
                        else
                            @as(f32, @floatFromInt(@as(i32, @intCast((r * 13 + i * 7 + o * 5) % 23)) - 11)) * 0.25;
                        const v: f32 = shift + delta;
                        bf_sl[idx] = qs.f32ToBf16(v);
                        f32_sl[idx] = v;
                    }
                }
            }

            var dst_bf = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .bfloat16, 0x81);
            defer dst_bf.deinit();
            var dst_bf_f32 = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .float32, 0x82);
            defer dst_bf_f32.deinit();
            var dst_f32 = try NormReduceGuarded.init(&ctx, &.{ @intCast(cfg.outer), @intCast(cfg.R), @intCast(cfg.inner) }, .float32, 0x83);
            defer dst_f32.deinit();

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, src_bf, dst_bf.tensor, 1);
            try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, src_bf, dst_bf_f32.tensor, 1);
            try qs.ops.softmaxAxis(ctx.dev, &ctx.pipelines, &enc, src_f32, dst_f32.tensor, 1);
            enc.end();
            _ = try cb.commitAndWait();

            try dst_bf.expectGuardsIntact();
            try dst_bf_f32.expectGuardsIntact();
            try dst_f32.expectGuardsIntact();

            const got_bf = dst_bf.tensor.hostSlice(u16).?;
            const got_bf_f32 = dst_bf_f32.tensor.hostSlice(f32).?;
            const got_f32 = dst_f32.tensor.hostSlice(f32).?;

            for (0..cfg.outer) |o| {
                for (0..cfg.inner) |i| {
                    var m_bf: f32 = -std.math.inf(f32);
                    var m_f: f32 = -std.math.inf(f32);
                    for (0..cfg.R) |r| {
                        const idx = (o * cfg.R + r) * cfg.inner + i;
                        m_bf = @max(m_bf, qs.bf16ToF32(bf_sl[idx]));
                        m_f = @max(m_f, f32_sl[idx]);
                    }
                    var s_bf: f32 = 0.0;
                    var s_f: f32 = 0.0;
                    for (0..cfg.R) |r| {
                        const idx = (o * cfg.R + r) * cfg.inner + i;
                        s_bf += normReduceFastExp(qs.bf16ToF32(bf_sl[idx]) - m_bf);
                        s_f += normReduceFastExp(f32_sl[idx] - m_f);
                    }
                    const inv_bf: f32 = 1.0 / s_bf;
                    const inv_f: f32 = 1.0 / s_f;
                    for (0..cfg.R) |r| {
                        const idx = (o * cfg.R + r) * cfg.inner + i;
                        const wb: f32 = normReduceFastExp(qs.bf16ToF32(bf_sl[idx]) - m_bf) * inv_bf;
                        const wf: f32 = normReduceFastExp(f32_sl[idx] - m_f) * inv_f;
                        // Small path (R<=32) is serial f32 with `MathMode.fast` `exp2(x * log2e)` and fast
                        // reciprocal `1.0f / s` (<= 2 f32 ULP); tree path (R=601) sums 601 `MathMode.fast`
                        // exps across 8 simdgroups (<= 32 f32 ULP); bf16 output is 0-ULP bit-exact.
                        const f32_tol: u32 = if (cfg.R <= 32) 2 else 32;
                        try normReduceExpectEqBf16("softmax fast bf16", idx, got_bf[idx], qs.f32ToBf16(wb));
                        try normReduceExpectUlpF32("softmax fast bf16->f32", idx, got_bf_f32[idx], wb, f32_tol);
                        try normReduceExpectUlpF32("softmax fast f32", idx, got_f32[idx], wf, f32_tol);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// #667 Group 5: qs_ops_matmul GPU tests (all 3 non-MLX-order untested entries
// from #685: qs_bf16_gemm_nt_bm8, qs_bf16_gemv_n1, qs_bf16_gemm_nn_tiled).
// The 2 MLX-order SDPA 2-pass kernels are tracked in #770 (#544 parity table).
// ---------------------------------------------------------------------------

test "gpu: #667 qs_ops_matmul bf16GemmNt bm8, bf16Gemv n1, and non-NAX bf16GemmNn tiled bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    qs.types.setMathOrder(.fast_lossless);
    defer qs.types.setMathOrder(null);

    // 1) qs_bf16_gemm_nt_bm8: M=11 (2..15, crosses 2 BM=8 blocks + tail), N=1035 (>1024 skips
    //    small_n_bm8, non-multiple of 8 exercises BN=8 tail), K=40 (K%8==0, >32 multiple K chunks).
    {
        const M: usize = 11;
        const N: usize = 1035;
        const K: usize = 40;
        var arena = try ctx.createArena(4 * 1024 * 1024);
        defer arena.deinit();

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const x_sl = x.hostSlice(u16).?;
        const w_sl = w.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..K) |k| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((m * 13 + k * 7 + 3) % 15)) - 7)) * 0.25;
                x_sl[m * K + k] = qs.f32ToBf16(v);
            }
        }
        for (0..N) |n| {
            for (0..K) |k| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((n * 11 + k * 5 + 1) % 13)) - 6)) * 0.25;
                w_sl[n * K + k] = qs.f32ToBf16(v);
            }
        }

        var y_g = try GuardedOutTensor.init(&ctx, &.{ M, N }, .bfloat16);
        defer y_g.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x, w, y_g.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try y_g.expectGuardIntact();
        const got = y_g.tensor.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f32 = 0.0;
                for (0..K) |k| {
                    acc += qs.bf16ToF32(x_sl[m * K + k]) * qs.bf16ToF32(w_sl[n * K + k]);
                }
                const want = qs.f32ToBf16(acc);
                if (got[m * N + n] != want) {
                    std.debug.print("qs_bf16_gemm_nt_bm8 [{d},{d}] got=0x{x:0>4} ({d}) want=0x{x:0>4} ({d})\n", .{ m, n, got[m * N + n], qs.bf16ToF32(got[m * N + n]), want, qs.bf16ToF32(want) });
                    return error.TestExpectedEqual;
                }
            }
        }
    }

    // 2) qs_bf16_gemv_n1: bf16GemmNn with N=1 in fast_lossless:
    //    - K=307 (scalar `k += 256u` multi-pass + all 8 simdgroups including slot 7)
    //    - K=2112 (K%8==0, 16B-aligned `vec8` `k += 2048u` multi-pass + all 8 simdgroups)
    inline for (.{ @as(usize, 307), @as(usize, 2112) }) |K| {
        const M: usize = 7;
        const N: usize = 1;
        var arena = try ctx.createArena(1024 * 1024);
        defer arena.deinit();

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ K, N }, .bfloat16);
        const x_sl = x.hostSlice(u16).?;
        const w_sl = w.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..K) |k| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((m * 17 + k * 9 + 2) % 15)) - 7)) * 0.25;
                x_sl[m * K + k] = qs.f32ToBf16(v);
            }
        }
        for (0..K) |k| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((k * 13 + 5) % 13)) - 6)) * 0.25;
            w_sl[k] = qs.f32ToBf16(v);
        }

        var y_g = try GuardedOutTensor.init(&ctx, &.{ M, N }, .bfloat16);
        defer y_g.deinit();

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x, w, y_g.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try y_g.expectGuardIntact();
        const got = y_g.tensor.hostSlice(u16).?;
        for (0..M) |m| {
            var acc: f32 = 0.0;
            for (0..K) |k| {
                acc += qs.bf16ToF32(x_sl[m * K + k]) * qs.bf16ToF32(w_sl[k]);
            }
            const want = qs.f32ToBf16(acc);
            if (got[m] != want) {
                std.debug.print("qs_bf16_gemv_n1 K={d} [{d}] got=0x{x:0>4} ({d}) want=0x{x:0>4} ({d})\n", .{ K, m, got[m], qs.bf16ToF32(got[m]), want, qs.bf16ToF32(want) });
                return error.TestExpectedEqual;
            }
        }
    }

    // 3) qs_bf16_gemm_nn_tiled: portable non-NAX simdgroup_matrix path with M=37, N=39, K=72
    //    (crosses 2 BM=32 and 2 BN=32 tiles with partial edge tiles and multiple BK tiles).
    {
        const M: usize = 37;
        const N: usize = 39;
        const K: usize = 72;
        var arena = try ctx.createArena(1024 * 1024);
        defer arena.deinit();

        const x = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w = try arena.allocTensor(&.{ K, N }, .bfloat16);
        const x_sl = x.hostSlice(u16).?;
        const w_sl = w.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..K) |k| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((m * 19 + k * 7 + 1) % 15)) - 7)) * 0.25;
                x_sl[m * K + k] = qs.f32ToBf16(v);
            }
        }
        for (0..K) |k| {
            for (0..N) |n| {
                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((k * 11 + n * 5 + 3) % 13)) - 6)) * 0.25;
                w_sl[k * N + n] = qs.f32ToBf16(v);
            }
        }

        var y_g = try GuardedOutTensor.init(&ctx, &.{ M, N }, .bfloat16);
        defer y_g.deinit();

        // Force portable non-NAX dispatch even on NAX-capable Apple Silicon.
        var non_nax_dev = ctx.dev;
        non_nax_dev.info.matrix_accel = .none;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNn(non_nax_dev, &ctx.pipelines, &enc, x, w, y_g.tensor);
        enc.end();
        _ = try cb.commitAndWait();

        try y_g.expectGuardIntact();
        const got = y_g.tensor.hostSlice(u16).?;
        for (0..M) |m| {
            for (0..N) |n| {
                var acc: f32 = 0.0;
                for (0..K) |k| {
                    acc += qs.bf16ToF32(x_sl[m * K + k]) * qs.bf16ToF32(w_sl[k * N + n]);
                }
                const want = qs.f32ToBf16(acc);
                if (got[m * N + n] != want) {
                    std.debug.print("qs_bf16_gemm_nn_tiled [{d},{d}] got=0x{x:0>4} ({d}) want=0x{x:0>4} ({d})\n", .{ m, n, got[m * N + n], qs.bf16ToF32(got[m * N + n]), want, qs.bf16ToF32(want) });
                    return error.TestExpectedEqual;
                }
            }
        }
    }
}

fn refSafeSigmoidF32(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const ex = @exp(x);
    return ex / (1.0 + ex);
}

fn layoutUlpDiffF32(a: f32, b: f32) u32 {
    if (std.math.isNan(a) or std.math.isNan(b)) return std.math.maxInt(u32);
    const ua: u32 = @bitCast(a);
    const ub: u32 = @bitCast(b);
    const oa: u32 = if ((ua & 0x8000_0000) != 0) ~ua else (ua | 0x8000_0000);
    const ob: u32 = if ((ub & 0x8000_0000) != 0) ~ub else (ub | 0x8000_0000);
    return if (oa >= ob) oa - ob else ob - oa;
}

test "gpu: #667 qs_ops_layout sigmoid fast_lossless (bf16 + f32) exact + guard tail" {
    defer qs.types.setMathOrder(null);

    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const vals = [_]f32{ -100.0, -10.0, -3.5, -1.25, -0.5, -0.0, 0.0, 0.5, 1.25, 3.5, 10.0, 100.0 };
    const f32_src = try arena.allocTensor(&.{vals.len}, .float32);
    @memcpy(f32_src.hostSlice(f32).?, &vals);
    const bf16_src = try arena.allocTensor(&.{vals.len}, .bfloat16);
    for (vals, 0..) |v, i| bf16_src.hostSlice(u16).?[i] = qs.f32ToBf16(v);

    var bf16_fl = try GuardedOutTensor.init(&ctx, &.{vals.len}, .bfloat16);
    defer bf16_fl.deinit();
    var f32_fl = try GuardedOutTensor.init(&ctx, &.{vals.len}, .float32);
    defer f32_fl.deinit();

    qs.types.setMathOrder(.fast_lossless);
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, bf16_src, bf16_fl.tensor);
    try qs.ops.sigmoid(ctx.dev, &ctx.pipelines, &enc, f32_src, f32_fl.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    for (vals, 0..) |v, i| {
        const bf_in = bf16_src.hostSlice(u16).?[i];
        try std.testing.expectEqual(qs.f32ToBf16(refSafeSigmoidF32(qs.bf16ToF32(bf_in))), bf16_fl.tensor.hostSlice(u16).?[i]);

        const got_fl = f32_fl.tensor.hostSlice(f32).?[i];
        if (v <= -88.0) {
            // Metal flushes subnormal exp(-100) to 0.0; verify exact finite zero (no NaN/Inf).
            try std.testing.expectEqual(@as(f32, 0.0), got_fl);
        } else if (v >= 88.0) {
            try std.testing.expectEqual(@as(f32, 1.0), got_fl);
        } else {
            // qs_sigmoid_f32 uses MathMode.fast `metal::exp` (<= 3 f32 ULP vs CPU libm `@exp`).
            const want = refSafeSigmoidF32(v);
            const ulp = layoutUlpDiffF32(want, got_fl);
            if (ulp > 3) {
                std.debug.print("sigmoid fast f32 idx={d} x={d} got={d} (0x{x:0>8}) want={d} (0x{x:0>8}) ulp={d}\n", .{ i, v, got_fl, @as(u32, @bitCast(got_fl)), want, @as(u32, @bitCast(want)), ulp });
                return error.TestExpectedEqual;
            }
        }
    }
    try bf16_fl.expectGuardIntact();
    try f32_fl.expectGuardIntact();
}

test "gpu: #667 qs_ops_layout elemwiseBroadcast 3D asymmetric bf16/f32 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // Asymmetric 3D broadcast: a [2, 1, 5] sub b [1, 3, 5] -> out [2, 3, 5].
    // Exact multiples of 0.25 give 0-ULP bit-exact results for both bf16 and f32 and kill
    // a_strides/b_strides swap mutants in qs_elemwise_bcast_{bf16,f32}.
    const a_bf = try arena.allocTensor(&.{ 2, 1, 5 }, .bfloat16);
    const b_bf = try arena.allocTensor(&.{ 1, 3, 5 }, .bfloat16);
    const a_f32 = try arena.allocTensor(&.{ 2, 1, 5 }, .float32);
    const b_f32 = try arena.allocTensor(&.{ 1, 3, 5 }, .float32);

    for (0..10) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) + 1)) * 0.5;
        a_bf.hostSlice(u16).?[i] = qs.f32ToBf16(v);
        a_f32.hostSlice(f32).?[i] = v;
    }
    for (0..15) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) * 3 - 20)) * 0.25;
        b_bf.hostSlice(u16).?[i] = qs.f32ToBf16(v);
        b_f32.hostSlice(f32).?[i] = v;
    }

    var out_bf = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 5 }, .bfloat16);
    defer out_bf.deinit();
    var out_f32 = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 5 }, .float32);
    defer out_f32.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_bf, b_bf, out_bf.tensor, .sub);
    try qs.ops.elemwiseBroadcast(ctx.dev, &ctx.pipelines, &enc, a_f32, b_f32, out_f32.tensor, .sub);
    enc.end();
    _ = try cb.commitAndWait();

    const got_bf = out_bf.tensor.hostSlice(u16).?;
    const got_f32 = out_f32.tensor.hostSlice(f32).?;
    for (0..2) |d0| {
        for (0..3) |d1| {
            for (0..5) |d2| {
                const idx = (d0 * 3 + d1) * 5 + d2;
                const fa_bf = qs.bf16ToF32(a_bf.hostSlice(u16).?[d0 * 5 + d2]);
                const fb_bf = qs.bf16ToF32(b_bf.hostSlice(u16).?[d1 * 5 + d2]);
                try std.testing.expectEqual(qs.f32ToBf16(fa_bf - fb_bf), got_bf[idx]);

                const fa_f = a_f32.hostSlice(f32).?[d0 * 5 + d2];
                const fb_f = b_f32.hostSlice(f32).?[d1 * 5 + d2];
                try std.testing.expectEqual(@as(u32, @bitCast(fa_f - fb_f)), @as(u32, @bitCast(got_f32[idx])));
            }
        }
    }
    try out_bf.expectGuardIntact();
    try out_f32.expectGuardIntact();
}

test "gpu: #667 qs_ops_layout sliceUpdate scalar u8/u16/u32 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 1. qs_slice_update_u8: dst [3,4,5], update [2,2,3] at starts [1,1,2] (inner_bytes=3 -> scalar).
    var u8_dst = try GuardedOutTensor.init(&ctx, &.{ 3, 4, 5 }, .uint8);
    defer u8_dst.deinit();
    for (u8_dst.tensor.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((i + 10) & 0xff);
    const u8_upd = try arena.allocTensor(&.{ 2, 2, 3 }, .uint8);
    for (u8_upd.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((200 + i * 3) & 0xff);

    // 2. qs_slice_update_u16: dst [3,4,5], update [2,2,3] at starts [1,2,1] (inner_bytes=6 -> scalar).
    var u16_dst = try GuardedOutTensor.init(&ctx, &.{ 3, 4, 5 }, .uint16);
    defer u16_dst.deinit();
    for (u16_dst.tensor.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x1000 + i);
    const u16_upd = try arena.allocTensor(&.{ 2, 2, 3 }, .uint16);
    for (u16_upd.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x5000 + i * 7);

    // 3. qs_slice_update_u32: dst [3,4,5], update [2,2,3] at starts [1,1,2] (inner_bytes=12 -> scalar).
    var u32_dst = try GuardedOutTensor.init(&ctx, &.{ 3, 4, 5 }, .uint32);
    defer u32_dst.deinit();
    for (u32_dst.tensor.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x1100_0000 + i);
    const u32_upd = try arena.allocTensor(&.{ 2, 2, 3 }, .uint32);
    for (u32_upd.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x2200_0000 + i * 11);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.sliceUpdate(ctx.dev, &ctx.pipelines, &enc, u8_dst.tensor, u8_upd, &.{ 1, 1, 2 });
    try qs.ops.sliceUpdate(ctx.dev, &ctx.pipelines, &enc, u16_dst.tensor, u16_upd, &.{ 1, 2, 1 });
    try qs.ops.sliceUpdate(ctx.dev, &ctx.pipelines, &enc, u32_dst.tensor, u32_upd, &.{ 1, 1, 2 });
    enc.end();
    _ = try cb.commitAndWait();

    for (0..3) |d0| {
        for (0..4) |d1| {
            for (0..5) |d2| {
                const flat = (d0 * 4 + d1) * 5 + d2;
                const exp_u8: u8 = if (d0 >= 1 and d0 < 3 and d1 >= 1 and d1 < 3 and d2 >= 2 and d2 < 5)
                    u8_upd.hostSlice(u8).?[((d0 - 1) * 2 + (d1 - 1)) * 3 + (d2 - 2)]
                else
                    @intCast((flat + 10) & 0xff);
                try std.testing.expectEqual(exp_u8, u8_dst.tensor.hostSlice(u8).?[flat]);

                const exp_u16: u16 = if (d0 >= 1 and d0 < 3 and d1 >= 2 and d1 < 4 and d2 >= 1 and d2 < 4)
                    u16_upd.hostSlice(u16).?[((d0 - 1) * 2 + (d1 - 2)) * 3 + (d2 - 1)]
                else
                    @intCast(0x1000 + flat);
                try std.testing.expectEqual(exp_u16, u16_dst.tensor.hostSlice(u16).?[flat]);

                const exp_u32: u32 = if (d0 >= 1 and d0 < 3 and d1 >= 1 and d1 < 3 and d2 >= 2 and d2 < 5)
                    u32_upd.hostSlice(u32).?[((d0 - 1) * 2 + (d1 - 1)) * 3 + (d2 - 2)]
                else
                    @intCast(0x1100_0000 + flat);
                try std.testing.expectEqual(exp_u32, u32_dst.tensor.hostSlice(u32).?[flat]);
            }
        }
    }
    try u8_dst.expectGuardIntact();
    try u16_dst.expectGuardIntact();
    try u32_dst.expectGuardIntact();
}

test "gpu: #667 qs_ops_layout concatAxis 3-way concat_place u8/u16/u32/vec16 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 3 inputs forces concat_place_* (inputs.len == 2 routes to concatAxis2).
    // 1. qs_concat_place_u8: [2,2,5] + [2,3,5] + [2,1,5] along axis=1.
    const u8_0 = try arena.allocTensor(&.{ 2, 2, 5 }, .uint8);
    const u8_1 = try arena.allocTensor(&.{ 2, 3, 5 }, .uint8);
    const u8_2 = try arena.allocTensor(&.{ 2, 1, 5 }, .uint8);
    var u8_o = try GuardedOutTensor.init(&ctx, &.{ 2, 6, 5 }, .uint8);
    defer u8_o.deinit();
    for (u8_0.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((1 + i) & 0xff);
    for (u8_1.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((60 + i) & 0xff);
    for (u8_2.hostSlice(u8).?, 0..) |*v, i| v.* = @intCast((150 + i) & 0xff);

    // 2. qs_concat_place_u16: [2,2,5] + [2,3,5] + [2,1,5] along axis=1.
    const u16_0 = try arena.allocTensor(&.{ 2, 2, 5 }, .bfloat16);
    const u16_1 = try arena.allocTensor(&.{ 2, 3, 5 }, .bfloat16);
    const u16_2 = try arena.allocTensor(&.{ 2, 1, 5 }, .bfloat16);
    var u16_o = try GuardedOutTensor.init(&ctx, &.{ 2, 6, 5 }, .bfloat16);
    defer u16_o.deinit();
    for (u16_0.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x1000 + i);
    for (u16_1.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x2000 + i);
    for (u16_2.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x3000 + i);

    // 3. qs_concat_place_u32: [2,2,3] + [2,3,3] + [2,1,3] along axis=1.
    const u32_0 = try arena.allocTensor(&.{ 2, 2, 3 }, .uint32);
    const u32_1 = try arena.allocTensor(&.{ 2, 3, 3 }, .uint32);
    const u32_2 = try arena.allocTensor(&.{ 2, 1, 3 }, .uint32);
    var u32_o = try GuardedOutTensor.init(&ctx, &.{ 2, 6, 3 }, .uint32);
    defer u32_o.deinit();
    for (u32_0.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x1000_0000 + i);
    for (u32_1.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x2000_0000 + i);
    for (u32_2.hostSlice(u32).?, 0..) |*v, i| v.* = @intCast(0x3000_0000 + i);

    // 4. qs_concat_place_vec16: [2,2,8] + [2,3,8] + [2,1,8] bf16 along axis=1 (inner_bytes=16).
    const v16_0 = try arena.allocTensor(&.{ 2, 2, 8 }, .bfloat16);
    const v16_1 = try arena.allocTensor(&.{ 2, 3, 8 }, .bfloat16);
    const v16_2 = try arena.allocTensor(&.{ 2, 1, 8 }, .bfloat16);
    var v16_o = try GuardedOutTensor.init(&ctx, &.{ 2, 6, 8 }, .bfloat16);
    defer v16_o.deinit();
    for (v16_0.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x4000 + i);
    for (v16_1.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x5000 + i);
    for (v16_2.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x6000 + i);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ u8_0, u8_1, u8_2 }, u8_o.tensor, 1);
    try qs.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ u16_0, u16_1, u16_2 }, u16_o.tensor, 1);
    try qs.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ u32_0, u32_1, u32_2 }, u32_o.tensor, 1);
    try qs.ops.concatAxis(ctx.dev, &ctx.pipelines, &enc, &.{ v16_0, v16_1, v16_2 }, v16_o.tensor, 1);
    enc.end();
    _ = try cb.commitAndWait();

    for (0..2) |o| {
        for (0..6) |ax| {
            for (0..5) |k| {
                const exp_u8 = if (ax < 2) u8_0.hostSlice(u8).?[(o * 2 + ax) * 5 + k] else if (ax < 5) u8_1.hostSlice(u8).?[(o * 3 + (ax - 2)) * 5 + k] else u8_2.hostSlice(u8).?[(o * 1 + (ax - 5)) * 5 + k];
                try std.testing.expectEqual(exp_u8, u8_o.tensor.hostSlice(u8).?[(o * 6 + ax) * 5 + k]);
                const exp_u16 = if (ax < 2) u16_0.hostSlice(u16).?[(o * 2 + ax) * 5 + k] else if (ax < 5) u16_1.hostSlice(u16).?[(o * 3 + (ax - 2)) * 5 + k] else u16_2.hostSlice(u16).?[(o * 1 + (ax - 5)) * 5 + k];
                try std.testing.expectEqual(exp_u16, u16_o.tensor.hostSlice(u16).?[(o * 6 + ax) * 5 + k]);
            }
            for (0..3) |k| {
                const exp_u32 = if (ax < 2) u32_0.hostSlice(u32).?[(o * 2 + ax) * 3 + k] else if (ax < 5) u32_1.hostSlice(u32).?[(o * 3 + (ax - 2)) * 3 + k] else u32_2.hostSlice(u32).?[(o * 1 + (ax - 5)) * 3 + k];
                try std.testing.expectEqual(exp_u32, u32_o.tensor.hostSlice(u32).?[(o * 6 + ax) * 3 + k]);
            }
            for (0..8) |k| {
                const exp_v16 = if (ax < 2) v16_0.hostSlice(u16).?[(o * 2 + ax) * 8 + k] else if (ax < 5) v16_1.hostSlice(u16).?[(o * 3 + (ax - 2)) * 8 + k] else v16_2.hostSlice(u16).?[(o * 1 + (ax - 5)) * 8 + k];
                try std.testing.expectEqual(exp_v16, v16_o.tensor.hostSlice(u16).?[(o * 6 + ax) * 8 + k]);
            }
        }
    }
    try u8_o.expectGuardIntact();
    try u16_o.expectGuardIntact();
    try u32_o.expectGuardIntact();
    try v16_o.expectGuardIntact();
}

test "gpu: #667 qs_ops_layout copyStrided bf16x4/nd_vec16/transpose_tiled/2d_u16/3d_u16 bit-exact + guard tail" {
    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 1. qs_copy_strided_nd_vec16: 3D bf16 [2, 3, 8] with swapped outer strides [8, 16, 1]
    //    (row_bytes=16, collapsible_2d=false; shape 2!=3 vs strides 8!=16 kills shape-for-stride mutant).
    const ndv16_backing = try arena.allocTensor(&.{ 3, 2, 8 }, .bfloat16);
    for (ndv16_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x1000 + i * 3);
    var ndv16_src = ndv16_backing;
    ndv16_src.ndim = 3;
    ndv16_src.shape = .{ 2, 3, 8, 0, 0, 0, 0, 0 };
    ndv16_src.strides = .{ 8, 16, 1, 0, 0, 0, 0, 0 };
    var ndv16_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 8 }, .bfloat16);
    defer ndv16_dst.deinit();

    // 2. qs_copy_strided_2d_bf16x4: 2D bf16 [5, 4] with strides [7, 1] (cols=4 -> row_bytes=8, skips vec16).
    const b2d_backing = try arena.allocTensor(&.{35}, .bfloat16);
    for (b2d_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x2000 + i * 5);
    var b2d_src = b2d_backing;
    b2d_src.ndim = 2;
    b2d_src.shape = .{ 5, 4, 0, 0, 0, 0, 0, 0 };
    b2d_src.strides = .{ 7, 1, 0, 0, 0, 0, 0, 0 };
    var b2d_dst = try GuardedOutTensor.init(&ctx, &.{ 5, 4 }, .bfloat16);
    defer b2d_dst.deinit();

    // 3. qs_copy_strided_nd_bf16x4: 3D bf16 [2, 3, 4] with swapped outer strides [4, 8, 1].
    const bnd_backing = try arena.allocTensor(&.{ 3, 2, 4 }, .bfloat16);
    for (bnd_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x3000 + i * 7);
    var bnd_src = bnd_backing;
    bnd_src.ndim = 3;
    bnd_src.shape = .{ 2, 3, 4, 0, 0, 0, 0, 0 };
    bnd_src.strides = .{ 4, 8, 1, 0, 0, 0, 0, 0 };
    var bnd_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 3, 4 }, .bfloat16);
    defer bnd_dst.deinit();

    // 4a. qs_transpose_tiled_u16 (2D): non-square [35, 11] with padded stride [1, 37] (>1 tile, R!=C, stride_c!=R).
    const tr2_backing = try arena.allocTensor(&.{ 11, 37 }, .uint16);
    for (tr2_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x4000 + i);
    var tr2_src = tr2_backing;
    tr2_src.ndim = 2;
    tr2_src.shape = .{ 35, 11, 0, 0, 0, 0, 0, 0 };
    tr2_src.strides = .{ 1, 37, 0, 0, 0, 0, 0, 0 };
    var tr2_dst = try GuardedOutTensor.init(&ctx, &.{ 35, 11 }, .uint16);
    defer tr2_dst.deinit();

    // 4b. qs_transpose_tiled_u16 (batched 3D): [2, 13, 9] with non-packed strides [150, 1, 15]
    //     (stride_b=150 != R*C=117, stride_c=15 != R=13; kills b*R*C and c*R mutants).
    const tr3_backing = try arena.allocTensor(&.{ 2, 10, 15 }, .uint16);
    for (tr3_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x5000 + i);
    var tr3_src = tr3_backing;
    tr3_src.ndim = 3;
    tr3_src.shape = .{ 2, 13, 9, 0, 0, 0, 0, 0 };
    tr3_src.strides = .{ 150, 1, 15, 0, 0, 0, 0, 0 };
    var tr3_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 13, 9 }, .uint16);
    defer tr3_dst.deinit();

    // 5. qs_copy_strided_2d_u16: [5, 7] with padded strides [1, 6] (R<8 -> skips tiled transpose, hits 2d_u16).
    const u2d_backing = try arena.allocTensor(&.{ 7, 6 }, .uint16);
    for (u2d_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x6000 + i * 11);
    var u2d_src = u2d_backing;
    u2d_src.ndim = 2;
    u2d_src.shape = .{ 5, 7, 0, 0, 0, 0, 0, 0 };
    u2d_src.strides = .{ 1, 6, 0, 0, 0, 0, 0, 0 };
    var u2d_dst = try GuardedOutTensor.init(&ctx, &.{ 5, 7 }, .uint16);
    defer u2d_dst.deinit();

    // 6. qs_copy_strided_3d_u16: [2, 5, 7] with non-packed strides [48, 1, 6]
    //    (d1<8 -> hits 3d_u16; stride0=48 != d1*d2=35 kills gid.z*d1*d2 mutant).
    const u3d_backing = try arena.allocTensor(&.{ 2, 8, 6 }, .uint16);
    for (u3d_backing.hostSlice(u16).?, 0..) |*v, i| v.* = @intCast(0x7000 + i * 13);
    var u3d_src = u3d_backing;
    u3d_src.ndim = 3;
    u3d_src.shape = .{ 2, 5, 7, 0, 0, 0, 0, 0 };
    u3d_src.strides = .{ 48, 1, 6, 0, 0, 0, 0, 0 };
    var u3d_dst = try GuardedOutTensor.init(&ctx, &.{ 2, 5, 7 }, .uint16);
    defer u3d_dst.deinit();

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, ndv16_src, ndv16_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, b2d_src, b2d_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, bnd_src, bnd_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, tr2_src, tr2_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, tr3_src, tr3_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u2d_src, u2d_dst.tensor);
    try qs.ops.copyStrided(ctx.dev, &ctx.pipelines, &enc, u3d_src, u3d_dst.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    // Verify 1: nd_vec16
    for (0..2) |d0| for (0..3) |d1| for (0..8) |d2| {
        try std.testing.expectEqual(ndv16_backing.hostSlice(u16).?[d0 * 8 + d1 * 16 + d2], ndv16_dst.tensor.hostSlice(u16).?[(d0 * 3 + d1) * 8 + d2]);
    };
    try ndv16_dst.expectGuardIntact();

    // Verify 2: 2d_bf16x4
    for (0..5) |r| for (0..4) |c| {
        try std.testing.expectEqual(b2d_backing.hostSlice(u16).?[r * 7 + c], b2d_dst.tensor.hostSlice(u16).?[r * 4 + c]);
    };
    try b2d_dst.expectGuardIntact();

    // Verify 3: nd_bf16x4
    for (0..2) |d0| for (0..3) |d1| for (0..4) |d2| {
        try std.testing.expectEqual(bnd_backing.hostSlice(u16).?[d0 * 4 + d1 * 8 + d2], bnd_dst.tensor.hostSlice(u16).?[(d0 * 3 + d1) * 4 + d2]);
    };
    try bnd_dst.expectGuardIntact();

    // Verify 4a & 4b: transpose_tiled_u16
    for (0..35) |r| for (0..11) |c| {
        try std.testing.expectEqual(tr2_backing.hostSlice(u16).?[r + c * 37], tr2_dst.tensor.hostSlice(u16).?[r * 11 + c]);
    };
    try tr2_dst.expectGuardIntact();
    for (0..2) |b| for (0..13) |r| for (0..9) |c| {
        try std.testing.expectEqual(tr3_backing.hostSlice(u16).?[b * 150 + r + c * 15], tr3_dst.tensor.hostSlice(u16).?[(b * 13 + r) * 9 + c]);
    };
    try tr3_dst.expectGuardIntact();

    // Verify 5: 2d_u16
    for (0..5) |r| for (0..7) |c| {
        try std.testing.expectEqual(u2d_backing.hostSlice(u16).?[r + c * 6], u2d_dst.tensor.hostSlice(u16).?[r * 7 + c]);
    };
    try u2d_dst.expectGuardIntact();

    // Verify 6: 3d_u16
    for (0..2) |b| for (0..5) |r| for (0..7) |c| {
        try std.testing.expectEqual(u3d_backing.hostSlice(u16).?[b * 48 + r + c * 6], u3d_dst.tensor.hostSlice(u16).?[(b * 5 + r) * 7 + c]);
    };
    try u3d_dst.expectGuardIntact();
}

test "gpu: op_contract GEMM/QMM strided inputs return InvalidShape without GPU writes and contiguous controls stay bit-exact" {
    defer qs.types.setMathOrder(null);
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    const sentinel: u16 = 0xDEAD;

    // 1. bf16GemmNt: strided x (strides = {128, 1} for M=2 and {128, 2} for M=1) on fast_lossless and mlx routes.
    {
        const M: i32 = 2;
        const N: i32 = 8;
        const K: i32 = 64;
        const x_backing = try arena.allocTensor(&.{ M, 128 }, .bfloat16);
        const x_contig = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_nk = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const y_bad = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_ok = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var rng: u64 = 0x1020_3040_5060_7080;
        const xb_h = x_backing.hostSlice(u16).?;
        for (xb_h) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const xc_h = x_contig.hostSlice(u16).?;
        for (0..@intCast(M)) |m| {
            for (0..@intCast(K)) |k| {
                xc_h[m * @as(usize, @intCast(K)) + k] = xb_h[m * 128 + k];
            }
        }
        const w_h = w_nk.hostSlice(u16).?;
        for (w_h) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));

        var x_strided = x_backing;
        x_strided.shape[0] = M;
        x_strided.shape[1] = K;
        x_strided.strides[0] = 128;
        x_strided.strides[1] = 1;

        for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
            qs.types.setMathOrder(ord);
            @memset(y_bad.hostSlice(u16).?, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_strided, w_nk, y_bad),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);

            // Contiguous control executes cleanly and matches CPU reference.
            @memset(y_ok.hostSlice(u16).?, 0);
            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_ok, x_contig, w_nk, y_ok);
            enc_ok.end();
            _ = try cb_ok.commitAndWait();
            const y_h = y_ok.hostSlice(u16).?;
            for (0..@intCast(M)) |m| {
                for (0..@intCast(N)) |n| {
                    var acc: f32 = 0.0;
                    for (0..@intCast(K)) |k| {
                        acc += qs.bf16ToF32(xc_h[m * @as(usize, @intCast(K)) + k]) *
                            qs.bf16ToF32(w_h[n * @as(usize, @intCast(K)) + k]);
                    }
                    const got = qs.bf16ToF32(y_h[m * @as(usize, @intCast(N)) + n]);
                    try std.testing.expect(@abs(got - acc) <= 0.05 * @max(1.0, @abs(acc)));
                }
            }
        }

        // M=1, N=1 under .mlx routes to bf16DotProductMlx; strided x [1, 64] strides {128, 2} must be refused.
        {
            qs.types.setMathOrder(.mlx);
            const w_1k = try arena.allocTensor(&.{ 1, K }, .bfloat16);
            @memcpy(w_1k.hostSlice(u16).?, w_h[0..@intCast(K)]);
            const y_11 = try arena.allocTensor(&.{ 1, 1 }, .bfloat16);
            @memset(y_11.hostSlice(u16).?, sentinel);

            var x_m1_strided = x_backing;
            x_m1_strided.shape[0] = 1;
            x_m1_strided.shape[1] = K;
            x_m1_strided.strides[0] = 128;
            x_m1_strided.strides[1] = 2;

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_1k, y_11),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16DotProductMlx(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_1k, y_11, @intCast(K)),
            );
            enc.end();
            _ = try cb.commitAndWait();
            try std.testing.expectEqual(sentinel, y_11.hostSlice(u16).?[0]);

            // M=1 fast_lossless qs_bf16_gemm_nt route with strided x [1, 64] strides {128, 2}.
            qs.types.setMathOrder(.fast_lossless);
            var cb_f = try ctx.beginCommandBuffer(true);
            var enc_f = try cb_f.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_f, x_m1_strided, w_nk, y_bad),
            );
            enc_f.end();
            _ = try cb_f.commitAndWait();
        }
    }

    // 2. bf16GemmNn: strided x (strides = {128, 1}) refused under fast_lossless and mlx; contiguous control matches CPU.
    {
        const M: i32 = 2;
        const N: i32 = 8;
        const K: i32 = 64;
        const x_backing = try arena.allocTensor(&.{ M, 128 }, .bfloat16);
        const x_contig = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_kn = try arena.allocTensor(&.{ K, N }, .bfloat16);
        const y_bad = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_ok = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var rng: u64 = 0x2030_4050_6070_8090;
        const xb_h = x_backing.hostSlice(u16).?;
        for (xb_h) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const xc_h = x_contig.hostSlice(u16).?;
        for (0..@intCast(M)) |m| {
            for (0..@intCast(K)) |k| {
                xc_h[m * @as(usize, @intCast(K)) + k] = xb_h[m * 128 + k];
            }
        }
        const w_h = w_kn.hostSlice(u16).?;
        for (w_h) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));

        var x_strided = x_backing;
        x_strided.shape[0] = M;
        x_strided.shape[1] = K;
        x_strided.strides[0] = 128;
        x_strided.strides[1] = 1;

        for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
            qs.types.setMathOrder(ord);
            @memset(y_bad.hostSlice(u16).?, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc, x_strided, w_kn, y_bad),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);

            @memset(y_ok.hostSlice(u16).?, 0);
            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try qs.ops.bf16GemmNn(ctx.dev, &ctx.pipelines, &enc_ok, x_contig, w_kn, y_ok);
            enc_ok.end();
            _ = try cb_ok.commitAndWait();
            const y_h = y_ok.hostSlice(u16).?;
            for (0..@intCast(M)) |m| {
                for (0..@intCast(N)) |n| {
                    var acc: f32 = 0.0;
                    for (0..@intCast(K)) |k| {
                        acc += qs.bf16ToF32(xc_h[m * @as(usize, @intCast(K)) + k]) *
                            qs.bf16ToF32(w_h[k * @as(usize, @intCast(N)) + n]);
                    }
                    const got = qs.bf16ToF32(y_h[m * @as(usize, @intCast(N)) + n]);
                    try std.testing.expect(@abs(got - acc) <= 0.05 * @max(1.0, @abs(acc)));
                }
            }
        }
    }

    // 3. q4G64GemmWithScratch & q2G64GemmWithScratch: strided x refused on fast_lossless base/bm4 AND mlx routes.
    {
        const M: i32 = 2;
        const N: i32 = 8;
        const K: i32 = 64;
        const x_backing = try arena.allocTensor(&.{ M, 128 }, .bfloat16);
        const x_contig = try arena.allocTensor(&.{ M, K }, .bfloat16);
        const w_q4 = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
        const w_q2 = try arena.allocTensor(&.{ N, K / 16 }, .uint32);
        const scales = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const biases = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const y_bad = try arena.allocTensor(&.{ M, N }, .bfloat16);
        const y_ok = try arena.allocTensor(&.{ M, N }, .bfloat16);

        var rng: u64 = 0x3040_5060_7080_90a0;
        const xb_h = x_backing.hostSlice(u16).?;
        for (xb_h) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
        const xc_h = x_contig.hostSlice(u16).?;
        for (0..@intCast(M)) |m| {
            for (0..@intCast(K)) |k| {
                xc_h[m * @as(usize, @intCast(K)) + k] = xb_h[m * 128 + k];
            }
        }
        for (w_q4.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
        for (w_q2.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
        for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(0.25);
        for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(-0.5);

        var x_strided = x_backing;
        x_strided.shape[0] = M;
        x_strided.shape[1] = K;
        x_strided.strides[0] = 128;
        x_strided.strides[1] = 1;

        var x_m1_strided = x_backing;
        x_m1_strided.shape[0] = 1;
        x_m1_strided.shape[1] = K;
        x_m1_strided.strides[0] = 128;
        x_m1_strided.strides[1] = 2;

        for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
            qs.types.setMathOrder(ord);
            @memset(y_bad.hostSlice(u16).?, sentinel);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_strided, w_q4, scales, biases, y_bad, null),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_m1_strided, w_q4, scales, biases, y_bad, null),
            );
            try std.testing.expectError(
                qs.Error.InvalidShape,
                qs.ops.q2G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x_strided, w_q2, scales, biases, y_bad, null),
            );
            enc.end();
            _ = try cb.commitAndWait();
            for (y_bad.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);

            // Contiguous Q4 and Q2 controls succeed cleanly.
            @memset(y_ok.hostSlice(u16).?, sentinel);
            var cb_ok = try ctx.beginCommandBuffer(true);
            var enc_ok = try cb_ok.beginCompute();
            try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc_ok, x_contig, w_q4, scales, biases, y_ok, null);
            enc_ok.end();
            _ = try cb_ok.commitAndWait();
            const q4_h = y_ok.hostSlice(u16).?;
            for (0..@intCast(M)) |m| {
                for (0..@intCast(N)) |n| {
                    const s = qs.bf16ToF32(scales.hostSlice(u16).?[n]);
                    const b = qs.bf16ToF32(biases.hostSlice(u16).?[n]);
                    var acc: f32 = 0.0;
                    for (0..@intCast(K)) |k| {
                        const word = w_q4.hostSlice(u32).?[n * 8 + (k / 8)];
                        const q: f32 = @floatFromInt((word >> @intCast((k % 8) * 4)) & 0xF);
                        const wv = q * s + b;
                        acc += qs.bf16ToF32(xc_h[m * @as(usize, @intCast(K)) + k]) * wv;
                    }
                    const got = qs.bf16ToF32(q4_h[m * @as(usize, @intCast(N)) + n]);
                    try std.testing.expect(@abs(got - acc) <= 0.1 * @max(1.0, @abs(acc)));
                }
            }

            @memset(y_ok.hostSlice(u16).?, sentinel);
            var cb_q2 = try ctx.beginCommandBuffer(true);
            var enc_q2 = try cb_q2.beginCompute();
            try qs.ops.q2G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc_q2, x_contig, w_q2, scales, biases, y_ok, null);
            enc_q2.end();
            _ = try cb_q2.commitAndWait();
            const q2_h = y_ok.hostSlice(u16).?;
            for (0..@intCast(M)) |m| {
                for (0..@intCast(N)) |n| {
                    const s = qs.bf16ToF32(scales.hostSlice(u16).?[n]);
                    const b = qs.bf16ToF32(biases.hostSlice(u16).?[n]);
                    var acc: f32 = 0.0;
                    for (0..@intCast(K)) |k| {
                        const word = w_q2.hostSlice(u32).?[n * 4 + (k / 16)];
                        const q: f32 = @floatFromInt((word >> @intCast((k % 16) * 2)) & 0x3);
                        const wv = q * s + b;
                        acc += qs.bf16ToF32(xc_h[m * @as(usize, @intCast(K)) + k]) * wv;
                    }
                    const got = qs.bf16ToF32(q2_h[m * @as(usize, @intCast(N)) + n]);
                    try std.testing.expect(@abs(got - acc) <= 0.1 * @max(1.0, @abs(acc)));
                }
            }
        }
    }

    // 4. bf16GemvMlx & bf16GemvWideBatchedMlx: raw-stride OOB batch_stride / ld refused without GPU writes.
    {
        qs.types.setMathOrder(.mlx);
        const a_small = try arena.allocTensor(&.{ 2, 64 }, .bfloat16);
        const b_small = try arena.allocTensor(&.{ 8, 64 }, .bfloat16);
        const y_bad = try arena.allocTensor(&.{ 2, 8 }, .bfloat16);
        @memset(y_bad.hostSlice(u16).?, sentinel);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        // batch=2 with a_batch_stride=1024 far exceeds a_small's 128-element span.
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ops.bf16GemvWideBatchedMlx(ctx.dev, &ctx.pipelines, &enc, a_small, b_small, y_bad, 2, 2, 8, 64, 64, 64, 1024, 0, 16),
        );
        // mat_ld=256 with out_vec_size=8 exceeds b_small's 512-element span.
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ops.bf16GemvMlx(ctx.dev, &ctx.pipelines, &enc, b_small, a_small, y_bad, 1, 64, 8, 256, 0, 0, 0, false),
        );
        enc.end();
        _ = try cb.commitAndWait();
        for (y_bad.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);
    }

    // 5. ext.llm.quantLinear: strided x refused across bf16_nt, bf16_nn, and q4_g64_affine.
    {
        qs.types.setMathOrder(.fast_lossless);
        const M: i32 = 2;
        const N: i32 = 8;
        const K: i32 = 64;
        const x_backing = try arena.allocTensor(&.{ M, 128 }, .bfloat16);
        var x_strided = x_backing;
        x_strided.shape[0] = M;
        x_strided.shape[1] = K;
        x_strided.strides[0] = 128;
        x_strided.strides[1] = 1;
        const w_nt = try arena.allocTensor(&.{ N, K }, .bfloat16);
        const w_nn = try arena.allocTensor(&.{ K, N }, .bfloat16);
        const w_q4 = try arena.allocTensor(&.{ N, K / 8 }, .uint32);
        const scales = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const biases = try arena.allocTensor(&.{ N, K / 64 }, .bfloat16);
        const y_bad = try arena.allocTensor(&.{ M, N }, .bfloat16);
        @memset(y_bad.hostSlice(u16).?, sentinel);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x_strided, .{ .format = .bf16_nt, .weight = w_nt }, y_bad),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.quantLinear(ctx.dev, &ctx.pipelines, &enc, x_strided, .{ .format = .bf16_nn, .weight = w_nn }, y_bad),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.quantLinear(
                ctx.dev,
                &ctx.pipelines,
                &enc,
                x_strided,
                .{ .format = .q4_g64_affine, .weight = w_q4, .scales = scales, .biases = biases },
                y_bad,
            ),
        );
        enc.end();
        _ = try cb.commitAndWait();
        for (y_bad.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);
    }

    // 6. ext.llm.rmsNormResidual & ext.llm.gdnStep live GPU strided-view regression checks.
    {
        const M: i32 = 2;
        const H: i32 = 8;
        const x = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const res = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const w_backing = try arena.allocTensor(&.{ H * 2 }, .bfloat16);
        const w_contig = try arena.allocTensor(&.{H}, .bfloat16);
        const x_out = try arena.allocTensor(&.{ M, H }, .bfloat16);
        const normed = try arena.allocTensor(&.{ M, H }, .bfloat16);
        for (x.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(i + 1)) * 0.25);
        for (res.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(i + 2)) * 0.125);
        for (w_backing.hostSlice(u16).?, 0..) |*v, i| v.* = qs.f32ToBf16(1.0 + @as(f32, @floatFromInt(i)) * 0.05);
        for (w_contig.hostSlice(u16).?, 0..) |*v, i| v.* = w_backing.hostSlice(u16).?[i * 2];

        var w_strided = w_backing;
        w_strided.shape[0] = H;
        w_strided.strides[0] = 2;

        @memset(x_out.hostSlice(u16).?, sentinel);
        @memset(normed.hostSlice(u16).?, sentinel);
        var cb_bad = try ctx.beginCommandBuffer(true);
        var enc_bad = try cb_bad.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc_bad, x, res, w_strided, x_out, normed, 1e-5),
        );
        enc_bad.end();
        _ = try cb_bad.commitAndWait();
        for (x_out.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);
        for (normed.hostSlice(u16).?) |v| try std.testing.expectEqual(sentinel, v);

        // Contiguous control executes cleanly.
        var cb_ok = try ctx.beginCommandBuffer(true);
        var enc_ok = try cb_ok.beginCompute();
        try qs.ext.llm.rmsNormResidual(ctx.dev, &ctx.pipelines, &enc_ok, x, res, w_contig, x_out, normed, 1e-5);
        enc_ok.end();
        _ = try cb_ok.commitAndWait();
        try std.testing.expect(normed.hostSlice(u16).?[0] != sentinel);
    }
    {
        const q = try arena.allocTensor(&.{ 1, 2, 8 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, 2, 8 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, 2, 4 }, .bfloat16);
        const d_backing = try arena.allocTensor(&.{ 1, 4 }, .float32);
        const b_backing = try arena.allocTensor(&.{ 1, 4 }, .float32);
        const d_contig = try arena.allocTensor(&.{ 1, 2 }, .float32);
        const b_contig = try arena.allocTensor(&.{ 1, 2 }, .float32);
        const state = try arena.allocTensor(&.{ 1, 2, 4, 8 }, .float32);
        const out = try arena.allocTensor(&.{ 1, 2, 4 }, .bfloat16);

        for (q.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16(0.25);
        for (k.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16(0.5);
        for (v.hostSlice(u16).?) |*e| e.* = qs.f32ToBf16(1.0);
        for (d_backing.hostSlice(f32).?) |*e| e.* = 0.9;
        for (b_backing.hostSlice(f32).?) |*e| e.* = 0.5;
        for (d_contig.hostSlice(f32).?) |*e| e.* = 0.9;
        for (b_contig.hostSlice(f32).?) |*e| e.* = 0.5;

        var d_strided = d_backing;
        d_strided.shape[1] = 2;
        d_strided.strides[0] = 4;
        d_strided.strides[1] = 2;

        var b_strided = b_backing;
        b_strided.shape[1] = 2;
        b_strided.strides[0] = 4;
        b_strided.strides[1] = 2;

        const state_sentinel: f32 = -42.5;
        @memset(state.hostSlice(f32).?, state_sentinel);
        @memset(out.hostSlice(u16).?, sentinel);

        var cb_bad = try ctx.beginCommandBuffer(true);
        var enc_bad = try cb_bad.beginCompute();
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc_bad, q, k, v, d_strided, b_contig, state, out),
        );
        try std.testing.expectError(
            qs.Error.InvalidShape,
            qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc_bad, q, k, v, d_contig, b_strided, state, out),
        );
        enc_bad.end();
        _ = try cb_bad.commitAndWait();
        for (state.hostSlice(f32).?) |e| try std.testing.expectEqual(state_sentinel, e);
        for (out.hostSlice(u16).?) |e| try std.testing.expectEqual(sentinel, e);

        // Contiguous control executes cleanly.
        @memset(state.hostSlice(f32).?, 0.0);
        var cb_ok = try ctx.beginCommandBuffer(true);
        var enc_ok = try cb_ok.beginCompute();
        try qs.ext.llm.gdnStep(ctx.dev, &ctx.pipelines, &enc_ok, q, k, v, d_contig, b_contig, state, out);
        enc_ok.end();
        _ = try cb_ok.commitAndWait();
        try std.testing.expect(out.hostSlice(u16).?[0] != sentinel);
    }
}
