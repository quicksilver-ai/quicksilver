//! GPU probes for the rounding-law caveat `float_laws_assumed` (Llvmlean.Lawful L1-L5,
//! fptrunc results in IsRes, and the FTZ ruling;
//! work/quicksilver-bees/small-classes/rounding-law/design.md).
//!
//! Every law is probed on operands that are OP RESULTS: a runtime constant from a device
//! buffer is applied to each raw edge value first, so the operand has passed through an FP
//! instruction (and therefore through the GPU's flush-to-zero), never a raw load. Kernels
//! are compiled in the production precise math mode (`.precise` -> MTLMathModeSafe, the same
//! path as `-O2 -fmetal-math-mode=safe`).
//!
//! NaN outputs are printed with their payload bits as data for `nan_propagation_not_covered`
//! and checked to be NaN, never required to match a payload.
//!
//! Test ids are the text between "gpu: " and " —" (ASCII only), the key caveats.json and
//! the caveat-test runner use.

const std = @import("std");
const qs = @import("quicksilver");

const law_probe_msl =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void qs_law_f32(device const uint* in [[buffer(0)]], device const float* rt [[buffer(1)]], device uint* out [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    \\    float v = as_type<float>(in[tid]);
    \\    float one = rt[0];
    \\    float zero = rt[1];
    \\    float x = v * one;
    \\    out[tid * 4 + 0] = as_type<uint>(x);
    \\    out[tid * 4 + 1] = as_type<uint>(x * one);
    \\    out[tid * 4 + 2] = as_type<uint>(fma(zero, zero, x));
    \\    out[tid * 4 + 3] = as_type<uint>(x + zero);
    \\}
    \\kernel void qs_law_f32_m(device const uint* in [[buffer(0)]], device const float* rt [[buffer(1)]], device uint* out [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    \\    float v = as_type<float>(in[tid]);
    \\    float one = rt[0];
    \\    float x = v * one;
    \\    out[tid] = as_type<uint>(one * x);
    \\}
    \\kernel void qs_law_bf16(device const ushort* in [[buffer(0)]], device const float* rt [[buffer(1)]], device ushort* out [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    \\    bfloat v = as_type<bfloat>(in[tid]);
    \\    bfloat one = bfloat(rt[0]);
    \\    bfloat zero = bfloat(rt[1]);
    \\    bfloat x = v * one;
    \\    out[tid * 3 + 0] = as_type<ushort>(x);
    \\    out[tid * 3 + 1] = as_type<ushort>(x * one);
    \\    out[tid * 3 + 2] = as_type<ushort>(x + zero);
    \\}
    \\kernel void qs_law_bf16_m(device const ushort* in [[buffer(0)]], device const float* rt [[buffer(1)]], device ushort* out [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    \\    bfloat v = as_type<bfloat>(in[tid]);
    \\    bfloat one = bfloat(rt[0]);
    \\    bfloat x = v * one;
    \\    out[tid] = as_type<ushort>(one * x);
    \\}
    \\kernel void qs_law_fptrunc(device const uint* in [[buffer(0)]], device ushort* out [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    \\    float v = as_type<float>(in[tid]);
    \\    out[tid] = as_type<ushort>(bfloat(v));
    \\}
    \\kernel void qs_law_bf16_l1f(device const ushort* in [[buffer(0)]], device const float* rt [[buffer(1)]], device ushort* out [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    \\    bfloat v = as_type<bfloat>(in[tid]);
    \\    bfloat one = bfloat(rt[0]);
    \\    out[tid] = as_type<ushort>(v * one);
    \\}
    \\kernel void qs_law_bf16_l1m(device const ushort* in [[buffer(0)]], device const float* rt [[buffer(1)]], device ushort* out [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    \\    bfloat v = as_type<bfloat>(in[tid]);
    \\    bfloat one = bfloat(rt[0]);
    \\    out[tid] = as_type<ushort>(one * v);
    \\}
    \\kernel void qs_law_sum(device const uint* vals [[buffer(0)]], device const uint* ks [[buffer(1)]], device const uint* masks [[buffer(2)]], device const uint* inact [[buffer(3)]], device const float* rt [[buffer(4)]], device uint* out [[buffer(5)]], device uint* sink [[buffer(6)]], uint casei [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    \\    uint mask = masks[casei];
    \\    uint k = ks[casei];
    \\    bool active = (mask & (1u << lane)) != 0u;
    \\    float a = as_type<float>(vals[casei]) * rt[0];
    \\    float z = as_type<float>(inact[casei]) * rt[0];
    \\    float term = active ? ((lane == k) ? a : 0.0f) : z;
    \\    if (!active) {
    \\        sink[casei * 32 + lane] = as_type<uint>(term);
    \\        return;
    \\    }
    \\    float s = simd_sum(term);
    \\    if (lane == k) {
    \\        out[casei * 2 + 0] = as_type<uint>(a);
    \\        out[casei * 2 + 1] = as_type<uint>(s);
    \\    }
    \\}
    \\kernel void qs_law_bcast(device const uint* in [[buffer(0)]], device const uint* masks [[buffer(1)]], device const uint* ks [[buffer(2)]], device uint* out [[buffer(3)]], uint casei [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    \\    uint mask = masks[casei];
    \\    if ((mask & (1u << lane)) == 0u) return;
    \\    float v = as_type<float>(in[lane]);
    \\    uint k = ks[casei];
    \\    float r = simd_broadcast(v, ushort(k));
    \\    out[casei * 32 + lane] = as_type<uint>(r);
    \\}
    \\kernel void qs_law_ftz(device const uint* a_in [[buffer(0)]], device const uint* b_in [[buffer(1)]], device const uint* c_in [[buffer(2)]], device uint* out [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    \\    float a = as_type<float>(a_in[tid]);
    \\    float b = as_type<float>(b_in[tid]);
    \\    float c = as_type<float>(c_in[tid]);
    \\    out[tid * 5 + 0] = as_type<uint>(a + b);
    \\    out[tid * 5 + 1] = as_type<uint>(a - b);
    \\    out[tid * 5 + 2] = as_type<uint>(a * b);
    \\    out[tid * 5 + 3] = as_type<uint>(a / b);
    \\    out[tid * 5 + 4] = as_type<uint>(fma(a, b, c));
    \\}
    \\kernel void qs_law_ftz_sum(device const uint* v0 [[buffer(0)]], device const uint* v1 [[buffer(1)]], device uint* out [[buffer(2)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    \\    float a = (lane == 0u) ? as_type<float>(v0[tg]) : ((lane == 1u) ? as_type<float>(v1[tg]) : 0.0f);
    \\    float s = simd_sum(a);
    \\    if (lane == 0u) out[tg] = as_type<uint>(s);
    \\}
    \\kernel void qs_law_rsqrt(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    \\    float r = metal::precise::rsqrt(as_type<float>(in[tid]));
    \\    out[tid] = as_type<uint>(r);
    \\}
;

fn isNanF32(bits: u32) bool {
    return (bits & 0x7fff_ffff) > 0x7f80_0000;
}

fn isNanBf16(bits: u16) bool {
    return (bits & 0x7fff) > 0x7f80;
}

fn isZeroF32(bits: u32) bool {
    return (bits & 0x7fff_ffff) == 0;
}

fn isSubnormalF32(bits: u32) bool {
    const mag = bits & 0x7fff_ffff;
    return mag != 0 and mag < 0x0080_0000;
}

fn isSubnormalBf16(bits: u16) bool {
    const mag = bits & 0x7fff;
    return mag != 0 and mag < 0x0080;
}

/// IEEE round-to-nearest-even f32 -> bf16 of a f32 bit pattern outside the subnormal range
/// (normal, ±0 or ±inf).
fn bf16FromF32Rne(bits: u32) u16 {
    const lsb = (bits >> 16) & 1;
    return @intCast((bits + 0x7fff + lsb) >> 16);
}

// Edge values: +-0, the subnormal neighbours, +-max finite, +-inf, a qNaN and an sNaN with
// payloads, and a few ordinary values.
const edge_f32 = [_]u32{
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x0080_0000, // +min normal (2^-126)
    0x8080_0000, // -min normal
    0x0080_0001, // +min normal + 1 ulp
    0x8080_0001, // -min normal - 1 ulp
    0x007f_ffff, // +max subnormal (raw load, pushed through an op below)
    0x807f_ffff, // -max subnormal
    0x7f7f_ffff, // +max finite
    0xff7f_ffff, // -max finite
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0001, // qNaN with payload
    0x7f80_0001, // sNaN with payload
    0x3f80_0000, // 1.0
    0xbf80_0000, // -1.0
    0x4049_0fdb, // pi
    0xc020_0000, // -2.5
};

const edge_bf16 = [_]u16{
    0x0000, // +0
    0x8000, // -0
    0x0080, // +min normal
    0x8080, // -min normal
    0x0081, // +min normal + 1 ulp
    0x8081, // -min normal - 1 ulp
    0x007f, // +max subnormal (raw load)
    0x807f, // -max subnormal
    0x7f7f, // +max finite
    0xff7f, // -max finite
    0x7f80, // +inf
    0xff80, // -inf
    0x7fc1, // qNaN with payload
    0x7f81, // sNaN with payload
    0x3f80, // 1.0
    0xbf80, // -1.0
    0x4040, // 3.0
    0xc020, // -2.5
};

test "gpu: caveat:float_law_l1_l2_l3 — mul-one (both orders), fma-zero, add-zero on f32 and bf16 op results" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    var pipe_f32 = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_f32", .precise);
    defer pipe_f32.deinit();
    var pipe_f32_m = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_f32_m", .precise);
    defer pipe_f32_m.deinit();
    var pipe_bf16 = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_bf16", .precise);
    defer pipe_bf16.deinit();
    var pipe_bf16_m = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_bf16_m", .precise);
    defer pipe_bf16_m.deinit();

    // f32: x = v * one (one from a device buffer, so FMUL executes and FTZ applies); then
    // x * one (L1 forward), fma(zero, zero, x) (L2), x + zero (L3), with runtime zero. The
    // mirrored order 1.0 * x (L1 mirrored) runs in its own kernel so the compiler cannot CSE
    // it with x * one.
    {
        const n = edge_f32.len;
        const inp = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .uint32);
        const rt = try arena.allocTensor(&.{2}, .float32);
        const out = try arena.allocTensor(&.{@as(i32, @intCast(n * 4))}, .uint32);
        const out_m = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .uint32);
        @memcpy(inp.hostSlice(u32).?, &edge_f32);
        rt.hostSlice(f32).?[0] = 1.0;
        rt.hostSlice(f32).?[1] = 0.0;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pipe_f32);
        try enc.setTensorReadOnly(inp, 0);
        try enc.setTensorReadOnly(rt, 1);
        try enc.setTensor(out, 2);
        try enc.dispatchThreads(.{ @intCast(n), 1, 1 }, .{ 32, 1, 1 });
        enc.setPipeline(pipe_f32_m);
        try enc.setTensorReadOnly(inp, 0);
        try enc.setTensorReadOnly(rt, 1);
        try enc.setTensor(out_m, 2);
        try enc.dispatchThreads(.{ @intCast(n), 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o = out.hostSlice(u32).?;
        const om = out_m.hostSlice(u32).?;
        for (0..n) |i| {
            const v = edge_f32[i];
            const x = o[i * 4 + 0];
            const l1 = o[i * 4 + 1];
            const l1m = om[i];
            const l2 = o[i * 4 + 2];
            const l3 = o[i * 4 + 3];
            if (isNanF32(v)) {
                std.debug.print("law f32 NaN v=0x{x:0>8} x=0x{x:0>8} l1=0x{x:0>8} l1m=0x{x:0>8} l2=0x{x:0>8} l3=0x{x:0>8}\n", .{ v, x, l1, l1m, l2, l3 });
                try std.testing.expect(isNanF32(x));
                try std.testing.expect(isNanF32(l1));
                try std.testing.expect(isNanF32(l1m));
                try std.testing.expect(isNanF32(l2));
                try std.testing.expect(isNanF32(l3));
            } else {
                // Witness: v * one reproduces a normal (or zero/inf) v; a raw subnormal
                // load is flushed (the L1 negative control below).
                if (isSubnormalF32(v)) {
                    try std.testing.expect(isZeroF32(x));
                } else {
                    try std.testing.expectEqual(v, x);
                }
                try std.testing.expectEqual(x, l1); // L1: x * 1 = x
                try std.testing.expectEqual(x, l1m); // L1: 1 * x = x
                if (x == 0x8000_0000) {
                    // a = -0 is outside NonNeg: +0 + -0 rounds to +0; L2/L3 may return +0.
                    try std.testing.expect(isZeroF32(l2));
                    try std.testing.expect(isZeroF32(l3));
                } else {
                    try std.testing.expectEqual(x, l2); // L2: fma(+0, +0, a) = a
                    try std.testing.expectEqual(x, l3); // L3: a + (+0) = a
                }
            }
        }
        // L1 negative control: a RAW subnormal load pushed through v * one is flushed to
        // signed zero (not to the input), so L1 does not hold for raw loads. This is the
        // FTZ fact the op-result restriction relies on.
        for (edge_f32[6..8], 0..) |v, j| {
            const x = o[(6 + j) * 4 + 0];
            const xm = om[6 + j];
            std.debug.print("law f32 raw subnormal v=0x{x:0>8} -> v*one 0x{x:0>8}, (v*one)*one 0x{x:0>8}\n", .{ v, x, xm });
            try std.testing.expect(isZeroF32(x));
            try std.testing.expect(isZeroF32(xm));
        }
    }

    // bf16: the ops the bf16 kernel uses (fmul, fadd). L2 (fma-zero) is f32 in the kernel's
    // own arithmetic (fmuladd.f32), probed above.
    {
        arena.reset();
        const n = edge_bf16.len;
        const inp = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .bfloat16);
        const rt = try arena.allocTensor(&.{2}, .float32);
        const out = try arena.allocTensor(&.{@as(i32, @intCast(n * 3))}, .bfloat16);
        const out_m = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .bfloat16);
        @memcpy(inp.hostSlice(u16).?, &edge_bf16);
        rt.hostSlice(f32).?[0] = 1.0;
        rt.hostSlice(f32).?[1] = 0.0;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pipe_bf16);
        try enc.setTensorReadOnly(inp, 0);
        try enc.setTensorReadOnly(rt, 1);
        try enc.setTensor(out, 2);
        try enc.dispatchThreads(.{ @intCast(n), 1, 1 }, .{ 32, 1, 1 });
        enc.setPipeline(pipe_bf16_m);
        try enc.setTensorReadOnly(inp, 0);
        try enc.setTensorReadOnly(rt, 1);
        try enc.setTensor(out_m, 2);
        try enc.dispatchThreads(.{ @intCast(n), 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o = out.hostSlice(u16).?;
        const om = out_m.hostSlice(u16).?;
        for (0..n) |i| {
            const v = edge_bf16[i];
            const x = o[i * 3 + 0];
            const l1 = o[i * 3 + 1];
            const l1m = om[i];
            const l3 = o[i * 3 + 2];
            if (isNanBf16(v)) {
                std.debug.print("law bf16 NaN v=0x{x:0>4} x=0x{x:0>4} l1=0x{x:0>4} l1m=0x{x:0>4} l3=0x{x:0>4}\n", .{ v, x, l1, l1m, l3 });
                try std.testing.expect(isNanBf16(x));
                try std.testing.expect(isNanBf16(l1));
                try std.testing.expect(isNanBf16(l1m));
                try std.testing.expect(isNanBf16(l3));
            } else {
                if (isSubnormalBf16(v)) {
                    try std.testing.expect((x & 0x7fff) == 0);
                } else {
                    try std.testing.expectEqual(v, x);
                }
                try std.testing.expectEqual(x, l1);
                try std.testing.expectEqual(x, l1m);
                if (x == 0x8000) {
                    try std.testing.expect((l3 & 0x7fff) == 0);
                } else {
                    try std.testing.expectEqual(x, l3);
                }
            }
        }
        // bf16 raw subnormal negative control.
        for (edge_bf16[6..8], 0..) |v, j| {
            const x = o[(6 + j) * 3 + 0];
            const xm = om[6 + j];
            std.debug.print("law bf16 raw subnormal v=0x{x:0>4} -> v*one 0x{x:0>4}, (v*one)*one 0x{x:0>4}\n", .{ v, x, xm });
            try std.testing.expect((x & 0x7fff) == 0);
            try std.testing.expect((xm & 0x7fff) == 0);
        }
    }
}

test "gpu: caveat:float_law_l1_fptrunc_bf16 — fptrunc into the bf16 subnormal range flushes, bf16 times one is exact" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    var pipe_fptrunc = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_fptrunc", .precise);
    defer pipe_fptrunc.deinit();
    var pipe_l1f = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_bf16_l1f", .precise);
    defer pipe_l1f.deinit();
    var pipe_l1m = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_bf16_l1m", .precise);
    defer pipe_l1m.deinit();

    // (a) fptrunc float -> bfloat. Rows cover:
    //   - the bottom of the bf16 subnormal range: 0x00010000 (1 bf16 ulp), 0x00008001 (just
    //     above the half-ulp midpoint, IEEE rounds up to 0x0001), 0x00018000 (1.5 ulp tie,
    //     IEEE rounds to even 0x0002), 0x00030000 (3 ulp), and their negatives;
    //   - the middle/top: 0x00200000, 0x00400000, 0x007f0000 (bf16 0x007f), 0x007f7fff (just
    //     under the midpoint, IEEE rounds to 0x007f), 0x007f8000 (tie, IEEE rounds to even
    //     0x0080), 0x007fbfff and 0x007fc000 (both above the midpoint, IEEE rounds to the
    //     normal 0x0080), 0x007fffff (top; IEEE rounds to the normal 0x0080) and their
    //     negatives;
    //   - normal controls: 0x00800000 -> 0x0080, 0x00800001 -> 0x0080, 0x00808000 -> 0x0080,
    //     0x00808001 -> 0x0081, 0x3f800000 -> 0x3f80, 0xbf800000 -> 0xbf80, ±0 -> ±0.
    // Every result must be ±0 or a normal bf16, never a subnormal bf16; a zero result keeps
    // the input's sign; a normal control has its exact bits.
    const fbits = [_]u32{
        0x0000_0001, // min f32 subnormal (IEEE -> bf16 +0)
        0x8000_0001,
        0x0000_0040,
        0x0001_0000, // 1 bf16 ulp (IEEE -> 0x0001 subnormal)
        0x8001_0000,
        0x0000_8001, // just over the half-ulp midpoint (IEEE -> 0x0001)
        0x8000_8001,
        0x0001_8000, // 1.5 ulp tie (IEEE -> even 0x0002)
        0x8001_8000,
        0x0003_0000, // 3 ulp (IEEE -> 0x0003)
        0x8003_0000,
        0x0020_0000, // 32 ulp (IEEE -> bf16 0x0020)
        0x8020_0000,
        0x0040_0000, // 64 ulp (IEEE -> bf16 0x0040)
        0x8040_0000,
        0x007f_0000, // bf16 0x007f exactly
        0x807f_0000,
        0x007f_7fff, // just under the midpoint 0x007f8000 (IEEE -> 0x007f subnormal)
        0x807f_7fff,
        0x007f_8000, // midpoint 0x007f/0x0080 (tie, IEEE -> even 0x0080)
        0x807f_8000,
        0x007f_bfff, // above the midpoint (IEEE -> normal 0x0080)
        0x807f_bfff,
        0x007f_c000, // above the midpoint (IEEE -> normal 0x0080)
        0x807f_c000,
        0x007f_ffff, // max f32 subnormal (IEEE -> normal 0x0080)
        0x807f_ffff,
        0x0080_0000, // min normal f32 -> bf16 0x0080
        0x0080_0001, // -> bf16 0x0080
        0x0080_8000, // midpoint 0x0080/0x0081, even -> 0x0080
        0x0080_8001, // -> bf16 0x0081
        0x3f80_0000, // 1.0 -> 0x3f80
        0xbf80_0000, // -1.0 -> 0xbf80
        0x0000_0000, // +0
        0x8000_0000, // -0
    };
    {
        const n = fbits.len;
        const inp = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .uint32);
        const out = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .bfloat16);
        @memcpy(inp.hostSlice(u32).?, &fbits);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pipe_fptrunc);
        try enc.setTensorReadOnly(inp, 0);
        try enc.setTensor(out, 1);
        try enc.dispatchThreads(.{ @intCast(n), 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const o = out.hostSlice(u16).?;
        for (0..n) |i| {
            const v = fbits[i];
            const got = o[i];
            std.debug.print("fptrunc row {d}: f32=0x{x:0>8} -> bf16=0x{x:0>4} (IEEE 0x{x:0>4})\n", .{ i, v, got, bf16FromF32Rne(v) });
            try std.testing.expect(!isSubnormalBf16(got)); // never a subnormal bf16
            if (isSubnormalF32(v)) {
                // Subnormal f32 input: the device returns signed zero (input sign kept); a
                // normal result is allowed only where IEEE rounds to a normal bf16.
                if ((got & 0x7fff) == 0) {
                    try std.testing.expectEqual(got & 0x8000, (v >> 16) & 0x8000);
                } else {
                    try std.testing.expectEqual(bf16FromF32Rne(v), got);
                    try std.testing.expect(!isSubnormalBf16(bf16FromF32Rne(v)));
                }
            } else {
                // Normal controls and ±0: exact bits.
                try std.testing.expectEqual(bf16FromF32Rne(v), got);
            }
        }
        // Explicit normal controls named in the probe's contract (row indices into fbits).
        try std.testing.expectEqual(@as(u16, 0x0080), o[27]); // 0x00800000
        try std.testing.expectEqual(@as(u16, 0x0081), o[30]); // 0x00808001
        try std.testing.expectEqual(@as(u16, 0x3f80), o[31]); // 1.0
        try std.testing.expectEqual(@as(u16, 0xbf80), o[32]); // -1.0
    }

    // (b) Native bf16 fmul by runtime one (from a f32 buffer), both orders, in two separate
    // kernels (so the compiler cannot CSE one order with the other), on every non-subnormal
    // bf16 edge value: x * 1.0 and 1.0 * x return x bit for bit. NaN is checked as NaN with
    // its payload reported; subnormal inputs must flush to signed zero.
    {
        arena.reset();
        const n = edge_bf16.len;
        const inp = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .bfloat16);
        const rt = try arena.allocTensor(&.{1}, .float32);
        const out_f = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .bfloat16);
        const out_m = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .bfloat16);
        @memcpy(inp.hostSlice(u16).?, &edge_bf16);
        rt.hostSlice(f32).?[0] = 1.0;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        enc.setPipeline(pipe_l1f);
        try enc.setTensorReadOnly(inp, 0);
        try enc.setTensorReadOnly(rt, 1);
        try enc.setTensor(out_f, 2);
        try enc.dispatchThreads(.{ @intCast(n), 1, 1 }, .{ 32, 1, 1 });
        enc.setPipeline(pipe_l1m);
        try enc.setTensorReadOnly(inp, 0);
        try enc.setTensorReadOnly(rt, 1);
        try enc.setTensor(out_m, 2);
        try enc.dispatchThreads(.{ @intCast(n), 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const of = out_f.hostSlice(u16).?;
        const om = out_m.hostSlice(u16).?;
        for (0..n) |i| {
            const v = edge_bf16[i];
            const fwd = of[i];
            const mir = om[i];
            std.debug.print("bf16 l1 row {d}: v=0x{x:0>4} v*one=0x{x:0>4} one*v=0x{x:0>4}\n", .{ i, v, fwd, mir });
            if (isSubnormalBf16(v)) {
                // raw subnormal load: FTZ applies before/at the multiply
                try std.testing.expect((fwd & 0x7fff) == 0);
                try std.testing.expect((mir & 0x7fff) == 0);
            } else if (isNanBf16(v)) {
                try std.testing.expect(isNanBf16(fwd));
                try std.testing.expect(isNanBf16(mir));
            } else {
                try std.testing.expectEqual(v, fwd);
                try std.testing.expectEqual(v, mir);
            }
        }
    }
}

test "gpu: caveat:float_law_l4_simd_sum_one — simd_sum with one nonzero active lane" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    var pipe = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_sum", .precise);
    defer pipe.deinit();

    // Active-lane masks: all 32, halves, bytes, nibble, pair, single lane, odd lanes, even lanes.
    const masks = [_]u32{
        0xffff_ffff, 0x0000_ffff, 0xffff_0000, 0x0000_00ff, 0x0000_000f,
        0x0000_0003, 0x0000_0001, 0xaaaa_aaaa, 0x5555_5555,
    };
    // Candidate values for the one nonzero lane: +0-or-positive op results (pushed through a
    // fmul by runtime one), plus NaN payloads reported as data.
    const vals = [_]u32{
        0x0080_0000, // +min normal
        0x0080_0001, // +min normal + 1 ulp
        0x3f80_0000, // 1.0
        0x4000_0000, // 2.0
        0x7f7f_ffff, // +max finite
        0x7f80_0000, // +inf
        0x0000_0000, // +0
        0x7fc0_0001, // qNaN payload
        0x7f80_0001, // sNaN payload
    };
    const al = std.testing.allocator;
    var ks_list: std.ArrayListUnmanaged(u32) = .empty;
    defer ks_list.deinit(al);
    var mask_list: std.ArrayListUnmanaged(u32) = .empty;
    defer mask_list.deinit(al);
    var val_list: std.ArrayListUnmanaged(u32) = .empty;
    defer val_list.deinit(al);
    for (masks) |mask| {
        for (0..32) |k| {
            if ((mask & (@as(u32, 1) << @intCast(k))) == 0) continue;
            for (vals) |val| {
                try ks_list.append(al, @intCast(k));
                try mask_list.append(al, mask);
                try val_list.append(al, val);
            }
        }
    }
    const ncases = ks_list.items.len;

    const ks_t = try arena.allocTensor(&.{@as(i32, @intCast(ncases))}, .uint32);
    const masks_t = try arena.allocTensor(&.{@as(i32, @intCast(ncases))}, .uint32);
    const vals_t = try arena.allocTensor(&.{@as(i32, @intCast(ncases))}, .uint32);
    const inact_t = try arena.allocTensor(&.{@as(i32, @intCast(ncases))}, .uint32);
    const rt = try arena.allocTensor(&.{1}, .float32);
    const out = try arena.allocTensor(&.{@as(i32, @intCast(ncases * 2))}, .uint32);
    const sink = try arena.allocTensor(&.{@as(i32, @intCast(ncases * 32))}, .uint32);
    @memcpy(ks_t.hostSlice(u32).?, ks_list.items);
    @memcpy(masks_t.hostSlice(u32).?, mask_list.items);
    @memcpy(vals_t.hostSlice(u32).?, val_list.items);
    // Inactive lanes compute a NONZERO term (2.0, via runtime one) in the same expression
    // every lane runs, store it to `sink`, and leave before simd_sum(term): the sum
    // must exclude them by divergent control flow, not by their value.
    const inactive_val: u32 = 0x4000_0000;
    @memset(inact_t.hostSlice(u32).?, inactive_val);
    @memset(sink.hostSlice(u32).?, 0);
    rt.hostSlice(f32).?[0] = 1.0;

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    enc.setPipeline(pipe);
    try enc.setTensorReadOnly(vals_t, 0);
    try enc.setTensorReadOnly(ks_t, 1);
    try enc.setTensorReadOnly(masks_t, 2);
    try enc.setTensorReadOnly(inact_t, 3);
    try enc.setTensorReadOnly(rt, 4);
    try enc.setTensor(out, 5);
    try enc.setTensor(sink, 6);
    try enc.dispatchThreadgroups(.{ @intCast(ncases), 1, 1 }, .{ 32, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    const o = out.hostSlice(u32).?;
    const sk = sink.hostSlice(u32).?;
    var prev_mask: u32 = 0;
    for (0..ncases) |i| {
        const mask = mask_list.items[i];
        const k = ks_list.items[i];
        const v = val_list.items[i];
        const a = o[i * 2 + 0];
        const s = o[i * 2 + 1];
        if (isNanF32(v)) {
            if (mask != prev_mask) {
                std.debug.print("law L4 NaN mask=0x{x:0>8} lane={d} v=0x{x:0>8} a=0x{x:0>8} sum=0x{x:0>8}\n", .{ mask, k, v, a, s });
            }
            try std.testing.expect(isNanF32(a));
            try std.testing.expect(isNanF32(s));
        } else {
            try std.testing.expectEqual(v, a); // witness: a = v * one reproduces v
            try std.testing.expectEqual(a, s);
        }
        // Exclusion from simd_sum is by control flow: the inactive lanes return before
        // simd_sum(term), so their nonzero term only reaches sink.
        for (0..32) |lane| {
            if ((mask & (@as(u32, 1) << @intCast(lane))) == 0) {
                try std.testing.expectEqual(inactive_val, sk[i * 32 + lane]);
            } else {
                try std.testing.expectEqual(@as(u32, 0), sk[i * 32 + lane]);
            }
        }
        prev_mask = mask;
    }
}

test "gpu: caveat:float_law_l5_broadcast — simd_broadcast from every active lane" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    var pipe = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_bcast", .precise);
    defer pipe.deinit();

    var row: [32]u32 = undefined;
    for (0..32) |i| {
        if (i < edge_f32.len) {
            row[i] = edge_f32[i];
        } else {
            // Distinct deterministic finite magnitudes, alternating signs.
            const body = (@as(u32, @intCast((i * 37 + 11) & 0x7f)) << 16) | @as(u32, @intCast((i * 53 + 5) & 0xffff));
            row[i] = if (i % 2 == 0) 0x3f00_0000 | body else 0xbf00_0000 | body;
        }
    }

    // Masks: full simdgroup, halves, a byte, a nibble, the lowest and highest lanes together,
    // odd lanes and even lanes. For each mask and each active lane k, simd_broadcast from k
    // on the active lanes returns lane k's value.
    const masks = [_]u32{
        0xffff_ffff, 0x0000_ffff, 0xffff_0000, 0x0000_00ff,
        0x0000_000f, 0x8000_0001, 0xaaaa_aaaa, 0x5555_5555,
    };
    const al = std.testing.allocator;
    var mask_list: std.ArrayListUnmanaged(u32) = .empty;
    defer mask_list.deinit(al);
    var ks_list: std.ArrayListUnmanaged(u32) = .empty;
    defer ks_list.deinit(al);
    for (masks) |mask| {
        for (0..32) |k| {
            if ((mask & (@as(u32, 1) << @intCast(k))) == 0) continue;
            try mask_list.append(al, mask);
            try ks_list.append(al, @intCast(k));
        }
    }
    const ncases = ks_list.items.len;

    const inp = try arena.allocTensor(&.{32}, .uint32);
    const masks_t = try arena.allocTensor(&.{@as(i32, @intCast(ncases))}, .uint32);
    const ks_t = try arena.allocTensor(&.{@as(i32, @intCast(ncases))}, .uint32);
    const out = try arena.allocTensor(&.{@as(i32, @intCast(ncases * 32))}, .uint32);
    @memcpy(inp.hostSlice(u32).?, &row);
    @memcpy(masks_t.hostSlice(u32).?, mask_list.items);
    @memcpy(ks_t.hostSlice(u32).?, ks_list.items);
    @memset(out.hostSlice(u32).?, 0);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    enc.setPipeline(pipe);
    try enc.setTensorReadOnly(inp, 0);
    try enc.setTensorReadOnly(masks_t, 1);
    try enc.setTensorReadOnly(ks_t, 2);
    try enc.setTensor(out, 3);
    try enc.dispatchThreadgroups(.{ @intCast(ncases), 1, 1 }, .{ 32, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    const o = out.hostSlice(u32).?;
    for (0..ncases) |i| {
        const mask = mask_list.items[i];
        const k = ks_list.items[i];
        const want = row[k];
        for (0..32) |lane| {
            if ((mask & (@as(u32, 1) << @intCast(lane))) == 0) {
                try std.testing.expectEqual(@as(u32, 0), o[i * 32 + lane]);
                continue;
            }
            const got = o[i * 32 + lane];
            if (isNanF32(want)) {
                try std.testing.expect(isNanF32(got));
                if (lane == k) {
                    std.debug.print("law L5 NaN mask=0x{x:0>8} lane={d} in=0x{x:0>8} out=0x{x:0>8}\n", .{ mask, k, want, got });
                }
            } else {
                try std.testing.expectEqual(want, got);
            }
        }
    }
}

test "gpu: caveat:float_ftz_subnormal_results — arithmetic ops return +-0 for subnormal results" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(1024 * 1024);
    defer arena.deinit();

    var pipe = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_ftz", .precise);
    defer pipe.deinit();
    var pipe_sum = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_ftz_sum", .precise);
    defer pipe_sum.deinit();
    var pipe_rsqrt = try ctx.dev.compileKernel(.msl, law_probe_msl, "qs_law_rsqrt", .precise);
    defer pipe_rsqrt.deinit();

    // Each op gets rows whose exact IEEE f32 result is a nonzero subnormal, fed with OPERANDS
    // that are themselves normal (a subnormal input is flushed to zero before the op, so it
    // cannot produce a subnormal result). The op is asserted only on its own rows; all values
    // are also printed for the record.
    //
    //   fadd: 0x00800001 + 0x80800000 = +2^-149; 0x80800001 + 0x00800000 = -2^-149;
    //         0x00800003 + 0x80800000 = +3*2^-149; 0x80800003 + 0x00800000 = -3*2^-149.
    //   fsub: 0x00800001 - 0x00800000 = +2^-149; 0x80800001 - 0x80800000 = -2^-149;
    //         0x00800003 - 0x00800000 = +3*2^-149; 0x80800003 - 0x80800000 = -3*2^-149.
    //   fmul: min_normal * 0.5 = 2^-127 (+ and -); 0x00c00000 * 0.5 = 0x00600000 (+ and -).
    //   fdiv: 0x00c00000 / 2 = 0x00600000 (+ and -); min_normal / 2 = 0x00400000 (+ and -).
    //   fma:  fma(1+2^-23, min_normal, -min_normal) = +2^-149;
    //         fma(-(1+2^-23), min_normal, +min_normal) = -2^-149;
    //         fma(min_normal, 0.5, 0) = 2^-127; fma(-min_normal, 0.5, 0) = -2^-127.
    const A = [_]u32{
        // fadd rows 0..3
        0x0080_0001, 0x8080_0001, 0x0080_0003, 0x8080_0003,
        // fsub rows 4..7
        0x0080_0001, 0x8080_0001, 0x0080_0003, 0x8080_0003,
        // fmul rows 8..11
        0x0080_0000, 0x8080_0000, 0x00c0_0000, 0x80c0_0000,
        // fdiv rows 12..15
        0x00c0_0000, 0x80c0_0000, 0x0080_0000, 0x8080_0000,
        // fma rows 16..19
        0x3f80_0001, 0xbf80_0001, 0x0080_0000, 0x8080_0000,
    };
    const B = [_]u32{
        0x8080_0000, 0x0080_0000, 0x8080_0000, 0x0080_0000,
        0x0080_0000, 0x8080_0000, 0x0080_0000, 0x8080_0000,
        0x3f00_0000, 0x3f00_0000, 0x3f00_0000, 0x3f00_0000,
        0x4000_0000, 0x4000_0000, 0x4000_0000, 0x4000_0000,
        0x0080_0000, 0x0080_0000, 0x3f00_0000, 0x3f00_0000,
    };
    const C = [_]u32{
        0,           0,           0,           0,
        0,           0,           0,           0,
        0,           0,           0,           0,
        0,           0,           0,           0,
        0x8080_0000, 0x0080_0000, 0x0000_0000, 0x0000_0000,
    };
    const n = A.len;
    const a_t = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .uint32);
    const b_t = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .uint32);
    const c_t = try arena.allocTensor(&.{@as(i32, @intCast(n))}, .uint32);
    const out = try arena.allocTensor(&.{@as(i32, @intCast(n * 5))}, .uint32);
    @memcpy(a_t.hostSlice(u32).?, &A);
    @memcpy(b_t.hostSlice(u32).?, &B);
    @memcpy(c_t.hostSlice(u32).?, &C);

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    enc.setPipeline(pipe);
    try enc.setTensorReadOnly(a_t, 0);
    try enc.setTensorReadOnly(b_t, 1);
    try enc.setTensorReadOnly(c_t, 2);
    try enc.setTensor(out, 3);
    try enc.dispatchThreads(.{ @intCast(n), 1, 1 }, .{ 32, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    const o = out.hostSlice(u32).?;
    for (0..n) |i| {
        std.debug.print("ftz row {d}: a+b=0x{x:0>8} a-b=0x{x:0>8} a*b=0x{x:0>8} a/b=0x{x:0>8} fma=0x{x:0>8}\n", .{ i, o[i * 5 + 0], o[i * 5 + 1], o[i * 5 + 2], o[i * 5 + 3], o[i * 5 + 4] });
    }
    // fadd rows 0..3 (column 0).
    for (0..4) |i| try std.testing.expect(isZeroF32(o[i * 5 + 0]));
    // fsub rows 4..7 (column 1).
    for (4..8) |i| try std.testing.expect(isZeroF32(o[i * 5 + 1]));
    // fmul rows 8..11 (column 2).
    for (8..12) |i| try std.testing.expect(isZeroF32(o[i * 5 + 2]));
    // fdiv rows 12..15 (column 3).
    for (12..16) |i| try std.testing.expect(isZeroF32(o[i * 5 + 3]));
    // fma rows 16..19 (column 4).
    for (16..20) |i| try std.testing.expect(isZeroF32(o[i * 5 + 4]));
    // The sign of the flushed zero: the odd-indexed rows of each pair have a negative exact
    // result, so a flushed zero returns 0x80000000 there. Record it; the laws only require that
    // the result is zero, since no law consumes a subnormal result and the flushed sign was
    // checked in the subnormal study (multiply-style ops keep the exact sign).
    std.debug.print("ftz sign record: fadd(+)=0x{x:0>8} fadd(-)=0x{x:0>8} fmul(+)=0x{x:0>8} fmul(-)=0x{x:0>8} fdiv(+)=0x{x:0>8} fdiv(-)=0x{x:0>8} fma(+)=0x{x:0>8} fma(-)=0x{x:0>8}\n", .{
        o[0 * 5 + 0],  o[1 * 5 + 0],  o[8 * 5 + 2],  o[9 * 5 + 2],
        o[12 * 5 + 3], o[13 * 5 + 3], o[16 * 5 + 4], o[17 * 5 + 4],
    });

    // simd_sum: lane 0 holds 0x00800001, lane 1 holds -0x00800000, rest +0. With 0x00800000
    // as the msb the pairwise order (1, -1, 0, ...) cancels to +2^-149 at the first pair, then
    // the remaining partial sums stay +2^-149: the exact result is subnormal. All inputs are
    // normal.
    {
        arena.reset();
        const v0 = try arena.allocTensor(&.{1}, .uint32);
        const v1 = try arena.allocTensor(&.{1}, .uint32);
        const sout = try arena.allocTensor(&.{1}, .uint32);
        v0.hostSlice(u32).?[0] = 0x0080_0001;
        v1.hostSlice(u32).?[0] = 0x8080_0000;
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        enc2.setPipeline(pipe_sum);
        try enc2.setTensorReadOnly(v0, 0);
        try enc2.setTensorReadOnly(v1, 1);
        try enc2.setTensor(sout, 2);
        try enc2.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc2.end();
        _ = try cb2.commitAndWait();
        const s = sout.hostSlice(u32).?[0];
        std.debug.print("ftz simd_sum(0x00800001, -0x00800000) = 0x{x:0>8}\n", .{s});
        try std.testing.expect(isZeroF32(s));
    }

    // rsqrt cannot produce a subnormal f32 result: for x in [2^-126, max finite],
    // rsqrt(x) is in [2^-64, 2^63], all normal. Probe the boundaries and +0 -> +inf.
    {
        arena.reset();
        const rin = try arena.allocTensor(&.{4}, .uint32);
        const rout = try arena.allocTensor(&.{4}, .uint32);
        rin.hostSlice(u32).?[0] = 0x0080_0000;
        rin.hostSlice(u32).?[1] = 0x7f7f_ffff;
        rin.hostSlice(u32).?[2] = 0x3f80_0000;
        rin.hostSlice(u32).?[3] = 0x0000_0000;
        var cb3 = try ctx.beginCommandBuffer(true);
        var enc3 = try cb3.beginCompute();
        enc3.setPipeline(pipe_rsqrt);
        try enc3.setTensorReadOnly(rin, 0);
        try enc3.setTensor(rout, 1);
        try enc3.dispatchThreads(.{ 4, 1, 1 }, .{ 32, 1, 1 });
        enc3.end();
        _ = try cb3.commitAndWait();
        const r = rout.hostSlice(u32).?;
        for (0..4) |i| {
            std.debug.print("ftz rsqrt in=0x{x:0>8} out=0x{x:0>8}\n", .{ rin.hostSlice(u32).?[i], r[i] });
            const exp = (r[i] >> 23) & 0xff;
            try std.testing.expect(exp != 0); // never subnormal (inf has exp 0xff)
        }
    }
}
