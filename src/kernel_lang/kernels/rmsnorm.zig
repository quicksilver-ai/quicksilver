// SPDX-License-Identifier: Apache-2.0
//! Single-source portable Weighted BF16 & F32 RMSNorm kernel (`quickkernel` Phase A Kernel 1).
//!
//! Compiles unchanged to:
//!   - NVIDIA CUDA PTX (`zig build-obj -target nvptx64-cuda -mcpu sm_86+ptx80`)
//!   - AMD RDNA 4 HSACO (`zig build-lib -dynamic -target amdgcn-amdhsa -mcpu gfx1201`)
//!   - Apple Metal MSL 3.2 (`msl_emitter.emitMsl`)
//!
//! ABI matches `QsRmsNormParams` (`src/metal/qs_ops.metal`) and `src/cuda/rmsnorm.cu` (16 bytes):
//!   Slot 0: x (input, `[rows, width]`)
//!   Slot 1: w (weight, `[width]`; aliases x when `weighted == 0`)
//!   Slot 2: y (output, `[rows, width]`)
//!   Slot 3: p (Params by value)
//!
//! Numeric contract (`.precise`):
//!   - Strict IEEE FP (no FMA contraction or reassociation).
//!   - BF16 weighted epilogue matches `src/rms_reference.zig:weighted` and
//!     `qs_rms_norm_mlx_bf16`: `w[h] * bf16(float(x[h]) * inv_rms)`.

const qk = @import("qk");

pub const Params = extern struct {
    rows: u32,
    width: u32,
    epsilon: f32,
    weighted: u32,
};

var shared_sums: [32]f32 addrspace(.shared) = undefined;
var shared_inv: [1]f32 addrspace(.shared) = undefined;

pub export fn qk_rms_norm_f32(
    x: qk.GlobalConst(f32),
    w: qk.GlobalConst(f32),
    y: qk.Global(f32),
    p: Params,
) callconv(qk.callConv()) void {
    @setFloatMode(.strict);
    const tgid: u32 = qk.blockIdxX();
    if (tgid >= p.rows) return;

    const tid: u32 = qk.threadIdxX();
    const lsize: u32 = qk.blockDimX();
    const lane: u32 = qk.laneId();
    const sgi: u32 = qk.warpId();
    const row_base: u64 = @as(u64, tgid) * @as(u64, p.width);

    var acc: f32 = 0.0;
    var i: u32 = tid;
    while (i < p.width) : (i += lsize) {
        const v: f32 = x[row_base + @as(u64, i)];
        acc = acc + v * v;
    }

    acc = qk.simdSum(acc);
    var inv_rms: f32 = 0.0;
    if (lsize <= 32) {
        inv_rms = qk.simdBroadcast0(qk.rsqrtPrecise(acc / @as(f32, @floatFromInt(p.width)) + p.epsilon));
    } else {
        if (sgi == 0) {
            shared_sums[lane] = 0.0;
        }
        qk.barrier();
        if (lane == 0) {
            shared_sums[sgi] = acc;
        }
        qk.barrier();
        if (sgi == 0) {
            const total: f32 = qk.simdSum(shared_sums[lane]);
            if (lane == 0) {
                shared_inv[0] = qk.rsqrtPrecise(total / @as(f32, @floatFromInt(p.width)) + p.epsilon);
            }
        }
        qk.barrier();
        inv_rms = shared_inv[0];
    }

    if (p.weighted != 0) {
        var j: u32 = tid;
        while (j < p.width) : (j += lsize) {
            y[row_base + @as(u64, j)] = x[row_base + @as(u64, j)] * inv_rms * w[j];
        }
    } else {
        var j: u32 = tid;
        while (j < p.width) : (j += lsize) {
            y[row_base + @as(u64, j)] = x[row_base + @as(u64, j)] * inv_rms;
        }
    }
}

pub export fn qk_rms_norm_bf16(
    x: qk.GlobalConst(qk.Bf16),
    w: qk.GlobalConst(qk.Bf16),
    y: qk.Global(qk.Bf16),
    p: Params,
) callconv(qk.callConv()) void {
    @setFloatMode(.strict);
    const tgid: u32 = qk.blockIdxX();
    if (tgid >= p.rows) return;

    const tid: u32 = qk.threadIdxX();
    const lsize: u32 = qk.blockDimX();
    const lane: u32 = qk.laneId();
    const sgi: u32 = qk.warpId();
    const row_base: u64 = @as(u64, tgid) * @as(u64, p.width);

    var acc: f32 = 0.0;
    var i: u32 = tid;
    while (i < p.width) : (i += lsize) {
        const v: f32 = qk.bf16ToF32(x[row_base + @as(u64, i)]);
        acc = acc + v * v;
    }

    acc = qk.simdSum(acc);
    var inv_rms: f32 = 0.0;
    if (lsize <= 32) {
        inv_rms = qk.simdBroadcast0(qk.rsqrtPrecise(acc / @as(f32, @floatFromInt(p.width)) + p.epsilon));
    } else {
        if (sgi == 0) {
            shared_sums[lane] = 0.0;
        }
        qk.barrier();
        if (lane == 0) {
            shared_sums[sgi] = acc;
        }
        qk.barrier();
        if (sgi == 0) {
            const total: f32 = qk.simdSum(shared_sums[lane]);
            if (lane == 0) {
                shared_inv[0] = qk.rsqrtPrecise(total / @as(f32, @floatFromInt(p.width)) + p.epsilon);
            }
        }
        qk.barrier();
        inv_rms = shared_inv[0];
    }

    if (p.weighted != 0) {
        var j: u32 = tid;
        while (j < p.width) : (j += lsize) {
            const scaled: qk.Bf16 = qk.f32ToBf16(qk.bf16ToF32(x[row_base + @as(u64, j)]) * inv_rms);
            y[row_base + @as(u64, j)] = qk.bf16Mul(w[j], scaled);
        }
    } else {
        var j: u32 = tid;
        while (j < p.width) : (j += lsize) {
            y[row_base + @as(u64, j)] = qk.f32ToBf16(qk.bf16ToF32(x[row_base + @as(u64, j)]) * inv_rms);
        }
    }
}
