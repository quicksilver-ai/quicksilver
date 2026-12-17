// SPDX-License-Identifier: Apache-2.0
//! Portable low-level GPU primitives for single-source `quickkernel` (`.zig`) kernels.
//!
//! Compiles directly via Zig 0.17.1 (LLVM 22) for:
//!   - NVIDIA CUDA (`nvptx64-cuda`, PTX 8.x/9.0)
//!   - AMD RDNA 4 (`amdgcn-amdhsa -mcpu gfx1201`, Wave32 AMDHSA v6 HSACO)
//!   - Host CPU (for unit tests and reference validation)
//! And is lowered from `std.zig.Ast` to Metal Shading Language (MSL 3.2 / 4.0) by `msl_emitter.zig`.

const builtin = @import("builtin");

pub const Bf16 = u16;

pub const is_nvptx = builtin.cpu.arch == .nvptx64 or builtin.cpu.arch == .nvptx;
pub const is_amdgcn = builtin.cpu.arch == .amdgcn;
pub const is_gpu = is_nvptx or is_amdgcn;

pub fn Global(comptime T: type) type {
    return if (is_gpu) [*]addrspace(.global) T else [*]T;
}

pub fn GlobalConst(comptime T: type) type {
    return if (is_gpu) [*]const addrspace(.global) T else [*]const T;
}

pub fn callConv() @TypeOf(@import("std").builtin.CallingConvention.c) {
    const std = @import("std");
    return if (is_gpu) std.builtin.CallingConvention.kernel else std.builtin.CallingConvention.c;
}

pub inline fn blockIdxX() u32 {
    return if (is_gpu) @workGroupId(0) else 0;
}

pub inline fn threadIdxX() u32 {
    return if (is_gpu) @workItemId(0) else 0;
}

pub inline fn blockDimX() u32 {
    return if (is_gpu) @workGroupSize(0) else 1;
}

pub inline fn warpSize() u32 {
    return 32;
}

pub inline fn laneId() u32 {
    return threadIdxX() & 31;
}

pub inline fn warpId() u32 {
    return threadIdxX() >> 5;
}

pub inline fn barrier() void {
    if (comptime is_nvptx) {
        asm volatile ("bar.sync 0;");
    } else if (comptime is_amdgcn) {
        asm volatile ("s_wait_dscnt 0x0\ns_barrier_signal -1\ns_barrier_wait -1");
    }
}

pub inline fn fma(a: f32, b: f32, c: f32) f32 {
    return @mulAdd(f32, a, b, c);
}

pub inline fn rsqrtPrecise(x: f32) f32 {
    @setFloatMode(.strict);
    return 1.0 / @sqrt(x);
}

pub inline fn bf16ToF32(bits: Bf16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// IEEE-754 round-to-nearest-even f32 -> bf16 with quiet-NaN preservation.
/// Bit-identical to `types.f32ToBf16` and `src/cuda/rmsnorm.cu:store`.
pub inline fn f32ToBf16(v: f32) Bf16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const rounding_bias: u32 = 0x7fff + ((bits >> 16) & 1);
    return @truncate((bits +% rounding_bias) >> 16);
}

/// Exact BF16 multiply: `bfloat16_t(float(a) * float(b))`, matching MSL `bfloat16_t * bfloat16_t`.
pub inline fn bf16Mul(a: Bf16, b: Bf16) Bf16 {
    @setFloatMode(.strict);
    return f32ToBf16(bf16ToF32(a) * bf16ToF32(b));
}

inline fn shflXorF32(val: f32, comptime mask: u32) f32 {
    if (comptime is_nvptx) {
        return asm ("shfl.sync.bfly.b32 %[ret], %[v], %[m], 0x1f, 0xffffffff;"
            : [ret] "=f" (-> f32),
            : [v] "f" (val), [m] "n" (mask),
        );
    } else if (comptime is_amdgcn) {
        const perm = switch (mask) {
            16 => "ipppp",
            8 => "pippp",
            4 => "ppipp",
            2 => "pppip",
            1 => "ppppi",
            else => @compileError("unsupported wave32 butterfly mask"),
        };
        return asm ("ds_swizzle_b32 %[ret], %[v] offset:swizzle(BITMASK_PERM, \"" ++ perm ++ "\")\ns_wait_dscnt 0x0"
            : [ret] "=v" (-> f32),
            : [v] "v" (val),
        );
    } else {
        return 0.0;
    }
}

/// Deterministic 32-lane warp/wavefront butterfly sum reduction (all 32 lanes receive the sum).
pub inline fn simdSum(val: f32) f32 {
    @setFloatMode(.strict);
    if (comptime !is_gpu) return val;
    var acc = val;
    acc = acc + shflXorF32(acc, 16);
    acc = acc + shflXorF32(acc, 8);
    acc = acc + shflXorF32(acc, 4);
    acc = acc + shflXorF32(acc, 2);
    acc = acc + shflXorF32(acc, 1);
    return acc;
}

/// Broadcast `val` from lane 0 to all 32 lanes in the warp/wavefront.
pub inline fn simdBroadcast0(val: f32) f32 {
    if (comptime is_nvptx) {
        return asm ("shfl.sync.idx.b32 %[ret], %[v], 0, 0x1f, 0xffffffff;"
            : [ret] "=f" (-> f32),
            : [v] "f" (val),
        );
    } else if (comptime is_amdgcn) {
        return asm ("ds_swizzle_b32 %[ret], %[v] offset:swizzle(BITMASK_PERM, \"00000\")\ns_wait_dscnt 0x0"
            : [ret] "=v" (-> f32),
            : [v] "v" (val),
        );
    } else {
        return val;
    }
}
