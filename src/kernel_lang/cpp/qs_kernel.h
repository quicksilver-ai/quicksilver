// SPDX-License-Identifier: Apache-2.0
// Quicksilver Portable C++ Kernel Header (Metal MSL 3.2/4.0, CUDA/NVPTX, AMD RDNA 4/HIP).
//
// Single-file C++14-compatible kernel dialect:
//   - Metal: compiled directly via MSL (`MTLMathModeSafe` for `.precise`)
//   - CUDA:  compiled via `clang -x cuda --cuda-device-only` or `zig c++ -target nvptx64-cuda`
//   - RDNA4: compiled via `clang -x hip --offload-arch=gfx1201 --cuda-device-only`
#ifndef QS_KERNEL_H
#define QS_KERNEL_H

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_math>
using namespace metal;

typedef bfloat qs_bf16;
typedef uint qs_u32;
typedef unsigned long qs_u64;

#define QS_FUNC static inline
#define QS_KERNEL extern "C" kernel void
#define QS_GLOBAL(T) device T*
#define QS_GLOBAL_CONST(T) const device T*
#define QS_PARAM(T, name, slot) constant T& name [[buffer(slot)]]
#define QS_BUF_IN(T, name, slot) const device T* name [[buffer(slot)]]
#define QS_BUF_OUT(T, name, slot) device T* name [[buffer(slot)]]
#define QS_METAL_ATTRS \
    , uint qs_tgid [[threadgroup_position_in_grid]] \
    , uint qs_tid [[thread_index_in_threadgroup]] \
    , uint qs_lsize [[threads_per_threadgroup]] \
    , uint qs_lane [[thread_index_in_simdgroup]] \
    , uint qs_sgi [[simdgroup_index_in_threadgroup]]
#define QS_SHARED(T, name, N) threadgroup T name[N]

#define QS_BLOCK_IDX_X() (qs_tgid)
#define QS_THREAD_IDX_X() (qs_tid)
#define QS_BLOCK_DIM_X() (qs_lsize)
#define QS_LANE_ID() (qs_lane)
#define QS_WARP_ID() (qs_sgi)
#define QS_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)
#define QS_SIMD_SUM(v) simd_sum(v)
#define QS_SIMD_BROADCAST0(v) simd_broadcast((v), 0u)

QS_FUNC float qs_bf16_to_f32(qs_bf16 v) { return float(v); }
QS_FUNC qs_bf16 qs_f32_to_bf16(float v) { return bfloat(v); }
QS_FUNC qs_bf16 qs_bf16_mul(qs_bf16 a, qs_bf16 b) { return a * b; }
QS_FUNC float qs_rsqrt_precise(float x) { return metal::precise::rsqrt(x); }
QS_FUNC float qs_fma(float a, float b, float c) { return metal::fma(a, b, c); }

#else // CUDA (NVPTX) or AMD RDNA 4 (AMDGCN / HIP)

typedef unsigned short qs_bf16;
typedef unsigned int qs_u32;
typedef unsigned long long qs_u64;

#define QS_METAL_ATTRS
#define QS_BUF_IN(T, name, slot) const T* name
#define QS_BUF_OUT(T, name, slot) T* name
#define QS_PARAM(T, name, slot) T name

#if defined(__NVPTX__)
#define QS_FUNC static inline
#define QS_KERNEL extern "C" __attribute__((nvptx_kernel)) void
#define QS_SHARED(T, name, N) static __attribute__((address_space(3))) T name[N]
#define QS_BLOCK_IDX_X() ((qs_u32)__nvvm_read_ptx_sreg_ctaid_x())
#define QS_THREAD_IDX_X() ((qs_u32)__nvvm_read_ptx_sreg_tid_x())
#define QS_BLOCK_DIM_X() ((qs_u32)__nvvm_read_ptx_sreg_ntid_x())
#define QS_LANE_ID() (QS_THREAD_IDX_X() & 31u)
#define QS_WARP_ID() (QS_THREAD_IDX_X() >> 5u)
#define QS_BARRIER() asm volatile("bar.sync 0;" ::: "memory")

QS_FUNC float qs_shfl_xor(float v, int mask) {
    float ret;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(ret) : "f"(v), "r"(mask));
    return ret;
}
QS_FUNC float qs_simd_sum(float v) {
    v = v + qs_shfl_xor(v, 16);
    v = v + qs_shfl_xor(v, 8);
    v = v + qs_shfl_xor(v, 4);
    v = v + qs_shfl_xor(v, 2);
    v = v + qs_shfl_xor(v, 1);
    return v;
}
QS_FUNC float qs_simd_broadcast0(float v) {
    float ret;
    asm("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;" : "=f"(ret) : "f"(v));
    return ret;
}
#define QS_SIMD_SUM(v) qs_simd_sum(v)
#define QS_SIMD_BROADCAST0(v) qs_simd_broadcast0(v)

#elif defined(__AMDGCN__)
#define QS_FUNC static inline
#define QS_KERNEL extern "C" __attribute__((amdgpu_kernel)) void
#define QS_SHARED(T, name, N) static __attribute__((address_space(3))) T name[N]
#define QS_BLOCK_IDX_X() ((qs_u32)__builtin_amdgcn_workgroup_id_x())
#define QS_THREAD_IDX_X() ((qs_u32)__builtin_amdgcn_workitem_id_x())
#define QS_BLOCK_DIM_X() ((qs_u32)__builtin_amdgcn_workgroup_size_x())
#define QS_LANE_ID() (QS_THREAD_IDX_X() & 31u)
#define QS_WARP_ID() (QS_THREAD_IDX_X() >> 5u)
#define QS_BARRIER() asm volatile("s_wait_dscnt 0x0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory")

QS_FUNC float qs_simd_sum(float v) {
    float t;
    asm("ds_swizzle_b32 %0, %1 offset:swizzle(BITMASK_PERM, \"ipppp\")\ns_wait_dscnt 0x0" : "=v"(t) : "v"(v));
    v = v + t;
    asm("ds_swizzle_b32 %0, %1 offset:swizzle(BITMASK_PERM, \"pippp\")\ns_wait_dscnt 0x0" : "=v"(t) : "v"(v));
    v = v + t;
    asm("ds_swizzle_b32 %0, %1 offset:swizzle(BITMASK_PERM, \"ppipp\")\ns_wait_dscnt 0x0" : "=v"(t) : "v"(v));
    v = v + t;
    asm("ds_swizzle_b32 %0, %1 offset:swizzle(BITMASK_PERM, \"pppip\")\ns_wait_dscnt 0x0" : "=v"(t) : "v"(v));
    v = v + t;
    asm("ds_swizzle_b32 %0, %1 offset:swizzle(BITMASK_PERM, \"ppppi\")\ns_wait_dscnt 0x0" : "=v"(t) : "v"(v));
    v = v + t;
    return v;
}
QS_FUNC float qs_simd_broadcast0(float v) {
    float ret;
    asm("ds_swizzle_b32 %0, %1 offset:swizzle(BITMASK_PERM, \"00000\")\ns_wait_dscnt 0x0" : "=v"(ret) : "v"(v));
    return ret;
}
#define QS_SIMD_SUM(v) qs_simd_sum(v)
#define QS_SIMD_BROADCAST0(v) qs_simd_broadcast0(v)

#else
#error "Unsupported target for qs_kernel.h"
#endif

// Named boundary helpers for strict-FP LLVM IR extraction (`llvmlean` #215)
// when compiled with `-DQS_LLVMLEAN_EXPLICIT_OPS=1`; inlined at `-O2` for production.
#if defined(QS_LLVMLEAN_EXPLICIT_OPS)
extern "C" float __qs_bf16_round(float x);
extern "C" float __qs_rsqrt_precise(float x);
extern "C" float __qs_bf16_load(qs_bf16 bits);
extern "C" qs_bf16 __qs_bf16_store(float v);
QS_FUNC float qs_bf16_to_f32(qs_bf16 bits) { return __qs_bf16_load(bits); }
QS_FUNC qs_bf16 qs_f32_to_bf16(float v) { return __qs_bf16_store(__qs_bf16_round(v)); }
QS_FUNC qs_bf16 qs_bf16_mul(qs_bf16 a, qs_bf16 b) {
    return __qs_bf16_store(__qs_bf16_load(a) * __qs_bf16_load(b));
}
QS_FUNC float qs_rsqrt_precise(float x) { return __qs_rsqrt_precise(x); }
#else
QS_FUNC float qs_bf16_to_f32(qs_bf16 bits) {
    union { qs_u32 u; float f; } cvt;
    cvt.u = ((qs_u32)bits) << 16u;
    return cvt.f;
}
QS_FUNC qs_bf16 qs_f32_to_bf16(float v) {
    union { float f; qs_u32 u; } cvt;
    cvt.f = v;
    qs_u32 bits = cvt.u;
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (qs_bf16)((bits >> 16u) | 0x0040u);
    }
    qs_u32 bias = 0x7fffu + ((bits >> 16u) & 1u);
    return (qs_bf16)((bits + bias) >> 16u);
}
QS_FUNC qs_bf16 qs_bf16_mul(qs_bf16 a, qs_bf16 b) {
    return qs_f32_to_bf16(qs_bf16_to_f32(a) * qs_bf16_to_f32(b));
}
QS_FUNC float qs_rsqrt_precise(float x) { return 1.0f / __builtin_sqrtf(x); }
#endif
QS_FUNC float qs_fma(float a, float b, float c) { return __builtin_fmaf(a, b, c); }

#endif // __METAL_VERSION__
#endif // QS_KERNEL_H
