// SPDX-License-Identifier: Apache-2.0
// Quicksilver Portable C++14 Kernel Header (Metal MSL 3.2/4.0, CUDA NVRTC/Clang/NVPTX, AMD HIP Wave32/Wave64).
//
// Default kernel authoring and #223 fusion hook/loader header for Kernel Groups (#221).
// Metal, Clang CUDA, NVPTX, and AMD HIP (Wave32 & Wave64) compile unconditionally in CI;
// NVRTC compiles when `NVRTC_LIB` is present and reports `unverified` otherwise.
// Strictly C++14-compatible (zero RTTI, exceptions, virtuals, function pointers, or C++17 `if constexpr`).
//
// Precise-mode denormal contract:
//   - Bitwise conversions (`qs_bf16_to_f32`, `qs_f32_to_bf16_rne`, `qs_f16_to_f32`): exact IEEE-754
//     subnormal and NaN-payload preservation on ALL backends (Metal, CUDA, AMD HIP).
//   - FP32 ALU arithmetic (`+`, `*`, `/`, `sqrt`) on subnormals:
//       * CUDA (`--ftz=false`, `-fdenormal-fp-math=ieee`) & AMD HIP (`-fdenormal-fp-math=ieee`):
//         exact IEEE-754 FP32 subnormal arithmetic (no FTZ/DAZ).
//       * Apple Silicon Metal (`MTLMathModeSafe`): declared hardware FTZ/DAZ on FP32 ALU ops
//         (Metal Shading Language Spec §7.4: FP32 subnormal inputs and normal->subnormal underflows
//         flush to zero on Apple GPU FP32 ALUs even in `MTLMathModeSafe`; normal FP32/BF16 values
//         `|x| >= 2^-126` (`0x0080`) and `0.0` are IEEE-754 exact).
#ifndef QS_KERNEL_H
#define QS_KERNEL_H

#if defined(QS_FAST_MATH) && defined(QS_REQUIRE_PRECISE)
#error "QS_FAST_MATH is forbidden when QS_REQUIRE_PRECISE is set"
#endif

// Enforce precise FP semantics by default unless a fast-mode kernel explicitly defines QS_FAST_MATH.
// Per-group Safe-with-contraction policy (matching Stock MLX `MTLMathModeSafe`) injects
// `-DQS_FP_CONTRACT_ON=1` strictly from the host compile policy (`KernelBundle.math_mode = .mlx_safe`)
// and the AOT manifest (`backends.tsv` `mlx_safe`), keeping strict division and transcendentals.
// Kernel sources must never `#define QS_FP_CONTRACT_ON`.
#if !defined(QS_FAST_MATH) && !defined(QS_FP_CONTRACT_ON)
#pragma STDC FP_CONTRACT OFF
#if defined(__clang__) && !defined(__METAL_VERSION__)
#pragma clang fp contract(off)
#endif
#endif

// Fixed 32-lane logical sub-group for wave-width-independent precise reductions (Wave32 == Wave64).
#define QS_PRECISE_SUBGROUP_SIZE 32u
#define QS_MAX_WARPS_PER_BLOCK   32u

#define QS_STATIC_ASSERT(cond, msg) static_assert((cond), msg)

// Portable compile-time offsetof macro.
// GCC, Clang, Metal, and Clang CUDA/HIP provide __builtin_offsetof.
// NVIDIA NVRTC (__CUDACC_RTC__, freestanding EDG frontend without <cstddef>) does not
// define __builtin_offsetof; EDG's built-in __INTADDR__ evaluates member offsets as
// C++14 constant expressions valid inside QS_STATIC_ASSERT.
#if defined(__CUDACC_RTC__)
#define QS_OFFSETOF(T, member) ((unsigned long long)__INTADDR__(&(((const T*)0)->member)))
#else
#define QS_OFFSETOF(T, member) __builtin_offsetof(T, member)
#endif

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
#include <metal_math>
using namespace metal;

typedef unsigned char      qs_u8;
typedef signed char        qs_i8;
typedef unsigned short     qs_u16;
typedef short              qs_i16;
typedef uint               qs_u32;
typedef int                qs_i32;
typedef unsigned long      qs_u64;
typedef long               qs_i64;

#define QS_DEVICE          inline
#define QS_FORCEINLINE     __attribute__((always_inline))
#define QS_FUNC            static inline
#define QS_STATIC_CONSTEXPR static constexpr constant
#define QS_KERNEL          extern "C" kernel void
#define QS_GLOBAL_PTR(T)       device T*
#define QS_GLOBAL_CONST_PTR(T) const device T*
#define QS_CONST_PTR(T)        constant const T*
#define QS_CONST_REF(T)        const T
#define QS_PARAM_REF(T)        constant const T&
#define QS_SHARED_PTR(T)       threadgroup T*
#define QS_SHARED(T, name, N)  threadgroup T name[N]
#define QS_BUF_ATTR(idx)          [[buffer(idx)]]
#define QS_BUF_IN(T, name, slot)  const device T* name [[buffer(slot)]]
#define QS_BUF_OUT(T, name, slot) device T* name [[buffer(slot)]]
#define QS_BUF_CONST(T, name, slot)  constant const T* name [[buffer(slot)]]
#define QS_BUF_SHARED(T, name, slot) threadgroup T* name [[threadgroup(slot)]]
#define QS_PARAM(T, name, slot)   constant T& name [[buffer(slot)]]
#define QS_METAL_ATTRS \
    , uint3 qs_tgid3  [[threadgroup_position_in_grid]] \
    , uint3 qs_tid3   [[thread_position_in_threadgroup]] \
    , uint  qs_tflat  [[thread_index_in_threadgroup]] \
    , uint3 qs_lsize3 [[threads_per_threadgroup]] \
    , uint  qs_lane   [[thread_index_in_simdgroup]] \
    , uint  qs_sgi    [[simdgroup_index_in_threadgroup]]
#define QS_METAL_PASS_ATTRS , qs_tgid3, qs_tid3, qs_tflat, qs_lsize3, qs_lane, qs_sgi
// Minimal Metal system attributes for MatmulCore and minimal-attribute MapCore kernels
// (avoids reserving unused tid3/tflat/lsize3 registers in the AGX backend, keeping register
// pressure and binary size minimal).
#define QS_METAL_MIN_ATTRS \
    , uint3 qs_tgid3  [[threadgroup_position_in_grid]] \
    , uint  qs_lane   [[thread_index_in_simdgroup]] \
    , uint  qs_sgi    [[simdgroup_index_in_threadgroup]]
#define QS_METAL_MIN_PASS_ATTRS , qs_tgid3, qs_lane, qs_sgi
// Exact-attribute Metal parameter macros for verbatim-AIR portable kernels (empty on CUDA/HIP).
#define QS_METAL_GRID2_ATTRS \
    , uint2 qs_gid2 [[thread_position_in_grid]]
#define QS_METAL_GRID3_ATTRS \
    , uint3 qs_gid3 [[thread_position_in_grid]]
#define QS_METAL_TG1_TID_ATTRS \
    , uint qs_tg1 [[threadgroup_position_in_grid]] \
    , uint qs_tflat [[thread_index_in_threadgroup]]
#define QS_METAL_TG1_TID_LANE_SG_ATTRS \
    , uint qs_tg1 [[threadgroup_position_in_grid]] \
    , uint qs_tflat [[thread_index_in_threadgroup]] \
    , uint qs_lane [[thread_index_in_simdgroup]] \
    , uint qs_sgi [[simdgroup_index_in_threadgroup]]
#define QS_METAL_TG1_LANE_ATTRS \
    , uint qs_tg1 [[threadgroup_position_in_grid]] \
    , uint qs_lane [[thread_index_in_simdgroup]]
#define QS_METAL_TG2_LANE_ATTRS \
    , uint2 qs_tg2 [[threadgroup_position_in_grid]] \
    , uint qs_lane [[thread_index_in_simdgroup]]
#define QS_METAL_TG3_LANE_ATTRS \
    , uint3 qs_tg3 [[threadgroup_position_in_grid]] \
    , uint qs_lane [[thread_index_in_simdgroup]]

#define QS_HW_WARP_SIZE       32u
#define QS_BLOCK_IDX_X()      (qs_tgid3.x)
#define QS_BLOCK_IDX_Y()      (qs_tgid3.y)
#define QS_BLOCK_IDX_Z()      (qs_tgid3.z)
#define QS_THREAD_IDX_X()     (qs_tid3.x)
#define QS_THREAD_IDX_Y()     (qs_tid3.y)
#define QS_THREAD_IDX_FLAT()  (qs_tflat)
#define QS_BLOCK_DIM_X()      (qs_lsize3.x)
#define QS_BLOCK_DIM_Y()      (qs_lsize3.y)
#define QS_HW_LANE_ID()       (qs_lane)
#define QS_HW_WARP_ID()       (qs_sgi)
#define QS_GRID2_X()          (qs_gid2.x)
#define QS_GRID2_Y()          (qs_gid2.y)
#define QS_GRID3_X()          (qs_gid3.x)
#define QS_GRID3_Y()          (qs_gid3.y)
#define QS_GRID3_Z()          (qs_gid3.z)
#define QS_TG1_IDX()          (qs_tg1)
#define QS_TG2_X()            (qs_tg2.x)
#define QS_TG2_Y()            (qs_tg2.y)
#define QS_TG3_X()            (qs_tg3.x)
#define QS_TG3_Y()            (qs_tg3.y)
#define QS_TG3_Z()            (qs_tg3.z)

// Explicit memory fence & barrier scopes (true device-scope fence + workgroup barrier everywhere).
#define QS_FENCE_TG()    atomic_thread_fence(mem_flags::mem_threadgroup, memory_order_seq_cst, thread_scope_threadgroup)
#define QS_FENCE_DEV()   atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)
#define QS_BARRIER_TG()  threadgroup_barrier(mem_flags::mem_threadgroup)
#define QS_SIMD_BARRIER_TG() simdgroup_barrier(mem_flags::mem_threadgroup)
#define QS_BARRIER_DEV() do { \
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); \
} while (0)

#define QS_SHFL_XOR_F32(v, mask)   simd_shuffle_xor((v), (ushort)(mask))
#define QS_SHFL_DOWN_F32(v, delta) simd_shuffle_down((v), (ushort)(delta))
#define QS_SHFL_IDX_F32(v, lane)   simd_shuffle((v), (ushort)(lane))
#define QS_SHFL_XOR_U32(v, mask)   simd_shuffle_xor((v), (ushort)(mask))
#define QS_SHFL_DOWN_U32(v, delta) simd_shuffle_down((v), (ushort)(delta))
#define QS_SHFL_IDX_U32(v, lane)   simd_shuffle((v), (ushort)(lane))

QS_FUNC QS_FORCEINLINE qs_u32 qs_f32_to_bits(float x) { return as_type<qs_u32>(x); }
QS_FUNC QS_FORCEINLINE float  qs_bits_to_f32(qs_u32 b) { return as_type<float>(b); }
QS_FUNC QS_FORCEINLINE float  qs_fabs(float x) { return metal::fabs(x); }
QS_FUNC QS_FORCEINLINE float  qs_fmax(float a, float b) { return metal::fmax(a, b); }
QS_FUNC QS_FORCEINLINE bool   qs_isfinite(float x) { return metal::isfinite(x); }
QS_FUNC QS_FORCEINLINE float  qs_rint_rne(float x) { return metal::rint(x); }
QS_FUNC QS_FORCEINLINE float  qs_fma(float a, float b, float c) { return metal::fma(a, b, c); }
// Exact 1.0f / precise::sqrt(x) on Metal and non-Metal.
QS_FUNC QS_FORCEINLINE float  qs_sqrt_precise_f32(float x) { return metal::precise::sqrt(x); }
QS_FUNC QS_FORCEINLINE float  qs_rsqrt_precise(float x) { return 1.0f / metal::precise::sqrt(x); }
// Hardware precise reciprocal sqrt: metal::precise::rsqrt(x) on Metal (may differ by <=1 ULP from 1/sqrt(x)); falls back to 1.0f / sqrt(x) elsewhere.
QS_FUNC QS_FORCEINLINE float  qs_hw_precise_rsqrt_f32(float x) { return metal::precise::rsqrt(x); }
// Metal transcendentals: `metal::{rsqrt,exp,tanh,cos,sin}` follow compile math mode (precise under Safe);
// `metal::fast::exp` is explicitly fast. Non-Metal freestanding deletes transcendentals.
QS_FUNC QS_FORCEINLINE float  qs_rsqrt_f32(float x) { return metal::rsqrt(x); }
QS_FUNC QS_FORCEINLINE float  qs_exp_f32(float x) { return metal::exp(x); }
QS_FUNC QS_FORCEINLINE float  qs_exp_precise_f32(float x) { return metal::precise::exp(x); }
QS_FUNC QS_FORCEINLINE float  qs_log_f32(float x) { return metal::log(x); }
QS_FUNC QS_FORCEINLINE float  qs_log_precise_f32(float x) { return metal::precise::log(x); }
QS_FUNC QS_FORCEINLINE float  qs_exp2_f32(float x) { return metal::exp2(x); }
QS_FUNC QS_FORCEINLINE float  qs_fast_exp_f32(float x) { return metal::fast::exp(x); }
QS_FUNC QS_FORCEINLINE float  qs_tanh_f32(float x) { return metal::tanh(x); }
QS_FUNC QS_FORCEINLINE float  qs_clamp_f32(float x, float lo, float hi) { return metal::clamp(x, lo, hi); }
QS_FUNC QS_FORCEINLINE float  qs_max_f32(float a, float b) { return metal::max(a, b); }
QS_FUNC QS_FORCEINLINE float  qs_min_f32(float a, float b) { return metal::min(a, b); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_min_u32(qs_u32 a, qs_u32 b) { return metal::min(a, b); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_max_u32(qs_u32 a, qs_u32 b) { return metal::max(a, b); }
QS_FUNC QS_FORCEINLINE float  qs_cos_f32(float x) { return metal::cos(x); }
QS_FUNC QS_FORCEINLINE float  qs_sin_f32(float x) { return metal::sin(x); }
QS_FUNC QS_FORCEINLINE float  qs_exp2_precise_f32(float x) { return metal::precise::exp2(x); }
QS_FUNC QS_FORCEINLINE float  qs_log2_precise_f32(float x) { return metal::precise::log2(x); }
QS_FUNC QS_FORCEINLINE float  qs_cos_precise_f32(float x) { return metal::precise::cos(x); }
QS_FUNC QS_FORCEINLINE float  qs_sin_precise_f32(float x) { return metal::precise::sin(x); }
QS_FUNC QS_FORCEINLINE float  qs_sigmoid_f32(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
QS_FUNC QS_FORCEINLINE float  qs_silu_f32(float x) { return x / (1.0f + metal::precise::exp(-x)); }
QS_FUNC QS_FORCEINLINE float  qs_softplus_f32(float x) { return (x > 20.0f) ? x : metal::precise::log(1.0f + metal::precise::exp(x)); }
QS_FUNC QS_FORCEINLINE float  qs_simd_sum_fast(float v) { return metal::simd_sum(v); }
QS_FUNC QS_FORCEINLINE float  qs_simd_max_fast(float v) { return metal::simd_max(v); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_simd_min_u32_fast(qs_u32 v) { return metal::simd_min(v); }

QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_add_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(addr), val, memory_order_relaxed);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_or_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return atomic_fetch_or_explicit(reinterpret_cast<device atomic_uint*>(addr), val, memory_order_relaxed);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_max_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return atomic_fetch_max_explicit(reinterpret_cast<device atomic_uint*>(addr), val, memory_order_relaxed);
}

#else // CUDA (NVRTC / Clang CUDA / freestanding NVPTX) or AMD HIP (Wave32 / Wave64)

typedef unsigned char      qs_u8;
typedef signed char        qs_i8;
typedef unsigned short     qs_u16;
typedef short              qs_i16;
typedef unsigned int       qs_u32;
typedef int                qs_i32;
typedef unsigned long long qs_u64;
typedef long long          qs_i64;

#define QS_FORCEINLINE         __attribute__((always_inline))
#define QS_STATIC_CONSTEXPR    static constexpr
#define QS_METAL_ATTRS
#define QS_METAL_PASS_ATTRS
#define QS_METAL_MIN_ATTRS
#define QS_METAL_MIN_PASS_ATTRS
#define QS_METAL_GRID2_ATTRS
#define QS_METAL_GRID3_ATTRS
#define QS_METAL_TG1_TID_ATTRS
#define QS_METAL_TG1_TID_LANE_SG_ATTRS
#define QS_METAL_TG1_LANE_ATTRS
#define QS_METAL_TG2_LANE_ATTRS
#define QS_METAL_TG3_LANE_ATTRS
#define QS_GRID2_X()          (QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_GRID2_Y()          (QS_BLOCK_IDX_Y() * QS_BLOCK_DIM_Y() + QS_THREAD_IDX_Y())
#define QS_GRID3_X()          (QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_GRID3_Y()          (QS_BLOCK_IDX_Y() * QS_BLOCK_DIM_Y() + QS_THREAD_IDX_Y())
#define QS_GRID3_Z()          (QS_BLOCK_IDX_Z() * QS_BLOCK_DIM_Z() + QS_THREAD_IDX_Z())
#define QS_TG1_IDX()          (QS_BLOCK_IDX_X())
#define QS_TG2_X()            (QS_BLOCK_IDX_X())
#define QS_TG2_Y()            (QS_BLOCK_IDX_Y())
#define QS_TG3_X()            (QS_BLOCK_IDX_X())
#define QS_TG3_Y()            (QS_BLOCK_IDX_Y())
#define QS_TG3_Z()            (QS_BLOCK_IDX_Z())
#define QS_GLOBAL_PTR(T)       T*
#define QS_GLOBAL_CONST_PTR(T) const T*
#define QS_CONST_PTR(T)        const T*
#define QS_CONST_REF(T)        const T&
#define QS_PARAM_REF(T)        const T&
#define QS_BUF_ATTR(idx)
#define QS_BUF_IN(T, name, slot)  const T* name
#define QS_BUF_OUT(T, name, slot) T* name
#define QS_BUF_CONST(T, name, slot)  const T* name
#define QS_BUF_SHARED(T, name, slot) T* name
#define QS_PARAM(T, name, slot)   T name

#if defined(__CUDACC_RTC__)
#define QS_DEVICE             __device__ inline
#define QS_FUNC               __device__ static inline
#define QS_EXTERN_DEVICE      extern "C" __device__
#define QS_KERNEL             extern "C" __global__ void
#define QS_SHARED_PTR(T)      T*
#define QS_SHARED(T, name, N) __shared__ T name[N]
#define QS_HW_WARP_SIZE       32u
#define QS_BLOCK_IDX_X()      ((qs_u32)blockIdx.x)
#define QS_BLOCK_IDX_Y()      ((qs_u32)blockIdx.y)
#define QS_BLOCK_IDX_Z()      ((qs_u32)blockIdx.z)
#define QS_THREAD_IDX_X()     ((qs_u32)threadIdx.x)
#define QS_THREAD_IDX_Y()     ((qs_u32)threadIdx.y)
#define QS_THREAD_IDX_Z()     ((qs_u32)threadIdx.z)
#define QS_BLOCK_DIM_X()      ((qs_u32)blockDim.x)
#define QS_BLOCK_DIM_Y()      ((qs_u32)blockDim.y)
#define QS_BLOCK_DIM_Z()      ((qs_u32)blockDim.z)
#define QS_THREAD_IDX_FLAT()  (QS_THREAD_IDX_Y() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_HW_LANE_ID()       (QS_THREAD_IDX_FLAT() & 31u)
#define QS_HW_WARP_ID()       (QS_THREAD_IDX_FLAT() >> 5u)

#define QS_FENCE_TG()         __threadfence_block()
#define QS_FENCE_DEV()        __threadfence()
#define QS_BARRIER_TG()       __syncthreads()
#define QS_BARRIER_DEV()      do { __threadfence(); __syncthreads(); } while (0)

#define QS_SHFL_XOR_F32(v, mask)   __shfl_xor_sync(0xffffffffu, (v), (mask))
#define QS_SHFL_DOWN_F32(v, delta) __shfl_down_sync(0xffffffffu, (v), (delta))
#define QS_SHFL_IDX_F32(v, lane)   __shfl_sync(0xffffffffu, (v), (lane))
#define QS_SHFL_XOR_U32(v, mask)   __shfl_xor_sync(0xffffffffu, (v), (mask))
#define QS_SHFL_DOWN_U32(v, delta) __shfl_down_sync(0xffffffffu, (v), (delta))
#define QS_SHFL_IDX_U32(v, lane)   __shfl_sync(0xffffffffu, (v), (lane))

QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_add_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) { return atomicAdd(addr, val); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_or_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) { return atomicOr(addr, val); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_max_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) { return atomicMax(addr, val); }

#elif defined(__NVPTX__)
#if defined(__CUDA__)
#define QS_DEVICE             __attribute__((device)) inline
#define QS_FUNC               __attribute__((device)) static inline
#define QS_EXTERN_DEVICE      extern "C" __attribute__((device))
#define QS_KERNEL             extern "C" __attribute__((global)) void
#define QS_SHARED_PTR(T)      T*
#define QS_SHARED(T, name, N) __attribute__((shared)) T name[N]
#else
#define QS_DEVICE             inline
#define QS_FUNC               static inline
#define QS_EXTERN_DEVICE      extern "C"
#define QS_KERNEL             extern "C" __attribute__((nvptx_kernel)) void
#define QS_SHARED_PTR(T)      __attribute__((address_space(3))) T*
#define QS_SHARED(T, name, N) static __attribute__((address_space(3))) T name[N]
#endif
#define QS_HW_WARP_SIZE       32u
#define QS_BLOCK_IDX_X()      ((qs_u32)__nvvm_read_ptx_sreg_ctaid_x())
#define QS_BLOCK_IDX_Y()      ((qs_u32)__nvvm_read_ptx_sreg_ctaid_y())
#define QS_BLOCK_IDX_Z()      ((qs_u32)__nvvm_read_ptx_sreg_ctaid_z())
#define QS_THREAD_IDX_X()     ((qs_u32)__nvvm_read_ptx_sreg_tid_x())
#define QS_THREAD_IDX_Y()     ((qs_u32)__nvvm_read_ptx_sreg_tid_y())
#define QS_THREAD_IDX_Z()     ((qs_u32)__nvvm_read_ptx_sreg_tid_z())
#define QS_BLOCK_DIM_X()      ((qs_u32)__nvvm_read_ptx_sreg_ntid_x())
#define QS_BLOCK_DIM_Y()      ((qs_u32)__nvvm_read_ptx_sreg_ntid_y())
#define QS_BLOCK_DIM_Z()      ((qs_u32)__nvvm_read_ptx_sreg_ntid_z())
#define QS_THREAD_IDX_FLAT()  (QS_THREAD_IDX_Y() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_HW_LANE_ID()       (QS_THREAD_IDX_FLAT() & 31u)
#define QS_HW_WARP_ID()       (QS_THREAD_IDX_FLAT() >> 5u)

#define QS_FENCE_TG()         asm volatile("membar.cta;" ::: "memory")
#define QS_FENCE_DEV()        asm volatile("membar.gl;" ::: "memory")
#define QS_BARRIER_TG()       asm volatile("bar.sync 0;" ::: "memory")
#define QS_BARRIER_DEV()      asm volatile("membar.gl;\nbar.sync 0;" ::: "memory")

QS_FUNC QS_FORCEINLINE float qs_ptx_shfl_xor_f32(float v, int mask) {
    float r;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(mask));
    return r;
}
QS_FUNC QS_FORCEINLINE float qs_ptx_shfl_down_f32(float v, int delta) {
    float r;
    asm("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(delta));
    return r;
}
QS_FUNC QS_FORCEINLINE float qs_ptx_shfl_idx_f32(float v, int lane) {
    float r;
    asm("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(lane));
    return r;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_ptx_shfl_xor_u32(qs_u32 v, int mask) {
    qs_u32 r;
    asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(mask));
    return r;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_ptx_shfl_down_u32(qs_u32 v, int delta) {
    qs_u32 r;
    asm("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(delta));
    return r;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_ptx_shfl_idx_u32(qs_u32 v, int lane) {
    qs_u32 r;
    asm("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(r) : "r"(v), "r"(lane));
    return r;
}

#define QS_SHFL_XOR_F32(v, mask)   qs_ptx_shfl_xor_f32((v), (int)(mask))
#define QS_SHFL_DOWN_F32(v, delta) qs_ptx_shfl_down_f32((v), (int)(delta))
#define QS_SHFL_IDX_F32(v, lane)   qs_ptx_shfl_idx_f32((v), (int)(lane))
#define QS_SHFL_XOR_U32(v, mask)   qs_ptx_shfl_xor_u32((v), (int)(mask))
#define QS_SHFL_DOWN_U32(v, delta) qs_ptx_shfl_down_u32((v), (int)(delta))
#define QS_SHFL_IDX_U32(v, lane)   qs_ptx_shfl_idx_u32((v), (int)(lane))

QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_add_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_or_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_or(addr, val, __ATOMIC_RELAXED);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_max_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_max(addr, val, __ATOMIC_RELAXED);
}

#elif defined(__HIP__) && defined(__AMDGCN__)
#define QS_DEVICE             __attribute__((device)) inline
#define QS_FUNC               __attribute__((device)) static inline
#define QS_EXTERN_DEVICE      extern "C" __attribute__((device))
#define QS_KERNEL             extern "C" __attribute__((global)) void
#define QS_SHARED_PTR(T)      T*
#define QS_SHARED(T, name, N) __attribute__((shared)) T name[N]

// Non-deprecated Clang builtin: 32u on RDNA 4 Wave32, 64u on RDNA 4 Wave64 / CDNA3.
#define QS_HW_WARP_SIZE       ((qs_u32)__builtin_amdgcn_wavefrontsize())
#define QS_BLOCK_IDX_X()      ((qs_u32)__builtin_amdgcn_workgroup_id_x())
#define QS_BLOCK_IDX_Y()      ((qs_u32)__builtin_amdgcn_workgroup_id_y())
#define QS_BLOCK_IDX_Z()      ((qs_u32)__builtin_amdgcn_workgroup_id_z())
#define QS_THREAD_IDX_X()     ((qs_u32)__builtin_amdgcn_workitem_id_x())
#define QS_THREAD_IDX_Y()     ((qs_u32)__builtin_amdgcn_workitem_id_y())
#define QS_THREAD_IDX_Z()     ((qs_u32)__builtin_amdgcn_workitem_id_z())
#define QS_BLOCK_DIM_X()      ((qs_u32)__builtin_amdgcn_workgroup_size_x())
#define QS_BLOCK_DIM_Y()      ((qs_u32)__builtin_amdgcn_workgroup_size_y())
#define QS_BLOCK_DIM_Z()      ((qs_u32)__builtin_amdgcn_workgroup_size_z())
#define QS_THREAD_IDX_FLAT()  (QS_THREAD_IDX_Y() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X())
#define QS_HW_LANE_ID()       (QS_THREAD_IDX_FLAT() & (QS_HW_WARP_SIZE - 1u))
#define QS_HW_WARP_ID()       (QS_THREAD_IDX_FLAT() / QS_HW_WARP_SIZE)

// Release/acquire fences wrap s_barrier so LDS/device stores cannot reorder past the barrier.
#define QS_FENCE_TG()         __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup")
#define QS_FENCE_DEV()        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "agent")
#define QS_BARRIER_TG()       do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup"); } while (0)
#define QS_BARRIER_DEV()      do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); } while (0)

// Raw hardware-lane bpermute plus mode-coherent sub-group / wave shuffle helpers.
QS_FUNC QS_FORCEINLINE qs_u32 qs_amd_bpermute_u32(qs_u32 v, qs_u32 hw_lane) {
    return (qs_u32)__builtin_amdgcn_ds_bpermute((int)(hw_lane << 2u), (int)v);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_amd_shfl_idx_u32(qs_u32 v, qs_u32 lane) {
#if !defined(QS_FAST_MATH)
    qs_u32 base = QS_HW_LANE_ID() & ~31u;
    return qs_amd_bpermute_u32(v, base | (lane & 31u));
#else
    return qs_amd_bpermute_u32(v, lane);
#endif
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_amd_shfl_xor_u32(qs_u32 v, qs_u32 mask) {
    return qs_amd_bpermute_u32(v, QS_HW_LANE_ID() ^ mask);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_amd_shfl_down_u32(qs_u32 v, qs_u32 delta) {
#if !defined(QS_FAST_MATH)
    qs_u32 sub_lane = QS_HW_LANE_ID() & 31u;
    qs_u32 src = sub_lane + delta;
    if (src >= 32u) src = sub_lane;
    return qs_amd_bpermute_u32(v, (QS_HW_LANE_ID() & ~31u) | src);
#else
    qs_u32 src = QS_HW_LANE_ID() + delta;
    if (src >= QS_HW_WARP_SIZE) src = QS_HW_LANE_ID();
    return qs_amd_bpermute_u32(v, src);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_amd_shfl_idx_f32(float v, qs_u32 lane) {
    union { float f; qs_u32 u; } a, b;
    a.f = v;
    b.u = qs_amd_shfl_idx_u32(a.u, lane);
    return b.f;
}
QS_FUNC QS_FORCEINLINE float qs_amd_shfl_xor_f32(float v, qs_u32 mask) {
    union { float f; qs_u32 u; } a, b;
    a.f = v;
    b.u = qs_amd_shfl_xor_u32(a.u, mask);
    return b.f;
}
QS_FUNC QS_FORCEINLINE float qs_amd_shfl_down_f32(float v, qs_u32 delta) {
    union { float f; qs_u32 u; } a, b;
    a.f = v;
    b.u = qs_amd_shfl_down_u32(a.u, delta);
    return b.f;
}

#define QS_SHFL_XOR_F32(v, mask)   qs_amd_shfl_xor_f32((v), (qs_u32)(mask))
#define QS_SHFL_DOWN_F32(v, delta) qs_amd_shfl_down_f32((v), (qs_u32)(delta))
#define QS_SHFL_IDX_F32(v, lane)   qs_amd_shfl_idx_f32((v), (qs_u32)(lane))
#define QS_SHFL_XOR_U32(v, mask)   qs_amd_shfl_xor_u32((v), (qs_u32)(mask))
#define QS_SHFL_DOWN_U32(v, delta) qs_amd_shfl_down_u32((v), (qs_u32)(delta))
#define QS_SHFL_IDX_U32(v, lane)   qs_amd_shfl_idx_u32((v), (qs_u32)(lane))

QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_add_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_or_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_or(addr, val, __ATOMIC_RELAXED);
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_atomic_max_u32(QS_GLOBAL_PTR(qs_u32) addr, qs_u32 val) {
    return __atomic_fetch_max(addr, val, __ATOMIC_RELAXED);
}

#elif defined(QS_HOST_ABI_CHECK)
// Host C++14 compile-time ABI & signature verification target (no device intrinsics executed).
#define QS_DEVICE             inline
#define QS_FUNC               static inline
#define QS_EXTERN_DEVICE      extern "C"
#define QS_KERNEL             extern "C" void
#define QS_SHARED_PTR(T)      T*
#define QS_SHARED(T, name, N) T name[N]
#define QS_HW_WARP_SIZE       32u
#define QS_BLOCK_IDX_X()      0u
#define QS_BLOCK_IDX_Y()      0u
#define QS_BLOCK_IDX_Z()      0u
#define QS_THREAD_IDX_X()     0u
#define QS_THREAD_IDX_Y()     0u
#define QS_THREAD_IDX_Z()     0u
#define QS_BLOCK_DIM_X()      1u
#define QS_BLOCK_DIM_Y()      1u
#define QS_BLOCK_DIM_Z()      1u
#define QS_THREAD_IDX_FLAT()  0u
#define QS_HW_LANE_ID()       0u
#define QS_HW_WARP_ID()       0u
#define QS_FENCE_TG()         ((void)0)
#define QS_FENCE_DEV()        ((void)0)
#define QS_BARRIER_TG()       ((void)0)
#define QS_BARRIER_DEV()      ((void)0)
#define QS_SHFL_XOR_F32(v, mask)   ((void)(mask), (v))
#define QS_SHFL_DOWN_F32(v, delta) ((void)(delta), (v))
#define QS_SHFL_IDX_F32(v, lane)   ((void)(lane), (v))
#define QS_SHFL_XOR_U32(v, mask)   ((void)(mask), (v))
#define QS_SHFL_DOWN_U32(v, delta) ((void)(delta), (v))
#define QS_SHFL_IDX_U32(v, lane)   ((void)(lane), (v))

#else
#error "Unsupported target for qs_kernel.h (expected Metal MSL, CUDA NVRTC/Clang/NVPTX, AMD HIP AMDGCN, or QS_HOST_ABI_CHECK)"
#endif

QS_FUNC QS_FORCEINLINE qs_u32 qs_f32_to_bits(float x) {
    union { float f; qs_u32 u; } cvt;
    cvt.f = x;
    return cvt.u;
}
QS_FUNC QS_FORCEINLINE float qs_bits_to_f32(qs_u32 b) {
    union { qs_u32 u; float f; } cvt;
    cvt.u = b;
    return cvt.f;
}
QS_FUNC QS_FORCEINLINE float qs_fabs(float x) {
    return qs_bits_to_f32(qs_f32_to_bits(x) & 0x7fffffffu);
}
QS_FUNC QS_FORCEINLINE bool qs_isfinite(float x) {
    return (qs_f32_to_bits(x) & 0x7f800000u) != 0x7f800000u;
}
QS_FUNC QS_FORCEINLINE float qs_fmax(float a, float b) {
    if (a != a) return b;
    if (b != b) return a;
    return a > b ? a : b;
}
QS_FUNC QS_FORCEINLINE float qs_rint_rne(float x) {
#if defined(__CUDACC_RTC__)
    return rintf(x);
#else
    return __builtin_rintf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_fma(float a, float b, float c) {
#if defined(__CUDACC_RTC__)
    return fmaf(a, b, c);
#else
    return __builtin_fmaf(a, b, c);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_sqrt_precise_f32(float x) {
#if defined(__CUDACC_RTC__)
    return sqrtf(x);
#else
    return __builtin_sqrtf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_rsqrt_precise(float x) {
    return 1.0f / qs_sqrt_precise_f32(x);
}
// Hardware precise reciprocal sqrt: metal::precise::rsqrt on Metal, 1.0f / sqrt(x) on non-Metal.
QS_FUNC QS_FORCEINLINE float qs_hw_precise_rsqrt_f32(float x) { return qs_rsqrt_precise(x); }
// Metal transcendentals: `metal::{rsqrt,exp,tanh,cos,sin}` follow compile math mode (precise under Safe);
// `metal::fast::exp` is explicitly fast. Non-Metal freestanding deletes transcendentals.
QS_FUNC QS_FORCEINLINE float qs_rsqrt_f32(float x) { return qs_rsqrt_precise(x); }
#if defined(__has_builtin)
#  if __has_builtin(__builtin_amdgcn_cosf)
#    define QS_AMDGCN_REAL_DEVICE 1
#  endif
#endif
QS_FUNC QS_FORCEINLINE float qs_clamp_f32(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : ((x == x) ? x : lo));
}
QS_FUNC QS_FORCEINLINE float qs_max_f32(float a, float b) {
    return qs_fmax(a, b);
}
QS_FUNC QS_FORCEINLINE float qs_min_f32(float a, float b) {
    if (a != a) return b;
    if (b != b) return a;
    return a < b ? a : b;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_min_u32(qs_u32 a, qs_u32 b) {
    return (a < b) ? a : b;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_max_u32(qs_u32 a, qs_u32 b) {
    return (a > b) ? a : b;
}
#if (defined(__CUDA_ARCH__) && !defined(__CUDACC_RTC__)) || (defined(__NVPTX__) && !defined(__CUDACC_RTC__)) || (defined(__HIP__) && defined(__AMDGCN__) && defined(QS_AMDGCN_REAL_DEVICE))
// Option (c): Freestanding NVPTX (--nocudalib) and AMDGCN (-nogpulib) have no libdevice/ocml
// math library. Refuse transcendental calls at compile time rather than silently lowering
// precise or safe-mode helpers to hardware .approx instructions.
QS_FUNC float qs_exp_f32(float) = delete;
QS_FUNC float qs_exp_precise_f32(float) = delete;
QS_FUNC float qs_log_f32(float) = delete;
QS_FUNC float qs_log_precise_f32(float) = delete;
QS_FUNC float qs_exp2_f32(float) = delete;
QS_FUNC float qs_fast_exp_f32(float) = delete;
QS_FUNC float qs_tanh_f32(float) = delete;
QS_FUNC float qs_cos_f32(float) = delete;
QS_FUNC float qs_sin_f32(float) = delete;
QS_FUNC float qs_exp2_precise_f32(float) = delete;
QS_FUNC float qs_log2_precise_f32(float) = delete;
QS_FUNC float qs_cos_precise_f32(float) = delete;
QS_FUNC float qs_sin_precise_f32(float) = delete;
QS_FUNC float qs_sigmoid_f32(float) = delete;
QS_FUNC float qs_silu_f32(float) = delete;
QS_FUNC float qs_softplus_f32(float) = delete;
#else
QS_FUNC QS_FORCEINLINE float qs_exp_f32(float x) {
#if defined(__CUDACC_RTC__)
    return expf(x);
#else
    return __builtin_expf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_exp_precise_f32(float x) {
    return qs_exp_f32(x);
}
QS_FUNC QS_FORCEINLINE float qs_log_f32(float x) {
#if defined(__CUDACC_RTC__)
    return logf(x);
#else
    return __builtin_logf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_log_precise_f32(float x) {
    return qs_log_f32(x);
}
QS_FUNC QS_FORCEINLINE float qs_exp2_f32(float x) {
#if defined(__CUDACC_RTC__)
    return exp2f(x);
#else
    return __builtin_exp2f(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_fast_exp_f32(float x) {
    return qs_exp_f32(x);
}
QS_FUNC QS_FORCEINLINE float qs_tanh_f32(float x) {
#if defined(__CUDACC_RTC__)
    return tanhf(x);
#else
    return __builtin_tanhf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_cos_f32(float x) {
#if defined(__CUDACC_RTC__)
    return cosf(x);
#else
    return __builtin_cosf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_sin_f32(float x) {
#if defined(__CUDACC_RTC__)
    return sinf(x);
#else
    return __builtin_sinf(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_exp2_precise_f32(float x) {
    return qs_exp2_f32(x);
}
QS_FUNC QS_FORCEINLINE float qs_log2_precise_f32(float x) {
#if defined(__CUDACC_RTC__)
    return log2f(x);
#else
    return __builtin_log2f(x);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_cos_precise_f32(float x) { return qs_cos_f32(x); }
QS_FUNC QS_FORCEINLINE float qs_sin_precise_f32(float x) { return qs_sin_f32(x); }
QS_FUNC QS_FORCEINLINE float qs_sigmoid_f32(float x) { return 1.0f / (1.0f + qs_exp_precise_f32(-x)); }
QS_FUNC QS_FORCEINLINE float qs_silu_f32(float x) { return x / (1.0f + qs_exp_precise_f32(-x)); }
QS_FUNC QS_FORCEINLINE float qs_softplus_f32(float x) { return (x > 20.0f) ? x : qs_log_precise_f32(1.0f + qs_exp_precise_f32(x)); }
#endif
#undef QS_AMDGCN_REAL_DEVICE

#endif // __METAL_VERSION__

// Portable bitwise IEEE-754 helpers (NaN check, -Inf constant, unaligned LE f32 read).
QS_FUNC QS_FORCEINLINE bool qs_isnan_f32(float x) {
    const qs_u32 b = qs_f32_to_bits(x);
    return ((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u);
}
QS_FUNC QS_FORCEINLINE float qs_neg_inf_f32() {
    return qs_bits_to_f32(0xFF800000u);
}
QS_FUNC QS_FORCEINLINE float qs_read_f32_le(QS_GLOBAL_CONST_PTR(qs_u8) p) {
    const qs_u32 bits = (qs_u32)p[0] | ((qs_u32)p[1] << 8u) | ((qs_u32)p[2] << 16u) | ((qs_u32)p[3] << 24u);
    return qs_bits_to_f32(bits);
}

// Mode-coherent logical warp indexing (one consistent meaning per mode!):
//   - Precise mode (!QS_FAST_MATH): fixed 32-lane logical sub-groups on ALL backends (Wave32 == Wave64),
//     so `if (QS_LANE_ID() == 0u) smem[QS_WARP_ID()] = QS_SIMD_SUM(v)` includes lanes 32..63 on Wave64.
//   - Fast mode (QS_FAST_MATH): full hardware wavefront (`QS_HW_WARP_SIZE`: 32 or 64).
#define QS_SUBGROUP32_LANE() (QS_THREAD_IDX_FLAT() & 31u)
#define QS_SUBGROUP32_ID()   (QS_THREAD_IDX_FLAT() >> 5u)

#if !defined(QS_FAST_MATH)
#define QS_WARP_SIZE         QS_PRECISE_SUBGROUP_SIZE
#define QS_LANE_ID()         QS_SUBGROUP32_LANE()
#define QS_WARP_ID()         QS_SUBGROUP32_ID()
#else
#define QS_WARP_SIZE         QS_HW_WARP_SIZE
#define QS_LANE_ID()         QS_HW_LANE_ID()
#define QS_WARP_ID()         QS_HW_WARP_ID()
#endif

// Opaque 16-bit storage types on ALL backends: raw arithmetic (`x * 2`, `a + b`) fails to compile
// everywhere instead of silently operating on bit patterns on CUDA/HIP.
struct qs_bf16 {
    qs_u16 bits;
};
struct qs_f16 {
    qs_u16 bits;
};
QS_STATIC_ASSERT(sizeof(qs_i16) == 2, "qs_i16 must be 2 bytes");
QS_STATIC_ASSERT(sizeof(qs_u32) == 4, "qs_u32 must be 4 bytes");
QS_STATIC_ASSERT(sizeof(qs_i32) == 4, "qs_i32 must be 4 bytes");
QS_STATIC_ASSERT(sizeof(qs_u64) == 8, "qs_u64 must be 8 bytes");
QS_STATIC_ASSERT(sizeof(qs_i64) == 8, "qs_i64 must be 8 bytes");
QS_STATIC_ASSERT(sizeof(qs_bf16) == 2, "qs_bf16 must be 2 bytes");
QS_STATIC_ASSERT(sizeof(qs_f16) == 2, "qs_f16 must be 2 bytes");

// Bit-identical BF16/FP16 conversions across Metal, CUDA, and AMD (RNE + exact quiet-NaN payload).
QS_FUNC QS_FORCEINLINE float qs_bf16_to_f32(qs_bf16 v) {
    return qs_bits_to_f32(((qs_u32)v.bits) << 16u);
}
QS_FUNC QS_FORCEINLINE qs_bf16 qs_f32_to_bf16_rne(float v) {
    qs_u32 bits = qs_f32_to_bits(v);
    qs_bf16 out;
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        out.bits = (qs_u16)((bits >> 16u) | 0x0040u);
        return out;
    }
    qs_u32 bias = 0x7fffu + ((bits >> 16u) & 1u);
    out.bits = (qs_u16)((bits + bias) >> 16u);
    return out;
}
QS_FUNC QS_FORCEINLINE qs_bf16 qs_f32_to_bf16(float v) { return qs_f32_to_bf16_rne(v); }
QS_FUNC QS_FORCEINLINE qs_bf16 qs_bf16_mul(qs_bf16 a, qs_bf16 b) {
    return qs_f32_to_bf16_rne(qs_bf16_to_f32(a) * qs_bf16_to_f32(b));
}

QS_FUNC QS_FORCEINLINE float qs_f16_to_f32(qs_f16 v) {
    qs_u16 bits = v.bits;
    qs_u32 sign = ((qs_u32)(bits & 0x8000u)) << 16u;
    qs_u32 exp  = (bits >> 10u) & 0x1fu;
    qs_u32 mant = bits & 0x03ffu;
    qs_u32 out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 113u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                exp -= 1u;
            }
            mant &= 0x03ffu;
            out = sign | (exp << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (mant << 13u);
    } else {
        out = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    return qs_bits_to_f32(out);
}

// Fixed 32-lane butterfly XOR trees: identical summation order on Wave32 AND Wave64!
// On Wave64, XOR with masks {16, 8, 4, 2, 1} keeps lanes [0..31] and [32..63] completely disjoint,
// so each 32-lane sub-group executes the exact same 5-level IEEE-754 tree as Wave32.
QS_FUNC QS_FORCEINLINE float qs_simd32_sum_precise(float v) {
    v = v + QS_SHFL_XOR_F32(v, 16u);
    v = v + QS_SHFL_XOR_F32(v, 8u);
    v = v + QS_SHFL_XOR_F32(v, 4u);
    v = v + QS_SHFL_XOR_F32(v, 2u);
    v = v + QS_SHFL_XOR_F32(v, 1u);
    return v;
}
QS_FUNC QS_FORCEINLINE float qs_simd32_max_precise(float v) {
    v = qs_fmax(v, QS_SHFL_XOR_F32(v, 16u));
    v = qs_fmax(v, QS_SHFL_XOR_F32(v, 8u));
    v = qs_fmax(v, QS_SHFL_XOR_F32(v, 4u));
    v = qs_fmax(v, QS_SHFL_XOR_F32(v, 2u));
    v = qs_fmax(v, QS_SHFL_XOR_F32(v, 1u));
    return v;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_simd32_or_u32_precise(qs_u32 v) {
    v = v | QS_SHFL_XOR_U32(v, 16u);
    v = v | QS_SHFL_XOR_U32(v, 8u);
    v = v | QS_SHFL_XOR_U32(v, 4u);
    v = v | QS_SHFL_XOR_U32(v, 2u);
    v = v | QS_SHFL_XOR_U32(v, 1u);
    return v;
}

// Full hardware-wave collectives (for fast mode or wave-wide bitmask ops).
QS_FUNC QS_FORCEINLINE float qs_simd_sum_wave(float v) {
    for (qs_u32 mask = QS_HW_WARP_SIZE >> 1u; mask > 0u; mask >>= 1u) {
        v = v + QS_SHFL_XOR_F32(v, mask);
    }
    return v;
}
QS_FUNC QS_FORCEINLINE float qs_simd_max_wave(float v) {
    for (qs_u32 mask = QS_HW_WARP_SIZE >> 1u; mask > 0u; mask >>= 1u) {
        v = qs_fmax(v, QS_SHFL_XOR_F32(v, mask));
    }
    return v;
}
QS_FUNC QS_FORCEINLINE qs_u32 qs_simd_or_u32_wave(qs_u32 v) {
    for (qs_u32 mask = QS_HW_WARP_SIZE >> 1u; mask > 0u; mask >>= 1u) {
        v = v | QS_SHFL_XOR_U32(v, mask);
    }
    return v;
}

#if !defined(QS_FAST_MATH)
#define QS_SIMD_SUM(v)        qs_simd32_sum_precise(v)
#define QS_SIMD_MAX(v)        qs_simd32_max_precise(v)
#define QS_SIMD_OR_U32(v)     qs_simd32_or_u32_precise(v)
#else
#define QS_SIMD_SUM(v)        qs_simd_sum_wave(v)
#define QS_SIMD_MAX(v)        qs_simd_max_wave(v)
#define QS_SIMD_OR_U32(v)     qs_simd_or_u32_wave(v)
#endif
// Broadcasts lane 0 of the current logical warp (sub-group lane 0 in precise mode; HW lane 0 in fast mode).
#define QS_SIMD_BROADCAST0(v) QS_SHFL_IDX_F32((v), 0u)

#if !defined(__METAL_VERSION__)
QS_FUNC QS_FORCEINLINE float qs_simd_sum_fast(float v) { return QS_SIMD_SUM(v); }
QS_FUNC QS_FORCEINLINE float qs_simd_max_fast(float v) { return QS_SIMD_MAX(v); }
QS_FUNC QS_FORCEINLINE qs_u32 qs_simd_min_u32_fast(qs_u32 v) {
#if !defined(QS_FAST_MATH)
    qs_u32 o;
    o = QS_SHFL_XOR_U32(v, 16u); v = (o < v) ? o : v;
    o = QS_SHFL_XOR_U32(v, 8u);  v = (o < v) ? o : v;
    o = QS_SHFL_XOR_U32(v, 4u);  v = (o < v) ? o : v;
    o = QS_SHFL_XOR_U32(v, 2u);  v = (o < v) ? o : v;
    o = QS_SHFL_XOR_U32(v, 1u);  v = (o < v) ? o : v;
    return v;
#else
    for (qs_u32 mask = QS_HW_WARP_SIZE >> 1u; mask > 0u; mask >>= 1u) {
        qs_u32 o = QS_SHFL_XOR_U32(v, mask);
        v = (o < v) ? o : v;
    }
    return v;
#endif
}
#endif

QS_FUNC QS_FORCEINLINE qs_f16 qs_f32_to_f16_rne(float v) {
    const qs_u32 bits = qs_f32_to_bits(v);
    const qs_u16 sign = (qs_u16)((bits >> 16u) & 0x8000u);
    const qs_u32 abs_bits = bits & 0x7fffffffu;
    qs_f16 out;
    if (abs_bits > 0x7f800000u) {
        out.bits = (qs_u16)(sign | 0x7e00u | (qs_u16)((abs_bits >> 13u) & 0x03ffu));
        return out;
    }
    if (abs_bits >= 0x477ff000u) {
        out.bits = (qs_u16)(sign | 0x7c00u);
        return out;
    }
    if (abs_bits < 0x38800000u) {
        if (abs_bits <= 0x33000000u) {
            out.bits = sign;
            return out;
        }
        const qs_u32 exp = abs_bits >> 23u;
        const qs_u32 shift = 113u - exp;
        const qs_u32 mant = (abs_bits & 0x007fffffu) | 0x00800000u;
        const qs_u32 half_bit = 1u << (shift + 12u);
        const qs_u32 mask = (half_bit << 1u) - 1u;
        const qs_u32 rem = mant & mask;
        qs_u32 q = mant >> (shift + 13u);
        if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) {
            q += 1u;
        }
        out.bits = (qs_u16)(sign | (qs_u16)q);
        return out;
    }
    const qs_u32 exp = (abs_bits >> 23u) - 112u;
    const qs_u32 mant = abs_bits & 0x007fffffu;
    const qs_u32 rem = mant & 0x1fffu;
    qs_u32 q = (exp << 10u) | (mant >> 13u);
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
        q += 1u;
    }
    out.bits = (qs_u16)(sign | (qs_u16)q);
    return out;
}

QS_FUNC QS_FORCEINLINE qs_f16 qs_f16_from_f32_hw(float v) {
#if defined(__METAL_VERSION__)
    qs_f16 out;
    out.bits = as_type<qs_u16>(half(v));
    return out;
#else
    return qs_f32_to_f16_rne(v);
#endif
}

QS_FUNC QS_FORCEINLINE qs_bf16 qs_bf16_from_f32_hw(float v) {
#if defined(__METAL_VERSION__)
    qs_bf16 out;
    out.bits = as_type<qs_u16>(bfloat(v));
    return out;
#else
    return qs_f32_to_bf16_rne(v);
#endif
}
QS_FUNC QS_FORCEINLINE float qs_f32_from_bf16_hw(qs_bf16 v) {
#if defined(__METAL_VERSION__)
    return float(as_type<bfloat>(v.bits));
#else
    return qs_bf16_to_f32(v);
#endif
}

// Native Metal `bfloat` storage alias for verbatim-AIR portable kernels; opaque `qs_bf16` on CUDA/HIP.
#if defined(__METAL_VERSION__)
typedef bfloat qs_native_bf16;
QS_FUNC QS_FORCEINLINE float          qs_nbf16_to_f32(qs_native_bf16 v) { return float(v); }
QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_f32_to_nbf16(float v)          { return bfloat(v); }
#else
typedef qs_bf16 qs_native_bf16;
QS_FUNC QS_FORCEINLINE float          qs_nbf16_to_f32(qs_native_bf16 v) { return qs_bf16_to_f32(v); }
QS_FUNC QS_FORCEINLINE qs_native_bf16 qs_f32_to_nbf16(float v)          { return qs_f32_to_bf16_rne(v); }
#endif

// Symmetric INT8 RNE quantizer matching #111 / #177 policy (saturate to [-127, 127]).
QS_FUNC QS_FORCEINLINE qs_i8 qs_round_rne_clamp_i8(float v) {
    float r = qs_rint_rne(v);
    if (r > 127.0f) return (qs_i8)127;
    if (r < -127.0f) return (qs_i8)(-127);
    return (qs_i8)((int)r);
}

// Single-owner SplitMix64 sign + orthonormal H256 FWHT + served Block-256 INT8 quantization tail.
namespace qs_fwht {

// Single-owner 2 KiB SplitMix64 FWHT sign-bit LUT (k = 0..16383; 0 => +1.0f, 1 => -1.0f).
// Eliminates 64-bit SplitMix64 ALU from hot FWHT rotation kernels with 0-ULP bit-exact identity.
#if defined(__METAL_VERSION__)
constant uint32_t qs_tnx_sign_bits[512] = {
#else
static constexpr qs_u32 qs_tnx_sign_bits[512] = {
#endif
    0x0223B88Bu, 0xB345D63Du, 0x714BA6E7u, 0x58D4C22Fu, 0x9496DB16u, 0xE8EB43E4u, 0x6EDC91BAu, 0x68B4D767u,
    0xB7C0BBD1u, 0x7BC502F1u, 0x00AF1CE4u, 0x7608539Bu, 0x9871CD69u, 0x1EEB53D8u, 0x2A47363Bu, 0x5A3C65E8u,
    0xE52D3222u, 0x518DED68u, 0xFF00AFB8u, 0x8AD7897Du, 0x814A9F04u, 0x56BBA6CDu, 0xA452943Eu, 0xA74176B7u,
    0x7460592Fu, 0x9821A7FEu, 0x5B9A8CC8u, 0xA6E19B0Bu, 0x26C20B81u, 0x5F74852Cu, 0x34C7B8C0u, 0xBAC4E425u,
    0xC64D06E6u, 0x9EC1D159u, 0x8695C01Eu, 0x509881F9u, 0xE7D1103Fu, 0x3A9A07B3u, 0x15761EE3u, 0x31061D8Eu,
    0xE88DAE00u, 0xB7333F1Fu, 0x777C78B5u, 0x3D4951C6u, 0xD983E19Eu, 0x574E894Cu, 0x145ED575u, 0xD4DE43F1u,
    0xA5FE70F9u, 0xA6E164C6u, 0x595C5C60u, 0xD717A48Bu, 0xFB8484F5u, 0xB0335480u, 0x87559864u, 0x4C9BE7C5u,
    0x8A28F137u, 0xA74D1E88u, 0xA319EA39u, 0x190BD0EAu, 0xA8FE60A5u, 0x1FC32580u, 0xA1C9ED07u, 0x1E79A7E3u,
    0x090553EEu, 0x4477BDC3u, 0xD363E33Fu, 0x0739AEC5u, 0x9BCD2298u, 0x7DA01FBFu, 0x059B10E5u, 0x3B458DBFu,
    0x55CD63BEu, 0xCF8520B0u, 0x4BBD50A8u, 0x44A2F1ABu, 0x14557D71u, 0xD25B0D1Bu, 0xC35FBA0Eu, 0xAFF0EC14u,
    0xC92D16DEu, 0x065F662Fu, 0x48CFF923u, 0xCCFEC04Du, 0x67A29D3Fu, 0xCB123252u, 0xA1F1309Bu, 0x9D655BCAu,
    0xFEBE2F0Eu, 0xA7CE524Cu, 0xFC53FDD6u, 0x14F7EB58u, 0xF224EC05u, 0xE68464BBu, 0x1E71DC06u, 0x3653C4CEu,
    0xE970B15Eu, 0x342DC56Eu, 0x519403B4u, 0xE4857A92u, 0x6F90CD42u, 0x4422663Fu, 0xD78B67C9u, 0x08B1D0BFu,
    0x74B248C8u, 0xA940173Du, 0x7F77839Fu, 0xDB3735FDu, 0x5B198E36u, 0x7F320268u, 0x73C57B9Cu, 0xAA40DAF2u,
    0x964675A7u, 0xFC7CDD97u, 0xF4B7636Du, 0x8A7FAC8Du, 0x1B37D418u, 0x8EA1B0CAu, 0x76CAE720u, 0xA290965Au,
    0x661F1FE1u, 0x29F030BDu, 0xF9C508E8u, 0xF24194C9u, 0x85BD22DDu, 0x22A6D7C2u, 0xE3282858u, 0xFE4451FAu,
    0xA3F8303Fu, 0x8BA5E971u, 0x38A73A91u, 0xA3E91013u, 0x9CCFBEC9u, 0xEA5A4BA9u, 0x6D5475ECu, 0x985A240Du,
    0x1811FBBAu, 0x3EA08A93u, 0x1B917D47u, 0x4A567E78u, 0x0EB6A06Cu, 0x77DF7662u, 0x5924EE62u, 0x2D99D78Du,
    0x92BEA232u, 0x460472AFu, 0x2ED57B39u, 0x8E3F78BAu, 0x91D2032Fu, 0x60D473B6u, 0x635B4841u, 0xA0123E14u,
    0x88E2A0F8u, 0xA9E6EFA3u, 0x645B302Cu, 0x54FF58D2u, 0x005A6250u, 0xE2CF9CD1u, 0xFD582EE3u, 0x413D5DEBu,
    0x38B468A7u, 0xC161B48Bu, 0x1D4FA1DDu, 0xBEF2523Eu, 0xEF888DEFu, 0x49B6414Au, 0xD37691CFu, 0xDFB96946u,
    0x5085568Au, 0x7FB1F89Fu, 0x17871777u, 0x8F3B41BDu, 0x4F0662F2u, 0x78697469u, 0xACF9F7DFu, 0xAC408CE0u,
    0x0D5A77A6u, 0x00E67031u, 0xD08D322Fu, 0x67E54F05u, 0x66CC0F3Fu, 0x0A9548F1u, 0xEDA640D4u, 0xF9899E0Eu,
    0xEEE0B347u, 0x1CABBEAEu, 0x17AF59C2u, 0xCA709D92u, 0xC2389598u, 0x2668DDF6u, 0xE3673E3Fu, 0x0D260DDEu,
    0x0DAFEFEBu, 0x5D3E5308u, 0xD81890DAu, 0xB1808C43u, 0x576A1620u, 0x1EE8FBA4u, 0x32C87668u, 0xCAAAF535u,
    0x44466A53u, 0xC166E714u, 0xD372211Du, 0x1A8FD2FFu, 0x8E10A473u, 0x5A6D0C39u, 0x381DB687u, 0xF0426C21u,
    0xE8C46EB0u, 0xCA27E834u, 0xC44815B6u, 0xCDFDBE35u, 0xD8E3FCB4u, 0xE0DBE647u, 0x0B52603Du, 0xBF0379D7u,
    0x10984B81u, 0xB4AF94EDu, 0xFDB580B4u, 0x22BD85F8u, 0x4F563008u, 0xF2AA116Cu, 0x84DE2FA3u, 0x93749A1Bu,
    0x6133F8C4u, 0x376435FBu, 0x8A00C4B2u, 0x5F921A0Du, 0x9C839907u, 0xFCD4F7A7u, 0xA7107C54u, 0xE0943375u,
    0xC11ED819u, 0xB8B77FECu, 0x3721F92Du, 0x0F02F6F8u, 0xC575ECDBu, 0x746F93B7u, 0x9D16FA84u, 0xF2B7A1D4u,
    0x1B3FC6E7u, 0xB57CF32Du, 0x96F4DF0Fu, 0x950BA83Du, 0xF8D5454Du, 0x51A58779u, 0x2A1D65A1u, 0x063E5BDFu,
    0x320D3A03u, 0x1A1857D6u, 0x15D98C28u, 0xC439DBE6u, 0x0C53FC9Du, 0x6DBEA0F4u, 0xA838E96Au, 0xC99486AAu,
    0xBB072F89u, 0xB12093B9u, 0xA8A6313Fu, 0x93888664u, 0x59EC3A6Bu, 0xAF100F21u, 0x9E2D286Du, 0xE87DFBFBu,
    0x68E70603u, 0xAD939F03u, 0xABACE58Eu, 0xF3E25D6Du, 0x5EE2EF8Au, 0x8B944760u, 0x56E6487Cu, 0x42538A50u,
    0x64AD1240u, 0xFCC617E9u, 0xE2A22898u, 0x6B9FCEEFu, 0x1A86425Eu, 0x9B0AEFDEu, 0x3AEEA7F8u, 0x918EDFD4u,
    0x8C209199u, 0x51190BB1u, 0x5238E6F9u, 0x47C0B025u, 0x24D26064u, 0x2AE94AADu, 0xDB8183FAu, 0x095CF83Au,
    0x9C150FA3u, 0x04D25F12u, 0x6071A407u, 0x2BD85738u, 0xB499C20Cu, 0xD259F252u, 0xF17CC5C0u, 0xD760393Fu,
    0x04800A3Au, 0xE86137F3u, 0xA9B87346u, 0x58142BA0u, 0xA71BE0E8u, 0x030465E8u, 0xC1A42EBCu, 0x7B3D50A0u,
    0xB94D48B8u, 0xC1715CC6u, 0x581C5D35u, 0x9E8F8152u, 0xC3B199F4u, 0x0ABA5679u, 0xF1D74C0Au, 0x89DF8D1Bu,
    0x9554A82Au, 0x4F06305Au, 0xA46FE4DCu, 0x3E09F931u, 0x025BB127u, 0x392113E2u, 0x7FE562F8u, 0x99F2881Du,
    0x7552E848u, 0x24B763C1u, 0x2AD2FAEEu, 0x551B27DFu, 0x8ECB06C8u, 0x6DAFC2FCu, 0x4E1E9B64u, 0xD79FAFE8u,
    0xA392ABA8u, 0xB78728ADu, 0xF57E8727u, 0x305762CBu, 0x243C7B8Bu, 0x28A4161Fu, 0x7E2E2509u, 0x4BC8F637u,
    0x273A2D99u, 0x5B4A27DCu, 0x569AD497u, 0xB69F4642u, 0xE476401Cu, 0x8FA2FC0Du, 0xB471734Au, 0xBDBC5657u,
    0x6C55F0FAu, 0xFC62D0FAu, 0xF599C675u, 0x9AF85E89u, 0x5B50DE24u, 0xB7F55197u, 0xC5D380A0u, 0x7E833A37u,
    0xCE632BABu, 0xDB02828Fu, 0x277C8089u, 0xCDBE200Du, 0x6483A717u, 0xE43AC5DBu, 0x41C584DDu, 0x5AF2C5F3u,
    0xE05500FEu, 0x3FF27E23u, 0x351BACBBu, 0xB9FE73E4u, 0xA2A23B0Fu, 0x37F1B543u, 0x6CF60938u, 0x25A6DDE7u,
    0x4CEAA9D7u, 0xC9DA4919u, 0xC597788Au, 0x1DE32D6Fu, 0x70F6B190u, 0x5A68E0B4u, 0xE8A6A164u, 0xE5ECD177u,
    0x18220C99u, 0x0E2075A6u, 0x60EF5EC7u, 0x4CA92130u, 0x655AA0BFu, 0x46BCDE91u, 0xBC9AC63Bu, 0x19016FDFu,
    0xD3B43B0Du, 0xFCA2823Au, 0xAF22D970u, 0xB5E620D4u, 0xF9AF1C5Cu, 0xFE51C16Cu, 0x9DA9E400u, 0x0F96721Fu,
    0x2EE405FBu, 0xB8FD5B1Fu, 0xB7BED07Au, 0x2E5E3D64u, 0x6C94394Fu, 0xD8F7B661u, 0xFA17CB0Du, 0xCC006C81u,
    0x9C7A5140u, 0x1B9AD7B4u, 0x88F0F05Eu, 0x12179918u, 0xE2F61227u, 0x608E4FEDu, 0x7ABCDF08u, 0xDCEC1494u,
    0xA1D5AB18u, 0xE0D6093Au, 0x09822A16u, 0x85EAA4C3u, 0xE9E19DEFu, 0x08C305DEu, 0xE75C0DE3u, 0xBAD6145Du,
    0xF7D58FBBu, 0xDCC98E23u, 0x422A4FC1u, 0x49FE226Cu, 0x1B3F5462u, 0xB96E0520u, 0x5C386C24u, 0xFDAF0004u,
    0x2432D642u, 0x4032FAC0u, 0xB6964AE8u, 0x5E025CD7u, 0x56993A8Cu, 0x8453B271u, 0x5E01EFE4u, 0xDEBA9337u,
    0xB89F909Cu, 0xE9DFDE79u, 0x069140EFu, 0x9A169B75u, 0xCC9C89ACu, 0x4B0585EFu, 0xB5326AE0u, 0x433428F4u,
    0x83FEED6Du, 0xD46081BBu, 0x70B25116u, 0xCE28A0ACu, 0xDE10E353u, 0x3A007B15u, 0xA9FB47E0u, 0xDD22480Au,
    0xDE8237FDu, 0xE33E4162u, 0x1591E984u, 0x8B57E2AFu, 0x9A537DBCu, 0x39C2CB7Au, 0x434DFBEBu, 0xDB87A2D0u,
    0x2977FAFFu, 0x7006606Eu, 0x15002427u, 0xCF65C082u, 0xA13117FFu, 0x4454AEE2u, 0x208A4A51u, 0xE545AE58u,
    0x2160EA96u, 0x6297F7F8u, 0xFCF3B448u, 0x13D3CC35u, 0xDDC921B0u, 0xDBDD11A7u, 0x6227BB8Au, 0x571AF039u,
    0x8D4963A1u, 0x0416952Bu, 0xA02B5443u, 0x7B0DECADu, 0xD0524C02u, 0xB671453Fu, 0x69E9BAD4u, 0xE1E757B7u,
    0x2C4FF33Eu, 0x19FF8C9Fu, 0x29C4BA15u, 0x65DF4A24u, 0x25EACA8Au, 0x4E2C1E94u, 0xC9F9C663u, 0xCA17D351u,
    0x4F57495Eu, 0x34990837u, 0x7DF84983u, 0x17E5BB35u, 0xF24B63D3u, 0xFC8AE67Du, 0xC25A98E5u, 0x32DD8DD7u,
    0x0BC7B1F8u, 0xADD05ABAu, 0x891049C6u, 0xEA9C8F2Au, 0xC5DB288Du, 0x6DA34342u, 0x300B6352u, 0x0C29ED32u,
    0xA8A68DC8u, 0x79EA99B5u, 0xC89D1F30u, 0xC461C85Du, 0xD46DF2C1u, 0xC4A7BE20u, 0x1B8F4567u, 0xA52091C7u
};

QS_FUNC QS_FORCEINLINE qs_u64 splitmix64_bit_alu(qs_u64 k_global) {
    qs_u64 z = k_global + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return z & 1ull;
}

QS_FUNC QS_FORCEINLINE qs_u64 splitmix64_bit(qs_u64 k_global) {
    if (k_global < 16384ull) {
        return (qs_u64)((qs_tnx_sign_bits[k_global >> 5] >> (qs_u32)(k_global & 31ull)) & 1u);
    }
    return splitmix64_bit_alu(k_global);
}

QS_FUNC QS_FORCEINLINE float splitmix64_sign(qs_u64 k_global) {
    return (splitmix64_bit(k_global) == 0ull) ? 1.0f : -1.0f;
}

QS_FUNC QS_FORCEINLINE qs_u32 splitmix_sign_mask8(qs_u64 k0) {
    if (k0 + 8ull <= 16384ull && ((k0 & 7ull) == 0ull)) {
        return (qs_tnx_sign_bits[k0 >> 5] >> (qs_u32)(k0 & 31ull)) & 0xFFu;
    }
    qs_u32 mask = 0u;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        if (splitmix64_bit(k0 + (qs_u64)r) != 0ull) mask |= (1u << r);
    }
    return mask;
}

#if defined(__METAL_VERSION__)
QS_FUNC QS_FORCEINLINE void fwht256_in_reg(thread float (&v)[8], qs_u32 lane) {
#else
QS_FUNC QS_FORCEINLINE void fwht256_in_reg(float (&v)[8], qs_u32 lane) {
#endif
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int bit = 1; bit < 256; bit <<= 1) {
        if (bit < 8) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (int r = 0; r < 8; ++r) {
                if ((r & bit) == 0) {
                    const float p0 = v[r];
                    const float q0 = v[r + bit];
                    v[r] = p0 + q0;
                    v[r + bit] = p0 - q0;
                }
            }
        } else {
            const qs_u32 lb = (qs_u32)(bit / 8);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (int r = 0; r < 8; ++r) {
                const float o = QS_SHFL_XOR_F32(v[r], lb);
                v[r] = ((lane & lb) != 0u) ? (o - v[r]) : (v[r] + o);
            }
        }
    }
#if defined(__METAL_VERSION__)
    const float inv_s256 = as_type<float>(0x3D800000u);
#else
    const float inv_s256 = 0.0625f;
#endif
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int r = 0; r < 8; ++r) {
        v[r] *= inv_s256;
    }
}

QS_FUNC QS_FORCEINLINE float qnan_f32() {
#if defined(__METAL_VERSION__)
    return as_type<float>(0x7fc00000u);
#else
    union { qs_u32 u; float f; } c;
    c.u = 0x7fc00000u;
    return c.f;
#endif
}

QS_FUNC QS_FORCEINLINE bool isfinite_f32(float x) {
#if defined(__METAL_VERSION__)
    return metal::isfinite(x);
#else
    union { float f; qs_u32 u; } c;
    c.f = x;
    return (c.u & 0x7f800000u) != 0x7f800000u;
#endif
}

QS_FUNC QS_FORCEINLINE float precise_div_f32(float a, float b) {
#if defined(__METAL_VERSION__)
    return metal::precise::divide(a, b);
#else
    return a / b;
#endif
}

struct Block256QuantScale {
    float sv;
    float inv;
};

#if defined(__METAL_VERSION__)
QS_FUNC QS_FORCEINLINE Block256QuantScale block256_quant_scale(
    const thread float (&v)[8],
    float floor_s,
    bool force_qnan
) {
    float t = 0.0f;
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) t = metal::max(t, metal::abs(v[r]));
    const float a = simd_max(t);
    const float sv = force_qnan ? qnan_f32() : metal::max(metal::precise::divide(a, 127.0f), floor_s);
    const float inv = metal::precise::divide(1.0f, sv);
    Block256QuantScale out;
    out.sv = sv;
    out.inv = inv;
    return out;
}
#else
QS_FUNC QS_FORCEINLINE Block256QuantScale block256_quant_scale(
    const float (&v)[8],
    float floor_s,
    bool force_qnan
) {
    float t = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int r = 0; r < 8; ++r) t = qs_fmax(t, qs_fabs(v[r]));
    const float a = qs_simd32_max_precise(t);
    const float sv = force_qnan ? qnan_f32() : qs_fmax(precise_div_f32(a, 127.0f), floor_s);
    const float inv = precise_div_f32(1.0f, sv);
    Block256QuantScale out;
    out.sv = sv;
    out.inv = inv;
    return out;
}
#endif

QS_FUNC QS_FORCEINLINE qs_i8 quant_i8_elem(float x) {
#if defined(__METAL_VERSION__)
    return (qs_i8)(metal::clamp(metal::rint(x), -127.0f, 127.0f));
#else
    return qs_round_rne_clamp_i8(x);
#endif
}

} // namespace qs_fwht

// Single-owner 256-thread shared-memory greedy argmax halving tree (lowest-index tie-breaking,
// exact NaN semantics). Shared by `qs_llm_greedy_argmax_{bf16,f32}` and fusion `RowArgmaxMapCore`.
// Expands inline in the caller CFG so Metal AIR stays 100% byte-identical to pre-extraction baseline.
#define QS_GREEDY_ARGMAX_REDUCE_TG256(have_, best_v_, best_i_, tid_, tg_val_, tg_idx_) \
    do { \
        (tg_val_)[(tid_)] = (best_v_); \
        (tg_idx_)[(tid_)] = (have_) ? (best_i_) : 0xffffffffu; \
        QS_BARRIER_TG(); \
        for (qs_u32 qs__stride = 128u; qs__stride > 0u; qs__stride >>= 1u) { \
            if ((tid_) < qs__stride) { \
                const qs_u32 qs__i_other = (tg_idx_)[(tid_) + qs__stride]; \
                if (qs__i_other != 0xffffffffu) { \
                    const qs_u32 qs__i_me = (tg_idx_)[(tid_)]; \
                    const float qs__v_other = (tg_val_)[(tid_) + qs__stride]; \
                    const float qs__v_me = (tg_val_)[(tid_)]; \
                    if (qs__i_me == 0xffffffffu || qs__v_other > qs__v_me || (qs__v_other == qs__v_me && qs__i_other < qs__i_me)) { \
                        (tg_val_)[(tid_)] = qs__v_other; \
                        (tg_idx_)[(tid_)] = qs__i_other; \
                    } \
                } \
            } \
            QS_BARRIER_TG(); \
        } \
    } while (0)

// Single-owner IEEE-754 order-preserving f32 <-> u32 key bijection.
// Shared by `pr2_sampling_cores.qkh.hpp` (SMP-05) and fusion `RowBoundedTopKMapCore`.
QS_FUNC QS_FORCEINLINE qs_u32 qs_f32_to_ord(float x) {
    if (x == 0.0f) x = 0.0f;
    const qs_u32 u = qs_f32_to_bits(x);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

QS_FUNC QS_FORCEINLINE float qs_ord_to_f32(qs_u32 o) {
    const qs_u32 u = ((o & 0x80000000u) != 0u) ? (o ^ 0x80000000u) : (~o);
    return qs_bits_to_f32(u);
}

// Single-owner ring destination slot mapping shared by RingCopyCore (mode 3) and KvRingStore:
// wraps once by `cap` and sets `valid = true` iff the wrapped slot lies in `[0, cap)` (false for `cap <= 0`).
struct QsRingDstPos {
    qs_i32 pos;
    bool valid;
};

QS_FUNC QS_FORCEINLINE QsRingDstPos qs_ring_dst_pos(qs_i32 write_start, qs_u32 m, qs_i32 cap) {
    qs_i32 pos = write_start + (qs_i32)m;
    if (pos >= cap) pos -= cap;
    QsRingDstPos out;
    out.pos = pos;
    out.valid = (pos >= 0 && pos < cap);
    return out;
}

// Single-owner 16x16 HINT4L group-16 lookup table (int8 weights indexed by (m4 << 4) | nibble).
#if defined(__METAL_VERSION__)
constant int8_t qs_hint4_lut_g16[256] = {
#else
static constexpr qs_i8 qs_hint4_lut_g16[256] = {
#endif
     -36,  -27,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   36,
     -42,  -32,  -25,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   25,   32,   42,
     -48,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   22,   28,   36,   48,
     -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54,
     -60,  -45,  -35,  -28,  -21,  -14,   -9,   -3,    3,    9,   14,   21,   28,   35,   45,   60,
     -66,  -50,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66,
     -72,  -55,  -43,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   33,   43,   55,   72,
     -78,  -59,  -46,  -36,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   36,   46,   59,   78,
     -83,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   83,
     -90,  -68,  -54,  -42,  -31,  -22,  -13,   -4,    4,   13,   22,   31,   42,   54,   68,   90,
    -100,  -71,  -57,  -44,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   44,   57,   71,  100,
     -94,  -78,  -61,  -47,  -35,  -25,  -15,   -5,    5,   15,   25,   35,   47,   61,   78,   94,
    -110,  -76,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   76,  110,
    -104,  -84,  -68,  -53,  -40,  -28,  -16,   -5,    5,   16,   28,   40,   53,   68,   84,  104,
    -117,  -88,  -73,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   73,   88,  117,
    -127,  -91,  -75,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   75,   91,  127
};

// Single-owner portable format decode primitives shared by `quickgroup-formats`
// (`qs_formats_decode.qk.hpp`) and `quickgroup-nax-bf16` (`nax_bf16_formats_loaders.qkh.hpp`).
QS_FUNC QS_FORCEINLINE qs_u16 qs_fmt_read_u16_le(QS_GLOBAL_CONST_PTR(qs_u8) p) {
    return (qs_u16)((qs_u32)p[0] | ((qs_u32)p[1] << 8u));
}

QS_FUNC QS_FORCEINLINE float qs_fmt_f16_bits_to_f32(qs_u16 bits) {
#if defined(__METAL_VERSION__)
    return float(as_type<half>(bits));
#else
    qs_f16 h;
    h.bits = bits;
    return qs_f16_to_f32(h);
#endif
}

// Single-owner OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mant, no Inf, 0x7F/0xFF=NaN) -> f32.
QS_FUNC QS_FORCEINLINE float qs_fmt_fp8_e4m3_to_f32(qs_u8 bits) {
    const qs_u32 sign = ((qs_u32)(bits & 0x80u)) << 24u;
    const qs_u32 exp = (qs_u32)((bits >> 3u) & 0x0Fu);
    const qs_u32 mant = (qs_u32)(bits & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) {
        return qs_bits_to_f32(0x7fc00000u);
    }
    if (exp == 0u) {
        const qs_u32 mag_bits = qs_f32_to_bits((float)mant * 0.001953125f);
        return qs_bits_to_f32(sign | mag_bits);
    }
    return qs_bits_to_f32(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

// Single-owner OCP FP8 E4M3FN encode: exact RNE, finite saturation at 448.0 (no Inf),
// subnormals exact, sign of -0 preserved.
QS_FUNC QS_FORCEINLINE qs_u8 qs_fmt_f32_to_fp8_e4m3(float x) {
    const qs_u32 bits = qs_f32_to_bits(x);
    const qs_u32 sign = (bits >> 24u) & 0x80u;
    const qs_u32 mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return (qs_u8)(sign | 0x7Fu); // NaN
    if (mag >= 0x43E00000u) return (qs_u8)(sign | 0x7Eu); // saturate >= 448.0 (incl. Inf)
    if (mag < 0x3C800000u) {
        return (qs_u8)(sign | (qs_u32)qs_rint_rne(qs_fabs(x) * 512.0f));
    }
    const qs_u32 rounded = (mag + 0x7FFFFu + ((mag >> 20u) & 1u)) >> 20u;
    return (qs_u8)(sign | (rounded - 960u));
}

#if defined(__METAL_VERSION__)
// Metal pairwise OCP FP8 E4M3FN decode from bits [7:0] and [23:16] of `w`, each scaled by 2^-8.
QS_FUNC QS_FORCEINLINE half2 qs_fmt_fp8_e4m3x2_to_half2_x2m8(qs_u32 w) {
    const qs_u32 v = w & 0x007F007Fu;
    return as_type<half2>((v << 7) | (((v + 0x00010001u) & 0x00800080u) << 7) | ((w & 0x00800080u) << 8));
}

// Metal 4-lane OCP FP8 E4M3FN decode from little-endian uint32 `w` into float4.
QS_FUNC QS_FORCEINLINE float4 qs_fmt_fp8_e4m3x4_to_f32x4(qs_u32 w) {
    const half2 p02 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w);
    const half2 p13 = qs_fmt_fp8_e4m3x2_to_half2_x2m8(w >> 8);
    return float4(float(p02.x), float(p13.x), float(p02.y), float(p13.y)) * 256.0f;
}
#endif

// Single-owner GGUF Q4_0 (18-byte block: f16 d + 16B split-half nibbles) decode primitives.
struct QsGgufQ40Pair {
    float lo;
    float hi;
};

QS_FUNC QS_FORCEINLINE float qs_gguf_q4_0_read_scale(QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr) {
    return qs_fmt_f16_bits_to_f32(qs_fmt_read_u16_le(blk_ptr));
}

QS_FUNC QS_FORCEINLINE QsGgufQ40Pair qs_gguf_q4_0_decode_pair(qs_u8 packed, float d) {
    const qs_i32 q_lo = (qs_i32)(packed & 0x0Fu) - 8;
    const qs_i32 q_hi = (qs_i32)((packed >> 4u) & 0x0Fu) - 8;
    QsGgufQ40Pair out;
    out.lo = (float)q_lo * d;
    out.hi = (float)q_hi * d;
    return out;
}

QS_FUNC QS_FORCEINLINE float qs_gguf_q4_0_decode_elem(
    QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
    qs_u32 elem_in_blk
) {
    const float d = qs_gguf_q4_0_read_scale(blk_ptr);
    const QsGgufQ40Pair pair = qs_gguf_q4_0_decode_pair(blk_ptr[2u + (elem_in_blk & 15u)], d);
    return (elem_in_blk < 16u) ? pair.lo : pair.hi;
}

// Single-owner GGUF Q8_0 (34-byte block: f16 d + 32B signed i8) decode primitives.
QS_FUNC QS_FORCEINLINE float qs_gguf_q8_0_read_scale(QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr) {
    return qs_fmt_f16_bits_to_f32(qs_fmt_read_u16_le(blk_ptr));
}

QS_FUNC QS_FORCEINLINE float qs_gguf_q8_0_decode_val(qs_i8 q, float d) {
    return (float)q * d;
}

QS_FUNC QS_FORCEINLINE float qs_gguf_q8_0_decode_elem(
    QS_GLOBAL_CONST_PTR(qs_u8) blk_ptr,
    qs_u32 elem_in_blk
) {
    const float d = qs_gguf_q8_0_read_scale(blk_ptr);
    return qs_gguf_q8_0_decode_val((qs_i8)blk_ptr[2u + elem_in_blk], d);
}

// Single-owner 16x16 HINT4M group-32 lookup table (int8 weights indexed by (m4 << 4) | nibble).
#if defined(__METAL_VERSION__)
constant int8_t qs_hint4_lut_g32[256] = {
#else
static constexpr qs_i8 qs_hint4_lut_g32[256] = {
#endif
     -56,  -42,  -33,  -26,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   26,   33,   42,   56,
     -61,  -46,  -36,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   36,   46,   61,
     -65,  -49,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   49,   65,
     -70,  -53,  -42,  -32,  -24,  -17,  -10,   -3,    3,   10,   17,   24,   32,   42,   53,   70,
     -74,  -57,  -44,  -34,  -26,  -18,  -11,   -4,    4,   11,   18,   26,   34,   44,   57,   74,
     -80,  -60,  -47,  -37,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   37,   47,   60,   80,
     -82,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   82,
     -89,  -67,  -53,  -41,  -31,  -21,  -13,   -4,    4,   13,   21,   31,   41,   53,   67,   89,
     -92,  -71,  -56,  -43,  -32,  -23,  -13,   -4,    4,   13,   23,   32,   43,   56,   71,   92,
     -98,  -75,  -58,  -45,  -34,  -24,  -14,   -5,    5,   14,   24,   34,   45,   58,   75,   98,
    -103,  -78,  -61,  -47,  -36,  -25,  -15,   -5,    5,   15,   25,   36,   47,   61,   78,  103,
    -108,  -82,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   82,  108,
    -111,  -88,  -67,  -52,  -39,  -27,  -16,   -5,    5,   16,   27,   39,   52,   67,   88,  111,
    -127,  -83,  -68,  -54,  -41,  -28,  -17,   -6,    6,   17,   28,   41,   54,   68,   83,  127,
    -116,  -92,  -72,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   72,   92,  116,
    -127,  -97,  -73,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   73,   97,  127
};

// Single-owner 256x16 HINT4XL group-16 M8 lookup table (int8 weights, g16-m8-v1,
// sha256=5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc).
#if defined(__METAL_VERSION__)
constant int8_t qs_hint4_lut_g16_m8[4096] __attribute__((aligned(16))) = {
#else
alignas(16) static constexpr qs_i8 qs_hint4_lut_g16_m8[4096] = {
#endif
     -20,  -15,  -12,   -9,   -7,   -5,   -3,   -1,    1,    3,    5,    7,    9,   12,   15,   20,
     -21,  -16,  -12,  -10,   -7,   -5,   -3,   -1,    1,    3,    5,    7,   10,   12,   16,   21,
     -21,  -16,  -13,  -10,   -7,   -5,   -3,   -1,    1,    3,    5,    7,   10,   13,   16,   21,
     -22,  -16,  -13,  -10,   -7,   -5,   -3,   -1,    1,    3,    5,    7,   10,   13,   16,   22,
     -22,  -17,  -13,  -10,   -8,   -5,   -3,   -1,    1,    3,    5,    8,   10,   13,   17,   22,
     -22,  -17,  -13,  -10,   -8,   -5,   -3,   -1,    1,    3,    5,    8,   10,   13,   17,   22,
     -23,  -17,  -14,  -10,   -8,   -5,   -3,   -1,    1,    3,    5,    8,   10,   14,   17,   23,
     -23,  -18,  -14,  -11,   -8,   -6,   -3,   -1,    1,    3,    6,    8,   11,   14,   18,   23,
     -24,  -18,  -14,  -11,   -8,   -6,   -3,   -1,    1,    3,    6,    8,   11,   14,   18,   24,
     -24,  -18,  -14,  -11,   -8,   -6,   -3,   -1,    1,    3,    6,    8,   11,   14,   18,   24,
     -25,  -17,  -14,  -11,   -8,   -6,   -3,   -1,    1,    3,    6,    8,   10,   15,   19,   25,
     -25,  -19,  -15,  -11,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   11,   15,   19,   25,
     -25,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   25,
     -26,  -20,  -15,  -12,   -9,   -7,   -4,   -1,    1,    4,    6,    9,   12,   15,   20,   26,
     -26,  -20,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   20,   26,
     -26,  -20,  -16,  -13,  -10,   -6,   -3,   -1,    2,    4,    7,    8,   11,   17,   20,   28,
     -27,  -20,  -16,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   16,   20,   27,
     -26,  -21,  -16,  -14,  -10,   -6,   -4,   -2,    1,    3,    7,   10,   14,   16,   21,   27,
     -29,  -21,  -15,  -13,  -10,   -7,   -3,   -1,    1,    5,    7,   10,   13,   15,   21,   28,
     -27,  -21,  -17,  -13,  -10,   -7,   -4,   -1,    1,    4,    7,   10,   13,   17,   21,   29,
     -29,  -22,  -17,  -13,  -10,   -7,   -4,   -1,    1,    4,    7,   10,   13,   17,   22,   29,
     -29,  -22,  -17,  -13,  -10,   -7,   -4,   -1,    1,    4,    7,   10,   13,   17,   22,   29,
     -30,  -22,  -17,  -14,  -10,   -7,   -4,   -1,    1,    4,    7,   10,   14,   18,   22,   30,
     -30,  -23,  -18,  -15,  -10,   -7,   -4,   -1,    1,    4,    7,   10,   14,   18,   24,   30,
     -30,  -24,  -19,  -14,  -10,   -7,   -4,   -1,    1,    4,    7,   10,   14,   18,   23,   28,
     -33,  -23,  -18,  -14,  -11,   -7,   -4,   -1,    1,    4,    7,   11,   14,   18,   23,   31,
     -31,  -24,  -18,  -14,  -11,   -7,   -4,   -1,    1,    4,    8,   11,   14,   18,   25,   31,
     -32,  -24,  -19,  -15,  -11,   -8,   -4,   -1,    1,    4,    8,   11,   15,   19,   24,   32,
     -32,  -24,  -19,  -16,  -11,   -8,   -5,   -2,    2,    5,    8,   11,   15,   19,   24,   32,
     -32,  -26,  -19,  -15,  -11,   -8,   -5,   -2,    2,    5,    8,   11,   15,   19,   27,   32,
     -33,  -25,  -19,  -15,  -11,   -8,   -5,   -2,    1,    5,    8,   11,   15,   18,   25,   34,
     -33,  -25,  -20,  -15,  -11,   -8,   -5,   -2,    2,    5,    8,   11,   15,   20,   25,   33,
     -34,  -26,  -20,  -15,  -12,   -8,   -5,   -2,    2,    5,    8,   12,   15,   20,   26,   34,
     -34,  -26,  -20,  -16,  -12,   -8,   -5,   -2,    2,    5,    8,   12,   16,   20,   26,   34,
     -35,  -26,  -19,  -16,  -12,   -8,   -5,   -2,    2,    5,    8,   12,   15,   19,   26,   37,
     -35,  -26,  -21,  -16,  -12,   -8,   -5,   -2,    2,    5,    8,   12,   16,   22,   26,   35,
     -35,  -30,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   35,
     -36,  -27,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   39,
     -36,  -27,  -21,  -17,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   17,   21,   27,   36,
     -37,  -28,  -22,  -17,  -13,   -9,   -5,   -2,    2,    5,    9,   13,   17,   22,   28,   37,
     -37,  -28,  -22,  -17,  -13,   -9,   -5,   -2,    2,    5,    9,   13,   17,   22,   28,   37,
     -37,  -28,  -22,  -17,  -13,   -9,   -5,   -2,    2,    5,    9,   13,   17,   22,   28,   37,
     -38,  -29,  -22,  -17,  -13,   -9,   -5,   -2,    2,    5,    9,   13,   17,   22,   29,   38,
     -38,  -29,  -24,  -18,  -13,   -9,   -5,   -2,    2,    5,    9,   13,   18,   23,   29,   36,
     -41,  -28,  -23,  -18,  -13,   -9,   -6,   -2,    2,    6,    9,   13,   18,   23,   29,   39,
     -36,  -30,  -23,  -18,  -14,   -9,   -6,   -2,    2,    6,    9,   14,   18,   23,   30,   39,
     -40,  -30,  -23,  -18,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   18,   23,   30,   40,
     -40,  -30,  -25,  -18,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   18,   25,   30,   40,
     -39,  -32,  -24,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   24,   32,   39,
     -41,  -31,  -24,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   24,   31,   45,
     -44,  -31,  -24,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   24,   31,   39,
     -42,  -32,  -27,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   25,   32,   42,
     -42,  -32,  -25,  -19,  -15,  -10,   -6,   -2,    2,    6,   10,   15,   19,   25,   32,   42,
     -41,  -32,  -25,  -20,  -15,  -10,   -6,   -2,    2,    6,   10,   15,   20,   25,   32,   41,
     -44,  -31,  -25,  -20,  -15,  -10,   -6,   -2,    2,    6,   10,   15,   20,   25,   32,   44,
     -41,  -34,  -26,  -20,  -15,  -10,   -6,   -2,    2,    6,   10,   15,   20,   26,   34,   43,
     -44,  -33,  -26,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   26,   33,   44,
     -44,  -33,  -26,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   26,   33,   44,
     -45,  -34,  -26,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   26,   34,   49,
     -45,  -34,  -27,  -21,  -16,  -11,   -6,   -2,    2,    6,   11,   16,   21,   27,   34,   45,
     -45,  -34,  -27,  -21,  -16,  -11,   -6,   -2,    2,    6,   11,   16,   21,   27,   34,   45,
     -46,  -35,  -27,  -21,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   21,   27,   38,   46,
     -46,  -38,  -27,  -21,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   21,   27,   35,   46,
     -47,  -34,  -28,  -21,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   21,   28,   34,   47,
     -46,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   23,   28,   36,   43,
     -54,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   22,   28,   36,   49,
     -48,  -36,  -28,  -22,  -17,  -12,   -7,   -2,    2,    7,   12,   17,   22,   28,   34,   48,
     -47,  -38,  -30,  -22,  -17,  -12,   -7,   -2,    2,    7,   12,   17,   22,   30,   38,   46,
     -48,  -37,  -29,  -21,  -17,  -12,   -7,   -2,    2,    7,   12,   17,   21,   29,   37,   53,
     -45,  -37,  -29,  -24,  -17,  -12,   -7,   -2,    2,    7,   12,   17,   24,   29,   37,   49,
     -50,  -38,  -28,  -23,  -17,  -12,   -7,   -2,    2,    7,   12,   17,   23,   28,   38,   50,
     -50,  -38,  -32,  -23,  -17,  -12,   -7,   -2,    2,    7,   12,   17,   23,   32,   38,   47,
     -50,  -38,  -30,  -23,  -17,  -12,   -7,   -2,    2,    7,   12,   17,   23,   30,   38,   50,
     -51,  -40,  -30,  -23,  -18,  -12,   -7,   -2,    2,    7,   12,   18,   22,   30,   42,   51,
     -49,  -41,  -30,  -25,  -18,  -12,   -7,   -2,    2,    7,   12,   18,   25,   30,   39,   49,
     -52,  -38,  -33,  -24,  -18,  -12,   -7,   -2,    2,    7,   12,   18,   24,   31,   38,   52,
     -52,  -37,  -31,  -24,  -18,  -13,   -7,   -2,    2,    7,   13,   18,   24,   31,   37,   52,
     -53,  -40,  -31,  -24,  -18,  -13,   -7,   -2,    2,    7,   13,   18,   24,   31,   44,   53,
     -53,  -40,  -31,  -24,  -18,  -13,   -8,   -2,    2,    8,   13,   18,   24,   31,   40,   53,
     -55,  -40,  -33,  -25,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   25,   33,   40,   49,
     -52,  -44,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   20,   25,   32,   41,   52,
     -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54,
     -56,  -39,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   39,   56,
     -50,  -42,  -35,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   35,   42,   53,
     -55,  -42,  -33,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   33,   42,   55,
     -61,  -41,  -33,  -26,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   26,   33,   41,   59,
     -54,  -45,  -33,  -26,  -19,  -14,   -8,   -3,    3,    8,   14,   19,   26,   33,   45,   54,
     -57,  -42,  -36,  -26,  -20,  -14,   -8,   -3,    3,    8,   14,   20,   26,   34,   41,   57,
     -57,  -43,  -34,  -26,  -20,  -14,   -8,   -3,    3,    8,   14,   20,   26,   34,   43,   57,
     -58,  -44,  -33,  -25,  -20,  -14,   -8,   -3,    3,    8,   14,   20,   25,   33,   44,   64,
     -58,  -44,  -33,  -28,  -20,  -14,   -8,   -3,    3,    8,   14,   20,   28,   33,   44,   58,
     -55,  -44,  -36,  -27,  -20,  -14,   -8,   -3,    3,    8,   14,   20,   27,   37,   44,   56,
     -59,  -47,  -35,  -27,  -19,  -14,   -8,   -3,    3,    8,   14,   19,   27,   35,   50,   59,
     -59,  -45,  -35,  -27,  -20,  -14,   -8,   -3,    3,    8,   14,   20,   27,   35,   45,   59,
     -67,  -45,  -35,  -27,  -21,  -14,   -8,   -3,    3,    8,   14,   21,   27,   35,   42,   61,
     -60,  -44,  -37,  -29,  -21,  -14,   -9,   -3,    3,    9,   14,   21,   29,   37,   44,   60,
     -57,  -48,  -36,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   36,   48,   57,
     -63,  -43,  -34,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   46,   67,
     -61,  -51,  -36,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   36,   44,   61,
     -62,  -47,  -39,  -27,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   27,   37,   47,   62,
     -61,  -47,  -37,  -31,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   31,   37,   47,   57,
     -64,  -45,  -37,  -29,  -22,  -15,   -9,   -3,    3,    9,   15,   23,   29,   37,   45,   64,
     -62,  -50,  -36,  -29,  -22,  -15,   -9,   -3,    3,    9,   15,   22,   29,   36,   50,   62,
     -58,  -48,  -40,  -29,  -22,  -15,   -9,   -3,    3,    9,   15,   22,   29,   40,   48,   59,
     -71,  -47,  -38,  -28,  -22,  -15,   -9,   -3,    3,    9,   15,   22,   28,   38,   47,   69,
     -62,  -54,  -38,  -31,  -22,  -15,   -9,   -3,    3,    9,   15,   22,   31,   38,   51,   62,
     -67,  -49,  -37,  -30,  -22,  -16,   -9,   -3,    3,    9,   16,   22,   30,   37,   49,   67,
     -65,  -48,  -40,  -30,  -22,  -16,   -9,   -3,    3,    9,   16,   22,   30,   41,   48,   63,
     -66,  -50,  -39,  -30,  -25,  -16,   -9,   -3,    3,    9,   16,   25,   30,   39,   50,   66,
     -66,  -50,  -39,  -28,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66,
     -66,  -50,  -39,  -33,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66,
     -71,  -51,  -40,  -31,  -23,  -16,   -8,   -3,    3,    8,   16,   23,   33,   40,   51,   61,
     -60,  -51,  -40,  -31,  -23,  -16,  -11,   -3,    3,   11,   16,   23,   31,   40,   51,   64,
     -72,  -49,  -39,  -31,  -23,  -16,  -10,   -3,    3,   10,   16,   23,   31,   39,   49,   75,
     -68,  -51,  -40,  -31,  -23,  -16,  -10,   -3,    3,   10,   16,   23,   31,   40,   51,   68,
     -63,  -52,  -42,  -31,  -24,  -16,  -10,   -3,    3,   10,   16,   24,   31,   42,   55,   65,
     -69,  -50,  -41,  -34,  -24,  -18,  -10,   -3,    3,   10,   17,   24,   33,   41,   50,   69,
     -69,  -52,  -41,  -32,  -24,  -17,  -10,   -3,    3,   10,   17,   24,   32,   41,   52,   69,
     -70,  -57,  -39,  -32,  -24,  -17,  -10,   -3,    3,   10,   17,   24,   32,   39,   55,   70,
     -65,  -53,  -44,  -32,  -24,  -17,  -10,   -3,    3,   10,   17,   24,   32,   44,   53,   63,
     -76,  -51,  -42,  -31,  -24,  -17,  -10,   -3,    3,   10,   17,   24,   31,   42,   51,   74,
     -65,  -55,  -42,  -34,  -23,  -17,  -10,   -3,    3,   10,   17,   23,   34,   42,   57,   68,
     -69,  -54,  -42,  -35,  -27,  -17,  -10,   -3,    3,   10,   17,   27,   33,   42,   54,   68,
     -72,  -52,  -45,  -33,  -26,  -17,  -10,   -3,    3,   10,   17,   25,   33,   45,   52,   72,
     -68,  -57,  -45,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   33,   45,   57,   68,
     -79,  -55,  -43,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   32,   43,   55,   83,
     -73,  -53,  -43,  -36,  -25,  -18,  -10,   -3,    3,   10,   18,   25,   34,   43,   53,   78,
     -72,  -58,  -43,  -36,  -25,  -18,  -10,   -3,    3,   10,   18,   25,   34,   43,   60,   72,
     -69,  -55,  -43,  -31,  -24,  -16,   -9,   -5,    0,    9,   16,   28,   36,   42,   56,   79,
     -83,  -54,  -47,  -34,  -25,  -19,  -12,   -5,    4,   10,   20,   27,   34,   44,   57,   74,
     -79,  -54,  -42,  -32,  -25,  -17,  -11,   -1,    4,   10,   19,   25,   37,   46,   54,   70,
     -75,  -62,  -47,  -35,  -24,  -17,   -9,   -1,    6,   12,   18,   26,   33,   44,   56,   70,
     -71,  -60,  -48,  -37,  -24,  -17,  -10,   -4,    5,   11,   18,   24,   36,   47,   58,   73,
     -76,  -60,  -42,  -33,  -27,  -18,   -8,   -2,    5,   11,   16,   28,   35,   42,   53,   76,
     -72,  -60,  -44,  -32,  -25,  -19,  -10,   -4,    1,    8,   19,   25,   36,   44,   56,   74,
     -78,  -56,  -46,  -36,  -25,  -16,  -11,   -3,    4,   12,   18,   27,   35,   46,   63,   74,
     -77,  -58,  -47,  -38,  -30,  -20,  -11,   -5,    3,   14,   21,   26,   32,   47,   55,   76,
     -78,  -56,  -49,  -35,  -28,  -21,   -9,   -2,    4,   14,   20,   30,   39,   47,   57,   76,
     -78,  -61,  -44,  -34,  -28,  -20,  -14,   -6,    3,   14,   22,   28,   37,   46,   55,   77,
     -72,  -60,  -48,  -38,  -27,  -21,   -8,   -1,    4,   11,   21,   27,   36,   45,   59,   80,
     -84,  -65,  -45,  -37,  -26,  -20,  -11,   -5,    3,   12,   18,   28,   38,   46,   57,   79,
     -74,  -57,  -46,  -37,  -30,  -19,  -12,   -3,    6,   12,   21,   28,   36,   49,   62,   82,
     -74,  -63,  -48,  -34,  -28,  -21,  -10,   -2,    6,   13,   19,   25,   39,   46,   62,   82,
     -76,  -65,  -44,  -36,  -28,  -17,   -9,   -4,    2,   11,   18,   26,   35,   45,   65,   79,
     -84,  -63,  -49,  -38,  -29,  -16,   -8,   -1,    6,   11,   17,   26,   34,   51,   59,   80,
     -83,  -58,  -50,  -37,  -25,  -18,   -9,   -1,    6,   14,   20,   29,   39,   47,   64,   85,
     -82,  -63,  -46,  -36,  -30,  -23,  -14,   -4,    2,   12,   20,   31,   39,   46,   64,   83,
     -82,  -61,  -49,  -37,  -30,  -19,   -9,   -1,    4,   11,   21,   28,   40,   48,   60,   74,
     -79,  -67,  -50,  -35,  -26,  -18,  -12,   -6,    6,   13,   22,   28,   36,   50,   60,   83,
     -90,  -64,  -52,  -35,  -27,  -20,  -13,   -3,    3,   12,   18,   27,   38,   46,   64,   77,
     -88,  -60,  -47,  -36,  -26,  -18,  -11,   -4,    7,   15,   21,   31,   40,   52,   66,   81,
     -79,  -60,  -50,  -41,  -31,  -23,  -13,   -7,    2,   10,   20,   27,   41,   48,   67,   82,
     -83,  -68,  -51,  -38,  -32,  -22,  -15,   -6,    1,    9,   20,   28,   39,   54,   67,   81,
     -80,  -61,  -50,  -39,  -31,  -19,  -14,   -6,    6,   13,   19,   26,   37,   52,   64,   89,
     -78,  -62,  -53,  -42,  -28,  -21,  -11,   -5,    2,    9,   19,   30,   36,   52,   63,   84,
     -84,  -60,  -50,  -37,  -30,  -23,  -10,   -2,    6,   15,   20,   27,   40,   52,   62,   86,
     -90,  -64,  -49,  -42,  -30,  -20,  -13,   -3,    7,   14,   22,   32,   39,   50,   60,   88,
     -90,  -61,  -51,  -38,  -32,  -23,  -13,   -7,    4,   13,   22,   28,   38,   51,   66,   91,
     -79,  -67,  -53,  -42,  -27,  -20,  -10,   -3,    4,   10,   21,   29,   41,   48,   61,   90,
     -86,  -64,  -51,  -41,  -31,  -22,  -11,   -4,    3,   10,   21,   28,   38,   50,   72,   87,
     -86,  -70,  -53,  -38,  -28,  -20,  -11,   -5,    2,    9,   19,   32,   43,   49,   66,   81,
     -84,  -70,  -51,  -43,  -28,  -18,  -11,   -5,    5,   12,   23,   32,   40,   53,   68,   84,
     -95,  -67,  -54,  -37,  -28,  -21,  -14,   -3,    4,   10,   22,   30,   37,   54,   67,   90,
     -86,  -66,  -53,  -42,  -30,  -24,  -15,   -4,    7,   15,   23,   29,   39,   49,   72,   89,
     -96,  -64,  -50,  -38,  -31,  -23,  -12,   -6,    1,   13,   21,   30,   38,   55,   66,   97,
     -88,  -64,  -51,  -40,  -33,  -19,  -12,   -5,    3,   12,   19,   29,   44,   55,   69,   91,
     -95,  -66,  -55,  -41,  -33,  -23,  -14,   -5,    4,   10,   21,   33,   41,   53,   63,   85,
     -84,  -68,  -57,  -39,  -29,  -23,  -16,   -3,    3,   15,   22,   30,   43,   50,   63,   94,
     -81,  -66,  -57,  -44,  -32,  -21,  -10,   -2,    5,   14,   21,   28,   42,   51,   70,   97,
     -97,  -72,  -56,  -44,  -31,  -21,  -10,   -3,    7,   15,   23,   30,   42,   58,   71,   85,
     -88,  -67,  -56,  -45,  -34,  -22,  -15,   -7,    1,   12,   21,   31,   42,   56,   67,   90,
     -90,  -74,  -49,  -39,  -31,  -20,  -13,   -1,    5,   11,   19,   31,   44,   52,   70,   87,
     -93,  -75,  -51,  -42,  -30,  -24,  -15,   -6,    4,   16,   23,   32,   45,   53,   65,   93,
     -86,  -72,  -57,  -43,  -30,  -23,  -11,   -4,    5,   14,   22,   32,   46,   54,   73,   95,
     -95,  -66,  -56,  -45,  -34,  -25,  -14,   -7,    4,   16,   25,   34,   41,   52,   72,   96,
     -90,  -75,  -52,  -43,  -32,  -22,  -13,   -1,    6,   12,   24,   31,   42,   56,   76,   89,
     -94,  -73,  -53,  -43,  -30,  -21,  -13,   -2,    6,   15,   26,   34,   45,   57,   67,  103,
     -93,  -69,  -52,  -41,  -34,  -24,  -14,   -6,    1,   15,   25,   31,   42,   60,   73,   95,
     -89,  -73,  -53,  -41,  -32,  -25,  -14,   -5,    2,   10,   21,   36,   44,   58,   72,   99,
    -104,  -76,  -55,  -42,  -33,  -22,  -12,   -3,    6,   16,   22,   32,   42,   55,   66,   96,
    -100,  -69,  -55,  -45,  -33,  -22,  -15,   -6,    1,   14,   23,   33,   41,   53,   74,  105,
     -93,  -78,  -56,  -41,  -31,  -23,  -14,   -6,    2,   15,   23,   33,   47,   59,   78,   91,
     -92,  -73,  -58,  -45,  -36,  -20,  -13,   -6,    8,   14,   20,   33,   41,   57,   77,   91,
     -93,  -70,  -58,  -47,  -36,  -25,  -16,   -2,    5,   12,   25,   33,   47,   59,   78,   96,
    -110,  -74,  -59,  -43,  -34,  -23,  -12,   -4,    2,   14,   23,   35,   46,   61,   72,   88,
    -101,  -73,  -59,  -46,  -36,  -21,  -11,   -5,    4,   13,   20,   36,   48,   58,   68,   94,
    -102,  -68,  -56,  -46,  -35,  -23,  -16,   -3,    8,   16,   26,   35,   47,   55,   77,   92,
     -93,  -70,  -61,  -44,  -34,  -24,  -12,   -4,    7,   15,   22,   35,   44,   57,   68,   97,
    -100,  -78,  -58,  -46,  -36,  -24,  -14,   -2,    5,   13,   23,   33,   49,   58,   70,  100,
     -97,  -72,  -61,  -43,  -32,  -25,  -15,   -7,    4,   17,   24,   34,   49,   61,   71,   88,
    -102,  -72,  -61,  -47,  -34,  -24,  -17,   -7,    7,   13,   22,   36,   46,   62,   72,  100,
     -96,  -72,  -58,  -46,  -33,  -25,  -13,   -5,    4,   12,   24,   34,   46,   60,   80,  111,
     -97,  -82,  -64,  -44,  -34,  -22,  -14,   -5,    3,   11,   22,   36,   47,   58,   74,  102,
    -102,  -78,  -63,  -45,  -32,  -25,  -15,   -5,    3,   14,   27,   36,   44,   58,   71,  109,
     -95,  -78,  -57,  -48,  -37,  -26,  -15,   -8,    6,   13,   27,   37,   46,   61,   80,   95,
    -101,  -80,  -64,  -48,  -31,  -22,  -15,   -5,    7,   17,   22,   33,   48,   61,   79,  104,
    -103,  -74,  -64,  -48,  -37,  -27,  -12,   -5,    2,   14,   22,   32,   46,   61,   73,  103,
    -103,  -84,  -59,  -50,  -36,  -27,  -13,   -5,    8,   18,   24,   32,   43,   59,   77,  100,
     -96,  -78,  -60,  -50,  -39,  -25,  -17,   -7,    2,   13,   27,   38,   47,   59,   78,  104,
    -107,  -79,  -58,  -49,  -36,  -23,  -14,   -6,    6,   17,   24,   39,   51,   62,   75,   94,
    -119,  -78,  -59,  -47,  -37,  -23,  -13,   -7,    2,   16,   23,   39,   46,   57,   77,  103,
    -105,  -84,  -58,  -46,  -35,  -22,  -12,   -2,    6,   16,   27,   37,   50,   63,   77,  104,
    -112,  -72,  -58,  -47,  -34,  -26,  -16,   -5,    3,   12,   24,   38,   46,   63,   81,  101,
    -103,  -78,  -58,  -46,  -39,  -26,  -16,   -8,    3,   12,   25,   34,   46,   61,   87,  105,
    -112,  -76,  -66,  -51,  -37,  -22,  -13,   -4,    4,   16,   23,   35,   48,   60,   77,  114,
    -100,  -82,  -66,  -52,  -40,  -25,  -17,   -4,    6,   14,   23,   35,   51,   66,   82,   98,
    -101,  -76,  -64,  -53,  -38,  -24,  -15,   -8,    8,   15,   25,   34,   50,   63,   76,  109,
    -103,  -87,  -67,  -51,  -34,  -24,  -13,   -3,    8,   16,   27,   38,   48,   61,   84,  112,
    -100,  -85,  -60,  -47,  -34,  -25,  -17,   -4,    4,   14,   26,   39,   47,   67,   78,  107,
    -111,  -86,  -65,  -46,  -37,  -25,  -17,   -7,    8,   17,   26,   35,   53,   64,   74,  111,
    -112,  -82,  -67,  -51,  -36,  -27,  -16,   -8,    3,   13,   27,   35,   46,   60,   86,   99,
    -107,  -82,  -64,  -52,  -38,  -24,  -12,   -2,    6,   13,   23,   38,   50,   64,   82,  105,
    -110,  -93,  -60,  -46,  -36,  -26,  -13,   -3,    4,   12,   28,   39,   50,   69,   87,  113,
    -115,  -88,  -65,  -50,  -40,  -27,  -16,   -3,    7,   14,   24,   35,   48,   67,   80,  109,
    -107,  -83,  -63,  -46,  -35,  -27,  -17,   -8,    7,   15,   23,   36,   48,   60,   78,  119,
    -114,  -75,  -64,  -50,  -38,  -26,  -14,   -5,    6,   16,   28,   40,   53,   66,   78,  112,
    -105,  -83,  -66,  -54,  -38,  -26,  -14,   -5,    3,   14,   27,   39,   54,   69,   85,  106,
    -107,  -75,  -64,  -49,  -40,  -28,  -18,   -7,    7,   15,   28,   38,   49,   69,   81,  102,
    -119,  -90,  -62,  -48,  -37,  -24,  -15,   -8,    2,   14,   25,   36,   52,   69,   80,  121,
    -107,  -93,  -66,  -52,  -38,  -29,  -16,   -5,    5,   19,   30,   38,   53,   63,   76,  108,
    -101,  -84,  -66,  -50,  -39,  -27,  -15,   -7,    8,   17,   28,   43,   55,   70,   88,  105,
    -109,  -80,  -70,  -53,  -36,  -25,  -18,   -8,    5,   19,   27,   37,   52,   67,   88,  115,
    -108,  -83,  -67,  -55,  -41,  -30,  -18,   -7,    7,   15,   29,   38,   54,   63,   89,  111,
    -116,  -89,  -68,  -48,  -37,  -29,  -18,   -8,    2,   15,   29,   42,   54,   64,   82,  109,
    -120,  -75,  -63,  -53,  -41,  -24,  -15,   -2,    5,   15,   24,   41,   52,   66,   86,  114,
    -107,  -87,  -71,  -52,  -37,  -25,  -15,   -7,    4,   17,   30,   41,   55,   64,   86,  123,
    -117,  -83,  -71,  -57,  -42,  -25,  -14,   -7,    4,   13,   29,   39,   50,   71,   90,  105,
    -116,  -80,  -69,  -52,  -37,  -30,  -16,   -2,    8,   17,   30,   40,   53,   71,   89,  116,
    -115,  -81,  -68,  -57,  -37,  -26,  -17,   -6,    6,   18,   29,   43,   50,   74,   88,  114,
    -127,  -88,  -71,  -49,  -40,  -25,  -15,   -6,    4,   19,   29,   39,   55,   68,   84,  119,
    -127,  -86,  -67,  -54,  -42,  -29,  -20,   -5,    5,   14,   25,   37,   56,   69,   80,  117,
    -114,  -84,  -70,  -51,  -40,  -30,  -17,   -7,    4,   15,   26,   38,   54,   73,   95,  111,
    -111,  -94,  -73,  -50,  -38,  -30,  -19,   -9,    9,   18,   26,   42,   53,   69,   89,  116,
    -117,  -96,  -68,  -55,  -38,  -27,  -14,   -6,    7,   16,   31,   43,   58,   71,   91,  112,
    -122,  -89,  -73,  -58,  -41,  -25,  -18,   -8,    8,   16,   28,   37,   49,   68,   91,  120,
    -121,  -85,  -75,  -51,  -41,  -25,  -15,   -7,    8,   17,   32,   42,   53,   73,   87,  118,
    -111,  -91,  -67,  -58,  -42,  -32,  -15,   -6,    4,   14,   31,   39,   58,   70,   83,  113,
    -119,  -97,  -74,  -48,  -38,  -28,  -15,   -6,    7,   18,   28,   38,   55,   66,   85,  127,
    -118,  -87,  -74,  -54,  -39,  -30,  -14,   -6,    5,   14,   30,   39,   59,   68,   80,  119,
    -119,  -87,  -74,  -59,  -43,  -31,  -15,   -3,    5,   16,   28,   40,   52,   65,   92,  123,
    -120,  -89,  -74,  -55,  -41,  -28,  -20,   -9,    7,   16,   26,   43,   57,   76,   90,  127,
    -112,  -90,  -67,  -56,  -44,  -32,  -20,   -3,    5,   14,   26,   38,   55,   73,   89,  127,
    -118,  -89,  -74,  -56,  -41,  -31,  -18,   -9,    4,   19,   28,   45,   58,   67,  106,  127,
    -112,  -96,  -67,  -57,  -43,  -29,  -19,   -9,    8,   17,   31,   40,   52,   75,   93,  127,
    -127,  -89,  -66,  -52,  -38,  -27,  -15,   -3,    9,   20,   29,   42,   52,   63,   97,  119,
    -127,  -79,  -65,  -51,  -40,  -30,  -16,   -6,    3,   16,   31,   42,   59,   76,   90,  127,
    -127,  -96,  -70,  -59,  -44,  -31,  -17,   -4,    9,   20,   33,   46,   61,   74,   86,  116,
    -127,  -88,  -74,  -61,  -43,  -27,  -15,   -8,    5,   18,   30,   46,   56,   73,   86,  120,
    -127,  -89,  -77,  -56,  -44,  -33,  -20,   -8,    5,   15,   32,   43,   60,   69,  105,  124,
    -117, -102,  -65,  -55,  -40,  -30,  -18,   -4,    5,   21,   33,   44,   59,   74,   95,  127,
    -123, -102,  -71,  -53,  -42,  -31,  -16,   -4,    7,   17,   30,   44,   55,   82,  100,  122,
    -127,  -91,  -71,  -60,  -43,  -30,  -16,   -6,    7,   15,   27,   41,   52,   78,   94,  118,
    -127,  -94,  -80,  -55,  -42,  -27,  -19,   -3,    7,   20,   32,   41,   54,   79,   95,  127,
    -127,  -92,  -79,  -56,  -47,  -29,  -19,   -6,    5,   16,   26,   44,   62,   74,   94,  118,
    -127, -100,  -79,  -54,  -38,  -27,  -17,   -7,    8,   16,   28,   42,   58,   70,  101,  127,
    -119,  -94,  -77,  -61,  -47,  -31,  -17,   -7,    9,   19,   30,   43,   59,   69,  101,  127
};

// Exact OCP MXFP4 E2M1 x 2 integer table (lossless int8 mapping; paired with 0.5 * e8m0 scale).
#if defined(__METAL_VERSION__)
constant int8_t qs_mxfp4_e2m1_x2_i8[16] = {
#else
static constexpr qs_i8 qs_mxfp4_e2m1_x2_i8[16] = {
#endif
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// 256-entry packed byte -> 2 x int8 (2 * E2M1) lookup table (512B in constant cache).
// Entry b = (hi << 4) | lo stores little-endian u16:
//   low byte  (bits 0..7)  = (uint8_t)qs_mxfp4_e2m1_x2_i8[lo]
//   high byte (bits 8..15) = (uint8_t)qs_mxfp4_e2m1_x2_i8[hi]
// Decodes both nibbles of a packed MXFP4 byte in one lookup with zero shift/mask ALU.
#if defined(__METAL_VERSION__)
constant ushort qs_mxfp4_byte_to_i8x2[256] = {
#else
static constexpr qs_u16 qs_mxfp4_byte_to_i8x2[256] = {
#endif
    0x0000u, 0x0001u, 0x0002u, 0x0003u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0000u, 0x00FFu, 0x00FEu, 0x00FDu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u,
    0x0100u, 0x0101u, 0x0102u, 0x0103u, 0x0104u, 0x0106u, 0x0108u, 0x010Cu, 0x0100u, 0x01FFu, 0x01FEu, 0x01FDu, 0x01FCu, 0x01FAu, 0x01F8u, 0x01F4u,
    0x0200u, 0x0201u, 0x0202u, 0x0203u, 0x0204u, 0x0206u, 0x0208u, 0x020Cu, 0x0200u, 0x02FFu, 0x02FEu, 0x02FDu, 0x02FCu, 0x02FAu, 0x02F8u, 0x02F4u,
    0x0300u, 0x0301u, 0x0302u, 0x0303u, 0x0304u, 0x0306u, 0x0308u, 0x030Cu, 0x0300u, 0x03FFu, 0x03FEu, 0x03FDu, 0x03FCu, 0x03FAu, 0x03F8u, 0x03F4u,
    0x0400u, 0x0401u, 0x0402u, 0x0403u, 0x0404u, 0x0406u, 0x0408u, 0x040Cu, 0x0400u, 0x04FFu, 0x04FEu, 0x04FDu, 0x04FCu, 0x04FAu, 0x04F8u, 0x04F4u,
    0x0600u, 0x0601u, 0x0602u, 0x0603u, 0x0604u, 0x0606u, 0x0608u, 0x060Cu, 0x0600u, 0x06FFu, 0x06FEu, 0x06FDu, 0x06FCu, 0x06FAu, 0x06F8u, 0x06F4u,
    0x0800u, 0x0801u, 0x0802u, 0x0803u, 0x0804u, 0x0806u, 0x0808u, 0x080Cu, 0x0800u, 0x08FFu, 0x08FEu, 0x08FDu, 0x08FCu, 0x08FAu, 0x08F8u, 0x08F4u,
    0x0C00u, 0x0C01u, 0x0C02u, 0x0C03u, 0x0C04u, 0x0C06u, 0x0C08u, 0x0C0Cu, 0x0C00u, 0x0CFFu, 0x0CFEu, 0x0CFDu, 0x0CFCu, 0x0CFAu, 0x0CF8u, 0x0CF4u,
    0x0000u, 0x0001u, 0x0002u, 0x0003u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0000u, 0x00FFu, 0x00FEu, 0x00FDu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u,
    0xFF00u, 0xFF01u, 0xFF02u, 0xFF03u, 0xFF04u, 0xFF06u, 0xFF08u, 0xFF0Cu, 0xFF00u, 0xFFFFu, 0xFFFEu, 0xFFFDu, 0xFFFCu, 0xFFFAu, 0xFFF8u, 0xFFF4u,
    0xFE00u, 0xFE01u, 0xFE02u, 0xFE03u, 0xFE04u, 0xFE06u, 0xFE08u, 0xFE0Cu, 0xFE00u, 0xFEFFu, 0xFEFEu, 0xFEFDu, 0xFEFCu, 0xFEFAu, 0xFEF8u, 0xFEF4u,
    0xFD00u, 0xFD01u, 0xFD02u, 0xFD03u, 0xFD04u, 0xFD06u, 0xFD08u, 0xFD0Cu, 0xFD00u, 0xFDFFu, 0xFDFEu, 0xFDFDu, 0xFDFCu, 0xFDFAu, 0xFDF8u, 0xFDF4u,
    0xFC00u, 0xFC01u, 0xFC02u, 0xFC03u, 0xFC04u, 0xFC06u, 0xFC08u, 0xFC0Cu, 0xFC00u, 0xFCFFu, 0xFCFEu, 0xFCFDu, 0xFCFCu, 0xFCFAu, 0xFCF8u, 0xFCF4u,
    0xFA00u, 0xFA01u, 0xFA02u, 0xFA03u, 0xFA04u, 0xFA06u, 0xFA08u, 0xFA0Cu, 0xFA00u, 0xFAFFu, 0xFAFEu, 0xFAFDu, 0xFAFCu, 0xFAFAu, 0xFAF8u, 0xFAF4u,
    0xF800u, 0xF801u, 0xF802u, 0xF803u, 0xF804u, 0xF806u, 0xF808u, 0xF80Cu, 0xF800u, 0xF8FFu, 0xF8FEu, 0xF8FDu, 0xF8FCu, 0xF8FAu, 0xF8F8u, 0xF8F4u,
    0xF400u, 0xF401u, 0xF402u, 0xF403u, 0xF404u, 0xF406u, 0xF408u, 0xF40Cu, 0xF400u, 0xF4FFu, 0xF4FEu, 0xF4FDu, 0xF4FCu, 0xF4FAu, 0xF4F8u, 0xF4F4u
};

// Locked #181/#111/#223 5-slot StorageRefs loader parameter block with per-slot expert/row strides.
struct QsLoaderParams {
    QS_GLOBAL_CONST_PTR(qs_u8) data;
    QS_GLOBAL_CONST_PTR(qs_u8) scales;
    QS_GLOBAL_CONST_PTR(qs_u8) biases_or_zeros;
    QS_GLOBAL_CONST_PTR(qs_u8) aux0;
    QS_GLOBAL_CONST_PTR(qs_u8) aux1;
    qs_u32 rows;
    qs_u32 cols;
    qs_u32 group_size;
    qs_u32 data_row_stride_bytes;
    qs_u32 scales_row_stride_bytes;
    qs_u32 flags;
    qs_u64 expert_stride_bytes[5];
};

// Compile-time type identity and fusion hook tree combinators (#223, strictly C++14).
template <typename A, typename B>
struct qs_is_same {
    QS_STATIC_CONSTEXPR bool value = false;
};
template <typename A>
struct qs_is_same<A, A> {
    QS_STATIC_CONSTEXPR bool value = true;
};

struct QsIdentityHook {
    QS_STATIC_CONSTEXPR bool is_identity = true;
};

template <typename Pro, typename Mid, typename Epi>
struct QsChain {
    typedef Pro prologue_t;
    typedef Mid node_t;
    typedef Epi epilogue_t;
};

// Zero-overhead empty hook primitives for #223 compile-time template slots.
struct QsIdentityPrologue {
    struct Params {};
    static QS_DEVICE QS_FORCEINLINE float apply(float x, qs_u32, qs_u32, QS_CONST_REF(Params)) {
        return x;
    }
};

struct QsIdentityEpilogue {
    struct Params {};
    static QS_DEVICE QS_FORCEINLINE float apply(float x, qs_u32, qs_u32, QS_CONST_REF(Params)) {
        return x;
    }
};

struct qs__offsetof_self_check {
    qs_u32 first;
    qs_u32 second;
};
QS_STATIC_ASSERT(QS_OFFSETOF(qs__offsetof_self_check, first) == 0u, "QS_OFFSETOF first field mismatch");
QS_STATIC_ASSERT(QS_OFFSETOF(qs__offsetof_self_check, second) == 4u, "QS_OFFSETOF second field mismatch");

#endif // QS_KERNEL_H
