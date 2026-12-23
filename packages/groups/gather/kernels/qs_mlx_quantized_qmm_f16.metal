// Copyright © 2023-2024 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/quantized.metal and gemm_splitk_accum from
// kernels/steel/gemm/kernels/steel_gemm_splitk.h (MIT), verbatim; the kernel bodies come from the
// vendored wheel headers. float16 affine quantized_matmul (qmm_t, qmm_t_splitk, qmm_n, qvm,
// qvm_splitk, and f16 split-K accumulation) for Metal 3.2+ (#579).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

template <
    typename AccT,
    typename OutT,
    typename Epilogue = mlx::steel::TransformNone<OutT, AccT>>
[[kernel]] void gemm_splitk_accum(
    const device AccT* C_split [[buffer(0)]],
    device OutT* D [[buffer(1)]],
    const constant int& k_partitions [[buffer(2)]],
    const constant int& partition_stride [[buffer(3)]],
    const constant int& ldd [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  // Ajust D and C
  D += gid.x + gid.y * size_t(ldd);
  C_split += gid.x + gid.y * size_t(ldd);

  size_t offset = 0;
  AccT out = 0;

  for (int i = 0; i < k_partitions; i++) {
    out += C_split[offset];
    offset += partition_stride;
  }

  // Write output
  D[0] = Epilogue::apply(out);
}

// Mirrors Stock MLX 0.33.0 strided_reduce_general_dispatch(Sum<half>) for affine_qvm_splitk:
// - spk=8: col_reduce_small with ly_count=8 (sequential half addition across partitions 0..7)
// - spk=32: col_reduce_looped with BM=32 (hardware simd_sum(half) across 32 lanes)
[[kernel]] void qvm_splitk_accum_float16_spk_8(
    const device float16_t* C_split [[buffer(0)]],
    device float16_t* D [[buffer(1)]],
    const constant uint& total [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= total) return;
  size_t stride = size_t(total);
  float16_t acc = C_split[gid] + float16_t(0);
  for (uint j = 1; j < 8; j++) {
    float16_t p = C_split[size_t(j) * stride + size_t(gid)] + float16_t(0);
    acc = p + acc;
  }
  D[gid] = acc;
}

[[kernel]] void qvm_splitk_accum_float16_spk_32(
    const device float16_t* C_split [[buffer(0)]],
    device float16_t* D [[buffer(1)]],
    const constant uint& total [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint idx = tgid * 8u + sgi;
  if (idx >= total) return;
  float16_t v = C_split[size_t(lane) * size_t(total) + size_t(idx)] + float16_t(0);
  float16_t acc = metal::simd_sum(v);
  if (lane == 0u) D[idx] = acc;
}

#define instantiate_qmm(name, type, group_size, bits, aligned_n, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_alN_" #aligned_n "_batch_" #batched "_bm_32_bn_32", \
      name,       \
      type,       \
      group_size, \
      bits,       \
      false,      \
      aligned_n,  \
      batched,    \
      32,         \
      32,         \
      32)

#define instantiate_qmm_aligned(name, type, group_size, bits) \
  instantiate_qmm(name, type, group_size, bits, 0, 0)         \
  instantiate_qmm(name, type, group_size, bits, 1, 0)

#define instantiate_qvm(name, type, group_size, bits, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_" #batched, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      batched)

#define instantiate_qvm_splitk(name, type, group_size, bits, split_k) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_spk_" #split_k, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      split_k)

#define qs_qmm_f16(group_size, bits)                                        \
  instantiate_qmm_aligned(affine_qmm_t, float16_t, group_size, bits)        \
  instantiate_qmm_aligned(affine_qmm_t_splitk, float16_t, group_size, bits) \
  instantiate_qmm(affine_qmm_n, float16_t, group_size, bits, 0, 0)          \
  instantiate_qvm(affine_qvm, float16_t, group_size, bits, 0)               \
  instantiate_qvm_splitk(affine_qvm_splitk, float16_t, group_size, bits, 8) \
  instantiate_qvm_splitk(affine_qvm_splitk, float16_t, group_size, bits, 32)

#define qs_qmm_f16_all_bits(group_size) \
  qs_qmm_f16(group_size, 2)             \
  qs_qmm_f16(group_size, 3)             \
  qs_qmm_f16(group_size, 4)             \
  qs_qmm_f16(group_size, 5)             \
  qs_qmm_f16(group_size, 6)             \
  qs_qmm_f16(group_size, 8)

qs_qmm_f16_all_bits(32)
qs_qmm_f16_all_bits(64)
qs_qmm_f16_all_bits(128)
instantiate_kernel("steel_gemm_splitk_accum_float16_float32", gemm_splitk_accum, float, float16_t) // clang-format on
