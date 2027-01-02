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
