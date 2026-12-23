// Copyright © 2023-2024 Apple Inc.
// Instantiation macros from MLX v0.33.0 kernels/quantized.metal and gemm_splitk_accum from
// kernels/steel/gemm/kernels/steel_gemm_splitk.h (MIT), verbatim; the qmm and qmv kernel bodies come from
// the vendored wheel headers. bf16 affine quantized_matmul, transpose=true, without the tensor
// units: 8-bit matrices, few rows at 6 and 8 bits (#579), and 4-bit/2-bit gs=64 (#1358, #1360).

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

using namespace mlx::steel;

template <
    typename AccT,
    typename OutT,
    typename Epilogue = TransformNone<OutT, AccT>>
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

#define instantiate_qmv(name, type, group_size, bits, batched, partial_rows) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_" #batched "_pr_" #partial_rows "_r_4", \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      batched,        \
      partial_rows,   \
      4)

#define instantiate_qmv_wide(name, type, group_size, bits, vecs_per_tg, k_lanes, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_nv_" #vecs_per_tg "_kl_" #k_lanes "_batch_" #batched, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      vecs_per_tg,    \
      k_lanes,        \
      batched)

#define instantiate_qmv_mma(name, type, group_size, bits, wk, bn, tm) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_wk_" #wk "_bn_" #bn "_tm_" #tm, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      wk,             \
      bn,             \
      tm)

// The kernels dispatch_qmv picks for one x batch: qmv, and qmv_wide with 2 to 8 rows a tile;
// and qmv_mma for 3 to 16 rows of a large matrix.
#define qs_qmv(type, group_size, bits)                                  \
  instantiate_qmv(affine_qmv, type, group_size, bits, 0, 0)             \
  instantiate_qmv(affine_qmv_fast, type, group_size, bits, 0, 0)        \
  instantiate_qmv(affine_qmv_fast, type, group_size, bits, 0, 1)        \
  instantiate_qmv_wide(affine_qmv_wide, type, group_size, bits, 2, 8, 0) \
  instantiate_qmv_wide(affine_qmv_wide, type, group_size, bits, 3, 8, 0) \
  instantiate_qmv_wide(affine_qmv_wide, type, group_size, bits, 4, 8, 0) \
  instantiate_qmv_wide(affine_qmv_wide, type, group_size, bits, 5, 8, 0) \
  instantiate_qmv_wide(affine_qmv_wide, type, group_size, bits, 6, 8, 0) \
  instantiate_qmv_wide(affine_qmv_wide, type, group_size, bits, 7, 8, 0) \
  instantiate_qmv_wide(affine_qmv_wide, type, group_size, bits, 8, 8, 0) \
  instantiate_qmv_mma(affine_qmv_mma, type, group_size, bits, 4, 16, 1) \
  instantiate_qmv_mma(affine_qmv_mma, type, group_size, bits, 4, 16, 2) \
  instantiate_qmv_mma(affine_qmv_mma, type, group_size, bits, 4, 32, 1)

#define instantiate_qmv_quad(name, type, group_size, bits, d, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_d_" #d "_batch_" #batched, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      d,              \
      batched)

qs_qmv(bfloat16_t, 64, 2)
qs_qmv(bfloat16_t, 64, 4)
qs_qmv(bfloat16_t, 64, 6)
qs_qmv(bfloat16_t, 64, 8)
qs_qmv(bfloat16_t, 128, 6)
qs_qmv(bfloat16_t, 128, 8)

instantiate_qmv_quad(affine_qmv_quad, bfloat16_t, 64, 2, 64, 0)
instantiate_qmv_quad(affine_qmv_quad, bfloat16_t, 64, 2, 128, 0)
instantiate_qmv_quad(affine_qmv_quad, bfloat16_t, 64, 4, 64, 0)
instantiate_qmv_quad(affine_qmv_quad, bfloat16_t, 64, 4, 128, 0)

instantiate_qmm_aligned(affine_qmm_t, bfloat16_t, 64, 2)
instantiate_qmm_aligned(affine_qmm_t, bfloat16_t, 64, 4)
instantiate_qmm_aligned(affine_qmm_t, bfloat16_t, 64, 8)
instantiate_qmm_aligned(affine_qmm_t, bfloat16_t, 128, 8)
instantiate_qmm_aligned(affine_qmm_t_splitk, bfloat16_t, 64, 2)
instantiate_qmm_aligned(affine_qmm_t_splitk, bfloat16_t, 64, 4)
instantiate_qmm_aligned(affine_qmm_t_splitk, bfloat16_t, 64, 8)
instantiate_qmm_aligned(affine_qmm_t_splitk, bfloat16_t, 128, 8)
// Adds up the partial sums of every split-K route, with and without the tensor units.
instantiate_kernel("steel_gemm_splitk_accum_bfloat16_float32", gemm_splitk_accum, float, bfloat16_t) // clang-format on
