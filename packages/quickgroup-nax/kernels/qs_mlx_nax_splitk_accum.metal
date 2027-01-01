// Copyright © 2024 Apple Inc.
// From MLX v0.33.0 mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk.h (MIT, see THIRD-PARTY-MLX.txt). Changes: packed QsMlxSplitKAccumParams struct and bounds guard for bf16/f32.
#include "qs_kernel.h"
#include <metal_stdlib>
using namespace metal;

// `QsMlxSplitKAccumParams` is generated from `packages/quickgroup-nax/qs_nax_gemm_abi.zig` (`#519 D1`).

kernel void qs_mlx_gemm_splitk_accum_bf16_f32(
    const device float* C_split [[buffer(0)]],
    device bfloat* D [[buffer(1)]],
    const constant QsMlxSplitKAccumParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (int(gid.x) >= p.ldd || int(gid.y) >= p.M) {
    return;
  }
  const size_t base = size_t(gid.x) + size_t(gid.y) * size_t(p.ldd);
  D += base;
  C_split += base;

  size_t offset = 0;
  float out = 0.0f;
  for (int i = 0; i < p.k_partitions; i++) {
    out += C_split[offset];
    offset += size_t(p.partition_stride);
  }
  D[0] = static_cast<bfloat>(out);
}
