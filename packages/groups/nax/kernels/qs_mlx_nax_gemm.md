# qs_mlx_nax_gemm.metal

Shared MLX NAX BF16 GEMM primitives: the `BaseNAXFrag` and `NAXTile` fragment and tile types, the `tile_matmad_nax` loop over `16x32x16` NAX `matmul2d` operations, and the `gemm_loop` K-reduction loop. It has no kernel entry points of its own. `GEMM_COMMON_MSL` in `packages/groups/nax/root.zig` is this file with generated parameter structs inserted after `namespace qs_mlx_steel {`. `buildCollapsedNaxUnit` in `src/metal_units.zig` puts `GEMM_COMMON_MSL` in front of `qs_mlx_nax_gemm_splitk.metal` and `qs_mlx_nax_gemm_fused.metal`.

## Graph
A modified copy of MLX v0.33.0 `steel/gemm/nax.h`, `gemm_nax.h`, `params.h` and `transforms.h`, not stock MLX. The header comment names the change as "self-contained MSL 4.0 shared NAX primitives for Quicksilver MathOrder.mlx". Compared with `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/gemm_nax.h`, the code also differs in these points:
- `gemm_loop` has no `kAlignedK` template argument. It runs the K tail when the run-time value `rem_bk_int = K - gemm_k_iterations_ * BK` is above 0. Stock MLX uses `if constexpr (!kAlignedK)`.
- The A and B offsets in `gemm_loop` are `int64_t`. Stock MLX uses `int`.
- Names change: namespace `qs_mlx_steel`, macros `QS_STEEL_*` and `QS_INSTANTIATE_KERNEL`.
- The parameter structs are not in this file (see below).

The file is a header of primitives, not an entry point.
```mermaid
flowchart LR
  src["qs_mlx_nax_gemm.metal<br/>fragments, tiles, gemm_loop"] --> fused["qs_mlx_nax_gemm_fused.metal<br/>qs_mlx_gemm_fused_nax_impl"]
  src --> splitk["qs_mlx_nax_gemm_splitk.metal<br/>qs_mlx_gemm_splitk_nax_impl"]
  src --> host["packages/groups/nax/root.zig<br/>GEMM_COMMON_MSL"]
```

## Inputs and outputs

The parameter structs are Zig `extern struct`s in `packages/groups/nax/qs_nax_gemm_abi.zig`. `kernel_abi.mslStruct` turns them into MSL. `packages/groups/nax/test/conformance_tests.zig` checks that the `.metal` sources contain no hand-written copy of them.

| Parameter | Fields | Where the MSL goes |
|---|---|---|
| `QsMlxGemmParams` | `M, N, K, lda, ldb, ldd, tiles_n, tiles_m, batch_stride_a, batch_stride_b, batch_stride_d (i64), swizzle_log, gemm_k_iterations_aligned, batch_ndim, _pad` | `COMMON_MSL_HEADER` (this file, fused kernel) and `THIN_MSL_HEADER` (`qs_mlx_nax_gemm_thin.metal`) |
| `QsMlxSplitKParams` | `M, N, K, lda, ldb, ldc, tiles_n, tiles_m, split_k_partitions, split_k_partition_stride, split_k_partition_size, swizzle_log, gemm_k_iterations_aligned, _pad` | `COMMON_MSL_HEADER` (this file, split-K pass 1) |
| `QsMlxSplitKAccumParams` | `k_partitions, partition_stride, ldd, M` | `SPLITK_ACCUM_MSL_HEADER` only (`qs_mlx_nax_splitk_accum.metal`); not inserted into this file |

A and B are `device T*` BF16 matrices; D or C is the output. Layout comes from `lda`, `ldb`, `ldd` and the `transpose_a`, `transpose_b` template arguments.

## Parts that can be swapped
Not built from the KGDAG, so no slots. The tile geometry comes from `metal_units.nax_splitk_tiles` and `metal_units.nax_fused_tiles` in `src/metal_units.zig`; `metal_units.naxGemmFnName` makes the names.

## Dispatch
- Not dispatched directly. It is compiled into each `qs_mlx_nax_gemm_fused` and `qs_mlx_nax_gemm_splitk` entry; see those pages for grid, threadgroup size and threadgroup memory. Zig owner: `GEMM_COMMON_MSL` (see above). Template parameters on `gemm_loop`: `T, SM, SN, SK, BK, transpose_a, transpose_b, kAlignedM, kAlignedN, AccumType`. Chips: Metal 4.0 NAX (`mpp::tensor_ops::matmul2d` with `16, 32, 16` descriptors).

## Exactness
- Math mode: the sidecar `qs_mlx_nax_gemm.metal.unit` holds only `backends = metal` and `modes = precise`. The code runs in the mode of the unit that includes it: `qs_mlx_nax_gemm_fused.metal.unit` and `qs_mlx_nax_gemm_splitk.metal.unit` list `modes = precise, mlx_stock` (`mlx_stock` for the `mlx_abi` caller).
- Order: the main loop steps `BK` with `SK = 32` inner steps and accumulates into FP32 `NAXTile<float, TM, TN>` in `multiply_accumulate` mode. The tail of `rem_bk_int` elements runs in a second loop with `load_safe` zero padding. The section comment says this keeps MLX's `SK = 32` stepping order. The header claims 0-ULP parity with MLX; the GPU test below checks a bound, not bit equality with MLX.

## Tests
- `gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64` in `src/gpu_tests/device_nax.zig` runs `gemm_loop` through all 40 fused and 32 split-K entries (`dispatchFusedTileForTest`, `dispatchSplitkTileForTest`, and `bf16GemmMlxNax` for the fused and split-K shapes). The K values (`bk + 13`, and 1041 for split-K) run the K tail. Each case runs twice and the two outputs must be bit-identical. Each output must be within `2 * gamma_K * sum|x*w|` plus 2 BF16 ULP (relative) of a host reference (`hostRefBf16Gemm`, f32 FMA sums).

## Limits
- Primitive header only; no `[[kernel]]` function, so it cannot be launched standalone. Only BF16 inputs are instantiated: `buildCollapsedNaxUnit` passes `bfloat` as `T` to every `QS_INSTANTIATE_KERNEL`.
- `gemm_loop` runs `gemm_k_iterations_aligned` full `BK` steps, then a `load_safe` tail when `rem_bk_int = K - gemm_k_iterations_ * BK` is `> 0` (a run-time check in the kernel). The fused path passes `K / bk` (`dispatchFusedCoreWithTile`); the split-K kernel passes `partition_k_size / BK` for its partition.
