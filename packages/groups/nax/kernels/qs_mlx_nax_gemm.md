# qs_mlx_nax_gemm.metal

Shared MLX NAX BF16 GEMM primitives: the `BaseNAXFrag` and `NAXTile` fragment and tile types, the `tile_matmad_nax` loop over `16x32x16` NAX `matmul2d` operations, the `gemm_loop` K-reduction loop, and the parameter structs `QsMlxGemmParams`, `QsMlxSplitKParams` and `QsMlxSplitKAccumParams`. It has no kernel entry points of its own; `buildCollapsedNaxUnit` in `src/metal_units.zig` prepends it (`GEMM_COMMON_MSL`, defined in `packages/groups/nax/root.zig`) to the collapsed split-K and fused unit sources built from `qs_mlx_nax_gemm_splitk.metal` and `qs_mlx_nax_gemm_fused.metal`.

## Graph
Stock MLX, kept as it is on purpose. The file is a header of primitives, not an entry point.
```mermaid
flowchart LR
  src["qs_mlx_nax_gemm.metal<br/>fragments, tiles, gemm_loop"] --> fused["qs_mlx_nax_gemm_fused.metal<br/>qs_mlx_gemm_fused_nax_impl"]
  src --> splitk["qs_mlx_nax_gemm_splitk.metal<br/>qs_mlx_gemm_splitk_nax_impl"]
  src --> host["packages/groups/nax/root.zig<br/>GEMM_COMMON_MSL"]
```

## Inputs and outputs

| Parameter | Fields | Use |
|---|---|---|
| `QsMlxGemmParams` | `M, N, K, lda, ldb, ldd, tiles_n, tiles_m, batch_stride_a, batch_stride_b, batch_stride_d (i64), swizzle_log, gemm_k_iterations_aligned, batch_ndim, _pad` | Fused kernel |
| `QsMlxSplitKParams` | `M, N, K, lda, ldb, ldc, tiles_n, tiles_m, split_k_partitions, split_k_partition_stride, split_k_partition_size, swizzle_log, gemm_k_iterations_aligned, _pad` | Split-K pass 1 |
| `QsMlxSplitKAccumParams` | `k_partitions, partition_stride, ldd, M` | Declared here but the split-K accumulator in `qs_mlx_nax_splitk_accum.metal` uses its own struct |

These structs are passed by the two entry templates that include this file. A and B are `device T*` BF16 matrices; D or C is the output. Layout comes from `lda`, `ldb`, `ldd` and the `transpose_a`, `transpose_b` template arguments.

## Parts that can be swapped
Not built from the KGDAG, so no slots. The tile geometry comes from `metal_units.nax_splitk_tiles` and `metal_units.nax_fused_tiles` in `src/metal_units.zig`; `metal_units.naxGemmFnName` makes the names.

## Dispatch
- Not dispatched directly. It is compiled into each `qs_mlx_nax_gemm_fused` and `qs_mlx_nax_gemm_splitk` entry; see those pages for grid, threadgroup size and threadgroup memory. Zig owner: `GEMM_COMMON_MSL` (see above). Template parameters on `gemm_loop`: `T, SM, SN, SK, BK, transpose_a, transpose_b, kAlignedM, kAlignedN, AccumType`. Chips: Metal 4.0 NAX (`mpp::tensor_ops::matmul2d` with `16, 32, 16` descriptors).

## Exactness
- Math mode: the sidecar `qs_mlx_nax_gemm.metal.unit` holds only `backends = metal` and `modes = precise`. The code runs in the mode of the unit that prepends it: `qs_mlx_nax_gemm_fused.metal.unit` and `qs_mlx_nax_gemm_splitk.metal.unit` list `modes = precise, mlx_stock` (`mlx_stock` for the `mlx_abi` caller).
- Accumulation order follows MLX `gemm_nax.h` verbatim: the main loop steps `BK` with `SK = 32` inner steps, accumulating into FP32 `NAXTile<float, TM, TN>` in `multiply_accumulate` mode; the leftover `rem_bk_int = K - gemm_k_iterations_ * BK` runs in a second loop with `load_safe` zero padding. Produces 0-ULP parity with stock MLX.

## Tests
- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`; `mlx_nax_gemm: single-owner tile tables derive exact kernel names and template args` in `src/mlx_nax_gemm.zig`.

## Limits
- Primitive header only; no `[[kernel]]` function, so it cannot be launched standalone. Only BF16 inputs are instantiated: `buildCollapsedNaxUnit` passes `bfloat` as `T` to every `QS_INSTANTIATE_KERNEL`.
- `gemm_loop` runs `gemm_k_iterations_aligned` full `BK` steps, then a `load_safe` tail when `rem_bk_int = K - gemm_k_iterations_ * BK` is `> 0` (a runtime check in the kernel). The fused path passes `K / bk` (`dispatchFusedCoreWithTile`); the split-K kernel passes `partition_k_size / BK` for its partition.
