# qs_mlx_nax_gemm_splitk.metal

Entry-point template for the MLX-order split-K NAX BF16 GEMM: `qs_mlx_gemm_splitk_nax_impl<T, BM, BN, BK, WM, WN, transpose_a, transpose_b, kAlignM, kAlignN, AccumType>`. Each threadgroup computes one `BM x BN` output tile over a K partition `[k_start, k_end)` and writes its FP32 partial sum into the scratch buffer `C` at partition offset `tid.z * split_k_partition_stride`. A second pass, `qs_mlx_gemm_splitk_accum_bf16_f32` in `qs_mlx_nax_splitk_accum.metal`, sums the partitions into BF16. It is the MLX `steel_gemm_splitk_nax.h` case (`selectKind == .splitk`). `src/mlx_nax_gemm.zig` always prepends `qs_mlx_nax_gemm.metal` to this file when it builds `SPLITK_SOURCE`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  a["A bf16 [M, K] (or transposed)"] --> loop["gemm_loop over K partition<br/>NAX 16x32x16 MMA"]
  b["B bf16 [N, K] or [K, N]"] --> loop
  loop --> dt["Dtile store / store_safe"]
  dt --> c["C f32 partials<br/>[partitions, M, N]"]
  c --> acc["qs_mlx_nax_splitk_accum.metal<br/>sum partitions, round to bf16"]
  acc --> d["D bf16 [M, N]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (`buffer(0)`) | T (bfloat) | `[M, K]`; `[K, M]` when `transpose_a` | `lda`, offset by `k_start` and tile row |
| `B` (`buffer(1)`) | T (bfloat) | `[N, K]` when `transpose_b`; `[K, N]` otherwise | `ldb` |
| `C` (`buffer(2)`) | AccumType (float) | `[split_k_partitions, M, N]` | `ldc`, partition stride `split_k_partition_stride` (elements) |
| `params` (`buffer(3)`) | `constant QsMlxSplitKParams*` | 56 bytes | `QsMlxSplitKParams` in `qs_mlx_nax_gemm.metal` |

## Parts that can be swapped

Not built from the KGDAG, so no slots. Tile choices are `metal_units.nax_splitk_tiles` in `src/metal_units.zig`: `64x64x256` (wm 2, wn 2), `128x64x512` (4, 2), `64x128x512` (2, 4), `128x128x512` (4, 4); each with the 8 combinations of `(transpose_b, kAlignM, kAlignN)`; `SPLITK_KERNEL_NAMES` in `src/mlx_nax_gemm.zig` lists all 33 entries including the accumulator.

## Dispatch

- Grid: one-dimensional `(tiles_per_partition * partitions, 1, 1)`; `tile.x` is flattened as `(tid_z, grid_y, grid_x)` with the swizzle undone inside the kernel, where `tn_swizzled = tiles_n << swizzle_log`, `tm_swizzled = ceil(tiles_m / (1 << swizzle_log))`, `tiles_per_partition = tn_swizzled * tm_swizzled`.
- Threadgroup: `(32, wn, wm)` threads, capped by `max_total_threads_per_threadgroup(WM * WN * 32)`.
- Threadgroup memory: none.
- Template arguments: `T, BM, BN, BK, WM, WN, transpose_a, transpose_b, kAlignM, kAlignN, AccumType = float`. `QsMlxSplitKParams.gemm_k_iterations_aligned = part_size / BK`; `partition_k_size = min(k_start + part_size, K) - k_start`.
- Chips: Metal 4.0 NAX (`supportsNax()`).
- Zig dispatch: `dispatchBf16GemmMlxNaxSplitKWithTile` in `src/mlx_nax_gemm.zig` launches this pass then `qs_mlx_gemm_splitk_accum_bf16_f32`; tile from `selectSplitkTile`, partition from `splitKPartitionSize`, partition count from `ceilDiv(K, part)`.

## Exactness

- Math mode: `precise` is the primary mode in `qs_mlx_nax_gemm_splitk.metal.unit` (`mlx_stock` for the `mlx_abi` caller).
- Within each partition the reduction order matches MLX `steel_gemm_splitk_nax.h`: `SK = 32` NAX MMAs inside `BK` steps, FP32 accumulate, remainder handled by `gemm_loop`. Partitions are summed in order `0 .. k_partitions-1` in FP32 by the accumulator before one BF16 rounding. 0-ULP parity with stock MLX.

## Tests

- `gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64` in `src/gpu_tests/device_nax.zig`.
- `splitKPartitionSize and splitKScratchElems match MLX` and `selectSplitkTile and selectFusedTile match MLX matmul.cpp across SKUs` in `src/mlx_nax_gemm.zig`.
- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.

## Limits

- BF16 only. Requires NAX.
- Needs a float32 scratch buffer of at least `split_k_partitions * M * N` elements when this route is chosen; `dispatchBf16GemmMlxNaxSplitKWithTile` rejects a missing scratch (`scratch_opt.?`).
- `split_k_partition_size` must be a multiple of `BK` for the fast loop to cover the partition; the tail `K - iters * BK` is handled by `gemm_loop`.
- The pass-1 kernel writes FP32 partials only; it does not produce a final BF16 output by itself.
