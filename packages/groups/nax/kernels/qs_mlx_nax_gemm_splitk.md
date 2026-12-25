# qs_mlx_nax_gemm_splitk.metal

Entry-point template for the MLX-order split-K NAX BF16 GEMM: `qs_mlx_gemm_splitk_nax_impl<T, BM, BN, BK, WM, WN, transpose_a, transpose_b, kAlignM, kAlignN, AccumType>`. Each threadgroup computes one `BM x BN` output tile over a K partition `[k_start, k_end)` and writes its FP32 partial sum into the scratch buffer `C` at partition offset `split_k_partition_stride * tid_z` (`tid_z = tid.x / tiles_per_partition`). A second pass, `qs_mlx_gemm_splitk_accum_bf16_f32` in `qs_mlx_nax_splitk_accum.metal`, sums the partitions into BF16. It is the MLX `steel_gemm_splitk_nax.h` case (`selectKind == .splitk`). `buildCollapsedNaxUnit` in `src/metal_units.zig` always prepends `qs_mlx_nax_gemm.metal` to this file; `src/mlx_nax_gemm.zig` reads the result as `SPLITK_SOURCE`.

## Graph
A modified copy of MLX v0.33.0 `steel_gemm_splitk_nax.h`, not stock MLX. The header comment names the change as "compile-time (kAlignM, kAlignN) specialization without dispatch_bool". Compared with `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk_nax.h`:
- `kAlignM` and `kAlignN` are template arguments, one entry per value. Stock MLX reads function constants and picks the aligned path per simdgroup with `dispatch_bool`.
- There is no `kAlignedK` dispatch on the partition; the K tail is the run-time check in `gemm_loop` (see `qs_mlx_nax_gemm.metal`).
- The early return also tests `split_k_partitions <= tid_z`, and `partition_k_size` is clamped with `max(0, ...)`.
- The store runs only when `(kAlignM || sgp_sm > 0) && (kAlignN || sgp_sn > 0)`.
- The kernel is renamed `qs_mlx_gemm_splitk_nax_impl` and takes `QsMlxSplitKParams`.
```mermaid
flowchart LR
  a["A bf16 [M, K]"] --> loop["gemm_loop over K partition<br/>NAX 16x32x16 MMA"]
  b["B bf16 [N, K] or [K, N]"] --> loop
  loop --> dt["Dtile store / store_safe"]
  dt --> c["C f32 partials<br/>[partitions, M, N]"]
  c --> acc["qs_mlx_nax_splitk_accum.metal<br/>sum partitions, round to bf16"]
  acc --> d["D bf16 [M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (`buffer(0)`) | T (bfloat) | `[M, K]` (every entry has `transpose_a = false`) | `lda`, offset by `k_start` and tile row |
| `B` (`buffer(1)`) | T (bfloat) | `[N, K]` when `transpose_b`; `[K, N]` otherwise | `ldb` |
| `C` (`buffer(2)`) | AccumType (float) | `[split_k_partitions, M, N]` | `ldc`, partition stride `split_k_partition_stride = M * N` (elements) |
| `params` (`buffer(3)`) | `constant QsMlxSplitKParams*` | 56 bytes (Zig comptime `@sizeOf` check) | Zig `extern struct` in `packages/groups/nax/qs_nax_gemm_abi.zig`, inserted as MSL into the shared header |
## Parts that can be swapped
Not built from the KGDAG, so no slots. Tiles are `metal_units.nax_splitk_tiles` in `src/metal_units.zig`: `64x64x256` (wm 2, wn 2), `128x64x512` (4, 2), `64x128x512` (2, 4), `128x128x512` (4, 4), each with `transpose_a = false` and the 8 combinations of `(transpose_b, kAlignM, kAlignN)`. `SPLITK_KERNEL_NAMES` in `src/mlx_nax_gemm.zig` lists the 32 entries plus the accumulator (33).
## Dispatch
- Route: `selectKind` returns `.splitk` (after the thin test fails) when `k64 >= 3 * max_mn or (max_mn <= 1024 and k64 > 2 * max_mn)`.
- `splitKPartitionSize`: `part = 4096`, or `2048` on Ultra when `M <= 2048 and N <= 2048`; then `K <= 1024` gives `@max(1, K / 2)`, `K <= 2048` gives `1024`, `K <= 4096` gives `2048`. `partitions = ceilDiv(K, part_size)` (`bf16GemmMlxNaxDims`).
- `selectSplitkTile`: `128x128x512` off Ultra; on Ultra `64x64x256` when `M <= 2048 and N <= 2048`, else `128x64x512` when `N > M`, else `64x128x512`; then `64x64x256` whenever `avg_mn < 512 or K <= 4096`.
- Grid `{ grid_x, 1, 1 }` with `grid_x = tiles_per_part * partitions`, `tiles_per_part = (tn * tile) * ceilDiv(tm, tile)`, `tile = 1 << swizzle_log`, `swizzle_log = if (dev_class == .ultra) (if (M > N) 0 else 1) else (if (tm <= 3) 0 else 1)`; each `std.math.mul` overflow returns `InvalidShape`. The kernel undoes the flattening into `(tid_z, grid_y, grid_x)` and returns when `tiles_n <= tid_x || tiles_m <= tid_y || split_k_partitions <= tid_z`.
- Threadgroup `{ 32, wn, wm }` (`max_total_threads_per_threadgroup(WM * WN * 32)`); no threadgroup memory. The kernel computes `k_end = min(k_start + split_k_partition_size, K)`, `partition_k_size = max(0, k_end - k_start)`, `partition_k_iters = partition_k_size / BK`; it does not read `params.gemm_k_iterations_aligned` (set to `part_size / bk`).
- Chips: Metal 4.0 NAX (`metal_std = metal4_0`; `bf16GemmMlxNaxRoute` needs `supportsNax()`). Zig dispatch: `dispatchBf16GemmMlxNaxSplitKWithTile` in `src/mlx_nax_gemm.zig` launches this pass, a buffer barrier, then `qs_mlx_gemm_splitk_accum_bf16_f32`.
## Exactness
- Math mode: `qs_mlx_nax_gemm_splitk.metal.unit` lists `modes = precise, mlx_stock`; `bundle` uses `resolvePrimaryMode(caller, PRIMARY_MODE)` (native `precise`, `mlx_abi` `mlx_stock`). Within each partition: `SK = 32` NAX MMAs inside `BK` steps, FP32 accumulate, then the `gemm_loop` tail. The accumulator sums partitions `0 .. k_partitions-1` in FP32, then rounds once to BF16. The header claims 0-ULP parity with MLX; the GPU test below checks a bound, not bit equality with MLX.
## Tests
- `gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64` in `src/gpu_tests/device_nax.zig`: runs all 32 split-K entries plus the accumulator through `dispatchSplitkTileForTest` (aligned and unaligned M and N, NN and NT, `K = 1041`, so 2 partitions and a 17-element K tail), and two split-K shapes through `bf16GemmMlxNax`. Each case runs twice and the outputs must be bit-identical. Each output must be within `2 * gamma_K * sum|x*w|` plus 2 BF16 ULP (relative) of a host reference (`hostRefBf16Gemm`, f32 FMA sums).
## Limits
- BF16 only (`bf16_gemm_mlx_nax_contract`). Writes FP32 partials only; the accumulator makes the BF16 output. `bf16GemmMlxNaxDims` (runtime contract) refuses the split-K route with `InvalidShape` when the scratch is missing or `M * N > maxInt(i32)`; the scratch must be `float32`, row-contiguous, with at least `partitions * M * N` elements.
