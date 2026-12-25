# qs_mlx_steel_gemm_segmented_nax.metal

Verbatim wrapper of MLX v0.33.0 `steel/gemm/kernels/steel_gemm_segmented_nax.metal` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which instantiates `segmented_mm_nax` for float16, bfloat16 and float32. `stock_matmul_ext.encodeSegmentedMm` dispatches it for `mlx_segmented_mm` on a NAX device.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: segment index from grid axes by `BK > 64`; `k_start`, `k_end` from `segments`; NAX `gemm_loop` over the segment into `NAXTile`; `store` / `store_safe` writes `C[tid_s]`.
```mermaid
flowchart LR
  seg["segments u32"] --> rng["k_start, k_end"]
  rng --> la["NAX loader A"]
  rng --> lb["NAX loader B from device"]
  a["A"] --> la
  b["B"] --> lb
  la --> mma["NAXTile gemm_loop"]
  lb --> mma
  mma --> st["store / store_safe"]
  st --> c["C [batch, M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `C` (3) | half, bfloat, float | `[M, K]`, `[K, N]`, `[batch, M, N]` | Strided `lda`, `ldb`; `C` row-major; segment `tid_s` at `tid_s * batch_stride_d`. |
| `segments` (2) | uint32 or int32 | `[batch, 2]` if `segments_contiguous`, else `[batch + 1]` | Segment bounds. |
| `params` (4) | `GEMMParams` | one struct | `swizzle_log = 0`, `gemm_k_iterations_aligned = 0`, `batch_ndim = 0`; owner `stock_route.zig`. |
## Parts that can be swapped
None. One template `segmented_mm_nax<T, BM, BN, BK, WM, WN, transpose_a, transpose_b>`. Names: `SEG_NAX_KERNELS` in `stock_matmul_ext.zig`.
## Dispatch
- Names `steel_segmented_mm_nax_{nn,nt,tn,tt}_{dtype}_{dtype}_bm64_bn64_bk{BK}_wm2_wn2`, `planSegmentedMm`: `avg_k = call.k / @max(call.batch_size_out, 1)`, `bk = if (avg_k >= 256) 256 else if (avg_k >= 128) 128 else 64`.
- Grid `{batch_size_out, tiles_n, tiles_m}` when `use_nax and tile.bk == 64`, else `{tiles_n, tiles_m, batch_size_out}`; threadgroup `{32, 2, 2}`. Function constants `segments_contiguous` 199, `align_M` 200, `align_N` 201.
- Metal 4.0, unit `kg_ops_mlx_steel_gemm_segmented_nax`; `encodeSegmentedMm` in `stock_matmul_ext.zig`.
## Exactness
Math mode `mlx_stock` (`qs_mlx_steel_gemm_segmented_nax.metal.unit`); float32 accumulation. Must match stock MLX 0.33.0 bit for bit.
## Tests
- The segmented matmul test in `src/gpu_tests/matmul.zig` (f32 and bf16) reaches this unit only on a NAX device; TF32 is on by default, so the f32 case also takes NAX there. The empty segment must give exactly +0. Other outputs are checked against a float32 host sum within an absolute tolerance (0.02 for f32, 0.1 for bf16), not bit for bit.
- Parity rows `segmented_mm.*` in `scripts/abi/cases/matmul.tsv` and `glayout.segmented_mm.*` in `scripts/abi/cases/layout_matmul.tsv` compare with stock MLX 0.33.0; they reach this unit on a NAX device.
- Host only: the `stock_matmul_ext` routing test in `src/tests.zig` checks `planSegmentedMm` kernel names and grids. It launches no kernel.
## Limits
NAX only: `planSegmentedMm` sets `use_nax = call.supports_nax and (call.enable_tf32 or call.dtype != .float32)`; otherwise `qs_mlx_steel_gemm_segmented.metal`. `segDims` (runtime) returns `error.InvalidShape` when `d.m == 0 or d.n == 0 or d.k == 0 or d.batch == 0`, and `error.InvalidDType` unless segments are uint32 or int32. Segment values are not checked or clamped.
