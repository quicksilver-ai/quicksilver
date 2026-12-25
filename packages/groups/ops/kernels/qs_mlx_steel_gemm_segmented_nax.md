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
```## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `C` (3) | half, bfloat, float | `[M, K]`, `[K, N]`, `[batch, M, N]` | Strided `lda`, `ldb`; `C` row-major; segment `tid_s` at `tid_s * batch_stride_d`. |
| `segments` (2) | uint32 | `[batch, 2]` if `segments_contiguous`, else `[batch + 1]` | Segment bounds. |
| `params` (4) | `GEMMParams` | one struct | `swizzle_log = 0`, `gemm_k_iterations_aligned = 0`, `batch_ndim = 0`; owner `stock_route.zig`. |
## Parts that can be swapped
None. One template `segmented_mm_nax<T, BM, BN, BK, WM, WN, transpose_a, transpose_b>`. Names: `SEG_NAX_KERNELS` in `stock_matmul_ext.zig`.
## Dispatch
- Names `steel_segmented_mm_nax_{nn,nt,tn,tt}_{dtype}_{dtype}_bm64_bn64_bk{BK}_wm2_wn2`, `BK` 64, 128 or 256: `planSegmentedMm` picks 256 when `avg_k >= 256`, 128 when `>= 128`, else 64 (`avg_k = K / batch_size_out`).
- Grid `{batch_size_out, tiles_n, tiles_m}` when `BK == 64`, else `{tiles_n, tiles_m, batch_size_out}`; threadgroup `{32, 2, 2}`. Function constants `segments_contiguous` 199, `align_M` 200, `align_N` 201.
- Metal 4.0, unit `kg_ops_mlx_steel_gemm_segmented_nax`; `planSegmentedMm`, `encodeSegmentedMm` in `stock_matmul_ext.zig`, mode `mlx_stock`.
## Exactness
Math mode `mlx_stock`; float32 accumulation. Must match stock MLX 0.33.0 bit for bit (parity rows `segmented_mm.*`, `scripts/abi/cases/matmul.tsv`).
## Tests
- `stock_matmul_ext (#1369): segmented_mm, block_masked_mm/gemv_masked, gather_mm routing` in `src/tests.zig`; `gpu: #667 segmented matmul 0-ULP` in `src/gpu_tests/matmul.zig`.
## Limits
`0 <= start <= end <= K` (no clamp). NAX only: `use_nax = supports_nax && (enable_tf32 || dtype != float32)`. Non-NAX sibling: `qs_mlx_steel_gemm_segmented.metal`.
