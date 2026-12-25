# qs_mlx_steel_gemm_segmented.metal

Verbatim wrapper of MLX v0.33.0 `steel/gemm/kernels/steel_gemm_segmented.metal` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which instantiates `segmented_mm` for float16, bfloat16 and float32. `stock_matmul_ext.encodeSegmentedMm` dispatches it for `mlx_segmented_mm` on the non-NAX route.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: grid axis z is the segment; each threadgroup reads `k_start`, `k_end` from `segments`; `loader_a_t`/`loader_b_t` run the Steel `GEMMKernel` loop over `[k_start, k_end)` plus a tail tile; `store_result[_safe]` writes `C[tid.z]`.
```mermaid
flowchart LR
  seg["segments u32"] --> rng["k_start, k_end"]
  rng --> la["loader_a_t from k_start"]
  rng --> lb["loader_b_t from k_start"]
  a["A"] --> la
  b["B"] --> lb
  la --> mma["GEMMKernel loop + tail tile"]
  lb --> mma
  mma --> st["store_result / store_result_safe"]
  st --> c["C [batch, M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `C` (3) | half, bfloat16_t, float | `[M, K]`, `[K, N]`, `[batch, M, N]` | Strided `lda`, `ldb`; `C` row-major, segment `tid.z` at `tid.z * batch_stride_d`. |
| `segments` (2) | uint32 or int32 (others cast to uint32) | `[batch, 2]` if `segments_contiguous`, else `[batch + 1]` | `(k_start, k_end)` pairs or shared boundaries. |
| `params` (4) | `GEMMParams` | one struct | `swizzle_log = 0`, `gemm_k_iterations_aligned = 0`, `batch_ndim = 0`; owner `stock_route.zig`. |
## Parts that can be swapped
None. One template `segmented_mm<T, BM, BN, BK, WM, WN, transpose_a, transpose_b>`. Names: `SEG_PLAIN_KERNELS` in `stock_matmul_ext.zig`.
## Dispatch
- Names `steel_segmented_mm_{nn,nt,tn,tt}_{dtype}_{dtype}_bm{BM}_bn{BN}_bk{BK}_wm{WM}_wn{WN}` for tiles `64x64x16 wm2 wn2`, `64x64x16 wm1 wn2`, `64x32x32 wm2 wn2`, `32x64x16 wm1 wn2`, `32x32x16 wm2 wn2`.
- `planSegmentedMm` without NAX: tile from `steelTileForDev`; grid `{ceilDiv(n, bn), ceilDiv(m, bm), batch_size_out}`; threadgroup `{32, wn, wm}`. Function constants `segments_contiguous` 199, `align_M` 200, `align_N` 201.
- Metal 3.2, unit `kg_ops_mlx_steel_gemm_segmented`; `encodeSegmentedMm` in `stock_matmul_ext.zig`.
## Exactness
Math mode `mlx_stock` (`qs_mlx_steel_gemm_segmented.metal.unit`); float32 accumulation. Must match stock MLX 0.33.0 bit for bit.
## Tests
- The segmented matmul test in `src/gpu_tests/matmul.zig` (f32 with uint32 segments including an empty one; bf16 with int32 segments). It reaches this unit only on a device without NAX; on a NAX device both cases take `qs_mlx_steel_gemm_segmented_nax.metal`, because TF32 is on by default. The empty segment must give exactly +0. Other outputs are checked against a float32 host sum within an absolute tolerance (0.02 for f32, 0.1 for bf16), not bit for bit.
- Parity rows `segmented_mm.*` in `scripts/abi/cases/matmul.tsv` and `glayout.segmented_mm.*` in `scripts/abi/cases/layout_matmul.tsv` compare with stock MLX 0.33.0, on this unit or the NAX unit by device.
- Host only: the `stock_matmul_ext` routing test in `src/tests.zig` checks `planSegmentedMm` kernel names and grids. It launches no kernel.
## Limits
Used when `planSegmentedMm` finds `use_nax = call.supports_nax and (call.enable_tf32 or call.dtype != .float32)` false; otherwise `qs_mlx_steel_gemm_segmented_nax.metal`. `segDims` (runtime) returns `error.InvalidShape` when `d.m == 0 or d.n == 0 or d.k == 0 or d.batch == 0`; `mlx_segmented_mm` answers empty batch, `M` or `N` with an empty output and `K == 0` with zeros before that. Segment values are not checked or clamped.
