# qs_mlx_steel_gemm_f32.metal

Instantiation wrapper of MLX v0.33.0 `steel_gemm_fused.h` and `steel_gemm_splitk.h` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/`) for float32 non-NAX GEMM: `steel_gemm_fused`, `steel_gemm_splitk` and `steel_gemm_splitk_accum`. `stock_route.encodeMatmul` dispatches it when a float32 matmul does not use NAX (no NAX, `enable_tf32` false, or a forced regular route).
## Graph
Stock MLX, kept as it is on purpose.
Real steps: `loader_a_t`/`loader_b_t` fill `As`, `Bs`; `mma_t` loops over K; optional C add (`alpha*acc + beta*C` or `acc + C`); `store_result[_safe]` writes `D`.
```mermaid
flowchart LR
  a["A float32 [M, K]"] --> la["loader_a_t"]
  b["B float32 [K, N]"] --> lb["loader_b_t"]
  la --> mma["mma_t loop over K"]
  lb --> mma
  mma --> epi["epilogue: optional C add"]
  epi --> st["store_result / store_result_safe"]
  st --> d["D float32 [M, N]"]
```## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1) | float32 | `[M,K]`/`[K,M]` (`transpose_a`), `[K,N]`/`[N,K]` (`transpose_b`) | Strided `lda`, `ldb`. |
| `C` (2), `addmm_params` (5) | float32, `GEMMAddMMParams` | `[M,N]` | Only when `use_out_source` (100) is true; `ldc`, `fdc`. |
| `D` (3), `params` (4), batch meta (6, 7) | float32, `GEMMParams`, int32/int64 | `[M,N]`, one struct, batch rank | `GEMMParams` owner: `stock_route.zig`; batch meta bound only when `has_batch` (10). |
## Parts that can be swapped
None at dispatch: closed lists `fused_names`, `splitk_names` in `MatmulContracts(float32)` (`stock_route.zig`). Function constants: `has_batch` 10, `use_out_source` 100, `do_axpby` 110, `align_M` 200, `align_N` 201, `align_K` 202.
## Dispatch
- Fused names `steel_gemm_fused_{nn,nt,tn,tt}_float32_float32_bm{BM}_bn{BN}_bk{BK}_wm{WM}_wn{WN}` for `64x64x16 wm2 wn2`, `32x32x16 wm2 wn2`, `64x32x32 wm2 wn2`, plus `steel_gemm_fused_nt_float32_float32_bm32_bn64_bk16_wm1_wn2`.
- Split-K `steel_gemm_splitk_{t}_float32_float32_bm{16,32}_bn{16,32}_bk16_wm2_wn2_MN_{t,n}aligned_K_{t,n}aligned` (64 names); accum `steel_gemm_splitk_accum_float32_float32[_axbpy]`.
- Grid: fused `{tn * 2^swizzle_log, ceil(tm / 2^swizzle_log), batch_size_out}` (`swizzle_log = 0` non-NAX), threadgroup `{32, WN, WM}`; split-K `{tiles_n, tiles_m, split_k_partitions}`, threadgroup `{32, 2, 2}`; accum threads `{N, M, 1}` with `getBlockDims2d`. Metal 3.2, unit `kg_ops_steel_gemm_f32`; mode `mlx_safe`.
## Exactness
Math mode `mlx_safe`; with `enable_tf32` false NAX is disabled for float32, so this runs full IEEE-754 f32 MMA. Must match stock MLX 0.33.0 (parity rows `matmul_f32.mn_*`, `scripts/abi/cases/matmul.tsv`).
## Tests
- `stock_route.routeMatmul matches stock MLX 0.33.0 NAX and non-NAX rules (#579)` in `src/tests.zig` (non-NAX names, including the `32x64x16 wm1 wn2` nt name).
- `gpu: #1369 MLX_ENABLE_TF32=0 switches f32 matmul, qmm, and sdpa from NAX TF32 to full IEEE-754 f32` in `src/gpu_tests/mlx_compat.zig`; parity rows `matmul_f32.mn_*`.
## Limits
float32 non-NAX only. `allow_unit_mn` callers may pass `m` or `n` of 1; otherwise below 2 is refused. Split-K only when `batch_size_out == 1` and tile count and `K` are large enough (`routeMatmul` case 1).
