# qs_mlx_steel_gemm_bf16.metal

Instantiation wrapper of MLX v0.33.0 `steel_gemm_fused.h` and `steel_gemm_splitk.h` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/`) for bfloat16 non-NAX GEMM: `steel_gemm_fused`, `steel_gemm_splitk` and `steel_gemm_splitk_accum`. `stock_route.encodeMatmul` dispatches it when a bfloat16 matmul does not use NAX.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: `loader_a_t`/`loader_b_t` fill `As`, `Bs`; `mma_t` loops over K; optional C add (`alpha*acc + beta*C` or `acc + C`); `store_result[_safe]` writes `D`.
```mermaid
flowchart LR
  a["A bfloat16 [M, K]"] --> la["loader_a_t"]
  b["B bfloat16 [K, N]"] --> lb["loader_b_t"]
  la --> mma["mma_t loop over K"]
  lb --> mma
  mma --> epi["epilogue: optional C add"]
  epi --> st["store_result / store_result_safe"]
  st --> d["D bfloat16 [M, N]"]
```## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1) | bfloat16 | `[M,K]`/`[K,M]` (`transpose_a`), `[K,N]`/`[N,K]` (`transpose_b`) | Strided `lda`, `ldb`. |
| `C` (2), `addmm_params` (5) | bfloat16, `GEMMAddMMParams` | `[M,N]` | Only when `use_out_source` (100) is true; `ldc`, `fdc`. |
| `D` (3), `params` (4), batch meta (6, 7) | bfloat16, `GEMMParams`, int32/int64 | `[M,N]`, one struct, batch rank | `GEMMParams` owner: `stock_route.zig`; batch meta bound only when `has_batch` (10). |
## Parts that can be swapped
None at dispatch: closed lists `fused_names`, `splitk_names` in `MatmulContracts(bfloat16)` (`stock_route.zig`). Function constants: `has_batch` 10, `use_out_source` 100, `do_axpby` 110, `align_M` 200, `align_N` 201, `align_K` 202.
## Dispatch
- Fused names `steel_gemm_fused_{nn,nt,tn,tt}_bfloat16_bfloat16_bm{BM}_bn{BN}_bk{BK}_wm{WM}_wn{WN}` for tiles `64x64x16 wm2 wn2`, `64x64x16 wm1 wn2`, `64x32x32 wm2 wn2`, `32x64x16 wm1 wn2`, `32x32x16 wm2 wn2`.
- Split-K `steel_gemm_splitk_{t}_bfloat16_float32_bm{16,32}_bn{16,32}_bk16_wm2_wn2_MN_{t,n}aligned_K_{t,n}aligned` (64 names); accum `steel_gemm_splitk_accum_bfloat16_float32[_axbpy]`.
- Grid: fused `{tn * 2^swizzle_log, ceil(tm / 2^swizzle_log), batch_size_out}`, threadgroup `{32, WN, WM}`; split-K `{tiles_n, tiles_m, split_k_partitions}`, threadgroup `{32, 2, 2}`; accum threads `{N, M, 1}` with `getBlockDims2d`. Metal 3.2, unit `kg_ops_steel_gemm_bf16`; `encodeMatmul` in `stock_route.zig`, mode `mlx_safe`.
## Exactness
Math mode `mlx_safe`; float32 accumulation, bfloat16 store; split-K partitions summed in order. Must match stock MLX 0.33.0 (parity rows `matmul_mn` bfloat16, `scripts/abi/cases/matmul.tsv`).
## Tests
- `stock_route.routeMatmul matches stock MLX 0.33.0 NAX and non-NAX rules (#579)` and `stock_route.routeMatmul follows MLX 0.33.0's rules for float16 and bfloat16 (#1369)` in `src/tests.zig`.
- `gpu: #1369 mlx_addmm adds the right elements of a column c sliced from a wider array` in `src/gpu_tests/matmul.zig`; `gpu: #579 gather_mm and quantized_matmul compute in stock's result dtype, not bf16` in `src/gpu_tests/mlx_compat.zig`. No test names this file directly.
## Limits
bfloat16 non-NAX only. `m` or `n` below 2 is refused by `routeMatmul` unless the caller allows unit dimensions. Split-K only when `batch_size_out == 1`, non-NAX, and tile count and `K` are large enough (`routeMatmul` case 1).
