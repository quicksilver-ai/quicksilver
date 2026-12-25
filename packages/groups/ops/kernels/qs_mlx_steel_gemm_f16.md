# qs_mlx_steel_gemm_f16.metal

Instantiation wrapper of MLX v0.33.0 `steel_gemm_fused.h` and `steel_gemm_splitk.h` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/`) for float16 non-NAX GEMM: `steel_gemm_fused`, `steel_gemm_splitk` and `steel_gemm_splitk_accum`. `stock_route.encodeMatmul` dispatches it when a float16 matmul does not use NAX.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: `loader_a_t`/`loader_b_t` fill `As`, `Bs`; `mma_t` loops over K; optional C add (`alpha*acc + beta*C` or `acc + C`); `store_result[_safe]` writes `D`.
```mermaid
flowchart LR
  a["A float16 [M, K]"] --> la["loader_a_t"]
  b["B float16 [K, N]"] --> lb["loader_b_t"]
  la --> mma["mma_t loop over K"]
  lb --> mma
  mma --> epi["epilogue: optional C add"]
  epi --> st["store_result / store_result_safe"]
  st --> d["D float16 [M, N]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1) | float16 | `[M,K]`/`[K,M]` (`transpose_a`), `[K,N]`/`[N,K]` (`transpose_b`) | Strided `lda`, `ldb`. |
| `C` (2), `addmm_params` (5) | float16, `GEMMAddMMParams` | `[M,N]` | Only when `use_out_source` (100) is true; `ldc`, `fdc`. |
| `D` (3), `params` (4), batch meta (6, 7) | float16, `GEMMParams`, int32/int64 | `[M,N]`, one struct, batch rank | `GEMMParams` owner: `stock_route.zig`; batch meta bound only when `has_batch` (10). |
## Parts that can be swapped
None at dispatch: closed lists `fused_names`, `splitk_names` in `MatmulContracts(float16)` (`stock_route.zig`). Fused function constants (`SteelFusedPlan.fnConstants`): `has_batch` 10, `use_out_source` 100, `do_axpby` 110, `align_M` 200, `align_N` 201, `align_K` 202. The non-NAX split-K plan sets `use_fn_constants = false`, so it passes none.
## Dispatch
- Fused names `steel_gemm_fused_{nn,nt,tn,tt}_float16_float16_bm{BM}_bn{BN}_bk{BK}_wm{WM}_wn{WN}` for tiles `64x64x16 wm2 wn2`, `64x64x16 wm1 wn2`, `64x32x32 wm2 wn2`, `32x64x16 wm1 wn2`, `32x32x16 wm2 wn2`.
- Split-K `steel_gemm_splitk_{t}_float16_float32_bm{16,32}_bn{16,32}_bk16_wm2_wn2_MN_{t,n}aligned_K_{t,n}aligned` (64 names); accum `steel_gemm_splitk_accum_float16_float32[_axbpy]`.
- Grid (all from `routeMatmul`): fused `{tn << swizzle_log, ceil(tm / (1 << swizzle_log)), batch_size_out}` with `swizzle_log = 0` without NAX, threadgroup `{32, wn, wm}`; split-K `{tn, tm, split_k_partitions}`, threadgroup `{32, 2, 2}`; accum `launchThreads({N, M, 1}, getBlockDims2d(N, M, max_tg_threads))` in `encodeMatmul`. Metal 3.2, unit `kg_ops_steel_gemm_f16`.
## Exactness
Math mode `mlx_safe` (`modes` in `qs_mlx_steel_gemm_f16.metal.unit`); float32 accumulation, float16 store; split-K partitions summed in order. Must match stock MLX 0.33.0 (parity rows `matmul_f16.mn_*`, `scripts/abi/cases/matmul.tsv`).
## Tests
- The host-only route test for float16 and bfloat16 in `src/tests.zig`: without NAX, float16 shapes on device classes `'g'`, `'s'` and `'d'` must get the expected `steel_gemm_fused_*_float16_float16_*` kernel names. It checks the names only and runs no kernel.
- ABI parity rows `matmul_f16.mn_*` in `scripts/abi/cases/matmul.tsv`: `scripts/abi/parity.py` compares the output bit for bit with stock MLX on the same device. These rows reach this unit only on a device without NAX. No GPU test in `src/gpu_tests/` checks this unit by name.
## Limits
float16 non-NAX only. `routeMatmul` (runtime) returns `.invalid` when `call.m < min_m or call.n < min_n or call.k <= 0`, with `min_m = 1` if `allow_unit_mn or allow_m1`, `min_n = 1` if `allow_unit_mn`, else 2. Split-K (case 1) needs `batch_size_out == 1`, no NAX, and `tm16 * tn16 <= min_tmn_threshold and tk16 >= 8 and call.k >= @max(call.m, call.n)` (16-wide tile counts; threshold 2048 on `'s'`/`'d'`, else 1024); partitions `splitKPartitionsNonNax(min(tk16 / (tm32 * tn32), 32))`, a power of two in 2..32; `.invalid` when `split_k_partitions * m * n` overflows `i32`.
