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
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1) | float32 | `[M,K]`/`[K,M]` (`transpose_a`), `[K,N]`/`[N,K]` (`transpose_b`) | Strided `lda`, `ldb`. |
| `C` (2), `addmm_params` (5) | float32, `GEMMAddMMParams` | `[M,N]` | Only when `use_out_source` (100) is true; `ldc`, `fdc`. |
| `D` (3), `params` (4), batch meta (6, 7) | float32, `GEMMParams`, int32/int64 | `[M,N]`, one struct, batch rank | `GEMMParams` owner: `stock_route.zig`; batch meta bound only when `has_batch` (10). |
## Parts that can be swapped
None at dispatch: closed lists `fused_names`, `splitk_names` in `MatmulContracts(float32)` (`stock_route.zig`). Fused function constants (`SteelFusedPlan.fnConstants`): `has_batch` 10, `use_out_source` 100, `do_axpby` 110, `align_M` 200, `align_N` 201, `align_K` 202. The non-NAX split-K plan sets `use_fn_constants = false`, so it passes none.
## Dispatch
- Fused names `steel_gemm_fused_{nn,nt,tn,tt}_float32_float32_bm{BM}_bn{BN}_bk{BK}_wm{WM}_wn{WN}` for `64x64x16 wm2 wn2`, `32x32x16 wm2 wn2`, `64x32x32 wm2 wn2`, plus `steel_gemm_fused_nt_float32_float32_bm32_bn64_bk16_wm1_wn2`.
- Split-K `steel_gemm_splitk_{t}_float32_float32_bm{16,32}_bn{16,32}_bk16_wm2_wn2_MN_{t,n}aligned_K_{t,n}aligned` (64 names); accum `steel_gemm_splitk_accum_float32_float32[_axbpy]`.
- Grid (all from `routeMatmul`): fused `{tn, tm, batch_size_out}` (`swizzle_log = 0` without NAX), threadgroup `{32, wn, wm}`; split-K `{tn, tm, split_k_partitions}`, threadgroup `{32, 2, 2}`; accum `launchThreads({N, M, 1}, getBlockDims2d(N, M, max_tg_threads))` in `encodeMatmul`. Metal 3.2, unit `kg_ops_steel_gemm_f32`.
## Exactness
Math mode `mlx_safe` (`modes` in `qs_mlx_steel_gemm_f32.metal.unit`); with `enable_tf32` false NAX is disabled for float32, so this runs full IEEE-754 f32 MMA. Must match stock MLX 0.33.0 (parity rows `matmul_f32.mn_*`, `scripts/abi/cases/matmul.tsv`).
## Tests
- The host-only route test for the NAX and non-NAX rules in `src/tests.zig`, float32 cases: without NAX (or with `enable_tf32` false) it checks the split-K kernel name, tile and partition count, the fused kernel names per device class (including the `32x64x16 wm1 wn2` nt name and the few-row tile), and that every non-NAX fused, split-K and accum route comes from a Metal 3.2 unit. It runs no kernel.
- The GPU test in `src/gpu_tests/mlx_compat.zig` that turns `MLX_ENABLE_TF32` off and on: with TF32 off, a 64x64x64 float32 matmul of values `1 + 2^-15` takes this unit's fused kernel and must equal `64 * (1 + 2^-15)^2` within `1e-5`. On a device without NAX, the run with TF32 on also takes this unit and must give the same value. It is a value check, not a comparison with stock MLX.
- ABI parity rows `matmul_f32.mn_*` in `scripts/abi/cases/matmul.tsv`: `scripts/abi/parity.py` compares the output bit for bit with stock MLX on the same device. These rows reach this unit on a device without NAX. `parity.py` also reruns a fixed list of float32 rows with `MLX_ENABLE_TF32=0` on both sides (`TF32_OFF_ROW_IDS`; three `matmul_f32.mn_*` rows among them), which sends them here on a NAX device too.
## Limits
float32 non-NAX only. `routeMatmul` (runtime) returns `.invalid` when `call.m < min_m or call.n < min_n or call.k <= 0`, with `min_m = 1` if `allow_unit_mn or allow_m1`, `min_n = 1` if `allow_unit_mn`, else 2. Split-K (case 1) needs `batch_size_out == 1`, no NAX, and `tm16 * tn16 <= min_tmn_threshold and tk16 >= 8 and call.k >= @max(call.m, call.n)` (16-wide tile counts; threshold 2048 on `'s'`/`'d'`, else 1024); partitions `splitKPartitionsNonNax(min(tk16 / (tm32 * tn32), 32))`, a power of two in 2..32; `.invalid` when `split_k_partitions * m * n` overflows `i32`.
