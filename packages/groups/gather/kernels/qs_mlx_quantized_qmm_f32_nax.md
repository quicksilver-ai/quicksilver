# qs_mlx_quantized_qmm_f32_nax.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized_nax.h`: Metal 4.0 NAX float32 affine `affine_qmm_t_nax` (wm 2/wn 2, bm 32 or 64), `affine_qmm_t_nax_splitk` (2/2, bm 32 or 64) and `affine_qmm_n_nax` (2/2, bm 64), for group sizes 32, 64, 128 and bits 2, 3, 4, 5, 6, 8. Serves the NAX float32 affine route in `src/mlx_compat/stock_route.zig` (`qmmNaxUnit(.float32)`).

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `quantized_nax.h` body.

```mermaid
flowchart LR
  x["x float [M, K] + w_q uint32 + scales/biases float"] --> k["affine_qmm_t_nax / _splitk / _n_nax"]
  k --> y["y float [M, N]"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | float | `[M, K]` | Row-major |
| `w_q` | uint32 | `[N, K*bits/32]` | Packed low-bit integers |
| `scales`, `biases` | float | `[N, K/group_size]` | Row-major |
| `y` | float | `[M, N]` | Row-major |

## Parts that can be swapped
Not built from the KGDAG, so no slots. Picked by `stock_route.zig` (`qmmNaxPlanFromChoice`, `qmmNNaxPlan`).

## Dispatch
- `affine_qmm_t_nax{,_splitk}` (`qmmNaxPlanFromChoice`): grid `(ceilDiv(n, 64), ceilDiv(m, bm), split_k)`, threadgroup `(32, 2, 2)`; `bm = if (call.m > 32) 64 else 32`. Split-K then runs `steel_gemm_splitk_accum_float32_float32` from `kg_gather_quantized_qmm_f32` (`qmmAccumUnit`).
- `affine_qmm_n_nax` (`qmmNNaxPlan`): grid `(ceilDiv(n, 64), ceilDiv(m, 64), b)`, threadgroup `(32, 2, 2)`. NAX at all needs `use_nax = call.supports_nax and (call.enable_tf32 or call.dtype != .float32)` (`chooseQmm`), so float32 takes this unit only with `enable_tf32`.
- Chips: Metal 4.0 NAX. Zig: `routeQmm`, `encodeQmm` (`stock_route.zig`); unit id `kg_gather_quantized_qmm_f32_nax`.

## Exactness
- Math mode `mlx_safe` (`qs_mlx_quantized_qmm_f32_nax.metal.unit`). Stock MLX body unchanged.

## Tests
- `stock_route (#579): float32 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)` (`src/tests.zig`). It checks which kernel is picked, and needs no GPU.
- `scripts/abi/parity.py` compares the results with stock MLX on a GPU. The rows are in `scripts/abi/cases/quant.tsv` and start with `qmm_f32.`.
- `gpu: #1369 MLX_ENABLE_TF32=0 switches f32 matmul, qmm, and sdpa from NAX TF32 to full IEEE-754 f32` (`src/gpu_tests/mlx_compat.zig`). On a GPU with NAX, it checks the first output value of one 8-bit call with `enable_tf32` on.

## Limits
- Instantiated for float32, `batched = 0`, NAX only. `qmmNaxPlanFromChoice` and `qmmNNaxPlan` send `use_all = batched or call.bits == 1` to `kg_ops_mlx_all_quantized_nax`.
- No staged (wm 4, wn 1) or `qmv_nax` forms: `useQmmTNaxStaged` requires `call.dtype != .float32`, and `useQmvMma` returns false for float32 on NAX.
- Run time, `encodeQmm` through `qmmDims`: refuses `d.transpose and d.k % d.split_k != 0` and `q_axis % d.group_size != 0` with `InvalidShape`.
