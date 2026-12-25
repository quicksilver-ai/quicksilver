# qs_mlx_quantized_qmm_f16_nax.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized_nax.h`: Metal 4.0 NAX float16 affine `affine_qmm_t_nax` (wm 2/wn 2, bm 32 or 64; staged wm 4/wn 1, bm 64), `affine_qmm_t_nax_splitk` (4/1, bm 64), `affine_qmm_n_nax` (2/2, bm 64) and `affine_qmv_nax` (wk 8, bn 32), for group sizes 32, 64, 128 and bits 2, 3, 4, 5, 6, 8. Serves the NAX float16 affine route in `src/mlx_compat/stock_route.zig` (`qmmNaxUnit(.float16)`).

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `quantized_nax.h` body.

```mermaid
flowchart LR
  x["x float16_t [M, K] + w_q uint32 + scales/biases float16_t"] --> k["affine_qmm_t_nax / _splitk / _n_nax<br/>or affine_qmv_nax"]
  k --> y["y float16_t [M, N]"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | float16_t | `[M, K]` | Row-major |
| `w_q` | uint32 | `[N, K*bits/32]` | Packed low-bit integers |
| `scales`, `biases` | float16_t | `[N, K/group_size]` | Row-major |
| `y` | float16_t (float partials on split-K) | `[M, N]` | Row-major |

## Parts that can be swapped
Not built from the KGDAG, so no slots. Picked by `stock_route.zig` (`qmmNaxPlanFromChoice`, `qmmNNaxPlan`, `qmvNaxPlan`).

## Dispatch
- `affine_qmm_t_nax`: grid `(ceil(N/64), ceil(M/bm), 1)`, threadgroup `(32, wn, wm)` or `(128, 1, 1)` staged. `affine_qmm_n_nax`: grid `(ceil(N/64), ceil(M/64), 1)`, threadgroup `(32, 2, 2)`. `affine_qmv_nax`: grid `(N/32, 1, 1)`, threadgroup `(32, 8, 1)`.
- Chips: Metal 4.0 NAX. Zig: `routeQmm`, `encodeQmm` (`stock_route.zig`); unit id `kg_gather_quantized_qmm_f16_nax`.

## Exactness
- Math mode `mlx_safe` (sidecar). Stock MLX body unchanged.

## Tests
- `stock_route (#579): float16 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)` (`src/tests.zig`).

## Limits
- float16 only, non-batched; batched or 1-bit calls use `kg_ops_mlx_all_quantized_nax`. NAX only. `qmv_nax` has no 2-bit instantiation.
