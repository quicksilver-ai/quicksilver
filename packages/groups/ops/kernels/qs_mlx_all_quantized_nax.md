# qs_mlx_all_quantized_nax.metal

Holds the whole of MLX 0.33.0 `quantized_nax.metal`: the NAX matrix-unit affine quantized kernels (`affine_qmm_t_nax`, `affine_qmm_n_nax`, `affine_gather_qmm_t_nax`, `affine_qmm_t_nax_splitk`) for bits 1, 2, 3, 4, 5, 6 and 8 (`quantized_nax.metal:150-157`). Unit for batched or 1-bit affine calls on NAX routes. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized_nax.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  route["stock_route affine NAX routes (src/mlx_compat/stock_route.zig:2598,2688)"] --> unit["unit kg_ops_mlx_all_quantized_nax"]
  gather["stock_gather_qmm affine (src/mlx_compat/stock_gather_qmm.zig:71)"] --> unit
  unit --> vendor["packages/mlx_stock_metal/.../quantized_nax.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w` | uint32 (packed) | `[N, K * bits / 32]` | Packed affine weights. |
| `scales`, `biases` | same as `x` | `[N, K / group_size]` | Affine scale and bias per group. |
| `x` | float16 / bfloat16 / float32 | `[M, K]` | Contiguous rows. |
| `out` | same as `x` | `[M, N]` | Row-major. |

## Parts that can be swapped
None. Names `affine_<variant>_nax_<type>_gs_<g>_b_<bits>_hgs_0_alN_<a>_batch_<b>_bm_<bm>_bn_<bn>_wm_<wm>_wn_<wn>`; the vendored macros list them, matched in `src/mlx_compat/stock_route.zig`.

## Dispatch and exactness
- `stock_route.zig:2598` (`qmm_n_nax`), `:2134` and `:2165` (`qmm_t_nax_splitk`), `:2715` (`qmm_t_nax`), `:2688` (`qmm_int_nax`): this unit when `use_all` or the route is NAX-only. Grid and threadgroup per variant in `stock_route.zig` (`QmmNaxPlan`).
- Unit `kg_ops_mlx_all_quantized_nax`: `mlx_stock`, Metal 4.0, `prewarm = mlx_stock` (`qs_mlx_all_quantized_nax.metal.unit`). `quantized_nax.metal` is MLX v0.33.0 verbatim; GPU tests require bit-exact output against Stock MLX 0.33.0.

## Tests
- `gpu: #579 quantized_matmul 2/4/8-bit known answers on the gs64 fast path and the generic path` (`src/gpu_tests/mlx_compat.zig:309`).
- `gpu: #1369 part3 Class B2 quantized_matmul N-D batch broadcast and 1-bit affine` (`src/gpu_tests/mlx_compat.zig:12387`).
- `stock_route (#579): float16 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)` (`src/tests.zig:14011`).

## Limits
- Needs Apple GPU NAX matrix units (Metal 4.0); the non-NAX unit is `qs_mlx_all_quantized.metal`. Staged (`wm_4_wn_1`) kernels exist for `float16` and `bfloat16` only (vendored file).
