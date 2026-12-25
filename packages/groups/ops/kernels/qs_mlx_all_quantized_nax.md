# qs_mlx_all_quantized_nax.metal

Holds the whole of MLX 0.33.0 `quantized_nax.metal`: the NAX matrix-unit affine quantized kernels (`affine_qmm_t_nax`, `affine_qmm_n_nax`, `affine_gather_qmm_t_nax`, `affine_qmm_t_nax_splitk`, `affine_qmm_t_int_nax`) for bits 1, 2, 3, 4, 5, 6 and 8 (the instantiation macros in `quantized_nax.metal`). Unit for batched or 1-bit affine calls on NAX routes. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized_nax.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  route["stock_route affine NAX routes (qmmNNaxPlan, qmmNaxPlanFromChoice, qmmIntNaxPlan)"] --> unit["unit kg_ops_mlx_all_quantized_nax"]
  gather["stock_gather_qmm affine (stock_gather_qmm.Plan.unit)"] --> unit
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
- `src/mlx_compat/stock_route.zig`: `qmmNNaxPlan` (`qmm_n_nax`) and `qmmNaxPlanFromChoice` (`qmm_t_nax`, `qmm_t_nax_splitk`) pick this unit when `use_all = batched or call.bits == 1`, else `qmmNaxUnit(call.dtype)`; in `qmmNaxPlanFromChoice`, `batched = split_k == 1 and call.b > 1`. `qmmIntNaxPlan` (`qmm_int_nax`) always picks it. `stock_gather_qmm.Plan.unit` picks it for affine mode when `use_nax`. Grid and threadgroup are set in each of these plan functions; for example `qmmNaxPlanFromChoice` uses grid `{ceilDiv(n, 64), ceilDiv(m, bm), if (batched) b else split_k}` and threadgroup `{32 * wm, 1, 1}` when staged, else `{32, wn, wm}`.
- Unit `kg_ops_mlx_all_quantized_nax`: `mlx_stock`, Metal 4.0, `prewarm = mlx_stock` (`qs_mlx_all_quantized_nax.metal.unit`). The wrapper header says the file is all of `quantized_nax.metal`, verbatim: it only includes the vendored file.

## Tests
- The `MLX_ENABLE_INT8_QMM` `qmm_int_nax` test (`src/gpu_tests/mlx_compat.zig`). On a NAX device it asserts that `chooseQmm` picks `qmm_int_nax` (split-K 1 and 2), and the opt-in call then runs `affine_qmm_t_int_nax[_splitk]` from this unit. It compares that output to the default bf16 call, which takes the per-dtype NAX unit: at least one value must differ, and the largest difference must stay within `0.1 * max_abs + 1.0`. This is not a comparison with stock MLX output. On a device without NAX both calls must be bit-identical, and this unit does not run.
- The `stock_route` batched, 1-bit and `nvfp4` QMM routing test (`src/tests.zig`). Host check only, no GPU run: it asserts that a 1-bit affine call with M 64 picks `kg_ops_mlx_all_quantized_nax` and the stock `affine_qmm_t_nax_*` name.

## Limits
- Needs Apple GPU NAX matrix units (Metal 4.0); the non-NAX unit is `qs_mlx_all_quantized.metal`. Staged (`wm_4_wn_1`) kernels exist for `float16` and `bfloat16` only (vendored file).
