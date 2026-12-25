# qs_mlx_all_fp_quantized.metal

Holds the whole of MLX 0.33.0 `fp_quantized.metal`: the floating-point quantized matmul and vector kernels for `mxfp4`, `mxfp8` and `nvfp4` (`fp_qmm_t`, `fp_gather_qmm_t`, `fp_qmv`, `fp_qmv_fast`, `fp_qmv_quad`, `fp_qmv_wide`, `fp_qmv_mma`, `fp_qvm`, `fp_qvm_splitk`, `fp_gather_qmm_rhs`, `fp_quantize`, `fp_dequantize`, and others) for `float`, `float16` and `bfloat16`. Non-NAX unit for `mlx_*` FP quantized calls. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_qqmm / mlx_gather_qqmm (stock_qqmm.QqmmPlan.unit)"] --> unit["unit kg_ops_mlx_all_fp_quantized"]
  route["stock_route qmm routes (stock_route.mapQmmChoice)"] --> unit
  gather["stock_gather_qmm (stock_gather_qmm.Plan.unit)"] --> unit
  unit --> vendor["packages/mlx_stock_metal/.../fp_quantized.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w` | uint32 (packed weights) | `[N, K / bits * 4]` | Packed MXFP4/MXFP8/NVFP4 words. |
| `scales` | uint8 | `[N, K / group_size]` | E8M0 (mxfp) or E4M3 scale bytes. |
| `global_scale` (nvfp4 `hgs_1`) | float | scalar | Optional third slot, buffer 2 when `hgs_1`. |
| `x` | float16 / bfloat16 / float32 | `[M, K]` | Contiguous rows. |
| `out` | same as `x` | `[M, N]` | Row-major. |

## Parts that can be swapped
None. One kernel per (mode, dtype, group size, bits, variant, aligned/batched flags); the vendored macros list them, matched in `src/mlx_compat/stock_qqmm.zig` and `src/mlx_compat/stock_route.zig`.

## Dispatch and exactness
- Zig dispatch: `QqmmPlan.unit` and `GatherQqmmPlan.unit` (`src/mlx_compat/stock_qqmm.zig`) and `Plan.unit` (`src/mlx_compat/stock_gather_qmm.zig`) return this unit when `use_nax` is false; `mapQmmChoice` (`src/mlx_compat/stock_route.zig`) maps MLX's choice to a route. Grid and threadgroup per variant in `stock_qqmm.zig` and `stock_route.zig`.
- Unit `kg_ops_mlx_all_fp_quantized`: `mlx_stock`, Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_all_fp_quantized.metal.unit`). The wrapper header says "Changes: none": it only includes the vendored `fp_quantized.metal`. The GPU tests below do not compare against stock MLX output; they check exact closed-form values or a tolerance.

## Tests
- The `mlx_qqmm` and `mlx_gather_qqmm` test on the MLX 0.33.0 FP quantized kernels (`src/gpu_tests/matmul.zig`). Small shapes (K of 16, 32 or 64, M of 1 to 3) take the `qmv`, `qmv_quad`, `qmv_wide` and `gather_qmv` kernels of this unit; on a device without NAX its sorted-indices case also takes `gather_qmm_rhs`. Inputs are chosen so the result is exact; the test compares the output bits to closed-form values for `nvfp4` (with global scale), `mxfp4` and `mxfp8` (with an E8M0 NaN scale).
- The `nvfp4` `quantized_matmul` global-scale test across bf16, f16 and f32 (`src/gpu_tests/mlx_compat.zig`). It compares `mlx_quantized_matmul_global_scale` to `mlx_dequantize` followed by `mlx_matmul` within a relative tolerance per dtype. Its `qmv`, `qmv_quad`, `qmv_wide` and `qvm` routes use this unit; on a NAX device its `qmm_t` and split-K routes use the NAX unit instead.
- `stock_route` non-NAX MXFP8 and MXFP4 routing test (`src/tests.zig`). Host check only, no GPU run: it asserts that `routeQmm` picks this unit, `mlx_stock` math and the stock kernel names.

## Limits
- No NAX matrix units here (NAX is `qs_mlx_all_fp_quantized_nax.metal`). `chooseQmm` (`stock_route.zig`) returns `.unsupported` at run time unless `mxfp8` has `group_size == 32` and `bits == 8`, `mxfp4` has `group_size == 32` and `bits == 4`, and `nvfp4` has `group_size == 16` and `bits == 4`; a global scale with any mode other than `nvfp4` is also `.unsupported`.
