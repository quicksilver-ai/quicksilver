# qs_mlx_all_fp_quantized_nax.metal

Holds the whole of MLX 0.33.0 `fp_quantized_nax.metal`: the NAX matrix-unit floating-point quantized kernels (`fp_qmm_t_nax`, `fp_qmm_t_nax_splitk`, `fp_gather_qmm_t_nax`, `fp_gather_qmm_rhs_nax`, `fp_qmv_nax`) for `mxfp4`, `mxfp8` and `nvfp4` in `float`, `float16` and `bfloat16`. NAX unit for `mlx_*` FP quantized calls. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized_nax.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_qqmm / mlx_gather_qqmm (stock_qqmm.QqmmPlan.unit)"] --> unit["unit kg_ops_mlx_all_fp_quantized_nax"]
  route["stock_route qmm routes (stock_route.mapQmmChoice)"] --> unit
  gather["stock_gather_qmm (stock_gather_qmm.Plan.unit)"] --> unit
  unit --> vendor["packages/mlx_stock_metal/.../fp_quantized_nax.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w` | uint32 (packed weights) | `[N, K / bits * 4]` | Packed MXFP4/MXFP8/NVFP4 words. |
| `scales` | uint8 | `[N, K / group_size]` | E8M0 or E4M3 scale bytes. |
| `global_scale` (nvfp4 `hgs_1`) | float | scalar | Optional third slot. |
| `x` | float16 / bfloat16 / float32 | `[M, K]` | Contiguous rows. |
| `out` | same as `x` | `[M, N]` | Row-major; partial sums float32 when split-K. |

## Parts that can be swapped
None. One kernel per (mode, dtype, group size, bits, variant, aligned/batched/staged flags); the vendored macros list them, matched in `src/mlx_compat/stock_qqmm.zig` and `src/mlx_compat/stock_route.zig`.

## Dispatch and exactness
- Zig dispatch: `QqmmPlan.unit` and `GatherQqmmPlan.unit` (`src/mlx_compat/stock_qqmm.zig`) and `Plan.unit` (`src/mlx_compat/stock_gather_qmm.zig`) return this unit when `use_nax` is true; `mapQmmChoice` (`src/mlx_compat/stock_route.zig`) maps MLX's NAX choices to it. `chooseQmm` sets `use_nax = call.supports_nax and (call.enable_tf32 or call.dtype != .float32)`; the gather planners also need `k % 64 == 0`. Grid and threadgroup per variant in `stock_qqmm.zig` and `stock_route.zig`.
- Unit `kg_ops_mlx_all_fp_quantized_nax`: `mlx_stock`, Metal 4.0, `prewarm = mlx_stock` (`qs_mlx_all_fp_quantized_nax.metal.unit`). The wrapper header says "Changes: none": it only includes the vendored `fp_quantized_nax.metal`. The GPU tests below do not compare against stock MLX output.

## Tests
Both tests reach this unit only on a device with NAX; elsewhere the same calls take `qs_mlx_all_fp_quantized.metal`.
- The `mlx_qqmm` and `mlx_gather_qqmm` test on the MLX 0.33.0 FP quantized kernels (`src/gpu_tests/matmul.zig`). Its sorted-indices `mlx_gather_qqmm` case (bf16, pre-quantized `nvfp4` with global scale, K 64, 16 rows over 2 experts) plans `gather_qmm_rhs_nax` on NAX. The test compares the output bits to exact closed-form values.
- The `nvfp4` `quantized_matmul` odd scales byte offset test (`src/gpu_tests/mlx_compat.zig`). M 16, N 1056, K 1024 in bf16 and f16. With aligned scales the call can take `qmv_nax`; with scales at byte offset 1 it must decline `qmv_mma` and `qmv_nax`. Inputs are exact powers of two, and the test requires the two outputs to be bit-identical.

## Limits
- Needs Apple GPU NAX matrix units (Metal 4.0); the non-NAX unit is `qs_mlx_all_fp_quantized.metal`. `chooseQmm` (`stock_route.zig`) returns `.unsupported` at run time unless `mxfp8` has `group_size == 32` and `bits == 8`, `mxfp4` has `group_size == 32` and `bits == 4`, and `nvfp4` has `group_size == 16` and `bits == 4`; a global scale with any mode other than `nvfp4` is also `.unsupported`.
