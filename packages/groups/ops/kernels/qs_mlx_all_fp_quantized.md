# qs_mlx_all_fp_quantized.metal

Holds the whole of MLX 0.33.0 `fp_quantized.metal`: the floating-point quantized matmul and vector kernels for `mxfp4`, `mxfp8` and `nvfp4` (`fp_qmm_t`, `fp_gather_qmm_t`, `fp_qmv`, `fp_qmv_fast`, `fp_qmv_quad`, `fp_qmv_wide`, `fp_qmv_mma`, `fp_qvm`, `fp_qvm_splitk`, `fp_gather_qmm_rhs`, `fp_quantize`, `fp_dequantize`, and others) for `float`, `float16` and `bfloat16`. Non-NAX unit for `mlx_*` FP quantized calls. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_qqmm / mlx_gather_qqmm (src/mlx_compat/stock_qqmm.zig:460)"] --> unit["unit kg_ops_mlx_all_fp_quantized"]
  route["stock_route qmm routes (src/mlx_compat/stock_route.zig:2194)"] --> unit
  gather["stock_gather_qmm (src/mlx_compat/stock_gather_qmm.zig:72)"] --> unit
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
- Zig dispatch: `QqmmPlan.unit` (`src/mlx_compat/stock_qqmm.zig:459`) returns this unit when `use_nax == false`; `mapQmmChoice` (`src/mlx_compat/stock_route.zig:2098`) picks routes; `stock_gather_qmm.zig:71-72`. Grid and threadgroup per variant in `stock_qqmm.zig` and `stock_route.zig`.
- Unit `kg_ops_mlx_all_fp_quantized`: `mlx_stock`, Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_all_fp_quantized.metal.unit`). `fp_quantized.metal` is MLX v0.33.0 verbatim; GPU tests require bit-exact output against MLX 0.33.0.

## Tests
- `gpu: #1468 mlx_qqmm and mlx_gather_qqmm on MLX 0.33.0 FP quantized kernels` (`src/gpu_tests/matmul.zig:1998`); `gpu: #1468 nvfp4 quantized_matmul global_scale across bf16/f16/f32, routes, and refusals` (`src/gpu_tests/mlx_compat.zig:10418`); `stock_route (#1000): non-NAX plain MXFP8 and MXFP4 quantized_matmul routing` (`src/tests.zig:15827`).

## Limits
- No NAX matrix units here (NAX is `qs_mlx_all_fp_quantized_nax.metal`). `mxfp4`/`mxfp8`: group size 32, bits 4/8; `nvfp4`: group size 16, bits 4, optional `global_scale`.
