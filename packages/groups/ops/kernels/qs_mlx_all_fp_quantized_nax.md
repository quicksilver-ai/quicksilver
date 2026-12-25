# qs_mlx_all_fp_quantized_nax.metal

Holds the whole of MLX 0.33.0 `fp_quantized_nax.metal`: the NAX matrix-unit floating-point quantized kernels (`fp_qmm_t_nax`, `fp_qmm_t_nax_splitk`, `fp_gather_qmm_t_nax`, `fp_gather_qmm_rhs_nax`, `fp_qmv_nax`) for `mxfp4`, `mxfp8` and `nvfp4` in `float`, `float16` and `bfloat16`. NAX unit for `mlx_*` FP quantized calls. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized_nax.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_qqmm / mlx_gather_qqmm (src/mlx_compat/stock_qqmm.zig:460)"] --> unit["unit kg_ops_mlx_all_fp_quantized_nax"]
  route["stock_route qmm routes (src/mlx_compat/stock_route.zig:2108)"] --> unit
  gather["stock_gather_qmm (src/mlx_compat/stock_gather_qmm.zig:72)"] --> unit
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
- Zig dispatch: `QqmmPlan.unit` (`src/mlx_compat/stock_qqmm.zig:459`) returns this unit when `use_nax == true`; `mapQmmChoice` (`src/mlx_compat/stock_route.zig:2098`) selects NAX routes; `stock_gather_qmm.zig:71-72`. Grid and threadgroup per variant in `stock_qqmm.zig` and `stock_route.zig`.
- Unit `kg_ops_mlx_all_fp_quantized_nax`: `mlx_stock`, Metal 4.0, `prewarm = mlx_stock` (`qs_mlx_all_fp_quantized_nax.metal.unit`). `fp_quantized_nax.metal` is MLX v0.33.0 verbatim; GPU tests require bit-exact output against MLX 0.33.0.

## Tests
- `gpu: #1468 mlx_qqmm and mlx_gather_qqmm on MLX 0.33.0 FP quantized kernels` (`src/gpu_tests/matmul.zig:1998`); `gpu: #1468 nvfp4 quantized_matmul odd scales byte offset declines qmv_mma/qmv_nax` (`src/gpu_tests/mlx_compat.zig:13343`); `gpu: #1501 MLX_ENABLE_INT8_QMM dispatches stock qmm_int_nax (split_k=1 and split_k>1) off by default` (`src/gpu_tests/mlx_compat.zig:17923`).

## Limits
- Needs Apple GPU NAX matrix units (Metal 4.0); the non-NAX unit is `qs_mlx_all_fp_quantized.metal`. `mxfp4`/`mxfp8`: group size 32, bits 4/8; `nvfp4`: group size 16, bits 4, optional `global_scale`.
