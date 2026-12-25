# qs_mlx_all_rms_norm.metal

Wrapper only: includes the vendored MLX 0.33.0 `packages/mlx_stock_metal/mlx/backend/metal/kernels/rms_norm.metal`, holding `rms`, `rms_looped` and their vjp kernels for `float32`, `float16` and `bfloat16`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["unit kg_ops_mlx_all_rms_norm<br/>(no code caller found)"] --> vendor["packages/mlx_stock_metal/.../rms_norm.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | float32 / float16 / bfloat16 | `[rows, axis]` | Row-major; last axis normalized. |
| `w` (optional) | same or float32 | `[axis]` | Buffer slot 1. |
| `out` | same as `x` | `[rows, axis]` | Buffer slot 2. |

## Parts that can be swapped
None. Names `rms<type>`, `rms_looped<type>`; `vjp_rms*` also instantiated (vendored file).

## Dispatch
- No Zig caller of `kg_ops_mlx_all_rms_norm` found. The live `mlx_fast_rms_norm` path compiles the sibling unit `kg_ops_rms_norm_mlx` (`qs_mlx_rms_norm.metal`) through `stockRmsNormKernelName` / `chooseStockRmsNorm` (`src/mlx_compat/mlx.zig:29221`, `:29232`, `:29497`); looped above axis size 4096.
- Unit `kg_ops_mlx_all_rms_norm`: `mlx_stock`, Metal 3.2, no prewarm (`qs_mlx_all_rms_norm.metal.unit`).

## Exactness
`mlx_stock` (`qs_mlx_all_rms_norm.metal.unit`). `rms_norm.metal` is MLX v0.33.0 verbatim.

## Tests
- No test found that dispatches `kg_ops_mlx_all_rms_norm`. The live unit is tested by `gpu: #1356 f16 mlx_fast_rms_norm and mlx_fast_layer_norm zero-cast single-dispatch (stock MLX rms_norm.metal + layer_norm.metal)` (`src/gpu_tests/norm_reduce.zig:3969`).

## Limits
- Whole-file wrapper not selected by the rms_norm route today. Metal only; `float32`, `float16`, `bfloat16`.
