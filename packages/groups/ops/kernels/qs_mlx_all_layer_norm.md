# qs_mlx_all_layer_norm.metal

Wrapper only: includes the vendored MLX 0.33.0 `packages/mlx_stock_metal/mlx/backend/metal/kernels/layer_norm.metal`, holding `layer_norm`, `layer_norm_looped` and their vjp kernels for `float32`, `float16` and `bfloat16`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["unit kg_ops_mlx_all_layer_norm<br/>(no code caller found)"] --> vendor["packages/mlx_stock_metal/.../layer_norm.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | float32 / float16 / bfloat16 | `[rows, axis]` | Row-major; last axis normalized. |
| `w`, `b` (optional) | same or float32 | `[axis]` | Buffer slots 1 and 2. |
| `out` | same as `x` | `[rows, axis]` | Buffer slot 3. |

## Parts that can be swapped
None. Names `layer_norm<type>`, `layer_norm_looped<type>`; `vjp_layer_norm*` also instantiated (vendored file).

## Dispatch
- No Zig caller of `kg_ops_mlx_all_layer_norm` found. The live `mlx_fast_layer_norm` path compiles the sibling unit `kg_ops_layer_norm_mlx` (`qs_mlx_layer_norm.metal`) through `stockLayerNormKernelName` / `chooseStockLayerNorm` (`src/mlx_compat/mlx.zig:29248`, `:29259`, `:34012`); looped above axis size 6656.
- Unit `kg_ops_mlx_all_layer_norm`: `mlx_stock`, Metal 3.2, no prewarm (`qs_mlx_all_layer_norm.metal.unit`).

## Exactness
`mlx_stock` (`qs_mlx_all_layer_norm.metal.unit`). `layer_norm.metal` is MLX v0.33.0 verbatim.

## Tests
- No test found that dispatches `kg_ops_mlx_all_layer_norm`. The live unit is tested by `gpu: #1356 f16 mlx_fast_rms_norm and mlx_fast_layer_norm zero-cast single-dispatch (stock MLX rms_norm.metal + layer_norm.metal)` (`src/gpu_tests/norm_reduce.zig:3969`).

## Limits
- Whole-file wrapper not selected by the layer_norm route today. Metal only; `float32`, `float16`, `bfloat16`.
