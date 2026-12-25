# qs_mlx_all_softmax.metal

Wrapper only: includes the vendored MLX 0.33.0 `packages/mlx_stock_metal/mlx/backend/metal/kernels/softmax.metal`, holding `block_softmax`, `looped_softmax` and their `_precise_` variants for `float32`, `float16` and `bfloat16`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["unit kg_ops_mlx_all_softmax<br/>(no code caller found)"] --> vendor["packages/mlx_stock_metal/.../softmax.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | float16 / bfloat16 / float32 | `[rows, axis]` | Row-major. |
| `out` | same type | `[rows, axis]` | Row-major. |

## Parts that can be swapped
None. Names `block_softmax[_precise]_<type>`, `looped_softmax[_precise]_<type>` (vendored file).

## Dispatch
- No Zig caller of `kg_ops_mlx_all_softmax` found. The live `.mlx` order path uses the sibling unit `kg_ops_softmax_mlx` (`qs_mlx_softmax.metal`) in `groupOpsSoftmaxMlxBundle` (`src/ops.zig:293-300`) and chooses kernel names through `stockSoftmaxKernelName` (`src/ops.zig:7763`).
- Unit `kg_ops_mlx_all_softmax`: `mlx_stock`, Metal 3.2, no prewarm (`qs_mlx_all_softmax.metal.unit`).

## Exactness
`mlx_stock` (`qs_mlx_all_softmax.metal.unit`). `softmax.metal` is MLX v0.33.0 verbatim.

## Tests
- No test found that dispatches `kg_ops_mlx_all_softmax`. The live unit is tested by `gpu: #1190 PR C softmax NaN and +-inf exact (ops.softmaxAxis small/tree and mlx_softmax_axis axis=0, f32/bf16/f16)` (`src/gpu_tests/norm_reduce.zig:3630`).

## Limits
- Whole-file wrapper not selected by the softmax route today. Metal only; `float16`, `bfloat16`, `float32`.
