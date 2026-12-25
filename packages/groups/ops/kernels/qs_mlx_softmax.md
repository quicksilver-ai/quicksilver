# qs_mlx_softmax.metal

Softmax over the last axis, `exp(x - max) / sum(exp(x - max))`, backing `mlx_softmax` and the `mlx` order of `softmaxAxisPrecise`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/softmax.metal`, which instantiates `softmax_single_row` and `softmax_looped` for float32, float16 and bfloat16, plus the `_precise_` float32-accumulating forms for float16 and bfloat16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_softmax_axes / ops.softmaxAxisPrecise"] --> disp["dispatchSoftmaxAxisMetal (src/ops.zig:7802)"]
  disp --> unit["unit kg_ops_softmax_mlx"]
  unit --> vend["kernels/softmax.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (0), `out` (1) | f32, f16, bf16 (equal dtypes) | `[outer, axis_size]` | row-contiguous, last axis stride 1 |
| `axis_size` (2) | int | scalar | constant |
## Parts that can be swapped

None. Kernel names `block_softmax_<type>`, `looped_softmax_<type>`, and `_precise_` forms for float16 and bfloat16 (`src/ops.zig:7763-7776`).
## Dispatch

- `axis_size <= 4096` uses `block_softmax_*` when `axis_size <= 4 * tg_x`, else `looped_softmax_*`. Grid `{outer, 1, 1}`, threadgroup `{tg_x, 1, 1}` (`ops.zig:7826-7871`). Looped needs `tg_x == 1024`, else `ThreadgroupSizeExceeded` (`:7864-7866`).
- Unit `kg_ops_softmax_mlx`: Metal 3.2, flattened source, prewarmed. The unit is built in both modes; dispatch uses mlx_stock (`ops.zig:298`).
## Exactness

- Body MLX 0.33.0 verbatim. Exponent is `fast::exp(x - max)`; float32 accumulates in float32, non-precise float16 and bfloat16 in `T`.
## Tests

- `gpu: #667 ops_norm_reduce softmaxAxis mlx looped fallback at 512-thread limit` (`src/gpu_tests/norm_reduce.zig:3085`); `gpu: #667 ops_norm_reduce softmaxAxis fast_lossless small/tree (bf16/f32)` (`:659`); `src/gpu_tests/mlx_compat.zig:14536,14695`.
## Limits

- Reaches this kernel only for the last axis, inner size 1 and equal source and destination dtypes; other shapes use `qs_softmax_axis_*` or a composition (`ops.zig:7789-7796`). `float64` is CPU-stream only.
