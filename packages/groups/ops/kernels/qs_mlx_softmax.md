# qs_mlx_softmax.metal

Softmax over the last axis, `exp(x - max) / sum(exp(x - max))`, backing `mlx_softmax` and the `mlx` order of `softmaxAxisPrecise`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/softmax.metal`, which instantiates `softmax_single_row` and `softmax_looped` for float32, float16 and bfloat16, plus the `_precise_` float32-accumulating forms for float16 and bfloat16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_softmax_axes / ops.softmaxAxisPrecise"] --> disp["dispatchSoftmaxAxisMetal (src/ops.zig)"]
  disp --> unit["unit kg_ops_softmax_mlx"]
  unit --> vend["kernels/softmax.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (0), `out` (1) | f32, f16, bf16 (equal dtypes) | `[outer, axis_size]` | row-contiguous, last axis stride 1 |
| `axis_size` (2) | int | scalar | constant |
## Parts that can be swapped

None. Kernel names `block_softmax_<type>`, `looped_softmax_<type>`, and `_precise_` forms for float16 and bfloat16 (`stockSoftmaxKernelName`, `src/ops.zig`).
## Dispatch

- `dispatchSoftmaxAxisMetal`, route `.mlx_row` (runtime): looped when `reduce_len > SOFTMAX_LOOPED_LIMIT` (4096); a block plan switches to looped when `reduce_len > tg_x * 4`. `tg_x` comes from `mlxThreadgroupThreads(pso, reduce_len, 4, limit, 32, MLX_LOCAL_REDUCE_MAX_THREADS)`. Threadgroups `{outer, 1, 1}`, threadgroup `{tg_x, 1, 1}`. A looped plan returns `ThreadgroupSizeExceeded` if `tg_x < MLX_LOCAL_REDUCE_MAX_THREADS` (`32 * 32`).
- Unit `kg_ops_softmax_mlx` (`qs_mlx_softmax.metal.unit`): `modes = mlx_safe, mlx_stock`, Metal 3.2, flattened source, `prewarm = mlx_stock`. `groupOpsSoftmaxMlxBundle` always compiles with `.math_mode = .mlx_stock`.
## Exactness

- Body MLX 0.33.0 verbatim. Exponent is `fast::exp(x - max)`; float32 accumulates in float32, non-precise float16 and bfloat16 in `T`.
## Tests

- The looped-fallback test at a 512-thread limit (`src/gpu_tests/norm_reduce.zig`) calls `ops.softmaxAxisPrecise` with the `mlx` order on rows of 3000 and 4096 (bfloat16 precise and non-precise, float32). It caps the cached block pipelines at 512 threads, so the block plan falls back to the looped kernel. It checks every element against an f64 host reference within a tolerance.
- Parity rows `softmax_mlx.*` (`scripts/abi/cases/norm.tsv`): block and looped rows for float32, float16 and bfloat16, precise and fast. `parity.py` compares them bit for bit with stock MLX on the same device.
## Limits

- `softmaxAxisRoute` (runtime) picks `.mlx_row` only when `order == .mlx and inner_u == 1 and src.dtype == dst.dtype` and the dtype is bfloat16, float16 or float32; other cases take `qs_softmax_axis_*`. `float64` goes to `runSoftmaxHostF64` (`src/mlx_compat/mlx.zig`), which refuses a GPU stream.
