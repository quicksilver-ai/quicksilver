# qs_mlx_logsumexp.metal

`log(sum(exp(x)))` along the last axis of each row, backing `mlx_logsumexp*`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/logsumexp.metal`, which instantiates `logsumexp` and `logsumexp_looped` for float32, float16 and bfloat16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_logsumexp_axes"] --> enc["encodeLogSumExp (src/mlx_compat/stock_logsumexp.zig:21)"]
  enc --> unit["unit kg_ops_mlx_logsumexp"]
  unit --> vend["kernels/logsumexp.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (0), `out` (1) | f32, f16, bf16 | `[n_rows, axis_size]`; `[n_rows, 1]` | row-contiguous, last axis stride 1; out one value per row |
| `axis_size` (2) | int | scalar | constant |
## Parts that can be swapped

None. Kernel names `block_logsumexp_<type>` (`axis_size <= 4096`) and `looped_logsumexp_<type>` (`stock_logsumexp.zig:14-17`).
## Dispatch

- Grid `{s.rows * group, 1, 1}`; `group = 32 * ceil(ceil(axis_size / 4) / 32)` block, else `bound.max_threads`; rows sliced by `sk.RowSlices` to fit uint32 thread counts (`stock_logsumexp.zig:30-42`, `stock_kernel.zig:236-245`).
- Unit `kg_ops_mlx_logsumexp`: Metal 3.2, mode `mlx_stock`, flattened source, prewarmed. Zig caller `logSumExpLastAxis` (`src/mlx_compat/mlx.zig:20716`).
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. `simd_max`, `fast::exp`, `simd_sum`; an infinite maximum is written as that maximum (`logsumexp.h:43-70`).
## Tests

- `stock_binary_two, logsumexp, searchsorted, cross_entropy, random (#1369): kernel names` (`src/tests.zig:14909`); `src/gpu_tests/mlx_compat.zig:14536,14695`.
## Limits

- Last axis only, non-empty input (`mlx.zig:20717-20724`); float32, float16 or bfloat16 only (`stock_logsumexp.zig:45`); `float64` runs on the CPU stream only (`mlx.zig:20759`).
