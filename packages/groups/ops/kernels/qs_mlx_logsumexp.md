# qs_mlx_logsumexp.metal

`log(sum(exp(x)))` along the last axis of each row, backing `mlx_logsumexp*`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/logsumexp.metal`, which instantiates `logsumexp` and `logsumexp_looped` for float32, float16 and bfloat16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_logsumexp_axes"] --> enc["encodeLogSumExp (src/mlx_compat/stock_logsumexp.zig)"]
  enc --> unit["unit kg_ops_mlx_logsumexp"]
  unit --> vend["kernels/logsumexp.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (0), `out` (1) | f32, f16, bf16 | `[n_rows, axis_size]`; `[n_rows, 1]` | row-contiguous, last axis stride 1; out one value per row |
| `axis_size` (2) | int | scalar | constant |
## Parts that can be swapped

None. Kernel names `block_logsumexp_<type>` (`axis_size <= LOGSUMEXP_LOOPED_LIMIT`, 4096) and `looped_logsumexp_<type>` (`kernelName`, `stock_logsumexp.zig`).
## Dispatch

- `encodeLogSumExp` (runtime): `group = simd_size * ((needed + simd_size - 1) / simd_size)` with `needed = (axis_size + n_reads - 1) / n_reads`, `n_reads = 4`, `simd_size = 32`, when `axis_size <= LOGSUMEXP_LOOPED_LIMIT`; else `bound.max_threads`. Each `sk.RowSlices` slice launches `{s.rows * group, 1, 1}` threads; `RowSlices.next` (`stock_kernel.zig`) caps a slice at `(maxInt(u32) / group_size) & ~15` rows.
- Unit `kg_ops_mlx_logsumexp` (`qs_mlx_logsumexp.metal.unit`): Metal 3.2, `modes = mlx_stock`, flattened source, `prewarm = mlx_stock`. Zig caller `logSumExpLastAxis` (`src/mlx_compat/mlx.zig`), which copies the input to contiguous unless it is contiguous with last-axis stride 1.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. `simd_max`, `fast::exp`, `simd_sum`; an infinite maximum is written as that maximum (`logsumexp.h`).
## Tests

- No GPU test in `src/gpu_tests/` reaches this unit. The `mlx_logsumexp*` GPU tests there use complex64 (the composition path) or float64 (the host path).
- Parity rows `mlx_logsumexp_axis` and `logsumexp.*` (`scripts/abi/cases/reduce.tsv`): block rows at 4096, looped rows at 5003 and 248320, for float32, float16 and bfloat16. `parity.py` compares them bit for bit with stock MLX on the same device.
- Host test (no GPU) in `src/tests.zig`: checks that `kernelName` gives `block_logsumexp_float16` at 4096 and `looped_logsumexp_bfloat16` at 4097.
## Limits

- `mlx_logsumexp_axes` (`mlx.zig`, runtime) refuses `elemCount() == 0` and uses this kernel only when the axes reduce the last dimension (`reduce_last_dim`) and the input is not complex64; other axes and complex64 run a `max`/`exp`/`sum`/`log` composition. Non-float inputs are cast to float32 first.
- `encodeLogSumExp` returns `InvalidDType` for any dtype other than float32, float16 or bfloat16. `float64` goes to `runLogSumExpHostF64Axes`, which refuses a GPU stream (`!isCpuStream(s)`).
