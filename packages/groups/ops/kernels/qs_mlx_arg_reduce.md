# qs_mlx_arg_reduce.metal

Holds the whole of MLX 0.33.0 `arg_reduce.metal`: `arg_reduce_general` instantiated as `argmin_<type>` and `argmax_<type>` for 12 dtypes, with `ArgMin`/`ArgMax` comparators (NaN last, lowest index wins ties). Source for `mlx_argmax`/`mlx_argmin` (`argmaxAxis`/`argminAxis`). Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/arg_reduce.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["argmaxAxis / argminAxis (src/ops.zig:306)"] --> unit["unit kg_ops_arg_reduce_mlx"]
  unit --> vendor["packages/mlx_stock_metal/.../arg_reduce.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` | bool, uint8-64, int8-64, float16, float32, bfloat16 | input shape | Buffer 0; strides in buffer 3; strided. |
| `out` | uint32 | output shape (axis removed) | Buffer 1; strides in buffer 4. |
| `shape`, `in_strides`, `out_strides`, `ndim`, `axis_stride`, `axis_size` | int32 / int64 / size_t | as given | Buffers 2 to 7; shapes and strides exclude the reduction axis. |

## Parts that can be swapped
None. Names `argmin_<type>`, `argmax_<type>`, chosen by `stockArgReduceKernelName` (`src/ops.zig:7245`).

## Dispatch and exactness
- Zig dispatch: `groupOpsArgReduceMlxBundle` (`src/ops.zig:306`) and `argReduceAxisWithCaller` (`src/ops.zig:7395`): grid `{tg_x, total_out, 1}`, threadgroup `{tg_x, 1, 1}`; `tg_x` from `mlxThreadgroupThreads(pso, reduce_len, 4, maxInt(u32), 32, MLX_LOCAL_REDUCE_MAX_THREADS)`. Zero scratch.
- Unit `kg_ops_arg_reduce_mlx`: modes `mlx_safe, mlx_stock`, Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_arg_reduce.metal.unit`); the bundle compiles `.mlx_stock` (`src/ops.zig:306`), prewarm proves `argmax_float16` (`src/mlx_compat/prewarm.zig:170-171`). `arg_reduce.metal` is MLX v0.33.0 verbatim; comparators put NaN last and break ties by lowest index.

## Tests
- `gpu: reduce follow-up bool all/any (1pass/2pass/col_2pass) and argmax (1pass/2pass 248320/ties/strided)` (`src/gpu_tests/norm_reduce.zig:2884`).
- `gpu: #1190 PR B / #922 K01-K06 argmax, greedyArgmax, argsort/sort/topk, and categorical exact on NaN, +-0, subnormals, +-inf` (`src/gpu_tests/norm_reduce.zig:3239`).
- `stockMlxReducePlan: single-owner Stock MLX 0.33.0 boundary splits (#1209, #1235)` (`src/op_contract_tests.zig:3598`, arg_reduce section at `:3750`); `gpu: #547 remaining f64 mlx_empty and complex64 ops (... CPU inverse hyp/arange/argreduce)` (`src/gpu_tests/mlx_compat.zig:16492`).

## Limits
- Output is always `uint32`. Float64 argreduce runs on the CPU host path (`src/mlx_compat/mlx.zig:21271`). Metal only (`argmaxAxisRoute`, `src/ops.zig:7366`).
