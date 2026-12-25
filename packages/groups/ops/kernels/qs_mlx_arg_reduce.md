# qs_mlx_arg_reduce.metal

Holds the whole of MLX 0.33.0 `arg_reduce.metal`: `arg_reduce_general` instantiated as `argmin_<type>` and `argmax_<type>` for 12 dtypes, with `ArgMin`/`ArgMax` comparators (NaN last, lowest index wins ties). Source for `mlx_argmax`/`mlx_argmin` (`argmaxAxis`/`argminAxis`). Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/arg_reduce.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["argmaxAxis / argminAxis (src/ops.zig)"] --> unit["unit kg_ops_arg_reduce_mlx"]
  unit --> vendor["packages/mlx_stock_metal/.../arg_reduce.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` | bool, uint8-64, int8-64, float16, float32, bfloat16 | input shape | Buffer 0; strides in buffer 3; strided. |
| `out` | uint32 | output shape (axis removed) | Buffer 1; strides in buffer 4. |
| `shape`, `in_strides`, `out_strides`, `ndim`, `axis_stride`, `axis_size` | int32 / int64 / size_t | as given | Buffers 2 to 7; shapes and strides exclude the reduction axis. |

## Parts that can be swapped
None. Names `argmin_<type>`, `argmax_<type>`, chosen by `stockArgReduceKernelName` (`src/ops.zig`).

## Dispatch and exactness
- Zig dispatch: `groupOpsArgReduceMlxBundle` and `argReduceAxisWithCaller` (`src/ops.zig`): grid `{ tg_x, v.dims.total_out, 1 }`, threadgroup `{ tg_x, 1, 1 }`, with `tg_x = mlxThreadgroupThreads(pso, v.dims.reduce_len, 4, std.math.maxInt(u32), 32, MLX_LOCAL_REDUCE_MAX_THREADS)`. It returns without a launch when `total_out == 0`. Zero scratch.
- Unit `kg_ops_arg_reduce_mlx`: modes `mlx_safe, mlx_stock`, Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_arg_reduce.metal.unit`); `groupOpsArgReduceMlxBundle` always compiles `.mlx_stock`, and prewarm compiles `argmax_float16` (`src/mlx_compat/prewarm.zig`). `arg_reduce.metal` is MLX v0.33.0 verbatim; comparators put NaN last and break ties by lowest index.

## Tests
- `gpu: reduce follow-up bool all/any (1pass/2pass/col_2pass) and argmax (1pass/2pass 248320/ties/strided)` (`src/gpu_tests/norm_reduce.zig`).
- `gpu: #1190 PR B / #922 K01-K06 argmax, greedyArgmax, argsort/sort/topk, and categorical exact on NaN, +-0, subnormals, +-inf` (`src/gpu_tests/norm_reduce.zig`).
- `stockMlxReducePlan: single-owner Stock MLX 0.33.0 boundary splits (#1209, #1235)` (`src/op_contract_tests.zig`); `gpu: #547 remaining f64 mlx_empty and complex64 ops (diff, tri, searchsorted, slice_update*, dynamic slice, CPU inverse hyp/arange/argreduce)` (`src/gpu_tests/mlx_compat.zig`).

## Limits
- Output is always `uint32`. `runArgReduceAxis` (`src/mlx_compat/mlx.zig`) sends float64 to `runArgReduceAxisHostF64` and complex64 to `runArgReduceAxisComplex64Cpu`, and refuses a zero-size input. `argmaxAxisRoute` (`src/ops.zig`) is a run-time check: Metal with `isArgReduceDTypeSupported(src.dtype)` gives `.mlx_stock`, other dtypes `InvalidDType`, and CUDA/HIP/RDNA4 `UnsupportedOperation`.
