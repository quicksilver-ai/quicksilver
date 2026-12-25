# qs_mlx_all_reduce.metal

Holds the whole of MLX 0.33.0 `reduce.metal`: init, all-reduce, column-reduce and row-reduce kernels (`init_reduce_*`, `all_reduce_*`, `col_reduce_*`, `row_reduce_*`) for sum, prod, min, max, and, or. Unit for `mlx_*` reductions (`mlx_sum_axis`, `mlx_mean_axis`, `mlx_max_axis`, `mlx_all_axis`, and others) except logsumexp (`kg_ops_mlx_logsumexp`). Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/reduce.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["stock_reduce (encodeInitWithContract, encodePassWithContract, encodeInitComplex64Reduce, bindAndPrepare)"] --> unit["unit kg_ops_mlx_all_reduce"]
  unit --> vendor["packages/mlx_stock_metal/.../reduce.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` | bool, integer, float16 / float32 / bfloat16 or complex64 (per op, as instantiated in `reduce.metal`) | input shape | Buffer slot 0; contiguous, row or column major, or strided. |
| `out` | per op in `reduce.metal` (for example `bool` for and/or, `int32` for a sum of small integers or bool) | output shape (axes removed) | Buffer slot 1. |
| `scratch` (two-pass strategies) | same | second-pass buffer | Bound by `stock_reduce.encodeReduce` when the plan has two passes. |

## Parts that can be swapped
None. Kernel names from `stock_reduce.decideReduce` and `formatKernelName` (`src/mlx_compat/stock_reduce.zig`); the vendored macros list the kernels.

## Dispatch and exactness
- Strategy and grid in `stock_reduce.zig`: `get_reduction_plan`, `get_2d_grid_dims_common`, `output_grid_for_col_reduce`, `encodeInitReduce`, `encodeReduce`.
- Unit `kg_ops_mlx_all_reduce`: `mlx_stock`, Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_all_reduce.metal.unit`). The wrapper header says the file is all of `reduce.metal`, verbatim: it only includes the vendored file.

## Tests
- The `stock_reduce` reduction decision and kernel mapping test (`src/tests.zig`). Host check only, no GPU run: it asserts the strategy and the `init_reduce`, `all_reduce`, `col_reduce` and `row_reduce` kernel names.
- The stock MLX reduce test in bf16 and f32 over column, row and all reductions, sum and mean (`src/gpu_tests/norm_reduce.zig`). It runs `mlx_sum_axis` and `mlx_mean_axis` and requires the output bits to equal stored bit patterns that the test names as Stock MLX 0.33.0 output. The stored values are fixed in the test; it does not run stock MLX on the same device.
- The copy, compare, logical and reduce layout test on transposed, broadcast and reversed inputs (`src/gpu_tests/mlx_compat.zig`). Its `mlx_sum` calls check exact values: 30.0 for the broadcast input, the base sum for the reversed input, and a count of 6 for a sum of `mlx_greater` results.

## Limits
- The `all_2pass`, `col_longcolumn` and `col_2pass` strategies need a scratch tensor: `encodeReduce` runs `scratch_opt orelse return ext.Error.InvalidShape` at run time. Argmax/argmin are in `qs_mlx_arg_reduce.metal`.
