# qs_mlx_all_reduce.metal

Holds the whole of MLX 0.33.0 `reduce.metal`: init, all-reduce, column-reduce and row-reduce kernels (`init_reduce_*`, `all_reduce_*`, `col_reduce_*`, `row_reduce_*`) for sum, prod, min, max, and, or. Unit for `mlx_*` reductions (`mlx_sum_axis`, `mlx_mean_axis`, `mlx_max_axis`, `mlx_all_axis`, and others) except logsumexp (`kg_ops_mlx_logsumexp`). Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/reduce.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["stock_reduce (src/mlx_compat/stock_reduce.zig:1078,1144,1180,1224)"] --> unit["unit kg_ops_mlx_all_reduce"]
  unit --> vendor["packages/mlx_stock_metal/.../reduce.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` | float16 / float32 / bfloat16 / complex64 / bool | input shape | Buffer slot 0; contiguous, row or column major, or strided. |
| `out` | same or float32 | output shape (axes removed) | Buffer slot 1. |
| `scratch` (two-pass strategies) | same | second-pass buffer | Bound by `stock_reduce.encodeReduce` when the plan has two passes. |

## Parts that can be swapped
None. Kernel names from `stock_reduce.decideReduce` (`src/mlx_compat/stock_reduce.zig:493`) and `formatKernelName` (`:673`); the vendored macros list the kernels.

## Dispatch and exactness
- Strategy and grid: `get_reduction_plan` (`:195`), `get_2d_grid_dims_common` (`:349`), `output_grid_for_col_reduce` (`:434`), `encodeInitReduce` (`:1090`), `encodeReduce` (`:1248`).
- Unit `kg_ops_mlx_all_reduce`: `mlx_stock`, Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_all_reduce.metal.unit`). `reduce.metal` is MLX v0.33.0 verbatim; GPU tests require 0-ULP bit-exact output against Stock MLX 0.33.0.

## Tests
- `stock_reduce (#1362): Stock MLX v0.33.0 reduction decision & kernel mapping contract` (`src/tests.zig:14661`).
- `gpu: #1209 #1235 #1362 stock MLX reduce (bf16 + f32, col/row/all, sum + mean) 0-ULP bit-exact vs Stock MLX 0.33.0` (`src/gpu_tests/norm_reduce.zig:2482`).
- `gpu: #1441 copy, compare, logical, and reduce preserve Stock MLX layout on transposed/broadcast/reversed inputs` (`src/gpu_tests/mlx_compat.zig:11811`).

## Limits
- Two-pass strategies need a scratch tensor (`encodeReduce` takes `scratch_opt`) and refuse a missing one. Argmax/argmin are in `qs_mlx_arg_reduce.metal`.
