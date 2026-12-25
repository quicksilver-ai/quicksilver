# qs_mlx_indexing_scatter_reduce.metal

Applies `sum`, `prod`, `max` or `min` from updates into `out` at `indices`, backing `mlx_scatter_{add,prod,max,min}`, complex64 scatter sum, and reducing `mlx_slice_update_{add,prod,max,min}`. It includes the vendored header `indexing/scatter.h`, uses code copied from the MLX JIT indexing header (jit/indexing.h, not vendored here), and instantiates `scatter_impl` and `slice_update_op_impl` for the float sums and products.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_scatter_add / mlx_slice_update_add"] --> enc["encodeScatter / encodeSliceUpdateOp (stock_indexing.zig)"]
  enc --> unit["unit kg_ops_mlx_indexing_scatter_reduce"]
  unit --> vend["indexing/scatter.h (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `updates` (1 scatter, 0 slice update) | bool, u8..u32, i8..i32, f16, f32, bf16; complex64 sum | update shape | contiguous or strided |
| `out` (2 scatter, 1 slice update) | same as `updates` | `out` or slice shape | atomic reduce in scatter; plain write in slice update |
| index arrays (20, 21), constants (2-7 slice update) | int32, uint32, int64; int, int64_t | index shape; small arrays | path, index metadata; collapsed shape, strides, rank, size, offset |
## Parts that can be swapped

None. Kernel names `scatter<type><idx>_<sum|prod|max|min>_<nidx>_updc_*_nwork*_<int|int64_t>` and `slice_update_<sum|prod>_<type><int|int64_t>_oc_*_updc_*_upds_*_nw<n>_nd<n>` (`decideScatter`, `decideSliceUpdateOp`).
## Dispatch

- Scatter (`decideScatter`, `stock_indexing.zig`): grid `{upd_size, ((upd.size / upd_size) + nwork - 1) / nwork, 1}`, threadgroup `get_block_dims_common(grid_x, grid_y, 1, 10)`; precompiled per `isScatterPrecompiled` (see `qs_mlx_indexing_scatter_none.md`).
- Slice update (`decideSliceUpdateOp`): `nwork = if (last % 4 == 0) 4 else if (last % 2 == 0) 2 else 1`; grid `{dim0 / nwork, dim1, size / (dim0 * dim1)}` with `dim0 = last`; precompiled only when `!large and (op == .sum or op == .prod)`, dtype float32, float16 or bfloat16, `!(upd_row_contiguous and upd_scalar)` and `(!out_contiguous or (nd == 1 and (upd_row_contiguous or upd_scalar)))`. Unit `kg_ops_mlx_indexing_scatter_reduce`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. Atomic float reduction order is not fixed; tests use dyadic values so the result is exact.
## Tests

- `gpu: #1369 stock scatter_add_axis (f32, bf16, i32) + scatter* + masked_scatter + JIT tail counter` (`src/gpu_tests/mlx_compat.zig`); `gpu: port-1369-part2 #6/#7/#8/#11 match MLX kernels and views` (`src/gpu_tests/mlx_compat.zig`, item 11); `mlx_slice_update_{add,prod,max}: one in-place kernel after the copy, source layout kept` (`src/gpu_tests/mlx_compat.zig`); `stock_indexing (#1369): decideGather, decideGatherAxis, decideScatterAxis, decideScatter, decideMaskedScatter` (`src/tests.zig`).
## Limits

- Run-time checks: `decideScatter` refuses `out.dtype.byteSize() == 8` (`UnsupportedOperation`); `decideScatterComplex64` refuses unless `out.dtype == .uint64 and op == .sum`; `decideSliceUpdateOp` refuses `op == .none` (`UnsupportedOperation`) and a grid z that does not fit u32 (`InvalidShape`).
