# qs_mlx_indexing_scatter_reduce.metal

Applies `sum`, `prod`, `max` or `min` from updates into `out` at `indices`, backing `mlx_scatter_{add,prod,max,min}`, complex64 scatter sum, and reducing `mlx_slice_update_{add,prod,max,min}`. It includes the vendored headers `indexing/scatter.h` and `jit/indexing.h` and instantiates `scatter_impl` and `slice_update_op_impl` for the float sums and products.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_scatter_add / mlx_slice_update_add"] --> enc["encodeScatter / encodeSliceUpdateOp (stock_indexing.zig:1716, 1846)"]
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

None. Kernel names `scatter<type><idx>_<sum|prod|max|min>_<nidx>_updc_*_nwork*_<int|int64_t>` and `slice_update_<sum|prod>_<type>_<int|int64_t>_oc_*_updc_*_upds_*_nw<n>_nd<n>` (`stock_indexing.zig:661-669,796-805`).
## Dispatch

- Scatter grid `{upd_size, ceil((out_size / upd_size) / nwork), 1}`, threadgroup `get_block_dims_common(grid_x, grid_y, 1, 10)`; precompiled per `isScatterPrecompiled` (`:610-618,671-697`).
- Slice update grid `{last / nwork, dim1, size / (dim0 * dim1)}`; precompiled only for float sum or prod with `:814-817` layout (`:807-832`). Unit `kg_ops_mlx_indexing_scatter_reduce`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. Atomic float reduction order is not fixed; tests use dyadic values so the result is exact.
## Tests

- `gpu: #1369 stock scatter_add_axis (f32, bf16, i32) + scatter* + masked_scatter + JIT tail counter` (`src/gpu_tests/mlx_compat.zig:2040`); `gpu: port-1369-part2 #6/#7/#8/#11` (`:9362`); `mlx_slice_update_{add,prod,max}: one in-place kernel after the copy, source layout kept` (`:7575`); `src/tests.zig:15422`.
## Limits

- 8-byte data types are refused in `decideScatter` (`stock_indexing.zig:629`); complex64 scatter accepts only `sum`; slice update with op `none` is refused (`:774`).
