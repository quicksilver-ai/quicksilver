# qs_mlx_indexing_scatter_none.metal

Writes `out[indices] = updates`, backing `mlx_scatter` (`Scatter` with op `None`). It includes the vendored MLX 0.33.0 header `indexing/scatter.h`, uses code copied from the MLX JIT indexing header (jit/indexing.h, not vendored here), and instantiates `scatter_impl` for 10 data dtypes, 0 to 2 index arrays, `updc` true or false, and `nwork` 1 or 4.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_scatter"] --> enc["encodeScatter (src/mlx_compat/stock_indexing.zig)"]
  enc --> unit["unit kg_ops_mlx_indexing_scatter_none"]
  unit --> vend["indexing/scatter.h (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `updates` (1), `out` (2) | bool, u8..u32, i8..i32, f16, f32, bf16 | update shape; `out` shape | `updates` contiguous (`updc_true`) or strided; `out` atomic write, copied from `src` first |
| index arrays (20, 21) | int32, uint32, int64 in the precompiled set | index shape | shapes, strides, contiguity in constants 11-13 |
| constants (3-15) | int, int64_t, size_t | small arrays | update and output shapes, strides, ranks, sizes, axes |
## Parts that can be swapped

None. Kernel names `scatter<type><idx>_none_<nidx>_updc_<true|false>_nwork<nwork>_<int|int64_t>` (`decideScatter`).
## Dispatch

- `decideScatter` (`stock_indexing.zig`): with `idx_to_out = idx_size / out.size`, `nwork = 1` if `idx_ndim <= 1 or idx_to_out < 1`, else 4 (`<= 4`), 8 (`< 16`), 16 (`< 32`) or 32. `upd_size` is the product of `upd.shape[idx_ndim..]`; grid `{upd_size, ((upd.size / upd_size) + nwork - 1) / nwork, 1}`, each `std.math.cast(u32, ...)` or `InvalidShape`; threadgroup `get_block_dims_common(grid_x, grid_y, 1, 10)`.
- `isScatterPrecompiled`: false when `large`; `nidx == 0` needs `nwork == 1`; `nidx == 1` needs an int32, uint32 or int64 index and `nwork == 1 or nwork == 4`; `nidx == 2` needs one of those index dtypes and `nwork == 1`; otherwise JIT. Unit `kg_ops_mlx_indexing_scatter_none`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. Negative signed indices add the axis size (`offset_neg_idx`).
## Tests

- `gpu: #1369 stock scatter_add_axis (f32, bf16, i32) + scatter* + masked_scatter + JIT tail counter` (`src/gpu_tests/mlx_compat.zig`); `gpu: port-1369-part2 #6/#7/#8/#11 match MLX kernels and views` (`src/gpu_tests/mlx_compat.zig`, item 11); `stock_indexing (#1369): decideGather, decideGatherAxis, decideScatterAxis, decideScatter, decideMaskedScatter` (`src/tests.zig`).
## Limits

- Run-time checks in `decideScatter`: `out.dtype.byteSize() == 8`, `nidx > METAL_MAX_INDEX_ARRAYS` (20) or a non-integer index dtype returns `UnsupportedOperation`; `indices.len != nidx` or `upd.ndim < idx_ndim` returns `InvalidShape`. The caller copies `src` to `out_t` before `encodeScatter`.
