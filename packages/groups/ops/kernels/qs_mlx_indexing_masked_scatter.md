# qs_mlx_indexing_masked_scatter.metal

Copies `out[idx] = src[scatter_offsets[idx]]` where `mask[idx]` is true, backing `mlx_masked_scatter`. It includes only the vendored MLX 0.33.0 header `mlx/backend/metal/kernels/indexing/masked_scatter.h` and instantiates `masked_assign_impl` for 12 data dtypes with contiguous and non-contiguous `src`.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_masked_scatter"] --> enc["encodeMaskedScatter (src/mlx_compat/stock_indexing.zig)"]
  enc --> unit["unit kg_ops_mlx_indexing_masked_scatter"]
  unit --> vend["indexing/masked_scatter.h (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `mask` (0), `scatter_offsets` (1) | bool, uint32 | mask shape | contiguous mask; uint32 exclusive cumsum of mask |
| `src` (2), `out` (3) | data dtype | update shape; `out` shape | `src` row-contiguous or strided; `out` copied from `dst` first |
| constants (4-8) | int, int64_t | small arrays | source shape, strides, rank, batch sizes |
## Parts that can be swapped

None. Kernels `masked_assign_<type>_true` and `masked_assign_<type>_false` for 12 data types.
## Dispatch

- `decideMaskedScatter` (`stock_indexing.zig`): kernel name `masked_assign_<type>_<true|false>` from `src.row_contiguous`; `total = std.math.cast(u32, mask_total)`; threadgroup `get_block_dims_common(total, 1, 1, 10)`. `encodeMaskedScatter` launches grid `{total, 1, 1}`.
- Always precompiled (`.unit = .kg_ops_mlx_indexing_masked_scatter`, no JIT tail). Unit `kg_ops_mlx_indexing_masked_scatter`: Metal 3.2, mode `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. An out-of-range `scatter_offsets[idx]` is skipped with a debug log (`masked_scatter.h`); results match stock MLX bit for bit.
## Tests

- `gpu: #1369 stock scatter_add_axis (f32, bf16, i32) + scatter* + masked_scatter + JIT tail counter` (`src/gpu_tests/mlx_compat.zig`); `gpu: port-1369-part2 #6/#7/#8/#11 match MLX kernels and views` (`src/gpu_tests/mlx_compat.zig`, item 7); `stock_indexing (#1369): decideGather, decideGatherAxis, decideScatterAxis, decideScatter, decideMaskedScatter` (`src/tests.zig`).
## Limits

- Run-time checks in `decideMaskedScatter`: `mask_dim0 <= 0 or src.ndim == 0 or src.shape[0] <= 0` returns `InvalidShape`, and so does `mask_total` that does not fit u32. The caller copies `dst` to `out` and computes the offsets (exclusive uint32 cumsum of the mask) before `encodeMaskedScatter`.
