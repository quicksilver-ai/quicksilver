# qs_mlx_indexing_masked_scatter.metal

Copies `out[idx] = src[scatter_offsets[idx]]` where `mask[idx]` is true, backing `mlx_masked_scatter`. It includes the vendored MLX 0.33.0 headers `utils.h` and `indexing/masked_scatter.h` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`) and, with its own macro, instantiates `masked_assign_impl` for 12 data dtypes with contiguous and non-contiguous `src`.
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

- Math mode `mlx_stock` only (`qs_mlx_indexing_masked_scatter.metal.unit`). The kernel body `masked_assign_impl` comes unchanged from the vendored header. An offset with `scatter_offsets[idx] >= src_batch_size` is skipped with a debug log (`masked_scatter.h`).
- No test runs stock MLX beside this unit. The GPU tests compare with host-built expected arrays.
## Tests

- The `scatter_add_axis (f32, bf16, i32) + scatter* + masked_scatter + JIT tail counter` test (`src/gpu_tests/mlx_compat.zig`), part 3: `mlx_masked_scatter` on a float32 `[2, 3]` array. It checks the output exactly against hand-written values and checks that no JIT kernel ran.
- The `port-1369-part2 ... match MLX kernels and views` test (`src/gpu_tests/mlx_compat.zig`), masked-scatter part: float32 `[3, 4]` with a bool mask. It checks the output exactly against a host reference, no cast dispatch, and the scan kernel name for the offsets.
- `stock_indexing (#1369): ..., decideMaskedScatter` (`src/tests.zig`): host check, no GPU run. It asserts `masked_assign_*` kernel names and batch sizes.
## Limits

- Run-time checks in `decideMaskedScatter`: `mask_dim0 <= 0 or src.ndim == 0 or src.shape[0] <= 0` returns `InvalidShape`, and so does `mask_total` that does not fit u32. The caller copies `dst` to `out` and computes the offsets (exclusive uint32 cumsum of the mask) before `encodeMaskedScatter`.
