# qs_mlx_slicing.metal

Computes the flat source offset of a dynamic slice start, `out[0] = sum_i indices[i] * strides[axes[i]]`, backing `mlx_slice_dynamic` and `mlx_slice_update_dynamic`. The kernel body is built into this file from MLX 0.33.0 `compute_dynamic_offset` (`mlx/backend/metal/slicing.cpp:67-86`) for all 8 integer index dtypes.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_slice_dynamic"] --> enc["encodeComputeDynamicOffset (src/mlx_compat/stock_slicing.zig:106)"]
  enc --> kern["compute_dynamic_offset (this file)"]
  call2["mlx_slice_dynamic_update copy"] --> copy["stock_copy.encodeCopyDynamicInplace (unit kg_ops_mlx_copy)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `indices` (0) | u8, u16, u32, u64, i8, i16, i32, i64 | `[n_axes]` | row-contiguous |
| `offset` (1) | int64 | `[1]` | scalar output |
| `strides` (2), `axes` (3), `n_axes` (4) | int64, int, int | `[ndim]`, `[n_axes]`, scalar | constants |
## Parts that can be swapped

None. One kernel per integer index dtype: `compute_dynamic_offset_<type>` (`stock_slicing.zig:117`).
## Dispatch

- Grid `{1, 1, 1}`; threadgroup `{1, 1, 1}` (`stock_slicing.zig:133`). Unit `kg_ops_mlx_slicing`: Metal 3.2, mode `mlx_stock`, flattened source; caller `computeDynamicOffsetBox` (`src/mlx_compat/mlx.zig:14141`).
## Exactness

- Math mode `mlx_stock` only. int64 accumulation in `i` order `0..n_axes-1` (`qs_mlx_slicing.metal:17-21`). The following copy uses the stock copy kernels in `kg_ops_mlx_copy` (`stock_slicing.zig:7-8`).
## Tests

- `#1369 stock_slicing: normalizeDynamicSliceInputs, validateDynamicSliceSize, computeDynamicSliceUpdateShape, dynamic copy plans` (`src/tests.zig:17691`); `gpu: #667 #1369 dynamic slice & dynamic slice update (Stock MLX route, all widths, strided, broadcast, 4D)` (`src/gpu_tests/copy_elem.zig:2885`); `src/gpu_tests/mlx_compat.zig:16492`.
## Limits

- Empty `axes` or `strides` refused (`stock_slicing.zig:114`); only the 8 integer index dtypes (`:115-136`); the start array is made contiguous first (`mlx.zig:14147`).
