# qs_mlx_slicing.metal

Computes the flat source offset of a dynamic slice start, `out[0] = sum_i indices[i] * strides[axes[i]]`, backing `mlx_slice_dynamic` and `mlx_slice_update_dynamic`. The kernel body is built into this file from MLX 0.33.0 `compute_dynamic_offset` (in MLX's mlx/backend/metal/slicing.cpp, not vendored here) for all 8 integer index dtypes.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_slice_dynamic"] --> enc["encodeComputeDynamicOffset (src/mlx_compat/stock_slicing.zig)"]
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

None. One kernel per integer index dtype: `compute_dynamic_offset_<type>` (`encodeComputeDynamicOffset`, `stock_slicing.zig`).
## Dispatch

- `encodeComputeDynamicOffset` launches `{1, 1, 1}` threads with threadgroup `{1, 1, 1}`. Unit `kg_ops_mlx_slicing`: Metal 3.2, mode `mlx_stock`, flattened source; caller `computeDynamicOffsetBox` (`src/mlx_compat/mlx.zig`).
## Exactness

- Math mode `mlx_stock` only. int64 accumulation `acc += indices[i] * strides[axes[i]]` in `i` order `0..n_axes-1` (`compute_dynamic_offset`, `qs_mlx_slicing.metal`). The following copy uses the stock copy kernels in `kg_ops_mlx_copy`.
## Tests

- `#1369 stock_slicing: normalizeDynamicSliceInputs, validateDynamicSliceSize, computeDynamicSliceUpdateShape, dynamic copy plans` (`src/tests.zig`).
- `gpu: #667 #1369 dynamic slice & dynamic slice update (Stock MLX route, all widths, strided, broadcast, 4D)` (`src/gpu_tests/copy_elem.zig`).
- `gpu: #547 remaining f64 mlx_empty and complex64 ops (diff, tri, searchsorted, slice_update*, dynamic slice, CPU inverse hyp/arange/argreduce)` (`src/gpu_tests/mlx_compat.zig`).
## Limits

- `encodeComputeDynamicOffset` (runtime) returns `InvalidShape` on `axes.len == 0 or strides.len == 0` and `InvalidDType` for any index dtype other than the 8 integer types. `computeDynamicOffsetBox` makes the start array contiguous (`ensureContiguousBox`) first.
