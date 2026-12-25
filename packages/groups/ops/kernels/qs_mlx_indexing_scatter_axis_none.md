# qs_mlx_indexing_scatter_axis_none.metal

Writes `out[..., idx, ...] = upd` along one axis, backing `mlx_put_along_axis` (`ScatterAxis` with op `None`). It includes the vendored MLX 0.33.0 headers `utils.h`, `reduce_utils.h` and `indexing/scatter_axis.h` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`) and, with its own macros, instantiates `scatter_axis` for 10 data dtypes, 8 integer index dtypes and 4 contiguity combinations.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_put_along_axis"] --> enc["encodeScatterAxis (src/mlx_compat/stock_indexing.zig)"]
  enc --> unit["unit kg_ops_mlx_indexing_scatter_axis_none"]
  unit --> vend["indexing/scatter_axis.h (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `upd` (0), `indices` (1) | bool, u8..u32, i8..i32, f16, f32, bf16; integer index | index shape | contiguous (`c`) or strided (`nc`) each |
| `out` (2) | same as `upd` | `out` shape | atomic write; caller copied `src` first |
| constants (3-10) | int, int64_t | shape minus axis, strides | axis, axis sizes, axis strides |
## Parts that can be swapped

None. Kernel names `scatter_axis<type><idx>_none_int<cc|cnc|ncc|ncnc>`, first letter `UpdC` (`decideScatterAxis`).
## Dispatch

- `decideScatterAxis` (`stock_indexing.zig`): grid `{gx, idx_ax_size, gz}` with `gx = size_post`, `idx_ax_size = idx.shape[axis]`, `gz = size_pre`, each `std.math.cast(u32, ...)` or `InvalidShape`; threadgroup `get_block_dims_common(gx, idx_ax_size, gz, 10)`.
- Precompiled when `!large and isIntegralIndexDType(idx.dtype)`; otherwise MLX's JIT template. Unit `kg_ops_mlx_indexing_scatter_axis_none`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only (`qs_mlx_indexing_scatter_axis_none.metal.unit`). The kernel body `scatter_axis` comes unchanged from the vendored header. Negative signed indices add the axis size (`offset_neg_idx`); writes go through `mlx_atomic<T>`. With duplicate indices the winning write is not fixed.
- No test runs stock MLX beside this unit. The GPU test compares with a host-built expected array.
## Tests

- The `put_along_axis (u8, u16, u32) unique-per-lane + scalar + neg-wrap exact` test (`src/gpu_tests/mlx_compat.zig`): `mlx_put_along_axis` on axis 1 with int32 indices (with negative values) and an update array, then with uint32 indices and a scalar update. Indices are unique per lane, so the expected array is fixed. It checks the output exactly and checks that no JIT kernel ran.
- `stock_indexing (#1369): ..., decideScatterAxis, ...` (`src/tests.zig`): host check, no GPU run. It asserts a `scatter_axis..._none_...` kernel name, that it picks this unit, and that an int64 output is refused.
## Limits

- Run-time checks in `decideScatterAxis`: `src.dtype.byteSize() == 8` or `op != .none and op != .sum` returns `UnsupportedOperation`; `src.ndim == 0 or axis >= src.ndim or idx.ndim != src.ndim or upd.ndim != src.ndim` returns `InvalidShape`.
