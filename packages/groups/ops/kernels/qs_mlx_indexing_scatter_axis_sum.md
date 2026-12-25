# qs_mlx_indexing_scatter_axis_sum.metal

Adds `upd` into `out` along one axis at `indices`, backing `mlx_scatter_add_axis` (`ScatterAxis` with op `Sum`). It includes the vendored MLX 0.33.0 headers `utils.h`, `reduce_utils.h` and `indexing/scatter_axis.h` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`) and, with its own macros, instantiates `scatter_axis` with `Sum<T>` for 10 data dtypes, 8 integer index dtypes and 4 contiguity combinations, plus the `complex64` sum row.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_scatter_add_axis"] --> enc["encodeScatterAxis (src/mlx_compat/stock_indexing.zig)"]
  enc --> unit["unit kg_ops_mlx_indexing_scatter_axis_sum"]
  unit --> vend["indexing/scatter_axis.h (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `upd` (0), `indices` (1) | bool, u8..u32, i8..i32, f16, f32, bf16; complex64 sum; integer index | index shape | contiguous (`c`) or strided (`nc`) each |
| `out` (2) | same as `upd` | `out` shape | atomic add; caller copied `src` first |
| constants (3-10) | int, int64_t | shape minus axis, strides | axis, axis sizes, axis strides |
## Parts that can be swapped

None. Kernel names `scatter_axis<type><idx>_sum_int<cc|cnc|ncc|ncnc>`; complex64 `scatter_axiscomplex64<idx>_sum_...` (`decideScatterAxis`, `decideScatterAxisComplex64`).
## Dispatch

- `decideScatterAxis` and `decideScatterAxisComplex64` (`stock_indexing.zig`): grid `{gx, idx_ax_size, gz}` with `gx = size_post`, `idx_ax_size = idx.shape[axis]`, `gz = size_pre`, each `std.math.cast(u32, ...)` or `InvalidShape`; threadgroup `get_block_dims_common(gx, idx_ax_size, gz, 10)`.
- Precompiled when `!large and isIntegralIndexDType(idx.dtype)`; otherwise MLX's JIT template. Unit `kg_ops_mlx_indexing_scatter_axis_sum`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only (`qs_mlx_indexing_scatter_axis_sum.metal.unit`). The kernel body `scatter_axis` comes unchanged from the vendored header. Floating-point sums use atomic add, so the order of adds is not fixed.
- No test runs stock MLX beside this unit. The GPU tests compare with host sums. They use integers and quarter-integer floats, so every order of adds gives the same result.
## Limits

- Run-time checks in `decideScatterAxis`: `src.dtype.byteSize() == 8` or `op != .none and op != .sum` returns `UnsupportedOperation`; `src.ndim == 0 or axis >= src.ndim or idx.ndim != src.ndim or upd.ndim != src.ndim` returns `InvalidShape`. `decideScatterAxisComplex64` returns `UnsupportedOperation` unless `src.dtype == .uint64` (the complex64 carrier) and `op == .sum`.
