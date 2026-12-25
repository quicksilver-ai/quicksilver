# qs_mlx_indexing_scatter_axis_sum.metal

Adds `upd` into `out` along one axis at `indices`, backing `mlx_scatter_add_axis` (`ScatterAxis` with op `Sum`). It includes the vendored MLX 0.33.0 header `mlx/backend/metal/kernels/indexing/scatter_axis.h` and instantiates `scatter_axis` with `Sum<T>` for 10 data dtypes, 8 integer index dtypes and 4 contiguity combinations, plus the `complex64` sum row.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_scatter_add_axis"] --> enc["encodeScatterAxis (src/mlx_compat/stock_indexing.zig:1579)"]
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

None. Kernel names `scatter_axis<type><idx>_sum_int<cc|cnc|ncc|ncnc>`; complex64 `scatter_axiscomplex64<idx>_sum_...` (`stock_indexing.zig:423-429,474-481`).
## Dispatch

- Grid `{size_post, idx_axis_size, size_pre}`; threadgroup `get_block_dims_common(gx, idx_ax_size, gz, 10)` (`stock_indexing.zig:483-490`).
- Precompiled when `large` is false and the index dtype is integer; otherwise MLX's JIT template (`:510`). Unit `kg_ops_mlx_indexing_scatter_axis_sum`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. Floating-point sums use atomic add, so order is not fixed; integer and dyadic values are tested exact.
## Tests

- `gpu: #1369 stock scatter_add_axis (f32, bf16, i32) + scatter* + masked_scatter + JIT tail counter` (`src/gpu_tests/mlx_compat.zig:2040`); `gpu: #547 remaining f64 mlx_empty and complex64 ops (...)` (`:16492`); `src/tests.zig:15422`.
## Limits

- 8-byte data types and ops other than `none` and `sum` are refused (`stock_indexing.zig:465-466`); complex64 accepts only `sum` (`:415`); rank, shape and stride mismatches are refused (`:467-468`).
