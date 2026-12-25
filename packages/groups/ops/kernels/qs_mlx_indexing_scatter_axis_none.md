# qs_mlx_indexing_scatter_axis_none.metal

Writes `out[..., idx, ...] = upd` along one axis, backing `mlx_put_along_axis` (`ScatterAxis` with op `None`). It includes the vendored MLX 0.33.0 header `mlx/backend/metal/kernels/indexing/scatter_axis.h` and instantiates `scatter_axis` for 10 data dtypes, 8 integer index dtypes and 4 contiguity combinations.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_put_along_axis"] --> enc["encodeScatterAxis (src/mlx_compat/stock_indexing.zig:1579)"]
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

None. Kernel names `scatter_axis<type><idx>_none_int<cc|cnc|ncc|ncnc>`, first letter `UpdC` (`stock_indexing.zig:474-481`).
## Dispatch

- Grid `{size_post, idx_axis_size, size_pre}`; threadgroup `get_block_dims_common(gx, idx_ax_size, gz, 10)` (`stock_indexing.zig:483-490`).
- Precompiled when `large` is false and the index dtype is integer; otherwise MLX's JIT template (`:492-510`). Unit `kg_ops_mlx_indexing_scatter_axis_none`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. Negative signed indices add the axis size. Each output element is written by at most one lane; writes go through `mlx_atomic<T>`.
## Tests

- `gpu: #1369 stock put_along_axis (u8, u16, u32) unique-per-lane + scalar + neg-wrap exact` (`src/gpu_tests/mlx_compat.zig:1935`); `gpu: #547 remaining f64 mlx_empty and complex64 ops (diff, tri, searchsorted, slice_update*, dynamic slice, CPU inverse hyp/arange/argreduce)` (`:16492`); `src/tests.zig:15422`.
## Limits

- 8-byte output types and ops other than `none` and `sum` are refused (`stock_indexing.zig:465-466`); rank, shape and stride mismatches are refused (`:467-468`).
