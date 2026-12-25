# qs_mlx_indexing_scatter_none.metal

Writes `out[indices] = updates`, backing `mlx_scatter` (`Scatter` with op `None`). It includes the vendored MLX 0.33.0 headers `indexing/scatter.h` and `jit/indexing.h` and instantiates `scatter_impl` for 10 data dtypes, 0 to 2 index arrays, `updc` true or false, and `nwork` 1 or 4.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_scatter"] --> enc["encodeScatter (src/mlx_compat/stock_indexing.zig:1716)"]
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

None. Kernel names `scatter<type><idx>_none_<nidx>_updc_<true|false>_nwork<nwork>_<int|int64_t>` (`stock_indexing.zig:661-669`).
## Dispatch

- `nwork`: 1 when index rank is at most 1 or `idx_to_out < 1`; else 4, 8, 16 or 32 (`stock_indexing.zig:646-656`). Grid `{upd_size, ceil((out_size / upd_size) / nwork), 1}`; threadgroup `get_block_dims_common(grid_x, grid_y, 1, 10)` (`:671-676`).
- Precompiled only for `nidx` 0 to 2, int32, uint32 or int64 indices, and `nwork` 1 or 4; otherwise JIT (`:610-618,697`). Unit `kg_ops_mlx_indexing_scatter_none`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. Negative signed indices add the axis size (`offset_neg_idx`).
## Tests

- `gpu: #1369 stock scatter_add_axis (f32, bf16, i32) + scatter* + masked_scatter + JIT tail counter` (`src/gpu_tests/mlx_compat.zig:2040`); `gpu: port-1369-part2 #6/#7/#8/#11 match MLX kernels and views` (`:9362`); `src/tests.zig:15422`.
## Limits

- 8-byte output types, more than 20 index arrays, non-integer indices or `upd.ndim` below the index rank are refused (`stock_indexing.zig:629-643`). The caller copies `src` to `out_t` first (`:1715`).
