# qs_mlx_indexing_gather.metal

General indexed gather from a source array with 0 to 3 index arrays, backing `mlx_gather`. It includes `utils.h` and `indexing/gather.h` from `packages/mlx_stock_metal/`; its kernel macros are copied from `jit/indexing.h` (`qs_mlx_indexing_gather.metal:9-10`) for 12 data dtypes and index ranks 0, 1, 2.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_gather"] --> enc["encodeGather (src/mlx_compat/stock_indexing.zig:1362)"]
  enc --> unit["unit kg_ops_mlx_indexing_gather"]
  unit --> vend["indexing/gather.h (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `src` (0), `out` (1) | bool..int64, f16, f32, bf16 | source; index shape + slice sizes | `src` strided (constants 2-5); `out` row-contiguous |
| index arrays (20-22) | integer | index shape | shapes, strides, contiguity in constants 7-10 |
| constants (2-10) | int, int64_t, size_t, bool | small arrays | source shape and strides, slice sizes, axes, index metadata |
## Parts that can be swapped

None. Kernel names `gather<type>_0_0_int` and `gather<type><idx>_<nidx>_<nd>_int`.
## Dispatch

- Grid `{dim0, dim1, slice_size}`; threadgroup `get_block_dims_common(dim0, dim1, slice_size, 10)` (`stock_indexing.zig:295-318`).
- Precompiled when `large` is false and: 0 or 1 index arrays, every integer index dtype; 2 or 3 index arrays, only int16, int32, uint32, int64 or uint64; more than 3 uses the JIT template (`stock_indexing.zig:289-294`).
- Unit `kg_ops_mlx_indexing_gather`: Metal 3.2, mode `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. Negative signed indices add the axis size; unsigned ones do not (`indexing/indexing.h:16-23`); results match stock MLX bit for bit.
## Tests

- `stock_indexing (#1369): decideGather, decideGatherAxis, decideScatterAxis, decideScatter, decideMaskedScatter` (`src/tests.zig:15422`); `#1259 mlx_gather: single dispatch for 3-index int64/narrow/strided gathers, and the mixed-index refusal` (`src/gpu_tests/mlx_compat.zig:6500`).
## Limits

- More than 20 index arrays or a non-integer index dtype is refused (`stock_indexing.zig:31,225,236`). `gather_front` has its own file `qs_mlx_indexing_gather_front.metal`.
