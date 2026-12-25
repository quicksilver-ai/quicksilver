# qs_mlx_indexing_gather.metal

General indexed gather from a source array with 0 to 3 index arrays, backing `mlx_gather`. It includes `utils.h` and `indexing/gather.h` from `packages/mlx_stock_metal/`. The kernel macros are the wrapper's own. Its header comment says they follow the MLX 0.33.0 JIT indexing header (jit/indexing.h), which is not vendored here, so that claim is not checked against a file. It instantiates 12 data dtypes and index ranks 0, 1, 2.
## Graph

Stock MLX, kept as it is on purpose. The kernel body `gather_impl` comes unchanged from the vendored `indexing/gather.h`.

```mermaid
flowchart LR
  call["mlx_gather"] --> enc["encodeGather (src/mlx_compat/stock_indexing.zig)"]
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

- `decideGather` (`stock_indexing.zig`, general branch): grid `{dim0, dim1, dim2}` with `dim0 = indices[0].shape[0]`, `dim1 = indices[0].size / dim0` (rank 2 or more), `dim2 = slice_size`, each `std.math.cast(u32, ...)` or `InvalidShape`; threadgroup `get_block_dims_common(dim0, dim1, dim2, 10)`.
- `in_precompiled = !large and switch (nidx)`: 0 or 1 index arrays, every integer index dtype; 2 or 3, only `isGatherMultiIdxPrecompiled` (int16, int32, uint32, int64, uint64); more than 3 uses the JIT template. `large` is `exceeds_int32` on any index or `src`, or `out_size > maxInt(i32)`.
- Unit `kg_ops_mlx_indexing_gather`: Metal 3.2, mode `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only (`qs_mlx_indexing_gather.metal.unit`). The gather is a raw copy. Negative signed indices add the axis size; unsigned ones do not (`offset_neg_idx` in `indexing/indexing.h`).
- No test runs stock MLX beside this unit. The GPU tests compare each output element with the source element that the host picks.
## Limits

- Run-time checks in `decideGather`: `nidx > METAL_MAX_INDEX_ARRAYS` (20) or a non-integer index dtype (`!isIntegralIndexDType`) returns `UnsupportedOperation`; `axes.len != nidx`, `slice_sizes.len != src.ndim` or a negative slice size returns `InvalidShape`. `gather_front` has its own file `qs_mlx_indexing_gather_front.metal`.
