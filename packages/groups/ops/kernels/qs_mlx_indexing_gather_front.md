# qs_mlx_indexing_gather_front.metal

Instantiation wrapper over vendored MLX source. The body is the instantiation macro of MLX v0.33.0 `indexing/gather_front.h`; the kernel is in vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/gather_front.h:8`. It instantiates `gather_front<T, IdxT, LocT = int, N>` for 12 data dtypes, 8 integer index dtypes and `N` in `{1, 2}` (`N = 2` only when `sizeof(T) < 4`). It runs the `take` fast path: index whole rows of `src` along axis 0.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_take along axis 0"] --> plan["stock_indexing.decideGather (gather_front)"] --> enc["stock_indexing.encodeGather"] --> unit["kg_ops_mlx_indexing_gather_front<br/>Metal 3.2, mlx_stock"] --> v["vendored indexing/gather_front.h"]
```

## Inputs and outputs
`src` (`T`, `[rows, row_len]`, buffer 0, row-contiguous, `stride >= 0`); `indices` (`IdxT`, `[K]`, buffer 1); `out` (`T`, `[K, row_len]`, buffer 2); `stride` (int64, buffer 3, the row length); `size` (int32, buffer 4, `src.shape[0]`, for negative-index wrap). `T` is of 12 dtypes (bool through bf16); `IdxT` is one of u8, u16, u32, u64, i8, i16, i32, i64. Kernel name: `gather_front<dtype><idxtype>_int_<N>`.

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and names: `src/mlx_compat/stock_indexing.zig` (`decideGather` at `:217`, `comptimeGatherFrontKernelList` at `:1066`).

## Dispatch
Grid `{ceil(slice_size / wpt), indices.size, 1}`, threadgroup from `get_block_dims_common(dim_x, dim_y, 1, 10)`; `wpt = 2` when `slice_size > 8` and `sizeof(T) < 4`, else 1 (`stock_indexing.zig:251`). Used when one index, `axes[0] == 0`, `slice_sizes[0] == 1`, row-contiguous `src`, `indices`, and `src.strides[0] == slice_size` (`:247`). Precompiled only when `!large` and the index dtype is integral; else a JIT tail kernel runs (`:275`). Template `(T, IdxT, LocT = int, N)`. Unit `kg_ops_mlx_indexing_gather_front`: Metal 3.2, `mlx_stock`, flattened source, `prewarm = mlx_stock`. Zig: `stock_indexing.encodeGather` (`:1362`).

## Exactness
`mlx_stock` (`stock_indexing.zig:1395`), raw copy; a negative index has `size` added (`gather_front.h:16`). The test requires i32 negative wrap and u32 exact.

## Tests
`gpu: #1369 stock take_axis (u8, u16, u32, u64) i32 neg-wrap + u32 exact with zero JIT` (`src/gpu_tests/mlx_compat.zig:1775`); `stock_indexing (#1369): decideGather, ...` (`src/tests.zig:15422`); `gpu: #1477 prewarm schedule ...` (`src/gpu_tests/kernels.zig:2498`).

## Limits
One index tensor, axis 0, slice size 1 only (`stock_indexing.zig:247` to `:249`). Bool or float indices and inputs beyond int32 span use a JIT kernel instead. No KGDAG core or slots.
