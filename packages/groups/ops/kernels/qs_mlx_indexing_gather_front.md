# qs_mlx_indexing_gather_front.metal

Instantiation wrapper over vendored MLX source. The instantiation macros are the wrapper's own; the kernel template is unchanged in vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/gather_front.h`. It instantiates `gather_front<T, IdxT, LocT = int, N>` for 12 data dtypes, 8 integer index dtypes and `N` in `{1, 2}` (`N = 2` only when `sizeof(T) < 4`). It runs the `take` fast path: index whole rows of `src` along axis 0.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_take along axis 0"] --> plan["stock_indexing.decideGather (gather_front)"] --> enc["stock_indexing.encodeGather"] --> unit["kg_ops_mlx_indexing_gather_front<br/>Metal 3.2, mlx_stock"] --> v["vendored indexing/gather_front.h"]
```

## Inputs and outputs
`src` (`T`, `[rows, row_len]`, buffer 0, row-contiguous, `stride >= 0`); `indices` (`IdxT`, `[K]`, buffer 1); `out` (`T`, `[K, row_len]`, buffer 2); `stride` (int64, buffer 3, the row length); `size` (int32, buffer 4, `src.shape[0]`, for negative-index wrap). `T` is of 12 dtypes (bool through bf16); `IdxT` is one of u8, u16, u32, u64, i8, i16, i32, i64. Kernel name: `gather_front<dtype>_<idxtype>_int_<N>`, for example `gather_frontbfloat16_int32_int_2`.

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and names: `src/mlx_compat/stock_indexing.zig` (`decideGather`, `comptimeGatherFrontKernelList`).

## Dispatch
`decideGather` (`stock_indexing.zig`, `gather_front` branch): `wpt = if (slice_size > 8 and src.dtype.byteSize() < 4) 2 else 1`; grid `{dim_x, dim_y, 1}` with `dim_x = (slice_size + wpt - 1) / wpt` and `dim_y = indices[0].size`, each `std.math.cast(u32, ...)` or `InvalidShape`; threadgroup `get_block_dims_common(dim_x, dim_y, 1, 10)`. Taken when `src.row_contiguous and nidx == 1 and axes[0] == 0 and src.ndim > 0 and slice_sizes[0] == 1 and indices[0].row_contiguous and src.strides[0] >= 0 and slice_size == src.strides[0]`. Backing is precompiled when `!large`, else a JIT tail kernel runs. Template `(T, IdxT, LocT = int, N)`. Unit `kg_ops_mlx_indexing_gather_front`: Metal 3.2, `mlx_stock`, flattened source, `prewarm = mlx_stock`. Zig: `stock_indexing.encodeGather`.

## Exactness
`mlx_stock` only (`qs_mlx_indexing_gather_front.metal.unit`), raw copy; a negative signed index has `size` added (`offset_neg_idx`, called from `gather_front.h`). No test runs stock MLX beside this unit; the GPU tests compare with host-picked table rows.

## Tests
- `gpu: drop-in quicksilver.mlx ABI + ext.Arena + ext.ReplayGraph auto-capture` (`src/gpu_tests/mlx_compat.zig`): `mlx_take_axis` on axis 0 of a bf16 `[16, 64]` table with int32 ids takes this fast path (`N = 2`). It checks every gathered element exactly against the table row.
- The `Lane D1 (16-entry epoch ring, ...)` test (`src/gpu_tests/runtime.zig`): `mlx_take_axis` on axis 0 of a bf16 `[16, 3, 256]` table, with int32 ids (one negative) and uint32 ids. It checks that both results are equal and that each row matches the table exactly.
- `stock_indexing (#1369): decideGather, ...` (`src/tests.zig`): host check, no GPU run. It asserts `gather_front` kernel names, `N = 1` or `2`, the grid, and that a large source picks the JIT tail.
- The `prewarm schedule compiles every eligible unit ...` test (`src/gpu_tests/kernels.zig`): only in builds with `-Dprecompile-metal=true`, it builds the pipeline `gather_frontfloat16_uint32_int_1` from this unit's AOT library with no run-time compile. It does not run the kernel.

## Limits
Only the fast-path condition above; other gathers use `qs_mlx_indexing_gather.metal`. `decideGather` refuses a non-integer index dtype (`UnsupportedOperation`) before this branch. Inputs where `large` holds (`exceeds_int32` on index or `src`, or `out_size > maxInt(i32)`) use a JIT kernel instead. No KGDAG core or slots.
