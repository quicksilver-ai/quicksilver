# qs_mlx_indexing_gather_axis.metal

Instantiation wrapper over vendored MLX source. The instantiation macros are the wrapper's own; the kernel template is unchanged in vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/gather_axis.h`. It instantiates `gather_axis<T, IdxT, LocT = int, SrcC, IdxC>` for 12 data dtypes, 8 integer index dtypes and the four contiguity pairs `{cc, cnc, ncc, ncnc}`. It runs `mlx_take_along_axis`: `out[...] = src[... indices[...] ...]` along one axis.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_take_along_axis"] --> plan["stock_indexing.decideGatherAxis"] --> enc["stock_indexing.encodeGatherAxis"] --> unit["kg_ops_mlx_indexing_gather_axis<br/>Metal 3.2, mlx_stock"] --> v["vendored indexing/gather_axis.h"]
```

## Inputs and outputs
`src` (`T`, buffer 0, contiguous or strided), `indices` (`IdxT`, same rank, buffer 1), `out` (`T`, buffer 2); the remaining axes in order: `shape` (int32[], buffer 3), `src_strides`, `idx_strides` (int64[], buffers 4, 5), `ndim - 1` (usize, buffer 6), `axis`, `axis_size` (int32, buffers 7, 8), `src_ax_stride`, `idx_ax_stride` (u64, buffers 9, 10). Kernel name: `gather_axis<tname><iname>_int<sc><ic>` (`decideGatherAxis`).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route, grid and names: `src/mlx_compat/stock_indexing.zig` (`decideGatherAxis`, `comptimeGatherAxisKernelList`, `encodeGatherAxis`).

## Dispatch
`decideGatherAxis`: grid `{gx, idx_ax_size, gz}` with `gx = size_post` (product of `idx.shape` after `axis`), `idx_ax_size = idx.shape[axis]`, `gz = size_pre` (product before `axis`); threadgroup `get_block_dims_common(gx, idx_ax_size, gz, 10)`. Backing is precompiled only when `!large and isIntegralIndexDType(idx.dtype)`, else a JIT tail kernel runs. Template `(T, IdxT, LocT = int, SrcC, IdxC)`. Unit `kg_ops_mlx_indexing_gather_axis`: Metal 3.2, `mlx_stock`, flattened source, `prewarm = mlx_stock`. Zig: `stock_indexing.encodeGatherAxis`.

## Exactness
`mlx_stock` only (`qs_mlx_indexing_gather_axis.metal.unit`), raw copy; a negative signed index has `axis_size` added (`offset_neg_idx`, called from `gather_axis.h`). No test runs stock MLX beside this unit; the GPU tests compare with host-picked source elements.

## Tests
- The `take_along_axis (u8, u16, u32, u64)` test (`src/gpu_tests/mlx_compat.zig`): `mlx_take_along_axis` on axis 1 with int32 indices (with negative values) and uint32 indices. It checks every output element exactly against the host pick and checks that no JIT kernel ran.
- The complex64 test `... indexing, matmul (GPU + CPU)` (`src/gpu_tests/mlx_compat.zig`): on the GPU stream, `mlx_take_along_axis` of a complex64 array runs this unit with `uint64` elements. It checks two values exactly.
- `stock_indexing (#1369): decideGather, decideGatherAxis, ...` (`src/tests.zig`): host check, no GPU run. It asserts `gather_axis` kernel names, the grid, and that bool and float32 indices pick the JIT tail.
- The `prewarm schedule compiles every eligible unit ...` test (`src/gpu_tests/kernels.zig`): only in builds with `-Dprecompile-metal=true`, it builds the pipeline `gather_axisfloat16uint32_intcc` from this unit's AOT library with no run-time compile. It does not run the kernel.

## Limits
Run-time checks in `decideGatherAxis`: `src.ndim == 0 or axis >= src.ndim or idx.ndim != src.ndim` returns `InvalidShape`, and so does `std.math.cast(u32, ...)` failing on `idx.shape[axis]`, `size_post` or `size_pre`. Bool or float indices use a JIT kernel instead. No KGDAG core or slots.
