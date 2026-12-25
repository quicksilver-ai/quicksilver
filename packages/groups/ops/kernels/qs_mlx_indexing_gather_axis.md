# qs_mlx_indexing_gather_axis.metal

Instantiation wrapper over vendored MLX source. The body is the instantiation macro of MLX v0.33.0 `indexing/gather_axis.h`; the kernel is in vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/indexing/gather_axis.h`. It instantiates `gather_axis<T, IdxT, LocT = int, SrcC, IdxC>` for 12 data dtypes, 8 integer index dtypes and the four contiguity pairs `{cc, cnc, ncc, ncnc}`. It runs `mlx_take_along_axis`: `out[...] = src[... indices[...] ...]` along one axis.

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
`mlx_stock`, raw copy; a negative index has `axis_size` added (`gather_axis.h`). The test requires i32 negative wrap and u32 exact.

## Tests
`gpu: #1369 stock take_along_axis (u8, u16, u32, u64) i32 neg-wrap + u32 exact with zero JIT` (`src/gpu_tests/mlx_compat.zig`); `stock_indexing (#1369): decideGather, decideGatherAxis, decideScatterAxis, decideScatter, decideMaskedScatter` (`src/tests.zig`); `gpu: #1477 prewarm schedule compiles every eligible unit and hot PSO cleanly with zero runtime JIT` (`src/gpu_tests/kernels.zig`).

## Limits
Run-time checks in `decideGatherAxis`: `src.ndim == 0 or axis >= src.ndim or idx.ndim != src.ndim` returns `InvalidShape`, and so does `std.math.cast(u32, ...)` failing on `idx.shape[axis]`, `size_post` or `size_pre`. Bool or float indices use a JIT kernel instead. No KGDAG core or slots.
