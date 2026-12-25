# qs_mlx_sort.metal

Sorts, argsorts, partitions and argpartitions along one axis, backing `mlx_sort_axis`, `mlx_argsort_axis`, `mlx_partition_axis` and `mlx_argpartition_axis`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/sort.metal`, which instantiates `block_sort`, `block_sort_nc`, `mb_block_sort`, `mb_block_partition` and `mb_block_merge` per dtype and block size.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_sort_axis / mlx_argsort_axis"] --> plan["stock_sort.planSort (src/mlx_compat/stock_sort.zig)"]
  plan --> enc["encodeSingleBlockSort / encodeMultiBlockSort (stock_sort.zig)"]
  enc --> unit["unit kg_ops_mlx_sort"]
  unit --> vend["kernels/sort.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `src` (0) | u8..u32, i8..i32, f16, f32, bf16, bool; 64-bit and complex64 at bn <= 256 | sorted axis shape | strided |
| `dst` (1) | same, or uint32 for argsort | same | contiguous (`c`) or strided (`nc`) |
| multi-block scratch | `vals0/1`, `idxs0/1`, `parts` | ping-pong | scratch buffers |
| constants | int, int64_t | small arrays | axis size, strides, non-contiguous shape and strides |
## Parts that can be swapped

None. Names `<c|nc>[arg]_block_sort_<in>_<out>_bn<bn>_tn4`, or `sort_mbsort_*`, `partition_mbsort_*`, `merge_mbsort_*` (`planSortImpl`, `stock_sort.zig`).
## Dispatch

- `planSortImpl` (runtime): `potential_bn = (size_sorted + TN - 1) / TN` with `TN = 4`; `bn` is 512, 256, 128, 64 or 32 for `potential_bn > 256`, `> 128`, `> 64`, `> 32`, else; `bn = 256` when `bn == 512 and in_dt.byteSize() > 4`. Multi-block when `n_blocks = ceil(size_sorted / (bn * TN)) > 1`.
- `encodeSingleBlockSort` threadgroups `{1, plan.n_rows, 1}`, threadgroup `{plan.bn, 1, 1}`. `encodeMultiBlockSort`: block sort and each merge `{plan.n_blocks, plan.n_rows, 1}` with `{plan.bn, 1, 1}`; each partition `{1, plan.n_rows, 1}` with `n_thr_part = @min(@min(plan.n_blocks + 1, 1024), pso_part.max_tg_threads)`. Unit `kg_ops_mlx_sort`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; bodies MLX 0.33.0 verbatim. Ties and NaN order follow stock MLX's comparison.
## Limits

- `planSortImpl` returns `InvalidShape` when `n_rows` or `n_blocks` does not fit `u32`, or an axis stride does not fit `i32`. `runStockSortAxis` (`src/mlx_compat/mlx.zig`) first makes the input contiguous when `strides[ax]` does not fit `i32`, refuses `ndim == 0` and a `kth` outside the axis, and returns an empty output for an empty input. `float64` goes to `runStockSortAxisHostF64`; complex64 goes to `runStockSortAxisComplex64` (`planSortComplex64`).
