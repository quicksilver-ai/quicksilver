# qs_mlx_sort.metal

Sorts, argsorts, partitions and argpartitions along one axis, backing `mlx_sort_axis`, `mlx_argsort_axis`, `mlx_partition_axis` and `mlx_argpartition_axis`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/sort.metal`, which instantiates `block_sort`, `block_sort_nc`, `mb_block_sort`, `mb_block_partition` and `mb_block_merge` per dtype and block size.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_sort_axis / mlx_argsort_axis"] --> plan["stock_sort.planSort (src/mlx_compat/stock_sort.zig:85)"]
  plan --> enc["encodeSingleBlockSort / encodeMultiBlockSort (stock_sort.zig:460, 553)"]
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

None. Names `<c|nc>[arg]_block_sort_<in>_<out>_bn<bn>_tn4`, or `sort_mbsort_*`, `partition_mbsort_*`, `merge_mbsort_*` (`stock_sort.zig:200-233`).
## Dispatch

- `bn` 32, 64, 128, 256 or 512 from `ceil(axis_size / 4)`; 512 clamped to 256 for dtypes wider than 4 bytes (`stock_sort.zig:148-161`). Single block grid `{1, n_rows, 1}` threadgroup `{bn, 1, 1}` (`:548`); multi-block `{n_blocks, n_rows, 1}`, partition `{1, n_rows, 1}` (`:654-691`). Unit `kg_ops_mlx_sort`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; bodies MLX 0.33.0 verbatim. Ties and NaN order follow stock MLX's comparison; signed zero, NaN and subnormals checked.
## Tests

- `stock_sort.planSort matches Stock MLX 0.33.0 sort.cpp bn/multi-block/contiguous routing (#1369)` (`src/tests.zig:15202`); `gpu: #1190 PR B / #922 K01-K06 argmax, greedyArgmax, argsort/sort/topk, and categorical exact on NaN, +-0, subnormals, +-inf` (`src/gpu_tests/norm_reduce.zig:3239`); `src/gpu_tests/codec_edge_red.zig:187`; `src/gpu_tests/mlx_compat.zig:13642,12608`.
## Limits

- `n_rows` and the axis stride must fit i32 (`stock_sort.zig:143-145`); a larger stride is made contiguous first (`mlx.zig:24646-24651`). `float64` and complex64 run on the CPU or complex64 path.
