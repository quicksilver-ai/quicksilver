# qs_mlx_scan.metal

Inclusive or exclusive, forward or reverse cumulative `sum`, `prod`, `max`, `min` or `logaddexp` along one axis, backing `mlx_cumsum_axis` and the other cum* ops. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/scan.metal`, which instantiates `contiguous_scan` and `strided_scan` for every supported dtype pair.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_cumsum_axis"] --> enc["encodeScan (src/mlx_compat/stock_scan.zig:277)"]
  enc --> unit["unit kg_ops_mlx_scan"]
  unit --> vend["kernels/scan.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (0), `out` (1) | bool..u64, i8..i64, f16, f32, bf16, complex64; bool sum → i32/u32 | scan shape | same layout; contiguous when axis stride is 1, else strided |
| constants (2-5) | size_t, int64_t | scalar | axis size; strided adds stride, stride blocks, data size |
## Parts that can be swapped

None. Kernel names `contig_scan_<reverse_><inclusive_|exclusive_><op>_<in>_<out>` and `strided_scan_...` (`stock_scan.zig:132-139`).
## Dispatch

- Grid `{tg, grid[0], grid[1]}`, threadgroup `{tg, 1, 1}`; `tg` from `ScanDecision.threadGroupSize`; 2-D grid from `get_2d_grid_dims_common_divisor` with axis size as divisor (`stock_scan.zig:101-112,149-157,245-246`).
- Unit `kg_ops_mlx_scan`: Metal 3.2, `mlx_stock`, flattened source. Zig `decideScan` (`:117`), `encodeScan` (`:277`), caller `runScan` (`src/mlx_compat/mlx.zig:21690`).
## Exactness

- Math mode `mlx_stock` only; bodies MLX 0.33.0 verbatim; the reduction order is the scan's prefix order. `CumMax`/`CumMin` propagate NaN; on a tie the current value wins (`src/gpu_tests/copy_elem.zig:3245-3251`).
## Tests

- `gpu: #667 qs_elem_tail cum_axis_f32 (cumsum + cummax, all 4 reverse/inclusive modes, NaN/+-0 bits) exact` (`src/gpu_tests/copy_elem.zig:3212`); `gpu: port-1369-part2 #6/#7/#8/#11 match MLX kernels and views` (`src/gpu_tests/mlx_compat.zig:9362`); `src/gpu_tests/mlx_compat.zig:16492`.
## Limits

- Axis stride 0 is copied first (`stock_scan.zig:115-116`). `logaddexp` only for f16, bf16, f32 (`:294`); bool only for sum with i32/u32 output (`:283-289`); output dtype equals input dtype otherwise (`:290`).
