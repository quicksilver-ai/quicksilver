# qs_mlx_scan.metal

Inclusive or exclusive, forward or reverse cumulative `sum`, `prod`, `max`, `min` or `logaddexp` along one axis, backing `mlx_cumsum_axis` and the other cum* ops. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/scan.metal`, which instantiates `contiguous_scan` and `strided_scan` for every supported dtype pair.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_cumsum_axis"] --> enc["encodeScan (src/mlx_compat/stock_scan.zig)"]
  enc --> unit["unit kg_ops_mlx_scan"]
  unit --> vend["kernels/scan.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (0), `out` (1) | bool..u64, i8..i64, f16, f32, bf16, complex64; bool sum → i32/u32 | scan shape | same layout; contiguous when axis stride is 1, else strided |
| constants (2-5) | size_t, int64_t | scalar | axis size; strided adds stride, stride blocks, data size |
## Parts that can be swapped

None. Kernel names `contig_scan_<reverse_><inclusive_|exclusive_><op>_<in>_<out>` and `strided_scan_<reverse_><inclusive_|exclusive_><op>_<in>_<out>` (`decideScan`, `stock_scan.zig`).
## Dispatch

- `dispatchScanTyped` (runtime) launches `{tg, d.grid[0], d.grid[1]}` threads with threadgroup `{tg, 1, 1}`, `tg = d.threadGroupSize(b.max_total_threads)`. `threadGroupSize`: strided `(32 / n_reads) * 32`; contiguous `min(tg, max_total)` with `tg = ceil(size / (n_reads * 32)) * 32` for `size <= n_reads * 1024`, the same on `size / 2` for `size <= n_reads * 2048`, else `max_total` (`n_reads = 4` for elements of at most 4 bytes, else 2). `decideScan` takes the 2-D grid from `get_2d_grid_dims_common_divisor` with divisor `size` (contiguous) or `size * stride` (strided, then times `stride_blocks`, `InvalidShape` if that overflows `u32`).
- Unit `kg_ops_mlx_scan`: Metal 3.2, `modes = mlx_stock`, flattened source. Caller `runScan` (`src/mlx_compat/mlx.zig`).
## Exactness

- Math mode `mlx_stock` only; bodies MLX 0.33.0 verbatim; the reduction order is the scan's prefix order. `CumMax`/`CumMin` propagate NaN; on a tie the current value wins (checked by the first test below).
## Tests

- `src/gpu_tests/copy_elem.zig`: the `cum_axis_f32` test runs `mlx_cumsum_axis` and `mlx_cummax_axis` on a middle axis (strided scan) in all four reverse and inclusive modes. It checks the bits against a host model of the stock prefix order and of stock `CumMax`, with NaN and signed-zero lanes.
- `src/gpu_tests/mlx_compat.zig`: the test that `mlx_masked_scatter` and a strided bool `mlx_cumsum_axis` pick the stock kernel names `contig_scan_exclusive_sum_bool__uint32` and `contig_scan_inclusive_sum_int32_int32`, with exact integer results.
- `src/gpu_tests/mlx_compat.zig`: the complex64 coverage test runs cumsum, cumprod, cummin, cummax and logcumsumexp on complex64 on the GPU and compares them with the host CPU path within `1e-4`.
## Limits

- `runScan` (runtime) scans in place only when the input is contiguous and `strides[ax] != 0`; otherwise it copies to an `out_dt` output first. `float64` is refused on a GPU stream. Bool `sum` outputs int32.
- `encodeScan` returns `InvalidDType` for `logaddexp` on any type other than float16, bfloat16 or float32, for bool `sum` with an output other than int32 or uint32, and when `out_type != in_type` otherwise.
