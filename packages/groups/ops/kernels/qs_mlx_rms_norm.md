# qs_mlx_rms_norm.metal

RMS normalization over the last axis, `x * rsqrt(mean(x * x) + eps) * w`, backing `mlx_fast_rms_norm`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/rms_norm.metal`, which instantiates `rms_single_row`, `rms_looped`, `vjp_rms_single_row` and `vjp_rms_looped` for float32, float16 and bfloat16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_rms_norm"] --> run["Runner.run in mlx_fast_rms_norm (src/mlx_compat/mlx.zig)"]
  run --> unit["unit kg_ops_rms_norm_mlx"]
  unit --> vend["kernels/rms_norm.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` (0), `out` (2) | f32, f16, bf16 (promoted) | `[rows, axis_size]` | dense last axis; `out` row-contiguous |
| `w` (1) | same as `x`; optional | `[axis_size]` | any stride `w_stride`; absent weight passed as a constant |
| constants (3-5) | float, uint | scalar | `eps`, `axis_size`, `w_stride` |
## Parts that can be swapped

None. Kernel names `rms<type>` and `rms_looped<type>` (`stockRmsNormKernelName`, `src/mlx_compat/mlx.zig`; looped when `axis_size > 4096`); the VJP kernels have no dispatch site in `src/`.
## Dispatch

- `chooseStockRmsNorm` (`mlx.zig`, runtime): for `axis_size <= looped_limit` (4096) the threadgroup is `simd_size * ceilDiv(ceilDiv(axis_size, n_reads), simd_size)` with `n_reads = 4`, `simd_size = 32`, and returns `InvalidShape` if `tg > max_tg_threads`; otherwise `tg_size = max_tg_threads`. `Runner.run` launches `{chunk, 1, 1}` threadgroups with `chunk = @min(rows - row, maxInt(u32))` per loop step.
- Unit `kg_ops_rms_norm_mlx` (`qs_mlx_rms_norm.metal.unit`): `modes = mlx_safe, mlx_stock`, Metal 3.2, flattened source, `prewarm = mlx_stock`. `Runner.run` compiles the pipeline with `.mlx_stock`.
## Exactness

- Body MLX 0.33.0 verbatim. Inverse RMS `metal::precise::rsqrt(acc / axis_size + eps)`; two-stage `simd_sum`; cast to `T` after the weight multiply (`rms_norm.metal`).
## Tests

- `gpu: #1356 f16 mlx_fast_rms_norm and mlx_fast_layer_norm zero-cast single-dispatch (stock MLX rms_norm.metal + layer_norm.metal)` (`src/gpu_tests/norm_reduce.zig`); `gpu: rms_norm returns result_type(x, weight), as stock's fast.cpp does` (`src/gpu_tests/mlx_compat.zig`).
- `chooseStockRmsNorm and chooseStockLayerNorm match Stock MLX 0.33.0 cutoffs and threadgroup sizing (#1356/#1369)` (`src/tests.zig`).
## Limits

- Runtime checks in `mlx_fast_rms_norm` (`mlx.zig`): `x` with `ndim == 0` refused; `weight` must have `ndim == 1` and `shape[0] == x.shape[-1]`; the promoted dtype must be floating; `axis_size` must fit `u32`. Empty `x` returns `mlx_astype` of `x` to the promoted dtype. `chooseStockRmsNorm` returns `InvalidShape` on `axis_size == 0 or max_tg_threads < simd_size` and on a single-row threadgroup above `max_tg_threads`.
- A `float64` `x` or `weight` goes to `runRmsNormHostF64`, which refuses a GPU stream (`!isCpuStream(s)`) and computes on the host.
