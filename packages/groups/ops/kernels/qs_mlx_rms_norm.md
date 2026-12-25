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

- Body MLX 0.33.0 verbatim. Inverse RMS `metal::precise::rsqrt(acc / axis_size + eps)`; two-stage `simd_sum`; `x * inv_rms` is cast to `T` first, then multiplied by the weight in `T` (`rms_norm.metal`).
## Tests

- The f16 zero-cast test of `mlx_fast_rms_norm` and `mlx_fast_layer_norm` (`src/gpu_tests/norm_reduce.zig`) runs float16 RMS norm single-row and looped (`axis_size` 4103), with a weight, with no weight and with a strided weight. It checks one dispatch per call and a float16 output, not values. It also checks that a reversed weight gives the same bits as a contiguous copy of it.
- The reversed-views test (`src/gpu_tests/mlx_compat.zig`) runs float32 RMS norm on reversed `x` and `w`. It checks the result bit for bit against the same call on contiguous copies.
- The result-type test (`src/gpu_tests/mlx_compat.zig`) runs a bfloat16 `x` with a float32 weight. It checks only that the output is float32.
- Parity rows `glayout.fast_rms_norm.*` (`scripts/abi/cases/layout_matmul.tsv`): float32 RMS norm on sliced, transposed, offset, empty and broadcast inputs. `parity.py` compares them bit for bit with stock MLX on the same device.
- Host test (no GPU) in `src/tests.zig`: checks the kernel names and threadgroup sizes that `chooseStockRmsNorm` picks against the stock MLX 0.33.0 cutoffs.
## Limits

- Runtime checks in `mlx_fast_rms_norm` (`mlx.zig`): `x` with `ndim == 0` refused; `weight` must have `ndim == 1` and `shape[0] == x.shape[-1]`; the promoted dtype must be floating; `axis_size` must fit `u32`. Empty `x` returns `mlx_astype` of `x` to the promoted dtype. `chooseStockRmsNorm` returns `InvalidShape` on `axis_size == 0 or max_tg_threads < simd_size` and on a single-row threadgroup above `max_tg_threads`.
- A `float64` `x` or `weight` goes to `runRmsNormHostF64`, which refuses a GPU stream (`!isCpuStream(s)`) and computes on the host.
