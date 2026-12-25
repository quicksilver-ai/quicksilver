# qs_mlx_layer_norm.metal

Layer normalization over the last axis, `(x - mean) * rsqrt(var + eps) * w + b`, backing `mlx_fast_layer_norm`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/layer_norm.metal`, which instantiates `layer_norm_single_row`, `layer_norm_looped`, `vjp_layer_norm_single_row` and `vjp_layer_norm_looped` for float32, float16 and bfloat16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_layer_norm"] --> run["Runner.run in mlx_fast_layer_norm (src/mlx_compat/mlx.zig)"]
  run --> unit["unit kg_ops_layer_norm_mlx"]
  unit --> vend["kernels/layer_norm.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` (0), `out` (3) | f32, f16, bf16 (promoted) | `[rows, axis_size]` | dense, last axis stride 1; `out` row-contiguous |
| `w` (1), `b` (2) | same as `x` | `[axis_size]` | any stride `w_stride`, `b_stride` |
| constants (4-7) | float, uint | scalar | `eps`, `axis_size`, `w_stride`, `b_stride` |
## Parts that can be swapped

None. Kernel names `layer_norm<type>` and `layer_norm_looped<type>` (`stockLayerNormKernelName`, `src/mlx_compat/mlx.zig`; looped when `axis_size > 6656`); the VJP kernels have no dispatch site in `src/`.
## Dispatch

- `chooseStockLayerNorm` (`mlx.zig`, runtime): for `axis_size <= looped_limit` (6656) the threadgroup is `simd_size * ceilDiv(ceilDiv(axis_size, n_reads), simd_size)` with `n_reads = 8`, `simd_size = 32`, and returns `InvalidShape` if `tg > max_tg_threads`; otherwise `tg_size = max_tg_threads`. `Runner.run` launches `{chunk, 1, 1}` threadgroups with `chunk = @min(rows - row, maxInt(u32))` per loop step.
- Unit `kg_ops_layer_norm_mlx` (`qs_mlx_layer_norm.metal.unit`): `modes = mlx_safe, mlx_stock`, Metal 3.2, flattened source. `Runner.run` compiles the pipeline with `.mlx_stock`.
## Exactness

- Body MLX 0.33.0 verbatim. Normalizer `metal::precise::rsqrt(normalizer / axis_size + eps)`; two-stage `simd_sum`; output cast to `T` before the weight and bias multiply (`layer_norm.metal`).
## Tests

- The f16 zero-cast test of `mlx_fast_rms_norm` and `mlx_fast_layer_norm` (`src/gpu_tests/norm_reduce.zig`) runs float16 layer norm single-row and looped (`axis_size` 6657), affine, with no weight and bias, and with a strided weight. It checks one dispatch per call and a float16 output. It does not check values.
- The reversed-views test (`src/gpu_tests/mlx_compat.zig`) runs float32 layer norm on reversed `x`, `w` and `b`. It checks the result bit for bit against the same call on contiguous copies, and one case within 1e-4 of an f64 host reference.
- Parity rows `mlx_fast_layer_norm` and `layer_norm.*` (`scripts/abi/cases/norm.tsv`): `parity.py` compares them bit for bit with stock MLX on the same device.
- Host test (no GPU) in `src/tests.zig`: checks the kernel names and threadgroup sizes that `chooseStockLayerNorm` picks against the stock MLX 0.33.0 cutoffs.
## Limits

- Runtime checks in `mlx_fast_layer_norm` (`mlx.zig`): `x` with `ndim == 0` refused; `weight` and `bias` each need `ndim == 1` and `shape[0] == x.shape[-1]`; the promoted dtype must be floating; `axis_size` must fit `u32`. Empty `x` returns `mlx_astype` to the promoted dtype. `chooseStockLayerNorm` returns `InvalidShape` on `axis_size == 0 or max_tg_threads < simd_size` and on a single-row threadgroup above `max_tg_threads`.
- A `float64` `x`, or a `float64` `weight` (or `bias` with a weight), goes to `runLayerNormHostF64`, which refuses a GPU stream and computes on the host. A `float64` `bias` without a weight is refused on a GPU stream (`!isCpuStream(s)`) and cast to `x`'s dtype on the CPU stream.
