# qs_mlx_layer_norm.metal

Layer normalization over the last axis, `(x - mean) * rsqrt(var + eps) * w + b`, backing `mlx_fast_layer_norm`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/layer_norm.metal`, which instantiates `layer_norm_single_row`, `layer_norm_looped`, `vjp_layer_norm_single_row` and `vjp_layer_norm_looped` for float32, float16 and bfloat16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_layer_norm"] --> run["Runner.run (src/mlx_compat/mlx.zig:33994)"]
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

None. Kernel names `layer_norm<type>` and `layer_norm_looped<type>` (`mlx.zig:29248-29256`); the VJP kernels have no dispatch site found.
## Dispatch

- Single-row (`axis_size <= 6656`): threadgroup `32 * ceil(ceil(axis_size / 8) / 32)`, refused above `max_tg_threads`; looped otherwise: `max_tg_threads`. Grid `{chunk, 1, 1}` at most `2^32 - 1` rows per launch (`mlx.zig:29259-29273,34029-34036`).
- Unit `kg_ops_layer_norm_mlx`: Metal 3.2, flattened source. The unit is built in both modes; dispatch uses mlx_stock (`mlx.zig:34014`).
## Exactness

- Body MLX 0.33.0 verbatim. Normalizer `metal::precise::rsqrt(normalizer / axis_size + eps)`; two-stage `simd_sum`; output cast to `T` before the weight and bias multiply (`layer_norm.metal:109-120`).
## Tests

- `gpu: #1356 f16 mlx_fast_rms_norm and mlx_fast_layer_norm zero-cast single-dispatch` (`src/gpu_tests/norm_reduce.zig:3969`); `chooseStockRmsNorm and chooseStockLayerNorm match Stock MLX 0.33.0 cutoffs and threadgroup sizing (#1356/#1369)` (`src/tests.zig:15324`); `gpu: #1484 signed shiftBytes reversed views...` (`src/gpu_tests/mlx_compat.zig:10969`); `gpu: #397 mlx_fast_* optional array shape and bounds validation` (`:4233`).
## Limits

- `x` rank at least 1; `weight` and `bias` 1-D of size `x.shape[-1]` (`mlx.zig:33943-33959`). Empty `axis_size`, `max_tg_threads < 32` or a single-row threadgroup too large refused (`:29263-29269`). `float64` runs on the CPU stream only.
