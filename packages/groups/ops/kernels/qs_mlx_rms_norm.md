# qs_mlx_rms_norm.metal

RMS normalization over the last axis, `x * rsqrt(mean(x * x) + eps) * w`, backing `mlx_fast_rms_norm`. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/rms_norm.metal`, which instantiates `rms_single_row`, `rms_looped`, `vjp_rms_single_row` and `vjp_rms_looped` for float32, float16 and bfloat16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_rms_norm"] --> run["Runner.run (src/mlx_compat/mlx.zig:29480)"]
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

None. Kernel names `rms<type>` and `rms_looped<type>` (`mlx.zig:29221-29228`); the VJP kernels have no dispatch site found.
## Dispatch

- Single-row (`axis_size <= 4096`): threadgroup `32 * ceil(ceil(axis_size / 4) / 32)`, refused above `max_tg_threads`; looped otherwise: `max_tg_threads`. Grid `{chunk, 1, 1}` at most `2^32 - 1` rows per launch (`mlx.zig:29232-29246,29512-29519`).
- Unit `kg_ops_rms_norm_mlx`: Metal 3.2, flattened source, prewarmed. The unit is built in both modes; dispatch uses mlx_stock (`mlx.zig:29497-29501`).
## Exactness

- Body MLX 0.33.0 verbatim. Inverse RMS `metal::precise::rsqrt(acc / axis_size + eps)`; two-stage `simd_sum`; cast to `T` after the weight multiply (`rms_norm.metal:61-71`).
## Tests

- `gpu: #1356 f16 mlx_fast_rms_norm and mlx_fast_layer_norm zero-cast single-dispatch` (`src/gpu_tests/norm_reduce.zig:3969`); `gpu: rms_norm returns result_type(x, weight), as stock's fast.cpp does` (`src/gpu_tests/mlx_compat.zig:179`); `src/tests.zig:15324`; `src/gpu_tests/mlx_compat.zig:10969`.
## Limits

- `x` rank at least 1; `weight` 1-D of size `x.shape[-1]` (`mlx.zig:29452-29458`). Empty `axis_size`, `max_tg_threads < 32` or a single-row threadgroup too large refused (`:29236-29242`). `float64` runs on the CPU stream only.
