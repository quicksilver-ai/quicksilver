# qs_mlx_quantize.metal

Affine-quantizes a float array into packed integers with per-group scales and biases, backing `mlx_quantize` with `mode = "affine"` and bits 2, 3, 4, 5, 6 or 8 (bits 1 uses `kg_ops_mlx_all_quantized`). It includes the vendored MLX 0.33.0 headers `quantized.h`, `quantized_utils.h`, `steel/gemm/gemm.h` and `utils.h`, and instantiates `affine_quantize` for float32, float16 and bfloat16 with group sizes 32, 64 and 128.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_quantize (affine)"] --> run["QuantKernel.quantize Runner (src/mlx_compat/mlx.zig:25034)"]
  run --> unit["unit kg_ops_quantize_mlx"]
  unit --> vend["kernels/quantized.h (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w` (0) | f32, f16, bf16 | `[rows, K]` | contiguous; K a multiple of `group_size` |
| `out` (1) | uint8 packed | `[rows, K * bits / 8]` | packed integers |
| `scales` (2), `biases` (3) | same as `w` | `[rows, K / group_size]` | group scale and bias |
## Parts that can be swapped

None. Kernel names `affine_quantize_<type>_gs_<group_size>_b_<bits>_hgs_0` (`mlx.zig:25006-25016`); `float16` prints as `half`.
## Dispatch

- One thread per `max(group_size / 32, 1)` input elements; `nthreads = rows * K / per_thread`. Grid `{nthreads, 1, 1}` with threadgroup `min(max_threads, nthreads)` when it fits uint32, else grid `{gx_2d, rows, 1}` (`src/mlx_mxfp.zig:199-208`, `mlx.zig:25046-25053`).
- Unit `kg_ops_quantize_mlx`: Metal 3.2, flattened source. The unit is built in both modes; dispatch uses mlx_stock (`mlx.zig:25038`).
## Exactness

- Body MLX 0.33.0 verbatim. Scale `max((w_max - w_min) / n_bins, eps)` with `eps = 1e-7`, negated when the maximum is the larger side, refined to `edge / round(edge / scale)` (`quantized.h:2785-2798`); each value `min(round((w - bias) / scale), n_bins)` (`:2812`).
## Tests

- `gpu: #1313 mlx_quantize reads bf16/f16/f32 directly (exact 2/4/6/8-bit and peak memory near stock)` (`src/gpu_tests/mlx_compat.zig:6628`); `gpu: #1484 quantized calls refuse a float64 biases or global_scale instead of ignoring it` (`:1145`); `gpu: #1369 part3 Class B2 quantized_matmul N-D batch broadcast and 1-bit affine` (`:12387`); `src/tests.zig:15665`.
## Limits

- Group size 32, 64 or 128; bits 1 through 8; K a multiple of `group_size` (`mlx.zig:24892-24930`). `global_scale` is refused (`:25157`); `float64` is CPU-stream only.
