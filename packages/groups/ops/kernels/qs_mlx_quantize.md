# qs_mlx_quantize.metal

Affine-quantizes a float array into packed integers with per-group scales and biases, backing `mlx_quantize` with `mode = "affine"` and bits 2, 3, 4, 5, 6 or 8 (bits 1 uses `kg_ops_mlx_all_quantized`). It includes the vendored MLX 0.33.0 headers `quantized.h`, `quantized_utils.h`, `steel/gemm/gemm.h` and `utils.h`, and instantiates `affine_quantize` for float32, float16 and bfloat16 with group sizes 32, 64 and 128.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_quantize (affine)"] --> run["QuantKernel.quantize Runner (src/mlx_compat/mlx.zig)"]
  run --> unit["unit kg_ops_quantize_mlx"]
  unit --> vend["kernels/quantized.h (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w` (0) | f32, f16, bf16 | `[rows, K]` | contiguous; K a multiple of `group_size` |
| `out` (1) | uint32 packed | `[rows, K * bits / 32]` | packed integers |
| `scales` (2), `biases` (3) | same as `w` | `[rows, K / group_size]` | group scale and bias |
## Parts that can be swapped

None. Kernel names `affine_quantize_<type>_gs_<group_size>_b_<bits>_hgs_0` (`QuantKernel.stockAffineQuantName`, `src/mlx_compat/mlx.zig`); `float16` prints as `half` (as `float16_t` when `bits == 1`).
## Dispatch

- `stockQuantizeDims` (`src/mlx_mxfp.zig`): `per_thread = @max(group_size / 32, 1)`, `nthreads = (rows * K) / per_thread`, `gx_2d = K / per_thread`. The Runner in `QuantKernel.quantize` launches `{nt, 1, 1}` threads with `tg_x = @min(pso.maxTotalThreadsPerThreadgroup(), nt)` when `nt_total <= maxInt(u32)`, else `{gx_2d, rows, 1}` with `tg_x = @min(pso.maxTotalThreadsPerThreadgroup(), gx_2d)`. `w_rows == 0` allocates the outputs with no launch.
- Unit `kg_ops_quantize_mlx` (`qs_mlx_quantize.metal.unit`): Metal 3.2, flattened source. The Runner compiles with `.math_mode = .mlx_stock`.
## Exactness

- Body MLX 0.33.0 verbatim. Scale `max((w_max - w_min) / n_bins, eps)` with `eps = 1e-7`, negated when the maximum is the larger side, refined to `edge / round(edge / scale)`; each value `min(round((w - bias) / scale), n_bins)` (`affine_quantize` in `quantized.h`).
## Tests

- `gpu: #1313 mlx_quantize reads bf16/f16/f32 directly (exact 2/4/6/8-bit and peak memory near stock)`, `gpu: #1484 quantized calls refuse a float64 biases or global_scale instead of ignoring it` and `gpu: #1369 part3 Class B2 quantized_matmul N-D batch broadcast and 1-bit affine` (`src/gpu_tests/mlx_compat.zig`).
- `stock_quantize (#1369): stockQuantizeDims and stockFpQuantKernelName match Stock MLX 0.33.0` (`src/tests.zig`).
## Limits

- Runtime checks in `quantAdmit` (`mlx.zig`): `group_size` must be 32, 64 or 128; `bits` must be 1, 2, 3, 4, 5, 6 or 8; `w.ndim >= 2`; `w.shape[-1] > 0`; `w` floating; `K % gs == 0`; `K * bits` and every derived dim must fit `i32`. `mlx_quantize` refuses a given `global_scale` in affine mode (`isGiven(global_scale)`).
