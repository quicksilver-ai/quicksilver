# qs_mlx_dequantize.metal

Instantiation wrapper over vendored MLX source. The wrapper has its own macro, built from the `instantiate_simple` pattern of MLX v0.33.0 `kernels/quantized.metal` and limited to `affine_dequantize`. It names float16 `half`, where stock names it `float16_t`. The kernel body `affine_dequantize` is in vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized.h`. It instantiates affine dequantize for float32, float16 and bfloat16, group sizes 32, 64, 128, bits 2, 3, 4, 5, 6 and 8: `q * scale + bias`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_dequantize (affine, bits != 1)"] --> enc["QuantKernel.dequantize (mlx.zig)"] --> unit["kg_ops_dequantize_mlx<br/>Metal 3.2, mlx_safe + mlx_stock"] --> v["vendored quantized.h"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w` | uint32 at the API (`quantAdmit`), read as bytes | packed | Buffer 0; values per byte pack (`get_pack_factor<bits, 8>` in `quantized.h`): 4, 2 and 1 for bits 2, 4 and 8; 8 for bits 3 and 5; 4 for bit 6. |
| `scales`, `biases`, `out` | `T` | per group, per group, `[rows, K]` | Buffers 1, 2, 3. |

Kernel name: `affine_dequantize_<type>_gs_<group>_b_<bits>_hgs_0`, with `<type>` one of `float`, `half` or `bfloat16_t` (`stockAffineDequantName` in `mlx.zig`).

## Parts that can be swapped
Not built from the KGDAG; no slots. Names and dispatch: `src/mlx_compat/mlx.zig`. FP modes: `qs_mlx_fp_dequantize.metal`.

## Dispatch
- `stockDequantizeDims(rows, K, bits)` (`src/mlx_mxfp.zig`) gives `nthreads = rows * K / pack_factor` and `gx_2d = K / pack_factor`. `QuantKernel.dequantize` launches grid `{nt, 1, 1}` with threadgroup `@min(pso.maxTotalThreadsPerThreadgroup(), nt)` when `nt_total <= std.math.maxInt(u32)`, else grid `{gx_2d, rows, 1}` with threadgroup `@min(pso.maxTotalThreadsPerThreadgroup(), gx_2d)`.
- Template `(T, group_size, bits, has_global_scale = false)`. Unit `kg_ops_dequantize_mlx`: Metal 3.2, `mlx_safe, mlx_stock`. Zig dispatch: `QuantKernel.dequantize` (`mlx.zig`), from `mlx_dequantize` through `dequantizeAdmitted`.

## Exactness
Run-time math mode `mlx_stock` (set in `QuantKernel.dequantize`). Output is `int(q) * scale + bias` in `T` (`affine_dequantize` in `quantized.h`).

## Tests
- An affine quantize and dequantize test in `src/gpu_tests/mlx_compat.zig` runs `mlx_dequantize` on the GPU with `bfloat16` and `float16` scales and biases, for bits 2, 3, 4, 5 and 6 at group size 32 and bits 8 at group size 64, on a `[3, 128]` weight. It checks every output bit for bit against a host reference (one fused multiply-add of `q`, scale and bias, rounded to the output dtype). It does not compare with stock MLX on the device.

## Limits
Run-time checks. `QuantKernel.dequantize` picks `kg_ops_mlx_all_quantized` when `qd.bits == 1`. `quantAdmit` (`mlx.zig`) refuses `group_size` other than 32, 64 or 128, `bits` other than 1, 2, 3, 4, 5, 6 or 8, a `w` that is not `uint32` or has `ndim < 2`, missing scales or biases, scales or biases that are not float or not of shape `w.shape[:-1] + [w.shape[-1] * 32 / bits / group_size]`, and biases whose dtype differs from the scales. In `mlx_dequantize`, float64 takes a host path that fails unless `isCpuStream(s)`, and an affine call with `global_scale` is refused. No KGDAG core or slots.
