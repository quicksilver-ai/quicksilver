# qs_mlx_dequantize.metal

Instantiation wrapper over vendored MLX source. The wrapper body is the instantiation macro of MLX v0.33.0 `kernels/quantized.metal`; `affine_dequantize` is in vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized.h:2853`. It instantiates affine dequantize for float32, float16 and bfloat16, group sizes 32, 64, 128, bits 2, 3, 4, 5, 6 and 8: `q * scale + bias`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_dequantize (affine, bits != 1)"] --> enc["dequantize (mlx.zig:25071)"] --> unit["kg_ops_dequantize_mlx<br/>Metal 3.2, mlx_safe + mlx_stock"] --> v["vendored quantized.h"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w` | uint8 | packed | Buffer 0; pack factor 4, 2 and 1 for bits 2, 4 and 8; 8 for bits 3 and 5; 4 for bit 6 (`quantized.h:18-19`). |
| `scales`, `biases`, `out` | `T` | per group, per group, `[rows, K]` | Buffers 1, 2, 3. |

Kernel name: `affine_dequantize_<type>_gs_<group>_b_<bits>_hgs_0` (`mlx.zig:25059`).

## Parts that can be swapped
Not built from the KGDAG; no slots. Names and dispatch: `src/mlx_compat/mlx.zig`. FP modes: `qs_mlx_fp_dequantize.metal`.

## Dispatch
- `stockDequantizeDims(rows, K, bits)` (`src/mlx_mxfp.zig:210`): grid `{nthreads, 1, 1}` or `{K / pack_factor, rows, 1}`, threadgroup `{min(x, max_tg), 1, 1}` (`mlx.zig:25090`).
- Template `(T, group_size, bits, has_global_scale = false)`. Unit `kg_ops_dequantize_mlx`: Metal 3.2, `mlx_safe, mlx_stock`. Zig dispatch: `dequantize` (`mlx.zig:25071`), from `mlx_dequantize` and `dequantizeAdmitted`.

## Exactness
Run-time math mode `mlx_stock` (`mlx.zig:25082`). Output is `int(q) * scale + bias` in `T` (generic path `quantized.h:2911`).

## Tests
`gpu: #667 qs_elem_slice4b affine quantize_f32 and dequantize_{bf16,f16} all bit-widths (2,3,4,5,6,8) exact` (`src/gpu_tests/mlx_compat.zig:2420`); `gpu: #1369 part3 Class B2 quantized_matmul N-D batch broadcast and 1-bit affine` (`:12387`).

## Limits
Bits 1 uses `kg_ops_mlx_all_quantized` (`mlx.zig:25075`); biases are required. Float64 runs on a CPU-stream host path and refuses on GPU (`:25578`); `global_scale` is refused for affine (`:25595`). No KGDAG core or slots.
