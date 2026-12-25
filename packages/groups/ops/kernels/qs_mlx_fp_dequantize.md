# qs_mlx_fp_dequantize.metal

Instantiation wrapper over vendored MLX source. The wrapper body is the instantiation macro of MLX v0.33.0 `kernels/fp_quantized.metal`; `fp_dequantize` is in vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized.h:2657`. It instantiates `mxfp4` (group 32, 4 bits), `mxfp8` (group 32, 8 bits) and `nvfp4` (group 16, 4 bits, with and without global scale) for float32, float16 and bfloat16. `mlx_dequantize` uses it in FP modes.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_dequantize (mxfp4 / mxfp8 / nvfp4)"] --> dec["mlx_mxfp.dequantWithCaller (:590)"] --> unit["kg_ops_fp_dequantize_mlx<br/>Metal 3.2, mlx_safe + mlx_stock"] --> v["vendored fp_quantized.h"]
```

## Inputs and outputs
`w` (uint8 packed, buffer 0; the MLX tensor is uint32 over the same bytes; `pack_factor` 1 for mxfp8, 2 for mxfp4 and nvfp4); `scales` (uint8, one per group, buffer 1; E8M0 for mx modes, E4M3 for nvfp4); `global_scale` (float32, buffer 2); `out` (`T`, `[..., K]`, buffer 3). Kernel names `<mode>_dequantize_<type>_gs_<group>_b_<bits>_hgs_<0|1>`; default output bfloat16 (`mlx.zig:36825`).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and names: `src/mlx_mxfp.zig` (`stockFpDequantKernelName`, `dequantWithCaller`).

## Dispatch
`nthreads = rows * K / pack_factor`; grid `{nthreads, 1, 1}` or `{K / pack_factor, rows, 1}` above `UINT32_MAX`; threadgroup `{min(x, max_tg), 1, 1}` (`src/mlx_mxfp.zig:617`). Template `(T, group_size, bits, has_global_scale)`. Unit `kg_ops_fp_dequantize_mlx`: Metal 3.2, `mlx_safe, mlx_stock`, flattened source. Zig: `dequantWithCaller` (`:590`) from `mxfpDequantize` (`mlx.zig:36789`).

## Exactness
Run-time math mode `mlx_stock` (`fpDequantBundle`, `src/mlx_mxfp.zig:164`). `scale = float(q_scale)`, times `global_scale / (F8E4M3_MAX * F4E2M1_MAX)` with global scale (`fp_quantized.h:2672`). `K` must be a non-zero multiple of the group size.

## Tests
`gpu: mxfp8/mxfp4/nvfp4 quantize, dequantize, QMV, NAX QMM (transpose=true and false) parity` (`src/gpu_tests/mxfp.zig:13`); `gpu: #1468 class D1 nvfp4 quantize/dequantize global_scale and FP qmm refusals` (`src/gpu_tests/mlx_compat.zig:12810`).

## Limits
Four modes only; biases are refused and `global_scale` is nvfp4 float32 only (`mlx.zig:25572`, `:25591`); float64 refuses on a GPU stream (`:25578`). No KGDAG core or slots.
