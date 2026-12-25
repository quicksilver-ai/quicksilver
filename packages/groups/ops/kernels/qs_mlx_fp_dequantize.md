# qs_mlx_fp_dequantize.metal

Instantiation wrapper over vendored MLX source. It includes the same four headers as stock `fp_quantized.metal`, and the kernel body `fp_dequantize` comes unchanged from vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized.h`. The instantiation macro is the wrapper's own: it builds only the dequantize kernels, with the same name pattern as stock `instantiate_simple`. One difference: the wrapper passes `half` where stock passes `float16_t`, so the float16 kernel names contain `half`. It instantiates `mxfp4` (group 32, 4 bits), `mxfp8` (group 32, 8 bits) and `nvfp4` (group 16, 4 bits, with and without global scale) for float32, float16 and bfloat16. `mlx_dequantize` uses it in FP modes.

## Graph

Stock MLX kernel body, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_dequantize (mxfp4 / mxfp8 / nvfp4)"] --> dec["mlx_mxfp.dequantWithCaller"] --> unit["kg_ops_fp_dequantize_mlx<br/>Metal 3.2, mlx_safe + mlx_stock"] --> v["vendored fp_quantized.h"]
```

## Inputs and outputs
`w` (uint8 packed, buffer 0; the MLX tensor is uint32 over the same bytes; `pack_factor` 1 for mxfp8, 2 for mxfp4 and nvfp4); `scales` (uint8, one per group, buffer 1; E8M0 for mx modes, E4M3 for nvfp4); `global_scale` (float32, buffer 2); `out` (`T`, `[..., K]`, buffer 3). Kernel names `<mode>_dequantize_<type>_gs_<group>_b_<bits>_hgs_<0|1>`; default output bfloat16 when no dtype is given (`mxfpDequantize`, `mlx.zig`).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and names: `src/mlx_mxfp.zig` (`stockFpDequantKernelName`, `dequantWithCaller`).

## Dispatch
`dequantWithCaller` (`src/mlx_mxfp.zig`), at run time: `pack_factor = if (mode == .mxfp8) 1 else 2`, `nthreads = rows * K / pack_factor`. If `nthreads <= std.math.maxInt(u32)`: grid `{nthreads, 1, 1}`, threadgroup `{min(maxTotalThreadsPerThreadgroup, nthreads), 1, 1}`; otherwise grid `{K / pack_factor, rows, 1}`, threadgroup `{min(maxTotalThreadsPerThreadgroup, K / pack_factor), 1, 1}`. Template `(T, group_size, bits, has_global_scale)`. Unit `kg_ops_fp_dequantize_mlx`: Metal 3.2, `mlx_safe, mlx_stock`, flattened source. Zig: `dequantWithCaller` from `mxfpDequantize` (`mlx.zig`).

## Exactness
The unit allows `mlx_safe` and `mlx_stock`; `fpDequantBundle` (`src/mlx_mxfp.zig`) always builds with `mlx_stock`. In `fp_quantized.h`: `scale = float(q_scale)`; with global scale, `scale *= global_scale / (F8E4M3_MAX * F4E2M1_MAX)`. Each output is `static_cast<T>(scale * Dequantize<bits>(d))`, computed in float and cast to `T` last.

## Tests
- `gpu: mxfp8/mxfp4/nvfp4 quantize, dequantize, QMV, NAX QMM (transpose=true and false) parity` (`src/gpu_tests/mxfp.zig`). Runs bfloat16 dequantize for all three modes on the GPU. The dequantized weights are only the reference for the quantized matmuls; the test does not compare them to stock MLX or to an f64 value.
- The nvfp4 global-scale test in `src/gpu_tests/mlx_compat.zig` (`... nvfp4 quantize/dequantize global_scale and FP qmm refusals`). Runs float32 nvfp4 dequantize with a global scale (the `hgs_1` kernel). The round trip must stay within 0.12 of the input (0.05 for a constant input). It also checks that a non-float32 global scale is refused.

## Limits
- Three modes (`Mode`: `mxfp8`, `mxfp4`, `nvfp4`). Run-time checks: `dequantWithCaller` returns `InvalidShape` on `K == 0 or (K % mode.groupSize()) != 0`; `mlx_dequantize` refuses `isGiven(biases)` in an FP mode; `prepareNvfp4GlobalScale` refuses a global scale unless `mode == .nvfp4`, a scalar, and float32.
- `mlx_dequantize` refuses float64 (`dtype`, `scales` or `biases`) when `!isCpuStream(s)`. No KGDAG core or slots.
