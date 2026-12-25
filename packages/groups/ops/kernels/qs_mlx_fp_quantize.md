# qs_mlx_fp_quantize.metal

Instantiation wrapper over vendored MLX source. It includes the same four headers as stock `fp_quantized.metal`, and the kernel body `fp_quantize` comes unchanged from vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized.h`. The instantiation macro is the wrapper's own: it builds only the quantize kernels, with the same name pattern as stock `instantiate_simple`. One difference: the wrapper passes `half` where stock passes `float16_t`, so the float16 kernel names contain `half`. It instantiates `mxfp4` (group 32, 4 bits), `mxfp8` (group 32, 8 bits) and `nvfp4` (group 16, 4 bits, with and without global scale) for float32, float16 and bfloat16. `mlx_quantize` uses it in FP modes.

## Graph

Stock MLX kernel body, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_quantize (mxfp4 / mxfp8 / nvfp4)"] --> dec["mlx_mxfp.quantWithCaller"] --> unit["kg_ops_fp_quantize_mlx<br/>Metal 3.2, mlx_safe + mlx_stock"] --> v["vendored fp_quantized.h"]
```

## Inputs and outputs
`w` (`T` `[rows, K]`, buffer 0, one value per thread; rank at least 2); `out` (uint8 packed, buffer 1; the MLX tensor is uint32 `[..., K / (32 / bits)]` over the same bytes, `mxfpQuantize` in `mlx.zig`); `scales` (uint8, one per group, buffer 2; E8M0 for mx modes, E4M3 for nvfp4); `global_scale` (float32, buffer 3). Kernel names `<mode>_quantize_<type>_gs_<group>_b_<bits>_hgs_<0|1>`.

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and names: `src/mlx_mxfp.zig` (`stockFpQuantKernelName`, `quantWithCaller`, `stockQuantizeDims`).

## Dispatch
`stockQuantizeDims(rows, K, group_size)` (`src/mlx_mxfp.zig`): `per_thread = @max(group_size / 32, 1)`, `nthreads = (rows * K) / per_thread`, `use_2d = nthreads > std.math.maxInt(u32)`, `gx_2d = K / per_thread`. `quantWithCaller` launches grid `{nthreads, 1, 1}` with threadgroup `{min(maxTotalThreadsPerThreadgroup, nthreads), 1, 1}`, or with `use_2d` grid `{gx_2d, rows, 1}` and threadgroup `{min(maxTotalThreadsPerThreadgroup, gx_2d), 1, 1}`. Template `(T, group_size, bits, has_global_scale)`. Unit `kg_ops_fp_quantize_mlx`: Metal 3.2, `mlx_safe, mlx_stock`, flattened source. Zig: `quantWithCaller` from `mxfpQuantize` (`mlx.zig`).

## Exactness
The unit allows `mlx_safe` and `mlx_stock`; `fpQuantBundle` (`src/mlx_mxfp.zig`) always builds with `mlx_stock`. Order in `fp_quantized.h`: take the max of `|w|` over the simdgroup (mx modes) or over each 16-lane half (nvfp4), and divide it by `F4E2M1_MAX` (4 bits) or `F8E4M3_MAX` (8 bits). With a global scale, multiply by `scale_enc = (F8E4M3_MAX * F4E2M1_MAX) / global_scale`; otherwise mx modes apply `mx_scale_round_up`. Then round the scale to E8M0 (mx) or E4M3 (nvfp4). Each value is quantized from `w * (scale_enc / float(scale))`, where `scale_enc` is 1 without a global scale. A zero scale gives factor 0.

## Tests
- `gpu: mxfp8/mxfp4/nvfp4 quantize, dequantize, QMV, NAX QMM (transpose=true and false) parity` (`src/gpu_tests/mxfp.zig`). Runs bfloat16 quantize for all three modes on the GPU. The quantized weights feed the dequantize and matmul checks; the test does not compare the quantized bytes to stock MLX.
- The nvfp4 global-scale test in `src/gpu_tests/mlx_compat.zig` (`... nvfp4 quantize/dequantize global_scale and FP qmm refusals`). Runs nvfp4 quantize with a float32 global scale (`hgs_1`) for float32, bfloat16 and float16 input. The dequantized round trip must stay within 0.12 of the input (0.05 for a constant input). It also checks the refusals: a non-float32 or non-scalar global scale, and a global scale with `mxfp4`.
- The `stock_quantize` test in `src/tests.zig` (`... stockQuantizeDims and stockFpQuantKernelName match Stock MLX 0.33.0`). A host check with no GPU run: it checks `stockQuantizeDims` and all 12 names from `stockFpQuantKernelName`.

## Limits
Three modes (`Mode`: `mxfp8`, `mxfp4`, `nvfp4`); one scale per 16 values (nvfp4) or per 32 (mx modes). Run-time checks in `mxfpQuantize`: rank at least 2 and a float input (`ndim < 2 or !isFloatDType` refused), `K == 0 or (K % gs) != 0` refused; `prepareNvfp4GlobalScale` refuses a global scale unless `mode == .nvfp4`, a scalar and float32. No KGDAG core or slots.
