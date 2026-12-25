# qs_mlx_fp_quantize.metal

Instantiation wrapper over vendored MLX source. The wrapper body is the instantiation macro of MLX v0.33.0 `kernels/fp_quantized.metal`; `fp_quantize` is in vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized.h`. It instantiates `mxfp4` (group 32, 4 bits), `mxfp8` (group 32, 8 bits) and `nvfp4` (group 16, 4 bits, with and without global scale) for float32, float16 and bfloat16. `mlx_quantize` uses it in FP modes.

## Graph

Stock MLX, kept as it is on purpose.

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
Run-time math mode `mlx_stock` (`fpQuantBundle`, `src/mlx_mxfp.zig`). Scale is the simdgroup max of `|w|` over `F4E2M1_MAX` or `F8E4M3_MAX`; `mx_scale_round_up` for mx modes, E4M3 for nvfp4. With global scale, `(F8E4M3_MAX * F4E2M1_MAX) / global_scale` is applied (`fp_quantized.h`). Zero scale gives factor 0.

## Tests
`gpu: mxfp8/mxfp4/nvfp4 quantize, dequantize, QMV, NAX QMM (transpose=true and false) parity` (`src/gpu_tests/mxfp.zig`); `gpu: #1468 class D1 nvfp4 quantize/dequantize global_scale and FP qmm refusals` (`src/gpu_tests/mlx_compat.zig`).

## Limits
Three modes (`Mode`: `mxfp8`, `mxfp4`, `nvfp4`); one scale per 16 values (nvfp4) or per 32 (mx modes). Run-time checks in `mxfpQuantize`: rank at least 2 and a float input (`ndim < 2 or !isFloatDType` refused), `K == 0 or (K % gs) != 0` refused; `prepareNvfp4GlobalScale` refuses a global scale unless `mode == .nvfp4`, a scalar and float32. No KGDAG core or slots.
