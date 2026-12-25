# qs_mlx_steel_conv_3d.metal

Implicit-GEMM 3-D convolution: filter taps and input channels form the K dimension of a tiled matrix multiply. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/conv/kernels/steel_conv_3d.metal`, which instantiates `implicit_gemm_conv_3d` for float32, float16 and bfloat16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_conv3d"] --> dec["dispatch_conv_3D (src/mlx_compat/stock_conv.zig:671)"]
  dec --> enc["encodeImplicit3D (stock_conv.zig:791)"]
  enc --> unit["unit kg_ops_mlx_steel_conv_3d"]
  unit --> vend["steel/conv/kernels/steel_conv_3d.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0) | f32, f16, bf16 (promoted) | `[N, iD, iH, iW, C]` | channels-last, strided |
| `B` (1) | same as `A` | `[O, wD, wH, wW, C/groups]` | contiguous weights |
| `C` (2) | same as `A` | `[N, oD, oH, oW, O]` | output |
| `params` (3), `gemm_params` (4) | `MLXConvParams(3)`, `ImplicitGemmConv3DParams` | struct | launch constants |
## Parts that can be swapped

None. Names `implicit_gemm_conv_3d_<type>_bm<bm>_bn<bn>_bk16_wm<wm>_wn<wn>_filter_<s|l>` from `implicit_gemm_conv_3D_gpu` (`stock_conv.zig:385-434`).
## Dispatch

- Template args `(T, BM, BN, BK=16, WM, WN, SMALL_FILTER)`; `SMALL_FILTER` true when all filter dims are at most 16; max threads `WM * WN * 32`; threadgroup memory `As[(BK + 16/sizeof(T)) * BM]` and `Bs[(BK + 16/sizeof(T)) * BN]` (`steel_conv_3d.h:15-40,74-75`).
- Grid `{tn, tm, groups}`, threadgroup `{32, wn, wm}` (`stock_conv.zig:431-432,795`). Unit `kg_ops_mlx_steel_conv_3d`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. MMA accumulates in float32; the test compares against a float32 host sum over dyadic values.
## Tests

- `gpu: #1369 part2 #10b conv3d pad_and_slice pads directly from strided input/weight` (`src/gpu_tests/copy_elem.zig:4393`).
## Limits

- Chosen only when `is_idil_one` and `mod16_channels` (C per group multiple of 16, O per group at most 16 or multiple of 16); other shapes use the explicit path (`stock_conv.zig:687-690`). `float64` runs on the CPU stream only.
