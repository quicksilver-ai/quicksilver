# qs_mlx_steel_conv_3d.metal

Implicit-GEMM 3-D convolution: filter taps and input channels form the K dimension of a tiled matrix multiply. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/conv/kernels/steel_conv_3d.metal`, which instantiates `implicit_gemm_conv_3d` for float32, float16 and bfloat16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_conv3d"] --> dec["dispatch_conv_3D (src/mlx_compat/stock_conv.zig)"]
  dec --> enc["encodeImplicit3D (stock_conv.zig)"]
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

None. Names `implicit_gemm_conv_3d_<type>_bm<bm>_bn<bn>_bk16_wm<wm>_wn<wn>_filter_<s|l>` from `implicit_gemm_conv_3D_gpu` (`stock_conv.zig`).
## Dispatch

- Template args `(T, BM, BN, BK=16, WM, WN, SMALL_FILTER)`; max threads `WM * WN * 32`; threadgroup memory `As[(BK + 16/sizeof(T)) * BM]` and `Bs[(BK + 16/sizeof(T)) * BN]` (`steel_conv_3d.h`). `implicit_gemm_conv_3D_gpu` (runtime): `bm = 64` if `implicit_M >= 8192 and C_per_group >= 64`, else 32; `bn = 64` if `bm == 64 or implicit_N >= 64`, else 32; `implicit_N <= 16` sets `bn = 8, wm = 4, wn = 1`; `small_filter = p.wS[0] <= 16 and p.wS[1] <= 16 and p.wS[2] <= 16`.
- `encodeImplicit3D` launches grid `{tn, tm, groups}` threadgroups (`tn = ceildiv(implicit_N, bn)`, `tm = ceildiv(implicit_M, bm)`), threadgroup `{32, wn, wm}`. Unit `kg_ops_mlx_steel_conv_3d`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. MMA accumulates in float32.
## Tests

- The f32 `mlx_conv3d` test on transposed (strided) input and weight in `src/gpu_tests/copy_elem.zig`. With 4 channels and `groups == 1` it takes the `.pad_and_slice` route into this unit. It checks each output for exact equality with a float32 host sum; the inputs are multiples of 0.25, so the sum is exact. It also checks that no contiguous copy is dispatched. It does not compare with stock MLX.
- Parity rows `conv3d.plain.implicit*`, `conv3d.plain.pad_slice*` and `conv3d.plain.pad_c3_o32*` in `scripts/abi/cases/conv.tsv` compare `mlx_conv3d` with stock MLX 0.33.0.
## Limits

- `dispatch_conv_3D` (runtime, `stock_conv.zig`) reaches this kernel on two routes. `.pad_and_slice`: `is_idil_one and !mod16_channels and p.groups == 1`, with C and O padded up to multiples of 16. `.implicit`: `is_idil_one and mod16_channels` (`C_per_group % 16 == 0 and (O_per_group <= 16 or O_per_group % 16 == 0)`), unless the stride-two transpose or `small_kd` route applies first. Other shapes take the explicit path. `runConvGeneral` (`src/mlx_compat/mlx.zig`) refuses a `float64` input or weight on a GPU stream.
