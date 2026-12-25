# qs_mlx_steel_conv.metal

Verbatim wrapper of MLX v0.33.0 `steel/conv/kernels/steel_conv.metal` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which instantiates 2D implicit-GEMM conv kernels `implicit_gemm_conv_2d_*` for float32, float16 and bfloat16. `stock_conv.encodeImplicit2D` dispatches it.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: `Conv2DInputBlockLoader*` and `Conv2DWeightBlockLoader*` fill `As`, `Bs`; `BlockMMA` accumulates; `store_result` writes the tile.
```mermaid
flowchart LR
  x["input [N, iH, iW, C]"] --> la["input block loader"]
  w["weight [O, kH, kW, C/groups]"] --> lb["weight block loader"]
  la --> mma["BlockMMA over K"]
  lb --> mma
  mma --> st["store_result"]
  st --> y["output [N, oH, oW, O]"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `C` (2) | float, half, bfloat16_t | `[N, iH, iW, C]`, `[O, kH, kW, C/groups]`, `[N, oH, oW, O]` | Channels-last; filter. |
| `params` (3), `gemm_params` (4) | `MLXConvParams<2>`, `ImplicitGemmConv2DParams` | one struct each | `steel/conv/params.h`; Zig mirrors in `stock_conv.zig`. |
## Parts that can be swapped
None. Channel specialization `l, 1, 2, 3, 4, 8` (`C_per_group == 8` forces `bm = 64`); filter `s` when there is no channel specialization and `p.wS[0] <= 16 and p.wS[1] <= 16`, else `l`. Names: `convNames(.steel_conv, ...)` in `stock_conv.zig`.
## Dispatch
- Names `implicit_gemm_conv_2d_{dtype}_bm{BM}_bn{BN}_bk16_wm{WM}_wn{WN}_channel_{C}_filter_{s|l}` for tiles `(32,8,4,1)`, `(64,8,4,1)`, `(32,32,2,2)`, `(32,64,2,2)`, `(64,32,2,2)`, `(64,64,2,2)`. `implicit_gemm_conv_2D_gpu` (runtime): `bm = 64` if `implicit_M >= 8192 and C_per_group >= 64`, else 32; `bn = 64` if `bm == 64 or implicit_N >= 64`, else 32; `implicit_N <= 16` sets `bn = 8, wm = 4, wn = 1`.
- Grid `{tn, tm, groups}` with `tn = ceildiv(implicit_N, bn)`, `tm = ceildiv(implicit_M, bm)`; threadgroup `{32, wn, wm}`; no function constants. Metal 3.2, unit `kg_ops_steel_conv_mlx`; `encodeImplicit2D` in `stock_conv.zig`, mode `mlx_stock`.
## Exactness
Math mode `mlx_stock`; float32 accumulation. Must match stock MLX 0.33.0 (parity rows `conv2d.plain.implicit_*`, `scripts/abi/cases/conv.tsv`).
## Tests
- The grouped `mlx_conv1d` test in `src/gpu_tests/sdpa.zig` (f32 and bf16; stride 2, padding 1, dilation 2, groups 2). With 3 input channels per group it takes `dispatch_conv_1D` to the 2D route and the `channel_3_filter_l` kernel of this unit. It checks the output bit-for-bit against stored stock MLX 0.33.0 values.
- Parity rows `conv2d.plain.implicit_*` in `scripts/abi/cases/conv.tsv` compare `mlx_conv2d` with stock MLX 0.33.0.
- Host only: the `dispatch_conv_1D` route test in `src/tests.zig` checks the route and the kernel name that `implicit_gemm_conv_2D_gpu` picks. It launches no kernel.
## Limits
2D only (1D is widened to 2D); 3D uses `qs_mlx_steel_conv_3d.metal`. `dispatch_conv_2D` (runtime, `stock_conv.zig`) takes this kernel (`.implicit` or `.pad_in_channels`): with `groups > 1`, when `is_idil_one`, not depthwise, `(C_per_group <= 4 or C_per_group == 8 or C_per_group % 16 == 0) and (O_per_group <= 16 or O_per_group % 16 == 0)`; with `groups == 1`, when not Winograd and `is_idil_one and specialized_channels`, or padded to `C % 16 == 0` when stride 1, `out_large`, `out_channels_aligned` and `kH * kW >= 9`.
