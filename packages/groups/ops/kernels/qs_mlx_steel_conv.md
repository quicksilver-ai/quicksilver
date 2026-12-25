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
```## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `C` (2) | float, half, bfloat16_t | `[N, iH, iW, C]`, `[O, kH, kW, C/groups]`, `[N, oH, oW, O]` | Channels-last; filter. |
| `params` (3), `gemm_params` (4) | `MLXConvParams<2>`, `ImplicitGemmConv2DParams` | one struct each | `steel/conv/params.h`; Zig mirrors in `stock_conv.zig`. |
## Parts that can be swapped
None. Channel specialization `l, 1, 2, 3, 4, 8` (8 only for `bm = 64` shapes); filter `s` (`kH, kW <= 16`) or `l`. Names: `convNames(.steel_conv, ...)` in `stock_conv.zig`.
## Dispatch
- Names `implicit_gemm_conv_2d_{dtype}_bm{BM}_bn{BN}_bk16_wm{WM}_wn{WN}_channel_{C}_filter_{s|l}` for tiles `(32,8,4,1)`, `(64,8,4,1)`, `(32,32,2,2)`, `(32,64,2,2)`, `(64,32,2,2)`, `(64,64,2,2)`.
- Grid `{tn, tm, groups}`; threadgroup `{32, WN, WM}`; no function constants. Metal 3.2, unit `kg_ops_steel_conv_mlx`; `encodeImplicit2D` in `stock_conv.zig`, mode `mlx_stock`.
## Exactness
Math mode `mlx_stock`; float32 accumulation. Must match stock MLX 0.33.0 (parity rows `conv2d.plain.implicit_*`, `scripts/abi/cases/conv.tsv`).
## Tests
- `stock_conv.dispatch_conv_1D matches stock MLX 0.33.0 conv_1D_gpu dispatch rules (#1369)` in `src/tests.zig`; parity rows `conv2d.plain.implicit_*`. No GPU test names this kernel directly.
## Limits
2D only (1D is widened to 2D); 3D uses `qs_mlx_steel_conv_3d.metal`. Implicit route only under the conditions in `stock_conv.zig:604-646`.
