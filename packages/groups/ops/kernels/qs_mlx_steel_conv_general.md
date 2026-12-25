# qs_mlx_steel_conv_general.metal

Verbatim wrapper of MLX v0.33.0 `steel/conv/kernels/steel_conv_general.metal` (under `packages/mlx_stock_metal/mlx/backend/metal/kernels/`), which instantiates `implicit_gemm_conv_2d_general` for float32, float16 and bfloat16. `stock_conv.encodeGeneral2D` dispatches it.
## Graph
Stock MLX, kept as it is on purpose.
Real steps: `Conv2DInputBlockLoaderGeneral` and `Conv2DWeightBlockLoaderGeneral` index input through jump/base tables; `BlockMMA` accumulates over `C`; `store_result` writes the output.
```mermaid
flowchart LR
  x["input [N, iH, iW, C]"] --> la["Conv2DInputBlockLoaderGeneral"]
  w["weight [O, kH, kW, C/groups]"] --> lb["Conv2DWeightBlockLoaderGeneral"]
  j["jump_params, base_h, base_w"] --> la
  j --> lb
  la --> mma["BlockMMA over C"]
  lb --> mma
  mma --> st["store_result"]
  st --> y["output [N, oH, oW, O]"]
```## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `C` (2) | float, half, bfloat16_t | `[N, iH, iW, C]`, `[O, kH, kW, C/groups]`, `[N, oH, oW, O]` | Channels-last; filter. |
| `params` (3), `gemm_params` (4) | `MLXConvParams<2>`, `ImplicitGemmConv2DParams` | one struct each | Shape and pointer jumps. |
| `jump_params` (5), `base_h` (6), `base_w` (7) | `Conv2DGeneralJumpParams`, `Conv2DGeneralBaseInfo` arrays | one struct; up to 512 entries each | `steel/conv/params.h`; Zig mirrors in `stock_conv.zig`. |
## Parts that can be swapped
None. One template `implicit_gemm_conv_2d_general<T, BM, BN, BK, WM, WN>`; names `convNames(.steel_conv_general, ...)` in `stock_conv.zig`.
## Dispatch
- Names `implicit_gemm_conv_2d_general_{dtype}_bm{BM}_bn{BN}_bk16_wm2_wn2` for `(32,8)`, `(64,8)`, `(32,32)`, `(32,64)`, `(64,32)`, `(64,64)`.
- Grid `{tn, tm, f_out_jump_h * f_out_jump_w}`; threadgroup `{32, 2, 2}`; function constant `align_C` at 200 (`C % BK == 0`). Metal 3.2, unit `kg_ops_steel_conv_general_mlx`; `encodeGeneral2D` in `stock_conv.zig`, mode `mlx_stock`.
## Exactness
Math mode `mlx_stock`. Must match stock MLX 0.33.0 (parity rows `conv2d.general.*`, `scripts/abi/cases/conv.tsv`).
## Tests
- `stock_conv.dispatch_conv_1D matches stock MLX 0.33.0 conv_1D_gpu dispatch rules (#1369)` in `src/tests.zig`; parity rows `conv2d.general.*`. No GPU test names this kernel directly.
## Limits
2D only. `BaseInfo.init` refuses `f_out_jump > 512` (`UnsupportedOperation`). Used when `dispatch_conv_2D` chooses `.general` (`stock_conv.zig:643-645`).
