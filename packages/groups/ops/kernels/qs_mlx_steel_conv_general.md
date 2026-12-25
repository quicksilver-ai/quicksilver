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
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `A` (0), `B` (1), `C` (2) | float, half, bfloat16_t | `[N, iH, iW, C]`, `[O, kH, kW, C/groups]`, `[N, oH, oW, O]` | Channels-last; filter. |
| `params` (3), `gemm_params` (4) | `MLXConvParams<2>`, `ImplicitGemmConv2DParams` | one struct each | Shape and pointer jumps. |
| `jump_params` (5), `base_h` (6), `base_w` (7) | `Conv2DGeneralJumpParams`, `Conv2DGeneralBaseInfo` arrays | one struct; up to 512 entries each | `steel/conv/params.h`; Zig mirrors in `stock_conv.zig`. |
## Parts that can be swapped
None. One template `implicit_gemm_conv_2d_general<T, BM, BN, BK, WM, WN>`; names `convNames(.steel_conv_general, ...)` in `stock_conv.zig`.
## Dispatch
- Names `implicit_gemm_conv_2d_general_{dtype}_bm{BM}_bn{BN}_bk16_wm{WM}_wn{WN}`; the unit binds the six `blocks` of `stock_conv.zig`. `implicit_gemm_conv_2D_general_gpu` (runtime) always uses `wm = wn = 2`, `bm = 64` if `adj_implicit_m >= 8192 and p.C >= 64` else 32, and `bn = 64` if `bm == 64 and implicit_N >= 64` else 32, so it picks `(32,32)`, `(64,32)` or `(64,64)`.
- Grid `{tn, tm, f_out_jump_h * f_out_jump_w}` with `tn = ceildiv(implicit_N, bn)`, `tm = ceildiv(adj_implicit_m, bm)`; threadgroup `{32, 2, 2}`; function constant `align_C` at 200 (`@rem(p.C, bk) == 0`). Metal 3.2, unit `kg_ops_steel_conv_general_mlx`; `encodeGeneral2D` in `stock_conv.zig`, mode `mlx_stock`.
## Exactness
Math mode `mlx_stock`. Must match stock MLX 0.33.0.
## Tests
- No GPU test reaches this kernel.
- Parity rows `conv2d.general.general_idil*` in `scripts/abi/cases/conv.tsv` compare `mlx_conv_general` with input dilation against stock MLX 0.33.0. The other `conv2d.general.*` rows are named after the `mlx_conv_general` entry point and mostly take other routes.
- Host only: the `dispatch_conv_1D` route test in `src/tests.zig` checks that one case routes to `.general` and picks `implicit_gemm_conv_2d_general_float32_bm32_bn32_bk16_wm2_wn2`. It launches no kernel.
## Limits
2D only. `BaseInfo.init` (runtime) returns `UnsupportedOperation` on `f_out_jump > MAX_BASE_INFO` (512). Used when `dispatch_conv_2D` (`stock_conv.zig`, `groups == 1`) finds no Winograd, padded or implicit route and `(p.C % 16 == 0 and p.O % 16 == 0) or out_large`.
