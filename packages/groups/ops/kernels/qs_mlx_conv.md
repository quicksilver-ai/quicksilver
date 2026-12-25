# qs_mlx_conv.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/conv.metal` (MLX v0.33.0, unmodified). It instantiates the depthwise 1-D and 2-D kernels, naive `unfold` and `unfold_transpose` (`N` = 1, 2, 3), and Winograd 2-D transforms for float32, float16 and bfloat16.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  op["mlx_conv1d / conv2d / conv3d"] --> plan["stock_conv.dispatch_conv_1D / 2D / 3D"] --> enc["encodeDepthwise1D/2D, encodeWinogradWeight/IO, ExplicitGemm.encodeUnfold"] --> unit["kg_ops_conv_mlx<br/>Metal 3.2, mlx_stock"] --> v["vendored conv.metal"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in`, `wt`, `out` | `T` | `[N, *spatial, C]`, `[O, *kernel, C/groups]`, `[N, *out_spatial, O]` | Buffers 0 to 2; strided in and weight, `out` row-contiguous. |
| `params` | `MLXConvParams<N>` | one struct | Buffer 3: sizes, strides, padding, dilation, groups, flip. |

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and names: `src/mlx_compat/stock_conv.zig` (`convNames(.conv, ...)`, `bindInOut`).

## Dispatch
- Depthwise 1-D: grid `{C, oS[0], N}`. Depthwise 2-D: grid `{C / 8, ceil(oS[1] / 8), ceil(oS[0] / 4) * N}`, threadgroup `{8, 8, 4}`. Unfold: grid `{C, kernel_size, tile_rows}`. Winograd: `{O / 4, 1, 1}` weight, `{ceil(oS[1] / 6), ceil(oS[0] / 6), N}` input/output.
- Unit `kg_ops_conv_mlx`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `encodeDepthwise1D`, `encodeDepthwise2D`, `encodeWinogradWeight`, `encodeWinogradIO`, `ExplicitGemm.encodeUnfold` (`src/mlx_compat/stock_conv.zig`).

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), MLX v0.33.0 verbatim. Out-of-bounds unfold positions write `T(0)` (`conv.metal:77`).

## Tests
`gpu: #667 qs_elem_slice5b conv1d (bf16 + f32, stride/pad/dilation/groups) bit-exact vs Stock MLX 0.33.0` (`src/gpu_tests/sdpa.zig:733`); `stock_conv.dispatch_conv_1D matches stock MLX 0.33.0 conv_1D_gpu dispatch rules (#1369)` (`src/tests.zig:15710`).

## Limits
Implicit-GEMM 2-D and 3-D paths use the separate `steel_conv*` units. Depthwise 2-D needs kernel `<= 7`, stride `<= 2`, `C == O`, `C % 8 == 0`; Winograd needs 3x3, stride 1, no dilation, `C, O % 32 == 0` (`stock_conv.zig:608`, `:624`). No KGDAG core or slots.
