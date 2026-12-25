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
Not built from the KGDAG; no slots. Route and names: `src/mlx_compat/stock_conv.zig` (`convNames(.conv, dt)`, `bindInWtOut`, `bindInOut`).

## Dispatch
- Depthwise 1-D: thread grid `{C, oS[0], N}`, threadgroup `get_block_dims_common(grid[0], grid[1], grid[2], 10)`. Depthwise 2-D: threadgroup grid `{C / 8, ceil(oS[1] / 8), ceil(oS[0] / 4) * N}`, threadgroup `{8, 8, 4}`. Unfold: thread grid `{C, kernel_size, tile_rows}`, threadgroup `{@min(tgp_x, grid[0]), @min(tgp_y, grid[1]), 1}` with `tgp_x = 32 * ((@min(c, 64) + 31) / 32)` and `tgp_y = 256 / tgp_x`. Winograd: weight threadgroup grid `{O / 4, 1, 1}` with threadgroup `{32, 4, 1}`; input/output `{ceil(oS[1] / 6), ceil(oS[0] / 6), N}` with threadgroup `{32, 2, 2}`.
- Unit `kg_ops_conv_mlx`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `encodeDepthwise1D`, `encodeDepthwise2D`, `encodeWinogradWeight`, `encodeWinogradIO`, `ExplicitGemm.encodeUnfold` (`src/mlx_compat/stock_conv.zig`).

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), MLX v0.33.0 verbatim. Out-of-bounds unfold positions write `T(0)` (`naive_unfold_Nd` in `conv.metal`).

## Tests
- A routing test in `src/tests.zig` checks that `dispatch_conv_1D` (and `dispatch_conv_2D` behind it) picks `depthwise_conv_1d_bfloat16` and `depthwise_conv_2d_float16`, with their grids, for the shapes it gives. This is a host check of route, name and grid; it does not run the kernel.
- No traced GPU test runs a kernel of this unit.

## Limits
Implicit-GEMM 2-D and 3-D paths use the separate `steel_conv*` units. Route choices in `dispatch_conv_2D` (`stock_conv.zig`, run time): depthwise 2-D needs `groups > 1`, input dilation 1, `C_per_group == 1 and O_per_group == 1`, kernel dilation 1, `p.wS[0] <= 7 and p.wS[1] <= 7`, `p.str[0] <= 2 and p.str[1] <= 2`, `p.wt_strides[1] == p.wS[1]`, `@rem(p.C, 8) == 0` and `p.C == p.O`. Winograd needs `!p.flip`, stride, kernel and input dilation 1, a 3x3 kernel, `@rem(p.C, 32) == 0 and @rem(p.O, 32) == 0`, `N * iS[0] * iS[1] >= 4096`, `C + O >= 256` and `winograd_batch_step(limits, itemsize, p) > 0`. Calls that miss these take other routes; they are not refused. No KGDAG core or slots.
