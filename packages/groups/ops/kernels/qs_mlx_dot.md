# qs_mlx_dot.metal

Instantiation wrapper over vendored MLX source. The body is the instantiation macro of MLX v0.33.0 `dot.metal`; `dot_product` is in vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/dot.h:14`. It instantiates `dot_product<itype, 32, 512, 16>` for float32, float16 and bfloat16: a vector dot product in float32, one float32 partial per threadgroup; the caller sums the partials and casts.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_matmul with M = N = 1"] --> dot["dotStock (mlx.zig:26216)"] --> enc["stock_route.encodeDot"] --> unit["kg_ops_dot<br/>Metal 3.2, mlx_safe"] --> v["vendored dot.h"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a`, `b` | `T` | `[K]` | Buffers 0, 1, row-contiguous. |
| `partials` | float32 | `[ceil(ceil(K / 32) / 512)]` | Buffer 2, one per threadgroup. `n = K` int32, buffer 3. |

Kernel name: `dot_product_<type>_it32_tg512_sg16`.

## Parts that can be swapped
Not built from the KGDAG; no slots. Name and dispatch: `src/mlx_compat/stock_route.zig` (`encodeDot` at `:1620`).

## Dispatch
- Grid `{dotPartials(K) * 512, 1, 1}`, threadgroup `{512, 1, 1}`; threadgroup memory 16 floats (`dot.h:50`). Template `(T, 32, 512, 16)`.
- Unit `kg_ops_dot`: Metal 3.2, `mlx_safe`, flattened source. Zig dispatch: `stock_route.encodeDot` (`:1620`), from `dotStock` (`src/mlx_compat/mlx.zig:26216`), which sums the partials with `mlx_sum`.

## Exactness
`mlx_safe` (`stock_route.zig:1628`). Float32 accumulation (`float4` products, `c[0] + c[1] + c[2] + c[3]`, `simd_sum`; `dot.h:34` to `:66`). `K == 0` or `K > INT32_MAX` is refused. The test requires bit-exact agreement with stock MLX.

## Tests
`gpu: #667 qs_ops_matmul_mlx15 dot_product (K=1031) bit-exact vs Stock MLX 0.33.0` (`src/gpu_tests/ops_matmul_mlx_parity.zig:365`).

## Limits
Float dtypes only; no complex64. Output is partials, not a summed scalar. `K` must fit int32. No KGDAG core or slots.
