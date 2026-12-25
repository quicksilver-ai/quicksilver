# qs_mlx_dot.metal

Instantiation wrapper over vendored MLX source. The body is the instantiation macro of MLX v0.33.0 `dot.metal`; `dot_product` is in vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/dot.h`. It instantiates `dot_product<itype, 32, 512, 16>` for float32, float16 and bfloat16: a vector dot product in float32, one float32 partial per threadgroup; the caller sums the partials and casts.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_matmul with M = N = 1"] --> dot["dotStock (mlx.zig)"] --> enc["stock_route.encodeDot"] --> unit["kg_ops_dot<br/>Metal 3.2, mlx_safe"] --> v["vendored dot.h"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `a`, `b` | `T` | `[K]` | Buffers 0, 1, row-contiguous. |
| `partials` | float32 | `[ceil(ceil(K / 32) / 512)]` | Buffer 2, one per threadgroup. `n = K` int32, buffer 3. |

Kernel name: `dot_product_<type>_it32_tg512_sg16`.

## Parts that can be swapped
Not built from the KGDAG; no slots. Name and dispatch: `encodeDot` in `src/mlx_compat/stock_route.zig`.

## Dispatch
- Grid `{ dotPartials(k) * DOT_GROUP_THREADS, 1, 1 }`, threadgroup `{ DOT_GROUP_THREADS, 1, 1 }` with `DOT_GROUP_THREADS = 512`; `dotPartials(k) = ceilDiv(ceilDiv(k, 32), 512)`. Threadgroup memory 16 floats (`dot_product` in `dot.h`). Template `(T, 32, 512, 16)`.
- Unit `kg_ops_dot`: Metal 3.2, `mlx_safe`, flattened source. Zig dispatch: `stock_route.encodeDot`, from `dotStock` (`src/mlx_compat/mlx.zig`), which sums the partials with `mlx_sum`.

## Exactness
`mlx_safe` (passed by `encodeDot`). Float32 accumulation (`float4` products, `c[0] + c[1] + c[2] + c[3]`, `simd_sum`; `dot_product` in `dot.h`). The wrapper body is the same as stock `dot.metal`.

## Tests
No traced GPU test runs this unit. The bf16 dot-product test in `src/gpu_tests/ops_matmul_mlx_parity.zig` calls `ops.bf16DotProductMlx`, which runs `qs_bf16_mlx_dot_product_bf16` from the matmul group, not this unit.

## Limits
`encodeDot` takes a `FloatDType` (float16, bfloat16, float32), so no complex64. Output is partials, not a summed scalar. `dotDims` (`stock_route.zig`) returns `InvalidShape` at run time when `d.k == 0 or d.k > std.math.maxInt(i32)`. No KGDAG core or slots.
