# qs_mlx_quantized_qmv_bf16.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized.h`: bfloat16 affine `affine_qmv`, `affine_qmv_fast` (partial_rows 0, 1), `affine_qmv_wide` (vecs_per_tg 2..8, k_lanes 8), `affine_qmv_mma` (wk 4, bn 16/32, tm 1/2) and `affine_qmv_quad` (d 64/128), for group sizes 32, 64, 128 and bits 2, 3, 4, 5, 6, 8. Serves the bfloat16 affine QMV routes in `src/mlx_compat/stock_route.zig` (`qmvPlainUnit(.bfloat16)`, `kg_gather_quantized_qmv_bf16`).

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `quantized.h` body.

```mermaid
flowchart LR
  x["x bf16 [M, K] + w_q uint32 + scales/biases bf16"] --> k["affine_qmv / _fast / _wide / _mma / _quad"]
  k --> y["y bf16 [M, N]"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat16_t | `[M, K]` | Row-major, few rows |
| `w_q` | uint32 | `[N, K*bits/32]` | Packed low-bit integers |
| `scales`, `biases` | bfloat16_t | `[N, K/group_size]` | Row-major |
| `y` | bfloat16_t | `[M, N]` | Row-major |

## Parts that can be swapped
Not built from the KGDAG, so no slots. `stock_route.zig` (`chooseQmv`, `mapQmmChoice`) picks `qmv_quad` (`K` 64/128, power-of-two bits), `qmv_wide` (`M >= 2`, gen 15+), `qmv_fast` (`K % qmvFastKAlignment(bits) == 0`), else `qmv` or `qmv_mma`.

## Dispatch
- `affine_qmv`: grid `(M, ceil(N/bn), B)`, threadgroup `(32, 2, 1)`. `affine_qmv_fast`: grid `(M, ceil(N/8), B)`, threadgroup `(32, 2, 1)`. `affine_qmv_wide`: grid `(ceil(M/nv), ceil(N/8), B)`, threadgroup `(32, 2, 1)`. `affine_qmv_quad`: grid `(M, ceil(N/64), B)`, threadgroup `(32, 1, 1)`. `affine_qmv_mma`: grid `(N/bn, 1, 1)`, threadgroup `(32, 4, 1)`.
- Chips: Metal 3.2. Zig: `routeQmm`, `encodeQmm` (`stock_route.zig`); unit id `kg_gather_quantized_qmv_bf16`.

## Exactness
- Math mode `mlx_safe` (sidecar). Stock MLX body unchanged.

## Tests
- `stock_route (#579): bf16 affine quantized_matmul takes stock's kernels at 6 and 8 bits` (`src/tests.zig`).

## Limits
- bfloat16 only, non-batched instantiations; batched dispatch uses `kg_ops_mlx_all_quantized`. `qmv_quad` only for power-of-two bits 2, 4, 8 and d in {64, 128}.
