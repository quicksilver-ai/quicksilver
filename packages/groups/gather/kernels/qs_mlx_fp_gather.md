# qs_mlx_fp_gather.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized.h`: `fp_gather_qmm_rhs` (non-NAX, transpose=true, BM 16, BN 32, BK 32) and `fp_gather_qmv` / `fp_gather_qmv_fast` for BF16 MXFP8/MXFP4 (group 32, bits 8 and 4, no global scale). Non-NAX gather kernels of the `mlx_*` gather quantized matmul path (`src/mlx_compat/stock_gather_qmm.zig`).

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `fp_quantized.h` body.

```mermaid
flowchart LR
  x["x bf16 + w packed + scales + indices"] --> k["fp_gather_qmm_rhs / fp_gather_qmv*"]
  k --> y["y bf16"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x`, `y` | bf16 | `[B*M, K]`, `[B*M, N]` | Row-major |
| `w`, `scales` | uint32; u8 e8m0 | `[E, N, K/4]` words (mxfp8) or `[E, N, K/8]` (mxfp4); `[E, N, K/32]` | Row-major |
| indices, offsets | uint32, int32 | per `gather_qmm_rhs` | Bounds from `gather_mm_offsets` |

## Parts that can be swapped
Not built from the KGDAG, so no slots. Six entries: `gather_qmm_rhs`, `gather_qmv` and `gather_qmv_fast`, each for mxfp8 and mxfp4. `stock_gather_qmm.plan` builds the same kernel names, but `Plan.unit()` compiles them from the ops-group unit.

## Dispatch
- `gather_qmm_rhs`, picked by `stock_gather_qmm.plan` when `c.m == 1 and c.b >= 16 and c.right_sorted and c.b / c.e >= 4` and NAX is off: grid `(ceilDiv(c.n, 32), @min(c.b, ceilDiv(c.b, 16) + c.e - 1), 1)`, threadgroup `(32, 2, 1)`; function constants 201 `align_n = c.n % 32 == 0`, 202 `align_k = c.k % 32 == 0`.
- `gather_qmv*`, when `c.transpose` and `c.m < vector_limit` (`stock_route.getQmvBatchLimit`): grid `(c.m, ceilDiv(c.n, 8), c.b)`, threadgroup `(32, 2, 1)`; `_fast` when `c.n % 8 == 0 and c.k % stock_route.qmvFastKAlignment(c.bits) == 0`.
- Chips: Metal 3.2. Zig: `stock_gather_qmm.plan`/`encode` compile from `kg_ops_mlx_all_fp_quantized` (`Plan.unit()`), not this unit id `kg_gather_fp_quantized`.

## Exactness
- Math mode `mlx_safe` (`qs_mlx_fp_gather.metal.unit`). Stock MLX body unchanged.

## Tests
- No test runs this unit. Tests of `gather_qmm` run the ops-group copy.

## Limits
- Instantiated for BF16, MXFP8/MXFP4 only. No NAX `gather_qmm_rhs` here (see `qs_mlx_fp_gather_nax.metal`); `plan` also takes the qmv forms on NAX devices.
- Run time, `stock_gather_qmm.dims`: refuses `cols % c.group_size != 0 or cols * c.bits % 32 != 0` (`InvalidShape`).
