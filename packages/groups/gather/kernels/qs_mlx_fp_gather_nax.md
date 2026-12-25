# qs_mlx_fp_gather_nax.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized_nax.h`: the Metal 4.0 NAX sorted `fp_gather_qmm_rhs_nax` for BF16 MXFP8/MXFP4, transpose=true, BM 32 or 64, BN 64, BK 64, WM 2, WN 2. NAX gather kernels of the `mlx_*` gather quantized matmul path (`stock_gather_qmm.plan`, path `.rhs`, `may_nax` true).

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `fp_quantized_nax.h` body.

```mermaid
flowchart LR
  idx["rhs_indices u32 sorted -> gather_mm_offsets"] --> k["fp_gather_qmm_rhs_nax bm 32 or 64"]
  x["x bf16 + w packed MXFP + scales"] --> k
  k --> y["y bf16"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x`, `y` | bf16 | `[b, k]`, `[b, n]` | Row-major |
| `w`, `scales` | uint32; u8 e8m0 | `[e, n, k/4]` words (mxfp8) or `[e, n, k/8]` (mxfp4); `[e, n, k/32]` | Row-major |
| `offsets` | int32 | `[e]` | Bounds from `gather_mm_offsets` |

## Parts that can be swapped
Not built from the KGDAG, so no slots. Four entries: mxfp8/mxfp4 x `bm 32`/`bm 64`. `stock_gather_qmm.plan` sets `bm = if (c.b / c.e < 64) 32 else 64`.

## Dispatch
- `stock_gather_qmm.plan`: grid `(ceilDiv(c.n, 64), @min(c.b, ceilDiv(c.b, bm) + c.e - 1), 1)`, threadgroup `(32, 2, 2)`; function constants 201 `align_n = c.n % 64 == 0`, 202 `align_k = c.k % 64 == 0`.
- Chips: Metal 4.0 NAX. Zig: `stock_gather_qmm.plan`/`encode` compile from `kg_ops_mlx_all_fp_quantized_nax` (`Plan.unit()`), not this unit id `kg_gather_fp_quantized_nax`.

## Exactness
- Math mode `mlx_safe` (`qs_mlx_fp_gather_nax.metal.unit`). Stock MLX body unchanged.

## Tests
- No test runs this unit. Tests of `gather_qmm` run the ops-group copy.

## Limits
- Instantiated for BF16, MXFP8/MXFP4, transpose=true only.
- `stock_gather_qmm.plan` takes the `rhs` path when `c.m == 1 and c.b >= 16 and c.right_sorted and c.b / c.e >= 4`, and the NAX form when `may_nax = c.supports_nax and (c.enable_tf32 or c.dtype != .float32)`. Run-time routing, not a refusal.
