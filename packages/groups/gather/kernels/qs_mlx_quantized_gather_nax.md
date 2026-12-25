# qs_mlx_quantized_gather_nax.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized_nax.h`: the Metal 4.0 NAX sorted `affine_gather_qmm_rhs_nax` for BF16 affine weights, transpose=true, BM 32 or 64, BN 64, BK 64, WM 2, WN 2, for group sizes 32, 64, 128 and bits 2, 3, 4, 5, 6, 8 (36 entries). Route-class slice 3 file for sorted bf16 affine `gather_qmm` on NAX.

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `quantized_nax.h` body.

```mermaid
flowchart LR
  idx["rhs_indices u32 sorted -> gather_mm_offsets"] --> k["affine_gather_qmm_rhs_nax bm 32 or 64"]
  x["x bf16 + w_q uint32 + scales/biases"] --> k
  k --> y["y bf16"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x`, `y` | bf16 | `[b, k]`, `[b, n]` | Row-major |
| `w_q`, `scales`, `biases` | uint32; bf16, bf16 | `[e, n, k*bits/32]`; `[e, n, k / group_size]` | Row-major |
| `offsets` | int32 | `[e]` | Bounds from `gather_mm_offsets` |

## Parts that can be swapped
Not built from the KGDAG, so no slots. Group sizes 32, 64, 128; bits 2, 3, 4, 5, 6, 8; `stock_gather_qmm.plan` sets `bm = if (c.b / c.e < 64) 32 else 64`.

## Dispatch
- `stock_gather_qmm.plan`: grid `(ceilDiv(c.n, 64), @min(c.b, ceilDiv(c.b, bm) + c.e - 1), 1)`, threadgroup `(32, 2, 2)`; function constants 201 `align_n = c.n % 64 == 0`, 202 `align_k = c.k % 64 == 0`.
- Chips: Metal 4.0 NAX. Zig: `stock_gather_qmm.plan`/`encode` compile affine calls from `kg_ops_mlx_all_quantized_nax` (`Plan.unit()`); no Zig caller of this unit id `kg_gather_quantized_nax` was found.

## Exactness
- Math mode `mlx_safe` (`qs_mlx_quantized_gather_nax.metal.unit`). Stock MLX body unchanged.

## Tests
- No test runs this unit. Tests of `gather_qmm` run the ops-group copy.

## Limits
- Instantiated for BF16 and transpose=true only.
- `stock_gather_qmm.plan` takes the `rhs` path when `c.m == 1 and c.b >= 16 and c.right_sorted and c.b / c.e >= 4`, and the NAX form when `may_nax = c.supports_nax and (c.enable_tf32 or c.dtype != .float32)`. Run-time routing, not a refusal.
