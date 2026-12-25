# qs_mlx_quantized_gather.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized.h`: BF16 affine `affine_gather_qmm_rhs` (transpose=true, non-NAX, BM 16, BN 32, BK 32) and `affine_gather_qmv` / `affine_gather_qmv_fast` for group sizes 32, 64, 128 and bits 2, 3, 4, 5, 6, 8 (54 entries). Route-class slice 3 file for sorted bf16 affine `gather_qmm`.

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `quantized.h` body.

```mermaid
flowchart LR
  x["x bf16 + w_q uint32 + scales/biases + indices"] --> k["affine_gather_qmm_rhs / affine_gather_qmv*"]
  k --> y["y bf16"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x`, `y` | bf16 | `[B*M, K]`, `[B*M, N]` | Row-major |
| `w_q`, `scales`, `biases` | uint32; bf16, bf16 | `[E, N or K, K*bits/32]`; one pair per group | Row-major |
| indices, offsets | uint32, int32 | batch and expert selectors | `gather_mm_offsets` bounds on sorted path |

## Parts that can be swapped
Not built from the KGDAG, so no slots. Kernel names (`affine_gather_qmm_rhs_bfloat16_t_gs_{gs}_b_{bits}_hgs_0_t_1` and the `qmv` forms) are built in `src/mlx_compat/stock_gather_qmm.zig`.

## Dispatch
- `gather_qmm_rhs` (non-NAX BM 16, BN 32, BK 32, WM 1, WN 2), picked by `stock_gather_qmm.plan` when `c.m == 1 and c.b >= 16 and c.right_sorted and c.b / c.e >= 4` and NAX is off: grid `(ceilDiv(c.n, 32), @min(c.b, ceilDiv(c.b, 16) + c.e - 1), 1)`, threadgroup `(32, 2, 1)`; function constants 201 `align_n = c.n % 32 == 0`, 202 `align_k = c.k % 32 == 0`.
- `gather_qmv*`, when `c.transpose` and `c.m < vector_limit`: grid `(c.m, ceilDiv(c.n, 8), c.b)`, threadgroup `(32, 2, 1)`; `_fast` when `c.n % 8 == 0 and c.k % stock_route.qmvFastKAlignment(c.bits) == 0`.
- Chips: Metal 3.2. Zig: `stock_gather_qmm.plan`/`encode` compile affine calls from `kg_ops_mlx_all_quantized` (`Plan.unit()`); no Zig caller of this unit id `kg_gather_quantized` was found.

## Exactness
- Math mode `mlx_safe` (`qs_mlx_quantized_gather.metal.unit`). Stock MLX body unchanged.

## Tests
- No test runs this unit. Tests of `gather_qmm` run the ops-group copy.

## Limits
- Instantiated for BF16 only; group sizes 32, 64, 128; bits 2, 3, 4, 5, 6, 8; no NAX forms.
- Run time, `stock_gather_qmm.dims`: refuses `cols % c.group_size != 0 or cols * c.bits % 32 != 0` (`InvalidShape`).
