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
| `w`, `scales` | u8; u8 e8m0 | `[E, N, K]` (mxfp8) or `[E, N, K/2]`; `[E, N, K/32]` | Row-major |
| indices, offsets | uint32, int32 | per `gather_qmm_rhs` | Bounds from `gather_mm_offsets` |

## Parts that can be swapped
Not built from the KGDAG, so no slots. Six entries chosen by `stock_gather_qmm.plan` in `src/mlx_compat/stock_gather_qmm.zig`.

## Dispatch
- `gather_qmm_rhs`: grid and threadgroup `(32, 2, 1)` (`stock_gather_qmm.plan`); function constants 201 (align_N), 202 (align_K). `gather_qmv*`: few rows, transposed weights.
- Chips: Metal 3.2. Zig: `stock_gather_qmm.plan`/`encode` compile from `kg_ops_mlx_all_fp_quantized`, not this unit id `kg_gather_fp_quantized`.

## Exactness
- Math mode `mlx_safe` (sidecar). Stock MLX body unchanged.

## Tests
- No test runs this unit. The listed tests run the ops-group copy.

## Limits
- BF16, MXFP8/MXFP4 only; non-NAX forms only (NAX forms in `qs_mlx_fp_gather_nax.metal`).
