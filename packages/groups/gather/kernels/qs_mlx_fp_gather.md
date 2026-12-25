# qs_mlx_fp_gather.metal

Kernels that multiply each row of BF16 numbers by the weight matrix of its own expert. The weights are in the format MXFP8 or MXFP4.

The runtime does not use this file. For `mlx_gather_qmm`, `src/mlx_compat/stock_gather_qmm.zig` runs the kernels with the same names from `packages/groups/ops/kernels/qs_mlx_all_fp_quantized.metal`.

## Graph

Not built from the KGDAG. The file includes `fp_quantized.h` of MLX 0.33.0 from `packages/mlx_stock_metal/mlx/backend/metal/kernels/` and names the variants to compile.

```mermaid
flowchart LR
  x["x bf16, one row per entry"] --> k["fp_gather_qmm_rhs<br/>or fp_gather_qmv"]
  w["packed weights and scales<br/>of E experts"] --> k
  i["which expert each row uses"] --> k
  k --> y["y bf16"]
```

## Inputs and outputs

`B` is the number of entries, `E` the number of experts, `K` the input width and `N` the output width.

| Buffer | Type | Shape |
|---|---|---|
| `x` | bf16 | `[B, K]` for `gather_qmm_rhs`. For `gather_qmv` it is a batch of matrices with `K` columns, and `lhs_indices` picks one per entry. |
| `w` | uint32 | `[E, N, K/4]` for MXFP8, `[E, N, K/8]` for MXFP4 |
| `scales` | uint8 | `[E, N, K/32]` |
| `offsets` | int32 | `[E]`, only `gather_qmm_rhs`: where the rows of each expert start |
| `lhs_indices`, `rhs_indices` | uint32 | one per entry, only `gather_qmv` |
| `y` | bf16 | `[B, N]`, or `[B, M, N]` for `gather_qmv` with `M` rows per entry |

## Parts that can be swapped

None. The file compiles six variants: `gather_qmm_rhs`, `gather_qmv` and `gather_qmv_fast`, each for MXFP8 and MXFP4.

## Dispatch

No Zig code starts the unit of this file, `kg_gather_fp_quantized`. It needs Metal 3.2, and its math mode is `mlx_safe`.

## Limits

- BF16 inputs and transposed weights only.
- `gather_qmm_rhs` needs rows that are sorted by expert.
