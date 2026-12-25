# qs_mlx_quantized_gather_nax.metal

A kernel for GPUs with NAX that multiplies each row of BF16 numbers by the weight matrix of its own expert. The weights are in the affine format of MLX, and the rows are sorted by expert.

The runtime does not use this file. For `mlx_gather_qmm`, `src/mlx_compat/stock_gather_qmm.zig` runs the kernels with the same names from `packages/groups/ops/kernels/qs_mlx_all_quantized_nax.metal`.

## Graph

Not built from the KGDAG. The file includes `quantized_nax.h` of MLX 0.33.0 from `packages/mlx_stock_metal/mlx/backend/metal/kernels/` and names the variants to compile.

```mermaid
flowchart LR
  x["x bf16, rows sorted by expert"] --> k["affine_gather_qmm_rhs_nax"]
  w["packed weights, scales and biases<br/>of E experts"] --> k
  o["where the rows of<br/>each expert start"] --> k
  k --> y["y bf16"]
```

## Inputs and outputs

`B` is the number of rows, `E` the number of experts, `K` the input width and `N` the output width.

| Buffer | Type | Shape |
|---|---|---|
| `x` | bf16 | `[B, K]` |
| `w` | uint32 | `[E, N, K*bits/32]` |
| `scales`, `biases` | bf16 | `[E, N, K/group_size]` |
| `offsets` | int32 | `[E]` |
| `y` | bf16 | `[B, N]` |

## Parts that can be swapped

None. The file compiles the kernel for the group sizes 32, 64 and 128 and for 2, 3, 4, 5, 6 and 8 bits, each with tiles of 32 and of 64 rows.

## Dispatch

No Zig code starts the unit of this file, `kg_gather_quantized_nax`. It needs Metal 4.0, and its math mode is `mlx_safe`.

## Limits

BF16 inputs and transposed weights only.
