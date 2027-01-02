# qs_mlx_quantized_qmv_bf16.metal

Kernels that multiply a few rows of BF16 numbers by quantized weights in the affine format of MLX. `mlx_quantized_matmul` uses them when it has one batch.

## Graph

Not built from the KGDAG. The file includes `quantized.h` of MLX 0.33.0 from `packages/mlx_stock_metal/mlx/backend/metal/kernels/` and names the variants to compile.

```mermaid
flowchart LR
  x["x bf16, few rows"] --> k["affine_qmv<br/>and its fast, wide,<br/>mma and quad versions"]
  w["packed weights,<br/>scales and biases"] --> k
  k --> y["y bf16"]
```

## Inputs and outputs

`M` is the number of rows, `K` the input width and `N` the output width.

| Buffer | Type | Shape |
|---|---|---|
| `w` | uint32 | `[N, K*bits/32]` |
| `scales`, `biases` | bf16 | `[N, K/group_size]` |
| `x` | bf16 | `[M, K]` |
| `y` | bf16 | `[M, N]` |

## Signatures

<!-- generated: begin -->
This file includes code from MLX: `mlx/backend/metal/kernels/utils.h`, `mlx/backend/metal/kernels/steel/gemm/gemm.h`, `mlx/backend/metal/kernels/quantized_utils.h`, `mlx/backend/metal/kernels/quantized.h`. The kernels that it makes from that code are not listed here.

Unit `kg_gather_quantized_qmv_bf16`. Backends: metal. Math modes: `mlx_safe`. Metal 3.2.
<!-- generated: end -->

## Parts that can be swapped

None. The file compiles the kernels for the group sizes 32, 64 and 128 and for 2, 3, 4, 5, 6 and 8 bits. `affine_qmv_quad` exists only for 2, 4 and 8 bits.

## Dispatch

`chooseQmm` and `chooseQmv` in `packages/quickmlx/src/stock_route.zig` pick the kernel, and `encodeQmm` starts it. The first row that fits wins:

| Kernel | Used for | Threadgroups | Threads in one |
|---|---|---|---|
| `affine_qmv_mma` | up to 16 rows and large weights, on GPUs without NAX. `useQmvMma` has the exact conditions. | `(N/bn, 1, 1)` | `(32, 4, 1)` |
| `affine_qmv_quad` | `K` of 64 or 128, with 2, 4 or 8 bits | `(M, N/64, 1)` | `(32, 1, 1)` |
| `affine_qmv_wide` | 2 rows or more, on GPUs from generation 15 | `(M/v, N/8, 1)` | `(32, 2, 1)` |
| `affine_qmv_fast` | `K` a multiple of 256 for 6 and 8 bits, of 512 for the others | `(M, N/8, 1)` | `(32, 2, 1)` |
| `affine_qmv` | all others | `(M, N/8, 1)` | `(32, 2, 1)` |

Divisions are rounded up. `bn` is 16 or 32. `v` is the number of rows that one threadgroup of `affine_qmv_wide` takes, 8 at most.

- `getQmvBatchLimit` says from how many rows on a call goes to the matrix kernels instead.
- GPUs with NAX use this file too.

## Exactness

Math mode: `mlx_safe`.

## Limits

- One batch and transposed weights only. Several batches, and 1-bit weights, go to `packages/quickgroup-ops/kernels/qs_mlx_all_quantized.metal`.
- `qmmDims` refuses weights whose rows are not a multiple of the group size.
