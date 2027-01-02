# qs_mlx_quantized_qmm_f32.metal

Kernels that multiply F32 numbers by quantized weights in the affine format of MLX. `mlx_quantized_matmul` uses them when it has one batch.

## Graph

Not built from the KGDAG. The file includes `quantized.h` of MLX 0.33.0 from `packages/mlx_stock_metal/mlx/backend/metal/kernels/` and names the variants to compile. `gemm_splitk_accum` is written out in the file itself.

```mermaid
flowchart LR
  x["x f32"] --> k["affine_qmm_t, affine_qmm_n<br/>affine_qvm<br/>and their splitk versions"]
  w["packed weights,<br/>scales and biases"] --> k
  k --> y["y f32"]
```

## Inputs and outputs

`M` is the number of rows, `K` the input width and `N` the output width.

| Buffer | Type | Shape for `affine_qmm_t*` | Shape for `affine_qmm_n` and `affine_qvm*` |
|---|---|---|---|
| `w` | uint32 | `[N, K*bits/32]` | `[K, N*bits/32]` |
| `scales`, `biases` | f32 | `[N, K/group_size]` | `[K, N/group_size]` |
| `x` | f32 | `[M, K]` | `[M, K]` |
| `y` | f32 | `[M, N]` | `[M, N]` |

The `splitk` kernels cut `K` into parts and write one result per part. For `affine_qmm_t_splitk`, `steel_gemm_splitk_accum_float32_float32` adds them up. For `affine_qvm_splitk`, `mlx_quantized_matmul` does.

## Signatures

<!-- generated: begin -->
| Kernel | Slot | Name | Type | Access |
|---|---|---|---|---|
| `gemm_splitk_accum` | 0 | `C_split` | `AccT` | read |
|  | 1 | `D` | `OutT` | read and write |
|  | 2 | `k_partitions` | `int` | constant |
|  | 3 | `partition_stride` | `int` | constant |
|  | 4 | `ldd` | `int` | constant |

The template `gemm_splitk_accum` makes these kernels: `steel_gemm_splitk_accum_float32_float32`.

This file includes code from MLX: `mlx/backend/metal/kernels/utils.h`, `mlx/backend/metal/kernels/steel/gemm/gemm.h`, `mlx/backend/metal/kernels/quantized_utils.h`, `mlx/backend/metal/kernels/quantized.h`. The kernels that it makes from that code are not listed here.

Unit `kg_gather_quantized_qmm_f32`. Backends: metal. Math modes: `mlx_safe`. Metal 3.2.
<!-- generated: end -->

## Parts that can be swapped

None. The file compiles each kernel for the group sizes 32, 64 and 128 and for 2, 3, 4, 5, 6 and 8 bits.

## Dispatch

`chooseQmm` in `packages/quickmlx/src/stock_route.zig` picks the kernel, and `encodeQmm` starts it.

| Kernel | Used for | Threadgroups | Threads in one |
|---|---|---|---|
| `affine_qmm_t` | transposed weights, many rows | `(N/32, M/32, 1)` | `(32, 2, 2)` |
| `affine_qmm_t_splitk` | the same, for small outputs | `(N/32, M/32, parts)` | `(32, 2, 2)` |
| `affine_qmm_n` | weights as stored, 4 rows or more | `(N/32, M/32, 1)` | `(32, 2, 2)` |
| `affine_qvm` | weights as stored, fewer than 4 rows, `K` below 1024 | `(M, N/bn, 1)` | `(32, 2, 1)` |
| `affine_qvm_splitk` | the same, `K` from 1024 | `(M, N/bn, parts)` | `(32, 2, 1)` |

Divisions are rounded up. `bn` is twice the group size, but at most 64. `affine_qvm_splitk` has 8 parts, or 32 when `K` is above 8192.

- Transposed weights with few rows go to `qs_mlx_quantized_qmv_f32.metal`.
- GPUs with NAX use `qs_mlx_quantized_qmm_f32_nax.metal` where it fits, and this file for the other shapes. With the environment variable `MLX_ENABLE_TF32=0`, they use only this file.

## Exactness

Math mode: `mlx_safe`.

## Limits

- One batch only. Several batches, and 1-bit weights, go to `packages/quickgroup-ops/kernels/qs_mlx_all_quantized.metal`.
- `qmmDims` refuses weights whose rows are not a multiple of the group size.
