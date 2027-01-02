# qs_mlx_quantized_qmm_f16_nax.metal

Kernels for GPUs with NAX that multiply F16 numbers by quantized weights in the affine format of MLX. `mlx_quantized_matmul` uses them when it has one batch.

## Graph

Not built from the KGDAG. The file includes `quantized_nax.h` of MLX 0.33.0 from `packages/mlx_stock_metal/mlx/backend/metal/kernels/` and names the variants to compile.

```mermaid
flowchart LR
  x["x f16"] --> k["affine_qmm_t_nax, affine_qmm_t_nax_splitk<br/>affine_qmm_n_nax<br/>affine_qmv_nax"]
  w["packed weights,<br/>scales and biases"] --> k
  k --> y["y f16"]
```

## Inputs and outputs

`M` is the number of rows, `K` the input width and `N` the output width.

| Buffer | Type | Shape for `affine_qmm_t_nax*` and `affine_qmv_nax` | Shape for `affine_qmm_n_nax` |
|---|---|---|---|
| `w` | uint32 | `[N, K*bits/32]` | `[K, N*bits/32]` |
| `scales`, `biases` | f16 | `[N, K/group_size]` | `[K, N/group_size]` |
| `x` | f16 | `[M, K]` | `[M, K]` |
| `y` | f16 | `[M, N]` | `[M, N]` |

`affine_qmm_t_nax_splitk` cuts `K` into parts and writes one fp32 result per part. `steel_gemm_splitk_accum_float16_float32` in `qs_mlx_quantized_qmm_f16.metal` adds them up.

## Signatures

<!-- generated: begin -->
This file includes code from MLX: `mlx/backend/metal/kernels/utils.h`, `mlx/backend/metal/kernels/steel/gemm/gemm.h`, `mlx/backend/metal/kernels/steel/gemm/nax.h`, `mlx/backend/metal/kernels/steel/gemm/loader.h`, `mlx/backend/metal/kernels/quantized_nax.h`. The kernels that it makes from that code are not listed here.

Unit `kg_gather_quantized_qmm_f16_nax`. Backends: metal. Math modes: `mlx_safe`. Metal 4.0.
<!-- generated: end -->

## Parts that can be swapped

None. The file compiles the kernels for the group sizes 32, 64 and 128 and for 2, 3, 4, 5, 6 and 8 bits. `affine_qmv_nax` has no version for 2 bits.

## Dispatch

`chooseQmm` in `packages/quickmlx/src/stock_route.zig` picks the kernel, and `encodeQmm` starts it.

| Kernel | Used for | Threadgroups | Threads in one |
|---|---|---|---|
| `affine_qmm_t_nax` | transposed weights, many rows, `K` a multiple of 64 | `(N/64, M/bm, 1)` | 128 |
| `affine_qmm_t_nax_splitk` | the same for small outputs, `N` a multiple of 64 | `(N/64, M/64, parts)` | 128 |
| `affine_qmm_n_nax` | weights as stored, 4 rows or more, `K` and `N` multiples of 64 | `(N/64, M/64, 1)` | 128 |
| `affine_qmv_nax` | transposed weights, few rows, when `useQmvMma` allows it | `(N/32, 1, 1)` | 256 |

Divisions are rounded up. `bm` is 32 or 64 rows. `useQmvMma` is in `packages/quickmlx/src/stock_route.zig`. The number of rows it needs depends on the number of bits.

- Other shapes go to `qs_mlx_quantized_qmm_f16.metal` and `qs_mlx_quantized_qmv_f16.metal`, also on GPUs with NAX.

## Exactness

Math mode: `mlx_safe`.

## Limits

- One batch only. Several batches, and 1-bit weights, go to `packages/quickgroup-ops/kernels/qs_mlx_all_quantized_nax.metal`.
- `qmmDims` refuses weights whose rows are not a multiple of the group size.
