# quickgroup-gather

This group holds kernels of MLX 0.33.0 that multiply by quantized weights. Some of them can use a different weight matrix for each row.

## When to use it

You do not call it directly. The function `mlx_quantized_matmul` runs the `qmm` and `qmv` kernels, in `quicksilver.mlx` and in the C interface. It does so for one batch of MLX weights with 2 to 8 bits, and gives the same bits as MLX.

Most other cases, and `mlx_gather_qmm`, run kernels of [ops](../ops/README.md). No code runs the files with `gather` in their name yet.

For native Quicksilver code, use the operations in `quicksilver.llm`. They run the kernels of [elem](../elem/README.md), [ops](../ops/README.md) and, on GPUs with NAX, [nax](../nax/README.md).

This group has no Zig module. Its files are in [kernels/](kernels/).

## Kernels

The names say what a file is for: `qmm` multiplies matrices, `qmv` multiplies a matrix and a vector, and `gather` picks a matrix by index. `f16`, `f32` and `bf16` are number formats. `nax` is for GPUs with [NAX](../README.md#the-groups).

Each file has a page beside it with the shapes, the parameters and the limits:

| Kernels | BF16 | F16 | F32 | MXFP8 and MXFP4 |
| --- | --- | --- | --- | --- |
| `qmm` | [page](kernels/qs_mlx_quantized_qmm.md) | [page](kernels/qs_mlx_quantized_qmm_f16.md) | [page](kernels/qs_mlx_quantized_qmm_f32.md) | - |
| `qmm` on NAX | [page](kernels/qs_mlx_quantized_qmm_nax.md) | [page](kernels/qs_mlx_quantized_qmm_f16_nax.md) | [page](kernels/qs_mlx_quantized_qmm_f32_nax.md) | - |
| `qmv` | [page](kernels/qs_mlx_quantized_qmv_bf16.md) | [page](kernels/qs_mlx_quantized_qmv_f16.md) | [page](kernels/qs_mlx_quantized_qmv_f32.md) | - |
| `gather` | [page](kernels/qs_mlx_quantized_gather.md) | - | - | [page](kernels/qs_mlx_fp_gather.md) |
| `gather` on NAX | [page](kernels/qs_mlx_quantized_gather_nax.md) | - | - | [page](kernels/qs_mlx_fp_gather_nax.md) |

The columns name the format of the inputs `x`, except the last one: MXFP8 and MXFP4 are formats of the weights, and `x` is BF16. [`qs_mlx_gather_offsets.metal`](kernels/qs_mlx_gather_offsets.md) finds where the rows of each expert start.

Most files only include the unchanged MLX sources in [mlx_stock_metal](../../mlx_stock_metal/README.md). `qs_mlx_gather_offsets.metal` is a copy of one MLX kernel.

## Limits

- It runs on Apple GPUs only.
- Do not improve these kernels here. They must stay equal to MLX.

## Test and dependents

It has no test command of its own. `zig build kernel-groups-check -Dprecompile-metal=false` checks its files, and `zig build gpu-test -Dprecompile-metal=false` runs the `qmm` and `qmv` kernels.

It needs [mlx_stock_metal](../../mlx_stock_metal/README.md). The MLX layer of the Quicksilver runtime uses it.
