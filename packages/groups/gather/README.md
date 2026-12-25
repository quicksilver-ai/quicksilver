# quickgroup-gather

This group holds kernels of MLX 0.33.0 that multiply by quantized weights. Some of them can use a different weight matrix for each row.

## When to use it

You do not call it directly. The function `mlx_quantized_matmul` runs the `qmm` and `qmv` kernels, in `quicksilver.mlx` and in the C interface. It does so for one batch of MLX weights with 2 to 8 bits, and gives the same bits as MLX.

Most other cases, and `mlx_gather_qmm`, run kernels of [ops](../ops/README.md). No code runs the files with `gather` in their name yet.

For native Quicksilver code, use the operations in `quicksilver.llm`. They run the kernels of [elem](../elem/README.md), [ops](../ops/README.md) and, on GPUs with NAX, [nax](../nax/README.md).

This group has no Zig module. Its files are in [kernels/](kernels/).

## Kernels

The names say what a file is for: `qmm` multiplies matrices, `qmv` multiplies a matrix and a vector, and `gather` picks a matrix by index. `f16`, `f32` and `bf16` are number formats. `nax` is for GPUs with [NAX](../README.md#the-groups).

Most files only include the unchanged MLX sources in [mlx_stock_metal](../../mlx_stock_metal/README.md). `qs_mlx_gather_offsets.metal` is a copy of one MLX kernel.

## Limits

- It runs on Apple GPUs only.
- Do not improve these kernels here. They must stay equal to MLX.

## Test and dependents

It has no test command of its own. `zig build kernel-groups-check -Dprecompile-metal=false` checks its files, and `zig build gpu-test -Dprecompile-metal=false` runs the `qmm` and `qmv` kernels.

It needs [mlx_stock_metal](../../mlx_stock_metal/README.md). The MLX layer of the Quicksilver runtime uses it.
