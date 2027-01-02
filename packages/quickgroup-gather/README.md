# quickgroup-gather

This group holds kernels of MLX 0.33.0 that multiply by quantized weights.

## When to use it

You do not call it directly. The function `mlx_quantized_matmul` runs the `qmm` and `qmv` kernels, in [`quickmlx.mlx`](../quickmlx/README.md) and in the C interface. It does so for one batch of MLX weights with 2 to 8 bits.

Most other cases, and `mlx_gather_qmm`, run kernels of [ops](../quickgroup-ops/README.md) or [elem](../quickgroup-elem/README.md).

For native Quicksilver code, use the operations in [`quickllm.llm`](../quickllm/README.md). They run the kernels of [elem](../quickgroup-elem/README.md), [ops](../quickgroup-ops/README.md) and, on GPUs with NAX, [nax](../quickgroup-nax/README.md).

This group has no Zig module. Its files are in [kernels/](kernels/).

## Install with qpk

Add `quickgroup-gather` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## Kernels

The names say what a file is for: `qmm` multiplies matrices and `qmv` multiplies a matrix and a vector. `f16`, `f32` and `bf16` are number formats. `nax` is for GPUs with [NAX](../quickgroup-common/GROUPS.md#the-groups).

Each file has a page beside it with the shapes, the parameters and the limits:

| Kernels | BF16 | F16 | F32 |
| --- | --- | --- | --- |
| `qmm` | [page](kernels/qs_mlx_quantized_qmm.md) | [page](kernels/qs_mlx_quantized_qmm_f16.md) | [page](kernels/qs_mlx_quantized_qmm_f32.md) |
| `qmm` on NAX | [page](kernels/qs_mlx_quantized_qmm_nax.md) | [page](kernels/qs_mlx_quantized_qmm_f16_nax.md) | [page](kernels/qs_mlx_quantized_qmm_f32_nax.md) |
| `qmv` | [page](kernels/qs_mlx_quantized_qmv_bf16.md) | [page](kernels/qs_mlx_quantized_qmv_f16.md) | [page](kernels/qs_mlx_quantized_qmv_f32.md) |

The columns name the format of the inputs `x`.

The files include the MLX sources in [mlx_stock_metal](../mlx_stock_metal/README.md) and name the variants to compile.

## Limits

- It runs on Apple GPUs only.
- Do not improve these kernels here. They must stay equal to MLX.

## Test and dependents

It has no test command of its own. `zig build kernel-groups-check -Dprecompile-metal=false` checks its files, and `zig build gpu-test -Dprecompile-metal=false` runs the `qmm` and `qmv` kernels.

It needs [mlx_stock_metal](../mlx_stock_metal/README.md). The MLX layer of the Quicksilver runtime uses it.
