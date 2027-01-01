# quickgroup-ops-host

This package holds the Zig code that runs the general GPU operations: matrix multiply, attention, norms, copies, sorting and more. The kernels themselves are in the groups [ops](../quickgroup-ops/README.md) and [nax](../quickgroup-nax/README.md).

The code is apart from the kernels because it needs the [catalog](../quickgroup-catalog/README.md), and the catalog needs the kernels. It also needs [op_contract](../op_contract/README.md), [qsenv](../qsenv/README.md) and the Quicksilver runtime, and takes them from the catalog.

## When to use it

Use it when you write a model in Zig and want one operation at a time. Import the module `quickgroup_ops_host`. To record the steps of a whole model, use [quickllm](../quickllm/README.md).

## Files

| File | What it does |
| --- | --- |
| [src/ops.zig](src/ops.zig) | The general operations. |
| [src/mlx_nax_gemm.zig](src/mlx_nax_gemm.zig), [src/mlx_nax_qmm.zig](src/mlx_nax_qmm.zig), [src/mlx_nax_sdpa.zig](src/mlx_nax_sdpa.zig) | The matrix multiply and attention of MLX on GPUs with NAX. |
| [src/mlx_sdpa_stock.zig](src/mlx_sdpa_stock.zig) | Chooses the attention kernel as MLX does. |
| [src/mlx_abi.zig](src/mlx_abi.zig) | The only part that [quickmlx](../quickmlx/README.md) may use, so that its results stay those of MLX. |

## Install with qpk

Add `quickgroup-ops-host` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs.

## Limits

On CUDA and AMD, the operations return `UnsupportedOperation`. `rmsNorm` has a CUDA kernel, [src/rmsnorm.cu](src/rmsnorm.cu), but it cannot run yet. See [quickcuda](../backends/quickcuda/README.md).

## Test

Run `zig build test -Dprecompile-metal=false` in this folder. It needs no GPU. In the repository root, `zig build gpu-test` runs the operations.
