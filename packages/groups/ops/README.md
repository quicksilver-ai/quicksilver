# quickgroup-ops

This group holds the general GPU operations of Quicksilver: copy, matrix multiply, attention, norms, sorting, random numbers and many more. It runs on Apple GPUs only.

It has two kinds of kernels. The files `qs_ops_*` are Quicksilver's own. The files `qs_mlx_*` give the kernels of MLX 0.33.0, mostly by including the unchanged sources in [mlx_stock_metal](../../mlx_stock_metal/README.md).

## When to use it

You do not call it directly. Call an operation of the runtime, and the runtime runs the kernel:

- The functions in [src/ops.zig](src/ops.zig) (module `quickgroup_ops_host`) and `quickllm.llm` mostly use Quicksilver's own kernels. Some, such as softmax and argmax, use the kernels of MLX.
- The functions in [`quickmlx.mlx`](../../quickmlx/README.md) and the `mlx_*` C functions calculate with the kernels of MLX. So they give the same bits as MLX. For fills and some lookups they use Quicksilver's own copy kernels.

The [group overview](../README.md#run-a-kernel-through-the-runtime) has a complete example.

To read the source of Quicksilver's own kernels, import the module `quickgroup_ops`. For example, `COPY_MSL` is a complete Metal source, and `COPY_ENTRIES` lists its kernels. [root.zig](root.zig) has all names.

## Install with qpk

`qpk` cannot install this package yet: its `quickpack.yaml` asks for versions of other packages, and none are published ([#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)). Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

[kernels/](kernels/) holds one file per kind of operation, for example `ops_matmul_core.qkh.hpp`, `ops_norm_reduce_core.qkh.hpp`, or `qs_mlx_sort.metal`.

## Limits

- On CUDA and AMD, the operations return `UnsupportedOperation`. Two operations have a CUDA kernel, but it cannot run yet. See [quickcuda](../../backends/quickcuda/README.md).
- The two kinds of kernels can round differently. Do not mix them when you compare bits.

## Test and dependents

Run `zig build quickgroup-ops-test -Dprecompile-metal=false` in the repository root. It checks the list of kernels without a GPU. `zig build gpu-test -Dprecompile-metal=false` runs the kernels.

The kernels need [common](../common/README.md) and [mlx_stock_metal](../../mlx_stock_metal/README.md). The host code also needs [nax](../nax/README.md) and the Quicksilver runtime. [quickllm](../../quickllm/README.md), [quickmlx](../../quickmlx/README.md) and the kernel group [llm](../llm/README.md) use this group.
