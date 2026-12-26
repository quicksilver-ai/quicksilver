# quickgroup-elem

This group holds two Metal kernels that multiply by weights. They can use a different weight matrix for each row, as a model with several experts needs.

## When to use it

You do not call it directly. Call `groupedLinear` of `quickllm.llm.Step` ([quickllm](../../quickllm/README.md)). It runs the kernels for BF16 and for 4-bit weights. The [group overview](../README.md#run-a-kernel-through-the-runtime) shows how to run a `Step`.

To read the source, import the module `quickgroup_elem`. `sourceFor(name)` in [root.zig](root.zig) returns the Metal source for the name of a kernel, or `null` for an unknown name.

## Install with qpk

`qpk` cannot install this package yet: its `quickpack.yaml` asks for versions of other packages, and none are published ([#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)). Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

Both are in `qs_elem_index_sort_quant.qk.hpp`. Its [page](kernels/qs_elem_index_sort_quant.md) has the shapes, the parameters and the limits.

| Kernel | What it does |
| --- | --- |
| `qs_gather_mm_bf16` | Multiplies each row by the BF16 matrix that its index names. |
| `qs_gather_qmm_affine_bf16` | The same for quantized weights in the format of MLX. |

## Limits

It runs on Apple GPUs only. On CUDA and AMD, `groupedLinear` returns `UnsupportedOperation`.

## Test and dependents

Run `zig build quickgroup-elem-test -Dprecompile-metal=false` in the repository root. It checks the list of kernels without a GPU. `zig build gpu-test -Dprecompile-metal=false` runs them.

It needs [common](../common/README.md). The Quicksilver runtime uses it.
