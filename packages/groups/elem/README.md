# quickgroup-elem

This group holds three Metal kernels that multiply by weights. Two of them can use a different weight matrix for each row, as a model with several experts needs.

## When to use it

You do not call it directly. Call `groupedLinear` of `quicksilver.llm.Step` ([src/llm.zig](../../../src/llm.zig)). It runs the kernels for BF16 and for 4-bit weights. The [group overview](../README.md#run-a-kernel-through-the-runtime) shows how to run a `Step`.

To read the source, import the module `quickgroup_elem`. `sourceFor(name)` in [root.zig](root.zig) returns the Metal source for the name of a kernel, or `null` for an unknown name.

## Kernels

All three are in [kernels/](kernels/), in `qs_elem_index_sort_quant.qk.hpp`:

| Kernel | What it does |
| --- | --- |
| `qs_gather_mm_bf16` | Multiplies each row by the BF16 matrix that its index names. |
| `qs_gather_qmm_affine_bf16` | The same for quantized weights in the format of MLX. |
| `qs_qmm_affine_gen_bf16` | Multiplies all rows by one quantized matrix. Only tests use it, to check faster kernels. |

## Limits

It runs on Apple GPUs only. On CUDA and AMD, `groupedLinear` returns `UnsupportedOperation`.

## Test and dependents

Run `zig build quickgroup-elem-test -Dprecompile-metal=false` in the repository root. It checks the list of kernels without a GPU. `zig build gpu-test -Dprecompile-metal=false` runs them.

It needs [common](../common/README.md). The Quicksilver runtime uses it.
