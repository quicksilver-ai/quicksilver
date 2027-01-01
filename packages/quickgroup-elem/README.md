# quickgroup-elem

This group holds two Metal kernels that multiply by weights. They can use a different weight matrix for each row, as a model with several experts needs.

## When to use it

You do not call it directly. Call `groupedLinear` of `quickllm.llm.Step` ([quickllm](../quickllm/README.md)). It runs the kernels for BF16 and for 4-bit weights. The [group overview](../quickgroup-common/GROUPS.md#run-a-kernel-through-the-runtime) shows how to run a `Step`.

To inspect the entry list, import the module `quickgroup_elem`. `GATHER_MM_ENTRIES` and `isEntry(name)` in [root.zig](root.zig) expose the generated KGDAG entry names owned by this group.

## Install with qpk

Add `quickgroup-elem` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## Kernels

Both are generated from the KGDAG core in `elem_gather_mm_core.qkh.hpp`. Its [page](kernels/elem_gather_mm_core.md) has the shapes, the parameters and the limits.

| Kernel | What it does |
| --- | --- |
| `qs_fus__elem_gather_mm_bf16` | Multiplies each row by the BF16 matrix that its index names. |
| `qs_fus__elem_gather_qmm_affine_bf16` | The same for quantized weights in the format of MLX. |

## Limits

It runs on Apple GPUs only. On CUDA and AMD, `groupedLinear` returns `UnsupportedOperation`.

## Test and dependents

Run `zig build quickgroup-elem-test -Dprecompile-metal=false` in the repository root. It checks the list of kernels without a GPU. `zig build gpu-test -Dprecompile-metal=false` runs them.

It needs [common](../quickgroup-common/README.md), [fusion](../quickgroup-fusion/README.md) and [op_contract](../op_contract/README.md). The Quicksilver runtime uses it.
