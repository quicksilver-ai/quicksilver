# quickgroup-nax

This group holds kernels for matrix multiply and attention on NAX, the matrix units of newer Apple GPUs. They support BF16 numbers and several quantized formats.

## When to use it

You do not choose it yourself. When the GPU has NAX, the operations of the runtime pick these kernels for larger inputs. With BF16 weights, that means 16 rows or more. With 4-bit or 2-bit weights, one row is enough if the matrix is at least 512 by 1024. For smaller inputs, and on other Apple GPUs, they mostly use kernels of [ops](../quickgroup-ops/README.md). The [group overview](../quickgroup-common/GROUPS.md#run-a-kernel-through-the-runtime) has a complete example of a runtime operation.

To see whether your GPU has NAX, run `quickdevice probe` and look for `nax_bf16` under `features`. See [quickdevice](../quickdevice/README.md).

To read the source, import the module `quickgroup_nax`. [root.zig](root.zig) has the names.

## Install with qpk

Add `quickgroup-nax` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## Kernels

| Files in [kernels/](kernels/) | What they do |
| --- | --- |
| `nax_ops_core.qkh.hpp` ([page](kernels/nax_ops_core.md)) | Multiply by BF16 or 4-bit weights. |
| `qs_mlx_nax_gemm*.metal`, `qs_mlx_nax_splitk_accum.metal` | Multiply matrices in the order that MLX uses. |
| `qs_mlx_nax_qmm.metal` | Multiply by quantized weights in the format of MLX. |
| `qs_mlx_nax_sdpa.metal` | Attention. |

## Limits

- Most kernels need Metal 4 and a GPU with NAX. A few helper and vector kernels run without NAX.
- This group is not made of exchangeable parts. For that, see [nax_bf16](../quickgroup-nax-bf16/README.md) and [nax_int8](../quickgroup-nax-int8/README.md).

## Test and dependents

Run `zig build quickgroup-nax-test -Dprecompile-metal=false` in the repository root. It checks the list of kernels without a GPU. `zig build gpu-test -Dprecompile-metal=false` runs them if the GPU has NAX.

It needs [common](../quickgroup-common/README.md), [fusion](../quickgroup-fusion/README.md) and [op_contract](../op_contract/README.md). The host code of the kernel group [ops](../quickgroup-ops/README.md) dispatches its kernels.
