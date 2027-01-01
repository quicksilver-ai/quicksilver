# quickgroup-formats

This group holds kernels that convert numbers on the GPU. One turns 32-bit floats into `q8_1_f32`, a format of Quicksilver with 8 bits per value. The others are for weights in the HINT formats, on AMD GPUs (see [HINT kernels](#hint-kernels)).

`q8_1_f32` is not a GGUF format: its blocks have 40 bytes, and a Q8_1 block in GGUF has 36.

## When to use it

Most readers do not need it, because the runtime does not run these kernels. To write `q8_1_f32` blocks in your own kernel, call `qs_tg_store_q8_1_f32_block` from [common](../quickgroup-common/README.md)'s `qs_kernel.h`. This kernel calls its `_last_use` form, which leaves out the last barrier. Use that form only when no thread writes the shared buffer after the call.

To convert numbers on the CPU, use [quickformats](../quickformats/README.md). It supports more formats, and the kernel here gives the same bits.

This group has no public Zig module.

## Install with qpk

Add `quickgroup-formats` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## The kernel

| Kernel | From | To |
| --- | --- | --- |
| `qs_fmt_quant_q8_1_f32` | F32 | `q8_1_f32` |

The source is [kernels/qs_formats_quant.qk.hpp](kernels/qs_formats_quant.qk.hpp). [qs_formats_abi.zig](qs_formats_abi.zig) defines the parameters of the kernel. [src/root.zig](src/root.zig) has the number of threads, and a table of supported GPUs, `QUANT_SUPPORT_MATRIX`.

## Limits

- The number of values must be a multiple of 32.
- The source compiles for CUDA and AMD. The table marks both as `pending_hardware`, because no run on such a GPU is recorded. A test program for AMD can run the kernel.

## HINT kernels

HINT2 to HINT8 are formats for weights that are rotated by a Hadamard transform in blocks of 256. [hint_v2.zig](hint_v2.zig) holds the one table of the HINT2 to HINT6 layouts, an exact CPU decoder, and the text of the generated header `kernels/qs_hint_v2_params.h`. A test compares that header with the Zig text, and checks the decoded value of all 30,848 (selector, code) pairs against the Python reference.

| Source | Kernels | What they do |
| --- | --- | --- |
| [kernels/qs_formats_hint_v2_unpack.qk.hpp](kernels/qs_formats_hint_v2_unpack.qk.hpp) | 5 | Unpack HINT2 to HINT6 weights to INT8 (`qs_fmt_hint_v2_unpack_b{2,3,4,5,6}_i8`). |
| [kernels/qs_formats_hint_rot.qk.hpp](kernels/qs_formats_hint_rot.qk.hpp) | 17 | Steps around the matrix multiplies: rotate and quantize activations (`*_fwht256_*`), HC combine and norm (`qs_fmt_hint_hc_comb_*`), and small F32 and BF16 helpers. |

The header `qs_hint_v2_decode.h` decodes HINT blocks. The unpack kernels include it, and the HINT kernels of [rdna_matmul](../quickgroup-rdna-matmul/README.md) and [rdna_moe](../quickgroup-rdna-moe/README.md) include it through `qs_rdna_hint_dec.h` (kernels for new tokens) and `qs_rdna_hint_wmma.h` (WMMA kernels for the prompt). An AMD build of a kernel that decodes HINT weights needs `-fdenormal-fp-math=ieee`, so that HINT3 to HINT6 keep subnormal FP16 values. `qs-rdna-hint-verify` runs all of these kernels on AMD GPUs ([rdna_matmul](../quickgroup-rdna-matmul/README.md#verification)).

## Test and dependents

Run `zig build quickgroup-formats-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dprecompile-metal=false` runs the kernel and compares it with quickformats.

It needs [common](../quickgroup-common/README.md), [op_contract](../op_contract/README.md) and [quickformats](../quickformats/README.md).
