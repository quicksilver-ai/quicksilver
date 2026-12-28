# quickgroup-formats

This group holds one kernel that converts numbers on the GPU. It turns 32-bit floats into `q8_1_f32`, a format of Quicksilver with 8 bits per value.

`q8_1_f32` is not a GGUF format: its blocks have 40 bytes, and a Q8_1 block in GGUF has 36.

## When to use it

Most readers do not need it, because the runtime does not run this kernel. To write `q8_1_f32` blocks in your own kernel, call `qs_tg_store_q8_1_f32_block` from [common](../common/README.md)'s `qs_kernel.h`. This kernel calls its `_last_use` form, which leaves out the last barrier. Use that form only when no thread writes the shared buffer after the call.

To convert numbers on the CPU, use [quickformats](../../quickformats/README.md). It supports more formats, and the kernel here gives the same bits.

This group has no public Zig module.

## Install with qpk

`qpk` does not install this package on its own: it is an internal part of this repository. Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## The kernel

| Kernel | From | To |
| --- | --- | --- |
| `qs_fmt_quant_q8_1_f32` | F32 | `q8_1_f32` |

The source is [kernels/qs_formats_quant.qk.hpp](kernels/qs_formats_quant.qk.hpp). [qs_formats_abi.zig](qs_formats_abi.zig) defines the parameters of the kernel. [src/root.zig](src/root.zig) has the number of threads, and a table of supported GPUs, `QUANT_SUPPORT_MATRIX`.

## Limits

- The number of values must be a multiple of 32.
- The source compiles for CUDA and AMD. The table marks both as `pending_hardware`, because no run on such a GPU is recorded. A test program for AMD can run the kernel.

## Test and dependents

Run `zig build quickgroup-formats-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dprecompile-metal=false` runs the kernel and compares it with quickformats.

It needs [common](../common/README.md) and [quickformats](../../quickformats/README.md).
