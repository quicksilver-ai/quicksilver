# quickgroup-formats

This group holds kernels that convert quantized numbers on the GPU. Four of them turn GGUF or FP8 numbers into BF16. One turns 32-bit floats into `q8_1_f32`, a format of Quicksilver.

*FP8 E5M2* is an 8-bit float with 5 exponent bits and 2 fraction bits. *Q4_0*, *Q8_0* and *Q4_K* are GGUF formats. The first digit is the number of bits per value. `q8_1_f32` is not a GGUF format: its blocks have 40 bytes, and a Q8_1 block in GGUF has 36.

## When to use it

Most readers do not need it, because the runtime does not run these kernels. Use it as tested code to start from when you write a kernel for one of these formats.

To convert numbers on the CPU, use [quickformats](../../quickformats/README.md). It supports more formats, and the kernels here give the same bits.

This group has no public Zig module. Its files are in [kernels/](kernels/).

## Kernels

| Kernel | From | To |
| --- | --- | --- |
| `qs_fmt_decode_fp8_e5m2_bf16` | FP8 E5M2 | BF16 |
| `qs_fmt_decode_gguf_q4_0_bf16` | GGUF Q4_0 | BF16 |
| `qs_fmt_decode_gguf_q8_0_bf16` | GGUF Q8_0 | BF16 |
| `qs_fmt_decode_gguf_q4_k_bf16` | GGUF Q4_K | BF16 |
| `qs_fmt_quant_q8_1_f32` | F32 | `q8_1_f32` |

[qs_formats_abi.zig](qs_formats_abi.zig) defines the parameters of the kernels. [src/root.zig](src/root.zig) has the number of threads for each kernel, and two tables of supported GPUs, `FORMAT_SUPPORT_MATRIX` and `QUANT_SUPPORT_MATRIX`.

## Limits

- The number of values must be a multiple of the block size: 32 for Q4_0, Q8_0 and `q8_1_f32`, and 256 for Q4_K.
- The sources compile for CUDA and AMD. The tables mark both as `pending_hardware`, because no run on such a GPU is recorded. A test program for AMD can run one of them, `qs_fmt_quant_q8_1_f32`.

## Test and dependents

Run `zig build quickgroup-formats-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dprecompile-metal=false` runs the kernels and compares them with quickformats.

It needs [common](../common/README.md) and [quickformats](../../quickformats/README.md).
