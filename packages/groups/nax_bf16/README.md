# quickgroup-nax-bf16

This group multiplies matrices in BF16 on Apple GPUs with [NAX](../README.md#the-groups). One main loop works with many weight formats: a small part decodes the weights to BF16 first.

The kernels are built with [fusion](../fusion/README.md).

## When to use it

Most programs do not need it: the operations of the runtime already multiply matrices. Use it when you want a multiplication and the next step in one kernel. An example is 4-bit MLX weights followed by SiLU, the function x / (1 + e⁻ˣ). In the runtime, only `qs.llm.Step.linear` uses this group: its options select 6 of the generated kernels (`src/llm_linear.zig`).

For 8-bit calculation, see [nax_int8](../nax_int8/README.md). It calculates with fewer bits, so its results differ.

## Example

This program asks which kernel fits a combination. It needs no GPU. Make `build.zig.zon` and `build.zig` as the [package overview](../../README.md#use-a-package-that-has-no-buildzigzon) shows. Write `quickgroup_nax_bf16` in place of `quickformats`, in both places.

```zig
const std = @import("std");
const nax = @import("quickgroup_nax_bf16").dispatch;

pub fn main() !void {
    // Which kernel multiplies by 4-bit MLX weights and then applies SiLU?
    const choice = try nax.selectGraph(.matmul_bm64, .mlx_q4_g64, .silu);
    std.debug.print("{s}\n", .{choice.kernel_symbol});

    // There is no kernel for 8-bit weights with SiLU.
    if (nax.selectGraph(.matmul_bm64, .mlx_q8_g64, .silu)) |_| unreachable else |err| std.debug.print("{s}\n", .{@errorName(err)});
}
```

It prints:

```text
qs_fus__nax_bf16_gemm_q4_g64_silu_bf16
UnsupportedComposition
```

`matmul_bm64` is the main loop for many rows. `mlx_q4_g64` means 4-bit MLX weights, where each group of 64 shares a scale.

To run the kernel, call `encode`. It does not take `choice`. Pass the main loop, the weights and the last step again, with their tensors. [src/gpu_tests/fusion_nax_bf16.zig](../../../src/gpu_tests/fusion_nax_bf16.zig) has working calls.

## Main types and functions

All of them are in [src/dispatch.zig](src/dispatch.zig).

| Name | What it does |
| --- | --- |
| `CoreKind` | The main loop: for many rows, for few rows, or for a model with several experts. |
| `WeightFormat` | The formats that the weights can have. |
| `EpilogueKind` | What happens to the result: nothing, add a tensor, add a bias, SiLU, or a weighted sum over experts. |
| `selectGraph` | Finds the kernel for a combination. |
| `encode`, `encodeMoe` | Check the tensors and record the kernel. `encodeMoe` is for several experts. |
| `SUPPORTED_COMPOSITIONS` | The list of all combinations. |

## Errors

| Error | What to do |
| --- | --- |
| `UnsupportedComposition` | There is no kernel for this combination. Do the last step in a separate operation, or use another main loop or weight format. For several experts, call `encodeMoe`. |
| `UnsupportedOperation` | The GPU has no NAX. |
| `InvalidShape`, `InvalidDType` | A tensor does not fit the kernel. Check the sizes and the number types. |
| `OccupancyFloorFailed`, `ThreadgroupSramExceeded` | The compiled kernel does not fit this GPU. Use another kernel. |
| `StaticTgMemoryUnknown` | The Metal backend is loaded as a [plugin](../../backends/README.md), and a plugin does not report the memory that a kernel needs. Use the built-in backend: unset `QUICKSILVER_BACKEND_PATH`, and run outside a folder with `.quickpack/backends/`. |

## Test and dependents

Run `zig build quickgroup-nax-bf16-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dprecompile-metal=false` runs the kernels if the GPU has NAX.

It needs [common](../common/README.md), [fusion](../fusion/README.md) and the Quicksilver runtime. `qs.llm.Step.linear` and tests use it.

## Kernel pages

- [nax_bf16_matmul_core](kernels/nax_bf16_matmul_core.md): main loop for many rows, dense BF16 loaders and plain store.
- [nax_bf16_narrow_core](kernels/nax_bf16_narrow_core.md): main loop for few rows, with split-K inside the threadgroup.
- [nax_bf16_moe_core](kernels/nax_bf16_moe_core.md): main loop for several experts, and the weighted scatter-add store.
- [nax_bf16_mlx_affine_loaders](kernels/nax_bf16_mlx_affine_loaders.md): 4-, 8- and 2-bit MLX weight loaders.
- [nax_bf16_formats_loaders](kernels/nax_bf16_formats_loaders.md): FP8, GGUF Q4_0 and Q8_0, and MXFP4 weight loaders.
- [nax_bf16_fp8_block128_loader](kernels/nax_bf16_fp8_block128_loader.md): FP8 weight loader with 128 x 128 block scales.
- [nax_bf16_epilogues](kernels/nax_bf16_epilogues.md): residual add, bias add and SiLU stores.
