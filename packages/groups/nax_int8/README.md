# quickgroup-nax-int8

This group multiplies by 8-bit and 4-bit weights on Apple GPUs with [NAX](../README.md#the-groups). It multiplies the integer weights directly and applies their scales afterwards. Most kernels also take the input as 8-bit integers, and some take BF16.

The kernels are built with [fusion](../fusion/README.md).

## When to use it

Most programs do not need it: the operations of the runtime already multiply by quantized weights. Use it when you want to calculate with 8-bit integers. Your weights must be in one of its formats. The runtime does not call this group yet.

To calculate in BF16, see [nax_bf16](../nax_bf16/README.md).

## Example

This program asks which kernel fits a weight format. It needs no GPU. Make `build.zig.zon` and `build.zig` as the [package overview](../../README.md#use-a-package-that-has-no-buildzigzon) shows. Write `quickgroup_nax_int8` in place of `quickformats`, in both places.

```zig
const std = @import("std");
const nax = @import("quickgroup_nax_int8").dispatch;

pub fn main() !void {
    // Which kernel multiplies by HINT8 weights?
    const choice = try nax.selectGraph(.hint8_h256, .none);
    std.debug.print("{s}\n", .{choice.kernel_symbol});

    // There is no kernel for HINT8 weights with a bias.
    if (nax.selectGraph(.hint8_h256, .bias_add)) |_| unreachable else |err| std.debug.print("{s}\n", .{@errorName(err)});
}
```

It prints:

```text
qs_fus__nax_int8_gemm_hint8_packed_bf16
UnsupportedComposition
```

*HINT8* stores weights as 8-bit integers. Each block of 256 is first mixed by a fixed transform and shares one scale. *MXFP4* stores weights as 4-bit floats, and each block of 32 shares one scale.

To run the kernel, call `encode`. It does not take `choice`. Pass the input, the weights and the last step, with their tensors. [src/gpu_tests/fusion_nax_int8.zig](../../../src/gpu_tests/fusion_nax_int8.zig) has working calls.

## Main types and functions

All of them are in [src/dispatch.zig](src/dispatch.zig).

| Name | What it does |
| --- | --- |
| `WeightFormat` | The formats that the weights can have. |
| `ActivationKind` | The number type of the input: 8-bit with scales, or BF16. |
| `selectGraph`, `selectMoeGraph`, `selectGemvGraph` | Find the kernel: for matrices, for a model with several experts, or for a few rows in BF16. The last one works on 1 or 4 rows at a time. |
| `encode`, `encodeMoe`, `encodeGemv` | Check the tensors and record that kernel. |
| `admitMxfp4G32`, `admitMxfp4Split` | Check MXFP4 weights once, when you load them. The `encode` functions need the result. |

## Errors

| Error | What to do |
| --- | --- |
| `UnsupportedComposition` | There is no kernel for this combination. Do the last step in a separate operation, or use another weight format. `SUPPORTED_COMPOSITIONS` lists all combinations. |
| `UnsupportedOperation` | The GPU has no NAX. |
| `InvalidShape`, `InvalidDType` | A tensor does not fit the kernel. Check the sizes and the number types. |
| `UnsupportedMxfp4Scale254` | An MXFP4 weight has a scale that this group cannot use. Use [nax_bf16](../nax_bf16/README.md) for these weights. |
| `UnreadableMxfp4Weight` | The CPU cannot read the weights. Pass them in memory that the CPU and the GPU share. |
| `OccupancyFloorFailed`, `ThreadgroupSramExceeded` | The compiled kernel does not fit this GPU. Use another kernel. `OccupancyFloorFailed` also happens with every kernel if the Metal backend is loaded as a [plugin](../../backends/README.md). Use the built-in backend then. |

## Test and dependents

Run `zig build quickgroup-nax-int8-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dprecompile-metal=false` runs the kernels if the GPU has NAX.

It needs [fusion](../fusion/README.md) and the Quicksilver runtime. The [qwen4](../qwen4/README.md) tests use it.
