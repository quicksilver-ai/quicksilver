# quickgroup-nax-int8

This group multiplies by 8-bit and 4-bit weights on Apple GPUs with [NAX](../quickgroup-common/GROUPS.md#the-groups). It multiplies the integer weights directly and applies their scales afterwards. Most kernels also take the input as 8-bit integers, and some take BF16.

The kernels are built with [fusion](../quickgroup-fusion/README.md).

## When to use it

Most programs do not need it: the operations of the runtime already multiply by quantized weights. Use it when you want to calculate with 8-bit integers. Your weights must be in one of its formats. Outside tests, only `quickllm.llm.Step.linear` uses this group: its options select 7 of the generated kernels (`packages/quickllm/src/llm_linear.zig`).

To calculate in BF16, see [nax_bf16](../quickgroup-nax-bf16/README.md).

## Install with qpk

Add `quickgroup-nax-int8` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## Example

This program asks which kernel fits a weight format. It needs no GPU. Make `build.zig.zon` and `build.zig` as the [package overview](../README.md#use-a-package-that-has-no-buildzigzon) shows. Write `quickgroup_nax_int8_host` in place of `quickformats`, in both places.

```zig
const std = @import("std");
const nax = @import("quickgroup_nax_int8_host");

pub fn main() !void {
    // Which kernel multiplies by HINT4L_G16 weights?
    const choice = try nax.selectGraph(.hint4l_g16_h256, .none);
    std.debug.print("{s}\n", .{choice.kernel_symbol});

    // There is no kernel for HINT4L_G16 weights with a bias.
    if (nax.selectGraph(.hint4l_g16_h256, .bias_add)) |_| unreachable else |err| std.debug.print("{s}\n", .{@errorName(err)});
}
```

It prints:

```text
qs_fus__nax_int8_gemm_hint4l_g16_bf16
UnsupportedComposition
```

*HINT4L* stores 4-bit weights in groups of 16 with per-block scales.

To run the kernel, call `encode` or `encodeGemv`. It does not take `choice`. Pass the input, the weights and the last step, with their tensors. [test/gpu/fusion_nax_int8.zig](test/gpu/fusion_nax_int8.zig) has working calls.

## Main types and functions

All of them are in [dispatch.zig](../quickgroup-nax-int8-host/src/dispatch.zig) of the package [quickgroup-nax-int8-host](../quickgroup-nax-int8-host/README.md).

| Name | What it does |
| --- | --- |
| `WeightFormat` | The formats that the weights can have (`b256f`, `w8a16_b256f`, `hint4l_g16_h256`). |
| `ActivationKind` | The number type of the input: 8-bit with scales, or BF16. |
| `selectGraph`, `selectGemvGraph` | Find the kernel: for matrices, or for a few rows in BF16. |
| `encode`, `encodeGemv` | Check the tensors and record that kernel. |

## Errors

| Error | What to do |
| --- | --- |
| `UnsupportedComposition` | There is no kernel for this combination. Do the last step in a separate operation, or use another weight format. `SUPPORTED_COMPOSITIONS` lists all combinations. |
| `UnsupportedOperation` | The GPU has no NAX. |
| `InvalidShape`, `InvalidDType` | A tensor does not fit the kernel. Check the sizes and the number types. |
| `OccupancyFloorFailed`, `ThreadgroupSramExceeded` | The compiled kernel does not fit this GPU. Use another kernel. `OccupancyFloorFailed` also happens with every kernel if the Metal backend is loaded as a [plugin](../backends/README.md). Use the built-in backend then. |

## Test and dependents

Run `zig build quickgroup-nax-int8-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dprecompile-metal=false` runs the kernels if the GPU has NAX.

The kernels need [fusion](../quickgroup-fusion/README.md). The code that runs them also needs the Quicksilver runtime. `quickllm.llm.Step.linear` and tests use the kernels.
