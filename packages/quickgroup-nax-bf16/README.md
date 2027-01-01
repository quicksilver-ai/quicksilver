# quickgroup-nax-bf16

This group multiplies matrices in BF16 on Apple GPUs with [NAX](../quickgroup-common/GROUPS.md#the-groups). One main loop works with many weight formats: a small part decodes the weights to BF16 first.

The kernels are built with [fusion](../quickgroup-fusion/README.md).

## When to use it

Most programs do not need it: the operations of the runtime already multiply matrices. Use it when you want a multiplication and the next step in one kernel. An example is 4-bit MLX weights followed by SiLU, the function x / (1 + e⁻ˣ). Outside tests, only `quickllm.llm.Step.linear` uses this group: its options select 6 of the generated kernels (`packages/quickllm/src/llm_linear.zig`).

For 8-bit calculation, see [nax_int8](../quickgroup-nax-int8/README.md). It calculates with fewer bits, so its results differ.

## Install with qpk

Add `quickgroup-nax-bf16` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## Example

This program asks which kernel fits a combination. It needs no GPU. Make `build.zig.zon` and `build.zig` as the [package overview](../README.md#use-a-package-that-has-no-buildzigzon) shows. Write `quickgroup_nax_bf16_host` in place of `quickformats`, in both places.

```zig
const std = @import("std");
const nax = @import("quickgroup_nax_bf16_host");

pub fn main() !void {
    // Which kernel multiplies by 4-bit MLX weights and then applies SiLU?
    const choice = try nax.selectGraph(.matmul_bm64, .mlx_q4_g64, .silu);
    std.debug.print("{s}\n", .{choice.kernel_symbol});

    // There is no kernel for dense BF16 weights with SiLU.
    if (nax.selectGraph(.matmul_bm64, .dense_bf16_nt, .silu)) |_| unreachable else |err| std.debug.print("{s}\n", .{@errorName(err)});
}
```

It prints:

```text
qs_fus__nax_bf16_gemm_q4_g64_silu_bf16
UnsupportedComposition
```

`matmul_bm64` is the main loop for many rows. `mlx_q4_g64` means 4-bit MLX weights, where each group of 64 shares a scale.

To run the kernel, call `encode`. It does not take `choice`. Pass the main loop, the weights and the last step again, with their tensors. [test/gpu/fusion_nax_bf16.zig](test/gpu/fusion_nax_bf16.zig) has working calls.

## Main types and functions

All of them are in [dispatch.zig](../quickgroup-nax-bf16-host/src/dispatch.zig) of the package [quickgroup-nax-bf16-host](../quickgroup-nax-bf16-host/README.md).

| Name | What it does |
| --- | --- |
| `CoreKind` | The main loop: for many rows or for few rows. |
| `WeightFormat` | The formats that the weights can have (`dense_bf16_nt` or `mlx_q4_g64`). |
| `EpilogueKind` | What happens to the result: add a tensor, add a bias, or SiLU. |
| `selectGraph` | Finds the kernel for a combination. |
| `encode` | Checks the tensors and records the kernel. |
| `SUPPORTED_COMPOSITIONS` | The list of all combinations. |

## Errors

| Error | What to do |
| --- | --- |
| `UnsupportedComposition` | There is no kernel for this combination. Do the last step in a separate operation, or use another main loop or weight format. |
| `UnsupportedOperation` | The GPU has no NAX. |
| `InvalidShape`, `InvalidDType` | A tensor does not fit the kernel. Check the sizes and the number types. |
| `OccupancyFloorFailed`, `ThreadgroupSramExceeded` | The compiled kernel does not fit this GPU. Use another kernel. |
| `StaticTgMemoryUnknown` | The Metal backend is loaded as a [plugin](../backends/README.md), and a plugin does not report the memory that a kernel needs. Use the built-in backend: unset `QUICKSILVER_BACKEND_PATH`, and run outside a folder with `.quickpack/backends/`. |

## Test and dependents

Run `zig build quickgroup-nax-bf16-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dprecompile-metal=false` runs the kernels if the GPU has NAX.

The kernels need [common](../quickgroup-common/README.md) and [fusion](../quickgroup-fusion/README.md). The code that runs them also needs the Quicksilver runtime. `quickllm.llm.Step.linear` and tests use the kernels.

## Kernel pages

- [nax_bf16_matmul_core](kernels/nax_bf16_matmul_core.md): main loop for many rows, dense BF16 loaders and plain store.
- [nax_bf16_narrow_core](kernels/nax_bf16_narrow_core.md): main loop for few rows, with split-K inside the threadgroup.
- [nax_bf16_mlx_affine_loaders](kernels/nax_bf16_mlx_affine_loaders.md): 4-, 8- and 2-bit MLX weight loaders.
- [nax_bf16_epilogues](kernels/nax_bf16_epilogues.md): residual add, bias add and SiLU stores.
