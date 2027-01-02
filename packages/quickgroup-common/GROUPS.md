# Kernel groups

A *kernel* is a function that runs on the GPU. A kernel group is a package with the kernels for one kind of work, for example attention. The Quicksilver runtime uses some of these groups. Only tests use the others.

These words appear on the pages of the groups:

- *Weights* are the trained numbers of a model. *Quantized* weights are stored with fewer bits, usually in blocks that share a scale.
- *Attention* is the step in which a model weighs earlier tokens.
- *BF16* is a 16-bit number format with the range of a 32-bit float but fewer digits.
- *MLX* is Apple's library for machine learning. *GGUF* is a file type for weights, with its own quantized formats.
- *Experts* are small networks inside some models. Such a model uses only a few of them for each token. This is a *mixture of experts*, or *MoE*.

## When to use one

Most programs never use a group directly. They call the operations of the runtime, and the runtime picks the kernel.

Use a group directly in these cases:

- You want the source of a kernel, to compile or study it yourself.
- You add a kernel to Quicksilver.
- You want a combination of steps in one kernel that the runtime does not offer. Your program can import three groups for this: [fusion](../quickgroup-fusion/README.md), [nax_bf16](../quickgroup-nax-bf16/README.md) and [nax_int8](../quickgroup-nax-int8/README.md).

## Install with qpk

Add a kernel group to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The next section uses a copy of this repository instead.

## Run a kernel through the runtime

This program adds two rows of numbers on the GPU. `step.add` runs a kernel of the group [ops](../quickgroup-ops/README.md). It needs a Mac with Apple silicon.

Make `build.zig.zon` and `build.zig` as the [package overview](../README.md#use-a-package-that-has-no-buildzigzon) shows. Write `quicksilver` in place of `quickformats`, in both places, and add a second import for the module `quickllm`. Keep `precompile-metal = false`: the program then compiles its kernels when it first uses them.

```zig
const std = @import("std");
const qs = @import("quicksilver");
const quickllm = @import("quickllm");

pub fn main(init: std.process.Init) !void {
    // Open the GPU, and reserve 1 MiB of GPU memory for the tensors.
    var gpu = try qs.Context.init(init.gpa);
    defer gpu.deinit();
    var memory = try gpu.createArena(1 << 20);
    defer memory.deinit();

    // Two inputs with one row of four BF16 numbers.
    const a = try memory.allocTensor(&.{ 1, 4 }, .bfloat16);
    const b = try memory.allocTensor(&.{ 1, 4 }, .bfloat16);
    for (a.hostSlice(u16).?, b.hostSlice(u16).?, [_]f32{ 1, 2, 3, 4 }) |*x, *y, value| {
        x.* = qs.f32ToBf16(value);
        y.* = qs.f32ToBf16(10 * value);
    }

    // Record the operation, send it to the GPU and wait for the result.
    var step = try quickllm.llm.Step.begin(&gpu, &memory);
    defer step.deinit();
    const sum = try step.add(a, b);
    try step.submit();
    _ = try step.wait();

    for (sum.hostSlice(u16).?) |value| std.debug.print("{d} ", .{qs.bf16ToF32(value)});
    std.debug.print("\n", .{});
}
```

It prints:

```text
11 22 33 44
```

## Read the source of a kernel

You can import the source of these groups as a Zig module: `quickgroup_ops`, `quickgroup_llm`, `quickgroup_nax` and `quickgroup_elem`. This program needs no GPU. Use the same two build files with the module name `quickgroup_llm`.

```zig
const std = @import("std");
const llm = @import("quickgroup_llm");

pub fn main() void {
    // The complete Metal source of the argmax-partials static unit, with its headers included,
    // and the generated core kernel entrypoints exported by this group.
    std.debug.print("{d} bytes of Metal source in ARGMAX_PARTIALS_MSL; {d} core kernels:\n", .{ llm.ARGMAX_PARTIALS_MSL.len, llm.CORE_ENTRIES.len });
    for (llm.CORE_ENTRIES) |name| std.debug.print("{s}\n", .{name});
}
```

It prints the static unit size, which changes with the version, and then the generated core names:

```text
102483 bytes of Metal source in ARGMAX_PARTIALS_MSL; 6 core kernels:
qs_fus__llm_greedy_argmax_bf16
qs_fus__llm_greedy_argmax_f32
qs_fus__llm_gdn_step_bf16
qs_fus__llm_combine_bf16
qs_fus__llm_paged_kv_append_bf16
qs_fus__llm_kv_cow_copy_bf16
```

## The groups

*NAX* is the name in this repository for the matrix units of newer Apple GPUs. If your GPU has them, `quickdevice probe` lists the features `nax_int8` and `nax_bf16`.

| Group | What its kernels do | Who runs them |
| --- | --- | --- |
| [ops](../quickgroup-ops/README.md) | General operations: copy, matrix multiply, attention, norms, sorting and many more. | The runtime |
| [llm](../quickgroup-llm/README.md) | Steps of a language model, such as picking the next token. | The runtime |
| [nax](../quickgroup-nax/README.md) | Matrix multiply and attention on NAX. | The runtime |
| [elem](../quickgroup-elem/README.md) | Matrix multiply with a different weight matrix for each row. | The runtime |
| [gather](../quickgroup-gather/README.md) | Matrix multiply with quantized weights, from MLX. | The runtime, for `mlx_quantized_matmul` |
| [formats](../quickgroup-formats/README.md) | Convert 32-bit floats to `q8_1_f32`, an 8-bit format. Unpack HINT weights, and the steps around HINT matrix multiplies on AMD. | Tests, and test programs for AMD |
| [fusion](../quickgroup-fusion/README.md) | Build one kernel from several parts. | The runtime runs some of them |
| [nax_bf16](../quickgroup-nax-bf16/README.md) | Matrix multiply in BF16, built with fusion. | The runtime runs some of them, for `linear` of `Step` with options. |
| [nax_int8](../quickgroup-nax-int8/README.md) | Matrix multiply with 8-bit and 4-bit weights, built with fusion. | The runtime runs some of them, for `linear` of `Step` with weights in the formats `int8_b256f` and `hint4l_g16_h256`. |
| [rdna_attn](../quickgroup-rdna-attn/README.md) | Attention, and picking the blocks for it, in AMD assembly. | Two test programs for AMD |
| [rdna_sampling](../quickgroup-rdna-sampling/README.md) | Pick the 512 most likely tokens, in AMD assembly. | A test program for AMD |
| [rdna_recurrent](../quickgroup-rdna-recurrent/README.md) | Update a state that sums up earlier tokens, and other prompt steps around it, in AMD assembly. | Test programs for AMD run some of them; its README names which |
| [rdna_matmul](../quickgroup-rdna-matmul/README.md) | Matrix multiply for the prompt and for each new token, in AMD assembly, and for HINT weights also in C++. | Test programs for AMD run the 16 `c2048` kernels, some of the decode kernels and the HINT kernels |
| [rdna_moe](../quickgroup-rdna-moe/README.md) | The experts of a model, in AMD assembly, and for HINT weights also in C++. | Test programs for AMD run the eight `63fd4bb` prefill kernels, the two router kernels and the HINT kernels |
| [rdna_drafter](../quickgroup-rdna-drafter/README.md) | A small model that guesses the next tokens, in AMD assembly. | Nothing yet. CI only assembles and checks them. |
| [common](README.md) | The shared header that lets one source run on several GPU types. | Most other groups |

Only the Metal kernels run through Quicksilver today. Sources for CUDA and AMD compile, but no operation of the runtime uses them yet. See [backends](../backends/README.md).

## How a group is organized

- `kernels/` holds the kernels. Files that end in `.metal` are for Apple GPUs, and `.s` for AMD. Files that end in `.qk.hpp` use the shared header of [common](README.md). Some compile for several GPU types, others only for Apple GPUs. Files that end in `.qkh.hpp` are parts for [fusion](../quickgroup-fusion/README.md).
- A `.md` file next to a kernel is its page: inputs and outputs, how it is started, and its limits. Some groups do not have these pages yet. The AMD groups have none; their README describes the kernels.
- A `.unit` file next to a kernel names its GPU types and its math modes. A math mode tells the compiler how freely it may reorder and round calculations. The build fails if it is missing. Parts for fusion have none.
- A file named `qs_<name>_abi.zig` declares the parameters of the kernels, and the text for the kernels is generated from it. Some groups also keep this text as a `.h` file with the same name in `kernels/`. Do not change the `.h` file alone: a test compares it with the Zig file.
- `quickpack.yaml` describes the package.

[KERNEL-GROUPS.md](../../docs/KERNEL-GROUPS.md) explains the build, the math modes and how to add a kernel.

## Test

Run these commands in the repository root:

| Command | What it checks |
| --- | --- |
| `zig build kernel-groups-check -Dprecompile-metal=false` | The files and the manifests of all groups. |
| `zig build quickgroup-llm-test -Dprecompile-metal=false` | One group, without a GPU. Most READMEs name their command. |
| `zig build gpu-test -Dprecompile-metal=false` | The Metal kernels on a real GPU. |

The GPU tests of a group are in `packages/quickgroup-<group>/test/gpu/<area>.zig`. In the folder name, each `_` of the group name is a `-`. `gpu_tests.zig` in the repository root imports each of these files.
