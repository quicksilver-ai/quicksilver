# quickgroup-fusion

This group builds one GPU kernel from several parts. You write a main loop once, and small parts that load the inputs, decode the weights or write the result. A generator joins them into a kernel.

Without it, every combination of a weight format and an output step needs its own kernel, written by hand.

## When to use it

Use it when you add a kernel that shares its main loop with other kernels. If a kernel stands alone, write it directly in a group such as [ops](../quickgroup-ops/README.md).

The runtime runs some of the generated kernels. Only tests run the others. The Zig module is `quickgroup_fusion`.

## Install with qpk

Add `quickgroup-fusion` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The [kernel groups page](../quickgroup-common/GROUPS.md) shows how to run a kernel.

## How it works

```mermaid
flowchart LR
    core[Main loop] --> graph1[Description in Zig]
    load[Part that loads weights] --> graph1
    store[Part that writes the result] --> graph1
    graph1 -->|compiler checks that the parts fit| gen[Generator]
    gen --> kernel[One Metal kernel]
```

- A main loop is called a *core*. It has *slots*, for example `weight` and `store`.
- A part is called a *node*. It has a Zig description and C++ code in a `.qkh.hpp` file.
- A core with its nodes is called a *fusion graph*. Quicksilver's implementation of fusion graphs is called *KGDAG*. The Zig compiler checks each graph and stops the build if two parts do not fit.

[KERNEL-GROUPS.md](../../docs/KERNEL-GROUPS.md#the-fusion-graph-model) explains the model and its rules.

## Example

To see the generated kernels, build them in the repository root:

```sh
zig build dump-metal-units -Dprecompile-metal=false
```

This writes the source of every Metal unit to `zig-out/metal_units_dump/`. The files that end in `_metal.metal` are generated.

[nax_bf16](../quickgroup-nax-bf16/README.md) shows how a program picks a generated kernel.

## Main files

| File | What it does |
| --- | --- |
| [src/tree.zig](src/tree.zig) | Cores, slots, nodes and graphs, and the rules that check them. |
| [src/graphs.zig](src/graphs.zig) | The graphs of this group, and the lists of graphs to build. |
| [src/codegen.zig](src/codegen.zig) | Writes the C++ and Metal source. |
| [kernels/](kernels/) | The cores and nodes in C++. |

## Limits

- Only the graphs in [src/mlx_compiled_graphs.zig](src/mlx_compiled_graphs.zig) and [src/mlx_graphs.zig](src/mlx_graphs.zig) use the calculation order of MLX and give its bits: the elementwise chains of `mlx_compile`, the GDN decay steps, and the 4-bit `gate`, `up` and SwiGLU of an MLP. The results of other graphs can differ from MLX in the last bits.
- For CUDA and AMD, the generator only writes headers that are compiled as a check. No fused kernel runs there.

## Test and dependents

Run `zig build quickgroup-fusion-test -Dprecompile-metal=false` in the repository root. For some kernels, it also checks that the generator adds no instructions of its own. Without the Metal compiler that the repository names, it skips the Metal part of this check. `zig build gpu-test -Dprecompile-metal=false` runs the kernels.

It needs [common](../quickgroup-common/README.md), [op_contract](../op_contract/README.md), [quickformats](../quickformats/README.md) and the Quicksilver runtime. [nax_bf16](../quickgroup-nax-bf16/README.md) and [nax_int8](../quickgroup-nax-int8/README.md) are built with it.
