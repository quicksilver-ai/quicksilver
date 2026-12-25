# quickgroup-attn

This group holds attention kernels for Apple GPUs with [NAX](../README.md#the-groups). Attention lets a model weigh earlier tokens when it computes the next one.

## When to use it

Use it to study or to test these attention methods. The runtime does not call them yet, and the group has no public Zig module. Only the tests in this repository import it.

In your own program, call `attention` of `quicksilver.llm.Step`. It uses the kernels of [nax](../nax/README.md), [ops](../ops/README.md) and [llm](../llm/README.md).

## Functions

The functions are in [src/bf16.zig](src/bf16.zig). Each one checks the shapes and then records the kernels.

| Function | What it is for |
| --- | --- |
| `denseNaxSdpaPass` | Attention over plain BF16 keys and values. |
| `laneAttnSdpaD256` | Attention for a tree of guessed tokens that share the same earlier tokens. |
| `qkvPackedAttn` | Attention over keys and values that are stored quantized in pages. |

[src/shared.zig](src/shared.zig) has slow, exact CPU versions, which the tests compare with. [kernels/](kernels/) holds the kernels.

## Errors and limits

| Error | What to do |
| --- | --- |
| `UnsupportedOperation` | The GPU has no NAX, or there is no kernel for this head size or number of bits. The lists `*_ENTRIES` in [src/bf16.zig](src/bf16.zig) show the sizes. |
| `InvalidShape`, `InvalidDType` | A tensor has the wrong shape or number type. The comment above the function lists the shapes. `laneAttnSdpaD256` also returns `InvalidShape` if the head size is not 256. |

The file [src/int8.zig](src/int8.zig) only defines types for 8-bit attention. There are no 8-bit kernels.

## Test and dependents

Run `zig build quickgroup-attn-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dprecompile-metal=false` runs the kernels if the GPU has NAX.

It needs [common](../common/README.md) and the Quicksilver runtime. [fusion](../fusion/README.md) uses two of its files. [NOTICE](NOTICE) names the projects that some kernels come from.
