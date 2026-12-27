# quickgroup-llm

This group holds GPU kernels for steps of a language model. They pick the most likely token and combine the results of several experts. They also update a recurrent state, a summary of earlier tokens that some models carry from step to step. Others copy pages of the cache, which stores the attention data of earlier tokens.

The cores in `llm_core.qkh.hpp` and the kernel in `qs_llm_argmax_partials.qk.hpp` compile for Metal, CUDA and AMD. The cores in `llm_transcendental_core.qkh.hpp` are for Metal only. Today only the Metal versions run.

## When to use it

You do not call it directly. Call the operations of the runtime. They run these kernels:

- `quickllm.llm.Step` records the steps of a model ([src/llm.zig](../../quickllm/src/llm.zig)).
- `quickllm.kv_pool.KvPool` keeps the cache of a model and copies its pages ([src/kv_pool.zig](../../quickllm/src/kv_pool.zig)).
- `quickgroup_llm_host.llm.greedyArgmax` picks the most likely token ([src/llm.zig](src/llm.zig)).

The [group overview](../README.md#run-a-kernel-through-the-runtime) shows how to run a `Step`.

The module `quickgroup_llm_host` ([src/host.zig](src/host.zig)) holds the Zig code that dispatches the kernels. To read the source of the kernels, import the module `quickgroup_llm`. The overview has a [complete program](../README.md#read-the-source-of-a-kernel).

## Install with qpk

`qpk` cannot install this package yet: its `quickpack.yaml` asks for versions of other packages, and none are published ([#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)). Use a copy of the repository. The [kernel groups page](../README.md) shows how to run a kernel.

## Kernels

There are three kernel source files. Each has a page with the shapes, the parameters and the limits:

| File | What it does |
| --- | --- |
| [`llm_core.qkh.hpp`](kernels/llm_core.md) | Composable KGDAG cores for most likely token, expert results, recurrent state and cache pages. |
| [`qs_llm_argmax_partials.qk.hpp`](kernels/qs_llm_argmax_partials.md) | The most likely token, when the choice is split into parts. Only tests run it. |
| [`llm_transcendental_core.qkh.hpp`](kernels/llm_transcendental_core.md) | Composable KGDAG cores for operations that need functions such as `exp`, `sin` and `cos`. |

[qs_llm_abi.zig](qs_llm_abi.zig) defines the parameters of the kernels. The header [kernels/qs_llm_abi.h](kernels/qs_llm_abi.h) holds the same definitions for the kernels, and a test compares the two.

## Limits

On CUDA and AMD, the operations of this group return `UnsupportedOperation`.

## Test and dependents

Run `zig build quickgroup-llm-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dprecompile-metal=false` runs the kernels and compares them with a CPU version.

The kernels need [common](../common/README.md). The host code also needs the kernel groups [elem](../elem/README.md) and [ops](../ops/README.md), the Quicksilver runtime and [quickcache](../../quickcache/README.md). [quickllm](../../quickllm/README.md) uses this group.
