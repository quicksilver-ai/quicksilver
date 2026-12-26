# quickllm

quickllm runs the steps of a language model on the GPU. You write the model as a list of operations, for example a matrix multiplication, a normalization or attention. quickllm records them, and the GPU runs them together. It also owns the GPU memory of the key and value cache, which stores the attention data of earlier tokens.

## When to use it

Use it when you write a model in Zig for the Quicksilver runtime. It has no C interface. Most operations need Metal, so use a Mac with Apple silicon.

To run a model that uses the C interface of MLX, you do not need quickllm. See the [two routes for an engine](../../docs/ENGINE-WORKFLOWS.md).

## Install with qpk

`qpk` cannot install this package yet: its `quickpack.yaml` asks for versions of other packages, and none are published ([#1784](https://github.com/quicksilver-ai/quicksilver/issues/1784)). Use a copy of the repository, as this page shows.

## Example

The [kernel group overview](../groups/README.md#run-a-kernel-through-the-runtime) has a complete program that adds two rows of numbers with a `Step`. The [repository README](../../README.md#native-llm-operations) shows one layer of a model.

quickllm has no `build.zig.zon`, so depend on the whole repository. The [package overview](../README.md#use-a-package-that-has-no-buildzigzon) shows how. Import the modules `quicksilver` and `quickllm`.

## Main types and functions

| Name | What it does |
| --- | --- |
| `llm.Step` | Records operations, sends them to the GPU and waits for the result. |
| `llm.Weight` | A weight matrix and its number format. |
| `llm.preflight` | Tells you before you load a model whether a backend supports the operations that it needs. |
| `kv_pool.KvPool` | Owns the GPU memory of the cache. A `quickcache.Ledger` decides which page belongs to which sequence. |

The comment at the top of [src/llm.zig](src/llm.zig) gives the full contract: shapes, ownership, number types, order of execution, cancellation and errors. The [KV ownership rules](../../docs/specs/kv-ownership.md) describe the cache.

## Test and dependents

Run `zig build quickllm-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dqs-filter="native llm"` runs the operations on a Mac with Apple silicon and compares them with a CPU version.

quickllm needs [quickcache](../quickcache/README.md), the kernel group [llm](../groups/llm/README.md) and the Quicksilver runtime. No other package needs it.
