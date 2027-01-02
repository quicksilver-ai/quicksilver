# quickllm

quickllm runs the steps of a language model on the GPU. You write the model as a list of operations, for example a matrix multiplication, a normalization or attention. quickllm records them, and the GPU runs them together. It also owns the GPU memory of the key and value cache, which stores the attention data of earlier tokens.

## When to use it

Use it when you write a model in Zig for the Quicksilver runtime. It has no C interface. Most operations need Metal, so use a Mac with Apple silicon.

To run a model that uses the C interface of MLX, you do not need quickllm. See the [two routes for an engine](../../docs/ENGINE-WORKFLOWS.md).

## Install with qpk

Add `quickllm` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs.

## Example

The [kernel group overview](../quickgroup-common/GROUPS.md#run-a-kernel-through-the-runtime) has a complete program that adds two rows of numbers with a `Step`. The [repository README](../../README.md#native-llm-operations) shows one layer of a model.

The package has two modules: `quickllm`, and `quicksilver` for the types of the runtime. Take both from this package. A `quicksilver` from elsewhere can be a second copy of the runtime, and then the types do not fit.

With the option `precompile-metal` set to true, the build compiles the Metal kernels. With false, your program compiles them when it runs.

## Main types and functions

| Name | What it does |
| --- | --- |
| `llm.Step` | Records operations, sends them to the GPU and waits for the result. |
| `llm.Weight` | A weight matrix and its number format. |
| `llm.preflight` | Tells you before you load a model whether a backend supports the operations that it needs. |
| `kv_pool.KvPool` | Owns the GPU memory of the cache. A `quickcache.Ledger` decides which page belongs to which sequence. |

The comment at the top of [src/llm.zig](src/llm.zig) gives the full contract: shapes, ownership, number types, order of execution, cancellation and errors. The [KV ownership rules](../../docs/specs/kv-ownership.md) describe the cache.

## Test and dependents

Run `zig build quickllm-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build test` in this folder runs the tests in `src/tests.zig`. `zig build gpu-test -Dqs-filter="native llm"` runs the operations on a Mac with Apple silicon and compares them with a CPU version.

quickllm needs the Quicksilver runtime in `packages/quicksilver-core`, [quickgroup-catalog](../quickgroup-catalog/README.md), [quickgroup-llm](../quickgroup-llm/README.md), [quickgroup-llm-host](../quickgroup-llm-host/README.md), [quickgroup-ops-host](../quickgroup-ops-host/README.md), [op_contract](../op_contract/README.md) and [quickcache](../quickcache/README.md). No other package needs it.
