# quickgroup-llm-host

This package holds the Zig code that runs the kernels of the group [llm](../quickgroup-llm/README.md): the most likely token, the results of several experts, the recurrent state and the pages of the cache.

The code is apart from the kernels because it needs the [catalog](../quickgroup-catalog/README.md), and the catalog needs the kernels. It also needs [quickgroup-ops-host](../quickgroup-ops-host/README.md), the kernel group [elem](../quickgroup-elem/README.md), [op_contract](../op_contract/README.md), [quickcache](../quickcache/README.md) and the Quicksilver runtime.

## When to use it

Most programs use [quickllm](../quickllm/README.md), which calls this package. To call one operation directly, import the module `quickgroup_llm_host`.

## Files

| File | What it does |
| --- | --- |
| [src/llm.zig](src/llm.zig) | The fused operations of a model step, for example `greedyArgmax`. |
| [src/kv.zig](src/kv.zig) | The operations on cache pages. Only `quickllm.kv_pool.KvPool` calls them. |

## Install with qpk

Add `quickgroup-llm-host` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs.

## Limits

On CUDA and AMD, the operations return `UnsupportedOperation`. `fusedGateUp` has a CUDA kernel, [src/fused_gate_up.cu](src/fused_gate_up.cu), but it cannot run yet. See [quickcuda](../backends/quickcuda/README.md).

## Test

Run `zig build test -Dprecompile-metal=false` in this folder. It needs no GPU. In the repository root, `zig build gpu-test` runs the operations.
