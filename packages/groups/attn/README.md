# quickgroup-attn

This group holds composable attention kernels for Apple GPUs (Metal 4.0 [NAX](../README.md#the-groups) and Metal 3.2 SIMD). Attention lets a model weigh earlier tokens when it computes the next one.

## When to use it

Use it to study or to test these attention methods. The runtime does not call them yet, and the group has no public Zig module. Only the tests in this repository import it.

In your own program, call `attention` of `quicksilver.llm.Step`. It uses the kernels of [nax](../nax/README.md), [ops](../ops/README.md) and [llm](../llm/README.md).

## Functions

The BF16 dispatchers are in [src/bf16.zig](src/bf16.zig) and the INT8 dispatchers are in [src/int8.zig](src/int8.zig). Each one checks shapes and dtypes fail-closed and then records the kernels.

| Function | File | What it is for |
| --- | --- | --- |
| `denseNaxSdpaPass` | [src/bf16.zig](src/bf16.zig) | Dense BF16 NAX scaled dot-product attention (single-pass or multi-pass). |
| `laneAttnSdpaD256` | [src/bf16.zig](src/bf16.zig) | Split-KV lane attention (`D=256`) for speculative token trees sharing a prefix. |
| `qkvPackedAttn` | [src/bf16.zig](src/bf16.zig) | Packed-page 4-bit and 8-bit affine quantized KV attention (`D=128, 256`). |
| `sparseBlockBatchB10Attn` | [src/bf16.zig](src/bf16.zig) | Batched BF16 sparse+dense block attention (`b_cap <= 10`, contiguous history KV) + split-KV merge. |
| `sparseBlockBatchB5StridedAttn` | [src/bf16.zig](src/bf16.zig) | Batched BF16 sparse+dense block attention (`b_cap <= 5`, strided history KV fallback) + split-KV merge. |
| `pmlSplitMergeD256` | [src/bf16.zig](src/bf16.zig) | Interleaved `(pacc, pml)` online-softmax split-KV merge (`D=256`). |
| `denseNax256Q8SdpaPass` | [src/int8.zig](src/int8.zig) | Dense 256-Q8 NAX SDPA (`INT8` Q/K with per-block scales, `BF16` V, `WM in {2, 4}`). |
| `int8BlockQuant` | [src/int8.zig](src/int8.zig) | Symmetric per-block INT8 activation quantization (`q1_d128`, `k32_d128_mean`, `q64_d256`, `q32_d256`, `k32_d256_mean`). |
| `int8VprepD128` | [src/int8.zig](src/int8.zig) | Per-channel INT8 V-prep quantization (`D=128`). |
| `flashInt8D128` | [src/int8.zig](src/int8.zig) | General Flash-INT8 attention (`D=128`, `BF16` or `FP16` output). |

[src/graphs.zig](src/graphs.zig) defines the 26 KGDAG graphs (24 attention graphs plus the 2 relocated Qwen4 KV/QSA shims), composed from `.qkh.hpp` cores and hooks under [kernels/](kernels/). Three standalone Metal speed-exception kernels remain in [msl.zig](msl.zig) while tracked in #1590. [src/shared.zig](src/shared.zig) provides exact CPU references that the tests compare against.

## Errors and limits

| Error | What to do |
| --- | --- |
| `UnsupportedOperation` | The GPU lacks NAX (where required), or there is no kernel for this head size, tile config, or bit width. The `*_ENTRIES` lists in [src/bf16.zig](src/bf16.zig) and [src/int8.zig](src/int8.zig) list supported variants. |
| `InvalidShape`, `InvalidDType` | A tensor has an invalid shape, stride, extent, or dtype. The validation helpers and comments above each dispatcher document the exact constraints. |

## Test and dependents

Run `zig build quickgroup-attn-test -Dprecompile-metal=false` in the repository root. It needs no GPU. `zig build gpu-test -Dprecompile-metal=false` runs the GPU kernels (with NAX kernels exercised on NAX-capable hardware).

It depends on [fusion](../fusion/README.md), [common](../common/README.md), and the Quicksilver runtime (`attn -> fusion -> common`, acyclic). [NOTICE](NOTICE) names the upstream projects that adapted kernels come from.
