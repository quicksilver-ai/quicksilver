# Quicksilver design history: the first MLX alternative design (2026-12-14)

**Status:** history page for quicksilver-ai/quicksilver main, checked against dad826d5 on 2026-12-21. We checked the owner table against b1cdfb51 and the autorelease rule's later changes against 53140231. On 2026-12-22 we checked design rule 6 against 2bf2b0f2, and the HIP and kernel rows of "What changed after 2bf2b0f2" against 275fca6e. It records the design as of commit [2bf2b0f2](https://github.com/quicksilver-ai/quicksilver/commit/2bf2b0f245aca0b9360aa24b2119a8b31ac2a2a1) (2026-12-14). It does not describe current state. "We" is the Quicksilver engineering team that wrote the original design.

## Where current state lives

This history page keeps the original reasons for the design. Do not use it as a reference for the code today. These pages and files own the current facts.

| Topic | Owner |
|---|---|
| Runtime layers, backend plugins, the C ABI, build targets | [ARCHITECTURE.md](ARCHITECTURE.md) |
| The exported `mlx_*` symbol set | `packages/quickmlx/src/exports.zig` and the two local exports in `packages/quickmlx/src/c_abi.zig`, checked by `scripts/check-mlx-abi.sh` |
| Kernel groups, the kernel registry and kernel gaps | [KERNEL-GROUPS.md](KERNEL-GROUPS.md) |
| Metal milestones and GPU test evidence | [METAL-EPIC.md](METAL-EPIC.md) |
| The original speed targets and baselines (December 2026) | [METAL-MIGRATION-HISTORY.md](METAL-MIGRATION-HISTORY.md) |
| Metal submission, replay and arena reuse rules | [METAL-DESIGN.md](METAL-DESIGN.md) |
| Metal API scope after the Qwen4 port | [METAL-API.md](METAL-API.md) |
| The Qwen4 port and its fallback policy | [QWEN4-PORT.md](QWEN4-PORT.md) |
| CUDA, HIP, ROCm and RDNA work | [ENGINE-WORKFLOWS.md](ENGINE-WORKFLOWS.md) and the epics it links |
| Environment variables | [ENVIRONMENT.md](ENVIRONMENT.md) |

Earlier versions of this page had status, baseline and gap sections. The owners above now hold those facts.

## Summary

At 2bf2b0f2, Quicksilver was a Zig GPU compute runtime for large language model (LLM) inference. We designed it as a drop-in alternative to MLX. MLX built a computation graph and allocated scratch buffers on every decode step, which cost CPU time in high-batch serving. Quicksilver encoded GPU dispatches directly. It used static scratch arenas and a command list that it recorded once and replayed.

At 2bf2b0f2 the design had two public namespaces. `quicksilver.mlx` copied the `mlx-c` C ABI so that existing engines could swap libraries. `quicksilver.ext` added the features MLX lacks. A hardware abstraction layer (HAL) separated engine code from vendor runtimes. Apple Metal was the only working backend. CUDA, HIP and direct AMD HSA backends were stubs.

## 1. Why build an MLX alternative

MLX is an array framework for machine learning research on Apple Silicon. Its lazy engine records operations into a directed acyclic graph (DAG), sorts the nodes, allocates buffers from a dynamic cache and submits command buffers on demand. That design suits research code where tensor shapes change often.

LLM serving repeats the same layer stack thousands of times per second at steady batch sizes. We served Qwen4-35B-A3B on an 80-core Apple M5 Ultra with 512 GB of unified memory. Custom Metal kernels from the `turbonax` kernel library and the `qwen4_hint8` model plugin did almost all decode compute. MLX graph construction and buffer allocation still cost large CPU time at batch size 64 (`B=64`).

We first patched MLX. A C++ `PrecompiledGraph` patch to `mlx` and `mlx-c` inside `mlx-serve` (the external MLX serving application; pull request 1785 in `ddalcu/mlx-serve`) skipped the graph rebuild. That patch's measured speeds became the targets in [METAL-MIGRATION-HISTORY.md](METAL-MIGRATION-HISTORY.md). Those numbers are local receipts, not in this repository, measured on 2026-12-14 on that M5 Ultra. A private fork of `mlx` and `mlx-c` had three costs:

- Every MLX release forced a rebase of private C++ hooks against `metal-cpp` internals.
- Deployments had to ship a custom `mlx-serve` binary instead of stock `mlx-serve`.
- MLX still controlled weight buffers, command-buffer splits and memory caching. That limited our control of 1-million-token key-value (KV) pools and of non-Apple GPUs.

We designed Quicksilver to remove the cause. It gave an `mlx-c`-compatible runtime (`quicksilver.mlx` and `libquicksilver.dylib`) plus serving extensions (`quicksilver.ext`). A model plugin could use Quicksilver inside stock `mlx-serve` or run without `mlx-serve`. The plan was to keep pull request 1785 open until Quicksilver matched its speed and its bit-for-bit outputs. GitHub records that the pull request closed on 2026-12-16 without a merge.

## 2. Architecture at 2bf2b0f2

The design had four layers, a pluggable HAL and two public namespaces.

![Quicksilver four-layer portable GPU architecture](diagrams/01_architecture.png)

*Diagram 01 (historical, 2026-12-14). It shows the design at 2bf2b0f2. Its counts come from that commit. The diagram says 56 `mlx_*` symbols; the library exported 55.*

### Public namespaces

The split kept compatibility code apart from new features. An engine written for `mlx-c` could switch to `quicksilver.mlx` without new model math. It could also link `libquicksilver.dylib` built with `zig build lib -Dexport-mlx-abi=true`. `quicksilver.ext` (`src/ext/root.zig`) was a Zig namespace. It re-exported `Arena`, `ReplayGraph`, `Event`, `WrapCache`, `BackendKind`, `KernelBundle` and `PipelineCache`. It also re-exported the fused ops in `src/ops.zig`, such as `embedTakeTile` and the row-invariant `q4G64Gemm`. The C library exported a smaller set of `qs_ext_*` functions: backend init and shutdown, the last error, arena handles and graph handles. A C caller could create a graph and count its commands, but could not record or replay it.

### Layer 1: hardware abstraction layer (`src/backend/`)

This layer ran on the host CPU. One `VTable` (`src/backend/backend.zig`) mapped device, buffer, kernel compile, event and command-encoding calls onto four backends. The `VTable` also had three optional graph hooks (`graphInstantiate`, `graphLaunch`, `graphRelease`). No backend filled them in.

| Backend | Target hardware | Planned native runtime | State at 2bf2b0f2 |
|---|---|---|---|
| Apple Metal (`metal.zig`, `src/c/qs_metal.{h,m}`) | Apple Silicon with unified memory | Public `Metal.framework`; the CPU replayed a flat command list into one compute encoder | Working |
| NVIDIA CUDA (`cuda.zig`) | NVIDIA RTX, Hopper, Blackwell | `libcuda` Driver API, NVRTC, `CUgraph` | Stub: every call that can fail returned `UnsupportedOperation`; the encoder setters, barrier and launch were no-ops |
| Direct AMD HSA (`rdna_hsa.zig`) | AMD RDNA and CDNA over `/dev/kfd` | A ring of AQL packets (dispatch packets for an AMD GPU queue) and `HSACO` code objects that LLVM builds, with no ROCm user-space stack | Stub |
| AMD ROCm / HIP (`hip.zig`) | ROCm servers (CDNA MI300X and RDNA) | `libamdhip64`, hipRTC, `hipGraph_t` | Stub |

The direct HSA backend was for AMD GPUs without the ROCm user-space stack. The HIP backend kept existing ROCm servers in scope.

### Layer 2: core runtime (`src/types.zig`, `src/device.zig`, `src/buffer.zig`, `src/arena.zig`, `src/encoder.zig`)

This layer ran on the host CPU. It did not allocate heap memory during steady-state decode. Its types were `Tensor`, `Buffer`, `Arena`, `WrapCache` and `Encoder`. The "Core runtime and replay types" block under [Engineering details](#engineering-details) describes each one.

### Layer 3: kernel compile and replay (`src/device.zig`, `src/custom_kernel.zig`, `src/replay.zig`)

This layer ran on the host CPU. `PipelineCache` cached compiled kernels, `custom_kernel` ran kernel bodies written for MLX, and `ReplayGraph` recorded dispatches for replay. The same details block describes them.

### Layer 4: GPU kernels (`src/metal/qs_ops.metal`, `src/ops.zig`)

This layer ran on the GPU. `src/metal/qs_ops.metal` held 22 kernels, and `src/ops.zig` had 18 typed Zig wrappers. They covered embedding gather with row tiling, RMSNorm, BF16 (bfloat16) matrix multiply (GEMM), and a row-invariant 4-bit GEMM with group size 64 (Q4-G64). They also covered strided slice copy, two-input concat, elementwise ops, fills, casts, sigmoid, tiling, strided copy, and causal or full grouped-query attention (GQA). We wrote these kernels to replace the stock MLX ops that the plugin still called in decode (see "Stock MLX ops left in decode" below).

## 3. Design rules

Six rules shaped the design.

1. Direct encoding plus `ReplayGraph` removed the per-step graph build. On Metal, `ReplayGraph` looped over its command list on the CPU and encoded into the caller's encoder. Through the graph hooks, the plan mapped the same list to `CUgraph` on CUDA and `hipGraph_t` on HIP. On direct HSA it would use a pre-built AQL ring.
2. Static scratch arenas removed per-step allocation. Layer activations lived in an `Arena`, so every layer reused the same GPU pages without allocator locks.
3. Writable wraps and read-only inline data took separate paths. `wrapTensor` always gave a writable `MTLBuffer`. `wrapReadOnlyInline` bound read-only metadata of 1 to 4,096 bytes through `setBytes`, which avoided faults on guard pages next to small heap allocations.
4. Deterministic math prevented decode drift. The reductions in `qs_ops.metal` used FP32 accumulation, a fixed loop order and no floating-point atomics. GEMM kernels reduced with `simd_shuffle_xor`, and RMSNorm and attention used `simd_sum`. `qs_q4_g64_gemm_bf16` gave the same row result at every batch size.
5. GPU timeline events allowed step-by-step adoption. Stock `mlx-serve` gave plugins an `MTLSharedEvent` through `HostGpu.event_metal`. `Event.fromExternal` wrapped that handle, so MLX and Quicksilver work could wait on each other on the GPU without a CPU stall.
6. Kernels would read hardware facts from `DeviceInfo` instead of hard-coding them. At 2bf2b0f2 only the Metal backend built a `DeviceInfo`, with a `warp_size` of 32. The direct HSA stub's comments planned 32 on RDNA and 64 on CDNA. The HIP stub's comments said CDNA uses 64 and RDNA supports both 32 and 64. `DeviceInfo` also reported `has_unified_memory` and `matrix_accel`. `matrix_accel` was one of `none`, `apple_simdgroup`, `apple_nax`, `nvidia_wmma`, `amd_wmma` or `amd_mfma`.

## 4. Decode flow

The steps below trace one decode round. The diagram uses the same step numbers.

![Quicksilver step-by-step decode execution and ReplayGraph flow](diagrams/02_execution_flow.png)

*Diagram 02 (historical, 2026-12-14). This PNG shows the 2bf2b0f2 design. Commit 5b6ec437 later edited `02_execution_flow.svg` to show the record-only capture in step 3, but did not render a new PNG. The SVG source therefore shows the later step 3. In the PNG, step 6 says `arena.reset()` runs every round; the design reset only on a shape change (step 6 below). "GPU test queued" was the state on 2026-12-14.*

1. The engine bound inputs on the CPU. Weights and KV pools stayed in `Buffer` objects or `WrapCache` entries. Small read-only inputs of 1 to 4,096 bytes bound inline through `wrapReadOnlyInline`.
2. The engine opened one command buffer with `ctx.beginCommandBuffer(true)`. If earlier MLX work was still running, `cb.waitSharedEvent(ev, v)` ordered the GPU work without a CPU wait. The engine then opened one compute encoder with `cb.beginCompute()`.
3. On the first step for a `(batch_size, query_len, context_bucket)` shape, the engine called `enc.attachRecorder(&graph)`. It then ran the layer loop once against fixed `Arena` offsets. Each dispatch compiled any missing shader into `PipelineCache`, encoded onto `enc` and appended its `DispatchCmd` to `graph`. Commit 5b6ec437 later replaced this record-while-encoding step with a record-only encoder.
4. On later steps with the same shape, the engine skipped the layer loop and the `Arena` allocations. `graph.replay(&enc, patch_tensors)` patched the input and output slots and encoded every kernel onto the same `Arena` offsets.
5. The engine closed the encoder with `enc.end()`. It could encode `cb.signalSharedEvent(ev, v + 1)`. It submitted with `cb.commitAsync()` for overlap or `cb.commitAndWait()` to wait.
6. On unified memory, the host read token IDs or logits through `tensor.hostSlice(...)`. A plugin in stock `mlx-serve` returned a zero-copy array through `mlx_array_new_data_managed_payload`. Discrete GPUs would use `Buffer.copyToHost`. The engine called `arena.reset()` only when it switched to a shape with a different scratch layout.

At 2bf2b0f2, `arena.reset()` only set the bump offset to 0. It did not wait for GPU work that still used the arena. [METAL-DESIGN.md](METAL-DESIGN.md) owns the current reuse rule.

## 5. The plan at 2bf2b0f2

The design targeted Apple Silicon Macs with unified memory and Zig 0.17.1. Intel Macs did not qualify, because they have no unified Apple GPU. The Neural Accelerator (NAX) path targeted Apple M5 GPUs. CUDA and AMD hardware were later targets.

The plan had four phases:

1. Phase 1: the core runtime, the HAL, the `mlx-c`-compatible layer and the base kernels.
2. Phase 2: move the DFlash2 speculative drafter onto Quicksilver.
3. Phase 3: move the Qwen4 trunk decode onto Quicksilver inside stock `mlx-serve`.
4. Phase 4: prefill, C, Swift and Python bindings, and working CUDA, direct HSA and HIP backends.

[METAL-EPIC.md](METAL-EPIC.md) and [ENGINE-WORKFLOWS.md](ENGINE-WORKFLOWS.md) own the roadmap now.

## Engineering details

<details>
<summary>Stock MLX ops left in decode (Qwen4-35B-A3B, 2026-12-14)</summary>

We audited the `qwen4_hint8` plugin and the `turbonax` library. Both are outside this repository. Their custom Metal kernels already ran almost all decode compute. A few stock MLX ops were left:

- The DFlash2 drafter still called embedding gather, RMSNorm, BF16 matrix multiply, Q4-G64 quantized matrix multiply and one 3D strided slice copy.
- Batched trunk decode (`B=2` to `B=64`) still called `mlx_take_axis` and `mlx_tile` once each. One `qs_embed_take_bf16` dispatch (`ops.embedTakeTile`) was written to replace both.
- Single-stream trunk decode (`B=1`) also called a two-input concat and a dense attention fallback for contexts under 2,048 tokens.

[QWEN4-PORT.md](QWEN4-PORT.md) owns the current port.

</details>

<details>
<summary>Core runtime and replay types at 2bf2b0f2</summary>

Layer 2, the core runtime:

- `Tensor` was a view: a buffer handle, a byte offset, an optional host pointer, a `DType` and up to 8 dimensions. Views such as `reshape` copied no bytes.
- `Buffer` had three memory domains: `unified_shared`, `device_local` and `host_pinned`. On unified memory, `copyFromHost` and `copyToHost` were plain `memcpy` calls. Discrete GPUs would use stream copies.
- `Arena` owned one GPU buffer and gave out 256-byte-aligned scratch tensors from a bump pointer (`allocTensor`, `mark`, `restore`, `reset`).
- `WrapCache` wrapped external unified-memory allocations, such as memory-mapped weight files or MLX arrays, as 16 KB page-aligned GPU buffers. The design said discrete GPUs would copy weights into `device_local` buffers. No weight loader existed at that commit.
- `Encoder` bound arguments and dispatched kernels. It returned a Zig error for a buffer slot index of 31 or higher, because Metal allows 31 slots. It also returned an error when inline bytes were 0 or more than 4,096, or when a grid dimension was 0.

Layer 3, kernel compile and replay:

- `PipelineCache` compiled `KernelBundle` sources into a thread-safe map. The map key was a Wyhash of the backend, kernel language, source, function name and math mode. On macOS, `qs_metal.m` picked Metal 4.1 on macOS 27, Metal 4.0 on macOS 26, Metal 3.2 on macOS 15 and Metal 3.1 otherwise.
- `custom_kernel` wrapped kernel bodies in MLX-compatible Metal Shading Language (MSL) headers. `dispatchWithInit` copied the MLX `set_init_value` pre-fill. Kernel bodies from `turbonax` and `qwen4_hint8` could run without changes.
- `ReplayGraph` stored a flat array of `DispatchCmd` records: pipeline, buffer slots, inline constants, shared memory sizes and patchable input and output slots. `enc.attachRecorder(&graph)` recorded each dispatch while the encoder also ran it. `graph.replay()` later encoded the same list with no heap allocation.

</details>

<details>
<summary>Metal shim rules at 2bf2b0f2 (`src/c/qs_metal.h`, `src/c/qs_metal.m`)</summary>

1. C functions that create objects, release objects or touch command buffers wrapped their bodies in `@autoreleasepool`, so that worker threads did not leak Metal objects. Getters and hot encoder calls did not, to avoid a cost per dispatch. Later change: every Zig call into the shim now goes through `objc_pool.Caller` (`packages/quickdevice/src/objc_pool.zig`), which owns the Zig-to-C pool boundary ([METAL-EPIC.md](METAL-EPIC.md#metal-safety-rules-in-the-code-today)), and hot verified zero-autorelease shim functions omit inner `@autoreleasepool` blocks unconditionally.
2. Every C shim function had hidden visibility (`QS_HIDDEN`), so that a plugin library could not collide with the host binary. There were 34 such functions at 2bf2b0f2.
3. Quicksilver created a GPU device only when a caller created a `Device` or `Context`. Unit tests therefore ran without a GPU.
4. `qs_metal.m` set `supports_nax` when the Metal language version was 4.0 or later (macOS 26) and the device supported `MTLGPUFamilyApple9`. Later change: NAX now needs macOS 26.2 and a GPU architecture generation of 17 or higher. The generation must be 18 or higher when the architecture name ends in `p`, the suffix for phone GPUs. `packages/quickdevice/src/capability.zig` owns that rule.

</details>

<details>
<summary>What changed after 2bf2b0f2</summary>

These changes make parts of this page out of date. Each row names the page or file that owns the topic now.

| Topic at 2bf2b0f2 | Change | Owner now |
|---|---|---|
| `src/metal/qs_ops.metal` and its 22 kernels | The kernels moved into kernel groups in five commits. The last, 04748813, moved the last 19 kernels and deleted the file | [KERNEL-GROUPS.md](KERNEL-GROUPS.md) |
| The core in `src/` | The core moved to `packages/quicksilver-core/` with the same layout. The paths with `src/` on this page are those of 2bf2b0f2 | [ARCHITECTURE.md](ARCHITECTURE.md) |
| `VTable` graph hooks | Commit 71214e71 removed them | [ARCHITECTURE.md](ARCHITECTURE.md), `packages/quicksilver-core/backend/backend.zig` |
| `rdna_hsa.zig` | Commit 66cfb12e renamed it `rdna4_hsa.zig` for RDNA 4 | [RDNA-COMPAT-EPIC.md](RDNA-COMPAT-EPIC.md) |
| hipRTC in the HIP plan | `packages/quicksilver-core/backend/hip.zig` now refuses run-time source compile | `packages/quicksilver-core/backend/hip.zig`; the track is [HIP-COMPAT-EPIC.md](HIP-COMPAT-EPIC.md) |
| CUDA stub | Later commits added part of the CUDA backend | [CUDA-BACKEND-EPIC.md](CUDA-BACKEND-EPIC.md) |
| Record while encoding (decode step 3) | Commit 5b6ec437 changed capture to a record-only encoder | [METAL-DESIGN.md](METAL-DESIGN.md) |
| The `mlx_*` export set | The set grew | `packages/quickmlx/src/exports.zig`, the two local exports in `packages/quickmlx/src/c_abi.zig`, `scripts/check-mlx-abi.sh` |
| Swift and Python bindings | Added in `bindings/swift/` and `bindings/python/` | [ARCHITECTURE.md](ARCHITECTURE.md) |

</details>

---

## Terms

| Term | Meaning |
|---|---|
| AQL packet | A dispatch packet that the host writes to an AMD GPU queue through HSA. |
| Arena | One GPU memory block that gives out scratch space from a bump pointer. |
| DAG | Directed acyclic graph of pending tensor operations in a lazy framework such as MLX. |
| DFlash2 | The speculative drafter model that proposes candidate tokens for Qwen4 to verify. |
| HSACO | An AMD GPU code object that LLVM builds for RDNA or CDNA. |
| MSL | Metal Shading Language, Apple's C++-based GPU language. |
| NAX | The Neural Accelerator matrix units in Apple M5 GPUs, used through Metal 4 `MetalPerformancePrimitives`. |
| `ReplayGraph` | A recorded list of GPU dispatches with patchable input and output slots, replayed without heap allocation. |

## Sources

- This repository at commit 2bf2b0f2: https://github.com/quicksilver-ai/quicksilver/commit/2bf2b0f245aca0b9360aa24b2119a8b31ac2a2a1
- The `qwen4_hint8` model plugin and the `turbonax` kernel library: not in this repository.
- Pull request 1785 in `ddalcu/mlx-serve`: not in this repository.
- The M5 Ultra baseline runs of 2026-12-14: local receipts, not in this repository.
