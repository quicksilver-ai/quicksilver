# Quicksilver Metal migration plan (history)

**Status:** history page for quicksilver-ai/quicksilver main, checked against e0e1752c on 2026-12-22. "We" is the Quicksilver maintainers. We checked the GEMV, GEMM and ULP rows against f3ce14e3 on 2026-12-22. This is the original migration plan, not the current state. The plan was written in `docs/EPIC.md` on 2026-12-14. It moved into `docs/METAL-EPIC.md` on 2026-12-15 and was edited there until 2026-12-20. This page keeps that plan lightly edited. The edits replace arrows, em-dashes and repository names, remove wrong current-state claims and keep the qualification caveats.

This page owns no live rule. The [Metal epic](METAL-EPIC.md) owns the current outcome, the promotion gates and the status. Read this page for the reasons behind the design and for the record of the original phase gates.

Read the plan with these notes and the terms table at the end:

- The plan names types such as `QsDevice`, `QsQueue`, `QsArena`, `QsEncoder`, `QsWrapCache` and `QsCustomKernel`. These were planned names, and the Metal runtime does not use them. The C shim declares free functions in [qs_metal.h](../packages/quicksilver-core/c/qs_metal.h), for example `qs_device_default`, `qs_queue_create` and `qs_cmdbuf_begin`. The Zig types are `Encoder` and `CommandBuffer` ([encoder.zig](../packages/quicksilver-core/encoder.zig)), `Arena` ([arena.zig](../packages/quicksilver-core/arena.zig)), `Buffer` and `WrapCache` ([buffer.zig](../packages/quicksilver-core/buffer.zig)) and `Pipeline` ([device.zig](../packages/quicksilver-core/device.zig)). Custom kernels use the `quickmlx.custom_kernel` module (`KernelDesc` and `dispatch`, [custom_kernel.zig](../packages/quickmlx/src/custom_kernel.zig)). The file, kernel and wrapper names in the plan are planned names too. For the files today, see [ARCHITECTURE.md](ARCHITECTURE.md) and [KERNEL-GROUPS.md](KERNEL-GROUPS.md).
- All throughput, latency and GPU utilization numbers on this page are local receipts from an Apple M5 Ultra (512 GB) host. They are not in this repository, and the plan does not record their commit. This plan gives 99.5 percent GPU utilization for the patched stack, and an [earlier design draft](https://github.com/quicksilver-ai/quicksilver/blob/2bf2b0f2/docs/DESIGN.md) (2bf2b0f2:docs/DESIGN.md) gave 99.04 percent (`xctrace`) for the same patch. Neither receipt is here, so this repository cannot confirm either number.
- Paths such as `abi/host.zig`, `ple_gpu_gather.zig` and `glm53f_gpu_warm.m` are in the external plugin repository and the `mlx-serve` checkout, not in this repository.
- The guardrail below keeps [mlx-serve PR 1785](https://github.com/ddalcu/mlx-serve/pull/1785) open. That pull request was closed without a merge on 2026-12-16 (UTC).
- The device gates on this page were qualification targets, not passes. [Issue 239](https://github.com/quicksilver-ai/quicksilver/issues/239) lists the GPU tests behind those claims as tests that can pass when the code is wrong (rows C32, C33, C35 and C45). Commits [51b08a47](https://github.com/quicksilver-ai/quicksilver/commit/51b08a47), [17c0b9e9](https://github.com/quicksilver-ai/quicksilver/commit/17c0b9e9) and [71d85b26](https://github.com/quicksilver-ai/quicksilver/commit/71d85b26) (2026-12-17) withdrew the plan's device claims as gate evidence.

---

## Original migration plan for Quicksilver (`quicksilver-ai/quicksilver`): direct Apple Metal compute runtime

Historical: the plan's standing guardrail was to keep mlx-serve PR 1785 open throughout Phases 1 to 3. It would retire PR 1785 only once Phase 3 (`Quicksilver` 40-layer trunk decode + DFlash2) passed the parity, repeat determinism (`identical=yes`), and matched or beat the PR 1785 live throughput gates on an Apple Silicon GPU qualification host running 100% stock, unpatched `mlx-serve`. These gates were qualification targets and unverified on a device.

---

## 1. Mission & Strategic Context

During our Qwen4-35B-A3B HINT4L / HINT8 optimization campaign on an Apple M5 Ultra (512 GB), we already replaced >99% of decode compute FLOPs with custom Apple Silicon NAX / Metal kernels (`turbonax` + `qwen4_hint8`), pushing `B=64` Website decode to **5,049 tok/s**, Hard TUI to **3,140 tok/s**, and solo `B=1` to **427 tok/s** at **99.5% GPU utilization**.

The **only** remaining reason we needed a C++ patch in `mlx` / `mlx-c` (mlx-serve PR 1785) was to bypass MLX's eager graph-builder, `allocator::malloc` churn, and per-op CPU dispatch overhead (`~8–14 ms/round`) when re-issuing our own custom Metal kernels.

**Decision**: Rather than maintaining a fork of `ml-explore/mlx` or waiting on upstream review, we will build **`Quicksilver`** (`quicksilver-ai/quicksilver`), a standalone, zero-bloat **Zig + Public Apple `<Metal/Metal.h>` GPU compute runtime** engineered from first principles for Apple Silicon LLM inference.

### Architecture: Before vs. After

```mermaid
flowchart LR
  subgraph Before["Before (Patched MLX Stack, mlx-serve PR 1785)"]
    MS1["Patched mlx-serve (PR 1785)"] --> Q4_1["qwen4_hint8 plugin"]
    Q4_1 --> TNX1["turbonax (MSL via mlx_fast_metal_kernel)"]
    Q4_1 --> MLX1["Patched mlx + mlx-c (PrecompiledGraph)"]
    TNX1 --> MLX1
    MLX1 --> MTL1["Apple Metal GPU"]
  end

  subgraph After["After (Stock mlx-serve + Project Quicksilver)"]
    MS2["100% Stock Unpatched mlx-serve<br/>(HTTP/SSE, Tokenizer, Scheduler, Sampler)"] --> Q4_2["qwen4_hint8 plugin"]
    Q4_2 --> TNX2["turbonax (exact same .metal kernels)"]
    Q4_2 --> QS["Quicksilver (quicksilver-ai/quicksilver)<br/>Zig + Public Metal/Foundation<br/>Zero-Graph Direct Encoder + Static Arenas + PSO Cache"]
    TNX2 --> QS
    QS --> MTL2["Apple Metal GPU (Metal 4.0 / NAX / MPP)"]
  end
```

### Why `Quicksilver` Beats MLX for Serving
| Dimension | Stock MLX (`mlx` + `mlx-c`) | `Quicksilver` (planned) |
|---|---|---|
| **Graph Construction** | Builds C++ DAG nodes + topological sort + eval schedule every step (`8–14 ms/rd` CPU at `B=64`) | **Zero graph overhead**: direct `MTLComputeCommandEncoder` dispatch (`< 0.15 ms/rd` CPU) |
| **Memory Allocation** | Per-op `allocator::malloc` / free + buffer cache hashing | **Static `QsArena` bump/ring scratch buffers** + zero-malloc steady-state decode |
| **Command Buffer Batching** | Heuristics split CBs on op-count thresholds | **1 continuous `MTLCommandBuffer`** per decode round (explicit memory barriers only when required) |
| **Kernel Compilation** | Lazy JIT on first shape hit (causes cold spikes) | **Explicit ahead-of-time PSO pre-warm + Metal 4.0 / NAX + `MTLBinaryArchive` cache** |
| **MLX Dependency** | Tight C++ ABI coupling (`mlx-c` + `mlx` forks) | **Zero MLX dependency in core**; optional zero-copy `mlx_bridge` + `MTLSharedEvent` handoff |
| **TurboNAX Compatibility** | Via `mlx_fast_metal_kernel` | **100% verbatim MSL compatibility** via `QsCustomKernel` (zero kernel duplication/fork drift) |

---

## 2. Source-Reading Technical Foundation (From Codebase Scout)

Every ABI requirement below is a source-reading observation against the external plugin repository, `mlx-serve` and `turbonax` codebases:

1. **Metal 4.0 / NAX (`MetalPerformancePrimitives`) Support**:
   - `MTLCompileOptions.languageVersion` dynamically selects Metal 4.1 (`macOS 27+`), Metal 4.0 (`macOS 26+`, required for `<metal_tensor>` & `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`), or Metal 3.2 (`macOS 15+`).
2. **Zero-Copy `mlx_array <-> MTLBuffer` & Zero-Stall `MTLSharedEvent` Seam**:
   - **MLX to Quicksilver**: Unified memory pointer via `mlx_array_data_<T>` (`mlx_c.mlx_array_data_int8` for HINT8/HINT4L weights, `mlx_serve.mlx` `HALF_ACCESSORS` for `bf16`/`f16`), 16 KB page-aligned via `[dev newBufferWithBytesNoCopy:base length:len options:MTLResourceStorageModeShared deallocator:nil]` + byte offset, cached per weight tensor. Small metadata (`<= 4096 B`) uses `[enc setBytes:ptr length:nbytes atIndex:slot]` directly (zero allocation, immune to non-page-aligned small heap buffers).
   - **Quicksilver to MLX**: Shown in the plugin's `ple_gpu_gather.zig:164-171` via `mlx_array_new_data_managed_payload` + `CFBridgingRetain`/`CFBridgingRelease`.
   - **Zero-CPU-Stall GPU Sync**: the plugin SDK's `abi/host.zig:127-135` (`HostGpu.{event_metal, wait, signal}`, used in the plugin's `glm53f_gpu_warm.m:145-149`) already exposes MLX's `id<MTLSharedEvent>` on **100% stock unpatched `mlx-serve`**, enabling `[cb encodeWaitForEvent:ev value:v]` and `[cb encodeSignalEvent:ev value:v+1]` with zero CPU stall.
3. **Verbatim TurboNAX MSL Reuse (`QsCustomKernel`)**:
   - Reproduces MLX's exact `CustomKernel` MSL prelude (`typedef bfloat bfloat16_t;`, `typedef half float16_t;`, `Limits<T>`, `elem_to_loc`, `MLX_MTL_PRAGMA_UNROLL`) and signature generator (`header` + `template <...>` + `[[kernel]] void ...` + `<in>_shape`/`<in>_strides`/`<in>_ndim` `setBytes` + auto-detected Metal attributes).

---

## 3. Phased Execution Plan & Acceptance Criteria

### Phase 1: Standalone Quicksilver core runtime
**Goal**: Build, unit-test, and GPU-verify the standalone Zig + Objective-C Metal compute library.

- **Deliverables**:
  - Repository `quicksilver-ai/quicksilver`, clean Zig `0.17.1` package (`build.zig`, `build.zig.zon`, `README.md`, `docs/EPIC.md`).
  - **C/Obj-C Public Metal Shim** (`src/c/qs_metal.h`, `src/c/qs_metal.m`):
    - `QsDevice` (lazy `MTLCreateSystemDefaultDevice`, device info: arch/max buffer/recommended working set, Metal 4.0/4.1 language version auto-detect).
    - `QsQueue` (dedicated `MTLCommandQueue`, `commandBufferWithUnretainedReferences`).
    - `QsLibraryCache` / `QsPipeline` (compile MSL with math mode + language version, thread-safe hash map keyed by source hash + fn name, optional `MTLBinaryArchive` disk cache).
    - `QsBuffer` & `QsArena` (native `MTLResourceStorageModeShared` buffers, 16 KB page-aligned wrap for external pointers, bump-pointer scratch arena with `reset()` / `mark()` / `restore()`).
    - `QsWrapCache` (thread-safe `(page_base, page_len)` to `id<MTLBuffer>` no-copy cache for MLX weight tensors + `setBytes` fast path for `<= 4096 B`).
    - `QsCommandBuffer` / `QsEncoder` (`begin`, `waitSharedEvent`, `setPipeline`, `setBuffer`, `setBytes`, `setThreadgroupMemoryLength`, `memoryBarrier`, `dispatchThreadgroups`, `dispatchThreads`, `signalSharedEvent`, `commitAsync`, `commitAndWait`, GPU start/end timestamps).
  - **Zig High-Level API** (`src/root.zig`, `src/types.zig`, `src/device.zig`, `src/arena.zig`, `src/buffer.zig`, `src/encoder.zig`, `src/custom_kernel.zig`, `src/ops.zig`, `src/mlx_bridge.zig` [never landed]):
    - `Tensor` descriptor (`buf`, `byte_offset`, `shape[8]`, `strides[8]`, `ndim`, `dtype`, `inline_data` for `<= 4096 B`). Zero-copy view ops (`reshape`, `sliceContiguous`, `subview`).
    - `CustomKernel` (100% MLX `metal_kernel` MSL compatibility: prelude + header + template instantiation + `shape`/`strides`/`ndim` + Metal attribute auto-scan + PSO caching).
  - **Foundation MSL Ops** (`src/metal/qs_prelude.h` [replaced by `packages/mlx_stock_metal/jit/utils_preamble.metal` in #1060], `src/metal/qs_ops.metal` [deleted; its kernels are now the `quickgroup-ops` package, see [KERNEL-GROUPS.md](KERNEL-GROUPS.md)]):
    - `qs_embed_take` (bf16/f16/f32 gather `[V, H]` by `ids [M]`)
    - `qs_embed_take_tile` (fused gather + replicate `hc_count` streams `[M, H] -> [M, hc*H]` for Qwen4 Seg 0)
    - `qs_rms_norm` (FP32 accumulation RMSNorm bf16/f16/f32)
    - `qs_bf16_gemm` (small-M/small-N BF16×BF16^T tiled simdgroup/NAX GEMV+GEMM for DFlash2 conv/selector projections)
    - `qs_q4_g64_gemm` (deterministic affine Q4-G64 GEMV for `M<=16` + tiled GEMM for `M>16`)
    - `qs_strided_slice_copy` (`[B, Q, H] -> [B, E_d, H]` draft-row extractor)
    - `qs_concat_axis` (2-input axis concatenation for PLE `conv_cat` & dense KV)
    - `qs_elemwise` (`add`, `mul`, `silu`, `fill`, `copy_strided`)
    - `qs_dense_sdpa` (deterministic causal/tree dense GQA SDPA for short-context `< 2048` QSA)
  - **Verification Gate (Apple Silicon GPU host)**:
    - Headless `zig build test` (all CPU/metadata/signature-gen/arena tests pass without GPU).
    - GPU `zig build gpu-test` target: compiles and executes both the foundation ops and a real NAX `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) kernel under Metal 4.0, comparing outputs and repeated determinism (`identical=yes`). This was a qualification target, not a pass. The plan claimed bit-exact outputs (0 ULP). The 2026-12-17 commits for issue 239 (listed at the top of this page) withdrew the device claims as gate evidence. Commit [51b08a47](https://github.com/quicksilver-ai/quicksilver/commit/51b08a47) notes that the max-error oracles lack a NaN guard.

---

### Phase 2: Direct-Metal DFlash2 drafter
**Switch**: `MLX_SERVE_QWEN4_QUICKSILVER_DF2=1`.
**Goal**: Eliminate 100% of MLX compute calls from DFlash2 (`B=1` solo AND `B=2..64` batched + context append), running the entire draft step in **1 single `MTLCommandBuffer`**.

- **Stock MLX Ops Replaced (Complete Inventory)**:
  1. `mlx_take_axis` (embed lookup) becomes `qs.ops.embedTake`
  2. `mlx_fast_rms_norm` (layer/final/hidden norm) becomes `qs.ops.rmsNorm`
  3. `mlx_matmul` (BF16 `conv.kernel_projection` `[M,2048]×[512,2048]^T`, `selector.hidden_projection` `[M,2048]×[256,2048]^T`) becomes `qs.ops.bf16Gemm`
  4. `mlx_quantized_matmul` (`DFLASH2_BITS=4` Q4-G64 `fc`, `kv_proj`, `qkv_proj`, `o_proj`, `gate_up_proj`, `mlp_down`) becomes `turbonax` `q4_gemv.metal` (`M<=16`) + `qs.ops.q4G64Gemm` (`M>16`)
  5. Strided 3D draft-row slice `[B, 1:1+E_d, 2048]` becomes `qs.ops.stridedSliceCopy`
  - The existing custom Metal kernels (`dyn_conv_v2`, `dyn_conv_finish_rmsnorm_v2`, `qkv_norm_rope[_batch]`, `attn_{sp,part,pool,merge}`, `swiglu`, `tnx_q2_g64_nax*` + `rerank`, `greedy_select[_fork]_batch`, `gather_taps5`, `ring_write_batch`) dispatch verbatim via `qs.CustomKernel` inside the **same `QsEncoder`**.
  - Contiguous slices (`kv_buf`, LM head chunking) become **0-LOC byte-offset subviews**.
- **Acceptance Gate (Apple Silicon GPU host)**:
  - `gpu-test` DFlash2 parity target (`B=1` & `B=64`), unverified on a device: candidate tokens compared with the MLX reference.
  - CPU submission time `< 0.05 ms` per draft round (vs `~1.8–4.0 ms` in stock MLX).
  - Zero regression on live `B=1` and `B=64` decode.

---

### Phase 3: Direct-Metal 40-layer trunk decode
**Switch**: `MLX_SERVE_QWEN4_QUICKSILVER=1`.
**Goal**: Eliminate 100% of MLX compute calls from the entire 40-layer Qwen4-35B-A3B decode forward pass (`B=1` solo AND `B=2..64` batched), running **all 40 layers + final mixer + LM head in 1 continuous `MTLCommandBuffer`** on **100% stock unpatched `mlx-serve`**.

- **Remaining Stock MLX Compute Ops Across All 40 Layers (Complete Inventory)**:
  - **Batched `B=2..64`** (with `GROUP_KV_POOL=1`, `BPG_INPLACE_GDN=1`, `EPI11_INPLACE=1`, `QSA_SCORE_POOLED=1`, `PLE_GPU_GATHER=1`, `MOE_H4L_REGDIRECT=1`, `HC_SMALLM_NAX=1`):
    - **ONLY 1 fused compute op** across all 40 layers: Seg 0 `mlx_take_axis` + `mlx_tile` becomes `qs.ops.embedTakeTile`.
    - The custom Metal kernels (HC, PLE, GDN, MoE HINT4L RegDirect, QSA, Q2+HINT8 LM Head) execute verbatim via `qs.CustomKernel` over `QsArena` scratch buffers.
  - **Solo `B=1`**:
    - Seg 0 `embed_take_tile`, PLE `conv_cat` (`qs.ops.concatAxis`), and dense `< 2048` QSA fallback (`qs.ops.denseSdpa` or `qsaGatherSdpaTreeExact`).
    - The solo custom Metal kernels execute verbatim via `qs.CustomKernel`.
- **Async CPU/GPU Overlap**:
  - Uses `HostGpu.event_metal` (`MTLSharedEvent`) on stock `mlx-serve` for zero-CPU-stall boundary handoff with tokenizer/sampler, and preserves our pipelined round `N` and round `N+1` overlap (drafting/verifying in 1 continuous CB with zero CPU drain bubbles).
- **Acceptance Gate (Apple Silicon GPU host, 100% Stock Unpatched `mlx-serve`)**:
  - Logit comparison target on 257-token & 8,192-token prompt dumps (`identical=yes` across repeats), a qualification target unverified on a device.
  - Greedy decode `text_sha256` comparison target vs PR 1785 across `p01/p14/p21`, `simple_web`, Hard TUI, and Website, a qualification target unverified on a device.
  - **Live Speed Parity / Win on Stock `mlx-serve`**:
    - `B=64` Website: **`>= 5,049 tok/s`**
    - `B=64` Hard TUI: **`>= 3,140 tok/s`**
    - `B=1` Solo Decode: **`>= 427 tok/s`**
    - GPU Utilization: **`>= 99.5%`** (targeting elimination of even the remaining `0.48 ms` PR 1785 final idle gap).
  - **Adversarial Code Audit**: Read-only audit rounds to `CLEAN` (zero P0/P1/P2 findings).
  - **Milestone**: Only AFTER all gates pass on the Apple Silicon GPU qualification host do we close/retire mlx-serve PR 1785.

---

### Phase 4: Direct-Metal prefill and native tensor ownership
**Goal**: Migrate Qwen4 chunked prefill (1K to 1M context) and weight/KV/state buffer ownership directly onto `Quicksilver`, removing the last MLX compute dependency from `qwen4_hint8`.

- **Scope**:
  - Migrate prefill HC (`hcNormWriteDownSiluQuantRfPrefill` / `hcUpMixPrefill`), GDN chunked recurrence (`gdnPrefill*`), MoE prefill NAX (`moePrefill*`), QSA prefill (`qsaScorePrefill` / `qsaGatherSdpaPrefill` / dense causal FlashAttention NAX), and PLE prefill onto `Quicksilver`.
  - Own persistent weight tensors (`mmap` safetensors to 16 KB page-aligned zero-copy `QsBuffer`), KV pools (`GROUP_KV_POOL`), GDN conv/state pools, and DFlash2 ring pools directly in `Quicksilver` (no MLX buffer cache fragmentation at `512K–1M` context).
  - Keep a tiny 1-tensor zero-copy `mlx_array_new_data_managed_payload` adapter ONLY at the `mlx-serve` plugin ABI boundary (returning logits/token IDs to stock `mlx-serve`'s sampler).
- **Acceptance Gate (Apple Silicon GPU host)**:
  - Full 1K to 1M prefill sweep target: matches or beats PR 1785 (`>= 20,409 tok/s` @ `16K`, `>= 12,764 tok/s` @ `1M`) with equal or lower peak memory (`<= 170.1 GB` @ `1M`), logits match, and `identical=yes` repeat determinism. This was a qualification target, unverified on a device.

---

## 4. Risk Register

The risk register moved to [Metal safety rules in the code today](METAL-EPIC.md#metal-safety-rules-in-the-code-today), with each mitigation checked against the code.

## Terms

| Term | Meaning |
|---|---|
| B | The number of concurrent client requests. |
| tok/s | Tokens per second: tokens processed (prompt tokens for prefill, generated tokens for decode) divided by elapsed time. |
| DFlash2 | The speculative drafter model that proposes candidate tokens for Qwen4 to verify. |
| NAX | The Neural Accelerator matrix units of Apple M5 GPUs, used through Metal 4 ([ARCHITECTURE.md](ARCHITECTURE.md#terms)). |
| MSL | Metal Shading Language, the language of the Metal kernels. |
| BF16 | Brain floating point: a 16-bit float with the same 8-bit exponent as FP32. |
| GEMV, GEMM | General matrix-vector multiply, and general matrix-matrix multiply ([KERNEL-GROUPS.md](KERNEL-GROUPS.md#terms)). |
| ULP | Unit in the last place. 0 ULP means identical bits ([ARCHITECTURE.md](ARCHITECTURE.md#terms)). |
| HINT4L, HINT8 | Hadamard-rotated block codecs for quantized weights, `hint4l_g16_h256` and `hint8_h256` ([hint.zig](../packages/quickformats/src/codecs/hint.zig)). HINT4L uses 4.5 bits per weight ([bit_alloc.zig](../packages/quickquant/src/bit_alloc.zig)). |
| Website | The B=64 decode workload that the plan targets at 5,049 tok/s or more. The earlier design draft ([2bf2b0f2:docs/DESIGN.md](https://github.com/quicksilver-ai/quicksilver/blob/2bf2b0f2/docs/DESIGN.md)) describes it as web-app code generation. |
| Hard TUI | A second B=64 decode workload in the same benchmark set. The plan does not describe it further. |
| Seg 0 | The first segment of the Qwen4 decode pass: the embedding lookup and its tiling. |
| HC | Hyper-Connection, a Qwen4 layer block that runs on `hc_count` replicated streams. The plan does not expand the name. The earlier design draft ([2bf2b0f2:docs/DESIGN.md](https://github.com/quicksilver-ai/quicksilver/blob/2bf2b0f2/docs/DESIGN.md)) expands it in its op inventory. |
| PLE | Per-Layer Embedding, a Qwen4 layer block with a GPU gather and a `conv_cat` concatenation. The plan does not expand the name. The earlier design draft ([2bf2b0f2:docs/DESIGN.md](https://github.com/quicksilver-ai/quicksilver/blob/2bf2b0f2/docs/DESIGN.md)) expands it in its op inventory. |
| GDN | Gated DeltaNet, a linear-attention recurrent layer in Qwen4. |
| QSA | Query-Sparse Attention, an attention layer in Qwen4. |
| PSO | Pipeline state object: a compiled GPU compute pipeline (`MTLComputePipelineState` on Metal). |
| MPP | `MetalPerformancePrimitives`, the Metal 4 library that reaches the NAX matrix units. |
| E_d | The number of draft rows that the strided slice copies out of each batch row ([ops.zig](../packages/quickgroup-ops-host/src/ops.zig), `stridedSliceCopyBf16`). |
