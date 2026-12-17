# Native LLM interface v1

Status: normative interface specification for the [native LLM interface epic](https://github.com/quicksilver-ai/quicksilver/issues/111), plan item L1.1 ([issue 197](https://github.com/quicksilver-ai/quicksilver/issues/197)). Reconciled with `main` at commit `17b2d29` on 2026-12-16. It replaces the unmerged design draft `docs/specs/2026-12-16-native-llm-v1.md` from the closed design pull request 121.

## Summary

`qs.llm` is the Zig interface that model engines use to build prefill and decode passes from shared GPU operations. An engine writes ordinary Zig functions that call a small set of operations on a `Step`. A `Step` records those operations into one command buffer and submits them once. The `Step` owns completion; `wait` blocks until completion and returns timing. The same engine source must run on the three target backends: Apple Metal, NVIDIA CUDA and AMD RDNA (HIP/ROCm and direct RDNA 4 HSA). This document gives each operation one backend-neutral contract: shapes, dtypes, layout, accumulation, rounding, tie-breaking and errors. It also fixes the memory model, the lifetime rules and the extension rules. Part of v1 exists on `main` today: the `Step` type and thirteen operations on Metal, plus RMSNorm and gated activation on CUDA. The "Implementation status" section lists what v1 requires and is still missing.

## Boundary

Engine authors describe the model with ordinary Zig functions. The engine owns the layer sequence, configuration, weight names, model loading, tokenization, routing policy and sampling. `packages/quickengine` already owns the host contract for slots, prefill, decode, verification and borrowed logits. A standalone engine can use the same operations without Quickengine.

`qs.llm` (`src/llm.zig`) is a thin wrapper over `qs.ext.llm` (`src/ext/llm.zig`) and `qs.ops` (`src/ops.zig`). A `Step` borrows a `Context` (one device, one stream and one pipeline cache, `src/root.zig`) and a scratch `Arena` (a bump allocator over one device buffer, `src/arena.zig`). The step manages the encoder, temporary tensors and command submission. The backend allocates device buffers, compiles kernels and executes them. The engine or loader owns weight mapping, upload and the open-time fit check. Quickpack selects the device recipe and exports settings before the process starts. The interface adds no second scheduler, model registry, graph language or backend ABI. Existing MLX-C callers keep their ABI, and both paths use the same validated kernels.

Two topics live in other epics to keep this document a single interface contract:

- Weight format detection, codecs and decode kernels belong to the [quickformats epic](https://github.com/quicksilver-ai/quicksilver/issues/177).
- Model-family packages, their migration and their parity and performance gates belong to the [model-family epic](https://github.com/quicksilver-ai/quicksilver/issues/124).

## What an engine author writes

A feed-forward block is one function. It runs unchanged during prefill and decode, with dense or packed projections. Only the batch and the state that the engine supplies change between the two phases.

```zig
fn feedForward(step: *qs.llm.Step, x: qs.Tensor, w: FeedForward) !qs.Tensor {
    const h = try step.rmsNorm(x, w.norm, w.epsilon);
    const pair = try step.linear(h, w.gate_up);
    const hidden = try step.gated(pair, .silu);
    return step.add(x, try step.linear(hidden, w.down));
}
```

The Metal test "native llm: feed-forward prefill and decode match direct dispatch" in `src/gpu_tests.zig` runs this block with 4 rows and with 1 row. It checks that the output bits and the dispatch count equal direct calls to `ops` and `ext.llm`.

A dense decoder block composes attention, residual addition and `feedForward`. A mixture-of-experts (MoE) model replaces `feedForward` with `topK`, `groupedLinear`, `gated` and `combine`. The model controls shared experts and the order of residuals. Neither function needs a device switch.

## Tensors, dtypes and numerics

These rules apply to every operation unless its row in an operation table says otherwise.

### Tensor views

A `qs.Tensor` (`src/types.zig`) is a non-owning view. It holds a backend buffer handle, a byte offset, a dtype, up to 8 dimensions and per-dimension strides. The handle field keeps the name `mtl_buf` for historical reasons; it holds the buffer handle of any backend. Shapes are `i32`, strides are `i64` and count elements, and the byte offset counts bytes. Copying a `Tensor` copies the view only.

`Step` operations require dense inputs: every dimension is positive and the view is row-contiguous. A row-contiguous view has packed strides with stride 1 on non-unit dimensions; any dimension of size 1 may have any stride. One exception exists: `attention` reads a key and value prefix that keeps the strides of the full cache capacity. A tensor can also be an inline host constant of 4096 bytes or less (`Tensor.initInline`). `KV` rejects inline key or value tensors, `recurrent` rejects an inline `state`, and CUDA kernels reject inline inputs and outputs.

### Dtypes and conversion

BF16 (bfloat16) is the activation dtype of v1. F32 is used for normalization and gather tables, routing weights, recurrent state and cast results. INT32 holds token IDs, expert IDs and positions. UINT32 holds packed 4-bit weight codes. FP16 compute is missing on every backend; only byte-copy operations such as `ops.copyStrided` and `ops.concatAxis` accept FP16.

No operation converts a dtype implicitly. An engine converts with `cast`. Each operation reads BF16 into F32, computes and accumulates in F32, and rounds once when it writes a BF16 result. F32 to BF16 conversion rounds to nearest even and keeps NaN quiet; `types.f32ToBf16` is the host reference. Floating-point results do not saturate: a value beyond the BF16 range becomes infinity. BF16 to F32 conversion is exact.

### Index rule

`gather` and `groupedLinear` read integer IDs on the device, so the host cannot check them without a readback. IDs in `[0, V)` select that row, where V is the size of the indexed axis. A negative ID in `[-V, 0)` selects row `ID + V`. Any other ID selects row 0. The Metal kernels implement this rule (`qs_embed_take_bf16` in `src/metal/qs_ops.metal`, `qs_read_idx` in `src/metal/qs_elem_ops.metal`). Every backend must produce the same result, and engines must not depend on the out-of-range case. NaN ordering in `topK` and `greedyArgmax` is not specified in v1.

### Reduction order and math order

Every kernel reduces in a fixed order and uses no floating-point atomics. The same inputs on the same backend, device and math order must give the same bits. `MathOrder` (`src/types.zig`) selects that order. `fast_lossless` is the default and uses Quicksilver's own fixed order. `mlx` matches MLX reduction order for parity checks. Across backends, results must agree with the CPU reference within a per-operation tolerance. The CPU reference module that defines those tolerances is missing (see "Implementation status"). The CUDA tests compare against an F64 host oracle; `fusedGateUp` allows an absolute error of 1e-6 plus a relative error of 0.00392.

The contract names no SIMD-group width, threadgroup memory size, matrix tile or alignment fast path. Those are implementation choices of a backend.

## Operation contracts

The `Step` methods below form the v1 vocabulary. The `Op` enum in `src/llm.zig` names them for preflight. In the tables, `...` means any number of leading dimensions, which the output keeps.

Each `Step` method first checks that its first input is dense and that the backend supports the operation for that input's dtype. A failed backend check returns `UnsupportedOperation`. Dtype checks on the remaining inputs return `InvalidDType`. The "Rejects" column lists the checks that follow.

### Table access, projection, normalization and activation

| Operation | Inputs | Output | Numerics | Rejects |
| --- | --- | --- | --- | --- |
| `gather(table, ids)` | `table [V, H]` BF16 or F32. `ids` INT32, any shape up to 7 dimensions. | `ids.shape + [H]`, dtype of `table`. | Exact row copy. Index rule applies. | `table` not 2-D: `InvalidShape`. `ids` not INT32: `InvalidDType`. |
| `linear(x, w)` | `x [..., K]` BF16, or `[K]`. `w` is a weight descriptor (see "Weights"). | `[..., N]` BF16. | F32 accumulation, one rounding. | K mismatch or bad descriptor: `InvalidShape`. Wrong weight dtype: `InvalidDType`. |
| `rmsNorm(x, weight, eps)` | `x [..., H]` BF16 or F32. Optional `weight [H]` of the same dtype. `eps` finite and not negative. | Shape and dtype of `x`. | `y = x * rsqrt(mean(x^2) + eps) * weight`. F32 accumulation. For BF16 under `mlx` order, `x * rsqrt(...)` rounds to BF16 before the weight multiply (`src/rms_reference.zig`). | Bad `eps` or weight length: `InvalidShape`. Weight dtype differs: `InvalidDType`. |
| `gated(pair, activation)` | `pair [..., 2I]` BF16. The first I values are the gate, the last I the value. | `[..., I]` BF16. | `silu`: `g * sigmoid(g)`, and 0 when `g < -80`. `gelu`: tanh approximation with the gate clamped to [-20, 20] inside the cubic and the tanh argument clamped to [-15, 15]. Result times the value, one rounding. | Odd last dimension: `InvalidShape`. |
| `add(a, b)` | `a`, `b` BF16, same shape. | Shape of `a`, BF16. | F32 sum, one rounding. No broadcasting. | Shapes or dtypes differ: `InvalidShape` or `InvalidDType`. |
| `cast(x, dtype)` | `x` BF16 or F32. Target BF16 or F32. | Shape of `x`, target dtype. | Conversion rules above. The same dtype returns `x` without a dispatch. | Other target dtype: `InvalidDType`. |

### Position, cache and attention

A `KV` is a caller-owned pair of `[B, HKV, Cap, D]` BF16 tensors and a `u32` length `len`.

| Operation | Inputs | Output | Numerics | Rejects |
| --- | --- | --- | --- | --- |
| `rope(x, cfg)` | `x` BF16 as `[S, D]`, `[H, S, D]` or `[B, H, S, D]`. `cfg`: `dims` (even, at most D), `offset`, `traditional`, `base`, `scale`. | Shape and dtype of `x`. | Row s uses position `(offset + s) * scale` and frequency `base^(-2i/dims)`. `traditional` rotates adjacent pairs; otherwise the two halves of the rotated span rotate together. Dimensions at or past `dims` pass through. | Bad `dims`, `base` not finite and positive, `scale` not finite: `InvalidShape`. |
| `appendKV(cache, k, v)` | `cache`: a `KV` with valid length `len`. `k`, `v [B, HKV, S_new, D]` BF16. | A new `KV` value with `len + S_new`. | Exact copy into positions `[len, len + S_new)`. | `S_new > Cap - len`, overlap of `k` or `v` with the cache, `key` overlapping `value`: `InvalidShape`. |
| `attention(q, cache, cfg)` | `q [B, HQ, SQ, D]` BF16, D at most 256, HQ a multiple of HKV. `cfg`: `scale`, `causal`. | Shape of `q`, BF16. | Reads the first `len` cache positions only. Query head h uses KV head `h / (HQ / HKV)`. Causal: query row i sees keys `[0, len - SQ + i]`. F32 softmax accumulation. | `len` 0, `SQ > len` when causal, `scale` not finite: `InvalidShape`. |

`appendKV` does not change the caller's `KV`. The caller publishes the returned length only after the step completes. `attention` reads state and never appends.

### Routing, experts and recurrent state

| Operation | Inputs | Output | Numerics | Rejects |
| --- | --- | --- | --- | --- |
| `topK(logits, bias, cfg)` | `logits [M, E]` BF16, E at most 512. Optional `bias` F32 with at least E elements. `cfg`: `top_k` 1 to 16, `use_sigmoid`, `renorm`, `route_scale`. | `Routes`, a pair of `ids [M, top_k]` INT32 and `weights [M, top_k]` F32. | Score is softmax (default) or sigmoid. Selection uses score plus bias; the weight uses the score alone. Ties go to the lowest expert index. `renorm` divides by the sum of selected weights; then the weight is multiplied by `route_scale`. | Bad sizes: `InvalidShape`. |
| `groupedLinear(x, bank, ids)` | `x [T, K]` (shared by all routes) or `[T, R, K]` BF16. `ids [T, R]` INT32 expert IDs. `bank`: a descriptor whose tensors carry a leading expert dimension E. | `[T, R, N]` BF16 in token-major route order. | Same as `linear` for each route. Index rule applies to `ids`. | Shape mismatch: `InvalidShape`. `ids` not INT32: `InvalidDType`. |
| `combine(x, weights)` | `x [T, R, N]` BF16. `weights [T, R]` F32. | `[T, N]` BF16. | Sums routes in increasing route order with F32 fused multiply-add, then rounds once. | Shape mismatch: `InvalidShape`. `weights` not F32: `InvalidDType`. |
| `recurrent(q, k, v, decay, beta, state)` | `q`, `k [B, H, DK]` BF16. `v [B, H, DV]` BF16. `decay`, `beta` F32 with at least B * H elements. `state [B, H, DV, DK]` F32 in device memory. | `[B, H, DV]` BF16. Updates `state` in place. | One gated delta-rule token step: `S = decay * S`, `delta = beta * (v - S k)`, `S = S + delta k^T`, output `S q`. | Inputs overlapping `state`, inline `state`: `InvalidShape`. |

### Extension operations

`fusedGateUp`, `quantLinear`, `dispatchGrouped`, `dispatchCombine`, `moeRouteTopK` and `gdnStep` back the `Step` methods `gated`, `linear`, `groupedLinear`, `combine`, `topK` and `recurrent`. The operations below exist on Metal but have no `Step` method yet. They keep their own contracts in `src/ext/llm.zig` until a reusable contract is validated.

| Operation | Contract summary |
| --- | --- |
| `rmsNormResidual` | `x_out = x + residual`, then `normed = rmsNorm(x_out)`. BF16. `x_out` may alias `x`. |
| `ropePagedKvAppend` | QK RMSNorm (optional), RoPE with per-token INT32 `positions`, and an in-place write to a paged cache through INT32 `slot_mapping`. A negative slot skips the write. D at most 256. |
| `pagedGqaAttention` | `q [B, SQ, HQ, D]` over paged caches `[pages, page_size, HKV, D]` with INT32 `block_tables` and `seq_lens`. Supports causal masking, a sliding window and a logit softcap. Note the `[B, SQ, HQ, D]` layout, which differs from `attention`. |
| `greedyArgmax` | `logits [..., V]` BF16 or F32 to INT32 ids and F32 values per row. Ties go to the lowest index. |

`ext.llm.moeRouteTopK` also has a softmax variant that writes BF16 weights, for MLX parity. `topK` always writes F32 weights.

A linear over a vocabulary weight produces logits; v1 has no separate head operator. A model composes latent-attention projections, n-gram indices and attention block selection itself. Recurrent state keeps explicit ownership and rewind rules even while its update stays an extension.

### Planned operation: view

`view(x, shape)` must return a reshape or slice that needs no copy, and fail otherwise. It is missing from `qs.llm` today. The tensor methods `Tensor.reshape`, `Tensor.tryReshapeView` and `Tensor.sliceDim0` already make zero-copy views.

## Weights

The weight descriptor is the only way a weight enters an operation. An operation never names a packing scheme. In v1 the descriptor is `qs.llm.Weight`, an alias of `ext.llm.QuantWeight`, with three formats:

| Format | `weight` | `scales`, `biases` | Meaning |
| --- | --- | --- | --- |
| `bf16_nt` | BF16 `[N, K]` | none | `y = x W^T` |
| `bf16_nn` | BF16 `[K, N]` | none | `y = x W` |
| `q4_g64_affine` | UINT32 `[N, K/8]`, eight 4-bit codes per word, low bits first | BF16 `[N, K/64]` each | Each value is `scale * code + bias` for its group of 64 along K. K must be a multiple of 64. |

`outputWidth(w, k)` validates a descriptor against the input width without reading weight bytes or opening a device, and returns N.

This descriptor is temporary. The [quickformats epic](https://github.com/quicksilver-ai/quicksilver/issues/177) supplies validated per-tensor and per-expert format descriptors that operators in this specification consume. A new weight encoding extends the descriptor, not the operation list.

## Memory model

The rules in this section are v1 requirements. "Implementation status" lists what `main` implements today.

The 2026-12-16 decision makes unified-memory hosts the first v1 target. Unified memory means the CPU and GPU share one physical memory, as on Apple Silicon.

1. On unified memory, kernels read weights in place from the memory-mapped checkpoint. `src/weights.zig` maps safetensors files and `WrapCache` wraps the pages without a copy on Metal.
2. On a discrete GPU, the loader uploads each weight once at model open through a staging buffer. This is a load path, not streaming. A discrete-GPU staging upload is missing today.
3. At model open, the loader sums persistent weight bytes and fails with a diagnostic before the engine allocates state when the weights do not fit. The diagnostic names the required bytes and the available budget, such as `DeviceInfo.recommended_working_set_bytes`. The fit check is missing today.
4. Kernels receive weights only through buffer handles bound at each dispatch of a step. No kernel and no engine keeps a raw device address across tokens. A `Tensor` carries a handle and an offset, and the `Encoder` binds it per dispatch. `ReplayGraph` (`src/replay.zig`) replaces patchable slots, marked by `Tensor.patch_id` and `Tensor.patch_rel_offset`, at replay. No check enforces this rule and no test rebinds a weight between steps.

Rule 4 keeps a seam for weight streaming. Streaming itself is not in v1; the [memory streaming issue](https://github.com/quicksilver-ai/quicksilver/issues/195) tracks it.

## Lifetime and execution

The rules in this section are v1 requirements. "Implementation status" lists what `main` implements today.

1. At model open, the engine validates each required operation, dtype, layout, maximum shape, state mode and math order against the selected backend. Preflight returns the first unsupported combination with its layer and operation before any persistent cache is reserved. A model can choose a supported decomposition instead.
2. The caller owns immutable weights and the per-sequence KV or recurrent state. One step can process a batch of sequence views. A sequence view carries slot identity, positions and valid lengths. Operations reject stale slots, invalid page ownership, overlapping writes and out-of-bounds positions. Sequence views are missing today.
3. Each operation records work on the step's current encoder. The returned tensor borrows step storage. Scratch comes from the caller's `Arena`, whose capacity the engine sets at setup. Weights and intermediate values stay on the device. Steady-state operations do not allocate from the host heap.
4. One submission gives one completion handle. Inputs, temporaries and referenced state must stay alive until completion. Only an explicit readback or a dependency needs a wait. Retained logits must outlive the step and follow Quickengine's borrowed-view contract when exported. Retained logits are missing today.
5. Discarding an unsubmitted step leaves sequence state intact. An engine publishes new lengths only after successful completion. After a failed in-place update, the engine invalidates the affected slots unless a checkpoint restores them. Cancellation drains submitted work before reuse. Rewinding recurrent state needs a snapshot or a recomputation.

### The Step today

`Step.begin(ctx, arena)` opens one command buffer and one compute encoder on the context's stream and records an arena mark. It rejects an arena from another backend with `UnsupportedOperation`. The step then moves through these phases:

| Phase | Entered by | Allowed calls |
| --- | --- | --- |
| recording | `begin` | operations, `submit`, `deinit` |
| submitted | `submit` succeeds | `wait`, `deinit` |
| complete | `wait` succeeds | `deinit` |
| failed | a dispatch, `submit` or `wait` error | `deinit` |
| closed | `deinit` | none |

A check made in `src/llm.zig`, including `ArenaOutOfMemory`, returns before anything is recorded and leaves the step in recording. A check made later, inside the `ops` or `ext.llm` function, moves the step to failed. Examples are an odd `rope` dimension count, an attention head size above 256 and more than 512 experts in `topK`. `deinit` waits for submitted work, releases the command buffer and rewinds the arena to the mark. Every tensor the step returned is invalid after `deinit`.

### Streams and readback

A `Context` owns one device, one stream and one pipeline cache. v1 has no API for more than one stream. A step that reads another step's output must be submitted after it on the same context. On unified memory, the engine reads results with `Tensor.hostSlice` after `wait`. On a discrete GPU, the arena lives in device memory, and the engine reads with an explicit copy such as `Buffer.copyToHost`. Context reuse, cancellation and teardown tests cover Metal only.

## Errors

Every operation returns the `Error` set from `src/types.zig`. The interface uses these members:

| Error | Meaning in this interface |
| --- | --- |
| `InvalidShape` | A shape, size, stride, overlap, range or parameter check failed. |
| `InvalidDType` | An input or output dtype is not allowed for the operation. |
| `UnsupportedOperation` | The backend has no kernel for this operation, dtype or math order, rejects the representation (inline host tensor, unsupported K/V stride pattern, in-place on CUDA `gated`), or the arena belongs to another backend. |
| `ArenaOutOfMemory` | The scratch arena has no room for the result. |
| `OutOfMemory` | A host allocation failed. |
| `EncoderBeginFailed` | An operation was called on a step that is not recording. |
| `CommandBufferCommitFailed` | `submit` was called twice, or the backend failed to submit. |
| `CommandBufferExecutionFailed` | `wait` was called on a step that was not submitted, or the GPU reported an execution error. |
| `BufferSlotOverflow` | A dispatch bound more buffer slots than the backend allows. |
| `PipelineCompileFailed`, `FunctionNotFound` | The backend could not compile or find a kernel. |
| `BackendUnavailable`, `DeviceInfoFailed` | The backend could not open the device. |

Today `qs.llm.firstUnsupported(backend, order, requirements)` returns the index of the first unsupported `Requirement` (an `Op` and its input tensor `DType`), or null. It does not check layout, maximum shape or state mode, and it returns no reason. v1 requires a structured preflight error that names the layer, operation, reason and backend; it is missing.

## Backend support matrix

The three target backends are Metal, CUDA and RDNA. Endpoint names are `metal`, `cuda`, `hip` and `rdna4` (the `rdna4_hsa` backend kind). This specification calls `hip` and `rdna4_hsa` together RDNA. RDNA covers the HIP/ROCm backend (`src/backend/hip.zig`) and the direct RDNA 4 HSA backend (`src/backend/rdna4_hsa.zig`). Vulkan is not a target. Each cell uses one of three states:

- **supported**: a kernel and its dispatch exist, and the backend's GPU test suite calls the tested dtype variants listed in the cell.
- **pending hardware**: a kernel and its dispatch exist, but no qualified test host runs them. `src/cuda_ops_test.zig` needs an NVIDIA GPU, and CI only compiles the RMSNorm source to PTX.
- **missing**: no kernel exists. The operation returns `UnsupportedOperation`.

| Operation | Metal | CUDA | RDNA (HIP, RDNA 4 HSA) |
| --- | --- | --- | --- |
| Backend core: device, stream, buffers, compile, launch | supported | pending hardware: CUDA driver and NVRTC on Linux and WSL | missing: VTable stubs |
| `gather` | supported: BF16 table tested; F32 untested | missing | missing |
| `rmsNorm` | supported: BF16 tested, both math orders; F32 untested | pending hardware: BF16, F32, `fast_lossless` only | missing |
| `linear` | supported: `bf16_nt` and `q4_g64_affine` through `Step`; `bf16_nn` through `ops.bf16GemmNn` | missing | missing |
| `gated` | supported: BF16 | pending hardware: BF16, at most 65535 rows, no in-place | missing |
| `add` | supported: BF16 | missing | missing |
| `cast` | supported: BF16 to F32; F32 to BF16 untested | missing | missing |
| `rope` | supported: BF16 | missing | missing |
| `appendKV`, `attention` | supported: BF16 | missing | missing |
| `topK` | supported: BF16 logits, F32 weights | missing | missing |
| `groupedLinear`, `combine` | supported: BF16 | missing | missing |
| `recurrent` | supported: BF16, F32 state | missing | missing |
| Extension operations | supported: BF16; `greedyArgmax` F32 logits untested, BF16-output router untested | missing | missing |
| `view` | missing | missing | missing |
| FP16 compute | missing | missing | missing |

Three details qualify the matrix. `ops.rope` accepts F32 on Metal, but `firstUnsupported` accepts only BF16 for `rope`. The pipeline cache keys on backend, kernel language, source, entry name and math mode (`src/device.zig`); layout is not part of the key. No test runs `Step` on CUDA. The CUDA tests call `ops.rmsNorm` and the `fusedSwiglu` and `fusedGeglu` wrappers of `ext.llm.fusedGateUp` directly.

Metal GPU tests run with `zig build gpu-test` on an Apple Silicon host. CI builds that test binary but does not run it. The CUDA operation tests run with `scripts/test-rtx-3090.sh` on an RTX 3090 host; the script rejects other cards. The CUDA backend owns further operations under the [CUDA execution backend epic](https://github.com/quicksilver-ai/quicksilver/issues/110).

## Extension and tuning rules

Engines compose operations first. A new public operation is justified when its meaning recurs across independent models. A new public operation is also justified when composition forces a measured copy, synchronization or materialization that backend fusion cannot remove. Each new public operation needs a CPU reference implementation, a shape and dtype contract, error cases and conformance tests. New weight encodings extend the weight descriptor. New hardware variants belong in recipes. A model-specific operation can remain private and compile through `KernelBundle` (`src/backend/backend.zig`).

A recipe is a device profile file in `recipes/` that quickpack matches to a host. A recipe may select a pinned implementation, a fusion, a tile geometry or a scratch schedule. It must not change weights, precision, masking, tie-breaking, math order or state behavior. The generic path stays available. A requested override that the device cannot honor fails with a diagnostic. The cache keys compiled choices by device, source identity, layout and math policy. The engine resolves environment and recipe settings outside token loops.

Today `recipes/` holds three device recipes: `m5-ultra-512.yaml`, `rdna4-gfx1201.yaml` and `rtx-3090.yaml`, beside the `adapters/` definitions. The quickpack runner exports recipe settings as `QPK_SETTING_<KEY>` variables. Only CUDA `rmsNorm` reads one: `QPK_SETTING_CUDA_RMS_THREADS` sets the block size by row width (`src/cuda/tuning.zig`). It reads and parses that variable on every dispatch, which breaks the last rule above. No Metal operation reads a recipe setting.

## Implementation status

This table maps each v1 requirement to its state on `main` and to the code.

| v1 requirement | State | Code and tests |
| --- | --- | --- |
| `Step` with `begin`, `submit`, `wait`, `deinit` and phase checks | Implemented | `src/llm.zig`; `src/gpu_tests.zig` ("native llm:" tests) |
| Thirteen `Step` operations listed above | Implemented on Metal | `src/llm.zig`, `src/ext/llm.zig`, `src/ops.zig` |
| Weight descriptor and `outputWidth` | Implemented, placeholder for the format library; `bf16_nn` tested through `ops.bf16GemmNn` only | `src/llm.zig`, `src/ext/llm.zig`; `src/tests.zig`; `src/gpu_tests.zig` |
| Preflight by operation and dtype | Partial: `firstUnsupported` | `src/llm.zig`; `src/tests.zig` |
| Structured preflight error with layer, operation, reason and backend | Missing | none |
| `view` operation | Missing | zero-copy tensor methods in `src/types.zig` |
| Per-token positions tensor on `rope` | Missing in `Step` | `ops.ropeDynamic` takes per-batch offsets; `ropePagedKvAppend` takes per-token positions |
| Paged KV state view in `Step` | Missing | `src/ext/kv_pool.zig` and the paged `ext.llm` operations exist |
| Sliding window and softcap in `Step.attention` | Missing | available in `pagedGqaAttention` |
| Sequence views with slot identity and stale-slot checks | Missing | `KV` checks capacity and overlap only |
| CPU reference module for every operation | Missing | `src/rms_reference.zig` covers one RMSNorm rounding step |
| `RecipeConfig` resolved once at setup | Missing | settings read from the environment in `src/ops.zig` |
| Weight handle binding enforcement and rebind test | Missing | binding in `src/encoder.zig`, patch slots in `src/replay.zig` |
| Open-time fit check with byte-count diagnostic | Missing | budget fields in `src/backend/backend.zig` |
| Discrete-GPU staging upload at load | Missing | `copyH2D` in `src/backend/cuda.zig` |
| Retained logits that outlive the step | Missing | `deinit` rewinds the arena |
| Minimal engine fixture | Missing | none |
| Same engine under generic and tuned recipes | Missing | none |
| Context reuse, cancellation and teardown tests | Partial: Metal only | `src/gpu_tests.zig` ("native llm:" tests) |
| CUDA kernels | RMSNorm and gated activation only | `src/cuda/rmsnorm.cu`, `src/cuda/fused_gate_up.cu`; `src/cuda_ops_test.zig` |
| RDNA kernels | Missing | `src/backend/hip.zig`, `src/backend/rdna4_hsa.zig` |

## Terms

| Term | Meaning |
| --- | --- |
| Arena | A bump allocator over one device buffer (`src/arena.zig`). A step allocates its results from it. |
| BF16 | bfloat16: 8 exponent bits and 7 mantissa bits. |
| Context | One device, one stream and one pipeline cache (`src/root.zig`). |
| Descriptor | A value that describes a weight's format and tensors without naming a kernel. |
| KV | Caller-owned key and value cache tensors and their published length. |
| Math order | The fixed reduction order: `fast_lossless` (default) or `mlx`. |
| Preflight | The check at model open that the backend supports every required operation. |
| Recipe | A device profile in `recipes/` that selects implementations and settings for a matched host. |
| Row-contiguous | A view whose elements are packed in row-major order. |
| Routes | The INT32 expert ids and F32 weights returned by `topK`. |
| Sequence view | The per-sequence slot, positions and valid lengths that one step processes. |
| Step | One recorded and submitted unit of GPU work (`qs.llm.Step`). |
| Unified memory | Memory that the CPU and GPU share, so weights need no upload. |
| Weight | `qs.llm.Weight`, an alias of `ext.llm.QuantWeight`: a format plus its tensors. |
