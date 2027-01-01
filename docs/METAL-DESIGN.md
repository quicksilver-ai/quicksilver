# Quicksilver Metal execution design

**Status:** proposal page (not implemented) for quicksilver-ai/quicksilver main, checked against dad826d5 on 2026-12-21. "We" is the Quicksilver maintainers. We checked the Inference state section and the KLD gloss against aab72e36 on 2026-12-22, and the replay batch conditions against 562671dd. We checked the KV graph refusal, `KvPool.replay` and the compaction sentence against 7b13f91a on 2026-12-23, and the `MemoryLedger` paragraph against a00864f4 on 2026-12-23.

This proposal refines the [decode flow](DESIGN.md#4-decode-flow) of the first design (commit 2bf2b0f2) for Apple Silicon. It would keep direct Zig encoding, the existing replay path and the existing MLX boundary. It would put lifetime and validation decisions in one submission layer, shared by eager execution and replay. No submission layer exists today. Each section below states the proposal and then names the nearest code that exists today.

See the [Qwen4 port](QWEN4-PORT.md) for the implementation map and the Metal-only fallback policy.

Today [CommandBuffer and Encoder](../packages/quicksilver-core/encoder.zig) call the backend only through the vtable of the stream that created them. A submission layer built on them would serve both the built-in Metal backend and the `libquickmetal.dylib` plugin. [ARCHITECTURE.md](ARCHITECTURE.md#backend-plugins) describes the vtable and the plugin rules.

## Terms

| Term | Meaning in this proposal |
|---|---|
| Submission slot | One entry in a stream's fixed ring. It would hold a command buffer, a scratch arena, a completion record and preallocated resource references. |
| Ticket | The value that a submission would return: stream, submission slot and slot generation. A slot generation counts the reuses of one submission slot. |
| Capture | Recording dispatches into a `ReplayGraph` through a record-only encoder. |
| Binding schema | The fixed list of buffer and byte bindings that a captured graph expects. |
| Patch ID | The index of a caller tensor that replaces a captured binding at replay time. |
| Legal mismatch | An input that passes validation but does not match the binding schema, for example a new shape bucket. |
| Wave | A group of dispatches with no conflicting memory access, so no barrier is needed between them. |
| Model generation | A counter that would change each time a model is loaded or reloaded. |
| Device epoch | A counter that would change each time a failed device context is recreated. |

## Submission and ownership

The proposal would give each stream a bounded ring of submission slots. A caller would reserve a free submission slot before encoding. If all submission slots are busy, the stream would return backpressure or wait for the oldest submission, by caller policy. A busy arena would never be reset on a shape change.

1. **Recording.** The submission layer would take strong references to the model generation, graph, pipelines, events, backing allocations and owners of wrapped host memory. It would freeze input ranges against host writes. The submission layer would use retained Metal references by default. It would allow the unretained path in [qs_metal.m](../packages/quicksilver-core/c/qs_metal.m) only when the submission slot owns every referenced object. It would abort an incomplete recording without a commit.
2. **Submitted.** The submission layer would end encoding and call [CommandBuffer.commitAsync](../packages/quicksilver-core/encoder.zig). A stream worker would take exclusive ownership of the command buffer and wait on it once. The caller would get a ticket. The submission layer would give ticket results their own reference count, so slot reuse cannot change an earlier result.
3. **Terminal.** The submission layer would publish success or the GPU error to all waiters. It would allow host reads only after successful completion and any required coherence operation. It would copy scratch outputs out before the submission slot is retired. It would release pins, and recycle the submission slot, only after confirmed completion. If a caller's wait times out, the submission layer would keep ownership unchanged.

**Code today:** [DoubleBufferedScheduler](../packages/quicksilver-core/ext/scheduler.zig) has a fixed pair of slots, and its `RoundTicket` is the nearest ticket. The MLX `ActiveStream` ([mlx.zig](../packages/quickmlx/src/mlx.zig)) has a fixed ring of in-flight command buffers (`INFLIGHT_RING_LEN`). `CommandBuffer.commitAsync` returns no ticket, and completion runs on the Metal completed-handler thread, not on a stream worker. The [Metal safety rules](METAL-EPIC.md#metal-safety-rules-in-the-code-today) say when the code uses unretained command buffers today.

## Memory limits and unload

The submission layer would charge live allocations once per device: persistent weights, state, scratch, exports and cached resources. It would cap both bytes and submission slots. Under pressure it would evict idle graphs and buffers, then retry the allocation once. On failure it would report the requested and available bytes. Unload would close admission, invalidate lookup entries and drain outstanding work before it destroys resources.

**Code today:** [MemPool.setBackpressure](../packages/quicksilver-core/pool.zig) applies hold-based backpressure against a memory limit for large cache misses. In [hold.zig](../packages/quicksilver-core/lifecycle/hold.zig), `HoldContext.closeOwner` closes the owner gate and waits until active owner sections exit. `HoldContext.waitForInflightHandlers` waits until every in-flight completion handler has finished. `Arena.reset` and `Arena.restore` ([arena.zig](../packages/quicksilver-core/arena.zig)) call `Hold.waitForReuse` first, so a busy arena is not reused.

One `MemoryLedger` per device ([device_facts.zig](../packages/quicksilver-core/device_facts.zig)) admits each buffer allocation before the backend call. It also admits each host wrap that no backing lease covers (`allocDomainWithHoldContext` and `wrapHostRange` in [buffer.zig](../packages/quicksilver-core/buffer.zig)). The ledger has two limits. The allocation ceiling is total memory minus an OS reserve (`effectiveAllocCeiling` in [profile.zig](../packages/quickdevice/src/profile.zig)). The wired-residency ceiling is at most the allocation ceiling. `qsrv` can only lower the allocation limit ([ENVIRONMENT.md](ENVIRONMENT.md)). When allocation headroom is too small for a cache miss, `MemPool` evicts idle slabs first. No eviction of idle graphs exists.

## Replay validity and ordering

Today, `Encoder.attachRecorder` captures into a [ReplayGraph](../packages/quicksilver-core/replay.zig) on a record-only encoder (`raw == null`). It rejects an encoder with both a graph and a live handle, which keeps the `live XOR recording` rule ([encoder.zig](../packages/quicksilver-core/encoder.zig)). The proposal would extend `ReplayGraph` with an immutable binding schema. The submission layer would publish a graph only after its capture completes cleanly.

The graph key would include these parts:

- the device epoch, the model generation and the pipeline generations;
- the math order, specialization, quantization and baked constants;
- the shapes or validated shape buckets and the layouts;
- the state pool generation and the speculative mode.

On a hash hit, the submission layer would compare the full descriptors. It would bind arena offsets relative to the acquired submission slot. It would limit a graph with absolute scratch addresses to its original arena.

Before it encodes a dispatch, the submission layer would validate each patch ID, device, dtype, shape, stride, alignment, access mode and byte range. It would use checked arithmetic, also for relative offsets. It would compare actual overlap against the captured alias groups, including external buffers. It would reject malformed inputs. For a legal mismatch, it would encode eagerly and capture again. It would never replay a partially submitted state update.

For ordering, the submission layer would run concurrent waves only after it proves independence across backing ranges, including scratch after compaction. Barriers would separate conflicting reads and writes. Across queues, each producer would use its own monotonic shared event. For a dependency that can fail, the submission layer would submit the consumer only after the producer succeeds, so a failed signal cannot block a queue.

**Code today:** callers capture once per `(B, Q, seq_bucket)`: the batch size, the tokens per request and a sequence-length bucket (header of [replay.zig](../packages/quicksilver-core/replay.zig)). `ReplayGraph` has no key, schema or generation field. `replay` and `replayWithMode` refuse a graph that holds a KV kernel (`ReplayGraph.isKvGraph`) with `UnsupportedOperation`. `KvPool.replay` replays those graphs with a fresh lease from the KV ledger ([KV ownership spec](specs/kv-ownership.md)). `bakeReplayBatch` builds a baked table. `replayWithMode` uses that table in one backend call, `encReplayBatch`. That hook is in the raw encoder vtable ([raw_encoder_vtable.zig](../packages/quicksilver-core/backend/raw_encoder_vtable.zig)), which no public module exports. Code outside the runtime can only ask `VTable.hasReplayBatch` whether a backend has it. `replayWithMode` uses the table when these conditions hold:

- the table is valid, the commands and bindings did not change since the bake, and the table was baked for the same backend vtable;
- the encoder is live, not recording, and its backend fills the `encReplayBatch` slot;
- every patch tensor has a buffer, and the patch count is within the limit that `replayWithMode` sets for this path;
- the build does not set `-Dverify-readonly-inputs`.

Otherwise `replayWithMode` encodes each command in a loop. For each command, that loop checks the pipeline vtable before it binds the pipeline. It checks the patch ID, the slot bounds and the inline byte length as it binds each argument. `replay` uses `BarrierMode.scheduled` by default, and `BarrierMode.every_cmd` is the conservative mode for unmodeled aliasing. `scheduleConcurrentGraph` builds the waves, and `compactGraphArena` compacts the scratch arena and skips patch tensors.

## Inference state

The KV-cache rules have one owner, the [KV ownership spec](specs/kv-ownership.md). The code is in `packages/quickcache/src/ledger.zig`. It covers sequence generations, copy-on-write prefix pages, leases and rewind. `RecurrentStateSlot` ([`packages/quickcache/src/recurrent_slot.zig`](../packages/quickcache/src/recurrent_slot.zig)) owns the recurrent state. The submission layer would add only one rule. It would publish accepted tokens, KV mappings and the matching recurrent state together, and only when the submission succeeds.

## Recovery

On a GPU failure, the submission layer would discard staged writes, fail dependent tickets and invalidate affected captures. It would quarantine resources if completion is uncertain. It would recreate a failed device context under a new device epoch before it admits work.

The submission layer would also write a failure record with these fields: the stream, the device epoch, the failing operation when known, the Metal error and the memory high-water mark. The record would also give the replay decision: replay, eager encode or capture again.

**Code today:** `HoldContext.faulted` ([hold.zig](../packages/quicksilver-core/lifecycle/hold.zig)) is one-way. A completion sets it only when the backend cannot prove that the GPU stopped. Recovery means destroying and recreating the `Context`. The [scheduler.zig](../packages/quicksilver-core/ext/scheduler.zig) header gives the scheduler's poison and reset rules. No failure record exists.

## Compatibility and verification

The submission layer would keep ticket mechanics behind the existing synchronous MLX calls. It would reject unsupported options explicitly. It would check device features and pipeline limits before dispatch. If a kernel needs a feature that the device lacks, the layer would use a fallback kernel that does not need that feature. If no fallback kernel exists, it would return an unsupported-operation error.

**Code today:** [METAL-API.md](METAL-API.md#symbol-tables) owns the per-symbol scope. [MLX-COVERAGE.tsv](MLX-COVERAGE.tsv) records the C and Zig signatures. Neither file states the per-symbol stream, dtype, broadcasting, view and error semantics. `MathOrder` ([types.zig](../packages/quicksilver-core/types.zig)) has the values `fast_lossless` (the default) and `mlx` (the MLX-matching reduction order).

The proposal would add these checks:

- Compare eager, captured and concurrent results with fixed inputs, and require bitwise repeatability within a fixed configuration.
- Check the designated exact operations against MLX in `mlx` order.
- Before `fast_lossless` is qualified for parity claims, publish per-operation tolerances and model-level limits for logits, KLD (Kullback-Leibler divergence) and greedy agreement. No such table exists today.
- Exercise delayed completion, slot wraparound, held exports, unload, allocation failure, changed aliases, stale generations and cancellation at every state transition.

Performance evidence follows the one reporting list in [the Metal epic](METAL-EPIC.md#evidence-for-every-performance-decision).
