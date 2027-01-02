---
name: perf-lens-drains
description: >-
  GPU pipeline-drain and synchronization-flush diagnostic lens. Load when
  investigating command-buffer splits, encoder switches, excessive memory
  barriers, synchronous evaluation/readback flushes, arena reuse waits, or
  commit/rollback drains that serialize independent GPU work.
---

# Performance Lens: Pipeline Drains

Use this lens to find **full or partial GPU pipeline flushes**: places where all in-flight work must finish before the next dispatch starts. A drain removes overlap and adds ramp-down and ramp-up time.

## 1. Drain classes to audit

| Drain class | Signature | Root cause |
|---|---|---|
| **Command-buffer drain** | Many small command buffers per layer or step, or device syncs in the middle of a chunk | A synchronous evaluation in the middle of a layer, one commit per small piece of work, or a sync between chunks. `commitAsync` also waits once more than `HoldContext.MAX_INFLIGHT_CBS` (10) command buffers are in flight (`packages/quicksilver-core/lifecycle/hold.zig`). An early commit that hides latency on purpose (for example, committing the target logits before drafting) is valid. |
| **Device-scope fence inside a kernel** | `threadgroup_barrier(mem_flags::mem_device)` or a device-scope `atomic_thread_fence` in a kernel | It orders device memory, not only threadgroup memory. Grep for device-scope fences when you audit drains, and keep one only where another threadgroup reads the data. |
| **Encoder-switch drain** | Alternating compute encoders, or blit and compute ping-pong | Standalone blit copies or fills mixed with compute, instead of zero-init or copy inside a compute kernel. |
| **Conservative barrier drain** | A barrier between dispatches that touch disjoint buffers | A serial encoder where a concurrent one would do, or a barrier on independent branches (for example the router and the shared expert, or disjoint Q, K and V projections). On the AMD PM4 path, each dependent barrier emits `CS_PARTIAL_FLUSH + ACQUIRE_MEM` (`packages/quicksilver-core/backend/rdna_kfd_pm4.zig`). |
| **Synchronous host readback** | The GPU stops while the CPU reads a token, count, shape or error flag | Reading back an argmax, draft token IDs, MoE offsets, accept counts or overflow flags in the middle of the graph. |
| **Arena reuse wait** | The host blocks between submits | `Arena.reset` and `Arena.restore` wait until all committed GPU work that holds the arena finishes (`packages/quicksilver-core/arena.zig`). |
| **Commit, rollback or ring drain** | The end-of-round state commit, a speculative rollback or a shared checkpoint ring stalls the next round | Per-layer state copies that are not batched, a copy where a pointer swap would do, or one checkpoint ring shared by two alternating speculative slots. |

## 2. How to measure

1. **Compare profiled and unprofiled wall time.** If a run with per-phase syncs is much slower than a run without them, the pipeline is sensitive to drains: any accidental sync in production pays the same cost.
2. **Count command buffers, encoders, barriers and synchronous waits per chunk or step.** Grep the host code for synchronous evaluation, `waitUntilCompleted`, synchronize calls, scalar readbacks, blits, and arena `reset`/`restore` between submits.
3. **Check concurrent-encoder overlap.** For every barrier, check whether the producer and the consumer share a buffer, or whether a shared scratch alias forced a false dependency.

## 3. Fixes, in order

1. **Remove synchronous waits and host readbacks from the middle of a pass:**
   - Replace a readback-then-dispatch pattern (dynamic MoE tile counts, host draft-token embedding) with dispatch arguments built on the GPU, or a GPU-side embedding lookup.
   - For a variable amount of work, build a dense tile list on the GPU. Do not launch a fixed upper-bound grid with early exit: in one measured case, a grid twice the needed tiles, with half of them exiting at once, cost +0.26 to +0.57 %, and a dense tile list removed the cost.
   - Let intermediate chunks enqueue back to back with one sync at the end of prefill. Drop redundant queue kicks before a sync.
   - Move host checks (sampling, stop checks) to the end of the step or round.
2. **Group disjoint work in a concurrent encoder:**
   - Begin it with `CommandBuffer.beginComputeConcurrent` and order dependent dispatches with `Encoder.memoryBarrierBuffers()` only (`packages/quicksilver-core/encoder.zig`). On the AMD PM4 path, only a dependent barrier emits the flush, so mark only real dependencies.
   - Give concurrent branches separate scratch buffers, so a false write-after-read hazard does not force a barrier.
3. **End blit and compute ping-pong:** replace mid-layer blit fills and copies with a compute zero-init or copy, or fold the initialization into the producer or consumer kernel, or write straight into the target slice.
4. **Batch or pointer-swap state commits:** fold the state commit into the next round's prologue, swap pointers for single-vector hidden states instead of copying them, and give each speculative slot its own checkpoint ring.

## 4. Verification checklist

- Confirm that the command-buffer, encoder and barrier counts went down.
- Run a hazard and lifetime audit whenever you remove a barrier or share scratch. Never trade correctness or determinism for overlap (`perf-lens-determinism-parity`).
- Check bit-exact parity (identical logit dumps and greedy hashes) under single-stream and concurrent serving.
- Time the change with the paired speed method in the `kernel-port-speed` skill, section 4.

## 5. Known illusions

- **Sync-profiler drains:** a profiler that syncs per phase inserts drains that production does not have. Never treat a gap seen only under the profiler as a live drain without checking an unprofiled run.
- **Every commit is bad:** an early commit that hides latency on purpose can improve wall time. Measure end-to-end TTFT and decode before you remove an intentional commit.
