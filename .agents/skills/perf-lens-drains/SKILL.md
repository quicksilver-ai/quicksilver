---
name: perf-lens-drains
description: >-
  GPU pipeline-drain and synchronization-flush diagnostic lens. Load when
  investigating command-buffer splits, encoder switches, excessive memory
  barriers, synchronous evaluation/readback flushes, or commit/rollback drains that
  serialize independent GPU work.
---

# Performance Lens: Pipeline Drains

Use this lens to hunt down **full or partial GPU pipeline flushes** — places where the GPU must empty every in-flight threadgroup across all cores before starting the next dispatch, destroying overlap and burning milliseconds on cold ramp-down/ramp-up.

## 1. Drain Classes to Audit

| Drain Class | Signature | Root Cause |
|---|---|---|
| **Command-buffer / ring-limit drain (sync `eval` vs. `asyncEval` split)** | Many small command buffers per layer/step (`cb_commits_per_layer > 1` or `40` CBs/step in decode) or mid-chunk device-sync flushes (`PF_SYNC_DISPS=2000` = `760` drains @ 128K) | Calling synchronous `eval` mid-layer, consecutive back-to-back `asyncEval` commits, `decAsyncEvery=1`, undersized command ring, or inter-chunk device sync. *(Exception: intentional early-result latency-hiding commits like `SPEC_SYNC` before drafting are valid.)* |
| **Intra-kernel device-scope fence drain** | `atomic_thread_fence(mem_device, seq_cst)` / `threadgroup_barrier(mem_device)` inside a kernel | Forces an L2/SLC flush across the GPU mid-dispatch (e.g., `dec_ffn_in_post.metal`) — grep for `mem_device` fences when auditing drains |
| **Encoder-switch drain** | Alternating compute encoders (`endEncoding` / `computeCommandEncoder`) or blit↔compute ping-pong | Mixing standalone `MTLBlitCommandEncoder` copies/zero-fills with compute instead of zero-init/copy inside compute or persistent concurrent encoders |
| **Conservative barrier drain** | Full `MTLBarrierScopeBuffers` or hardcoded KFD PM4 `CS_PARTIAL_FLUSH + ACQUIRE_MEM` (`barrier=1`) between dispatches touching disjoint buffers | Serial encoder default (`MTLDispatchTypeSerial`) or coarse `barrier=1` on independent branches (e.g., `router` + `shared_expert`, disjoint `Q`/`K`/`V` or `K_ctx`/`V_ctx` projections) |
| **Synchronous host readback drain** | GPU stops completely while CPU inspects a token, count, shape, or error flag | Reading back `argmax`, draft token IDs (e.g., 3× host-device syncs/round in MTP=3 just for host CPU embed), MoE offsets, accept counts, or overflow flags synchronously mid-graph |
| **Commit / rollback / ring-owner drain** | End-of-round KV/SSM state commit, speculative rollback, or single-owner checkpoint ring flush (`64 MiB` copy + device sync every step at `N=2`) stalls next round | Non-batched per-layer state copies, copying `h_mtp` instead of pointer-swapping, or sharing 1 checkpoint ring across 2 alternating speculative slots |

## 2. How to Measure

1. **Compare profiled vs. unprofiled wall time**: If a sync-instrumented phase-profiler run is much slower than uninstrumented (e.g., `2,798 ms` vs `2,226 ms`), the delta directly shows how sensitive the pipeline is to drains — any accidental sync in production pays that same tax.
2. **Count command buffers, encoders, and synchronous device-wait calls per chunk/step**:
   - Inspect framework/runtime stats (`cmd_bufs`, `encoders`, `barriers`, `dispatches`) and grep host code for synchronous evaluation, `waitUntilCompleted`, `synchronize`, device-sync helpers, `PF_SYNC_DISPS`, scalar host readbacks, or `blit`.
3. **Check concurrent-encoder overlap (`MTLDispatchTypeConcurrent`)**:
   - Audit every explicit barrier inserted between dispatches: verify whether the producer and consumer actually share a buffer, or if a shared scratch/region alias forced a false dependency.

## 3. High-ROI Fixes (Ordered)

1. **Remove mid-pass synchronous waits and host readbacks**:
   - Replace CPU-readback-then-dispatch patterns (like dynamic MoE tile counts or host-CPU draft-token embeds) with GPU-built indirect dispatch args, GPU-side embed lookup, or fixed upper-bound grids with early-exit.
   - Size PM4/AQL rings & kernarg arenas (or batch micro-dispatches below `PF_SYNC_DISPS`) so intermediate chunks enqueue back-to-back with **one** end-of-prefill sync; drop redundant queue kicks before a sync.
   - Defer host inspection (e.g., token sampling / stop checks) until the end of the step/round.
2. **Coalesce into concurrent encoders / `barrier=0` PM4 streams with exact hazard barriers**:
   - Group disjoint-buffer ops side-by-side (`MTLDispatchTypeConcurrent` or KFD PM4 `barrier=0` / `NOBAR`, e.g., `gateLogits` + `shared_gu`, disjoint `Q`/`K`/`V` projections) so zero barrier separates them.
   - Keep separate scratch buffers for concurrent branches so false write-after-read hazards do not force a drain.
3. **Eliminate blit↔compute ping-pong**:
   - Replace `MTLBlitCommandEncoder.fillBuffer` / `copyFromBuffer` mid-layer with compute zero-init/copy or fuse initialization into the producer/consumer kernel (or write directly into the target slice — e.g., `write_into`).
4. **Fuse, batch, or pointer-swap state-commit drains**:
   - Fold KV/SSM state commit into the next round's prologue, pointer-swap single-vector hidden states (`h_mtp`) instead of GPU copying, and allocate per-slot checkpoint rings for `N=2` speculative decode instead of flushing `64 MiB` + device sync every step.

## 4. Verification Checklist

- Confirm command-buffer count, encoder count, and barrier count decreased in runtime telemetry.
- Run adversarial hazard/lifetime audit whenever removing a barrier or sharing scratch buffers — never trade correctness or determinism for overlap (`perf-lens-determinism-parity`).
- Verify bit-exact parity (`identical=yes` logits + greedy SHA) under both single-stream and concurrent serving.

## 5. Known Illusions (False-Positive Traps)

- **Sync-Profiler Drain Illusion**: Sync-instrumented phase profilers artificially insert per-phase `synchronize()` drains (`2,798 ms` profiled vs `2,226 ms` live), making already-hidden CPU work (`22 ms`) look like a production pipeline drain. *Rule*: Never treat a profiler-induced gap as a live drain without checking an unprofiled run.
- **All-Commits-Are-Bad Illusion**: Not every early command-buffer commit is a harmful drain — intentional latency-hiding splits (e.g., `SPEC_SYNC` committing target logits early so draft tokens overlap) improve wall time. *Rule*: Measure end-to-end TTFT/decode before removing an intentional mid-step commit.
