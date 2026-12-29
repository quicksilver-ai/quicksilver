---
name: perf-lens-stalls
description: >-
  GPU and host execution-stall diagnostic lens. Load when profiling or optimizing
  kernels, engines, or serving pipelines to hunt down host-sync stalls, in-loop
  threadgroup barriers, memory-dependency / load-to-use stalls, scoreboard stalls,
  and atomic-contention stalls (Apple Silicon Metal/NAX, MLX, Quicksilver, CUDA/HIP).
---

# Performance Lens: Execution Stalls

Use this lens to isolate **where active warps/simdgroups or the host thread sit blocked waiting on a dependency** rather than retiring useful work. Never guess stalls from source reading — tie every claim to measured phase gaps, AIR barrier counts, or GPU profiler stall counters.

## 1. Stall Classes to Audit

| Stall Class | Signature | Typical Root Cause |
|---|---|---|
| **Host-sync stall** | Large `cpu_ms` / host gap inside a GPU phase (e.g., 22 ms CPU host-prep gap out of 80 ms) | Synchronous host evaluation, `waitUntilCompleted()`, host-side hashing/gather/memcpy, or page faults on the critical path |
| **Barrier stall (buffer-reuse vs. algorithmic)** | `barriers_in_loop >= 2` in AIR; simdgroups waiting at `threadgroup_barrier` | Single-buffered SMEM reload inside a K-loop (barrier before store + barrier after store), or unnecessary barriers inside single-simdgroup reductions. *(Classify as **buffer-reuse** — fixable by double-buffering — vs. **algorithmic reduction** like online-softmax `red_max`/`red_sum`, fixable only by warp reduction.)* |
| **Serial pre-barrier ALU / LUT prep** | `barriers_in_loop == 1` yet LUT/dequant work clusters right before the loop barrier | `OVERLAP_LUT=0` in `gather_qmm_i8_mxfp4` executes 16 LUT lookups serially after 4 MMAs right before the barrier instead of interleaving 4 LUTs per MMA |
| **Memory-dependency (load-to-use) / split-wait stall** | High latency stall on global/LDS loads despite `<70%` DRAM BW, or redundant wait counters stalling unrelated pipes | Insufficient independent work between load and first use, low occupancy (`1 WG/CU`), over-conservative `s_wait_loadcnt 0` draining prefetched next-tile loads early (e.g., `k_moe_dn_q5k_b8_pipe` `0` vs `3`), or on RDNA4 (`gfx12`) translating `lgkmcnt(0)` into **both** `s_wait_dscnt 0` + `s_wait_kmcnt 0` (stalling LDS waits behind unrelated SMEM loads) |
| **Atomic contention stall (DRAM & SMEM)** | Write/histogram time spikes on atomics | **Global DRAM**: atomic RMW target working set exceeds SLC/MALL causing DRAM RMW serialization. **Threadgroup SMEM**: 1,024 threads hammering 2–3 skewed histogram bins (e.g., `topk.metal` `-inf` / exponent bytes on `hist[0]`) |
| **Compute / reduction / WMMA-to-VALU stall** | Long dependency chains on `exp`/`rsqrt`/`div`/int-div, multi-step `ds_bpermute + s_wait_dscnt 0` wave reductions, or immediate VALU reads of WMMA accumulators | Unpipelined softmax/RMSNorm reductions, `10` serial `ds_bpermute` waits instead of single-cycle DPP (`quad_perm`/`row_xmask`), integer division/repeated-subtraction loops inside kernels, or reading `v_wmma` outputs 2 instructions later without interleaving the next tile's WMMAs |

## 2. How to Measure

1. **Host vs. GPU split (phase profiler)**: Inspect `(total_ms, gpu_ms, cpu_gap_ms)` per phase (phase profiler / roofline breakdown). Any phase with `cpu_gap_ms > 5%` of phase time or `> 2 ms` total is a host-stall target — **EXCEPT verify the sync-profiler overlap illusion first**: a sync-instrumented phase profiler calling `synchronize` breaks async CPU↔GPU overlap, so a reported 22 ms CPU gap can be 100% hidden in unprofiled production! Likewise, verify whether a target kernel is on the **critical path** inside a concurrent encoder (`pf_route` hidden behind `shared_down` yields 0 ms live even when sped up).
2. **AIR / ISA forensics (LLVM AIR / `nvdisasm` / `llvm-objdump`)**:
   - Check `Barriers (total / loop)` — flag any kernel with `barriers_in_loop >= 2` or barriers inside a single-simdgroup/wave32 path.
   - Check `Loop Global Loads` (`strided_or_gather`, `scalar_coalesced`, `Max Vec Load`) for uncoalesced gathers and narrow loads.
   - On AMD RDNA4 (`gfx12`), audit `s_wait_loadcnt` (drain-to-0 vs `N` in-flight prefetch), `s_wait_dscnt` vs `s_wait_kmcnt` separation, `ds_bpermute` wait chains vs DPP, and WMMA→VALU issue distance.
3. **Hardware counters / timeline (`xctrace` / `MTL4CounterHeap`)**: Confirm whether active cycles are stalled on memory wait, barrier wait, or instruction/scoreboard dependency before editing.

## 3. High-ROI Fixes (Ordered)

1. **Eliminate host stalls on the critical path**:
   - Move CPU-only prep (token hashing, routing metadata, index builds) to the start of the chunk or overlap asynchronously while earlier GPU layers run.
   - Replace `malloc + memcpy + wait` with preallocated page-aligned / zero-copy managed buffers or GPU-side gather kernels.
   - Never call synchronous evaluation or read back scalar status inside a per-layer loop.
2. **Cut in-loop barriers in half (or to zero)**:
   - Replace `barrier -> SMEM store -> barrier` with double-buffered SMEM (`smem[2][...]` → 1 barrier/iter) **only if** doubling SMEM stays within the occupancy budget (`perf-lens-occupancy`).
   - Replace `threadgroup_barrier` or multi-step `ds_bpermute + s_wait_dscnt 0` reductions inside a 32-lane simdgroup/wave32 with `simd_shuffle_xor` / `simd_sum` / `simd_max` (Metal) or single-cycle DPP `quad_perm`/`row_xmask` + 1 final `ds_bpermute` (RDNA — cuts waits `5×`, 0 barriers, 0 SMEM).
3. **Hide load-to-use & WMMA-to-VALU latency without spilling registers**:
   - Prefer **higher occupancy** (`perf-lens-occupancy`) over deep software pipelining (`raw[]` + `nxt[]`) that blows the register/LDS budget.
   - On RDNA4 (`gfx12`), emit `s_wait_dscnt 0` alone for LDS-only waits (never stall on `s_wait_kmcnt 0` unless an SMEM load precedes it), keep `s_wait_loadcnt N` (`N>0`) when software-prefetching next tiles, and interleave `m_sub` WMMA issue with the prior tile's scale-fold VALU ops.
   - Use 128-bit (`uint4`/`b128`) coalesced loads and precompute constant strides/reciprocals outside inner loops (never `/` or `%` or repeated-subtraction division on runtime ints inside hot kernels).
4. **Gate atomics on SLC residency**:
   - Only use `int32` atomic scatter when `acc_bytes <= 0.85 × SLC` (~80 MB on M5 Ultra); otherwise sub-chunk the output rows or use deterministic sorted/direct stores. Never use float atomics (`perf-lens-determinism-parity`).

## 4. Verification Checklist

- Confirm `barriers_in_loop` or `cpu_gap_ms` actually dropped in AIR / phase output.
- Verify bit-exact parity (`atol=0, rtol=0`) before benchmarking.
- Confirm end-to-end live ms moved on target hardware (an isolated barrier reduction that drops occupancy can be net-neutral or slower).

## 5. Known Illusions (False-Positive Traps)

- **Sync-Profiler Overlap Illusion**: A sync-instrumented profiler (calling `synchronize()` per phase) breaks async CPU↔GPU overlap, making already-hidden host work look critical (e.g., a `22 ms` reported CPU gap that yielded `0 ms` live when moved to GPU). *Rule*: Verify the gap exists in unprofiled wall time before building a GPU replacement for CPU prep.
- **Off-Critical-Path Parallel Branch Illusion**: Inside a concurrent encoder (`MTLDispatchTypeConcurrent`), a branch with obvious stalls or long runtime (`pf_route` `24 ms`) may run in parallel with a heavier sibling (`shared_act_rq` + `shared_down`). Speeding up the shorter branch yields `~0 ms` live (`+3.8 tok/s` noise). *Rule*: Map the concurrent DAG critical path before optimizing any parallel branch.
- **Pre-Barrier Interleaving Illusion**: Interleaving weight LUT/dequant unpacks with NAX MMAs (`OVERLAP_LUT=1` in `gather_qmm_i8_mxfp4`) to eliminate serial pre-barrier ALU work can keep LUT intermediates simultaneously live with `cooperative_tensor` accumulators, hitting M5's unified register/Dynamic-Caching cliff and regressing **`-2,726 tok/s` (`+1.13 s`)**. *Rule*: Check `Est Live Regs` and run a paired kernel microbenchmark before interleaving ALU/LUT work across tensor-core MMA chains.
