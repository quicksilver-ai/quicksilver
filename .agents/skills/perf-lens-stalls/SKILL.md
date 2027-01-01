---
name: perf-lens-stalls
description: >-
  GPU and host execution-stall diagnostic lens. Load when profiling or optimizing
  kernels, engines, or serving pipelines to hunt down host-sync stalls, in-loop
  threadgroup barriers, memory-dependency / load-to-use stalls, scoreboard stalls,
  and atomic-contention stalls (Apple Silicon Metal/NAX, MLX, Quicksilver, CUDA/HIP).
---

# Performance Lens: Execution Stalls

Use this lens to find **where active simdgroups (warps, waves) or the host thread wait on a dependency** instead of doing useful work. Do not guess stalls from the source. Tie every claim to a measured phase gap, a barrier count in the AIR or ISA, or a GPU profiler stall counter.

## 1. Stall classes to audit

| Stall class | Signature | Typical root cause |
|---|---|---|
| **Host-sync stall** | A large host gap inside a GPU phase | Synchronous host evaluation, `waitUntilCompleted`, host-side hashing, gathers or copies, or page faults on the critical path. |
| **Barrier stall (buffer reuse or algorithmic)** | Two or more barriers inside a loop in the AIR; simdgroups wait at `threadgroup_barrier` | A single-buffered threadgroup tile reloaded inside the K loop (a barrier before and after the store), or barriers inside a reduction that one simdgroup could do alone. Classify each as **buffer reuse** (double-buffering can fix it) or **algorithmic** (such as online-softmax max and sum; only a simdgroup reduction removes it). |
| **Serial ALU or table work before a barrier** | One barrier per loop, but the dequant or table work clusters right before it | The unpack work runs after all MMAs of a step, instead of interleaved with them. See the illusion below before you interleave. |
| **Load-to-use stall** | Long waits on global or threadgroup loads, with DRAM bandwidth well below the floor | Too little independent work between a load and its first use, low occupancy, or a wait counter drained to 0 that also waits on prefetched next-tile loads. On RDNA4 (`gfx12`), threadgroup-memory waits (`s_wait_dscnt`) and scalar-memory waits (`s_wait_kmcnt`) are separate counters: wait only on the one that the next instruction needs. |
| **Atomic contention (device or threadgroup memory)** | Write or histogram time spikes on atomics | **Device memory:** the atomic target is larger than the system-level cache, so each update goes to DRAM. **Threadgroup memory:** many threads hit a few skewed histogram bins. |
| **Compute or reduction chain stall** | Long dependency chains on `exp`, `rsqrt`, division or integer division, long cross-lane permute-and-wait chains, or VALU reads of matrix results right after the matrix instruction | Unpipelined softmax or norm reductions, `ds_bpermute` chains where DPP (`quad_perm`, `row_xmask`) would do, integer division loops in a kernel, or no independent matrix work between a matrix instruction and the read of its result. |

## 2. How to measure

1. **Host against GPU:** split each phase into total, GPU and host-gap time. A phase with a large host gap is a host-stall target. First rule out the sync-profiler illusion below. Also check whether the kernel is on the **critical path** of its concurrent encoder.
2. **AIR or ISA:**
   - Count barriers inside loops, and barriers inside single-simdgroup paths. Emit the AIR as section 1 of the `kernel-port-speed` skill shows.
   - Look for uncoalesced gathers and narrow loads in the hot loop.
   - On RDNA4 (`gfx12`), read the `.s` source or the `llvm-objdump` output: `s_wait_loadcnt` (drained to 0 or left at N in flight), the `s_wait_dscnt` / `s_wait_kmcnt` split, `ds_bpermute` wait chains, and the distance from a matrix instruction to the first read of its result.
3. **Hardware counters:** confirm whether active cycles wait on memory, barriers or instruction dependencies before you edit.

## 3. Fixes, in order

1. **Remove host stalls from the critical path:**
   - Move CPU-only prep (token hashing, routing metadata, index builds) to the start of the chunk, or overlap it with earlier GPU layers.
   - Replace allocate + copy + wait with preallocated, page-aligned or zero-copy buffers, or a GPU-side gather.
   - Never call a synchronous evaluation or read back a scalar status inside a per-layer loop.
2. **Halve the barriers inside loops, or remove them:**
   - Replace `barrier -> threadgroup store -> barrier` with a double-buffered tile (`tile[2][...]`, one barrier per iteration) **only if** the doubled threadgroup memory keeps the occupancy (`perf-lens-occupancy`).
   - Inside one simdgroup or wave32, replace `threadgroup_barrier` reductions and permute-and-wait chains with `simd_shuffle_xor`, `simd_sum` or `simd_max` (Metal), or DPP `quad_perm` / `row_xmask` with one final `ds_bpermute` (RDNA). On a NaN-sensitive path, use the NaN-propagating helpers in `packages/qs_nonfinite/qs_nonfinite.h` (`qs_simd_max_nan_f32`).
3. **Hide load-to-use latency without spilling registers:**
   - Measure higher occupancy against deep software pipelining (current plus next-tile registers); pipelining can exceed the register or threadgroup-memory budget.
   - On RDNA4, wait on `s_wait_dscnt 0` alone for threadgroup-memory-only waits. Keep `s_wait_loadcnt N` with N > 0 while prefetching the next tile. Interleave the next matrix instructions with the previous tile's scale VALU work.
   - Use 128-bit coalesced loads (`uint4`), and compute constant strides and reciprocals outside the inner loop. Do not use `/` or `%` on run-time integers in hot loops.
4. **Keep atomics in the cache:** use `int32` atomic scatter only while the accumulator fits in the system-level cache. Find the cliff with an M-sweep on the box (`docs/METAL-EPIC.md`: on M5 Ultra the SLC cliff starts between 64 and 96 MiB for a single read stream). Otherwise split the output rows, or use sorted or direct stores. Never use float atomics (`perf-lens-determinism-parity`).

## 4. Verification checklist

- Confirm that the barrier count in the loop or the host gap went down.
- Check bit-exact parity (`atol=0, rtol=0`) before timing.
- Time the change with the paired speed method in the `kernel-port-speed` skill, section 4, and then end to end. A barrier cut that lowers occupancy can be neutral or slower.

## 5. Known illusions

- **Sync-profiler gaps:** a profiler that syncs per phase breaks the async CPU-GPU overlap, so host work that production hides looks critical. Check the gap in unprofiled wall time before you move CPU prep to the GPU.
- **Off-critical-path branch:** inside a concurrent encoder, a slow branch can run in parallel with a heavier sibling. Making the shorter branch faster saves nothing live. Map the critical path of the concurrent DAG first.
- **Interleaving across matrix chains:** interleaving table or dequant unpacks with NAX MMAs keeps the unpack values live beside the `cooperative_tensor` accumulators. That can exceed the register budget and make the kernel much slower. Check the register use and run a paired A/B before you interleave.
