---
name: perf-lens-slc-residency
description: >-
  Last-level cache (Apple Silicon SLC, AMD Infinity Cache / MALL, NVIDIA L2)
  residency, working-set sizing, producer-consumer cache handoff, strip-mining,
  and tile-swizzle diagnostic lens. Load when analyzing prefill or large-batch
  eviction cliffs, cross-kernel intermediate thrashing, transient weight-unpack
  buffers, atomic scatter overflows, scratch address reuse, or 2D grid walk
  locality.
---

# Performance Lens: SLC and Last-Level Cache Residency

Use this lens to keep **hot intermediates, active weight tiles and atomic accumulators in the GPU's last-level cache** (Apple Silicon **SLC**, AMD **Infinity Cache / MALL**, NVIDIA **L2**) instead of sending them to DRAM. A working set that crosses the cache knee can make a stage suddenly slower while FLOPs, occupancy and dispatch counts stay the same.

## 1. Cache budget: measure it

Do not take the cache size or the DRAM floor from a spec sheet. Weights, KV cache, page tables and runtime data share the cache, so the usable budget is below the nominal size.

- Find the knee on the target with an M-sweep (section 3) and the DRAM floor with a bandwidth-bound kernel of the same kind (`perf-lens-memory-hierarchy`).
- On M5 Ultra, `docs/METAL-EPIC.md` ("Evidence for every performance decision") says that the SLC cliff starts between 64 and 96 MiB for a single read stream. It keeps an SLC test at 64 MiB or less and a DRAM test above 256 MiB.

## 2. Failure modes to audit

| Failure mode | Signature | Mechanism |
|---|---|---|
| **Producer-to-consumer eviction** | The producer writes a slab larger than the cache knee before the consumer starts | The end of the producer's output evicts its start before the consumer reads it, so the slab goes through DRAM twice. |
| **Transient unpack or dequant buffer** | A full-layer weight unpack is written to global scratch before the next stage reads it | Early tiles are evicted before use. Dequantize inline (`kgdag-row-fold-and-tile-reuse`) or unpack in cache-sized batches. |
| **Atomic scatter or split-K partials outside the cache** | The atomic target or the partial buffer is larger than the cache knee | Cache-speed atomics become DRAM read-modify-writes. A buffer that fits for a small hidden size can overflow for a larger one. |
| **Grid walk that evicts the smaller operand** | A plain `M`-major or `N`-major walk streams the large operand across all cores | Concurrent threadgroups read disjoint weight tiles and evict the activation tile (or the reverse) before neighbours reuse it. |
| **Fresh scratch for every op** | Each op gets a new scratch offset instead of reusing a dead one | The live working set may fit, but the unique addresses do not, so every layer misses the cache. |
| **Uncached or coherent memory** | A kernel reads host-coherent (GTT or pinned system) memory across many workgroups | Every workgroup reads over PCIe. Stage the buffer into device memory once. |
| **Weight stream evicts persistent state** | A large weight stream per layer evicts hot KV tiles, recurrent state, or small norm and router weights | At small `M` (decode, verify), persistent state is swept out unless it is touched compactly or kept small (BF16 where precision allows). |

## 3. How to measure and model residency before coding

1. **Write the live working set of every producer-to-consumer edge:**
   - `live_ws = producer_out_bytes + consumer_in_bytes + concurrent_weight_bytes`
   - `slc_ratio = live_ws / measured_cache_knee`
   - Mark every tensor in the step budget as cache-resident or DRAM-streaming.
2. **Bound the possible gain before you write code:**
   - `dram_saved_bytes = evicted_bytes_before - evicted_bytes_after`
   - `ceil_gain = dram_saved_bytes / measured_dram_floor`
   - Check whether that traffic is on the critical path or already hidden behind compute-bound NAX work.
3. **Run an `M`-sweep on the real hardware:** time the stage at `M = 128, 512, 1024, 2048, 4096, 8192, 16384` and compute time per token and achieved GB/s. A sharp rise in time per token (or drop in GB/s) where `live_ws` crosses the knee confirms the cliff and gives the strip size.

## 4. Fixes, in order

1. **Fuse producer and consumer in registers or threadgroup memory (`kgdag-architecture`).** At best the intermediate never leaves the core. Use inline dequant and row folding (`kgdag-row-fold-and-tile-reuse`) instead of global unpack scratch.
2. **Reuse scratch addresses.** Place intermediates that are never live at the same time at the same arena offsets, so each layer hits the same warm cache lines. Do not make the reuse wait for the GPU between submits (`Arena.reset`/`restore` in `packages/quicksilver-core/arena.zig` block; see `perf-lens-drains`).
3. **Strip-mine along `M` (rows) or `E` (experts):**
   - Derive the strip from the measured knee: `M_strip = floor(0.75 * knee_bytes / live_bytes_per_row)`, aligned to the tile `BM`.
   - Run `producer(strip) -> consumer(strip)` back to back while the strip is in the cache.
   - **Guardrail:** check that `TGs(M_strip) >= 2 * N_cores` and that `wave_eff` stays high (`perf-lens-starvation`), so striping does not trade DRAM traffic for idle cores.
4. **2D tile swizzle (group-M or Morton walk):** group a few consecutive M tiles (or N tiles) in the scheduler, so concurrent cores share weight and activation cache lines before eviction.
5. **Shrink intermediate precision, and split atomic accumulators:**
   - Store wide intermediates in BF16, F16 or INT8 instead of F32 when precision allows (`perf-lens-determinism-parity`).
   - Keep atomic buffers and split-K partials below the measured knee by splitting along `M`, or use sorted or direct stores.
6. **Stage host-coherent buffers into device memory once** on discrete GPUs before compute.

## 5. Verification checklist

- Report `live_ws`, the measured knee, `slc_ratio`, the DRAM bytes before and after, and the time per token across the `M`-sweep.
- Report `TGs`, `waves` and `wave_eff` for every striped kernel (`perf-lens-starvation`), and check register and threadgroup-memory occupancy (`perf-lens-occupancy`).
- Time the change with the paired speed method in the `kernel-port-speed` skill, section 4. Then check end-to-end wall time, peak memory and parity (`perf-lens-determinism-parity`).

## 6. Known illusions

- **Overlapped traffic:** striping a bandwidth-bound prep or unpack kernel can look much faster when timed alone and save little end to end, because its DRAM traffic already overlapped compute-bound NAX kernels. Check the saving on the full timeline before you add strip complexity.
- **Over-striping:** a strip that is too small for the cache drops `TGs` below `2 * N_cores` and adds dispatch, barrier and weight-reread cost that can exceed the cache saving. Prefer epilogue fusion inside the kernel (one DRAM pass removed, no extra dispatch) over strip-mining on the host. Never ship host striping without a real-shape paired A/B that shows a win.
- **Hard-coded chunk sizes:** a fixed chunk or atomic buffer that fits the cache for one model can overflow for a wider one. Derive strip and chunk sizes from the measured knee and the bytes per row.
- **A DRAM copy is not a cache:** precomputing gigabytes of dequantized weights in DRAM still streams them from DRAM every layer and raises memory use. Prefer inline dequant (`kgdag-row-fold-and-tile-reuse`) or cache-sized staging.
