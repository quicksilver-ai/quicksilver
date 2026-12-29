---
name: perf-lens-slc-residency
description: >-
  Last-level cache (Apple Silicon SLC, AMD Infinity Cache / MALL, NVIDIA L2)
  residency, working-set sizing, producer-consumer cache handoff, strip-mining,
  and tile-swizzle diagnostic lens. Load when analyzing prefill or large-batch
  eviction cliffs, cross-kernel intermediate thrashing, transient weight-unpack
  buffers, atomic scatter overflows, phase-overlay address reuse, or 2D grid
  walk locality.
---

# Performance Lens: SLC & Last-Level Cache Residency

Use this lens to keep **hot intermediates, active weight tiles, and atomic accumulators resident inside the GPU's last-level cache** (Apple Silicon **SLC**, AMD **Infinity Cache / MALL**, NVIDIA **L2**) instead of bouncing out to DRAM/GDDR6/LPDDR5X. Crossing the ~85% LLC capacity cliff often causes a sudden **1.3–2.5×** slowdown even when FLOPs, occupancy, and dispatch counts are unchanged.

## 1. Hardware Last-Level Cache Budgets

Always budget against **usable LLC (~80–85% of nominal)** because weights, KV cache, page tables, and runtime metadata share the same cache:

| Target GPU | Nominal LLC | Usable Budget (~85%) | Practical DRAM Floor | Cost per 1 GB Evicted |
|---|---|---|---|---|
| **Apple M5 Ultra (80c)** | ~96 MB SLC | ~76–80 MB | ~950–1,065 GB/s | ~0.94–1.05 ms |
| **Apple M5 Max / M4 Max** | ~48 MB SLC | ~38–40 MB | ~480–546 GB/s | ~1.8–2.1 ms |
| **AMD R9700 (`gfx1201`)** | 64 MB IC/MALL | ~52–54 MB | ~640 GB/s GDDR6 | ~1.56 ms |
| **AMD Strix Halo (`gfx1151`)** | 32 MB MALL | ~26–27 MB | ~256 GB/s LPDDR5X | ~3.9 ms |
| **NVIDIA H100 / B200** | 50–96+ MB L2 | ~40–80 MB | ~3.0–8.0 TB/s HBM | ~0.13–0.33 ms |
| **NVIDIA GB10 (DGX Spark)** | L2 + LPDDR5X | measure knee | ~273 GB/s LPDDR5X | ~3.7 ms |

## 2. SLC / Cache-Residency Failure Modes to Audit

| Failure Mode | Signature | Physics & Concrete Example |
|---|---|---|
| **Producer → consumer slab eviction** | Producer writes `[M, D]` (or `[M, hc, H]`) `> 0.85 × LLC` before consumer starts | Tail of producer evicts head before consumer begins → `2×` DRAM round-trip. e.g., `17,724 × 4 × 2048 × 2 B = 290 MB` HC stream on M5 Ultra (3× SLC), or `40.9 MB` F32 `ACT_FFN_GU` evicted while streaming `149.5 MB` weights through 64 MB R9700 IC (`272 GB` wasted @ 16K). |
| **Transient unpack / dequant buffer thrashing** | Full-layer weight unpack (`E × N × K`) written to global scratch before Stage 1/2 reads it | Unpacking 256 experts (`~256 MB` INT8) evicts early experts out of 96 MB SLC before consumption → `512 MB` wasted DRAM traffic/layer unless dequantized inline (`kgdag-row-fold-and-tile-reuse`) or striped into SLC-sized expert batches. |
| **Out-of-SLC atomic scatter / split-K partials** | Atomic RMW target (`M × D × 4 B` or split-K partial buffer) exceeds `~0.85 × LLC` | Cache-speed atomics collapse into DRAM RMW. e.g., `DET_I32` won `+119 tok/s` on Qwen4 (`D=2048`), but washed out (`-0.34 ms`) on a wider model (`D=5120`, `361 MB = 3.8×` M5 Ultra SLC). |
| **Naive grid walk evicting the smaller operand** | Linear `M`-major or `N`-major dispatch streams the huge operand across all cores, thrashing the reused operand (`X` or `W`) | Concurrent TGs read disjoint `W` tiles while evicting `X` (or vice versa) before neighboring tiles reuse those cache lines. |
| **Monotonic bump scratch killing address reuse** | Each op allocates a fresh scratch offset instead of aliasing dead intermediates | Turns a `40 MB` live working set into `400 MB` of unique physical addresses, causing cold LLC misses and TLB churn every layer even when live bytes fit in SLC. |
| **Uncached / coherent memory bypassing LLC** | Kernel reads host-coherent GTT (coherent pinned/GTT system memory) or uncached pinned buffers across multiple WGs | Every WG misses directly to PCIe/system RAM (`4 MiB` GTT buffer read `160×` across N-tiles = `640 MiB` uncached PCIe reads → `228 ms` vs `~1 ms` once staged into VRAM). |
| **Weight-stream pollution of persistent state** | Streaming `> 100 MB` of weights per layer evicts hot KV tiles, GDN recurrent state, or small norm/router weights | At small `M` (decode/verify), persistent state (`S`, `conv`, `hc_mix`) gets swept out unless touched compactly or kept small (`BF16` where precision-cleared). |

## 3. How to Measure & Model Residency Before Coding

1. **Write the live working-set equation for every producer → consumer edge**:
   - `live_ws_mb = (producer_out_bytes + consumer_in_bytes + concurrent_weight_bytes) / 1e6`
   - `slc_ratio = live_ws_mb / usable_llc_mb`
   - Classify every tensor in the step budget as **LLC-resident (`slc_ratio <= 0.85`)** vs **DRAM-streaming (`slc_ratio > 1.0`)**.
2. **Bound the maximum theoretical speedup BEFORE writing code**:
   - `dram_saved_gb = (evicted_bytes_before - evicted_bytes_after) / 1e9`
   - `ceil_gain_ms = dram_saved_gb / (practical_dram_bw_gb_s / 1e3)`
   - Check whether that traffic is **critical-path** or already hidden behind compute-bound NAX work (timeline overlap check).
3. **Run an `M`-sweep knee probe on real hardware**:
   - Benchmark the target stage/kernel across `M = 128, 512, 1024, 2048, 4096, 8192, 16384` and compute `us / token` and `achieved_GB/s`.
   - A sharp upward knee in `us / token` (or drop in `GB/s`) right as `live_ws_mb` crosses `~0.85 × LLC` confirms an LLC eviction cliff and pins the exact optimal strip size `M_strip`.

## 4. High-ROI Fixes (Ordered)

1. **Fuse producer → consumer in registers or SMEM (`kgdag-architecture`)**:
   - Best case: intermediate never leaves registers/SMEM (`0` LLC bytes, `0` DRAM bytes). Use inline dequant + row folding (`kgdag-row-fold-and-tile-reuse`) instead of global unpack scratch.
2. **Reuse physical addresses with phase-overlay scratch (`BufferPlan`)**:
   - Alias non-overlapping intermediates across `PHASE_*` regions so every layer and sub-block hits the **same warm SLC/L2 lines** instead of walking fresh virtual/physical pages.
3. **Strip-mine along `M` (row striping) or `E` (expert striping)**:
   - Choose `M_strip` dynamically from target LLC:
     `M_strip = floor(0.75 * usable_llc_bytes / live_bytes_per_row)` (aligned to tile `BM`, e.g., `2048` or `4096`).
   - Run `producer(strip) → consumer(strip)` back-to-back while the strip sits hot in SLC.
   - **Guardrail**: Verify `TGs(M_strip) >= 2 × N_cores` (and `wave_eff >= 0.85` via `perf-lens-starvation`) so striping doesn't trade DRAM traffic for core starvation.
4. **2D tile swizzling (group-M / Morton grid walk)**:
   - Group `G_M` consecutive M-tiles (typically `4–8`) or `G_N` consecutive N-tiles in the TG scheduler so concurrent cores share `W` and `X` cache lines in SLC/L2 before eviction.
5. **Shrink intermediate precision & sub-chunk atomic accumulators**:
   - Store wide intermediates in `BF16`/`FP16`/`INT8` instead of `F32` when precision-cleared (`perf-lens-determinism-parity`), cutting working set `2–4×`.
   - Keep atomic RMW buffers (`DET_I32`, split-K partials) strictly `<= 0.80 × LLC` via `M`-chunking, or switch to deterministic direct/sorted stores.
6. **Stage host-coherent / GTT buffers into device VRAM once**:
   - On discrete GPUs, never let a multi-WG GEMM read GTT/PCIe memory directly; copy once into VRAM/LLC-cacheable memory before compute.

## 5. Verification Checklist

- Report `live_ws_mb`, `usable_llc_mb`, `slc_ratio`, `dram_bytes_before → after`, and `us / token` across the `M`-sweep knee.
- Report `TGs`, `waves`, and `wave_eff` for any striped kernel (`perf-lens-starvation`) and check register/SMEM occupancy (`perf-lens-occupancy`).
- Validate **live end-to-end** wall time (including overlap effects), peak memory (`peak_footprint_gb`), and bit-exact/determinism parity (`perf-lens-determinism-parity`).

## 6. Known Illusions (False-Positive Traps)

- **Overlapped-Traffic Illusion**: Striping a bandwidth-bound prep/unpack kernel can look `1.5–2×` faster in an isolated microbench yet save `<= 4 ms` end-to-end when its DRAM traffic was already overlapped with compute-bound NAX kernels (observed on Qwen4 17K prefill expert unpack). *Rule*: Verify critical-path savings on the full end-to-end timeline before shipping strip complexity.
- **Over-Striping Starvation & Multi-Dispatch Illusion**: Shrinking `M_strip` too aggressively to fit SLC drops `TGs` below `2 × N_cores` and inflates dispatch/barrier/weight-reread overhead, losing more than cache residency saves. On Apple Silicon, host-striping HC (`290 MB` stream) ran **`0.77×` at 17K, `0.85×` at 4K, and `0.62×` at 1K** (`-35 ms` regression vs `+10–16 ms` paper estimate!). *Rule*: Prefer **in-kernel epilogue fusion** (eliminating a full DRAM pass with 0 extra dispatches) over host-level strip-mining, and never ship host striping without a real-shape paired hardware microbench confirming a win.
- **Hardcoded-Model SLC Transfer Illusion**: A fixed chunk size or atomic buffer that stays SLC-resident on a `D=2048` model silently overflows to DRAM on a `D=5120` model (`361 MB = 3.8×` SLC on a `D=5120` model). *Rule*: Always derive strip/chunk sizes from `usable_llc_bytes / bytes_per_row`.
- **Memory-Bloat "Cache" Illusion**: Pre-materializing tens of GiB of dequantized weights in DRAM (e.g., `+30 GiB` eager INT8 expert cache) is **not** an LLC residency win — it still streams from DRAM every layer while blowing up RAM footprint; prefer inline dequant (`kgdag-row-fold-and-tile-reuse`) or SLC-sized staging.
