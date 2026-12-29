---
name: perf-lens-starvation
description: >-
  GPU core and command-queue starvation diagnostic lens. Load when hardware
  utilization, achieved TFLOP/s, or achieved DRAM GB/s trails the roofline due
  to underfilled grids, wave-tail quantization, skewed MoE/sparse work buckets,
  or host-side submission starvation.
---

# Performance Lens: Starvation

Use this lens when a kernel or phase runs **far below both the compute and the memory roofline** because GPU cores sit idle: too few threadgroups, uneven work per threadgroup, or an empty command queue.

`N_cores` below is the GPU core count of the target device (`gpu_cores` in the output of `quickdevice probe`; compute units on AMD).

## 1. Starvation classes to audit

| Starvation class | Signature | Math |
|---|---|---|
| **Underfilled grid or single-lane helper kernel** | `TGs < N_cores`, or helper kernels with one threadgroup or one active lane | `utilization <= TGs / N_cores`: the other cores are idle. |
| **Wave-tail quantization** | `TGs` slightly above a multiple of `N_cores` with few waves | The last wave runs on `TGs % N_cores` cores while the rest are idle. With `W` waves, `wave_eff` is at least `(W - 1) / W`, so above about 8 waves look at work skew instead. |
| **Idle simdgroups inside a threadgroup** | High `wave_eff`, yet most simdgroups in each threadgroup have no rows | A wide row tile (large `BM`) at a small `M`: the idle simdgroups still pay for the weight decode and the barriers. |
| **Early-exit threadgroups** | An upper-bound grid launches threadgroups that exit at once | Empty threadgroups distort `wave_eff` and cost launch time. Prefer a dense tile list built on the GPU (`perf-lens-drains`). |
| **Work skew or straggler threadgroups** | A sparse, MoE or causal-attention dispatch takes as long as its heaviest expert or its longest row | The other cores finish and wait while one core loops over a hot expert or the last causal chunk. |
| **Skinny-shape tile starvation** | A narrow `M` or `N` padded into a wide `BM`/`BN` tile | Most lanes do masked work, or too few output tiles exist to fill the cores. |
| **Host submission starvation** | The GPU finishes faster than the CPU encodes and submits | The GPU timeline shows gaps between command buffers while work is ready. |

## 2. How to measure

1. **Grid and wave efficiency for every hot kernel:**
   - `TGs = grid.x * grid.y * grid.z`. For a grid given in threads, divide by the threads per threadgroup.
   - `waves = ceil(TGs / N_cores)` and `wave_eff = TGs / (waves * N_cores)`.
   - Flag a kernel with `TGs < 2 * N_cores` (more for latency-bound kernels such as long-context attention), or with a low `wave_eff`.
2. **Bucket or expert skew:** log the min, median, p95 and max tokens per expert (MoE) and the active KV length per query (sparse attention). A max far above the mean means stragglers set the kernel time.
3. **Tile padding:** `waste = 1 - (M * N) / (ceil(M/BM)*BM * ceil(N/BN)*BN)`.

## 3. Fixes, in order

1. **Split N or K inside the tensor-core path.** Do not move a NAX kernel to one-threadgroup-per-token scalar code only to raise the threadgroup count.
   - Narrow `BN` or add split-K so that `TGs >= 2 * N_cores`, and keep the weight reuse across the `BM` rows.
   - Balance multi-wave splits evenly (for example `8 + 8` instead of `11 + 5`).
2. **Remove MoE, sparse and causal stragglers:**
   - Tile large experts along `M` with a flat `(expert, m_tile)` work table, so a hot expert spreads over many cores instead of looping on one.
   - Use split-KV for long-context attention when the grid is small, and split the output or value dimension of an underfilled state scan.
   - Schedule the heaviest tiles first (longest processing time first), so short tiles fill the last wave.
3. **Right-size skinny shapes, or fuse sibling projections:**
   - Join GEMMs that share an input along `N` (Q+K+V, gate+up) to get more `N` tiles and fewer launches.
   - Give small-`M` batched decode its own small-`M` tile instead of `B` serial one-row GEMVs or a pad to a wide `BM`.
4. **Feed the GPU faster from the host:** keep command encoding ahead of the GPU so the queue never runs dry (`perf-lens-bubbles`, `perf-lens-drains`).

## 4. Verification checklist

- State `TGs`, `N_cores`, `waves` and `wave_eff` before and after for every changed dispatch.
- Time the change with the paired speed method in the `kernel-port-speed` skill, section 4, and then end to end. Check that single-stream and long-context regimes did not get slower.

## 5. Known illusions

- **`wave_eff` near 100 %:** a high grid-level `wave_eff` can hide idle simdgroups inside each threadgroup and early-exit threadgroups. Report the active-simdgroup fraction and the early-exit fraction beside `wave_eff`.
- **Off-critical-path starvation:** splitting a small grid that runs in parallel with a heavier sibling saves nothing live and can take cores from the critical path. Check that the kernel is on the critical path before you split its grid.

Related: `perf-lens-threadgroup-scheduling`, `perf-lens-occupancy`, `perf-lens-slc-residency`, `perf-lens-bubbles`, `perf-lens-drains`.
