---
name: perf-lens-starvation
description: >-
  GPU core and command-queue starvation diagnostic lens. Load when hardware
  utilization, achieved TFLOP/s, or achieved DRAM GB/s trails the roofline due
  to underfilled grids, wave-tail quantization, skewed MoE/sparse work buckets,
  or host-side submission starvation.
---

# Performance Lens: Starvation

Use this lens whenever a kernel or model phase runs **far below both compute and memory rooflines** because GPU cores are sitting idle — either from too few threadgroups, uneven work per threadgroup, or an empty command queue.

## 1. Starvation Classes to Audit

| Starvation Class | Signature | Hardware Math |
|---|---|---|
| **Underfilled grid / single-lane aux kernel** | `TGs < N_cores` (e.g., `< 80` on M5 Ultra, `< 64` on R9700, `< 40` on Strix Halo), or 1-WG / 1-lane helper kernels (`k_qsa_iprep` `1 WG` × `704`/chunk, `k_qsa_topk` `8 WGs = 12.5%` CUs, `pf_gdn_scan` `32 WGs = 50%` R9700 CUs idle, `k_moe_dedup_b6` `1/4,096` lanes!) | `utilization <= TGs / N_cores` — cores sit completely idle |
| **Wave-tail quantization** | `TGs` slightly above a multiple of `N_cores` with `waves <= 6` (e.g., `81` on 80 cores; `80` `hc_dn` WGs on 64-CU R9700 = `62.5%` `wave_eff`; `416` `attn_o` WGs = `92.9%` vs `PF_C=512` `832` WGs = `100.0%`) | Last wave runs `TGs % N_cores` cores while the rest idle (`11+5` split vs `8+8`). *(Above ~8 waves, `wave_eff > 88%`; shift focus to work-skew / LPT ordering.)* |
| **Intra-TG simdgroup starvation (`active_sg_frac`)** | High grid `wave_eff`, yet most SGs inside every TG hit `live = false` | e.g., `gather_i8_mxfp4` (`BM=128`) at `L=128` CED replay: `wave_eff ≈ 100%` hides **7/8 SGs idle (`active_sg_frac = 12.5%`)** paying full weight decode + barriers |
| **Dead / early-exit TG fraction (`dead_tg_frac`)** | Upper-bound MoE grids launch `(launched - active) / launched` (~15–20%) empty TGs | Early-exit TGs distort nominal `wave_eff` and burn dispatch overhead |
| **Work-skew / straggler TGs** | Sparse/MoE/causal-attention dispatch duration dictated by the single heaviest expert (`4–8×` serial M-tile `lmg` loop on 1 CU) or longest causal row (`2.0×` skew with only `2 WGs/CU`) | Other cores finish and idle while 1 core grinds a hot expert or final causal chunk |
| **Skinny-shape tile starvation** | Narrow `M` or `N` padded into wide `BM`/`BN` NAX tiles (e.g., `N=32` in `BN=128`, or `M=1..16` in `BM=64`) | Most lanes/tiles execute masked no-ops or produce too few output tiles to fill cores |
| **Host submission starvation** | GPU finishes work faster than CPU encodes/submits next work | GPU timeline shows idle gaps between command buffers/dispatches despite ready work |

## 2. How to Measure

1. **Compute exact grid & wave efficiency for every hot kernel**:
   - `TGs = grid.x * grid.y * grid.z` (remember: convert MLX `dispatchThreads` by dividing by `threads_per_tg`).
   - `waves = ceil(TGs / N_cores)` and `wave_eff = TGs / (waves * N_cores)` (use real CU/core counts: `80` M5 Ultra, `64` R9700 `gfx1201`, `40` Strix Halo `gfx1151`).
   - Flag any kernel with `TGs < 2 * N_cores` (or `< 4 * N_cores` when latency-bound like long-context attention!) or `wave_eff < 0.85`.
2. **Check bucket / expert skew**:
   - Log min / median / p95 / max tokens per expert (MoE) and active KV length per query (sparse attention). If `max / mean > 2.5`, tail stragglers dominate kernel wall time.
3. **Check tile padding waste**:
   - Compute `waste = 1 - (M * N) / (ceil(M/BM)*BM * ceil(N/BN)*BN)`. Flag any site with `> 10%` padding waste (shape-matched tiles).

## 3. High-ROI Fixes (Ordered)

1. **Split-N or Split-K *inside* tensor cores (NAX)** — never abandon NAX for 1-TG-per-token scalar SIMT just to raise TG count:
   - Narrow `BN` (e.g., `BN=64 → BN=32`) or add `Split-K` so `TGs >= 2 * N_cores` while keeping weight reuse across `BM` rows intact.
   - Balance multi-wave splits evenly (`11+5 → 8+8`).
2. **Eliminate MoE / sparse / causal-attention stragglers**:
   - Tile large experts along `M` (multiple `BM` tiles per hot expert) via a flat `(expert, m_tile)` work table so hot experts spread across all cores instead of looping serially (`lmg`) on one CU.
   - Use **Split-KV** for long-context attention (both prefill when `TGs <= 2 * N_cores` and `B=1` decode when `n_heads < N_cores`) and **split output/value dims** on underfilled state-space scans (e.g., `pf_gdn_scan` `32 → 64` WGs on 64-CU R9700).
   - Sort or schedule heaviest tiles first (Longest Processing Time first) so short tiles fill the tail wave cleanly.
3. **Right-size skinny shapes or fuse sibling projections**:
   - Concatenate GEMMs sharing the same input activation along `N` (e.g., `Q+K+V`, `gate+up`) to multiply `N` tiles and cut launches.
   - Give small-`M` (`B=2..16`) batched decode its own dedicated small-`M` NAX tile (`BM=16/32`) instead of running `B` serial `R=1` GEMVs or padding into `BM=64`.
4. **Feed the GPU faster from the host**:
   - Keep `asyncEval` / double-buffered command encoding ahead of GPU completion so the command queue never runs dry (`perf-lens-bubbles`, `perf-lens-drains`).

## 4. Verification Checklist

- State `TGs`, `N_cores`, `waves`, and `wave_eff` before and after for every changed dispatch.
- Confirm both microbench (paired kernel microbenchmark) AND live end-to-end throughput improve without hurting `B=1` or long-context regimes.

## 5. Known Illusions (False-Positive Traps)

- **Nominal `wave_eff ≈ 100%` Illusion**: High grid-level `wave_eff` hides both **intra-TG simdgroup starvation** (`active_sg_frac = 12.5%` when `7/8` SGs sit dead in `BM=128` at `L=128` CED replay while paying full weight decode + barriers) and **early-exit TG waste** (`dead_tg_frac ≈ 16%` in upper-bound MoE grids). *Rule*: Always report `active_sg_frac` and `dead_tg_frac` alongside `wave_eff`.
- **Off-Critical-Path Starvation Illusion**: Splitting a low-occupancy grid that executes concurrently with a heavier sibling branch (`pf_route` beside `shared_down`) yields `~0 ms` live and can steal cores from the critical path. *Rule*: Verify the underfilled kernel sits on the critical path before splitting its grid.

Related: `perf-lens-threadgroup-scheduling`, `perf-lens-occupancy`, `perf-lens-slc-residency`, `perf-lens-bubbles`, `perf-lens-drains`.
