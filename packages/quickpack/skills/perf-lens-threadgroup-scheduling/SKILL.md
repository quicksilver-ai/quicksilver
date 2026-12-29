---
name: perf-lens-threadgroup-scheduling
description: >-
  GPU threadgroup scheduling, grid geometry, per-regime TG sizing, work
  partitioning, and concurrent-encoder co-scheduling diagnostic lens. Load when
  designing, porting, unifying, or optimizing Metal/KGDAG/NAX/ROCm/CUDA kernels
  across decode (M=1), verify (M=2..16), and prefill (M>=64) to catch
  under-split grids (e.g. 32 TGs on 80 cores), M=1 vs M>=2 TG-size cliffs,
  heterogeneous TG stragglers, cross-chip core-count traps (40c vs 80c), and
  unnecessary serial barriers between disjoint small-grid dispatches.
---

# Performance Lens: Threadgroup Scheduling

Use this lens to audit **how work is partitioned into threadgroups, mapped onto grid axes, sized per `M`-regime, and co-scheduled on GPU cores**. Occupancy (`perf-lens-occupancy`) tells you how many TGs *can* fit on one core; starvation (`perf-lens-starvation`) tells you cores went idle; **threadgroup scheduling** is the design & port layer that decides *how many TGs exist, how wide each TG is, which work goes into each TG, and what runs alongside it*.

## 1. Threadgroup Scheduling Failure Modes to Audit

| Failure Mode | Signature | Concrete Example & Hardware Physics |
|---|---|---|
| **Under-split output granularity (`RPS` / `rows_per_tg` too large at small `M`)** | `TGs < 2 × N_cores` at `M = 1` despite plenty of independent output rows `N` | `RowExactBf16GemvCore` `r1_rps4` (`E=256`, 8 rows/TG) launched **32 TGs on 80-core M5 Ultra** (40% of chip, 40×/tok!). Switching to `R1Rps1` (`256` TGs = `3.2` waves) saves `~80–150 µs/tok`. Similarly, `encodeMoeRotRouterGate` (`1 + 256/8 = 33` TGs at `M=1`) leaves 47/80 cores idle on HINT8/HINT4L. |
| **Cross-chip core-count blindspot (`40c` smaller GPU hides `80c` target starvation)** | Grid has `32–48` TGs: looks `80–100%` full on a 40-core GPU, but stalls at `40–60%` on an 80-core GPU | Timing on a smaller GPU shows near-full wave efficiency while the wider target GPU loses half its cores and memory-level parallelism. **Always evaluate `TGs / N_cores` against the widest target GPU (`80c` M5 Ultra, `64c` R9700, `170+ SM` NVIDIA).** |
| **Single TG geometry forced across `M = 1` and `M >= 2` regimes** | A wide TG (`NT = 1024`, 32 SGs) or fixed `RPS` wins `M = 1` yet regresses `M = 2..16` verify (or vice versa) | `GdnOq4eDecodeStepCore` 32-SG coalesced `float4` (`NT=1024`) won `M=1` (`-13.6 µs/tok`) by adding intra-head MLP, yet regressed `M=4` (`+11.9%`) and `M=8` (`+18.4%`) because `grid.y = M` already filled the cores and `NT=1024` locked 1 TG/core. **Fix:** gate `NT=1024` strictly to `M == 1` (`kMaxS == 1`) and keep 16-SG for `M >= 2`. |
| **Silent schedule regression during kernel port / KGDAG unification** | Unified core replaces per-regime `RPS`/`NO`/`BM`/`BN`/`TG` or flattens `grid` axes without keeping the fastest served schedule | Dropping `RPS` tiers (`HcL1Unified`: `RPS=1` hoist `M=1..2`, `RPS=2` `M=3`, `RPS=4` `M=4..8`) or forcing a single `NO` tile across `M=1..16` passes 0-ULP parity while quietly losing 10–40% speed. |
| **Heterogeneous TG straggler (mixed-role grid)** | One TG performs a heavier/different role (e.g., TG `0` does FWHT rotation + gate while TGs `1..K` do matvec; or 1 TG handles shared expert while peers handle routed experts) | Entire dispatch waits for the slowest role; splitting only the light role yields 0 gain if the single heavy TG dominates wall time. Measure both role durations separately. |
| **1-TG / tiny-grid serial bottleneck** | Single-TG reduction or TopK (`grid = (1, M, 1)`, e.g. `encodeMoeRouterSoftmax` 40×/tok = `~232 µs/tok`) sits alone between two full-encoder barriers | 79 of 80 cores sit completely idle during every tiny-grid launch unless fused into the producer/consumer or overlapped with an independent sibling dispatch. |
| **Missed concurrent co-scheduling in a single encoder** | Disjoint-output small-grid dispatches separated by an unnecessary `memoryBarrierBuffers()` | Running `encodePrepIdxQ` concurrently with `encodeOq4ePrepQk` + `cand_kraw` slice (or `encodeMoeRouterSoftmax` alongside `shared_gate_up`, or GDN `out_proj` alongside conv-state copy) overlaps small grids onto idle cores with zero extra barriers. |
| **Bad intra-TG vs cross-TG split (extra SMEM + barriers)** | Work split across too many SGs inside a TG forces cross-SG SMEM staging and `2` barriers per K-tile instead of 1-SG `simd_shuffle_xor` | `HcL2UnifiedCore .q8g64` spent 17.4 KiB SMEM + 2 barriers vs `.hint8`'s `u2v` 32-lane register-shuffle reduction (`0` weight SMEM, `1` barrier). |
| **Suboptimal grid axis order / missing LPT or 2D swizzle** | Naive `(m_tile, n_tile)` linear walk thrashes SLC/L2 or launches heavy MoE/causal tiles last in the tail wave | Group-M / Morton swizzle improves SLC/L2 hit rate (`perf-lens-slc-residency`); Longest-Processing-Time-first (LPT) scheduling puts hot MoE experts or long causal KV blocks in wave 1 so short tiles fill the tail. |

## 2. How to Audit Every Kernel & Forward Pass (Mandatory Table)

Before shipping a new kernel, refactor, or optimization pass, build a **Threadgroup Schedule Table** across **every served `M` regime** (`M = 1`, `M = 2..8`, `M = 9..16`, `M = 64..4096+`) for the **target GPU** (`N_cores = 80` on M5 Ultra, `40` on M5 Max, `64` on R9700, `40` on Strix Halo):

1. **Record for every hot launch**:
   - `grid = (gx, gy, gz)` → `TGs = gx * gy * gz`
   - `tg = (tx, ty, tz)` → `NT = tx * ty * tz`, `SGs = NT / simd_width`
   - `waves(target) = ceil(TGs / N_cores)` and `wave_eff(target) = TGs / (waves * N_cores)`
   - `TGs_per_core_cap = min(max_tgs_by_regs, max_tgs_by_smem, floor(max_threads_per_core / NT))`
   - `barriers_per_k_iter` and `can_co_schedule_with` (disjoint sibling dispatches in the same encoder).
2. **Flag automatically**:
   - Any decode (`M=1`) critical-path kernel with `TGs < 2 × N_cores` (on M5 Ultra: **`TGs < 160`**) when output dimension `N` or `K` can be split further.
   - Any `NT >= 1024` (32-SG) kernel launched at `M >= 2` where `TGs` already exceeds `N_cores`.
   - Any `grid = (1, M, 1)` kernel bracketed by barriers on both sides that has a disjoint sibling dispatch nearby.
   - Any multi-role grid where `TG 0` does different work from `TGs 1..K`.
   - Any unified/ported kernel whose `(grid, tg, RPS, NO, BM, BN)` differs from the fastest existing served trunk variant at ANY `M` in `{1, 2, 4, 5, 8, 16, 64, 512, 4096}`.

## 3. High-ROI Threadgroup Scheduling Patterns (Ordered)

1. **Match output granularity (`RPS` / `NO` / `BN`) to target core count at `M = 1`**:
   - For bandwidth-bound `M = 1` GEMVs (`N = 256..8192`), pick `RPS` / `rows_per_tg` so `TGs >= 2–4 × N_cores` (`160–320` TGs on M5 Ultra) while keeping `K`-reduction inside 1 SG (`simd_sum` / `simd_shuffle_xor`, 0 cross-SG barriers) and `NT` in `128–256`.
   - Only use Split-K when `N` itself is too small (`N < 2 × N_cores`) and the atomic/merge pass stays strictly inside SLC (`perf-lens-slc-residency`).
2. **Specialize TG geometry strictly by `M`-regime via one policy owner**:
   - Put the regime split (`M == 1` vs `M == 2..4` vs `M == 5..8` vs `M == 9..16` vs `M >= 17`) in a **single dispatch/policy owner** that drives runtime launch, load-time FC prewarm (`rt_jit == 0`), and scratch sizing.
   - Example: `GdnOq4eDecodeStepCore` uses `32-SG float4` (`NT=1024`) **only** when `kMaxS == 1` (`M == 1`), and `16-SG` (`NT=512`) for `M >= 2`.
3. **Co-schedule disjoint small-grid kernels inside the same concurrent encoder**:
   - Group independent small-grid ops (e.g., `RouterSoftmax` + `shared_gate_up`, `PrepIdxQ` + `PrepQk` + `sliceCopy`, `out_proj` + `conv_copy`) between a single producer barrier and a single consumer barrier.
   - Verify disjoint write sets (no WAR/WAW hazards) before dropping a barrier (`perf-lens-drains`).
4. **Fuse tiny 1-TG auxiliary kernels or eliminate cross-SG barriers**:
   - Prefer 1-SG register-shuffle reductions (`simd_shuffle_xor`) over cross-SG SMEM reductions when each output row/channel fits in 32 lanes.
   - Where 1-TG softmax/TopK is bracketed by barriers 40×/tok, overlap it with `shared_gate_up` / `x_rot` or fuse it into the router epilogue when exactness permits.
5. **Split or balance heterogeneous TG roles**:
   - Never let 1 special TG (`TG 0`) serialize a 256-TG matvec; either split `TG 0`'s work across multiple TGs (e.g., `D/256 = 8` FWHT TGs instead of `1`) or verify `TG 0` is strictly faster than the parallel matvec TGs.
6. **Preserve grid geometry and swizzle verbatim when porting**:
   - Lift the fastest existing `(grid, tg, RPS, tile_swizzle, LPT_order)` verbatim before parameterizing hooks (`kernel-port-speed`, `kgdag-architecture`). Never alter TG count or `NT` "for cleanliness" without full-range paired timing on the target chip.

## 4. Verification Checklist

- Show before/after `(grid, tg, TGs, waves, wave_eff)` on the **target GPU** (`N_cores`, NOT just a smaller dev GPU!) across **all served `M` regimes** (`M = 1`, `2..8`, `9..16`, `64+`).
- Run a **full-range paired hardware gate** (`M = 1, 2, 4, 5, 8, 16` + prefill shapes if touched) proving zero regression (`<= +0.25%` noise band) at every regime — explicitly catching `M = 1` wins that regress `M = 4/8`.
- Confirm **0-ULP bit-exact parity** (`perf-lens-determinism-parity`) and zero occupancy regression (`perf-lens-occupancy`).

## 5. Known Illusions (False-Positive Traps)

- **Smaller-GPU Core-Count Illusion (`40c` vs `80c`)**: A `32–40` TG kernel measures fine on a 40-core GPU (`80–100%` wave efficiency), hiding a **2× core-starvation bug** on an 80-core target GPU. *Rule*: Always compute `TGs / N_cores` for the widest target GPU on paper before benchmarking.
- **`M = 1` Microbench Transfer Illusion**: Tuning `NT = 1024` (32 SGs) or aggressive `Split-K` on `M = 1` alone and applying it unconditionally to `M = 2..16` causes double-digit verify regressions (`+11.9%` at `M = 4`, `+18.4%` at `M = 8`). *Rule*: Every TG-schedule change MUST be timed across `M = 1, 2, 4, 5, 8, 16` and gated strictly to the regimes where it wins.
- **More-TGs-Always-Wins Illusion**: Splitting a compute-bound or weight-reusing GEMM into tiny `BN`/`BM` tiles just to raise TG count destroys NAX tile reuse and multiplies DRAM activation reads (`perf-lens-memory-hierarchy`, `perf-lens-compute-unit`). *Rule*: Raise TG count via narrower `RPS`/`NO` only when `TGs < 2 × N_cores` AND activation reads stay L1/SLC-resident.
- **Hidden-Straggler Split Illusion**: Splitting `32` router TGs into `256` TGs inside a heterogeneous grid (`TG 0` = serial FWHT + `TGs 1..N` = router) gains nothing if `TG 0` takes longer than the 32 router TGs did. *Rule*: Check per-role TG work balance before and after splitting.

Related: `perf-lens-starvation`, `perf-lens-occupancy`, `perf-lens-stalls`, `perf-lens-slc-residency`, `perf-lens-drains`, `kernel-port-speed`, `kgdag-architecture`.
