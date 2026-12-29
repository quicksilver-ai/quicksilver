---
name: perf-lens-compute-unit
description: >-
  GPU compute-unit and tensor-core (NAX) utilization diagnostic lens. Load when
  compute-bound kernels (prefill GEMMs, attention, MoE, routers) fall short of
  hardware TFLOP/s or TOPS peaks due to wrong precision/pipe selection, tile
  padding waste, dequant ALU bottlenecks, or scalar/special-function limits.
---

# Performance Lens: Compute Unit & Tensor-Core (NAX) Utilization

Use this lens when a kernel is **arithmetic-bound** (`FLOPs / bytes > ridge_point`) yet achieves a fraction of the GPU's tensor-core peak — e.g., **M5 Ultra** (`~220 TOPS` INT8 NAX, `~110 TFLOP/s` BF16/FP16 NAX, `~25 TFLOP/s` F32 VALU), **R9700 `gfx1201`** (`191.4 TOPS` INT8 WMMA @ `16 clk/SIMD`, `95.7 TFLOP/s` BF16/FP16 WMMA @ `32 clk/SIMD`, `640 GB/s`), or **Strix Halo `gfx1151`** (`118.8 TOPS` INT8 WMMA, `59.4 TFLOP/s` BF16/FP16 WMMA, `256 GB/s`).

## 1. Compute-Unit Failure Modes to Audit

| Failure Mode | Signature | Hardware Mechanism |
|---|---|---|
| **Wrong pipe / wrong precision / dual-pass BF16 split** | Compute-bound GEMM/attention/score kernel running on BF16 NAX, F32 SIMT, or splitting F32 inputs into `hi+lo` BF16 dual-pass WMMAs when single-pass BF16 or INT8 WMMA/NAX is lossless/approved | `2×–8×` of peak tensor throughput left on the table (e.g., `hi+lo` BF16 halves R9700 peak `95.7 → 47.85 TFLOP/s` and bloats LDS past 32 KiB) |
| **Tile padding waste & ragged MoE tail tax** | Dense `M/N/K` vs `BM/BN/BK` (`> 10%` waste), or ragged MoE `tile_eff_moe ≈ P / ((P/BM + 0.5 * E_active) * BM)` | Tensor cores execute full tiles on zero-padded lanes (e.g., MoE `BM=32` with Poisson mean `16` wastes `50%` of all MoE GU compute; `BM=32→16` lifts `tile_eff` to `70%` and cuts VGPR/LDS pressure); on ragged MoE tail tiles, skipping MMA via `if (live)` still pays **100% weight-load + LUT unpack cost** across all SGs |
| **Dequant / LUT unpack serialized with MMA** | Inner K-loop runs weight LUT/unpack, `v_cndmask` lane selects, or per-32 scale-fold after MMA (`OVERLAP_LUT=0`) instead of interleaving per MMA step | Vector ALU serializes behind tensor pipe — especially acute on RDNA4 (`16-clk` INT8 WMMA), where `640/850` VALU ops in `k_q4k_wmma_pf` or `20.7%–46.6%` WMMA efficiency in `pf_gemm_*` caps achieved TOPS at ~50% of peak |
| **Lane-level duplicate compute (`>= 2×`)** | Adjacent lanes compute identical work and discard half (`ENG_H4XL` decoding 16 vals/lane to keep 8; `rope_tail` computing `cos/sin` twice per pair) | Doubles ALU/SFU and L1 traffic for zero benefit — decode 1× and `simd_shuffle_xor` or hoist across pairs |
| **Group-fold overhead vs native accumulate** | INT8 MMA + per-K-group `i32→f32` scale fold slower than native FP16/BF16 `accumulate=true` when `K_group` is small (e.g., `group=32`) | Law 5: frequent accumulator drains into vector ALU serialize the NAX pipeline |
| **Special-function / vector epilogue bottleneck** | Heavy `exp`, `rsqrt`, `sin`/`cos` (RoPE), `div`, or `Sinkhorn` loops dominating kernel time | SFU throughput is much lower than FMA throughput; redundant recomputation inside inner loops (e.g., recomputing `1.0f / periods[...]` or scaling every element before `max`) |
| **SALU / SGPR bottlenecks & EXEC-mask branch divergence** | Long scalar repeated-subtraction division loops (`312` iters), binary-tree SALU chains, or heavily masked `s_and_saveexec` wave branches (`active_lane_frac < 50%`) | Scalar ALU serializes address/control generation; divergent wave masks waste vector lanes and double branch latency |

## 2. How to Measure

1. **Compute arithmetic intensity & roofline**:
   - `AI = FLOPs / bytes_moved`. Compare against hardware ridge points: M5 Ultra (`~103 FLOP/B` BF16, `~206 OP/B` INT8), R9700 `gfx1201` (`149.5 FLOP/B` FP16/BF16, `299.1 OP/B` INT8), Strix Halo `gfx1151` (`232.0 FLOP/B` FP16/BF16, `464.1 OP/B` INT8).
   - Report `achieved_TFLOPS` and `% of peak` (`%NAX`/`%WMMA`) alongside `%DRAM_BW`.
2. **Audit tile utilization**:
   - Compute `tile_eff = (M * N * K) / (ceil(M/BM)*BM * ceil(N/BN)*BN * ceil(K/BK)*BK)` for every GEMM/attention/MoE shape. Flag `< 90%`.
3. **Check MMA / WMMA issue density (LLVM AIR / shader analyzer or ISA instruction mix)**:
   - Inspect `MMA / Metal4 Tensor Ops` count (Metal) or compute `WMMA_eff = (WMMA * clk_per_wmma) / (WMMA * clk_per_wmma + VALU)` from macro-expanded / disassembled RDNA ISA; verify the inner K-loop is not dominated by scalar unpacks, per-32 `v_cvt_f32_i32` folds, `v_cndmask` selects, or `div`/`exp` calls.

## 3. High-ROI Fixes (Ordered)

1. **Match the op to the highest-throughput valid pipe**:
   - Move eligible wide GEMMs/MoE/attention from SIMT → BF16 NAX → INT8 NAX (`2×` peak TOPS) while strictly honoring the model's exact/lossless vs. opt-in precision policy (`perf-lens-determinism-parity`).
   - Prefer native `accumulate=true` over frequent `i32→f32` group-folds when group size is tiny (Law 5); batch larger K-blocks (`FB=256`) when using INT8 NAX so the fold amortizes over 8+ MMAs.
2. **Eliminate tile padding waste (shape-matched tiles)**:
   - Pick `BM`/`BN` matched to the real model dims (`N=384 → BN=384` or `192`, `N=1024 → BN=512`, `B=4..16 → BM=16/32`).
   - Concatenate sibling projections sharing an input (`Q+K+V`, `gate+up`) along `N` to amortize input reads and eliminate skinny tiles.
3. **Keep the NAX pipe fed during unpack/epilogue**:
   - Use vectorized 4-bit/8-bit unpacks (`uint4` loads, shift/mask LUT or bitwise unpack) amortized across `BM` rows.
   - Pull invariant math out of inner loops (`max(s) * scale` instead of `max(s * scale)` when `scale > 0`; precompute `inv_period` instead of `1.0f / periods[...]`; use `precise::rsqrt` once per row).

## 4. Verification Checklist

- Report `FLOPs`, `achieved TFLOP/s` (`%` of NAX peak), `tile_eff`, and `achieved GB/s` before and after.
- Prove parity (`0-ULP` for lossless, or approved KLD/PPL gate for quantized paths) and live end-to-end gain.

## 5. Known Illusions (False-Positive Traps)

- **Masked-MMA `if (live)` Illusion**: Guarding MMA issue on empty tail rows inside a ragged MoE tile (`if (live) mma(...)`) makes compute look skipped, while every simdgroup still pays **100% of weight loads, LUT/dequant unpack, and threadgroup barriers** (e.g., `BM=128` at `L=128` CED replay wastes `87.5%` of work). *Rule*: Route small-`M` / replay shapes to a smaller `BM` tile instead of masking inside a wide tile.
- **Nominal INT8 Peak-TOPS Illusion**: Switching a kernel from BF16 NAX to INT8 NAX (`2×` nominal TOPS) can regress when `K_group` is small (e.g., `group=32`) because frequent `i32→f32` accumulator drains into the vector ALU serialize the NAX pipe (Law 5). *Rule*: Amortize group-folds across large K-blocks (`FB >= 256`) and verify achieved TOPS vs native `accumulate=true`.
