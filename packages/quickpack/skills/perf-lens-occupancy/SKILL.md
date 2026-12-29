---
name: perf-lens-occupancy
description: >-
  GPU threadgroup and simdgroup occupancy diagnostic lens. Load when profiling
  or optimizing Metal/MLX/CUDA/HIP kernels for register pressure, LLVM AIR
  private stack allocas (spills), threadgroup SRAM limits, Dynamic Caching
  contention (Apple9/10 vs Apple7/8), and loop-unroll cliffs.
---

# Performance Lens: Occupancy

Use this lens to verify **how many simdgroups and threadgroups can execute concurrently per GPU core** without spilling registers to thread-local stack memory or starving L1/Dynamic Caching SRAM.

## 1. Occupancy Killers to Audit

| Killer | Signature | Hardware Mechanism |
|---|---|---|
| **Private stack spill (`alloca`)** | `Private Alloca > 0 B` in shader/IR analysis or surviving `alloca [...]` / `%class.anon` in `xcrun metal -O2/-O3 -S -emit-llvm` | Dynamically indexed local arrays, `[&]` C++ lambdas capturing locals, or local `const float lut[N]` without `constant` qualifier fail SROA and spill to thread-local stack (L1/DRAM!) — e.g., `hc_v2_mix.metal` had `16` allocas = `532 B/thread`; `attn_flash` `372 B`. *(Note: Metal 4.0 `alloca i8, i64 %N` from `get_*_cooperative_tensor` is normal AIR intrinsic scaffolding lowered to registers by AGX; distinguish it from user-array/lambda `alloca`s, and fixed-offset `thread uint*` type-punning is usually SROA-safe.)* |
| **Worst-branch PSO register watermark** | Multi-branch specialization (`tr==1`, `tr==2`, `tr==3..4`) inside one PSO | Metal allocates the **worst branch's** register watermark to every thread even when 80% execute the light branch — split PSOs or use function constants when register disparity `> 1.5×` |
| **TG-size cliff (`1024` or `<= 64`)** | `TG = 1024` (32 SGs) or `TG <= 64` | `TG = 1024` locks **1 TG/core** and often leaves 50–75% of threads idle on tail passes (e.g., `D=5120` elementwise passes); `TG <= 64` hits max-TGs/core before filling simdgroups. Sweet spot is usually **`128–512` threads/TG** |
| **Register-file cliff / hoisting trap** | `Est Live Regs` huge (`> 128` 32b regs/thread), or `pso_max_threads_per_tg < 1024` (`384/448/512/640`) on `Apple7/8` | Hoisting an L1-resident table or deep software-pipelining (`raw[]` + `nxt[]` + `dw[]` + `fr[]`) drops active simdgroups/core and destroys latency hiding |
| **Dynamic Caching SRAM bloat (`Apple9/10`)** | High `staticTGBytes` (`16–32 KiB`) combined with high registers | On M3/M4 (`64 KiB`) and M5 (`96 KiB`), registers + TG SRAM + L1 share **one unified pool**; `1024` `maxTotalThreadsPerTG` can still hide severe register/L1 starvation |
| **Fixed TG SRAM / per-CU LDS partition cliff (`Apple7/8`, AMD `RDNA3.5/4`)** | `staticTGBytes > 8,192 / 10,922 / 16,384 B` (Apple7/8) or **`LDS > 32,768 B`** on RDNA3.5/4 (`64 KiB` LDS/CU) | Fixed 32 KiB TG SRAM drops TGs/core `4→3→2→1`; on RDNA3.5/4 (`gfx1151`/`gfx1201`), crossing `32,768 B` — even by `512 B` (`33,280 B`) — forces max **1 WG/CU (`2 waves/SIMD`)**, halving latency hiding; mutually exclusive branch arrays or tiny heterogeneous tail segments (`0.5%` of WGs) bloat LDS for the entire grid unless aliased or split |
| **RDNA VGPR granule cliff (`gfx1151`/`gfx1201`)** | High VGPR count (`200–256` VGPRs) in AMDHSA kernel descriptor | RDNA3.5/4 has `1,536 VGPRs/SIMD32` (`8`-VGPR granule on `gfx1201`, `12/24` on `gfx1151`); crossing `192`/`224`/`240` drops waves/SIMD from `8→6→5` |
| **Over-unrolling explosion** | Full `#pragma clang loop unroll(full)` on nested MMA/load loops balloons live SSA ranges | Unrolling helps small scalar loops (eliminating `alloca`), but over-unrolling big MMA loops bloats live registers and causes cross-gen regressions (`0.38×` on M5 Max vs `+3×` on M1/M2) |

## 2. How to Measure (On Target Hardware — Never Guess!)

1. **Run static shader / IR analysis** (LLVM AIR / `ptxas --verbose` / `llvm-readelf --notes` on the target toolchain):
   - Record `Static TG SRAM` (`B` and `% of unified SRAM pool`), `Disjoint TG Reclaimable`, `Est Live Regs (32b)`, `Private Alloca (B)`, and `pso_max_threads_per_tg`.
2. **Inspect LLVM AIR directly for surviving allocas**:
   - `xcrun -sdk macosx metal -std=metal4.0 -O2 -S -emit-llvm kernel.metal -o kernel.ll && grep -n "alloca " kernel.ll`
   - Any non-trivial `alloca` with dynamic `getelementptr` inside a hot loop is a **red-alert stack spill**.
3. **Reflect actual hardware PSO / AMDHSA kernel descriptor & estimate SRAM**:
   - **Metal**: Query `pso.maxTotalThreadsPerThreadgroup`, `pso.threadExecutionWidth`, `pso.staticThreadgroupMemoryLength` on the target GPU (`Apple7/8` vs `Apple9/10`).
   - Estimate per-TG unified SRAM footprint on `Apple9/10`: `tg_sram_est = live_regs * tg_threads * 4 + staticTGBytes` vs `96 KiB` (M5) / `64 KiB` (M3–M4) to gauge concurrent TGs/core and remaining L1 headroom.
   - **AMD ROCm / HSA / HIP**: Parse `llvm-readelf --notes *.hsaco` or the 64-byte `amdhsa_kernel_descriptor_t` header in raw `.bin` kernels (`group_segment_fixed_size`, `private_segment_fixed_size` scratch spill, `compute_pgm_rsrc1` `granulated_workitem_vgpr_count`) and check both `floor(65536 / LDS)` WGs/CU and `floor(1536 / alloc_vgprs)` waves/SIMD.

## 3. High-ROI Fixes (Ordered)

1. **Eliminate surviving `alloca`s (`Private Alloca → 0 B`)**:
   - Never pass `thread T*` array pointers through helper lambdas if it defeats SROA.
   - Replace dynamically indexed tiny register arrays (`x[i]`, `s[4][8]`, `dw[6]`) with unrolled small loops or explicit scalar/vector registers (`uint4 s0, s1, s2, s3`).
2. **Pack registers to their true precision**:
   - If intermediate values are already rounded to `bf16`/`fp16` (e.g., `float(T(...))`), store them packed in `uint4` (`8 × bf16 = 4 regs`) instead of `float[8]` (`8 regs` — cuts register footprint **2×** and enables 16-byte coalesced stores!).
3. **Accumulate on-the-fly instead of holding full arrays live**:
   - Stream K-way gathers (`dw[0..K-1]`) directly into an 8-element accumulator instead of holding all `K` vectors (`24` regs) live simultaneously.
   - Drop software-pipelining buffers (`nxt[]`, `fr[]`) whenever occupancy (multiple TGs/SGs per core) hides memory latency better than register-heavy double buffering.
4. **Shrink & alias threadgroup SRAM**:
   - Alias disjoint-phase TG buffers inside a `union` (`24 KiB → 8 KiB`).
   - Use XOR bank-conflict swizzling instead of `+8` row padding so SMEM stays at powers of two (`12 KiB → 8 KiB`).
   - Keep `const`/`L1`-resident small per-row parameters (e.g., 3 MB shared across 4 lanes of a row) in L1 or `simd_shuffle`-shared rather than duplicating 44 floats in every lane's registers.
   - On AMD RDNA3.5/4, drop `LDS` cleanly below `32,768 B` (`1→2–3 WG/CU`) by shrinking `BK`/`TM` (e.g., `BK: 512→256`), splitting out rare higher-LDS tail segments (e.g., `Q8_0` segment in a `Q4_0` fused GEMM), or narrowing histogram bins (`u32 → u16`).
5. **Gate cross-generation tuning**:
   - Never ship an unconditional unroll pragma across `Apple7/8` and `Apple9/10` without checking both families via paired microbenchmarks.

## 4. Verification Checklist

- Show before/after `Private Alloca (B)`, `Est Live Regs`, `Static TG SRAM`, `pso_max_threads_per_tg`, and paired kernel microbenchmark speedup + `bit_exact: true`.
- Confirm live end-to-end gain on target hardware.

## 5. Known Illusions (False-Positive Traps)

- **Pre-Backend AIR `Private Alloca` vs. AGX Live-Register Blowup Illusion**: `xcrun metal -S -emit-llvm` runs *before* Apple's AGX backend. Driving small fixed-size AIR allocas to `0 B` via aggressive loop unrolling can explode `Est Live Regs` `> 4×` (`hc_v2_mix_opt`: `532 B → 0 B` alloca, `Est Live Regs 782 → 3,464`) and drop DRAM software-pipelining (`nxt[]`), regressing `-256` to `-1,140 tok/s`. *Rule*: Never chase AIR `Private Alloca` in isolation; reject any rewrite that spikes `Est Live Regs` `> 2×` or drops prefetch without a paired kernel microbenchmark win.
- **Metal 4.0 `cooperative_tensor` Scaffolding `alloca` Illusion**: `alloca i8, i64 %N` emitted by `get_*_cooperative_tensor` is normal Metal 4.0 AIR intrinsic scaffolding lowered into registers by AGX, not a thread-local stack spill. *Rule*: Distinguish intrinsic `alloca i8` scaffolding from real user-array / `[&]` lambda `alloca`s.
- **Full-Model-First Verification Illusion**: Testing shader rewrites directly via multi-minute full-model runs instead of fast paired kernel microbenchmarks wastes hardware time and masks kernel regressions in full-model noise. *Rule*: Prove `bit_exact: true` + paired kernel microbenchmark speedup first.
- **LUT-MMA Interleaving Cliff Illusion**: Interleaving LUT/dequant unpack with NAX MMA steps (`OVERLAP_LUT=1` in `gather_qmm_i8_mxfp4`) to hide ALU latency extends live ranges across `cooperative_tensor` accumulators, smashing M5's unified SRAM/register pool (`-2,726 tok/s` / `+1.13 s` live regression!). *Rule*: Keep sequential unpack→MMA phases separate when accumulators already saturate per-thread register budgets unless a paired kernel microbenchmark proves a win.

Related: `perf-lens-threadgroup-scheduling`, `perf-lens-starvation`, `perf-lens-stalls`, `kgdag-air-zero-overhead`.
