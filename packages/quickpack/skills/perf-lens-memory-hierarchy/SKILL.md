---
name: perf-lens-memory-hierarchy
description: >-
  Memory-hierarchy, DRAM bandwidth, coalescing, bank-conflict, and SLC
  residency diagnostic lens. Load when analyzing bandwidth-bound kernels,
  DRAM traffic amplification, standalone dequant/requant passes, SLC working-set
  overflows (e.g., atomic scatter buffers), or shared-memory bank conflicts.
---

# Performance Lens: Memory Hierarchy & SLC Residency

Use this lens to audit **every byte moved across DRAM/GDDR6, SLC/Infinity Cache (MALL), L1, and Threadgroup SRAM / LDS**. On Apple Silicon (`M5 Ultra` ~1.065–1.2 TB/s, ~96 MB SLC) and AMD RDNA (`R9700 gfx1201` 640 GB/s GDDR6, 64 MB Infinity Cache/MALL; `Strix Halo gfx1151` 256 GB/s LPDDR5X, 32 MB MALL), eliminating one unnecessary DRAM pass almost always beats ten micro-ALU tweaks.

## 1. Memory-Hierarchy Failure Modes to Audit

| Failure Mode | Signature | Concrete Example / Physics |
|---|---|---|
| **SLC / Infinity Cache (MALL) capacity overflow** | Working set (`L × D × bytes` or activation slab `ACT_FFN_GU`) exceeds ~85% of SLC/MALL (~80 MB M5 Ultra, ~54 MB R9700, ~27 MB Strix Halo) | `DET_I32` won `+119 tok/s` on Qwen4 (`D=2048`, 134 MB across 64L), but washed out (`-0.34 ms`) on a wider model (`D=5120`, 361 MB = 3.8× SLC) because `int32` atomic RMW spilled to DRAM; on R9700, a `40.9 MB` F32 `ACT_FFN_GU` slab evicts to GDDR6 while streaming `149.5 MB` of weights through 64 MB IC (`272 GB` wasted @ 16K) |
| **Uncached host-coherent / PCIe GTT read amplification (discrete GPUs)** | Multi-WG GEMM reads host-coherent GTT (coherent pinned/GTT system memory) directly across every N-tile instead of staging once into VRAM | `pf_gemm_bf16_ple_c512` reading a `4 MiB` GTT buffer `160×` across N-tiles (`640 MiB` uncached PCIe reads) took **`228 ms`**, dropping to **`~1 ms`** once staged into GDDR6 VRAM |
| **DRAM traffic amplification (redundant passes)** | Intermediate tensor written to DRAM and immediately read back by the next kernel (or F32 KV cache vs FP16/BF16) | Standalone `dequant`, `requant`, `astype`, `concat`, `transpose`, `rowcopy`, `moe_combine`, unfused `hc_expand + norm`, multi-pass norm reloads, or F32 KV (`2×` DRAM + VRAM OOM vs FP16/BF16) |
| **Sub-peak coalescing / inverted lane mapping** | `Max Vec Load < 16 B`, `vec<bf16, 4>` stores instead of `uint4`, or **adjacent lanes striding `>= 64 B` apart** (`c = lane % 4` across `1,152 B` rows in `dec_moe_fp4_down`, or `i0 = tid * C` in `topk`) | Adjacent lanes (`lane`, `lane+1`) MUST access adjacent addresses (`stride <= 16 B`) to coalesce into 128 B cache lines; inverted lane-to-dimension mapping causes `4–8×` cache-line overfetch. *(Note: `< 16 B` loads on SLC-resident tensors bottleneck LSU/L1 issue rate, not DRAM GB/s.)* |
| **Intra-kernel / cross-TG read amplification (`read_amp`)** | Single kernel reads an out-of-SLC tensor `K×` times (`topk` 6 passes, or 4 independent TGs re-reading the same value tensor) | Multiplies DRAM traffic `K×` even with zero extra kernel launches — always include `read_amp` in `bytes_moved` |
| **Weight re-reads across rows / tokens** | `B` serial `R=1` GEMVs or scalar SIMT re-reading weights `B×` times instead of sharing weights across `BM` rows | Batched decode (`B=4..16`) stuck at ~110 tok/s instead of scaling 2× to ~255 tok/s (~860 GB/s effective) |
| **SMEM / LDS bank conflicts** | `>= 4`-way stride-verified bank collisions (`SMEM_POW2_BANK_CONFLICT`, ~1.28× penalty; RDNA 32 banks × 4 B = `128 B` modulus, 8-lane `b128` / 16-lane `b64` phases) | Power-of-two SMEM/LDS row strides (`128 B`, `256 B`) without XOR swizzling or padding (e.g., 8-way max conflicts on `ds_load_b128`/`ds_store_b128` in Flash-GQA; 2-way `col` vs `col+8` on `ds_load_b64`) |
| **L0/L1 Instruction-Cache (I$) thrashing & code-size bloat** | Heavily unrolled kernel binaries `> 16–32 KiB` or per-layer active code `>>` L0 I$ (e.g., `pf_gemm_mtp_qsa_in_c512` `29–35 KiB`, `~200 KiB`/layer vs RDNA4 `32 KiB` L0 I$; `k_postnorm` `13.3 KiB` nearing unguarded `16 KiB` `KSLOT`) | Unrolling multiple `nt` versions × full K-loops bloats code past L0 I-cache, adding front-end fetch stalls and risking silent `KSLOT` descriptor overwrites |
| **Static VRAM / host RSS dead-buffer waste** | `1–10 GiB` of unused tensors or KV slots permanently allocated | Retaining `~2.0 GiB` dead pre-repack `Q8_0`/`F32` tensors in 32 GiB VRAM + `22 GiB` un-`munmap`ped Shard-1 host RSS, or allocating 16 KV slots (`9.64 GiB`) in 1-slot CLI (`9.04 GiB` wasted) — directly caps max context & CB concurrency |

## 2. How to Measure

1. **Write the exact byte budget first**:
   - `bytes_moved = sum(input_bytes) + sum(output_bytes)` (real accessed bytes, not allocated capacity).
   - `bw_floor_ms = bytes_moved / (1.065e12)` (M5 Ultra practical floor ~`950–1,065 GB/s`).
   - `achieved_bw = bytes_moved / kernel_ms`. Any memory-bound kernel below **75–85% of practical floor** (`< 750–800 GB/s` on M5 Ultra) has real headroom.
2. **Check SLC / MALL residency & PCIe/GTT staging before designing scatter/cache/scratch kernels**:
   - Compute `working_set_mb = rows × cols × elem_bytes / 1e6`. Compare directly against target cache (`~96 MB` M5 Ultra, `~48 MB` M5 Max, `64 MB` R9700 IC/MALL, `32 MB` Strix Halo MALL).
   - On discrete GPUs (KFD/ROCm/CUDA), audit every kernel pointer for host-coherent GTT / pinned system memory (coherent pinned/GTT system memory) — any buffer read `>1×` by GPU workgroups MUST be staged into device VRAM first.
3. **Inspect static vectorization & SMEM layout** (LLVM AIR / shader analyzer / `nvdisasm` / `llvm-objdump`):
   - Inspect `Max Vec Load`, `Loop Global Loads` (`strided_or_gather` vs `vec_coalesced`), `bank_conflict_arrays`, and `bank_conflict_details`.

## 3. High-ROI Fixes (Ordered)

1. **Eliminate full DRAM round-trips (fusion & direct-write)**:
   - Dequantize weights in registers/TG inside the GEMM/GEMV; quantize activations in the producer's epilogue (fused prologue/epilogue kernels).
   - Write directly into destination slices (`write_into`) instead of allocating + concatenating.
   - Fold adjacent elementwise/norm/residual passes (`hc_v2_mix`, state-commit-into-prologue, register-caching multi-pass norms, fusing `SwiGLU+Q8_1` into `ffn_gu`).
   - Stage host-coherent GTT / PCIe inputs into device VRAM once before multi-WG GEMMs, and store long-context KV / large intermediates in FP16/BF16 when precision-cleared.
2. **Sub-chunk when working set > SLC** *(load `perf-lens-slc-residency` for deep LLC working-set sizing, row/expert strip-mining, phase-overlay address reuse, and 2D tile-swizzle scheduling)*:
   - For atomic scatter (`DET_I32`), scratch norms, or wide residual mixes where `L × D × bytes > 0.85 × SLC`, slice along `L` (e.g., `L_chunk = 4,096` → `84 MB < 96 MB`) so hot RMW/reused buffers stay SLC-resident and peak memory drops `4×`.
3. **Widen to 128-bit (`uint4`) coalesced memory transactions**:
   - Pack `8 × bf16` into `uint4` for both loads AND stores; align inner dimensions so contiguous lanes access contiguous 64–128 B cache lines.
   - Keep small constant LUTs (`<= 256 B`) in constant/L1 cache rather than register `simd_shuffle` LUTs (Law 4).
4. **Fix SMEM bank conflicts, I-cache bloat, and dead VRAM/RSS**:
   - Prefer XOR swizzling over `+8` row padding so `staticTGBytes` does not cross an occupancy boundary (`perf-lens-occupancy`).
   - Keep hot kernels within L0 I-cache (`<= 16–24 KiB` on RDNA4) by avoiding redundant unrolled copies, and add build-time static asserts on fixed code-slot sizes (`KSLOT`).
   - Free/overwrite pre-repack weight buffers, `MADV_DONTNEED`/`munmap` host weight shards after VRAM upload, and size KV allocations to actual runtime `n_slots`.

## 4. Verification Checklist

- Report exact `bytes_moved`, `bw_floor_ms`, `achieved_GB/s` (`%` of floor), and `working_set_MB / SLC_MB` before and after.
- Confirm peak memory (`peak_footprint_gb`) stays flat or improves.

## 5. Known Illusions (False-Positive Traps)

- **Cross-Model SLC Residency Transfer Illusion**: A scatter/atomic trick that wins big on a narrower model can wash out on a wider model when `L × D × bytes` overflows SLC (`DET_I32`: `+119 tok/s` on Qwen4 `D=2048` vs `-0.34 ms` wash on a wider `D=5120` model, where `y_acc = 361 MB = 3.8×` M5 Ultra's `~96 MB` SLC, turning SLC atomics into DRAM RMW). *Rule*: Compute `working_set_MB / SLC_MB` for the *target* model's exact dims before porting any cache-sensitive optimization.
- **DRAM-BW Illusion on SLC-Resident Tensors**: Flagging `< 16 B` loads (`vec<bf16,4>` vs `uint4`) on an SLC-resident buffer as a "DRAM bandwidth bottleneck" misdiagnoses the limiter — the true cost is LSU/L1 issue rate, not DRAM GB/s. *Rule*: Classify every tensor as DRAM-resident vs. SLC-resident in the byte budget.
