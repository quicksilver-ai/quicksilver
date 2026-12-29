---
name: perf-lens-memory-hierarchy
description: >-
  Memory-hierarchy, DRAM bandwidth, coalescing, bank-conflict, and SLC
  residency diagnostic lens. Load when analyzing bandwidth-bound kernels,
  DRAM traffic amplification, standalone dequant/requant passes, SLC working-set
  overflows (e.g., atomic scatter buffers), or shared-memory bank conflicts.
---

# Performance Lens: Memory Hierarchy and SLC Residency

Use this lens to audit **every byte that moves between DRAM, the last-level cache (Apple SLC, AMD Infinity Cache), L1 and threadgroup memory**. Removing one unnecessary DRAM pass is usually worth more than many small ALU changes.

Do not take a bandwidth floor or a cache size from a spec sheet. Measure them on the box. On M5 Ultra, `docs/METAL-EPIC.md` ("Evidence for every performance decision") shows that the floor depends on the kernel type: light memory streams over a wide grid can stay at about 340 GB/s while heavier kernels reach about 1,030 GB/s. It also says that the SLC cliff starts between 64 and 96 MiB for a single read stream.

## 1. Failure modes to audit

| Failure mode | Signature | Mechanism |
|---|---|---|
| **Last-level cache overflow** | A working set (`L × D × bytes`, or an activation slab) larger than the measured cache knee | A trick that wins on a narrow model can lose on a wider one. Example: an `int32` atomic scatter accumulator that fits the cache for a small hidden size spills to DRAM read-modify-writes for a larger one. |
| **Uncached host-coherent reads (discrete GPUs)** | A multi-workgroup GEMM reads host-coherent (GTT or pinned system) memory directly across every N tile | Each tile reads over PCIe again. Stage the buffer into device memory once. |
| **DRAM round trips** | An intermediate tensor is written to DRAM and read back at once by the next kernel, or kept in F32 when F16/BF16 is cleared | Standalone dequant, requant, `astype`, `concat`, transpose, row copies, MoE combine, unfused norms, or multi-pass norm reloads. |
| **Poor coalescing or inverted lane mapping** | Loads narrower than 16 B, `vec<bf16, 4>` stores instead of `uint4`, or adjacent lanes 64 B or more apart | Adjacent lanes must touch adjacent addresses to share cache lines. An inverted lane-to-dimension mapping fetches many more cache lines than it uses. Narrow loads on cache-resident tensors limit the load issue rate, not DRAM bandwidth. |
| **Read amplification inside a kernel** | One kernel reads a tensor that is not cache-resident several times (multi-pass top-k, or several threadgroups reading the same values) | DRAM traffic grows by the read count with no extra launch. Count the repeats in the byte budget. |
| **Weight re-reads across rows or tokens** | `B` serial one-row GEMVs, or scalar code that reads the weights `B` times | Sharing a weight pass across rows saves reads. More rows per pass is not always better: measure. In one case, two passes of a 4-row kernel beat one pass of an 8-row kernel, because the 5-8 row kernel owned 2 columns per pass, not 4. A memory-bound LM head was the exception. |
| **Threadgroup-memory or LDS bank conflicts** | Power-of-two row strides in threadgroup memory | For NAX threadgroup tensors, a row stride of 64 or 128 causes bank conflicts (`docs/METAL-EPIC.md`, "NAX kernel rules on Apple10"). Pad the stride or swizzle, and measure. |
| **Instruction-cache pressure and code size** | Very large unrolled kernel binaries | Several unrolled copies of full K loops can exceed the instruction cache and add front-end stalls. |
| **Dead device or host memory** | Gigabytes of unused tensors or KV slots kept allocated | Pre-repack weight copies kept after the repack, host weight shards still mapped after upload, or KV slots sized for more requests than the mode serves. This caps the context length and concurrency. |

## 2. How to measure

1. **Write the byte budget first:**
   - `bytes_moved = sum(input_bytes) + sum(output_bytes)`, counting accessed bytes and read repeats, not allocated capacity.
   - `bw_floor_ms = bytes_moved / measured_floor_bytes_per_s`, where the floor is measured on the box for this kind of kernel.
   - `achieved_bw = bytes_moved / kernel_time`. A memory-bound kernel well below the measured floor has headroom.
2. **Check cache residency and host staging before you design scatter, cache or scratch kernels:**
   - `working_set = rows × cols × elem_bytes`. Compare it with the cache knee measured on the target (an M-sweep; see `perf-lens-slc-residency`).
   - On discrete GPUs, check every kernel pointer for host-coherent memory. Stage any buffer that workgroups read more than once into device memory.
3. **Inspect vector widths and threadgroup layout** in the AIR or ISA: the widest load in the hot loop, strided or gathered loads, and threadgroup array strides.

## 3. Fixes, in order

1. **Remove whole DRAM round trips (fusion and direct writes):**
   - Dequantize weights in registers or threadgroup memory inside the GEMM or GEMV. Quantize activations in the producer's epilogue.
   - Write straight into the destination slice instead of allocating and concatenating.
   - Fold adjacent elementwise, norm and residual passes. Fold the state commit into the next prologue.
   - Stage host-coherent inputs into device memory once before multi-workgroup GEMMs. Store long-context KV and large intermediates in F16/BF16 when precision allows.
2. **Split the work when the working set exceeds the cache** (see `perf-lens-slc-residency` for sizing, strip-mining and swizzles): for an atomic scatter, scratch norms or wide residual mixes, split along `L` so the reused buffers stay cache-resident.
3. **Widen to 128-bit coalesced transactions:** pack 8 × bf16 into `uint4` for loads and stores. Align inner dimensions so adjacent lanes read adjacent cache lines. For a small constant table, measure constant memory against a register shuffle table.
4. **Fix bank conflicts, code size and dead memory:**
   - Keep the threadgroup memory size from crossing an occupancy boundary when you pad (`perf-lens-occupancy`).
   - Avoid redundant unrolled copies in hot kernels.
   - Free pre-repack buffers, release host weight shards after upload (`fsopen.adviseDontNeed`), and size KV allocations to the slots that the mode serves.

## 4. Verification checklist

- Report `bytes_moved`, `bw_floor_ms`, the achieved GB/s (as a % of the measured floor) and the working set against the measured cache knee, before and after.
- Confirm that peak memory stays flat or goes down.
- Time the change with the paired speed method in the `kernel-port-speed` skill, section 4.

## 5. Known illusions

- **Cache residency does not transfer between models:** a scatter or atomic trick that wins on a narrow model can lose on a wider one when `L × D × bytes` exceeds the cache. Compute the working set for the target model's real dimensions before you port a cache-sensitive change.
- **DRAM-bandwidth blame on cache-resident tensors:** narrow loads on a cache-resident buffer are limited by the load issue rate, not by DRAM bandwidth. Mark every tensor in the byte budget as DRAM-resident or cache-resident.
