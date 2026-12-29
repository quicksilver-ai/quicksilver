---
name: perf-lens-compute-unit
description: >-
  GPU compute-unit and tensor-core (NAX) utilization diagnostic lens. Load when
  compute-bound kernels (prefill GEMMs, attention, MoE, routers) fall short of
  the measured TFLOP/s or TOPS peak due to wrong precision/pipe selection, tile
  padding waste, dequant ALU bottlenecks, or scalar/special-function limits.
---

# Performance Lens: Compute Unit and Tensor-Core (NAX) Utilization

Use this lens when a kernel is **arithmetic-bound** (`FLOPs / bytes > ridge_point`) and reaches only a fraction of the GPU's tensor-core peak.

Do not take peaks or ridge points from a spec sheet. Measure them on the box: the peak with a compute-bound GEMM of the same precision and pipe, and the bandwidth floor as `perf-lens-memory-hierarchy` describes. Then `ridge_point = measured_peak_ops_per_s / measured_floor_bytes_per_s`.

## 1. Failure modes to audit

| Failure mode | Signature | Mechanism |
|---|---|---|
| **Wrong pipe or precision, or a dual-pass split** | A compute-bound GEMM, attention or score kernel runs on F32 SIMT, or splits F32 inputs into `hi + lo` BF16 passes, when one BF16 pass or INT8 NAX is exact or approved | Tensor throughput is left unused. A `hi + lo` split also doubles the matrix work and the staging memory. |
| **Tile padding and ragged MoE tails** | `M/N/K` far from multiples of `BM/BN/BK`, or ragged MoE tiles | The tensor cores run full tiles on zero-padded lanes. With few rows per expert, a large `BM` wastes much of the MoE compute. Skipping the MMA with `if (live)` on a ragged tail still pays the full weight load and unpack for all simdgroups. |
| **Dequant or table unpack serialized with MMA** | The inner K loop runs the weight unpack, lane selects or per-group scale folds after the MMAs instead of between them | The vector ALU runs behind the tensor pipe and caps the achieved TOPS. See the interleaving illusion in `perf-lens-stalls` before you interleave. |
| **Duplicate work across lanes** | Adjacent lanes compute the same values and drop half | ALU and L1 traffic double for nothing. Decode once and share with `simd_shuffle_xor`, or hoist the shared work. |
| **Group-fold cost against native accumulation** | INT8 MMA with a per-K-group `i32 -> f32` scale fold is slower than BF16/FP16 accumulating in the MMA (`matmul2d_descriptor::mode::multiply_accumulate`) when the group is small | Frequent accumulator drains into the vector ALU serialize the NAX pipe. Measure both. |
| **Special-function or vector epilogue limit** | `exp`, `rsqrt`, `sin`/`cos`, division or iterative loops dominate the kernel | Special-function throughput is much lower than FMA throughput. Recomputing invariants inside inner loops makes it worse. |
| **Scalar ALU limits and divergence** | Long scalar division loops, scalar reduction chains, or masked wave branches with few active lanes | Scalar ALU work serializes address and control math. Divergent masks waste vector lanes. |

## 2. How to measure

1. **Arithmetic intensity and roofline:**
   - `AI = FLOPs / bytes_moved`. Compare it with the ridge point derived above.
   - Report the achieved TFLOP/s or TOPS and the % of the measured peak beside the % of the measured bandwidth floor.
2. **Tile utilization:** `tile_eff = (M * N * K) / (ceil(M/BM)*BM * ceil(N/BN)*BN * ceil(K/BK)*BK)` for every GEMM, attention or MoE shape. Flag a low value.
3. **Matrix-instruction density:** count the MMA (Metal 4 tensor ops) or WMMA instructions in the AIR or ISA. Check that the inner K loop is not dominated by scalar unpacks, per-group `i32 -> f32` folds, lane selects, division or `exp` calls.

## 3. Fixes, in order

1. **Use the fastest valid pipe:**
   - Move eligible wide GEMMs, MoE and attention from SIMT to BF16 NAX, or to INT8 NAX, while you keep the model's exact or opt-in precision policy (`perf-lens-determinism-parity`).
   - For small quantization groups, measure native accumulation in the MMA against INT8 with group folds. With INT8, larger K blocks let one fold cover more MMAs.
2. **Remove tile padding (shape-matched tiles):**
   - Pick `BM`/`BN` to match the real model dimensions and the batch sizes of each regime.
   - Join sibling projections that share an input (Q+K+V, gate+up) along `N`, to share the input reads and avoid skinny tiles.
3. **Keep the NAX pipe fed during unpack and epilogue:**
   - Use vectorized 4-bit and 8-bit unpacks (`uint4` loads, shift and mask) shared across the `BM` rows.
   - Move invariant math out of inner loops: compute `max(s) * scale` instead of `max(s * scale)` when `scale > 0`, precompute reciprocals instead of dividing per element, and compute `rsqrt` once per row.

## 4. Verification checklist

- Report the FLOPs, the achieved TFLOP/s (% of the measured peak), `tile_eff` and the achieved GB/s before and after.
- Prove parity (0-ULP for lossless changes, or the KLD/PPL gate for quantized paths).
- Time the change with the paired speed method in the `kernel-port-speed` skill, section 4, and then end to end.

## 5. Known illusions

- **Masked MMA with `if (live)`:** guarding the MMA on empty tail rows of a ragged MoE tile makes the compute look skipped, but every simdgroup still pays the weight loads, the unpack and the barriers. Route small-`M` shapes to a smaller `BM` tile instead of masking inside a wide one.
- **Nominal INT8 peak:** moving a kernel from BF16 NAX to INT8 NAX can make it slower when the quantization group is small, because the frequent `i32 -> f32` folds serialize the NAX pipe. Measure the achieved TOPS against native accumulation in the MMA.
