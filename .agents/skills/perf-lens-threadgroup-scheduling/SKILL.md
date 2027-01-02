---
name: perf-lens-threadgroup-scheduling
description: >-
  GPU threadgroup scheduling, grid geometry, per-regime TG sizing, work
  partitioning, and concurrent-encoder co-scheduling diagnostic lens. Load when
  designing, porting, unifying, or optimizing Metal/KGDAG/NAX/ROCm/CUDA kernels
  across decode (M=1), verify (M=2..16), and prefill (M>=64) to catch
  under-split grids, M=1 against M>=2 threadgroup-size cliffs, heterogeneous
  threadgroup stragglers, core-count traps between a small and a wide GPU, and
  unnecessary serial barriers between disjoint small-grid dispatches.
---

# Performance Lens: Threadgroup Scheduling

Use this lens to audit **how work is split into threadgroups, mapped onto grid axes, sized per `M` regime, and scheduled beside other work on the GPU cores**. Occupancy (`perf-lens-occupancy`) says how many threadgroups *can* fit on one core. Starvation (`perf-lens-starvation`) says that cores went idle. Threadgroup scheduling is the design and port layer: *how many threadgroups exist, how wide each one is, what work each one gets, and what runs beside it*.

`N_cores` below is the GPU core count of the target device (`gpu_cores` in the output of `quickdevice probe`; compute units on AMD).

## 1. Failure modes to audit

| Failure mode | Signature | Cause |
|---|---|---|
| **Too many rows per threadgroup at small `M`** | `TGs < 2 * N_cores` at `M = 1`, although there are many independent output rows | Each threadgroup owns too many rows, so most cores are idle. Fewer rows per threadgroup gives more threadgroups. |
| **Core-count blind spot (small GPU hides wide-GPU starvation)** | A grid looks full on a GPU with few cores, but leaves half of a wider GPU idle | The timing GPU has fewer cores than the target. Always compute `TGs / N_cores` for the widest target GPU. |
| **One threadgroup geometry for `M = 1` and `M >= 2`** | A wide threadgroup (for example 1024 threads) or a fixed rows-per-threadgroup wins at `M = 1` and loses at `M = 2..16`, or the other way | At `M >= 2`, `grid.y = M` can already fill the cores, and a very wide threadgroup can limit a core to one threadgroup. Gate each geometry to the regimes where it wins. |
| **Silent schedule loss in a port or unification** | A unified core replaces the per-regime rows, tiles or threadgroup sizes, or flattens grid axes | The port keeps 0-ULP parity and loses speed quietly. Keep the fastest served schedule for every regime. |
| **Heterogeneous straggler (mixed-role grid)** | One threadgroup does a heavier or different job (for example threadgroup 0 does a rotation while the others do a matvec) | The dispatch waits for the slowest role. Splitting only the light role gains nothing if the heavy threadgroup sets the time. Measure each role. |
| **One-threadgroup serial bottleneck** | A single-threadgroup reduction or top-k (`grid = (1, M, 1)`) sits alone between two full barriers | All other cores are idle during the launch, unless it is fused into a producer or consumer or runs beside an independent dispatch. |
| **Missed co-scheduling in one encoder** | Small dispatches with disjoint outputs are separated by an unnecessary barrier | They could share the idle cores with no barrier between them. |
| **Split across too many simdgroups** | Work split across simdgroups needs threadgroup staging and two barriers per K tile | One simdgroup with a register shuffle reduction (`simd_shuffle_xor`) needs no staging and one barrier. |
| **Grid order without locality or LPT** | A plain `(m_tile, n_tile)` walk thrashes the cache, or heavy tiles run in the last wave | Group-M or Morton swizzles improve cache hits (`perf-lens-slc-residency`). Longest processing time first puts heavy experts or long causal blocks in the first wave. |

## 2. Audit every kernel and forward pass (required table)

Before you ship a new kernel, refactor or optimization, build a **threadgroup schedule table** for every served `M` regime (decode `M = 1`, verify `M = 2..8`, prompt tails `M = 9..16`, prefill `M = 64..4096` and above) on the **target GPU**:

1. **Record for every hot launch:**
   - `grid = (gx, gy, gz)`, so `TGs = gx * gy * gz`.
   - `tg = (tx, ty, tz)`, so `NT = tx * ty * tz` and `SGs = NT / simd_width` (`Pipeline.threadExecutionWidth()` in `packages/quicksilver-core/device.zig`).
   - `waves = ceil(TGs / N_cores)` and `wave_eff = TGs / (waves * N_cores)`.
   - The threadgroups per core that registers, threadgroup memory and threads allow (`perf-lens-occupancy`).
   - The barriers per K iteration, and the disjoint sibling dispatches in the same encoder.
2. **Flag:**
   - A decode (`M = 1`) critical-path kernel with `TGs < 2 * N_cores` when `N` or `K` can be split further.
   - A very wide threadgroup (1024 threads) launched at `M >= 2` when `TGs` already exceeds `N_cores`.
   - A `grid = (1, M, 1)` kernel with barriers on both sides and a disjoint sibling dispatch nearby.
   - A mixed-role grid where threadgroup 0 does other work than the rest.
   - A unified or ported kernel whose grid, threadgroup size, rows per threadgroup or tiles differ from the fastest served variant at any `M` in `{1, 2, 4, 5, 8, 16, 64, 512, 4096}`.

## 3. Patterns, in order

1. **Match the output split to the target core count at `M = 1`.**
   - For a bandwidth-bound `M = 1` GEMV, choose the rows per threadgroup so that `TGs >= 2-4 * N_cores`. Keep the K reduction inside one simdgroup (`simd_sum`, `simd_shuffle_xor`, no barriers between simdgroups).
   - Use split-K only when `N` itself is too small (`N < 2 * N_cores`) and the merge buffer stays in the cache (`perf-lens-slc-residency`).
2. **Specialize threadgroup geometry per `M` regime through one policy owner.**
   - Put the regime split in **one** dispatch and policy owner that drives the run-time launch, the load-time function-constant prewarm (`rt_jit == 0`, `AGENTS.md`) and the scratch sizing.
   - Example: a decode kernel uses a 1024-thread threadgroup only when `M == 1`, and a 512-thread one for `M >= 2`.
3. **Co-schedule disjoint small-grid kernels in one concurrent encoder.**
   - Put independent small dispatches between one producer barrier and one consumer barrier (`CommandBuffer.beginComputeConcurrent`, `Encoder.memoryBarrierBuffers()` in `packages/quicksilver-core/encoder.zig`).
   - Check that their write sets are disjoint (no write-after-read or write-after-write hazard) before you drop a barrier (`perf-lens-drains`).
4. **Fuse tiny one-threadgroup kernels, or remove barriers between simdgroups.**
   - Prefer a one-simdgroup register shuffle reduction to a threadgroup-memory reduction when each output row fits in 32 lanes.
   - Run a one-threadgroup softmax or top-k beside an independent dispatch, or fuse it into the producer's epilogue when parity allows.
5. **Split or balance mixed roles.** Do not let one special threadgroup serialize a wide matvec. Split its work over several threadgroups, or check that it finishes before the matvec threadgroups.
6. **Keep grid geometry and swizzle verbatim in a port.** Lift the fastest existing grid, threadgroup size, rows per threadgroup, swizzle and LPT order before you parameterize hooks (`kernel-port-speed`, `kgdag-architecture`). Do not change the threadgroup count or width for cleanliness without full-range paired timing on the target chip.

## 4. Verification checklist

- Show the grid, threadgroup size, `TGs`, `waves` and `wave_eff` before and after on the **target GPU**, across all served `M` regimes.
- Run the full-range paired speed test (`M = 1, 2, 4, 5, 8, 16`, plus prefill shapes if touched) by the method in the `kernel-port-speed` skill, section 4. It must catch an `M = 1` win that loses at `M = 4` or `M = 8`.
- Confirm 0-ULP parity (`perf-lens-determinism-parity`) and no occupancy loss (`perf-lens-occupancy`).

## 5. Known illusions

- **Small-GPU core count:** a kernel with few threadgroups measures well on a GPU with few cores and starves a wider target. Compute `TGs / N_cores` for the widest target before you time it.
- **`M = 1` result applied everywhere:** a wide threadgroup or an aggressive split-K tuned at `M = 1` and applied to `M = 2..16` can make verify much slower. Time every schedule change at `M = 1, 2, 4, 5, 8, 16` and gate it to the regimes where it wins.
- **More threadgroups always win:** splitting a compute-bound or weight-reusing GEMM into tiny tiles to raise the threadgroup count destroys tile reuse and multiplies activation reads (`perf-lens-memory-hierarchy`, `perf-lens-compute-unit`). Raise the count with fewer rows per threadgroup only when `TGs < 2 * N_cores` and the activation reads stay in the cache.
- **Hidden straggler:** splitting the light role of a mixed-role grid into more threadgroups gains nothing if threadgroup 0 takes longer than the old light role. Check the work balance per role before and after.

Related: `perf-lens-starvation`, `perf-lens-occupancy`, `perf-lens-stalls`, `perf-lens-slc-residency`, `perf-lens-drains`, `kernel-port-speed`, `kgdag-architecture`.
