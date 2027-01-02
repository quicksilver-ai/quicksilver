---
name: perf-lens-occupancy
description: >-
  GPU threadgroup and simdgroup occupancy diagnostic lens. Load when profiling
  or optimizing Metal/MLX/CUDA/HIP kernels for register pressure, LLVM AIR
  private stack allocas (spills), threadgroup memory use, worst-branch register
  watermarks, and loop-unroll effects.
---

# Performance Lens: Occupancy

Use this lens to check **how many simdgroups and threadgroups can run at once on one GPU core**, without spilling registers to thread-local stack memory and without running out of threadgroup memory.

## 1. Occupancy killers to audit

| Killer | Signature | Mechanism |
|---|---|---|
| **Private stack spill (`alloca`)** | A surviving user `alloca [...]` or lambda capture in the AIR | Dynamically indexed local arrays, `[&]` lambdas that capture locals, or a local `const float lut[N]` without the `constant` address space defeat SROA and spill to thread-local stack. Metal 4 tensor scaffolding is not a spill: `tools/fusion_zero_overhead_check.zig` allows `simdgroup_matrix`, `matmul2d_descriptor`, `metal::array`, `alloca [2 x i32]` and `alloca i8, i64 %N` allocas, and refuses all others. |
| **Worst-branch register watermark** | Several specializations as branches in one pipeline | The pipeline gets the register use of its heaviest branch for every thread, even when most threads take a light branch. Split the pipelines or use function constants when the branches differ much in register use. |
| **Threadgroup-size extremes** | A threadgroup of 1024 threads, or of 64 threads or fewer | A very wide threadgroup can limit a core to one threadgroup and leave threads idle in tail passes. A very small one can reach the threadgroups-per-core limit before the simdgroups fill. Measure; the best size depends on the kernel. |
| **Register pressure** | `Pipeline.maxTotalThreadsPerThreadgroup()` below 1024, or many live values per thread | Hoisting a cached table into registers, or deep software pipelining (current and next tiles in registers), reduces the active simdgroups per core and the latency hiding. |
| **Threadgroup memory** | A large static threadgroup memory size | More threadgroup memory per threadgroup means fewer threadgroups per core. The threshold differs per GPU family. Read `Pipeline.staticThreadgroupMemoryLength()` (`packages/quicksilver-core/device.zig`) and measure occupancy on the target; `docs/METAL-EPIC.md` ("NAX kernel rules on Apple10") gives the rule for NAX kernels on Apple10. A plugin pipeline reports `null`, which means unknown: check its size at build time. A run-time gate on `null` refuses every plugin launch (`StaticTgMemoryUnknown` in the NAX BF16 dispatch). On RDNA, a mutually exclusive branch array or a rare tail segment can raise the LDS size of the whole grid unless it is aliased or split. |
| **RDNA VGPR granule** | A high VGPR count in the AMDHSA kernel descriptor | VGPRs are allocated in granules per chip (`vgprGranuleStep` in `packages/quickgroup-common/src/hsaco_validator.zig`). Crossing a granule boundary lowers the waves per SIMD. |
| **Unroll effects** | `#pragma clang loop unroll(full)` on nested MMA or load loops | Unrolling can remove a small `alloca` or add live registers. The pragma may also have no effect. Check in the AIR whether the pragma took effect, and decide by a timed A/B. |

## 2. How to measure (on the target hardware)

1. **Static analysis:** emit the AIR (section 1 of the `kernel-port-speed` skill gives the command and the flags of each math mode) and `grep -n "alloca " kernel.ll`. A user array `alloca` with a dynamic `getelementptr` inside a hot loop is a stack spill. `zig build quickgroup-fusion-test` runs the zero-overhead IR check on the generated kernels.
2. **Pipeline reflection:**
   - **Metal:** read `Pipeline.maxTotalThreadsPerThreadgroup()`, `Pipeline.threadExecutionWidth()` and `Pipeline.staticThreadgroupMemoryLength()` (`packages/quicksilver-core/device.zig`) on the target GPU family.
   - **AMD ROCm / HSA:** read the kernel descriptor (`group_segment_fixed_size`, `private_segment_fixed_size` for scratch spills, `granulated_workitem_vgpr_count`; `packages/quickgroup-common/src/hsaco_metadata.zig`) and compute the workgroups per CU from LDS and the waves per SIMD from VGPRs.

## 3. Fixes, in order

1. **Remove surviving user `alloca`s:**
   - Do not pass `thread T*` array pointers through helper lambdas when that defeats SROA.
   - Replace small dynamically indexed register arrays with explicit scalar or vector registers (`uint4 s0, s1, s2, s3`), or with a small unrolled loop. Check the AIR after the change, and decide by a timed A/B.
2. **Pack registers to their real precision:** when values are already rounded to `bf16` or `fp16`, hold them packed in `uint4` (8 × bf16 in 4 registers) instead of `float[8]` (8 registers). That halves the registers and allows 16-byte stores.
3. **Accumulate as you go instead of holding whole arrays live:** stream a K-way gather into one accumulator instead of holding all K vectors. Drop software-pipelining buffers when more threadgroups per core hide the latency better.
4. **Shrink and alias threadgroup memory:**
   - Alias buffers of disjoint phases in a `union`.
   - Choose between XOR swizzling and row padding by measurement. For NAX threadgroup tensors, `docs/METAL-EPIC.md` says to pad the row stride so that it is not a power of two.
   - Per-row parameters: measure the load pattern. In one case, coalesced per-lane `uchar` selector loads were about 12 % faster than an 8-lane `simd_shuffle` broadcast.
   - On RDNA, shrink `BK` or `TM`, split out a rare tail segment that needs more LDS, or narrow histogram bins (`u32` to `u16`) when the LDS size limits the workgroups per CU.
5. **Gate tuning per GPU family:** do not ship an unconditional unroll pragma or tile choice across GPU families without a paired A/B on each.

## 4. Verification checklist

- Show the user `alloca` count, the threads per threadgroup, the static threadgroup memory and the paired speed result with bit-exact parity, before and after. Use the paired speed method in the `kernel-port-speed` skill, section 4.
- Confirm the end-to-end gain on the target hardware.

## 5. Known illusions

- **AIR `alloca` against backend registers:** the AIR comes *before* Apple's GPU backend. Removing small fixed-size allocas by aggressive unrolling can raise the live registers a lot and drop a prefetch, so the kernel gets slower. Never chase AIR allocas alone. Reject a rewrite that raises register use or drops a prefetch without a paired speed win.
- **Tensor scaffolding is not a spill:** `alloca i8, i64 %N` from the Metal 4 tensor intrinsics is scaffolding, not a stack spill. Tell it apart from user array and lambda allocas.
- **Full model first:** testing a shader rewrite only with long full-model runs wastes hardware time and hides kernel regressions in run-to-run variation. Prove bit-exact parity and a paired kernel speed result first.
- **Unpack interleaved with MMA:** interleaving dequant or table unpacks with NAX MMA steps keeps the unpack values live beside the `cooperative_tensor` accumulators. That can exceed the register budget and make the kernel much slower. Keep unpack and MMA phases separate when the accumulators already fill the register budget, unless a paired A/B shows a win.

Related: `perf-lens-threadgroup-scheduling`, `perf-lens-starvation`, `perf-lens-stalls`, `kgdag-air-zero-overhead`.
