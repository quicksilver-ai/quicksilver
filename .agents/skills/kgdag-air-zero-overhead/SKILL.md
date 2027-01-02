---
name: kgdag-air-zero-overhead
description: >-
  Metal LLVM AIR zero-overhead checks for Quicksilver KGDAG shaders: outlined
  helpers, private stack allocas, warnings, math-mode integrity, `dag == direct`
  proofs with a mutant, and pipeline occupancy fields
  (`zig build quickgroup-fusion-test`, `metal -S -emit-llvm`). Load after
  writing or editing any `.qkh.hpp` kernel or KGDAG graph before benchmarking.
---

# KGDAG AIR zero-overhead checks

Never assume a C++ template hook or KGDAG abstraction compiled to zero overhead. Inspect the compiled LLVM AIR before you trust a benchmark.

The checker is `tools/fusion_zero_overhead_check.zig`. `zig build quickgroup-fusion-test` runs it (with the generator `qs-fusion-gen` and the fusion ABI tests). Outside CI, it skips the Metal AIR part when the pinned Metal toolchain is absent; in CI that is a failure.

## 1. The invariants the checker enforces

The hygiene loop covers the registered `DEVICE_SMOKE_GRAPHS` of the `nax`, `ops`, `elem` and `llm` groups. A new graph is checked only once it is registered there.

| # | Invariant | What fails it | How to fix |
|---|---|---|---|
| 1 | **No warnings** (`elem` and `llm` units compile with `-Werror`) | Any compiler warning: unused local, unneeded internal declaration, implicit sign conversion | Move hook-only helpers inside their hook struct; use explicit casts; remove dead variables |
| 2 | **Entry symbol present** | No `define ... @qs_fus__<id>(` in the AIR (`MissingFunctionInIr`) | Check the graph `id` and its registration |
| 3 | **No outlined helpers** | Any `define` other than the entry and, in Metal 4.0, the `metal::` / `mpp::` tensor wrappers (`OutlinedHelperCallDetected`). `elem` and `llm` units must have exactly 1 `define`. | Mark every helper and lambda `QS_FORCEINLINE` (`__attribute__((always_inline))`, `packages/quickgroup-common/include/qs_kernel.h`); no function pointers on the device |
| 4 | **0 user-array allocas; Metal 4 tensor scaffolding is allowed** | Any `alloca` except `simdgroup_matrix` and, in Metal 4.0, `matmul2d_descriptor`, `metal::array`, `[2 x i32]` and `alloca i8, i64 %` (`UnexpectedAllocaInMetalAir`). `elem` and `llm` units have a per-graph cap in `maxAllowedAllocasForLlm` (0 unless listed). | Remove dynamic indexing (`arr[runtime_i]`); keep small arrays in registers or threadgroup memory |
| 5 | **Math-mode integrity** | `.mlx_safe` that does not contract `a*b+c` to FMA or loses strict `fdiv`; `.precise` that contracts to FMA; `packages/qs_nonfinite/qs_nonfinite.h` folded to `air.fast_fmax`, `air.fmax`, `air.fast_fmin` or `air.fmin`, or losing its bit guards, under `.precise`, `.mlx_safe` or `.fast` | Use the mode that `pipelineMathMode(math_order, group)` gives the graph (`packages/quicksilver-core/backend/math_mode.zig`). There are four modes: `.fast`, `.precise`, `.mlx_safe`, `.mlx_stock`. Their flags are in `spec()` in the same file. |

### Allocas from the MMA core

A `cooperative_tensor` MMA core can need an alloca because the tensor indexing prevents SROA. Raise a cap only in `maxAllowedAllocasForLlm` (or the allow list in `checkAirHygiene`, `packages/quickgroup-common/src/metal_cli.zig`), with a comment that says why. A new hook must add 0 allocas over the base core.

An unexpected `alloca` (for example an array indexed by a loop variable that was not unrolled) means private stack traffic. Measure its cost; do not assume a number.

## 2. Inspect the AIR directly

Compile a generated `.metal` shader to readable LLVM AIR. Use the flags of the graph's math mode (see the table in `kernel-port-speed`, section 1). The `.fast` form:

```bash
SDK=$(xcrun --show-sdk-path --sdk macosx)
xcrun -sdk macosx metal -isysroot "$SDK" -std=metal4.0 -mmacosx-version-min=26.0 -O2 \
  -fmetal-math-mode=fast -fmetal-math-fp32-functions=fast -DQS_FAST_MATH=1 \
  -S -emit-llvm -o /tmp/shader.ll path/to/shader_metal.metal
```

Quick checks on `/tmp/shader.ll`:

```bash
grep "^define " /tmp/shader.ll     # only @qs_fus__<id> and allowed wrappers
grep -n " alloca " /tmp/shader.ll  # compare with invariant 4
grep -c "barrier" /tmp/shader.ll   # compare with the original kernel
```

Unroll pragmas: check in the AIR whether a `#pragma clang loop unroll(...)` took effect, and decide by a timed A/B (`kernel-port-speed`, S18 and section 4). Do not add one only to remove an alloca.

## 3. Zero-overhead proofs

### A. Sibling AIR diff (when you touch a shared core)

When you add a hook to an existing core, prove that every untouched sibling shader compiles to identical AIR:

```bash
# Before the edit: dump the AIR of every sibling graph to scratch/air-before/<name>.ll
# After the edit:  dump the same graphs to scratch/air-after/<name>.ll
diff -u scratch/air-before/<name>.ll scratch/air-after/<name>.ll   # must show no difference
```

### B. `dag == direct` proof and a mutant

The checker compiles the generated shader and a hand-written direct binding, normalizes symbol names and attribute group IDs, and requires identical function bodies and attributes (`checkPairAndMutant`, `EmptyHookOverheadDetected` on a difference). It then applies a mutant (for example `+1.0f`) and requires that the AIR differs, so the comparison is not vacuous.

To add a proof for a new core family, add a `fusion.contract.Metal4AirProofSpec` entry with a direct tail and a mutant needle to the group's `air_proofs.zig` (see `packages/quickgroup-nax-int8/air_proofs.zig`).

## 4. Pipeline occupancy fields

After the AIR is clean, read the fields of `Pipeline` (`packages/quicksilver-core/device.zig`):

- `maxTotalThreadsPerThreadgroup()` (`max_tg_threads`): compare with the original kernel. A silent drop (for example 1024 to 512) can cancel the gain of a fusion.
- `threadExecutionWidth()` (`simd_width`).
- `staticThreadgroupMemoryLength()` (`static_tg_memory_bytes`, `?u32`): `null` means unknown, not zero. Plugin pipelines always report `null`, so check the size at build time. A run-time gate on this field refuses every plugin launch. Add one only on purpose, and name the fix in its error, as the NAX BF16 dispatch does with `StaticTgMemoryUnknown` (`packages/quickgroup-nax-bf16/README.md`).

Check threadgroup memory at build time: the graph contract refuses more than `MAX_SMEM_BYTES` (32,768 bytes, `packages/quickgroup-fusion/src/contract.zig`). Do not assume an occupancy cliff at a fixed size. Read the pipeline's threadgroup memory and measure occupancy on the box (`perf-lens-occupancy`).

## 5. Run the gate

```bash
zig build quickgroup-fusion-test
```

Never submit or benchmark a shader that fails it.
