---
name: kgdag-air-zero-overhead
description: >-
  Metal 4.0 LLVM AIR zero-overhead proofs, spill/alloca budgets, outlining
  checks, fast-math integrity, and occupancy gates for Quicksilver/TurboNAX
  KGDAG shaders (`turbonax-air-check`, `metal -S -emit-llvm`). Load after
  writing or editing any `.qkh.hpp` kernel or KGDAG graph before benchmarking.
---

# KGDAG Metal 4.0 AIR Zero-Overhead & Spill Verification

Never assume a C++ template hook or KGDAG abstraction compiled to zero overhead. Always inspect the compiled **Metal 4.0 LLVM AIR** and enforce fail-closed gates before trusting any benchmark.

## 1. The 5 Non-Negotiable AIR Invariants

Every generated Metal 4.0 shader (`metal -std=metal4.0 -O2`) MUST pass all 5 invariants enforced by `turbonax-air-check`:

| # | Invariant | What Fails It | How to Fix |
|---|---|---|---|
| 1 | **Zero compiler warnings** | Any `warning:` in stderr (unused local, `-Wunneeded-internal-declaration`, implicit sign conversion) | Move hook-only helpers inside their hook struct; explicit casts; remove dead vars |
| 2 | **Exact entry symbol present** | Missing `define ... @qs_fus__<id>(` | Verify graph `id` and `turbonax-fusion-gen` registration |
| 3 | **Zero unintended outlined functions** | Any non-entry `define` outside Metal/MPP stdlib stubs | Add `QS_FORCEINLINE` (`__attribute__((always_inline))`) to every helper and lambda; never take function pointers on device |
| 4 | **Allowlisted private stack `alloca` budget** | Any unexpected `alloca` in LLVM AIR (default budget is **`0`** for all new shaders!) | Eliminate dynamic array indexing (`arr[runtime_i]`), add `#pragma clang loop unroll(full)`, keep small arrays in registers or threadgroup SRAM |
| 5 | **Fast-math mode integrity** | `fast` FP ops in `.precise`/`.mlx_safe` shaders, OR `.fast` shader emitting `fp_fast == 0 && fp_nonfast > 2` | Match `math_mode` in `graphs.zig` (`fast` -> `-fmetal-math-mode=fast`, `mlx_safe` -> `-fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1`, `precise` -> `-fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1`) |

### Distinguishing Legitimate MPP Accumulators from Register Spills

- A `cooperative_tensor` MMA core (`BM=64, BN=64, NSG=8`, `CAP=16`) may legitimately emit **`alloca [16 x float]`** (e.g., `2` allocas for `acc_g[16]` + `acc_u[16]`) when MPP's `cooperative_tensor` indexing prevents SROA — **ONLY** allowlist the exact count in `turbonax_air_check.zig` with a comment proving why, and verify that adding a new hook adds **`0` extra allocas** over the base core.
- **Any** unexpected `alloca` (e.g., an array indexed by a non-unrolled runtime loop variable) causes private stack traffic to device DRAM and kills throughput by 2×–10×.

## 2. Exact Command to Inspect AIR Directly

Compile any generated `.metal` shader straight to readable LLVM AIR on stdout (macOS / Xcode Metal 4.0 toolchain):

```bash
SDK=$(xcrun --show-sdk-path --sdk macosx)
xcrun -sdk macosx metal -isysroot "$SDK" -std=metal4.0 -O2 \
  -fmetal-math-mode=fast -S -emit-llvm -o - \
  path/to/shader_metal.metal > /tmp/shader.ll
```

Quick forensics on `/tmp/shader.ll`:

```bash
# 1. Check all function definitions (should ONLY be @qs_fus__<id> + stdlib stubs)
grep "^define " /tmp/shader.ll

# 2. Check all stack allocas (spills / local memory)
grep -n " alloca " /tmp/shader.ll

# 3. Count threadgroup barriers (watch for barriers_in_loop >= 2!)
grep -c "air.wg.barrier" /tmp/shader.ll
```

## 3. Mandatory Zero-Overhead Proofs

### A. Before/After Sibling AIR Diff (Required When Touching Shared Cores)

Whenever you add a new hook (e.g., `Stage1Hint4lWeightHook`) to an existing core, prove that **every untouched sibling shader** compiles to **100% byte-for-byte identical LLVM AIR**:

```bash
# Before edit: dump AIR for every existing sibling graph to scratch/air-before/<name>.ll
# After edit:  dump AIR for the same sibling graphs to scratch/air-after/<name>.ll
diff -u scratch/air-before/<name>.ll scratch/air-after/<name>.ll
# MUST exit 0 with ZERO diff lines!
```

### B. `dag == direct` Proof + Mutant Catch

For new core families, verify `quickgroup_fusion` adds zero overhead over a hand-written direct core:
1. Compile the KGDAG-generated shader and a hand-written direct instantiation to LLVM AIR.
2. Normalize only symbol names / metadata IDs and diff the function body + referenced attribute groups -> **byte-for-byte identical**.
3. Inject a `+1.0f` mutant into the direct shader and confirm the AIR diff **catches it loudly** (proves the comparator is not vacuous).

## 4. Pipeline Occupancy & Dynamic Caching Check (Apple9/10)

After AIR is clean, inspect live `MTLComputePipelineState` metrics at runtime (and enforce floors in `op_contract` dispatch):

- **`max_total_threads_per_threadgroup` (`max_tg_threads`)**: Watch for silent drops from **`1024` -> `512`** (or `512` -> `256`). A 2× occupancy drop on M5 Ultra (Apple10) often wipes out the gain of a fusion.
- **`thread_execution_width` (`simd_width`)**: Must be `32` on Apple Silicon.
- **`static_tg_memory_bytes`**: Keep `<= 16,384 B` for `>= 2 TG/core` occupancy when register count allows; never exceed `32,768 B`.
- Check live occupancy alongside `perf-lens-occupancy` whenever register pressure or SMEM grows.

## 5. Run the Full Automated Gate

In TurboNAX:
```bash
zig build v2-test
```
This runs `turbonax-fusion-gen`, `turbonax-air-check` across **all** generated shaders in parallel (checking warnings, outlines, `alloca` budgets, math modes, and `dag == direct` proofs), plus all comptime ABI & contract tests. Never submit or benchmark a shader that fails `v2-test`.
