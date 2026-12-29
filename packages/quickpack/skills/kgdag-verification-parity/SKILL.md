---
name: kgdag-verification-parity
description: >-
  Bit-exact 0-ULP parity proofs, negative contract & mutant tests, multi-request
  repeatability tests, and multi-shape hardware A/B roofline gates for fuseable
  KGDAG kernels. Load before declaring any fuseable kernel or model integration done.
---

# KGDAG Verification: Parity, Repeatability & Multi-Shape A/B Gates

A fuseable kernel is not done when it compiles or passes one synthetic shape. Prove **exactness**, **fail-closed safety**, **multi-request repeatability**, and **real-hardware speedup across the full shape curve** before shipping.

## 1. Parity Gate (0-ULP First, Never Loosen Tolerances)

1. **Exact reference match first (`atol = 0, rtol = 0` / 0-ULP):**
   - Compare every new fused/hooked kernel against the unfused reference pipeline (or CPU exact reference) on live GPU hardware.
   - Example: `Stage1Hint4lWeightHook` MUST match `unpack_g16_u64 + Stage1SingleWeightHook` with **0 bit differences (`0 ULP`)** across every output element.
   - If a 1-ULP difference appears, **diagnose the exact arithmetic cause** (FMA contraction, reduction order, BF16 rounding point, scale order) — NEVER widen a tolerance to hide a bug.
2. **Test boundary & remainder shapes, never only multiples of the tile:**
   Cover all of:
   - `M = 1` (decode), `M = 2, 3, 4, 8` (speculative verify).
   - Tile-boundary remainders: `M = 15, 16, 17, 63, 64, 65, 127, 128, 129`.
   - Partial expert tiles (`tr0 < BM`, empty experts `count == 0`, skewed experts where one expert gets `> 8 * BM` rows).
   - Both dense (`kv <= budget`) and sparse (`kv > budget`, including `kv % compress_ratio` in `0, 1, 2, 3`) attention regimes.

## 2. Fail-Closed Contract & Mutant Tests

Every KGDAG kernel PR MUST include:

1. **Negative `op_contract` tests**: Prove the dispatch refuses bad dtype, bad rank, mismatched `M/N/K`, non-contiguous where `.row_contiguous` is required, out-of-range strides, and aliased `in == out` buffers.
2. **AIR zero-overhead + sibling-preservation check**:
   - `zig build v2-test` passes all `turbonax-air-check` shaders (0 warnings, 0 outlines, exact `alloca` budget).
   - Untouched sibling shaders show **0-byte LLVM AIR diff**.
3. **Mutant check**: Confirm your parity test catches a 1-bit weight/scale/sign perturbation (prevents vacuous all-zero tests where `0 == 0` passes silently!).

## 3. Multi-Request Server Repeatability Test (Catches Hidden State & CB Races)

Before running any full benchmark sweep, run this repeatability test on the target GPU:

1. **Same request 3× in ONE server instance**: Assert **100% bit-identical output tokens & logits** across runs 1, 2, and 3 (catches uninitialized buffers, `resetSlotState` misses, and open-CB CPU-overwrite races).
2. **Alternating requests (short -> long -> short) in ONE server instance**: Catches stale KV/QSA/GDN/PLE/drafter state leaking across slot reuse and regime transitions (`dense <-> sparse`).
3. **Speculative decoding parity (including 0-accept rounds)**: Assert greedy output with drafting ON is **100% bit-identical** to drafting OFF across every round (0 accepted, partial accepted, full accepted, EOS stop).
4. **Zero runtime JIT check**: Assert `rt_jit == 0` across cold and warm requests.

## 4. Multi-Shape Hardware A/B Benchmark Rules

Never extrapolate a speedup from one prompt length!

1. **Sweep the full operating curve against the EXACT served trunk form** in the same microbenchmark harness:
   - Never extrapolate a decode/verify speedup to prefill (or vice versa): cover **every** served regime — decode (`M = 1`), speculative verify (`M = 2..8`), prompt tails (`M = 9..16`), and prefill chunks (`M = 64, 512, 2048, 4096, 17724, 18432`) — before swapping or deleting any served kernel.
   - Compare against the **exact kernel + function-constant specialization** that trunk actually serves (never an unspecialized baseline).
   - Report per-layer `ms`, achieved `GB/s` or `TFLOP/s` vs hardware floor, and exact crossover point `M*` where the new path beats the baseline.
   - **Why:** A hook that wins `1.93×` at `M = 1024` can lose `0.75×` at `M = 17724` if weight-tile unpack isn't amortized across row blocks; and a unified epilogue that passes parity and wins at `M = 1..16` can lose `+35..53%` at `M = 64..4096` if it drops fast NaN-safe helpers vs `main`'s prefill KGDAG. Measuring every served regime exposes regressions before merge.
2. **Keep one code path unless the bench proves a crossover is needed, and pin every boundary in tests:**
   Do not add multi-regime branching speculatively; if a crossover genuinely exists, put ONE serving-policy function at the exact `M*` measured from the sweep, drive BOTH dispatch and prewarm from that one policy, and add unit tests pinning every boundary and every excluded/unserved kernel so no careless wiring mistake can route to the wrong kernel.
3. **Always run ALL benchmark arms and collect failures at the end:**
   Never abort a multi-arm A/B script on an arm-1 diagnostic failure before collecting baseline and comparison arms.
4. **Standard 6-column LLM benchmark table:**
   Every end-to-end LLM result table reports: **Prefill tok/s**, **Decode tok/s**, **TTFT (s)**, **Wall time (s)**, **Spec-decode hit rate (%)**, and **Peak memory (GiB)**.
