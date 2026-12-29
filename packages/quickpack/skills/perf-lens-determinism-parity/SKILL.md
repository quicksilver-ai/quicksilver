---
name: perf-lens-determinism-parity
description: >-
  Determinism, numerical parity, fast-math safety, and regime-isolation lens.
  Load before shipping or benchmarking any GPU kernel, fusion, scheduling, or
  concurrency optimization to prevent nondeterministic atomics, MSL fast-math
  NaN/clamp bugs, silent accuracy drift, or single-stream regressions.
---

# Performance Lens: Determinism, Numerics & Regime Isolation

Use this lens as the **mandatory guardrail paired with every other performance lens**. Speedups that introduce floating numerics, NaN corruption, race conditions, or silent regressions in another serving regime are invalid and must never ship.

## 1. Defect Classes to Audit

| Defect Class | Signature | Real Failure Mode |
|---|---|---|
| **Nondeterministic reduction / float atomics** | Repeated greedy runs or `prompt-logits-dump` differ (`identical=no`) | `atomic_fetch_add_explicit` on `float` or completion-order-dependent threadgroup/split-K reductions — strictly forbidden in served presets |
| **Fast-math / RDNA IEEE-754-2019 NaN, `isnan()` & clamp traps** | `metal::isnan()` / `metal::isfinite()` folded to `false`, `e8m0 == 255` `NaN` swallowed, or RDNA4 `IEEE_MODE=0, DX10_CLAMP=0` + `v_min_num_f32`/`v_max_num_f32` turning `NaN` into `0.0f` / `+127` | Under `-ffast-math`, Clang folds `metal::isnan(x)` to constant `false` (even with `#pragma clang fp contract(off)`), `metal::max(0.0f, NaN)` returns `0.0f`, and `metal::clamp(NaN, lo, hi)` is undefined; on RDNA4, `v_min_num_f32(127.0, NaN)` returns `127.0` (silently turning `NaN` activations into `+max` in Q8_1 quant) and `v_max_num_f32` drops `NaN` softmax scores; cross-arch translation (`gfx11→gfx12`) must match `denorm_mode` and `min/max_num` semantics |
| **Unsynchronized hazard / missing `@qs_write_inputs`** | Passes once, diverges under concurrency or phase profiling, or silently truncates input | Removing a barrier, reusing scratch (`write_into`), single `SYS_read` pipe truncation (`64 KiB`), freeing a zero-copy buffer while GPU reads it, or omitting/overriding `// @qs_write_inputs: <buf>` on an in-place write kernel (causing concurrent-encoder races like `SLOTS_KVC_SOURCE`) |
| **Diagnostic-vs-production / CLI-vs-CB divergence** | Output SHA or work done differs between normal run, CB server, and profiled runs | Phase instrumentation bypassing a fused path, changing synchronous evaluation boundaries, or CB server unconditionally running speculative tap injection on every chunk when CLI gates it on the last 2,048 tokens |
| **Cross-regime regression & sticky downgrade (Law 9)** | `B=16` gets faster while `B=1` solo decode or `16K` prefill regresses, or a transient concurrency spike permanently degrades solo mode | Shared kernel path modified without strict `B==1` / regime dispatch isolation, stacked default-ON flags merged without a final combined A/B, or clearing `mtp_valid=0` when `N>=3` and never re-enabling speculative decode when load drains back to `N<=2` |

## 2. Mandatory Gates Before Promotion

1. **Bit-for-bit repeat determinism**:
   - Repeated `prompt-logits-dump` (short + 8K prompt) must report `identical=yes` (0 differing bytes).
   - Repeated greedy decode runs must produce identical `text_sha256`. Never dismiss a mismatch as "harmless rounding".
2. **Exact kernel parity (paired kernel diff-test / unit parity)**:
   - Lossless optimizations: `atol=0, rtol=0` (or explicit 0-ULP proof) on both aligned AND odd-tail canary shapes (`M=33, N=65`), with poison guards checking out-of-bounds writes and read-only input immutability.
   - Explicitly quantized/inexact optimizations (e.g., INT8 attention/indexer): must stay behind their opt-in flag until cleared by KLD/PPL acceptance (KLD/PPL release acceptance).
3. **Fast-math, RDNA IEEE/denorm & boundary audit**:
   - Check every `max`/`min`/`clamp`/overflow guard under fast-math (Metal) and `v_min_num_f32`/`v_max_num_f32` + `COMPUTE_PGM_RSRC1` (`IEEE_MODE`/`DX10_CLAMP`/`.amdhsa_float_denorm_mode_*`) on AMD RDNA: use bit-level NaN checks `(as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u` whenever NaN propagation or overflow fallback matters.
   - Verify `#if` preprocessor symmetry (explicit `== 0`, `== 1`, `== 2` or `switch`, never asymmetric `#if !defined(X)` vs `#if X == 1`) and verify state-machine transitions recover cleanly (e.g., `N>=3 → N<=2` restores speculative decode).
4. **Stacked control + unaffected-regime verification**:
   - Never land multiple new default-ON levers together without a final stacked ABBA against the previous HEAD on every regime (`B=1` solo, `B=4..16` batch, `16K` prefill, long context).

## 3. Concrete Fix Rules

- **Replace float atomics cleanly**: Use deterministic sorted/direct stores, fixed-point `int32` atomics (only when SLC-resident and NaN-guarded), or deterministic 2-pass split-K reductions.
- **Isolate regimes at dispatch**: Keep `B == 1` on its proven optimal path (`Law 9`) when introducing wide batched kernels.
- **Root-cause any `phase` vs. `prod` SHA mismatch**: Treat any unexpected SHA difference as a P1 investigation until the exact cause is proven.
- **Pair with a Correctness & Serving-Hardening Pre-Flight**: Before shipping, separately audit what perf lenses do *not* cover — complete cross-request state resets (every persistent buffer, including speculative `blk.40` `pos - 1`), cross-arch kernel ABI/descriptor parity (`main.asm` vs `.s` `block_x`/LDS), build-time bounds asserts on fixed code/arena slots (`KSLOT`), and HTTP/SSE crash/cancel/invalid-UTF-8 safety.

## 4. Known Illusions (False-Positive Traps)

- **`metal::isnan()` / `#pragma clang fp contract(off)` Safety Illusion**: Under `-ffast-math`, Clang folds `metal::isnan(x)` and `metal::isfinite(x)` to compile-time constants even inside `#pragma clang fp contract(off)` blocks, silently disabling NaN/overflow guards (e.g., activation or table-lookup kernels). *Rule*: Always use integer bit-pattern checks `(as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u`.
- **Single-Run SHA Pass Illusion**: A concurrent-encoder hazard (missing `@qs_write_inputs`, removed barrier, aliased scratch) or float atomic can pass one smoke run and silently diverge under concurrent serving or phase profiling. *Rule*: Require repeated `identical=yes` logits dumps (short + 8K), repeated greedy SHAs, and an adversarial hazard audit before promotion.
