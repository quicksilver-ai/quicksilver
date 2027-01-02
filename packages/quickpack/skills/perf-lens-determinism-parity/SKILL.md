---
name: perf-lens-determinism-parity
description: >-
  Determinism, numerical parity, fast-math safety, and regime-isolation lens.
  Load before shipping or benchmarking any GPU kernel, fusion, scheduling, or
  concurrency optimization to prevent nondeterministic atomics, fast-math NaN
  and clamp bugs, silent accuracy drift, or single-stream regressions.
---

# Performance Lens: Determinism, Numerics and Regime Isolation

Use this lens **with every other performance lens**. A speedup that adds nondeterministic numerics, NaN corruption, a race, or a silent regression in another serving regime is not valid and must not ship.

## 1. Defect classes to audit

| Defect class | Signature | Failure mode |
|---|---|---|
| **Nondeterministic reduction or float atomics** | Repeated greedy runs differ in `text_sha256`, or repeated prompt-logit dumps differ | A float `atomic_fetch_add_explicit`, or a threadgroup or split-K reduction whose order depends on completion order. Served kernels must not use either (`AGENTS.md`, section 3, item 6). |
| **Fast-math NaN and clamp traps** | A NaN guard never fires, or a NaN input comes out finite | Under fast math the compiler may fold `isnan`/`isfinite` to constants and drop NaN in `max`, `min` and `clamp`. Of the four math modes in `packages/quicksilver-core/backend/math_mode.zig` (`fast`, `precise`, `mlx_safe`, `mlx_stock`), only `fast` builds with `-fmetal-math-mode=fast`. On RDNA, each kernel's FP mode (round, denorm, `ieee`, `dx10` clamp) is part of its contract (`parseFpModeSpec` in `packages/quickgroup-common/src/hsaco_validator.zig`). A port to another chip must keep it. |
| **Unsynchronized hazard** | Passes once, then diverges under concurrency or profiling | A removed barrier, scratch reused while the GPU still reads it, or a zero-copy buffer freed while the GPU reads it. In a concurrent encoder (`CommandBuffer.beginComputeConcurrent`, `packages/quicksilver-core/encoder.zig`), only `Encoder.memoryBarrierBuffers()` orders dependent dispatches. |
| **Diagnostic against production divergence** | Output hash or work done differs between a normal run, the server and a profiled run | Instrumentation that bypasses a fused path or changes the synchronization points, or a server path that runs side work that the CLI path skips. |
| **Cross-regime regression or sticky downgrade** | Batched decode gets faster while single-stream decode or long prefill gets slower, or a short load spike degrades solo mode for good | A shared kernel path changed without dispatch isolation per regime; several default-on flags merged without a final combined A/B; speculative decoding turned off under load and never turned back on. |

## 2. Gates before promotion

1. **Bit-for-bit repeat determinism:**
   - Dump the prompt logits twice and compare the files byte for byte. `qsrv --model <dir> --prompt-logits-dump <path>` writes the logits of every echoed prompt (a non-streaming request with echo and logprobs). Use a short and a long prompt.
   - Repeated greedy runs must give the same `text_sha256` (`qsrv bench` prints it per run). Never dismiss a mismatch as harmless rounding.
2. **Exact kernel parity:**
   - Lossless changes: `atol=0, rtol=0` (or a 0-ULP proof) on aligned shapes and on odd tails (for example `M=33, N=65`). Check for out-of-bounds writes. `-Dverify-readonly-inputs` checks that custom Metal kernels do not change read-only inputs.
   - Quantized or inexact changes stay behind an opt-in flag until they pass the KLD/PPL acceptance (`qsrv kl-eval`).
3. **Non-finite audit:** use the helpers in `packages/qs_nonfinite/qs_nonfinite.h` (`qs_isnan_f32`, `qs_isfinite`, `qs_max_nan_f32`, `qs_clamp_nan_f32`, `qs_simd_max_nan_f32` and the rest). They work on the bits, so fast math cannot change them. `zig build kernel-groups-check` (rule R6) refuses raw `max`, `min`, `clamp`, `isnan`, `isfinite`, `simd_max` and `simd_min` calls in kernel sources outside its allowlist.
4. **Preprocessor and state checks:** test every value of a mode macro explicitly (`== 0`, `== 1`, `== 2` or a `switch`). Do not pair `#if !defined(X)` with `#if X == 1`. Check that every state-machine transition recovers, for example that speculative decoding comes back when load drops.
5. **Stacked control:** never land several new default-on levers together without a final stacked ABBA against the previous head in every regime (single stream, batched, long prefill, long context).

## 3. Fix rules

- **Replace float atomics:** use sorted or direct stores, fixed-point `int32` atomics (only while the accumulator stays cache-resident, and with a NaN poison flag; `FixedPointScatterU32` in `packages/quickgroup-fusion/kernels/x8_x17_extensions.qkh.hpp` is one), or a two-pass split-K reduction.
- **Isolate regimes at dispatch:** keep single-stream decode on its proven path when you add wide batched kernels.
- **Root-cause every unexpected hash difference** between a profiled and a production run before you go on.
- **Audit what the perf lenses do not cover:** state reset between requests for every persistent buffer, kernel ABI and descriptor parity across chips, build-time bounds checks on fixed slots, and HTTP/SSE crash, cancel and invalid UTF-8 handling.

## 4. Known illusions

- **One passing run proves little.** A concurrent-encoder hazard or a float atomic can pass one smoke run and diverge under concurrent serving or profiling. Require repeated identical logit dumps, repeated greedy hashes, and a hazard audit before promotion.
