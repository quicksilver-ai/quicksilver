---
name: kgdag-verification-parity
description: >-
  Bit-exact 0-ULP parity proofs, negative contract and mutant tests,
  multi-request repeatability tests, zero run-time compile checks, and
  multi-shape speed gates for fuseable KGDAG kernels. Load before declaring
  any fuseable kernel or model integration done.
---

# KGDAG verification: parity, repeatability and multi-shape gates

A fuseable kernel is not done when it compiles or passes one synthetic shape. Prove exactness, fail-closed refusals, repeatability across requests, and speed across every served shape.

## 1. Parity gate (0 ULP first, never loosen a tolerance)

1. **Exact match with the reference first (`atol = 0, rtol = 0`):**
   - Compare every new fused or hooked kernel with the unfused reference pipeline (or an exact CPU reference) on real GPU hardware.
   - Example: a new fused weight hook must match the unpack kernel followed by the plain hook with 0 differing bits on every output element.
   - If a 1-ULP difference appears, find its arithmetic cause (FMA contraction, reduction order, bf16 rounding point, scale order). Never widen a tolerance to hide it. See `kernel-port-numerics`.
2. **Test boundary and remainder shapes, not only multiples of the tile:**
   - `M = 1` (decode) and `M = 2, 3, 4, 8` (speculative verify).
   - Tile-edge remainders, for example `M = 15, 16, 17, 63, 64, 65, 127, 128, 129`.
   - Partial tiles, empty groups (for example an expert with `count == 0`), and skewed groups where one group gets many tiles.
   - Every regime the model serves (for example dense and sparse attention), including the edge between them.

## 2. Fail-closed contract and mutant tests

Every KGDAG kernel PR must include:

1. **Negative `op_contract` tests.** Prove that dispatch refuses a bad dtype (`InvalidDType`), a bad rank or shape (`InvalidShape`), mismatched `M/N/K`, a strided view where `.row_contiguous` is required, out-of-range strides, and overlapping `in` and `out` buffers (`packages/op_contract/root.zig`).
2. **AIR zero-overhead and sibling check.** `zig build quickgroup-fusion-test` passes, and untouched sibling shaders show no AIR difference (`kgdag-air-zero-overhead`).
3. **Mutant check.** Confirm that your parity test catches a 1-bit change of a weight, scale or sign. This stops a vacuous test where `0 == 0` passes.

## 3. Repeatability across requests (hidden state and races)

Before any full benchmark sweep, run these on the target GPU:

1. **The same request 3 times in one server.** Output tokens and logits must be bit-identical across runs 1, 2 and 3. This catches buffers that are not initialized, slot state that is not reset, and a CPU write into a command buffer that is still open.
2. **Alternating requests (short, long, short) in one server.** This catches stale state (KV cache, recurrent state, drafter state) that leaks across slot reuse and regime changes.
3. **Speculative decoding parity, including 0-accept rounds.** Greedy output with drafting on must be bit-identical to drafting off in every round: 0 accepted, some accepted, all accepted, stop on EOS.
4. **No compile after load.** Across cold and warm requests:
   - `rt_jit == 0`: no run-time shader compile. Count it with `Device.markRuntimeCompiles` and `Device.runtimeCompileCountForNames` (`packages/quicksilver-core/device.zig`).
   - No late function-constant prewarm: every specialized pipeline that a request uses was built at load. Request paths use `PipelineCache.requireBundleFc` or `quickgroup_fusion.params.requireAndBindSpecialized`, which fail closed with `PipelineNotPrepared` on a miss (`packages/quicksilver-core/device.zig`, `packages/quickgroup-fusion/src/params.zig`).

## 4. Multi-shape speed gate

Never extrapolate a speedup from one prompt length.

1. **Sweep every served regime against the exact served form:**
   - Decode (`M = 1`), speculative verify (`M = 2..8`), prompt tails (`M = 9..16`), and prefill chunks (`M = 64` up to the largest served chunk), before you swap or delete a served kernel.
   - Compare with the exact kernel and function-constant specialization that main serves, never an unspecialized baseline.
   - Report time per layer, achieved bandwidth or FLOP/s against the floor measured on the box, and the crossover `M*` where the new path starts to win.
   - Why: a hook can win at a mid-size prefill and lose at the largest chunk when the weight-tile unpack is not amortized across row blocks. A unified epilogue can pass parity, win at `M = 1..16`, and lose at `M = 64..4096` if it drops a fast helper of main's prefill kernel.
   - The timing method (copy control, balanced orders, limits, whole-step timing) is in `kernel-port-speed`, section 4.
2. **Keep one code path unless the sweep proves a crossover, and pin every boundary in tests.** Do not add branches by row count in advance. If a crossover exists, put one serving-policy function at the measured `M*`. Drive dispatch, load-time prewarm and scratch sizing from that one function. Add unit tests that pin every boundary and every excluded or unserved kernel.
3. **Run all benchmark arms and collect failures at the end.** Never stop a multi-arm A/B on a diagnostic failure of arm 1 before the baseline and comparison arms ran.
4. **The 6-column LLM benchmark table.** Every end-to-end result reports Prefill tok/s, Decode tok/s, TTFT (s), Wall time (s), Spec-decode hit rate (%) and Peak memory (GiB), as `qsrv bench` prints them (`packages/quickserve/src/bench.zig`).
