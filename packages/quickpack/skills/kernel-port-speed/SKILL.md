---
name: kernel-port-speed
description: >-
  Common errors that make a ported GPU kernel slower than the original although
  its bits are right: sizes read at run time, 64-bit index math, code copied per
  variant, scalar loads and stores, lost barriers, blind unrolling, f32 or cast
  overhead, wrong threadgroup counts. Also holds the one speed-gate rule for
  kernel timing. Load before porting a Metal, KGDAG or NAX kernel, when a speed
  gate shows a regression against the original kernel or stock MLX, and before
  tuning any single row.
---

# Kernel ports: errors that cost speed

In past ports, many kernels gave bit-identical outputs and still ran slower. **Parity says nothing about speed.**

In this skill, "original" is the kernel you port from (stock MLX or an older engine kernel), and "port" is the new kernel. The percentages are examples from single ports. They show the size of an effect, not a rule.

**Do not tune row by row.** Compare the compiled code first. One cause usually explains a whole family.

## 1. Compare the AIR before you change anything

Compile both sides with the same flags. Take the flags of the served math mode from `packages/quicksilver-core/backend/math_mode.zig` (`spec(mode, .metal_cli).cli_flags`):

| Mode | Flags |
|---|---|
| `.fast` | `-fmetal-math-mode=fast -fmetal-math-fp32-functions=fast -DQS_FAST_MATH=1` |
| `.precise` | `-fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -DQS_REQUIRE_PRECISE=1` |
| `.mlx_safe` | `-fmetal-math-mode=safe -fmetal-math-fp32-functions=fast -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1` |
| `.mlx_stock` | `-fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1` |

```bash
SDK=$(xcrun --show-sdk-path --sdk macosx)
# .mlx_stock flags shown; use the row of the served mode. Metal 4.0 needs the 26.0 deployment target.
# Pass every flag of the row: the QS_* math macros come from the flags (qs_kernel.h forbids
# a source #define of QS_FP_CONTRACT_ON).
xcrun -sdk macosx metal -isysroot "$SDK" -std=metal4.0 -mmacosx-version-min=26.0 -O2 \
  -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise \
  -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1 -S -emit-llvm -o original.ll original.metal   # and the port
```

Count these for both and put the table in the PR: IR lines, basic blocks, `mul i64`, `sdiv/srem/udiv/urem`, loads from `Params`, device loads and stores (and their width), threadgroup loads, tensor-op calls (`matmul2d`), `alloca`, barriers, `exp`.

| What you see in the port | Cause | Section |
|---|---|---|
| more loads from `Params`, new `mul`/`div` | sizes at run time | S1 |
| many `mul i64` | 64-bit index math | S2 |
| 10 to 20 times the IR, many tensor-op calls | copies per variant | S3 |
| 32, 64 or 96 stores of one `bfloat` | scalar loads/stores | S4 |
| fewer blocks, more values alive at once | blind unroll, lost barrier | S5 |
| `alloca` above 0 | array on the stack | S6 |

First ask what the original **really** had at compile time. In several slow kernels the original also read M, N and K at run time, so the sizes were not the cause.

## 2. The errors

**S1. A fixed size becomes a run-time value.** The original had `K`, strides, `TOPK` or split counts as template constants; the port reads them from `Params`. The compiler can no longer unroll, turn a divide into a shift, or drop a loop.
- Fix: function constants (or a template value) for sizes that the **model** fixes. Sizes that change per request (M, kv length) stay run time.
- **Strides count as much as sizes.** In one bmm port, fixed B, N and K alone left +2.6 %; with fixed strides too it was -0.5 %. A stride that contains M (`x_sb = M * K`) stays run time.
- **It can also make a kernel slower.** Known loop bounds make the compiler unroll everything, and a kernel that already uses many registers loses occupancy. Small M = 1 kernels gain most. Measure every kernel.
- Build specialized pipelines at load, never during a request. `PipelineCache.getOrCompileBundleFc` and `getOrCompileBundleFcBackground` are the load-time entry points. Request paths use `PipelineCache.requireBundleFc`, which fails with `PipelineNotPrepared` on a miss (`packages/quicksilver-core/device.zig`).

**S2. 64-bit index math.** `size_t(row) * size_t(ld)` gave 230 `mul i64` where the original had 3.
- Fix: `int`/`uint` for indices inside a tile, one 64-bit base offset outside the loop: `(base + row_off)[col]`, not `base[row_off + ulong(col)]`.
- Use `uint` shifts and masks for lane numbers. Signed `/ 8` and `% 8` cost extra instructions.

**S3. One kernel holds every variant.** A run-time `if (align_k) ... else ...` around an inlined core copied it 8 times: 15,000 lines of IR instead of 1,300.
- Fix: choose the variant when the pipeline is made (function constant, or its own graph). Branches on a mode must not stay in the hot loop.

**S4. Scalar loads and stores.** A fragment store wrote 32 to 96 single `bfloat` values where the original stored one tile. The same holds for threadgroup memory: 64 single loads where the original had one `vec<bfloat,4>` load in the loop.
- Fix: `vec<bfloat,4>` or a tensor tile store on full tiles; scalar code only for the tail.

**S5. Blind unrolling and a lost scheduling barrier.** In one port the worst row (+21.6 %) had the same constants as the original. The port had removed the original's `volatile` compiler barrier, unrolled everything and used 64-bit math, so too many values were alive at once. With the barrier, 32-bit indices and rolled loops back, it was +0.03 %.
- Fix: treat a strange-looking barrier or a rolled loop in the original as deliberate until a measurement says otherwise.

**S6. Arrays on the stack.** `acc[m]` with a run-time index, `[&]` lambdas, or an accumulator in a `cooperative_tensor` that no matrix op reads.
- Fix: named registers `a0..a15`, plain helper functions, `float acc[32]` with constant indices.

**S7. f32 and cast overhead.**
- An extra cast dispatch or f32 scratch buffer between two kernels: use a store hook that rounds and writes in one step.
- f32 in the matmul where the original used bf16 or f16 costs registers and memory traffic. But first check `kernel-port-numerics`: if the reference computes in f32, it stays f32.
- Safe math also slows `exp`, `rsqrt`, `divide`, `max`. Where the reference allows it, call `metal::fast::` for exactly that operation; do not switch the whole kernel to fast-math.
- Do not compile in both `exp` and a sigmoid table.

**S8. Other threadgroup counts.** The grid, the threadgroup size or the order of the axes changed.
- Too few threadgroups leave cores idle.
- Keep the original's grid first. Then try more, smaller groups.

**S9. Load order.** The original loads both inputs, then computes `exp`; the port loads the second input after it. In one port that cost 8.6 %. Issue all loads first.

**S10. Attribute types.** Position attributes as `uint3` with 64-bit math on a 1-D job, or `uint` where the original has `ushort`. Use the smallest `MetalAttrProfile` that fits, for example `.grid_1d` or `.minimal_u16` (`packages/quickgroup-fusion/src/contract.zig`).

**S11. M=1 pays for M=8.** One shared path for all row counts made a decode kernel 2.3 % slower. Keep the M=1 kernel, and make both paths bit-equal (`kernel-port-numerics`, section 4).

**S12. A value that is the same in all lanes is computed per lane.** Example: `row = col_idx >> 7` with 128 columns per row. Compute it once and broadcast it across the simdgroup, so that the GPU treats it as one scalar.

**S13. Small tables in `device` memory.** Index tables and sign tables belong in the `constant` address space.

**S14. Wide steps over a transposed view.** Several elements per thread (`wpt > 1`) help for stride 1 or a broadcast. For another inner stride they break the cache lines of the 32 lanes: keep `wpt = 1`.

**S15. A hoisted value costs registers.** One attention port loaded the query tile once before the key loop. That tile then stayed live beside the two output tiles, the stack spill grew from 656 to 1,248 bytes, and the kernel was 20 % slower. Loading it where it is used, as the original did, made it 2.2 % faster than the original.
- The AIR table does not show this. Compare the spill bytes and the register count of the compiled machine code for old and new.
- It goes both ways: a hoist saved registers in one kernel and cost 0.5 % in another. Measure a hoist alone.

**S16. Smaller staging than the original.** Halving the threadgroup stage (`K` rows 32 to 16) doubled the barriers and the `matmul2d` calls. Keep the original's stage size while it fits the threadgroup memory limit (`fusion.contract.MAX_SMEM_BYTES` is 32,768 bytes).

**S17. A constant loss per call is not in the kernel body.** When the loss in microseconds is the same for a short and a long kernel, look at what happens once per call: number and size of the bound arguments, `Params` size, the constant program of the pipeline, threads against threadgroups, the group size, barriers. Time one change at a time. Do not record an explanation as a cause before the timing confirms it.

**S18. Unroll pragmas.** Do not add or remove `#pragma clang loop unroll(...)` by rule. Metal 4.0 gave identical AIR for `unroll(full)` and `unroll(disable)` on a loop with barriers and `matmul2d`. A hand-unrolled 4-step unpack and MMA loop cost +5.4 %, against +0.25 % for the rolled loop.
- Fix: check in the AIR whether the pragma took effect, and decide by a timed A/B (section 4). Fewer registers or bytes are not a goal of their own.

**S19. Two signed 32-bit offsets on one pointer.** A helper gets `p + int(r*16)*ld + int(c)*16` and adds `int(xy.y)*ld + int(xy.x)` inside. LLVM cannot join the two `sext i32 -> i64` address steps: 22 to 31 % more code in GEMM loops, and more registers.
- Fix: shift the base pointer once before the fragment loop, then use one offset `(r0 + 8*h)*ld + c0`.

**S20. A hand-written integer min or max in a hot loop.** `(a < b) ? a : b` compiles to `llvm.smin`, `metal::min` to `air.min`. In one GEMM scale epilogue this cost 0.3 to 2.1 %.
- Fix: `metal::min` and `metal::max`, as the original.

**S21. A function constant that the MPP store path needs.** A row or column count as a function constant folds in the kernel's own code, but not in the tile store before the MPP lowering.
- Fix: pass that one size as a template value (one graph per served size). The other sizes may stay function constants.

**S22. More rows than the call has.** A path for up to 8 rows that always computes 8 made a 3-row call 92 % slower. Run the real row count, as the original did.

**S23. Hardware reductions replaced by shuffles.** A NaN-safe max or min that shuffles by hand cost 4 to 7 % in one output layer. Use `simd_max` and `simd_min` and handle NaN beside them, as `qs_simd_max_nan_f32` and `qs_simd_min_nan_f32` do (`packages/qs_nonfinite/qs_nonfinite.h`).

## 3. Order of work

1. AIR table, original against port, one row per family. Post the cause per family **before** you change code.
2. Repair the real porting errors: S2 to S6, S9, S10, S12 to S19. They need no new feature.
3. Then the constants of S1, one kernel at a time.
4. Check the bits again after every step.

## 4. The measurement that counts

This is the one speed-gate rule. Other skills point here.

Take speed numbers only from the maintainers' shared test harness: its microbenchmark for single kernels, its standard cell for the server (`docs/METAL-EPIC.md`, "Evidence for every performance decision"). Do not write another timing loop. For a kernel, our paired speed test counts only when:

- **The copy control is distinct MSL text.** Metal merges a copy with the same text, so it reads 0.00 % and proves nothing.
- **Build orders are balanced**, and the result reports the spread of each order.
- **The control stays within 0.1 %.** You may double the run count once. If the control is still over the limit, the row is neither a pass nor a fail.
- **The timer covers the whole served step**, with cold inputs larger than the system-level cache, and every kernel that the change touches. `docs/METAL-EPIC.md` says to keep a main-memory test above 256 MiB. Setup outside the timer is not measured: a route-scan change showed +0.7 % only once the scan was inside the timer.
- **A launch timed alone is no evidence.** In one port, a launch timed alone read 1.5 us faster while its step was 2 us slower.

Then:

- A row passes when it is not slower.
- Then the server: the standard cell for every pack that uses the kernel (`qsrv bench` runs it for one model). A kernel gain is not yet a server gain.
- Cover short and long shapes and M=1 to 8. The same change can win at one size and lose at another.
- The old kernel is deleted only when every row passes.

Related: `kernel-port-numerics`, `kgdag-air-zero-overhead`, `perf-lens-threadgroup-scheduling`, `perf-lens-occupancy`, `perf-lens-starvation`, `perf-lens-compute-unit`.
