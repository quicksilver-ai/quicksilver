---
name: kernel-port-speed
description: >-
  Common errors that make a ported GPU kernel slower than the original although
  its bits are right: sizes read at run time, 64-bit index math, code copied per
  variant, scalar loads and stores, lost barriers, blind unrolling, f32 or cast
  overhead, wrong threadgroup counts. Load before porting a Metal, KGDAG or NAX
  kernel, when a speed gate shows a regression against v1 or stock MLX, and
  before tuning any single row.
---

# Kernel ports: errors that cost speed

Measured in real v1-to-v2 kernel ports: dozens of kernels produced bit-identical outputs yet ran measurably slower, so **parity says nothing about speed**.

**Do not tune row by row.** Compare the compiled code first; one cause usually explains a whole family.

## 1. Compare the AIR before you change anything

```bash
SDK=$(xcrun --show-sdk-path --sdk macosx)
# the same flags for both sides; this is .mlx_safe. NAX intrinsics need the version flag.
# The two -D are only for v1 sources; generated KGDAG files contain them already.
xcrun -sdk macosx metal -isysroot "$SDK" -std=metal4.0 -O2 \
  -mmacosx-version-min=26.2 -fno-fast-math \
  -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1 -S -emit-llvm -o v1.ll v1.metal   # and v2
```

Count these for both and put the table in the PR: IR lines, basic blocks, `mul i64`, `sdiv/srem/udiv/urem`, loads from `Params`, device loads and stores (and their width), threadgroup loads, `run_cooperative` calls, `alloca`, barriers, `exp`.

| What you see in v2 | Cause | Section |
|---|---|---|
| more loads from `Params`, new `mul`/`div` | sizes at run time | S1 |
| many `mul i64` | 64-bit index math | S2 |
| 10 to 20 times the IR, many `run_cooperative` calls | copies per variant | S3 |
| 32, 64 or 96 stores of one `bfloat` | scalar loads/stores | S4 |
| fewer blocks, more values alive at once | blind unroll, lost barrier | S5 |
| `alloca` above 0 | array on the stack | S6 |

First ask what v1 **really** had at compile time. In several slow kernels v1 also read M, N and K at run time, so the sizes were not the cause.

## 2. The errors

**S1. A fixed size becomes a run-time value.** v1 had `K`, strides, `TOPK`, split counts as template constants; v2 reads them from `Params`. The compiler can no longer unroll, turn a divide into a shift, or drop a loop.
- bmm +3.5 to +5.2 %, narrow decode +25 %, gather_x +11.9 %. The reverse also holds: making `HC = 4` a constant gave -13.9 %.
- Fix: function constants (or a template value) for sizes that the **model** fixes. Sizes that change per request (M, kv length) stay run time.
- **Strides count as much as sizes.** bmm with fixed B, N, K alone went from +3.8 % to +2.6 %; with the fixed strides too it was -0.5 %. A stride that contains M (`x_sb = M * K`) stays run time.
- **It can also make a kernel slower:** GDN verify +7 to +21 %, narrow dense +4 %. Known loop bounds make the compiler unroll everything, and a kernel that already uses many registers loses occupancy. Small M = 1 kernels gain most (int8 `o_proj` -32 %, HINT8 MoE S2 -25 %). So measure every kernel.
- Building a specialized pipeline costs about 35 ms the first time; later loads take it from Metal's cache (43 pipelines in 48 ms). Prepare them in parallel at load, never during a request.

**S2. 64-bit index math.** `size_t(row) * size_t(ld)` gave 230 `mul i64` where v1 had 3.
- Fix: `int`/`uint` for indices inside a tile, one 64-bit base offset outside the loop: `(base + row_off)[col]`, not `base[row_off + ulong(col)]`.
- Use `uint` shifts and masks for lane numbers. Signed `/ 8` and `% 8` cost extra instructions.
- In Metal write `uint64_t(1)`, not `1ull`.

**S3. One kernel holds every variant.** A run-time `if (align_k) ... else ...` around an inlined core copied it 8 times: 15,000 lines of IR instead of 1,300.
- Fix: choose the variant when the pipeline is made (function constant, or its own graph). Branches on a mode must not stay in the hot loop.

**S4. Scalar loads and stores.** `store_frag` wrote 32 to 96 single `bfloat` values where v1 stored one tile. The same for threadgroup memory: 64 single loads where v1 had one `vec<bfloat,4>` load in the loop.
- Fix: `vec<bfloat,4>` or a tensor tile store on full tiles; scalar code only for the tail. Lane int8 prefill: +15.3 %, most of it from this error (the sizes of S1 were about 2 %).

**S5. Blind unrolling and a lost scheduling barrier.** The worst row, qmv_nax2 at +21.6 %, had the same constants as v1. v2 had removed v1's `volatile` compiler barrier, unrolled everything and used 64-bit math; too many values were alive at once.
- Fixed sizes alone: still +16.6 %. With the barrier, 32-bit indices and rolled loops back: +0.03 %. [turbonax 7b0ebf7]
- Fix: treat a strange-looking barrier or an un-unrolled loop in v1 as deliberate until a measurement says otherwise.
- The reverse happens too: a needed `unroll(full)` that was lost. Decide per loop, by measurement.

**S6. Arrays on the stack.** `acc[m]` with a run-time index, `[&]` lambdas, or an accumulator in a `cooperative_tensor` that no matrix op reads.
- Fix: named registers `a0..a15`, plain helper functions, `float acc[32]` with constant indices.

**S7. f32 and cast overhead.**
- An extra cast dispatch or f32 scratch buffer between two kernels: use a store hook that rounds and writes in one step.
- f32 in the matmul where v1 used bf16 or f16: more registers and memory traffic. But first check `kernel-port-numerics`: if the reference computes in f32, it stays f32.
- Safe math also slows `exp`, `rsqrt`, `divide`, `max`. Where the reference allows it, call `metal::fast::` for exactly that operation; do not switch the whole kernel to fast-math. [turbonax 1ff1b38]
- Keep `exp` and the sigmoid table from both being compiled in.

**S8. Other threadgroup counts.** The grid, the threadgroup size or the order of the axes changed.
- Too few threadgroups leave cores idle: the row quantizer needs about 256 before the wide version pays.
- Keep v1's grid first. Then try more, smaller groups.

**S9. Load order.** v1 loads both inputs, then computes `exp`; v2 loads the second input after it. That cost geglu 8.6 %, and 12 % at M=1. Issue all loads first. [quicksilver 84d367c]

**S10. Attribute types.** Position attributes as `uint3` with 64-bit math on a 1-D job, or `uint` where v1 has `ushort`. Use the smallest profile that fits (`grid_1d`, `minimal_u16`). [quicksilver 2809238, 613055e]

**S11. M=1 pays for M=8.** One shared path for all row counts made HINT8 plain decode 2.3 % slower. Keep the M=1 kernel, and make both paths bit-equal (`kernel-port-numerics`, section 4).

**S12. A value that is the same in all lanes is computed per lane.** Example: `row = col_idx >> 7` with 128 columns per row. Use `simd_broadcast_first(row)`, so that the GPU treats it as one scalar. [turbonax d26ccb7]

**S13. Small tables in `device` memory.** Index tables and sign tables belong in the `constant` address space; they miss the constant cache otherwise. [turbonax 44275f8]

**S14. Wide steps over a transposed view.** Several elements per thread (`wpt > 1`) help for stride 1 or a broadcast. For another inner stride they break the cache lines of the 32 lanes: keep `wpt = 1`. [quicksilver 2809238]

**S15. A value hoisted out of the loop costs registers.** `lane_tail` loaded the query tile `qT` once before the key loop. That tile (64 registers a thread) then stayed live beside the two output tiles, the stack spill went from 656 to 1,248 bytes, and the kernel was 20 % slower.
- Fix: load it where it is used, as v1 did (`op.run(tQ, tK, S)` from the tensor; it comes from the L1 cache). Result: 2.2 % faster than v1. [turbonax b2a222fe]
- The AIR table does not show this. Compare the spill bytes and the register count of the compiled machine code for old and new.

**S16. Smaller staging than v1.** Halving the threadgroup stage (`K` rows 32 to 16) doubled the barriers and the `matmul2d` calls. Together with the softmax loop and the constants it cost about 8 %. Keep v1's stage size while it is within 32 KiB. [turbonax 5a9139dc]

**S17. A constant loss per call is not in the kernel body.** Two ported kernels of 14 and 26 us were both about 0.1 us slower. Making the native code of the body equal to the original (by the order of the thread attributes) did not change that: +0.65 to +0.77 % and +0.37 to +0.42 % afterwards. When the loss in microseconds is the same for a short and a long kernel, look at what happens once per call: number and size of the bound arguments, `Params` size, the constant program of the pipeline, threads against threadgroups, the group size, barriers. Do not record an explanation as a cause before the timing confirms it. [quicksilver #1720] For gather_mm the cause was found by timing one change at a time: the row pointers hoisted out of the loop (+0.56 % alone). Buffer order, attribute order and a 40-byte `Params` had no effect; a better order of the `Params` fields gained 0.4 %. [quicksilver #1756]

**S18. `unroll(disable)` on a small fixed loop that v1 unrolled.** The code gets smaller and spills less, and the kernel still gets slower, because the loads can no longer overlap the matrix calls of the next step. gather_qmm staged mxfp4 +23.7 % (4 steps), db64 +8.1 % (2 steps).
- Fix: where v1 has `STEEL_PRAGMA_UNROLL` on a loop of 2 to 4 steps, unroll it too. Fewer registers or bytes are not a goal of their own; the time decides.

**S19. Two signed 32-bit offsets on one pointer.** A helper gets `p + int(r*16)*ld + int(c)*16` and adds `int(xy.y)*ld + int(xy.x)` inside. LLVM cannot join the two `sext i32 -> i64` address steps: 22 to 31 % more code in GEMM loops, more registers. Router rows +4 to +5 %.
- Fix: shift the base pointer once before the fragment loop, then use one offset `(r0 + 8*h)*ld + c0`.

**S20. Unbounded sign-mask helper when `K` has a contract cap.** Calling `tnx_sign_mask8(col_off)` instead of `tnx_sign_mask8_lut(col_off)` when `K <= 16384` inlines the `k >= 16384` 8-iteration 64-bit SplitMix64 fallback loop at every call site (~3.1 KiB GPU `__text` per site, up to 38.8 KiB / +45 % on unrolled multi-segment cores).
- Fix: call the lookup version of the sign mask (`tnx_sign_mask8_lut`) whenever `K` has a bound.

**S21. A hand-written integer min or max in a hot loop.** `(a < b) ? a : b` compiles to `llvm.smin`, `metal::min` to `air.min`. In the scale epilogue of a GEMM this cost 58 bytes of machine code and 0.3 to 2.1 % on all eight unsplit INT8 rows; the smaller the row length, the larger the share.
- Fix: `metal::min` and `metal::max`, as v1.

**S22. A function constant that the MPP store path needs.** A row or column count as a function constant folds in the kernel's own code, but not in the tile store before the MPP lowering. The constant section grew from 576 to 640 bytes and two router rows lost 0.6 and 1.2 %.
- Fix: pass that one size as a template value (one graph per served size). The other sizes may stay function constants; they gave the same machine code.

**S23. More rows than the call has.** A path for up to 8 rows that always computes 8 made a 3-row call 92 % slower. Run the real row count, as v1 did.

**S24. Hardware reductions replaced by shuffles.** A helper for NaN-safe max or min that shuffles by hand cost 4 to 7 % in the output layer. Use `simd_max` and `simd_min` and handle NaN beside them.

**S15 in both directions.** Hoisting saved 16 registers in one MoE kernel and cost 0.5 % in gather_mm, where only the row pointers moved out of the loop. Measure a hoist alone.

## 3. Order of work

1. AIR table, v1 against v2, one row per family. Post the cause per family **before** you change code.
2. Repair the real porting errors: S2 to S6, S9, S10, S12 to S19. They need no new feature.
3. Then the constants of S1, one kernel at a time.
4. Check the bits again after every step.

## 4. The measurement that counts

- Kernel speed: use a paired A/B kernel microbenchmark on target hardware (old vs new, reporting noise/variance), never ad-hoc single-run timers.
- A row passes when it is not slower. A row whose noise is over the limit is neither a pass nor a fail.
- Then the server: the standard cell for every pack that uses the kernel. A kernel gain is not yet a server gain.
- Cover short and long shapes and M=1 to 8. The same change can win at one size and lose at another (narrow decode +25 %, prefill -14 % in one port).
- The old kernel is deleted only when every row passes.

Related: `kernel-port-numerics`, `kgdag-air-zero-overhead`, `perf-lens-threadgroup-scheduling`, `perf-lens-occupancy`, `perf-lens-starvation`, `perf-lens-compute-unit`.
