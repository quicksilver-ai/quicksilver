---
name: kernel-port-numerics
description: >-
  Common errors that change the values when a GPU kernel is ported (Metal,
  KGDAG, NAX, HSA): f32 against bf16/f16 rounding points, double rounding, f32
  sums and state, f32/f64 angles, sigmoid formulas, reduction order, FMA and
  fast-math, NaN handling, ties, and M=1 against M=2..8 rows. Load before
  porting, fusing or reviewing any kernel that must match a reference, and when
  parity shows a few differing values, text changes, or drafting changes the
  greedy text.
---

# Kernel ports: errors that change the values

Every entry below happened in a real port. The examples are short and describe one case each.

**The one rule:** a port keeps the reference's dtype at **every** step, not only at the inputs and outputs. f32 is not "safer" and bf16 is not "close enough": either choice changes bits if the reference made the other one.

## 1. Before you write code: the dtype table

Read the reference source (stock MLX, or the original kernel) and fill one row per step. Put the table in the PR.

| Step | Operand dtypes | Computed in | Rounded to | Stored as |
|---|---|---|---|---|
| example: `sig = sigmoid(conv)` | bf16 | f32 | **bf16** | register |
| example: `c * sig` | bf16, **rounded** sig | f32 | bf16 | bf16 |

If you cannot name the rounding point of a step, you have not read enough of the reference.

## 2. f32 / bf16 / f16 errors

| # | Error | Example | Do this |
|---|---|---|---|
| F1 | **A rounding step is lost in a fusion.** Two dispatches had a bf16 buffer between them; the fused kernel keeps the value in f32. | A fused kernel kept a sigmoid in f32; the reference rounds it to bf16 before the multiply. | Keep the round: `float(bfloat(x))` where the bf16 buffer used to be. |
| F2 | **An extra rounding step is added.** An f32 value goes through bf16 because a helper or buffer is bf16. | `1 + w` of an RMSNorm was rounded to bf16 where stock keeps f32. | `float(1) + float(w)`; no bf16 temporary. |
| F3 | **Recurrent state in another dtype than the reference.** | A recurrent state was moved to a bf16 buffer, and bit parity was lost until it was f32 again. | State that feeds itself keeps the reference dtype. The dtype can differ per pack: per pack, check the reference. An error there grows with every token. |
| F4 | **Sum in bf16.** bf16 has 8 significant bits: a sum of terms of similar size stops growing after a few hundred of them. | Stock added weighted scores in f32 and rounded once at the end; a bf16 chain did not match, and the prefill text differed. | Accumulate in f32, round once, where the reference rounds. |
| F5 | **Logits: f32 on one path, bf16 on the other.** | The LM head rounded to bf16 at M=1 but took the argmax of f32 logits at M>=2, so drafting changed the text. | One rounding rule for all row counts. |
| F6 | **Ranking before rounding.** | A router ranked f32 scores; stock ranks the probabilities **after** rounding to bf16, where unequal scores become ties. | Rank exactly the values that the reference ranks, then apply its tie rule. |
| F7 | **f32 angles at long context.** | RoPE angles from f32 `exp2` drifted at long positions. | Follow the reference's method. Where it uses f64, build the table on the host in f64 (Metal has no f64). |
| F8 | **sigmoid / exp computed another way.** | A plain f32 sigmoid rounded to bf16 differed from stock's `Sigmoid` for some bf16 inputs. | Use the reference's exact formula in the reference's type, and test all 65,536 bf16 inputs. |
| F9 | **Scale applied in bf16.** | An NVFP4 global scale was multiplied into bf16 weights: large scales gave inf and NaN, tiny ones gave 0. | Apply it in f32 after the matmul. Test the largest and smallest scale. |
| F10 | **f16 in place of bf16.** f16 ends at 65504; bf16 has the range of f32 but fewer bits. They are not exchangeable. | An input was served in f16, and no test covered that dtype. | The type is part of the kernel's name, contract and test operand. |
| F11 | **A wrong dtype label.** | f32 scores were bound as f16; a filter looked for `"float"` where the table says `"float32"`, so it tested 0 rows. | Never re-label a buffer. A filter that matches 0 rows must fail. |
| F12 | **Only the NaN rule differs.** | Stock's host cast writes every bf16 NaN as `0x7FC0` (`__MLX_BFLOAT_NAN__`). On the GPU, `qs_f32_to_bf16_rne` keeps the quiet-NaN payload, while the native `bfloat(...)` gives `0x7FC0` on native-BF16 Apple GPUs (`packages/quickgroup-common/include/qs_kernel.h`). | Decide which side makes the value, host or GPU, and use that side's rule. |

A separate cast dispatch (round to bf16, then cast to f32) is often not needed: a store hook that rounds to bf16 and writes f32 gives the same bits. Do not drop the round with the dispatch.

## 3. Order, FMA and fast-math

| # | Error | Do this |
|---|---|---|
| O1 | **Another reduction order.** Lane count, simdgroups per row, unroll factor, or `simd_sum` instead of a loop all change the f32 sum. In one MoE port, 16 lanes instead of 32 changed the text. | Same lanes, same tree, same order of terms. If the port needs more parallelism, keep the leaves and the tree and only spread them. |
| O2 | **FMA added or lost.** `a*b + c` and `fma(a,b,c)` differ. | Same contraction as the reference. `.mlx_safe` and `.mlx_stock` contract (`QS_FP_CONTRACT_ON`); `.precise` does not (`packages/quicksilver-core/backend/math_mode.zig`). |
| O3 | **Fast-math removes a check.** `isnan`, `isfinite` and clamps can be folded away. | Test the bits of an f32: `(as_type<uint>(x) & 0x7FFFFFFFu) >= 0x7F800000u` is true for inf and NaN; `>` is true for NaN only. The helpers in `packages/qs_nonfinite/qs_nonfinite.h` do this. |
| O4 | **`fmax`/`fmin`/`max` swallow NaN.** A NaN gate became 0.5; a NaN logit became -inf and the error check saw nothing. `air.fast_fmax` and `air.fmax` both drop NaN; the zero-overhead checker refuses both in `qs_nonfinite.h`. | Check the bits for NaN before the max (O3), and let it through, as `qs_max_nan_f32` does. Changing `max` to `fast::max` is no test mutant if both compile to the same AIR. Check the unit's math mode too. |
| O5 | **Overflow in a helper.** softplus via `log1p(exp(x))` gives inf for large x and poisoned the whole state. | Clamp exactly as the reference does, and test above the limit. |
| O6 | **Float atomics.** The order of completion changes the sum from run to run. | Forbidden. Fixed point or a sorted sum. |
| O7 | **Signed zero from the start of a sum.** `acc = a*b` first gives -0 when every product is -0; `acc = 0.0f; acc += a*b` gives +0. | Start the sum as the reference does. Add a row where every product is -0. |
| O8 | **Lanes hold different sums.** On AMD, a wave sum made with `row_ror` steps can leave groups of lanes with different bits. | Follow the sum to where it is used. If it is not broadcast, the CPU reference models every lane. |
| O9 | **Ties.** | Argmax: the lowest index wins (`packages/quickgroup-common/include/qs_kernel.h`). For top-k and routing, read the reference's tie rule. Test a tie at the last place, across lanes, simdgroups and threadgroups. |

## 4. One row must equal the same row among several

Kernels are chosen by row count M, so M=1 (decode) and M=2..8 (draft check) often run different code. If they differ in one bit, **drafting changes the greedy text**.

- For every kernel family, compute a row alone and the same row inside M=2..8 and compare the bits.
- Check the same at each switch: tile edges (for example M=16/17, 63/64/65), dense/sparse, short/long context.

## 5. Find the first wrong step

1. Record the reference's values after every sub-step of the first layers (exact bits, not a tolerance).
2. The **first** step that differs is the one to look at. Later differences are only the consequence.
3. Read the pattern:

| Pattern | Likely cause |
|---|---|
| A few values, 1 ULP | rounding point (F1, F2), FMA (O2) |
| Many values, 1 to 2 ULP | reduction order (O1), bf16 sum (F4) |
| Grows with position or tokens | state (F3), angles (F7) |
| Only some rows or experts | rank or tie (F6, O9), tail tile |
| Only at M>=2, or only with a drafter | section 4 |
| Another result on every run | atomics (O6), missing barrier, buffer not initialized |

## 6. Is the reference right?

A wrong reference gives a green test for a wrong kernel.

| # | Error | Do this |
|---|---|---|
| R1 | **Our own code compared with our own code.** The same change altered both the old and the new path, or both paths take the same route. | Every port has one anchor that does not depend on our code: stock output or recorded stock data. |
| R2 | **The reference compiled in the port's math mode.** Fast against fast gave 0 ULP and hid the error. | The reference uses the kernel's **served** math mode. |
| R3 | **Not the kernel that stock really runs.** A public matmul op can take a gemv kernel for small M while stock's block calls the GEMM kernel directly; a function under `mx.compile` is fused, eager stock is not. | Trace which stock kernel runs for this shape, and compare with that one. |
| R4 | **A tolerance hides truncation.** Rounding to nearest and cutting off differ by at most 1 ULP, so a 1-ULP tolerance passes a kernel that cuts off. | Exact check of round-to-nearest-even, and a broken kernel that truncates, for every rounded output. |

## 7. Proof before you say "done"

- 0 differing bits against the reference on real shapes, plus tails (M=3, 15, 33), padded strides, and tiles that are not full.
- Values that reach the hard cases: large and tiny scales, NaN, +inf, -inf, -0, ties, x above each clamp. Random values around 1 find none of F6, F9, O4, O5, O7.
- One broken kernel per risk: drop the round, flip the order, change the tie. Each must turn the test red.
- **Never raise a tolerance to make it green.** Name the step that differs. If the difference is on purpose, the maintainer decides, and a KLD run shows the quality.

Related: `kernel-port-speed`, `kgdag-verification-parity`, `perf-lens-determinism-parity`.
