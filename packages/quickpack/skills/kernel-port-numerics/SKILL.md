---
name: kernel-port-numerics
description: >-
  Common errors that change the values when a GPU kernel is ported (Metal,
  KGDAG, NAX, HSA): f32 against bf16/f16 rounding points, double rounding, f32
  sums and state, f32/f64 angles, sigmoid tables, reduction order, FMA and
  fast-math, NaN handling, ties, and M=1 against M=2..8 rows. Load before
  porting, fusing or reviewing any kernel that must match a reference, and when
  parity shows a few differing values, text changes, or drafting changes the
  greedy text.
---

# Kernel ports: errors that change the values

Every entry below happened in our own ports (turbonax, qwen4, quicksilver). The references in brackets let you read the real fix.

**The one rule:** a port keeps the reference's dtype at **every** step, not only at the inputs and outputs. f32 is not "safer" and bf16 is not "close enough": either choice changes bits if the reference made the other one.

## 1. Before you write code: the dtype table

Read the reference source (stock MLX, or the v1 kernel) and fill one row per step. Put the table in the PR.

| Step | Operand dtypes | Computed in | Rounded to | Stored as |
|---|---|---|---|---|
| example: `sig = sigmoid(conv)` | bf16 | table / f32 | **bf16** | register |
| example: `c * sig` | bf16, **rounded** sig | f32 | bf16 | bf16 |

If you cannot name the rounding point of a step, you have not read enough of the reference.

## 2. f32 / bf16 / f16 errors

| # | Error | What went wrong | Do this |
|---|---|---|---|
| F1 | **A rounding step is lost in a fusion.** Two dispatches had a bf16 buffer between them; the fused kernel keeps the value in f32. | PLE tree kernel kept the sigmoid in f32; the reference rounds it to bf16 before the multiply. [turbonax #38, #86] | Keep the round: `float(bfloat(x))` where the bf16 buffer used to be. |
| F2 | **An extra rounding step is added.** An f32 value goes through bf16 because a helper or buffer is bf16. | `1 + w` of the q/k RMSNorm rounded to bf16, stock keeps f32: RMS difference 1.1e-2. HC `1 + delta`: the same error. [turbonax a1aef54, the oQ4e cores] | `float(1) + float(w)`; no bf16 temporary. |
| F3 | **Recurrent state in another dtype than the reference.** | GDN SSM state was moved to a bf16 ping-pong buffer and bit parity was lost until it was f32 again; the log-decay `g` must also stay f32. Only `apd = bf16(a + dt_bias)` is rounded. [qwen4 b984e05, 1e67d23] | State that feeds itself keeps the reference dtype, and that can depend on the pack: HINT8 and stock keep the GDN state in f32, HINT4L keeps it in bf16 on purpose. Read the preset. An error there grows with every token. |
| F4 | **Sum in bf16.** bf16 has 8 significant bits: a sum of terms of similar size stops growing after a few hundred of them. | DSA indexer: stock adds the head-weighted scores in f32 and rounds once at the end; a bf16 chain does not match it, and the prefill text differed. | Accumulate in f32, round once, where the reference rounds. |
| F5 | **Logits: f32 on one path, bf16 on the other.** | The LM head rounded to bf16 at M=1 but took the argmax of f32 logits at M>=2, so drafting changed the text. [qwen4 47032f4] | One rounding rule for all row counts. |
| F6 | **Ranking before rounding.** | The router ranked f32 scores; stock ranks the probabilities **after** rounding to bf16, where unequal scores become ties: 29 of 500 rows differed. [turbonax #135, e19bfd83] | Rank exactly the values that the reference ranks, then apply its tie rule. |
| F7 | **f32 angles at long context.** | RoPE angles from f32 `exp2` are off by about 1e-3 from position 16K on. [qwen4 b984e05] | Follow the reference's method. Where it uses f64, build the table on the host in f64 (Metal has no f64). |
| F8 | **sigmoid / exp computed directly.** | A plain f32 sigmoid rounded to bf16 differs from MLX's `Sigmoid<bfloat>` for 1,089 of 65,536 inputs. [turbonax 23de343] | Use the exact table, and test all 65,536 inputs. |
| F9 | **Scale applied in bf16.** | The NVFP4 global scale was multiplied into bf16 weights: large scales gave inf and NaN, tiny ones gave 0. [quicksilver ef6b6b3] | Apply it in f32 after the matmul. Test the largest and smallest scale. |
| F10 | **f16 in place of bf16.** f16 ends at 65504, bf16 has the range of f32 but fewer bits. They are not exchangeable. | The served Q2 LM head takes `x_rot` in f16, and no test covered that dtype. [qwen4#51] | The type is part of the kernel's name, contract and test operand. |
| F11 | **A wrong dtype label.** | f32 scores were bound as f16 [qwen4 31a04ed]; a filter looked for `"float"` where the table says `"float32"`, so it tested 0 rows [turbonax #133, repaired in #137]. | Never re-label a buffer. A filter that matches 0 rows must fail. |
| F12 | **Only the NaN rule differs.** | Stock's host cast writes every bf16 NaN as 0x7FC0; Metal's cast keeps sign and payload. [quicksilver fc8e769] | Decide which side makes the value, host or GPU, and use that side's rule. |

A separate cast dispatch (`logits_bf16`, then `cast_bf16_to_f32`) is often not needed: a store hook that rounds to bf16 and writes f32 gives the same bits. Do not drop the round with the dispatch.

## 3. Order, FMA and fast-math

| # | Error | Do this |
|---|---|---|
| O1 | **Another reduction order.** Lane count, simdgroups per row, unroll factor, or `simd_sum` instead of a loop all change the f32 sum. HINT8 MoE with 16 lanes instead of 32 changed the text on 3 of 3 prompts. [qwen4 #63, 944f516] | Same lanes, same tree, same order of terms. If the port needs more parallelism, keep the leaves and the tree and only spread them. |
| O2 | **FMA added or lost.** `a*b + c` and `fma(a,b,c)` differ. | Same contraction as the reference. `.mlx_safe` = safe math with contraction on. |
| O3 | **Fast-math removes a check.** `isnan`, `isfinite` and clamps can be folded away. | Test the bits of an f32: `(as_type<uint>(x) & 0x7FFFFFFFu) >= 0x7F800000u` is true for inf and NaN; `>` is true for NaN only. |
| O4 | **`fmax`/`fmin`/`max` swallow NaN.** A NaN gate became 0.5; a NaN logit became -inf and the error check saw nothing. In Metal 4.0 `metal::max` and `metal::fast::max` give the same AIR (`air.fast_fmax`), also in safe mode; only `metal::precise::max` gives `air.fmax`, and that drops NaN too. In a fast-math unit even `(a > b) ? a : b` is folded back into `fast_fmax`. [qwen4 ad99db9, turbonax 9fd8504, turbonax #110] | Check the bits for NaN before the max (O3), and let it through. Changing `max` to `fast::max` is no test mutant: the code is the same. Check the unit's math mode too. |
| O5 | **Overflow in a helper.** softplus via `log1p(exp(x))` gives inf from x = 88.7 and poisoned the whole state. [qwen4 ad99db9] | Clamp exactly as the reference does (here `x > 20`), and test above the limit. |
| O6 | **Float atomics.** The order of completion changes the sum from run to run. | Forbidden. Fixed point or a sorted sum. |
| O7 | **Signed zero from the start of a sum.** `acc = a*b` first gives -0 when every product is -0; `acc = 0.0f; acc += a*b` gives +0. [turbonax #64] | Start the sum as the reference does. Add a row where every product is -0. |
| O8 | **Lanes hold different sums.** On AMD, a wave sum made with `row_ror` leaves groups of lanes with different bits. [quicksilver 79c1d25] | Follow the sum to where it is used. If it is not broadcast, the CPU reference models every lane. |
| O9 | **Ties.** | Experts: highest index. Blocks and logits: lowest index. Test a tie at the last place, across lanes, simdgroups and threadgroups. |

## 4. One row must equal the same row among several

Kernels are chosen by row count M, so M=1 (decode) and M=2..8 (draft check) often run different code. If they differ in one bit, **drafting changes the greedy text** (qwen4#84, turbonax#38).

- For every kernel family, compute a row alone and the same row inside M=2..8 and compare the bits.
- Check the same at each switch: M=16/17, 63/64/65, dense/sparse, short/long context.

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
| R1 | **Our own code compared with our own code.** The same PR changed v1 and v2 alike, or both paths take the same route. [turbonax #135, quicksilver #1419] | Every port has one anchor that does not depend on our code: stock output or recorded stock data. |
| R2 | **The reference compiled in the port's math mode.** Fast against fast gave 0 ULP and hid the error. [turbonax #62] | The reference uses the **served** mode (column MATH_MODE in `tests/data/qwen4-served-dispatches.tsv`). |
| R3 | **Not the kernel that stock really runs.** `mlx_matmul` takes gemv for M <= 15, while stock's block calls `steel_matmul` directly; a function under `mx.compile` is fused, eager stock is not. [quicksilver #1419, #1448] | Trace which stock kernel runs for this shape, and compare with that one. |
| R4 | **A tolerance hides truncation.** Rounding to nearest and cutting off differ by at most 1 ULP; 4 stores that cut off passed. [quicksilver #1015] | Exact check of round-to-nearest-even, and a broken kernel that truncates, for every rounded output. |

## 7. Proof before you say "done"

- 0 differing bits against the reference on real shapes, plus tails (M=3, 15, 33), padded strides, and tiles that are not full.
- Values that reach the hard cases: large and tiny scales, NaN, +inf, -inf, -0, ties, x above each clamp. Random values around 1 find none of F6, F9, O4, O5, O7.
- One broken kernel per risk: drop the round, flip the order, change the tie. Each must turn the test red.
- **Never raise a tolerance to make it green.** Name the step that differs. If the difference is on purpose, the coordinator decides, and a KLD run shows the quality.

Related: `kernel-port-speed`, `kgdag-verification-parity`, `perf-lens-determinism-parity`.
