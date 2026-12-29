---
name: perf-lens-algorithmic-work
description: >-
  Algorithmic work-reduction and dead-output diagnostic lens. Load before
  micro-optimizing kernels to eliminate discarded or unused compute, weak
  speculative-drafting or attention algorithms, redundant full-vocab
  projections, and unnecessary serving-mode work.
---

# Performance Lens: Algorithmic Work and Dead Outputs

Use this lens to ask **whether the graph does unnecessary work at all** before you spend days to make one kernel 5 % faster. The other lenses make a fixed graph run faster. This lens removes work that should never run, or replaces an algorithm with an equivalent one that has a higher ceiling.

## 1. Failure modes to audit

| Failure mode | Signature | Example |
|---|---|---|
| **Dead or discarded compute on the critical path** | A kernel computes wide outputs, and the consumers read only a slice or nothing | A prefill block projects full Q, K and V when only K and V are read. Draft-tap work runs on steps where drafting is off, or on every prefill chunk when only the last window is used. |
| **Speculative-decoding ceiling** | Decode is capped by few accepted tokens per round, although verify is fast | A fixed draft depth caps the tokens per round. A deeper block drafter can raise the ceiling on the same weights. |
| **Full-vocab LM head without screening** | The LM head dominates the decode or verify step | An exact screen plus an exact rescore of the top candidates can cut the step, if greedy parity holds. |
| **Wrong attention or scan form for the context length** | A per-token loop or a multi-dispatch sparse path runs where a cheaper form exists | Sparse attention at short context where one dense dispatch is enough. A sequential token scan where a chunkwise form exists. Scalar attention for multi-token verify where a split-KV form exists. |
| **Missing prefix reuse** | A repeated system or code prefix is prefilled again on every turn | Prefix KV caching skips most of the prefill on multi-turn workloads. Keep it off for cold-prefill benchmarks. |
| **More precision than the bulk state needs** | A long-context KV cache or a large intermediate is stored in F32 when F16 or BF16 passes the KLD/PPL gate | F32 KV doubles attention memory traffic and halves the slots that fit. Gate every precision change behind the KLD/PPL acceptance. |

## 2. How to measure

1. **Dead-output audit:** for every dispatch in prefill and decode, find what fraction of its output bytes the downstream ops read. Flag a dispatch whose output is mostly unread.
2. **Headroom against the floor:** compare the current tok/s with the hardware floor of the current algorithm and with the floor of known exact alternatives.
3. **Regime crossovers:** check every algorithm switch threshold (dense against sparse attention, scalar against split-KV verify, speculative decode against batched decode) against the crossover measured on the target hardware.

## 3. Fixes, in order

1. **Delete dead compute first.** Compute only the slice that is read. Gate side work, such as draft taps, on the steps that use it.
2. **Adopt exact algorithmic accelerators.** Raise the accepted tokens per round, screen the LM head exactly, and route each context length and verify width to the form that wins there.
3. **Gate every inexact change.** Never ship a lower-precision KV cache, a dropped low-order term or an approximate top-k without passing the model's KLD/PPL acceptance bar (`qsrv kl-eval` compares a candidate with a reference; see `perf-lens-determinism-parity`).

## 4. Verification checklist

- State the FLOPs, bytes and dispatches removed, before and after.
- Prove exact greedy parity, or pass the KLD/PPL gate for an opt-in precision change.
- Show the end-to-end gain at short and long contexts.
