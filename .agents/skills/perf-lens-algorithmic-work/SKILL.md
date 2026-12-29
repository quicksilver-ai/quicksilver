---
name: perf-lens-algorithmic-work
description: >-
  Algorithmic work-reduction and dead-output diagnostic lens. Load before
  micro-optimizing kernels to eliminate discarded/unused compute, suboptimal
  speculative drafting or attention algorithms, redundant full-vocab projections,
  and unnecessary serving-mode work.
---

# Performance Lens: Algorithmic Work & Dead Outputs

Use this lens to question **whether the computation graph is doing unnecessary work at all** before spending days micro-optimizing a kernel by 5%. The other lenses optimize *how fast* a fixed graph runs; this lens eliminates work that should never execute or replaces an algorithm with a strictly higher-ceiling equivalent.

## 1. Algorithmic Failure Modes to Audit

| Failure Mode | Signature | Concrete Example / Physics |
|---|---|---|
| **Dead / discarded compute on the critical path** | Kernel computes full wide outputs (`Q`, `indexer`, `logits`, `taps`) when only a tiny slice or none of it is consumed | A speculative-head prefill block runs full Q/K/V projection (**89% of Q thrown away**, `17.2 GFLOP`/chunk) + full indexer (**80% of Q thrown away**) on all 32 prefill chunks (`~4–6 ms/chunk`); a continuous-batching server ran speculative draft-tap injection (`163 MB` + device sync) on every `N>=4` decode step when drafting is off, and on all prefill chunks instead of only the last 2,048 tokens (`-1.14 s` @ 128K) |
| **Speculative-decoding architecture ceiling** | Decode throughput capped by low `tokens_per_round` despite fast per-step verify | Fixed `MTP=3` hard-capped at `<= 4.0 tok/rnd` (`~213 tok/s`) vs deeper multi-token block drafting (`5.0–7.5 tok/rnd`, **`418–446 tok/s`** on identical quantized weights) |
| **Full-vocab exact LM head without exact screening** | `200K–250K` vocab LM head dominates decode/verify step time (`~2.5 ms/step`) | Lloyd-Max **2-bit `head_screen`** (`135 MB` shadow) screens 248K vocab and rescores exact top-256 in `Q4_0` (`0.47 ms`, `1.42×` faster verify with **100.0% exact top-256** parity) |
| **Wrong attention / scan formulation for context length** | `O(L)` scalar per-token loop or 6-dispatch sparse QSA used at short context (`pos < 2052`), or sequential token scan where chunkwise parallel form exists | Running 6-dispatch `QSA_CTX` on `pos < 2052` decode instead of 1-dispatch dense `k_gqa_gate_fast`; running sequential `pf_gdn_scan` instead of chunkwise WY/UT matrix formulation; running scalar unshared attention for `B=16` verify (`60 → 126 tok/s`, **2.08×** once switched to cooperative Split-KV Flash-GQA) |
| **Missing multi-turn prefix / radix reuse** | Repeated system/code prefix re-prefilled from scratch on every turn | Radix/prefix KV caching skips `80–99%` of prefill FLOPs on multi-turn agentic workloads (note: keep **disabled** during cold-prefill benchmarks!) |
| **Unnecessary precision on non-sensitive bulk state** | Bulk long-context KV cache or huge intermediate slabs stored in `F32` when `FP16`/`BF16` is cleared by KLD/PPL | F32 QSA KV (`4,096 B/pos/layer`) doubles attention DRAM traffic and cuts max CB slots in half on 32 GiB GPUs (always gate precision changes behind KLD / perplexity acceptance approval!) |

## 2. How to Measure

1. **Dead-output audit**: For every dispatch in prefill and decode, verify **what fraction of its output bytes is actually read** by downstream ops (flag `< 80%` utilization — e.g., unused Q projection slices at `11%`, speculative draft-tap injection at `0%` when `N >= 4` or `pos + chunk + 2048 < n_prompt`).
2. **Algorithmic headroom vs. hardware floor**: Compare current `tok/s` against *both* (a) the hardware floor of the current algorithm and (b) the floor of known superior lossless/exact-parity algorithms (e.g., multi-token block drafting, exact 2-bit `head_screen`, chunkwise WY/UT scan, Flash-GQA verify).
3. **Regime-threshold crossover**: Check every algorithm switch threshold (`pos < 2052` dense vs sparse QSA, `pos >= 512` scalar vs Split-KV verify, `N <= 2` spec decode vs `N >= 4` batched CB) against measured crossover points on target hardware.

## 3. High-ROI Fixes (Ordered)

1. **Delete dead compute first (zero risk, pure speedup)**:
   - Compute only the slice actually needed (e.g., K/V-only projection for `blk.40` prefill instead of full `Q+K+V`; gate speculative draft-tap injection on `pos + chunk + window >= n_prompt` and `N < 4`).
2. **Adopt exact-parity algorithmic accelerators**:
   - Upgrade speculative decode (higher accepted tokens per round) and add exact 2-bit `head_screen` + exact rescore (`100.0%` greedy parity).
   - Route contiguous multi-token verify (`B=8..16`) through cooperative Split-KV Flash-GQA and short-context decode (`pos < 2052`) through 1-dispatch dense attention.
3. **Gate any inexact algorithmic/precision change**:
   - Never ship FP16 KV, dropped BF16 `XLO`, or approximate top-k without passing the model's KLD/PPL acceptance bar (`perf-lens-determinism-parity`).

## 4. Verification Checklist

- State the exact **FLOPs / bytes / dispatches eliminated** before and after.
- Prove exact greedy parity (or approved KLD/PPL gate for opt-in precision changes) and live end-to-end speedup across both short and 16K+ contexts.
