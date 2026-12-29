---
name: benchmark-standard
description: >-
  Machine- and platform-agnostic LLM benchmarking, sweep, parity, and chart
  reporting standard. Load before measuring, comparing, sweeping, tabulating,
  or charting inference performance on any GPU or CPU backend (Metal, CUDA,
  ROCm/HSA, CPU).
---

# LLM Benchmarking, Sweep & Reporting Standard

Use this standard for every published benchmark, performance claim, PR table, context sweep, concurrency sweep, and chart across macOS (Metal) and Linux (CUDA, ROCm/HSA, CPU).

---

## 1. Platform Pre-Flight & Correctness Gates

Verify hardware state and numerical correctness **before** trusting or publishing any timing result:

1. **Idle, dedicated hardware (`perf-lens-platform-state`)**:
   - Run on an idle GPU with no competing workloads.
   - Verify active clocks, PCIe link speed and width (discrete GPUs), power cap, and thermal headroom before and during the run.
   - Load the server completely and run unmeasured warm-up requests covering the same code paths (`rt_jit == 0`) before measuring steady-state TTFT. Record cold model load time separately.
2. **Cold prefill verification**:
   - Disable or flush prompt/prefix caching between measured cold runs and confirm `cached_tokens = 0` on every cold prefill measurement.
3. **Determinism & correctness (`perf-lens-determinism-parity`, `kgdag-verification-parity`)**:
   - Pass the unit suite, kernel-contract checks, and numerical quality checks (`qsrv kl-eval` or full-vocab KLD/PPL) before publishing speed numbers.
   - Repeat greedy runs and verify bit-identical output hashes (`text_sha256`) and prompt logits before accepting a speedup.
4. **Full provenance**:
   - Record GPU/CPU model, memory capacity, OS, driver/toolchain version, runtime commit SHA, model/quant identifier, recipe or engine flags, and exact sampling parameters beside every table.

---

## 2. Mandatory Sampling Modes

Published benchmarks and sweeps MUST measure and report **both** sampling modes, with speculative decoding (MTP / drafter) **enabled as served in both modes**:

| Mode | Configuration | Purpose |
| --- | --- | --- |
| **Greedy** | `temperature: 0` (deterministic argmax) | Engineering A/B decisions, regression gates, repeat determinism, and cross-slot parity |
| **Model-card sampling** | Official `temperature`, `top_p`, `top_k` (and any card-specified penalties/`min_p`) passed **explicitly** in every request JSON body | Published user-facing performance and realistic speculative-acceptance rate |

- **Never leak defaults**: always set the model card's sampling fields explicitly on every request so harness, workload, or server defaults cannot silently override them.
- **Verify real stochastic sampling**: confirm that model-card (`temperature > 0`) output differs from greedy (`temperature: 0`) on the same prompt (catching silent argmax fallback), and that fixed-seed model-card runs repeat identically across runs and match plain non-speculative output for the same seed.
- **Never report greedy-only sweeps as complete**: both greedy and model-card rows are required before a sweep is publishable.
- **Keep speculative decoding on as served**: do not disable MTP/drafter in one mode to simplify comparison unless an explicit no-speculative ablation arm is labeled separately.
- **Interleaved A/B order**: when comparing two builds or configs (`A` vs `B`), interleave trials (for example `A B B A A B`) on identical hardware state to cancel thermal or clock drift; decide engineering wins on greedy and publish both greedy and card numbers.

---

## 3. Required Sweeps

### 3.1 Full Native Context Sweep

- Sweep prompt length by doubling from `1K` up to the model's full native `max_position_embeddings`:
  - Example for a 1M-context model: `1K, 2K, 4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K, 1M`.
  - For models with a smaller native window (for example `128K` or `256K`), sweep every doubling step through that native maximum.
- Run the full sweep in **both** greedy and model-card sampling modes with speculative decoding enabled as served.
- **Physical memory ceiling**: if device memory stops a sweep before native `max_position_embeddings`, probe to find the exact ceiling and explicitly document the largest working context plus why the next step stopped (GPU OOM, KV-pool limit, or memory guard limit).

### 3.2 Concurrency Sweep & Post-Batch Recovery

- Sweep concurrent request batch sizes by doubling: `B = 1, 2, 4, 8, 16` up to the device or route maximum concurrent slots, in **both** greedy and model-card sampling modes.
- **Greedy and seeded cross-slot parity**: verify deterministic greedy (and fixed-seed model-card) output parity across concurrent slots and against the solo `B = 1` output (no cross-slot contamination or batch divergence).
- **Post-max-batch solo `B = 1` recovery check**: immediately after the highest concurrency step finishes, run a solo `B = 1` request and verify that speculative decoding resumes at normal hit rate and throughput (no sticky downgrade or leaked batch state).

---

## 4. Mandatory 6 Benchmark Columns

Every benchmark result table MUST include all six columns below. Add extra columns when helpful (such as context length, sampling mode, concurrency `B`, or aggregate tok/s), but **never omit any of the six columns**, **never report a composite score**, and **always use `tok/s`, not `s/tok`**:

| Column | Definition |
| --- | --- |
| **Prefill tok/s** | Cold prefill (`cached_tokens = 0`): `prompt_tokens / TTFT`. |
| **Decode tok/s** | Decode window only: `(completion_tokens - 1) / (t_last - t_first)`. Never report total tokens divided by wall time as decode speed. |
| **TTFT (s)** | Client-side time from request start to first token on a fully loaded, pre-warmed server. Never includes model load time. |
| **Wall time (s)** | Client-side time from request start to final token. |
| **Spec-decode hit rate (%)** | `accepted_draft_tokens / drafted_tokens` expressed as a percentage. Use `-` only when speculative decoding is inactive. |
| **Peak memory (GiB)** | Peak GPU VRAM plus host RSS whenever host-resident tensors exist, or peak unified memory footprint on unified-memory platforms. |

---

## 5. Reporting & Chart Standards

### 5.1 Tables

- Always publish **every measured row** — never cherry-pick a subset or omit degraded or failing points.
- Clearly label hardware, backend, runtime commit, model/quant ID, sampling mode, and speculative-decoding configuration.

### 5.2 Charts

Every published benchmark chart MUST follow these visual and hygiene rules:

- **Light theme & typography**: `#fcfcfb` canvas surface, `#ffffff` plot/card panels, `#0b0b0b` primary ink, clean sans-serif in **Regular (400) and Bold (700) only** (for example Helvetica Neue / Arial — never Light or Medium weights).
- **Full 6-column coverage**: chart **every one** of the six measured columns across the chart set (prefill, decode, TTFT, wall time, spec-decode hit rate, peak memory) — never drop latency, hit rate, or memory.
- **Resolution & visual check**: render at 16:9 `3840x2160` PNG and visually inspect the rendered image at `1200 px` wide before publishing to verify legibility and zero label collisions.
- **Panel, legend & overlap discipline**: at most **2 panels per chart** and **one legend per panel**. Never merge separate series into a single legend entry. Keep close or nearly overlapping curves legible (split curves within a few percent onto a separate `% vs reference` chart with a `0%` baseline when needed).
- **Peak markers**: plot a **hollow peak ring** on **every** curve and include each curve's peak value directly inside its legend entry. Do **not** draw floating peak leader lines or per-line end labels.
- **Axis scaling**:
  - **Throughput (`tok/s`) and latency (`s`)**: log y-axis with plain human-readable tick labels (for example `10`, `50`, `100`, `500`, `1,000` — never `10^x` scientific notation).
  - **Spec-decode hit rate (`%`) and peak memory (`GiB`)**: linear y-axis.
- **Clean public hygiene**: zero private hostnames, internal box codenames, personal names, secrets, or local filesystem paths in titles, subtitles, legends, captions, or filenames.

---

Related: `perf-lens-platform-state`, `perf-lens-determinism-parity`, `kgdag-verification-parity`, `quickserve`, `quicksilver-dev`.
