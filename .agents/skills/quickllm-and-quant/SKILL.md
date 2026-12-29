---
name: quickllm-and-quant
description: >-
  Build native fused LLM forward passes with `packages/quickllm` (`Step.begin`,
  `Step.beginFused`, `KvPool`, `preflight`) and quantize, convert, or KLD-evaluate
  weights with `packages/quickquant` (`WeightPlan`, `qquant convert`,
  `qquant eval-kld`, GPTQ/AWQ, `SafetensorsWriter`).
---

# QuickLLM Native Steps & QuickQuant Weight Guide

Use this skill when composing GPU forward passes through `packages/quickllm` or converting, inspecting, and KLD-scoring model weights with `packages/quickquant` (`qquant`).

---

## 1. Native LLM Forward Passes (`packages/quickllm`)

`quickllm.llm.Step` records a sequence of model operations onto a single command buffer using a borrowed scratch arena:

```zig
var step = try quickllm.llm.Step.beginFused(&ctx, &scratch);
defer step.deinit();

const h = try step.rmsNorm(x, norm, 1e-5);
const pair = try step.linear(h, up, .{});
const hidden = try step.gated(pair, .silu);
const out = try step.add(x, try step.linear(hidden, down, .{}));

try step.submit();
_ = try step.wait();
```

### Mandatory `Step` Contract Rules
1. **Preflight before loading**: call `quickllm.llm.firstUnsupported` / `llm.preflight` to verify operation + dtype + backend support upfront.
2. **Lifecycle & scratch views**:
   - Always register `defer step.deinit();` immediately after `Step.begin` / `Step.beginFused`.
   - Keep inputs and weights alive until `step.wait()` returns.
   - Returned tensors are scratch views valid only until `step.deinit()`; copy retained outputs to persistent storage before teardown.
   - On any error, discard the step (and discard any in-place recurrent state touched by a failed step).
3. **Fusion & fail-closed behavior**:
   - `Step.beginFused` enables bit-exact peephole fusion (e.g., `add` + `rmsNorm` -> `rmsNormResidual`). Call `step.flushPending()` before any direct encoder use and inspect hits/refusals via `step.fusionStats()`.
   - Explicit fusion points (`step.rmsNormResidual`, `step.map`, `step.linear` with `.prologue`/`.epilogue`) fail closed with `error.UnsupportedOperation` rather than silently falling back.
4. **KV Cache (`KvPool` + `quickcache.Ledger`)**:
   - Keep separate persistent BF16 K and V buffers shaped `[batch, kv_heads, capacity, head_dim]`.
   - Append new tokens with `ops.kvAppendPairBf16` and pass prefix views whose 3rd dimension is `kv_len` (preserving capacity strides) to `step.attention`.

---

## 2. Weight Loading, Quantization & KLD Scoring (`packages/quickquant` / `qquant`)

### Decoding Weights at Load Time (`WeightPlan`)
- `quickquant.WeightPlan.fromGguf(file, name)` reads GGML type and logical width; `fromSafetensors` supports F32, F16, and BF16 tensors; `WeightPlan.init` handles serialized QuickQuant row streams.
- Keep source bytes alive while decoding rows into a scratch slice (`>= plan.width` floats) via `plan.bf16(row, bits, scratch)` or `plan.int8(row, codes, group_size, scales, scratch)` (`value = code * scale`).

### `qquant` CLI Commands
Build with `zig build qquant -Doptimize=ReleaseSafe -Dprecompile-metal=false`:

| Command | Purpose |
| --- | --- |
| `qquant formats` / `qquant plans` | List supported quantization formats (bits/weight) and built-in mixed-precision plans |
| `qquant inspect <file>` | Show tensor counts and projected sizes across formats |
| `qquant plan <file> --plan <name>` | Emit per-tensor planned format JSON (to stderr) |
| `qquant convert <in.safetensors> <out.gguf\|.safetensors> [--format <f> \| --plan <p>]` | Convert weights (note: `.gguf` output has weights only, no tokenizer/config; GPTQ/AWQ run from Zig API) |
| `qquant eval-kld [--method yaqa\|llamacpp] --ctx <N> --ids <ids.u32> [--text <file>] <ref.dump> <arm.dump>` | Score two `MSLGT001` prompt-logits dumps and report KLD/PPL metrics |

### Zig Quantization & Calibration APIs
- Row metrics: `quickquant.computeErrorMetrics(ref, decoded)` (RMSE, max abs, SNR dB, cosine).
- Calibration & optimization: `calibrate`, `quantizeMatrixGptq`, `searchAwqScales`, `allocateBitBudget`, `SafetensorsWriter`.
- Note: single-row SNR is a fast sanity signal, NEVER a substitute for full-model `qquant eval-kld` or `qsrv kl-eval`.

---

## 3. Verification Commands

```sh
zig build quickllm-test quickquant-test -Dprecompile-metal=false
zig build quickquant-test -Dqs-filter="native decoder" -Dprecompile-metal=false
zig build gpu-test -Dqs-filter="native llm"   # on a supported Metal host
```

Related: `quicksilver-dev`, `quickengine-authoring`, `quickserve`, `perf-lens-determinism-parity`.
