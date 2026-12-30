---
name: quickllm-and-quant
description: >-
  Build native LLM forward passes with `packages/quickllm` (`Step.begin`,
  `Step.beginFused`, `preflight`, `KvPool`) and decode, quantize, convert or
  KLD-score weights with `packages/quickquant` (`WeightPlan`, `qquant convert`,
  `qquant eval-kld`, GPTQ/AWQ from Zig, `SafetensorsWriter`).
---

# QuickLLM Native Steps & QuickQuant Weight Guide

Use this skill when you compose GPU forward passes with `packages/quickllm`, or convert, inspect and KLD-score model weights with `packages/quickquant` (`qquant`).

---

## 1. Native LLM Forward Passes (`packages/quickllm`)

`quickllm.llm.Step` records the operations of a model onto one command buffer. It borrows a scratch arena. The comment at the top of `packages/quickllm/src/llm.zig` gives the full contract.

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

### `Step` Contract Rules
1. **Preflight at model open**: call `quickllm.llm.preflight` (or `firstUnsupported`) before you allocate weights, KV caches or scratch arenas. It checks backend, operation, dtype, math order, weight format and state mode without a GPU.
2. **Lifecycle & scratch views**:
   - Register `defer step.deinit();` right after `Step.begin` / `Step.beginFused`.
   - Keep the context, inputs, weights and persistent state alive until `step.wait()` returns.
   - Returned tensors are scratch views. They are valid until `step.finish()` or `step.deinit()`. Copy outputs that you keep (for example logits) before that.
   - On any error, discard the step. `Step.recurrent` writes caller-owned state in place, so discard or restore that state too.
3. **Fusion & fail-closed behavior**:
   - `Step.beginFused` turns on the step-recording peephole fusion: `add` followed by `rmsNorm` of its sum becomes one `rmsNormResidual` launch, bit-exact with the unfused pair.
   - Call `step.flushPending()` before any direct encoder use. Read the launch, fusion and refusal counts and the last refusal with `step.fusionStats()`.
   - `step.rmsNormResidual` and `step.map` fail closed on an unmatched contract (`UnsupportedOperation`, `InvalidShape` or `InvalidDType`). They never fall back.
   - `step.linear` with the `int8_scales` prologue or an epilogue, and every `int8_b256f` or `hint4l_g16_h256` weight, needs a Metal device with NAX and the `fast_lossless` math order. Other combinations fail with `UnsupportedOperation`. The `rms_norm` prologue is refused on every device today: no kernel implements it. The kernel table is in `packages/quickllm/src/llm_linear.zig`.
4. **KV cache**: there are two forms.
   - Caller-owned buffers: keep separate persistent BF16 K and V buffers shaped `[batch, kv_heads, capacity, head_dim]`. Append new tokens with `ops.kvAppendPairBf16`. Pass prefix views whose third dimension is `kv_len` (capacity strides kept) to `step.attention`.
   - Paged: `kv_pool.KvPool` owns the K/V buffers of one `quickcache.Ledger` and never exposes them. Use `step.bindKv`, `step.pagedAppend` / `step.ropePagedAppend` and `step.pagedAttention`. Contiguous KV is the same path with `LedgerConfig.contiguous_mode = true`.

---

## 2. Weight Loading, Quantization & KLD Scoring (`packages/quickquant` / `qquant`)

### Decoding Weights at Load Time (`WeightPlan`)
- `quickquant.WeightPlan.fromGguf(file, name)` reads the GGML type and the innermost dimension.
- `fromSafetensors(file, name)` accepts F32, F16 and BF16 tensors. Integer and bool tensors fail with `AmbiguousFormat`; pass their layout to `WeightPlan.init(layout, width, bytes)`.
- Keep the source bytes alive while you decode. For each row, give a scratch slice of at least `plan.width` floats.
- Call `plan.bf16(row, dst, scratch)` or `plan.int8(row, codes, group_size, scales, scratch)`. INT8 uses one positive scale per group, so a value is `code * scale`.

### `qquant` CLI Commands
Build with `zig build qquant -Doptimize=ReleaseSafe -Dprecompile-metal=false`. The binary is `zig-out/bin/qquant`.

| Command | Purpose |
| --- | --- |
| `qquant formats` / `qquant plans` | List the formats (bits per weight) and the built-in mixed-precision plans |
| `qquant inspect <file>` | Safetensors: tensor count, parameter count, size, and estimated sizes in common formats. GGUF: version and counts only |
| `qquant plan <model.safetensors> [--plan <name>]` | Print the planned format of each tensor as JSON, to standard error (default plan `hint4l-rp`) |
| `qquant convert <in.safetensors> <out.gguf\|.safetensors> [--format <f> \| --plan <p>]` | Convert one Safetensors file. Not both options. `--plan` works only for `.safetensors` output. GGUF output has no tokenizer and no model settings |
| `qquant eval-kld [--method yaqa\|llamacpp] --ctx <N> --ids <ids.u32> [--text <file>] <ref.dump> <arm.dump>` | Score two `MSLGT001` prompt-logits dumps and print KLD/PPL statistics to standard output (default method `yaqa`) |

`convert` does not run GPTQ or AWQ, even when a plan names them. It does not write the HINT formats yet, and it refuses the plans that use them. See `packages/quickquant/README.md`.

### Zig Quantization & Calibration APIs
- Row metrics: `quickquant.computeErrorMetrics(ref, approx)` (RMSE, max abs, SNR dB, cosine).
- Calibration and search: the `calibrate` module (`ActivationStats`, `HessianAccumulator`), `quantizeMatrixGptq`, `searchAwqScales`, `allocateBitBudget`, `SafetensorsWriter`.
- The SNR that `convert` reports comes from the first row of each block-format matrix. Use it to compare formats, not as a model quality test. For model quality, use `qquant eval-kld` or `qsrv kl-eval`.

---

## 3. Verification Commands

```sh
zig build quickllm-test quickquant-test -Dprecompile-metal=false
zig build quickformats-test -Dqs-filter="decode_cpu" -Dprecompile-metal=false   # WeightPlan decode
zig build gpu-test -Dqs-filter="native llm"   # on a Mac with Apple silicon
```

Related: `quicksilver-dev`, `quickengine-authoring`, `quickserve`, `perf-lens-determinism-parity`.
