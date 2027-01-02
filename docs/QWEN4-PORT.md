# Qwen4 port to Quicksilver Metal

**Status:** architecture page for quicksilver-ai/quicksilver main, checked against b1cdfb51 on 2026-12-21 (the term definitions and the GDN and QSA links against 740b80d5). "We" is the Quicksilver maintainers. We checked the TurboNAX and DFlash2 links against c0412d31 on 2026-12-22. We checked the `AlignedWeightArena` limits and its discrete GPU path against 84df38f4 on 2026-12-22. We checked the Summary's array wording and NativeGraph link against b272be84 on 2026-12-22. We checked the plugin code that this page names in CommunityServe/plugins at 3b5da122 (plugin version 0.2.1). That check covers the native-mode summary, the weight-copy condition and the `QWEN4_ZERO_MLX` alias. We checked the math order sentence of the native arm against f721f4ed on 2026-12-22.

## Summary

The Qwen4 serving plugin (`qwen4_hint8`) runs inside stock mlx-serve. The plugin and [TurboNAX](METAL-API.md#scope-actions), the external library of Metal kernels that it uses, run on mlx-serve's MLX or on Quicksilver Metal. One Zig adapter in the plugin, the SDK wrapper `sdk_mlx_wrap.zig`, selects the runtime. The mlx-serve plugin contract and the Qwen4 model code stay the same.

The drafter is [DFlash2](DESIGN.md#terms), a small model that proposes candidate tokens. The target model is the 40-layer Qwen4 model that verifies them. A slot is mlx-serve's cache entry for one request. The drafter, the target model and the per-slot state can move to Quicksilver at different times.

Three execution paths exist: reference, bridge and native. In native mode, the plugin maps the target weights with Quicksilver, except small unaligned tensors, which it copies. It also copies the drafter weights into Quicksilver arrays (`mlx_array` values of `quickmlx.mlx`). It keeps the per-slot state and graph replay ([NativeGraph](#terms)) on Quicksilver. The native path is under development, and this repository holds no end-to-end receipt for it. Automatic fallback to upstream MLX is not implemented.

![Host, plugin, shared SDK wrapper, three execution paths and native state ownership](diagrams/qwen4-port.svg)

## Where the switch lives

The Qwen4 plugin is `plugins/qwen4_hint8/` in [CommunityServe/plugins](https://github.com/CommunityServe/plugins). With `-Dquicksilver=true`, its build takes Quicksilver from the plugin manifest (`build.zig.zon`). To use a local Quicksilver checkout, pass `--fork=<cwd-relative path> -Dquicksilver=true`. The manifest also pins TurboNAX, and `-Dturbonax=<path>` replaces that pin with a local checkout.

The plugin's `build.zig` wires `src/sdk_mlx_wrap.zig` into both the Qwen4 plugin and TurboNAX. The wrapper reads a cached mode flag. The host still calls the same plugin. Three paths explain the migration.

| Path | What changes | How to recognize it |
|---|---|---|
| Reference | The plugin kit's MLX owns the arrays and runs the model. The plugin can also call a patched mlx-serve `mlx_precompiled_graph_*` API. Quicksilver does not export that API. | Default. Without `-Dquicksilver=true` the bridge is a stub |
| Bridge | The plugin can capture selected DFlash2 or target segments into Quicksilver replay graphs while retaining host arrays. | `MLX_SERVE_QWEN4_QUICKSILVER_DF2`, `_TRUNK` or the combined `MLX_SERVE_QWEN4_QUICKSILVER` |
| Native | The wrapper selects `quickmlx.mlx`, native blocks, mapped target weights, per-slot state and native graph replay. The host still owns its external arrays. The code calls this zero-MLX mode. | Build with Quicksilver and set `MLX_SERVE_QWEN4_ZERO_MLX=1` or its alias `QWEN4_ZERO_MLX=1`. The native branch takes precedence over the bridge |

The plugin imports Quicksilver as a Zig module, not through the `mlx_*` C API. The [ABI check](../scripts/check-mlx-abi.sh) compares the exports in [exports.zig](../packages/quickmlx/src/exports.zig) with the whole pinned MLX-C API. That check says nothing about this plugin. To see which names the plugin calls, and which of them the wrapper delegates or refuses, run the `scope.py` scan in [METAL-API.md](METAL-API.md#evidence-and-limits).

## One request, from prompt to accepted tokens

1. **Load once.** In native mode, the target model's `NativeWeightSource` maps its safetensors shards and wraps them as Metal buffers. On a unified-memory device, it copies each tensor of 8 MiB or less whose offset is not 128-byte aligned into an aligned arena. Quicksilver's `AlignedWeightArena` ([weights.zig](../packages/quickweights/src/weights.zig)) owns those size and alignment limits, but not the unified-memory condition. The arena also supports a discrete GPU (a GPU with its own memory), where it uploads each copy into the arena's buffer with `Buffer.copyFromHost`. The target keeps this source alive until its tensor handles are released. The drafter loads its single safetensors file with `NativeSingleFileWeights`. That loader copies each tensor into a Quicksilver array and closes the file after the load.
2. **Prefill the prompt.** The serving layer maps host slot IDs to `NativeSlotCache` objects. Prefill builds the attention key/value history and the GDN ([Gated DeltaNet](METAL-MIGRATION-HISTORY.md#terms)) recurrent state. Reusing a slot resets or truncates the history.
3. **Propose and verify.** On the speculative path, DFlash2 proposes a tree of candidate tokens, and the target evaluates the tree. The solo and grouped segment builders (`buildSoloSegOutputs`, `buildGroupSegOutputs`) capture sections that end at a QSA ([Query-Sparse Attention](METAL-MIGRATION-HISTORY.md#terms)) boundary. The attention between sections runs on the same stream before the next section replays. So one graph does not need to contain every operation.
4. **Keep the GPU busy.** Greedy overlap is on by default for greedy tree rounds. The GPU computes the verdict (the accepted path, its length and the next anchor) and queues the next draft. Meanwhile the host walks the tree and compares its length, leaf and anchor with the verdict. A mismatch turns overlap off for the process. The host commits the accepted length. The next round reuses a queued draft only when its state key matches, and otherwise drops it.
5. **Return host-owned outputs.** The wrapper imports host inputs into Quicksilver arrays. For the suppress mask, the wrapper reuses a cached array. It exports logits, hidden states or draft outputs into new host arrays, after a contiguous copy when needed. The export calls the host kit's `mlx_array_new_data`, so outputs are not zero-copy, even when target weights are mapped.

```mermaid
sequenceDiagram
    participant H as mlx-serve
    participant P as Qwen4 plugin
    participant G as Metal GPU
    H->>P: Prompt or next token and slot ID
    P->>G: Prefill or restore committed state
    loop Greedy speculative decode
        P->>G: Draft candidates or reuse a matching draft
        P->>G: Verify with target segments and attention
        G-->>P: Picks for the current round
        par GPU
            G->>G: Compute verdict and queue the next draft
        and Host
            P->>P: Check accepted path and commit slot state
        end
        P->>P: Keep queued draft only if the state matches
        P-->>H: Accepted output
    end
```

## Metal backend policy

**LLM inference stays native.** Quicksilver owns the inference operations, including attention, quantized projections, expert routing, recurrent state, drafting and verification. A missing operation on this path is a porting gap. The [qualification gates](METAL-EPIC.md) must show it.

**Only backend work outside the LLM path may use upstream MLX**, for example a general-purpose FFT. This rule applies to Apple Metal only. It adds no package and no mandatory MLX dependency, and it does not change CUDA, HIP or RDNA4. The reference and bridge paths above are migration tools. They are separate from this policy.

No automatic fallback to upstream MLX runs today. A future adapter must use an explicit ownership boundary and order outstanding GPU work. Each runtime must release its own handles. Never reinterpret a Quicksilver array pointer as an upstream MLX object.

## Source guide

| Plugin file under `plugins/qwen4_hint8/src/` | Read this part |
|---|---|
| `sdk_mlx_wrap.zig` | `zeroMlxEnabled`, `importEdgeArray`, `exportEdgeArray`, `NativeSingleFileWeights` and the native block selection |
| `serve.zig` | `nativeCacheFor`, `EdgeForwardGuard`, `EdgeGroupGuard` and model teardown |
| `native_weights.zig`, `native_cache.zig`, `native_blocks.zig` | Target weight mapping, slot state and block delegation |
| `precompiled_graph.zig`, `quicksilver_bridge.zig` | Graph selection, compilation and `runIntoBuf` |
| `mtp.zig`, `draft_overlap.zig` | Solo and grouped segment builders, verdict, commit and reuse checks |

Within Quicksilver, follow [NativeGraph](../packages/quickmlx/src/mlx.zig), [dispatch replay](../packages/quicksilver-core/replay.zig), [Metal backend](../packages/quicksilver-core/backend/metal.zig) and the [qualification gates](METAL-EPIC.md).

## Rechecking the native path

A recheck compares two runs of one plugin binary, built as in [Where the switch lives](#where-the-switch-lives). Both runs use the [HINT4L](METAL-MIGRATION-HISTORY.md#terms) model weights, DFlash2, the same request and the same seed.

- The stock arm sets `MLX_SERVE_QWEN4_ZERO_MLX=0`, leaves `QWEN4_ZERO_MLX` unset and runs on mlx-serve's MLX.
- The native arm sets `MLX_SERVE_QWEN4_ZERO_MLX=1` and runs on Quicksilver Metal. It needs no `QUICKSILVER_MATH_ORDER`: the `mlx_*` ABI always runs the [`mlx` math order](ARCHITECTURE.md#math-order-selection) (#562).
- Each NativeGraph has its own flag. In native mode, the solo and batched target graphs are on by default when available. The drafter graph is on by default only when `MLX_SERVE_QWEN4_QUICKSILVER` or `MLX_SERVE_QWEN4_QUICKSILVER_DF2` is also set. `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH=0` turns off only the solo target graph. `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_BATCH=0` turns off the batched target graph, and `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_DFLASH2=0` turns off the drafter graph. The HINT4L defaults file (`qwen4_hint4l.env`) turns all three on, and a flag set in the environment overrides it. To run the native arm with no replay, set all three flags to `0`.

Compare the request bytes, the SHA-256 of the loaded plugin, the runtime mode, the token counts and the generated-text hashes. The native log line `ZERO-MLX Native Metal mode ACTIVE` shows the runtime mode. Model paths must agree. Equal text hashes do not show equal logits. This repository ships no checker for these runs.

### 2026-12-15 local run

A local run on 2026-12-15 compared a stock arm and a native arm. Its stock and native logs reported 17,725 input tokens, 1,024 generated tokens and equal generated-text hashes. The native log reported zero-MLX mode. These logs are not in this repository. They do not name the host, the plugin commit or the Quicksilver commit. This run is not evidence for any gate in the [Metal epic](METAL-EPIC.md).

## Terms

| Term | Meaning |
|---|---|
| NativeGraph | Quicksilver's record-once, replay-many graph of `mlx_*` dispatches ([mlx.zig](../packages/quickmlx/src/mlx.zig)). |
