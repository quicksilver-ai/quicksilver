# Qwen4 port to Quicksilver Metal

The port keeps the stock mlx-serve plugin contract and Qwen4 model code. It changes **which runtime receives calls from the model and its TurboNAX kernels**. Both use one Zig adapter. That lets the team migrate the drafter, target model and persistent state at different times without maintaining three copies of Qwen4.

![Host, plugin, shared SDK wrapper, three execution paths and native state ownership](diagrams/qwen4-port.svg)

## Where the switch lives

The external Qwen4 plugin lives at `plugins/qwen4_hint8/` in the plugins repository and consumes Quicksilver through `build.zig.zon` (`-Dquicksilver=true`, or `--fork=<relative-path> -Dquicksilver=true` for a local checkout). This architecture walkthrough describes the bridge and native paths introduced in December 2026, with no end-to-end performance or parity claim.

The plugin's `build.zig` wires `src/sdk_mlx_wrap.zig` into both the Qwen4 plugin and TurboNAX. The wrapper reads a cached mode flag. The host still calls the same plugin. Three paths explain the migration.

| Path | What changes | How to recognize it |
|---|---|---|
| Reference | The raw plugin kit owns MLX arrays and executes the model. The earlier patched MLX graph API can be used where available. | Default. Without `-Dquicksilver=true` the bridge is a stub |
| Bridge | The plugin can capture selected DFlash2 or target segments into Quicksilver replay graphs while retaining host arrays. | `MLX_SERVE_QWEN4_QUICKSILVER_DF2`, `_TRUNK` or the combined `MLX_SERVE_QWEN4_QUICKSILVER` |
| Native | The wrapper selects `qs.mlx`, native blocks, mapped weights, per-slot state and native graph replay. The host still owns its external arrays. | Build with Quicksilver and set `MLX_SERVE_QWEN4_ZERO_MLX=1`. The native graph branch takes precedence over the bridge |

The plugin imports the **Zig module directly**. A 256-of-676 C symbol count cannot tell us whether this plugin runs end to end. The correct coverage check starts with the methods the SDK wrapper calls and verifies their behavior with the model.

## One request, from prompt to accepted tokens

1. **Load once.** In native mode, `NativeWeightSource` maps the safetensors shards and wraps them as Metal buffers. The target and drafter keep their sources alive until their tensor handles are released.
2. **Prefill the prompt.** The serving layer maps host slot IDs to `NativeSlotCache` objects. Prefill builds the attention key/value history and GDN recurrent state. Reusing a slot resets or truncates the appropriate history.
3. **Propose and verify.** On the speculative path DFlash2 predicts candidates. The 40-layer target evaluates the candidate tree. Solo and batched builders can capture sections between QSA attention boundaries. Attention outside a captured section runs before the next replay. This is why a single graph need not contain every operation.
4. **Keep the GPU busy.** With greedy overlap enabled, a GPU verdict computes the accepted path and next anchor. The next draft can start while the CPU checks the current verdict. The host commits the accepted length. A queued draft is reused only when the next round's state key matches. Otherwise it is discarded.
5. **Return host-owned outputs.** The wrapper imports host inputs and exports logits, hidden states or draft outputs. It can materialize a contiguous array. The inspected export calls `raw.mlx.mlx_array_new_data`, so the weight mapping optimization does not imply zero-copy outputs.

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

**LLM inference stays native.** Quicksilver owns the inference operations, including attention, quantized projections, expert routing, recurrent state, drafting and verification. A missing operation on this path is a porting gap. It must be visible in qualification results.

**Only backend work outside the LLM path is eligible for upstream MLX**, for example a general-purpose FFT. This decision applies to Apple Metal only. It introduces no package, mandatory MLX dependency, or change to CUDA, HIP or RDNA4. The reference and bridge paths above are migration tools. They are separate from this policy.

The fallback policy is documented here. Automatic non-LLM dispatch is not implemented. A future adapter must use an explicit ownership boundary, order outstanding GPU work, and keep each runtime responsible for releasing its own handles. Never reinterpret a Quicksilver array pointer as an upstream MLX object.

## Source guide

| Plugin file under `src/` | Read this part |
|---|---|
| `sdk_mlx_wrap.zig` | `zeroMlxEnabled`, `importEdgeArray`, `exportEdgeArray` and the native block selection |
| `serve.zig` | `nativeCacheFor`, `EdgeForwardGuard`, `EdgeGroupGuard` and model teardown |
| `native_weights.zig`, `native_cache.zig`, `native_blocks.zig` | Mapping ownership, slot state and block delegation |
| `precompiled_graph.zig`, `quicksilver_bridge.zig` | Graph selection, compilation and `runIntoBuf` |
| `mtp.zig`, `draft_overlap.zig` | Solo and grouped segment builders, verdict, commit and reuse checks |

Within Quicksilver, follow [NativeGraph](../src/mlx_compat/mlx.zig), [dispatch replay](../src/replay.zig), [Metal backend](../src/backend/metal.zig) and the [qualification gates](METAL-EPIC.md).

## Rechecking the native path

The verification build uses the Qwen4 plugin sources unmodified, Zig 0.17.1 ReleaseFast, Quicksilver via `build.zig.zon` (`-Dquicksilver=true`, or `--fork=<relative-path> -Dquicksilver=true` for a local checkout), and the plugin kit matching the host. The earlier December 2026 snapshot supplied `-Dturbonax=<checkout>` to pick up `q4_gemv` and `SOLO_LAZY_MAX_TL` ahead of the manifest pin. The plugin manifest and inventory baseline are unchanged.

Use the same plugin binary in both test runs with the HINT4L quantized model weights, DFlash2 and seed 1234. The stock arm has `MLX_SERVE_QWEN4_ZERO_MLX=0`. The native arm sets `MLX_SERVE_QWEN4_ZERO_MLX=1 QUICKSILVER_MATH_ORDER=mlx MLX_SERVE_QWEN4_PRECOMPILED_GRAPH=0`. Compare the two runs directly on the target hardware (request bytes, loaded plugin SHA-256, runtime mode, token counts, and generated text hashes); no automated receipt checker is shipped in this repository because hand-editable local text logs are not cryptographic proof. Model paths must agree, and equal text hashes do not compare logits.

### 2026-12-15 unattested local run log

The values below come from unattested stock and native run logs on Apple Silicon (17,725 input tokens and 1,024 generated tokens; the native log reported Zero-MLX mode active) compared by hand.

| SHA-256 | Value |
|---|---|
| Signed plugin in both homes | `77aa9c6cdc52866b819c48d3fe33256dcb2410698fddbde3552b231e04754662` |
| Request in both runs | `c7cfafcc502e8a1eaac68ee122ebceec49f758b9aef45a950ef16c418d145e7d` |
| Generated text in both runs | `87ee1b39ed94758fd6ca5b9d22424c381830d81b874713ba2a5794eb5c773fd7` |
