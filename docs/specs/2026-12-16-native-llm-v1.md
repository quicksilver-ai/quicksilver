# Native LLM interface v1

Proposed Zig surface for #111. Existing MLX-C callers keep their ABI. Both paths use the same validated operations and backend kernels.

## Boundary

Engine authors describe the model using ordinary Zig functions. They own the layer sequence, configuration, weight names, tokenization, routing policy and sampling. Quickengine already owns the host contract for slots, prefill, decode, verification and borrowed logits. A standalone engine can use the same operations without Quickengine.

Expose a short spelling, `qs.llm`, over the existing `ext.llm` and `ops` implementations. A step borrows a context and manages the encoder, temporary tensors and command submission. The backend owns memory, compilation and execution. Quickpack resolves the device recipe at setup. Avoid a second scheduler, model registry, graph language or backend ABI.

## What an author writes

Proposed signatures and usage, pending implementation. The feed-forward block works during prefill and decode, with dense or packed projections. The only change between those phases is the batch and state supplied by the engine.

```zig
fn feedForward(step: *qs.llm.Step, x: qs.Tensor, w: FeedForward) !qs.Tensor {
    const h = try step.rmsNorm(x, w.norm, w.epsilon);
    const pair = try step.linear(h, w.gate_up);
    const hidden = try step.gated(pair, .silu);
    return step.add(x, try step.linear(hidden, w.down));
}
```

A dense decoder block is an ordinary function that composes attention, residual addition and feedForward. A mixture-of-experts model replaces feedForward with routing, grouped projections, gating and a weighted combine. The model controls shared experts and the order of residuals. Neither function needs a device switch.

## Small operation vocabulary

| Group | Proposed operations | Contract |
| --- | --- | --- |
| Table access | gather | Integer IDs index rows. Preserve the shape of the IDs and append row width. Token embeddings and n-gram tables share this contract. |
| Projection | linear, groupedLinear | Replace the last dimension K with N. Weight describes logical layout, storage, scales, packing and accumulation policy. Grouped projection uses explicit expert assignments. |
| Normalization and activation | rmsNorm, gated, add | Preserve leading dimensions. Gated consumes a concatenated gate and value, halves the last dimension and applies the selected activation to the gate. No implicit broadcasting in add. |
| Position and attention | rope, appendKV, attention | Use explicit positions, query and KV head counts, mask, scale and optional window. A state view describes the active sequence and page mapping. Attention reads state without implicitly appending. |
| Routing | topK, combine | Return scores and indices with stable ties. The model selects score normalization and weighting. Combine reduces routed rows in a defined order. |
| Views and conversion | view, cast | View must be representable without a copy. Conversion is explicit. Keep general tensor utilities in the existing tensor API. |

Linear over a vocabulary weight produces logits. There is no separate head operator. A model can compose projections for latent attention, compute n-gram indices and select attention blocks itself. Keep recurrent updates, sparse attention and specialized fused operations in the existing extension surface while their reusable contracts are validated. Recurrent state must have explicit ownership and rewind semantics even when its update stays an extension.

## Lifetime and execution

1. At model open, validate the required operation, dtype, layout, maximum shape, state mode and math policy against the selected backend. Return the first unsupported combination with its layer and operation before reserving persistent caches. A model can explicitly choose a supported decomposition.
2. The caller owns immutable weights and per-sequence KV or recurrent state. One step can process a batch of sequence views. Views carry slot identity, positions and valid lengths. Reject stale slots, invalid page ownership, overlapping writes and out-of-bounds positions.
3. Each operation records work on the current encoder. The returned tensor borrows step storage. Allocate scratch from the existing arena, with capacity determined at setup. Keep weights and intermediate values on device. No allocation per operation from the host heap in steady state.
4. A single submission returns a completion handle. Inputs, temporaries and referenced state remain alive through completion. Only an explicit readback or dependency requires a wait. Retained logits must outlive the step and follow Quickengine's borrowed-view contract when exported.
5. Discarding an unsubmitted step leaves sequence state intact. Never publish new lengths before successful completion. After a failed in-place update, invalidate affected slots unless a checkpoint can restore them. Cancellation drains submitted work before reuse. Rewinding recurrent state requires a snapshot or recomputation.

## Extension and tuning rules

Prefer composition. Add a public operation when its semantics recur across independent models or when composition would force a measured copy, synchronization or materialization that backend fusion cannot remove. Require a reference implementation, shape and dtype contract, error cases and conformance tests. New weight encodings extend the weight descriptor. New hardware variants belong in recipes. A model-specific operation can remain private and use the existing KernelBundle escape hatch.

A recipe may select a pinned implementation, fusion, tile geometry or scratch schedule. It cannot silently change weights, precision, masking, tie breaks, math order or state behavior. Keep the generic path available. A requested but incompatible override fails with a diagnostic. Cache compiled choices by device, source identity, layout and math policy. Resolve environment and recipe settings outside token loops.

## DeepSeek migration and performance gate

Use DeepSeek-V4.1-Flash-1214 HINT8-E4-N4 as a candidate with a small dense fixture as a second architecture. Confirm the pack digest and serving configuration before starting. Preserve HINT8-RF trunk projections, remaining MXFP8 weights, MXFP4 routed experts, resident HINT4XL n-gram tables and BF16 output head. Preserve existing precision exclusions for the router, compressor and indexer. Never equate GGUF Q2_0 and a generic 2-bit group layout.

- Start with a captured feed-forward block. Compare native calls with the direct optimized path for identical inputs. Preserve producer-side activation quantization and existing fused gate and projection paths. Inspect dispatches, temporary bytes, synchronization and host transfers.
- Migrate table lookup, routed experts, attention and state incrementally. Keep model-specific orchestration in the model. Check intermediate tensors, route indices, cache transitions, logits, greedy tokens, chunked prefill and speculative rewind. Use Lean for extractable ordering and state invariants. Test actual GPU behavior separately.
- Compare against the existing optimized HINT8 engine with the identical pack. Also compare against MLX where an equivalent implementation exists. Label unavailable comparisons explicitly. Quantization quality versus a different precision is a separate experiment.
- Run targeted and full tests before timing. Pin hardware, workload, build flags, batch, context, cache state, memory residency, sampling and prompt tokens. Alternate warmed baseline and candidate runs in matched pairs. Record cold startup separately. Cover short and long prompts, single-stream decode and sustained batched serving.
- Report time to first token, prefill and decode throughput, end-to-end p50 and p95, peak memory and per-token allocation and launch counts. Require no extra copies, launches or waits caused by the interface. Require no slowdown in each primary workload. Use a paired 95% confidence interval for candidate versus baseline, with the lower throughput bound at least 1 and upper latency bound at most 1. Inconclusive results do not certify parity. Never compensate for slower decode with faster prefill.

The RTX 3090 FP32 RMSNorm exercise verifies a shared path. It does not qualify the full model, other operations or migration speed.
