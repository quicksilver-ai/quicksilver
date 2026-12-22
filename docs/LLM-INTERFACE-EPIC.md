# Native LLM interface

**Status:** track epic page for quicksilver-ai/quicksilver main, checked against b1cdfb51 on 2026-12-21. "We" is the Quicksilver maintainers. We checked the preflight sentence against d9417d41 on 2026-12-22. Epic: [issue #111](https://github.com/quicksilver-ai/quicksilver/issues/111).

This track lets a new engine build prefill and decode from high-level Quicksilver operations, without code that branches on the GPU vendor. An engine is the program that loads a model and generates tokens ([engine workflows](ENGINE-WORKFLOWS.md)). The engine keeps model parsing and the token sampling policy. On main, `qs.llm` (`src/llm.zig`) records operations into one command buffer through `qs.llm.Step`, and `src/ext/llm.zig` holds the fused LLM operations. Each operation picks its kernel route per backend inside the library (`src/ops.zig`, `src/ext/llm.zig`), and most routes exist only for Metal. Device choices in recipes, a full engine fixture and the cross-backend comparison are planned.

This page is one of the [delivery tracks](ENGINE-WORKFLOWS.md#delivery-tracks). Evidence for each criterion follows the [shared boundary rules](EPIC.md#shared-boundary).

## Acceptance criteria

None of the four criteria is met on main. Parts of the first and the fourth are in place.

- [ ] Document tensor strides, ownership, dtype conversion, streams, cache lifetime and error behavior. Ship a minimal engine fixture. Today the [README](../README.md#native-llm-operations) documents the step lifetime, borrowed views and the key and value buffer layout. No engine fixture exists.
- [ ] Use shared kernels for projections, normalization, attention, recurrent state, KV updates and sampling inputs. Device choices in recipes are planned: no `src/llm*.zig` file reads a recipe today.
- [ ] Run the same engine source with the [base configuration (no recipe)](EPIC.md#shared-boundary) and a tuned recipe. Compare shapes, logits and greedy tokens on each backend that has the needed kernels and meets the shared evidence rules.
- [ ] Reject unsupported operators before allocating persistent state. Test context reuse, cancellation and teardown. Today `qs.llm.preflight` reports the first requirement that a backend does not support, or that no LLM kernel matches the backend at all, without opening a device. It checks the operation, math order, dtype, weight format, state mode and shape limit (`src/llm.zig`, with the checks in `src/llm_preflight.zig`).
