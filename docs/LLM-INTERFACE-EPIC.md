# Native LLM interface

Let new engines build prefill and decode from high-level Quicksilver operations without vendor branches. Keep model parsing and token sampling in the engine.

The contract is the [native LLM interface v1 specification](specs/native-llm-v1.md). It defines the operations, numerics, memory model, lifetime rules, errors and the Metal, CUDA and RDNA support matrix. Work is tracked in the [epic issue](https://github.com/quicksilver-ai/quicksilver/issues/111) and the [L1 specification and reference issue](https://github.com/quicksilver-ai/quicksilver/issues/197).

## Acceptance criteria

- [ ] Document tensor strides, ownership, dtype conversion, streams, cache lifetime and error behavior. Ship a minimal engine fixture.
  - Status: the specification documents these topics. The minimal engine fixture is missing.
- [ ] Use shared kernels for projections, normalization, attention, recurrent state, KV updates and sampling inputs. Keep device choices in recipes.
  - Status: partial. `qs.llm.Step` (`src/llm.zig`) calls the shared `ops` and `ext.llm` kernels on Metal. CUDA has RMSNorm and gated activation only, and RDNA has no kernels. Only CUDA RMSNorm reads a recipe setting.
- [ ] Run the same engine source with generic and tuned recipes. Compare shape, logits and greedy tokens on each qualified backend.
  - Status: missing. No engine source runs under both a generic and a tuned recipe.
- [ ] Reject unsupported operators before allocating persistent state. Test context reuse, cancellation and teardown.
  - Status: partial. `qs.llm.preflight` (`src/llm.zig`) validates each requirement and returns the first structured `PreflightError` with layer, operation, reason, backend and a static detail. It covers operation, dtype, math order, weight format, state mode and maximum shape, and is tested in `src/tests.zig`. The "native llm:" tests in `src/gpu_tests.zig` cover step cancellation, arena rewind and phase errors on Metal. Layout checks beyond `max_shape` stay at call time.

## Evidence

Link the tested commit, host profile, recipe digest, input fixtures and reference output. Use Lean for extracted ordering and state invariants where applicable. Hardware behavior requires executed tests. Track shared architecture in the [multi-backend HAL issue](https://github.com/quicksilver-ai/quicksilver/issues/11).
