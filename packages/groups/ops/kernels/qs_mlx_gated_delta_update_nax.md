# qs_mlx_gated_delta_update_nax.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gated_delta_update_nax.metal` (MLX v0.33.0, unmodified). It instantiates `gated_delta_fused_nax` (chunk 16, checkpoint 1, 4, 8, 16) for the same six `(Hk, Hv)` head shapes and `Dk = Dv = 128` as the non-NAX unit, for float32, bfloat16 and float16. It is the Gated Delta Net chunk-16 update on Metal 4.0 NAX matrix units.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_gated_delta_update"] --> plan["stock_gated_delta.planGatedDelta (nax_chunk)"] --> enc["encodeGatedDelta"] --> unit["kg_ops_mlx_gated_delta_update_nax<br/>Metal 4.0, mlx_stock"] --> v["vendored gated_delta_update_nax.metal"]
```

## Inputs and outputs
`q`, `k`, `v` (`T`, `[B, T, Hk|Hv, 128]`, buffers 0 to 2); `state_in`, `state_out` (float32, `[B, Hv, 128, 128]`, buffers 3, 7); `g`, `beta` (float32, `[B, T, Hv]`, buffers 4, 5); `y` (`T`, buffer 6); `T` (int32, buffer 8); scratch `state_cache` `[B, Hv, n_ckpt, 128, 128]` (buffer 9), `chunk_mats` `[B, Hv, n_chunks, 3, 16, 16]` (buffer 10) and `chunk_delta` `[B, Hv, n_chunks, 16, 128]` (buffer 11).

## Parts that can be swapped
Not built from the KGDAG; no slots. Route: `stock_gated_delta.zig` (`planGatedDelta`, the `16 => .nax_chunk` arm). `encodeGatedDeltaWithContract` always binds the dummy tensor to buffers 9 to 11 for `.nax_chunk`, and returns `InvalidShape` if no dummy tensor is passed.

## Dispatch
`planGatedDelta`: grid `{32, @divExact(Dv, 16), B * Hv}`, threadgroup `{32, 4, 1}`. Function constant `save_state_cache` (200), passed false. Template `(InT, 128, 128, Hk, Hv, C = 16, Ckpt)`; name `gated_delta_fused_nax_<type>_128_128_<Hk>_<Hv>_16_<ckpt>`, `ckpt` from `gated_delta_ckpt` (env value if 1, 4, 8 or 16, else 16). Unit `kg_ops_mlx_gated_delta_update_nax`: Metal 4.0 (`metal_std = metal4_0`), `mlx_stock`. Zig: `stock_gated_delta.encodeGatedDelta`.

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), MLX v0.33.0 verbatim.

## Tests
`gpu: #1484 fast gated_delta_update intermediate_states and state_at` (`src/gpu_tests/mlx_compat.zig`); `stock_gated_delta & stock_sdpa_blocked (#1369): Stock MLX v0.33.0 decision and kernel-name contract` (`src/tests.zig`).

## Limits
Chosen at run time by `planGatedDelta` only when `store_steps`, `state_step > 0` and `has_mask` are all off and `gated_delta_chunk_size` returns 16: `vectorized_g` false, `nax = supports_nax and (enable_tf32 or dtype != .float32)` true, and `T > 8` (or an env chunk of 16). Same `supported_gated_delta_shape` check as the non-NAX unit. Needs Metal 4.0 NAX. No KGDAG core or slots.
