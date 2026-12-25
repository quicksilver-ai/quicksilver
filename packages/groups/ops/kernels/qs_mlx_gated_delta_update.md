# qs_mlx_gated_delta_update.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gated_delta_update.metal` (MLX v0.33.0, unmodified). It instantiates `gated_delta_seq` (checkpoint 1, 4, 8, 16) and `gated_delta_fused_chunk` (chunk 8) for six `(Hk, Hv)` head shapes with `Dk = Dv = 128`, for float32, bfloat16 and float16.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_gated_delta_update"] --> plan["stock_gated_delta.planGatedDelta"] --> enc["encodeGatedDelta (simd_chunk or seq)"] --> unit["kg_ops_mlx_gated_delta_update<br/>Metal 3.2, mlx_stock"] --> v["vendored gated_delta_update.metal"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q`, `k`, `v` | `T` | `[B, T, Hk|Hv, 128]` | Buffers 0 to 2. |
| `state_in`, `state_out` | float32 | `[B, Hv, 128, 128]` | Buffers 3, 7. |
| `g`, `beta`, `y` | float32, float32, `T` | `[B, T, Hv]`, `[B, T, Hv]`, `[B, T, Hv, 128]` | Buffers 4 to 6. `T` int32 buffer 8. |
| `state_cache`, `step`, `state_stride`, `mask` | optional | sequential kernel | Buffers 9 to 12. |

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and names: `src/mlx_compat/stock_gated_delta.zig`. Chunk-16 NAX: `qs_mlx_gated_delta_update_nax.metal`.

## Dispatch
- Chunk 8: grid `{32, Dv / 8, B * Hv}`, threadgroup `{32, 4, 1}`. Sequential: grid `{32, Dv, B * Hv}`; function constants `save_state` (200), `vectorized_g` (201), `store_steps` (202), `has_mask` (203).
- Chunk is 1 when `vectorized_g`, `store_steps`, `state_step > 0` or `has_mask`; else 16 with NAX or 8 (`stock_gated_delta.zig:105` to `:223`). Unit `kg_ops_mlx_gated_delta_update`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_gated_delta.encodeGatedDelta` (`:578`).

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), MLX v0.33.0 verbatim. Decay is `log(max(g, 1e-6))` with float32 prefix sums. Tests require bit-exact agreement with stock MLX.

## Tests
`gpu: #1369 gated_delta_fused_chunk C=8 (non-NAX) bit-exact vs Stock MLX 0.33.0` (`src/gpu_tests/sdpa.zig:3261`); `gpu: #1484 fast gated_delta_update intermediate_states and state_at` (`src/gpu_tests/mlx_compat.zig:13510`); `stock_gated_delta & stock_sdpa_blocked (#1369)` (`src/tests.zig:15533`).

## Limits
`Dk = Dv = 128` and the six `(Hk, Hv)` pairs only (`stock_gated_delta.zig:87`); other shapes or CPU stream return `.fallback`. No KGDAG core or slots.
