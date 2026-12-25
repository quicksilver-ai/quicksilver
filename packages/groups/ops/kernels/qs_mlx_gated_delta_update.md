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
| `state_in`, `state_out` | float32 | `[B, Hv, Dv, Dk]` = `[B, Hv, 128, 128]` | Buffers 3, 7. With `store_steps`, `state_out` is `[T, B, Hv, 128, 128]` (all steps) or `[2, B, Hv, 128, 128]` (`state_at`). |
| `g`, `beta`, `y` | float32, float32, `T` | `[B, T, Hv]`, `[B, T, Hv]`, `[B, T, Hv, 128]` | Buffers 4 to 6. `T` int32 buffer 8. |
| `step`, `state_stride`, `mask` | int32, uint64, mask | sequential kernel | Buffers 10, 11 bound only with `store_steps`; buffer 12 only with `has_mask`. Buffer 9 (`state_cache`) is not bound (`save_state` false). |

## Parts that can be swapped
Not built from the KGDAG; no slots. Route and names: `src/mlx_compat/stock_gated_delta.zig`. Chunk-16 NAX: `qs_mlx_gated_delta_update_nax.metal`.

## Dispatch
- `planGatedDelta` (`stock_gated_delta.zig`) sets the launch. Chunk 8: grid `{32, @divExact(Dv, 8), B * Hv}`, threadgroup `{32, 4, 1}`, no function constants. Sequential (chunk 0 or 1): grid `{32, Dv, B * Hv}`, threadgroup `{32, 4, 1}`; function constants `save_state` (200, false), `vectorized_g` (201), `store_steps` (202), `has_mask` (203).
- Chunk is 1 when `store_steps or state_step > 0` or `has_mask`; otherwise `gated_delta_chunk_size`: 1 if `vectorized_g`, else with `nax = supports_nax and (enable_tf32 or dtype != .float32)` it is `if (T > 8) (if (nax) 16 else 8) else 1` (an env chunk overrides; 16 without `nax` becomes 8). Unit `kg_ops_mlx_gated_delta_update`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_gated_delta.encodeGatedDelta`.

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), the only mode in the unit; `encodeGatedDelta` compiles with `.mlx_stock`. The wrapper includes vendored `gated_delta_update.metal` and adds nothing. In the chunk-8 kernel (`gated_delta_update.h`), the decay is `metal::fast::log(max(g, 1e-6f))`, summed with a float32 simdgroup inclusive prefix sum and turned back with `metal::fast::exp` of differences. These are explicit `fast::` calls, so the math mode does not change them.

## Tests
- `gpu: ... gated_delta_fused_chunk C=8 (non-NAX) bit-exact vs Stock MLX 0.33.0` (`src/gpu_tests/sdpa.zig`). Forces the non-NAX route (`testRunGatedDeltaNonNax`) with `T = 20`, so the chunk-8 kernel runs for bfloat16 (16, 32), float16 (16, 16) and float32 (24, 24). The SHA-256 of the output (and of the state for bfloat16) must equal digests recorded from stock MLX 0.33.0 on an M5 Max. It runs only on the recorded host family.
- `gpu: ... fast gated_delta_update intermediate_states and state_at` (`src/gpu_tests/mlx_compat.zig`). Its first case (float32, `Hk = Hv = 16`, `T = 3`) runs the sequential kernel with `store_steps`. It checks the stored states and outputs bit for bit against chaining one-step calls, which also use the sequential kernel. This is a check of the kernel against itself, not against stock MLX. The second case uses unsupported shapes and takes the fallback, not this kernel.
- `stock_gated_delta & stock_sdpa_blocked ...: Stock MLX v0.33.0 decision and kernel-name contract` (`src/tests.zig`). A host check with no GPU run: supported shapes, the route chosen by `planGatedDelta`, grids, and the chunk-8 and sequential kernel names.

## Limits
`supported_gated_delta_shape` (`stock_gated_delta.zig`, run time): `Dk != 128 or Dv != 128` fails, and `(Hk, Hv)` must be one of (24, 24), (32, 32), (16, 32), (16, 48), (16, 16), (16, 64). `planGatedDelta` returns `.fallback` when that fails, on a non-GPU stream (`use_fallback`) or with `env_fallback`. No KGDAG core or slots.
