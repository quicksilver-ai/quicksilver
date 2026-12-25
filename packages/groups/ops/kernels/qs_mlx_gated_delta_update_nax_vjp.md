# qs_mlx_gated_delta_update_nax_vjp.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gated_delta_update_nax_vjp.metal` (MLX v0.33.0, unmodified). It instantiates `gated_delta_vjp_fused_nax` (chunk 16, checkpoint 1, 4, 8, 16) for five `(Hk, Hv)` head shapes (no `(16, 64)`) and `Dk = Dv = 128`, for float32 and bfloat16; plus `gated_delta_dgamma_to_dg` (chunk 16) for float32 and bfloat16. It is the chunk-16 NAX backward pass of `gated_delta_update`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["kg_ops_mlx_gated_delta_update_nax_vjp<br/>Metal 4.0, mlx_stock"] --> v["vendored gated_delta_update_nax_vjp.metal"]
```

## Inputs and outputs

`gated_delta_vjp_fused_nax` (`gated_delta_update_nax_vjp.h:64`): inputs `q`, `k`, `v`, `cot_o` (`InT`; buffers 0 to 2, 5), `g`, `beta` (float32, buffers 3, 4), `cot_h` (float32, buffer 6), `state_cache` (float32, buffer 7), `T` (int32, buffer 8); outputs `dq`, `dk` (atomic float, buffers 9, 10), `dv` (float32, buffer 11), `dg`, `db` (float32, buffers 12, 13), `dh` (float32, buffer 14); saved `chunk_mats` (buffer 15), `chunk_delta` `[B, Hv, n_chunks, C, Dv]` (buffer 16), `seg_states` (buffer 17). `gated_delta_dgamma_to_dg` (`:1706`): `g` (float32, `[B, T, Hv]`, buffer 0), `dg` in place (buffer 1), `T`, `Hv`, `n_total = B * Hv` (int32, buffers 2 to 4).

## Parts that can be swapped

Not built from the KGDAG; no slots. No list or dispatch owner found in `src/mlx_compat` or `src`.

## Dispatch

Template `(InT, 128, 128, Hk, Hv, C = 16, Ckpt)`; name `gated_delta_vjp_fused_nax_<type>_<Dk>_<Dv>_<Hk>_<Hv>_16_<ckpt>`; `gated_delta_dgamma_to_dg_<type>_16`. Grid, threadgroup size and function constants: Not found in the code. Unit `kg_ops_mlx_gated_delta_update_nax_vjp`: Metal 4.0 (`metal_std = metal4_0`), `mlx_stock`. Zig dispatch function: Not found in the code.

## Exactness

`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), MLX v0.33.0 verbatim. `gated_delta_dgamma_to_dg` walks each chunk backwards and writes `acc / max(g[idx], 1e-6)` (`:1730` to `:1736`).

## Tests

No test found.

## Limits

Five `(Hk, Hv)` pairs with `Dk = Dv = 128`; float32 and bfloat16 only (no float16). Metal 4.0 NAX needed. No Zig dispatcher found; the unit is listed only by its `.unit` sidecar. No KGDAG core or slots.
