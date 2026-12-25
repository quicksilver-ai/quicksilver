# qs_mlx_gated_delta_update_vjp.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gated_delta_update_vjp.metal` (MLX v0.33.0, unmodified). That file instantiates `gated_delta_vjp_seq` (checkpoint 1, 4, 8, 16) for the six `(Hk, Hv)` head shapes and `Dk = Dv = 128`, for float32, bfloat16 and float16. It is the sequential backward pass of `gated_delta_update`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["kg_ops_mlx_gated_delta_update_vjp<br/>Metal 3.2, mlx_stock"] --> v["vendored gated_delta_update_vjp.metal"]
```

## Inputs and outputs

`q`, `k` (`InT`, `[B, T, Hk, Dk]`, buffers 0, 1); `v` (`InT`, `[B, T, Hv, Dv]`, buffer 2); `g`, `b` (float32, `[B, T, Hv]`, buffers 3, 4); `cot_o` (`InT`, buffer 5); `cot_h` (float32, `[B, Hv, Dv, Dk]`, buffer 6); `state_cache` (float32, `[B*Hv, n_ckpt, Dv, Dk]`, buffer 7); `T` (int32, buffer 8); outputs `dq`, `dk` (atomic float, buffers 9, 10), `dv` (float32, buffer 11), `dg`, `db` (atomic float, buffers 12, 13), `dh` (float32, buffer 14). From `gated_delta_update_vjp.h:15` to `:33`.

## Parts that can be swapped

Not built from the KGDAG; no slots. No kernel list or dispatch owner found in `src/mlx_compat` or `src`.

## Dispatch

Template `(InT, 128, 128, Hk, Hv, Ckpt)`; name `seq_gated_delta_vjp_<type>_<Dk>_<Dv>_<Hk>_<Hv>_<ckpt>`. Function constant `vectorized_g` (201). Grid, threadgroup size and threadgroup memory: Not found in the code. Unit `kg_ops_mlx_gated_delta_update_vjp`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch function: Not found in the code.

## Exactness

`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), MLX v0.33.0 verbatim. `q`, `k`, `g` and `beta` gradients use atomic float adds.

## Tests

No test found.

## Limits

Six `(Hk, Hv)` head shapes with `Dk = Dv = 128` only. No Zig dispatcher or test found; the unit is listed only by its `.unit` sidecar. No KGDAG core or slots.
