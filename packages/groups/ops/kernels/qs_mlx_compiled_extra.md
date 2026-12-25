# qs_mlx_compiled_extra.metal

Prebuilt fused elementwise chains for `mlx_compile`, second set. It adds eleven one-input `nn` activations (`relu`, `relu2`, `relu6`, `softplus`, `log_sigmoid`, `softsign`, `mish`, `hardswish`, `hard_tanh`, `celu` with alpha 1.0, and Qwen4 `hc_act`), two Qwen3.5 GDN chains (`swiglu_f32`, `compute_g` and `_compute_g_beta`), and GPT-OSS / MiniMax `swiglu_oai(gate, x, alpha, limit)`. It runs when `mlx_compile` matches one of these chains in `src/mlx_compat/compile_fuse.zig`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  tape["compile_fuse chain match<br/>ChainKind"] --> dfc["dispatchFusedChain<br/>src/mlx_compat/mlx.zig"]
  dfc --> ru["runStockUnary<br/>stock_unary.planUnaryPair"]
  dfc --> rb["runStockBinaryDirect / WithParams<br/>stock_binary.planBinary"]
  dfc --> g["dispatchFusedGdnGInputs<br/>dispatchFusedGdnGBeta"]
  ru --> unit["unit kg_ops_mlx_compiled_extra<br/>Metal 3.2, mlx_safe"]
  rb --> unit
  g --> unit
  unit --> k["fused kernel<br/>e.g. compiled_gdn_g_float32_float32"]
  k --> out["out T or f32"]
```

The file has three kinds of entry point. One-input activations use the stock `unary.h` templates (`unary_v`, `unary_v2`, `unary_g`). `FusedSwigluF32` uses the stock `binary.h` templates (`binary_ss` and the other `binary_*` wrappers, float16 and bfloat16 only). `FusedSwigluOai` uses the file's own `binary_param_*` templates, which take a `SwigluOaiParams` struct in a constant buffer and cover float16, float32 and bfloat16. `compiled_gdn_g` and `compiled_gdn_g_beta` are standalone kernels, one thread per output element.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (one-input chains) | `T` | same as `out` | Contiguous or strided. |
| `a`, `b` (gated chains) | `T` | broadcast to the output shape | `a` is gate, `b` is x. |
| `a_log` | `T_alog` | `[..., H]` or `[H]` (one shape is the head vector) | Row-contiguous. |
| `a` (GDN) | `T` | same shape as `a_log` | Row-contiguous. |
| `dt_bias` | `T` | `[H]` head vector | Row-contiguous. |
| `b` (GDN beta) | `T` | same shape as `a` | Row-contiguous. |
| `out_g` | float32 | same shape as `a` | Row-contiguous. |
| `out_beta` | `T` | same shape as `b` | Row-contiguous. |
| `params` (`SwigluOaiParams`) | 3 x uint32 | one struct | `alpha_bits`, `limit_bits`, `neg_limit_bits` at the target dtype. |

`T` is `bfloat16`, `float16` or `float32` for unary chains and `swiglu_oai`; `swiglu_f32` is float16 or bfloat16 only. `compiled_gdn_g` is instantiated for `(T, T_alog)` pairs: bf16/bf16, bf16/f32, f16/f16, f16/f32, f32/f32, and the same five for `compiled_gdn_g_beta`.

## Parts that can be swapped

Not built from the KGDAG, so there are no slots. The chain list and functor names are in `ChainKind` in `src/mlx_compat/compile_fuse.zig`; the templates are from vendored stock MLX (`unary.h`, `binary.h`, `unary_ops.h`, `binary_ops.h` in `packages/mlx_stock_metal/mlx/backend/metal/kernels/`).

## Dispatch

- One-input and gated chains: same grid and threadgroup rules as `qs_mlx_compiled_act.metal` (see that page). `swiglu_oai` is always a binary op: the binding prefix is `ss`, `sv`, `vs`, `vv`, or `g1`/`g2`/`g3`/`gn2`/`gn4large`; the `SwigluOaiParams` struct is passed in buffer 7 for general, 3 for scalar-scalar and 5 or 4 for the small forms (`stock_binary.zig:687-748`).
- `compiled_gdn_g` (`src/mlx_compat/mlx.zig:9990`): buffers 0 `a_log`, 1 `a`, 2 `dt_bias`, 3 `out_g`, 4 `total` (u32), 5 `heads` (u32). Grid `{total, 1, 1}`, threadgroup `{min(total, 256), 1, 1}`.
- `compiled_gdn_g_beta` (`mlx.zig:10030`): buffers 0 `a_log`, 1 `a`, 2 `b`, 3 `dt_bias`, 4 `out_g`, 5 `out_beta`, 6 `total`, 7 `heads`. Same grid rule.
- Template arguments: `binary_param_*` take `(T, U, Op, P, N, IdxT)`; `compiled_gdn_g` takes `(T, T_alog)`.
- Function constants: none. Unit `kg_ops_mlx_compiled_extra`: Metal 3.2, mode `mlx_safe`, flattened source; prewarm probe `vv_FusedSwigluOaibfloat16` (`src/mlx_compat/prewarm.zig:188`).
- Chips: Metal only. Zig dispatch: `dispatchFusedChain`, `dispatchFusedGdnGInputs` and `dispatchFusedGdnGBeta` in `src/mlx_compat/mlx.zig`.

## Exactness

- Math mode: `mlx_safe` (`MTLMathModeSafe`, fast FP32 functions, contraction on), set by the `.unit` sidecar and by the `encode` calls.
- Functors are templated on `T`, so each intermediate value is rounded to `T`. `FusedSwigluF32` casts both inputs to float32, computes `silu(z) * y` in float32, then rounds once to `T`.
- `FusedSwigluOai` computes `x = clip(x, -limit, limit)`, `gate = min(gate, limit)`, and returns `(x + 1) * gate * sigmoid(alpha * gate)`. The three scalars are captured at trace time as target-dtype bits.
- `compiled_gdn_g` computes `exp(-exp(float(a_log[h])) * softplus(a + dt_bias))` and writes float32; the softplus term is computed in `T`. `compiled_gdn_g_beta` also writes `sigmoid(b)` in `T`.
- Tests require bit-exact equality with the separate eager stock calls.

## Tests

- `gpu: #1351 PR 2 mlx_compile fuses extra nn activations, hc_act, gdn_g, and gdn_g_beta` — `src/gpu_tests/mlx_compat.zig:7639`.
- `gpu: #1351 mlx_compile fuses SwigluOAI with captured alpha/limit, edge matrix, broadcasts, and mutants` — `src/gpu_tests/mlx_compat.zig:9084`.
- `gpu: #1477 prewarm schedule compiles every eligible unit and hot PSO cleanly with zero runtime JIT` — `src/gpu_tests/kernels.zig:2498`.

## Limits

- `swiglu_f32` is instantiated for float16 and bfloat16 only (`stock_binary.zig:422`).
- `compiled_gdn_g` needs `a_log` to be a 1-D head vector `[H]` and one of `a`, `dt_bias` to be the matching head vector; otherwise `resolveGdnLayout` returns null and the call fails (`mlx.zig:9953`). `total` must fit in u32. `gdn_g_beta` also needs `b` row-contiguous with the same shape as `a`.
- `relu` and `softplus` refuse a 0-D input (`mlx.zig:10077`, `:10080`); other one-input chains do not check rank.
- Fused binary chains refuse a large non-scalar-scalar output (`stock_binary.zig:509`).
- Only the chains listed above; `swiglu_oai` scalar parameters are captured as target-dtype bit patterns, not runtime values.
- No KGDAG core or slots.
