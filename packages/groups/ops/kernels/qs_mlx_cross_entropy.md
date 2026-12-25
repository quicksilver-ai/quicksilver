# qs_mlx_cross_entropy.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/cross_entropy.metal` (MLX v0.33.0, unmodified). It instantiates `cross_entropy` and `cross_entropy_vjp` for float32, float16 and bfloat16. The forward kernel computes max-shifted `log(sum(exp(logits - max))) + max - logits[target]` in float32, one value per row. No Zig dispatcher for `cross_entropy_vjp` was found.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_cross_entropy"] --> enc["stock_cross_entropy.encodeCrossEntropy"] --> unit["kg_ops_mlx_cross_entropy<br/>Metal 3.2, mlx_stock"] --> v["vendored cross_entropy.metal"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `in` (logits) | float32, float16, bfloat16 | `[..., V]` | Buffer 0, row-contiguous. |
| `targets`, `out` | int32, float32 | `[...]`, `[...]` | Buffers 1, 2; a negative target index wraps by `V`. `axis_size = V` buffer 3. |

## Parts that can be swapped
Not built from the KGDAG; no slots. Kernel name: `stock_cross_entropy.kernelName(dt)` in `src/mlx_compat/stock_cross_entropy.zig`.

## Dispatch
- Grid `{rows * group, 1, 1}` per row slice, threadgroup `{group, 1, 1}`; `group = clamp(roundUp(ceil(V / 4), 32), 32, floor(max_threads / 32) * 32)`. Function constants: none.
- Unit `kg_ops_mlx_cross_entropy`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_cross_entropy.encodeCrossEntropy` (`:27`), from `mlx_fast_cross_entropy` (`src/mlx_compat/mlx.zig:32972`), which makes logits contiguous and casts targets to int32.

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), MLX v0.33.0 verbatim.

## Tests
- Parity rows: `cross_entropy.*` and `cross_entropy_refusals` in `scripts/abi/cases/norm.tsv` lines 103 to 142 (float32, float16 and bfloat16; sizes n5 to n5003, rows, negative, u8 and i64 targets, transposed, broadcast and vector inputs, and refusals), and `glayout.fast_cross_entropy.*` in `scripts/abi/cases/layout_reduce.tsv` lines 302 to 313 (direct and compiled forms of sliced, transposed, reversed, offset, empty and broadcast layouts).
- `stock_binary_two, logsumexp, searchsorted, cross_entropy, random (#1369): kernel names` (`src/tests.zig:14909`).
- No GPU value test found in `src/gpu_tests`.

## Limits
Logits need rank at least 1, non-empty, one of the three float dtypes; targets must be integer (not float, not bool) with the logits shape minus the last axis (`mlx.zig:32976` to `:32981`). No KGDAG core or slots.
