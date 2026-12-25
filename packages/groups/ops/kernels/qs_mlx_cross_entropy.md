# qs_mlx_cross_entropy.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/cross_entropy.metal` (MLX v0.33.0, unmodified). It instantiates `cross_entropy` and `cross_entropy_vjp` for float32, float16 and bfloat16. The forward kernel works in float32, one value per row. It first takes `gap = max - logits[target]`, then writes `log(sum(exp(logits - max))) + gap`, or `gap` alone when `max` is infinite. No Zig dispatcher for `cross_entropy_vjp` was found.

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
- Grid `{ s.rows * group, 1, 1 }` per row slice (`sk.RowSlices`), threadgroup `{ group, 1, 1 }`; `threadgroupSize` sets `group = std.math.clamp(((needed + 31) / 32) * 32, 32, tg_max)` with `needed = ceil(axis_size / 4)` and `tg_max = (max_threads / 32) * 32`. Function constants: none.
- Unit `kg_ops_mlx_cross_entropy`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_cross_entropy.encodeCrossEntropy`, from `mlx_fast_cross_entropy` (`src/mlx_compat/mlx.zig`), which makes logits contiguous and casts targets to int32.

## Exactness
`mlx_stock` (`MTLMathModeSafe`, precise FP32, contraction on), MLX v0.33.0 verbatim.

## Tests
- Parity rows: `cross_entropy.*` and `cross_entropy_refusals` in `scripts/abi/cases/norm.tsv` (float32, float16 and bfloat16; sizes n5 to n5003, rows, negative, u8 and i64 targets, transposed, broadcast and vector inputs, and refusals), and `glayout.fast_cross_entropy.*` in `scripts/abi/cases/layout_reduce.tsv` (direct and compiled forms of sliced, transposed, reversed, offset, empty and broadcast layouts). `scripts/abi/parity.py` runs each row through `mlx_fast_cross_entropy` and through stock MLX on the same device and compares the outputs bit for bit.
- `src/tests.zig` checks that `stock_cross_entropy.kernelName(.float32)` is `cross_entropy_float32`. This is a host check of the name; it does not run the kernel.
- No GPU value test found in `src/gpu_tests`.

## Limits
Run-time checks in `mlx_fast_cross_entropy` (`mlx.zig`): logits need `ndim >= 1`, `isFloatDType` (float16, bfloat16 or float32) and `elemCount() != 0`; targets must have the logits shape minus the last axis and must not be a float dtype or `bool_`. `encodeCrossEntropy` returns `InvalidDType` for other logits dtypes. No KGDAG core or slots.
