# qs_mlx_all_quantized.metal

Holds the whole of MLX 0.33.0 `quantized.metal`: the affine quantized kernels (`affine_qmv`, `affine_qmv_fast`, `affine_qmm_t`, `affine_gather_qmm_t`, `affine_gather_qmv`, `affine_quantize`, `affine_dequantize`, and others) for bits 1, 2, 3, 4, 5, 6 and 8 (`quantized.metal:235-242`). Unit for batched or 1-bit affine quantized calls and 1-bit quantize/dequantize. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  route["stock_route affine routes (src/mlx_compat/stock_route.zig:2438,2577,2620,2643,2667,2745)"] --> unit["unit kg_ops_mlx_all_quantized"]
  qd["mlx_quantize / mlx_dequantize bits==1 (src/mlx_compat/mlx.zig:25031,25075)"] --> unit
  gather["stock_gather_qmm affine (src/mlx_compat/stock_gather_qmm.zig:71)"] --> unit
  unit --> vendor["packages/mlx_stock_metal/.../quantized.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w` | uint32 (packed) | `[N, K * bits / 32]` | Packed affine weights. |
| `scales`, `biases` | same as `x` | `[N, K / group_size]` | Affine scale and bias per group. |
| `x` | float16 / bfloat16 / float32 | `[M, K]` | Contiguous rows. |
| `out` | same as `x` | `[M, N]` | Row-major. |

## Parts that can be swapped
None. Names `affine_<variant>_<type>_gs_<g>_b_<bits>_hgs_0...`; the vendored macros list them, matched in `src/mlx_compat/stock_route.zig` and `src/mlx_compat/stock_qqmm.zig`.

## Dispatch and exactness
- `src/mlx_compat/stock_route.zig:2437-2438` (`qmv`), `:2575-2577` (`qmm_t`), and the all-unit routes at `:2620`, `:2643`, `:2667` and `:2745`: this unit when `batched or bits == 1`, else the per-dtype `qmmPlainUnit`/`qmvPlainUnit`. `src/mlx_compat/mlx.zig:25031`, `:25075`: 1-bit quantize and dequantize.
- Unit `kg_ops_mlx_all_quantized`: `mlx_stock` (`.mlx_safe` only for non-batched per-dtype units), Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_all_quantized.metal.unit`). `quantized.metal` is MLX v0.33.0 verbatim; GPU tests require bit-exact output against Stock MLX 0.33.0.

## Tests
- `stock_route (#579): float32 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)` (`src/tests.zig:13856`); `stock_route (#579): bfloat16 affine quantized_matmul takes stock's kernels at 6 and 8 bits` (`src/tests.zig:13462`).
- `gpu: #1484 batched qvm_splitk quantized_matmul sums each batch entry on its own` (`src/gpu_tests/mlx_compat.zig:12339`).

## Limits
- NAX affine kernels are in `qs_mlx_all_quantized_nax.metal`; non-batched, bits above 1 calls use per-dtype `kg_ops_qmm_plain_*`/`kg_ops_qmv_plain_*` units (`stock_route.zig:2437`).
