# qs_mlx_quantized_qmm_f16.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized.h`: float16 affine `affine_qmm_t`, `affine_qmm_t_splitk`, `affine_qmm_n`, `affine_qvm`, `affine_qvm_splitk` (split_k 8, 32) and `steel_gemm_splitk_accum_float16_float32`, for group sizes 32, 64, 128 and bits 2, 3, 4, 5, 6, 8 (BM=BN=32, BK=32, non-batched). Serves the float16 affine `quantized_matmul` route in `src/mlx_compat/stock_route.zig` (`qmmPlainUnit(.float16)`).

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `quantized.h` body.

```mermaid
flowchart LR
  x["x float16_t [M, K] + w_q uint32 + scales/biases float16_t"] --> k["affine_qmm_t / _splitk / _n<br/>or affine_qvm*"]
  k --> y["y float16_t [M, N]"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | float16_t | `[M, K]` | Row-major |
| `w_q` | uint32 | `[N, K*bits/32]` | Packed low-bit integers |
| `scales`, `biases` | float16_t | `[N, K/group_size]` | Row-major |
| `y` | float16_t (float partials on split-K) | `[M, N]` | Row-major |

## Parts that can be swapped
Not built from the KGDAG, so no slots. Picked by `stock_route.zig` (`qmmPlainPlan`, `qmmNPlainPlan`, `qvmPlan`, `qvmSplitKPlan`, `qmmSplitKPlan`).

## Dispatch
- `affine_qmm_t`: grid `(ceil(N/32), ceil(M/32), 1)`, threadgroup `(32, 2, 2)`. `affine_qvm`: grid `(M, ceil(N/bn), 1)`, threadgroup `(32, 2, 1)`, `bn = min(group_size, 32) * 2`.
- Split-K: grid z = split_k, then `steel_gemm_splitk_accum_float16_float32`. Chips: Metal 3.2. Zig: `routeQmm`, `encodeQmm` (`stock_route.zig`); unit id `kg_gather_quantized_qmm_f16`.

## Exactness
- Math mode `mlx_safe` (sidecar). Stock MLX body unchanged.

## Tests
- `stock_route (#579): float16 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)` (`src/tests.zig`); `gpu: #579 quantized_matmul 2/4/8-bit known answers on the gs64 fast path and the generic path` (`src/gpu_tests/mlx_compat.zig`).

## Limits
- float16 only, non-batched; batched or 1-bit calls use `kg_ops_mlx_all_quantized`. Non-NAX bodies only (NAX forms in `qs_mlx_quantized_qmm_f16_nax.metal`).
