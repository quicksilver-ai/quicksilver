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
| `y` | float16_t (float32 partials on `affine_qmm_t_splitk`) | `[M, N]` | Row-major |

## Parts that can be swapped
Not built from the KGDAG, so no slots. Picked by `stock_route.zig` (`qmmPlainPlan`, `qmmNPlainPlan`, `qvmPlan`, `qvmSplitKPlan`, `qmmSplitKPlan`).

## Dispatch
- `affine_qmm_t` and `affine_qmm_n`: grid `(ceilDiv(n, 32), ceilDiv(m, 32), b)`, threadgroup `(32, 2, 2)`. `affine_qvm`: grid `(m, ceilDiv(n, bn), b)`, threadgroup `(32, 2, 1)`, `bn = @min(group_size, 32) * 2`.
- `affine_qmm_t_splitk`: grid z `split_k`, then `steel_gemm_splitk_accum_float16_float32` (`qmmAccumUnit`, also for the NAX split-K route). `affine_qvm_splitk`: grid z `b * split_k`, `split_k = if (call.k > 8192) 32 else 8` (`chooseQmm`).
- Chips: Metal 3.2. Zig: `routeQmm`, `encodeQmm` (`stock_route.zig`); unit id `kg_gather_quantized_qmm_f16`.

## Exactness
- Math mode `mlx_safe` (`qs_mlx_quantized_qmm_f16.metal.unit`). Stock MLX body unchanged.

## Tests
- `stock_route (#579): float16 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)` (`src/tests.zig`). It checks which kernel is picked, and needs no GPU.
- `scripts/abi/parity.py` compares the results with stock MLX on a GPU. The rows are in `scripts/abi/cases/quant.tsv` and start with `qmm_f16.`.

## Limits
- Instantiated for float16, `batched = 0`, non-NAX only (NAX forms in `qs_mlx_quantized_qmm_f16_nax.metal`). The plan functions send `use_all = batched or call.bits == 1` (`batched = call.b > 1`) to `kg_ops_mlx_all_quantized`; `qmmSplitKPlan` uses `use_all = call.bits == 1`.
- Run time, `encodeQmm` through `qmmDims`: refuses `d.transpose and d.k % d.split_k != 0` and `q_axis % d.group_size != 0` (`q_axis` is K when transposed, else N) with `InvalidShape`; transposed split-K needs a float32 `y`.
