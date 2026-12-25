# qs_mlx_quantized_qmm_nax.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized_nax.h`: Metal 4.0 NAX bfloat16 affine `affine_qmm_t_nax` (wm 2/wn 2, bm 32 or 64; staged wm 4/wn 1, bm 64), `affine_qmm_t_nax_splitk` (4/1, bm 64), `affine_qmm_n_nax` (2/2, bm 64) and `affine_qmv_nax` (wk 8, bn 32), for group sizes 32, 64, 128 and bits 2, 3, 4, 5, 6, 8. Serves the NAX bfloat16 affine route in `src/mlx_compat/stock_route.zig` (`qmmNaxUnit(.bfloat16)`).

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `quantized_nax.h` body.

```mermaid
flowchart LR
  x["x bfloat [M, K] + w_q uint32 + scales/biases bfloat"] --> k["affine_qmm_t_nax / _splitk / _n_nax<br/>or affine_qmv_nax"]
  k --> y["y bfloat [M, N]"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat | `[M, K]` | Row-major |
| `w_q` | uint32 | `[N, K*bits/32]` | Packed low-bit integers |
| `scales`, `biases` | bfloat | `[N, K/group_size]` | Row-major |
| `y` | bfloat (float32 partials on split-K) | `[M, N]` | Row-major |

## Parts that can be swapped
Not built from the KGDAG, so no slots. Picked by `stock_route.zig` (`qmmNaxPlanFromChoice`, `qmmNNaxPlan`, `qmvNaxPlan`).

## Dispatch
- `affine_qmm_t_nax{,_splitk}` (`qmmNaxPlanFromChoice`): grid `(ceilDiv(n, 64), ceilDiv(m, bm), split_k)`, threadgroup `(32 * wm, 1, 1)` staged, else `(32, wn, wm)`; `bm = if (staged or call.m > 32) 64 else 32`. `useQmmTNaxStaged`: `(call.n % 64 == 0) and (call.dtype != .float32) and ((call.x_offset % 8 == 0) or align_x)`, byte offset; split-K passes `align_x = true` and copies x when `x_offset % 8 != 0`.
- `affine_qmm_n_nax` (`qmmNNaxPlan`): grid `(ceilDiv(n, 64), ceilDiv(m, 64), b)`, threadgroup `(32, 2, 2)`. `affine_qmv_nax` (`qmvNaxPlan`): grid `(call.n / 32, 1, 1)`, threadgroup `(32, 8, 1)`.
- Chips: Metal 4.0 NAX. Zig: `routeQmm`, `encodeQmm` (`stock_route.zig`); unit id `kg_gather_quantized_qmm_nax`.

## Exactness
- Math mode `mlx_safe` (`qs_mlx_quantized_qmm_nax.metal.unit`). Stock MLX body unchanged.

## Tests
- `stock_route (#579): bf16 affine quantized_matmul takes stock's kernels at 6 and 8 bits` (`src/tests.zig`). It checks which kernel is picked, and needs no GPU.
- `gpu: #1501 MLX_ENABLE_INT8_QMM dispatches stock qmm_int_nax (split_k=1 and split_k>1) off by default` (`src/gpu_tests/mlx_compat.zig`). On a GPU with NAX it runs `affine_qmm_t_nax` kernels at 4, 6 and 8 bits, and checks that the INT8 kernels give close results.
- `scripts/abi/parity.py` compares the results with stock MLX on a GPU. The rows for BF16 are in `scripts/abi/cases/quant.tsv` and start with `omlx.qmm_`.

## Limits
- Instantiated for bfloat, `batched = 0`, NAX only. `qmmNaxPlanFromChoice` and `qmmNNaxPlan` send `use_all = batched or call.bits == 1` to `kg_ops_mlx_all_quantized_nax`.
- `qmv_nax` has no 2-bit instantiation; `useQmvMma` takes it only when `call.bits >= 3 and call.n >= 512 and call.k >= 1024 and call.n % 32 == 0`.
- Run time, `encodeQmm` through `qmmDims`: refuses `d.transpose and d.k % d.split_k != 0` and `q_axis % d.group_size != 0` with `InvalidShape`.
