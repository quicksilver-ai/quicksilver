# qs_mlx_quantized_qmv_bf16.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized.h`: bfloat16 affine `affine_qmv`, `affine_qmv_fast` (partial_rows 0, 1), `affine_qmv_wide` (vecs_per_tg 2..8, k_lanes 8), `affine_qmv_mma` (wk 4, bn 16/32, tm 1/2) and `affine_qmv_quad` (d 64/128), for group sizes 32, 64, 128 and bits 2, 3, 4, 5, 6, 8. Serves the bfloat16 affine QMV routes in `src/mlx_compat/stock_route.zig` (`qmvPlainUnit(.bfloat16)`, `kg_gather_quantized_qmv_bf16`).

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `quantized.h` body.

```mermaid
flowchart LR
  x["x bf16 [M, K] + w_q uint32 + scales/biases bf16"] --> k["affine_qmv / _fast / _wide / _mma / _quad"]
  k --> y["y bf16 [M, N]"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat16_t | `[M, K]` | Row-major, few rows |
| `w_q` | uint32 | `[N, K*bits/32]` | Packed low-bit integers |
| `scales`, `biases` | bfloat16_t | `[N, K/group_size]` | Row-major |
| `y` | bfloat16_t | `[M, N]` | Row-major |

## Parts that can be swapped
Not built from the KGDAG, so no slots. `chooseQmv` (`stock_route.zig`) picks, in order: `qmv_quad` when `(call.k == 128 or (call.k == 64 and call.bits >= 2)) and std.math.isPowerOfTwo(call.bits) and !call.has_global_scale`; `qmv_wide` when `call.m >= 2 and (call.mode.isFp() or call.arch_gen >= 15)`; `qmv_fast` when `call.k % qmvFastKAlignment(call.bits) == 0`; else `qmv`. `chooseQmm` takes `qmv_mma` first when `call.non_batched and call.b == 1 and call.m <= 16 and useQmvMma(call)` without NAX.

## Dispatch
- `affine_qmv` and `affine_qmv_fast`: grid `(m, ceilDiv(n, 8), b)`, threadgroup `(32, 2, 1)`. `affine_qmv_wide`: grid `(ceilDiv(m, vecs_per_tg), ceilDiv(n, 8), b)`, threadgroup `(32, 2, 1)`, `vecs_per_tg = ceilDiv(m, ceilDiv(m, 8))`. `affine_qmv_quad`: grid `(m, ceilDiv(n, 64), b)`, threadgroup `(32, 1, 1)`.
- `affine_qmv_mma` (`qmvMmaPlan`): grid `(call.n / bn, 1, 1)`, threadgroup `(32, 4, 1)`; `tm = if (call.m > 8) 2 else 1`, `bn = 32` only when `call.mode == .affine and call.arch_gen < 15 and tm == 1 and call.n % 32 == 0`, else 16.
- Chips: Metal 3.2. Zig: `routeQmm`, `encodeQmm` (`stock_route.zig`); unit id `kg_gather_quantized_qmv_bf16`.

## Exactness
- Math mode `mlx_safe` (`qs_mlx_quantized_qmv_bf16.metal.unit`). Stock MLX body unchanged.

## Tests
- `stock_route (#579): bf16 affine quantized_matmul takes stock's kernels at 6 and 8 bits` (`src/tests.zig`). It checks which kernel is picked, and needs no GPU.
- `gpu: #579 quantized_matmul 2/4/8-bit known answers on the gs64 fast path and the generic path` (`src/gpu_tests/mlx_compat.zig`). It compares every output with a known value. All its calls have K = 128, so they run `affine_qmv_quad` only.
- `scripts/abi/parity.py` compares the results with stock MLX on a GPU. The rows for BF16 are in `scripts/abi/cases/quant.tsv` and start with `omlx.qmm_`.

## Limits
- Instantiated for bfloat16, `batched = 0` only. `mapQmmChoice` sends `use_all_unit = batched or call.bits == 1` to `kg_ops_mlx_all_quantized`. `qmv_quad` is instantiated for bits 2, 4, 8 with d 64 (group sizes 32, 64) and d 128 (32, 64, 128).
- Run time, `encodeQmm` through `qmmDims`: refuses `q_axis % d.group_size != 0` with `InvalidShape`.
