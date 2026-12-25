# qs_mlx_quantized_qmv_f32.metal

Instantiates vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized.h`: float32 affine `affine_qmv`, `affine_qmv_fast` (partial_rows 0, 1), `affine_qmv_wide` (vecs_per_tg 2..8, k_lanes 8), `affine_qmv_mma` (wk 4, bn 16/32, tm 1/2) and `affine_qmv_quad` (d 64/128), for group sizes 32, 64, 128 and bits 2, 3, 4, 5, 6, 8. Serves the float32 affine QMV routes in `src/mlx_compat/stock_route.zig` (`qmvPlainUnit(.float32)`, `kg_gather_quantized_qmv_f32`).

## Graph
Stock MLX, kept as it is on purpose. Vendored MLX `quantized.h` body.

```mermaid
flowchart LR
  x["x float [M, K] + w_q uint32 + scales/biases float"] --> k["affine_qmv / _fast / _wide / _mma / _quad"]
  k --> y["y float [M, N]"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | float | `[M, K]` | Row-major, few rows |
| `w_q` | uint32 | `[N, K*bits/32]` | Packed low-bit integers |
| `scales`, `biases` | float | `[N, K/group_size]` | Row-major |
| `y` | float | `[M, N]` | Row-major |

## Parts that can be swapped
Not built from the KGDAG, so no slots. `chooseQmv` (`stock_route.zig`) picks, in order: `qmv_quad` when `(call.k == 128 or (call.k == 64 and call.bits >= 2)) and std.math.isPowerOfTwo(call.bits) and !call.has_global_scale`; `qmv_wide` when `call.m >= 2 and (call.mode.isFp() or call.arch_gen >= 15)`; `qmv_fast` when `call.k % qmvFastKAlignment(call.bits) == 0`; else `qmv`. `chooseQmm` takes `qmv_mma` first when `call.non_batched and call.b == 1 and call.m <= 16 and useQmvMma(call)` without NAX.

## Dispatch
- `affine_qmv` and `affine_qmv_fast`: grid `(m, ceilDiv(n, 8), b)`, threadgroup `(32, 2, 1)`. `affine_qmv_wide`: grid `(ceilDiv(m, vecs_per_tg), ceilDiv(n, 8), b)`, threadgroup `(32, 2, 1)`, `vecs_per_tg = ceilDiv(m, ceilDiv(m, 8))`. `affine_qmv_quad`: grid `(m, ceilDiv(n, 64), b)`, threadgroup `(32, 1, 1)`.
- `affine_qmv_mma` (`qmvMmaPlan`): grid `(call.n / bn, 1, 1)`, threadgroup `(32, 4, 1)`; `tm = if (call.m > 8) 2 else 1`, `bn = 32` only when `call.mode == .affine and call.arch_gen < 15 and tm == 1 and call.n % 32 == 0`, else 16.
- Chips: Metal 3.2. Zig: `routeQmm`, `encodeQmm` (`stock_route.zig`); unit id `kg_gather_quantized_qmv_f32`.

## Exactness
- Math mode `mlx_safe` (`qs_mlx_quantized_qmv_f32.metal.unit`). Stock MLX body unchanged.

## Tests
- `stock_route (#579): float32 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)` (`src/tests.zig`). It checks which kernel is picked, and needs no GPU.
- `scripts/abi/parity.py` compares the results with stock MLX on a GPU. The rows are in `scripts/abi/cases/quant.tsv` and start with `qmm_f32.`.
- `gpu: #579 gather_mm and quantized_matmul compute in stock's result dtype, not bf16` (`src/gpu_tests/mlx_compat.zig`). It compares every output of three 4-bit calls with K = 32 with a known value.

## Limits
- Instantiated for float32, `batched = 0` only. `mapQmmChoice` sends `use_all_unit = batched or call.bits == 1` to `kg_ops_mlx_all_quantized`. `qmv_quad` is instantiated for bits 2, 4, 8 with d 64 (group sizes 32, 64) and d 128 (32, 64, 128).
- Run time, `encodeQmm` through `qmmDims`: refuses `q_axis % d.group_size != 0` with `InvalidShape`.
