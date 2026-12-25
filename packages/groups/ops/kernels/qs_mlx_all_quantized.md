# qs_mlx_all_quantized.metal

Holds the whole of MLX 0.33.0 `quantized.metal`: the affine quantized kernels (`affine_qmv`, `affine_qmv_fast`, `affine_qmm_t`, `affine_gather_qmm_t`, `affine_gather_qmv`, `affine_quantize`, `affine_dequantize`, and others) for bits 1, 2, 3, 4, 5, 6 and 8 (the instantiation macros in `quantized.metal`). Unit for batched or 1-bit affine quantized calls and 1-bit quantize/dequantize. Wrapper only: it includes the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized.metal`.

## Graph
Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  route["stock_route affine routes (mapQmmChoice, qmmPlainPlan, qmmNPlainPlan, qvmPlan, qvmSplitKPlan, qmmSplitKPlan)"] --> unit["unit kg_ops_mlx_all_quantized"]
  qd["mlx_quantize / mlx_dequantize bits == 1 (mlx.zig QuantKernel.quantize, QuantKernel.dequantize)"] --> unit
  gather["stock_gather_qmm affine (stock_gather_qmm.Plan.unit)"] --> unit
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
- `src/mlx_compat/stock_route.zig`: the qmv routes in `mapQmmChoice` (`use_all_unit = batched or call.bits == 1`) and `qmmPlainPlan`, `qmmNPlainPlan`, `qvmPlan`, `qvmSplitKPlan` (`use_all = batched or call.bits == 1`) pick this unit, else the per-dtype `qmmPlainUnit`/`qmvPlainUnit`. `qmmSplitKPlan` picks it only when `call.bits == 1`. `src/mlx_compat/mlx.zig` (`QuantKernel.quantize`, `QuantKernel.dequantize`): `if (qd.bits == 1) .kg_ops_mlx_all_quantized`.
- Unit `kg_ops_mlx_all_quantized`: `mlx_stock` (`.mlx_safe` only for non-batched per-dtype units), Metal 3.2, `prewarm = mlx_stock` (`qs_mlx_all_quantized.metal.unit`). The wrapper header says the file is all of `quantized.metal`, verbatim: it only includes the vendored file. The GPU tests below do not compare against stock MLX output; they check closed-form values.

## Tests
- The batched `qvm_splitk` `quantized_matmul` test (`src/gpu_tests/mlx_compat.zig`). Six batch entries, `transpose = false`, M 2, K 1024 and 8256, 4-bit affine, in f16, bf16 and f32. Batched calls take this unit on every device. It checks each entry's sum against `K * (b + 1)` with a relative tolerance (8e-3 for bf16, 1e-6 otherwise).
- The N-D batch broadcast and 1-bit affine `quantized_matmul` test (`src/gpu_tests/mlx_compat.zig`). Its 1-bit part runs `mlx_quantize`, `mlx_dequantize` and `mlx_quantized_matmul` at 1 bit, which all take this unit, and requires every output to equal 96.0 exactly.
- The `stock_route` batched, 1-bit and `nvfp4` QMM routing test (`src/tests.zig`). Host check only, no GPU run: it asserts that 1-bit and batched affine calls pick `kg_ops_mlx_all_quantized` and the stock kernel names.

## Limits
- NAX affine kernels are in `qs_mlx_all_quantized_nax.metal`; non-batched calls with bits above 1 use the per-dtype units from `qmmPlainUnit` and `qmvPlainUnit` (`stock_route.zig`). `chooseQmm` returns `.unsupported` at run time unless affine `group_size` is 32, 64 or 128 and `bits` is 1, 2, 3, 4, 5, 6 or 8.
