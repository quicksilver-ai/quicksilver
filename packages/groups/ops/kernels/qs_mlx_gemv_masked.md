# qs_mlx_gemv_masked.metal

Wrapper that only instantiates vendored MLX source: `packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv_masked.metal` (MLX v0.33.0, unmodified). It instantiates `gemv_masked` and `gemv_t_masked` for float32, float16 and bfloat16 in five and six block shapes, each with 8 output-mask and operand-mask combinations (`bool_`, the dtype, or `nomask`) and `nc` in `{0, 1}`. It runs the `gemv_masked` path of `block_masked_mm` when `min(M, N) == 1`.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_block_masked_mm with min(M, N) = 1"] --> plan["stock_matmul_ext.planBlockMaskedMm"] --> enc["encodeBlockMaskedMm (.gemv_masked)"] --> unit["kg_ops_mlx_gemv_masked<br/>Metal 3.2, mlx_stock"] --> v["vendored gemv_masked.metal"]
```

## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `mat`, `in_vec`, `out_vec` | `T` | matrix, vector, output | Buffers 0, 1, 3; scalars and batch in buffers 4 to 6, 9 to 12. |
| `out_mask` / `mat_mask`, `vec_mask` | `out_mask_t` / `op_mask_t` | `[out_vector_len]` / matrix, vector | Buffers 20 / 21, 22; mask strides buffers 23, 24. |

`T` is float32, float16 or bfloat16. Masks are `bool` or `T`.

## Parts that can be swapped
Not built from the KGDAG; no slots. Route, block table and names: `src/mlx_compat/stock_matmul_ext.zig` (`planBlockMaskedMm`, `MaskKind.name`, `encodeBlockMaskedMm`).

## Dispatch
`planBlockMaskedMm` (`stock_matmul_ext.zig`, the `@min(call.m, call.n) == 1` branch): grid `{ceilDiv(out_vector_len, n_out_per_tgp), 1, batch_size_out}`, threadgroup `{32, bn, bm}`. Transposed: `sm = 8, sn = 4, bm = 1`, `bn = if (block_size == 64 and out_vector_len >= 2048) 4 else 2`, `tm = if (block_size == 32) 4 else 8`, `tn = if (out_vector_len < 4) 1 else 4`, `if (tn == 1) bn = 1`, `n_out_per_tgp = bn * sn * tn`. Not transposed: block 32 gives `sm = 4, sn = 8, bm = 2`; block 64 gives `sm = 2, sn = 16, bm = if (out_vector_len >= 512) 4 else 2`; `tm = if (out_vector_len < 4) 1 else 4`, `if (tm == 1) bm = 2`, `n_out_per_tgp = bm * sm * tm`. Threadgroup memory `BN * (blockM + TM)` accumulators when `BN > 1`, else 0 (`gemv_masked.h`). Names `gemv_outmask_<outm>_opmask_<opm>_<type>_bm<..>_..._nc<0|1>` and `gemv_t_outmask_...`. Unit `kg_ops_mlx_gemv_masked`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_matmul_ext.encodeBlockMaskedMm`.

## Exactness
`mlx_stock` (the `.gemv_masked` arm of `encodeBlockMaskedMm`), the only mode in the unit. The wrapper includes vendored `gemv_masked.metal` and adds nothing. `AccT = float`.

## Tests
- Parity rows `block_masked_mm.gemv_*` in `scripts/abi/cases/matmul.tsv` (six rows; float32, float16 and bfloat16; `M = 1` or `N = 1`, with and without batch), run by `scripts/abi/parity.py` on a Metal host: bit for bit against stock MLX on the same device.
- The `stock_matmul_ext` routing test in `src/tests.zig` (`... segmented_mm, block_masked_mm/gemv_masked, gather_mm routing`). A host check with no GPU run: `M = 1`, `N = 3` picks `gemv_masked` with `transpose_mat` and the name `gemv_t_outmask_bool__opmask_nomask_bfloat16_bm1_bn1_sm8_sn4_tm4_tn1_nc0`.
- The block-masked tests in `src/gpu_tests/matmul.zig` use `M` and `N` above 1, so they run `kg_ops_mlx_steel_gemm_masked`, not this unit.

## Limits
Only when `@min(call.m, call.n) == 1` (run time, `planBlockMaskedMm`); other shapes use `kg_ops_mlx_steel_gemm_masked`. No KGDAG core or slots.
