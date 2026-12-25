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
Not built from the KGDAG; no slots. Route, block table and names: `src/mlx_compat/stock_matmul_ext.zig` (`planBlockMaskedMm`, `MaskKind.name`, `encodeBlockMaskedMm` at `:834`).

## Dispatch
Grid `{ceil(out_vector_len / n_out_per_tgp), 1, batch_size_out}`, threadgroup `{32, bn, bm}`. Block choice (`stock_matmul_ext.zig:526` to `:550`): transposed `sm = 8, sn = 4, bm = 1`, `bn = 4` (block 64, `out_vector_len >= 2048`) else 2, `tm` = 4 (block 32) or 8 (block 64), `tn` = 1 if `out_vector_len < 4` else 4 (then `bn = 1`); else block 32 gives `sm = 4, sn = 8, bm = 2`, block 64 gives `sm = 2, sn = 16, bm = 4` if `>= 512` else 2, `tm` = 1 if `< 4` else 4 (then `bm = 2`). Threadgroup memory `BN * (blockM + TM)` accumulators when `BN > 1`, else 0 (`gemv_masked.h:92`). Names `gemv_outmask_<outm>_opmask_<opm>_<type>_bm<..>_..._nc<0|1>` and `gemv_t_outmask_...`. Unit `kg_ops_mlx_gemv_masked`: Metal 3.2, `mlx_stock`, flattened source. Zig dispatch: `stock_matmul_ext.encodeBlockMaskedMm` (`:786`).

## Exactness
`mlx_stock` (`stock_matmul_ext.zig:840`), MLX v0.33.0 verbatim, `AccT = float`.

## Tests
`stock_matmul_ext (#1369): segmented_mm, block_masked_mm/gemv_masked, gather_mm routing` (`src/tests.zig:16003`) covers the plan and names. No GPU value test found.

## Limits
Only when `min(M, N) == 1`; other shapes use `kg_ops_mlx_steel_gemm_masked` (`stock_matmul_ext.zig:580`). No KGDAG core or slots.
