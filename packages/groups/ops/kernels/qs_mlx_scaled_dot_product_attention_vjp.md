# qs_mlx_scaled_dot_product_attention_vjp.metal

Attention backward pass: `sdpa_vjp_odo` (row dot of output and cotangent), `sdpa_vjp_ds` (softmax gradient), `sdpa_vjp_reduce` (sum partial gradients). It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/scaled_dot_product_attention_vjp.metal`, which instantiates the three kernels.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  unit["unit kg_ops_mlx_scaled_dot_product_attention_vjp"] --> vend["kernels/scaled_dot_product_attention_vjp.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `o` (0), `cot_o` (1), `odo` (2) | f32, bf16, f16; f32 | `[B, H, qL, Dv]`; `[B, H, qL]` | row-contiguous |
| `S` (0), `dP` (1), `lse` (2), `odo` (3) for `ds` | f32; `T`; f32 | `[BH, bq, bk]`; `[B, H, qL]` | tile |
| `dS` (4), `P` (5) | `DsT`, `T` | `[BH, bq, bk]` | tile outputs |
| `src` (0), `acc` (1), `out` (2) for reduce | `SrcT`, f32, `T` | `[BH, group, rows, dim]` | reduction over `group` |
## Parts that can be swapped

None. Names: `sdpa_vjp_odo_<type>_<dv>` for dv 64, 72, 80, 96, 128, 192, 256, 512; `sdpa_vjp_ds_<float|float16_t|bfloat16_t>`; `sdpa_vjp_reduce_{add,set}_<stype>_<type>`.
## Dispatch

- Bodies MLX 0.33.0 verbatim. `odo` runs one simdgroup of 32 lanes per row; `ds` and `reduce` index by `gid`. Grid sizes chosen by the caller: not found in the code. Unit `kg_ops_mlx_scaled_dot_product_attention_vjp`: Metal 3.2, `mlx_stock`, flattened source.
## Exactness

- Math mode `mlx_stock` only. `ds` uses `metal::fast::exp`; fully masked rows (`lse == -inf`) give `pv = 0` (`scaled_dot_product_attention_vjp.metal:70-79`). `float16` writes `dS` in float32 (`:139`).
## Tests

No test found.
## Limits

- Not dispatched by any runtime path. The API entry `mlx_vjp` is listed as missing in `docs/MLX-COVERAGE.tsv`. `Dv` outside the instantiated set is not available.
