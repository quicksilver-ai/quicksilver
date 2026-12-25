# qs_mlx_steel_attention_nax.metal

Tiled attention on Apple GPUs with matrix units (NAX): full, split and split-head (`dsplit`) forms. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.metal`, which instantiates `attention_nax`, `attention_nax_dsplit` and `attention_split_nax` for float16, bfloat16 and float32.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_scaled_dot_product_attention"] --> disp["dispatchFullWithBacking / dispatchSplit (src/mlx_sdpa_stock.zig:2395, 2242)"]
  disp --> unit["unit kg_ops_mlx_steel_attention_nax"]
  unit --> vend["steel/attn/kernels/steel_attention_nax.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q` (0), `k` (1), `v` (2) | f16, bf16, f32 | `[B, HQ, qL, D]`, `[B, HKV, kL, D]` | strided; `SteelAttnParams` in buffer 4 |
| `o` (3) | same as `q` | `[B, HQ, qL, D]` | row-contiguous |
| `mask` (6), `sinks` (7), `lse` (8) | bool or same as `q` | optional | bound only with function constants |
| split: `partials` (3), `sums` (4), `maxs` (5) | `SteelAttnParams` in buffer 6 | `[B, HKV, qL, blocks, D]` | scratch |
## Parts that can be swapped

None. Names from `fullNaxName` and `splitNaxName` (`src/mlx_sdpa_stock.zig:1267-1380`): `steel_attention_<type>_bq<bq>_bk<bk>_bd<bd>_bv<bv>_wm<wm>_wn<wn>_mask<...>`, `steel_attention_dsplit_<type>_bq<bq>_bk<bk>_bd<bd>_bv<bd>_wm<wm>_wn<wn>_mask<...>`, `steel_attention_split_<type>_bk<bk>_bd<bd>_wn<wn>`.
## Dispatch

- Full: grid `{nq, HQ, B}`, threadgroup `{32, wm, wn}` (`mlx_sdpa_stock.zig:2508`); split: grid `{blocks * row_groups, HKV, B}`, threadgroup `{32, wm * wn, 1}` (`:2338`). Function constants 200-304 as in the non-NAX file (`:2375-2392`); causal masked dsplit reads backing rows past kL when `align_K` is set (`:2446-2457`).
- Unit `kg_ops_mlx_steel_attention_nax`: Metal 4.0, mode `mlx_stock`, flattened source, prewarmed. Zig `dispatchFullWithBacking` (`:2395`), `dispatchSplit` (`:2242`).
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. Tests compare bit for bit against stock MLX 0.33.0, and against an f64 reference for unaligned shapes.
## Tests

- `gpu: #1345 vendored steel_attention_nax bf16 d64, d128, and d256 aligned and unaligned vs f64 ref` (`src/gpu_tests/sdpa.zig:2120`); `gpu: #1358 masked BF16 NAX SDPA` (`:2207`); `gpu: #1395 NAX D=512 steel_attention_dsplit bit-exact vs Stock MLX 0.33.0` (`:2804`); `gpu: #1484 SDPA D=512 stock vector/2pass/full_nax` (`:4242`); `src/gpu_tests/sdpa.zig:1887`.
## Limits

- Requires NAX (`mlx_sdpa_stock.zig:2419`). `split_nax` refuses a mask, sinks or window (`:2574`). Head dims only from the vendored set, gated by `supportsNaxFullDims` and `supportsSplitNaxDims` (`:656-674`).
