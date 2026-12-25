# qs_mlx_steel_attention_nax.metal

Tiled attention on Apple GPUs with matrix units (NAX): full, split and split-head (`dsplit`) forms. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.metal`, which instantiates `attention_nax`, `attention_nax_dsplit` and `attention_split_nax` for float16, bfloat16 and float32.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_scaled_dot_product_attention"] --> disp["dispatchFullWithBacking / dispatchSplit (src/mlx_sdpa_stock.zig)"]
  disp --> unit["unit kg_ops_mlx_steel_attention_nax"]
  unit --> vend["steel/attn/kernels/steel_attention_nax.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q` (0), `k` (1), `v` (2) | f16, bf16, f32 | `[B, HQ, qL, D]`, `[B, HKV, kL, D]` | strided; `SteelAttnParams` in buffer 4 |
| `o` (3) | same as `q` | `[B, HQ, qL, D]` | row-contiguous |
| `mask` (6), `sinks` (7) | bool or same as `q` | optional | mask strides in buffer 5; bound only when present |
| split: `partials` (3), `sums` (4), `maxs` (5) | `SteelAttnParams` in buffer 6 | `[B, HKV, qL, blocks, D]` | scratch |
## Parts that can be swapped

None. Names from `fullNaxName` and `splitNaxName` (`src/mlx_sdpa_stock.zig`): `steel_attention_<type>_bq<bq>_bk<bk>_bd<bd>_bv<bv>_wm<wm>_wn<wn>_mask<...>`, `steel_attention_dsplit_<type>_bq<bq>_bk<bk>_bd<bd>_bv<bd>_wm<wm>_wn<wn>_mask<...>`, `steel_attention_split_<type>_bk<bk>_bd<bd>_wn<wn>`.
## Dispatch

- `dispatchFullWithBacking` (runtime, `is_nax == true`): threadgroups `{nq, d.HQ, d.B}` with `nq = ceilDiv(d.SQ, bq)`, threadgroup `{32, wm, wn}`. `dispatchSplit` pass 1: `{blocks * row_groups, d.HKV, d.B}` with `{32, wm * wn, 1}`. Function constants as in the non-NAX file (`buildFullFc`). For `is_dsplit = is_nax and (d.D == 256 or d.D == 512)`, a causal call with no mask, `window_size <= 0` and `kl_rem != 0` widens `kL` to `nk * bk` (`align_K` true) when K and V have backing rows past `kL` (`tensorHasBackingRows`).
- Unit `kg_ops_mlx_steel_attention_nax`: Metal 4.0, mode `mlx_stock`, flattened source, prewarmed.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. Tests compare bit for bit against stock MLX 0.33.0, and against an f64 reference for unaligned shapes.
## Tests

- In `src/gpu_tests/sdpa.zig`: `gpu: #1345 vendored steel_attention_nax bf16 d64, d128, and d256 aligned and unaligned vs f64 ref`; `gpu: #1358 masked BF16 NAX SDPA (D=256 bool/bf16 + D=128/96/64) bit-exact vs Stock MLX 0.33.0`; `gpu: #1395 NAX D=512 steel_attention_dsplit bit-exact vs Stock MLX 0.33.0`; `gpu: #1484 SDPA D=512 stock vector/2pass/full_nax across bf16/f16/f32 and fail-closed refusal`; `gpu: #562 #1302 mlx_sdpa_stock covers every fused branch and non-NAX routing`.
## Limits

- `dispatchFullWithBacking` and `dispatchSplit` return `UnsupportedOperation` when `is_nax and !dev.info.supportsNax()`. `dispatchFused` refuses `split_nax` with `opts.mask != null or opts.sinks != null or opts.window_size > 0`.
- The planner (`mlx_sdpa_stock.zig`) gates head dims: `supportsNaxFullDims` accepts `D == 96 and V_D == 64` or `D == V_D` in 64, 96, 128, 256, 512; `supportsSplitNaxDims` accepts `D == V_D` in 64, 96, 128, 192, 256.
