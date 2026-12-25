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

- Math mode `mlx_stock` only (`.unit` sidecar); body MLX 0.33.0 with no changes (header comment of `qs_mlx_steel_attention_nax.metal`). Two tests compare the output with SHA-256 digests recorded from stock MLX 0.33.0 on an Apple M5 Max; they run only on the recorded host family. Other tests check against an f64 host reference.
## Tests

All in `src/gpu_tests/sdpa.zig`. The first three skip on a GPU without NAX. The last two reach this unit only on a NAX GPU.

- The masked bfloat16 NAX test checks that `plan` picks `full_nax` for D=256, 128, 96 and 64 with bool, bfloat16, causal and no masks. It compares a SHA-256 of the output with digests recorded from stock MLX 0.33.0: bit for bit.
- The NAX D=512 `dsplit` test runs causal and bool-mask calls at D=512 and compares a SHA-256 of the output with a digest recorded from stock MLX 0.33.0: bit for bit.
- The vendored `steel_attention_nax` test runs `full_nax` for D=64, 128 and 256 on aligned and unaligned shapes. It checks that two runs give the same bits and that the result is within 2 bfloat16 ULP of an f64 host reference.
- The D=512 test runs a causal prefill of 1024 rows in bfloat16 and float16 (`dsplit` on NAX). It checks sampled values against an f64 host reference within an absolute tolerance per dtype. Its decode cases use `qs_mlx_scaled_dot_product_attention.metal`.
- The routing test of `mlx_sdpa_stock`: on a NAX GPU its split, full and D=96 cases check that `plan` picks `split_nax` and `full_nax`. Each checks that a direct `dispatchFused` gives the same bits as `mlx_fast_scaled_dot_product_attention`; both calls run this code.
## Limits

- `dispatchFullWithBacking` and `dispatchSplit` return `UnsupportedOperation` when `is_nax and !dev.info.supportsNax()`. `dispatchFused` refuses `split_nax` with `opts.mask != null or opts.sinks != null or opts.window_size > 0`.
- The planner (`mlx_sdpa_stock.zig`) gates head dims: `supportsNaxFullDims` accepts `D == 96 and V_D == 64` or `D == V_D` in 64, 96, 128, 256, 512; `supportsSplitNaxDims` accepts `D == V_D` in 64, 96, 128, 192, 256.
