# qs_mlx_steel_attention.metal

Tiled attention over query blocks and key blocks on pre-NAX GPUs, backing stock MLX's `full_steel` and `split_steel` SDPA plans. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.metal`, which instantiates `attention` and `attention_split` for float16, bfloat16 and float32.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_scaled_dot_product_attention"] --> disp["dispatchFullWithBacking / dispatchSplit (src/mlx_sdpa_stock.zig:2395, 2242)"]
  disp --> unit["unit kg_ops_mlx_steel_attention"]
  unit --> vend["steel/attn/kernels/steel_attention.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q` (0), `k` (1), `v` (2) | f16, bf16, f32 | `[B, HQ, qL, D]`, `[B, HKV, kL, D]` | strided; `SteelAttnParams` in buffer 4 |
| `o` (3) | same as `q` | `[B, HQ, qL, D]` | row-contiguous |
| `mask` (6), `sinks` (7), `lse` (8) | bool or same as `q` | optional | bound only with function constants |
| split: `partials` (3), `sums` (4), `maxs` (5) | `SteelAttnParams` in buffer 6 | `[B, HKV, qL, blocks, D]` | scratch |
## Parts that can be swapped

None. Names from `fullSteelName` and `splitSteelName` (`src/mlx_sdpa_stock.zig:1297-1430`): `steel_attention_<type>_bq<bq>_bk<bk>_bd<bd>_bv<bv>_wm<wm>_wn<wn>_mask<mask|bool_>` and `steel_attention_split_<type>_bq<bq>_bk<bk>_bd<bd>_wm<wm>_wn<wn>`.
## Dispatch

- Full: grid `{nq, HQ, B}`, threadgroup `{32, wm, wn}` (`mlx_sdpa_stock.zig:2508`); split: grid `{blocks * row_groups, HKV, B}`, threadgroup `{32, wm * wn, 1}` (`:2338`). Function constants 200-304 `align_Q`, `align_K`, `has_mask`, `do_causal`, `has_sinks`, `save_lse`, `window_size` (`:2375-2392`).
- Unit `kg_ops_mlx_steel_attention`: Metal 3.2, mode `mlx_stock`, flattened source, prewarmed.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. MMA accumulates in float32; softmax uses the same `exp2`/scaling as stock MLX; tests compare bit for bit against stock MLX.
## Tests

- `gpu: #562 #1302 mlx_sdpa_stock covers every fused branch and non-NAX routing` (`src/gpu_tests/sdpa.zig:1887`); `gpu: #1345 PR 2 float16 and float32 SDPA zero-cast proof and mask/sinks dtype promotion` (`:2372`); `gpu: #1395 SDPA D=512/384 unfused, blocked_d512, and error-handler refusals` (`:2470`).
## Limits

- Used only on devices without NAX (`mlx_sdpa_stock.zig:1030`). Head dims only from the instantiated set (32-256), gated by `supportsSteelFullDims` and `supportsSteelHeadDim` (`:636-646`). `split_steel` refuses a mask, sinks or window (`:2581`).
