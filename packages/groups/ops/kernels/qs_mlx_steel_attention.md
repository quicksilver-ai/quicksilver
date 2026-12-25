# qs_mlx_steel_attention.metal

Tiled attention over query blocks and key blocks on pre-NAX GPUs, backing stock MLX's `full_steel` and `split_steel` SDPA plans. It includes only the vendored MLX 0.33.0 source `packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention.metal`, which instantiates `attention` and `attention_split` for float16, bfloat16 and float32.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_scaled_dot_product_attention"] --> disp["dispatchFullWithBacking / dispatchSplit (src/mlx_sdpa_stock.zig)"]
  disp --> unit["unit kg_ops_mlx_steel_attention"]
  unit --> vend["steel/attn/kernels/steel_attention.metal (vendored)"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q` (0), `k` (1), `v` (2) | f16, bf16, f32 | `[B, HQ, qL, D]`, `[B, HKV, kL, D]` | strided; `SteelAttnParams` in buffer 4 |
| `o` (3) | same as `q` | `[B, HQ, qL, D]` | row-contiguous |
| `mask` (6), `sinks` (7) | bool or same as `q` | optional | mask strides in buffer 5; bound only when present |
| split: `partials` (3), `sums` (4), `maxs` (5) | `SteelAttnParams` in buffer 6 | `[B, HKV, qL, blocks, D]` | scratch |
## Parts that can be swapped

None. Names from `fullSteelName` and `splitSteelName` (`src/mlx_sdpa_stock.zig`): `steel_attention_<type>_bq<bq>_bk<bk>_bd<bd>_bv<bv>_wm<wm>_wn<wn>_mask<mask|bool_>` and `steel_attention_split_<type>_bq<bq>_bk<bk>_bd<bd>_wm<wm>_wn<wn>`.
## Dispatch

- `dispatchFullWithBacking` (runtime, `is_nax == false`): threadgroups `{nq, d.HQ, d.B}` with `nq = ceilDiv(d.SQ, bq)`, threadgroup `{32, wm, wn}`. `dispatchSplit` pass 1: `{blocks * row_groups, d.HKV, d.B}` with `{32, wm * wn, 1}`. `buildFullFc` sets fc 200 `align_Q`, 201 `align_K`, 300 `has_mask`, 301 `do_causal`, 302 `has_sinks`, 303 `save_lse` (always false here), 304 `window_size`; `dispatchSplit` sets only 201 and 301.
- Unit `kg_ops_mlx_steel_attention`: Metal 3.2, mode `mlx_stock`, flattened source, prewarmed.
## Exactness

- Math mode `mlx_stock` only; body MLX 0.33.0 verbatim. MMA accumulates in float32; softmax uses the same `exp2`/scaling as stock MLX; tests compare bit for bit against stock MLX.
## Tests

- In `src/gpu_tests/sdpa.zig`: `gpu: #562 #1302 mlx_sdpa_stock covers every fused branch and non-NAX routing`; `gpu: #1345 PR 2 float16 and float32 SDPA zero-cast proof and mask/sinks dtype promotion`; `gpu: #1395 SDPA D=512/384 unfused, blocked_d512, and error-handler refusals`.
## Limits

- `steelUnitId` picks this unit for float16, bfloat16 or float32 when `is_nax` is false (plans `.full_steel` and `.split_steel`, NAX devices included when no NAX plan applies). `planFullSteel` needs `supportsSteelFullDims(D, V_D)`: `(D == 96 and V_D == 64) or (D == V_D and supportsSteelHeadDim(D))`, with head dims 64, 72, 80, 96, 128, 192, 256; `planSplitSteel` needs `supportsSteelHeadDim(D)`.
- `dispatchFullWithBacking` returns `InvalidShape` on `window_size == 0 or window_size < -1` and `InvalidDType` for a float mask whose dtype is not `q.dtype`. `dispatchFused` refuses `split_steel` with `opts.mask != null or opts.sinks != null or opts.window_size > 0`.
