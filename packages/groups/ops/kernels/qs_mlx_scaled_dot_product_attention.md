# qs_mlx_scaled_dot_product_attention.metal

Stock MLX 0.33.0 SDPA for the `mlx_*` ABI: vector decode, vector 2-pass decode, split reduce pass and blocked d512 helpers. It includes only the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/scaled_dot_product_attention.metal`, which instantiates `sdpa_blocked_scale_copy`, `sdpa_blocked_causal_mask`, `sdpa_vector`, `sdpa_vector_2pass_1`, `sdpa_vector_2pass_1_gqa`, `sdpa_vector_2pass_2` and `sdpa_split_reduce` for float32, bfloat16 and float16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_scaled_dot_product_attention"] --> disp["dispatchFused / dispatchVector* / dispatchSplit (src/mlx_sdpa_stock.zig)"]
  disp --> unit["unit kg_ops_mlx_scaled_dot_product_attention"]
  unit --> vend["kernels/scaled_dot_product_attention.metal (vendored)"]
  blocked["stock_sdpa_blocked.encodeScaleCopy / encodeCausalMask"] --> unit
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q` (0), `k` (1), `v` (2), `o` (3) | f32, bf16, f16 | `[B, H, L, D]` | q, k, v strided; o row-contiguous |
| `partial_o` (3), `sums` (4), `maxs` (5) | scratch | `[B, H, qL, blocks, D]`, `[B, H, qL, blocks]` | 2-pass and split |
| `mask`, `sinks` | bool or same as `q` | optional | bound only when present |
| blocked helpers | bf16, f16 | q block, scores | causal mask in place |
## Parts that can be swapped

None. Names from `vector1PassName`, `vector2Pass1Name`, `vector2Pass1GqaName`, `vector2Pass1Tk1Name`, `vector2Pass2Name`, `splitReduceName` (`mlx_sdpa_stock.zig`) and `scaleCopyKernelName`, `causalMaskKernelName` (`stock_sdpa_blocked.zig`).
## Dispatch

- Runtime launches in `mlx_sdpa_stock.zig`: 1-pass (`dispatchVector1PassWithPso`) threadgroups `{bh, d.SQ, 1}` with `bh = B * HQ`; 2-pass (`dispatchVector2Pass`) pass 1 `{d.HKV, d.B, blocks}` with threadgroup `{32, gqa, d.SQ}` (the GQA pass 1, taken when `use_gqa_p1 and !has_mask and !has_sinks and window_size <= 0 and d.SQ == 1`, uses `{32, gqa, 1}`), pass 2 `{bh, d.SQ, 1}`; split reduce (`dispatchSplit`) `{d.SQ, d.HQ, d.B}` with threadgroup `{32, 1, 1}`. `buildVectorFc` sets fc 20-27: mask, query_transposed, causal, bool mask, float mask, sinks, blocks, window.
- Unit `kg_ops_mlx_scaled_dot_product_attention`: Metal 3.2, `mlx_stock`, flattened source, prewarmed.
## Exactness

- Math mode `mlx_stock` only; bodies MLX 0.33.0 verbatim; tests compare bit for bit against stock MLX 0.33.0 on the same device.
## Tests

- In `src/gpu_tests/sdpa.zig`: `gpu: #562 #1302 mlx_sdpa_stock covers every fused branch and non-NAX routing`; `gpu: #1345 vendored bf16 sdpa_vector (D=64,96,128,256; 1-pass, 2-pass, gqa) repeatability`; `gpu: #1345 PR 2 float16 and float32 SDPA zero-cast proof and mask/sinks dtype promotion`; `gpu: #1395 SDPA D=512/384 unfused, blocked_d512, and error-handler refusals`; `gpu: #1484 SDPA unfused preserves non-contiguous Q/K/V strides (sliced, transposed, reversed; direct + compiled)`; `gpu: #1512 SDPA vector 1-pass and 2-pass zero-copy negative-stride mask (D=64, 128) and span check`.
## Limits

- `dispatchFused` (runtime) returns `UnsupportedOperation` for plans `.refuse_force_fused, .unfused, .full_blocked_d512, .full_nax_pad96, .unavailable`, and in its `.split_nax` and `.split_steel` arms when `opts.mask != null or opts.sinks != null or opts.window_size > 0`. The vector dispatches return `InvalidShape` on `window_size == 0 or window_size < -1`.
