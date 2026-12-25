# qs_mlx_scaled_dot_product_attention.metal

Stock MLX 0.33.0 SDPA for the `mlx_*` ABI: vector decode, vector 2-pass decode, split reduce pass and blocked d512 helpers. It includes only the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/scaled_dot_product_attention.metal`, which instantiates `sdpa_blocked_scale_copy`, `sdpa_blocked_causal_mask`, `sdpa_vector`, `sdpa_vector_2pass_1`, `sdpa_vector_2pass_1_gqa`, `sdpa_vector_2pass_2` and `sdpa_split_reduce` for float32, bfloat16 and float16. The two `sdpa_blocked_*` helpers exist for bfloat16 and float16 only.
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

- Math mode `mlx_stock` only (`.unit` sidecar); bodies MLX 0.33.0 verbatim (header comment of `qs_mlx_scaled_dot_product_attention.metal`). The tests below check routing, repeatability and self-consistency. None of them compares this unit's output with a stock MLX run.
## Tests

All in `src/gpu_tests/sdpa.zig`.

- The routing test of `mlx_sdpa_stock`: its decode cases (one query row, 512 and 4096 keys, D=256) check that `plan` picks `vector_1pass` and `vector_2pass`. They check that a direct `dispatchFused` gives the same bits as `mlx_fast_scaled_dot_product_attention`. Both calls run this code.
- The bfloat16 `sdpa_vector` repeatability test runs the 1-pass and 2-pass paths for D=64, 96, 128 and 256 twice and checks that both runs give the same bits.
- The float16 and float32 zero-cast test runs the 1-pass, 2-pass and windowed decode shapes. It checks that no cast is dispatched and that the output dtype is the input dtype. It does not check values.
- The D=512 test runs the blocked D=512 path (`testRunBlockedSdpaD512`, which uses `encodeScaleCopy` and `encodeCausalMask`). It checks the stock transposed output strides. It checks that the result has the same bits as per-tile `mlx_fast_scaled_dot_product_attention` calls, or as a run on the last query row alone.
- The negative-stride mask test runs the 1-pass and 2-pass paths at D=64 and D=128 with a reversed mask view. It checks that no copy is dispatched and that the result has the same bits as the same call with a contiguous mask.
## Limits

- `dispatchFused` (runtime) returns `UnsupportedOperation` for plans `.refuse_force_fused, .unfused, .full_blocked_d512, .full_nax_pad96, .unavailable`, and in its `.split_nax` and `.split_steel` arms when `opts.mask != null or opts.sinks != null or opts.window_size > 0`. The vector dispatches return `InvalidShape` on `window_size == 0 or window_size < -1`.
