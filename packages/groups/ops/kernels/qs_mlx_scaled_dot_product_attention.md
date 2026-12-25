# qs_mlx_scaled_dot_product_attention.metal

Stock MLX 0.33.0 SDPA for the `mlx_*` ABI: vector decode, vector 2-pass decode, split reduce pass and blocked d512 helpers. It includes only the vendored `packages/mlx_stock_metal/mlx/backend/metal/kernels/scaled_dot_product_attention.metal`, which instantiates `sdpa_blocked_scale_copy`, `sdpa_blocked_causal_mask`, `sdpa_vector`, `sdpa_vector_2pass_1`, `sdpa_vector_2pass_1_gqa`, `sdpa_vector_2pass_2` and `sdpa_split_reduce` for float32, bfloat16 and float16.
## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  call["mlx_fast_scaled_dot_product_attention"] --> disp["dispatchFused / dispatchVector* / dispatchSplit (src/mlx_sdpa_stock.zig:2071-2594)"]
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

None. Names from `vector1PassName`, `vector2Pass1Name`, `vector2Pass1GqaName`, `vector2Pass1Tk1Name`, `vector2Pass2Name`, `splitReduceName` (`mlx_sdpa_stock.zig:1047-1260`) and `scaleCopyKernelName`, `causalMaskKernelName` (`stock_sdpa_blocked.zig:35-47`).
## Dispatch

- 1-pass: grid `{B*HQ, SQ, 1}`; 2-pass p1 `{HKV, B, blocks}` threadgroup `{32, gqa, SQ}`; p2 `{B*HQ, SQ, 1}`; split reduce `{SQ, HQ, B}` threadgroup `{32, 1, 1}` (`mlx_sdpa_stock.zig:2033-2348`). fc 20-27 select mask, causal, sinks, blocks, window (`:1925-1943`).
- Unit `kg_ops_mlx_scaled_dot_product_attention`: Metal 3.2, `mlx_stock`, flattened source, prewarmed.
## Exactness

- Math mode `mlx_stock` only; bodies MLX 0.33.0 verbatim; tests compare bit for bit against stock MLX 0.33.0 on the same device.
## Tests

- `gpu: #562 #1302 mlx_sdpa_stock covers every fused branch and non-NAX routing` (`src/gpu_tests/sdpa.zig:1887`); `gpu: #1345 vendored bf16 sdpa_vector` (`:2044`); `gpu: #1345 PR 2 float16 and float32 SDPA zero-cast proof...` (`:2372`); `gpu: #1395 SDPA D=512/384 unfused, blocked_d512...` (`:2470`); `gpu: #1484 SDPA unfused preserves non-contiguous Q/K/V strides` (`:4484`); `gpu: #1512 SDPA vector 1-pass and 2-pass zero-copy negative-stride mask` (`:4731`).
## Limits

- `dispatchFused` refuses `unfused`, `full_blocked_d512`, `full_nax_pad96`, `refuse_force_fused`, `unavailable` (`mlx_sdpa_stock.zig:2546`). Split plans refuse a mask, sinks or window (`:2574,2581`).
