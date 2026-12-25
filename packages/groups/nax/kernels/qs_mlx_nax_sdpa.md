# qs_mlx_nax_sdpa.metal

Exact MLX-order BF16 scaled dot-product attention kernels for Metal 4.0 NAX. They follow Apple MLX `steel_attention_nax.h`, `steel/attn/nax.h` and `sdpa_vector.h`. The file provides the full self-attention kernels for head dimensions 64, 128 and 256 (`attention_nax` and the head-dim split `attention_nax_dsplit`), the split-KV pass-1 kernel for the same three head sizes, and the pass-2 reduction `sdpa_split_reduce`. It is used by `fullSdpaMlxNax`, `fullSdpaMlxNaxWithOffset` (called by `ops.flashSdpaPrefillBf16`) and `splitSdpaMlxNax` in `src/mlx_nax_sdpa.zig`.
## Graph
Stock MLX, kept as it is on purpose. Full form first, then the split-KV form.
```mermaid
flowchart LR
  q["Q bf16 [B, H, qL, D]"] --> s["S = Q @ K^T<br/>NAXFrag MMA 16x32x16"]
  k["K bf16 [B, HKV, kL, D]"] --> s
  s --> sm["scale, masks, online softmax<br/>max / exp2 / sum"]
  sm --> pv["O = P @ V<br/>NAXFrag MMA"]
  v["V bf16 [B, HKV, kL, D]"] --> pv
  pv --> o["O bf16 [B, H, qL, D]"]
```
```mermaid
flowchart LR
  qkv["Q, K, V"] --> p1["attention_split_nax<br/>pass 1"]
  p1 --> part["partials, sums, maxs<br/>f32 scratch"]
  part --> p2["sdpa_split_reduce<br/>pass 2"]
  p2 --> o["O bf16"]
```
## Inputs and outputs
| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `Q` | bfloat | `[B, H, qL, D]` | Stride D is 1; outer strides from `QsMlxAttnParams.Q_strides` |
| `K`, `V` | bfloat | `[B, HKV, kL, D]` | Stride D is 1; GQA by `H / HKV` |
| `O` | bfloat | `[B, H, qL, D]` | Stride D is 1 |
| `partials`; `sums`, `maxs` | float32 | `[B*H*qL, blocks, D]`; `[B*H*qL, blocks]` | Split-KV scratch, written by pass 1, read by pass 2 |
## Parts that can be swapped
Not built from the KGDAG, so there are no slots. The head dimension picks the entry in `fullSdpaMlxNaxImpl` and `dispatchSplitSdpaNaxMetal` (lists: `full_sdpa_nax_kernels`, `split_sdpa_nax_contract.kernels`). `QsMlxAttnParams` is 168 bytes and `QsMlxSplitReduceParams` 32 (comptime `std.debug.assert` on `@sizeOf`).
## Dispatch
- Full (`fullSdpaMlxNaxImpl`): grid `{ nq, HQ, B }`, `nq = ceilDiv(SQ, 64)`; TG `{ 32, wm, wn }` with `wm = 4`, `wn = if (D == 256) 2 else 1`. D=256 uses `threadgroup float s_xchg[4 * 2 * 2 * 8 * 32]` (16 KiB). No function constants; templates are fixed at instantiation (`attention_nax_impl<bfloat16_t, 64, 32, D, D, 4, 1, float>`, `attention_nax_dsplit_impl<bfloat16_t, 64, 32, 256, 4, 2, float>`, `attention_split_nax_impl<bfloat16_t, 32, D, WN, float>`, `sdpa_split_reduce_impl<bfloat16_t, D>`).
- Split pass 1 (`dispatchSplitSdpaNaxMetal`): grid `{ grid_x, HKV, B }`, `grid_x = blocks * ceilDiv(gqa_factor * SQ, 16)` (`splitSdpaNaxDims`; `std.math.mul` overflow is `InvalidShape`); TG `{ 32, wn, 1 }`; D=256 uses `threadgroup float s_xchg[2 * 8 * 32]`. `blocks` and `split_blocks` come from `mlx_sdpa_stock.planSplitNax`. A buffer barrier follows when `enc.recorder == null`. Pass 2: grid `{ SQ, HQ, B }`, TG `{ 32, 1, 1 }`; each lane handles `elem_per_thread = (D + BN - 1) / BN` elements, `BN = 32`. Chips: `metal_std = metal4_0`; `mlxNaxSdpaRoute` and `splitSdpaNaxRoute` need `supportsNax()`.
## Exactness
- Math mode: `qs_mlx_nax_sdpa.metal.unit` lists `modes = precise, fast, mlx_stock`, but `bundle` uses `types.resolveFromOrder(caller, order)`: the `MathOrder` decides (native `fast_lossless` compiles `fast`), and `mlx_abi` compiles `mlx_stock`. Softmax uses `fast::exp2` with running `max`/`sum` in float32; `BaseNAXFrag::row_reduce` reduces with `simd_shuffle_xor(1)` then `(8)`. D=256 `attention_nax_dsplit` writes the head-dim partial scores to threadgroup memory and sums them in fixed order `0 .. WN-1`. Split pass 1 stores `maxs[idx] = max_score[i] * M_LN2_F`; pass 2 adds `fast::exp(maxs[b] - max_score) * sums[b]`. No float atomics.
## Tests
- `src/gpu_tests/sdpa.zig`: `splitSdpaMlxNax` at D=64 and D=128 (causal and non-causal, GQA, ragged SK) against a CPU f64 reference, and the `ops.sdpa` `fast_lossless` decode and prefill bit-exact check against `MathOrder.mlx`.
- `src/gpu_tests/device_nax.zig`: `MathOrder.fast_lossless` NAX QMM/GEMM/SDPA repeat determinism and accuracy.
- `op_contract T1K: mlx_nax_sdpa route ticket enforces its kernel list and refuses unlisted pipelines with zero dispatches` in `src/op_contract_tests.zig`.
- The `DeviceInfo.skuTier` test in `src/tests.zig`, which checks that `mlx_nax_gemm`, `mlx_nax_qmm`, `mlx_nax_sdpa` and MLX SDPA 2-pass share one SKU tier.
- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.
## Limits
- `supportsFullNax(D)` / `supportsSplitNax(D)` accept only `D == 64 or D == 128 or D == 256`; other values return `UnsupportedOperation` at runtime. BF16 only. No mask beyond causal and sequence-remainder masking: each template is specialized with `has_mask=false, has_sinks=false, save_lse=false, has_window=false`. Runtime contracts: Q/K/V/O rank 4, `bfloat16`, `inner_unit` layout (`stride[3] == 1`, non-negative strides); `o` is write-only and may not alias `q`/`k`/`v`. `SQ`, `SK`, `B`, `HQ` and the causal offset must fit `i32`. Split scratch is row-contiguous float32 with at least `B * HQ * SQ * blocks * D` (`partials`) and `B * HQ * SQ * blocks` (`sums`, `maxs`) elements.
