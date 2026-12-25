# qs_mlx_nax_sdpa.metal

Exact MLX-order BF16 scaled dot-product attention kernels for Metal 4.0 NAX, ported from Apple MLX `steel_attention_nax.h`, `steel/attn/nax.h` and `sdpa_vector.h`. The file provides the full self-attention kernels for head dimensions 64, 128 and 256 (`attention_nax` and the head-dim split `attention_nax_dsplit`), the split-KV pass-1 kernel for the same three head sizes, and the pass-2 reduction `sdpa_split_reduce`. It is used by `qs.mlx_nax_sdpa` and by the native `flashSdpaPrefillBf16` and SDPA routes.

## Graph

Stock MLX, kept as it is on purpose.

```mermaid
flowchart LR
  q["Q bf16 [B, H, qL, D]"] --> s["S = Q @ K^T<br/>NAXFrag MMA 16x32x16"]
  k["K bf16 [B, HKV, kL, D]"] --> s
  s --> sm["scale, masks, online softmax<br/>max / exp2 / sum"]
  sm --> pv["O = P @ V<br/>NAXFrag MMA"]
  v["V bf16 [B, HKV, kL, D]"] --> pv
  pv --> o["O bf16 [B, H, qL, D]"]
```

Split-KV form:

```mermaid
flowchart LR
  q["Q"] --> p1["attention_split_nax<br/>pass 1"]
  k["K"] --> p1
  v["V"] --> p1
  p1 --> part["partials, sums, maxs<br/>f32 scratch"]
  part --> p2["sdpa_split_reduce<br/>pass 2"]
  p2 --> o["O bf16"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `Q` | bfloat | `[B, H, qL, D]` | Stride D is 1; outer strides from `QsMlxAttnParams.Q_strides` |
| `K`, `V` | bfloat | `[B, HKV, kL, D]` | Stride D is 1; GQA by `H / HKV`; V is passed with head-dim slices for D=256 |
| `O` | bfloat | `[B, H, qL, D]` | Stride D is 1; split pass writes float32 partials `[B*H*qL, blocks, D]` |
| `sums`, `maxs` | float32 | `[B*H*qL, blocks]` | Split-KV scratch |
| `partials` | float32 | `[B*H*qL, blocks, D]` | Split-KV scratch |

`QsMlxAttnParams` holds `B, H, D, qL, kL, gqa_factor, scale, NQ, NK, NQ_aligned, NK_aligned, qL_rem, kL_rem, qL_off, align_Q, align_K, do_causal, split_blocks` and four 3-element stride arrays (168 bytes). `QsMlxSplitReduceParams` holds `blocks` and three out strides (32 bytes).

## Parts that can be swapped

Not built from the KGDAG yet, so there are no slots. The head dimension chooses the entry point in `src/mlx_nax_sdpa.zig` (`full_sdpa_nax_kernels`, `split_sdpa_nax_contract.kernels`).

## Dispatch

- Full attention: grid `(ceil(SQ/64), HQ, B)`, TG `(32, 4, 1)` for D=64 and D=128, `(32, 4, 2)` for D=256. D=256 uses `threadgroup float s_xchg[4 * 2 * 2 * 8 * 32]` (16 KiB).
- Split-KV pass 1: grid `(blocks * ceil(gqa*SQ / 16), HKV, B)`, TG `(32, wn, 1)` with `wn = 2` for D=256 and 1 otherwise; D=256 uses `threadgroup float s_xchg[2 * 8 * 32]`. Diagonal blocks are masked by `split_blocks` and `sb.blocks` from `mlx_sdpa_stock.planSplitNax`.
- Split-KV pass 2: grid `(SQ, HQ, B)`, TG 32 threads; each lane handles `ceil(D/32)` elements.
- Function constants: none (the templates are fixed at instantiation: `attention_nax_impl<bfloat16_t, 64, 32, D, BV, 4, 1, float>`, `attention_nax_dsplit_impl<bfloat16_t, 64, 32, 256, 4, 2, float>`, `attention_split_nax_impl<bfloat16_t, 32, D, WN, float>`, `sdpa_split_reduce_impl<bfloat16_t, D>`).
- Chips: Metal 4.0 NAX (`supportsNax()`).
- Zig dispatch: `fullSdpaMlxNaxWithOffset`, `fullSdpaMlxNax`, `splitSdpaMlxNax` in `src/mlx_nax_sdpa.zig`.

## Exactness

- Math mode: the primary mode declared in `qs_mlx_nax_sdpa.metal.unit` is `precise` (also `fast` and `mlx_stock`); `bundle` follows `resolveFromOrder`.
- Softmax uses `scale * log2(e)` scaling, `fast::exp2`, and running `max`/`sum` in float32; the reduction order across the fragment follows `BaseNAXFrag::row_reduce` with `simd_shuffle_xor(1)` then `(8)`.
- For D=256, `attention_nax_dsplit` writes all head-dim partial scores to threadgroup memory and sums them in fixed order `0..WN-1`, so the result is bit-equal to the single-simdgroup D=64/128 path. Split-KV pass 1 keeps `maxs` in log2 units (`* M_LN2_F`) and pass 2 recomputes `exp(maxs[b] - max_score) * sums[b]`.
- No float atomics.

## Tests

- `gpu: #667 quickgroup-nax splitSdpaMlxNax D=64 and D=128 (causal + non-causal, GQA, ragged SK) vs CPU f64` in `src/gpu_tests/sdpa.zig`.
- `#858 PR 3: DeviceInfo.skuTier unifies mlx_nax_gemm, mlx_nax_qmm, mlx_nax_sdpa, and mlx SDPA 2-pass` in `src/tests.zig`.
- `quickgroup-nax: all 65 static NAX entries, manifests, templates, and host bindings are single-owner` in `packages/groups/nax/test/conformance_tests.zig`.
- Full-attention parity against the stock steel attention paths is exercised through `fullSdpaMlxNax` in `src/gpu_tests/sdpa.zig` and `src/gpu_tests/device_nax.zig` (no single test title names only this file; not separately listed).

## Limits

- Head dimensions other than 64, 128 and 256 return `UnsupportedOperation`.
- BF16 only. No FlashAttention masks beyond causal and sequence-remainder masks; no sinks, window, or arbitrary additive mask (each template is specialized with `has_mask=false, has_sinks=false, save_lse=false, has_window=false`).
- Q/K/V/O need `inner_unit` layout (`stride[3] == 1`, non-negative strides). Split-KV requires 4D tensors and row-contiguous float32 scratch of at least `B*H*SQ*blocks*(D or 1)` elements.
- NAX only (`dev.info.supportsNax()`).
