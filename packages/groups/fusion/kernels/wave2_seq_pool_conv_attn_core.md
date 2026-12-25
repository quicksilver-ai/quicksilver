# wave2_seq_pool_conv_attn_core

`wave2_seq_pool_conv_attn_core.qkh.hpp` holds the `SeqPoolConvAttnCore` core and 12 hooks. The core has six modes, selected at compile time by the store hook's `kSeqOp` constant through `SeqPoolConvAttnDispatch<OpKind>`. The modes are the sequence operations of Qwen4 and DeepSeek-V4.1: depthwise causal Conv1D with SiLU and state carry, block mean-pool, 2x pair mean compression, 2x gated KV compression with RMSNorm, a GQA masked scaled dot-product attention, and a chunked MLA attention (dense causal, top-K sparse, or ratio-2 compressed). Each mode is one graph in Wave 2B family 6.

## Graph

Graph `wave2_gdn_causal_conv1d_silu` (`packages/groups/fusion/src/wave2b_graphs.zig`):

```mermaid
flowchart LR
  subgraph G["graph wave2_gdn_causal_conv1d_silu"]
    qkv["qkv_in buffer<br/>bf16 [s_len, conv_dim]"]
    prev["prev_state buffer<br/>bf16 [k_conv - 1, conv_dim]"]
    w["conv_w buffer<br/>bf16 [conv_dim, k_conv]"]
    in["in slot<br/>Wave2GdnCausalConvLoadF32"]
    core["SeqPoolConvAttnCore<br/>kSeqOp = 0, 128 threads"]
    st["store slot<br/>Wave2GdnCausalConvTeeStoreBf16"]
    co["conv_out buffer<br/>bf16 [s_len, conv_dim]"]
    ns["next_state buffer<br/>bf16 [k_conv - 1, conv_dim]"]
    qkv --> in
    prev --> in
    w --> in
    in --> core
    core --> st
    st --> co
    st --> ns
  end
```

Graph `wave2_q4_masked_sdpa_bf16` (`packages/groups/fusion/src/wave2b_graphs.zig`):

```mermaid
flowchart LR
  subgraph G2["graph wave2_q4_masked_sdpa_bf16"]
    q["q_buf buffer<br/>bf16 [hq, sq, d_head]"]
    k["k_buf buffer<br/>bf16 [hkv, sk, d_head]"]
    v["v_buf buffer<br/>bf16 [hkv, sk, d_head]"]
    m["mask_buf buffer<br/>u8 [sq, sk]"]
    in2["in slot<br/>Wave2MaskedSdpaLoadF32"]
    core2["SeqPoolConvAttnCore<br/>kSeqOp = 4, 32 threads"]
    st2["store slot<br/>Wave2MaskedSdpaStoreBf16"]
    out["out_buf buffer<br/>bf16 [hq, sq, d_head]"]
    q --> in2
    k --> in2
    v --> in2
    m --> in2
    in2 --> core2
    core2 --> st2
    st2 --> out
  end
```

The masked SDPA loader picks the buffer by `coord.warp_idx`: 0 = Q, 1 = mask, 2 = K, 3 = V. The chunked MLA loader uses the same convention: 0 = `q_absorb`, 1 = `q_pe`, 2 = `src_kv`, 3 = `src_pe`, 4 = `raw_kv`, 5 = `raw_pe`.

| Mode (`kSeqOp`) | Graph | In hook | Store hook |
|---|---|---|---|
| 0 | `wave2_gdn_causal_conv1d_silu` | `Wave2GdnCausalConvLoadF32` | `Wave2GdnCausalConvTeeStoreBf16` |
| 1 | `wave2_qsa_mean_pool` | `Wave2SeqRowLoadF32` | `Wave2QsaMeanPoolStoreBf16` |
| 2 | `wave2_ds41_compress2x_mean` | `Wave2SeqRowLoadF32` | `Wave2Compress2xMeanStoreBf16` |
| 3 | `wave2_ds41_compress2x_kv` | `Wave2Compress2xKvLoadF32` | `Wave2Compress2xKvTeeStoreBf16` |
| 4 | `wave2_q4_masked_sdpa_bf16` | `Wave2MaskedSdpaLoadF32` | `Wave2MaskedSdpaStoreBf16` |
| 5 | `wave2_ds41_chunked_mla_attn` | `Wave2ChunkedMlaLoadF32` | `Wave2ChunkedMlaStoreBf16` |

## Inputs and outputs

All buffers are BF16 except `mask_buf` (u8) and `topk_ids` (int32).

| Graph | Reads | Writes | Scalars |
|---|---|---|---|
| `wave2_gdn_causal_conv1d_silu` | `qkv_in` `[s_len, conv_dim]`, `prev_state` `[k_conv - 1, conv_dim]` (only when `has_prev`), `conv_w` `[conv_dim, k_conv]` | `conv_out` `[s_len, conv_dim]`, `next_state` `[k_conv - 1, conv_dim]` | `s_len`, `conv_dim`, `k_conv`, `has_prev` |
| `wave2_qsa_mean_pool` | `raw_in` `[kv_len, d_idx]` | `pool_out` `[nb, d_idx]` | `kv_len`, `blk_size`, `d_idx`, `b_start`, `nb` |
| `wave2_ds41_compress2x_mean` | `raw_in` `[2 * g_end, dim]` | `comp_out` `[g_end, dim]` | `g_start`, `g_end`, `dim` |
| `wave2_ds41_compress2x_kv` | `raw_kv` `[2 * g_end, kvr]`, `raw_gate` same (only when `has_gate`), `raw_pe` `[2 * g_end, dr]`, `comp_norm` `[kvr]` | `comp_kv` `[g_end, kvr]`, `comp_pe` `[g_end, dr]` | `g_start`, `g_end`, `kvr`, `dr`, `has_gate`, `eps` |
| `wave2_q4_masked_sdpa_bf16` | `q_buf` `[hq, sq, d_head]`, `k_buf`, `v_buf` `[hkv, sk, d_head]`, `mask_buf` `[sq, sk]` | `out_buf` `[hq, sq, d_head]` | `hq`, `hkv`, `sq`, `sk`, `d_head`, `scale` |
| `wave2_ds41_chunked_mla_attn` | `q_absorb` `[row_off + l_b, h_cnt, kvr]`, `q_pe` `[row_off + l_b, h_cnt, dr]`, `src_kv` `[kv_len, kvr]`, `src_pe` `[kv_len, dr]`, `raw_kv`, `raw_pe` `[need_raw_rows, ...]`, `topk_ids` `[l_b, ktop]` (only when `use_topk`) | `o_lat` `[row_off + l_b, h_cnt, kvr]` | `n_heads`, `l_b`, `row_off`, `pos_off`, `kv_len`, `kvr`, `dr`, `ktop`, `use_topk`, `ratio`, `scale` |

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A loader hook `static float apply(ctx)`. The core sets `coord.warp_idx` as a buffer selector in modes 0, 3, 4 and 5. | Nodes and graphs: `packages/groups/fusion/src/wave2b_graphs.zig` (family 6, `ALL_WAVE2B_GRAPHS`). Build matrices: `packages/groups/fusion/src/graphs.zig`. Header list: `packages/groups/fusion/units.zig`. |
| `store` | An epilogue hook `static qs_bf16 apply(float v, ctx)` and enum constant `kSeqOp` (0..5). `tee_store` nodes write two buffers. | Same files. CPU reference: `cpu_ref` in `packages/groups/fusion/src/wave2b_ops.zig`. |

## Dispatch

| Mode | Grid | Threadgroup | smem | Encoder in `wave2b_ops.zig` |
|---|---|---|---|---|
| 0 conv1d | `(ceil(conv_dim / 128), max(s_len, k_conv - 1), 1)` | `(128, 1, 1)` | 0 | `encodeGdnCausalConv1dSilu` |
| 1 mean pool | `(ceil((nb - b_start) * d_idx / 256), 1, 1)` | `(256, 1, 1)` | 0 | `encodeQsaMeanPool` |
| 2 compress mean | `(ceil((g_end - g_start) * dim / 256), 1, 1)` | `(256, 1, 1)` | 0 | `encodeDs41Compress2xMean` |
| 3 compress kv | `(g_end - g_start, 1, 1)` | `(32, 1, 1)` | 0 | `encodeDs41Compress2xKv` |
| 4 masked SDPA | `(sq, hq, 1)` | `(32, 1, 1)` | 0 | `encodeQ4MaskedSdpaBf16` |
| 5 chunked MLA | `(l_b, h_cnt, 1)` | `(32, 1, 1)` | 0 | `encodeDs41ChunkedMlaAttn` |

- Mode 0: `c = blockIdx.x * 128 + tid`, `t = blockIdx.y`. Threads with `t < s_len` compute the conv and store SiLU; threads with `t < k_conv - 1` also copy `qkv_in[s_len + t]` to `next_state[t]`.
- Mode 4: one 32-lane warp per (query position, query head); `d_per_lane = d_head / 32` elements per lane, up to 8.
- Mode 5: one 32-lane warp per (token in chunk, head). `kvr_per_lane = ceil(kvr / 32)` (at most 16) and `dr_per_lane = ceil(dr / 32)` (at most 4) elements are held in per-lane registers. Each lane's `attend_pair` loop walks the keys in order.
- No template argument or function constant beyond `StoreNode::kSeqOp`. Uses `QS_METAL_MIN_ATTRS`; matrix tag `qwen4`, order `fast_lossless`, Metal only. The GPU tests call `requireNax`.

## Exactness

- Math mode: `mlx_safe` (`qwen4` tag, `math_mode.groupMathMode` in `src/backend/math_mode.zig`).
- Mode 0: accumulates `acc = qs_fma(x, w, acc)` over `k = 0..k_conv-1` (state first, then input), then `qs_silu_precise_f32(acc)`; store rounds once with `qs_f32_to_bf16_rne`.
- Modes 1, 2: f32 sum in index order, divide by count (`sum / cnt`), `0.5f * (v0 + v1)` for mode 2; store rounds with RNE.
- Mode 3: gate `w0 = 1 / (1 + exp(g1 - g0))` (`qs_exp_f32`), `w1 = 1 - w0`, `v = w0 * kv0 + w1 * kv1`; ungated `w0 = 0.5`. RMSNorm uses `qs_fma(v, v, sq)`, `qs_simd32_sum_precise`, `qs_rsqrt_precise(sq / kvr + eps)`, multiply by `comp_norm`, then RNE. `comp_pe` is the mean of the two PE rows, rounded.
- Mode 4: skip key when the mask byte is 0; dot with `qs_fma`, `qs_simd32_sum_precise(dot) * scale`; online softmax update with `qs_max_f32`, `qs_exp_precise_f32`, `e1 = 0` before the first key; output `o * inv_l`, rounded RNE.
- Mode 5: same online softmax with `dense` keys `k < k_end` where `k_end = min(pos + 1, kv_len)` (ratio 1) or `min((pos + 1) / 2, kv_len)` (ratio 2); top-K mode reads `topk_ids[r * ktop + bi]`, skips negative ids and ids `>= kv_len`; ratio 2 adds one raw key at `q_pos` when `q_pos` is even. Uses `qs_exp_f32` and `qs_simd32_sum_precise`; output rounded RNE.
- Tests in `fusion_wave2b.zig` (against the CPU reference in `cpu_ref`): `conv_out` (prefill and decode) allows 1 BF16 ULP (`expectUlp(..., 1)`); `next_state`, pool output, compress-mean output, gated `comp_pe`, and ungated `comp_kv`/`comp_pe` are bit-exact (`expectEqual`); gated `comp_kv`, masked SDPA, and chunked MLA allow 1 BF16 ULP.

## Tests

- `gpu: wave2 family6 SeqPoolConvAttnCore parity (6 KGDAG graphs)` in `src/gpu_tests/fusion_wave2b.zig` (items 16..21).
- `gpu: wave2b families 4-7 fail-closed InvalidShape probes (PROBE-A, PROBE-B, all kernel family limits)` in `src/gpu_tests/fusion_wave2b.zig`.
- `wave2b_ops: fail-closed InvalidShape validation across Families 4-7 (PROBE-A, PROBE-B, all kernel limits)` in `packages/groups/fusion/src/wave2b_ops.zig`.

## Limits

- `validate` in `packages/groups/fusion/src/wave2b_ops.zig` refuses: `k_conv` outside `[2, 8]`; in mean pool `nb <= b_start` or `(nb - 1) * blk_size >= kv_len`; in compress `g_end <= g_start`; in masked SDPA `d_head` not a multiple of 32 or outside `[32, 256]`, `hq < hkv` or `hq % hkv != 0`; in chunked MLA `kvr > 512`, `dr > 128`, `ratio` not 1 or 2, `ktop == 0` with `use_topk`.
- Mask bytes other than 0 count as active. A fully masked row in masked SDPA gives `o * 0 = 0` with `l = 0` (`inv_l = 0`).
- Modes 4 and 5 read `mask_buf`/`qk` at `head_idx = hk = hq / gqa` for the KV heads; KV head mapping is `hq / (hq / hkv)`.
- Mode 5 skips `topk_ids` entries `< 0` or `>= kv_len`; `topk_ids` is only bound when `use_topk` is true.
- No runtime path calls these graphs today; only the GPU tests do.
