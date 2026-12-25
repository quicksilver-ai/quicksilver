# wave2_row_norm_quant_core

`wave2_row_norm_quant_core.qkh.hpp` holds the `RowNormQuantCore` core and 18 hooks. The core has nine modes, selected at compile time by the store hook's `kRowOp` constant through `RowNormQuantDispatch<OpKind>`. Each mode is one row-reduction operation: per-head RMSNorm, per-stream group RMSNorm, orthonormal FWHT-256 rotation, per-group-32 or per-group-256 INT8 activation quantization, a mean across streams, a Q/gate split, a GDN Q/K/V split with normalization, and a PLE gate plus RMSNorm. Wave 2A family 3 uses it for 7 Qwen4 and DeepSeek-V4.1 graphs and Wave 2B family 4B for 5 more.

The `store_t` type is the store hook; the core reads `StoreNode::kRowOp` and dispatches to the matching `RowNormQuantDispatch` specialisation. Unused modes compile to nothing in a graph.

## Graph

Graph `wave2_qsa_split_q_gate_norm` (`packages/groups/fusion/src/wave2b_graphs.zig`), a dual load and split of a projection:

```mermaid
flowchart LR
  subgraph G["graph wave2_qsa_split_q_gate_norm"]
    qp["q_proj buffer<br/>bf16 [s_len, hq, 2 * d_head]"]
    qn["q_norm buffer<br/>bf16 [d_head]"]
    in["in slot<br/>Wave2QsaSplitQGateLoadF32"]
    core["RowNormQuantCore<br/>kRowOp = 6, 32 threads"]
    st["store slot<br/>Wave2QsaSplitQGateTeeStoreBf16"]
    qb["q_bhsd buffer<br/>bf16 [hq, s_len, d_head]"]
    go["gate_out buffer<br/>bf16 [s_len, hq, d_head]"]
    qp --> in
    in --> core
    qn --> st
    core --> st
    st --> qb
    st --> go
  end
```

Graph `wave2_head_rmsnorm_bhsd` (`packages/groups/fusion/src/wave2_graphs.zig`), the plain norm form:

```mermaid
flowchart LR
  subgraph G2["graph wave2_head_rmsnorm_bhsd"]
    src["src_buf buffer<br/>bf16 [n_heads, s_len, d_head]"]
    nw["norm_w buffer<br/>bf16 [d_head]"]
    in2["in slot<br/>Wave2HeadBhsdLoadF32 + Wave2HeadRmsNormStoreBf16"]
    core2["RowNormQuantCore<br/>kRowOp = 0, 32 threads"]
    dst["dst_buf buffer<br/>bf16 [n_heads, s_len, d_head]"]
    src --> in2
    in2 --> core2
    core2 --> dst
    nw --> in2
  end
```

Nodes hold the prologue chain inside the `in` slot: the graph's `in` node is the last hook in the chain, and its `prologue` field points to the loader. `Wave2Row2DLoadF32` is the base loader for the row-2D graphs; `Wave2HeadBhsdLoadF32`, `Wave2HcStreamLoadF32`, `Wave2HcDynamicMixLoadF32` are the other loaders.

Hooks in this file and the modes they serve:

| Mode (`kRowOp`) | Store hook | Input hook(s) | Graphs |
|---|---|---|---|
| 0 | `Wave2HeadRmsNormStoreBf16`, `Wave2QsaSplitIdxQkTeeStoreBf16` | `Wave2HeadBhsdLoadF32`, `Wave2QsaSplitIdxQkLoadF32` | `wave2_head_rmsnorm_bhsd`, `wave2_qsa_split_idx_qk` |
| 1 | `Wave2HcGroupNormStoreBf16` | `Wave2HcStreamLoadF32` | `wave2_hc_group_norm_bf16` |
| 2 | `Wave2Row2DStoreBf16` | `Wave2SplitmixRowSignHook` over `Wave2Row2DLoadF32`, `Wave2AttnGateRotLoadF32` | `wave2_h256_rotate_bf16`, `wave2_attn_gate_mul_h256_rot_bf16` |
| 3 | `Wave2QuantActFg32StoreI8` | `Wave2Row2DLoadF32` | `wave2_quant_act_fg32` |
| 4 | `Wave2QuantActB256fStoreI8` | `Wave2Row2DLoadF32` | `wave2_quant_act_b256f` |
| 5 | `Wave2RowFlatStoreBf16` | `Wave2HcStreamLoadF32`, `Wave2HcDynamicMixLoadF32` | `wave2_hc4_collapse_bf16`, `wave2_hc_dynamic_mix_bf16` |
| 6 | `Wave2QsaSplitQGateTeeStoreBf16` | `Wave2QsaSplitQGateLoadF32` | `wave2_qsa_split_q_gate_norm` |
| 7 | `Wave2GdnHfSplitTeeStoreBf16` | `Wave2GdnHfSplitLoadF32` | `wave2_gdn_hf_split_qk_norm_v` |
| 8 | `Wave2PleHfGateTeeStoreBf16` | `Wave2PleHfGateLoadF32` | `wave2_ple_hf_gate_norm` |

## Inputs and outputs

All tensors are BF16 except `x_q` (int8), `x_s` (f32) and scalar `eps` / `floor_s` (f32). Flat element counts come from the validators in `packages/groups/fusion/src/wave2_ops.zig` and `wave2b_ops.zig`.

| Mode | Reads | Writes | Scalar operands |
|---|---|---|---|
| 0 head RMSNorm | `src_buf` `[n_heads * s_len * d_head]`, `norm_w` `[d_head]` | `dst_buf` same shape | `dim0 = n_heads`, `dim1 = s_len`, `dim2 = d_head`, `eps` |
| 0 QSA idx split | `idx_qk` `[s_len, h_idx + 1, d_idx]`, `q_norm`, `k_norm` `[d_idx]` | `q_idx_bhsd` `[h_idx, s_len, d_idx]`, `k_idx_bhsd` `[s_len, d_idx]` | `dim0 = tot_h`, `dim1 = s_len`, `dim2 = d_idx`, `eps` |
| 1 group RMSNorm | `h_in` `[s_len, hc, hidden]`, `norm_w` `[hc, hidden]` | `n4_out` `[s_len, hc, hidden]` | `dim0 = hc`, `dim1 = s_len`, `dim2 = hidden`, `eps` |
| 2 FWHT-256 | `x_in` `[m_rows, k_dim]` (or `attn_out` `[h_cnt, m_rows, 256]` and `gate_in` `[m_rows, h_cnt * 256]`) | `x_rot_out` `[m_rows, k_dim]` | `dim0 = m_rows`, `dim1 = k_dim / 256` or `h_cnt`, `dim2 = k_dim`, `eps` |
| 3 group-32 quant | `x_in` `[m_rows, k_dim]` | `x_q` int8 `[m_rows, k_dim]`, `x_s` f32 `[m_rows, k_dim / 32]` | `dim0 = m_rows`, `dim1 = nb32`, `dim2 = k_dim`, `eps = floor_s` |
| 4 group-256 quant | `x_in` `[m_rows, k_dim]` | `x_q` int8 `[m_rows, k_dim]`, `x_s` f32 `[k_dim / 256, m_rows]` | `dim0 = m_rows`, `dim1 = nb256`, `dim2 = k_dim`, `eps = floor_s` |
| 5 stream mean | `h_in` `[s_len, hc, hidden]` (or `up_in`, `n4_in` both `[s_len, hc, hidden]`) | `dst_buf` `[s_len, hidden]` | `dim0 = hc`, `dim1 = s_len`, `dim2 = hidden`, `eps` |
| 6 Q/gate split | `q_proj` `[s_len, hq, 2 * d_head]`, `q_norm` `[d_head]` | `q_bhsd` `[hq, s_len, d_head]`, `gate_out` `[s_len, hq, d_head]` | `dim0 = hq`, `dim1 = s_len`, `dim2 = d_head`, `eps` |
| 7 GDN split | `conv_out` `[s_len, 2 * hk * dk + hv * dv]` | `q_out`, `k_out` `[s_len, hk, dk]`, `v_out` `[s_len, hv, dv]` | `s_len`, `hk`, `hv`, `dk`, `dv`, `eps` |
| 8 PLE gate | `key_raw`, `stream_in` `[s_len, hc, hidden]`, `val_in` `[s_len, hidden]`, `norm_key`, `norm_query`, `norm_conv` `[hc, hidden]` | `gv_out`, `gvn_out` `[s_len, hc, hidden]` | `dim0 = hc`, `dim1 = s_len`, `dim2 = hidden`, `eps` |

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A loader hook `static float apply(ctx)`, optionally chained behind prologue hooks (`hook_prologue`, `static float apply(float v, ctx)`). The base loader returns `float`; the store hook's `kRowOp` selects the core body. | Nodes and graphs: `packages/groups/fusion/src/wave2_graphs.zig` (family 3, `ALL_WAVE2_GRAPHS`) and `wave2b_graphs.zig` (family 4B). Build matrices: `packages/groups/fusion/src/graphs.zig`. Header list: `packages/groups/fusion/units.zig`. |
| `store` | An epilogue hook `static qs_bf16 apply(float v, ctx)` and enum constant `kRowOp` (0..8). `tee_store` nodes write two outputs. | Same files. CPU reference: `cpu_ref` in `wave2_ops.zig` and `wave2b_ops.zig`. |

## Dispatch

| Mode | Grid | Threadgroup | smem | Encoders in `wave2_ops.zig` / `wave2b_ops.zig` |
|---|---|---|---|---|
| 0 head RMSNorm | `(n_heads, s_len, 1)` | `(32, 1, 1)` | 0 | `encodeHeadRmsNormBhsd` |
| 0 QSA idx split | `(h_idx + 1, s_len, 1)` | `(32, 1, 1)` | 0 | `encodeQsaSplitIdxQk` |
| 1 group RMSNorm | `(hc, s_len, 1)` | `(256, 1, 1)` | 32 | `encodeHcGroupNormBf16` |
| 2 FWHT-256 | `(k_dim / 256, m_rows, 1)` | `(32, 1, 1)` | 0 | `encodeH256RotateBf16` |
| 2 attn gate | `(h_cnt, m_rows, 1)` | `(32, 1, 1)` | 0 | `encodeAttnGateMulH256RotBf16` |
| 3 group-32 quant | `(k_dim / 32, m_rows, 1)` | `(32, 1, 1)` | 0 | `encodeQuantActFg32` |
| 4 group-256 quant | `(k_dim / 256, m_rows, 1)` | `(32, 1, 1)` | 0 | `encodeQuantActB256f` |
| 5 stream mean | `(ceilDivPos(total, 256), 1, 1)`, `total = s_len * hidden` | `(256, 1, 1)` | 0 | `encodeHc4CollapseBf16`, `encodeHcDynamicMixBf16` |
| 6 Q/gate split | `(hq, s_len, 1)` | `(32, 1, 1)` | 0 | `encodeQsaSplitQGateNorm` |
| 7 GDN split | `(2 * hk + hv, s_len, 1)` | `(32, 1, 1)` | 0 | `encodeGdnHfSplitQkNormV` |
| 8 PLE gate | `(hc, s_len, 1)` | `(256, 1, 1)` | 96 | `encodePleHfGateNorm` |

- Mode 1 uses a two-level reduction: each 32-lane sub-group sums with `qs_simd32_sum_precise`, lane 0 writes `sg_sums[sg32]`, barrier, sub-group 0 sums the eight values and writes `irms` to `sg_sums[0]`, barrier.
- Mode 8 uses three 8-float shared arrays (`sh_a`, `sh_b`, `sh_c`, 32 bytes each) over four passes with `QS_BARRIER_TG()` between passes; thread 0 computes the gate.
- Mode 5 flattens `gid = blockIdx.x * 256 + tid` over `s_len * hidden`; it is used for both `hc` mean collapse and the `hc_dynamic_mix` loader, which returns `sigmoid(up_in) * n4_in`.
- No template argument or function constant beyond `StoreNode::kRowOp`. Uses `QS_METAL_MIN_ATTRS` (`QS_BARRIER_TG`, `QS_SHARED_PTR`). Matrix tag `qwen4`, order `fast_lossless`, Metal only; the GPU tests call `requireNax`.

## Exactness

- Math mode: `mlx_safe`. `pipelineMathMode` in `src/backend/math_mode.zig` takes it from `groupMathMode(.qwen4)`, which wins over the matrix math order `fast_lossless`.
- Reduction order: every reduction uses `qs_simd32_sum_precise` (fixed 32-lane butterfly) or `qs_simd32_max_precise`; the multi-warp modes add sub-group partials in fixed index order. `qs_rsqrt_precise`, `qs_sqrt_precise_f32`, `qs_exp_precise_f32`, `qs_sigmoid_precise_f32`, `qs_silu_precise_f32` from `qs_kernel.h`.
- Rounding to BF16 uses `qs_f32_to_bf16_rne` in every store hook. INT8 quantization uses `qs_round_rne_clamp_i8_turbonax` (`qs_wave2_store_quant_i8`); mode 3 divides by `max(amax / 127, eps)` with `qs_fwht::precise_div_f32` and writes the scale at `x_s[row * dim1 + blk]`; mode 4 uses `qs_fwht::block256_quant_scale(vals, eps, false)` and writes `x_s[blk * dim0 + row]`.
- Mode 2: `qs_fwht::fwht256_in_reg(v, lane)` after multiplying each element by `qs_fwht::splitmix64_sign(col_idx)` in the `Wave2SplitmixRowSignHook` graph. `Wave2AttnGateRotLoadF32` loads `attn_out` times `qs_sigmoid_precise_f32(gate_in)` instead.
- Mode 6: Q is normalized by `rsqrt(mean(q^2) + eps)` and multiplied by `q_norm`; the raw gate is rounded to BF16 with RNE.
- Mode 7: Q and K are normalized by `rsqrt(mean(v^2) + eps)` then scaled by `1 / dk` (Q) or `1 / sqrt(dk)` (K); V is copied rounded.
- Mode 8: gate is `sigmoid(sqrt(max(|dot|, 1e-6)) * sign(dot))` where `dot = sum(normed_key * normed_query) / sqrt(dim2)`; `gv = bf16(gate * val_in)`, `gvn = bf16(gv * irms(gv) * norm_conv)`.
- Tests: modes 0, 1, 2 FWHT-256, 3, 4, 5 `collapse`, 6, 7 are compared bit-exact (`expectEqual`) against the CPU reference in `fusion_wave2.zig` and `fusion_wave2b.zig`; mode 2 attn gate, mode 5 `dynamic_mix` and mode 8 PLE gate (`gv_out`, `gvn_out`) allow 1 BF16 ULP (`expectUlp`).

## Tests

- `gpu: wave2 family3 RowNormQuantCore norm/FWHT/quant/HC parity (7 KGDAG graphs, 7 legacy helpers)` in `src/gpu_tests/fusion_wave2.zig` (items 21..27).
- `gpu: wave2 family4 Split/Norm/RoPE/MLA-Pack parity (11 KGDAG graphs)` in `src/gpu_tests/fusion_wave2b.zig` (items 5..9).
- `gpu: wave2 families 1-3 fail-closed InvalidShape probes (MapCore, StridedLayoutCore, RowNormQuantCore)` in `src/gpu_tests/fusion_wave2.zig`.
- `gpu: wave2b families 4-7 fail-closed InvalidShape probes (PROBE-A, PROBE-B, all kernel family limits)` in `src/gpu_tests/fusion_wave2b.zig`.
- `wave2_ops: fail-closed InvalidShape validation across Families 1-3 (MapCore, StridedLayoutCore, RowNormQuantCore)` in `packages/groups/fusion/src/wave2_ops.zig`.
- `wave2b_ops: fail-closed InvalidShape validation across Families 4-7 (PROBE-A, PROBE-B, all kernel limits)` in `packages/groups/fusion/src/wave2b_ops.zig`.

## Limits

- Runtime checks in the `validate` functions of `wave2_ops.zig` and `wave2b_ops.zig`, called first by each encoder. Each returns `InvalidShape` for:
  - `headRmsNormBhsd`: `s_len == 0 or n_heads == 0 or d_head == 0 or !std.math.isFinite(eps) or eps < 0.0`. `hcGroupNormBf16`, `qsaSplitIdxQk`, `qsaSplitQGateNorm`, `gdnHfSplitQkNormV` and `pleHfGateNorm` use the same form over their own dims plus the `eps` test.
  - `h256RotateBf16`: `m_rows == 0 or k_dim == 0 or (k_dim % 256) != 0`. `attnGateMulH256RotBf16`: `h_cnt == 0 or m_rows == 0` (it uses `k_dim = h_cnt * 256`).
  - `quantActFg32`: `m_rows == 0 or k_dim == 0 or (k_dim % 32) != 0 or !std.math.isFinite(floor_s) or floor_s < 0.0`. `quantActB256f`: the same with `(k_dim % 256) != 0`.
  - `hc4CollapseBf16`, `hcDynamicMixBf16`: `s_len == 0 or hc == 0 or hidden == 0` (no `eps`).
  - Every validator then calls `checkTensor` on each tensor: the dtype must match, the layout must be `row_contiguous`, and the element count must be at least the formula. Products use the checked multiply helpers, so overflow is refused.
- Mode 0 QSA idx split reads `h_idx + 1` head slots from `idx_qk`: `Wave2QsaSplitIdxQkTeeStoreBf16` sends `head_idx < batch_idx - 1` to `q_idx_bhsd` and the last slot to `k_idx_bhsd`.
- Mode 7 returns early with `if (dk == 0u) return;` in the Q/K branch and `if (dv == 0u) return;` in the V branch; `gdnHfSplitQkNormV` refuses both at runtime.
- `Wave2RowFlatStoreBf16` writes `dst_buf[row_idx * row_len + col_idx]`; mode 5 uses `row_idx = s` and `row_len = hidden`.
- No runtime path calls these graphs today; only the GPU tests do.
