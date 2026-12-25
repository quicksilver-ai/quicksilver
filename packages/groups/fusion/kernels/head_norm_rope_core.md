# head_norm_rope_core

This file holds two cores and their hooks. `HeadNormRopeCore` runs one simdgroup per `(token, head)` for head RMSNorm, RoPE, and a V pass-through, and writes through one of four store hooks (QKV split, KV split, unified KV, ring KV). `IdxQNormRopeCore` normalizes indexed Q heads with an intermediate BF16 round and partial RoPE over 64 dimensions, and writes through `TransposedHeadStore`.

## Graph

One real graph, `graph_drf05_qkv_norm_rope` (`packages/groups/fusion/src/graphs.zig`): `HeadNormRopeCore` with `.in = PackedHeadLoader` and `.store = QkvSplitStore`.

```mermaid
flowchart LR
  packed["packed_in buffer<br/>bf16 [B, seq, (hq+2hkv)*D]"] --> in["in slot<br/>PackedHeadLoader"]
  in --> core["HeadNormRopeCore<br/>1 simdgroup per (token, head)"]
  qn["q_norm, k_norm<br/>bf16 [D]"] --> core
  pos["pos_arr<br/>i32"] --> core
  p["hq, hkv, seq_len, head_dim,<br/>pos_is_array, trad, eps, log_theta"] --> core
  core --> store["store slot<br/>QkvSplitStore"]
  store --> q["q_out buffer<br/>bf16"]
  store --> k["k_out buffer<br/>bf16"]
  store --> v["v_out buffer<br/>bf16"]
```

Other graphs on the same core: `graph_drf06_kv_norm_rope_split` (`PackedHeadLoader` + `KvSplitStore`), `graph_drf06_kv_norm_rope_unified` (`PackedHeadLoader` + `KvUnifiedStore`), `graph_drf06_kv_norm_rope_ring` (`PackedHeadLoader` + `KvRingStore`), and `graph_att02_idx_q_norm_rope` (`IdxQNormRopeCore`; `.in = IdxQHeadLoader`, `.store = TransposedHeadStore`).

```mermaid
flowchart LR
  qk["qk_in buffer<br/>bf16"] --> in["in slot<br/>IdxQHeadLoader"]
  in --> core["IdxQNormRopeCore<br/>4 warps, D=128"]
  qn["q_norm<br/>bf16 [128]"] --> core
  pos["pos_arr<br/>i32"] --> core
  p["n_q, rope_dims, use_offset,<br/>offset, rope_theta, eps, qk_stride"] --> core
  core --> store["store slot<br/>TransposedHeadStore"]
  store --> out["idx_q_out buffer<br/>bf16 [4, n_q, 128]"]
```

## Inputs and outputs

| Graph | Buffer / scalar | Type | Shape | Layout |
|---|---|---|---|---|
| DRF-05/06 | `packed_in` | bf16 | `[batch][seq][(hq + 2 * hkv) * head_dim]` | packed per token |
| DRF-05/06 | `q_out` | bf16 | `[batch][hq][seq][D]` | split (DRF-05 only) |
| DRF-05/06 | `k_out`, `v_out` | bf16 | `[batch][hkv][seq][D]` | split |
| DRF-06 unified | `kv_out` | bf16 | `[2 * hkv][seq][D]` | heads in order k then v |
| DRF-06 ring | `kv_ring` | bf16 | `[2 * hkv][ring_cap][D]` | slot from `ring_meta[0] + row`, wrapped by `ring_meta[2]` |
| DRF-05/06 | `q_norm`, `k_norm` | bf16 | `[D]` | per-head weights |
| DRF-05/06 | `pos_arr` | i32 | `[seq]` (array mode) or `[batch]` (per-batch base + token) | |
| ATT-02 | `qk_in` | bf16 | rows of stride `qk_stride`, head `h` at offset `h * 128`, rank 1..4 | `[row_idx * qk_stride + head_idx * 128 + col_idx]` |
| ATT-02 | `idx_q_out` | bf16 | `[4, n_q, 128]` | `[head][row][col]` |
| ATT-02 | `q_norm` | bf16 | `[128]` | |
| ATT-02 | `pos_arr` | i32 | `[n_q]` when `use_offset == 0` | |
| ATT-02 | `n_q`, `rope_dims`, `use_offset`, `offset`, `rope_theta`, `eps`, `qk_stride` | u32 / i32 / f32 scalar | | |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` (HeadNormRopeCore) | a `source_loader` bf16 -> f32 reading the packed head; it needs `row_idx`, `col_idx`, `k_idx` (`seq_len`), `batch_idx`, `group_idx` (`hq`), `warp_idx` (`hkv`), `row_len` (`head_dim`), `head_idx` | `packages/groups/fusion/src/graphs.zig`: `node_packed_head_loader`, `PR1B_IN_SLOT_BF16` |
| `store` (HeadNormRopeCore) | a `hook_epilogue` f32 -> bf16 with compile-time constants `kKvOnly`, `kTradZeroOnly`, `kPosMode`, `kStaticHeadDim`, `kStaticHq`, `kStaticHkv` that pick the branch prefix | `packages/groups/fusion/src/graphs.zig`: `node_qkv_split_store`, `node_kv_split_store`, `node_kv_unified_store`, `node_kv_ring_store`, `PR1B_STORE_SLOT_BF16` |
| `in` (IdxQNormRopeCore) | a `source_loader` bf16 -> f32 reading `qk_in` and `qk_stride`, needing `row_idx`, `col_idx`, `head_idx` | `packages/groups/fusion/src/graphs.zig`: `node_idx_q_head_loader` |
| `store` (IdxQNormRopeCore) | a `hook_epilogue` f32 -> bf16 writing `idx_q_out` transposed, needing `row_idx`, `col_idx`, `k_idx` (`n_q`), `head_idx` | `packages/groups/fusion/src/graphs.zig`: `node_transposed_head_store` |

## Dispatch

- `HeadNormRopeCore` (DRF-05/06): threadgroup count `(1, seq_len, batch * (hq + 2 * hkv))`, threadgroup `(32, 1, 1)` (one simdgroup). Attributes `QS_METAL_ATTRS`, no threadgroup memory. Dispatched from `packages/groups/qwen4/src/candidates_pr1b.zig`: `launchDrf05` (`.{ 1, q_len, batch * nh }` with `nh = hq + 2 * hkv`), `launchDrf06Split` and `launchDrf06Unified` (`.{ 1, b_len, 2 * hkv }`). `graph_drf06_kv_norm_rope_ring` has no launcher in `candidates_pr1b.zig`; only the GPU test dispatches it.
- `IdxQNormRopeCore` (ATT-02): threadgroup count `(n_q, 1, 1)`, threadgroup `(128, 1, 1)`: four simdgroups, and warp `h = QS_HW_WARP_ID()` handles head `h`, 4 elements per lane. The core returns at runtime on `if (r >= n_q) return;`. Dispatched by `launchAtt02` in the same file; its runtime check `validateAtt02Shape` returns `error.InvalidShape` if `n_q <= 0 or rope_dims == 0 or rope_dims > 256 or (rope_dims & 1) != 0 or qk_stride == 0`.
- Graphs are `METAL_ONLY_BACKEND`, tagged `qwen4` in `DEVICE_SMOKE_GRAPHS_TAIL` and `PHASE1_AOT_MATRIX_TAIL`. No function constants; specialization comes from the store hook's `enum` constants.

## Exactness

- Compile mode `mlx_safe`; a `comptime` block in `candidates_pr1b.zig` raises `@compileError` if a generated PR 1b math mode is not `.mlx_safe`.
- `HeadNormRopeCore` sums `v * v` per row over the simdgroup with `qs_simd_sum_fast`, then `inv = qs_rsqrt_f32(ss / head_dim + eps)`. With `kStaticHeadDim` 128 or 256 it multiplies by `1.0f / 128.0f` or `1.0f / 256.0f` instead of dividing. Traditional (interleaved, `trad != 0`) pairs `(2i, 2i+1)` with frequency `exp(-log_theta * 2i / D)`; the default half-split pairs `(i, i + D/2)` with `exp(-log_theta * i / (D/2))`. All four stores set `kTradZeroOnly = 1`, so the condition `StoreNode::kTradZeroOnly || p.qs__op_trad == 0u` always takes the half-split branch.
- Q and K heads apply the norm weights (`q_norm` for Q, `k_norm` for K); V heads pass through with no norm and no RoPE (`gh >= hq + hkv`).
- Ring store writes at `qs_ring_dst_pos(ring_head, row_idx, ring_cap)` only when the slot is valid; `head_idx < hkv` is K, otherwise V with `head_idx - hkv`.
- `IdxQNormRopeCore`: RMS over 128 elements, then `inv_rms = qs_hw_precise_rsqrt_f32(ss * (1.0f / 128.0f) + p.qs__op_eps)`, then an explicit intermediate BF16 round of `(v * inv_rms) * q_norm` before RoPE. When `rope_dims == 64` it rotates `(v0, v1)` = `(lane, lane + 32)` with precise `exp2`, `log2`, `cos`, `sin`; other `rope_dims` skip the rotation. Position is `offset + r` when `use_offset`, else `pos_arr[r]`.

## Tests

- `src/gpu_tests/fusion.zig`: `gpu: quickgroup-fusion PR 1b class-A rows (DRF-04..07, ATT-02, ATT-04, EPI-01)` (sections 4-6: ATT-02 pos and offset modes, DRF-05 split, DRF-06 split/unified/ring, ring bounds and tombstone guards).
- `packages/groups/qwen4/src/tests_parity.zig`: `qwen4_fus: DRF-05 q4dflash2QkvNormRope`, `qwen4_fus: DRF-06 q4dflash2KvNormRopeRing`, `qwen4_fus: ATT-02 qsaPrepIdxQ` (bit-exact against the bespoke controls).

## Limits

- `HeadNormRopeCore` assumes one simdgroup per threadgroup (`qs_simd_sum_fast` over 32 lanes, lanes stride `i += 32u`). No code checks the threadgroup size.
- `launchDrf05`, `launchDrf06Split` and `launchDrf06Unified` call the runtime check `validateHeadNormRopeShape`, which returns `error.InvalidShape` if `batch <= 0 or seq_len <= 0 or (hq != 0 and hq != 16) or hkv != 2 or head_dim != 128`. The DRF-06 launchers pass `batch = 1` and `hq = 0`. The stores carry `kStaticHeadDim = 128` and `kStaticHkv = 2`.
- `KvRingStore` still reads `pos_arr` for the rotation position (the core computes `pos_i` before RoPE; with `kPosMode = 1` it uses `pos_arr[t]`), and it reads the ring head and capacity from `ring_meta[0]` and `ring_meta[2]`; both buffers must be bound for that graph.
- In `KvRingStore` the head index is `ctx.head_idx`, so the grid z covers `2 * hkv` (K and V); V heads pass through the same store without rotation.
- `IdxQNormRopeCore` handles `n_q` rows of 4 heads of width 128 only: the head width 128 is a constant in the core and hooks, and the head count follows from the `(128, 1, 1)` threadgroup that `launchAtt02` uses. No code checks either.
- Ring writes are dropped when `qs_ring_dst_pos` returns `valid = (pos >= 0 && pos < cap)` false, after one wrap `if (pos >= cap) pos -= cap;`.
