# nax_int8_moe_core.qkh.hpp

Grouped-GEMM core for routed experts in the Fast 8-bit tier, plus its weighted atomic scatter-add store. For each expert it gathers the assigned token rows, multiplies them by that expert's quantized weights and writes results either grouped by assignment or scattered back to token rows. It is used for Mixture-of-Experts layers in decode and prefill.

## Graph

The example is `graph_nax_int8_moe_hint4l_g16_scatter_f32` from `packages/groups/nax_int8/src/graphs.zig` (built by `makeNaxInt8MoeGraph`, tile 32x64x256, NSG 4).

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_hint4l_g16_scatter_f32"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>Int8DenseActLoader"]
    w["weight slot<br/>Hint4lG16TgpWeightLoader"]
    kf["k_fold slot<br/>B256fScaleFold"]
    core["NaxInt8MoeCore<br/>BM 32, BN 64, FG 256, NSG 4"]
    st["store slot<br/>NaxInt8MoeWeightedScatterStore"]
    act --> core
    pre -.-> core
    w --> core
    kf --> core
    core --> st
  end
  xq["x_q i8"] --> act
  wp["w_packed u8"] --> w
  ms["mscales u64"] --> w
  xs["x_s f32"] --> kf
  ws["w_s f32"] --> kf
  st --> yout["y_out f32"]
```

All MoE graphs use the same core through `makeNaxInt8MoeGraph`. The `store` slot is either `NaxStoreBf16` (grouped BF16 output) or `NaxInt8MoeWeightedScatterStore` (f32 weighted scatter-add); the weight and fold slots are the same nodes used by the dense graphs. `selectMoeGraph` in `dispatch.zig` lists the supported pairs.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `expert_offsets` | uint32 | `[num_experts + 1]` | CSR offsets: expert `e` owns sorted rows `[offsets[e], offsets[e+1])`. |
| `token_indices` | uint32 | `[total_assignments]` | Token row for each sorted row. |
| `x_q` | int8 | `[num_tokens, K]` | Row-major INT8 activations for all tokens. |
| `w_q` or packed blocks | int8 or packed | `[num_experts * N, K]` or format blocks | Experts stacked along rows; the staged loader indexes `expert * N + n0`. |
| `x_s` | float32 | `[K/FG, num_tokens]` | Block-major activation scales. |
| `w_s` | float32 | `[num_experts, K/FG, N]` | Block-major per-expert weight scales. |
| `y_out` | bfloat16 or float32 | `[total_assignments, N]` or `[num_tokens, N]` | Grouped BF16 rows, or f32 accumulated in place by the scatter store. |
| `scatter_indices` | uint32 | `[total_assignments]` | Scatter store only: destination token row. |
| `route_weights` | float32 | `[total_assignments]` | Scatter store only: router weight per sorted row. |

`Params` holds `num_experts`, `num_tokens`, `total_assignments`, `n_dim`, `k_dim` (u32), 20 bytes.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `act` | Direct int8 loader (`is_direct_tensor`, `x_q` pointer); the core gathers rows itself | `packages/groups/nax_int8/src/graphs.zig` (`makeNaxInt8MoeGraph`, `node_int8_dense_act_loader`) |
| `weight` | Direct (`data_ptr`) or TGP-staged (`stage_tgp`) loader with `k_quantum == FG` | Same file (`NAX_MATMUL_SLOT_CONTRACTS.weight`) |
| `k_fold` | `stage_moe_scales` and `fold_elem` when `uses_smem` is true | Same file (`NAX_MATMUL_SLOT_CONTRACTS.k_fold`) |
| `store` | `store_tile` called with the sorted row base and the expert row end | Same file (`NAX_MATMUL_SLOT_CONTRACTS.store`, `node_nax_int8_moe_weighted_scatter_store`) |

## Dispatch

- Grid: `planMoeDispatch` (dispatch.zig) sets `.{ tn, max_m_tiles, num_experts }` with `tn = ceil(n / bn)` and `max_m_tiles = ceil(total_assignments / bm)`; every MoE graph has `BM = 32`, `BN = 64`. The kernel reads `expert = QS_BLOCK_IDX_Z()`, `m_tile_off = QS_BLOCK_IDX_Y() * BM`, `n0_local = QS_BLOCK_IDX_X() * BN`.
- Threadgroup: `planMoeDispatch` sets `.{ nsg * 32, 1, 1 }`, 128 threads (4 simdgroups).
- Threadgroup memory (`NaxInt8MoeCore::smem_bytes`, each part rounded up to 16 bytes): scale staging `eff_sg_b * (BM + (uses_w_scales ? BN : 0)) * 4` when `uses_smem` (else 16), 1,536 bytes at `sg_b = 4`; plus tiles `2 * (BM + BN) * (tgp_bk + 16)`, where `tgp_bk` is the loader's `tgp_bk` for TGP-staged loaders and 32 for direct ones, 9,216 bytes at 32. Total 10,752 bytes. Compile-time check: `QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, ...)` in `NaxInt8MoeCore::run`.
- Function constants or template arguments: none; `FG` is 256 for most graphs and 32 for the MXFP4 graphs.
- Chips: Apple GPU with Metal 4.0 NAX (`METAL_ONLY_BACKEND`).
- Zig dispatch: `selectMoeGraph`, `planMoeDispatch` and `encodeMoe` in `packages/groups/nax_int8/src/dispatch.zig`.

## Exactness

- Math mode: `mlx_safe`.
- `stage_gathered_a` copies `x_q[token_indices[row_start + m_tile_off + r], :]` into `a_tg` for `r < tile_m_len` and writes zero for the other rows of the tile, with `tile_m_len = min(expert_rows - m_tile_off, BM)`. `stage_expert_w` stages zero for weight rows with `n_global >= expert_n_end` (`(expert + 1) * N`).
- Accumulation and fold are the same as the dense core: `matmul2d` int32 per `BK` step, accumulated over one `FG` block, folded into f32 with `KFold::fold_elem`.
- The core calls the store with `row_end` in the `M` position and `sorted_m0 = row_start + m_tile_off` as `m0`. `NaxStoreBf16` stores the full tile when `rows == BM && cols == BN`, else only elements with `m < row_end && n < N`.
- `NaxInt8MoeWeightedScatterStore` handles elements with `r < rows && c < cols`, multiplies by `route_weights[sorted_row]` and adds with `atomic_fetch_add_explicit(..., memory_order_relaxed)` at `y_out[scatter_indices[sorted_row] * N + n0 + c]`; on cooperative-tensor overflow it adds a quiet NaN. The source comment states that relaxed atomics across experts make cross-expert summation order nondeterministic and are valid under `.fast_lossless` only, not `.mlx` order; no code check enforces this.

## Tests

- `gpu: nax_int8 NaxInt8MoeCore grouped-GEMM and weighted scatter-add (all 8 MoE graphs) vs f64 reference` in `src/gpu_tests/fusion_nax_int8.zig`.
- `gpu: nax_int8 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, GEMV, and skewed MoE` in the same file.
- `gpu: nax_int8 typed runtime dispatch and live Metal PSO occupancy-floor gate (all 29 graphs)` in the same file.
- Zero-overhead proof `metal4-air-nax-int8-moe-b256f` in `packages/groups/nax_int8/air_proofs.zig`.
- `quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits` in `packages/groups/nax_int8/src/root.zig`.

## Limits

- Runtime returns in `NaxInt8MoeCore::run`, without writes: `if (num_experts <= 0 || num_tokens <= 0 || total_assignments <= 0 || N <= 0 || K <= 0) return;`, `if ((K % (int)FG) != 0) return;`, `if (expert >= num_experts || n0_local >= N) return;` and `if (m_tile_off >= expert_rows) return;` (`expert_rows = max(row_end - row_start, 0)`).
- `planMoeDispatch` returns `error.InvalidShape` for `num_experts == 0 or num_tokens == 0 or total_assignments == 0 or n == 0 or k == 0` and for `(k % sel.tile.k_quantum) != 0`.
- `selectMoeGraph` returns `error.UnsupportedComposition` for `weighted_scatter_f32` with `hint4m_g32_h256` and `hint8_h256`, and for `b256f_row`, `w8a16_b256f` and `gguf_q8_0` with either output.
- Compile-time `QS_STATIC_ASSERT`s in `NaxInt8MoeCore::run`: `ActLoader::is_direct_tensor && !ActLoader::uses_tgp_staging`; `(WeightLoader::is_direct_tensor != WeightLoader::uses_tgp_staging) && (WeightLoader::k_quantum == T::FG)`; `BK >= 32u && (BK % 16u) == 0u && (FG % BK) == 0u`; the 16,384-byte limit. The MXFP4 graphs use `FG = 32`, the others `FG = 256`.
- No FP16 path; grouped output is BF16 and scatter output is f32 only.
