# nax_bf16_moe_core.qkh.hpp

A Standard BF16 grouped-GEMM core for mixture-of-experts layers on Apple Metal 4.0 NAX matrix units. Each expert owns a slice of a sorted token list given by CSR offsets and token indices; the core gathers those activation rows into threadgroup memory, multiplies them by the expert's weights, and hands the fp32 accumulators to a store hook. The file also holds the weighted scatter-add store hook used when outputs are summed into the original token order.

## Graph

Example graph: `nax_bf16_moe_q4_g64_scatter_f32` in `packages/groups/nax_bf16/src/graphs.zig` (MLX affine Q4_G64 weights, weighted f32 scatter-add store).

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_moe_q4_g64_scatter_f32"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>NaxBf16ActLoader<br/>(unused by this core)"]
    w["weight slot<br/>MlxAffineQ4G64WeightLoader"]
    kf["k_fold slot<br/>(empty)"]
    core["NaxBf16MoeCore<br/>NAX BF16, BM 32, BN 64, BK 32"]
    st["store slot<br/>NaxBf16MoeWeightedScatterStore"]
    act -.-> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
  off["expert_offsets u32"] --> core
  tok["token_indices u32"] --> core
  x["x_in bf16 [tokens, K]"] --> core
  wq["w_q u32, w_scales bf16, w_biases bf16"] --> w
  sc["scatter_indices u32, route_weights f32"] --> st
  st --> y["y_out f32 [num_tokens, N]"]
```

The core takes the routing buffers from its own contract (`expert_offsets`, `token_indices`) and gathers `x_in` by `token_indices`, so the `act` slot is required by the node table but not read by this core. Swap the weight loader or the store hook; all nine MoE graphs are listed in `packages/groups/nax_bf16/src/graphs.zig` and in `SUPPORTED_COMPOSITIONS` in `packages/groups/nax_bf16/src/dispatch.zig`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `expert_offsets` | uint32 | `[num_experts + 1]` | Row-major CSR offsets into the sorted assignment list. |
| `token_indices` | uint32 | `[total_assignments]` | Row-major; token index for each sorted assignment row. |
| `x_in` | bfloat16 | `[num_tokens, K]` | Row-major; rows are gathered by `token_indices`. |
| `w_*` | per loader | per expert `[N, K]` | Stacked by expert (row offset `expert * N`); see the loader's page. |
| `scatter_indices` | uint32 | `[total_assignments]` | Scatter store only; destination token of each sorted row. |
| `route_weights` | float32 | `[total_assignments]` | Scatter store only; weight applied to each sorted row. |
| `y_out` (scatter) | float32 | `[num_tokens, N]` | Accumulated with atomic adds; starts at its input value. |
| `y_out` (none) | bfloat16 | `[total_assignments, N]` | Grouped output, one row per sorted assignment. |

`NaxBf16MoeParams` holds `num_experts`, `total_assignments`, `n_dim`, `k_dim` (u32, 16 bytes).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `weight` | A BF16 weight loader compatible with `BM = 32, BK = 32, NT = 128`; direct BF16 NT (`make_tensor`) or TGP-staged quantized (`k_quantum`, `tgp_stride`, `init`, `fetch`, `store_tgp`) | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MOE_SLOT_CONTRACTS.weight` and the loader nodes) |
| `store` | `store_coop_tile<BM, BN, ALIGN_M, ALIGN_N>(...)` from f32 accumulators, to BF16 rows or to f32 scatter-add | Same file (`NAX_BF16_MOE_SLOT_CONTRACTS.store`, `node_nax_bf16_moe_weighted_scatter_store`) |
| `act`, `k_fold`, `act_prepass` | Unused by this core; graphs pass the shared `NaxBf16ActLoader` and `null` | Same file |

## Dispatch

- Grid: `(ceil(N / BN), ceil(total_assignments / BM), num_experts)`, from `planMoeDispatch` or `moeLaunchGeometry`. All graphs use `BN = 64, BM = 32, BK = 32, NSG = 4, WM = 2, WN = 2, swz = 0`.
- Threadgroup: `NSG * 32 = 128` threads (4 simdgroups).
- Threadgroup memory: the gathered activation `smA` (2 buffers, stride `BK + 8` bfloat elements) is 5,120 bytes; TGP-staged weights add `2 * BN * tgp_stride(BK) * 2` bytes, total 15,360 bytes for `tgp_stride(32) = 40`, under the 16,384-byte cap.
- Template arguments: `Tile` fields for the graph; no function constants.
- Chips: Apple GPU with Metal 4.0 NAX matrix units; `METAL_ONLY_BACKEND`; dispatch refuses devices without NAX.
- Zig dispatch: `planMoeDispatch`, `encodeMoe`, `compileAndValidatePipeline` in `packages/groups/nax_bf16/src/dispatch.zig`; `moeLaunchGeometry` in `packages/groups/nax_bf16/src/root.zig`. Generated entries are `qs_fus__nax_bf16_moe_*`.

## Exactness

- Math mode: the `nax_bf16` tag has no override, so `fast_lossless` maps to `fast`.
- Accumulation is fp32 in the NAX cooperative tensor. The plain store converts to BF16 with hardware rounding; `NaxBf16MoeWeightedScatterStore` multiplies by the route weight and adds with `atomic_fetch_add_explicit(..., memory_order_relaxed)` on f32.
- The scatter-add order is not fixed across threads, so results can differ in the last fp32 bits when several assignments of one token run concurrently; the GPU test uses unique tokens per assignment for its 0-ULP scatter check. The zero-overhead proofs `metal4-air-nax-bf16-moe-q4-g64`, `metal4-air-nax-bf16-moe-mxfp4` and `metal4-air-nax-bf16-moe-nt-scatter` require generated and hand-written AIR to be equal.

## Tests

- `nax_bf16: MoE grouped-GEMM and weighted scatter-add GPU parity across empty, partial, and multi-tile experts` in `src/gpu_tests/fusion_nax_bf16.zig`.
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs` in the same file.
- `nax_bf16 dispatch: selectGraph covers all 31 supported compositions with exact kernel symbols and contracts`, `nax_bf16 dispatch: planDispatch and planMoeDispatch grid math edge cases and refusals` in `packages/groups/nax_bf16/src/dispatch.zig`.
- `quickgroup-nax-bf16: FP8-Block128, narrow BM=16 decode, and MoE grouped-GEMM graphs validate Metal-only with exact ABI` in `packages/groups/nax_bf16/src/root.zig`.
- Zero-overhead proofs in `packages/groups/nax_bf16/air_proofs.zig` listed above.

## Limits

- Compile-time assertions require `BM == 32`, `BK == 32`, `NT == 128`, `TRANSPOSE_B == true`, identity `k_fold`, and static threadgroup memory at most 16,384 bytes.
- `K` must be a multiple of 32 for the TGP-staged path; the direct path has no such check.
- Tiles past an expert's row count return early; rows past `K` or `N` are zeroed or masked.
- Empty experts and `total_assignments == 0` are refused by `planMoeDispatch` (invalid shape); an empty expert inside a valid launch exits its threadgroups.
- Metal 4.0 only.
