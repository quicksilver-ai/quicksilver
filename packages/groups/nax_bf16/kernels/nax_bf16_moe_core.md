# nax_bf16_moe_core.qkh.hpp

A standard BF16 grouped-GEMM core for mixture-of-experts layers on Apple Metal 4.0 NAX matrix units. Each expert owns a slice of a sorted token list given by CSR offsets and token indices; the core gathers those activation rows into threadgroup memory, multiplies them by the expert's weights, and hands the fp32 accumulators to a store hook. The file also holds the weighted scatter-add store hook used when outputs are summed into the original token order.

## Graph

Built from the KGDAG (`packages/groups/nax_bf16/src/graphs.zig`). All nine `nax_bf16_moe_*` graphs have math order `fast_lossless` and tag `nax_bf16` in `PHASE1_AOT_MATRIX`, which gives math mode `fast`.

Example graph: `nax_bf16_moe_q4_g64_scatter_f32` (MLX affine Q4_G64 weights, weighted f32 scatter-add store).

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_moe_q4_g64_scatter_f32"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>NaxBf16ActLoader<br/>(declares x_in; make_tensor unused)"]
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
  x["x_in bf16 [tokens, K]"] --> act
  wq["w_q u32, w_scales bf16, w_biases bf16"] --> w
  sc["scatter_indices u32, route_weights f32"] --> st
  st --> y["y_out f32 [num_tokens, N]"]
```

The core takes the routing buffers from its own contract (`expert_offsets`, `token_indices`). It reads `b.qs__op_x_in` itself and gathers its rows by `token_indices`. `x_in` is the buffer that the `act` node (`NaxBf16ActLoader`) declares, so the `act` slot supplies the activation buffer; only `NaxBf16ActLoader::make_tensor` is unused by this core. Swap the weight loader or the store hook; all nine MoE graphs are listed in `packages/groups/nax_bf16/src/graphs.zig` and in `SUPPORTED_COMPOSITIONS` in `packages/groups/nax_bf16/src/dispatch.zig`.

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
| `act` | `NaxBf16ActLoader`, which declares `x_in`; the core reads `b.qs__op_x_in` directly and does not call `make_tensor` | Same file |
| `k_fold`, `act_prepass` | Unused; graphs pass `null` | Same file |

## Dispatch

- Grid: `planMoeDispatch` returns `.{ ceilDivPos(n, sel.tile.bn), ceilDivPos(total_assignments, sel.tile.bm), num_experts }`. `moeLaunchGeometry` in `packages/groups/nax_bf16/src/root.zig` returns `(ceilDiv(n, tile.bn), max_m_tiles_per_expert, num_experts)` with the caller's tile count. All graphs use `BN = 64, BM = 32, BK = 32, NSG = 4, WM = 2, WN = 2, swz = 0`; a `comptime` block in `packages/groups/nax_bf16/src/dispatch.zig` fails the build if `SUPPORTED_COMPOSITIONS` drifts from `bm == 32`, `bn == 64`, `bk == 32`, `nsg == 4` for MoE entries.
- Threadgroup: `planMoeDispatch` returns `tg = .{ SIMD_WIDTH, sel.tile.nsg, 1 }`, that is `(32, 4, 1)`, 128 threads.
- Threadgroup memory: `NaxBf16MoeCore::smem_bytes<Binding>()` is `(2 * BM * (BK + 8) * 2 + 15) & ~15` = 5,120 bytes for direct weights, plus `2 * BN * tgp_stride(BK) * 2` for TGP-staged weights, 15,360 bytes for `tgp_stride(32) = 40`. The core has `QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, ...)` (compile time).
- Template arguments: `Tile` fields for the graph; no function constants.
- Chips: Apple GPU with Metal 4.0 NAX matrix units; `METAL_ONLY_BACKEND`; `encodeMoe` and `compileAndValidatePipeline` return `error.UnsupportedOperation` when `dev.vt.kind != .metal or !dev.info.supportsNax()`.
- Zig dispatch: `planMoeDispatch`, `encodeMoe`, `compileAndValidatePipeline` in `packages/groups/nax_bf16/src/dispatch.zig`; `moeLaunchGeometry` in `packages/groups/nax_bf16/src/root.zig`. Generated entries are `qs_fus__nax_bf16_moe_*`.

## Exactness

- Math mode: the `nax_bf16` tag has no override, so `fast_lossless` maps to `fast`.
- Accumulation is fp32 in the NAX cooperative tensor. The plain store rounds once to BF16 with `qs_f32_to_nbf16`; `NaxBf16MoeWeightedScatterStore` multiplies by the route weight and adds with `atomic_fetch_add_explicit(..., memory_order_relaxed)` on f32.
- The scatter-add order is not fixed across threads, so results can differ in the last fp32 bits when several assignments of one token run concurrently. The skewed MoE section of `gpu: nax_bf16 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, narrow, and skewed MoE` uses one token per assignment for its 0-ULP scatter check. The zero-overhead proofs `metal4-air-nax-bf16-moe-q4-g64`, `metal4-air-nax-bf16-moe-mxfp4` and `metal4-air-nax-bf16-moe-nt-scatter` require generated and hand-written AIR to be equal.

## Tests

All in `src/gpu_tests/fusion_nax_bf16.zig`.
- `nax_bf16: MoE grouped-GEMM and weighted scatter-add GPU parity across empty, partial, and multi-tile experts`: runs seven of the nine MoE graphs (`moe_nt`, `moe_nt_scatter`, `moe_q4_g64`, `moe_q4_g64_scatter`, `moe_fp8_b128`, `moe_mxfp4`, `moe_mxfp4_scatter`). Grouped and scatter outputs must be within `0.015 * |ref| + 0.08` of f64 references. Only `moe_nt` is run twice and checked bit-identical.
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs`: compiles all nine MoE PSOs and checks their static threadgroup memory (5,120 bytes direct, 15,360 TGP-staged). Through `encodeMoe` it runs `moe_mxfp4` grouped and with the scatter store, both within `0.015 * |ref| + 0.08` of f64 references.
- `gpu: nax_bf16 zero-copy split mxfp4 (u8 & u32 nibbles) 0-ULP bit-exact parity vs interleaved across dense, narrow, and skewed MoE`, skewed MoE part: runs `moe_mxfp4_split` (u8 and u32 nibbles) and `moe_mxfp4_split_scatter` (u32) and requires them to equal `moe_mxfp4` and `moe_mxfp4_scatter` bit for bit. It uses one token per assignment, so the scatter adds do not race.

## Limits

- Compile-time assertions in `NaxBf16MoeCore::run` (`QS_STATIC_ASSERT`): `BM == 32u && BK == 32u && NT == 128u`, `TRANSPOSE_B`, identity `k_fold`, `WM * WN == NSG`, `(BM % WM) == 0u && (BN % WN) == 0u`, `smem_bytes<Binding>() <= 16384u`, and on the TGP-staged path `SMB_STRIDE >= BK`.
- `planMoeDispatch` (runtime) returns `error.InvalidShape` when `num_experts == 0 or total_assignments == 0 or n == 0 or k == 0`, and when `(k % sel.tile.k_quantum) != 0`. That check runs for every MoE graph, direct included; the `SUPPORTED_COMPOSITIONS` `k_quantum` is 1 for the dense BF16 NT graphs, 64 for Q4_G64 and 32 for FP8-Block128, MXFP4 and split MXFP4.
- The kernel (runtime) returns early if `num_experts <= 0 || total_assignments <= 0 || N <= 0 || K <= 0`, and on the TGP-staged path if `(K % (int)WeightLoader::k_quantum) != 0` (64 for `MlxAffineQ4G64WeightLoader`, 32 for the FP8-Block128 and MXFP4 loaders). The direct path has no `K` check in the kernel.
- A threadgroup returns early when `expert >= num_experts || n0_local >= N` or `m_tile_off >= expert_rows`, so an empty expert inside a valid launch exits its threadgroups. Columns of `A` past `K` are staged as zero; rows past `tile_m_len` and columns past `N` are masked at the store.
- Metal 4.0 only.
