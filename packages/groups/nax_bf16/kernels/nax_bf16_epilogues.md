# nax_bf16_epilogues.qkh.hpp

Three swappable store hooks for the `store` slot of `NaxBf16MatmulCore` and `NaxBf16NarrowDecodeCore`: residual add, column bias add, and SiLU activation. Each takes the fp32 accumulators of a cooperative tile and writes BF16 output. They plug into any `nax_bf16` dense or narrow graph by naming the struct as the `store` node.

## Graph

Built from the KGDAG (`packages/groups/nax_bf16/src/graphs.zig`). The graphs that use these hooks have math order `fast_lossless` and tag `nax_bf16` in `PHASE1_AOT_MATRIX`, which gives math mode `fast`.

Example graph: `nax_bf16_gemm_nt_residual_bf16` in `packages/groups/nax_bf16/src/graphs.zig`, which puts `NaxBf16ResidualAddStore` in the `store` slot. The other two hooks fill the same slot: `NaxBf16BiasAddStore` in `nax_bf16_gemm_nt_bias_bf16` and `NaxBf16SiluStore` in `nax_bf16_gemm_q4_g64_silu_bf16` and `nax_bf16_narrow_q4_g64_silu_bf16`.

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_gemm_nt_residual_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>NaxBf16ActLoader"]
    w["weight slot<br/>Bf16DenseWeightLoader"]
    kf["k_fold slot<br/>(empty)"]
    core["NaxBf16MatmulCore<br/>NAX BF16"]
    st["store slot<br/>NaxBf16ResidualAddStore"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
  x["x_in bf16"] --> act
  wt["w_in bf16"] --> w
  res["residual bf16 [M, N]"] --> st
  st --> y["y_out bf16 [M, N]"]
```

Which cores take these hooks: `NaxBf16MatmulCore` and `NaxBf16NarrowDecodeCore`. No `nax_bf16_moe_*` graph uses them.

## Inputs and outputs

| Hook | Extra input | Output | Shape |
|---|---|---|---|
| `NaxBf16ResidualAddStore` | `residual` bfloat16 | `y_out` bfloat16 | `[M, N]` row-major, same strides as the tile; read and written by `(m0, n0)` tile offset. |
| `NaxBf16BiasAddStore` | `bias` bfloat16 | `y_out` bfloat16 | `bias [N]`, `y_out [M, N]` row-major. |
| `NaxBf16SiluStore` | none | `y_out` bfloat16 | `[M, N]` row-major. |

The input is the fp32 cooperative tensor `cT` in the store slot; the type pair is `f32 -> bf16`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `store` | `apply(v, ctx)` and `store_coop_tile<BM, BN, ALIGN_M, ALIGN_N>`; the header must be in `units.zig` | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.store` and the `node_nax_bf16_*_store` nodes) |

## Dispatch

- No own launch: these hooks run inside the core of the graph that selects them; grid, threadgroup and memory are the core's (see the core pages).
- The hooks have no template-only parameters beyond `BM`, `BN`, `ALIGN_M`, `ALIGN_N` passed by the core.
- Chips: Apple GPU with Metal 4.0 NAX matrix units, through the core's graph.
- Zig dispatch: the core is dispatched by `encode` in `packages/groups/nax_bf16/src/dispatch.zig`; the epilogue is chosen by `EpilogueKind` (`.residual_add`, `.bias_add`, `.silu`).

## Exactness

- Math mode: follows the `nax_bf16` graph tag (`fast_lossless` -> `fast`).
- `NaxBf16ResidualAddStore` and `NaxBf16BiasAddStore` add in fp32 (`cT[i] + float(residual)`) and round once to BF16 with `qs_f32_to_nbf16`. On a full tile the residual hook loads `residual` and stores `y_out` with cooperative tensors, and the bias hook stores `y_out` with a cooperative tensor; on an edge tile both write per element.
- `NaxBf16SiluStore` converts the fp32 accumulator to BF16 first (`qs_f32_to_nbf16`), then applies `qs_silu_mlx_bf16` (the MLX per-operation BF16 SiLU), giving `bf16(silu(bf16(acc)))`. A GPU test in `src/gpu_tests/fusion_nax_bf16.zig` checks the interior path against the edge path and MLX bit for bit.
- The zero-overhead proof `metal4-air-nax-bf16-q4-g64-residual` compares generated and hand-written AIR with this store hook.

## Tests

- `nax_bf16: swappable epilogues (residual, bias, silu) across dense NT and MLX Q4_G64 vs f64 reference` in `src/gpu_tests/fusion_nax_bf16.zig`.
- The test whose name ends in `NaxBf16SiluStore interior tile on unaligned shape matches edge tile and MLX bf16 silu bit-for-bit`, in the same file.
- `quickgroup-nax-bf16: cross-axis weight and epilogue graphs validate, derive exact ABI, and emit composed symbols` and `quickgroup-nax-bf16: launchGeometry and embedded kernel hygiene` in `packages/groups/nax_bf16/src/root.zig`.
- Zero-overhead proof `metal4-air-nax-bf16-q4-g64-residual` in `packages/groups/nax_bf16/air_proofs.zig`.

## Limits

- Each `store_coop_tile` takes the cooperative full-tile path when `ALIGN_M && ALIGN_N` (`if constexpr`, compile time) or when `m_len == (int)BM && n_len == (int)BN` (runtime). Otherwise it writes element by element under `row < m_len && col < n_len`. `M` is unused (`(void)M`).
- `NaxBf16ResidualAddStore` writes into `y_out` and reads `residual`; it does not write `residual` in place.
- `NaxBf16SiluStore` has no fused residual or bias input.
- No `nax_bf16_moe_*` graph uses them, though `NAX_BF16_MOE_SLOT_CONTRACTS.store` accepts `f32 -> bf16`.
