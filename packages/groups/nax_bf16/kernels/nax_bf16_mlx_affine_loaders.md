# nax_bf16_mlx_affine_loaders.qkh.hpp

Three swappable weight loaders for MLX affine quantized weights with group size 64 (`Q4_G64`, `Q8_G64`, `Q2_G64`) for the `weight` slot of `NaxBf16MatmulCore`, `NaxBf16NarrowDecodeCore` and `NaxBf16MoeCore`. Each reads packed 32-bit words and BF16 per-group scale and bias, dequantizes to BF16 into double-buffered padded threadgroup tiles (`stride = BK + 8`), and hands the tile to the NAX core.

## Graph

Built from the KGDAG (`packages/groups/nax_bf16/src/graphs.zig`). Every graph that uses these loaders has math order `fast_lossless` and tag `nax_bf16` in `PHASE1_AOT_MATRIX`, which gives math mode `fast`.

Example graph: `nax_bf16_gemm_q4_g64_residual_bf16`, with `MlxAffineQ4G64WeightLoader` in the `weight` slot. `MlxAffineQ8G64WeightLoader` and `MlxAffineQ2G64WeightLoader` fill the same slot in `graph_nax_bf16_gemm_q8_g64_bf16` and `graph_nax_bf16_gemm_q2_g64_bf16`. `MlxAffineQ4G64WeightLoader` also appears in narrow (`narrow_q4_g64_*`) and MoE (`moe_q4_g64_*`) graphs.

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_gemm_q4_g64_residual_bf16"]
    pre["act_prepass slot<br/>(empty)"]
    act["act slot<br/>NaxBf16ActLoader"]
    w["weight slot<br/>MlxAffineQ4G64WeightLoader"]
    kf["k_fold slot<br/>(empty)"]
    core["NaxBf16MatmulCore<br/>NAX BF16, BM 64, BN 64, BK 32"]
    st["store slot<br/>NaxBf16ResidualAddStore"]
    act --> core
    pre -.-> core
    w --> core
    kf -.-> core
    core --> st
  end
  x["x_in bf16 [M, K]"] --> act
  wq["w_q u32 [N, K/8]"] --> w
  ws["w_scales bf16 [N, K/64]"] --> w
  wb["w_biases bf16 [N, K/64]"] --> w
  res["residual bf16 [M, N]"] --> st
  st --> y["y_out bf16 [M, N]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `w_q` | uint32 | `[N, K / (32 / bits)]` | Packed LSB-first along K: 8 weights per word at 4 bits, 4 at 8 bits, 16 at 2 bits. |
| `w_scales` | bfloat16 | `[N, K / 64]` | One scale per 64-element group. |
| `w_biases` | bfloat16 | `[N, K / 64]` | One bias per 64-element group. |

Output is a BF16 tile. In MoE graphs the rows are stacked per expert (`[E, N, ...]`), and the core offsets the weight row by `expert * N`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `weight` | `is_direct_tensor = false`, `uses_tgp_staging = true`, `k_quantum = 64`, `tgp_stride(bk) = bk + 8`, `init<BM, BN, BK, NT>`, `fetch`, `store_tgp<BM, BN, BK, SMB_STRIDE, NT>` | `packages/groups/nax_bf16/src/graphs.zig` (`NAX_BF16_MATMUL_SLOT_CONTRACTS.weight`, `node_mlx_affine_q4_g64_weight_loader`, `node_mlx_affine_q8_g64_weight_loader`, `node_mlx_affine_q2_g64_weight_loader`) |

## Dispatch

- No own launch: the loader runs inside the core of the graph that selects it; grid, threadgroup and memory are the core's.
- Graph tile: `BM = 64, BN = 64, BK = 32, NSG = 4, WM = 2, WN = 2` dense, `BM = 16` narrow, `BM = 32` MoE.
- Threadgroup memory: the core's `smem_bytes<Binding>()` with `tgp_stride(32) = 40`; for `NaxBf16MatmulCore` that is `2 * BN * tgp_stride(FG) * 2` = 10,240 bytes.
- Chips: Apple GPU with Metal 4.0 NAX matrix units; `METAL_ONLY_BACKEND`.
- Zig dispatch: `WeightFormat.mlx_q4_g64`, `.mlx_q8_g64`, `.mlx_q2_g64` in `selectGraph`, `encode` and `encodeMoe` in `packages/groups/nax_bf16/src/dispatch.zig`; kernel symbols `qs_fus__nax_bf16_gemm_q4_g64_bf16`, `_q8_g64_`, `_q2_g64_` and the narrow and MoE variants.

## Exactness

- Math mode: `nax_bf16` tag with `fast_lossless`, so `fast`.
- `store_tgp` dequantizes with `metal::fma(q, ws, wb)` in `qs_affine_q4_u32_to_bf16_u4`, `qs_affine_q8_u32x2_to_bf16_u4` and `qs_affine_q2_u32_to_bf16_u4x2` (`packages/groups/common/include/qs_kernel.h`) and rounds once to BF16 with `vec<bfloat, 4>(...)`, that is `w_bf16 = bfloat(fma(float(q), float(scale), float(bias)))`.- The GPU test `nax_bf16: composable MLX affine Q4_G64, Q8_G64, Q2_G64 parity vs f64 reference and qs_q4_g64_gemm_nax_bf16` requires Q4_G64 to match the production `qs_q4_g64_gemm_nax_bf16` kernel bit for bit (`prod_bit_diffs == 0`), and checks every format within `0.012 * |ref| + 1.5e-3` of an f64 reference built from BF16-rounded weights. Zero-overhead proofs `metal4-air-nax-bf16-q4-g64`, `metal4-air-nax-bf16-q4-g64-residual`, `metal4-air-nax-bf16-narrow-q4-g64`, `metal4-air-nax-bf16-moe-q4-g64` compare generated and hand-written AIR, with a mutant required to differ.

## Tests

All in `src/gpu_tests/fusion_nax_bf16.zig`.
- `nax_bf16: composable MLX affine Q4_G64, Q8_G64, Q2_G64 parity vs f64 reference and qs_q4_g64_gemm_nax_bf16`: runs `gemm_q4_g64`, `gemm_q8_g64` and `gemm_q2_g64`. Q4_G64 must equal `qs_q4_g64_gemm_nax_bf16` bit for bit; every output must be within `0.012 * |ref| + 1.5e-3` of an f64 reference with BF16-rounded weights. This is the only GPU run of the Q8 and Q2 loaders.
- `nax_bf16: swappable epilogues (residual, bias, silu) across dense NT and MLX Q4_G64 vs f64 reference`: runs `gemm_q4_g64_residual` and `gemm_q4_g64_silu` against f64 references.
- `nax_bf16: narrow BM=16 in-TG Split-K decode core GPU parity across M=1,5,16,17 and all 6 graphs`: runs `narrow_q4_g64` (twice, bit-identical) and `narrow_q4_g64_silu`, within `0.015 * |ref| + 0.08` of f64 references.
- `nax_bf16: MoE grouped-GEMM and weighted scatter-add GPU parity across empty, partial, and multi-tile experts`: runs `moe_q4_g64` and `moe_q4_g64_scatter` within `0.015 * |ref| + 0.08`.
- `nax_bf16: typed runtime dispatch and live Metal PSO occupancy-floor gate across all 31 graphs`: Q4_G64 with residual through `encode` must equal a direct dispatch of the same graph bit for bit; narrow Q4_G64 with SiLU runs twice, bit-identical.
- `gpu: #922 PR 4 NaxBf16SiluStore interior tile on unaligned shape matches edge tile and MLX bf16 silu bit-for-bit`: dense and narrow Q4_G64 SiLU with zero scales, so each accumulator equals the group bias; outputs must match a host model of MLX's BF16 SiLU bit for bit.

## Limits

- Compile-time assertions in `MlxAffineG64LoaderImpl::init` (`QS_STATIC_ASSERT`): `BITS == 2u || BITS == 4u || BITS == 8u`, `(BN * BK) % NT == 0u`, `ELEMS_PER_THREAD >= 16u && (ELEMS_PER_THREAD % 16u) == 0u` with `ELEMS_PER_THREAD = (BN * BK) / NT`, `(BK % ELEMS_PER_THREAD) == 0u`, and `ELEMS_PER_THREAD <= group_size` (64). `store_tgp` asserts `(SMB_STRIDE & 7u) == 0u`.
- `K` multiple of 64: the core's TGP-staged path returns if `(K % (int)WeightLoader::k_quantum) != 0` (`k_quantum = 64u`); on the host `planDispatch` and `planMoeDispatch` return `error.InvalidShape` for `(k % sel.tile.k_quantum) != 0` (64 for these graphs), and `naxBf16Dims` refuses `(k % 64) != 0`.
- Runtime masking in `fetch`: a slice is loaded only when `st.valid_n && (k_base + (int)ELEMS_PER_THREAD <= st.K) && (g < st.ng64)`; otherwise it stages zeros. `uint4` loads are used only when the `w_q` base pointer is 16-byte aligned (`st.w_al16`).
- `Q8_G64` and `Q2_G64` exist only for dense `MatmulCore`; `selectGraph` refuses them for narrow and MoE.
- No KV-quantized or per-row-scale MLX layout is handled here.
- Metal 4.0 only.
