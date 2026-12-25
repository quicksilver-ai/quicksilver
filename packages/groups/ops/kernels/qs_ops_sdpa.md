# qs_ops_sdpa.qk.hpp

Single-owner deterministic dense GQA scaled dot-product attention (SDPA) and portable Flash SDPA prefill kernels, moved verbatim from `src/metal/qs_ops.metal`. It holds the single-pass MLX-matched `qs_dense_sdpa_mlx_bf16`, the two-pass exact `MathOrder.mlx` pair `qs_dense_sdpa_mlx_2pass_1_bf16` and `_2_bf16`, and the portable tiled prefill `qs_flash_sdpa_prefill_portable_bf16` used on GPUs without NAX. The runtime dispatches them from `src/ops.zig`.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_ops_sdpa<br/>SDPA_MSL, mlx_safe / mlx_stock"] --> one["qs_dense_sdpa_mlx_bf16<br/>TG (1024,1,1), Grid (SQ,HQ,B)"]
  unit --> p1["qs_dense_sdpa_mlx_2pass_1_bf16<br/>partial_o/m/l"]
  p1 --> p2["qs_dense_sdpa_mlx_2pass_2_bf16<br/>combine -> O"]
  unit --> pf["qs_flash_sdpa_prefill_portable_bf16<br/>4 TGs of 128, 16-key smem tile"]
  one --> o["O bf16 [B, HQ, SQ, D]"]
  p2 --> o
  pf --> o
```

`As a KGDAG`: attention is not one of the four core kinds (`GemvCore`, `MapCore`, `RopeCore`, `MatmulCore`); it has its own `packages/groups/attn` group with `shared` and `bf16` kernel parts. These four kernels are not graph nodes and stay standalone entries.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: no matching core kind"]
    q["Q bf16"] --> att["attention: needs its own core kind<br/>(none of GemvCore, MapCore, RopeCore, MatmulCore)"]
    kv["K, V bf16"] --> att
    att --> o["O bf16"]
  end
```

## Inputs and outputs

| Kernel | Buffers | Shape |
|---|---|---|
| `qs_dense_sdpa_mlx_bf16` | `Q` (0), `K` (1), `V` (2), `O` (3) bf16, `QsSdpaParams` (4) | `Q [B, HQ, SQ, D]`, `K/V [B, HKV, SK, D]` strided (`k_sb/k_sh/k_ss`, `v_sb/v_sh/v_ss`, innermost stride 1), `O [B, HQ, SQ, D]` |
| `qs_dense_sdpa_mlx_2pass_1_bf16` | `Q`, `K`, `V` (0-2), `partial_o` (3) bf16 `[B*HQ, SQ, blocks, D]`, `partial_m` (4) f32, `partial_l` (5) f32 `[B*HQ, SQ, blocks]`, `QsSdpaParams` (6) | same Q/K/V |
| `qs_dense_sdpa_mlx_2pass_2_bf16` | `partial_o` (0), `partial_m` (1), `partial_l` (2), `O` (3), `QsSdpaParams` (4) | combines to `O [B, HQ, SQ, D]` |
| `qs_flash_sdpa_prefill_portable_bf16` | `Q`, `K`, `V`, `O` (0-3), `QsSdpaParams` (4) | same Q/K/V/O; `D <= 256` |

`QsSdpaParams` (88 bytes: 10 `uint` fields and 6 `ulong` fields): `B`, `HQ`, `HKV`, `SQ`, `SK`, `D`, `causal_offset`, `is_causal`, `scale`, `n_splits` (number of K splits / blocks), `k_sb`, `k_sh`, `k_ss`, `v_sb`, `v_sh`, `v_ss`. Zig mirror `QsSdpaParams` in `src/ops.zig`; the four entries are `SDPA_ENTRIES` in `packages/groups/ops/root.zig`.

## Parts that can be swapped

None. The entries are fixed; the attention fusion/attention-group list is in `packages/groups/attn` (`shared/attn_tiles.qkh.hpp`, `shared/attn_merge.qk.hpp` and the `bf16/` kernels).

## Dispatch

| Kernel | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `qs_dense_sdpa_mlx_bf16` | `(SQ, HQ, B)` threadgroups | `(tg_x, 1, 1)` with `tg_x = mlxRequiredThreadgroupThreads(pso, 1024)`, BN = 32 simdgroups | `outputs[32*32]`, `max_scores[32]`, `sum_exp_scores[32]` f32 = 4352 B |
| `qs_dense_sdpa_mlx_2pass_1_bf16` | `(grid_x, grid_y, blocks)` threadgroups; `gqa = HQ / HKV`, `tg_y = gqa` when `1 <= gqa <= 16`, `tg_z = SQ` when `SQ <= 8` and `tg_y * SQ <= 32`, `grid_x = HKV * (gqa / tg_y)`, `grid_y = B * (SQ / tg_z)` | `(32, tg_y, tg_z)` | none |
| `qs_dense_sdpa_mlx_2pass_2_bf16` | `(SQ, HQ, B)` threadgroups | `(tg_x2, 1, 1)`, `tg_x2 = mlxRequiredThreadgroupThreads(pso, 1024)` | `outputs[32*32]` f32 = 4096 B |
| `qs_flash_sdpa_prefill_portable_bf16` | `(ceil(SQ/4), HQ, B)` threadgroups | `(128, 1, 1)` (4 simdgroups) | `smKV_u4[16*32]` = 8192 B; `sm_ld = (D + 7) & ~7` |

- Block count for the two-pass pair: `denseSdpa2PassDims` in `src/ops.zig` computes `blocks` from a split schedule (`denseSdpaMlx2PassBf16`, caller argument); `p.n_splits` is that `blocks` value.
- Backends: unit `kg_ops_sdpa` declares `backends = metal`, `modes = mlx_safe, mlx_stock`, `metal_std = metal3_2`. The `.unit` sidecar records `bf16_allow = * stock_converts sdpa_vector_bfloat16_t_128_128`.
- Zig dispatch: `dispatchDenseSdpaKernel` (`qs_dense_sdpa_mlx_bf16`), `dispatchDenseSdpa2PassMetal` (the two-pass pair, with `enc.memoryBarrierBuffers()` between the passes when not recording), `dispatchFlashSdpaPortableKernel` (`qs_flash_sdpa_prefill_portable_bf16`) in `src/ops.zig`; PSO helper `getGroupOpsSdpaPso` / `groupOpsSdpaBundle`. `sdpaWithCaller` picks decode (`qs_dense_sdpa_mlx_bf16`), prefill NAX, or prefill portable; `denseSdpaBf16` and `denseSdpaMlx2PassBf16` call the other entries directly.

## Exactness

- Math mode: `groupOpsSdpaBundle` resolves native callers to the primary mode `mlx_safe` for both orders, and `mlx_abi` callers to `mlx_stock`. The kernel comment on `qs_dense_sdpa_mlx_bf16` says "compiled with MathMode.precise"; the declared unit modes are the ones above, with `mlx_safe` primary.
- `qs_dense_sdpa_mlx_bf16` matches Stock MLX `sdpa_vector` (`sdpa_vector.h:25-211`) for `D <= 256`: pre-scales `q[i] = float(q_ptr[d]) * p.scale`, non-FMA `score += q[j] * float(k_row[j])`, `simd_sum`, `max_score` init `-FLT_MAX`, `metal::fast::exp`, cross-simdgroup reduction over 32 simdgroups, direct `o[i] / sum_exp_score`; a `D == 256` branch unrolls 8 elements per lane.
- The two-pass pair matches `sdpa_vector_2pass_1` and `_2`: pass 1 loops `k = block_idx; k < max_k; k += blocks`, truncates `partial_o` to `bfloat16_t`, writes `partial_m`, `partial_l`; pass 2 finds the global max over `blocks`, rescales with `fast::exp(max - max_score)`, sums, and divides.
- `qs_flash_sdpa_prefill_portable_bf16`: `scale_log2 = p.scale * QS_LOG2E_F` (`QS_LOG2E_F` from `qs_kernel.h`), `metal::exp2(scores[r] - m_new)`, `qs_softmax_rescale_zero_exp2_f32(m_max, m_new)`, 16-key K/V tiles loaded through `uint4` when aligned, online softmax, `metal::fma` accumulations, final `acc * inv_l` to `bfloat16_t`. One query per simdgroup, 4 simdgroups per threadgroup share the K/V tile.
- GPU tests require bit-exact equality with Stock MLX 0.33.0 where the test says so, and parity with the fused branches.

## Tests

- `gpu: denseSdpaBf16 (GQA HQ=16, HKV=2, D=256 causal) parity` in `src/gpu_tests/sdpa.zig`.
- `gpu: Wave 5 denseSdpaBf16 (B=1, HQ=16, HKV=2, SQ=15, SK=15, D=256 causal) MathOrder fast_lossless & mlx parity + 0-ULP determinism` and `gpu: #568 ops.sdpa fast_lossless decode & prefill bit-exact vs MathOrder.mlx` in the same file.
- `gpu: #667 qs_ops_mlx12 dense_sdpa_mlx_2pass_{1,2}_bf16 (SK=4096 causal) bit-exact vs Stock MLX 0.33.0` in `src/gpu_tests/ops_mlx_parity.zig`.
- `gpu: #667 qs_elem_slice5b masked SDPA (bf16, mlx_bf16, mlx_f32, mlx_2pass_{1,2}_bf16) bit-exact vs Stock MLX 0.33.0`, `gpu: #667 masked SDPA fast_lossless bf16 f64 reference`, `gpu: #562 #1302 mlx_sdpa_stock covers every fused branch and non-NAX routing`, `gpu: #1345 vendored bf16 sdpa_vector (D=64,96,128,256; 1-pass, 2-pass, gqa) repeatability` in `src/gpu_tests/sdpa.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`; `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`.

## Limits

- `D <= 256` and `stride_d == 1` for all kernels; `qs_dense_sdpa_mlx_bf16` and the two-pass pair hold `q[8]` / `o[8]` per lane, so `D > 256` would overrun.
- `qs_flash_sdpa_prefill_portable_bf16` processes 4 query rows per threadgroup; the K/V tile is 16 keys, loaded once into `8 KiB` shared memory. It is the fallback when NAX is unavailable or `D` is not a NAX-attention size.
- `qs_dense_sdpa_mlx_2pass_1_bf16` requires `p.n_splits >= 1` and `grid_x * tg_y >= HQ`, `grid_y * tg_z >= B * SQ`; the caller (`denseSdpa2PassDims`) guarantees both.
- Softcap is not a feature of this file's kernels (no `softcap` field in `QsSdpaParams`); sliding window is not supported here either.
- The unit declares `metal` only.
