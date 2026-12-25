# qs_ops_sdpa.qk.hpp

Single-owner deterministic dense GQA scaled dot-product attention (SDPA) and portable Flash SDPA prefill kernels. It holds two entries: the single-pass MLX-matched decode kernel `qs_dense_sdpa_mlx_bf16`, and the portable tiled prefill `qs_flash_sdpa_prefill_portable_bf16` used on GPUs without NAX. The runtime dispatches them from `src/ops.zig`.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_ops_sdpa<br/>SDPA_MSL, mlx_safe / mlx_stock"] --> one["qs_dense_sdpa_mlx_bf16<br/>TG (1024,1,1), Grid (SQ,HQ,B)"]
  unit --> pf["qs_flash_sdpa_prefill_portable_bf16<br/>TG (128,1,1) = 4 simdgroups, 16-key smem tile"]
  one --> o["O bf16 [B, HQ, SQ, D]"]
  pf --> o
```

`As a KGDAG`: attention is not one of the four core kinds (`GemvCore`, `MapCore`, `RopeCore`, `MatmulCore`); it has its own `packages/groups/attn` group with `shared` and `bf16` kernel parts. These two kernels are not graph nodes and stay standalone entries.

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
| `qs_flash_sdpa_prefill_portable_bf16` | `Q`, `K`, `V`, `O` (0-3), `QsSdpaParams` (4) | same Q/K/V/O; `D <= 256` |

`QsSdpaParams` (88 bytes: 10 `uint` fields and 6 `ulong` fields): `B`, `HQ`, `HKV`, `SQ`, `SK`, `D`, `causal_offset`, `is_causal`, `scale`, `n_splits`, `k_sb`, `k_sh`, `k_ss`, `v_sb`, `v_sh`, `v_ss`. Neither kernel in this file reads `n_splits`; both dispatch functions set it to 1. Zig mirror `QsSdpaParams` in `src/ops.zig`; the two entries are `SDPA_ENTRIES` in `packages/groups/ops/root.zig`.

## Parts that can be swapped

None. The entries are fixed; the attention fusion/attention-group list is in `packages/groups/attn` (`kernels/shared/attn_tiles.qkh.hpp`, `kernels/shared/attn_merge_core.qkh.hpp` and the other attention kernels).

## Dispatch

| Kernel | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `qs_dense_sdpa_mlx_bf16` | `(SQ, HQ, B)` threadgroups | `(tg_x, 1, 1)` with `tg_x = mlxRequiredThreadgroupThreads(pso, SDPA_MLX_THREADS)` (`SDPA_MLX_THREADS = 32 * 32`), BN = 32 simdgroups | `outputs[BN * BD]`, `max_scores[BN]`, `sum_exp_scores[BN]` f32 with `BN = BD = 32` = 4352 B |
| `qs_flash_sdpa_prefill_portable_bf16` | `(ceilDiv(SQ, 4), HQ, B)` threadgroups | `(128, 1, 1)` (4 simdgroups) | `smKV_u4[16 * 32]` (`uint4`) = 8192 B; row pitch `sm_ld = (D + 7u) & ~7u` |

- `mlxRequiredThreadgroupThreads` (run time) returns `Error.ThreadgroupSizeExceeded` when `required == 0 or required > pso.maxTotalThreadsPerThreadgroup()`; it never shrinks the 1024-thread launch.
- Every dispatch function returns without encoding when `d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0`.
- Backends: the sidecar `qs_ops_sdpa.qk.hpp.unit` declares `id = kg_ops_sdpa`, `backends = metal`, `modes = mlx_safe, mlx_stock`, `metal_std = metal3_2`, and records `bf16_allow = * stock_converts sdpa_vector_bfloat16_t_128_128`.
- Zig dispatch: `dispatchDenseSdpaKernel` (`qs_dense_sdpa_mlx_bf16`), `dispatchFlashSdpaPortableKernel` (`qs_flash_sdpa_prefill_portable_bf16`) in `src/ops.zig`; PSO helper `getGroupOpsSdpaPso` / `groupOpsSdpaBundle`. `sdpaRoute` (run time) picks prefill when `q.ndim == 4 and q.shape[2] >= 16 and order != .mlx`: NAX when `dev.info.supportsNax() and mlx_nax_sdpa.supportsFullNax(d)`, else `qs_flash_sdpa_prefill_portable_bf16`; every other case is decode (`qs_dense_sdpa_mlx_bf16`). `flashSdpaPrefillRoute` makes the same NAX-or-portable choice without the `SQ` test. `denseSdpaBf16` calls `qs_dense_sdpa_mlx_bf16` directly.

## Exactness

- Math mode: `groupOpsSdpaBundle` resolves native callers to the primary mode `mlx_safe` for both orders, and `mlx_abi` callers to `mlx_stock`. The kernel comment on `qs_dense_sdpa_mlx_bf16` says "compiled with MathMode.precise"; the declared unit modes are the ones above, with `mlx_safe` primary.
- `qs_dense_sdpa_mlx_bf16` matches Stock MLX `sdpa_vector` (`sdpa_vector.h`) for `D <= 256`: pre-scales `q[i] = float(q_ptr[d]) * p.scale`, non-FMA `score += q[j] * float(k_row[j])`, `simd_sum`, `max_score` init `-FLT_MAX`, `metal::fast::exp`, cross-simdgroup reduction over 32 simdgroups, direct `o[i] / sum_exp_score`; a `D == 256` branch unrolls 8 elements per lane.
- `qs_flash_sdpa_prefill_portable_bf16`: `scale_log2 = p.scale * QS_LOG2E_F` (`QS_LOG2E_F` from `qs_kernel.h`), `metal::exp2(scores[r] - m_new)`, `qs_softmax_rescale_zero_exp2_f32(m_max, m_new)`, 16-key K/V tiles loaded through `uint4` when aligned, online softmax, `metal::fma` accumulations, final `acc * inv_l` to `bfloat16_t`. One query per simdgroup, 4 simdgroups per threadgroup share the K/V tile.
- GPU tests require bit-exact equality with Stock MLX 0.33.0 where the test says so, and parity with the fused branches.

## Tests

- `gpu: denseSdpaBf16 (GQA HQ=16, HKV=2, D=256 causal) parity` in `src/gpu_tests/sdpa.zig`.
- `gpu: Wave 5 denseSdpaBf16 (B=1, HQ=16, HKV=2, SQ=15, SK=15, D=256 causal) MathOrder fast_lossless & mlx vs CPU f64 + 0-ULP determinism` and `gpu: #568 ops.sdpa fast_lossless decode & prefill bit-exact vs MathOrder.mlx` in the same file.
- `gpu: #667 qs_elem_slice5b masked SDPA (bf16, mlx_bf16, mlx_f32, mlx_2pass_{1,2}_bf16) bit-exact vs Stock MLX 0.33.0`, `gpu: #667 masked SDPA fast_lossless bf16 f64 reference`, `gpu: #562 #1302 mlx_sdpa_stock covers every fused branch and non-NAX routing`, `gpu: #1345 vendored bf16 sdpa_vector (D=64,96,128,256; 1-pass, 2-pass, gqa) repeatability` in `src/gpu_tests/sdpa.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`; `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`.

## Limits

- Shape checks run at run time in `sdpaCoreDimsMaxD` (called with `max_d = 256` by `sdpaCoreDims`) and `op_contract.sdpaDims`, both returning `error.InvalidShape`: `sd.D == 0 or sd.D > max_d`; any negative K or V stride in dims 0..2; `(HQ % HKV) != 0`; `HKV == 0` (`checkedPosDimU32`); K batch or head dim different from Q; V shape different from K; O shape different from Q. The kernels have no `D` check of their own and hold `q[8]` / `o[8]` per lane (`qk_per_thread = (D + 31u) >> 5`).
- The contracts ask Q and O to be `.row_contiguous` and K, V to be `.inner_unit` (innermost stride 1).
- `qs_flash_sdpa_prefill_portable_bf16` processes 4 query rows per threadgroup (one per simdgroup) and loads 16-key K/V tiles into the 8 KiB `smKV_u4`.
- The NAX prefill routes also refuse a `causal_offset` that does not fit in `i32` (`std.math.cast(i32, s.causal_offset) orelse return error.InvalidShape`, in `sdpaContractDims` and `flashSdpaPrefillDims`); the portable and decode routes do not.
- `QsSdpaParams` has no softcap or sliding-window field.
- Every route function (`sdpaMetalOnlyRoute`, `sdpaRoute`, `flashSdpaPrefillRoute`) returns `Error.UnsupportedOperation` on any device kind other than `.metal`.
