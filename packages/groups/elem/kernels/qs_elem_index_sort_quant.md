# qs_elem_index_sort_quant.qk.hpp

This file holds the three deterministic grouped matmul kernels for the MoE reference and fallback path: a dense BF16 grouped matmul over an expert bank (`qs_gather_mm_bf16`), the same with MLX-affine quantized weights (`qs_gather_qmm_affine_bf16`), and a general affine quantized matmul (`qs_qmm_affine_gen_bf16`). Each thread computes one output element by splitting K across 8 lanes and adding the partial products with three `simd_shuffle_xor` steps. Only these three kernels remain in the file; the earlier take, sort and quant kernels moved to Stock MLX v0.33.0.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  caller["caller: dispatchGroupedMetal<br/>(src/ext/llm.zig) or a GPU test"] --> unit["unit kg_elem_index_sort_quant<br/>INDEX_SORT_QUANT_MSL"]
  unit --> mm["qs_gather_mm_bf16<br/>dense BF16 expert bank"]
  unit --> qmm["qs_gather_qmm_affine_bf16<br/>affine Q4-G64 expert bank"]
  unit --> gen["qs_qmm_affine_gen_bf16<br/>general affine, no ids"]
  mm --> out["out bf16 [M, N]"]
  qmm --> out
  gen --> out
```

`As a KGDAG`: the core is a `GemvCore` or `MatmulCore` kind. A gather-loader in the `act` slot would read `x[lhs_idx[m]]`, a weight loader in the `weight` slot would read `w[rhs_idx[m]]` and decode affine bits, and a plain BF16 store hook would write `out`. Neither kind has a slot or operand kind for the two index lists, so the gather stays inside the kernel body today.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: GemvCore or MatmulCore"]
    act["act slot<br/>gather loader (x[lhs_idx[m]])"]
    w["weight slot<br/>gather weight loader<br/>or affine decode"]
    kf["k_fold slot<br/>(empty)"]
    core["GemvCore / MatmulCore<br/>(gather would live here)"]
    st["store slot<br/>plain BF16 store"]
    act --> core
    w --> core
    kf -.-> core
    core --> st
  end
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat16 | `[lhs_rows, K]` | Row-major; row `xr` picked by `has_lhs_idx` (`0` cyclic, `1` `lhs_idx`, `2` repeat each token for its routes). |
| `w` (dense) | bfloat16 | `[E, K, N]`, or `[E, N, K]` when `transpose_w != 0` | Row-major, stride 1 along the innermost dim. |
| `w_q` (QMM) | uint32 | `[E, N, K * bits / 32]` words | Packed affine bits, one `uint32` holds `32 / bits` weights. |
| `scales`, `biases` | bfloat16 | `[E, N, K / group_size]` | One pair per group per output column. |
| `lhs_idx`, `rhs_idx` | int32 (bound as one buffer by `dispatchGroupedMetal`) | `[M]` | One `ids [tokens, routes]` buffer of `int32` is bound to both index slots with `lhs_is_u32 = 0`, `rhs_is_u32 = 0` (`src/ext/llm.zig:1264-1265`, `1317-1320`, `1336-1337`). Negative indices wrap; in general the kernels read the slots as `uint32` when the flag is 1 or as signed `int32` with negative wrap when it is 0. |
| `out` | bfloat16 | `[M, N]` | Row-major. |

`QsGatherMmParams` (48 bytes) holds `M`, `N`, `K`, `E`, `lhs_rows`, `has_lhs_idx`, `has_rhs_idx`, `transpose_w`, `group_size`, `bits`, `lhs_is_u32`, `rhs_is_u32`. `qs_gather_mm_bf16` and `qs_gather_qmm_affine_bf16` read every field, except that only the dense kernel reads `transpose_w`. `qs_qmm_affine_gen_bf16` reads `M`, `N`, `K`, `group_size`, `bits`. `dispatchGroupedMetal` sets both `lhs_is_u32` and `rhs_is_u32` to 0, `group_size` to 64 and `bits` to 4 (`src/ext/llm.zig:1317-1320`).

## Parts that can be swapped

None. The kernels are fixed entry points listed in `packages/groups/elem/root.zig` (`INDEX_SORT_QUANT_ENTRIES`) and `src/zigcheck/kernel_gpu_coverage.tsv`.

## Dispatch

- Grid: `(M, ceil(N / 8), 1)` threadgroups; threadgroup `(64, 1, 1)` for all three kernels (`dispatchGroupedMetal` in `src/ext/llm.zig`, and the GPU test in `src/gpu_tests/matmul.zig`).
- Thread mapping: `n = tgid.y * 8 + sgi * 4 + (lane >> 3)` and `lk = lane & 7`. Each thread computes 8 K columns (`k = lk; k < K; k += 8`) and reduces with `simd_shuffle_xor(acc, 4)`, `(2)`, `(1)`; `lk == 0` stores.
- Threadgroup memory: none.
- Template arguments or function constants: none.
- Chips: Metal, any Apple family. The unit declares `backends = metal` and `modes = mlx_safe, mlx_stock`.
- Zig dispatch: `dispatchGroupedMetal` in `src/ext/llm.zig` for `qs_gather_mm_bf16` (`.metal_bf16`) and `qs_gather_qmm_affine_bf16` (`.metal_q4`), reached from `ext.llm.dispatchGrouped` (`src/ext/llm.zig:1344`) and `qs.llm.Step.groupedLinear`. `qs_qmm_affine_gen_bf16` has no runtime caller in `src/ops.zig`; a GPU test compiles it directly as a general affine reference.

## Exactness

- Math mode: the first declared mode is `mlx_safe` (`kg_elem_index_sort_quant.qk.hpp.unit`); `dispatchGroupedMetal` compiles at `metal_units.primaryMode(.kg_elem_index_sort_quant)`, which is `mlx_safe`. The unit also lists `mlx_stock`.
- Accumulation is fp32: `acc = float(x) * float(w) + acc` per K element (contraction on in `mlx_safe`), then the 4/2/1 butterfly reduction, then one BF16 conversion `bfloat16_t(acc)` at the store.
- For the affine kernels the weight is `q * scale + bias` in fp32 (`qs_affine_dequant_f32`); the general kernel uses bits in `{2, 3, 4, 5, 6, 8}` and `group_size` in `{32, 64, 128}` per its header.
- The unit's `.unit` sidecar lists the Stock MLX kernels whose rounding it reproduces (`bf16_allow` rows: `gemv_gather_bfloat16_bm8_bn1_sm1_sn32_tm4_tn4`, `affine_gather_qmm_rhs_bfloat16_t_gs_64_b_4_hgs_0_t_1`, `affine_qmm_t_bfloat16_t_gs_32_b_1_hgs_0_alN_0_batch_0_bm_32_bn_32`).
- The GPU tests require 0-ULP equality against the CPU references and row invariance across M.

## Tests

- `gpu: q2G64Gemm (DFlash2 affine Q2-G64) parity vs qs_qmm_affine_gen_bf16 & strict M=1/4/7/8 0-ULP row invariance` in `src/gpu_tests/matmul.zig` (compiles and runs `qs_qmm_affine_gen_bf16`).
- `native llm: grouped projections preserve token-major route order` in `src/gpu_tests/llm_native.zig` (line 477).
- `gpu: L1.4 qs.llm.Step.groupedLinear, combine, topK, recurrent parity vs llm_ref` in `src/gpu_tests/llm_ext.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig` (checks `kg_elem_index_sort_quant` across its modes).
- `quickgroup-elem: manifests, unit-file set bijection, uniqueness, and sourceFor routing` in `packages/groups/elem/test/conformance_tests.zig`.

## Limits

- `has_lhs_idx == 2` computes `m / (M / lhs_rows)`; `M` must be a multiple of `lhs_rows` to give correct repeats.
- Index lists are clamped, not refused: an out-of-range or negative index reads row 0 (`qs_read_idx`), and negative `int32` indices wrap by `axis_len`.
- The affine kernels assume `K * bits` is a multiple of 32 (`(K * bits) >> 5` whole words per row) and `K` a multiple of `group_size`; there is no check inside the kernel.
- `qs_gather_mm_bf16` handles K as `k = lk; k < K; k += 8` with no vectorization, and the kernels read one scalar per loop step.
- `qs_qmm_affine_gen_bf16` implements the `transpose_w = true` layout only; it ignores `transpose_w`, `E`, `rhs_idx` and `has_rhs_idx`.
- Donation, alias and bounds checks belong to the caller's `op_contract` in `src/ext/llm.zig`, not to these kernels.
