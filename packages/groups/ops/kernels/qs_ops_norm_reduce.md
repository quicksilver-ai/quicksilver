# qs_ops_norm_reduce.qk.hpp

Single-owner foundation normalization, RoPE, reduction and softmax kernels. It holds RMSNorm for BF16, F16 and F32 (native fast-lossless order and MLX-matching `_mlx_` variants), static and dynamic RoPE (BF16/F32, fast-lossless and `_mlx_` orders), axis reduction (sum, mean, max, min, logsumexp) for BF16/F32/i32 with a small and a tree path, and axis softmax (small and tree). The runtime dispatches them from `src/ops.zig`.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_ops_norm_reduce<br/>NORM_REDUCE_MSL, mlx_safe / mlx_stock"] --> rms["qs_rms_norm_{bf16,f16,f32}, _mlx_"]
  unit --> rope["qs_rope_{bf16,f32}, _dynamic_, _mlx_"]
  unit --> red["qs_reduce_axis_{small_,}bf16/minmax/bf16_to_f32/f32/i32"]
  unit --> sm["qs_softmax_axis_{small_,}{bf16,bf16_to_f32,f32}"]
  rms --> out["out buffer"]
  rope --> out
  red --> out
  sm --> out
```

`As a KGDAG`: RMSNorm and the reductions are `MapCore` shapes, and RoPE is a `RopeCore` shape (`RopeCore` takes an optional `epilogue` slot; the `fusion/kernels/rope_core.qkh.hpp` and `fusion/kernels/x1_x5_extensions.qkh.hpp` hooks cover related steps). This file's kernels are standalone entries with per-kernel row/tree layouts and are not composed from the KGDAG.

```mermaid
flowchart LR
  subgraph AG["as a KGDAG: MapCore for rms_norm / reduce / softmax"]
    in["in slot<br/>row / tile loader"]
    core["MapCore<br/>qs_reduce_* or rms_norm body"]
    st["store slot<br/>dtype conversion (OutT)"]
    in --> core
    core --> st
  end
  subgraph AG2["as a KGDAG: RopeCore"]
    ep["epilogue slot<br/>(empty or KV append)"]
    rcore["RopeCore<br/>qs_rope_df_rotate_pair"]
    rcore --> ep
  end
```

## Inputs and outputs

| Kernel group | Inputs | Output |
|---|---|---|
| `qs_rms_norm_{bf16,f16,f32}` and `_mlx_` | `x` `[M, H]`, `w` `[H]` (used when `has_weight != 0`), `QsRmsNormParams {M, H, eps, has_weight}` | `out` `[M, H]` same dtype |
| `qs_rope_bf16`, `qs_rope_f32` | `x` strided (`x_sb`, `x_sh`, `x_ss`), `QsRopeParams` (static `static_offset`) | `out` contiguous `[B, H, S, D]` |
| `qs_rope_dynamic_bf16`, `_f32` | `x`, `offsets` i32, `QsRopeParams` (`offset_stride_b` gives `offsets[b]` or `offsets[0]`) | same |
| `qs_rope_mlx_bf16`, `_f32`, `_dynamic_mlx_*` | as above, `offsets` for the dynamic forms | same; each thread `q` handles 4 elements (2 rotary pairs) |
| `qs_reduce_axis_small_*` / `qs_reduce_axis_*` | `src` `[outer, reduce_len, inner]`, `QsReduceParams {outer, reduce_len, inner, op}` (`op` 0 sum, 1 mean, 2 max, 3 min, 4 logsumexp) | `dst` `[outer, inner]`, dtype pairs bf16->bf16, bf16->f32, f32->f32, i32->i32; the `_minmax_bf16` kernels are bf16->bf16 max/min |
| `qs_softmax_axis_small_*` / `qs_softmax_axis_*` | same `QsReduceParams` | `dst` same shape `[outer, reduce_len, inner]`; dtype pairs bf16->bf16, bf16->f32, f32->f32 |

`QsRopeParams` holds twelve 4-byte fields and three `ulong` strides (72 bytes); `QsReduceParams` holds four `u32` (16 bytes). The Zig mirrors (`QsRmsNormParams`, `QsRopeParams`, `QsReduceParams`) are defined in `packages/groups/ops/qs_ops_abi.zig` and re-exported by `src/ops.zig`; the 30 entry names are `NORM_REDUCE_ENTRIES` in `packages/groups/ops/root.zig`.

## Parts that can be swapped

None. The file is a fixed set of entries; the fusion hooks that cover related shapes are listed by `packages/groups/nax_bf16/src/graphs.zig` and `packages/groups/fusion/src/graphs.zig`.

## Dispatch

| Kernel | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `qs_rms_norm_*` (native) | `(M, 1, 1)` threadgroups | `(256, 1, 1)` | `sg_sums float[8]` |
| `qs_rms_norm_*_mlx_*` | `(M, 1, 1)` threadgroups | `tg_x = mlxThreadgroupThreads(pso, H, 4, 4096, 32, MLX_LOCAL_REDUCE_MAX_THREADS)` (`MLX_LOCAL_REDUCE_MAX_THREADS = 32 * 32`) | `local_sums float[32]`, `local_inv_rms float[1]` |
| `qs_rope_*` (fast-lossless) | `(total_x, S, B * h_chunks)` threads; `total_x = (dims >> 1) + ceilDiv(D - dims, 2)`, `h_tile = 1` when `S <= 4` else `min(H, 8)`, `h_chunks = ceilDiv(H, h_tile)` | `tg_x = min(total_x, 64)`, `tg_y = min(S, 256 / tg_x)` | none |
| `qs_rope_mlx_*` | `(n_quads, S, total_bh)` threads, `n_quads = ceilDiv(D, 4)`, `total_bh = B * H` | `tg_x = min(n_quads, 64)`, `tg_y = min(S, 256 / tg_x)` | none |
| `qs_reduce_axis_small_*` | `(inner, outer, 1)` threads | `tg_x = min(inner, 256)`, `tg_y = min(outer, 256 / tg_x)` | none |
| `qs_reduce_axis_*` (tree) | `(inner, outer, 1)` threadgroups | `(256, 1, 1)` | `sg_buf float[8]` (int for i32) |
| `qs_softmax_axis_small_*` | as small reduce | as small reduce | none |
| `qs_softmax_axis_*` (tree) | as tree reduce | `(256, 1, 1)` | `sg_buf float[8]` |

- Backends: unit `kg_ops_norm_reduce` declares `backends = metal`, `modes = mlx_safe, mlx_stock`, `metal_std = metal3_2`.
- Route split (run time, `src/ops.zig`): `reduceAxisRoute` and `softmaxAxisRoute` choose `.small` when `reduce_len <= 32`, else `.tree` (`softmaxAxisRoute` first sends `order == .mlx and inner_u == 1` with matching bf16/f16/f32 dtypes to `.mlx_row`, which runs kernels outside this file).
- Zig dispatch: `getGroupOpsNormReducePso` and `groupOpsNormReduceBundle` in `src/ops.zig`; dispatchers `dispatchRmsNormMetal`, `dispatchRopeMetal`, `dispatchRopeDynamicMetal`, `dispatchReduceAxisMetal`, `dispatchSoftmaxAxisMetal`.

## Exactness

- Math mode: native callers compile the primary mode `mlx_safe` for both `fast_lossless` and `mlx` orders (`groupOpsNormReduceBundle` -> `resolveMode(caller, .fast_lossless, native, native)`); `mlx_abi` callers compile `mlx_stock`.
- `qs_rms_norm_*` (native): `sum_sq` accumulated with `metal::fma(v, v, sum_sq)`, `simd_sum` per simdgroup, `tid == 0` sums the 8 slots and stores `qs_rsqrt_f32(total / H + eps)`, then computes `x * inv_rms * w` in f32 and rounds once to the output dtype. With no weight it stores `x * inv_rms` (for bf16, `bfloat16_t(float(x) * inv_rms)`). `qs_rms_norm_*_mlx_*` follows MLX `rms_norm.metal`: non-FMA `acc += v * v`, `simd_sum`, `metal::precise::rsqrt`, and a BF16/F16 cast before the weight multiply (`w[h] * bfloat16_t(float(x) * inv_rms)`). With no weight, `qs_rms_norm_mlx_bf16` multiplies by `bfloat16_t(1.0f)` and `qs_rms_norm_mlx_f32` stores `1.0f * (x * inv_rms)`.
- `qs_rope_*`: chip-independent double-float `qs_rope_df_angle_cs` / `qs_rope_df_apply_cs` / `qs_rope_df_to_bf16` from `qs_rope_math.h`; `traditional` rotates `(2i, 2i+1)`, otherwise split halves `(i, i + dims/2)`; passthrough for `d >= dims`. The `_mlx_` variants execute the MLX rope order (`qs_rope_exec_mlx_bf16/f32`): each thread `q` rotates two pairs, `i0 = 2 * q` and `i1 = 2 * q + 1`, so it writes 4 elements. Threads with `4 * q >= dims` copy 4 passthrough elements.
- `reduce_axis`: sum/mean accumulate in fp32 with `simd_sum`, then `tot / R` for mean; max/min in the `_minmax_bf16` kernels use the NaN-aware `qs_fmax_mlx_ge` / `qs_fmin_mlx_le` order (canonical `0x7FC0` on NaN via `qs_f32_to_bf16_mlx_qnan_bits`); logsumexp (`op == 4`) uses `metal::fast::exp` and `metal::precise::log`.
- `softmax_axis`: fp32 max with `qs_fmax_mlx_ge`, `metal::exp(x - m)`, `1 / sum`, `exp * inv_s`; stored with `OutT(w)` (the bf16 output converts to BF16).
## Tests

All in `src/gpu_tests/norm_reduce.zig` unless noted. Where a test compares against an f64 reference within N ULP, the tolerance is an analytical per-element floor plus N BF16 ULP relative.

RMSNorm (`ops.rmsNorm`; `fast_lossless` runs `qs_rms_norm_*`, `.mlx` runs `qs_rms_norm_mlx_*`):

- `gpu: rmsNorm (M=16, H=2048) accuracy & 0-ULP repeat determinism`: runs `qs_rms_norm_bf16` twice. Checks the two outputs are bit-identical and match an f64 reference within 1 BF16 ULP.
- `gpu: Wave 6 vectorized rmsNorm (H=2048, M=8) & strided concat u16x4 parity + 0-ULP determinism`: only its first section reaches this file. It runs bf16 RMSNorm twice under each order, checks repeat runs are bit-identical, and checks the f64 reference within 1 ULP (`fast_lossless`) or 2 ULP (`.mlx`). Its concat section calls `mlx_concatenate_axis`, which does not use this file.
- `gpu: RMSNorm paired Zig and Metal BF16 rounding order`: runs `qs_rms_norm_mlx_bf16` on H = 127, 128 and 4097 with inputs of +-3.0 and eps = 16, so the inverse RMS is exactly 1/5. Checks exact bits against `src/rms_reference.zig`, including a rounding boundary where the cast order changes the result. It also checks that `llm.Step.rmsNorm` gives the same bits.
- `gpu: ops.rmsNorm H>2048 vectorized loop and scalar H%8!=0 parity (#856 PD5)`: runs `qs_rms_norm_bf16` with and without weight on H = 2560 (vectorized loop) and H = 2563 (scalar path). Checks the f64 reference within 1 ULP.
- `gpu: #318 rmsNorm contract, float16, large H, empty input & weight=None`: the `ops.rmsNorm` parts check that a 2-D or wrong-length weight is refused with `InvalidShape`, check the FP16 `.mlx` rounding order (including H = 70 and H = 5120), and check weight = null across bf16, f16 and f32 under both orders. The other parts call `mlx_fast_rms_norm` and do not use this file.
- `gpu: op_contract rmsNorm refuses strided views on contiguous-only routes`: under both orders, a strided `x`, weight or `out` is refused with `InvalidShape`, and the contiguous call runs.

RoPE:

- `gpu: #667 ops_norm_reduce ropeDynamic fast_lossless (bf16/f32)`: runs `qs_rope_bf16`, `qs_rope_f32` and the dynamic forms with per-batch and broadcast offsets on D = 18, dims = 14. Checks bf16 bit-exact against an f64 reference, f32 within a floor, passthrough elements bit-exact, and static output equal to broadcast-dynamic output.
- `gpu: #667 qs_ops_mlx12 rope_mlx + rope_dynamic_mlx (bf16 + f32, NeoX + traditional + large offset) bit-exact vs Stock MLX 0.33.0` in `src/gpu_tests/ops_mlx_parity.zig`: calls `ops.rope` and `ops.ropeDynamic` with `.mlx`, which run `qs_rope_mlx_*` and `qs_rope_dynamic_mlx_*`. Checks exact bits against recorded Stock MLX outputs for split-half, traditional and large-offset modes.

Reduce and softmax (`fast_lossless`):

- `gpu: #667 ops_norm_reduce reduceAxis fast_lossless small/tree (bf16/f32/i32)`: R = 4 and 7 (small) and R = 601 (tree), every dtype pair and op. Checks exact results for sum, mean, max and min on quarter-integer inputs; logsumexp is checked exact for bf16 output and within 2 ULP for f32 output.
- `gpu: #667 ops_norm_reduce softmaxAxis fast_lossless small/tree (bf16/f32)`: R = 7 (small) and R = 601 (tree), all three dtype pairs. One row has a large unique maximum, so a missing max subtraction overflows. Checks bf16 output exact and f32 output within 2 ULP (small) or 32 ULP (tree).
- `gpu: #1190 PR C softmax NaN and +-inf exact (ops.softmaxAxis small/tree and mlx_softmax_axis axis=0, f32/bf16/f16)`: only its first section reaches this file. It runs `ops.softmaxAxis` with `fast_lossless` on the small (R = 7) and tree (R = 601) routes for all three dtype pairs. Columns hold NaN, +inf and -inf mixes; checks which outputs become NaN and that a lone -inf gives 0. Its second section calls `mlx_softmax_axis` and does not use this file.
- `gpu: #1328 bf16 zero-fptrunc reduce minmax (small & tree) payload NaN, signed zero, subnormal`: runs the small and tree `_minmax_bf16` kernels through `ops.reduceAxis` max and min. Checks that rows with a payload NaN or -NaN give a NaN, a +0/-0 row gives +0, an all -0 row gives -0, and subnormal and ordinary rows give the expected bits.

Unit checks:

- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`: compiles `qs_rms_norm_bf16` in every declared unit mode and checks that the precompiled metallib is used.
- `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`: checks that each name in `NORM_REDUCE_ENTRIES` is unique and has a kernel definition in `NORM_REDUCE_MSL`.

The `.mlx` softmax tests (`softmax_mlx`, `softmaxAxis mlx looped fallback`) take the `.mlx_row` route, which runs `kg_ops_softmax_mlx` kernels outside this file. The `reduce_axis_mlx` and float-ordering reduce tests call stock MLX reduce. None of them use this file.

## Limits

- `qs_rms_norm_*` (native): `dispatchRmsNormMetal` always launches `tg_x = 256`, matching the kernel's 8 `sg_sums` slots. The `_mlx_` variants take `tg_x` from `mlxThreadgroupThreads`, which `mlxThreadgroupThreadsWithMax` caps at `min(pso_cap, array_cap)` with `array_cap` from `MLX_LOCAL_REDUCE_MAX_THREADS` (1024), the size of `local_sums[32]`. `rmsNormDims` returns an error at run time when the last dim `H` is not positive (`checkedPosDimU32`).
- `qs_rope_*`: the contracts take `x` with rank `Rank.range(2, 4)` and an `.inner_unit` layout (stride 1 on the innermost dim) and write a `.row_contiguous` `out`. `computeRopeDims` returns `error.InvalidShape` at run time for `base <= 0.0 or !std.math.isFinite(base)`, negative strides, and `dims > D or (dims & 1) != 0`.
- The tree reduce/softmax kernels declare `sg_buf[8]` and are always launched with `(256, 1, 1)` threads, so they rely on 8 simdgroups of 32.
- The `qs_reduce_axis_small_bf16` output dtype is `bfloat16_t`; the `_to_f32` variant writes `float`. `isReduceDTypePairSupported` refuses `int32 -> int32` with `op == .logsumexp` and refuses `.all` / `.any` for every pair; `reduceAxisRoute` returns `Error.InvalidDType` for them at run time.
- The `.unit` sidecar declares `backends = metal` only. `ropeRoute`, `reduceAxisRoute` and `softmaxAxisRoute` return `Error.UnsupportedOperation` off Metal. `rmsNorm` has a separate `.cuda` route (`dispatchRmsNormCuda`, compiled from `CUDA_RMS_NORM`, not this file); `rmsNormRoute` returns `Error.UnsupportedOperation` on `.hip, .rdna4_hsa`.
