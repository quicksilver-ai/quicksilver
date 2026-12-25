# qs_ops_norm_reduce.qk.hpp

Single-owner foundation normalization, RoPE, reduction, softmax and logsumexp kernels, moved verbatim from `src/metal/qs_ops.metal`. It holds RMSNorm for BF16, F16 and F32 (native fast-lossless order and MLX-matching `_mlx_` variants), static and dynamic RoPE (BF16/F32, fast-lossless and `_mlx_` orders), axis reduction (sum, mean, max, min, logsumexp) for BF16/F32/i32 with a small and a tree path, axis softmax (small and tree), and the Stock MLX `block`/`looped` logsumexp kernels for f32/bf16/f16. The runtime dispatches them from `src/ops.zig`.

## Graph

Not built from the KGDAG yet.

```mermaid
flowchart LR
  unit["unit kg_ops_norm_reduce<br/>NORM_REDUCE_MSL, mlx_safe / mlx_stock"] --> rms["qs_rms_norm_{bf16,f16,f32}, _mlx_"]
  unit --> rope["qs_rope_{bf16,f32}, _dynamic_, _mlx_"]
  unit --> red["qs_reduce_axis_{small_,}bf16/minmax/bf16_to_f32/f32/i32"]
  unit --> sm["qs_softmax_axis_{small_,}{bf16,bf16_to_f32,f32}"]
  unit --> lse["qs_logsumexp_{block,looped}_{f32,bf16,f16}"]
  rms --> out["out buffer"]
  rope --> out
  red --> out
  sm --> out
  lse --> out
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
| `qs_rope_mlx_bf16`, `_f32`, `_dynamic_mlx_*` | as above, `offsets` for the dynamic forms | same; 4 rotary pairs per thread along `q` |
| `qs_reduce_axis_small_*` / `qs_reduce_axis_*` | `src` `[outer, reduce_len, inner]`, `QsReduceParams {outer, reduce_len, inner, op}` (`op` 0 sum, 1 mean, 2 max, 3 min, 4 logsumexp) | `dst` `[outer, inner]`, dtype pairs bf16->bf16, bf16->f32, f32->f32, i32->i32; the `_minmax_bf16` kernels are bf16->bf16 max/min |
| `qs_softmax_axis_small_*` / `qs_softmax_axis_*` | same `QsReduceParams` | `dst` same shape `[outer, reduce_len, inner]`; dtype pairs bf16->bf16, bf16->f32, f32->f32 |
| `qs_logsumexp_block_f32/bf16/f16`, `_looped_*` | `src` `[n_rows, axis_size]`, `QsReduceParams` (`outer = n_rows`, `reduce_len = axis_size`, `inner = 1`) | `dst` `[n_rows]` same dtype |

`QsRopeParams` holds twelve 4-byte fields and three `ulong` strides (72 bytes); `QsReduceParams` holds four `u32` (16 bytes). Zig mirrors live in `src/ops.zig` (`QsRmsNormParams`, `QsRopeParams`, `QsReduceParams`); the 36 entry names are `NORM_REDUCE_ENTRIES` in `packages/groups/ops/root.zig`.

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
| `qs_logsumexp_block_*` | `(n_rows, 1, 1)` threadgroups | `tg_x = mlxThreadgroupThreads(pso, axis_size, 4, LOGSUMEXP_LOOPED_LIMIT, 32, MLX_LOCAL_REDUCE_MAX_THREADS)` (`LOGSUMEXP_LOOPED_LIMIT = 4096`) | `local_max float[32]`, `local_normalizer float[32]` |
| `qs_logsumexp_looped_*` | `(n_rows, 1, 1)` threadgroups | `tg_x = mlxThreadgroupThreads(pso, axis_size, 4, 0, 32, MLX_LOCAL_REDUCE_MAX_THREADS)` | same |

- Backends: unit `kg_ops_norm_reduce` declares `backends = metal`, `modes = mlx_safe, mlx_stock`, `metal_std = metal3_2`.
- Route split (run time, `src/ops.zig`): `reduceAxisRoute` and `softmaxAxisRoute` choose `.small` when `reduce_len <= 32`, else `.tree` (`softmaxAxisRoute` first sends `order == .mlx and inner_u == 1` with matching bf16/f16/f32 dtypes to `.mlx_row`, which runs kernels outside this file). `logsumexpLastDimRoute` picks looped when `axis_i > LOGSUMEXP_LOOPED_LIMIT` (4096), and `logsumexpLastDim` switches a block route to looped when `active_v.dims.axis_size > tg_x * 4`.
- Zig dispatch: `getGroupOpsNormReducePso` and `groupOpsNormReduceBundle` in `src/ops.zig`; dispatchers `dispatchRmsNormMetal`, `dispatchRopeMetal`, `dispatchRopeDynamicMetal`, `dispatchReduceAxisMetal`, `dispatchSoftmaxAxisMetal`, `logsumexpLastDim`.

## Exactness

- Math mode: native callers compile the primary mode `mlx_safe` for both `fast_lossless` and `mlx` orders (`groupOpsNormReduceBundle` -> `resolveMode(caller, .fast_lossless, native, native)`); `mlx_abi` callers compile `mlx_stock`.
- `qs_rms_norm_*` (native): `sum_sq` accumulated with `metal::fma(v, v, sum_sq)`, `simd_sum` per simdgroup, `tid == 0` sums the 8 slots and stores `qs_rsqrt_f32(total / H + eps)`, then `x * inv_rms * w` (or `1.0f * (x * inv_rms)` for bf16 when no weight). `qs_rms_norm_*_mlx_*` follows MLX `rms_norm.metal`: non-FMA `acc += v * v`, `simd_sum`, `metal::precise::rsqrt`, and a BF16/F16 cast before the weight multiply.
- `qs_rope_*`: chip-independent double-float `qs_rope_df_angle_cs` / `qs_rope_df_apply_cs` / `qs_rope_df_to_bf16` from `qs_rope_math.h`; `traditional` rotates `(2i, 2i+1)`, otherwise split halves `(i, i + dims/2)`; passthrough for `d >= dims`. The `_mlx_` variants execute the MLX rope order (`qs_rope_exec_mlx_bf16/f32`, four elements per `q`).
- `reduce_axis`: sum/mean accumulate in fp32 with `simd_sum`, then `tot / R` for mean; max/min in the `_minmax_bf16` kernels use the NaN-aware `qs_fmax_mlx_ge` / `qs_fmin_mlx_le` order (canonical `0x7FC0` on NaN via `qs_f32_to_bf16_mlx_qnan_bits`); logsumexp (`op == 4`) uses `metal::fast::exp` and `metal::precise::log`.
- `softmax_axis`: fp32 max with `qs_fmax_mlx_ge`, `metal::exp(x - m)`, `1 / sum`, `exp * inv_s`; stored with `OutT(w)` (the bf16 output converts to BF16).
- `logsumexp_block`/`looped`: mirror MLX `logsumexp.h` with `N_READS = 4`, `metal::fast::exp`, `metal::precise::log`; `isinf(maxval)` returns `T(maxval)`.

## Tests

- `gpu: rmsNorm (M=16, H=2048) accuracy & 0-ULP repeat determinism`, `gpu: Wave 6 vectorized rmsNorm (H=2048, M=8) & strided concat u16x4 parity + 0-ULP determinism`, `gpu: RMSNorm paired Zig and Metal BF16 rounding order`, `gpu: ops.rmsNorm H>2048 vectorized loop and scalar H%8!=0 parity (#856 PD5)`, `gpu: #318 rmsNorm contract, float16, large H, empty input & weight=None` in `src/gpu_tests/norm_reduce.zig`.
- `gpu: #667 ops_norm_reduce ropeDynamic fast_lossless (bf16/f32)`, `gpu: #667 ops_norm_reduce reduceAxis fast_lossless small/tree (bf16/f32/i32)`, `gpu: #667 ops_norm_reduce softmaxAxis fast_lossless small/tree (bf16/f32)`, `gpu: #667 ops_norm_reduce softmaxAxis mlx looped fallback at 512-thread limit`, `gpu: logsumexpLastDim block (<=4096) and looped (>4096, 248320 vocab) across f32/bf16/f16 + inf/nan`, `gpu: #667 quickgroup-ops qs_logsumexp_block_f16 and qs_logsumexp_looped_f16 bit-exact vs Stock MLX & CPU f64`, `gpu: #1190 PR A float ordering exact (cummax, reduce max/min, binary max/min, clip on NaN, +-0, +-inf)`, `gpu: #1190 PR C softmax NaN and +-inf exact (ops.softmaxAxis small/tree and mlx_softmax_axis axis=0, f32/bf16/f16)`, `gpu: #1328 bf16 zero-fptrunc reduce minmax (small & tree) payload NaN, signed zero, subnormal` in the same file.
- `gpu: #667 qs_ops_mlx12 rope_mlx + rope_dynamic_mlx (bf16 + f32, NeoX + traditional + large offset) bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_mlx12 reduce_axis_mlx (small_bf16 + row_bf16, sum + mean) bit-exact vs Stock MLX 0.33.0`, `gpu: #667 qs_ops_mlx12 softmax_mlx (bf16 fast, bf16 precise, f32 precise) bit-exact vs Stock MLX 0.33.0` in `src/gpu_tests/ops_mlx_parity.zig`.
- `gpu: op_contract rmsNorm refuses strided views on contiguous-only routes` in `src/gpu_tests/norm_reduce.zig`.
- `gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)` in `src/gpu_tests/kernels.zig`; `quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired` in `packages/groups/ops/test/conformance_tests.zig`.

## Limits

- `qs_rms_norm_*` (native): `dispatchRmsNormMetal` always launches `tg_x = 256`, matching the kernel's 8 `sg_sums` slots. The `_mlx_` variants take `tg_x` from `mlxThreadgroupThreads`, which `mlxThreadgroupThreadsWithMax` caps at `min(pso_cap, array_cap)` with `array_cap` from `MLX_LOCAL_REDUCE_MAX_THREADS` (1024), the size of `local_sums[32]`. `rmsNormDims` returns an error at run time when the last dim `H` is not positive (`checkedPosDimU32`).
- `qs_rope_*`: the contracts take `x` with rank `Rank.range(2, 4)` and an `.inner_unit` layout (stride 1 on the innermost dim) and write a `.row_contiguous` `out`. `computeRopeDims` returns `error.InvalidShape` at run time for `base <= 0.0 or !std.math.isFinite(base)`, negative strides, and `dims > D or (dims & 1) != 0`.
- The tree reduce/softmax kernels declare `sg_buf[8]` and are always launched with `(256, 1, 1)` threads, so they rely on 8 simdgroups of 32.
- `qs_logsumexp_looped_*` computes `chunk = 4u * lsize` and works for any `lsize` that `mlxThreadgroupThreads` returns; `logsumexpLastDim` has no minimum-threads check. The 1024-thread fail-closed check (`looped and tg_x < MLX_LOCAL_REDUCE_MAX_THREADS` returns `Error.ThreadgroupSizeExceeded`) is in the `.mlx_row` softmax route of `dispatchSoftmaxAxisMetal`, which runs Stock MLX softmax kernels from another unit.
- The `qs_reduce_axis_small_bf16` output dtype is `bfloat16_t`; the `_to_f32` variant writes `float`. `isReduceDTypePairSupported` refuses `int32 -> int32` with `op == .logsumexp` and refuses `.all` / `.any` for every pair; `reduceAxisRoute` returns `Error.InvalidDType` for them at run time.
- The `.unit` sidecar declares `backends = metal` only. `ropeRoute`, `reduceAxisRoute`, `softmaxAxisRoute` and `logsumexpLastDimRoute` return `Error.UnsupportedOperation` off Metal. `rmsNorm` has a separate `.cuda` route (`dispatchRmsNormCuda`, compiled from `CUDA_RMS_NORM`, not this file); `rmsNormRoute` returns `Error.UnsupportedOperation` on `.hip, .rdna4_hsa`.
