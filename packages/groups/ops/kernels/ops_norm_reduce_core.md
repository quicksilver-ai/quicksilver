# ops_norm_reduce_core.qkh.hpp

Composable KGDAG cores and hooks for deterministic RMSNorm, RoPE, axis reduction, and axis softmax in `quickgroup-ops` (replaces standalone `qs_ops_norm_reduce.qk.hpp`).

## Kernels (30 AOT-generated Metal 3.2 units)

Every unit is precompiled at build time in both `.mlx_safe` (native default) and `.mlx_stock` (`mlx_*` ABI) modes (`rt_jit == 0`).

### 1. RMSNorm (6 units)
- Native (`OpsRmsNormNative{Bf16,F16,F32}Core`, `.minimal_tidx`, `sg_sums[8]`):
  - `qs_fus__ops_rms_norm_bf16` (16 B-aligned `uint4` single-pass register-cached path for `H <= 2048`, vectorized `uint4` loop for `H > 2048`, scalar fallback)
  - `qs_fus__ops_rms_norm_f16`
  - `qs_fus__ops_rms_norm_f32`
- MLX-order (`OpsRmsNormMlx{Bf16,F16,F32}Core`, `.full`, `local_sums[32]` + `local_inv_rms[1]`):
  - `qs_fus__ops_rms_norm_mlx_bf16` (single-pass 8 B-aligned `vec<bfloat, 4>` register-cached fast path for `H <= lsize * 4`, 0-ULP exact vs Stock MLX `rms_norm.metal`)
  - `qs_fus__ops_rms_norm_mlx_f16`
  - `qs_fus__ops_rms_norm_mlx_f32`
- **Slots:** `.in` = `OpsNorm{Bf16,F16,F32}InputLoader` (`x_in`, slot 0); `.store` = `OpsNorm{Bf16,F16,F32}WeightedStore` (`w_in` slot 1, `y_out` slot 2); params (`OpsRmsNormParams`, 16 B) at slot 3.
- **Consumed slots:** `MapConsumedSlots.direct` (refuses unconsumed `src_index`, `dst_index`, and store prologue/epilogue chains at validation time).

### 2. RoPE (8 units, 4 cores × 2 `.src_index` hooks)
- Native double-float IEEE-754 (`qs_rope_math.h`, zero hardware `sin`/`cos`/`exp2`; `OpsRopeNative{Bf16,F32}Core`, `.grid_3d`):
  - `qs_fus__ops_rope_bf16`, `qs_fus__ops_rope_f32` (`.src_index` = `OpsRopeStaticOffsetIndex`)
  - `qs_fus__ops_rope_dynamic_bf16`, `qs_fus__ops_rope_dynamic_f32` (`.src_index` = `OpsRopeDynamicOffsetIndex`)
- MLX-order (`OpsRopeMlx{Bf16,F32}Core`, `.grid_3d`, exact Stock MLX `rope.metal` order):
  - `qs_fus__ops_rope_mlx_bf16`, `qs_fus__ops_rope_mlx_f32` (`.src_index` = `OpsRopeStaticOffsetIndex`)
  - `qs_fus__ops_rope_dynamic_mlx_bf16`, `qs_fus__ops_rope_dynamic_mlx_f32` (`.src_index` = `OpsRopeDynamicOffsetIndex`)
- **Slots & buffer order:**
  - Static (`OpsRopeStaticParams`, 68 B): `x_in` (slot 0), `y_out` (slot 1), `params` (slot 2).
  - Dynamic (`OpsRopeDynamicParams`, 68 B): `offsets` (slot 0, from `.src_index`), `x_in` (slot 1), `y_out` (slot 2), `params` (slot 3).
  - 64-bit input strides (`x_sb`, `x_sh`, `x_ss`) are passed as `(lo: u32, hi: u32)` pairs (no `scalar_u64` in KGDAG `flat_params`).
- **Consumed slots:** `.src_index = true`, `.dst_index = false`, `.store_chain = false`.

### 3. Axis Reductions (10 units)
- Small path (`reduce_len <= 32`, `.grid_3d`, 1 thread per `(outer, inner)`, unrolled `R == 4` sum/mean):
  - `qs_fus__ops_reduce_axis_small_bf16`
  - `qs_fus__ops_reduce_axis_small_minmax_bf16` (0-`fptrunc` canonical `0x7FC0` NaN store)
  - `qs_fus__ops_reduce_axis_small_bf16_to_f32`
  - `qs_fus__ops_reduce_axis_small_f32`
  - `qs_fus__ops_reduce_axis_small_i32`
- Tree path (`reduce_len > 32`, `.minimal_tidx`, 256 threads = 8 simdgroups, `sg_buf[8]`):
  - `qs_fus__ops_reduce_axis_bf16`
  - `qs_fus__ops_reduce_axis_minmax_bf16` (0-`fptrunc` canonical `0x7FC0` NaN store)
  - `qs_fus__ops_reduce_axis_bf16_to_f32`
  - `qs_fus__ops_reduce_axis_f32`
  - `qs_fus__ops_reduce_axis_i32`
- **Slots:** `x_in` (slot 0), `y_out` (slot 1), `OpsReduceParams` (16 B, slot 2).

### 4. Axis Softmax (6 units)
- Small path (`reduce_len <= 32`, `.grid_3d`):
  - `qs_fus__ops_softmax_axis_small_bf16`, `qs_fus__ops_softmax_axis_small_bf16_to_f32`, `qs_fus__ops_softmax_axis_small_f32`
- Tree path (`reduce_len > 32`, `.minimal_tidx`, `sg_buf[8]`):
  - `qs_fus__ops_softmax_axis_bf16`, `qs_fus__ops_softmax_axis_bf16_to_f32`, `qs_fus__ops_softmax_axis_f32`
- **Slots:** `x_in` (slot 0), `y_out` (slot 1), `OpsReduceParams` (16 B, slot 2).

## Determinism & AIR Gates
- Zero floating-point atomics; deterministic ascending thread and simdgroup reduction orders.
- Hardware `sin`/`cos`/`exp2` calls are restricted to `OpsRopeMlxHelpers` (6 `sin`/`cos`, 3 `exp2`) and pinned in `packages/groups/kernel_groups_check.zig` (`HW_TRIG_ALLOWLIST`).
- `qs_fus__ops_reduce_axis_small_minmax_bf16` and `qs_fus__ops_reduce_axis_minmax_bf16` preserve the `#1190` AIR invariant (zero `fptrunc ... to bfloat`, `>= 2` canonical `0x7FC0` NaN stores) verified by `scripts/check-kernel-groups-aot.sh`.
