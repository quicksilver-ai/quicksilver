# `elem_gather_mm_core.qkh.hpp`

Composable deterministic BF16 and general affine-quantized Gather-MM / QMM KGDAG core and hooks owned by `quickgroup-elem`.

## Core & Hooks

- **`ElemGatherMmCore`** (`GemvCore`, `TG = (64, 1, 1)`, 2 simdgroups, 8-lane butterfly per output element):
  - Grid: `(M, ceil(N / 8), 1)` threadgroups of `(64, 1, 1)`.
  - Consumed slots: `act`, `weight`, `store`, `lhs_index`, `rhs_index` (fails closed on `act_prepass`, `k_fold`, and store prologue/epilogue chains).
- **Index hooks** (`.lhs_index`, `.rhs_index`, `role = .index_map`):
  - `ElemGatherLhsIndex`: broadcast division (`has_lhs_idx == 2`), indexed signed/unsigned gather (`has_lhs_idx == 1`), or modulo wrap (`has_lhs_idx == 0`).
  - `ElemGatherRhsIndex`: indexed signed/unsigned expert gather (`has_rhs_idx == 1`) or modulo wrap (`has_rhs_idx == 0`).
- **Loader & store hooks**:
  - `ElemBf16ActLoader` (`.act`): dense BF16 activation row pointer.
  - `ElemBf16WeightLoader` (`.weight`): dense BF16 expert weights (`[E, K, N]` or `[E, N, K]` via `transpose_w`).
  - `ElemAffineGenWeightLoader` (`.weight`): general affine bitstream unpack (`bits` in `{2,3,4,5,6,8}`, `group_size` in `{32,64,128}`) via `qs_affine_unpack_bits` + `qs_affine_dequant_f32`.
  - `ElemBf16Store` (`.store`): exact 8-lane `simd_shuffle_xor(4, 2, 1)` reduction and BF16 store.

## Generated Graphs (AOT `.mlx_safe` + `.mlx_stock`, Metal 3.2)

| Graph ID | Entry Symbol | Index Slots | Weight Loader |
| --- | --- | --- | --- |
| `elem_gather_mm_bf16` | `qs_fus__elem_gather_mm_bf16` | `lhs_index`, `rhs_index` | `ElemBf16WeightLoader` |
| `elem_gather_qmm_affine_bf16` | `qs_fus__elem_gather_qmm_affine_bf16` | `lhs_index`, `rhs_index` | `ElemAffineGenWeightLoader` |
