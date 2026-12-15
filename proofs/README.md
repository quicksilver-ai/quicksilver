# Quicksilver Lean 4 Formal Equivalence & Barrier Soundness Proofs

Zero-dependency Lean 4 (`v4.32.2`) formal verification suite proving equivalence of Quicksilver's `MathOrder.mlx` dispatchers, tensor layout checks, homologous GPU kernel expression trees, and concurrent graph barrier scheduler against **explicitly pinned Stock MLX `0.33.0` sources** — and formally proving concrete counterexamples (`0 sorry`) wherever Quicksilver genuinely differs from Stock MLX or has a barrier hazard.

## Pinned Stock MLX Targets (`QuicksilverProofs/MlxVersion.lean`)

Every top-level theorem and counterexample is explicitly wrapped in `PinnedTo Mlx_v0_33_0_266a9bd01`:

1. **Primary target (`MLX_VERSION 0.33.0`):**
   - `semver`: `0.33.0` (`MLX_VERSION 0.33.0`)
   - `gitCommit`: `266a9bd0145351e3c5f95b8341a576ca1d61f1b9`
   - `gitDescribe`: `v0.32.4-160-g266a9bd01`
2. **Upstream reference mirror (`MLX_VERSION 0.33.0`, byte-identical across all 24 modeled Metal/C++ files):**
   - `semver`: `0.33.0` (`MLX_VERSION 0.33.0`)
   - `gitCommit`: `6f36d7e7e099bc7927a0ac62f77e32d2bfa9359b`
   - `gitDescribe`: `v0.32.5-28-g6f36d7e7e`

All 24 modeled Stock MLX C++ and Metal kernel files are pinned by exact SHA-256 digest in `QuicksilverProofs/MlxVersion.lean`. Verify pins anytime via:

```bash
python3 verify_mlx_pin.py --mlx-root /path/to/mlx
```

## Build & Verify

```bash
cd proofs
lake build
python3 verify_mlx_pin.py --mlx-root /path/to/mlx
```

## Module Overview

| Module | Scope | Key Proved Theorems | Proved Counterexamples / Bugs |
| :--- | :--- | :--- | :--- |
| `MlxVersion.lean` | Exact MLX commit & 24-file SHA-256 pins | `pin_266a9bd01_file_count`, `pin_digests_64_hex_chars`, `pin_paths_unique` | — |
| `HwPrimitives.lean` | Non-associative IEEE-754/BF16 `ExprTree` AST + opaque HW ops (zero FP algebraic axioms) | `evalExpr_congr` | — |
| `Layout.lean` | `isRowContiguous`, `isColContiguous`, `mlx_contiguous(allow_col_major)` | `isRowContiguous_equiv_positive`, `isColContiguous_equiv_positive`, `contiguous_alias_equiv_within_slack`, `layout_edge_cases_agree` | 3 (`zeroDim` row/col contiguity, `16384`-byte buffer slack) |
| `MatmulDispatch.lean` | BF16 `matmul` (`gemv`, `gemv_wide`, `thin_nax`, `splitk_nax`, `fused_nax`, batched) | `gemv_wide_klanes_equiv`, `splitK_implies_K_ge_5`, `splitKPartitionSize_equiv`, `fused_nax_tile_ultra_equiv`, `matmul_2d_ultra_equiv` | 6 (Ultra large-K splitK `bk=256 vs 512`, Max/Pro fused `bk=64`, Base tile, batched `gemv_wide`, 3D `batch=1` `thin_nax`, `M=1,N=1` `dot_product`) |
| `QmmDispatch.lean` | Q2/Q4-G64 `quantized_matmul` (`get_qmv_batch_limit`, `dispatch_qmm_t`, `split_k`, alignment) | `getQmvBatchLimit_equiv_gen15plus`, `useQmmIntNax_equiv`, `qmm_k_partitions_equiv`, `dispatch_qmm_t_equiv_aligned_nax` | 4 (`x_offset % 8 ≠ 0`, `N % 64 ≠ 0` SIMD splitK, `K ∈ {64, 128}` `qmv_quad`, `K % 512 ≠ 0` `affine_qmv`) |
| `SdpaDispatch.lean` | BF16 SDPA (`use_split`, `use_fallback`, `sdpa_vector_2pass` `blocks`, NAX split/full) | `splitNax_implies_sq_le_sk`, `shouldUseSplitNax_equiv`, `sdpa_2pass_blocks_equiv_all_skus`, `splitNaxBlocks_equiv_ultra_max_base`, `sdpa_dispatch_equiv_bf16_nax` | 3 (Pro `target_tgs=160 vs 320`, causal `SQ > SK` fallback, `D=192` unfused) |
| `HomologousKernels.lean` | Non-associative `ExprTree` + bounds for all 16 Scalar/SIMD & NAX kernel families | `gemv_wide_expr_equiv`, `affine_qmv_fast_q4_q2_equiv`, `affine_qmv_wide_q4_q2_equiv`, `rms_norm_expr_equiv`, `rope_expr_and_index_equiv`, `softmax_precise_expr_equiv`, `logaddexp_bf16_expr_equiv`, `splitk_accum_expr_equiv`, `sdpa_vector_2pass_reduce_equiv`, `thin_nax_clamped_bounds_safe`, `nax_swizzle_bijection_roundtrip`, `affine_qmm_t_nax_dequant_equiv`, `affine_qmm_t_int_nax_equiv`, `sdpa_split_reduce_equiv`, `attention_nax_causal_bounds` | 1 (`reduce_row` BF16 `simd_sum(bfloat)` vs `bfloat(simd_sum(float))`) |
| `BarrierSoundness.lean` | `scheduleConcurrentGraphWithPatchBufs`, `compactGraphArena`, Direct Output Binding, `ConcurrentBarrierTracker`, `QmmScratchPool` | `schedule_raw_war_waw_sound`, `sorted_wave_barrier_sound`, `compact_live_intervals_never_expired`, `directOutputBinding_preserves_conflicts`, `finishGraphReplay_sound_when_all_ops_tracked` | **3 CRITICAL CONCURRENCY BUGS** (`QmmScratchPool` Eager→Graph WAR race, Graph→Eager WAR/WAW race, `hasUnmodeledReplayAlias` missing `in_boxes` vs `ext_write_bufs` check) |
