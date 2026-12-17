/-
  ObligationBindings.lean — Declarative @[obligation] and @[model] registrations for
  QuicksilverProofs modules (Epic #238, VL-B #241).

  Separates code-discharging obligations (which MUST reference AST-extracted definitions
  from `QuicksilverProofs.Generated*`) from hand-written specification/model theorems
  (which are tagged `@[model]` and NEVER discharge code obligations).
-/

import QuicksilverProofs.Obligation
import QuicksilverProofs.MlxVersion
import QuicksilverProofs.HwPrimitives
import QuicksilverProofs.Layout
import QuicksilverProofs.MatmulDispatch
import QuicksilverProofs.QmmDispatch
import QuicksilverProofs.SdpaDispatch
import QuicksilverProofs.HomologyLib
import QuicksilverProofs.HomologousKernels
import QuicksilverProofs.BarrierSoundness
import QuicksilverProofs.ReplayValidity
import QuicksilverProofs.GuardContract
import QuicksilverProofs.Protocols
import QuicksilverProofs.SchedulerProtocol
import QuicksilverProofs.SchedulerTrace
import QuicksilverProofs.MathOrder
import QuicksilverProofs.Quickpack

/-! ### Code Obligations (`@[obligation]` — backed by `QuicksilverProofs.Generated*`) -/

attribute [obligation "guards.pair_correct"
    QuicksilverProofs.Guards.pair]
  QuicksilverProofs.Guards.pair_correct

attribute [obligation "guards.ext_correct"
    QuicksilverProofs.Guards.ext]
  QuicksilverProofs.Guards.ext_correct

attribute [obligation "guards.kept_correct"
    QuicksilverProofs.Guards.kept]
  QuicksilverProofs.Guards.kept_correct

attribute [obligation "math_order.fp8_nearest_even"
    QuicksilverProofs.MathOrder.roundMantissa]
  QuicksilverProofs.MathOrder.fp8_nearest_even

attribute [obligation "math_order.fp8_normal_roundtrip"
    QuicksilverProofs.MathOrder.roundMantissa]
  QuicksilverProofs.MathOrder.fp8_normal_roundtrip

attribute [obligation "math_order.thread_count"
    QuicksilverProofs.MathOrder.threads]
  QuicksilverProofs.MathOrder.thread_count

attribute [obligation "math_order.variance_order"
    QuicksilverProofs.MathOrder.squareStep]
  QuicksilverProofs.MathOrder.variance_order

attribute [obligation "math_order.layer_order"
    QuicksilverProofs.MathOrder.affine
    QuicksilverProofs.MathOrder.meanStep
    QuicksilverProofs.MathOrder.inverse]
  QuicksilverProofs.MathOrder.layer_order

attribute [obligation "math_order.cast_position_matters"
    QuicksilverProofs.MathOrder.affine]
  QuicksilverProofs.MathOrder.cast_position_matters

attribute [obligation "math_order.gated_order"
    QuicksilverProofs.MathOrder.dotStep
    QuicksilverProofs.MathOrder.decay
    QuicksilverProofs.MathOrder.correction
    QuicksilverProofs.MathOrder.project
    QuicksilverProofs.MathOrder.update]
  QuicksilverProofs.MathOrder.gated_order

attribute [obligation "math_order.segment_order"
    QuicksilverProofs.MathOrder.segmentStep]
  QuicksilverProofs.MathOrder.segment_order

attribute [obligation "math_order.masked_order"
    QuicksilverProofs.MathOrder.maskedStep]
  QuicksilverProofs.MathOrder.masked_order

attribute [obligation "math_order.quant_order"
    QuicksilverProofs.MathOrder.quantStep]
  QuicksilverProofs.MathOrder.quant_order

attribute [obligation "math_order.dense_decode_order"
    QuicksilverProofs.MathOrder.decodeValue
    QuicksilverProofs.MathOrder.decodeScale]
  QuicksilverProofs.MathOrder.dense_decode_order

attribute [obligation "math_order.rms_order"
    QuicksilverProofs.MathOrder.rmsScale
    QuicksilverProofs.MathOrder.rmsVectorScale
    QuicksilverProofs.MathOrder.zigRmsScale
    QuicksilverProofs.MathOrder.rmsInv]
  QuicksilverProofs.MathOrder.rms_order

attribute [obligation "math_order.rope_order"
    QuicksilverProofs.MathOrder.rotateLeft
    QuicksilverProofs.MathOrder.rotateRight]
  QuicksilverProofs.MathOrder.rope_order

attribute [obligation "math_order.softmax_order"
    QuicksilverProofs.MathOrder.softScale
    QuicksilverProofs.MathOrder.softExp]
  QuicksilverProofs.MathOrder.softmax_order

attribute [obligation "math_order.attention_order"
    QuicksilverProofs.MathOrder.attentionSum
    QuicksilverProofs.MathOrder.attentionValue]
  QuicksilverProofs.MathOrder.attention_order

attribute [obligation "math_order.gemv_order"
    QuicksilverProofs.MathOrder.gemvDistances
    QuicksilverProofs.MathOrder.gemvStep]
  QuicksilverProofs.MathOrder.gemv_order

attribute [obligation "math_order.qmm_order"
    QuicksilverProofs.MathOrder.qmmDistances
    QuicksilverProofs.MathOrder.qmmStep
    QuicksilverProofs.MathOrder.affineWeight]
  QuicksilverProofs.MathOrder.qmm_order

attribute [obligation "math_order.threefry_schedule"
    QuicksilverProofs.MathOrder.hostRotations
    QuicksilverProofs.MathOrder.metalRotations]
  QuicksilverProofs.MathOrder.threefry_schedule

/-! ### Specification / Model Theorems (`@[model]` — NEVER discharge code obligations) -/

-- Pure arithmetic models in MathOrder.lean
attribute [model "math_order.dispatch_order"] QuicksilverProofs.MathOrder.dispatch_order
attribute [model "math_order.lane_order"] QuicksilverProofs.MathOrder.lane_order
attribute [model "math_order.packed_nibble"] QuicksilverProofs.MathOrder.packed_nibble
attribute [model "math_order.packed_byte"] QuicksilverProofs.MathOrder.packed_byte
attribute [model "math_order.counter_pair"] QuicksilverProofs.MathOrder.counter_pair

-- Layout models (hand-transcribed)
attribute [model "layout.isRowContiguous_equiv_all"] QuicksilverProofs.Layout.isRowContiguous_equiv_all
attribute [model "layout.isColContiguous_equiv_all"] QuicksilverProofs.Layout.isColContiguous_equiv_all
attribute [model "layout.contiguous_alias_equiv_all"] QuicksilverProofs.Layout.contiguous_alias_equiv_all
attribute [model "layout.layout_edge_cases_agree"] QuicksilverProofs.Layout.layout_edge_cases_agree
attribute [model "layout.expertRowBound"] QuicksilverProofs.Layout.expertRowBound
attribute [model "layout.kvAppendBound"] QuicksilverProofs.Layout.kvAppendBound

-- BarrierSoundness & ReplayValidity models
attribute [model "barrier.schedule_raw_war_waw_sound"] QuicksilverProofs.BarrierSoundness.schedule_raw_war_waw_sound
attribute [model "barrier.sorted_wave_barrier_sound"] QuicksilverProofs.BarrierSoundness.sorted_wave_barrier_sound
attribute [model "barrier.compact_live_intervals_never_expired"] QuicksilverProofs.BarrierSoundness.compact_live_intervals_never_expired
attribute [model "barrier.directOutputBinding_preserves_conflicts"] QuicksilverProofs.BarrierSoundness.directOutputBinding_preserves_conflicts
attribute [model "barrier.stepEagerOp_sound_all"] QuicksilverProofs.BarrierSoundness.stepEagerOp_sound_all
attribute [model "barrier.finishGraphReplay_sound_when_all_ops_tracked"] QuicksilverProofs.BarrierSoundness.finishGraphReplay_sound_when_all_ops_tracked
attribute [model "barrier.qmm_slabpool_eager_graph_sound"] QuicksilverProofs.BarrierSoundness.qmm_slabpool_eager_graph_sound
attribute [model "barrier.qmm_slabpool_graph_eager_sound"] QuicksilverProofs.BarrierSoundness.qmm_slabpool_graph_eager_sound
attribute [model "barrier.unmodeled_in_ext_alias_rejected_sound"] QuicksilverProofs.BarrierSoundness.unmodeled_in_ext_alias_rejected_sound
attribute [model "barrier.retained_write_rejected"] QuicksilverProofs.BarrierSoundness.retained_write_rejected
attribute [model "barrier.pair_write_rejected"] QuicksilverProofs.BarrierSoundness.pair_write_rejected

-- Dispatch models (hand-transcribed)
attribute [model "dispatch.matmul.gemv_wide_klanes_equiv"] QuicksilverProofs.MatmulDispatch.gemv_wide_klanes_equiv
attribute [model "dispatch.matmul.splitk_nax_tile_equiv_all_skus"] QuicksilverProofs.MatmulDispatch.splitk_nax_tile_equiv_all_skus
attribute [model "dispatch.matmul.splitKPartitionSize_equiv"] QuicksilverProofs.MatmulDispatch.splitKPartitionSize_equiv
attribute [model "dispatch.matmul.fused_nax_tile_equiv_all_skus"] QuicksilverProofs.MatmulDispatch.fused_nax_tile_equiv_all_skus
attribute [model "dispatch.matmul.gemv_wide_predicate_equiv"] QuicksilverProofs.MatmulDispatch.gemv_wide_predicate_equiv
attribute [model "dispatch.matmul.matmul_dispatch_equiv_all_skus"] QuicksilverProofs.MatmulDispatch.matmul_dispatch_equiv_all_skus
attribute [model "dispatch.matmul.matmul_wave11_all_six_former_counterexamples_fixed"] QuicksilverProofs.MatmulDispatch.matmul_wave11_all_six_former_counterexamples_fixed

attribute [model "dispatch.qmm.getQmvBatchLimit_equiv_gen15plus"] QuicksilverProofs.QmmDispatch.getQmvBatchLimit_equiv_gen15plus
attribute [model "dispatch.qmm.useQmmIntNax_equiv"] QuicksilverProofs.QmmDispatch.useQmmIntNax_equiv
attribute [model "dispatch.qmm.qmm_k_partitions_equiv"] QuicksilverProofs.QmmDispatch.qmm_k_partitions_equiv
attribute [model "dispatch.qmm.dispatch_qmv_equiv_gen15plus"] QuicksilverProofs.QmmDispatch.dispatch_qmv_equiv_gen15plus
attribute [model "dispatch.qmm.dispatch_qmm_t_equiv_wave11_nax"] QuicksilverProofs.QmmDispatch.dispatch_qmm_t_equiv_wave11_nax
attribute [model "dispatch.qmm.qmm_wave11_former_counterexamples_1_3_4_fixed"] QuicksilverProofs.QmmDispatch.qmm_wave11_former_counterexamples_1_3_4_fixed
attribute [model "dispatch.qmm.counterexample_qmm_unaligned_N_simd_splitk"] QuicksilverProofs.QmmDispatch.counterexample_qmm_unaligned_N_simd_splitk

attribute [model "dispatch.sdpa.splitNax_implies_sq_le_sk"] QuicksilverProofs.SdpaDispatch.splitNax_implies_sq_le_sk
attribute [model "dispatch.sdpa.shouldUseSplitNax_equiv"] QuicksilverProofs.SdpaDispatch.shouldUseSplitNax_equiv
attribute [model "dispatch.sdpa.sdpa_2pass_blocks_equiv_all_skus"] QuicksilverProofs.SdpaDispatch.sdpa_2pass_blocks_equiv_all_skus
attribute [model "dispatch.sdpa.splitNaxBlocks_equiv_all_skus"] QuicksilverProofs.SdpaDispatch.splitNaxBlocks_equiv_all_skus
attribute [model "dispatch.sdpa.sdpa_dispatch_equiv_bf16_nax_all_skus"] QuicksilverProofs.SdpaDispatch.sdpa_dispatch_equiv_bf16_nax_all_skus
attribute [model "dispatch.sdpa.sdpa_wave11_former_counterexamples_fixed"] QuicksilverProofs.SdpaDispatch.sdpa_wave11_former_counterexamples_fixed

-- HomologyLib library lemmas (models)
attribute [model "homology_lib.foldl_append"] QuicksilverProofs.HomologyLib.foldl_append
attribute [model "homology_lib.foldl_congr_step"] QuicksilverProofs.HomologyLib.foldl_congr_step
attribute [model "homology_lib.foldl_congr"] QuicksilverProofs.HomologyLib.foldl_congr
attribute [model "homology_lib.foldl_map_eq"] QuicksilverProofs.HomologyLib.foldl_map_eq
attribute [model "homology_lib.map_foldl_range_congr"] QuicksilverProofs.HomologyLib.map_foldl_range_congr
attribute [model "homology_lib.simdSumF32_range_congr"] QuicksilverProofs.HomologyLib.simdSumF32_range_congr
attribute [model "homology_lib.simdMaxF32_range_congr"] QuicksilverProofs.HomologyLib.simdMaxF32_range_congr
attribute [model "homology_lib.flatMap_range_mul"] QuicksilverProofs.HomologyLib.flatMap_range_mul
attribute [model "homology_lib.chunkedStridedRange_eq_stridedRange"] QuicksilverProofs.HomologyLib.chunkedStridedRange_eq_stridedRange
attribute [model "homology_lib.stridedRange_foldl_eq_chunked"] QuicksilverProofs.HomologyLib.stridedRange_foldl_eq_chunked
attribute [model "homology_lib.range_map_stride_eq_stridedRange"] QuicksilverProofs.HomologyLib.range_map_stride_eq_stridedRange
attribute [model "homology_lib.range_map_stride32_eq_stridedRange"] QuicksilverProofs.HomologyLib.range_map_stride32_eq_stridedRange
attribute [model "homology_lib.stridedRange_singleton"] QuicksilverProofs.HomologyLib.stridedRange_singleton
attribute [model "homology_lib.expr_ne_of_size_ne"] QuicksilverProofs.HomologyLib.expr_ne_of_size_ne

-- HomologousKernels hand-transcribed models (explicitly @[model], NEVER discharge code)
attribute [model "homologous_kernels.dot_product_bf16_single_block"] QuicksilverProofs.HomologousKernels.dot_product_bf16_single_block_equiv_pinned
attribute [model "homologous_kernels.gemv_wide"] QuicksilverProofs.HomologousKernels.gemv_wide_expr_equiv_pinned
attribute [model "homologous_kernels.gemv_mlx_all_K"] QuicksilverProofs.HomologousKernels.gemv_mlx_kernel_all_K_equiv_pinned
attribute [model "homologous_kernels.gemv_m1_nt_aligned"] QuicksilverProofs.HomologousKernels.gemv_m1_nt_aligned_equiv_pinned
attribute [model "homologous_kernels.counterexample_gemv_m1_nt_tail_padding"] QuicksilverProofs.HomologousKernels.counterexample_gemv_m1_nt_tail_padding_pinned
attribute [model "homologous_kernels.gemv_t"] QuicksilverProofs.HomologousKernels.gemv_t_expr_equiv_pinned
attribute [model "homologous_kernels.affine_qmv_fast_q4"] QuicksilverProofs.HomologousKernels.affine_qmv_fast_q4_equiv_pinned
attribute [model "homologous_kernels.affine_qmv_fast_q2"] QuicksilverProofs.HomologousKernels.affine_qmv_fast_q2_equiv_pinned
attribute [model "homologous_kernels.affine_qmv_wide_q4"] QuicksilverProofs.HomologousKernels.affine_qmv_wide_q4_equiv_pinned
attribute [model "homologous_kernels.affine_qmv_wide_q2"] QuicksilverProofs.HomologousKernels.affine_qmv_wide_q2_equiv_pinned
attribute [model "homologous_kernels.rms_norm_bf16_looped"] QuicksilverProofs.HomologousKernels.rms_norm_bf16_looped_equiv_pinned
attribute [model "homologous_kernels.rms_norm_bf16_single_row_aligned"] QuicksilverProofs.HomologousKernels.rms_norm_bf16_single_row_aligned_equiv_pinned
attribute [model "homologous_kernels.counterexample_rms_norm_bf16_single_row_tail"] QuicksilverProofs.HomologousKernels.counterexample_rms_norm_bf16_single_row_tail_pinned
attribute [model "homologous_kernels.rms_norm_mlx_f32_looped"] QuicksilverProofs.HomologousKernels.rms_norm_mlx_f32_looped_equiv_pinned
attribute [model "homologous_kernels.rms_norm_mlx_f32_single_row_aligned"] QuicksilverProofs.HomologousKernels.rms_norm_mlx_f32_single_row_aligned_equiv_pinned
attribute [model "homologous_kernels.counterexample_rms_norm_f32_differs"] QuicksilverProofs.HomologousKernels.counterexample_rms_norm_f32_differs_from_mlx_pinned
attribute [model "homologous_kernels.rope_mlx_bf16"] QuicksilverProofs.HomologousKernels.rope_mlx_bf16_equiv_pinned
attribute [model "homologous_kernels.counterexample_rope_f32_differs"] QuicksilverProofs.HomologousKernels.counterexample_rope_f32_differs_from_mlx_pinned
attribute [model "homologous_kernels.softmax_precise_single_row"] QuicksilverProofs.HomologousKernels.softmax_precise_single_row_equiv_pinned
attribute [model "homologous_kernels.softmax_precise_looped"] QuicksilverProofs.HomologousKernels.softmax_precise_looped_equiv_pinned
attribute [model "homologous_kernels.softmax_nonprecise_bf16"] QuicksilverProofs.HomologousKernels.softmax_nonprecise_bf16_equiv_pinned
attribute [model "homologous_kernels.reduce_row_bf16"] QuicksilverProofs.HomologousKernels.reduce_row_bf16_equiv_pinned
attribute [model "homologous_kernels.reduce_small_bf16"] QuicksilverProofs.HomologousKernels.reduce_small_bf16_equiv_pinned
attribute [model "homologous_kernels.log1p_f32"] QuicksilverProofs.HomologousKernels.log1p_f32_equiv_pinned
attribute [model "homologous_kernels.logaddexp_f32"] QuicksilverProofs.HomologousKernels.logaddexp_f32_equiv_pinned
attribute [model "homologous_kernels.log1p_bf16"] QuicksilverProofs.HomologousKernels.log1p_bf16_equiv_pinned
attribute [model "homologous_kernels.logaddexp_bf16"] QuicksilverProofs.HomologousKernels.logaddexp_bf16_equiv_pinned
attribute [model "homologous_kernels.splitk_accum"] QuicksilverProofs.HomologousKernels.splitk_accum_equiv_pinned
attribute [model "homologous_kernels.sdpa_vector_2pass_1"] QuicksilverProofs.HomologousKernels.sdpa_vector_2pass_1_equiv_pinned
attribute [model "homologous_kernels.sdpa_vector_2pass_2"] QuicksilverProofs.HomologousKernels.sdpa_vector_2pass_2_equiv_pinned
attribute [model "homologous_kernels.counterexample_sdpa_2pass_2_nonmult32"] QuicksilverProofs.HomologousKernels.counterexample_sdpa_2pass_2_nonmult32_pinned
attribute [model "homologous_kernels.thin_nax"] QuicksilverProofs.HomologousKernels.thin_nax_equiv_pinned
attribute [model "homologous_kernels.nax_gemm_loop"] QuicksilverProofs.HomologousKernels.nax_gemm_loop_equiv_pinned
attribute [model "homologous_kernels.splitk_nax_and_fused_nax"] QuicksilverProofs.HomologousKernels.splitk_nax_and_fused_nax_equiv_pinned
attribute [model "homologous_kernels.affine_qmm_t_nax_q4_q2"] QuicksilverProofs.HomologousKernels.affine_qmm_t_nax_q4_q2_equiv_pinned
attribute [model "homologous_kernels.affine_qmm_t_int_nax"] QuicksilverProofs.HomologousKernels.affine_qmm_t_int_nax_equiv_pinned
attribute [model "homologous_kernels.attention_nax_all"] QuicksilverProofs.HomologousKernels.attention_nax_all_equiv_pinned

-- Quickpack policy models
attribute [model "quickpack.canonical_twice"] QuicksilverProofs.Quickpack.canonical_twice
attribute [model "quickpack.untouched_pin"] QuicksilverProofs.Quickpack.untouched_pin
attribute [model "quickpack.shared_pin"] QuicksilverProofs.Quickpack.shared_pin
attribute [model "quickpack.frozen_preserves"] QuicksilverProofs.Quickpack.frozen_preserves
attribute [model "quickpack.offline_plan"] QuicksilverProofs.Quickpack.offline_plan
attribute [model "quickpack.frozen_invalid"] QuicksilverProofs.Quickpack.frozen_invalid
attribute [model "quickpack.unknown_rejected"] QuicksilverProofs.Quickpack.unknown_rejected
attribute [model "quickpack.first_wins"] QuicksilverProofs.Quickpack.first_wins
attribute [model "quickpack.winner_sound"] QuicksilverProofs.Quickpack.winner_sound
attribute [model "quickpack.override_last"] QuicksilverProofs.Quickpack.override_last
attribute [model "quickpack.override_miss"] QuicksilverProofs.Quickpack.override_miss
attribute [model "quickpack.exact_source"] QuicksilverProofs.Quickpack.exact_source
attribute [model "quickpack.range_sound"] QuicksilverProofs.Quickpack.range_sound
attribute [model "quickpack.release_exists"] QuicksilverProofs.Quickpack.release_exists
attribute [model "quickpack.highest_compatible"] QuicksilverProofs.Quickpack.highest_compatible
attribute [model "quickpack.sharing_exact"] QuicksilverProofs.Quickpack.sharing_exact
attribute [model "quickpack.rejected_keeps_roots"] QuicksilverProofs.Quickpack.rejected_keeps_roots
attribute [model "quickpack.offline_exact"] QuicksilverProofs.Quickpack.offline_exact
attribute [model "quickpack.patch_revokes"] QuicksilverProofs.Quickpack.patch_revokes
attribute [model "quickpack.interrupted"] QuicksilverProofs.Quickpack.interrupted
attribute [model "quickpack.switched"] QuicksilverProofs.Quickpack.switched
attribute [model "quickpack.stale_after_rollback"] QuicksilverProofs.Quickpack.stale_after_rollback
attribute [model "quickpack.protected_survive"] QuicksilverProofs.Quickpack.protected_survive

-- Protocols models
attribute [model "protocols.frozen_preserves"] QuicksilverProofs.Protocols.frozen_preserves
attribute [model "protocols.leases_survive"] QuicksilverProofs.Protocols.leases_survive
attribute [model "protocols.incomplete_preserves"] QuicksilverProofs.Protocols.incomplete_preserves
attribute [model "protocols.build_requires_exact_approval"] QuicksilverProofs.Protocols.build_requires_exact_approval
attribute [model "protocols.signals_increase"] QuicksilverProofs.Protocols.signals_increase
attribute [model "protocols.retire_after_completion"] QuicksilverProofs.Protocols.retire_after_completion
attribute [model "protocols.abort_preserves"] QuicksilverProofs.Protocols.abort_preserves
attribute [model "protocols.activation_safe"] QuicksilverProofs.Protocols.activation_safe
attribute [model "protocols.no_double_commit"] QuicksilverProofs.Protocols.no_double_commit
attribute [model "protocols.nibble_roundtrip"] QuicksilverProofs.Protocols.nibble_roundtrip

-- SchedulerProtocol & SchedulerTrace models
attribute [model "scheduler.init_wellFormed"] QuicksilverProofs.SchedulerProtocol.init_wellFormed
attribute [model "scheduler.step_preserves_wellFormed"] QuicksilverProofs.SchedulerProtocol.step_preserves_wellFormed
attribute [model "scheduler.replay_preserves_wellFormed"] QuicksilverProofs.SchedulerProtocol.replay_preserves_wellFormed
attribute [model "scheduler.strictlyDecreasing_unique"] QuicksilverProofs.SchedulerProtocol.strictlyDecreasing_unique
attribute [model "scheduler.trace_signals_unique"] QuicksilverProofs.SchedulerProtocol.trace_signals_unique
attribute [model "scheduler.trace_timeline_bounded"] QuicksilverProofs.SchedulerProtocol.trace_timeline_bounded
attribute [model "scheduler.poisoned_blocks_acquire"] QuicksilverProofs.SchedulerProtocol.poisoned_blocks_acquire
attribute [model "scheduler.no_two_simultaneous_recordings"] QuicksilverProofs.SchedulerProtocol.no_two_simultaneous_recordings
attribute [model "scheduler.overflow_blocks_acquire"] QuicksilverProofs.SchedulerProtocol.overflow_blocks_acquire
attribute [model "scheduler.no_double_commit_inflight"] QuicksilverProofs.SchedulerProtocol.no_double_commit_inflight
attribute [model "scheduler.commit_advances_timeline"] QuicksilverProofs.SchedulerProtocol.commit_advances_timeline
attribute [model "scheduler.abort_preserves_timeline"] QuicksilverProofs.SchedulerProtocol.abort_preserves_timeline
attribute [model "scheduler.retire_requires_terminal"] QuicksilverProofs.SchedulerProtocol.retire_requires_terminal
attribute [model "scheduler.failure_poisons_timeline"] QuicksilverProofs.SchedulerProtocol.failure_poisons_timeline
attribute [model "scheduler.reset_requires_all_idle"] QuicksilverProofs.SchedulerProtocol.reset_requires_all_idle

attribute [model "scheduler_trace.stepRecord_preserves_wellFormed"] QuicksilverProofs.SchedulerTrace.stepRecord_preserves_wellFormed
attribute [model "scheduler_trace.replayTraceAux_preserves_wellFormed"] QuicksilverProofs.SchedulerTrace.replayTraceAux_preserves_wellFormed
attribute [model "scheduler_trace.replayTrace_sound"] QuicksilverProofs.SchedulerTrace.replayTrace_sound
attribute [model "scheduler_trace.vertical_slice_corrected_accepted"] QuicksilverProofs.SchedulerTrace.vertical_slice_corrected_accepted
attribute [model "scheduler_trace.vertical_slice_double_acquire_rejected"] QuicksilverProofs.SchedulerTrace.vertical_slice_double_acquire_rejected
attribute [model "scheduler_trace.vertical_slice_repeated_signal_rejected"] QuicksilverProofs.SchedulerTrace.vertical_slice_repeated_signal_rejected
attribute [model "scheduler_trace.vertical_slice_premature_retire_rejected"] QuicksilverProofs.SchedulerTrace.vertical_slice_premature_retire_rejected
attribute [model "scheduler_trace.vertical_slice_poisoned_reuse_rejected"] QuicksilverProofs.SchedulerTrace.vertical_slice_poisoned_reuse_rejected
attribute [model "scheduler_trace.vertical_slice_reset_recovery_accepted"] QuicksilverProofs.SchedulerTrace.vertical_slice_reset_recovery_accepted
attribute [model "scheduler_trace.vertical_slice_overflow_rejected"] QuicksilverProofs.SchedulerTrace.vertical_slice_overflow_rejected
attribute [model "scheduler_trace.vertical_slice_double_commit_rejected"] QuicksilverProofs.SchedulerTrace.vertical_slice_double_commit_rejected
attribute [model "scheduler_trace.vertical_slice_stale_ticket_rejected"] QuicksilverProofs.SchedulerTrace.vertical_slice_stale_ticket_rejected
