import Lean
import QuicksilverProofs

open Lean in
run_cmd do
  let env ← getEnv
  let allowed := [`propext, `Classical.choice, `Quot.sound]
  let mut count : Nat := 0
  let mut required := [`QuicksilverProofs.Layout.expertRowBound,
               `QuicksilverProofs.Layout.kvAppendBound,
               `QuicksilverProofs.MathOrder.threefry_schedule,
               `QuicksilverProofs.MathOrder.counter_pair,
               `QuicksilverProofs.MathOrder.rms_order,
               `QuicksilverProofs.MathOrder.rope_order,
               `QuicksilverProofs.MathOrder.softmax_order,
               `QuicksilverProofs.MathOrder.attention_order,
               `QuicksilverProofs.MathOrder.gemv_order,
               `QuicksilverProofs.MathOrder.qmm_order,
               `QuicksilverProofs.MathOrder.layer_order,
               `QuicksilverProofs.MathOrder.gated_order,
               `QuicksilverProofs.MathOrder.fp8_nearest_even,
               `QuicksilverProofs.MathOrder.thread_count,
               `QuicksilverProofs.MathOrder.variance_order,
               `QuicksilverProofs.MathOrder.segment_order,
               `QuicksilverProofs.MathOrder.masked_order,
               `QuicksilverProofs.MathOrder.quant_order,
               `QuicksilverProofs.MathOrder.dense_decode_order,
               `QuicksilverProofs.Guards.pair_correct,
               `QuicksilverProofs.Guards.ext_correct,
               `QuicksilverProofs.Guards.kept_correct,
               `QuicksilverProofs.BarrierSoundness.retained_write_rejected,
               `QuicksilverProofs.BarrierSoundness.pair_write_rejected,
               `QuicksilverProofs.BarrierSoundness.unmodeled_in_ext_alias_rejected_sound,
               `QuicksilverProofs.Quickpack.canonical_twice,
               `QuicksilverProofs.Quickpack.untouched_pin,
               `QuicksilverProofs.Quickpack.shared_pin,
               `QuicksilverProofs.Quickpack.frozen_preserves,
               `QuicksilverProofs.Quickpack.offline_plan,
               `QuicksilverProofs.Quickpack.frozen_invalid,
               `QuicksilverProofs.Quickpack.unknown_rejected,
               `QuicksilverProofs.Quickpack.first_wins,
               `QuicksilverProofs.Quickpack.winner_sound,
               `QuicksilverProofs.Quickpack.override_last,
               `QuicksilverProofs.Quickpack.override_miss,
               `QuicksilverProofs.Quickpack.exact_source,
               `QuicksilverProofs.Quickpack.range_sound,
               `QuicksilverProofs.Quickpack.release_exists,
               `QuicksilverProofs.Quickpack.highest_compatible,
               `QuicksilverProofs.Quickpack.sharing_exact,
               `QuicksilverProofs.Quickpack.rejected_keeps_roots,
               `QuicksilverProofs.Quickpack.offline_exact,
               `QuicksilverProofs.Quickpack.patch_revokes,
               `QuicksilverProofs.Quickpack.interrupted,
               `QuicksilverProofs.Quickpack.switched,
               `QuicksilverProofs.Quickpack.stale_after_rollback,
               `QuicksilverProofs.Quickpack.protected_survive,
               `QuicksilverProofs.Protocols.frozen_preserves,
               `QuicksilverProofs.Protocols.leases_survive,
               `QuicksilverProofs.Protocols.incomplete_preserves,
               `QuicksilverProofs.Protocols.build_requires_exact_approval,
               `QuicksilverProofs.Protocols.signals_increase,
               `QuicksilverProofs.Protocols.retire_after_completion,
               `QuicksilverProofs.Protocols.abort_preserves,
               `QuicksilverProofs.Protocols.activation_safe,
               `QuicksilverProofs.Protocols.no_double_commit,
               `QuicksilverProofs.Protocols.nibble_roundtrip,
               `QuicksilverProofs.SchedulerProtocol.init_wellFormed,
               `QuicksilverProofs.SchedulerProtocol.step_preserves_wellFormed,
               `QuicksilverProofs.SchedulerProtocol.replay_preserves_wellFormed,
               `QuicksilverProofs.SchedulerProtocol.strictlyDecreasing_unique,
               `QuicksilverProofs.SchedulerProtocol.trace_signals_unique,
               `QuicksilverProofs.SchedulerProtocol.trace_timeline_bounded,
               `QuicksilverProofs.SchedulerProtocol.poisoned_blocks_acquire,
               `QuicksilverProofs.SchedulerProtocol.no_two_simultaneous_recordings,
               `QuicksilverProofs.SchedulerProtocol.overflow_blocks_acquire,
               `QuicksilverProofs.SchedulerProtocol.no_double_commit_inflight,
               `QuicksilverProofs.SchedulerProtocol.commit_advances_timeline,
               `QuicksilverProofs.SchedulerProtocol.abort_preserves_timeline,
               `QuicksilverProofs.SchedulerProtocol.retire_requires_terminal,
               `QuicksilverProofs.SchedulerProtocol.failure_poisons_timeline,
               `QuicksilverProofs.SchedulerProtocol.reset_requires_all_idle,
               `QuicksilverProofs.SchedulerTrace.stepRecord_preserves_wellFormed,
               `QuicksilverProofs.SchedulerTrace.replayTraceAux_preserves_wellFormed,
               `QuicksilverProofs.SchedulerTrace.replayTrace_sound,
               `QuicksilverProofs.SchedulerTrace.vertical_slice_corrected_accepted,
               `QuicksilverProofs.SchedulerTrace.vertical_slice_double_acquire_rejected,
               `QuicksilverProofs.SchedulerTrace.vertical_slice_repeated_signal_rejected,
               `QuicksilverProofs.SchedulerTrace.vertical_slice_premature_retire_rejected,
               `QuicksilverProofs.SchedulerTrace.vertical_slice_poisoned_reuse_rejected,
               `QuicksilverProofs.SchedulerTrace.vertical_slice_reset_recovery_accepted,
               `QuicksilverProofs.SchedulerTrace.vertical_slice_overflow_rejected,
               `QuicksilverProofs.SchedulerTrace.vertical_slice_double_commit_rejected,
               `QuicksilverProofs.SchedulerTrace.vertical_slice_stale_ticket_rejected,
               `QuicksilverProofs.HomologyLib.foldl_append,
               `QuicksilverProofs.HomologyLib.foldl_congr_step,
               `QuicksilverProofs.HomologyLib.foldl_congr,
               `QuicksilverProofs.HomologyLib.foldl_map_eq,
               `QuicksilverProofs.HomologyLib.map_foldl_range_congr,
               `QuicksilverProofs.HomologyLib.simdSumF32_range_congr,
               `QuicksilverProofs.HomologyLib.simdMaxF32_range_congr,
               `QuicksilverProofs.HomologyLib.flatMap_range_mul,
               `QuicksilverProofs.HomologyLib.chunkedStridedRange_eq_stridedRange,
               `QuicksilverProofs.HomologyLib.stridedRange_foldl_eq_chunked,
               `QuicksilverProofs.HomologyLib.range_map_stride_eq_stridedRange,
               `QuicksilverProofs.HomologyLib.range_map_stride32_eq_stridedRange,
               `QuicksilverProofs.HomologyLib.stridedRange_singleton,
               `QuicksilverProofs.HomologyLib.expr_ne_of_size_ne,
               `QuicksilverProofs.HomologyLib.hk_equiv_shape_self_test,
               `QuicksilverProofs.HomologyLib.hk_equiv_chunked_self_test,
               `QuicksilverProofs.HomologyLib.hk_counterexample_shape_self_test]
  if (← IO.getEnv "QL_INPUT").isSome then
    required := `QuicksilverProofs.MathOrder.stock_rms_order :: required
  else
    IO.eprintln "INCOMPLETE: QL_INPUT unset — stock_rms_order (upstream MLX comparison) unverified"
  for name in required do
    unless (env.find? name).any (fun c => c.isTheorem) do
      throwError "missing theorem {name}"
    if let some info := env.find? name then
      for ref in info.type.getUsedConstants do
        if ref.getPrefix == name.getPrefix then
          IO.println s!"QUICKLEAN_LINK {ref} {name}"
  let parseHomology? (ty : Expr) : Option (String × String × String) :=
    match ty.getAppFn, ty.getAppArgs with
    | .const ``QuicksilverProofs.HomologyLib.HomologyProved _,
        #[_, .lit (.strVal qs), .lit (.strVal mlx), _] =>
      some (qs, mlx, "proved")
    | .const ``QuicksilverProofs.HomologyLib.HomologyCounterexample _,
        #[_, .lit (.strVal qs), .lit (.strVal mlx), _] =>
      some (qs, mlx, "differs-by-design")
    | _, _ => none
  if let some info := env.find? `QuicksilverProofs.HomologyLib.hk_equiv_shape_self_test then
    unless parseHomology? info.type == some ("qs_self_test", "mlx_self_test", "proved") do
      throwError "HomologyProved marker extraction self-test failed"
  if let some info := env.find? `QuicksilverProofs.HomologyLib.hk_counterexample_shape_self_test then
    unless parseHomology? info.type == some ("qs_diff_self_test", "mlx_diff_self_test", "differs-by-design") do
      throwError "HomologyCounterexample marker extraction self-test failed"
  for (name, info) in env.constants do
    if !(`QuicksilverProofs).isPrefixOf name then continue
    if let .axiomInfo _ := info then throwError "custom axiom {name}"
    if let .thmInfo _ := info then
      count := count + 1
      for ax in ← collectAxioms name do
        unless allowed.contains ax do throwError "{name} depends on forbidden axiom {ax}"
      if !(`QuicksilverProofs.HomologyLib).isPrefixOf name then
        if let some (qs, mlx, status) := parseHomology? info.type then
          IO.println s!"QUICKLEAN_HOMOLOGY {qs} {mlx} {status} {name}"
  if count == 0 then throwError "empty proof audit"
  logInfo m!"Audited {count} declarations in QuicksilverProofs"
