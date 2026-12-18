-- The generated forms, which must pass: `nd` (all models) and `law` (lawful models) prove their
-- check with native_decide, whose result is the theorem's own and states `decide` of a pinned
-- check. `viaExact` is the same term built by a tactic. `borrow` reuses `nd`'s evaluation, which
-- is not its own: refused.
import Fixtures.Claim
open Gen.Pairs Llvmlean.Equiv Llvmlean.Lawful

namespace Fixtures.NativeOk

theorem nd : PairClaim .qs_rms__rms_looped ⟨256, 1⟩ := check_sound _ _ _ _ (by native_decide)
theorem law : LawfulPairClaim .qs_gemv_op0__gemv_t ⟨5, 1⟩ := check_sound_lawful _ _ _ _ (by native_decide)
theorem viaExact : PairClaim .qs_rms__rms_looped ⟨8, 1⟩ := by
  exact check_sound _ _ _ _ (by native_decide)
theorem borrow : PairClaim .qs_rms__rms_looped ⟨256, 1⟩ :=
  check_sound _ _ _ _ (of_decide_eq_true nd._native.native_decide.ax_1_1)

end Fixtures.NativeOk
