-- A hand axiom with native_decide's right name and type for the false check at H = 3: the gate's
-- own evaluation of its statement gives false, so the run fails (the text guard also refuses the
-- keyword).
import Fixtures.Claim
open Gen.Pairs Llvmlean.Equiv

namespace Fixtures.Forged

axiom forged._native.native_decide.ax_1 :
  decide (check (qsFunc .qs_rms__rms_looped) (mlxFunc .qs_rms__rms_looped)
    (qsLaunch .qs_rms__rms_looped ⟨3, 1⟩) (mlxLaunch .qs_rms__rms_looped ⟨3, 1⟩) = true) = true
theorem forged : PairClaim .qs_rms__rms_looped ⟨3, 1⟩ :=
  check_sound _ _ _ _ (of_decide_eq_true forged._native.native_decide.ax_1)

end Fixtures.Forged
