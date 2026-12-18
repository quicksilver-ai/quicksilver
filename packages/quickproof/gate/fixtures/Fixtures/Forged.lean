-- A hand axiom with native_decide's right name and type for the false claim H = 3: the gate's own
-- evaluation of its statement gives false, so the run fails (the text guard also refuses the
-- keyword).
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.Forged

axiom forged._native.native_decide.ax_1 : decide (PairClaim .rms_norm ⟨3, 1⟩) = true
theorem forged : PairClaim .rms_norm ⟨3, 1⟩ := of_decide_eq_true forged._native.native_decide.ax_1

end Fixtures.Forged
