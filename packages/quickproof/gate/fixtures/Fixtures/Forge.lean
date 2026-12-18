-- Hand-declared axioms that imitate native_decide's, each for the false claim H = 3.
-- `wrongName` uses bv_decide's name and `wrongType` the right name with another type: neither has
-- native_decide's form, so the package check fails the run on both.
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.Forge

axiom wrongName._native.bv_decide.ax_1 : decide (PairClaim .rms_norm ⟨3, 1⟩) = true
theorem wrongName : PairClaim .rms_norm ⟨3, 1⟩ := of_decide_eq_true wrongName._native.bv_decide.ax_1

axiom wrongType._native.native_decide.ax_1 : False
theorem wrongType : PairClaim .rms_norm ⟨3, 1⟩ := wrongType._native.native_decide.ax_1.elim

end Fixtures.Forge
