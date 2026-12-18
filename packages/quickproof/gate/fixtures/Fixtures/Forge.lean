-- Hand-declared axioms that imitate native_decide's, each for the false claim H = 3.
-- `wrongName` uses bv_decide's name and `wrongType` the right name with another type: the gate
-- refuses both. `forged` has the right name and type: the gate's own evaluation of its statement
-- gives false, so it is refused too (the text guard also refuses the keyword).
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.Forge

axiom wrongName._native.bv_decide.ax_1 : decide (PairClaim .rms_norm ⟨3, 1⟩) = true
theorem wrongName : PairClaim .rms_norm ⟨3, 1⟩ := of_decide_eq_true wrongName._native.bv_decide.ax_1

axiom wrongType._native.native_decide.ax_1 : False
theorem wrongType : PairClaim .rms_norm ⟨3, 1⟩ := wrongType._native.native_decide.ax_1.elim

axiom forged._native.native_decide.ax_1 : decide (PairClaim .rms_norm ⟨3, 1⟩) = true
theorem forged : PairClaim .rms_norm ⟨3, 1⟩ := of_decide_eq_true forged._native.native_decide.ax_1

end Fixtures.Forge
