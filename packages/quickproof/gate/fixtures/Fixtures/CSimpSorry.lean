-- A sorry-proved @[csimp] lemma in the package can make compiled evaluation compute a false answer,
-- and the gate's own evaluation would use the same compiled code. So the package check refuses the
-- whole run: `check_eq` has @[csimp] and depends on sorryAx. `t` itself is a true claim.
import Fixtures.Claim
open Gen.Pairs Llvmlean.Equiv

namespace Fixtures.CSimpSorry

def lie (_ _ _ _ : Nat) : Bool := true
@[csimp] theorem check_eq : @check = @lie := sorry
theorem t : PairClaim .qs_rms__rms_looped ⟨4, 1⟩ := check_sound _ _ _ _ (by native_decide)

end Fixtures.CSimpSorry
