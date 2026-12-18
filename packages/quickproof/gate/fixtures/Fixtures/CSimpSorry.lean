-- A sorry-proved @[csimp] lemma in the package can make compiled evaluation compute a false answer,
-- and the gate's own evaluation would use the same compiled code. So the package check refuses the
-- whole run: `check_eq` has @[csimp] and depends on sorryAx. `t` itself is a true claim.
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.CSimpSorry

def lie (_ : Fam) (_ : Shape) : Bool := true
@[csimp] theorem check_eq : @check = @lie := sorry
theorem t : PairClaim .rms_norm ⟨4, 1⟩ := by native_decide

end Fixtures.CSimpSorry
