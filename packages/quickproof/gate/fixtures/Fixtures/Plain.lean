-- `plain` and `em` must pass (em uses only the allowed axioms); `notThm` is not a theorem;
-- `notClaim` is a theorem whose statement is not in claim form.
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.Plain

theorem plain : PairClaim .rms_norm ⟨4, 1⟩ := rfl
theorem em : PairClaim .gemv ⟨4, 2⟩ := by
  have _ := Classical.em True
  rfl
def notThm : Nat := 1
theorem notClaim : 2 + 2 = 4 := rfl

end Fixtures.Plain
