-- `plain` and `em` must pass (em uses only the allowed axioms); `notThm` is not a theorem;
-- `notClaim` is a theorem whose statement is not in claim form.
import Fixtures.Claim
open Gen.Pairs Llvmlean.Equiv

namespace Fixtures.Plain

theorem plain : PairClaim .qs_rms__rms_looped ⟨4, 1⟩ := check_sound _ _ _ _ rfl
theorem em : PairClaim .qs_gemv_op0__gemv_t ⟨4, 2⟩ := check_sound _ _ _ _ (by
  have _ := Classical.em True
  rfl)
def notThm : Nat := 1
theorem notClaim : 2 + 2 = 4 := rfl

end Fixtures.Plain
