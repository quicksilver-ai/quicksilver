-- Must pass: `decide +kernel` for the check. No ofReduceBool, nothing added to the logic.
import Fixtures.Claim
open Gen.Pairs Llvmlean.Equiv

namespace Fixtures.DecideKernel

theorem dk1 : PairClaim .qs_rms__rms_looped ⟨50, 1⟩ := check_sound _ _ _ _ (by decide +kernel)
theorem dk2 : PairClaim .qs_gemv_op0__gemv_t ⟨20, 1⟩ := check_sound _ _ _ _ (by decide +kernel)

end Fixtures.DecideKernel
