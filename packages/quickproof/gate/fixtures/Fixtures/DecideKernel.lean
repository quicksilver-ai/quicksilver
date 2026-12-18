-- Must pass: `decide +kernel`, the per-shape proof style. No ofReduceBool, nothing added to the logic.
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.DecideKernel

theorem dk1 : PairClaim .rms_norm ⟨50, 1⟩ := by decide +kernel
theorem dk2 : PairClaim .gemv ⟨20, 1⟩ := by decide +kernel

end Fixtures.DecideKernel
