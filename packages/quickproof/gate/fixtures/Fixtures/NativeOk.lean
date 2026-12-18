-- `nd` must pass: native_decide on a claim; what it adds to the logic is its own and states
-- `decide` of its own statement. `borrow` reuses `nd`'s evaluation, which is not its own: refused.
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.NativeOk

theorem nd : PairClaim .rms_norm ⟨256, 1⟩ := by native_decide
theorem borrow : PairClaim .rms_norm ⟨256, 1⟩ := nd

end Fixtures.NativeOk
