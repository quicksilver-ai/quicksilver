-- Must pass both the text guard and ProofGate.lean: maxRecDepth and maxHeartbeats only raise
-- elaboration limits, the way generated `decide +kernel` proofs need.
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.MaxRec

set_option maxRecDepth 4000 in
set_option maxHeartbeats 400000 in
theorem big : PairClaim .rms_norm ⟨100, 1⟩ := by decide +kernel

end Fixtures.MaxRec
