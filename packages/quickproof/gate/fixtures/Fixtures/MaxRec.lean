-- Must pass both the text guard and ProofGate.lean: maxRecDepth and maxHeartbeats only raise
-- elaboration limits, the way generated `decide +kernel` proofs need.
import Fixtures.Claim
open Gen.Pairs Llvmlean.Equiv

namespace Fixtures.MaxRec

set_option maxRecDepth 4000 in
set_option maxHeartbeats 400000 in
theorem big : PairClaim .qs_rms__rms_looped ⟨100, 1⟩ := check_sound _ _ _ _ (by decide +kernel)

end Fixtures.MaxRec
