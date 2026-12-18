-- Must pass both the text guard and the axiom check: maxRecDepth and maxHeartbeats only raise
-- elaboration limits, the way generated `decide +kernel` proofs need.
namespace Fixtures.MaxRec

set_option maxRecDepth 4000 in
set_option maxHeartbeats 400000 in
theorem big : (List.range 100).foldl (· + ·) 0 = 4950 := by decide +kernel

end Fixtures.MaxRec
