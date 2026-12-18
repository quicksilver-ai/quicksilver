-- The kind comes from the statement alone, and a proof may take any form whose native_decide
-- result evaluates a pinned check. Accepted: `weakened` (a lawful statement through
-- all_models_implies_lawful, so lawful), `wrapped` (check_sound under `id`) and `anyArgs`
-- (check_sound from a result on literal arguments). Refused: `direct` (native_decide on the claim
-- itself), `unpinned` (a result of a check function the pin does not give) and `badId` (a pair
-- whose constructor name has a character outside [A-Za-z0-9_]).
import Fixtures.Claim
open Gen.Pairs Llvmlean.Equiv Llvmlean.Lawful

namespace Fixtures.Heads

theorem weakened : LawfulPairClaim .qs_rms__rms_looped ⟨4, 1⟩ :=
  all_models_implies_lawful _ _ _ _ (check_sound _ _ _ _ (by native_decide))
theorem wrapped : PairClaim .qs_rms__rms_looped ⟨4, 1⟩ := id (check_sound _ _ _ _ (by native_decide))
theorem anyArgs : PairClaim .qs_rms__rms_looped ⟨4, 1⟩ :=
  check_sound _ _ _ _ (by native_decide : check 0 0 4 1 = true)
theorem direct : PairClaim .qs_rms__rms_looped ⟨4, 1⟩ := by native_decide
theorem unpinned : PairClaim .qs_rms__rms_looped ⟨4, 1⟩ :=
  check_sound _ _ _ _ (by native_decide : checkCopy 0 0 4 1 = true)
theorem badId : PairClaim .qs_bad' ⟨4, 1⟩ := check_sound _ _ _ _ (by native_decide)

end Fixtures.Heads
