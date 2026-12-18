-- A theorem module that imports the malformed pair tables, so a test pin can name one of them.
import Fixtures.BadFam
open Gen.Pairs Llvmlean.Equiv

namespace Fixtures.FamUser

theorem t : PairClaim .qs_rms__rms_looped ⟨4, 1⟩ := check_sound _ _ _ _ (by decide)

end Fixtures.FamUser
