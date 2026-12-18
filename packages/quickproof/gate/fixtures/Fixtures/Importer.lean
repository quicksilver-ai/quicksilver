-- Imports another fixture: a theorem of the imported module listed under this module is refused.
import Fixtures.DecideKernel
open Fixtures.Claim

namespace Fixtures.Importer

theorem uses : PairClaim .gemv ⟨20, 1⟩ := Fixtures.DecideKernel.dk2

end Fixtures.Importer
