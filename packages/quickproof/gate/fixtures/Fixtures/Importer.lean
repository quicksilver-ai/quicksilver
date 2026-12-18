-- Imports another fixture: a theorem of the imported module listed under this module is refused.
import Fixtures.DecideKernel
open Gen.Pairs Llvmlean.Equiv

namespace Fixtures.Importer

theorem uses : PairClaim .qs_gemv_op0__gemv_t ⟨20, 1⟩ := check_sound _ _ _ _ (by decide)

end Fixtures.Importer
