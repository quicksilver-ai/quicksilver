-- Imports another fixture: a theorem of the imported module listed under this module is refused.
import Fixtures.DecideKernel

namespace Fixtures.Importer

theorem uses : 2^20 % 7 = 4 := Fixtures.DecideKernel.dk2

end Fixtures.Importer
