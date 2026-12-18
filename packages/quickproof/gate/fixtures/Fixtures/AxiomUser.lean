-- Must be refused: each theorem uses no axiom directly, only a lemma from another module that
-- does (two steps away for `deep`).
import Fixtures.AxiomBase

namespace Fixtures.AxiomUser

theorem viaImport : False := Fixtures.AxiomBase.viaAx
theorem viaImportSorry : False := Fixtures.AxiomBase.viaSorry
theorem deep : False := Fixtures.AxiomBase.viaAx2

end Fixtures.AxiomUser
