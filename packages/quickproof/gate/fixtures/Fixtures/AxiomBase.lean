-- Lemmas that use an added axiom and sorry. They are never listed in a manifest: AxiomUser's
-- theorems reach them only through an import, so only a transitive axiom walk refuses those.
namespace Fixtures.AxiomBase

axiom baseAx : False
theorem viaAx : False := baseAx
theorem viaSorry : False := sorry
theorem viaAx2 : False := viaAx

end Fixtures.AxiomBase
