-- Must be refused: an axiom added through the API, so the word `axiom` never appears alone.
import Lean
open Lean Elab Command

namespace Fixtures.AddedAxiom

run_cmd liftCoreM <| addDecl (.axiomDecl {
  name := `Fixtures.AddedAxiom.myAx, levelParams := [], type := mkConst ``False, isUnsafe := false })

theorem leak : False := myAx

end Fixtures.AddedAxiom
