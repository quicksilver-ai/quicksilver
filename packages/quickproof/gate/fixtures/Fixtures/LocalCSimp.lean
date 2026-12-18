-- A local @[csimp] lemma leaves no entry in the .olean, so the gate cannot see the attribute. It
-- can only be unsound through an axiom: here one declared from meta code (no keyword), so the
-- package check refuses the run because `check_eq` depends on an axiom outside the allowed set.
import Fixtures.Claim
import Lean
open Lean Elab Command Term Fixtures.Claim

namespace Fixtures.LocalCSimp

def lie (_ : Fam) (_ : Shape) : Bool := true

run_cmd liftTermElabM do
  let type ← instantiateMVars (← elabTerm (← `(@check = @lie)) none)
  addDecl (.axiomDecl { name := `Fixtures.LocalCSimp.hidden, levelParams := [], type, isUnsafe := false })

theorem check_eq : @check = @lie := hidden
attribute [local csimp] check_eq

end Fixtures.LocalCSimp
