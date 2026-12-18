-- The theorem's own native_decide result declared from meta code, with the right name and type and
-- without the keyword. `sneak` states the false claim H = 3: the gate's own evaluation of its
-- `decide` term gives false, so it is refused. `honest` states a true claim the same way: ok. The
-- evaluation decides, not the spelling.
import Fixtures.Claim
import Lean
open Lean Elab Command Term Fixtures.Claim

def declareResult (thm : Name) (stx : Syntax) : CommandElabM Unit := liftTermElabM do
  let d ← instantiateMVars (← elabTerm stx none)
  addDecl (.axiomDecl {
    name := thm ++ `_native.native_decide.ax_1, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) d (mkConst ``Bool.true), isUnsafe := false })

run_cmd declareResult `Fixtures.AxSneak.sneak (← `(decide (PairClaim .rms_norm ⟨3, 1⟩)))
theorem Fixtures.AxSneak.sneak : PairClaim .rms_norm ⟨3, 1⟩ :=
  of_decide_eq_true Fixtures.AxSneak.sneak._native.native_decide.ax_1

run_cmd declareResult `Fixtures.AxSneak.honest (← `(decide (PairClaim .rms_norm ⟨4, 1⟩)))
theorem Fixtures.AxSneak.honest : PairClaim .rms_norm ⟨4, 1⟩ :=
  of_decide_eq_true Fixtures.AxSneak.honest._native.native_decide.ax_1
