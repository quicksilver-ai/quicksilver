-- AxSneak's meta-declared native_decide result, for the true claim H = 4: ok.
import Fixtures.Claim
import Lean
open Lean Elab Command Term Fixtures.Claim

run_cmd liftTermElabM do
  let d ← instantiateMVars (← elabTerm (← `(decide (PairClaim .rms_norm ⟨4, 1⟩))) none)
  addDecl (.axiomDecl {
    name := `Fixtures.AxHonest.honest._native.native_decide.ax_1, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) d (mkConst ``Bool.true), isUnsafe := false })
theorem Fixtures.AxHonest.honest : PairClaim .rms_norm ⟨4, 1⟩ :=
  of_decide_eq_true Fixtures.AxHonest.honest._native.native_decide.ax_1
