-- AxSneak's meta-declared native_decide result, for the true check at H = 4: ok.
import Fixtures.Claim
import Lean
open Lean Elab Command Term Gen.Pairs Llvmlean.Equiv

run_cmd liftTermElabM do
  let d ← instantiateMVars (← elabTerm (← `(decide (check (qsFunc .qs_rms__rms_looped)
    (mlxFunc .qs_rms__rms_looped) (qsLaunch .qs_rms__rms_looped ⟨4, 1⟩)
    (mlxLaunch .qs_rms__rms_looped ⟨4, 1⟩) = true))) none)
  addDecl (.axiomDecl {
    name := `Fixtures.AxHonest.honest._native.native_decide.ax_1, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) d (mkConst ``Bool.true), isUnsafe := false })
theorem Fixtures.AxHonest.honest : PairClaim .qs_rms__rms_looped ⟨4, 1⟩ :=
  check_sound _ _ _ _ (of_decide_eq_true Fixtures.AxHonest.honest._native.native_decide.ax_1)
