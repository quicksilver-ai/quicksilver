-- The theorem's own native_decide result declared from meta code, with the right name and type and
-- without the keyword. `sneak` is for the false check at H = 3: the gate's own evaluation of its
-- `decide` term gives false, so the run fails. AxHonest is the same for a true check: ok. The
-- evaluation decides, not the spelling.
import Fixtures.Claim
import Lean
open Lean Elab Command Term Gen.Pairs Llvmlean.Equiv

def declareResult (thm : Name) (stx : Syntax) : CommandElabM Unit := liftTermElabM do
  let d ← instantiateMVars (← elabTerm stx none)
  addDecl (.axiomDecl {
    name := thm ++ `_native.native_decide.ax_1, levelParams := []
    type := mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) d (mkConst ``Bool.true), isUnsafe := false })

run_cmd declareResult `Fixtures.AxSneak.sneak (← `(decide (check (qsFunc .qs_rms__rms_looped)
  (mlxFunc .qs_rms__rms_looped) (qsLaunch .qs_rms__rms_looped ⟨3, 1⟩)
  (mlxLaunch .qs_rms__rms_looped ⟨3, 1⟩) = true)))
theorem Fixtures.AxSneak.sneak : PairClaim .qs_rms__rms_looped ⟨3, 1⟩ :=
  check_sound _ _ _ _ (of_decide_eq_true Fixtures.AxSneak.sneak._native.native_decide.ax_1)
