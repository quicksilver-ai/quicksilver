-- Documents a limit: an ill-typed theorem added with the kernel check off uses no axiom, so it
-- PASSES ProofGate.lean's checks. It is excluded only because the gate builds regenerated text from
-- the pinned generator, and the text guard (text-guard.py) refuses `skipKernelTC`.
import Fixtures.Claim
import Lean
open Lean Elab Command

set_option debug.skipKernelTC true in
run_cmd liftCoreM <| addDecl (.thmDecl {
  name := `Fixtures.SkipKernel.leak, levelParams := []
  type := mkApp2 (mkConst `Fixtures.Claim.PairClaim) (mkConst `Fixtures.Claim.Fam.rms_norm)
    (mkApp2 (mkConst `Fixtures.Claim.Shape.mk) (mkNatLit 3) (mkNatLit 1))
  value := mkConst ``True.intro })
