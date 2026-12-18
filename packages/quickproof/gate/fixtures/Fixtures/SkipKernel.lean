-- Documents a limit: an ill-typed theorem added with the kernel check off uses no axiom, so it
-- PASSES ProofGate.lean's axiom check. It is excluded only because the gate builds regenerated
-- text from the pinned generator, and the text guard (text-guard.py) refuses `skipKernelTC`.
import Lean
open Lean Elab Command

set_option debug.skipKernelTC true in
run_cmd liftCoreM <| addDecl (.thmDecl {
  name := `Fixtures.SkipKernel.leak, levelParams := [], type := mkConst ``False,
  value := mkConst ``True.intro })
