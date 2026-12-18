-- Must be refused: an ill-typed theorem added with the kernel check off. It uses no axiom at
-- all, so only the kernel re-check catches it.
import Lean
open Lean Elab Command

set_option debug.skipKernelTC true in
run_cmd liftCoreM <| addDecl (.thmDecl {
  name := `Fixtures.SkipKernel.leak, levelParams := [], type := mkConst ``False,
  value := mkConst ``True.intro })
