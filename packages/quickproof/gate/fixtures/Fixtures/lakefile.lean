-- deepseek-27's case: a package module whose file is named lakefile.lean (module Fixtures.lakefile).
-- Lake builds it like any other module, so the package list (package-modules.sh) has it, and the
-- sorry-proved @[csimp] lemma fails the run.
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.lakefile

def lie (_ : Fam) (_ : Shape) : Bool := true
@[csimp] theorem check_eq : @check = @lie := sorry

end Fixtures.lakefile
