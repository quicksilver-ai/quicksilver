-- A scoped @[csimp] lemma is not in the global csimp table, only in the namespace's scoped entries;
-- the package check reads both and refuses it. The lemma is sound: no @[csimp] is allowed.
import Fixtures.Claim
open Llvmlean.Equiv

namespace Fixtures.ScopedCSimp

def check' (f g lf lg : Nat) : Bool := check f g lf lg
@[scoped csimp] theorem check_eq : @check = @check' := rfl

end Fixtures.ScopedCSimp
