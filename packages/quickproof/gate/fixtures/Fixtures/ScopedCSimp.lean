-- A scoped @[csimp] lemma is not in the global csimp table, only in the namespace's scoped entries;
-- the package check reads both and refuses it. The lemma is sound: no @[csimp] is allowed.
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.ScopedCSimp

def check' (f : Fam) (s : Shape) : Bool := check f s
@[scoped csimp] theorem check_eq : @check = @check' := rfl

end Fixtures.ScopedCSimp
