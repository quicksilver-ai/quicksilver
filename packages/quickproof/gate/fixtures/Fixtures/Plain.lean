-- `plain` and `em` must pass (em uses only the allowed axioms); `notThm` is not a theorem.
namespace Fixtures.Plain

theorem plain : 2 + 2 = 4 := rfl
theorem em (p : Prop) : p ∨ ¬p := Classical.em p
def notThm : Nat := 1

end Fixtures.Plain
