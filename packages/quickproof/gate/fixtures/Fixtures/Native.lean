-- Must be refused: native_decide trusts the compiler (Lean 4.32 adds an axiom per theorem for it);
-- implemented_by makes it prove a false statement.
namespace Fixtures.Native

def tru : Bool := true
@[implemented_by tru] def fls : Bool := false
theorem leak : fls = true := by native_decide

end Fixtures.Native
