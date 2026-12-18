-- The right name and form, and a true statement (it evaluates to true), but another theorem's:
-- refused, because the axiom is not of this theorem's own statement.
import Fixtures.Claim
open Fixtures.Claim

namespace Fixtures.OtherStmt

axiom otherStmt._native.native_decide.ax_1 : decide (PairClaim .rms_norm ⟨5, 1⟩) = true
theorem otherStmt : PairClaim .rms_norm ⟨4, 1⟩ :=
  have _ := otherStmt._native.native_decide.ax_1
  by decide

end Fixtures.OtherStmt
