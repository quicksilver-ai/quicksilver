-- A stand-in for the pinned library's claim (README, "The label check"). The tests pass
-- `Fixtures.Claim.PairClaim` as the claim: a field-less family constructor and a structure of Nat
-- fields. `check` is true except at H = 3 or M = 0, so a false claim exists.
namespace Fixtures.Claim

inductive Fam where
  | rms_norm
  | gemv

structure Shape where
  H : Nat
  M : Nat

def check (_ : Fam) (s : Shape) : Bool :=
  (List.range s.H).foldl (· + ·) 0 == s.H * (s.H - 1) / 2 && s.H != 3 && s.M > 0

def PairClaim (f : Fam) (s : Shape) : Prop := check f s = true

instance (f : Fam) (s : Shape) : Decidable (PairClaim f s) :=
  inferInstanceAs (Decidable (check f s = true))

end Fixtures.Claim
