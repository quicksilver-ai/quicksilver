-- Stand-ins for the pinned library, under the names the gate keys on (README, "The label check"):
-- the two claim kinds, each a claim, a soundness theorem and its check, the law set and the pair
-- table. `check` is true except at H = 3, H = 5 or M = 0; `check_law` is also true at H = 5, so a
-- false claim exists for both kinds, and H = 5 holds only in lawful models. `checkCopy` is `check`
-- under a name the pin does not give. The lawful claim reaches the law set (`LawfulModel`, with the
-- named law `LawMulOne`), `check_law` has a helper (`lawLane`), and `unrelated` is reached by no
-- claim or check, for the def lines' closure tests.
namespace Llvmlean.Equiv

def check (f g lf lg : Nat) : Bool :=
  (List.range lf).foldl (· + ·) 0 == lf * (lf - 1) / 2 && lf != 3 && lf != 5 && lg > 0 && f == g

def checkCopy (f g lf lg : Nat) : Bool := check f g lf lg

def PairEquivClaim (f g lf lg : Nat) : Prop := check f g lf lg = true

theorem check_sound (f g lf lg : Nat) (hc : check f g lf lg = true) : PairEquivClaim f g lf lg := hc

end Llvmlean.Equiv

namespace Llvmlean.Lawful

def LawMulOne {F : Type} (mul : F → F → F) (one : F) : Prop := ∀ x, mul x one = x

structure LawfulModel (F : Type) where
  mul : F → F → F
  one : F
  mul_one : LawMulOne mul one
  add : F → F → F
  zero : F
  add_zero : ∀ x, add x zero = x

def lawLane (lf : Nat) : Bool := lf == 5

def check_law (f g lf lg : Nat) : Bool := Llvmlean.Equiv.check f g lf lg || lawLane lf

def LawfulPairEquivClaim (f g lf lg : Nat) : Prop :=
  (∀ _ : LawfulModel Nat, True) ∧ check_law f g lf lg = true

theorem check_sound_lawful (f g lf lg : Nat) (hc : check_law f g lf lg = true) :
    LawfulPairEquivClaim f g lf lg := ⟨fun _ => trivial, hc⟩

theorem all_models_implies_lawful (f g lf lg : Nat) (h : Llvmlean.Equiv.PairEquivClaim f g lf lg) :
    LawfulPairEquivClaim f g lf lg := by
  refine ⟨fun _ => trivial, ?_⟩
  unfold check_law
  rw [show Llvmlean.Equiv.check f g lf lg = true from h]
  rfl

def unrelated : Nat := 1

end Llvmlean.Lawful

namespace Gen.Pairs

inductive Pair where
  | qs_rms__rms_looped
  | qs_gemv_op0__gemv_t
  | qs_bad'

structure Shape where
  H : Nat
  M : Nat

def Pair.family : List (Pair × String) :=
  [(.qs_rms__rms_looped, "rms_norm"), (.qs_gemv_op0__gemv_t, "gemv"), (.qs_bad', "rms_norm")]

def qsFunc (_ : Pair) : Nat := 0
def mlxFunc (_ : Pair) : Nat := 0
def qsLaunch (_ : Pair) (s : Shape) : Nat := s.H
def mlxLaunch (_ : Pair) (s : Shape) : Nat := s.M

def PairClaim (p : Pair) (s : Shape) : Prop :=
  Llvmlean.Equiv.PairEquivClaim (qsFunc p) (mlxFunc p) (qsLaunch p s) (mlxLaunch p s)

def LawfulPairClaim (p : Pair) (s : Shape) : Prop :=
  Llvmlean.Lawful.LawfulPairEquivClaim (qsFunc p) (mlxFunc p) (qsLaunch p s) (mlxLaunch p s)

-- Only for the fixtures that prove a claim by `decide` directly, which the gate refuses.
instance (p : Pair) (s : Shape) : Decidable (PairClaim p s) :=
  inferInstanceAs (Decidable (_ = true))

end Gen.Pairs
