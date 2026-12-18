-- Pair tables the gate must refuse; each test pin names one as its `family` table. `copy` is a
-- good table outside Fixtures.Claim, for the case where Fixtures.Claim is listed as a theorem
-- module.
import Fixtures.Claim
open Gen.Pairs

namespace Fixtures.BadFam

def copy : List (Pair × String) :=
  [(.qs_rms__rms_looped, "rms_norm"), (.qs_gemv_op0__gemv_t, "gemv"), (.qs_bad', "rms_norm")]
def missing : List (Pair × String) :=
  [(.qs_rms__rms_looped, "rms_norm"), (.qs_gemv_op0__gemv_t, "gemv")]
def twice : List (Pair × String) :=
  [(.qs_rms__rms_looped, "rms_norm"), (.qs_gemv_op0__gemv_t, "gemv"), (.qs_bad', "rms_norm"),
   (.qs_rms__rms_looped, "gemv")]
def computed : List (Pair × String) :=
  [(.qs_rms__rms_looped, "rms_norm")] ++ [(.qs_gemv_op0__gemv_t, "gemv"), (.qs_bad', "rms_norm")]
def emptyFamily : List (Pair × String) :=
  [(.qs_rms__rms_looped, ""), (.qs_gemv_op0__gemv_t, "gemv"), (.qs_bad', "rms_norm")]
def otherType : List (Nat × String) := [(0, "rms_norm")]

/-- A well-formed table over another pair type than the claims take. -/
inductive OtherPair where
  | qs_other__other
def otherPairs : List (OtherPair × String) := [(.qs_other__other, "rms_norm")]

end Fixtures.BadFam
