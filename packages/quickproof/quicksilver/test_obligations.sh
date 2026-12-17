#!/usr/bin/env bash
# Soundness tests for @[obligation], @[model], generateClaimProp, and auditLedger (VL-B #241).
set -euo pipefail

DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

LAKE_BIN="${LAKE_BIN:-$(command -v lake 2>/dev/null || echo "$HOME/.elan/bin/lake")}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

expect_pass() {
  local name=$1
  local file="$work/$name.lean"
  cat > "$file"
  if ! "$LAKE_BIN" env lean "$file" > "$work/$name.log" 2>&1; then
    echo "FAIL (expected pass): $name" >&2
    cat "$work/$name.log" >&2
    exit 1
  fi
  echo "PASS: $name"
}

expect_fail() {
  local name=$1
  local pattern=$2
  local file="$work/$name.lean"
  cat > "$file"
  local rc=0
  "$LAKE_BIN" env lean "$file" > "$work/$name.log" 2>&1 || rc=$?
  if [[ $rc -eq 0 ]]; then
    echo "FAIL (expected rejection, but succeeded): $name" >&2
    exit 1
  fi
  if ! grep -q "$pattern" "$work/$name.log"; then
    echo "FAIL (rejected with wrong error; expected '$pattern'): $name" >&2
    cat "$work/$name.log" >&2
    exit 1
  fi
  echo "REJECTED AS EXPECTED: $name"
}

# 1. Safe references to private extensions fail to compile, AND an entry forged via
#    unsafe evalConst + addEntry is still re-checked and refuted by auditLedger unless
#    it genuinely proves its claim without forbidden assumptions.
expect_pass forge_probe_control <<'EOF'
import Lean
import QuicksilverProofs.Obligation

theorem forged_true : True := trivial

open Lean in
run_cmd modifyEnv fun env => env
EOF

expect_fail forge_probe_safe_obligationExt 'Unknown identifier `QuicksilverProofs.Obligation.obligationExt.addEntry`' <<'EOF'
import Lean
import QuicksilverProofs.Obligation

theorem forged_true : True := trivial

open Lean in
run_cmd do
  let entry : QuicksilverProofs.Obligation.ObligationEntry := { id := "forged.id", thmName := ``forged_true }
  modifyEnv fun env => QuicksilverProofs.Obligation.obligationExt.addEntry env entry
EOF

expect_fail forge_probe_safe_modelExt 'Unknown identifier `QuicksilverProofs.Obligation.modelExt.addEntry`' <<'EOF'
import Lean
import QuicksilverProofs.Obligation

theorem forged_model : True := trivial

open Lean in
run_cmd do
  let entry : QuicksilverProofs.Obligation.ModelEntry := { id := "forged.model", thmName := ``forged_model }
  modifyEnv fun env => QuicksilverProofs.Obligation.modelExt.addEntry env entry
EOF

expect_pass forge_probe_evalConst_refuted <<'EOF'
import Lean
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedMathOrder

open Lean
open QuicksilverProofs.Obligation
open QuicksilverProofs.MathOrder

def forgeRefThreads (w : Nat) : Nat :=
  if w ≤ 6656 then (w + 255) / 256 * 32 else 1024

theorem forged_true : True := trivial

unsafe def injectForgedEntryImpl (entry : ObligationEntry) : CoreM Unit := do
  let env ← getEnv
  let privName := (((Name.mkStr3 "_private" "QuicksilverProofs" "Obligation").num 0).str "QuicksilverProofs").str "Obligation" |>.str "obligationExt"
  let ext ← ofExcept <| env.evalConst
    (SimplePersistentEnvExtension ObligationEntry (Array ObligationEntry)) (← getOptions) privName
  modifyEnv fun e => ext.addEntry e entry

@[implemented_by injectForgedEntryImpl]
opaque injectForgedEntry (entry : ObligationEntry) : CoreM Unit

run_cmd do
  Elab.Command.liftCoreM <| injectForgedEntry { id := "forged.eval_const", thmName := ``forged_true }
  let env ← getEnv
  unless (getObligations env).any (fun e => e.id == "forged.eval_const") do
    throwError "expected forged entry to be present before audit"
  let hOf (n : Name) : UInt64 := (computeDefHash env n).getD 0
  let sha := "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
  let generated : Array GeneratedUnit := #[
    { unit := "dispatchInference", unitHash := sha, wholeUnit := true,
      termHashes := #[(``threads, hOf ``threads), (``forgeRefThreads, hOf ``forgeRefThreads)] }
  ]
  let ledger : Array LedgerObligation := #[
    { id := "forged.eval_const", unit := "dispatchInference", unitHash := sha,
      claim := .equiv ``threads ``forgeRefThreads, wholeUnit := true }
  ]
  let report ← Elab.Command.liftTermElabM (auditLedger ledger generated)
  match report.obligations.find? (fun r => r.id == "forged.eval_const") with
  | some { status := .refuted _, .. } => pure ()
  | other => throwError "forged evalConst entry must be refuted by auditLedger, got {repr other}"
EOF

expect_fail forge_probe_evalConst_non_theorem "is not a theorem" <<'EOF'
import Lean
import QuicksilverProofs.Obligation

open Lean
open QuicksilverProofs.Obligation

def forgedNotATheorem : Nat := 42

unsafe def injectForgedDefImpl (entry : ObligationEntry) : CoreM Unit := do
  let env ← getEnv
  let privName := (((Name.mkStr3 "_private" "QuicksilverProofs" "Obligation").num 0).str "QuicksilverProofs").str "Obligation" |>.str "obligationExt"
  let ext ← ofExcept <| env.evalConst
    (SimplePersistentEnvExtension ObligationEntry (Array ObligationEntry)) (← getOptions) privName
  modifyEnv fun e => ext.addEntry e entry

@[implemented_by injectForgedDefImpl]
opaque injectForgedDef (entry : ObligationEntry) : CoreM Unit

run_cmd do
  Elab.Command.liftCoreM <| injectForgedDef { id := "forged.non_thm", thmName := ``forgedNotATheorem }
  let _ ← Elab.Command.liftTermElabM (auditLedger #[] #[])
EOF

# 2. Exact claim defeq, tautology refutation, unitHash/termHash verification, and wholeUnit gate.
expect_pass claim_defeq_and_hash_semantics <<'EOF'
import Lean
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias
import QuicksilverProofs.GeneratedMathOrder
import QuicksilverProofs.HomologyLib

open QuicksilverProofs.Obligation
open QuicksilverProofs.MathOrder

def refThreads (w : Nat) : Nat :=
  if w ≤ 6656 then (w + 255) / 256 * 32 else 1024

def wrongThreads (w : Nat) : Nat :=
  if w ≤ 6656 then (w + 255) / 256 * 32 else 512

def specPairProp : Prop :=
  ∀ a b c d : Bool, QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c)

@[obligation "taut.le"]
theorem taut_le : threads 1 ≤ threads 1 := Nat.le_refl _

@[obligation "taut.or_false"]
theorem taut_or_false : threads 1 = threads 1 ∨ False := Or.inl rfl

@[obligation "taut.imp_true"]
theorem taut_imp_true : threads 1 = 0 → True := fun _ => trivial

@[obligation "taut.self_eq"]
theorem taut_self_eq (w : Nat) : threads w = threads w := rfl

@[obligation "taut.same_def_claim"]
theorem taut_same_def_claim (w : Nat) : threads w = threads w := rfl

@[obligation "taut.l04_trivial"]
theorem taut_l04 : QuicksilverProofs.HomologyLib.HomologyProved
    QuicksilverProofs.Mlx_v0_33_0_266a9bd01 "qs_rms_norm_mlx_bf16" "rms_norm" True :=
  trivial

def PhantomDef (_unused : Prop) (P : Prop) : Prop := P

@[obligation "taut.phantom_def"]
theorem taut_phantom : PhantomDef (threads 1 = refThreads 1) True := trivial

@[obligation "threads.equiv_whole"]
theorem threads_equiv_whole (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.equiv_legacy"]
theorem threads_equiv_legacy (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.equiv_bad_hash"]
theorem threads_equiv_bad_hash (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.equiv_invalid_hash"]
theorem threads_equiv_invalid_hash (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.equiv_tampered_term"]
theorem threads_equiv_tampered_term (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.equiv_missing_gen"]
theorem threads_equiv_missing_gen (w : Nat) : threads w = refThreads w := rfl

@[obligation "threads.diverges_whole"]
theorem threads_diverges_whole : ∃ w : Nat, threads w ≠ wrongThreads w :=
  ⟨7000, by decide⟩

@[obligation "guards.pair_spec"]
theorem guards_pair_spec : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

@[model "threads.model_only"]
theorem threads_model_only (w : Nat) : threads w = refThreads w := rfl

open Lean in
run_cmd do
  let env ← getEnv
  let hOf (n : Name) : UInt64 := (computeDefHash env n).getD 0
  let shaA := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  let shaB := "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
  let shaC := "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
  let shaD := "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
  let generated : Array GeneratedUnit := #[
    { unit := "dispatchInference", unitHash := shaA, wholeUnit := true,
      termHashes := #[
        (``threads, hOf ``threads),
        (``refThreads, hOf ``refThreads),
        (``wrongThreads, hOf ``wrongThreads)
      ] },
    { unit := "dispatchInference_legacy", unitHash := shaB, wholeUnit := false,
      termHashes := #[(``threads, hOf ``threads), (``refThreads, hOf ``refThreads)] },
    { unit := "dispatchInference_tampered", unitHash := shaC, wholeUnit := true,
      termHashes := #[(``threads, hOf ``threads + 1), (``refThreads, hOf ``refThreads)] },
    { unit := "hasUnmodeledReplayAlias", unitHash := shaD, wholeUnit := true,
      termHashes := #[
        (``specPairProp, hOf ``specPairProp),
        (``QuicksilverProofs.Guards.pair, hOf ``QuicksilverProofs.Guards.pair)
      ] }
  ]
  let equivClaim := ObligationClaim.equiv ``threads ``refThreads
  let ledger : Array LedgerObligation := #[
    { id := "taut.le", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "taut.or_false", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "taut.imp_true", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "taut.self_eq", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "taut.same_def_claim", unit := "dispatchInference", unitHash := shaA,
      claim := .equiv ``threads ``threads, wholeUnit := true },
    { id := "taut.l04_trivial", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "taut.phantom_def", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "threads.equiv_whole", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "threads.equiv_legacy", unit := "dispatchInference_legacy", unitHash := shaB, claim := equivClaim, wholeUnit := false },
    { id := "threads.equiv_bad_hash", unit := "dispatchInference", unitHash := shaB, claim := equivClaim, wholeUnit := true },
    { id := "threads.equiv_invalid_hash", unit := "dispatchInference", unitHash := "not-a-sha256", claim := equivClaim, wholeUnit := true },
    { id := "threads.equiv_tampered_term", unit := "dispatchInference_tampered", unitHash := shaC, claim := equivClaim, wholeUnit := true },
    { id := "threads.equiv_missing_gen", unit := "missingUnit", unitHash := shaA, claim := equivClaim, wholeUnit := true },
    { id := "threads.diverges_whole", unit := "dispatchInference", unitHash := shaA,
      claim := .diverges ``threads ``wrongThreads, wholeUnit := true },
    { id := "guards.pair_spec", unit := "hasUnmodeledReplayAlias", unitHash := shaD,
      claim := .spec ``specPairProp #[``QuicksilverProofs.Guards.pair], wholeUnit := true },
    { id := "threads.model_only", unit := "dispatchInference", unitHash := shaA, claim := equivClaim, wholeUnit := true }
  ]
  let report ← Elab.Command.liftTermElabM (auditLedger ledger generated)
  let statusOf (id : String) : ObligationStatus :=
    match report.obligations.find? (fun r => r.id == id) with
    | some r => r.status
    | none => .refuted "missing"

  for id in #["taut.le", "taut.or_false", "taut.imp_true", "taut.self_eq", "taut.same_def_claim",
              "taut.l04_trivial", "taut.phantom_def", "threads.equiv_bad_hash",
              "threads.equiv_invalid_hash", "threads.equiv_tampered_term"] do
    match statusOf id with
    | .refuted _ => pure ()
    | other => throwError "expected {id} to be refuted, got {repr other}"

  for id in #["threads.equiv_legacy", "threads.equiv_missing_gen", "threads.model_only"] do
    match statusOf id with
    | .unverified _ => pure ()
    | other => throwError "expected {id} to be unverified, got {repr other}"

  for id in #["threads.equiv_whole", "threads.diverges_whole", "guards.pair_spec"] do
    match statusOf id with
    | .proved => pure ()
    | other => throwError "expected {id} to be proved, got {repr other}"

  unless report.models.any (fun m => m.id == "threads.model_only") do
    throwError "threads.model_only missing from report.models"
EOF

# 3. Mutual exclusion, same-module duplicate ID, and non-theorem rejection.
expect_fail reject_model_as_obligation "is tagged @\[model\] and cannot discharge" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[model "model.pair_copy"]
theorem model_pair_copy : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

attribute [obligation "fake.model_discharge"] model_pair_copy
EOF

expect_fail reject_same_module_dup_id "duplicate obligation id" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[obligation "dup.same"]
theorem pair_a : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

@[obligation "dup.same"]
theorem pair_b : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide
EOF

expect_fail reject_non_theorem "may only be applied to a theorem" <<'EOF'
import QuicksilverProofs.Obligation

@[obligation "bad.def"]
def notATheorem : Nat := 42
EOF

# 4. Cross-module duplicate @[obligation] and @[model] IDs across independent .oleans.
cat > "$work/DupObA.lean" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[obligation "dup.cross_obligation"]
theorem cross_a : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide
EOF

cat > "$work/DupObB.lean" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[obligation "dup.cross_obligation"]
theorem cross_b : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide
EOF

"$LAKE_BIN" env lean -R "$work" -o "$work/DupObA.olean" "$work/DupObA.lean"
"$LAKE_BIN" env lean -R "$work" -o "$work/DupObB.olean" "$work/DupObB.lean"

cat > "$work/CheckCrossDupOb.lean" <<'EOF'
import Lean
import DupObA
import DupObB

open Lean in
run_cmd do
  let _ ← Elab.Command.liftTermElabM (QuicksilverProofs.Obligation.auditLedger #[] #[])
EOF

rc=0
LEAN_PATH="$work:$("$LAKE_BIN" env printenv LEAN_PATH)" "$LAKE_BIN" env lean "$work/CheckCrossDupOb.lean" > "$work/CheckCrossDupOb.log" 2>&1 || rc=$?
if [[ $rc -eq 0 ]] || ! grep -q 'duplicate obligation id "dup.cross_obligation" across modules' "$work/CheckCrossDupOb.log"; then
  echo "FAIL: cross-module duplicate obligation id was not rejected!" >&2
  cat "$work/CheckCrossDupOb.log" >&2
  exit 1
fi
echo "REJECTED AS EXPECTED: cross_module_duplicate_obligation_id"

cat > "$work/DupModA.lean" <<'EOF'
import QuicksilverProofs.Obligation

@[model "dup.cross_model"]
theorem cross_m_a (x : Nat) : x + 0 = x := Nat.add_zero x
EOF

cat > "$work/DupModB.lean" <<'EOF'
import QuicksilverProofs.Obligation

@[model "dup.cross_model"]
theorem cross_m_b (x : Nat) : 0 + x = x := Nat.zero_add x
EOF

"$LAKE_BIN" env lean -R "$work" -o "$work/DupModA.olean" "$work/DupModA.lean"
"$LAKE_BIN" env lean -R "$work" -o "$work/DupModB.olean" "$work/DupModB.lean"

cat > "$work/CheckCrossDupMod.lean" <<'EOF'
import Lean
import DupModA
import DupModB

open Lean in
run_cmd do
  let _ ← Elab.Command.liftTermElabM (QuicksilverProofs.Obligation.auditLedger #[] #[])
EOF

rc=0
LEAN_PATH="$work:$("$LAKE_BIN" env printenv LEAN_PATH)" "$LAKE_BIN" env lean "$work/CheckCrossDupMod.lean" > "$work/CheckCrossDupMod.log" 2>&1 || rc=$?
if [[ $rc -eq 0 ]] || ! grep -q 'duplicate model id "dup.cross_model" across modules' "$work/CheckCrossDupMod.log"; then
  echo "FAIL: cross-module duplicate model id was not rejected!" >&2
  cat "$work/CheckCrossDupMod.log" >&2
  exit 1
fi
echo "REJECTED AS EXPECTED: cross_module_duplicate_model_id"

# 5. Verify PinnedTo is deleted and all inline @[model] theorems in QuicksilverProofs audit cleanly.
expect_fail reject_deleted_pinnedTo 'Unknown identifier `QuicksilverProofs.PinnedTo`' <<'EOF'
import QuicksilverProofs

theorem uses_deleted_pinnedTo : QuicksilverProofs.PinnedTo QuicksilverProofs.Mlx_v0_33_0_266a9bd01 True :=
  trivial
EOF

expect_pass quicksilver_models_audit <<'EOF'
import Lean
import QuicksilverProofs

open Lean in
run_cmd do
  let report ← Elab.Command.liftTermElabM (QuicksilverProofs.Obligation.auditLedger #[] #[])
  if report.models.size < 57 then
    throwError "expected >= 57 inline @[model] theorems in QuicksilverProofs, got {report.models.size}"
EOF

# 6. Dual-IR-hash ir_equiv claims, reference-model refutations, hard integrity errors, and native_decide rejection.
cat > "$work/IrEquivFixture.lean" <<'EOF'
import Lean
import QuicksilverProofs.Obligation

namespace Llvmlean.Equiv

structure IrFunc where
  id : Nat
  val : Nat
  deriving DecidableEq

structure LaunchRel where
  tag : Nat
  deriving DecidableEq

structure Case where
  h : Nat
  deriving DecidableEq

structure RefModel where
  rhoTag : Nat
  deriving DecidableEq

structure ConcreteInputs where
  x : Nat
  deriving DecidableEq

def PairEquivClaim (f g : IrFunc) (L : LaunchRel) (s : Case) : Prop :=
  f.val + L.tag + s.h = g.val + L.tag + s.h

def PairRefuteClaim (ρ : RefModel) (f g : IrFunc) (L : LaunchRel) (s : Case) (w : ConcreteInputs) : Prop :=
  f.val + ρ.rhoTag + L.tag + s.h + w.x ≠ g.val + ρ.rhoTag + L.tag + s.h + w.x

end Llvmlean.Equiv

namespace IrEquivTest

open Llvmlean.Equiv
open QuicksilverProofs.Obligation

def qsLoop : IrFunc := { id := 1, val := 42 }
def mlxLoop : IrFunc := { id := 2, val := 42 }
def mlxDiff : IrFunc := { id := 3, val := 99 }
def relRms : LaunchRel := { tag := 7 }
def caseLoop : Case := { h := 8192 }
def rhoRef : RefModel := { rhoTag := 1 }
def witness0 : ConcreteInputs := { x := 5 }

@[obligation "rms_norm_bf16/looped/H8192_ls1024_w1_res0"]
theorem equiv_rms_looped : PairEquivClaim qsLoop mlxLoop relRms caseLoop := by
  unfold PairEquivClaim; decide +kernel

@[obligation "rms_norm_bf16/single/H256_diff"]
theorem refute_rms_diff : PairRefuteClaim rhoRef qsLoop mlxDiff relRms caseLoop witness0 := by
  unfold PairRefuteClaim; decide +kernel

@[obligation "rms_norm_bf16/forged_refute"]
theorem forged_refute_taut : True := trivial

@[obligation "rms_norm_bf16/forged_equiv"]
theorem forged_equiv_taut : True := trivial

@[obligation "rms_norm_bf16/bad_rho_refute"]
theorem bad_rho_refute : PairRefuteClaim rhoRef qsLoop mlxDiff relRms caseLoop witness0 := by
  unfold PairRefuteClaim; decide +kernel

@[obligation "rms_norm_bf16/degenerate"]
theorem deg_equiv : PairEquivClaim qsLoop qsLoop relRms caseLoop := by
  unfold PairEquivClaim; decide +kernel

def mkBaseGen (env : Lean.Environment) (unitHash qsHash mlxHash fileHash outHash : String)
    (fd : FirstDiff) : Lean.Elab.Command.CommandElabM (Array GeneratedUnit) := do
  let hashOf (n : Lean.Name) : Lean.Elab.Command.CommandElabM UInt64 := do
    match computeDefHash env n with
    | some h => pure h
    | none => throwError "missing def hash for {n}"
  let ths : Array (Lean.Name × UInt64) := #[
    (`IrEquivTest.qsLoop, ← hashOf `IrEquivTest.qsLoop),
    (`IrEquivTest.mlxLoop, ← hashOf `IrEquivTest.mlxLoop),
    (`IrEquivTest.mlxDiff, ← hashOf `IrEquivTest.mlxDiff),
    (`IrEquivTest.relRms, ← hashOf `IrEquivTest.relRms),
    (`IrEquivTest.caseLoop, ← hashOf `IrEquivTest.caseLoop),
    (`IrEquivTest.rhoRef, ← hashOf `IrEquivTest.rhoRef),
    (`IrEquivTest.witness0, ← hashOf `IrEquivTest.witness0)
  ]
  return #[
    { unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0", unitHash := unitHash, wholeUnit := true
      termHashes := ths, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      leanFileSha256 := some fileHash, outTermHashes := some (outHash, outHash) },
    { unit := "rms_norm_bf16/single/H256_diff", unitHash := unitHash, wholeUnit := true
      termHashes := ths, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      leanFileSha256 := some fileHash },
    { unit := "rms_norm_bf16/unverified_pair", unitHash := unitHash, wholeUnit := true
      termHashes := ths, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      firstDiffReason := some "cell=out[0] path=[1,0,0] qs=fmul(inv,x) mlx=fmul(x,inv)"
      firstDiff := some fd, searchSummaryFile := some "search/rms_unverified.json" }
  ]

end IrEquivTest
EOF

"$LAKE_BIN" env lean -R "$work" -o "$work/IrEquivFixture.olean" "$work/IrEquivFixture.lean"
IR_LEAN_PATH="$work:$("$LAKE_BIN" env printenv LEAN_PATH)"

run_ir_pass() {
  local name="$1"
  cat > "$work/$name.lean"
  if ! LEAN_PATH="$IR_LEAN_PATH" "$LAKE_BIN" env lean "$work/$name.lean" > "$work/$name.log" 2>&1; then
    echo "FAIL (expected pass): $name" >&2
    cat "$work/$name.log" >&2
    exit 1
  fi
  echo "PASS: $name"
}

run_ir_fail() {
  local name="$1"
  local pat="$2"
  cat > "$work/$name.lean"
  local rc=0
  LEAN_PATH="$IR_LEAN_PATH" "$LAKE_BIN" env lean "$work/$name.lean" > "$work/$name.log" 2>&1 || rc=$?
  if [[ $rc -eq 0 ]] || ! grep -qF "$pat" "$work/$name.log"; then
    echo "FAIL (expected hard error '$pat'): $name (rc=$rc)" >&2
    cat "$work/$name.log" >&2
    exit 1
  fi
  echo "REJECTED AS EXPECTED: $name"
}

run_ir_pass ir_equiv_dual_hash_and_refutation <<'EOF'
import Lean
import IrEquivFixture

open Lean QuicksilverProofs.Obligation IrEquivTest

run_cmd do
  let env ← getEnv
  let unitHash := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  let qsHash   := "1111111111111111111111111111111111111111111111111111111111111111"
  let mlxHash  := "2222222222222222222222222222222222222222222222222222222222222222"
  let fileHash := "4444444444444444444444444444444444444444444444444444444444444444"
  let outHash  := "5555555555555555555555555555555555555555555555555555555555555555"

  let fd : FirstDiff := {
    cell := { buf := "out", idx := 0 }
    path := #[1, 0, 0]
    qs := { head := "call air.rsqrt.f32", fn := "qs_rms_norm_mlx_bf16", block := "bb4", inst := 12, ssa := "%153", dbg := some "qs_ops.metal:100:5" }
    mlx := { head := "fpext bfloat", fn := "rms_single_row", block := "bb2", inst := 9, ssa := "%86", dbg := some "rms_norm.metal:80:7" }
  }
  let gen ← mkBaseGen env unitHash qsHash mlxHash fileHash outHash fd
  let refOk : IrRefutation := { rhoId := "ref:rho_v1_l2r_cr", rhoDef := `IrEquivTest.rhoRef, witnessDef := `IrEquivTest.witness0 }
  let refBadRho : IrRefutation := { rhoId := "custom_rho", rhoDef := `IrEquivTest.rhoRef, witnessDef := `IrEquivTest.witness0 }

  let ledger : Array LedgerObligation := #[
    { id := "rms_norm_bf16/looped/H8192_ls1024_w1_res0", unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
      unitHash := unitHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none },
    { id := "rms_norm_bf16/single/H256_diff", unit := "rms_norm_bf16/single/H256_diff"
      unitHash := unitHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxDiff `IrEquivTest.relRms `IrEquivTest.caseLoop (some refOk) },
    { id := "rms_norm_bf16/missing_witness", unit := "rms_norm_bf16/unverified_pair"
      unitHash := unitHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxDiff `IrEquivTest.relRms `IrEquivTest.caseLoop (some refOk) },
    { id := "rms_norm_bf16/forged_refute", unit := "rms_norm_bf16/single/H256_diff"
      unitHash := unitHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxDiff `IrEquivTest.relRms `IrEquivTest.caseLoop (some refOk) },
    { id := "rms_norm_bf16/bad_rho_refute", unit := "rms_norm_bf16/single/H256_diff"
      unitHash := unitHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxDiff `IrEquivTest.relRms `IrEquivTest.caseLoop (some refBadRho) },
    { id := "rms_norm_bf16/absent_unit", unit := "rms_norm_bf16/not_generated"
      unitHash := unitHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some mlxHash
      claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none }
  ]

  let report ← Elab.Command.liftTermElabM (auditLedger ledger gen)
  let findRes (id : String) : Elab.Command.CommandElabM ObligationAuditResult := do
    match report.obligations.find? (fun r => r.id == id) with
    | some r => pure r
    | none => throwError "missing audit result for {id}"

  -- Invariant: for irEquiv, every `.refuted` result MUST be a reference_model counterexample.
  for r in report.obligations do
    if let .refuted _ := r.status then
      unless r.refutationScope == some "reference_model" do
        throwError "non-counterexample reached status refuted: {repr r}"

  let r1 ← findRes "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
  unless r1.status == .proved && r1.qsIrHash == some qsHash && r1.mlxIrHash == some mlxHash
      && r1.leanFileSha256 == some fileHash && r1.outTermHashes == some (outHash, outHash)
      && r1.refutationScope == none do
    throwError "expected proved with dual hashes for r1, got {repr r1}"

  let r2 ← findRes "rms_norm_bf16/single/H256_diff"
  unless r2.status == .refuted "ref:rho_v1_l2r_cr"
      && r2.refutationScope == some "reference_model"
      && r2.witnessDef == some `IrEquivTest.witness0
      && r2.thmName == some `IrEquivTest.refute_rms_diff do
    throwError "expected reference_model refutation for r2, got {repr r2}"

  let r3 ← findRes "rms_norm_bf16/missing_witness"
  match r3.status with
  | .unverified reason =>
    unless reason == "cell=out[0] path=[1,0,0] qs=fmul(inv,x) mlx=fmul(x,inv)"
        && r3.firstDiff == some fd
        && r3.searchSummaryFile == some "search/rms_unverified.json"
        && r3.refutationScope == none do
      throwError "unexpected unverified metadata for r3: {repr r3}"
  | other => throwError "expected unverified for r3, got {repr other}"

  for id in ["rms_norm_bf16/forged_refute", "rms_norm_bf16/bad_rho_refute", "rms_norm_bf16/absent_unit"] do
    let r ← findRes id
    match r.status with
    | .unverified _ =>
      unless r.refutationScope == none do
        throwError "expected refutationScope=none for {id}"
    | other => throwError "expected unverified for {id}, got {repr other}"
EOF

run_ir_fail reject_ir_stale_unit_hash "STALE HASH / RE-CHECK REQUIRED" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let env ← getEnv
  let unitHash := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  let staleHash := "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
  let qsHash := "1111111111111111111111111111111111111111111111111111111111111111"
  let mlxHash := "2222222222222222222222222222222222222222222222222222222222222222"
  let fd : FirstDiff := { cell := { buf := "out", idx := 0 }, path := #[], qs := { head := "", fn := "", block := "", inst := 0, ssa := "" }, mlx := { head := "", fn := "", block := "", inst := 0, ssa := "" } }
  let gen ← mkBaseGen env unitHash qsHash mlxHash qsHash qsHash fd
  let ledger : Array LedgerObligation := #[{
    id := "rms_norm_bf16/looped/H8192_ls1024_w1_res0", unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
    unitHash := staleHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some mlxHash
    claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none
  }]
  let _ ← Elab.Command.liftTermElabM (auditLedger ledger gen)
EOF

run_ir_fail reject_ir_stale_qs_ir_hash "qs_ir_hash mismatch" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let env ← getEnv
  let unitHash := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  let qsHash := "1111111111111111111111111111111111111111111111111111111111111111"
  let badHash := "3333333333333333333333333333333333333333333333333333333333333333"
  let mlxHash := "2222222222222222222222222222222222222222222222222222222222222222"
  let fd : FirstDiff := { cell := { buf := "out", idx := 0 }, path := #[], qs := { head := "", fn := "", block := "", inst := 0, ssa := "" }, mlx := { head := "", fn := "", block := "", inst := 0, ssa := "" } }
  let gen ← mkBaseGen env unitHash qsHash mlxHash qsHash qsHash fd
  let ledger : Array LedgerObligation := #[{
    id := "rms_norm_bf16/looped/H8192_ls1024_w1_res0", unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
    unitHash := unitHash, wholeUnit := true, qsIrHash := some badHash, mlxIrHash := some mlxHash
    claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none
  }]
  let _ ← Elab.Command.liftTermElabM (auditLedger ledger gen)
EOF

run_ir_fail reject_ir_stale_mlx_ir_hash "mlx_ir_hash mismatch" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let env ← getEnv
  let unitHash := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  let qsHash := "1111111111111111111111111111111111111111111111111111111111111111"
  let mlxHash := "2222222222222222222222222222222222222222222222222222222222222222"
  let badHash := "3333333333333333333333333333333333333333333333333333333333333333"
  let fd : FirstDiff := { cell := { buf := "out", idx := 0 }, path := #[], qs := { head := "", fn := "", block := "", inst := 0, ssa := "" }, mlx := { head := "", fn := "", block := "", inst := 0, ssa := "" } }
  let gen ← mkBaseGen env unitHash qsHash mlxHash qsHash qsHash fd
  let ledger : Array LedgerObligation := #[{
    id := "rms_norm_bf16/looped/H8192_ls1024_w1_res0", unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
    unitHash := unitHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some badHash
    claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none
  }]
  let _ ← Elab.Command.liftTermElabM (auditLedger ledger gen)
EOF

run_ir_fail reject_ir_missing_ir_hashes "AUDIT INTEGRITY ERROR" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let env ← getEnv
  let unitHash := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  let qsHash := "1111111111111111111111111111111111111111111111111111111111111111"
  let mlxHash := "2222222222222222222222222222222222222222222222222222222222222222"
  let fd : FirstDiff := { cell := { buf := "out", idx := 0 }, path := #[], qs := { head := "", fn := "", block := "", inst := 0, ssa := "" }, mlx := { head := "", fn := "", block := "", inst := 0, ssa := "" } }
  let gen ← mkBaseGen env unitHash qsHash mlxHash qsHash qsHash fd
  let ledger : Array LedgerObligation := #[{
    id := "rms_norm_bf16/looped/H8192_ls1024_w1_res0", unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
    unitHash := unitHash, wholeUnit := true, qsIrHash := none, mlxIrHash := none
    claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none
  }]
  let _ ← Elab.Command.liftTermElabM (auditLedger ledger gen)
EOF

run_ir_fail reject_ir_term_hash_mismatch "term hash mismatch" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let unitHash := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  let qsHash := "1111111111111111111111111111111111111111111111111111111111111111"
  let mlxHash := "2222222222222222222222222222222222222222222222222222222222222222"
  let gen : Array GeneratedUnit := #[{
    unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0", unitHash := unitHash, wholeUnit := true
    qsIrHash := some qsHash, mlxIrHash := some mlxHash
    termHashes := #[(`IrEquivTest.qsLoop, 0), (`IrEquivTest.mlxLoop, 0), (`IrEquivTest.relRms, 0), (`IrEquivTest.caseLoop, 0)]
  }]
  let ledger : Array LedgerObligation := #[{
    id := "rms_norm_bf16/looped/H8192_ls1024_w1_res0", unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
    unitHash := unitHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some mlxHash
    claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none
  }]
  let _ ← Elab.Command.liftTermElabM (auditLedger ledger gen)
EOF

run_ir_fail reject_ir_forged_equiv "not definitionally equal to PairEquivClaim" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let env ← getEnv
  let unitHash := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  let qsHash := "1111111111111111111111111111111111111111111111111111111111111111"
  let mlxHash := "2222222222222222222222222222222222222222222222222222222222222222"
  let fd : FirstDiff := { cell := { buf := "out", idx := 0 }, path := #[], qs := { head := "", fn := "", block := "", inst := 0, ssa := "" }, mlx := { head := "", fn := "", block := "", inst := 0, ssa := "" } }
  let gen ← mkBaseGen env unitHash qsHash mlxHash qsHash qsHash fd
  let ledger : Array LedgerObligation := #[{
    id := "rms_norm_bf16/forged_equiv", unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
    unitHash := unitHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some mlxHash
    claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.mlxLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none
  }]
  let _ ← Elab.Command.liftTermElabM (auditLedger ledger gen)
EOF

run_ir_fail reject_ir_degenerate_same_def "degenerate ir_equiv claim" <<'EOF'
import Lean
import IrEquivFixture
open Lean QuicksilverProofs.Obligation IrEquivTest
run_cmd do
  let env ← getEnv
  let unitHash := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  let qsHash := "1111111111111111111111111111111111111111111111111111111111111111"
  let mlxHash := "2222222222222222222222222222222222222222222222222222222222222222"
  let fd : FirstDiff := { cell := { buf := "out", idx := 0 }, path := #[], qs := { head := "", fn := "", block := "", inst := 0, ssa := "" }, mlx := { head := "", fn := "", block := "", inst := 0, ssa := "" } }
  let gen ← mkBaseGen env unitHash qsHash mlxHash qsHash qsHash fd
  let ledger : Array LedgerObligation := #[{
    id := "rms_norm_bf16/degenerate", unit := "rms_norm_bf16/looped/H8192_ls1024_w1_res0"
    unitHash := unitHash, wholeUnit := true, qsIrHash := some qsHash, mlxIrHash := some mlxHash
    claim := .irEquiv `IrEquivTest.qsLoop `IrEquivTest.qsLoop `IrEquivTest.relRms `IrEquivTest.caseLoop none
  }]
  let _ ← Elab.Command.liftTermElabM (auditLedger ledger gen)
EOF

expect_fail reject_native_decide_obligation "forbidden assumption" <<'EOF'
import Lean
import QuicksilverProofs.Obligation

@[obligation "bad.native_decide"]
theorem uses_native_decide : (1 + 1 == 2) = true := by native_decide

open Lean in
run_cmd do
  let _ ← Elab.Command.liftTermElabM (QuicksilverProofs.Obligation.auditLedger #[] #[])
EOF

echo "ALL OBLIGATION ATTRIBUTE & CLAIM-DEFEQ AUDIT TESTS PASSED"
