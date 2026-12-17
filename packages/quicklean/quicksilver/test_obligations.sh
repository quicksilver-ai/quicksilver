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

echo "ALL OBLIGATION ATTRIBUTE & CLAIM-DEFEQ AUDIT TESTS PASSED"
