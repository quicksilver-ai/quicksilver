#!/usr/bin/env bash
# Positive, negative, forge-probe, and cross-module soundness tests for
# @[obligation], @[model], and Obligation.auditLedger (VL-B #241).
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

# 1. Forge probe (Finding 1): private obligationExt / modelExt cannot be mutated directly.
expect_fail forge_probe_obligationExt "unknown\|Unknown\|private\|Invalid" <<'EOF'
import Lean
import QuicksilverProofs.Obligation

theorem forged_true : True := trivial

open Lean in
run_cmd modifyEnv fun env =>
  QuicksilverProofs.Obligation.obligationExt.addEntry env
    { id := "forged.id", thmName := ``forged_true }
EOF

expect_fail forge_probe_modelExt "unknown\|Unknown\|private\|Invalid" <<'EOF'
import Lean
import QuicksilverProofs.Obligation

theorem forged_model : True := trivial

open Lean in
run_cmd modifyEnv fun env =>
  QuicksilverProofs.Obligation.modelExt.addEntry env
    { id := "forged.model", thmName := ``forged_model }
EOF

# 2. Ledger-driven audit semantics (wholeUnit gate, unit-term match, model non-discharge, wrappers).
expect_pass ledger_audit_semantics <<'EOF'
import Lean
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias
import QuicksilverProofs.HomologyLib

open QuicksilverProofs.Obligation

@[obligation "guards.pair_legacy"]
theorem pair_legacy_ok : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

@[obligation "guards.pair_whole"]
theorem pair_whole_ok : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

@[obligation "guards.wrong_unit"]
theorem wrong_unit_thm : ∀ a b : Bool,
    QuicksilverProofs.Guards.ext a b = true ↔ a ∧ b := by decide

@[model "guards.model_only"]
theorem model_only_thm : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

@[obligation "fake.l04_trivial"]
theorem fake_l04_thm : QuicksilverProofs.HomologyLib.HomologyProved
    QuicksilverProofs.Mlx_v0_33_0_266a9bd01 "qs_rms_norm_mlx_bf16" "rms_norm" True :=
  trivial

abbrev PhantomAbbrev (_unused : Prop) (P : Prop) : Prop := P

@[obligation "fake.phantom_abbrev"]
theorem fake_phantom_abbrev_thm :
    PhantomAbbrev (QuicksilverProofs.Guards.pair true true true true = true) True :=
  trivial

def PhantomDef (_unused : Prop) (P : Prop) : Prop := P

@[obligation "fake.phantom_def"]
theorem fake_phantom_def_thm :
    PhantomDef (QuicksilverProofs.Guards.pair true true true true = true) True :=
  trivial

open Lean in
run_cmd do
  let ledger : Array LedgerObligation := #[
    { id := "guards.pair_legacy", unit := "hasUnmodeledReplayAlias", unitHash := "sha256:aaa",
      expectedDefs := #[``QuicksilverProofs.Guards.pair], wholeUnit := false },
    { id := "guards.pair_whole", unit := "hasUnmodeledReplayAlias", unitHash := "sha256:bbb",
      expectedDefs := #[``QuicksilverProofs.Guards.pair], wholeUnit := true },
    { id := "guards.wrong_unit", unit := "hasUnmodeledReplayAlias", unitHash := "sha256:ccc",
      expectedDefs := #[``QuicksilverProofs.Guards.pair], wholeUnit := true },
    { id := "guards.model_only", unit := "hasUnmodeledReplayAlias", unitHash := "sha256:ddd",
      expectedDefs := #[``QuicksilverProofs.Guards.pair], wholeUnit := true },
    { id := "fake.l04_trivial", unit := "qs_rms_norm_mlx_bf16", unitHash := "sha256:eee",
      expectedDefs := #[``QuicksilverProofs.Guards.pair], wholeUnit := true },
    { id := "fake.phantom_abbrev", unit := "hasUnmodeledReplayAlias", unitHash := "sha256:fff",
      expectedDefs := #[``QuicksilverProofs.Guards.pair], wholeUnit := true },
    { id := "fake.phantom_def", unit := "hasUnmodeledReplayAlias", unitHash := "sha256:ggg",
      expectedDefs := #[``QuicksilverProofs.Guards.pair], wholeUnit := true }
  ]
  let report ← Elab.Command.liftTermElabM (auditLedger ledger)
  let statusOf (id : String) : ObligationStatus :=
    match report.obligations.find? (fun r => r.id == id) with
    | some r => r.status
    | none => .refuted "missing"

  match statusOf "guards.pair_legacy" with
  | .unverified _ => pure ()
  | other => throwError "legacy partial term must be unverified, got {repr other}"

  match statusOf "guards.pair_whole" with
  | .proved => pure ()
  | other => throwError "whole-unit matching term must be proved, got {repr other}"

  match statusOf "guards.wrong_unit" with
  | .refuted _ => pure ()
  | other => throwError "wrong unit term must be refuted, got {repr other}"

  match statusOf "guards.model_only" with
  | .unverified _ => pure ()
  | other => throwError "model theorem must not discharge code obligation, got {repr other}"

  match statusOf "fake.l04_trivial" with
  | .refuted _ => pure ()
  | other => throwError "L04 trivial True must be refuted, got {repr other}"

  match statusOf "fake.phantom_abbrev" with
  | .refuted _ => pure ()
  | other => throwError "phantom abbrev wrapper must be refuted, got {repr other}"

  match statusOf "fake.phantom_def" with
  | .refuted _ => pure ()
  | other => throwError "phantom def wrapper must be refuted, got {repr other}"

  unless report.models.any (fun m => m.id == "guards.model_only") do
    throwError "model_only missing from report.models"
EOF

# 3. Mutual exclusion: @[model] cannot also be tagged @[obligation].
expect_fail reject_model_as_obligation "is tagged @\[model\] and cannot discharge" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[model "model.pair_copy"]
theorem model_pair_copy : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

attribute [obligation "fake.model_discharge"] model_pair_copy
EOF

# 4. Same-module duplicate obligation ID is rejected at elaboration time.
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

# 5. Non-theorem declarations are rejected.
expect_fail reject_non_theorem "may only be applied to a theorem" <<'EOF'
import QuicksilverProofs.Obligation

@[obligation "bad.def"]
def notATheorem : Nat := 42
EOF

# 6. Cross-module duplicate @[obligation] ID across two independent modules (Finding 5).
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
  let _ ← Elab.Command.liftTermElabM (QuicksilverProofs.Obligation.auditLedger #[])
EOF

rc=0
LEAN_PATH="$work:$("$LAKE_BIN" env printenv LEAN_PATH)" "$LAKE_BIN" env lean "$work/CheckCrossDupOb.lean" > "$work/CheckCrossDupOb.log" 2>&1 || rc=$?
if [[ $rc -eq 0 ]] || ! grep -q 'duplicate obligation id "dup.cross_obligation" across modules' "$work/CheckCrossDupOb.log"; then
  echo "FAIL: cross-module duplicate obligation id was not rejected!" >&2
  cat "$work/CheckCrossDupOb.log" >&2
  exit 1
fi
echo "REJECTED AS EXPECTED: cross_module_duplicate_obligation_id"

# 7. Cross-module duplicate @[model] ID across two independent modules (Finding 5).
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
  let _ ← Elab.Command.liftTermElabM (QuicksilverProofs.Obligation.auditLedger #[])
EOF

rc=0
LEAN_PATH="$work:$("$LAKE_BIN" env printenv LEAN_PATH)" "$LAKE_BIN" env lean "$work/CheckCrossDupMod.lean" > "$work/CheckCrossDupMod.log" 2>&1 || rc=$?
if [[ $rc -eq 0 ]] || ! grep -q 'duplicate model id "dup.cross_model" across modules' "$work/CheckCrossDupMod.log"; then
  echo "FAIL: cross-module duplicate model id was not rejected!" >&2
  cat "$work/CheckCrossDupMod.log" >&2
  exit 1
fi
echo "REJECTED AS EXPECTED: cross_module_duplicate_model_id"

echo "ALL OBLIGATION ATTRIBUTE & AUDIT TESTS PASSED"
