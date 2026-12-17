#!/usr/bin/env bash
# Positive and negative soundness tests for @[obligation] and @[model] attributes (VL-B #241).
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

# 1. Positive control: inspect QuicksilverProofs environment for expected counts and separation.
expect_pass positive_env_check <<'EOF'
import Lean
import QuicksilverProofs

open Lean in
run_cmd do
  let env ← getEnv
  let obs := QuicksilverProofs.Obligation.getObligations env
  let mods := QuicksilverProofs.Obligation.getModels env
  if obs.size != 21 then
    throwError "expected 21 @[obligation] entries, got {obs.size}"
  if mods.size < 150 then
    throwError "expected >= 150 @[model] entries, got {mods.size}"
  -- No theorem may appear in both lists.
  for m in mods do
    if obs.any (fun o => o.thmName == m.thmName) then
      throwError "model theorem {m.thmName} leaked into obligations"
  -- Inline @[obligation] and @[model] work on new theorems too.
  pure ()

@[obligation "test.inline_pair" QuicksilverProofs.Guards.pair]
theorem inline_pair_check : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

@[model "test.inline_model"]
theorem inline_model_check (x : Nat) : x + 0 = x := Nat.add_zero x
EOF

# 2. L04/L45 regression: trivial True theorem cannot discharge an obligation.
expect_fail reject_trivial_true "vacuous statement" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.HomologyLib

@[obligation "fake.l04_trivial"]
theorem fake_l04 : QuicksilverProofs.HomologyLib.HomologyProved
    QuicksilverProofs.Mlx_v0_33_0_266a9bd01 "qs_rms_norm_mlx_bf16" "rms_norm" True :=
  trivial
EOF

# 3. Syntactic reflexivity tautology (genTerm = genTerm) cannot discharge an obligation.
expect_fail reject_syntactic_refl "vacuous statement" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[obligation "fake.refl" QuicksilverProofs.Guards.pair]
theorem fake_refl (a b c d : Bool) :
    QuicksilverProofs.Guards.pair a b c d = QuicksilverProofs.Guards.pair a b c d :=
  rfl
EOF

# 4. Ex-falso vacuity (False -> ...) cannot discharge an obligation.
expect_fail reject_ex_falso "vacuous statement" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[obligation "fake.exfalso" QuicksilverProofs.Guards.pair]
theorem fake_exfalso (h : False) :
    QuicksilverProofs.Guards.pair false false false false = true :=
  False.elim h
EOF

# 5. Hand-written def cannot masquerade as a generated whole-unit term.
expect_fail reject_hand_def "not a definition from QuicksilverProofs.Generated" <<'EOF'
import QuicksilverProofs.Obligation

def handRms (x : Nat) : Nat := x + 1

@[obligation "fake.hand_def" handRms]
theorem fake_hand (x : Nat) : handRms x = x + 1 := rfl
EOF

# 6. Implicit @[obligation] with zero generated deps is rejected (must use @[model]).
expect_fail reject_no_gen_deps "does not reference any definition from QuicksilverProofs.Generated" <<'EOF'
import QuicksilverProofs.Obligation

@[obligation "fake.no_gen"]
theorem fake_no_gen (x : Nat) : x + 1 = Nat.succ x := rfl
EOF

# 7. Paired obligation missing one required generated term in its statement is rejected (L54 guard).
expect_fail reject_missing_side "does not reference required generated term" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedMathOrder

@[obligation "fake.one_sided" QuicksilverProofs.MathOrder.rmsScale QuicksilverProofs.MathOrder.zigRmsScale]
theorem fake_one_sided {α : Type} (op : QuicksilverProofs.MathOrder.Arithmetic α) (w x inv : α) :
    QuicksilverProofs.MathOrder.rmsScale op w x inv = op.mul w (op.T (op.mul x inv)) :=
  rfl
EOF

# 8. A @[model] theorem can never discharge an @[obligation].
expect_fail reject_model_as_obligation "is tagged @\[model\] and cannot discharge" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[model "model.pair_copy"]
theorem model_pair_copy : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

attribute [obligation "fake.model_discharge" QuicksilverProofs.Guards.pair] model_pair_copy
EOF

# 9. Duplicate obligation ID on a different theorem is rejected.
expect_fail reject_duplicate_id "duplicate obligation id" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

@[obligation "dup.pair" QuicksilverProofs.Guards.pair]
theorem pair_a : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide

@[obligation "dup.pair" QuicksilverProofs.Guards.pair]
theorem pair_b : ∀ a b c d : Bool,
    QuicksilverProofs.Guards.pair a b c d = true ↔ a ∧ d ∧ (b ∨ c) := by decide
EOF

# 10. Phantom abbrev wrapper smuggling a generated constant into an unused arg is rejected.
expect_fail reject_phantom_wrapper "vacuous statement" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

abbrev PhantomWrap (_unused : Prop) (P : Prop) : Prop := P

@[obligation "fake.phantom" QuicksilverProofs.Guards.pair]
theorem fake_phantom : PhantomWrap (QuicksilverProofs.Guards.pair true true true true = true) True :=
  trivial
EOF

# 11. Non-reducible def wrapper smuggling a generated constant into an unused arg is rejected.
expect_fail reject_def_wrapper "vacuous statement" <<'EOF'
import QuicksilverProofs.Obligation
import QuicksilverProofs.GeneratedAlias

def SneakyWrap (_unused : Prop) (P : Prop) : Prop := P

@[obligation "fake.sneaky" QuicksilverProofs.Guards.pair]
theorem fake_sneaky : SneakyWrap (QuicksilverProofs.Guards.pair true true true true = true) True :=
  trivial
EOF

echo "ALL OBLIGATION ATTRIBUTE TESTS PASSED"
