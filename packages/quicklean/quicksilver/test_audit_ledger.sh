#!/usr/bin/env bash
# Fail-closed regression suite for packages/quicklean/quicksilver/Audit.lean (VL-B #241).
# Exercises the real Audit.lean script across every required negative and positive case:
#   1. QL_INPUT unset -> exit non-zero
#   2. QL_INPUT set without stock_rms_order -> exit non-zero
#   3. QL_LEDGER / QL_GENERATED unset -> exit non-zero (fails on pre-VL-B Audit.lean)
#   4. QL_LEDGER="" empty string -> exit non-zero
#   5. QL_LEDGER empty array [] -> exit non-zero
#   6. QL_GENERATED empty array [] -> exit non-zero
#   7. Missing QL_LEDGER file -> exit non-zero
#   8. Unverified obligation (missing @[obligation] theorem) -> exit non-zero
#   9. Refuted obligation (tautology against equiv claim) -> exit non-zero
#  10. Valid 1-of-1 whole-unit proved obligation -> exit 0
set -euo pipefail

DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

LAKE_BIN="$(command -v lake 2>/dev/null || true)"
if [[ -z "$LAKE_BIN" && -x "$HOME/.elan/bin/lake" ]]; then
  LAKE_BIN="$HOME/.elan/bin/lake"
fi
[[ -n "$LAKE_BIN" ]] || { echo "INCOMPLETE: lake not found" >&2; exit 1; }

"$LAKE_BIN" build >/dev/null

expect_fail() {
  local name="$1"
  local pat="$2"
  shift 2
  local log="$work/${name}.log"
  local rc=0
  "$@" >"$log" 2>&1 || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    echo "FAIL ($name): expected non-zero exit, got 0" >&2
    cat "$log" >&2
    exit 1
  fi
  if [[ -n "$pat" ]] && ! grep -qF "$pat" "$log"; then
    echo "FAIL ($name): expected pattern '$pat' not found in output:" >&2
    cat "$log" >&2
    exit 1
  fi
  echo "OK $name (exit $rc)"
}

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# 1 & 2. L03 checks directly on repo tree (no stock_rms_order).
expect_fail l03_unset_ql_input "INCOMPLETE: QL_INPUT unset" \
  env -u QL_INPUT -u QL_LEDGER -u QL_GENERATED "$LAKE_BIN" env lean Audit.lean
expect_fail l03_missing_stock "missing theorem QuicksilverProofs.MathOrder.stock_rms_order" \
  env -u QL_LEDGER -u QL_GENERATED QL_INPUT="$work" "$LAKE_BIN" env lean Audit.lean

# Build an isolated copy with stock_rms_order + synthetic @[obligation] probes.
tar --exclude=.lake --exclude=__pycache__ -cf - . | tar -xf - -C "$work"
if [[ -d .lake ]]; then
  cp -R .lake "$work/.lake"
fi
cd "$work"

printf '\ntheorem QuicksilverProofs.MathOrder.stock_rms_order : True := trivial\n' >> QuicksilverProofs/MathOrder.lean

cat > QuicksilverProofs/AuditProbe.lean <<'EOF'
import QuicksilverProofs.Obligation

namespace QuicksilverProofs.AuditProbe

def lhsProbe (x : Nat) : Nat := x + 1
def rhsProbe (x : Nat) : Nat := 1 + x

@[obligation "probe.equiv_ok"]
theorem probe_equiv_ok : ∀ (x : Nat), lhsProbe x = rhsProbe x := by
  intro x
  simp [lhsProbe, rhsProbe]
  omega

@[obligation "probe.taut"]
theorem probe_taut : True := trivial

end QuicksilverProofs.AuditProbe
EOF

echo 'import QuicksilverProofs.AuditProbe' >> QuicksilverProofs.lean
"$LAKE_BIN" build >/dev/null

cat > "$work/dump_hashes.lean" <<'EOF'
import Lean
import QuicksilverProofs.AuditProbe
open Lean QuicksilverProofs.Obligation
run_cmd do
  let env ← getEnv
  let some h1 := computeDefHash env `QuicksilverProofs.AuditProbe.lhsProbe | throwError "missing lhsProbe"
  let some h2 := computeDefHash env `QuicksilverProofs.AuditProbe.rhsProbe | throwError "missing rhsProbe"
  IO.println s!"H1={h1.toNat}"
  IO.println s!"H2={h2.toNat}"
EOF

hash_out="$("$LAKE_BIN" env lean "$work/dump_hashes.lean")"
H1="$(printf '%s\n' "$hash_out" | sed -n 's/^H1=//p')"
H2="$(printf '%s\n' "$hash_out" | sed -n 's/^H2=//p')"
[[ -n "$H1" && -n "$H2" ]] || { echo "FAIL: could not compute term hashes" >&2; exit 1; }

SHA="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
echo '[]' > "$work/empty.json"
printf '[{"unit":"probe","unit_hash":"%s","whole_unit":true,"term_hashes":{"QuicksilverProofs.AuditProbe.lhsProbe":"%s","QuicksilverProofs.AuditProbe.rhsProbe":"%s"}}]\n' \
  "$SHA" "$H1" "$H2" > "$work/gen_ok.json"
printf '[{"id":"probe.equiv_ok","unit":"probe","unit_hash":"%s","whole_unit":true,"claim":{"kind":"equiv","lhs":"QuicksilverProofs.AuditProbe.lhsProbe","rhs":"QuicksilverProofs.AuditProbe.rhsProbe"}}]\n' \
  "$SHA" > "$work/ledger_ok.json"
printf '[{"id":"probe.missing_thm","unit":"probe","unit_hash":"%s","whole_unit":true,"claim":{"kind":"equiv","lhs":"QuicksilverProofs.AuditProbe.lhsProbe","rhs":"QuicksilverProofs.AuditProbe.rhsProbe"}}]\n' \
  "$SHA" > "$work/ledger_unverified.json"
printf '[{"id":"probe.taut","unit":"probe","unit_hash":"%s","whole_unit":true,"claim":{"kind":"equiv","lhs":"QuicksilverProofs.AuditProbe.lhsProbe","rhs":"QuicksilverProofs.AuditProbe.rhsProbe"}}]\n' \
  "$SHA" > "$work/ledger_refuted.json"

# 3-9. Negative fail-closed matrix.
expect_fail unset_ledger "INCOMPLETE: QL_LEDGER and QL_GENERATED must both be set" \
  env -u QL_LEDGER -u QL_GENERATED QL_INPUT="$work" "$LAKE_BIN" env lean Audit.lean
expect_fail empty_env_ledger "INCOMPLETE: QL_LEDGER and QL_GENERATED must both be set" \
  env QL_INPUT="$work" QL_LEDGER="" QL_GENERATED="" "$LAKE_BIN" env lean Audit.lean
expect_fail empty_ledger_array "QL_LEDGER obligation list is empty" \
  env QL_INPUT="$work" QL_LEDGER="$work/empty.json" QL_GENERATED="$work/gen_ok.json" "$LAKE_BIN" env lean Audit.lean
expect_fail empty_generated_array "QL_GENERATED unit list is empty" \
  env QL_INPUT="$work" QL_LEDGER="$work/ledger_ok.json" QL_GENERATED="$work/empty.json" "$LAKE_BIN" env lean Audit.lean
expect_fail missing_ledger_file "" \
  env QL_INPUT="$work" QL_LEDGER="$work/does-not-exist.json" QL_GENERATED="$work/gen_ok.json" "$LAKE_BIN" env lean Audit.lean
expect_fail unverified_obligation "INCOMPLETE: 1 obligation(s) unverified" \
  env QL_INPUT="$work" QL_LEDGER="$work/ledger_unverified.json" QL_GENERATED="$work/gen_ok.json" "$LAKE_BIN" env lean Audit.lean
expect_fail refuted_obligation "REFUTED: 1 obligation(s)" \
  env QL_INPUT="$work" QL_LEDGER="$work/ledger_refuted.json" QL_GENERATED="$work/gen_ok.json" "$LAKE_BIN" env lean Audit.lean

# 10. Positive 1-of-1 proved obligation -> exit 0.
QL_INPUT="$work" QL_LEDGER="$work/ledger_ok.json" QL_GENERATED="$work/gen_ok.json" \
  "$LAKE_BIN" env lean Audit.lean > "$work/ok.log" 2>&1
grep -Fxq "QUICKLEAN_OBLIGATION probe.equiv_ok probe $SHA proved QuicksilverProofs.AuditProbe.probe_equiv_ok" "$work/ok.log"
grep -qE '^QUICKLEAN_MUTATION_TARGET QuicksilverProofs\.AuditProbe\.probe_equiv_ok [1-9][0-9]* [1-9][0-9]*$' "$work/ok.log"
grep -Fxq "code obligations proved: 1 of 1" "$work/ok.log"
echo "OK proved_1_of_1 (exit 0)"

echo "ALL AUDIT.LEAN FAIL-CLOSED CHECKS OK"
