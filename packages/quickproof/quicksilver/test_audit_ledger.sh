#!/usr/bin/env bash
# Fail-closed regression suite for Audit.lean (L03, unset/empty/missing/unverified/refuted, proved 1-of-1).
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
expect_fail l03_unset_qp_input "INCOMPLETE: QP_INPUT unset" \
  env -u QP_INPUT -u QP_LEDGER -u QP_GENERATED "$LAKE_BIN" env lean Audit.lean
expect_fail l03_missing_stock "missing theorem QuicksilverProofs.MathOrder.stock_rms_order" \
  env -u QP_LEDGER -u QP_GENERATED QP_INPUT="$work" "$LAKE_BIN" env lean Audit.lean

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
expect_fail unset_ledger "INCOMPLETE: QP_LEDGER and QP_GENERATED must both be set" \
  env -u QP_LEDGER -u QP_GENERATED QP_INPUT="$work" "$LAKE_BIN" env lean Audit.lean
expect_fail empty_env_ledger "INCOMPLETE: QP_LEDGER and QP_GENERATED must both be set" \
  env QP_INPUT="$work" QP_LEDGER="" QP_GENERATED="" "$LAKE_BIN" env lean Audit.lean
expect_fail empty_ledger_array "QP_LEDGER obligation list is empty" \
  env QP_INPUT="$work" QP_LEDGER="$work/empty.json" QP_GENERATED="$work/gen_ok.json" "$LAKE_BIN" env lean Audit.lean
expect_fail empty_generated_array "QP_GENERATED unit list is empty" \
  env QP_INPUT="$work" QP_LEDGER="$work/ledger_ok.json" QP_GENERATED="$work/empty.json" "$LAKE_BIN" env lean Audit.lean
expect_fail missing_ledger_file "" \
  env QP_INPUT="$work" QP_LEDGER="$work/does-not-exist.json" QP_GENERATED="$work/gen_ok.json" "$LAKE_BIN" env lean Audit.lean
expect_fail unverified_obligation "INCOMPLETE: 1 obligation(s) unverified" \
  env QP_INPUT="$work" QP_LEDGER="$work/ledger_unverified.json" QP_GENERATED="$work/gen_ok.json" "$LAKE_BIN" env lean Audit.lean
expect_fail refuted_obligation "REFUTED: 1 obligation(s)" \
  env QP_INPUT="$work" QP_LEDGER="$work/ledger_refuted.json" QP_GENERATED="$work/gen_ok.json" "$LAKE_BIN" env lean Audit.lean

# 10. Positive 1-of-1 proved obligation -> exit 0.
QP_INPUT="$work" QP_LEDGER="$work/ledger_ok.json" QP_GENERATED="$work/gen_ok.json" \
  "$LAKE_BIN" env lean Audit.lean > "$work/ok.log" 2>&1
grep -Fxq "QUICKPROOF_OBLIGATION probe.equiv_ok probe $SHA proved QuicksilverProofs.AuditProbe.probe_equiv_ok" "$work/ok.log"
grep -qE '^QUICKPROOF_MUTATION_TARGET QuicksilverProofs\.AuditProbe\.probe_equiv_ok [1-9][0-9]* [1-9][0-9]*$' "$work/ok.log"
grep -Fxq "code obligations proved: 1 of 1" "$work/ok.log"
echo "OK proved_1_of_1 (exit 0)"

echo "ALL AUDIT.LEAN FAIL-CLOSED CHECKS OK"
