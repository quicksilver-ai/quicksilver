#!/usr/bin/env bash
# Fail-closed regression suite for Audit.lean (L03, ledger/caveat/provenance gates, QP_AUDIT_OUT is only ever a new file).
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

# 1 & 2. L03 checks directly on repo tree. An early error writes no QP_AUDIT_OUT.
expect_fail l03_unset_qp_input "INCOMPLETE: QP_INPUT unset" \
  env -u QP_INPUT -u QP_LEDGER -u QP_GENERATED QP_AUDIT_OUT="$work/early.audit.json" \
  "$LAKE_BIN" env lean Audit.lean
test ! -e "$work/early.audit.json"
echo "OK early_error_writes_no_audit_out"

expect_fail l03_missing_stock "missing theorem QuicksilverProofs.MathOrder.stock_rms_order" \
  env -u QP_LEDGER -u QP_GENERATED QP_INPUT="$work" "$LAKE_BIN" env lean Audit.lean

# Build an isolated copy with stock_rms_order + synthetic @[obligation] probes (equiv + ir_equiv).
tar --exclude=.lake --exclude=__pycache__ -cf - . | tar -xf - -C "$work"
if [[ -d .lake ]]; then
  cp -R .lake "$work/.lake"
fi
cd "$work"

printf '\ntheorem QuicksilverProofs.MathOrder.stock_rms_order : True := trivial\n' >> QuicksilverProofs/MathOrder.lean

cat > QuicksilverProofs/AuditProbe.lean <<'EOF'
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

namespace QuicksilverProofs.AuditProbe

open Llvmlean.Equiv

def lhsProbe (x : Nat) : Nat := x + 1
def rhsProbe (x : Nat) : Nat := 1 + x

@[obligation "probe.equiv_ok"]
theorem probe_equiv_ok : ∀ (x : Nat), lhsProbe x = rhsProbe x := by
  intro x
  simp [lhsProbe, rhsProbe]
  omega

@[obligation "probe.taut"]
theorem probe_taut : True := trivial

def qsIrLoop : IrFunc := { id := 1, val := 42 }
def mlxIrLoop : IrFunc := { id := 2, val := 42 }
def mlxIrDiff : IrFunc := { id := 3, val := 99 }
def relIr : LaunchRel := { tag := 7 }
def caseIr : Case := { h := 8192 }
def rhoIr : RefModel := { rhoTag := 1 }
def witnessIr : ConcreteInputs := { x := 5 }

@[obligation "rms_norm_bf16/looped/H8192_ls1024_w1_res0"]
theorem ir_equiv_ok : PairEquivClaim qsIrLoop mlxIrLoop relIr caseIr := by
  unfold PairEquivClaim; decide +kernel

@[obligation "rms_norm_bf16/single/H256_diff"]
theorem ir_refute_ok : PairRefuteClaim rhoIr qsIrLoop mlxIrDiff relIr caseIr witnessIr := by
  unfold PairRefuteClaim; decide +kernel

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
  for (label, n) in #[
    ("H1", `QuicksilverProofs.AuditProbe.lhsProbe),
    ("H2", `QuicksilverProofs.AuditProbe.rhsProbe),
    ("HQS", `QuicksilverProofs.AuditProbe.qsIrLoop),
    ("HMLX", `QuicksilverProofs.AuditProbe.mlxIrLoop),
    ("HDIFF", `QuicksilverProofs.AuditProbe.mlxIrDiff),
    ("HREL", `QuicksilverProofs.AuditProbe.relIr),
    ("HCASE", `QuicksilverProofs.AuditProbe.caseIr),
    ("HRHO", `QuicksilverProofs.AuditProbe.rhoIr),
    ("HWIT", `QuicksilverProofs.AuditProbe.witnessIr)
  ] do
    let some h := computeDefHash env n | throwError "missing {n}"
    IO.println s!"{label}={h.toNat}"
EOF

hash_out="$("$LAKE_BIN" env lean "$work/dump_hashes.lean")"
get_h() { printf '%s\n' "$hash_out" | sed -n "s/^$1=//p"; }
H1="$(get_h H1)"; H2="$(get_h H2)"
HQS="$(get_h HQS)"; HMLX="$(get_h HMLX)"; HDIFF="$(get_h HDIFF)"
HREL="$(get_h HREL)"; HCASE="$(get_h HCASE)"; HRHO="$(get_h HRHO)"; HWIT="$(get_h HWIT)"
[[ -n "$H1" && -n "$HQS" && -n "$HWIT" ]] || { echo "FAIL: could not compute term hashes" >&2; exit 1; }

SHA="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
QS_IR="1111111111111111111111111111111111111111111111111111111111111111"
MLX_IR="2222222222222222222222222222222222222222222222222222222222222222"
BAD_IR="3333333333333333333333333333333333333333333333333333333333333333"
FILE_SHA="4444444444444444444444444444444444444444444444444444444444444444"
OUT_SHA="5555555555555555555555555555555555555555555555555555555555555555"
BIN_SHA="6666666666666666666666666666666666666666666666666666666666666666"
BUNDLE_SHA="7777777777777777777777777777777777777777777777777777777777777777"
COMMIT_SHA="0123456789abcdef0123456789abcdef01234567"
WF_ID="quicksilver-ai/quicksilver/.github/workflows/verdict.yml@refs/heads/main"
RUN_ID="run-20261217"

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

# 10. Positive 1-of-1 non-ir_equiv proved obligation -> exit 0.
QP_INPUT="$work" QP_LEDGER="$work/ledger_ok.json" QP_GENERATED="$work/gen_ok.json" \
  "$LAKE_BIN" env lean Audit.lean > "$work/ok.log" 2>&1
grep -Fxq "QUICKPROOF_OBLIGATION probe.equiv_ok probe $SHA proved QuicksilverProofs.AuditProbe.probe_equiv_ok" "$work/ok.log"
grep -qE '^QUICKPROOF_MUTATION_TARGET QuicksilverProofs\.AuditProbe\.probe_equiv_ok [1-9][0-9]* [1-9][0-9]*$' "$work/ok.log"
grep -Fxq "code obligations proved: 1 of 1" "$work/ok.log"
echo "OK proved_1_of_1 (exit 0)"

# 11. ir_equiv fixtures, caveat registry (targets/caveats.json), provenance, and structured QP_AUDIT_OUT.
cat > "$work/ir_gen.json" <<EOF
[
  {
    "unit": "rms_norm_bf16/looped/H8192_ls1024_w1_res0",
    "unit_hash": "$SHA",
    "qs_ir_hash": "$QS_IR",
    "mlx_ir_hash": "$MLX_IR",
    "whole_unit": true,
    "op_family": "rms_norm",
    "proved_shape": "H8192_ls1024_w1_res0",
    "caveats": ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"],
    "lean_file_sha256": "$FILE_SHA",
    "out_term_hashes": {"qs": "$OUT_SHA", "mlx": "$OUT_SHA"},
    "key": {"qs_ir_sha256": "$QS_IR", "mlx_ir_sha256": "$MLX_IR"},
    "term_hashes": {
      "QuicksilverProofs.AuditProbe.qsIrLoop": "$HQS",
      "QuicksilverProofs.AuditProbe.mlxIrLoop": "$HMLX",
      "QuicksilverProofs.AuditProbe.relIr": "$HREL",
      "QuicksilverProofs.AuditProbe.caseIr": "$HCASE"
    }
  },
  {
    "unit": "rms_norm_bf16/single/H256_diff",
    "unit_hash": "$SHA",
    "qs_ir_hash": "$QS_IR",
    "mlx_ir_hash": "$MLX_IR",
    "whole_unit": true,
    "op_family": "rms_norm",
    "proved_shape": "H256_diff",
    "caveats": ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"],
    "caveat_notes": ["nan_only_difference: payload differs under ref:rho_v1_l2r_cr"],
    "first_diff_reason": "cell=out[0] path=[1,0,0] qs=fmul(inv,x) mlx=fmul(x,inv)",
    "first_diff": {
      "cell": {"buf": "out", "idx": 0},
      "path": [1, 0, 0],
      "qs": {"head": "fmul", "fn": "qs_rms", "block": "bb1", "inst": 7, "ssa": "%153", "dbg": "qs_ops.metal:100"},
      "mlx": {"head": "fmul", "fn": "mlx_rms", "block": "bb1", "inst": 5, "ssa": "%86"}
    },
    "search_summary_file": "search/rms_single.json",
    "term_hashes": {
      "QuicksilverProofs.AuditProbe.qsIrLoop": "$HQS",
      "QuicksilverProofs.AuditProbe.mlxIrDiff": "$HDIFF",
      "QuicksilverProofs.AuditProbe.relIr": "$HREL",
      "QuicksilverProofs.AuditProbe.caseIr": "$HCASE",
      "QuicksilverProofs.AuditProbe.rhoIr": "$HRHO",
      "QuicksilverProofs.AuditProbe.witnessIr": "$HWIT"
    }
  }
]
EOF

cat > "$work/ci_tests.json" <<EOF
{
  "schema": "quickproof/caveat-tests/v1",
  "tests": [
    {
      "test_id": "caveat:air_subnormal_flush",
      "status": "passed",
      "provenance": {
        "kind": "same_ci_run",
        "run_id": "$RUN_ID",
        "commit_sha": "$COMMIT_SHA",
        "workflow_identity": "$WF_ID"
      }
    }
  ]
}
EOF

cat > "$work/device_fragments.json" <<EOF
{
  "schema": "quickproof/verified-device-fragments/v1",
  "fragments": [
    {
      "test_id": "caveat:nan_rmsnorm",
      "status": "passed",
      "run_id": "dev-run-42",
      "commit_sha": "$COMMIT_SHA",
      "test_binary_sha256": "$BIN_SHA",
      "workflow_identity": "$WF_ID",
      "attestation_bundle_sha256": "$BUNDLE_SHA"
    },
    {
      "test_id": "caveat:precision_rmsnorm_H8192",
      "status": "passed",
      "run_id": "dev-run-42",
      "commit_sha": "$COMMIT_SHA",
      "test_binary_sha256": "$BIN_SHA",
      "workflow_identity": "$WF_ID",
      "attestation_bundle_sha256": "$BUNDLE_SHA"
    },
    {
      "test_id": "caveat:air_fmuladd_fusion",
      "status": "passed",
      "run_id": "dev-run-42",
      "commit_sha": "$COMMIT_SHA",
      "test_binary_sha256": "$BIN_SHA",
      "workflow_identity": "$WF_ID",
      "attestation_bundle_sha256": "$BUNDLE_SHA"
    }
  ]
}
EOF

cat > "$work/ir_ledger_proved.json" <<EOF
[{
  "id": "rms_norm_bf16/looped/H8192_ls1024_w1_res0",
  "unit": "rms_norm_bf16/looped/H8192_ls1024_w1_res0",
  "unit_hash": "$SHA",
  "qs_ir_hash": "$QS_IR",
  "mlx_ir_hash": "$MLX_IR",
  "ir_dialect": "air",
  "op_family": "rms_norm",
  "proved_shape": "H8192_ls1024_w1_res0",
  "pair_id": "qs_rms__rms_looped",
  "claim_kind": "all_float_models",
  "caveats": ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"],
  "whole_unit": true,
  "claim": {
    "kind": "ir_equiv",
    "qs_def": "QuicksilverProofs.AuditProbe.qsIrLoop",
    "mlx_def": "QuicksilverProofs.AuditProbe.mlxIrLoop",
    "launch_rel_def": "QuicksilverProofs.AuditProbe.relIr",
    "case_def": "QuicksilverProofs.AuditProbe.caseIr"
  }
}]
EOF

cat > "$work/proof_gate_ok.json" <<EOF
{
  "schema": "quickproof/proof-gate/v2",
  "commit_sha": "$COMMIT_SHA",
  "run_id": "$RUN_ID",
  "workflow_identity": "$WF_ID",
  "generator": {
    "llvmlean_commit": "$COMMIT_SHA",
    "llvm_sha256": "$FILE_SHA",
    "air_manifest_sha256": "$OUT_SHA"
  },
  "records": [
    {
      "name": "QuicksilverProofs.AuditProbe.ir_equiv_ok",
      "pair_id": "qs_rms__rms_looped",
      "op_family": "rms_norm",
      "proved_shape": "H8192_ls1024_w1_res0",
      "claim_kind": "all_float_models",
      "axioms": ["propext", "Quot.sound"],
      "verdict": "ok",
      "reason": "",
      "commit_sha": "$COMMIT_SHA",
      "run_id": "$RUN_ID",
      "workflow_identity": "$WF_ID"
    }
  ]
}
EOF

# 11a. Proved with default targets/caveats.json + proof-gate.json + same_ci_run + verified device fragments.
env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_PROOF_GATE="$work/proof_gate_ok.json" \
  QP_CAVEAT_TESTS="$work/ci_tests.json" QP_VERIFIED_DEVICE_FRAGMENTS="$work/device_fragments.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  QP_AUDIT_OUT="$work/ir_proved.audit.json" "$LAKE_BIN" env lean Audit.lean > "$work/ir_proved.log" 2>&1
grep -qF "caveats=[nan_propagation_not_covered,gpu_lowering_precision_not_covered]" "$work/ir_proved.log"
python3 - "$work/ir_proved.audit.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
assert len(rows) == 1, rows
r = rows[0]
assert r["status"] == "proved", r
assert r["ir_dialect"] == "air", r
assert r["op_family"] == "rms_norm", r
assert r["proved_shape"] == "H8192_ls1024_w1_res0", r
assert r["pair_id"] == "qs_rms__rms_looped" and r["claim_kind"] == "all_float_models", r
assert r["caveats"] == ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"], r
assert len(r["caveat_tests_passed"]) == 4, r
assert r["caveat_device"] is None, r
assert r["axioms"] == ["propext", "Quot.sound"], r
assert r["qs_ir_hash"] == "1" * 64 and r["mlx_ir_hash"] == "2" * 64, r
assert r["out_term_hashes"] == {"qs": "5" * 64, "mlx": "5" * 64}, r
assert r["key"] == {"qs_ir_sha256": "1" * 64, "mlx_ir_sha256": "2" * 64}, r
PY
echo "OK ir_equiv_proved_with_proof_gate_and_caveats"

# 11a1. The caveat-test producer's own format as the only caveat source: src/caveat_tests_golden.json
# is what src/caveat_test_runner.zig renders byte for byte (its unit test), with no device
# fragments. Every covering test passed in this run, so the row is proved.
env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_PROOF_GATE="$work/proof_gate_ok.json" QP_CAVEAT_TESTS="$DIR/../../../src/caveat_tests_golden.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  QP_AUDIT_OUT="$work/ir_producer.audit.json" "$LAKE_BIN" env lean Audit.lean > "$work/ir_producer.log" 2>&1
python3 - "$work/ir_producer.audit.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))[0]
assert r["status"] == "proved", r
assert sorted(r["caveat_tests_passed"]) == ["caveat:air_fmuladd_fusion", "caveat:air_subnormal_flush",
                                            "caveat:nan_rmsnorm", "caveat:precision_rmsnorm_H8192"], r
assert r["caveat_device"] == {"name": "Apple Paravirtual device", "os_build": "26B123",
                              "host_chip": "Apple M5 Max (Virtual)"}, r
PY
echo "OK ir_equiv_proved_from_producer_format"
# A row that is not proved carries no device, and a device that is not an object fails the parse.
expect_fail ir_equiv_producer_unproved "INCOMPLETE: 1 obligation(s) unverified" \
  env -u QP_PROOF_GATE QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_CAVEAT_TESTS="$DIR/../../../src/caveat_tests_golden.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  QP_AUDIT_OUT="$work/ir_producer_unproved.audit.json" "$LAKE_BIN" env lean Audit.lean
python3 - "$work/ir_producer_unproved.audit.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))[0]
assert r["status"] == "unverified" and r["caveat_device"] is None, r
PY
echo "OK ir_equiv_unproved_row_has_no_device"
python3 - "$DIR/../../../src/caveat_tests_golden.json" "$work/caveat_device_string.json" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
doc["device"] = "Apple Paravirtual device"
json.dump(doc, open(sys.argv[2], "w"))
PY
expect_fail reject_caveat_device_not_object "QP_CAVEAT_TESTS parse error" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_CAVEAT_TESTS="$work/caveat_device_string.json" "$LAKE_BIN" env lean Audit.lean

# 11a2. Unset QP_PROOF_GATE or empty records: [] MUST keep ir_equiv unverified even when all caveat tests pass.
expect_fail ir_equiv_no_proof_gate "INCOMPLETE: 1 obligation(s) unverified" \
  env -u QP_PROOF_GATE QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_CAVEAT_TESTS="$work/ci_tests.json" QP_VERIFIED_DEVICE_FRAGMENTS="$work/device_fragments.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  QP_AUDIT_OUT="$work/ir_nopg.audit.json" "$LAKE_BIN" env lean Audit.lean
python3 - "$work/ir_nopg.audit.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
assert rows[0]["status"] == "unverified", rows
assert "proof-gate.json" in rows[0]["reason"], rows
PY
echo "OK ir_equiv_unset_proof_gate_stays_unverified"

cat > "$work/proof_gate_empty.json" <<EOF
{
  "schema": "quickproof/proof-gate/v2",
  "commit_sha": "$COMMIT_SHA",
  "run_id": "$RUN_ID",
  "workflow_identity": "$WF_ID",
  "records": []
}
EOF
expect_fail ir_equiv_empty_proof_gate "INCOMPLETE: 1 obligation(s) unverified" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_PROOF_GATE="$work/proof_gate_empty.json" \
  QP_CAVEAT_TESTS="$work/ci_tests.json" QP_VERIFIED_DEVICE_FRAGMENTS="$work/device_fragments.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  "$LAKE_BIN" env lean Audit.lean

cat > "$work/proof_gate_mismatch_run.json" <<EOF
{
  "schema": "quickproof/proof-gate/v2",
  "commit_sha": "$COMMIT_SHA",
  "run_id": "$RUN_ID",
  "workflow_identity": "$WF_ID",
  "records": [
    {
      "name": "QuicksilverProofs.AuditProbe.ir_equiv_ok",
      "pair_id": "qs_rms__rms_looped",
      "op_family": "rms_norm",
      "proved_shape": "H8192_ls1024_w1_res0",
      "claim_kind": "all_float_models",
      "axioms": ["propext"],
      "verdict": "ok",
      "reason": "",
      "commit_sha": "$COMMIT_SHA",
      "run_id": "other-run",
      "workflow_identity": "$WF_ID"
    }
  ]
}
EOF
expect_fail reject_pg_mismatched_record_run "run_id 'other-run' != top-level" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_PROOF_GATE="$work/proof_gate_mismatch_run.json" \
  QP_AUDIT_OUT="$work/ir_bad_pg.audit.json" "$LAKE_BIN" env lean Audit.lean
test ! -e "$work/ir_bad_pg.audit.json"
echo "OK reject_pg_mismatched_record_run_writes_no_json"

# pg_case NAME EDIT PATTERN: proof_gate_ok.json with one field changed (EDIT, a Python statement on
# `doc`) fails the audit with PATTERN.
pg_case() {
  python3 - "$work/proof_gate_ok.json" "$work/$1.json" "$2" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
exec(sys.argv[3])
json.dump(doc, open(sys.argv[2], "w"))
PY
  expect_fail "$1" "$3" \
    env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
    QP_PROOF_GATE="$work/$1.json" "$LAKE_BIN" env lean Audit.lean
}
pg_case reject_pg_bad_top_commit 'doc["commit_sha"] = "not-a-sha"' "invalid top-level commit_sha 'not-a-sha'"
pg_case reject_pg_mismatched_record_commit 'doc["records"][0]["commit_sha"] = "1" * 40' \
  "commit_sha '1111111111111111111111111111111111111111' != top-level"
pg_case reject_pg_mismatched_record_workflow 'doc["records"][0]["workflow_identity"] = "other-wf"' \
  "workflow_identity 'other-wf' != top-level"
pg_case reject_pg_v1 'doc["schema"] = "quickproof/proof-gate/v1"' \
  "unsupported QP_PROOF_GATE schema 'quickproof/proof-gate/v1'"
pg_case reject_pg_record_without_pair_id 'del doc["records"][0]["pair_id"]' "pair_id"
pg_case reject_pg_record_without_claim_kind 'del doc["records"][0]["claim_kind"]' "claim_kind"

# 11a3. A lawful row: targets/caveats.json does not register float_laws_assumed until its GPU
# probes land, so the audit fails and nothing is proved. A row without claim_kind fails the parse.
python3 - "$work/ir_ledger_proved.json" "$work/ir_ledger_lawful.json" "$work/ir_ledger_no_kind.json" \
  "$work/proof_gate_ok.json" "$work/proof_gate_lawful.json" "$work/ir_gen.json" "$work/ir_gen_lawful.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
rows[0]["claim_kind"] = "lawful_float_models"
rows[0]["caveats"].append("float_laws_assumed")
json.dump(rows, open(sys.argv[2], "w"))
rows = json.load(open(sys.argv[1]))
del rows[0]["claim_kind"]
json.dump(rows, open(sys.argv[3], "w"))
doc = json.load(open(sys.argv[4]))
doc["records"][0]["claim_kind"] = "lawful_float_models"
json.dump(doc, open(sys.argv[5], "w"))
gen = json.load(open(sys.argv[6]))
gen[0]["caveats"].append("float_laws_assumed")
json.dump(gen, open(sys.argv[7], "w"))
PY
expect_fail ir_equiv_lawful_unregistered_caveat "caveat 'float_laws_assumed' is not registered" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_lawful.json" QP_GENERATED="$work/ir_gen_lawful.json" \
  QP_PROOF_GATE="$work/proof_gate_lawful.json" \
  QP_CAVEAT_TESTS="$work/ci_tests.json" QP_VERIFIED_DEVICE_FRAGMENTS="$work/device_fragments.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  QP_AUDIT_OUT="$work/ir_lawful.audit.json" "$LAKE_BIN" env lean Audit.lean
test ! -e "$work/ir_lawful.audit.json"
echo "OK ir_equiv_lawful_unregistered_caveat_writes_no_json"
expect_fail ir_equiv_row_without_claim_kind "claim_kind" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_no_kind.json" QP_GENERATED="$work/ir_gen.json" \
  QP_PROOF_GATE="$work/proof_gate_ok.json" "$LAKE_BIN" env lean Audit.lean

# 11b. Headless CI (no device fragments) -> stays unverified, emits structured JSON with caveats, exits non-zero.
expect_fail ir_equiv_headless_no_device "INCOMPLETE: 1 obligation(s) unverified" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_PROOF_GATE="$work/proof_gate_ok.json" \
  QP_CAVEAT_TESTS="$work/ci_tests.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  QP_AUDIT_OUT="$work/ir_headless.audit.json" "$LAKE_BIN" env lean Audit.lean
python3 - "$work/ir_headless.audit.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
assert rows[0]["status"] == "unverified", rows
assert "caveat:nan_rmsnorm" in rows[0]["reason"], rows
assert rows[0]["caveats"] == ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"], rows
PY
echo "OK ir_equiv_headless_stays_unverified"

# 11c. Missing ir_dialect in JSON must fail closed (no silent fallback to "air").
cat > "$work/ir_ledger_no_dialect.json" <<EOF
[{
  "id": "rms_norm_bf16/looped/H8192_ls1024_w1_res0",
  "unit": "rms_norm_bf16/looped/H8192_ls1024_w1_res0",
  "unit_hash": "$SHA",
  "qs_ir_hash": "$QS_IR",
  "mlx_ir_hash": "$MLX_IR",
  "op_family": "rms_norm",
  "proved_shape": "H8192_ls1024_w1_res0",
  "pair_id": "qs_rms__rms_looped",
  "claim_kind": "all_float_models",
  "caveats": ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"],
  "whole_unit": true,
  "claim": {
    "kind": "ir_equiv",
    "qs_def": "QuicksilverProofs.AuditProbe.qsIrLoop",
    "mlx_def": "QuicksilverProofs.AuditProbe.mlxIrLoop",
    "launch_rel_def": "QuicksilverProofs.AuditProbe.relIr",
    "case_def": "QuicksilverProofs.AuditProbe.caseIr"
  }
}]
EOF
expect_fail ir_equiv_missing_ir_dialect "QP_LEDGER parse error" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_no_dialect.json" QP_GENERATED="$work/ir_gen.json" \
  "$LAKE_BIN" env lean Audit.lean

# 11d. Caller-supplied attestation_verified or attested_device_fragment in QP_CAVEAT_TESTS is forbidden.
cat > "$work/forged_ci_tests.json" <<EOF
{
  "schema": "quickproof/caveat-tests/v1",
  "tests": [
    {
      "test_id": "caveat:nan_rmsnorm",
      "status": "passed",
      "provenance": {
        "kind": "same_ci_run",
        "run_id": "$RUN_ID",
        "commit_sha": "$COMMIT_SHA",
        "workflow_identity": "$WF_ID",
        "attestation_verified": true
      }
    }
  ]
}
EOF
expect_fail reject_caller_attestation_in_ci_tests "forbidden in a QP_CAVEAT_TESTS provenance" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_CAVEAT_TESTS="$work/forged_ci_tests.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  "$LAKE_BIN" env lean Audit.lean

cat > "$work/forged_ci_item.json" <<EOF
{
  "schema": "quickproof/caveat-tests/v1",
  "tests": [
    {
      "test_id": "caveat:nan_rmsnorm",
      "status": "passed",
      "attestation_verified": true,
      "provenance": {
        "kind": "same_ci_run",
        "run_id": "$RUN_ID",
        "commit_sha": "$COMMIT_SHA",
        "workflow_identity": "$WF_ID"
      }
    }
  ]
}
EOF
expect_fail reject_caller_attestation_on_ci_test "forbidden on a QP_CAVEAT_TESTS test" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_CAVEAT_TESTS="$work/forged_ci_item.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  "$LAKE_BIN" env lean Audit.lean

# The audit only ever creates a new QP_AUDIT_OUT. Whatever already exists there fails the run and
# is left exactly as it was: a stale output, the ledger itself, a hardlink or symlink to it, a file
# inside QP_INPUT, a dangling symlink, a directory.
out_forms=$work/out_forms
mkdir -p "$out_forms/dir"
cp "$work/ir_ledger_proved.json" "$out_forms/ledger.json"
echo '[{"status":"proved","stale":true}]' > "$out_forms/stale.json"
ln "$out_forms/ledger.json" "$out_forms/hardlink.json"
ln -s "$out_forms/ledger.json" "$out_forms/symlink.json"
ln -s "$out_forms/nowhere.json" "$out_forms/dangling.json"
cp QuicksilverProofs/MathOrder.lean "$out_forms/MathOrder.lean"
snapshot() { (cd "$out_forms" && ls -l && shasum -a 256 ledger.json stale.json MathOrder.lean); }
before=$(snapshot)
for out in stale.json ledger.json hardlink.json symlink.json dangling.json MathOrder.lean dir; do
  expect_fail "audit_out_exists_$out" "QP_AUDIT_OUT '$out_forms/$out' must be a new path" \
    env QP_INPUT="$out_forms" QP_LEDGER="$out_forms/ledger.json" QP_GENERATED="$work/ir_gen.json" \
    QP_AUDIT_OUT="$out_forms/$out" "$LAKE_BIN" env lean Audit.lean
  [[ $(snapshot) == "$before" ]] ||
    { echo "FAIL ($out): an existing QP_AUDIT_OUT path or an input changed" >&2; exit 1; }
done
echo "OK audit_out_existing_paths_untouched"

cat > "$work/forged_ci_device_kind.json" <<EOF
{
  "schema": "quickproof/caveat-tests/v1",
  "tests": [
    {
      "test_id": "caveat:nan_rmsnorm",
      "status": "passed",
      "provenance": {
        "kind": "attested_device_fragment",
        "run_id": "dev-run-42",
        "commit_sha": "$COMMIT_SHA",
        "test_binary_sha256": "$BIN_SHA",
        "workflow_identity": "$WF_ID"
      }
    }
  ]
}
EOF
expect_fail reject_device_kind_in_ci_tests "attested_device_fragment is forbidden in QP_CAVEAT_TESTS" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_CAVEAT_TESTS="$work/forged_ci_device_kind.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  "$LAKE_BIN" env lean Audit.lean

cat > "$work/bad_device_bundle.json" <<EOF
{
  "schema": "quickproof/verified-device-fragments/v1",
  "fragments": [
    {
      "test_id": "caveat:nan_rmsnorm",
      "status": "passed",
      "run_id": "dev-run-42",
      "commit_sha": "$COMMIT_SHA",
      "test_binary_sha256": "$BIN_SHA",
      "workflow_identity": "$WF_ID",
      "attestation_bundle_sha256": "not-a-sha256"
    }
  ]
}
EOF
expect_fail reject_bad_bundle_sha "invalid attestation_bundle_sha256" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_VERIFIED_DEVICE_FRAGMENTS="$work/bad_device_bundle.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  "$LAKE_BIN" env lean Audit.lean

cat > "$work/forged_device_bool.json" <<EOF
{
  "schema": "quickproof/verified-device-fragments/v1",
  "fragments": [
    {
      "test_id": "caveat:nan_rmsnorm",
      "status": "passed",
      "run_id": "dev-run-42",
      "commit_sha": "$COMMIT_SHA",
      "test_binary_sha256": "$BIN_SHA",
      "workflow_identity": "$WF_ID",
      "attestation_bundle_sha256": "$BUNDLE_SHA",
      "attestation_verified": true
    }
  ]
}
EOF
expect_fail reject_caller_attestation_in_device_fragments "attestation_verified" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_VERIFIED_DEVICE_FRAGMENTS="$work/forged_device_bool.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" QP_AUDIT_WORKFLOW_IDENTITY="$WF_ID" QP_AUDIT_RUN_ID="$RUN_ID" \
  "$LAKE_BIN" env lean Audit.lean

expect_fail reject_partial_audit_context "QP_AUDIT_COMMIT_SHA and QP_AUDIT_WORKFLOW_IDENTITY must both be set" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_AUDIT_COMMIT_SHA="$COMMIT_SHA" "$LAKE_BIN" env lean Audit.lean

echo '{"schema":"wrong/v0","caveats":[]}' > "$work/bad_registry.json"
expect_fail reject_bad_registry_schema "unsupported caveat registry schema" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_proved.json" QP_GENERATED="$work/ir_gen.json" \
  QP_CAVEATS_REGISTRY="$work/bad_registry.json" "$LAKE_BIN" env lean Audit.lean

# 11e. Reference-model refutation emits structured JSON before failing closed.
cat > "$work/ir_ledger_refute.json" <<EOF
[{
  "id": "rms_norm_bf16/single/H256_diff",
  "unit": "rms_norm_bf16/single/H256_diff",
  "unit_hash": "$SHA",
  "qs_ir_hash": "$QS_IR",
  "mlx_ir_hash": "$MLX_IR",
  "ir_dialect": "air",
  "op_family": "rms_norm",
  "proved_shape": "H256_diff",
  "pair_id": "qs_rms__rms_looped",
  "claim_kind": "all_float_models",
  "caveats": ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"],
  "whole_unit": true,
  "claim": {
    "kind": "ir_equiv",
    "qs_def": "QuicksilverProofs.AuditProbe.qsIrLoop",
    "mlx_def": "QuicksilverProofs.AuditProbe.mlxIrDiff",
    "launch_rel_def": "QuicksilverProofs.AuditProbe.relIr",
    "case_def": "QuicksilverProofs.AuditProbe.caseIr",
    "refutation": {
      "rho_id": "ref:rho_v1_l2r_cr",
      "rho_def": "QuicksilverProofs.AuditProbe.rhoIr",
      "witness_def": "QuicksilverProofs.AuditProbe.witnessIr"
    }
  }
}]
EOF
expect_fail ir_equiv_refuted_json "REFUTED: 1 obligation(s)" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_refute.json" QP_GENERATED="$work/ir_gen.json" \
  QP_AUDIT_OUT="$work/ir_refute.audit.json" "$LAKE_BIN" env lean Audit.lean
python3 - "$work/ir_refute.audit.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
assert len(rows) == 1, rows
r = rows[0]
assert r["status"] == "refuted", r
assert r["refutation_scope"] == "reference_model", r
assert r["reason"] == "ref:rho_v1_l2r_cr", r
assert r["thm"] == "QuicksilverProofs.AuditProbe.ir_refute_ok", r
assert r["witness_def"] == "QuicksilverProofs.AuditProbe.witnessIr", r
assert r["caveats"] == ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"], r
PY
echo "OK ir_equiv_refuted_json_emitted_before_fail"

# 11f. Unverified first_diff + caveat_notes emitted in JSON and stdout before failing closed.
cat > "$work/ir_ledger_unver.json" <<EOF
[{
  "id": "rms_norm_bf16/single/unverified_case",
  "unit": "rms_norm_bf16/single/H256_diff",
  "unit_hash": "$SHA",
  "qs_ir_hash": "$QS_IR",
  "mlx_ir_hash": "$MLX_IR",
  "ir_dialect": "air",
  "op_family": "rms_norm",
  "proved_shape": "H256_diff",
  "pair_id": "qs_rms__rms_looped",
  "claim_kind": "all_float_models",
  "caveats": ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"],
  "whole_unit": true,
  "claim": {
    "kind": "ir_equiv",
    "qs_def": "QuicksilverProofs.AuditProbe.qsIrLoop",
    "mlx_def": "QuicksilverProofs.AuditProbe.mlxIrDiff",
    "launch_rel_def": "QuicksilverProofs.AuditProbe.relIr",
    "case_def": "QuicksilverProofs.AuditProbe.caseIr"
  }
}]
EOF
expect_fail ir_equiv_unverified_first_diff "INCOMPLETE: 1 obligation(s) unverified" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_unver.json" QP_GENERATED="$work/ir_gen.json" \
  QP_AUDIT_OUT="$work/ir_unver.audit.json" "$LAKE_BIN" env lean Audit.lean
grep -qF "caveat_notes=[nan_only_difference: payload differs under ref:rho_v1_l2r_cr]" "$work/ir_equiv_unverified_first_diff.log"
python3 - "$work/ir_unver.audit.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
assert len(rows) == 1, rows
r = rows[0]
assert r["status"] == "unverified", r
assert r["reason"] == "cell=out[0] path=[1,0,0] qs=fmul(inv,x) mlx=fmul(x,inv)", r
assert r["first_diff"]["cell"] == {"buf": "out", "idx": 0}, r
assert r["first_diff"]["path"] == [1, 0, 0], r
assert r["first_diff"]["qs"]["ssa"] == "%153" and r["first_diff"]["mlx"]["ssa"] == "%86", r
assert r["search_summary_file"] == "search/rms_single.json", r
assert r["caveat_notes"] == ["nan_only_difference: payload differs under ref:rho_v1_l2r_cr"], r
PY
echo "OK ir_equiv_unverified_first_diff_json"

# 11g. A hard error writes no QP_AUDIT_OUT.
cat > "$work/ir_ledger_bad_ir.json" <<EOF
[{
  "id": "rms_norm_bf16/looped/H8192_ls1024_w1_res0",
  "unit": "rms_norm_bf16/looped/H8192_ls1024_w1_res0",
  "unit_hash": "$SHA",
  "qs_ir_hash": "$BAD_IR",
  "mlx_ir_hash": "$MLX_IR",
  "ir_dialect": "air",
  "op_family": "rms_norm",
  "proved_shape": "H8192_ls1024_w1_res0",
  "pair_id": "qs_rms__rms_looped",
  "claim_kind": "all_float_models",
  "caveats": ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"],
  "whole_unit": true,
  "claim": {
    "kind": "ir_equiv",
    "qs_def": "QuicksilverProofs.AuditProbe.qsIrLoop",
    "mlx_def": "QuicksilverProofs.AuditProbe.mlxIrLoop",
    "launch_rel_def": "QuicksilverProofs.AuditProbe.relIr",
    "case_def": "QuicksilverProofs.AuditProbe.caseIr"
  }
}]
EOF
expect_fail ir_equiv_qs_hash_mismatch "STALE HASH / RE-CHECK REQUIRED" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_bad_ir.json" QP_GENERATED="$work/ir_gen.json" \
  QP_AUDIT_OUT="$work/ir_bad.audit.json" "$LAKE_BIN" env lean Audit.lean
test ! -e "$work/ir_bad.audit.json"
echo "OK ir_equiv_qs_hash_mismatch_writes_no_json"

cat > "$work/ir_ledger_bad_key.json" <<EOF
[{
  "id": "rms_norm_bf16/looped/H8192_ls1024_w1_res0",
  "unit": "rms_norm_bf16/looped/H8192_ls1024_w1_res0",
  "unit_hash": "$SHA",
  "qs_ir_hash": "$QS_IR",
  "mlx_ir_hash": "$MLX_IR",
  "ir_dialect": "air",
  "op_family": "rms_norm",
  "proved_shape": "H8192_ls1024_w1_res0",
  "pair_id": "qs_rms__rms_looped",
  "claim_kind": "all_float_models",
  "caveats": ["nan_propagation_not_covered", "gpu_lowering_precision_not_covered"],
  "whole_unit": true,
  "key": {"qs_ir_sha256": "$BAD_IR", "mlx_ir_sha256": "$MLX_IR"},
  "claim": {
    "kind": "ir_equiv",
    "qs_def": "QuicksilverProofs.AuditProbe.qsIrLoop",
    "mlx_def": "QuicksilverProofs.AuditProbe.mlxIrLoop",
    "launch_rel_def": "QuicksilverProofs.AuditProbe.relIr",
    "case_def": "QuicksilverProofs.AuditProbe.caseIr"
  }
}]
EOF
expect_fail ir_equiv_key_hash_mismatch "key.qs_ir_sha256" \
  env QP_INPUT="$work" QP_LEDGER="$work/ir_ledger_bad_key.json" QP_GENERATED="$work/ir_gen.json" \
  QP_AUDIT_OUT="$work/ir_bad_key.audit.json" "$LAKE_BIN" env lean Audit.lean
test ! -e "$work/ir_bad_key.audit.json"
echo "OK ir_equiv_key_hash_mismatch_writes_no_json"

echo "ALL AUDIT.LEAN FAIL-CLOSED CHECKS OK"
