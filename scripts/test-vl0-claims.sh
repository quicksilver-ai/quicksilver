#!/usr/bin/env bash
# VL0.3 regression test: legacy PASSED strings and static unearned claims stay withdrawn.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
verify="$root/packages/quicklean/quicksilver/verify.sh"
pin="$root/packages/quicklean/quicksilver/verify_mlx_pin.py"
lean_doc="$root/docs/LEAN-VERIFICATION.md"
metal_doc="$root/docs/METAL-EPIC.md"
fail=0
check_present() {
  local file=$1 pat=$2
  if ! grep -Fq -- "$pat" "$file"; then
    echo "missing '$pat' in ${file#$root/}" >&2
    fail=1
  fi
}
check_absent() {
  local file=$1 pat=$2
  if grep -Fq -- "$pat" "$file"; then
    echo "withdrawn claim still present '$pat' in ${file#$root/}" >&2
    fail=1
  fi
}
check_no_passed() {
  local file=$1
  if grep -nE '(^|[^A-Za-z])PASSED([^A-Za-z]|$)' "$file" >/dev/null; then
    echo "legacy PASSED status string present in ${file#$root/}" >&2
    fail=1
  fi
}
check_no_passed "$verify"
check_no_passed "$pin"
check_present "$verify" 'exit 0 (not a verdict)'
check_present "$pin" 'exit 0 (not a verdict)'

for doc in "$lean_doc" "$metal_doc"; do
  check_present "$doc" 'code obligations proved: 0 of N'
  check_present "$doc" 'model theorems: M (not code)'
  check_present "$doc" 'device: unverified, no GPU runner'
  check_absent "$doc" '786 theorem declarations'
  check_absent "$doc" '786 declarations audited'
  check_absent "$doc" 'verifying **0-ULP'
done
check_present "$lean_doc" 'Narrowed models and withdrawn device claims'
for model in BarrierSoundness MlxVersion HomologousKernels Layout MatmulDispatch QmmDispatch SdpaDispatch KvLedger; do
  check_present "$lean_doc" "$model"
done
if [[ $fail -ne 0 ]]; then
  exit 1
fi
echo 'VL0.3 withdrawn claims check passed'
