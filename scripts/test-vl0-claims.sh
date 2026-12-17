#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
lean_doc="$root/docs/LEAN-VERIFICATION.md"
metal_doc="$root/docs/METAL-EPIC.md"
adapters_doc="$root/docs/QUICKPACK-ADAPTERS.md"
design_doc="$root/docs/QUICKPACK-DESIGN.md"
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
check_present "$lean_doc" 'not generated yet (#239)'
check_absent "$lean_doc" 'collect.rb'
check_absent "$lean_doc" 'placeholders are filled on each run'
check_present "$lean_doc" 'heuristic text and pattern scanner'
check_absent "$lean_doc" 'X08, X25, R28'

check_absent "$metal_doc" 'has been verified'
check_absent "$metal_doc" '**Bit-for-bit identical greedy decode'
check_present "$metal_doc" 'Greedy decode `text_sha256` comparison target'
check_present "$metal_doc" 'not generated yet (#239)'
check_absent "$metal_doc" 'come from the generated verdict ledger'

check_present "$adapters_doc" 'historical manual host observation, not CI gate evidence (`device: unverified, no GPU runner`)'
check_present "$adapters_doc" 'historical manual host run recorded'
check_absent "$adapters_doc" 'At the pinned revision on qualification-host-1 (Apple M5 Ultra), all 2,035 results matched bit-for-bit.'
check_present "$design_doc" 'heuristic text and pattern scanner, not a completeness guarantee: exit 0 is not a security verdict (row R28 in #239)'
if [[ $fail -ne 0 ]]; then
  exit 1
fi
echo 'VL0.3 withdrawn claims check passed'
