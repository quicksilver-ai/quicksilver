#!/usr/bin/env bash
# Fails closed if scripts/ci/pins.tsv (llvm16), packages/quickproof/gate/llvmlean.pin,
# or an optional llvmlean admission/llvm-16.0.4.txt file disagree on the LLVM 16.0.4 SHA-256.
set -euo pipefail

script_dir="$(cd -P "$(dirname -- "$0")" && pwd)"
repo_root="$(cd -P "${script_dir}/../.." && pwd)"
pin_file="${1:-${repo_root}/packages/quickproof/gate/llvmlean.pin}"
admission_file="${2:-}"

pins_sha="$(FETCH_PINNED_HOST=Darwin-arm64 bash "${script_dir}/fetch-pinned.sh" --sha256 llvm16)"
if [[ ! "$pins_sha" =~ ^[0-9a-f]{64}$ ]]; then
  echo "llvm-pin-sync: invalid sha256 from pins.tsv: '${pins_sha}'" >&2
  exit 1
fi

if [ ! -f "$pin_file" ] || [ ! -r "$pin_file" ]; then
  echo "llvm-pin-sync: missing or unreadable llvmlean.pin: '${pin_file}'" >&2
  exit 1
fi

gate_sha="$(awk '$1 == "llvm_sha256" { v = $2; n++ } END { if (n != 1) exit 1; print v }' "$pin_file")" || {
  echo "llvm-pin-sync: ${pin_file} must have exactly one llvm_sha256 line" >&2
  exit 1
}
if [[ ! "$gate_sha" =~ ^[0-9a-f]{64}$ ]]; then
  echo "llvm-pin-sync: malformed llvm_sha256 in ${pin_file}: '${gate_sha}'" >&2
  exit 1
fi

if [ "$pins_sha" != "$gate_sha" ]; then
  echo "llvm-pin-sync: SHA256 mismatch: scripts/ci/pins.tsv llvm16=${pins_sha}, ${pin_file} llvm_sha256=${gate_sha}" >&2
  exit 1
fi

if [ -n "$admission_file" ]; then
  if [ ! -f "$admission_file" ] || [ ! -r "$admission_file" ]; then
    echo "llvm-pin-sync: missing or unreadable admission file: '${admission_file}'" >&2
    exit 1
  fi
  adm_sha="$(awk '$1 == "sha256" { v = $2; n++ } END { if (n != 1) exit 1; print v }' "$admission_file")" || {
    echo "llvm-pin-sync: ${admission_file} must have exactly one sha256 line" >&2
    exit 1
  }
  if [ "$pins_sha" != "$adm_sha" ]; then
    echo "llvm-pin-sync: SHA256 mismatch: scripts/ci/pins.tsv llvm16=${pins_sha}, ${admission_file} sha256=${adm_sha}" >&2
    exit 1
  fi
fi

echo "llvm-pin-sync: OK (llvm16=${pins_sha})"
