#!/usr/bin/env bash
# run.sh OUT: the proof gate (README.md). Writes OUT, the proof-gate.json of this CI run.
#
# 1. Fetches the generator pinned in llvmlean.pin into a scratch folder and checks the pins by
#    value: the commit, the sha256 of LLVM 16.0.4 it names, and the sha256 of its AIR manifest.
# 2. Fetches LLVM 16.0.4 (llvm16.sh checks the tarball's sha256) and re-runs admission: every AIR
#    input must have the sha256 and the LLVM verdict its manifest row gives.
# 3. Regenerates every statement and proof in the scratch folder and builds them there.
# 4. Diffs the checked-in copies in generated/ against the regenerated files (check-generated.sh).
# 5. Reads the generator's theorem manifest (lean/theorems.json in the generator's tree). A
#    generator that writes none has no theorems: the manifest is empty and OUT has no records.
#    Theorem names, pairs and shapes come only from that manifest.
# 6. Runs the text guard (text-guard.py) on the generator's Lean package and theorem modules.
# 7. Runs ProofGate.lean on the manifest, then validates OUT (validate.py).
# Fails if any step fails or any theorem is refused. A failure before step 7 writes no OUT.
#
# Needs GATE_COMMIT_SHA, GATE_RUN_ID and GATE_WORKFLOW_IDENTITY (the CI run), Zig 0.17.1 and
# Lean 4.32.2 on PATH. GATE_LLVM_TARBALL may name a downloaded copy of the LLVM tarball (its sha256
# is still checked); GATE_LLVMLEAN_SRC may name another clone to fetch the pinned commit from.
set -euo pipefail
gate=$(cd -P "$(dirname "$0")" && pwd)

pin() {
    awk -v k="$1" '$1 == k { v = $2; n++ } END { if (n != 1) exit 1; print v }' "$gate/llvmlean.pin" ||
        { echo "proof gate: llvmlean.pin needs exactly one $1 line" >&2; exit 1; }
}
if [[ ${1:-} == "--pin" ]]; then
    [[ $# -eq 2 ]] || { echo "usage: run.sh --pin <key>" >&2; exit 2; }
    val=$(pin "$2")
    case "$2" in
        commit) [[ $val =~ ^[0-9a-f]{40}$ ]] || { echo "proof gate: malformed commit in llvmlean.pin" >&2; exit 1; } ;;
        llvm_sha256|air_manifest_sha256) [[ $val =~ ^[0-9a-f]{64}$ ]] || { echo "proof gate: malformed $2 in llvmlean.pin" >&2; exit 1; } ;;
    esac
    printf '%s\n' "$val"
    exit 0
fi

out=${1:?usage: run.sh OUT}
: "${GATE_COMMIT_SHA:?}" "${GATE_RUN_ID:?}" "${GATE_WORKFLOW_IDENTITY:?}"
if [[ -n ${CI:-} && -z ${GATE_LLVM_TARBALL:-} ]]; then
    echo "proof gate: GATE_LLVM_TARBALL is required in CI (fetch llvm16 via scripts/ci/fetch-pinned.sh; the gate never downloads)" >&2
    exit 1
fi
if [[ -n ${GATE_LLVM_TARBALL:-} && ! -f ${GATE_LLVM_TARBALL} ]]; then
    echo "proof gate: GATE_LLVM_TARBALL does not exist or is not a regular file: ${GATE_LLVM_TARBALL}" >&2
    exit 1
fi
mkdir -p "$(dirname "$out")"
out=$(cd -P "$(dirname "$out")" && pwd)/$(basename "$out")
rm -f "$out"

repo=$(pin repo)
commit=$(pin commit)
llvm_sha=$(pin llvm_sha256)
air_sha=$(pin air_manifest_sha256)
claim=$(pin claim)
[[ $commit =~ ^[0-9a-f]{40}$ && $llvm_sha =~ ^[0-9a-f]{64}$ && $air_sha =~ ^[0-9a-f]{64}$ ]] ||
    { echo "proof gate: llvmlean.pin holds a malformed commit or sha256" >&2; exit 1; }
[[ $claim =~ ^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$ ]] ||
    { echo "proof gate: llvmlean.pin holds a malformed claim name" >&2; exit 1; }

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
src=$scratch/llvmlean
git init -q "$src"
git -C "$src" fetch -q --depth 1 "${GATE_LLVMLEAN_SRC:-$repo}" "$commit"
git -C "$src" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
[[ $(git -C "$src" rev-parse HEAD) == "$commit" ]] || { echo "proof gate: fetched commit is not $commit" >&2; exit 1; }

got=$(awk '$1 == "sha256" { print $2 }' "$src/admission/llvm-16.0.4.txt")
[[ $got == "$llvm_sha" ]] || { echo "proof gate: llvmlean pins LLVM $got, the gate pins $llvm_sha" >&2; exit 1; }
got=$(shasum -a 256 "$src/admission/manifest.tsv" | awk '{ print $1 }')
[[ $got == "$air_sha" ]] || { echo "proof gate: AIR manifest has sha256 $got, the gate pins $air_sha" >&2; exit 1; }

# LLVM 16.0.4 only from the tarball with the pinned sha256, never from a local install.
unset LLVM16_BIN
if [[ -n ${GATE_LLVM_TARBALL:-} ]]; then
    url=$(awk '$1 == "url" { print $2 }' "$src/admission/llvm-16.0.4.txt")
    mkdir -p "$src/.llvm-cache/download"
    cp "$GATE_LLVM_TARBALL" "$src/.llvm-cache/download/${url##*/}"
fi
echo "proof gate: LLVM 16.0.4 at $(bash "$src/admission/llvm16.sh" --fetch)"
bash "$src/admission/admission.sh" check

bash "$src/test-lean.sh"
bash "$gate/check-generated.sh" "$gate/generated" "$src/lean"

manifest=$src/lean/theorems.json
if [[ ! -f $manifest ]]; then
    echo "proof gate: the generator at $commit writes no theorems.json, so there are 0 theorems"
    manifest=$scratch/empty-theorems.json
    printf '{"schema": "quickproof/proof-gate-manifest/v1", "theorems": []}\n' >"$manifest"
fi
python3 -I "$gate/text-guard.py" "$src/lean" "$manifest"
rc=0
(cd "$src/lean" && lake env lean --run "$gate/ProofGate.lean" "$manifest" "$out" "$claim" \
    "$GATE_COMMIT_SHA" "$GATE_RUN_ID" "$GATE_WORKFLOW_IDENTITY" "$commit" "$llvm_sha" "$air_sha") || rc=$?
[[ -f $out ]] || { echo "proof gate: ProofGate.lean wrote no $out (exit $rc)" >&2; exit 1; }
python3 -I "$gate/validate.py" "$out" "$GATE_COMMIT_SHA" "$GATE_RUN_ID" "$GATE_WORKFLOW_IDENTITY"
[[ $rc -eq 0 ]] || { echo "proof gate: FAIL (a theorem is refused, see $out)" >&2; exit 1; }
echo "proof gate: PASS"
