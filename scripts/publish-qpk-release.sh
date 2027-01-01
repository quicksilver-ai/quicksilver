#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Signs and publishes the release files that a manual run of release-qpk.yml on main built, tested and
# prepared. Nothing is built or packed again here, so the published files are the tested ones. A maintainer
# runs this on the machine that has the signing key, in a clean checkout of the commit of that run.
#
# GitHub lets a run of any branch upload an artifact of any name. So this checks the run first, and then the
# download against the digest that GitHub recorded for the artifact.
#
# usage: scripts/publish-qpk-release.sh --run <run id> --tag <qpk-vX.Y.Z|qsrv-vX.Y.Z> --sign-key <file> [--dry-run | --yes]
#
# It shows the files, and --dry-run stops there. Then it checks the private key and Zig, and asks before
# `qpk publish --apply`, which makes the signed tag, uploads the files and publishes. --yes does not ask;
# without a terminal, publishing needs it.
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck source=scripts/release-lib.sh
source scripts/release-lib.sh

fail() {
  echo "publish-qpk-release: $*" >&2
  exit 1
}

repo=quicksilver-ai/quicksilver
run_id="" tag="" sign_key="" dry_run=0 yes=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --run) run_id="${2:-}"; shift 2 ;;
    --tag) tag="${2:-}"; shift 2 ;;
    --sign-key) sign_key="${2:-}"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    --yes) yes=1; shift ;;
    *) fail "unknown argument: $1" ;;
  esac
done
[[ "$run_id" =~ ^[1-9][0-9]*$ ]] || fail "--run needs the id of a run of release-qpk.yml"
[[ -n "$tag" && -n "$sign_key" ]] || fail "--tag and --sign-key are needed"
[[ -f "$sign_key" ]] || fail "no such file: $sign_key"
[[ "$dry_run" -eq 0 || "$yes" -eq 0 ]] || fail "--dry-run and --yes do not go together"
[[ "$dry_run" -eq 1 || "$yes" -eq 1 || -t 0 ]] || fail "without a terminal, publishing needs --yes"

package=$(scripts/prepare-qpk-release.sh --print-package --tag "$tag")
release_keys=$(qs_release_keys publish-qpk-release)
public_file="${sign_key%.pub}.pub"
if [[ -f "$public_file" ]]; then
  public_key=$(awk 'NR == 1 {print $1, $2}' "$public_file")
else
  public_key=$(ssh-keygen -y -f "$sign_key" | awk 'NR == 1 {print $1, $2}')
fi
grep -Fxq "$public_key" <<< "$release_keys" || fail "$sign_key is not a key of packages/quickpack/release-keys.pub"

commit=$(git rev-parse HEAD)
[[ -z "$(git status --porcelain)" ]] || fail "the checkout has changes"

want="workflow_dispatch .github/workflows/release-qpk.yml main $repo $commit completed success"
got=$(gh api "repos/$repo/actions/runs/$run_id" \
  --jq '[.event, .path, .head_branch, .head_repository.full_name, .head_sha, .status, .conclusion] | map(. // "-") | join(" ")')
[[ "$got" == "$want" ]] || fail "run $run_id is not a finished release run of this commit:
  expected: $want
  got:      $got"

work=$(mktemp -d "${TMPDIR:-/tmp}/qpk-prepared.XXXXXX")
trap 'rm -rf "$work"' EXIT

# fetch_prepared <package>: unpacks its artifact into $work/<package>.
fetch_prepared() {
  local name="prepared-$1" rows id expired digest got_digest
  rows=$(gh api "repos/$repo/actions/runs/$run_id/artifacts?name=$name&per_page=100" \
    --jq '.artifacts[] | [.id, .expired, .digest] | map(tostring) | join(" ")')
  [[ -n "$rows" && "$rows" != *$'\n'* ]] || fail "run $run_id does not have exactly one artifact $name; start a new run"
  read -r id expired digest <<< "$rows"
  [[ "$expired" == false ]] || fail "artifact $name of run $run_id has expired; start a new run"
  [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || fail "GitHub has no digest for artifact $name"
  gh api "repos/$repo/actions/artifacts/$id/zip" > "$work/$name.zip"
  got_digest="sha256:$(qs_release_sha256_file "$work/$name.zip")"
  [[ "$got_digest" == "$digest" ]] || fail "artifact $name differs from GitHub's digest (got $got_digest, expected $digest)"
  mkdir "$work/$1"
  unzip -q "$work/$name.zip" -d "$work/$1"
}
fetch_prepared "$package"
# The tested qpk of the same run publishes. It is in the files of quickpack.
[[ "$package" == quickpack ]] || fetch_prepared quickpack

# The arguments name the paths of the runner; the files are in $dist here.
dist="$work/$package/dist"
publish_args=()
named=" "
while IFS= read -r flag && IFS= read -r value; do
  case "$flag" in
    --package) [[ "$value" == "$package" ]] || fail "the prepared files are of $value, not of $package" ;;
    --source-archive | --asset)
      name="${value##*/}"
      [[ -s "$dist/$name" ]] || fail "the prepared files do not have $name"
      named+="$name "
      value="$dist/$name"
      ;;
    *) fail "unexpected argument in publish-args.txt: $flag" ;;
  esac
  publish_args+=("$flag" "$value")
done < "$work/$package/publish-args.txt"
[[ "$named" != " " ]] || fail "publish-args.txt names no file"
for path in "$dist"/*; do
  name="${path##*/}"
  # `qpk publish` reads <archive>.meta.json beside the archive.
  [[ "$named" == *" ${name%.meta.json} "* ]] || fail "'$name' is in the prepared files, but publish-args.txt does not name it"
done

run_url="https://github.com/$repo/actions/runs/$run_id/attempts/"
jq -e --arg tag "$tag" --arg commit "$commit" --arg run "$run_url" \
  '.tag == $tag and .commit == $commit and (.run | startswith($run))' "$dist/provenance.json" > /dev/null ||
  fail "provenance.json is not of $tag at $commit from run $run_id"

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) host=darwin-arm64 ;;
  Linux-aarch64) host=linux-arm64 ;;
  Linux-x86_64) host=linux-x86_64 ;;
  *) fail "no ready-built qpk for this machine" ;;
esac
mkdir "$work/bin"
tar -xzf "$work"/quickpack/dist/qpk-*-"$host".tar.gz -C "$work/bin"

echo "publish-qpk-release: run $run_id, commit $commit, $tag, key $public_key"
for path in "$dist"/*; do echo "  $(qs_release_sha256_file "$path")  ${path##*/}"; done
echo "publish-qpk-release: publish only after scripts/test-release-new-user.py --run $run_id has passed (docs/QUICKPACK-SUPPORT.md)"
if [[ "$dry_run" -eq 1 ]]; then
  echo "publish-qpk-release: --dry-run, nothing is signed or published"
  exit 0
fi
# A .pub file proves nothing about the key that signs. A release signed by another key cannot be repaired:
# every qpk refuses it, and its version is used up.
[[ "$sign_key" != *.pub ]] || fail "--sign-key must be the private key to publish"
signing_key=$(ssh-keygen -y -f "$sign_key" | awk 'NR == 1 {print $1, $2}')
grep -Fxq "$signing_key" <<< "$release_keys" || fail "$sign_key signs with another key than $public_file says"
# `qpk publish` builds the source archive once, to check it.
zig_version=$(jq -r .zig "$dist/provenance.json")
[[ "$(zig version)" == "$zig_version" ]] || fail "Zig $zig_version must be on PATH"
# Its test build of quickserve needs the tokenizer code that quicktok takes from another repository.
[[ "$package" != quickserve ]] || bash scripts/quicktok/prepare-publish.sh "$work/bin/qpk"
# The question comes last: after the answer only `qpk publish` can still fail.
if [[ "$yes" -eq 0 ]]; then
  answer=""
  read -r -p "A published version cannot be changed. Type $tag to publish it: " answer || true
  [[ "$answer" == "$tag" ]] || fail "not confirmed, nothing is signed or published"
fi
"$work/bin/qpk" publish --apply --yes "${publish_args[@]}" --sign-key "$sign_key"
