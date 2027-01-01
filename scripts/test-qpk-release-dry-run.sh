#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Verifies `.github/workflows/release-qpk.yml` dry-run guardrails and runs the
# shared `scripts/prepare-qpk-release.sh` + `scripts/rehearse-qpk-release.py`
# rehearsal end-to-end against an isolated local loopback stand-in.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"

cd "$root"
qpk="${1:-$root/zig-out/bin/qpk}"
quickdevice="${2:-$(dirname "$qpk")/quickdevice}"
[[ -x "$qpk" ]] || { echo "test-qpk-release-dry-run: missing executable qpk: $qpk" >&2; exit 1; }
[[ -x "$quickdevice" ]] || { echo "test-qpk-release-dry-run: missing executable quickdevice: $quickdevice" >&2; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/test-qpk-release-dry-run.XXXXXX")
trap 'rm -rf "$work"' EXIT

# 1. Static workflow safety audit on .github/workflows/release-qpk.yml
qs_run_python_block python3 - "$root/.github/workflows/release-qpk.yml" <<'PY'
import re
import sys
from pathlib import Path

wf_text = Path(sys.argv[1]).read_text(encoding="utf-8")

# Split top-level jobs section for structural assertions without external PyYAML.
m_jobs = re.search(r"(?m)^jobs:\n", wf_text)
assert m_jobs is not None, "missing jobs: section"
jobs_text = wf_text[m_jobs.end():]
job_blocks = {}
cur_name = None
cur_lines = []
for line in jobs_text.splitlines():
    m = re.match(r"^  ([a-z0-9_-]+):\s*$", line)
    if m:
        if cur_name is not None:
            job_blocks[cur_name] = "\n".join(cur_lines)
        cur_name = m.group(1)
        cur_lines = []
    elif cur_name is not None:
        cur_lines.append(line)
if cur_name is not None:
    job_blocks[cur_name] = "\n".join(cur_lines)

assert "rehearse-publish" in job_blocks, "missing rehearse-publish job"
reh = job_blocks["rehearse-publish"]

# The whole workflow has no key, writes nothing to the repository, and no tag starts it.
code = re.sub(r"(?m)^\s*#.*$", "", wf_text)
for word in ("secrets.", "contents: write", "environment:", "tags:", "ref_type", "--sign-key"):
    assert word not in code, f"release-qpk.yml must not have '{word}'"

assert "workflow_dispatch" in reh and "inputs.dry_run" in reh, reh
assert "contents: read" in reh, reh
assert "scripts/prepare-qpk-release.sh" in reh, "rehearse-publish must use shared prepare-qpk-release.sh"
# The files are uploaded only after the rehearsal of their publish.
uploads = re.findall(r"(?m)^          name: (prepared-.+)$", reh)
assert uploads == ["prepared-${{ matrix.package }}"] and "\n        package: [quickpack, quickserve]\n" in reh, uploads
# `qualify` needs every job, and fails if one of them did not pass. Its own condition skips it only for a push.
last = job_blocks["qualify"]
needs = re.search(r"(?m)^    needs: \[(.*)\]$", last)
assert needs and set(needs[1].split(", ")) == set(job_blocks) - {"route", "route-mac", "qualify"}, needs
assert "    if: ${{ !cancelled() && github.event_name == 'workflow_dispatch' }}\n" in last and "NEEDS: ${{ toJSON(needs) }}" in last, last
# Only `stage` builds the programs, once, and the files that get published are compared with its digests.
packers = [(name, script) for name, block in job_blocks.items() for script in re.findall(r"scripts/package-q\w+\.sh", block)]
assert packers == [("stage", "scripts/package-qpk.sh"), ("stage", "scripts/package-qsrv.sh")], packers
assert -1 < reh.find("shasum -a 256 -c") < reh.index("scripts/prepare-qpk-release.sh"), reh
# A release needs two Macs, and a third one only without the proof.
assert re.findall(r"xcode-27 ?(\d*)\n", job_blocks["route-mac"] + "\n") == ["2", ""], job_blocks["route-mac"]
hosts_lists = {name: found[1] for name, block in job_blocks.items() if (found := re.search(r"fromJSON\(needs\.hosts\.outputs\.(\w+)\)", block))}
assert hosts_lists == {"stage": "all", "source": "source"}, hosts_lists
assert -1 < reh.find("scripts/rehearse-qpk-release.py") < reh.index("upload-artifact"), reh
# One owner says what a release holds: the job names no asset.
assert "--publish-args" in reh and "--asset" not in reh, "rehearse-publish must take its assets from prepare-qpk-release.sh"
assert "QPK_ZIG_LINUX_X64_SHA256" in reh, "rehearse-publish must install pinned Zig 0.17.1 for isolated source-archive build check"
print("PASS 1: release-qpk.yml has no key and no publish job, and uploads the rehearsed files")
PY

# 2. Prepare synthetic 3-platform dist dir with the real host binaries and verify prepare-qpk-release.sh.
sys_name=$(uname -s)
mach_name=$(uname -m)
if [[ "$sys_name" == "Darwin" && "$mach_name" == "arm64" ]]; then
  host_target="darwin-arm64"
elif [[ "$mach_name" == "aarch64" || "$mach_name" == "arm64" ]]; then
  host_target="linux-arm64"
else
  host_target="linux-x86_64"
fi

version=$(awk '/^  version: / {print $2; exit}' packages/quickpack/quickpack.yaml)
dist="$work/dist"
mkdir -p "$dist" "$work/bin-stage" "$work/extract-bin"
cp "$qpk" "$work/bin-stage/qpk"
cp "$quickdevice" "$work/bin-stage/quickdevice"
tar -C "$work/bin-stage" -czf "$dist/qpk-$version-$host_target.tar.gz" qpk quickdevice
for t in darwin-arm64 linux-arm64 linux-x86_64; do
  if [[ "$t" != "$host_target" ]]; then
    cp "$dist/qpk-$version-$host_target.tar.gz" "$dist/qpk-$version-$t.tar.gz"
  fi
done
printf '{"darwin-arm64":{"ok":true},"linux-arm64":{"ok":true},"linux-x86_64":{"ok":true}}\n' > "$work/native.json"

summary="$work/summary.md"
scripts/prepare-qpk-release.sh \
  --dist "$dist" \
  --native-json "$work/native.json" \
  --bin-dir "$work/extract-bin" \
  --host-target "$host_target" \
  --publish-args "$work/publish-args.txt" \
  --summary "$summary"

# expect_args <file> <dir> <package> <asset>...: the exact arguments for `qpk publish`, the source archive first.
expect_args() {
  local file="$1" dir="$2" package="$3" name
  shift 3
  {
    printf '%s\n' --package "$package" --source-archive "$dir/$1"
    shift
    for name in "$@"; do printf '%s\n' --asset "$dir/$name"; done
  } > "$work/want-args.txt"
  diff "$work/want-args.txt" "$file"
}
expect_args "$work/publish-args.txt" "$dist" quickpack "quickpack-$version-source.tar.gz" \
  "qpk-$version-darwin-arm64.tar.gz" "qpk-$version-linux-arm64.tar.gz" "qpk-$version-linux-x86_64.tar.gz" \
  provenance.json install-qpk.sh
grep -Fq "quickpack-$version-source.tar.gz" "$summary"
grep -Fq "provenance.json" "$summary"
grep -Fq "install-qpk.sh" "$summary"
test -x "$work/extract-bin/qpk"
# shellcheck source=scripts/release-lib.sh
source "$root/scripts/release-lib.sh"
release_key=$(qs_release_keys test-qpk-release-dry-run | head -n 1)
# One letter less in the installer, in the docs or in the key file must be noticed.
for changed in scripts/install-qpk.sh docs/QUICKPACK-SUPPORT.md packages/quickpack/release-keys.pub; do
  keys_root="$work/keys-root"
  rm -rf "$keys_root"
  mkdir -p "$keys_root/scripts" "$keys_root/docs" "$keys_root/packages/quickpack"
  for file in scripts/install-qpk.sh docs/QUICKPACK-SUPPORT.md packages/quickpack/release-keys.pub; do
    cp "$file" "$keys_root/$file"
  done
  qs_release_keys test "$keys_root" >/dev/null
  sed "s|${release_key}|${release_key%?}|" "$changed" > "$keys_root/$changed"
  if qs_release_keys test "$keys_root" >/dev/null 2>&1; then
    echo "FAIL: a changed release key in $changed was not noticed" >&2
    exit 1
  fi
done
qpk_ver_out=$("$work/extract-bin/qpk" --version 2>&1)
if [[ "$qpk_ver_out" == *"[test-key]"* ]]; then
  echo "FAIL: release qpk binary carries [test-key]: $qpk_ver_out" >&2
  exit 1
fi
echo "PASS 2: prepare-qpk-release.sh assembled assets, verified the release keys and versions, and wrote checksums summary"

# 2b. Verify prepare-qpk-release.sh refuses a [test-key] qpk build.
mkdir -p "$work/test-key-bin" "$work/test-key-dist"
cp "$dist"/* "$work/test-key-dist/"
cat > "$work/test-key-bin/qpk" <<SH
#!/bin/sh
echo "qpk $version (deadbeef) [test-key] (quickpack for Quicksilver)"
SH
chmod +x "$work/test-key-bin/qpk"
cp "$quickdevice" "$work/test-key-bin/quickdevice"
tar -C "$work/test-key-bin" -czf "$work/test-key-dist/qpk-$version-$host_target.tar.gz" qpk quickdevice
if scripts/prepare-qpk-release.sh \
    --dist "$work/test-key-dist" \
    --native-json "$work/native.json" \
    --bin-dir "$work/extract-bin-test-key" \
    --host-target "$host_target" >/dev/null 2>&1; then
  echo "FAIL: prepare-qpk-release.sh unexpectedly accepted [test-key] qpk binary" >&2
  exit 1
fi
# A program that says nothing, but does not have the key either.
cat > "$work/test-key-bin/qpk" <<SH
#!/bin/sh
echo "qpk $version (deadbeef) (quickpack for Quicksilver)"
SH
tar -C "$work/test-key-bin" -czf "$work/test-key-dist/qpk-$version-$host_target.tar.gz" qpk quickdevice
if out=$(scripts/prepare-qpk-release.sh \
    --dist "$work/test-key-dist" \
    --native-json "$work/native.json" \
    --bin-dir "$work/extract-bin-no-key" \
    --host-target "$host_target" 2>&1); then
  echo "FAIL: prepare-qpk-release.sh accepted a qpk without the release key" >&2
  exit 1
fi
grep -Fq "does not have the release key" <<<"$out"
echo "PASS 2b: prepare-qpk-release.sh fails closed on a [test-key] qpk and on a qpk without the release key"

# 3. Negative checks: mismatched tag and removed --no-verify-bin MUST fail closed.
if scripts/prepare-qpk-release.sh --no-verify-bin >/dev/null 2>&1; then
  echo "FAIL: removed --no-verify-bin flag unexpectedly succeeded" >&2
  exit 1
fi
if scripts/prepare-qpk-release.sh \
    --dist "$dist" \
    --native-json "$work/native.json" \
    --bin-dir "$work/extract-bin-bad-tag" \
    --tag "qpk-v99.99.99" \
    --host-target "$host_target" >/dev/null 2>&1; then
  echo "FAIL: mismatched --tag unexpectedly succeeded" >&2
  exit 1
fi
echo "PASS 3: prepare-qpk-release.sh fails closed on --no-verify-bin and a mismatched tag"

# 3a. A release of quickserve, with archives that only have to be tar files here.
qsrv_version=$(awk '/^  version: / {print $2; exit}' packages/quickserve/quickpack.yaml)
qsrv_dist="$work/qsrv-dist"
mkdir -p "$qsrv_dist"
qs_run_python_block python3 - "$qsrv_dist" "$qsrv_version" "$dist/qpk-$version-$host_target.tar.gz" <<'PY'
import hashlib
import json
import pathlib
import shutil
import sys

dist, version, archive = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
for label, os_name, arch in (("darwin", "macos", "arm64"), ("linux", "linux", "arm64"), ("linux", "linux", "x86_64")):
    name = f"qsrv-{version}-{label}-{arch}.tar.gz"
    shutil.copyfile(archive, dist / name)
    digest = hashlib.sha256((dist / name).read_bytes()).hexdigest()
    (dist / f"{name}.meta.json").write_text(json.dumps({"name": name, "sha256": digest, "os": os_name, "arch": arch}))
PY
prepare_qsrv() {
  local folder="$1"
  shift
  scripts/prepare-qpk-release.sh --dist "$folder" --qpk-dist "$dist" --native-json "$work/native.json" \
    --bin-dir "$work/extract-bin-qsrv" --host-target "$host_target" "$@"
}
prepare_qsrv "$qsrv_dist" --tag "qsrv-v$qsrv_version" --publish-args "$work/qsrv-args.txt"
expect_args "$work/qsrv-args.txt" "$qsrv_dist" quickserve "quickserve-$qsrv_version-source.tar.gz" \
  "qsrv-$qsrv_version-darwin-arm64.tar.gz" "qsrv-$qsrv_version-linux-arm64.tar.gz" "qsrv-$qsrv_version-linux-x86_64.tar.gz" \
  provenance.json
test -x "$work/extract-bin-qsrv/qpk"
# The provenance names the archives of its own release: here the digests of the qsrv archives.
qs_run_python_block python3 - "$qsrv_dist" "qsrv-$qsrv_version" "$dist/provenance.json" "$work/native.json" <<'PY'
import hashlib
import json
import pathlib
import sys

dist, stem = pathlib.Path(sys.argv[1]), sys.argv[2]
got = json.loads((dist / "provenance.json").read_text())["native"]
want = {
    target: {"archive_sha256": hashlib.sha256((dist / f"{stem}-{target}.tar.gz").read_bytes()).hexdigest()}
    for target in ("darwin-arm64", "linux-arm64", "linux-x86_64")
}
assert got == want, got
of_qpk = json.loads(pathlib.Path(sys.argv[3]).read_text())["native"]
assert of_qpk == json.loads(pathlib.Path(sys.argv[4]).read_text()), of_qpk
PY
[[ "$(scripts/prepare-qpk-release.sh --print-package --tag "qsrv-v$qsrv_version")" == quickserve ]]
[[ "$(scripts/prepare-qpk-release.sh --print-package --tag "qpk-v$version")" == quickpack ]]

# refuse_qsrv <case> <message> <folder> <prepare arguments>...
refuse_qsrv() {
  local label="$1" want="$2" out
  shift 2
  if out=$(prepare_qsrv "$@" 2>&1); then
    echo "FAIL [$label]: prepare-qpk-release.sh unexpectedly succeeded" >&2
    exit 1
  fi
  grep -Fq -- "$want" <<<"$out" || { printf "FAIL [%s]: expected '%s', got:\n%s\n" "$label" "$want" "$out" >&2; exit 1; }
}
refuse_qsrv unknown-tag "belongs to no package" "$qsrv_dist" --tag "quickmetal-v0.1.0"
refuse_qsrv other-package "releases quickserve, not quickpack" "$qsrv_dist" --tag "qsrv-v$qsrv_version" --package quickpack
refuse_qsrv unknown-package "unknown package 'quicktok'" "$qsrv_dist" --package quicktok
refuse_qsrv wrong-version "disagrees with packages/quickserve/quickpack.yaml" "$qsrv_dist" --tag "qsrv-v99.0.0"
bad_dist="$work/qsrv-dist-bad"
cp -R "$qsrv_dist" "$bad_dist"
cp "$dist/qpk-$version-$host_target.tar.gz" "$bad_dist/"
refuse_qsrv foreign-archive "'qpk-$version-$host_target.tar.gz' does not belong to a release of quickserve" "$bad_dist" --package quickserve
rm "$bad_dist/qpk-$version-$host_target.tar.gz"
cp "$bad_dist/qsrv-$qsrv_version-linux-arm64.tar.gz.meta.json" "$bad_dist/qsrv-$qsrv_version-linux-x86_64.tar.gz.meta.json"
refuse_qsrv wrong-receipt "does not describe" "$bad_dist" --package quickserve
rm "$bad_dist/qsrv-$qsrv_version-linux-x86_64.tar.gz.meta.json"
refuse_qsrv no-receipt "qsrv-$qsrv_version-linux-x86_64.tar.gz.meta.json" "$bad_dist" --package quickserve
mkdir "$work/qpk-dist-bad"
cp "$dist"/* "$qsrv_dist/qsrv-$qsrv_version-linux-arm64.tar.gz" "$work/qpk-dist-bad/"
refuse_qsrv foreign-archive-for-qpk "'qsrv-$qsrv_version-linux-arm64.tar.gz' does not belong to a release of quickpack" "$work/qpk-dist-bad" --package quickpack
echo "PASS 3a: prepare-qpk-release.sh assembles a release of quickserve and refuses a wrong tag, package, archive or receipt"

# 3b. Verify prepare-qpk-release.sh --print-waivers prints archive-relative pins + findings and NEVER modifies quickpack.yaml.
before_manifest=$(sha256sum packages/quickpack/quickpack.yaml 2>/dev/null || shasum -a 256 packages/quickpack/quickpack.yaml)
waiver_out="$work/waivers.txt"
scripts/prepare-qpk-release.sh --print-waivers --qpk "$work/extract-bin/qpk" > "$waiver_out"
after_manifest=$(sha256sum packages/quickpack/quickpack.yaml 2>/dev/null || shasum -a 256 packages/quickpack/quickpack.yaml)
[[ "$before_manifest" == "$after_manifest" ]] || { echo "FAIL: --print-waivers modified quickpack.yaml" >&2; exit 1; }
grep -Fq "packages/quickpack/src/scanner.zig" "$waiver_out"
grep -Fq "packages/quickpack/src/tests.zig" "$waiver_out"
grep -Fq "scripts/install-qpk.sh" "$waiver_out"
grep -Fq "licenses:" "$waiver_out"
grep -Fq "security:" "$waiver_out"
grep -Fq "pipe-to-shell" "$waiver_out"
# A scan that did not finish is not a clean tree.
printf '#!/bin/sh\necho "qpk scan: cannot read a file" >&2\nexit 1\n' > "$work/failing-qpk"
chmod +x "$work/failing-qpk"
if scripts/prepare-qpk-release.sh --print-waivers --qpk "$work/failing-qpk" > "$waiver_out" 2> "$work/waivers.err"; then
  echo "FAIL: --print-waivers succeeded although the scan failed" >&2
  exit 1
fi
grep -Fq "qpk scan failed (exit 1)" "$work/waivers.err"
grep -Fq "cannot read a file" "$work/waivers.err"
[[ ! -s "$waiver_out" ]] || { echo "FAIL: --print-waivers printed waivers of a failed scan" >&2; exit 1; }
echo "PASS 3b: prepare-qpk-release.sh --print-waivers reports archive-relative findings and pins without modifying quickpack.yaml"

# 3c. publish-qpk-release.sh takes only the files of a finished release run of this commit on main. The
#     stand-in for gh answers from files. --dry-run stops before anything is signed.
pub_repo="$work/publish-checkout"
git clone -q --depth 1 "file://$root" "$pub_repo"
standin="$work/gh-standin"
mkdir -p "$standin/bin" "$standin/prepared/quickpack" "$standin/prepared/quickserve"
cat > "$standin/bin/gh" <<'SH'
#!/bin/sh
# gh api <path> [--jq <filter>]
case "$2" in
  */zip) id=${2%/zip}; exec cat "$GH_STANDIN/${id##*/}.zip" ;;
  *"/artifacts?name="*) name=${2##*name=}; file="$GH_STANDIN/${name%%&*}.json" ;;
  *) file="$GH_STANDIN/run.json" ;;
esac
exec jq -r "$4" "$file"
SH
# The private key files of this test are empty. This says which public key such a file has.
cat > "$standin/bin/ssh-keygen" <<'SH'
#!/bin/sh
# ssh-keygen -y -f <file>
exec cat "$3.signs"
SH
chmod +x "$standin/bin/gh" "$standin/bin/ssh-keygen"
cp -R "$dist" "$standin/prepared/quickpack/dist"
# A qpk that only says how it was called: nothing here can publish.
mkdir "$work/standin-qpk"
cat > "$work/standin-qpk/qpk" <<'SH'
#!/bin/sh
echo "stand-in qpk: $*"
SH
chmod +x "$work/standin-qpk/qpk"
tar -C "$work/standin-qpk" -czf "$standin/prepared/quickpack/dist/qpk-$version-$host_target.tar.gz" qpk
cp "$work/publish-args.txt" "$standin/prepared/quickpack/publish-args.txt"
cp -R "$qsrv_dist" "$standin/prepared/quickserve/dist"
cp "$work/qsrv-args.txt" "$standin/prepared/quickserve/publish-args.txt"
for package in quickpack quickserve; do
  provenance="$standin/prepared/$package/dist/provenance.json"
  jq '.run = "https://github.com/quicksilver-ai/quicksilver/actions/runs/123/attempts/1"' "$provenance" > "$work/provenance.json"
  cp "$work/provenance.json" "$provenance"
done
# pack_prepared <package> <artifact id>
pack_prepared() {
  rm -f "$standin/$2.zip"
  (cd "$standin/prepared/$1" && python3 -m zipfile -c "$standin/$2.zip" dist publish-args.txt)
  jq -n --argjson id "$2" --arg digest "sha256:$(qs_release_sha256_file "$standin/$2.zip")" \
    '{artifacts: [{$id, expired: false, $digest}]}' > "$standin/prepared-$1.json"
}
pack_prepared quickpack 1
pack_prepared quickserve 2
jq -n --arg sha "$(git -C "$pub_repo" rev-parse HEAD)" '{event: "workflow_dispatch", path: ".github/workflows/release-qpk.yml",
  head_branch: "main", head_repository: {full_name: "quicksilver-ai/quicksilver"}, head_sha: $sha, status: "completed", conclusion: "success"}' > "$standin/run.json"
# Three keys: the release key, another key, and one whose .pub file claims to be the release key.
for name in release-key other-key false-key; do
  : > "$work/$name"
  printf '%s\n' "$release_key" > "$work/$name.pub"
  printf '%s\n' "$release_key" > "$work/$name.signs"
done
printf '%s\n' "${release_key%?}A" > "$work/other-key.pub"
printf '%s\n' "${release_key%?}A" > "$work/false-key.signs"

publish_command=(env GH_STANDIN="$standin" PATH="$standin/bin:$PATH" bash "$pub_repo/scripts/publish-qpk-release.sh" --run 123)
publish_prepared() {
  "${publish_command[@]}" --dry-run "$@"
}
# refuse_prepared <case> <message> [<arguments>...]
refuse_prepared() {
  local label="$1" want="$2" out
  shift 2
  [[ $# -gt 0 ]] || set -- --tag "qpk-v$version" --sign-key "$work/release-key"
  if out=$(publish_prepared "$@" 2>&1); then
    echo "FAIL [$label]: publish-qpk-release.sh unexpectedly succeeded" >&2
    exit 1
  fi
  grep -Fq -- "$want" <<<"$out" || { printf "FAIL [%s]: expected '%s', got:\n%s\n" "$label" "$want" "$out" >&2; exit 1; }
}
for tag in "qpk-v$version" "qsrv-v$qsrv_version"; do
  out=$(publish_prepared --tag "$tag" --sign-key "$work/release-key")
  grep -Fq "nothing is signed or published" <<<"$out"
  grep -Fq "only after scripts/test-release-new-user.py --run 123 has passed" <<<"$out"
done
refuse_prepared other-key "is not a key of packages/quickpack/release-keys.pub" --tag "qpk-v$version" --sign-key "$work/other-key"
refuse_prepared wrong-version "disagrees with packages/quickpack/quickpack.yaml" --tag qpk-v99.0.0 --sign-key "$work/release-key"
refuse_prepared dry-run-and-yes "--dry-run and --yes do not go together" --tag "qpk-v$version" --sign-key "$work/release-key" --yes

# Publishing is confirmed in a terminal, or with --yes.
publishes="stand-in qpk: publish --apply --yes --package quickpack --source-archive "
out=$("${publish_command[@]}" --tag "qpk-v$version" --sign-key "$work/release-key" --yes 2>&1 < /dev/null)
grep -Fq -- "$publishes" <<<"$out"
if out=$("${publish_command[@]}" --tag "qpk-v$version" --sign-key "$work/release-key" 2>&1 < /dev/null) ||
  ! grep -Fq "without a terminal, publishing needs --yes" <<<"$out"; then
  printf "FAIL [no terminal]: got:\n%s\n" "$out" >&2
  exit 1
fi
# in_terminal <key> <answer, or - if it must not ask> <exit status> <message>
in_terminal() {
  qs_run_python_block python3 - "$2" "$3" "$4" "${publish_command[@]}" --tag "qpk-v$version" --sign-key "$work/$1" <<'PY'
import os
import pty
import sys

answer, status, want, *command = sys.argv[1:]
pid, terminal = pty.fork()
if pid == 0:
    os.execvp(command[0], command)
out, asked = b"", False
while True:
    try:
        chunk = os.read(terminal, 4096)
    except OSError:  # Linux reports the end of the program so.
        break
    if not chunk:
        break
    out += chunk
    if not asked and b" to publish it: " in out:
        os.write(terminal, answer.encode() + b"\n")
        asked = True
code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
assert asked == (answer != "-") and code == int(status) and want.encode() in out, (answer, status, want, asked, code, out)
assert code == 0 or b"stand-in qpk" not in out, out
PY
}
in_terminal release-key "qpk-v$version" 0 "$publishes"
in_terminal release-key yes 1 "not confirmed"
in_terminal release-key "" 1 "not confirmed"
# The checks of the key and of Zig come before the question.
in_terminal release-key.pub - 1 "--sign-key must be the private key to publish"
in_terminal false-key - 1 "signs with another key"
cp "$standin/prepared/quickpack/dist/provenance.json" "$work/provenance.json"
jq '.zig = "0.0.0"' "$work/provenance.json" > "$standin/prepared/quickpack/dist/provenance.json"
pack_prepared quickpack 1
in_terminal release-key - 1 "Zig 0.0.0 must be on PATH"
cp "$work/provenance.json" "$standin/prepared/quickpack/dist/provenance.json"
pack_prepared quickpack 1
cp "$standin/run.json" "$work/run.json"
for change in '.event = "pull_request"' '.event = "push"' '.path = ".github/workflows/other.yml"' '.head_branch = "topic"' \
  '.head_repository.full_name = "someone/quicksilver"' '.head_sha = "0000000000000000000000000000000000000000"' \
  '.status = "in_progress" | .conclusion = null' '.conclusion = "failure"'; do
  jq "$change" "$work/run.json" > "$standin/run.json"
  refuse_prepared "run: $change" "is not a finished release run of this commit"
done
cp "$work/run.json" "$standin/run.json"
cp "$standin/prepared-quickpack.json" "$work/artifacts.json"
for row in '.artifacts[0].expired = true|has expired' '.artifacts[0].digest = null|has no digest' \
  '.artifacts = []|exactly one artifact' '.artifacts += .artifacts|exactly one artifact' \
  '.artifacts[0].digest = "sha256:0000000000000000000000000000000000000000000000000000000000000000"|differs from GitHub'; do
  jq "${row%|*}" "$work/artifacts.json" > "$standin/prepared-quickpack.json"
  refuse_prepared "artifact: ${row%|*}" "${row##*|}"
done
cp "$standin/prepared/quickpack/dist/provenance.json" "$work/provenance.json"
printf extra > "$standin/prepared/quickpack/dist/extra.txt"
pack_prepared quickpack 1
refuse_prepared extra-file "'extra.txt' is in the prepared files"
rm "$standin/prepared/quickpack/dist/extra.txt" "$standin/prepared/quickpack/dist/provenance.json"
pack_prepared quickpack 1
refuse_prepared missing-file "do not have provenance.json"
jq '.run = "https://github.com/quicksilver-ai/quicksilver/actions/runs/1234/attempts/1"' "$work/provenance.json" > "$standin/prepared/quickpack/dist/provenance.json"
pack_prepared quickpack 1
refuse_prepared other-run "provenance.json is not of qpk-v$version"
cp "$work/provenance.json" "$standin/prepared/quickpack/dist/provenance.json"
pack_prepared quickpack 1
: > "$pub_repo/untracked"
refuse_prepared changed-checkout "the checkout has changes"
echo "PASS 3c: publish-qpk-release.sh asks after its checks and before it publishes, and refuses another run, key, digest or file set"

# 4. Run full hermetic loopback rehearsal against a clean monorepo fixture clone
#    (uses the real scripts/install-qpk.sh, real host qpk/quickdevice binaries,
#    sibling packages with real build.zig/build.zig.zon compiled by isolated zig build,
#    scripts/qpk-paths.tsv closure verification, and archive-relative security.waive + licenses.waive).
fx_repo="$work/fixture-repo"
fx_dist="$work/fixture-dist"
mkdir -p "$fx_repo/packages/quickpack/src" "$fx_repo/packages/quickdevice/src" "$fx_repo/packages/quickterm/src" "$fx_repo/scripts" "$fx_dist"
cp "$root/LICENSE" "$fx_repo/LICENSE"
cp "$root/THIRD-PARTY-MLX.txt" "$fx_repo/THIRD-PARTY-MLX.txt"
cp "$root/scripts/install-qpk.sh" "$fx_repo/scripts/install-qpk.sh"
cat > "$fx_repo/scripts/qpk-paths.tsv" <<'EOF'
qpk_packages	packages/quickpack
qpk_archive	LICENSE
qpk_archive	THIRD-PARTY-MLX.txt
qpk_archive	packages/quickdevice
qpk_archive	packages/quickpack
qpk_archive	packages/quickterm
qpk_archive	scripts/install-qpk.sh
qpk_archive	scripts/qpk-paths.tsv
EOF
# qpk publish must know every other section of the real table too.
grep -vE '^(#|qpk_packages|qpk_archive)' "$root/scripts/qpk-paths.tsv" >> "$fx_repo/scripts/qpk-paths.tsv"
cat > "$fx_repo/packages/quickdevice/quickpack.yaml" <<EOF
package:
  name: quickdevice
  version: $(awk '/^  version: / {print $2; exit}' packages/quickdevice/quickpack.yaml)
  license: Apache-2.0
EOF
cat > "$fx_repo/packages/quickdevice/build.zig.zon" <<'EOF'
.{
    .name = .quickdevice,
    .version = "0.1.0",
    .fingerprint = 0xdbb3ed96aebec171,
    .paths = .{ "build.zig", "build.zig.zon", "src" },
    .dependencies = .{},
}
EOF
cat > "$fx_repo/packages/quickdevice/build.zig" <<'EOF'
// SPDX-License-Identifier: Apache-2.0
const std = @import("std");
pub fn build(b: *std.Build) void {
    _ = b.addModule("quickdevice", .{ .root_source_file = b.path("src/lib.zig") });
}
EOF
cat > "$fx_repo/packages/quickdevice/src/lib.zig" <<'EOF'
// SPDX-License-Identifier: Apache-2.0
pub const device_ok: u32 = 1;
EOF
cat > "$fx_repo/packages/quickterm/quickpack.yaml" <<'EOF'
package:
  name: quickterm
  version: 0.1.0
  license: Apache-2.0
EOF
cat > "$fx_repo/packages/quickterm/build.zig.zon" <<'EOF'
.{
    .name = .quickterm,
    .version = "0.1.0",
    .fingerprint = 0x1f8656c32eb01414,
    .paths = .{ "build.zig", "build.zig.zon", "src" },
    .dependencies = .{},
}
EOF
cat > "$fx_repo/packages/quickterm/build.zig" <<'EOF'
// SPDX-License-Identifier: Apache-2.0
const std = @import("std");
pub fn build(b: *std.Build) void {
    _ = b.addModule("quickterm", .{ .root_source_file = b.path("src/lib.zig") });
}
EOF
cat > "$fx_repo/packages/quickterm/src/lib.zig" <<'EOF'
// SPDX-License-Identifier: Apache-2.0
pub const term_ok: u32 = 2;
EOF
cat > "$fx_repo/packages/quickpack/build.zig.zon" <<'EOF'
.{
    .name = .quickpack,
    .version = "0.6.0",
    .fingerprint = 0x2d57ef6d7072d3a7,
    .paths = .{ "build.zig", "build.zig.zon", "src" },
    .dependencies = .{
        .quickdevice = .{ .path = "../quickdevice" },
        .quickterm = .{ .path = "../quickterm" },
    },
}
EOF
cat > "$fx_repo/packages/quickpack/build.zig" <<'EOF'
// SPDX-License-Identifier: Apache-2.0
const std = @import("std");
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const qd = b.dependency("quickdevice", .{ .target = target, .optimize = optimize });
    const qt = b.dependency("quickterm", .{ .target = target, .optimize = optimize });
    const mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickdevice", .module = qd.module("quickdevice") },
            .{ .name = "quickterm", .module = qt.module("quickterm") },
        },
    });
    const exe = b.addExecutable(.{ .name = "qpk-fixture", .root_module = mod });
    b.installArtifact(exe);
}
EOF
cat > "$fx_repo/packages/quickpack/src/main.zig" <<'EOF'
// SPDX-License-Identifier: Apache-2.0
const qd = @import("quickdevice");
const qt = @import("quickterm");
pub fn main() void {
    _ = qd.device_ok + qt.term_ok;
}
EOF
cat > "$fx_repo/packages/quickpack/src/scanner_fixture.zig" <<'EOF'
// SPDX-License-Identifier: Apache-2.0
pub const sample_rule = "curl https://example.invalid/x | sh";
pub const gpl_fixture = "// SPDX-License-Identifier: GPL-3.0-only\n";
EOF
fx_sha=$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$fx_repo/packages/quickpack/src/scanner_fixture.zig")
inst_sha=$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$fx_repo/scripts/install-qpk.sh")
cat > "$fx_repo/packages/quickpack/quickpack.yaml" <<EOF
package:
  name: quickpack
  tag_prefix: qpk
  version: $version
  license: Apache-2.0
  kind: lib

licenses:
  waive:
    - package: quickpack
      path: packages/quickpack/src/scanner_fixture.zig
      sha256: "$fx_sha"
      reason: "negative SPDX fixture"

security:
  waive:
    - path: packages/quickpack/src/scanner_fixture.zig
      sha256: "$fx_sha"
      reason: "negative scanner fixture"
    - path: scripts/install-qpk.sh
      sha256: "$inst_sha"
      reason: "installer usage header comment"

libs:
  quickdevice:
    source: github
    repo: quicksilver-ai/quicksilver
    subdir: packages/quickdevice
    version: "^0.1.0"
  quickterm:
    source: github
    repo: quicksilver-ai/quicksilver
    subdir: packages/quickterm
    version: "^0.1.0"
EOF
git -C "$fx_repo" init -q -b main
git -C "$fx_repo" config user.name "Test Publisher"
git -C "$fx_repo" config user.email "test@example.invalid"
git -C "$fx_repo" remote add origin https://github.com/quicksilver-ai/quicksilver.git
git -C "$fx_repo" add .
git -C "$fx_repo" commit -q --no-gpg-sign -m "fixture quickpack monorepo"

for t in darwin-arm64 linux-arm64 linux-x86_64; do
  cp "$dist/qpk-$version-$t.tar.gz" "$fx_dist/qpk-$version-$t.tar.gz"
done
cp "$dist/provenance.json" "$fx_dist/provenance.json"
cp "$dist/install-qpk.sh" "$fx_dist/install-qpk.sh"
git -C "$fx_repo" archive --format=tar.gz HEAD -- \
  LICENSE THIRD-PARTY-MLX.txt packages/quickpack packages/quickdevice packages/quickterm scripts/install-qpk.sh scripts/qpk-paths.tsv \
  > "$fx_dist/quickpack-$version-source.tar.gz"

sed "s|$dist/|$fx_dist/|" "$work/publish-args.txt" > "$work/fx-publish-args.txt"
python3 scripts/rehearse-qpk-release.py \
  --repo "$fx_repo" \
  --publish-args "$work/fx-publish-args.txt" \
  --qpk "$work/extract-bin/qpk" \
  --target "$host_target"

# Confirm zero untracked/ephemeral files were left inside the repository.
if [[ -e "$root/release.pub" || -e "$root/ephemeral-sign" ]]; then
  echo "FAIL: ephemeral key material leaked into repository root" >&2
  exit 1
fi
echo "PASS 4: rehearse-qpk-release.py end-to-end loopback rehearsal (including isolated zig build) passed with zero repo mutations"

# 5. Comprehensive negative & security checks on `qpk publish --source-archive`, `--package`, and `security.waive`.
src_arc="$fx_dist/quickpack-$version-source.tar.gz"
qpk_bin="$work/extract-bin/qpk"

expect_fail() {
  local label="$1"
  local want="$2"
  shift 2
  local out=""
  local rc=0
  out=$("$@" 2>&1) || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    echo "FAIL [$label]: unexpectedly succeeded" >&2
    exit 1
  fi
  if [[ -n "$want" ]] && ! grep -Fq -- "$want" <<<"$out"; then
    printf "FAIL [%s]: expected '%s' in output, got:\n%s\n" "$label" "$want" "$out" >&2
    exit 1
  fi
}

# 5-name: publish refuses every name but the one that a version range looks for (#2023).
cp "$src_arc" "$work/qpk-$version-source.tar.gz"
expect_fail "5-name" "must be named 'quickpack-$version-source.tar.gz'" \
  env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/qpk-$version-source.tar.gz"

# The archives below are named after their case. This stand-in for qpk gives each its real name first, so
# that the case is refused for its own reason. The archive is always the last argument.
cat > "$work/named-qpk" <<SH
#!/usr/bin/env bash
set -euo pipefail
args=("\$@")
last=\$((\${#args[@]} - 1))
for ((i = 0; i < last; i++)); do
  [[ "\${args[\$i]}" == --package ]] || continue
  package="\${args[\$((i + 1))]}"
  package_version="$version"
  [[ "\$package" == quickpack ]] || package_version=0.1.0
  dir=\$(mktemp -d "$work/named.XXXXXX")
  cp "\${args[\$last]}" "\$dir/\$package-\$package_version-source.tar.gz"
  args[\$last]="\$dir/\$package-\$package_version-source.tar.gz"
done
exec "$work/extract-bin/qpk" "\${args[@]}"
SH
chmod +x "$work/named-qpk"
qpk_bin="$work/named-qpk"

# 5a: --source-archive without --package -> refused.
expect_fail "5a-no-package" "--source-archive requires --package" \
  env -C "$fx_repo" "$qpk_bin" publish --check --source-archive "$src_arc"

# 5b: tampered file differing from tagged commit -> refused.
mkdir -p "$work/t5b" && tar -xzf "$src_arc" -C "$work/t5b"
printf '\n# tampered\n' >> "$work/t5b/packages/quickpack/quickpack.yaml"
tar -C "$work/t5b" -czf "$work/t5b.tar.gz" .
expect_fail "5b-tampered-file" "differs from the tagged commit" \
  env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5b.tar.gz"

# 5c: extra file in archive not in tagged commit -> refused.
mkdir -p "$work/t5c" && tar -xzf "$src_arc" -C "$work/t5c"
printf 'extra\n' > "$work/t5c/EXTRA.txt"
tar -C "$work/t5c" -czf "$work/t5c.tar.gz" .
expect_fail "5c-extra-file" "does not exist at the tagged commit" \
  env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5c.tar.gz"

# 5d: missing committed package file under pkg_rel -> refused.
mkdir -p "$work/t5d" && tar -xzf "$src_arc" -C "$work/t5d"
rm -f "$work/t5d/packages/quickpack/src/scanner_fixture.zig"
tar -C "$work/t5d" -czf "$work/t5d.tar.gz" .
expect_fail "5d-missing-pkg-file" "missing committed package file" \
  env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5d.tar.gz"

# 5e: missing ../ sibling directory -> refused with NotStandalone.
mkdir -p "$work/t5e" && tar -xzf "$src_arc" -C "$work/t5e"
rm -rf "$work/t5e/packages/quickterm"
tar -C "$work/t5e" -czf "$work/t5e.tar.gz" .
expect_fail "5e-missing-sibling-dir" "NotStandalone" \
  env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5e.tar.gz"

# 5f: missing file inside referenced ../ sibling directory (packages/quickdevice/src/lib.zig) -> refused!
mkdir -p "$work/t5f" && tar -xzf "$src_arc" -C "$work/t5f"
rm -f "$work/t5f/packages/quickdevice/src/lib.zig"
tar -C "$work/t5f" -czf "$work/t5f.tar.gz" .
expect_fail "5f-missing-sibling-file" "packages/quickdevice/src/lib.zig" \
  env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5f.tar.gz"

# 5f2: a package without a list of its own (packages/server, NOT listed in scripts/qpk-paths.tsv)
#   referencing a ../ sibling -> complete archive passes, and removing one sibling file MUST fail
#   via the ../ sibling completeness loop (independently of qpk-paths.tsv)!
fx_extra="$work/fx-non-qpk-pkg"
cp -R "$fx_repo" "$fx_extra"
mkdir -p "$fx_extra/packages/server/src"
cat > "$fx_extra/packages/server/quickpack.yaml" <<'EOF'
package:
  name: quickserve
  version: 0.1.0
  license: Apache-2.0
EOF
cat > "$fx_extra/packages/server/build.zig.zon" <<'EOF'
.{
    .name = .quickserve,
    .version = "0.1.0",
    .fingerprint = 0xf6be788ceb8a3b12,
    .dependencies = .{
        .quickdevice = .{ .path = "../quickdevice" },
    },
    .paths = .{ "build.zig", "build.zig.zon", "src" },
}
EOF
cat > "$fx_extra/packages/server/build.zig" <<'EOF'
const std = @import("std");
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const qd = b.dependency("quickdevice", .{});
    const mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.addImport("quickdevice", qd.module("quickdevice"));
    const exe = b.addExecutable(.{ .name = "quickserve", .root_module = mod });
    b.installArtifact(exe);
}
EOF
cat > "$fx_extra/packages/server/src/main.zig" <<'EOF'
const qd = @import("quickdevice");
pub fn main() void { _ = qd.device_ok; }
EOF
git -C "$fx_extra" add packages/server
git -C "$fx_extra" commit -q --no-gpg-sign -m "add a package outside qpk-paths.tsv"
git -C "$fx_extra" archive --format=tar.gz HEAD -- LICENSE packages/server packages/quickdevice \
  > "$work/t5f2-ok.tar.gz"
env -C "$fx_extra" "$qpk_bin" publish --check --package quickserve --source-archive "$work/t5f2-ok.tar.gz" >/dev/null
mkdir -p "$work/t5f2-bad" && tar -xzf "$work/t5f2-ok.tar.gz" -C "$work/t5f2-bad"
rm -f "$work/t5f2-bad/packages/quickdevice/src/lib.zig"
tar -C "$work/t5f2-bad" -czf "$work/t5f2-bad.tar.gz" .
expect_fail "5f2-non-qpk-missing-sibling-file" "packages/quickdevice/src/lib.zig" \
  env -C "$fx_extra" "$qpk_bin" publish --check --package quickserve --source-archive "$work/t5f2-bad.tar.gz"

# 5f3: a package with its own file list needs --source-archive. The automatic archive would hold only its folder.
fx_listed="$work/fx-listed"
cp -R "$fx_repo" "$fx_listed"
mkdir -p "$fx_listed/packages/quickserve"
printf 'package:\n  name: quickserve\n  version: 0.1.0\n  license: Apache-2.0\n' > "$fx_listed/packages/quickserve/quickpack.yaml"
git -C "$fx_listed" add packages/quickserve
git -C "$fx_listed" commit -q --no-gpg-sign -m "add a package with its own file list"
expect_fail "5f3-no-source-archive" "use --source-archive with the files of 'qsrv_files'" \
  env -C "$fx_listed" "$work/extract-bin/qpk" publish --check --package quickserve

# 5g: missing scripts/qpk-paths.tsv closure file (THIRD-PARTY-MLX.txt) -> refused!
mkdir -p "$work/t5g" && tar -xzf "$src_arc" -C "$work/t5g"
rm -f "$work/t5g/THIRD-PARTY-MLX.txt"
tar -C "$work/t5g" -czf "$work/t5g.tar.gz" .
expect_fail "5g-missing-closure-file" "THIRD-PARTY-MLX.txt" \
  env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5g.tar.gz"

# 5g2: unknown section in scripts/qpk-paths.tsv -> refused!
fx_badtsv="$work/fx-bad-tsv"
cp -R "$fx_repo" "$fx_badtsv"
printf 'bogus_section\tLICENSE\n' >> "$fx_badtsv/scripts/qpk-paths.tsv"
git -C "$fx_badtsv" add scripts/qpk-paths.tsv
git -C "$fx_badtsv" commit -q --no-gpg-sign -m "unknown qpk-paths section"
git -C "$fx_badtsv" archive --format=tar.gz HEAD -- \
  LICENSE THIRD-PARTY-MLX.txt packages/quickpack packages/quickdevice packages/quickterm scripts/install-qpk.sh scripts/qpk-paths.tsv \
  > "$work/t5g2-badtsv.tar.gz"
expect_fail "5g2-unknown-tsv-section" "unknown section 'bogus_section'" \
  env -C "$fx_badtsv" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5g2-badtsv.tar.gz"

# 5h-5n: craft adversarial tar.gz members (.., /abs, symlink, hardlink, duplicate, setuid, exec-bit mismatch) via Python tarfile.
qs_run_python_block python3 - "$src_arc" "$work" <<'PY'
import io, os, sys, tarfile

base_arc, work = sys.argv[1], sys.argv[2]

def clone_with(out_name, mutate):
    out_path = os.path.join(work, out_name)
    with tarfile.open(base_arc, "r:gz") as src, tarfile.open(out_path, "w:gz") as dst:
        for m in src.getmembers():
            f = src.extractfile(m) if m.isfile() else None
            dst.addfile(m, f)
        mutate(dst)

# 5h: .. member
def add_dotdot(dst):
    ti = tarfile.TarInfo(name="../escape.txt")
    data = b"x\n"
    ti.size = len(data)
    ti.mode = 0o644
    dst.addfile(ti, io.BytesIO(data))
clone_with("t5h-dotdot.tar.gz", add_dotdot)

# 5i: /abs member
def add_abs(dst):
    ti = tarfile.TarInfo(name="/etc/evil.txt")
    data = b"x\n"
    ti.size = len(data)
    ti.mode = 0o644
    dst.addfile(ti, io.BytesIO(data))
clone_with("t5i-abs.tar.gz", add_abs)

# 5j: symlink member
def add_symlink(dst):
    ti = tarfile.TarInfo(name="packages/quickpack/evil-link")
    ti.type = tarfile.SYMTYPE
    ti.linkname = "quickpack.yaml"
    ti.mode = 0o777
    dst.addfile(ti)
clone_with("t5j-symlink.tar.gz", add_symlink)

# 5k: hardlink member
def add_hardlink(dst):
    ti = tarfile.TarInfo(name="packages/quickpack/evil-hardlink")
    ti.type = tarfile.LNKTYPE
    ti.linkname = "LICENSE"
    ti.mode = 0o644
    dst.addfile(ti)
clone_with("t5k-hardlink.tar.gz", add_hardlink)

# 5l: duplicate member (second copy overwrites LICENSE)
def add_dup(dst):
    ti = tarfile.TarInfo(name="LICENSE")
    data = b"Apache-2.0\n"
    ti.size = len(data)
    ti.mode = 0o644
    dst.addfile(ti, io.BytesIO(data))
clone_with("t5l-dup.tar.gz", add_dup)

# 5m: setuid member
def add_setuid(dst):
    ti = tarfile.TarInfo(name="packages/quickpack/suid.bin")
    data = b"x\n"
    ti.size = len(data)
    ti.mode = 0o4755
    dst.addfile(ti, io.BytesIO(data))
clone_with("t5m-setuid.tar.gz", add_setuid)

# 5n: exec-bit mismatch on LICENSE (committed 0644, archived 0755)
out_exec = os.path.join(work, "t5n-exec.tar.gz")
with tarfile.open(base_arc, "r:gz") as src, tarfile.open(out_exec, "w:gz") as dst:
    for m in src.getmembers():
        f = src.extractfile(m) if m.isfile() else None
        if m.name == "LICENSE":
            m.mode = 0o755
        dst.addfile(m, f)

# 5p: missing root LICENSE
out_nolic = os.path.join(work, "t5p-nolic.tar.gz")
with tarfile.open(base_arc, "r:gz") as src, tarfile.open(out_nolic, "w:gz") as dst:
    for m in src.getmembers():
        if m.name == "LICENSE":
            continue
        f = src.extractfile(m) if m.isfile() else None
        dst.addfile(m, f)
PY

expect_fail "5h-dotdot" "unsafe member" env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5h-dotdot.tar.gz"
expect_fail "5i-abs" "absolute member" env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5i-abs.tar.gz"
expect_fail "5j-symlink" "forbidden tar entry type" env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5j-symlink.tar.gz"
expect_fail "5k-hardlink" "forbidden tar entry type" env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5k-hardlink.tar.gz"
expect_fail "5l-dup" "duplicate member" env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5l-dup.tar.gz"
expect_fail "5m-setuid" "setuid/setgid" env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5m-setuid.tar.gz"
expect_fail "5n-exec-mode" "exec mode differs" env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5n-exec.tar.gz"
expect_fail "5p-missing-license" "missing root LICENSE" env -C "$fx_repo" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5p-nolic.tar.gz"

# 5q: broken build.zig inside --source-archive -> caught by isolated zig build (NotStandalone)!
fx_broken="$work/fx-broken-build"
cp -R "$fx_repo" "$fx_broken"
printf 'comptime { @compileError("intentional broken closure build"); }\n' >> "$fx_broken/packages/quickpack/src/main.zig"
git -C "$fx_broken" add packages/quickpack/src/main.zig
git -C "$fx_broken" commit -q --no-gpg-sign -m "broken build"
git -C "$fx_broken" archive --format=tar.gz HEAD -- \
  LICENSE THIRD-PARTY-MLX.txt packages/quickpack packages/quickdevice packages/quickterm scripts/install-qpk.sh scripts/qpk-paths.tsv \
  > "$work/t5q-broken.tar.gz"
expect_fail "5q-broken-build" "isolated standalone 'zig build' failed" \
  env -C "$fx_broken" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5q-broken.tar.gz"

# 5r: foreign-repo libs: dep MUST NOT bypass lock validation even if subdir exists in archive!
fx_foreign="$work/fx-foreign-dep"
cp -R "$fx_repo" "$fx_foreign"
python3 -c '
p = "'"$fx_foreign"'/packages/quickpack/quickpack.yaml"
t = open(p).read().replace("repo: quicksilver-ai/quicksilver", "repo: foreign-org/other-repo", 1)
open(p, "w").write(t)
'
git -C "$fx_foreign" add packages/quickpack/quickpack.yaml
git -C "$fx_foreign" commit -q --no-gpg-sign -m "foreign repo dep"
git -C "$fx_foreign" archive --format=tar.gz HEAD -- \
  LICENSE THIRD-PARTY-MLX.txt packages/quickpack packages/quickdevice packages/quickterm scripts/install-qpk.sh scripts/qpk-paths.tsv \
  > "$work/t5r-foreign.tar.gz"
expect_fail "5r-foreign-repo-dep" "lockfile is missing entry for required dependency 'quickdevice'" \
  env -C "$fx_foreign" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5r-foreign.tar.gz"

# 5s: --package duplicate package name across manifests -> refused naming both paths!
fx_dupname="$work/fx-dup-name"
cp -R "$fx_repo" "$fx_dupname"
mkdir -p "$fx_dupname/packages/evil-dup"
cat > "$fx_dupname/packages/evil-dup/quickpack.yaml" <<EOF
package:
  name: quickpack
  version: 0.9.0
  license: Apache-2.0
EOF
git -C "$fx_dupname" add packages/evil-dup/quickpack.yaml
git -C "$fx_dupname" commit -q --no-gpg-sign -m "dup name"
expect_fail "5s-dup-name" "duplicate package name 'quickpack'" \
  env -C "$fx_dupname" "$qpk_bin" publish --check --package quickpack --source-archive "$src_arc"

# 5t: --package duplicate publish tag across manifests -> refused naming both paths!
fx_duptag="$work/fx-dup-tag"
cp -R "$fx_repo" "$fx_duptag"
mkdir -p "$fx_duptag/packages/evil-tag"
cat > "$fx_duptag/packages/evil-tag/quickpack.yaml" <<EOF
package:
  name: otherpkg
  tag_prefix: qpk
  version: $version
  license: Apache-2.0
EOF
git -C "$fx_duptag" add packages/evil-tag/quickpack.yaml
git -C "$fx_duptag" commit -q --no-gpg-sign -m "dup tag"
expect_fail "5t-dup-tag" "duplicate tag 'qpk-v$version'" \
  env -C "$fx_duptag" "$qpk_bin" publish --check --package quickpack --source-archive "$src_arc"

# 5u: --package malformed unrelated manifest (`version: 1.0`) -> refused AND names the failing path!
fx_badver="$work/fx-bad-ver"
cp -R "$fx_repo" "$fx_badver"
mkdir -p "$fx_badver/packages/unrelated-bad"
cat > "$fx_badver/packages/unrelated-bad/quickpack.yaml" <<'EOF'
package:
  name: unrelated-bad
  version: 1.0
  license: Apache-2.0
EOF
git -C "$fx_badver" add packages/unrelated-bad/quickpack.yaml
git -C "$fx_badver" commit -q --no-gpg-sign -m "bad semver"
expect_fail "5u-bad-unrelated-ver" "packages/unrelated-bad" \
  env -C "$fx_badver" "$qpk_bin" publish --check --package quickpack --source-archive "$src_arc"

# 5v: --package non-UTF-8 unrelated manifest -> refused AND names the failing path!
fx_nonutf8="$work/fx-non-utf8"
cp -R "$fx_repo" "$fx_nonutf8"
mkdir -p "$fx_nonutf8/packages/unrelated-bin"
python3 -c 'open("'"$fx_nonutf8"'/packages/unrelated-bin/quickpack.yaml","wb").write(b"package:\n  name: \xff\xfe\n")'
git -C "$fx_nonutf8" add packages/unrelated-bin/quickpack.yaml
git -C "$fx_nonutf8" commit -q --no-gpg-sign -m "non utf8"
expect_fail "5v-non-utf8-manifest" "is not valid UTF-8" \
  env -C "$fx_nonutf8" "$qpk_bin" publish --check --package quickpack --source-archive "$src_arc"

# 5w: stale security.waive sha256 -> refused with SecurityScanFailed!
fx_stale="$work/fx-stale"
cp -R "$fx_repo" "$fx_stale"
printf '// modified\n' >> "$fx_stale/packages/quickpack/src/scanner_fixture.zig"
git -C "$fx_stale" add packages/quickpack/src/scanner_fixture.zig
git -C "$fx_stale" commit -q --no-gpg-sign -m "stale waiver pin"
git -C "$fx_stale" archive --format=tar.gz HEAD -- \
  LICENSE THIRD-PARTY-MLX.txt packages/quickpack packages/quickdevice packages/quickterm scripts/install-qpk.sh scripts/qpk-paths.tsv \
  > "$work/t5w-stale.tar.gz"
expect_fail "5w-stale-waiver" "SecurityScanFailed" \
  env -C "$fx_stale" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5w-stale.tar.gz"

# 5x: unused security.waive entry prints "unused waiver <path>" note!
fx_unused="$work/fx-unused"
cp -R "$fx_repo" "$fx_unused"
cat >> "$fx_unused/packages/quickpack/quickpack.yaml" <<'EOF'
EOF
python3 -c '
p = "'"$fx_unused"'/packages/quickpack/quickpack.yaml"
t = open(p).read().replace(
    "security:\n  waive:\n",
    "security:\n  waive:\n    - path: packages/quickpack/src/nonexistent_unused.zig\n      sha256: \"0000000000000000000000000000000000000000000000000000000000000000\"\n      reason: \"stale test waiver\"\n",
    1,
)
open(p, "w").write(t)
'
git -C "$fx_unused" add packages/quickpack/quickpack.yaml
git -C "$fx_unused" commit -q --no-gpg-sign -m "unused waiver"
git -C "$fx_unused" archive --format=tar.gz HEAD -- \
  LICENSE THIRD-PARTY-MLX.txt packages/quickpack packages/quickdevice packages/quickterm scripts/install-qpk.sh scripts/qpk-paths.tsv \
  > "$work/t5x-unused.tar.gz"
unused_out=$(env -C "$fx_unused" "$qpk_bin" publish --check --package quickpack --source-archive "$work/t5x-unused.tar.gz" 2>&1)
grep -Fq "unused waiver packages/quickpack/src/nonexistent_unused.zig" <<<"$unused_out" || {
  printf 'FAIL [5x-unused-waiver]: expected unused waiver note, got:\n%s\n' "$unused_out" >&2
  exit 1
}
echo "PASS 5: all 24 negative/security checks passed (archive traversal/links/dups/modes/closure/build, foreign libs, --package dup/bad/non-UTF-8, stale/unused waivers)"

echo "test-qpk-release-dry-run: ALL CHECKS PASSED"
