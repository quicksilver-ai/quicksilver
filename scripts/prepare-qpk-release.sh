#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single owner of Quickpack (qpk) release asset assembly & pre-publish validation.
# Called by BOTH `rehearse-publish` (workflow_dispatch dry_run) and `publish`
# (qpk-v* tag push) in `.github/workflows/release-qpk.yml` so rehearsal and real
# publishing always assemble and verify the exact same release files.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
usage:
  scripts/prepare-qpk-release.sh \
    --dist <dir> \
    --native-json <file> \
    --bin-dir <dir> \
    [--tag <qpk-vX.Y.Z>] \
    [--host-target <linux-x86_64|linux-arm64|darwin-arm64>] \
    [--public-pem-file <file>] \
    [--summary <file>]

  scripts/prepare-qpk-release.sh --print-waivers \
    [--qpk <bin>] \
    [--archive <source.tar.gz>]
EOF
  exit 2
}

print_waivers=0
qpk_bin="zig-out/bin/qpk"
waiver_archive=""
dist=""
native_json=""
bin_dir=""
explicit_tag=""
host_target="linux-x86_64"
public_pem_file=""
summary_file=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --print-waivers) print_waivers=1; shift ;;
    --qpk) qpk_bin="${2:-}"; shift 2 ;;
    --archive) waiver_archive="${2:-}"; shift 2 ;;
    --dist) dist="${2:-}"; shift 2 ;;
    --native-json) native_json="${2:-}"; shift 2 ;;
    --bin-dir) bin_dir="${2:-}"; shift 2 ;;
    --tag) explicit_tag="${2:-}"; shift 2 ;;
    --host-target) host_target="${2:-}"; shift 2 ;;
    --public-pem-file) public_pem_file="${2:-}"; shift 2 ;;
    --summary) summary_file="${2:-}"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "prepare-qpk-release: unknown argument: $1" >&2; usage ;;
  esac
done

if [[ "$print_waivers" -eq 1 ]]; then
  [[ -x "$qpk_bin" ]] || { echo "prepare-qpk-release: --print-waivers requires executable --qpk: $qpk_bin" >&2; exit 1; }
  tmp_waiver_dir=$(mktemp -d "${TMPDIR:-/tmp}/qpk-print-waivers.XXXXXX")
  trap 'rm -rf "$tmp_waiver_dir"' EXIT
  if [[ -z "$waiver_archive" ]]; then
    waiver_archive="$tmp_waiver_dir/qpk-source.tar.gz"
    scripts/qpk-source-archive.sh "$waiver_archive"
  fi
  [[ -s "$waiver_archive" ]] || { echo "prepare-qpk-release: missing source archive: $waiver_archive" >&2; exit 1; }
  scan_root="$tmp_waiver_dir/unpacked"
  mkdir -p "$scan_root"
  tar -xzf "$waiver_archive" -C "$scan_root"
  python3 - "$qpk_bin" "$scan_root" <<'PY'
import hashlib
import os
import re
import subprocess
import sys
from collections import defaultdict

qpk_bin = os.path.abspath(sys.argv[1])
scan_root = os.path.realpath(sys.argv[2])

pkg_name = "quickpack"
manifest_path = os.path.join(scan_root, "packages", "quickpack", "quickpack.yaml")
if os.path.isfile(manifest_path):
    with open(manifest_path, "r", encoding="utf-8") as mf:
        m = re.search(r"(?m)^\s+name:\s*([A-Za-z0-9._-]+)\s*$", mf.read())
        if m:
            pkg_name = m.group(1)

def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

# 1. Collect raw HIGH text findings from `qpk scan <unpacked_archive>`.
scan_proc = subprocess.run([qpk_bin, "scan", scan_root], capture_output=True, text=True)
scan_out = (scan_proc.stdout or "") + "\n" + (scan_proc.stderr or "")
sec_findings: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
non_waivable: list[str] = []
line_re = re.compile(r"^\[HIGH\]\s+(.+?):(\d+)\s+\(([^)]+)\):\s*(.*)$")
struct_re = re.compile(r"^\[HIGH\]\s+(.+?)\s+\(([^)]+)\):\s*(.*)$")

prefix = scan_root.rstrip("/") + "/"
for raw in scan_out.splitlines():
    s = raw.strip()
    if not s.startswith("[HIGH]"):
        continue
    m = line_re.match(s)
    if m:
        fpath, lno, rule, detail = m.groups()
        rel = fpath[len(prefix):] if fpath.startswith(prefix) else os.path.relpath(fpath, scan_root)
        sec_findings[rel].append((lno, rule, detail))
        continue
    ms = struct_re.match(s)
    if ms:
        non_waivable.append(s)

if non_waivable:
    print("ERROR: non-waivable structural HIGH finding(s) detected (cannot be waived):", file=sys.stderr)
    for item in non_waivable:
        print(f"  {item}", file=sys.stderr)
    sys.exit(1)

# 2. Collect non-Apache-2.0 SPDX-License-Identifier lines across the unpacked archive.
lic_findings: dict[str, list[tuple[int, str]]] = defaultdict(list)
for dirpath, dirnames, filenames in os.walk(scan_root):
    dirnames[:] = sorted(d for d in dirnames if d not in (".git", ".quickpack", ".zig-cache", "zig-out"))
    for fname in sorted(filenames):
        fpath = os.path.join(dirpath, fname)
        if os.path.islink(fpath) or not os.path.isfile(fpath):
            continue
        rel = os.path.relpath(fpath, scan_root).replace(os.sep, "/")
        if rel.endswith("quickpack.yaml"):
            continue
        try:
            with open(fpath, "rb") as f:
                data = f.read()
        except OSError:
            continue
        if b"SPDX-License-Identifier:" not in data:
            continue
        text = data.decode("utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), 1):
            if "SPDX-License-Identifier:" not in line:
                continue
            stripped = line.strip()
            if re.match(r"^(?://|#)\s*SPDX-License-Identifier:\s*Apache-2\.0\s*$", stripped):
                continue
            # Also ignore clean single-line Apache-2.0 / MIT string-literal lines that license.zig accepts.
            if re.search(r"SPDX-License-Identifier:\s*(?:Apache-2\.0|MIT)(?:\\n)?[\"'`;,\)\s]*$", stripped):
                continue
            lic_findings[rel].append((idx, stripped[:120]))

print("# Reviewed waiver candidates (stdout only; quickpack.yaml was NOT modified).")
print("# Paths are relative to the unpacked source archive root.")
print("# Inspect every finding below before updating packages/quickpack/quickpack.yaml.")
print("")
print("## Findings covered by licenses.waive")
if not lic_findings:
    print("  (none)")
else:
    for rel in sorted(lic_findings):
        digest = sha256_file(os.path.join(scan_root, rel))
        items = lic_findings[rel]
        print(f"- {rel} (sha256={digest}, {len(items)} line(s)):")
        for lno, snippet in items:
            print(f"    L{lno}: {snippet}")

print("")
print("## Findings covered by security.waive (text-heuristic rules only)")
if not sec_findings:
    print("  (none)")
else:
    for rel in sorted(sec_findings):
        digest = sha256_file(os.path.join(scan_root, rel))
        items = sec_findings[rel]
        rules = sorted({r for _, r, _ in items})
        print(f"- {rel} (sha256={digest}, {len(items)} finding(s), rules={', '.join(rules)}):")
        for lno, rule, detail in items:
            print(f"    L{lno} ({rule}): {detail}")

print("")
print("## Suggested YAML blocks (copy after review)")
print("licenses:")
print("  waive:")
for rel in sorted(lic_findings):
    digest = sha256_file(os.path.join(scan_root, rel))
    print(f"    - package: {pkg_name}")
    print(f"      path: {rel}")
    print(f"      sha256: \"{digest}\"")
    print(f"      reason: \"negative SPDX license-gate test fixtures ({len(lic_findings[rel])} line(s))\"")
print("")
print("security:")
print("  waive:")
for rel in sorted(sec_findings):
    digest = sha256_file(os.path.join(scan_root, rel))
    print(f"    - path: {rel}")
    print(f"      sha256: \"{digest}\"")
    print(f"      reason: \"self-hosted scanner rules/docs/negative test fixtures ({len(sec_findings[rel])} text finding(s))\"")
PY
  exit 0
fi

[[ -n "$dist" && -n "$native_json" && -n "$bin_dir" ]] || usage
[[ -d "$dist" ]] || { echo "prepare-qpk-release: missing dist dir: $dist" >&2; exit 1; }
[[ -f "$native_json" ]] || { echo "prepare-qpk-release: missing native.json: $native_json" >&2; exit 1; }

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

sha256_stdin() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  else
    shasum -a 256 | awk '{print $1}'
  fi
}

manifest_ver=$(awk '/^  version: / {print $2; exit}' packages/quickpack/quickpack.yaml)
[[ "$manifest_ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "prepare-qpk-release: invalid quickpack.yaml version: '$manifest_ver'" >&2
  exit 1
}

if [[ -n "$explicit_tag" ]]; then
  tag_ver="${explicit_tag#qpk-v}"
  if [[ "$explicit_tag" != "qpk-v$manifest_ver" || ! "$tag_ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "prepare-qpk-release: tag '$explicit_tag' disagrees with packages/quickpack/quickpack.yaml version '$manifest_ver'" >&2
    exit 1
  fi
  tag="$explicit_tag"
else
  tag="qpk-v$manifest_ver"
fi
version="$manifest_ver"

device_ver=$(awk '/^  version: / {print $2; exit}' packages/quickdevice/quickpack.yaml)
[[ "$device_ver" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "prepare-qpk-release: invalid quickdevice/quickpack.yaml version: '$device_ver'" >&2
  exit 1
}

key_file_pin=$(tr -d '[:space:]' < packages/quickpack/release-key.sha256)
[[ "$key_file_pin" =~ ^[0-9a-f]{64}$ ]] || {
  echo "prepare-qpk-release: invalid fingerprint in packages/quickpack/release-key.sha256: '$key_file_pin'" >&2
  exit 1
}
pinned=$(awk -F"'" '/^pinned_key_sha256 = / {print $2; exit}' scripts/install-qpk.sh)
[[ "$pinned" =~ ^[0-9a-f]{64}$ ]] || {
  echo "prepare-qpk-release: invalid pinned_key_sha256 in scripts/install-qpk.sh: '$pinned'" >&2
  exit 1
}
if [[ "$pinned" != "$key_file_pin" ]]; then
  echo "prepare-qpk-release: scripts/install-qpk.sh ($pinned) disagrees with packages/quickpack/release-key.sha256 ($key_file_pin)" >&2
  exit 1
fi
grep -Fq "$pinned" docs/QUICKPACK-SUPPORT.md || {
  echo "prepare-qpk-release: docs/QUICKPACK-SUPPORT.md does not match pinned_key_sha256 ($pinned)" >&2
  exit 1
}

scripts/qpk-source-archive.sh "$dist/quickpack-$version-source.tar.gz"
git show HEAD:scripts/install-qpk.sh > "$dist/install-qpk.sh"
chmod 0755 "$dist/install-qpk.sh"

repo_slug="${GITHUB_REPOSITORY:-quicksilver-ai/quicksilver}"
commit_sha=$(git rev-parse HEAD)
if [[ -n "${GITHUB_SERVER_URL:-}" && -n "${GITHUB_RUN_ID:-}" && -n "${GITHUB_RUN_ATTEMPT:-}" ]]; then
  run_url="$GITHUB_SERVER_URL/$repo_slug/actions/runs/$GITHUB_RUN_ID/attempts/$GITHUB_RUN_ATTEMPT"
else
  run_url="local-dry-run"
fi

jq -n --slurpfile native "$native_json" \
  --arg repository "$repo_slug" \
  --arg tag "$tag" \
  --arg commit "$commit_sha" \
  --arg quickdevice "$device_ver" \
  --arg run "$run_url" \
  '{$repository,$tag,$commit,$quickdevice,$run,zig:"0.17.1",native:$native[0]}' > "$dist/provenance.json"
jq -e '.repository and .tag and .commit and .quickdevice and .zig == "0.17.1" and .native' "$dist/provenance.json" >/dev/null

expected_tarballs=(
  "qpk-$version-darwin-arm64.tar.gz"
  "qpk-$version-linux-arm64.tar.gz"
  "qpk-$version-linux-x86_64.tar.gz"
  "quickpack-$version-source.tar.gz"
)
for name in "${expected_tarballs[@]}"; do
  path="$dist/$name"
  [[ -s "$path" ]] || { echo "prepare-qpk-release: missing or empty archive: $path" >&2; exit 1; }
  tar -tzf "$path" >/dev/null || { echo "prepare-qpk-release: corrupt archive: $path" >&2; exit 1; }
done
[[ -s "$dist/provenance.json" ]] || { echo "prepare-qpk-release: missing provenance.json" >&2; exit 1; }
[[ -s "$dist/install-qpk.sh" ]] || { echo "prepare-qpk-release: missing install-qpk.sh" >&2; exit 1; }

if [[ -n "$public_pem_file" ]]; then
  [[ -s "$public_pem_file" ]] || { echo "prepare-qpk-release: missing or empty public PEM file: $public_pem_file" >&2; exit 1; }
  openssl pkey -pubin -in "$public_pem_file" -outform PEM -out "$dist/release.pem"
  [[ -s "$dist/release.pem" ]] || { echo "prepare-qpk-release: failed to emit release.pem" >&2; exit 1; }
  actual=$(openssl pkey -pubin -in "$dist/release.pem" -outform DER | sha256_stdin)
  if [[ "$actual" != "$pinned" ]]; then
    echo "::error::QPK_RELEASE_PUBLIC_PEM fingerprint ($actual) disagrees with scripts/install-qpk.sh pin ($pinned)" >&2
    exit 1
  fi
fi

mkdir -p "$bin_dir"
host_archive="$dist/qpk-$version-$host_target.tar.gz"
[[ -s "$host_archive" ]] || { echo "prepare-qpk-release: missing host archive: $host_archive" >&2; exit 1; }
tar -xzf "$host_archive" -C "$bin_dir"
[[ -x "$bin_dir/qpk" ]] || { echo "prepare-qpk-release: extracted qpk binary missing or not executable in $bin_dir" >&2; exit 1; }
got_ver=$("$bin_dir/qpk" --version 2>&1)
if ! grep -Fq "qpk $version" <<<"$got_ver"; then
  echo "prepare-qpk-release: extracted qpk --version ('$got_ver') disagrees with version '$version'" >&2
  exit 1
fi
if [[ "$got_ver" == *"[test-key]"* ]]; then
  echo "prepare-qpk-release: refusing test-key qpk build ('$got_ver')" >&2
  exit 1
fi

summary_assets=("${expected_tarballs[@]}" "provenance.json" "install-qpk.sh")
if [[ -f "$dist/release.pem" ]]; then
  summary_assets+=("release.pem")
fi

if [[ -n "$summary_file" ]]; then
  {
    echo "### Quickpack release assembly ($tag @ \`${commit_sha:0:12}\`)"
    echo ""
    echo "| Asset | Bytes | SHA-256 |"
    echo "| --- | ---: | --- |"
    for name in "${summary_assets[@]}"; do
      path="$dist/$name"
      bytes=$(wc -c < "$path" | tr -d ' ')
      digest=$(sha256_file "$path")
      echo "| \`$name\` | $bytes | \`$digest\` |"
    done
  } >> "$summary_file"
fi

echo "prepare-qpk-release: verified $tag (${#summary_assets[@]} assets, commit ${commit_sha:0:12})"
