#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-${RUNNER_TEMP:-/tmp}/scancode-ci-smoke}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REQ_FILE="$REPO_ROOT/.github/pins/scancode-33.0.0-requirements.txt"
REQ_SHA256="0e361d9ab0fdd7ac52b795b50a93134105431cb48a50a8e7c7ba16f03bfa9781"

LIBMAGIC_VERSION="5.46"
LIBMAGIC_URL="https://astron.com/pub/file/file-${LIBMAGIC_VERSION}.tar.gz"
LIBMAGIC_SHA256="c9cc77c7c560c543135edc555af609d5619dbef011997e988ce40a3d75d86088"

verify_sha256() {
  local expected="$1"
  local file="$2"
  if command -v sha256sum >/dev/null 2>&1; then
    printf '%s  %s\n' "$expected" "$file" | sha256sum -c -
  else
    printf '%s  %s\n' "$expected" "$file" | shasum -a 256 -c -
  fi
}

verify_sha256 "$REQ_SHA256" "$REQ_FILE"

py=""
for cand in python3.12 python3.13 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys, venv, ensurepip; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
    py="$cand"
    break
  fi
done
if [[ -z "$py" ]]; then
  echo "error: Python >= 3.12 with venv/ensurepip is required for pinned ScanCode 33.0.0" >&2
  exit 1
fi

# Always install fresh into the target directory; never trust a marker file.
rm -rf "$DEST"
mkdir -p "$DEST"

BUILD_TMP="$(mktemp -d "${TMPDIR:-/tmp}/scancode-libmagic-XXXXXX")"
cleanup() {
  rm -rf "$BUILD_TMP"
}
trap cleanup EXIT

# 1. Fetch, hash-verify, and build pinned libmagic (file 5.46, BSD-2-Clause).
#    Avoids unpinned OS package managers (brew/apt) and PyPI's empty arm64/aarch64 stub wheels.
TARBALL="$BUILD_TMP/file-${LIBMAGIC_VERSION}.tar.gz"
curl -fsSL --retry 3 --retry-delay 2 -o "$TARBALL" "$LIBMAGIC_URL"
verify_sha256 "$LIBMAGIC_SHA256" "$TARBALL"
tar -xzf "$TARBALL" -C "$BUILD_TMP"

if command -v nproc >/dev/null 2>&1; then
  JOBS="$(nproc)"
else
  JOBS="$(sysctl -n hw.ncpu)"
fi

(
  cd "$BUILD_TMP/file-${LIBMAGIC_VERSION}"
  ./configure \
    --prefix="$DEST/libmagic" \
    --disable-static \
    --enable-shared \
    --disable-bzlib \
    --disable-xzlib \
    --disable-zstdlib \
    --disable-lzlib \
    --disable-zlib \
    >/dev/null
  make -j"$JOBS" install >/dev/null
)

OS_NAME="$(uname -s)"
if [[ "$OS_NAME" == "Darwin" ]]; then
  LIBMAGIC_DLL="$DEST/libmagic/lib/libmagic.1.dylib"
else
  LIBMAGIC_DLL="$DEST/libmagic/lib/libmagic.so.1"
fi
LIBMAGIC_DB="$DEST/libmagic/share/misc/magic.mgc"

if [[ ! -s "$LIBMAGIC_DLL" ]]; then
  echo "error: built libmagic library missing at $LIBMAGIC_DLL" >&2
  exit 1
fi
if [[ ! -s "$LIBMAGIC_DB" ]]; then
  echo "error: built magic.mgc database missing at $LIBMAGIC_DB" >&2
  exit 1
fi

# 2. Install hash-pinned ScanCode Toolkit 33.0.0 wheels into a fresh venv.
VENV="$DEST/venv"
"$py" -m venv "$VENV"
"$VENV/bin/pip" install \
  --quiet \
  --disable-pip-version-check \
  --require-hashes \
  --only-binary=:all: \
  --no-deps \
  -r "$REQ_FILE"

# 3. Verify every installed distribution's exact pinned version and RECORD SHA-256 digests.
"$VENV/bin/python" - "$REQ_FILE" <<'PY'
import base64
import csv
import hashlib
import importlib.metadata
import pathlib
import re
import sys

req_path = pathlib.Path(sys.argv[1])
pinned = {}
for raw_line in req_path.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#") or line.startswith("--hash="):
        continue
    m = re.match(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", line)
    if not m:
        sys.exit(f"error: unexpected requirement line: {raw_line}")
    name, version = m.group(1), m.group(2)
    pinned[name.lower().replace("_", "-")] = version

checked_files = 0
for dist_name, expected_ver in sorted(pinned.items()):
    try:
        dist = importlib.metadata.distribution(dist_name)
    except importlib.metadata.PackageNotFoundError:
        sys.exit(f"error: pinned package missing from venv: {dist_name}=={expected_ver}")
    if dist.version != expected_ver:
        sys.exit(f"error: version mismatch for {dist_name}: got {dist.version}, expected {expected_ver}")
    record_text = dist.read_text("RECORD")
    if record_text is None:
        sys.exit(f"error: RECORD missing for installed package {dist_name}")
    for row in csv.reader(record_text.splitlines()):
        if not row:
            continue
        rel_path = row[0]
        digest_spec = row[1] if len(row) > 1 else ""
        if not digest_spec:
            continue
        if not digest_spec.startswith("sha256="):
            sys.exit(f"error: non-sha256 RECORD entry in {dist_name}: {rel_path} ({digest_spec})")
        file_path = pathlib.Path(dist.locate_file(rel_path))
        if not file_path.is_file():
            sys.exit(f"error: missing installed file for {dist_name}: {file_path}")
        actual = base64.urlsafe_b64encode(hashlib.sha256(file_path.read_bytes()).digest()).rstrip(b"=").decode("ascii")
        expected = digest_spec.removeprefix("sha256=")
        if actual != expected:
            sys.exit(f"error: SHA-256 mismatch for {file_path}: got {actual}, expected {expected}")
        checked_files += 1

print(f"Verified {len(pinned)} pinned packages and {checked_files} installed wheel files.")
PY

# 4. Run ScanCode smoke check against repo root LICENSE using pinned libmagic.
export TYPECODE_LIBMAGIC_PATH="$LIBMAGIC_DLL"
export TYPECODE_LIBMAGIC_DB_PATH="$LIBMAGIC_DB"

"$VENV/bin/scancode" --version
SMOKE_JSON="$BUILD_TMP/smoke.json"
"$VENV/bin/scancode" \
  --license \
  --license-score 0 \
  --unknown-licenses \
  --processes 0 \
  --quiet \
  --json "$SMOKE_JSON" \
  "$REPO_ROOT/LICENSE"

"$VENV/bin/python" - "$SMOKE_JSON" <<'PY'
import json
import pathlib
import sys

data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
files = data.get("files") or []
if len(files) != 1:
    sys.exit(f"error: expected 1 file in ScanCode output, got {len(files)}")
entry = files[0]
expr = entry.get("detected_license_expression_spdx")
clues = entry.get("license_clues") or []
dets = entry.get("license_detections") or []
if expr != "Apache-2.0":
    sys.exit(f"error: expected Apache-2.0 for root LICENSE, got {expr!r}")
if clues:
    sys.exit(f"error: expected no license_clues for root LICENSE, got {len(clues)}")
if len(dets) != 1:
    sys.exit(f"error: expected 1 license_detection for root LICENSE, got {len(dets)}")
matches = dets[0].get("matches") or []
if not matches or any(float(m.get("score", 0.0)) < 99.0 for m in matches):
    sys.exit(f"error: low score match for root LICENSE: {matches}")
print(f"ScanCode smoke check passed: {expr} (matches={len(matches)})")
PY
