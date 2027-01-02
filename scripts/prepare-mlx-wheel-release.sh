#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single owner of release assembly, verification, provenance, and optional
# GitHub Release publishing for prebuilt `mlx-0.33.0+quicksilver.<N>` macOS
# arm64 wheels (`mlx-v<ver>-qs.<N>` tags).
#
# Delegates:
# - summary tables to `scripts/release-lib.sh` (shared with `scripts/prepare-qpk-release.sh`);
# - `SHA256SUMS` formatting and OpenSSL PEM `SHA256SUMS.sig` signing/verification
#   to `qpk-release-sums` (the single Zig owner `packages/quickpack/src/release_sums.zig`).
#
# The wheels are signed with an OpenSSL key of their own, pinned in
# `scripts/mlx-wheel-release-key.sha256`. qpk does not trust that key.
#
# Usage:
#   scripts/prepare-mlx-wheel-release.sh \
#     --dist <dir> \
#     --tag <mlx-vX.Y.Z-qs.N> \
#     --omlx-receipt <file> \
#     [--sums-tool <qpk-release-sums>] \
#     [--repo-root <dir>] \
#     [--pythons 3.11,3.12,3.13] \
#     [--commit <40-hex>] \
#     [--expected-build-run-id <github-actions-run-id>] \
#     [--public-pem-file <file>] \
#     [--sign-key-file <file>] \
#     [--summary <file>] \
#     [--verify-only] \
#     [--publish]
#
#   scripts/prepare-mlx-wheel-release.sh \
#     --extract-tag-receipt <mlx-vX.Y.Z-qs.N> \
#     --out-receipt <file> \
#     [--repo-root <dir>]
set -euo pipefail

script_dir="$(cd "$(dirname "$0")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
# shellcheck source=scripts/release-lib.sh
source "$script_dir/release-lib.sh"

usage() {
  cat >&2 <<'EOF'
usage: scripts/prepare-mlx-wheel-release.sh \
  --dist <dir> \
  --tag <mlx-vX.Y.Z-qs.N> \
  --omlx-receipt <file> \
  [--sums-tool <qpk-release-sums>] \
  [--repo-root <dir>] \
  [--pythons 3.11,3.12,3.13] \
  [--commit <40-hex>] \
  [--expected-build-run-id <github-actions-run-id>] \
  [--public-pem-file <file>] \
  [--sign-key-file <file>] \
  [--summary <file>] \
  [--verify-only] \
  [--publish]

   or: scripts/prepare-mlx-wheel-release.sh \
  --extract-tag-receipt <mlx-vX.Y.Z-qs.N> \
  --out-receipt <file> \
  [--repo-root <dir>]
EOF
  exit 2
}

dist=""
tag=""
omlx_receipt=""
extract_tag_receipt=""
out_receipt=""
expected_build_run_id=""
sums_tool=""
pythons_csv="3.11,3.12,3.13"
commit_sha=""
public_pem_file=""
sign_key_file=""
summary_file=""
verify_only=0
do_publish=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dist) dist="${2:-}"; shift 2 ;;
    --tag) tag="${2:-}"; shift 2 ;;
    --omlx-receipt) omlx_receipt="${2:-}"; shift 2 ;;
    --extract-tag-receipt) extract_tag_receipt="${2:-}"; shift 2 ;;
    --out-receipt) out_receipt="${2:-}"; shift 2 ;;
    --expected-build-run-id) expected_build_run_id="${2:-}"; shift 2 ;;
    --sums-tool) sums_tool="${2:-}"; shift 2 ;;
    --repo-root) repo_root="${2:-}"; shift 2 ;;
    --pythons) pythons_csv="${2:-}"; shift 2 ;;
    --commit) commit_sha="${2:-}"; shift 2 ;;
    --public-pem-file) public_pem_file="${2:-}"; shift 2 ;;
    --sign-key-file) sign_key_file="${2:-}"; shift 2 ;;
    --summary) summary_file="${2:-}"; shift 2 ;;
    --verify-only) verify_only=1; shift ;;
    --publish) do_publish=1; shift ;;
    -h|--help) usage ;;
    *) echo "prepare-mlx-wheel-release: unknown argument: $1" >&2; usage ;;
  esac
done

if [[ -n "$extract_tag_receipt" ]]; then
  [[ -n "$out_receipt" ]] || { echo "prepare-mlx-wheel-release: --extract-tag-receipt requires --out-receipt" >&2; usage; }
  tag_type="$(git -C "$repo_root" cat-file -t "refs/tags/$extract_tag_receipt" 2>/dev/null || true)"
  if [[ "$tag_type" != "tag" ]]; then
    echo "prepare-mlx-wheel-release: refs/tags/$extract_tag_receipt must be an annotated tag (got '${tag_type:-missing}')" >&2
    exit 1
  fi
  tag_body="$(git -C "$repo_root" for-each-ref --format='%(contents)' "refs/tags/$extract_tag_receipt")"
  mkdir -p "$(dirname "$out_receipt")"
  TAG_BODY="$tag_body" python3 - "$out_receipt" <<'PY'
import json, os, pathlib, sys

out_path = pathlib.Path(sys.argv[1])
text = os.environ["TAG_BODY"]
begin = "---BEGIN OMLX-SUITE-RECEIPT---"
end = "---END OMLX-SUITE-RECEIPT---"
i = text.find(begin)
j = text.find(end, i + len(begin)) if i >= 0 else -1
if i < 0 or j < 0:
    sys.exit("prepare-mlx-wheel-release: annotated tag missing ---BEGIN OMLX-SUITE-RECEIPT--- / ---END OMLX-SUITE-RECEIPT--- block")
raw_json = text[i + len(begin) : j].strip()
try:
    obj = json.loads(raw_json)
except json.JSONDecodeError as exc:
    sys.exit(f"prepare-mlx-wheel-release: malformed receipt JSON in annotated tag: {exc}")
if not isinstance(obj, dict):
    sys.exit("prepare-mlx-wheel-release: receipt in annotated tag must be a JSON object")
out_path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
PY
  exit 0
fi

if [[ -n "$expected_build_run_id" && ! "$expected_build_run_id" =~ ^[1-9][0-9]*$ ]]; then
  echo "prepare-mlx-wheel-release: invalid --expected-build-run-id '$expected_build_run_id'" >&2
  exit 2
fi

[[ -n "$dist" && -d "$dist" ]] || { echo "prepare-mlx-wheel-release: missing --dist dir" >&2; usage; }
[[ -n "$tag" ]] || { echo "prepare-mlx-wheel-release: missing --tag" >&2; usage; }
[[ -n "$omlx_receipt" && -f "$omlx_receipt" ]] || {
  echo "prepare-mlx-wheel-release: missing required --omlx-receipt file: '${omlx_receipt:-unset}'" >&2
  exit 1
}

if [[ "$verify_only" -eq 1 && "$do_publish" -eq 1 ]]; then
  echo "prepare-mlx-wheel-release: --verify-only cannot be combined with --publish" >&2
  exit 2
fi

if [[ ! "$tag" =~ ^mlx-v([0-9]+\.[0-9]+\.[0-9]+)-qs\.([1-9][0-9]*)$ ]]; then
  echo "prepare-mlx-wheel-release: invalid tag '$tag' (expected mlx-vX.Y.Z-qs.N)" >&2
  exit 1
fi
mlx_ver="${BASH_REMATCH[1]}"
qs_build="${BASH_REMATCH[2]}"
qs_version="${mlx_ver}+quicksilver.${qs_build}"
# shellcheck source=scripts/package-lib.sh
source "$script_dir/package-lib.sh"
macos_min="$(qs_pkg_min_macos prepare-mlx-wheel-release "$script_dir/..")"
plat_tag="macosx_27_0_arm64"

if [[ -z "$commit_sha" ]]; then
  commit_sha="$(git -C "$repo_root" rev-parse HEAD)"
fi
[[ "$commit_sha" =~ ^[0-9a-f]{40}$ ]] || {
  echo "prepare-mlx-wheel-release: invalid commit SHA '$commit_sha'" >&2
  exit 1
}

if [[ "$do_publish" -eq 1 && ( -z "$public_pem_file" || -z "$sign_key_file" ) ]]; then
  echo "prepare-mlx-wheel-release: --publish requires --public-pem-file and --sign-key-file" >&2
  exit 1
fi

if [[ "$verify_only" -eq 0 ]]; then
  if [[ -z "$sums_tool" ]]; then
    sums_tool="$repo_root/zig-out/bin/qpk-release-sums"
  fi
  [[ -x "$sums_tool" ]] || {
    echo "prepare-mlx-wheel-release: missing executable --sums-tool (build with 'zig build qpk-release-sums'): $sums_tool" >&2
    exit 1
  }
fi

pinned=$(tr -d '[:space:]' < "$repo_root/scripts/mlx-wheel-release-key.sha256")
[[ "$pinned" =~ ^[0-9a-f]{64}$ ]] || {
  echo "prepare-mlx-wheel-release: invalid fingerprint in scripts/mlx-wheel-release-key.sha256: '$pinned'" >&2
  exit 1
}
grep -Fq "$pinned" "$repo_root/docs/QUICKPACK-SUPPORT.md" || {
  echo "prepare-mlx-wheel-release: docs/QUICKPACK-SUPPORT.md does not name the pinned key ($pinned)" >&2
  exit 1
}

IFS=',' read -r -a py_versions <<< "$pythons_csv"
[[ "${#py_versions[@]}" -gt 0 ]] || { echo "prepare-mlx-wheel-release: empty --pythons" >&2; exit 2; }

wheels=()
metas=()
own_files=(provenance.json omlx-suite-receipt.json release.pem SHA256SUMS SHA256SUMS.sig)
for pv in "${py_versions[@]}"; do
  case "$pv" in
    3.11|3.12|3.13) ;;
    *) echo "prepare-mlx-wheel-release: unsupported Python version '$pv'" >&2; exit 2 ;;
  esac
  cp_tag="cp${pv//./}"
  whl="mlx-${qs_version}-${cp_tag}-${cp_tag}-${plat_tag}.whl"
  wheels+=("$whl")
  metas+=("${whl}.meta.json")
  own_files+=("$whl" "${whl}.meta.json" "${whl}.sha256")
done

# Check explicitly for wheel version/build-number mismatch against the tag before stray-file checks.
for path in "$dist"/mlx-*.whl; do
  [[ -e "$path" ]] || continue
  name="${path##*/}"
  if [[ "$name" != mlx-"${qs_version}"-* ]]; then
    echo "prepare-mlx-wheel-release: wheel '$name' version/build number disagrees with tag '$tag' (expected mlx-${qs_version}-...)" >&2
    exit 1
  fi
done

# Fail closed on any stray file in dist.
for path in "$dist"/*; do
  [[ -e "$path" ]] || continue
  name="${path##*/}"
  case " ${own_files[*]} " in
    *" $name "*) continue ;;
    *)
      echo "prepare-mlx-wheel-release: stray file '$name' does not belong in wheel release $tag" >&2
      exit 1
      ;;
  esac
done

# Verify every wheel's ZIP/PEP 427 RECORD integrity, WHEEL tag, METADATA, .meta.json receipt,
# macOS guard, optional .whl.sha256 sidecar, and the mandatory omlx-suite-receipt.json.
python3 - "$dist" "$repo_root" "$qs_version" "$qs_build" "$plat_tag" "$macos_min" "$commit_sha" "$omlx_receipt" "$expected_build_run_id" "${wheels[@]}" <<'PY'
import base64
import hashlib
import json
import pathlib
import re
import sys
import zipfile

dist = pathlib.Path(sys.argv[1])
repo_root = pathlib.Path(sys.argv[2])
qs_version, qs_build_s, plat_tag, macos_min, commit_sha, receipt_arg, expected_run_id_s = sys.argv[3:10]
qs_build = int(qs_build_s)
wheels = sys.argv[10:]
min_maj, min_mino = (int(x) for x in macos_min.split("."))

common_stripped_sha = None
common_unstripped_sha = None
wheel_shas: dict[str, str] = {}

for whl_name in wheels:
    whl_path = dist / whl_name
    meta_path = dist / f"{whl_name}.meta.json"
    if not whl_path.is_file() or whl_path.stat().st_size == 0:
        sys.exit(f"prepare-mlx-wheel-release: missing or empty wheel: {whl_path}")
    if not meta_path.is_file():
        sys.exit(f"prepare-mlx-wheel-release: missing receipt: {meta_path}")

    actual_sha = hashlib.sha256(whl_path.read_bytes()).hexdigest()
    wheel_shas[whl_name] = actual_sha

    sidecar = dist / f"{whl_name}.sha256"
    if sidecar.is_file():
        sc_tokens = sidecar.read_text(encoding="utf-8").strip().split()
        if len(sc_tokens) != 2 or sc_tokens[0] != actual_sha or sc_tokens[1] != whl_name:
            sys.exit(f"prepare-mlx-wheel-release: {sidecar.name} does not match {whl_name}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("name") != whl_name:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} name mismatch: {meta.get('name')!r}")
    if meta.get("sha256") != actual_sha:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} sha256 mismatch")
    if meta.get("size_bytes") != whl_path.stat().st_size:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} size_bytes mismatch")
    if meta.get("os") != "macos" or meta.get("arch") != "arm64":
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} invalid os/arch")
    if meta.get("min_os") != macos_min or meta.get("platform_tag") != plat_tag:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} min_os/platform_tag mismatch")
    if meta.get("mlx_version") != qs_version or meta.get("qs_build") != qs_build:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} mlx_version/qs_build mismatch")
    if meta.get("quicksilver_commit") != commit_sha:
        sys.exit(
            f"prepare-mlx-wheel-release: {meta_path.name} quicksilver_commit mismatch: "
            f"{meta.get('quicksilver_commit')!r} != {commit_sha!r}"
        )

    s_sha = meta.get("libquicksilver_stripped_sha256", "")
    u_sha = meta.get("libquicksilver_unstripped_sha256", "")
    if len(s_sha) != 64 or len(u_sha) != 64:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} missing stripped/unstripped libquicksilver sha256")
    if common_stripped_sha is None:
        common_stripped_sha, common_unstripped_sha = s_sha, u_sha
    elif s_sha != common_stripped_sha or u_sha != common_unstripped_sha:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} libquicksilver sha256 disagrees across wheels")

    dist_info = f"mlx-{qs_version}.dist-info"
    record_rel = f"{dist_info}/RECORD"
    with zipfile.ZipFile(whl_path, "r") as zf:
        names = zf.namelist()
        if record_rel not in names:
            sys.exit(f"prepare-mlx-wheel-release: {whl_name} missing {record_rel}")
        wheel_txt = zf.read(f"{dist_info}/WHEEL").decode("utf-8")
        want_tag_line = f"Tag: {meta['python']}-{meta['python']}-{plat_tag}"
        if want_tag_line not in wheel_txt.splitlines():
            sys.exit(f"prepare-mlx-wheel-release: {whl_name} WHEEL missing {want_tag_line!r}")
        meta_txt = zf.read(f"{dist_info}/METADATA").decode("utf-8")
        if f"Version: {qs_version}" not in meta_txt.splitlines():
            sys.exit(f"prepare-mlx-wheel-release: {whl_name} METADATA version mismatch")
        if commit_sha not in meta_txt:
            sys.exit(f"prepare-mlx-wheel-release: {whl_name} METADATA missing quicksilver commit {commit_sha}")

        dylib_rel = "mlx/lib/libquicksilver.dylib"
        if dylib_rel not in names:
            sys.exit(f"prepare-mlx-wheel-release: {whl_name} missing {dylib_rel}")
        if hashlib.sha256(zf.read(dylib_rel)).hexdigest() != s_sha:
            sys.exit(f"prepare-mlx-wheel-release: {whl_name} embedded libquicksilver.dylib sha256 mismatch")

        init_rel = "mlx/__init__.py"
        if init_rel not in names:
            sys.exit(f"prepare-mlx-wheel-release: {whl_name} missing {init_rel} macOS minimum guard")
        init_txt = zf.read(init_rel).decode("utf-8")
        want_guard = f"_MIN_MACOS = ({min_maj}, {min_mino})"
        if want_guard not in init_txt or "_check_macos_min()" not in init_txt:
            sys.exit(
                f"prepare-mlx-wheel-release: {whl_name} {init_rel} missing macOS guard ({want_guard})"
            )

        rec_rows = {}
        for line in zf.read(record_rel).decode("utf-8").splitlines():
            parts = line.split(",")
            if len(parts) != 3:
                sys.exit(f"prepare-mlx-wheel-release: {whl_name} malformed RECORD row: {line!r}")
            rec_rows[parts[0]] = (parts[1], parts[2])
        if set(rec_rows.keys()) != set(names):
            sys.exit(f"prepare-mlx-wheel-release: {whl_name} RECORD file set disagrees with archive")
        for member in names:
            if member == record_rel:
                continue
            digest_col, size_col = rec_rows[member]
            if not digest_col.startswith("sha256="):
                sys.exit(f"prepare-mlx-wheel-release: {whl_name} RECORD entry missing sha256 for {member}")
            data = zf.read(member)
            want_b64 = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            if digest_col != f"sha256={want_b64}" or size_col != str(len(data)):
                sys.exit(f"prepare-mlx-wheel-release: {whl_name} RECORD digest/size mismatch for {member}")

# Verify the mandatory GPU oMLX compatibility suite receipt matches this commit and ALL built wheels.
receipt_path = pathlib.Path(receipt_arg)
try:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as exc:
    sys.exit(f"prepare-mlx-wheel-release: invalid omlx suite receipt {receipt_path}: {exc}")
if not isinstance(receipt, dict):
    sys.exit("prepare-mlx-wheel-release: omlx suite receipt must be a JSON object")
if receipt.get("verified") is not True:
    sys.exit(f"prepare-mlx-wheel-release: omlx suite receipt is not verified (verified={receipt.get('verified')!r})")
if receipt.get("suite") != "omlx" or receipt.get("result") != "PASS":
    sys.exit(f"prepare-mlx-wheel-release: omlx suite receipt did not PASS: {receipt!r}")
if receipt.get("empty_home_install") != "PASS" or receipt.get("selfcheck") != "PASS":
    sys.exit(
        "prepare-mlx-wheel-release: omlx suite receipt missing empty_home_install/selfcheck PASS "
        f"(empty_home_install={receipt.get('empty_home_install')!r}, selfcheck={receipt.get('selfcheck')!r})"
    )
if expected_run_id_s:
    want_run_id = int(expected_run_id_s)
    got_run_id = receipt.get("build_run_id")
    if isinstance(got_run_id, bool) or got_run_id != want_run_id:
        sys.exit(
            f"prepare-mlx-wheel-release: omlx suite receipt build_run_id {got_run_id!r} "
            f"disagrees with expected {want_run_id}"
        )
if receipt.get("quicksilver_commit") != commit_sha:
    sys.exit(
        f"prepare-mlx-wheel-release: omlx suite receipt commit {receipt.get('quicksilver_commit')!r} "
        f"disagrees with release commit {commit_sha!r}"
    )
if receipt.get("mlx_version") != qs_version:
    sys.exit(
        f"prepare-mlx-wheel-release: omlx suite receipt mlx_version {receipt.get('mlx_version')!r} "
        f"disagrees with {qs_version!r}"
    )
rec_whl = receipt.get("wheel_name")
rec_sha = receipt.get("wheel_sha256")
if rec_whl not in wheel_shas or wheel_shas[rec_whl] != rec_sha:
    sys.exit(
        f"prepare-mlx-wheel-release: omlx suite receipt wheel ({rec_whl}, {rec_sha}) "
        f"does not match any verified wheel in {dist}"
    )
omlx_commit = receipt.get("omlx_commit", "")
if not isinstance(omlx_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", omlx_commit):
    sys.exit(f"prepare-mlx-wheel-release: omlx suite receipt missing valid 40-hex omlx_commit: {omlx_commit!r}")
for sha_field, cnt_field, tsv_rel in (
    ("skip_tsv_sha256", "skip_count", "scripts/abi/compat-suites/omlx-skip.tsv"),
    ("expected_failures_tsv_sha256", "expected_failure_count", "scripts/abi/compat-suites/omlx-expected-failures.tsv"),
):
    tsv_sha = receipt.get(sha_field, "")
    tsv_cnt = receipt.get(cnt_field)
    if not isinstance(tsv_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", tsv_sha):
        sys.exit(f"prepare-mlx-wheel-release: omlx suite receipt missing valid {sha_field}: {tsv_sha!r}")
    if not isinstance(tsv_cnt, int) or isinstance(tsv_cnt, bool) or tsv_cnt < 0:
        sys.exit(f"prepare-mlx-wheel-release: omlx suite receipt missing valid {cnt_field}: {tsv_cnt!r}")
    repo_tsv = repo_root / tsv_rel
    if repo_tsv.is_file():
        want_tsv_sha = hashlib.sha256(repo_tsv.read_bytes()).hexdigest()
        if tsv_sha != want_tsv_sha:
            sys.exit(
                f"prepare-mlx-wheel-release: omlx suite receipt {sha_field} ({tsv_sha}) "
                f"disagrees with {tsv_rel} ({want_tsv_sha})"
            )
if not isinstance(receipt.get("pytest_summary"), str) or not receipt["pytest_summary"].strip():
    sys.exit("prepare-mlx-wheel-release: omlx suite receipt missing non-empty pytest_summary")

# Verify per-ABI MLX parity + oMLX model-loading coverage for every additional wheel ABI (e.g. cp311, cp313).
extra_expected_whls = {w: s for w, s in wheel_shas.items() if w != rec_whl}
if extra_expected_whls:
    extra_list = receipt.get("extra_wheels")
    if not isinstance(extra_list, list):
        sys.exit(
            "prepare-mlx-wheel-release: omlx suite receipt missing required 'extra_wheels' entries "
            f"for {sorted(extra_expected_whls)}"
        )
    seen_extra: set[str] = set()
    for entry in extra_list:
        if not isinstance(entry, dict):
            sys.exit(f"prepare-mlx-wheel-release: invalid extra_wheels entry: {entry!r}")
        ewhl = entry.get("wheel_name")
        esha = entry.get("wheel_sha256")
        epy = entry.get("python")
        if ewhl not in extra_expected_whls or extra_expected_whls[ewhl] != esha:
            sys.exit(
                f"prepare-mlx-wheel-release: extra_wheels entry ({ewhl}, {esha}) "
                f"does not match any remaining verified wheel in {dist}"
            )
        if ewhl in seen_extra:
            sys.exit(f"prepare-mlx-wheel-release: duplicate extra_wheels entry for {ewhl}")
        seen_extra.add(ewhl)
        if entry.get("mlx_version") != qs_version:
            sys.exit(
                f"prepare-mlx-wheel-release: extra_wheels[{epy}] mlx_version "
                f"{entry.get('mlx_version')!r} != {qs_version!r}"
            )
        if entry.get("empty_home_install") != "PASS" or entry.get("selfcheck") != "PASS":
            sys.exit(
                f"prepare-mlx-wheel-release: extra_wheels[{epy}] missing empty_home_install/selfcheck PASS "
                f"(empty_home_install={entry.get('empty_home_install')!r}, selfcheck={entry.get('selfcheck')!r})"
            )
        ms = entry.get("mlx_suite")
        if not isinstance(ms, dict) or ms.get("result") != "PASS":
            sys.exit(f"prepare-mlx-wheel-release: extra_wheels[{epy}] mlx_suite did not PASS: {ms!r}")
        for sha_field, cnt_field, tsv_rel in (
            ("skip_tsv_sha256", "skip_count", "scripts/abi/compat-suites/mlx-skip.tsv"),
            ("expected_failures_tsv_sha256", "expected_failure_count", "scripts/abi/compat-suites/mlx-expected-failures.tsv"),
        ):
            tsv_sha = ms.get(sha_field, "")
            tsv_cnt = ms.get(cnt_field)
            if not isinstance(tsv_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", tsv_sha):
                sys.exit(f"prepare-mlx-wheel-release: extra_wheels[{epy}] mlx_suite invalid {sha_field}: {tsv_sha!r}")
            if not isinstance(tsv_cnt, int) or isinstance(tsv_cnt, bool) or tsv_cnt < 0:
                sys.exit(f"prepare-mlx-wheel-release: extra_wheels[{epy}] mlx_suite invalid {cnt_field}: {tsv_cnt!r}")
            repo_tsv = repo_root / tsv_rel
            if repo_tsv.is_file():
                want_tsv_sha = hashlib.sha256(repo_tsv.read_bytes()).hexdigest()
                if tsv_sha != want_tsv_sha:
                    sys.exit(
                        f"prepare-mlx-wheel-release: extra_wheels[{epy}] {sha_field} ({tsv_sha}) "
                        f"disagrees with {tsv_rel} ({want_tsv_sha})"
                    )
        oml = entry.get("omlx_model_loading")
        if not isinstance(oml, dict) or oml.get("result") != "PASS":
            sys.exit(f"prepare-mlx-wheel-release: extra_wheels[{epy}] omlx_model_loading did not PASS: {oml!r}")
        if not isinstance(oml.get("pytest_summary"), str) or not oml["pytest_summary"].strip():
            sys.exit(f"prepare-mlx-wheel-release: extra_wheels[{epy}] missing non-empty pytest_summary")
    missing_extra = sorted(set(extra_expected_whls) - seen_extra)
    if missing_extra:
        sys.exit(
            f"prepare-mlx-wheel-release: omlx suite receipt missing extra_wheels coverage for {missing_extra}"
        )

print(f"prepare-mlx-wheel-release: verified {len(wheels)} wheel(s), PEP 427 RECORD digests, and multi-ABI suite receipt")
PY

if [[ -n "$public_pem_file" ]]; then
  [[ -s "$public_pem_file" ]] || { echo "prepare-mlx-wheel-release: missing or empty public PEM file: $public_pem_file" >&2; exit 1; }
  openssl pkey -pubin -in "$public_pem_file" -outform PEM -out "$dist/release.pem"
  actual=$(openssl pkey -pubin -in "$dist/release.pem" -outform DER | qs_release_sha256_stdin)
  if [[ "$actual" != "$pinned" ]]; then
    echo "::error::QPK_RELEASE_PUBLIC_PEM fingerprint ($actual) disagrees with pinned key ($pinned)" >&2
    exit 1
  fi
elif [[ -e "$dist/release.pem" ]]; then
  echo "prepare-mlx-wheel-release: $dist/release.pem was not made by this script" >&2
  exit 1
fi

if [[ "$verify_only" -eq 1 ]]; then
  echo "prepare-mlx-wheel-release: --verify-only PASS for $tag (commit ${commit_sha:0:12})"
  exit 0
fi

# Ensure omlx-suite-receipt.json lives inside dist for inclusion in SHA256SUMS and release assets.
if [[ "$(cd "$(dirname "$omlx_receipt")" && pwd -P)/$(basename "$omlx_receipt")" != "$(cd "$dist" && pwd -P)/omlx-suite-receipt.json" ]]; then
  cp "$omlx_receipt" "$dist/omlx-suite-receipt.json"
fi

repo_slug="${GITHUB_REPOSITORY:-quicksilver-ai/quicksilver}"
if [[ -n "${GITHUB_SERVER_URL:-}" && -n "${GITHUB_RUN_ID:-}" && -n "${GITHUB_RUN_ATTEMPT:-}" ]]; then
  run_url="$GITHUB_SERVER_URL/$repo_slug/actions/runs/$GITHUB_RUN_ID/attempts/$GITHUB_RUN_ATTEMPT"
else
  run_url="local-dry-run"
fi

python3 - "$dist" "$repo_slug" "$tag" "$commit_sha" "$qs_version" "$qs_build" "$macos_min" "$plat_tag" "$run_url" "${metas[@]}" <<'PY'
import json
import pathlib
import sys

dist = pathlib.Path(sys.argv[1])
repo_slug, tag, commit_sha, qs_version, qs_build_s, macos_min, plat_tag, run_url = sys.argv[2:10]
metas = [json.loads((dist / m).read_text(encoding="utf-8")) for m in sys.argv[10:]]
omlx_rec = json.loads((dist / "omlx-suite-receipt.json").read_text(encoding="utf-8"))

prov = {
    "repository": repo_slug,
    "tag": tag,
    "commit": commit_sha,
    "mlx_version": qs_version,
    "qs_build": int(qs_build_s),
    "min_os": macos_min,
    "platform_tag": plat_tag,
    "run": run_url,
    "zig": metas[0]["toolchain"]["zig"],
    "verification_status": "verified",
    "libquicksilver_stripped_sha256": metas[0]["libquicksilver_stripped_sha256"],
    "libquicksilver_unstripped_sha256": metas[0]["libquicksilver_unstripped_sha256"],
    "omlx_suite": omlx_rec,
    "verification_scope": {
        "omlx_full_suite_python": omlx_rec["python"],
        "mlx_parity_and_model_loading_pythons": sorted(
            e["python"] for e in omlx_rec.get("extra_wheels", [])
        ),
        "empty_home_and_selfcheck_pythons": sorted(
            [omlx_rec["python"], *(e["python"] for e in omlx_rec.get("extra_wheels", []))]
        ),
    },
    "wheels": [
        {
            "name": m["name"],
            "python": m["python"],
            "platform_tag": m["platform_tag"],
            "sha256": m["sha256"],
            "size_bytes": m["size_bytes"],
        }
        for m in metas
    ],
}
(dist / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
PY

checksum_assets=("${wheels[@]}" "${metas[@]}" omlx-suite-receipt.json provenance.json)
release_assets=("${checksum_assets[@]}")
if [[ -n "$public_pem_file" ]]; then
  checksum_assets+=(release.pem)
  release_assets+=(release.pem)
fi

# Call the ONE single owner (`packages/quickpack/src/release_sums.zig`) for SHA256SUMS and SHA256SUMS.sig.
sums_args=(--dir "$dist")
if [[ -n "$sign_key_file" ]]; then
  sums_args+=(--sign-key "$sign_key_file" --release-pem "$dist/release.pem")
fi
"$sums_tool" "${sums_args[@]}" "${checksum_assets[@]}"

release_assets+=(SHA256SUMS)
if [[ -n "$sign_key_file" ]]; then
  release_assets+=(SHA256SUMS.sig)
fi

if [[ -n "$summary_file" ]]; then
  qs_release_write_summary_table \
    "Release assembly of mlx wheels ($tag @ \`${commit_sha:0:12}\`)" \
    "$dist" \
    "$summary_file" \
    "${release_assets[@]}"
fi

if [[ "$do_publish" -eq 1 ]]; then
  # Refuse ANY existing GitHub Release (draft OR published) and fail closed on any gh error other than not-found.
  view_err="$(mktemp "${TMPDIR:-/tmp}/mlx-wheel-gh-view.XXXXXX")"
  list_json="$(mktemp "${TMPDIR:-/tmp}/mlx-wheel-gh-list.XXXXXX")"
  notes_file="$(mktemp "${TMPDIR:-/tmp}/mlx-wheel-notes.XXXXXX")"
  verify_dir="$(mktemp -d "${TMPDIR:-/tmp}/mlx-wheel-verify.XXXXXX")"
  trap 'rm -rf "$view_err" "$list_json" "$notes_file" "$verify_dir"' EXIT

  if gh release view "$tag" --repo "$repo_slug" >/dev/null 2>"$view_err"; then
    echo "prepare-mlx-wheel-release: refusing to overwrite existing release or draft for $tag; delete the stale draft explicitly first" >&2
    exit 1
  fi
  view_msg="$(cat "$view_err")"
  if ! grep -qi 'release not found' <<<"$view_msg"; then
    echo "prepare-mlx-wheel-release: failed to query existing release state for $tag: $view_msg" >&2
    exit 1
  fi

  if ! gh release list --repo "$repo_slug" --limit 200 --json tagName,isDraft >"$list_json" 2>"$view_err"; then
    echo "prepare-mlx-wheel-release: failed to list releases for $repo_slug: $(cat "$view_err")" >&2
    exit 1
  fi
  python3 - "$list_json" "$tag" <<'PY'
import json, pathlib, sys
releases = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
want_tag = sys.argv[2]
for rel in releases:
    if rel.get("tagName") == want_tag:
        kind = "draft" if rel.get("isDraft") else "release"
        sys.exit(
            f"prepare-mlx-wheel-release: refusing to overwrite existing {kind} for {want_tag} "
            f"(found in release list); delete the stale draft explicitly first"
        )
PY

  {
    echo "Prebuilt signed \`mlx ${qs_version}\` macOS arm64 (macOS ${macos_min}+, wheel tag \`${plat_tag}\`) wheels built from \`${repo_slug}@${commit_sha}\`."
    echo ""
    echo "All wheels bundle the same \`libquicksilver.dylib\` (Zig \`-Dstrip=true\`) and passed \`bindings/mlx/tests/smoke_test.py selfcheck\`. The \`cp312\` wheel passed the full oMLX compatibility suite, and \`cp311\`/\`cp313\` passed the full MLX Python parity suite plus oMLX model-loading tests (\`omlx-suite-receipt.json\`). Verify all assets via \`SHA256SUMS\` / \`SHA256SUMS.sig\` against \`release.pem\`."
    echo ""
  } > "$notes_file"
  qs_release_write_summary_table "Assets" "$dist" "$notes_file" "${release_assets[@]}"

  upload_paths=()
  for name in "${release_assets[@]}"; do
    upload_paths+=("$dist/$name")
  done

  gh release create "$tag" \
    --repo "$repo_slug" \
    --draft \
    --target "$commit_sha" \
    --title "Quicksilver MLX ${qs_version} (${tag})" \
    --notes-file "$notes_file" \
    "${upload_paths[@]}"

  # Re-download every uploaded asset and verify SHA-256 byte-for-byte before flipping public.
  gh release download "$tag" --repo "$repo_slug" --dir "$verify_dir" --clobber
  for name in "${release_assets[@]}"; do
    want_sha="$(qs_release_sha256_file "$dist/$name")"
    got_sha="$(qs_release_sha256_file "$verify_dir/$name")"
    if [[ "$want_sha" != "$got_sha" ]]; then
      echo "prepare-mlx-wheel-release: re-downloaded $name sha256 mismatch ($got_sha != $want_sha); leaving release as draft" >&2
      exit 1
    fi
  done

  gh release edit "$tag" --repo "$repo_slug" --draft=false
  echo "prepare-mlx-wheel-release: published $tag (${#release_assets[@]} verified assets)"
else
  echo "prepare-mlx-wheel-release: verified $tag (${#release_assets[@]} assets, commit ${commit_sha:0:12})"
fi
