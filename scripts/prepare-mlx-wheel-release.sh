#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single owner of release assembly, verification, provenance, checksums, signing,
# and optional GitHub Release publishing for prebuilt `mlx-0.33.0+quicksilver`
# macOS arm64 wheels (`mlx-v<ver>-qs.<N>` tags).
#
# Calls shared helpers in `scripts/release-lib.sh` (the same owner used by
# `scripts/prepare-qpk-release.sh`) so key pinning, `release.pem` validation,
# `SHA256SUMS` / `SHA256SUMS.sig` signing, and summary tables stay unified.
#
# Usage:
#   scripts/prepare-mlx-wheel-release.sh \
#     --dist <dir> \
#     --tag <mlx-vX.Y.Z-qs.N> \
#     [--pythons 3.11,3.12,3.13] \
#     [--commit <40-hex>] \
#     [--public-pem-file <file>] \
#     [--sign-key-file <file>] \
#     [--expected-key-pin <64-hex>] \
#     [--summary <file>] \
#     [--publish]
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
  [--pythons 3.11,3.12,3.13] \
  [--commit <40-hex>] \
  [--public-pem-file <file>] \
  [--sign-key-file <file>] \
  [--expected-key-pin <64-hex>] \
  [--summary <file>] \
  [--publish]
EOF
  exit 2
}

dist=""
tag=""
pythons_csv="3.11,3.12,3.13"
commit_sha=""
public_pem_file=""
sign_key_file=""
expected_key_pin=""
summary_file=""
do_publish=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dist) dist="${2:-}"; shift 2 ;;
    --tag) tag="${2:-}"; shift 2 ;;
    --pythons) pythons_csv="${2:-}"; shift 2 ;;
    --commit) commit_sha="${2:-}"; shift 2 ;;
    --public-pem-file) public_pem_file="${2:-}"; shift 2 ;;
    --sign-key-file) sign_key_file="${2:-}"; shift 2 ;;
    --expected-key-pin) expected_key_pin="${2:-}"; shift 2 ;;
    --summary) summary_file="${2:-}"; shift 2 ;;
    --publish) do_publish=1; shift ;;
    -h|--help) usage ;;
    *) echo "prepare-mlx-wheel-release: unknown argument: $1" >&2; usage ;;
  esac
done

[[ -n "$dist" && -d "$dist" ]] || { echo "prepare-mlx-wheel-release: missing --dist dir" >&2; usage; }
[[ -n "$tag" ]] || { echo "prepare-mlx-wheel-release: missing --tag" >&2; usage; }

if [[ ! "$tag" =~ ^mlx-v([0-9]+\.[0-9]+\.[0-9]+)-qs\.([1-9][0-9]*)$ ]]; then
  echo "prepare-mlx-wheel-release: invalid tag '$tag' (expected mlx-vX.Y.Z-qs.N)" >&2
  exit 1
fi
mlx_ver="${BASH_REMATCH[1]}"
qs_version="${mlx_ver}+quicksilver"
macos_min="27.2"
plat_tag="macosx_${macos_min//./_}_arm64"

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

pinned="$(qs_release_verify_pinned_key_consistency prepare-mlx-wheel-release "$repo_root")"
if [[ -n "$expected_key_pin" ]]; then
  [[ "$expected_key_pin" =~ ^[0-9a-f]{64}$ ]] || {
    echo "prepare-mlx-wheel-release: invalid --expected-key-pin '$expected_key_pin'" >&2
    exit 1
  }
  pinned="$expected_key_pin"
fi

IFS=',' read -r -a py_versions <<< "$pythons_csv"
[[ "${#py_versions[@]}" -gt 0 ]] || { echo "prepare-mlx-wheel-release: empty --pythons" >&2; exit 2; }

wheels=()
metas=()
own_files=(provenance.json release.pem SHA256SUMS SHA256SUMS.sig)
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

# Verify every wheel's ZIP/PEP 427 RECORD integrity, WHEEL tag, METADATA, and .meta.json receipt.
python3 - "$dist" "$qs_version" "$plat_tag" "$macos_min" "$commit_sha" "${wheels[@]}" <<'PY'
import base64
import hashlib
import json
import pathlib
import sys
import zipfile

dist = pathlib.Path(sys.argv[1])
qs_version, plat_tag, macos_min, commit_sha = sys.argv[2:6]
wheels = sys.argv[6:]

common_stripped_sha = None
common_unstripped_sha = None

for whl_name in wheels:
    whl_path = dist / whl_name
    meta_path = dist / f"{whl_name}.meta.json"
    if not whl_path.is_file() or whl_path.stat().st_size == 0:
        sys.exit(f"prepare-mlx-wheel-release: missing or empty wheel: {whl_path}")
    if not meta_path.is_file():
        sys.exit(f"prepare-mlx-wheel-release: missing receipt: {meta_path}")

    actual_sha = hashlib.sha256(whl_path.read_bytes()).hexdigest()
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
    if meta.get("mlx_version") != qs_version:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} mlx_version mismatch")
    if meta.get("quicksilver_commit") != commit_sha:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} quicksilver_commit mismatch: {meta.get('quicksilver_commit')!r} != {commit_sha!r}")

    s_sha = meta.get("libquicksilver_stripped_sha256", "")
    u_sha = meta.get("libquicksilver_unstripped_sha256", "")
    if len(s_sha) != 64 or len(u_sha) != 64:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} missing stripped/unstripped libquicksilver sha256")
    if common_stripped_sha is None:
        common_stripped_sha, common_unstripped_sha = s_sha, u_sha
    elif s_sha != common_stripped_sha or u_sha != common_unstripped_sha:
        sys.exit(f"prepare-mlx-wheel-release: {meta_path.name} libquicksilver sha256 disagrees across wheels")

    # Verify PEP 427 ZIP structure and every RECORD digest.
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

        # Verify libquicksilver.dylib inside the wheel matches the stripped SHA-256 in the receipt.
        dylib_rel = "mlx/lib/libquicksilver.dylib"
        if dylib_rel not in names:
            sys.exit(f"prepare-mlx-wheel-release: {whl_name} missing {dylib_rel}")
        got_dylib_sha = hashlib.sha256(zf.read(dylib_rel)).hexdigest()
        if got_dylib_sha != s_sha:
            sys.exit(f"prepare-mlx-wheel-release: {whl_name} embedded libquicksilver.dylib sha256 mismatch")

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

print(f"prepare-mlx-wheel-release: verified {len(wheels)} wheel(s) and PEP 427 RECORD digests")
PY

repo_slug="${GITHUB_REPOSITORY:-quicksilver-ai/quicksilver}"
if [[ -n "${GITHUB_SERVER_URL:-}" && -n "${GITHUB_RUN_ID:-}" && -n "${GITHUB_RUN_ATTEMPT:-}" ]]; then
  run_url="$GITHUB_SERVER_URL/$repo_slug/actions/runs/$GITHUB_RUN_ID/attempts/$GITHUB_RUN_ATTEMPT"
else
  run_url="local-dry-run"
fi

# Emit provenance.json combining wheel receipts and build metadata.
python3 - "$dist" "$repo_slug" "$tag" "$commit_sha" "$qs_version" "$macos_min" "$run_url" "${metas[@]}" <<'PY'
import json
import pathlib
import sys

dist = pathlib.Path(sys.argv[1])
repo_slug, tag, commit_sha, qs_version, macos_min, run_url = sys.argv[2:8]
metas = [json.loads((dist / m).read_text(encoding="utf-8")) for m in sys.argv[8:]]

prov = {
    "repository": repo_slug,
    "tag": tag,
    "commit": commit_sha,
    "mlx_version": qs_version,
    "min_os": macos_min,
    "run": run_url,
    "zig": metas[0]["toolchain"]["zig"],
    "libquicksilver_stripped_sha256": metas[0]["libquicksilver_stripped_sha256"],
    "libquicksilver_unstripped_sha256": metas[0]["libquicksilver_unstripped_sha256"],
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

checksum_assets=("${wheels[@]}" "${metas[@]}" provenance.json)
release_assets=("${checksum_assets[@]}")

if [[ -n "$public_pem_file" ]]; then
  qs_release_emit_verified_public_pem prepare-mlx-wheel-release "$public_pem_file" "$dist/release.pem" "$pinned"
  checksum_assets+=(release.pem)
  release_assets+=(release.pem)
elif [[ -e "$dist/release.pem" ]]; then
  echo "prepare-mlx-wheel-release: $dist/release.pem was not made by this script" >&2
  exit 1
fi

qs_release_write_checksums_and_sign \
  prepare-mlx-wheel-release \
  "$dist" \
  "$sign_key_file" \
  "$dist/release.pem" \
  "${checksum_assets[@]}"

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
  # Refuse to overwrite an existing published release.
  if gh release view "$tag" --repo "$repo_slug" --json isDraft --jq '.isDraft' 2>/dev/null | grep -qx 'false'; then
    echo "prepare-mlx-wheel-release: refusing to overwrite published release $tag" >&2
    exit 1
  fi

  notes_file="$(mktemp "${TMPDIR:-/tmp}/mlx-wheel-notes.XXXXXX")"
  verify_dir="$(mktemp -d "${TMPDIR:-/tmp}/mlx-wheel-verify.XXXXXX")"
  trap 'rm -rf "$notes_file" "$verify_dir"' EXIT

  {
    echo "Prebuilt signed \`mlx ${qs_version}\` macOS arm64 (macOS ${macos_min}+) wheels built from \`${repo_slug}@${commit_sha}\`."
    echo ""
    echo "All wheels bundle \`libquicksilver.dylib\` (Zig \`-Dstrip=true\`) and pass \`SHA256SUMS\` / \`SHA256SUMS.sig\` verification against \`release.pem\`."
    echo ""
  } > "$notes_file"
  qs_release_write_summary_table "Assets" "$dist" "$notes_file" "${release_assets[@]}"

  upload_paths=()
  for name in "${release_assets[@]}"; do
    upload_paths+=("$dist/$name")
  done

  if gh release view "$tag" --repo "$repo_slug" >/dev/null 2>&1; then
    gh release upload "$tag" --repo "$repo_slug" --clobber "${upload_paths[@]}"
  else
    gh release create "$tag" \
      --repo "$repo_slug" \
      --draft \
      --target "$commit_sha" \
      --title "Quicksilver MLX ${qs_version} (${tag})" \
      --notes-file "$notes_file" \
      "${upload_paths[@]}"
  fi

  # Re-download every uploaded asset and verify SHA-256 byte-for-byte before publishing.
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
