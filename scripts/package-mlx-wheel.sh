#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Build, verify, and pack deterministic PEP 427 macOS arm64 wheels for the
# Quicksilver `mlx` Python package (`mlx-0.33.0+quicksilver.<N>-cp3{11,12,13}-cp3{11,12,13}-macosx_27_0_arm64.whl`),
# alongside `.sha256` sidecars, `.meta.json` build receipts, and the matching
# `libquicksilver-unstripped.dylib`.
#
# PEP 425 / packaging.tags uses `macosx_27_0_arm64` for macOS 27.x wheels; the
# exact macOS 27.2 minimum is enforced both in Mach-O `LC_BUILD_VERSION minos`
# (`aarch64-macos.27.2` / `-mmacosx-version-min=27.2`) and in `mlx/__init__.py`
# before native libraries are loaded.
#
# Usage:
#   scripts/package-mlx-wheel.sh \
#     [--out-dir <dir>] \
#     [--pythons 3.11,3.12,3.13] \
#     [--qs-build <N>] \
#     [--lib-unstripped <path>] \
#     [--lib-stripped <path>] \
#     [--mlx-c <dir>] \
#     [--quicksilver-commit <sha>] \
#     [--skip-selfcheck] \
#     [--offline]
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
# shellcheck source=scripts/package-lib.sh
source "$repo_root/scripts/package-lib.sh"

zig="${ZIG:-zig}"
out_dir="$repo_root/zig-out/packages/mlx-wheels"
pythons_csv="3.11,3.12,3.13"
qs_build="1"
lib_unstripped=""
lib_stripped=""
mlx_c_dir=""
qs_commit=""
skip_selfcheck=0
offline=0

usage() {
  cat >&2 <<'EOF'
usage: scripts/package-mlx-wheel.sh \
  [--out-dir <dir>] \
  [--pythons 3.11,3.12,3.13] \
  [--qs-build <N>] \
  [--lib-unstripped <path>] \
  [--lib-stripped <path>] \
  [--mlx-c <dir>] \
  [--quicksilver-commit <sha>] \
  [--skip-selfcheck] \
  [--offline]
EOF
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) [[ $# -ge 2 && -n "$2" ]] || usage; out_dir="$2"; shift 2 ;;
    --pythons) [[ $# -ge 2 && -n "$2" ]] || usage; pythons_csv="$2"; shift 2 ;;
    --qs-build) [[ $# -ge 2 && -n "$2" ]] || usage; qs_build="$2"; shift 2 ;;
    --lib-unstripped) [[ $# -ge 2 && -n "$2" ]] || usage; lib_unstripped="$2"; shift 2 ;;
    --lib-stripped) [[ $# -ge 2 && -n "$2" ]] || usage; lib_stripped="$2"; shift 2 ;;
    --mlx-c) [[ $# -ge 2 && -n "$2" ]] || usage; mlx_c_dir="$2"; shift 2 ;;
    --quicksilver-commit) [[ $# -ge 2 && -n "$2" ]] || usage; qs_commit="$2"; shift 2 ;;
    --skip-selfcheck) skip_selfcheck=1; shift ;;
    --offline) offline=1; shift ;;
    -h|--help) usage ;;
    *) echo "package-mlx-wheel: unknown argument: $1" >&2; usage ;;
  esac
done

[[ "$qs_build" =~ ^[1-9][0-9]*$ ]] || {
  echo "package-mlx-wheel: --qs-build must be a positive integer (got '$qs_build')" >&2
  exit 2
}

host_key="$(uname -s)-$(uname -m)"
if [[ "$host_key" != "Darwin-arm64" ]]; then
  echo "package-mlx-wheel: Darwin-arm64 host required (got $host_key)" >&2
  exit 2
fi

macos_min="27.2"
triple="aarch64-macos.${macos_min}"
plat_tag="macosx_27_0_arm64"

if [[ -z "$qs_commit" ]]; then
  qs_commit="$(git rev-parse HEAD)"
fi
[[ "$qs_commit" =~ ^[0-9a-f]{40}$ ]] || {
  echo "package-mlx-wheel: invalid quicksilver commit SHA: '$qs_commit'" >&2
  exit 1
}

mlx_c_pin="$(sed -n 's/^pin=\([0-9a-f]\{40\}\)$/\1/p' "$repo_root/scripts/check-mlx-abi.sh")"
[[ "${#mlx_c_pin}" -eq 40 ]] || {
  echo "package-mlx-wheel: failed to read mlx-c pin from scripts/check-mlx-abi.sh" >&2
  exit 1
}

mlx_metal_sha="$(bash "$repo_root/scripts/ci/fetch-pinned.sh" --sha256 mlx-metal)"

# Validate requested Python versions up front.
IFS=',' read -r -a py_versions <<< "$pythons_csv"
[[ "${#py_versions[@]}" -gt 0 ]] || { echo "package-mlx-wheel: empty --pythons list" >&2; exit 2; }
for pv in "${py_versions[@]}"; do
  case "$pv" in
    3.11|3.12|3.13) ;;
    *) echo "package-mlx-wheel: unsupported Python version '$pv' (expected 3.11, 3.12, or 3.13)" >&2; exit 2 ;;
  esac
done

mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd -P)"

stage="$(mktemp -d "${TMPDIR:-/tmp}/package-mlx-wheel.XXXXXX")"
trap 'rm -rf "$stage"' EXIT

fetch_args=()
if [[ "$offline" -eq 1 || -n "${CI:-}" ]]; then
  fetch_args+=(--offline)
fi

# 1. Build unstripped and Zig-stripped libquicksilver.dylib unless prebuilt paths were supplied.
if [[ -z "$lib_unstripped" ]]; then
  echo "package-mlx-wheel: building unstripped libquicksilver.dylib ($triple)..." >&2
  "$zig" build lib \
    -Doptimize=ReleaseFast \
    -Dexport-mlx-abi=true \
    "-Dtarget=$triple" \
    --prefix "$stage/lib-unstripped"
  lib_unstripped="$stage/lib-unstripped/lib/libquicksilver.dylib"
fi
[[ -f "$lib_unstripped" ]] || { echo "package-mlx-wheel: missing unstripped lib: $lib_unstripped" >&2; exit 1; }

if [[ -z "$lib_stripped" ]]; then
  echo "package-mlx-wheel: building stripped libquicksilver.dylib ($triple, -Dstrip=true)..." >&2
  "$zig" build lib \
    -Doptimize=ReleaseFast \
    -Dexport-mlx-abi=true \
    -Dstrip=true \
    "-Dtarget=$triple" \
    --prefix "$stage/lib-stripped"
  lib_stripped="$stage/lib-stripped/lib/libquicksilver.dylib"
fi
[[ -f "$lib_stripped" ]] || { echo "package-mlx-wheel: missing stripped lib: $lib_stripped" >&2; exit 1; }

# Always copy to a normalized basename `libquicksilver.dylib` for bindings/mlx/build.sh
# and preserve the matching unstripped binary in out_dir.
mkdir -p "$stage/norm-lib"
cp "$lib_stripped" "$stage/norm-lib/libquicksilver.dylib"
norm_stripped="$stage/norm-lib/libquicksilver.dylib"
cp "$lib_unstripped" "$out_dir/libquicksilver-unstripped.dylib"

qs_pkg_verify_binary_header package-mlx-wheel "$norm_stripped" darwin-arm64-dylib
qs_pkg_verify_macho_dylib_hygiene package-mlx-wheel libquicksilver.dylib "$norm_stripped" "@rpath/libquicksilver.dylib" le "$macos_min"

unstripped_sha="$(shasum -a 256 "$out_dir/libquicksilver-unstripped.dylib" | awk '{print $1}')"
unstripped_bytes="$(wc -c < "$out_dir/libquicksilver-unstripped.dylib" | tr -d ' ')"
stripped_sha="$(shasum -a 256 "$norm_stripped" | awk '{print $1}')"
stripped_bytes="$(wc -c < "$norm_stripped" | tr -d ' ')"
zig_ver="$("$zig" version 2>/dev/null || echo "unknown")"

echo "package-mlx-wheel: libquicksilver unstripped=$unstripped_bytes B ($unstripped_sha), stripped=$stripped_bytes B ($stripped_sha)" >&2

# 2. Prepare pinned mlx-c checkout (headers only) and pinned nanobind-3.1.0 wheel.
if [[ -z "$mlx_c_dir" ]]; then
  mlx_c_dir="$stage/mlx-c"
  git init -q "$mlx_c_dir"
  git -C "$mlx_c_dir" fetch -q --depth 1 https://github.com/ml-explore/mlx-c.git "$mlx_c_pin"
  git -C "$mlx_c_dir" checkout -q --detach FETCH_HEAD
fi
[[ "$(git -C "$mlx_c_dir" rev-parse HEAD)" == "$mlx_c_pin" ]] || {
  echo "package-mlx-wheel: mlx-c checkout at $mlx_c_dir is not pinned commit $mlx_c_pin" >&2
  exit 1
}

nb_whl="$stage/nanobind-3.1.0-py3-none-any.whl"
bash "$repo_root/scripts/ci/fetch-pinned.sh" "${fetch_args[@]+"${fetch_args[@]}"}" nanobind-3.1.0 "$nb_whl"

# 3. Build, hygiene-check, pack deterministic PEP 427 wheel, and smoke-test each Python ABI.
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER PIP_REQUIRE_VIRTUALENV
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1

for pv in "${py_versions[@]}"; do
  cp_tag="cp${pv//./}"
  py_pin="cpython-${pv}"
  py_stage="$stage/py-${cp_tag}"
  mkdir -p "$py_stage"

  echo "package-mlx-wheel: fetching pinned $py_pin..." >&2
  bash "$repo_root/scripts/ci/fetch-pinned.sh" "${fetch_args[@]+"${fetch_args[@]}"}" "$py_pin" "$py_stage/python.tar.gz"
  tar -xzf "$py_stage/python.tar.gz" -C "$py_stage"
  rm -f "$py_stage/python.tar.gz"

  base_py="$py_stage/python/bin/python${pv}"
  [[ -x "$base_py" ]] || { echo "package-mlx-wheel: missing $base_py" >&2; exit 1; }

  # Build venv with pinned nanobind 3.1.0 only.
  build_venv="$py_stage/build-venv"
  "$base_py" -I -m venv "$build_venv"
  "$build_venv/bin/python" -I -m pip install -q --no-deps --no-index "$nb_whl"

  bind_out="$py_stage/binding"
  bash "$repo_root/bindings/mlx/build.sh" \
    --mlx-c "$mlx_c_dir" \
    --python "$build_venv/bin/python" \
    --qs "$norm_stripped" \
    --macos-min "$macos_min" \
    --qs-build "$qs_build" \
    --quicksilver-commit "$qs_commit" \
    --out "$bind_out"

  qs_tree="$bind_out/qs"
  ext_so="$(ls "$qs_tree/mlx/core."*.so)"
  [[ -f "$ext_so" ]] || { echo "package-mlx-wheel: missing core extension under $qs_tree/mlx" >&2; exit 1; }
  qs_pkg_verify_binary_header package-mlx-wheel "$ext_so" darwin-arm64
  qs_pkg_verify_macho_exec_hygiene package-mlx-wheel "$(basename "$ext_so")" "$ext_so" le "$macos_min"

  dist_info_dir="$(cd "$qs_tree" && ls -d mlx-*.dist-info)"
  qs_version="${dist_info_dir#mlx-}"
  qs_version="${qs_version%.dist-info}"
  whl_name="mlx-${qs_version}-${cp_tag}-${cp_tag}-${plat_tag}.whl"
  whl_path="$stage/$whl_name"

  # Pack deterministic PEP 427 wheel with SHA-256 RECORD entries.
  "$base_py" -I - "$qs_tree" "$dist_info_dir" "$whl_path" <<'PY'
import base64
import hashlib
import os
import stat
import sys
import zipfile

tree_root, dist_info_name, whl_path = sys.argv[1:4]
record_rel = f"{dist_info_name}/RECORD"

entries = []
for dirpath, dirnames, filenames in os.walk(tree_root):
    dirnames.sort()
    filenames.sort()
    for fname in filenames:
        full = os.path.join(dirpath, fname)
        st = os.lstat(full)
        if not stat.S_ISREG(st.st_mode):
            sys.exit(f"package-mlx-wheel: refusing non-regular file in wheel tree: {full}")
        rel = os.path.relpath(full, tree_root).replace(os.sep, "/")
        if rel == record_rel:
            continue
        entries.append((rel, full, st))

entries.sort(key=lambda item: item[0])

record_lines = []
with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for rel, full, st in entries:
        data = open(full, "rb").read()
        digest_b64 = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        record_lines.append(f"{rel},sha256={digest_b64},{len(data)}\n")

        zi = zipfile.ZipInfo(filename=rel, date_time=(1980, 1, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        mode = 0o755 if (st.st_mode & 0o111) else 0o644
        zi.external_attr = (stat.S_IFREG | mode) << 16
        zf.writestr(zi, data)

    record_lines.append(f"{record_rel},,\n")
    record_bytes = "".join(record_lines).encode("utf-8")
    zi_rec = zipfile.ZipInfo(filename=record_rel, date_time=(1980, 1, 1, 0, 0, 0))
    zi_rec.compress_type = zipfile.ZIP_DEFLATED
    zi_rec.external_attr = (stat.S_IFREG | 0o644) << 16
    zf.writestr(zi_rec, record_bytes)
PY

  # Clean-HOME, zero-Zig, zero-Xcode real `pip install` + macOS 27.2 guard + selfcheck verification.
  install_venv="$py_stage/install-venv"
  empty_home="$py_stage/empty-home"
  mkdir -p "$empty_home"
  "$base_py" -I -m venv "$install_venv"
  env -i PATH=/usr/bin:/bin HOME="$empty_home" DEVELOPER_DIR=/nonexistent \
    "$install_venv/bin/python" -I -m pip install -q --no-deps --no-index "$whl_path"

  env -i PATH=/usr/bin:/bin HOME="$empty_home" DEVELOPER_DIR=/nonexistent \
    "$install_venv/bin/python" -I - "$qs_version" "$qs_commit" <<'PY'
import importlib.metadata as im
import sys
import mlx
import mlx.core as mx

want_ver, want_commit = sys.argv[1:3]
assert mx.__version__ == want_ver, f"mx.__version__={mx.__version__!r} != {want_ver!r}"
assert im.version("mlx") == want_ver, f"dist version={im.version('mlx')!r} != {want_ver!r}"
meta_text = str(im.metadata("mlx"))
assert want_commit in meta_text, f"quicksilver commit {want_commit} missing from METADATA"

# Verify clear macOS < 27.2 refusal text before native library load.
try:
    mlx._check_macos_min("27.1")
    raise AssertionError("expected macOS 27.1 refusal")
except ImportError as exc:
    assert "requires macOS 27.2 or newer" in str(exc) and "27.1" in str(exc), str(exc)

a = mx.array([1.0, 2.0, 3.0], dtype=mx.float32)
b = mx.array([4.0, 5.0, 6.0], dtype=mx.float32)
c = a + b
mx.eval(c)
assert c.tolist() == [5.0, 7.0, 9.0], c.tolist()
print(f"wheel smoke PASS: {mx.__version__} ({mx.__file__})")
PY

  if [[ "$skip_selfcheck" -eq 0 ]]; then
    # bindings/mlx/tests/smoke_test.py selfcheck imports numpy; install the hash-pinned
    # numpy wheel for this Python ABI from scripts/ci/compat-suites.requirements.txt
    # AFTER the zero-dependency wheel smoke check above has already passed.
    numpy_req="$py_stage/numpy.req"
    "$base_py" -I - "$repo_root/scripts/ci/compat-suites.requirements.txt" "$numpy_req" <<'PY'
import pathlib, sys
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
lines = src.read_text(encoding="utf-8").splitlines()
out = []
capture = False
for line in lines:
    stripped = line.strip()
    if not capture:
        if stripped.startswith("numpy=="):
            capture = True
            out.append(line)
            if not stripped.endswith("\\"):
                break
    else:
        out.append(line)
        if not stripped.endswith("\\"):
            break
if not out or not any("--hash=sha256:" in ln for ln in out):
    sys.exit(f"package-mlx-wheel: could not find hash-pinned numpy entry in {src}")
dst.write_text("\n".join(out) + "\n", encoding="utf-8")
PY
    "$install_venv/bin/python" -I -m pip install -q --no-deps --only-binary=:all: --require-hashes -r "$numpy_req"
    site_dir="$("$install_venv/bin/python" -I -c 'import site; print(site.getsitepackages()[0])')"
    env -i PATH=/usr/bin:/bin HOME="$empty_home" DEVELOPER_DIR=/nonexistent \
      "$install_venv/bin/python" -I "$repo_root/bindings/mlx/tests/smoke_test.py" selfcheck "$site_dir"
    echo "package-mlx-wheel: selfcheck PASS ($cp_tag)" >&2
  fi

  # Emit .sha256 sidecar and .meta.json build receipt.
  qs_pkg_write_sha256_sidecar "$stage" "$whl_name"
  "$base_py" -I - \
    "$whl_path" \
    "$stage/${whl_name}.meta.json" \
    "$whl_name" \
    "$qs_version" \
    "$qs_build" \
    "$cp_tag" \
    "$plat_tag" \
    "$macos_min" \
    "$qs_commit" \
    "$stripped_sha" \
    "$stripped_bytes" \
    "$unstripped_sha" \
    "$unstripped_bytes" \
    "$mlx_c_pin" \
    "$mlx_metal_sha" \
    "$zig_ver" \
    "$triple" <<'PY'
import hashlib, json, os, sys

(
    whl_path, meta_path, whl_name, qs_version, qs_build, cp_tag, plat_tag, macos_min,
    qs_commit, stripped_sha, stripped_bytes, unstripped_sha, unstripped_bytes,
    mlx_c_pin, mlx_metal_sha, zig_ver, triple,
) = sys.argv[1:18]

h = hashlib.sha256()
with open(whl_path, "rb") as f:
    for chunk in iter(lambda: f.read(65536), b""):
        h.update(chunk)

meta = {
    "name": whl_name,
    "sha256": h.hexdigest(),
    "size_bytes": os.path.getsize(whl_path),
    "os": "macos",
    "arch": "arm64",
    "min_os": macos_min,
    "platform_tag": plat_tag,
    "python": cp_tag,
    "mlx_version": qs_version,
    "qs_build": int(qs_build),
    "quicksilver_commit": qs_commit,
    "libquicksilver_stripped_sha256": stripped_sha,
    "libquicksilver_stripped_bytes": int(stripped_bytes),
    "libquicksilver_unstripped_sha256": unstripped_sha,
    "libquicksilver_unstripped_bytes": int(unstripped_bytes),
    "toolchain": {
        "zig": zig_ver,
        "target": triple,
        "mlx_c": mlx_c_pin,
        "mlx_metal_wheel_sha256": mlx_metal_sha,
    },
}
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PY

  mv "$whl_path" "$out_dir/$whl_name"
  mv "$stage/${whl_name}.sha256" "$out_dir/${whl_name}.sha256"
  mv "$stage/${whl_name}.meta.json" "$out_dir/${whl_name}.meta.json"
  echo "package-mlx-wheel: wrote $out_dir/$whl_name (+ .sha256, .meta.json)" >&2
done
