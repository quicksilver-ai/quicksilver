#!/usr/bin/env bash
# Build the `mlx` Python package over the mlx-c ABI.
#
#   bindings/mlx/build.sh --mlx-c <checkout> --python <python3> [--qs <libquicksilver.dylib>]
#                         [--stock <oracle stage>] [--dtype-rules <tsv>] [--out <dir>] [--jobs N]
#                         [--macos-min <X.Y>] [--qs-build <N>] [--quicksilver-commit <sha>]
#
# --mlx-c   a clean mlx-c checkout at the commit scripts/check-mlx-abi.sh pins (headers only).
# --python  the Python the package is for; it must have nanobind 3.1.0 installed.
# --qs      libquicksilver built with `zig build lib -Doptimize=ReleaseFast -Dexport-mlx-abi=true`.
# --stock   a stage from scripts/abi/oracle.sh: stock libmlxc over the pinned mlx-metal 0.33.0
#           wheel. It is the self-check build: the same binding on stock mlx-c.
# --dtype-rules  an override for Quicksilver's committed dtype facts; default this checkout's
#           packages/quickmlx/src/dtype_rules.tsv. The build makes dtype_rules.h from it and fails if
#           it is missing or malformed: the binding carries no dtype table of its own.
# One extension is built and packaged once per backend given, into
#   <out>/qs/mlx     (with mlx/lib/libquicksilver.dylib), version <MLX>+quicksilver
#   <out>/stock/mlx  (with mlx/lib/libmlxc.dylib, libmlx.dylib), version <MLX>
# each with mlx/include and mlx/lib/mlx.metallib from the pinned mlx-metal wheel and an
# mlx-<version>.dist-info beside it.
# Put <out>/<backend> on PYTHONPATH to `import mlx.core`. No MLX source build: the C++ layer
# calls mlx-c, and MLX's python/src is compiled against it.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
mlxc="" python="" qs="" stock="" out="$here/build" rules="$repo/packages/quickmlx/src/dtype_rules.tsv" jobs=$(sysctl -n hw.ncpu 2>/dev/null || echo 4) macos_min="" qs_build="" qs_commit=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --mlx-c) mlxc=$2; shift 2 ;;
    --python) python=$2; shift 2 ;;
    --qs) qs=$2; shift 2 ;;
    --stock) stock=$2; shift 2 ;;
    --out) out=$2; [[ -n $out ]] || { echo "build.sh: --out must not be empty" >&2; exit 2; }; shift 2 ;;
    --dtype-rules) rules=$2; shift 2 ;;
    --jobs) jobs=$2; shift 2 ;;
    --macos-min) macos_min=$2; shift 2 ;;
    --qs-build) qs_build=$2; shift 2 ;;
    --quicksilver-commit) qs_commit=$2; shift 2 ;;
    *) echo "build.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
if [[ -n $macos_min && ! $macos_min =~ ^[0-9]+\.[0-9]+$ ]]; then
  echo "build.sh: --macos-min must match X.Y (got '$macos_min')" >&2; exit 2
fi
if [[ -n $qs_build && ! $qs_build =~ ^[1-9][0-9]*$ ]]; then
  echo "build.sh: --qs-build must be a positive integer (got '$qs_build')" >&2; exit 2
fi
if [[ -n $qs_commit && ! $qs_commit =~ ^[0-9a-f]{40}$ ]]; then
  echo "build.sh: --quicksilver-commit must be a 40-char lowercase hex SHA (got '$qs_commit')" >&2; exit 2
fi
[[ -n $mlxc && -n $python ]] || { sed -n 2,17p "$0" >&2; exit 2; }
[[ -n $qs || -n $stock ]] || { echo "build.sh: give --qs and/or --stock" >&2; exit 2; }

# The mlx-c headers must be the pinned commit (the pin's one owner is scripts/check-mlx-abi.sh).
pin=$(sed -n 's/^pin=\([0-9a-f]\{40\}\)$/\1/p' "$repo/scripts/check-mlx-abi.sh")
[[ $(git -C "$mlxc" rev-parse HEAD) == "$pin" ]] || { echo "build.sh: $mlxc is not mlx-c $pin" >&2; exit 1; }
[[ -z $(git -C "$mlxc" status --porcelain -- mlx/c) ]] || { echo "build.sh: $mlxc has local edits" >&2; exit 1; }

nb_ver=$("$python" -I -c 'import nanobind; print(nanobind.__version__)')
[[ $nb_ver == 3.1.0 ]] || { echo "build.sh: nanobind $nb_ver, need 3.1.0" >&2; exit 1; }
nb=$("$python" -I -c 'import nanobind, os; print(os.path.dirname(nanobind.__file__))')
py_inc=$("$python" -I -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
ext=$("$python" -I -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')

obj="$out/obj"
mkdir -p "$obj" "$out/gen"

# The pinned mlx-metal 0.33.0 wheel (scripts/ci/pins.tsv, fetched and SHA-checked by
# scripts/ci/fetch-pinned.sh) supplies the install-tree files oMLX reads beside mlx.core:
# mlx/include/ and mlx/lib/mlx.metallib. Its version is the package version.
wheel_sha=$(bash "$repo/scripts/ci/fetch-pinned.sh" --sha256 mlx-metal)
if [[ ! -f "$out/wheel/.sha256" || $(cat "$out/wheel/.sha256") != "$wheel_sha" ]]; then
  rm -rf "$out/wheel" "$out/mlx_metal.whl"
  if [[ -n ${CI:-} ]]; then
    bash "$repo/scripts/ci/fetch-pinned.sh" --offline mlx-metal "$out/mlx_metal.whl"
  else
    bash "$repo/scripts/ci/fetch-pinned.sh" mlx-metal "$out/mlx_metal.whl"
  fi
  "$python" -I -m zipfile -e "$out/mlx_metal.whl" "$out/wheel"
  echo "$wheel_sha" > "$out/wheel/.sha256"
fi
info=$(cd "$out/wheel" && ls -d mlx_metal-*.dist-info)
mlx_version=${info#mlx_metal-}
mlx_version=${mlx_version%.dist-info}
[[ -d $out/wheel/mlx/include && -f $out/wheel/mlx/lib/mlx.metallib ]] || {
  echo "build.sh: the mlx-metal wheel has no mlx/include or mlx/lib/mlx.metallib" >&2; exit 1; }
if [[ -n $qs_build ]]; then
  qs_version="$mlx_version+quicksilver.$qs_build"
else
  qs_version="$mlx_version+quicksilver"
fi
printf '#pragma once\n#define MLX_BINDING_VERSION_QUICKSILVER "%s"\n' "$qs_version" > "$out/gen/binding_version.h.new"
if ! cmp -s "$out/gen/binding_version.h.new" "$out/gen/binding_version.h"; then
  mv "$out/gen/binding_version.h.new" "$out/gen/binding_version.h"
else
  rm "$out/gen/binding_version.h.new"
fi
"$python" -I "$here/tools/gen_dtype_rules.py" "$rules" "$out/gen/dtype_rules.h.new"
if ! cmp -s "$out/gen/dtype_rules.h.new" "$out/gen/dtype_rules.h"; then
  mv "$out/gen/dtype_rules.h.new" "$out/gen/dtype_rules.h"
else
  rm "$out/gen/dtype_rules.h.new"
fi
common=(-std=c++20 -O2 -fPIC -fvisibility=hidden -fno-strict-aliasing -fno-stack-protector
  -DNB_DOMAIN=mlx -I"$py_inc" -I"$nb/include" -I"$nb/ext/robin_map/include")
link_flags=()
if [[ -n $macos_min ]]; then
  common+=("-mmacosx-version-min=$macos_min")
  link_flags+=("-mmacosx-version-min=$macos_min")
fi
# vendor/mlx/fft.h includes "array.h" relative to itself; the last -I resolves it to ours.
layer=("${common[@]}" -I"$here/include" -I"$here/vendor" -I"$here/src" -I"$out/gen" -I"$mlxc" -I"$here/include/mlx"
  -Wno-deprecated-declarations)

# source<TAB>object<TAB>flag set
jobs_file="$out/compile.tsv"
: > "$jobs_file"
echo -e "$nb/src/nb_combined.cpp\t$obj/nanobind.o\tnb" >> "$jobs_file"
for src in "$here"/src/*.cpp "$here"/src/gen/*.cpp; do
  echo -e "$src\t$obj/layer-$(basename "$src" .cpp).o\tlayer" >> "$jobs_file"
done
for src in "$here"/vendor/python/src/*.cpp; do
  echo -e "$src\t$obj/py-$(basename "$src" .cpp).o\tlayer" >> "$jobs_file"
done

compile_one() {
  local src=$1 o=$2 set=$3
  if [[ -e $o && $o -nt $src && -z ${FORCE:-} ]]; then
    # Rebuild when any header of ours changed after the object.
    if [[ -z $(find "$here/include" "$here/src" "$here/vendor/mlx" "$here/vendor/python/src" "$out/gen" -name '*.h' -newer "$o" -print -quit) ]]; then
      return 0
    fi
  fi
  if [[ $set == nb ]]; then
    clang++ "${common[@]}" -DNB_BUILD -mno-outline -c "$src" -o "$o"
  else
    clang++ "${layer[@]}" -c "$src" -o "$o"
  fi
}
fail=0
pids=()
while IFS=$'\t' read -r src o set; do
  while [[ $(jobs -rp | wc -l) -ge $jobs ]]; do sleep 0.05; done
  ( compile_one "$src" "$o" "$set" 2> "$o.log" || { echo "FAILED $src (see $o.log)"; exit 1; } ) &
  pids+=($!)
done < "$jobs_file"
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[[ $fail == 0 ]] || { echo "build.sh: compile failed" >&2; exit 1; }
objs=()
while IFS=$'\t' read -r _ o _; do objs+=("$o"); done < "$jobs_file"

# One extension for both backends. It has no link-time dependency on the ABI library: at import
# the bridge dlopens mlx/lib/libquicksilver.dylib or mlx/lib/libmlxc.dylib, whichever the
# package holds, and resolves every mlx_* function in it (src/bridge.cpp). Linking
# libquicksilver directly is not possible: it exports ___dso_handle, which the linker then
# binds instead of the extension's own (C++ static destructors fail to link).
core="$obj/core$ext"
clang++ -bundle "${link_flags[@]+"${link_flags[@]}"}" -o "$core" "${objs[@]}" -Wl,@"$nb/cmake/darwin-ld-cpython.sym"

# package <backend> <version> <lib dir> <libs...>: <out>/<backend>/mlx and its mlx-<version>.dist-info,
# so importlib.metadata.version("mlx") reports the version mx.__version__ reports.
package() {
  local backend=$1 version=$2 libdir=$3; shift 3
  local pkg="$out/$backend/mlx"
  rm -rf "${out:?}/${backend:?}"
  mkdir -p "$pkg/lib"
  cp -R "$here/vendor/python/mlx/." "$pkg/"
  find "$pkg" -name __pycache__ -prune -exec rm -rf {} +
  for f in "$@"; do cp "$libdir/$f" "$pkg/lib/$f"; done
  cp -R "$out/wheel/mlx/include" "$pkg/include"
  cp "$out/wheel/mlx/lib/mlx.metallib" "$pkg/lib/mlx.metallib"
  cp "$core" "$pkg/core$ext"
  local di="$out/$backend/mlx-$version.dist-info"
  mkdir -p "$di/licenses"
  cp "$here/vendor/LICENSE" "$di/licenses/LICENSE-MLX"
  cp "$here/vendor/NOTICE" "$di/licenses/NOTICE-MLX"
  cp "$here/vendor/ACKNOWLEDGMENTS.md" "$di/licenses/ACKNOWLEDGMENTS-MLX.md"
  if [[ $backend == qs ]]; then
    cp "$repo/LICENSE" "$di/licenses/LICENSE"
    cp "$repo/THIRD-PARTY-MLX.txt" "$di/licenses/THIRD-PARTY-MLX.txt"
    cp "$repo/LICENSE" "$pkg/LICENSE"
    cp "$repo/THIRD-PARTY-MLX.txt" "$pkg/THIRD-PARTY-MLX.txt"
    if [[ -n $macos_min ]]; then
      local min_major="${macos_min%%.*}"
      local min_minor="${macos_min#*.}"
      cat > "$pkg/__init__.py" <<EOF_INIT
# SPDX-License-Identifier: Apache-2.0
"""Quicksilver MLX package guard (checks macOS minimum before loading native code)."""
import pkgutil as _pkgutil
import platform as _platform
import sys as _sys

__path__ = _pkgutil.extend_path(__path__, __name__)

_MIN_MACOS = (${min_major}, ${min_minor})


def _check_macos_min(raw_version=None):
    if raw_version is None:
        if _sys.platform != "darwin":
            return
        raw_version = _platform.mac_ver()[0]
    if not raw_version:
        return
    parts = []
    for seg in raw_version.strip().split("."):
        if not seg.isdigit():
            break
        parts.append(int(seg))
    if not parts:
        return
    while len(parts) < 2:
        parts.append(0)
    if (parts[0], parts[1]) < _MIN_MACOS:
        raise RuntimeError(
            f"mlx ${version} requires macOS ${macos_min} or newer (this Mac has macOS {raw_version})."
        )


_check_macos_min()
EOF_INIT
    fi
  fi
  {
    printf 'Metadata-Version: 2.1\nName: mlx\nVersion: %s\nSummary: MLX Python API over the mlx-c ABI (%s)\n' \
      "$version" "$backend"
    if [[ $backend == qs && -n $qs_commit ]]; then
      printf 'Project-URL: Quicksilver-Commit, https://github.com/quicksilver-ai/quicksilver/commit/%s\n' "$qs_commit"
      printf '\nBuilt from quicksilver-ai/quicksilver commit %s.\n' "$qs_commit"
    fi
  } > "$di/METADATA"
  echo mlx > "$di/top_level.txt"
  # WHEEL makes the dist-info complete for installers and `pip check` (PEP 427). The extension
  # is built for this interpreter and platform, so the package is not pure Python.
  local wheel_tag
  if [[ -n $macos_min ]]; then
    local py_tag min_major tag_minor
    py_tag=$("$python" -I -c 'import sys; print("cp%d%d" % sys.version_info[:2])')
    min_major="${macos_min%%.*}"
    # PEP 425 / packaging.tags emits only macosx_<major>_0_<arch> on macOS 11+;
    # exact minor minimum (e.g. 27.2) is enforced by mlx/__init__.py and Mach-O minos.
    if [[ "$min_major" -ge 11 ]]; then
      tag_minor="0"
    else
      tag_minor="${macos_min#*.}"
    fi
    wheel_tag="${py_tag}-${py_tag}-macosx_${min_major}_${tag_minor}_$(uname -m)"
  else
    wheel_tag=$("$python" -I -c 'import sysconfig,sys; v="cp%d%d"%sys.version_info[:2]; p=sysconfig.get_platform().replace("-","_").replace(".","_"); print(f"{v}-{v}-{p}")')
  fi
  printf 'Wheel-Version: 1.0\nGenerator: bindings/mlx/build.sh\nRoot-Is-Purelib: false\nTag: %s\n' \
    "$wheel_tag" > "$di/WHEEL"
  (cd "$out/$backend" && find mlx "$(basename "$di")" -type f | LC_ALL=C sort | sed 's/$/,,/') > "$di/RECORD"
  echo "build.sh: $pkg ($version)"
}
if [[ -n $qs ]]; then
  [[ $(basename "$qs") == libquicksilver.dylib ]] || { echo "build.sh: --qs must name libquicksilver.dylib" >&2; exit 1; }
  package qs "$qs_version" "$(dirname "$qs")" libquicksilver.dylib
fi
if [[ -n $stock ]]; then
  package stock "$mlx_version" "$stock/lib" libmlxc.dylib libmlx.dylib libjaccl.dylib
fi
