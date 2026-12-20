#!/usr/bin/env bash
# Build the `mlx` Python package over the mlx-c ABI.
#
#   bindings/mlx/build.sh --mlx-c <checkout> --python <python3> [--qs <libquicksilver.dylib>]
#                         [--stock <oracle stage>] [--dtype-rules <tsv>] [--out <dir>] [--jobs N]
#
# --mlx-c   a clean mlx-c checkout at the commit scripts/check-mlx-abi.sh pins (headers only).
# --python  the Python the package is for; it must have nanobind 3.1.0 installed.
# --qs      libquicksilver built with `zig build lib -Doptimize=ReleaseFast -Dexport-mlx-abi=true`.
# --stock   a stage from scripts/abi/oracle.sh: stock libmlxc over the pinned mlx-metal 0.33.0
#           wheel. It is the self-check build: the same binding on stock mlx-c.
# --dtype-rules  Quicksilver's committed dtype facts; default <repo>/src/mlx_compat/dtype_rules.tsv
#           (until quicksilver PR #865 merges, pass its file read with git show). The build
#           makes dtype_rules.h from it and fails if it is missing or malformed: the binding
#           carries no dtype table of its own.
# One extension is built and packaged once per backend given, into
#   <out>/qs/mlx     (with mlx/lib/libquicksilver.dylib)
#   <out>/stock/mlx  (with mlx/lib/libmlxc.dylib, libmlx.dylib, mlx.metallib)
# Put <out>/<backend> on PYTHONPATH to `import mlx.core`. No MLX source build: the C++ layer
# calls mlx-c, and MLX's python/src is compiled against it.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
mlxc="" python="" qs="" stock="" out="$here/build" rules="$repo/src/mlx_compat/dtype_rules.tsv" jobs=$(sysctl -n hw.ncpu 2>/dev/null || echo 4)
while [[ $# -gt 0 ]]; do
  case $1 in
    --mlx-c) mlxc=$2; shift 2 ;;
    --python) python=$2; shift 2 ;;
    --qs) qs=$2; shift 2 ;;
    --stock) stock=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --dtype-rules) rules=$2; shift 2 ;;
    --jobs) jobs=$2; shift 2 ;;
    *) echo "build.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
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
"$python" -I "$here/tools/gen_dtype_rules.py" "$rules" "$out/gen/dtype_rules.h.new"
if ! cmp -s "$out/gen/dtype_rules.h.new" "$out/gen/dtype_rules.h"; then
  mv "$out/gen/dtype_rules.h.new" "$out/gen/dtype_rules.h"
else
  rm "$out/gen/dtype_rules.h.new"
fi
common=(-std=c++20 -O2 -fPIC -fvisibility=hidden -fno-strict-aliasing -fno-stack-protector
  -DNB_DOMAIN=mlx -I"$py_inc" -I"$nb/include" -I"$nb/ext/robin_map/include")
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
clang++ -bundle -o "$core" "${objs[@]}" -Wl,@"$nb/cmake/darwin-ld-cpython.sym"

package() {
  local backend=$1 libdir=$2; shift 2
  local pkg="$out/$backend/mlx"
  rm -rf "$out/$backend"
  mkdir -p "$pkg/lib"
  cp -R "$here/vendor/python/mlx/." "$pkg/"
  find "$pkg" -name __pycache__ -prune -exec rm -rf {} +
  for f in "$@"; do cp "$libdir/$f" "$pkg/lib/$f"; done
  cp "$core" "$pkg/core$ext"
  echo "build.sh: $pkg"
}
if [[ -n $qs ]]; then
  [[ $(basename "$qs") == libquicksilver.dylib ]] || { echo "build.sh: --qs must name libquicksilver.dylib" >&2; exit 1; }
  package qs "$(dirname "$qs")" libquicksilver.dylib
fi
if [[ -n $stock ]]; then
  package stock "$stock/lib" libmlxc.dylib libmlx.dylib libjaccl.dylib mlx.metallib
fi
