#!/usr/bin/env bash
# Copyright 2027 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Builds and checks the ready-built archive of a library package, with its `.meta.json` for `qpk publish --asset`
# (#1641). It takes each package with `kind: lib` that declares `entrypoints.default.library`.
#
# The archive holds the whole source of the package at the last commit, and the library at its declared place. So
# one archive serves a user without Zig, who loads the library, and a project that compiles the package itself.
#
# Usage:
#   scripts/package-library.sh [--out-dir <dir>] <package> [darwin-arm64|linux-arm64|linux-x86_64]
#   scripts/package-library.sh --list      the packages that get such an archive, one in each line
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
# shellcheck source=scripts/package-lib.sh
source "$repo_root/scripts/package-lib.sh"

fail() { echo "package-library: $*" >&2; exit 1; }
usage() {
  echo "usage: scripts/package-library.sh --list | [--out-dir <dir>] <package> [darwin-arm64|linux-arm64|linux-x86_64]" >&2
  exit 2
}

# package_field <key>, default_entry <key>: a value of `package:` in $manifest, and of `entrypoints.default`.
package_field() {
  awk -v key="$1:" '/^[^ #]/ {top = $1} top == "package:" && /^  [^ #]/ && $1 == key {gsub(/"/, "", $2); print $2; exit}' "$manifest"
}
default_entry() {
  awk -v key="$1:" '
    /^[^ #]/ {top = $1}
    /^  [^ #]/ {entry = $1}
    top == "entrypoints:" && entry == "default:" && /^    [^ #]/ && $1 == key {
      sub(/^ *[a-z]+: */, ""); gsub(/^"|"$/, ""); print; exit
    }' "$manifest"
}

if [[ "${1:-}" == --list ]]; then
  [[ $# -eq 1 ]] || usage
  for manifest in packages/*/quickpack.yaml; do
    [[ "$(package_field kind)" == lib && "$(package_field publish)" != false && -n "$(default_entry library)" ]] || continue
    package_field name
  done
  exit 0
fi

zig="${ZIG:-zig}"
out_dir="$repo_root/zig-out/packages/libraries"
package=""
target=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      [[ $# -ge 2 && -n "$2" ]] || usage
      out_dir="$2"
      shift 2
      ;;
    -*) usage ;;
    *)
      if [[ -z "$package" ]]; then package="$1"; elif [[ -z "$target" ]]; then target="$1"; else usage; fi
      shift
      ;;
  esac
done
[[ "$package" =~ ^[a-z0-9][a-z0-9_-]*$ ]] || usage

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) host=darwin-arm64 ;;
  Linux-aarch64) host=linux-arm64 ;;
  Linux-x86_64) host=linux-x86_64 ;;
  *) host=other ;;
esac
target="${target:-$host}"
# The same lowest macOS as scripts/package-qsrv.sh. glibc 2.31 is that of Ubuntu 20.04 and Debian 11.
macos_min="15.0"
glibc_max="2.31"
ext=".so"
case "$target" in
  darwin-arm64)
    # The checks of the library need otool and codesign.
    [[ "$host" == darwin-arm64 ]] || fail "darwin-arm64 needs a Mac with Apple silicon"
    os_name=macos arch_name=arm64 triple="aarch64-macos.$macos_min" ext=".dylib" ;;
  linux-arm64) os_name=linux arch_name=arm64 triple="aarch64-linux-gnu.$glibc_max" ;;
  linux-x86_64) os_name=linux arch_name=x86_64 triple="x86_64-linux-gnu.$glibc_max" ;;
  *) fail "unsupported target '$target'" ;;
esac

# ---------------------------------------------------------------- the manifest
folder="packages/$package"
manifest="$folder/quickpack.yaml"
[[ -f "$manifest" ]] || fail "missing $manifest"

name=$(package_field name)
version=$(package_field version)
prefix=$(package_field tag_prefix)
library=$(default_entry library)
symbol=$(default_entry symbol)
build=$(default_entry build)
[[ "$name" == "$package" ]] || fail "$manifest has the name '$name'"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "$manifest has the version '$version'"
[[ "$(package_field kind)" == lib ]] || fail "$manifest does not say kind: lib"
[[ "$library" == zig-out/lib/*"{ext}" && "$library" != *..* ]] || fail "entrypoints.default.library of $manifest is '$library'"
[[ -n "$symbol" ]] || fail "$manifest has no entrypoints.default.symbol"
[[ "$build" == "zig build "* ]] || fail "entrypoints.default.build of $manifest is '$build'"
library="${library%"{ext}"}$ext"
# For a release with a ready-built archive, qpk leaves these dependencies out on every machine. A project that
# compiles the package would not find them.
! grep -Eq '^ +source_only: *true' "$manifest" || fail "$manifest has a dependency with source_only: true"

# The source comes from the commit and the build from the folders, so both must be the same.
[[ -z "$(git status --porcelain -- packages LICENSE)" ]] || fail "packages/ or LICENSE has changes that are not committed"
commit=$(git rev-parse HEAD)

mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
stage="$(mktemp -d "$out_dir/.build-$package.XXXXXX")"
trap 'rm -rf "$stage"' EXIT

# ---------------------------------------------------------------- the files
pkg_root="$stage/pkg"
mkdir -p "$pkg_root"
git archive --format=tar "$commit:$folder" | tar -xf - -C "$pkg_root"
cp LICENSE "$pkg_root/LICENSE"
[[ ! -e "$pkg_root/zig-out" ]] || fail "$folder has a zig-out in git"

# The command that an install without this archive runs, for one fixed target. Without -Dcpu, zig builds for the
# baseline processor of that target, on x86_64 without AVX2. That is on purpose: qpk does not check the processor, and
# these general libraries must run on every computer of the target.
read -r -a words <<< "${build#zig }"
(cd "$folder" && "$zig" "${words[@]}" "-Dtarget=$triple" --prefix "$stage/build-out")
built="$stage/build-out/${library#zig-out/}"
[[ -f "$built" && ! -L "$built" ]] || fail "'$build' did not produce $library"
mkdir -p "$pkg_root/$(dirname "$library")"
cp "$built" "$pkg_root/$library"
chmod 0755 "$pkg_root/$library"

# ---------------------------------------------------------------- the checks
staged="$pkg_root/$library"
if [[ "$target" == darwin-arm64 ]]; then
  qs_pkg_verify_binary_header package-library "$staged" darwin-arm64-dylib
  qs_pkg_verify_macho_dylib_hygiene package-library "$name" "$staged" "@rpath/$(basename "$library")" le "$macos_min"
else
  qs_pkg_verify_binary_header package-library "$staged" "$target"
  # The names of the versions stand as text in the library.
  python3 -I - "$staged" "$glibc_max" <<'PY'
import re
import sys

with open(sys.argv[1], "rb") as f:
    found = {tuple(map(int, v.split(b"."))) for v in re.findall(rb"GLIBC_(\d+(?:\.\d+)+)", f.read())}
needs = ".".join(map(str, max(found, default=())))
if found and max(found) > tuple(map(int, sys.argv[2].split("."))):
    sys.exit(f"package-library: {sys.argv[1]} needs glibc {needs}, which is newer than {sys.argv[2]}")
print(f"needs glibc {needs or 'of any version'}")
PY
fi

archive="${prefix:-$name}-${version}-${target}.tar.gz"
qs_pkg_pack_deterministic_tar_gz package-library "$pkg_root" "$stage/$archive"
extracted="$stage/extracted"
mkdir -p "$extracted"
tar -xzf "$stage/$archive" -C "$extracted"
files=()
while IFS= read -r file; do files+=("${file#./}"); done < <(cd "$pkg_root" && find . ! -type d)
qs_pkg_verify_extracted_exact package-library "$pkg_root" "$extracted" "${files[@]}"

# A program without Zig, and with an empty home, loads the library and finds its function.
if [[ "$target" == "$host" ]]; then
  mkdir -p "$stage/empty-home"
  python=$(command -v python3)
  env -i PATH=/usr/bin:/bin HOME="$stage/empty-home" "$python" -I -c \
    'import ctypes, sys; getattr(ctypes.CDLL(sys.argv[1]), sys.argv[2])' "$extracted/$library" "$symbol"
  echo "$name: $symbol loads from the packed library"
else
  echo "$name: NOT LOADED, because this computer is $host and the library is for $target"
fi

# ---------------------------------------------------------------- the description
# `library` names the entrypoint whose library is in the archive. A qpk that does not know this key takes the source.
python3 -I - "$stage/$archive" "$extracted/$library" "$library" "$os_name" "$arch_name" "$macos_min" \
  "$("$zig" version)" "$triple" "$commit" <<'PY'
import hashlib
import json
import os
import sys

archive, built, path, os_name, arch, macos_min, zig, triple, commit = sys.argv[1:]


def digest(file):
    with open(file, "rb") as f:
        # Not hashlib.file_digest: the Python of macOS is 3.9.
        return hashlib.sha256(f.read()).hexdigest()


meta = {
    "name": os.path.basename(archive),
    "sha256": digest(archive),
    "os": os_name,
    "arch": arch,
    "library": "default",
    "binaries": [{"path": path, "sha256": digest(built)}],
    "toolchain": {"zig": zig, "target": triple, "commit": commit},
}
if os_name == "macos":
    meta["min_os"] = macos_min
with open(archive + ".meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PY
qs_pkg_write_sha256_sidecar "$stage" "$archive"

for suffix in "" .sha256 .meta.json; do mv "$stage/$archive$suffix" "$out_dir/$archive$suffix"; done
echo "$name: wrote $out_dir/$archive (+ .sha256, .meta.json)"
