#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the `mlx` binding's self-check, MLX's own Python tests and oMLX's tests on Quicksilver's `mlx` package (#1484 item 1).
#
#   scripts/ci/compat-suites.sh prepare [--python 3.11|3.12|3.13]
#   scripts/ci/compat-suites.sh run <libquicksilver.dylib> <out dir>
#
# prepare  Makes the test inputs once per machine and prints their folder:
#          ${QS_COMPAT_SUITES_HOME:-$HOME/.cache/quicksilver/compat-suites}/<key>
#          The key is a hash of everything that defines the inputs, so a changed pin gets a new folder. The folder gets its
#          name only when it is complete. The inputs are read-only by convention: a run works on copies.
# run      Prepares if needed, builds the binding (bindings/mlx) once for the library and for the stock libmlxc of the inputs,
#          and runs the binding's self-check on both packages. Then it installs our package and oMLX in a copy of the Python
#          environment, and runs both suites with check-compat-suites.py. It needs a GPU. The library must be built with
#          -Dexport-mlx-abi=true. <out dir> must be empty or new. The logs stay there; the copies stay only after a failure.
#          Exit code: 0 if the self-checks and both suites pass, 1 if one or more fail.
set -euo pipefail

# The suites under test. Each is a full commit; the comment names its tag.
mlx_url=https://github.com/ml-explore/mlx.git
mlx_commit=e3bfb83227c593f289824ee011d1e13e1f44ceb7 # v0.33.0
# oMLX v0.8.9 needs MLX 0.32.5; its drafter fails on MLX 0.33.0 itself. This fork of it is moved to MLX 0.33.0.
omlx_url=https://github.com/quicksilver-ai/omlx.git
omlx_commit=b663d7c64e180e8475a0c7610c6fda81c7d038c3 # main, 2026-12-30
mlx_c_url=https://github.com/ml-explore/mlx-c.git

ci=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$ci/../.." && pwd -P)
site=lib/python3.12/site-packages

# A caller's Python, pip or git settings must not change the inputs or the result.
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER PIP_REQUIRE_VIRTUALENV GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1

say() { echo "compat-suites: $*" >&2; }
die() { say "$*"; exit 1; }
usage() { sed -n '4,5s/^# *//p' "$0" >&2; exit 2; }
sha256() { python3 -I -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'; }

# checkout <url> <commit> <new folder>
checkout() {
  git init -q "$3"
  git -C "$3" fetch -q --depth 1 "$1" "$2"
  git -C "$3" checkout -q --detach "$2"
  [ "$(git -C "$3" rev-parse HEAD)" = "$2" ] || die "$1 is not at $2"
}

# copy <folder> <new folder>: on macOS a clone, which takes no space and little time.
copy() {
  if [ "$(uname -s)" = Darwin ]; then cp -Rpc "$1" "$2"; else cp -Rp "$1" "$2"; fi
}

new=""
drop_new() { if [ -n "$new" ] && [ -d "$new" ]; then rm -rf -- "$new"; fi; }

# Sets `inputs` to the complete input folder and makes it first if it is missing.
# Optional arg: Python minor version (3.11, 3.12, or 3.13; default 3.12).
# Non-3.12 inputs are prepared for wheel verification (python, mlx tests, omlx, vocab)
# and skip building stock libmlxc (oracle.sh).
prepare() {
  local py_ver=${1:-3.12}
  local home mlx_c_commit python_sha vocab_sha wheel_sha key parts py f hash py_site
  case "$py_ver" in
    3.11|3.12|3.13) ;;
    *) die "unsupported --python '$py_ver' (expected 3.11, 3.12, or 3.13)" ;;
  esac
  py_site="lib/python${py_ver}/site-packages"
  home=${QS_COMPAT_SUITES_HOME:-${HOME:?}/.cache/quicksilver/compat-suites}
  case $home in /?*) ;; *) die "QS_COMPAT_SUITES_HOME must be an absolute path: '$home'" ;; esac
  # scripts/check-mlx-abi.sh owns the mlx-c pin.
  mlx_c_commit=$(sed -n 's/^pin=\([0-9a-f]\{40\}\)$/\1/p' "$repo/scripts/check-mlx-abi.sh")
  [ "${#mlx_c_commit}" -eq 40 ] || die "no mlx-c pin in scripts/check-mlx-abi.sh"
  python_sha=$(bash "$ci/fetch-pinned.sh" --sha256 "cpython-${py_ver}")
  vocab_sha=$(bash "$ci/fetch-pinned.sh" --sha256 o200k-base-vocab)
  wheel_sha=$(bash "$ci/fetch-pinned.sh" --sha256 mlx-metal)
  # This script is part of the key: it holds the two commits and the way in which the inputs are made.
  parts=$(
    set -e
    uname -sm
    if [ "$py_ver" != 3.12 ]; then echo "python_version $py_ver"; fi
    echo "python $python_sha"
    echo "vocab $vocab_sha"
    echo "mlx-c $mlx_c_commit"
    echo "mlx-metal $wheel_sha"
    # oracle-profiles.tsv holds the hash of each mlx-c patch.
    for f in ci/compat-suites.sh ci/compat-suites.requirements.txt ci/compat-suites.git-requirements.txt \
      abi/oracle.sh abi/oracle-profiles.tsv; do
      hash=$(sha256 < "$repo/scripts/$f")
      echo "$f $hash"
    done
  )
  key=$(printf '%s\n' "$parts" | sha256 | cut -c1-20)
  inputs=$home/$key
  if [ -d "$inputs" ]; then return; fi

  say "making the test inputs (Python $py_ver) in $inputs"
  mkdir -p "$home"
  # Leftovers of a prepare that was killed.
  find "$home" -mindepth 1 -maxdepth 1 -type d -name '.new-*' -mtime +1 -exec rm -rf -- {} +
  trap drop_new EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  new=$(mktemp -d "$home/.new-$key.XXXXXX")
  bash "$ci/fetch-pinned.sh" "cpython-${py_ver}" "$new/python.tar.gz" >&2
  tar -xzf "$new/python.tar.gz" -C "$new"
  rm -f -- "$new/python.tar.gz"
  py=$new/python/bin/python${py_ver}
  "$py" -I -m pip install -q --no-deps --only-binary=:all: --require-hashes -r "$ci/compat-suites.requirements.txt" >&2
  # The build tools for these are in the first list, and a newer pip: the one in the archive cannot read mlx-audio's metadata.
  "$py" -I -m pip install -q --no-deps --no-build-isolation -r "$ci/compat-suites.git-requirements.txt" >&2
  [ -d "$new/python/$py_site" ] || die "the Python archive has no $py_site"
  # Without this, a run could test stock MLX, or a mix.
  [ ! -e "$new/python/$py_site/mlx" ] || die "a package in the requirements installs mlx"
  checkout "$mlx_url" "$mlx_commit" "$new/mlx"
  checkout "$omlx_url" "$omlx_commit" "$new/omlx"
  if [ "$py_ver" = 3.12 ]; then
    checkout "$mlx_c_url" "$mlx_c_commit" "$new/mlx-c"
    bash "$repo/scripts/abi/oracle.sh" "$new/mlx-c" "$new/stock" >&2
  fi
  # openai-harmony otherwise downloads this file in each test process, and they can read each other's half-written copy.
  mkdir "$new/vocab"
  bash "$ci/fetch-pinned.sh" o200k-base-vocab "$new/vocab/o200k_base.tiktoken" >&2
  printf '%s\n' "$parts" > "$new/inputs.txt"
  # rename() fails if another prepare was faster; its folder has the same inputs. `mv` would move into that folder.
  if "$py" -I -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$new" "$inputs" 2> /dev/null; then
    new=""
  else
    [ -d "$inputs" ] || die "cannot move $new to $inputs"
    drop_new
    new=""
  fi
}

run() {
  local lib=$1 out=$2 py failed="" backend suite where
  [ "$(basename "$lib")" = libquicksilver.dylib ] && [ -f "$lib" ] || die "not a libquicksilver.dylib: $lib"
  lib=$(cd "$(dirname "$lib")" && pwd -P)/libquicksilver.dylib
  [ -n "$out" ] || die "the out dir must not be empty"
  mkdir -p "$out"
  out=$(cd "$out" && pwd -P)
  [ -z "$(ls -A "$out")" ] || die "$out is not empty"
  prepare
  say "inputs: $inputs"

  # Tests start child processes, some with an empty environment. So the binding is in site-packages of the Python that runs
  # the tests, and not on PYTHONPATH.
  copy "$inputs/python" "$out/python"
  copy "$inputs/mlx/python/tests" "$out/mlx-tests"
  copy "$inputs/omlx" "$out/omlx-src"
  py=$out/python/bin/python3.12
  bash "$repo/bindings/mlx/build.sh" --mlx-c "$inputs/mlx-c" --python "$py" --qs "$lib" --stock "$inputs/stock" --out "$out/binding"
  for backend in stock qs; do
    SECONDS=0
    if "$py" "$repo/bindings/mlx/tests/smoke_test.py" selfcheck "$out/binding/$backend" > "$out/selfcheck-$backend.log" 2>&1; then
      say "selfcheck-$backend: passed in ${SECONDS}s"
    else
      failed="$failed selfcheck-$backend"
      cat "$out/selfcheck-$backend.log" >&2
      say "selfcheck-$backend: FAILED"
    fi
  done
  cp -R "$out/binding/qs/." "$out/python/$site/"
  "$py" -I -m pip install --no-deps --no-build-isolation --no-index -e "$out/omlx-src" > "$out/omlx-install.log" 2>&1 ||
    { cat "$out/omlx-install.log" >&2; die "cannot install oMLX"; }

  mkdir "$out/home"
  cmp "$lib" "$out/python/$site/mlx/lib/libquicksilver.dylib"
  where=$(cd / && env -i PATH=/usr/bin:/bin HOME="$out/home" "$py" -c 'import mlx.core as mx; print(mx.__version__, mx.__file__)')
  case $where in
    *+quicksilver" $out/python/$site/mlx/"*) say "mlx is $where" ;;
    *) die "python loads another mlx: $where" ;;
  esac

  export TIKTOKEN_ENCODINGS_BASE=$inputs/vocab
  for suite in mlx omlx; do
    set -- --suite "$suite" --python "$py" --out-dir "$out/$suite"
    if [ "$suite" = mlx ]; then set -- "$@" --tests-dir "$out/mlx-tests"; else set -- "$@" --omlx-dir "$out/omlx-src"; fi
    if "$py" "$ci/check-compat-suites.py" "$@"; then say "$suite: passed"; else failed="$failed $suite"; say "$suite: FAILED"; fi
  done
  [ -z "$failed" ] || die "FAILED:$failed. Logs and the environment are in $out"
  rm -rf -- "${out:?}/python" "${out:?}/mlx-tests" "${out:?}/omlx-src" "${out:?}/binding"
  say "the self-checks and both suites passed. Logs are in $out"
}

inputs=""
case "${1:-}" in
  prepare)
    shift
    prep_py=3.12
    while [ $# -gt 0 ]; do
      case "$1" in
        --python) [ $# -ge 2 ] || usage; prep_py=$2; shift 2 ;;
        *) usage ;;
      esac
    done
    prepare "$prep_py"
    echo "$inputs"
    ;;
  run) [ $# -eq 3 ] || usage; run "$2" "$3" ;;
  *) usage ;;
esac
