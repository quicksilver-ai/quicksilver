#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single owner of the Quickpack (qpk) release source-archive path list.
# Called by .github/workflows/release-qpk.yml, scripts/test-qpk-installer.sh,
# and scripts/test-qpk-source-build.sh (--prefix, --print-packages, --check-workflow)
# so every release archive, workflow trigger filter, and isolation check uses the
# exact same package closure.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)

paths=(
  build.zig
  build.zig.zon
  packages/quickpack
  packages/quickdevice
  packages/qsyaml
  packages/fsopen
  packages/qsenv
  scripts/install-qpk.sh
)

usage() {
  echo "usage: scripts/qpk-source-archive.sh [--prefix=<dir/>] <out.tar.gz> | --print-packages | --check-workflow [workflow.yml]" >&2
  exit 2
}

[[ $# -ge 1 ]] || usage

if [[ "$1" == "--print-packages" ]]; then
  [[ $# -eq 1 ]] || usage
  for p in "${paths[@]}"; do
    if [[ "$p" == packages/* ]]; then
      printf '%s\n' "${p#packages/}"
    fi
  done
  exit 0
fi

if [[ "$1" == "--check-workflow" ]]; then
  [[ $# -le 2 ]] || usage
  wf=${2:-"$repo_root/.github/workflows/release-qpk.yml"}
  [[ -f "$wf" ]] || { echo "qpk-source-archive: missing workflow file: $wf" >&2; exit 1; }
  wf_paths=$(awk '
    /^on:[[:space:]]*$/ { in_on=1; in_pr=0; in_paths=0; next }
    /^[^[:space:]#]/ { in_on=0; in_pr=0; in_paths=0 }
    in_on && /^  pull_request:[[:space:]]*$/ { in_pr=1; in_paths=0; next }
    in_on && /^  [^[:space:]#]/ { in_pr=0; in_paths=0 }
    in_pr && /^    paths:[[:space:]]*$/ { in_paths=1; next }
    in_pr && /^    [^[:space:]#]/ { in_paths=0 }
    in_paths && /^      -[[:space:]]+/ {
      val=$0
      sub(/^      -[[:space:]]+/, "", val)
      sub(/[[:space:]]*#.*$/, "", val)
      sub(/[[:space:]]+$/, "", val)
      if ((val ~ /^'\''.*'\''$/) || (val ~ /^".*"$/)) {
        val = substr(val, 2, length(val) - 2)
      }
      print val
    }
  ' "$wf")
  missing=0
  for p in "${paths[@]}"; do
    if [[ "$p" == packages/* ]]; then
      want="${p}/**"
      if ! grep -Fxq "$want" <<<"$wf_paths"; then
        echo "qpk-source-archive: workflow $wf on.pull_request.paths missing '$want'" >&2
        missing=1
      fi
    fi
  done
  exit "$missing"
fi

prefix_val=""
if [[ "$1" == --prefix=* ]]; then
  prefix_val="${1#--prefix=}"
  [[ -n "$prefix_val" && "$prefix_val" == */ ]] || usage
  shift
elif [[ "$1" == "--prefix" ]]; then
  [[ $# -ge 3 && -n "$2" && "$2" == */ ]] || usage
  prefix_val="$2"
  shift 2
fi

[[ $# -eq 1 && -n "$1" && "$1" != --* ]] || usage
out="$1"

if [[ -n "$prefix_val" ]]; then
  git -C "$repo_root" archive --format=tar.gz --prefix="$prefix_val" HEAD -- "${paths[@]}" > "$out"
else
  git -C "$repo_root" archive --format=tar.gz HEAD -- "${paths[@]}" > "$out"
fi
