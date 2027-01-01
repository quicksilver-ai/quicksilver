#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single owner of the source-archive path lists of the Quickpack (qpk) and quickserve (qsrv) releases.
# Called by .github/workflows/release-qpk.yml and scripts/test-qpk-installer.sh
# (--prefix, --print-packages, --check-workflow) so every release archive,
# workflow trigger filter, and isolation check uses the exact same package closure.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
paths_tsv="$repo_root/packages/quickpack/qpk-paths.tsv"

[[ -f "$paths_tsv" ]] || { echo "qpk-source-archive: missing $paths_tsv" >&2; exit 1; }

paths=()
qsrv_paths=()
qpk_packages=()
while IFS=$'\t' read -r sec rel extra; do
  [[ -z "$sec" || "$sec" == \#* ]] && continue
  if [[ -z "$rel" || -n "$extra" ]]; then
    echo "qpk-source-archive: malformed row in $paths_tsv: $sec" >&2
    exit 1
  fi
  case "$sec" in
    qpk_archive) paths+=("$rel") ;;
    qpk_packages) qpk_packages+=("$rel") ;;
    qsrv_files) qsrv_paths+=("$rel") ;;
    *) ;; # isKnownQpkPathsSection in packages/quickpack/src/manifest.zig owns the list of sections
  esac
done < "$paths_tsv"

[[ "${#paths[@]}" -gt 0 ]] || { echo "qpk-source-archive: no qpk_archive entries in $paths_tsv" >&2; exit 1; }
[[ "${#qsrv_paths[@]}" -gt 0 ]] || { echo "qpk-source-archive: no qsrv_files entries in $paths_tsv" >&2; exit 1; }
[[ "${#qpk_packages[@]}" -gt 0 ]] || { echo "qpk-source-archive: no qpk_packages entries in $paths_tsv" >&2; exit 1; }

usage() {
  echo "usage: scripts/qpk-source-archive.sh [--package=quickpack|quickserve] [--prefix=<dir/>] <out.tar.gz> | --print-packages | --check-workflow [workflow.yml]" >&2
  exit 2
}

[[ $# -ge 1 ]] || usage

if [[ "$1" == "--print-packages" ]]; then
  [[ $# -eq 1 ]] || usage
  for p in "${qpk_packages[@]}"; do
    printf '%s\n' "${p#packages/}"
  done
  exit 0
fi

if [[ "$1" == "--check-workflow" ]]; then
  [[ $# -le 2 ]] || usage
  wf=${2:-"$repo_root/.github/workflows/release-qpk.yml"}
  [[ -f "$wf" ]] || { echo "qpk-source-archive: missing workflow file: $wf" >&2; exit 1; }
  qsyaml_bin="$repo_root/zig-out/bin/qsyaml-to-json"
  need_build=0
  if [[ ! -x "$qsyaml_bin" ]]; then
    need_build=1
  else
    for src in \
      "$repo_root/packages/qsyaml/src/qsyaml.zig" \
      "$repo_root/packages/qsyaml/src/qs_json.zig" \
      "$repo_root/packages/qsyaml/src/json_cli.zig" \
      "$repo_root/packages/qsyaml/build.zig"; do
      if [[ -e "$src" && "$src" -nt "$qsyaml_bin" ]]; then
        need_build=1
        break
      fi
    done
  fi
  if [[ "$need_build" -eq 1 ]]; then
    (cd "$repo_root" && zig build qsyaml-to-json -Dprecompile-metal=false) >&2 || {
      echo "qpk-source-archive: failed to build qsyaml-to-json" >&2
      exit 1
    }
  fi
  if ! wf_json=$("$qsyaml_bin" < "$wf"); then
    echo "qpk-source-archive: failed to parse workflow YAML with qsyaml-to-json: $wf" >&2
    exit 1
  fi
  wf_paths=$(python3 -c '
import json, sys
doc = json.loads(sys.stdin.read())
if not isinstance(doc, dict):
    sys.exit("workflow root must be a mapping")
on = doc.get("on")
if not isinstance(on, dict):
    sys.exit("workflow missing on mapping")
push = on.get("push")
if not isinstance(push, dict):
    sys.exit("workflow missing on.push mapping")
paths = push.get("paths")
if not isinstance(paths, list):
    sys.exit("workflow missing on.push.paths sequence")
for item in paths:
    if not isinstance(item, str):
        sys.exit(f"workflow on.push.paths entry must be a string, got {type(item).__name__}")
    print(item)
' <<<"$wf_json") || {
    echo "qpk-source-archive: invalid on.push.paths structure in $wf" >&2
    exit 1
  }
  missing=0
  for p in "${qpk_packages[@]}"; do
    want="${p}/**"
    if ! grep -Fxq "$want" <<<"$wf_paths"; then
      echo "qpk-source-archive: workflow $wf on.push.paths missing '$want'" >&2
      missing=1
    fi
  done
  if ! grep -Fxq "packages/quickpack/qpk-paths.tsv" <<<"$wf_paths"; then
    echo "qpk-source-archive: workflow $wf on.push.paths missing 'packages/quickpack/qpk-paths.tsv'" >&2
    missing=1
  fi
  exit "$missing"
fi

if [[ "$1" == --package=* ]]; then
  case "${1#--package=}" in
    quickpack) ;;
    quickserve) paths=("${qsrv_paths[@]}") ;;
    *) usage ;;
  esac
  shift
  [[ $# -ge 1 ]] || usage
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
