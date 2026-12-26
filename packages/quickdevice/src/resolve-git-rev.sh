#!/bin/sh
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single owner of repo-root-verified git HEAD resolution for build-time metadata
# (shared by packages/quickpack/build.zig, packages/quickserve/build.zig, and root build.zig).
# Note: records the checked-out HEAD commit (clean or dirty tree); pass -Dqsrv-commit=<id>
# if a build needs an explicit custom identifier.
#
# Usage:
#   resolve-git-rev.sh qpk  <pkg_dir> <out_zig> <required_zig_version>
#   resolve-git-rev.sh qsrv <pkg_dir> <out_zig> <quickpack_yaml> [override_commit]
set -eu

unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES

mode="${1:?missing mode (qpk|qsrv)}"
pkg_dir="${2:?missing pkg_dir}"
out_zig="${3:?missing out_zig}"
arg4="${4:?missing 4th arg}"
override="${5:-}"

case "$mode" in
  qpk)
    prefix="$(git -C "$pkg_dir" rev-parse --show-prefix 2>/dev/null || true)"
    top="$(git -C "$pkg_dir" rev-parse --show-toplevel 2>/dev/null || true)"
    if [ "$prefix" = "packages/quickpack/" ] && [ -f "$top/packages/backends/quickmetal/quickpack.yaml" ]; then
      rev="$(git -C "$pkg_dir" rev-parse HEAD 2>/dev/null || true)"
    else
      rev="main"
    fi
    case "$rev" in
      [0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]) ;;
      [0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]) ;;
      *) rev="main" ;;
    esac
    printf 'pub const host_metal_backend_rev: []const u8 = "%s";\npub const required_zig_version: []const u8 = "%s";\n' "$rev" "$arg4" > "$out_zig"
    ;;
  qsrv)
    ver="$(awk '/^  version:[[:space:]]*/ { gsub(/"/, "", $2); print $2; exit }' "$arg4")"
    case "$ver" in
      *[!0-9.]*|"")
        echo "resolve-git-rev.sh: invalid version '$ver' in $arg4" >&2
        exit 1
        ;;
    esac
    if [ -n "$override" ]; then
      case "$override" in
        *[!0-9A-Za-z._+-]*)
          echo "resolve-git-rev.sh: invalid qsrv-commit override '$override'" >&2
          exit 1
          ;;
      esac
      rev="$override"
    else
      prefix="$(git -C "$pkg_dir" rev-parse --show-prefix 2>/dev/null || true)"
      top="$(git -C "$pkg_dir" rev-parse --show-toplevel 2>/dev/null || true)"
      if [ "$prefix" = "packages/quickserve/" ] &&
         [ -f "$top/packages/quickpack/quickpack.yaml" ] &&
         [ -f "$top/packages/quickserve/quickpack.yaml" ]; then
        rev="$(git -C "$pkg_dir" rev-parse --short=12 HEAD 2>/dev/null || true)"
      else
        rev="unknown"
      fi
      case "$rev" in
        [0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]*) ;;
        *) rev="unknown" ;;
      esac
    fi
    printf 'pub const version: []const u8 = "%s";\npub const git_commit: []const u8 = "%s";\n' "$ver" "$rev" > "$out_zig"
    ;;
  *)
    echo "resolve-git-rev.sh: unknown mode '$mode'" >&2
    exit 2
    ;;
esac
