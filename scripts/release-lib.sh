#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Helpers that the release scripts share (`scripts/prepare-qpk-release.sh`,
# `scripts/publish-prepared-release.sh` and `scripts/prepare-mlx-wheel-release.sh`).
#
# `SHA256SUMS` formatting lives in the single Zig owner `packages/quickpack/src/release_sums.zig`
# (used by `qpk publish` and `zig build qpk-release-sums`).

qs_release_sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

qs_release_sha256_stdin() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  else
    shasum -a 256 | awk '{print $1}'
  fi
}

# Print "<keytype> <key>" of every key in packages/quickpack/release-keys.pub, one per line. Fail if
# scripts/install-qpk.sh has other keys, or if docs/QUICKPACK-SUPPORT.md does not name one of them.
qs_release_keys() {
  local caller="$1" repo_root="${2:-.}"
  local keys installer_keys key
  keys=$(awk '/^ssh-/ {print $1, $2}' "$repo_root/packages/quickpack/release-keys.pub")
  [[ -n "$keys" ]] || {
    echo "${caller}: no key in packages/quickpack/release-keys.pub" >&2
    return 1
  }
  installer_keys=$(awk '/^ssh-/ {print $1, $2}' "$repo_root/scripts/install-qpk.sh")
  if [[ "$installer_keys" != "$keys" ]]; then
    echo "${caller}: the keys in scripts/install-qpk.sh are not those of packages/quickpack/release-keys.pub" >&2
    return 1
  fi
  while IFS= read -r key; do
    grep -Fq "$key" "$repo_root/docs/QUICKPACK-SUPPORT.md" || {
      echo "${caller}: docs/QUICKPACK-SUPPORT.md does not name the release key '$key'" >&2
      return 1
    }
  done <<< "$keys"
  printf '%s\n' "$keys"
}

# Append a Markdown asset table to <summary_file>.
qs_release_write_summary_table() {
  local heading="$1" dist_dir="$2" summary_file="$3"
  shift 3
  {
    echo "### $heading"
    echo ""
    echo "| Asset | Bytes | SHA-256 |"
    echo "| --- | ---: | --- |"
    local name path bytes digest
    for name in "$@"; do
      path="$dist_dir/$name"
      bytes=$(wc -c < "$path" | tr -d ' ')
      digest=$(qs_release_sha256_file "$path")
      echo "| \`$name\` | $bytes | \`$digest\` |"
    done
  } >> "$summary_file"
}
