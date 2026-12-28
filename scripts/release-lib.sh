#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single-owner release verification, checksum, signing, and summary helpers shared
# across Quicksilver release scripts (`scripts/prepare-qpk-release.sh` and
# `scripts/prepare-mlx-wheel-release.sh`).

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

# Verify that packages/quickpack/release-key.sha256, scripts/install-qpk.sh, and
# docs/QUICKPACK-SUPPORT.md all agree on the pinned publisher public-key DER SHA-256
# and print that 64-char hex fingerprint.
qs_release_verify_pinned_key_consistency() {
  local caller="$1" repo_root="${2:-.}"
  local key_file_pin pinned
  key_file_pin=$(tr -d '[:space:]' < "$repo_root/packages/quickpack/release-key.sha256")
  [[ "$key_file_pin" =~ ^[0-9a-f]{64}$ ]] || {
    echo "${caller}: invalid fingerprint in packages/quickpack/release-key.sha256: '$key_file_pin'" >&2
    return 1
  }
  pinned=$(awk -F"'" '/^pinned_key_sha256 = / {print $2; exit}' "$repo_root/scripts/install-qpk.sh")
  [[ "$pinned" =~ ^[0-9a-f]{64}$ ]] || {
    echo "${caller}: invalid pinned_key_sha256 in scripts/install-qpk.sh: '$pinned'" >&2
    return 1
  }
  if [[ "$pinned" != "$key_file_pin" ]]; then
    echo "${caller}: scripts/install-qpk.sh ($pinned) disagrees with packages/quickpack/release-key.sha256 ($key_file_pin)" >&2
    return 1
  fi
  grep -Fq "$pinned" "$repo_root/docs/QUICKPACK-SUPPORT.md" || {
    echo "${caller}: docs/QUICKPACK-SUPPORT.md does not match pinned_key_sha256 ($pinned)" >&2
    return 1
  }
  printf '%s\n' "$pinned"
}

# Emit normalized PEM public key to <out_release_pem> and verify its DER SHA-256
# matches <expected_pin>.
qs_release_emit_verified_public_pem() {
  local caller="$1" public_pem_file="$2" out_release_pem="$3" expected_pin="$4"
  [[ -s "$public_pem_file" ]] || {
    echo "${caller}: missing or empty public PEM file: $public_pem_file" >&2
    return 1
  }
  openssl pkey -pubin -in "$public_pem_file" -outform PEM -out "$out_release_pem"
  [[ -s "$out_release_pem" ]] || {
    echo "${caller}: failed to emit $out_release_pem" >&2
    return 1
  }
  local actual
  actual=$(openssl pkey -pubin -in "$out_release_pem" -outform DER | qs_release_sha256_stdin)
  if [[ "$actual" != "$expected_pin" ]]; then
    echo "::error::QPK_RELEASE_PUBLIC_PEM fingerprint ($actual) disagrees with pinned key ($expected_pin)" >&2
    return 1
  fi
}

# Compute deterministic LC_ALL=C-sorted SHA256SUMS for the listed basenames in <dist_dir>.
# If <sign_key_pem> is non-empty, sign SHA256SUMS with OpenSSL SHA-256 (matching
# packages/quickpack/src/publish_release.zig) into SHA256SUMS.sig and self-verify
# against <release_pem>.
qs_release_write_checksums_and_sign() {
  local caller="$1" dist_dir="$2" sign_key_pem="$3" release_pem="$4"
  shift 4
  [[ "$#" -gt 0 ]] || {
    echo "${caller}: no files given for SHA256SUMS" >&2
    return 1
  }
  local sorted_names=()
  while IFS= read -r name; do
    [[ -n "$name" ]] && sorted_names+=("$name")
  done < <(printf '%s\n' "$@" | LC_ALL=C sort -u)

  local sums_path="$dist_dir/SHA256SUMS"
  : > "$sums_path"
  local name digest
  for name in "${sorted_names[@]}"; do
    [[ -s "$dist_dir/$name" ]] || {
      echo "${caller}: missing or empty release asset for SHA256SUMS: $dist_dir/$name" >&2
      return 1
    }
    digest=$(qs_release_sha256_file "$dist_dir/$name")
    printf '%s  %s\n' "$digest" "$name" >> "$sums_path"
  done

  if [[ -n "$sign_key_pem" ]]; then
    [[ -s "$sign_key_pem" ]] || {
      echo "${caller}: missing or empty signing key: $sign_key_pem" >&2
      return 1
    }
    [[ -s "$release_pem" ]] || {
      echo "${caller}: signing requires verified release.pem: $release_pem" >&2
      return 1
    }
    local sig_path="$dist_dir/SHA256SUMS.sig"
    openssl dgst -sha256 -sign "$sign_key_pem" -out "$sig_path" "$sums_path"
    openssl dgst -sha256 -verify "$release_pem" -signature "$sig_path" "$sums_path" >/dev/null || {
      echo "${caller}: SHA256SUMS.sig failed verification against $release_pem" >&2
      return 1
    }
  fi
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
