#!/usr/bin/env bash
# Single owner for pinned archive downloads in CI workflows.
# Usage: scripts/ci/fetch-pinned.sh <https-url> <sha256-hex> <out-path>
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "usage: $0 <https-url> <sha256-hex> <out-path>" >&2
  exit 2
fi

url="$1"
sha256="$2"
out="$3"

case "$url" in
  https://*) ;;
  *)
    echo "fetch-pinned: URL must start with https:// (got: $url)" >&2
    exit 2
    ;;
esac

if [[ ! "$sha256" =~ ^[0-9a-f]{64}$ ]]; then
  echo "fetch-pinned: SHA256 must be 64 lowercase hex characters (got: '$sha256')" >&2
  exit 2
fi

if [ -z "$out" ] || [ -d "$out" ] || [ -L "$out" ]; then
  echo "fetch-pinned: invalid output path: '$out'" >&2
  exit 2
fi

out_dir="$(dirname "$out")"
out_base="$(basename "$out")"
if [ ! -d "$out_dir" ]; then
  echo "fetch-pinned: parent directory does not exist: '$out_dir'" >&2
  exit 2
fi

tmp="$(mktemp "${out_dir}/.${out_base}.XXXXXX")"
cleanup() {
  if [ -n "${tmp:-}" ]; then
    rm -f -- "$tmp"
  fi
}
trap cleanup EXIT

curl -fsSL --proto '=https' --tlsv1.2 \
  --retry 5 --retry-all-errors --retry-delay 5 --connect-timeout 20 \
  -o "$tmp" -- "$url"

if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "$tmp" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  actual="$(shasum -a 256 "$tmp" | awk '{print $1}')"
else
  echo "fetch-pinned: neither sha256sum nor shasum is available" >&2
  exit 1
fi

if [ "$actual" != "$sha256" ]; then
  echo "fetch-pinned: SHA256 mismatch for $url (expected $sha256, got $actual)" >&2
  exit 1
fi

mv -f -- "$tmp" "$out"
tmp=""
