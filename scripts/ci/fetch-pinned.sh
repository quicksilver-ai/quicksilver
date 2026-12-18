#!/usr/bin/env bash
# Single owner for pinned archive downloads in CI workflows.
# Usage:
#   scripts/ci/fetch-pinned.sh <name> [out-path]
#   scripts/ci/fetch-pinned.sh --sha256 <name>
#   scripts/ci/fetch-pinned.sh --list
# Resolves (<name>, <host>) from scripts/ci/pins.tsv, downloads into a 0600 temp
# file beside OUT, verifies SHA-256, and moves into place atomically.
set -euo pipefail

script_dir="$(cd "$(dirname -- "$0")" && pwd)"
pins_file="${FETCH_PINNED_PINS_FILE:-${script_dir}/pins.tsv}"
host="${FETCH_PINNED_HOST:-$(uname -s)-$(uname -m)}"

mode="fetch"
if [ "$#" -ge 1 ] && [ "$1" = "--sha256" ]; then
  mode="sha256"
  shift
elif [ "$#" -ge 1 ] && [ "$1" = "--list" ]; then
  mode="list"
  shift
fi

pin_name=""
out=""
case "$mode" in
  list)
    if [ "$#" -ne 0 ]; then
      echo "usage: $0 --list" >&2
      exit 2
    fi
    ;;
  sha256)
    if [ "$#" -ne 1 ]; then
      echo "usage: $0 --sha256 <name>" >&2
      exit 2
    fi
    pin_name="$1"
    ;;
  fetch)
    if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
      echo "usage: $0 <name> [out-path]" >&2
      exit 2
    fi
    pin_name="$1"
    out="${2:-}"
    ;;
esac

if [ "$mode" != "list" ]; then
  if [ -z "$pin_name" ] || [[ "$pin_name" == *$'\n'* ]] || [[ ! "$pin_name" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
    echo "fetch-pinned: invalid pin name: '$pin_name'" >&2
    exit 2
  fi
fi

if [ ! -f "$pins_file" ] || [ ! -r "$pins_file" ]; then
  echo "fetch-pinned: pins file missing or unreadable: '$pins_file'" >&2
  exit 2
fi

tab=$'\t'
header_seen=0
row_count=0
url=""
sha256=""
any_url=""
any_sha256=""
seen_keys="|"
list_lines=""
line_no=0

while IFS= read -r raw_line || [ -n "$raw_line" ]; do
  line_no=$((line_no + 1))
  line="${raw_line%$'\r'}"
  if [ -z "$line" ] || [[ "$line" == \#* ]]; then
    continue
  fi
  if [ "$header_seen" -eq 0 ]; then
    if [ "$line" != "name${tab}host${tab}url${tab}sha256" ]; then
      echo "fetch-pinned: ${pins_file}:${line_no}: invalid header (expected name<TAB>host<TAB>url<TAB>sha256)" >&2
      exit 2
    fi
    header_seen=1
    continue
  fi

  # Split strictly on tabs and verify exact 4-column count.
  rest="$line"
  c1="${rest%%"$tab"*}"
  [ "$c1" != "$rest" ] || { echo "fetch-pinned: ${pins_file}:${line_no}: expected 4 tab-separated columns" >&2; exit 2; }
  rest="${rest#*"$tab"}"
  c2="${rest%%"$tab"*}"
  [ "$c2" != "$rest" ] || { echo "fetch-pinned: ${pins_file}:${line_no}: expected 4 tab-separated columns" >&2; exit 2; }
  rest="${rest#*"$tab"}"
  c3="${rest%%"$tab"*}"
  [ "$c3" != "$rest" ] || { echo "fetch-pinned: ${pins_file}:${line_no}: expected 4 tab-separated columns" >&2; exit 2; }
  c4="${rest#*"$tab"}"
  case "$c4" in
    *"$tab"*)
      echo "fetch-pinned: ${pins_file}:${line_no}: expected 4 tab-separated columns (found extra tab)" >&2
      exit 2
      ;;
  esac

  if [ -z "$c1" ] || [ -z "$c2" ] || [ -z "$c3" ] || [ -z "$c4" ]; then
    echo "fetch-pinned: ${pins_file}:${line_no}: empty field in pins row" >&2
    exit 2
  fi
  if [[ ! "$c1" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
    echo "fetch-pinned: ${pins_file}:${line_no}: invalid pin name '$c1'" >&2
    exit 2
  fi
  if [[ ! "$c2" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "fetch-pinned: ${pins_file}:${line_no}: invalid host '$c2'" >&2
    exit 2
  fi
  case "$c3" in
    https://*) ;;
    *)
      echo "fetch-pinned: ${pins_file}:${line_no}: URL must start with https:// (got: $c3)" >&2
      exit 2
      ;;
  esac
  if [ "${#c4}" -ne 64 ] || [[ ! "$c4" =~ ^[0-9a-f]{64}$ ]]; then
    echo "fetch-pinned: ${pins_file}:${line_no}: SHA256 must be 64 lowercase hex characters (got: '$c4')" >&2
    exit 2
  fi

  key="${c1}|${c2}"
  case "$seen_keys" in
    *"|${key}|"*)
      echo "fetch-pinned: ${pins_file}:${line_no}: duplicate (name, host) row '${c1}' '${c2}'" >&2
      exit 2
      ;;
  esac
  seen_keys="${seen_keys}${key}|"
  row_count=$((row_count + 1))

  if [ "$mode" = "list" ]; then
    list_lines="${list_lines}${c1}${tab}${c2}"$'\n'
  elif [ "$c1" = "$pin_name" ] && [ "$c2" = "$host" ]; then
    url="$c3"
    sha256="$c4"
  elif [ "$c1" = "$pin_name" ] && [ "$c2" = "any" ]; then
    any_url="$c3"
    any_sha256="$c4"
  fi
done < "$pins_file"

if [ "$header_seen" -ne 1 ] || [ "$row_count" -eq 0 ]; then
  echo "fetch-pinned: ${pins_file}: missing header or rows" >&2
  exit 2
fi

if [ "$mode" = "list" ]; then
  printf '%s' "$list_lines"
  exit 0
fi

if [ -z "$url" ] && [ -n "$any_url" ]; then
  url="$any_url"
  sha256="$any_sha256"
fi

if [ -z "$url" ]; then
  echo "fetch-pinned: no pin entry for name='${pin_name}' host='${host}' in '${pins_file}'" >&2
  exit 2
fi

if [ "$mode" = "sha256" ]; then
  printf '%s\n' "$sha256"
  exit 0
fi

url_path="${url%%\?*}"
url_path="${url_path%%#*}"
archive_name="$(basename -- "$url_path")"
if [ -z "$archive_name" ] || [ "$archive_name" = "." ] || [ "$archive_name" = ".." ] || [[ "$archive_name" == */* ]]; then
  archive_name="archive.bin"
fi

if [ -z "$out" ]; then
  out="$archive_name"
fi

reject_invalid_out() {
  local target="$1"
  if [ -z "$target" ] || [ -L "$target" ] || [ -d "$target" ]; then
    return 0
  fi
  if [ -e "$target" ] && [ ! -f "$target" ]; then
    return 0
  fi
  return 1
}

if reject_invalid_out "$out"; then
  echo "fetch-pinned: invalid output path (empty, symlink, directory, or non-regular file): '$out'" >&2
  exit 2
fi

out_dir="$(dirname -- "$out")"
out_base="$(basename -- "$out")"
if [ ! -d "$out_dir" ]; then
  echo "fetch-pinned: parent directory does not exist: '$out_dir'" >&2
  exit 2
fi

tmp="$(mktemp "${out_dir}/.${out_base}.XXXXXX")"
cache_tmp=""
curl_pid=""
cleanup() {
  if [ -n "${curl_pid:-}" ]; then
    kill "$curl_pid" 2>/dev/null || true
    wait "$curl_pid" 2>/dev/null || true
    curl_pid=""
  fi
  if [ -n "${tmp:-}" ]; then
    rm -f -- "$tmp"
    tmp=""
  fi
  if [ -n "${cache_tmp:-}" ]; then
    rm -f -- "$cache_tmp"
    cache_tmp=""
  fi
}
trap cleanup EXIT
trap 'cleanup; exit 143' TERM
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 129' HUP

compute_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -- "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -- "$1" | awk '{print $1}'
  else
    echo "fetch-pinned: neither sha256sum nor shasum is available" >&2
    return 1
  fi
}

resolve_cache_root() {
  local raw="$1"
  [[ "$raw" == /* ]] || return 1
  case "/${raw}/" in
    */../*) return 1 ;;
  esac
  if [ -d "$raw" ]; then
    local phys
    phys="$(cd -P -- "$raw" 2>/dev/null && pwd -P)" || return 1
    [ "$phys" != "/" ] || return 1
    printf '%s' "$phys"
    return 0
  fi
  local cur="$raw" suffix=""
  while [ "$cur" != "/" ] && [[ "$cur" == */ ]]; do
    cur="${cur%/}"
  done
  while [ ! -d "$cur" ] && [ "$cur" != "/" ]; do
    local base="${cur##*/}"
    if [ "$base" = "." ] || [ "$base" = ".." ] || [ -z "$base" ]; then
      return 1
    fi
    suffix="/${base}${suffix}"
    cur="${cur%/*}"
    [ -n "$cur" ] || cur="/"
  done
  local phys_anc
  phys_anc="$(cd -P -- "$cur" 2>/dev/null && pwd -P)" || return 1
  local resolved
  if [ "$phys_anc" = "/" ]; then
    resolved="$suffix"
  else
    resolved="${phys_anc}${suffix}"
  fi
  [ -n "$resolved" ] && [ "$resolved" != "/" ] || return 1
  printf '%s' "$resolved"
}

cache_dir=""
cache_file=""
if [ -n "${RUNNER_TOOL_CACHE:-}" ]; then
  if cache_root="$(resolve_cache_root "$RUNNER_TOOL_CACHE")"; then
    cache_dir="${cache_root}/qs-pinned/${sha256}"
    mkdir -p "$cache_dir"
    cache_file="${cache_dir}/${archive_name}"
    if [ -L "$cache_file" ] || [ -d "$cache_file" ]; then
      rm -rf -- "$cache_file"
    elif [ -e "$cache_file" ] && [ ! -f "$cache_file" ]; then
      rm -f -- "$cache_file"
    elif [ -f "$cache_file" ]; then
      cached_sha="$(compute_sha256 "$cache_file")"
      if [ "$cached_sha" = "$sha256" ]; then
        cp -f -- "$cache_file" "$tmp"
        if reject_invalid_out "$out"; then
          echo "fetch-pinned: output path changed to symlink, directory, or non-regular file: '$out'" >&2
          exit 1
        fi
        mv -f -- "$tmp" "$out"
        tmp=""
        exit 0
      fi
      echo "fetch-pinned: corrupt cache entry for $pin_name ($cache_file: expected $sha256, got $cached_sha); deleting and re-downloading" >&2
      rm -f -- "$cache_file"
    fi
  else
    echo "fetch-pinned: ignoring invalid RUNNER_TOOL_CACHE (must be an absolute non-root path): '$RUNNER_TOOL_CACHE'" >&2
  fi
fi

dl_target="$tmp"
if [ -n "$cache_file" ]; then
  cache_tmp="$(mktemp "${cache_dir}/.${archive_name}.XXXXXX")"
  dl_target="$cache_tmp"
fi

max_attempts=3
actual=""
last_failure="download"
verified=0
for attempt in $(seq 1 "$max_attempts"); do
  : > "$dl_target"
  curl -fsSL --proto '=https' --tlsv1.2 \
      --retry 5 --retry-all-errors --retry-delay 5 --connect-timeout 20 \
      --speed-limit 1024 --speed-time 30 --max-time 600 \
      -o "$dl_target" -- "$url" &
  curl_pid=$!
  if wait "$curl_pid"; then
    curl_pid=""
    actual="$(compute_sha256 "$dl_target")"
    if [ "$actual" = "$sha256" ]; then
      verified=1
      break
    fi
    last_failure="sha256"
    echo "fetch-pinned: attempt ${attempt}/${max_attempts}: SHA256 mismatch for $pin_name ($url: expected $sha256, got $actual)" >&2
  else
    curl_pid=""
    last_failure="download"
    echo "fetch-pinned: attempt ${attempt}/${max_attempts}: download failed for $pin_name ($url)" >&2
  fi
  if [ "$attempt" -lt "$max_attempts" ]; then
    sleep 1
  fi
done

if [ "$verified" -ne 1 ]; then
  if [ "$last_failure" = "sha256" ]; then
    echo "fetch-pinned: failed after ${max_attempts} attempts for $pin_name ($url; last SHA256 mismatch: expected $sha256, got $actual)" >&2
  else
    echo "fetch-pinned: failed after ${max_attempts} attempts for $pin_name ($url; last attempt download failed)" >&2
  fi
  exit 1
fi

if [ -n "$cache_file" ]; then
  mv -f -- "$cache_tmp" "$cache_file"
  cache_tmp=""
  cp -f -- "$cache_file" "$tmp"
fi

if reject_invalid_out "$out"; then
  echo "fetch-pinned: output path changed to symlink, directory, or non-regular file: '$out'" >&2
  exit 1
fi

mv -f -- "$tmp" "$out"
tmp=""
