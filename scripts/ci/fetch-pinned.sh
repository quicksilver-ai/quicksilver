#!/usr/bin/env bash
# Single owner for pinned CI archive downloads and toolchains.
# Usage:
#   scripts/ci/fetch-pinned.sh [--host <host>] [--offline] <name> [out-path]
#   scripts/ci/fetch-pinned.sh [--host <host>] --sha256 <name>
#   scripts/ci/fetch-pinned.sh [--host <host>] --cache-dir <name>
#   scripts/ci/fetch-pinned.sh --verify <name>
#   scripts/ci/fetch-pinned.sh --verify-only <name>
#   scripts/ci/fetch-pinned.sh --probe-rejects <name>
#   scripts/ci/fetch-pinned.sh --list
# Always reads scripts/ci/pins.tsv and packages/quickgroup-common/metal_toolchain.tsv (no env-var override).
set -euo pipefail

script_dir="$(cd "$(dirname -- "$0")" && pwd)"
# It has the Metal check and the row reader. They are in the package so that a build without this repository can use them.
# shellcheck source=packages/quickgroup-common/metal_toolchain.sh
source "${script_dir}/../../packages/quickgroup-common/metal_toolchain.sh"
pins_file="${script_dir}/pins.tsv"
host="$(uname -s)-$(uname -m)"
host_set=0
offline=0

mode="fetch"
mode_set=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --sha256|--cache-dir|--verify|--verify-only|--probe-rejects|--list)
      if [ "$mode_set" -ne 0 ]; then
        echo "fetch-pinned: cannot combine multiple mode flags" >&2
        exit 2
      fi
      mode="${1#--}"
      mode_set=1
      shift
      ;;
    --offline)
      if [ "$offline" -ne 0 ]; then
        echo "fetch-pinned: duplicate --offline flag" >&2
        exit 2
      fi
      offline=1
      shift
      ;;
    --host)
      if [ "$host_set" -ne 0 ]; then
        echo "fetch-pinned: duplicate --host flag" >&2
        exit 2
      fi
      if [ "$#" -lt 2 ]; then
        echo "fetch-pinned: --host requires a host value" >&2
        exit 2
      fi
      host="$2"
      host_set=1
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "fetch-pinned: unknown option: '$1'" >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

if [ "$host_set" -ne 0 ]; then
  if [ -z "$host" ] || [[ "$host" == *$'\n'* ]] || [[ ! "$host" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || [ "$host" = "any" ]; then
    echo "fetch-pinned: invalid --host value: '$host'" >&2
    exit 2
  fi
  if [ "$mode" = "verify" ] || [ "$mode" = "verify-only" ] || [ "$mode" = "probe-rejects" ] || [ "$mode" = "list" ]; then
    echo "fetch-pinned: --host is only supported for archive operations (got --${mode})" >&2
    exit 2
  fi
fi

if [ "$offline" -ne 0 ] && [ "$mode" != "fetch" ]; then
  echo "fetch-pinned: --offline cannot be combined with --${mode}" >&2
  exit 2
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
  cache-dir|verify|verify-only|probe-rejects)
    if [ "$#" -ne 1 ]; then
      echo "usage: $0 --${mode} <name>" >&2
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
  check_pin_name "$pin_name"
fi

validate_archive_url_list() {
  local raw="$1" rest="$1" item seen="|"
  if [ -z "$raw" ] || [[ "$raw" == ,* ]] || [[ "$raw" == *, ]] || [[ "$raw" == *,,* ]]; then
    return 1
  fi
  while [ -n "$rest" ]; do
    if [[ "$rest" == *,* ]]; then
      item="${rest%%,*}"
      rest="${rest#*,}"
    else
      item="$rest"
      rest=""
    fi
    case "$item" in
      https://*) ;;
      *) return 1 ;;
    esac
    case "$item" in
      *[[:space:]]*) return 1 ;;
    esac
    case "$seen" in
      *"|${item}|"*) return 1 ;;
    esac
    seen="${seen}${item}|"
  done
  return 0
}

validate_llvm_aot_pin() {
  local raw="$1" major targets rest item seen=","
  if [[ "$raw" != *:* ]]; then
    return 1
  fi
  major="${raw%%:*}"
  targets="${raw#*:}"
  if [[ ! "$major" =~ ^[1-9][0-9]*$ ]]; then
    return 1
  fi
  if [ -z "$targets" ] || [[ "$targets" == ,* ]] || [[ "$targets" == *, ]] || [[ "$targets" == *,,* ]]; then
    return 1
  fi
  rest="$targets"
  while [ -n "$rest" ]; do
    if [[ "$rest" == *,* ]]; then
      item="${rest%%,*}"
      rest="${rest#*,}"
    else
      item="$rest"
      rest=""
    fi
    if [[ ! "$item" =~ ^(sm_[0-9]+|gfx[0-9a-z]+)$ ]]; then
      return 1
    fi
    case "$seen" in
      *",${item},"*) return 1 ;;
    esac
    seen="${seen}${item},"
  done
  return 0
}

# Row check for pins.tsv: check_ci_row <file:line> <name> <kind> <source> <pin>
check_ci_row() {
  local at="$1" c1="$2" c3="$3" c4="$4" c5="$5"
  case "$c3" in
    archive)
      if ! validate_archive_url_list "$c4"; then
        echo "fetch-pinned: ${at}: archive source URL must start with https:// (unique comma-separated list, got: $c4)" >&2
        exit 2
      fi
      if [ "${#c5}" -ne 64 ] || [[ ! "$c5" =~ ^[0-9a-f]{64}$ ]]; then
        echo "fetch-pinned: ${at}: archive SHA256 must be 64 lowercase hex characters (got: '$c5')" >&2
        exit 2
      fi
      ;;
    runner-label)
      if [ "$c4" != "$c1" ]; then
        echo "fetch-pinned: ${at}: runner-label source must equal name (got name='$c1', source='$c4')" >&2
        exit 2
      fi
      if [[ ! "$c5" =~ ^[0-9]+:[A-Za-z0-9._/@-]+$ ]]; then
        echo "fetch-pinned: ${at}: runner-label pin must be <run-id>:<image-version> (got: '$c5')" >&2
        exit 2
      fi
      ;;
    llvm-aot-toolchain)
      if [[ "$c4" != /* ]] || [ "$c4" = "/" ] || [[ "$c4" == *#* ]]; then
        echo "fetch-pinned: ${at}: llvm-aot-toolchain source must be a plain absolute bin dir (got: '$c4')" >&2
        exit 2
      fi
      if ! validate_llvm_aot_pin "$c5"; then
        echo "fetch-pinned: ${at}: llvm-aot-toolchain pin must be MAJOR:target1,target2,... with unique sm_*/gfx* targets (got: '$c5')" >&2
        exit 2
      fi
      ;;
    *)
      echo "fetch-pinned: ${at}: unknown pin kind '$c3'" >&2
      exit 2
      ;;
  esac
}

read_pins_file "$pins_file" check_ci_row
read_pins_file "$metal_toolchain_tsv" check_metal_row

if [ "$mode" = "list" ]; then
  printf '%s' "$list_lines"
  exit 0
fi

select_pin "'${pins_file}' or '${metal_toolchain_tsv}'"

verify_llvm_aot_toolchain() {
  local bin_dir="$1" pin_spec="$2" export_env="$3"
  local major="${pin_spec%%:*}" targets="${pin_spec#*:}"
  local clangxx="${bin_dir}/clang++"
  local clang_c="${bin_dir}/clang"
  local lld_bin="${bin_dir}/ld.lld"
  local readobj_bin="${bin_dir}/llvm-readobj"

  local tool
  for tool in "$clangxx" "$clang_c" "$lld_bin" "$readobj_bin"; do
    if [ ! -x "$tool" ]; then
      echo "fetch-pinned: required LLVM AOT tool missing or not executable: '${tool}'" >&2
      return 3
    fi
  done

  local ver_line=""
  ver_line="$("$clangxx" --version 2>/dev/null | head -n 1 | tr -d '\r' || true)"
  if [[ ! "$ver_line" =~ clang[[:space:]]version[[:space:]]${major}\. ]]; then
    echo "fetch-pinned: clang++ major version mismatch in '${clangxx}': expected major ${major}, got '${ver_line}'" >&2
    return 1
  fi

  local f
  for f in "$clangxx" "$clang_c" "$lld_bin" "$readobj_bin" "$ver_line"; do
    case "$f" in
      *$'\t'*|*$'\n'*)
        echo "fetch-pinned: LLVM AOT tool field contains tab or newline" >&2
        return 1
        ;;
    esac
  done

  local ptmp=""
  ptmp="$(mktemp -d "${TMPDIR:-/tmp}/qs-llvm-probe.XXXXXX")"
  printf 'extern "C" __attribute__((global)) void qs_probe(float *x) { x[0] = 1.0f; }\n' > "$ptmp/probe.cu"
  cp "$ptmp/probe.cu" "$ptmp/probe.hip"
  printf '.text\n.globl qs_probe_asm\nqs_probe_asm:\n  s_endpgm\n' > "$ptmp/probe_asm.s"

  local rest="$targets" arch err_out=""
  while [ -n "$rest" ]; do
    if [[ "$rest" == *,* ]]; then
      arch="${rest%%,*}"
      rest="${rest#*,}"
    else
      arch="$rest"
      rest=""
    fi
    case "$arch" in
      sm_*)
        local ptx_out="${ptmp}/probe_${arch}.ptx"
        if ! err_out="$("$clangxx" -x cuda --cuda-device-only --cuda-gpu-arch="$arch" \
            -nocudalib -nocudainc -std=c++14 -O2 -S "$ptmp/probe.cu" -o "$ptx_out" 2>&1)"; then
          echo "fetch-pinned: LLVM AOT CUDA PTX probe failed for target '${arch}': ${err_out}" >&2
          rm -rf "$ptmp"
          return 1
        fi
        if [ ! -s "$ptx_out" ] || ! grep -Fq "qs_probe" "$ptx_out"; then
          echo "fetch-pinned: LLVM AOT CUDA PTX probe produced empty/invalid PTX for target '${arch}'" >&2
          rm -rf "$ptmp"
          return 1
        fi
        ;;
      gfx*)
        local ll_out="${ptmp}/probe_${arch}.ll"
        local obj_out="${ptmp}/probe_${arch}.o"
        local hsaco_out="${ptmp}/probe_${arch}.hsaco"
        if ! err_out="$("$clangxx" -x hip --offload-arch="$arch" -mcode-object-version=6 \
            --cuda-device-only --no-gpu-bundle-output -nogpulib -nogpuinc \
            -std=c++14 -O2 -S -emit-llvm "$ptmp/probe.hip" -o "$ll_out" 2>&1)"; then
          echo "fetch-pinned: LLVM AOT HIP IR probe failed for target '${arch}': ${err_out}" >&2
          rm -rf "$ptmp"
          return 1
        fi
        if [ ! -s "$ll_out" ]; then
          echo "fetch-pinned: LLVM AOT HIP IR probe produced empty output for target '${arch}'" >&2
          rm -rf "$ptmp"
          return 1
        fi
        if ! err_out="$("$clang_c" --target=amdgcn-amd-amdhsa -mcpu="$arch" -mcode-object-version=6 \
            -c -o "$obj_out" "$ptmp/probe_asm.s" 2>&1)"; then
          echo "fetch-pinned: LLVM AOT AMDGPU assemble probe failed for target '${arch}': ${err_out}" >&2
          rm -rf "$ptmp"
          return 1
        fi
        if ! err_out="$("$lld_bin" -shared "$obj_out" -o "$hsaco_out" 2>&1)"; then
          echo "fetch-pinned: LLVM AOT ld.lld link probe failed for target '${arch}': ${err_out}" >&2
          rm -rf "$ptmp"
          return 1
        fi
        if ! err_out="$("$readobj_bin" --file-headers "$hsaco_out" 2>&1)"; then
          echo "fetch-pinned: LLVM AOT llvm-readobj probe failed for target '${arch}': ${err_out}" >&2
          rm -rf "$ptmp"
          return 1
        fi
        ;;
    esac
  done

  rm -rf "$ptmp"

  if [ "$export_env" -eq 1 ]; then
    if [ -n "${GITHUB_PATH:-}" ]; then
      printf '%s\n' "$bin_dir" >> "$GITHUB_PATH"
    fi
    if [ -n "${GITHUB_ENV:-}" ]; then
      printf 'CLANG_BIN=%s\n' "$clangxx" >> "$GITHUB_ENV"
    fi
  fi

  printf '%s\t%s\t%s\t%s\t%s\n' "$clangxx" "$clang_c" "$lld_bin" "$readobj_bin" "$ver_line"
  return 0
}

case "${mode}:${kind}" in
  verify:llvm-aot-toolchain)
    verify_llvm_aot_toolchain "$source_val" "$pin_val" 1
    exit $?
    ;;
  verify-only:llvm-aot-toolchain)
    verify_llvm_aot_toolchain "$source_val" "$pin_val" 0
    exit $?
    ;;
  verify:*|verify-only:*|probe-rejects:*)
    run_metal_mode
    exit $?
    ;;
esac

if [ "$mode" = "sha256" ]; then
  if [ "$kind" != "archive" ]; then
    echo "fetch-pinned: --sha256 is only supported for archive pins (got kind='${kind}' for '${pin_name}')" >&2
    exit 2
  fi
  printf '%s\n' "$pin_val"
  exit 0
fi

resolve_cache_dir() {
  local sha="$1" raw="${RUNNER_TOOL_CACHE:-}" root
  if [ -z "$raw" ]; then
    return 1
  fi
  root="$raw"
  while [ "$root" != "/" ] && [[ "$root" == */ ]]; do
    root="${root%/}"
  done
  if [[ "$root" == /* ]] && [ "$root" != "/" ]; then
    printf '%s/qs-pinned/%s\n' "$root" "$sha"
    return 0
  fi
  return 2
}

if [ "$mode" = "cache-dir" ]; then
  if [ "$kind" != "archive" ]; then
    echo "fetch-pinned: --cache-dir only supports kind 'archive' (pin '${pin_name}' has kind '${kind}')" >&2
    exit 2
  fi
  rc_cd=0
  resolved_cd="$(resolve_cache_dir "$pin_val")" || rc_cd=$?
  if [ "$rc_cd" -ne 0 ]; then
    echo "fetch-pinned: --cache-dir requires RUNNER_TOOL_CACHE to be an absolute non-root path (got '${RUNNER_TOOL_CACHE:-}')" >&2
    exit 2
  fi
  printf '%s\n' "$resolved_cd"
  exit 0
fi

if [ "$kind" = "xcode-metal-toolchain" ]; then
  echo "fetch-pinned: xcode-metal-toolchain pin '${pin_name}' requires --verify" >&2
  exit 2
fi

if [ "$kind" = "llvm-aot-toolchain" ]; then
  echo "fetch-pinned: llvm-aot-toolchain pin '${pin_name}' requires --verify" >&2
  exit 2
fi

if [ "$kind" = "metal-probe-rejects" ]; then
  echo "fetch-pinned: metal-probe-rejects pin '${pin_name}' requires --probe-rejects" >&2
  exit 2
fi

if [ "$kind" = "runner-label" ]; then
  echo "fetch-pinned: runner-label pin '${pin_name}' is only queryable via --list" >&2
  exit 2
fi

urls=()
url_rest="$source_val"
while [ -n "$url_rest" ]; do
  if [[ "$url_rest" == *,* ]]; then
    urls+=("${url_rest%%,*}")
    url_rest="${url_rest#*,}"
  else
    urls+=("$url_rest")
    url_rest=""
  fi
done
num_urls="${#urls[@]}"
url="${urls[0]}"
sha256="$pin_val"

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
http_code_file=""
curl_pid=""
cleanup() {
  if [ -n "${curl_pid:-}" ]; then
    kill "$curl_pid" 2>/dev/null || true
    wait "$curl_pid" 2>/dev/null || true
    curl_pid=""
  fi
  if [ -n "${http_code_file:-}" ]; then
    rm -f -- "$http_code_file"
    http_code_file=""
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

fail_corrupt_cache() {
  local reason="$1"
  local cache_key="qs-pinned-${pin_name}-${sha256}"
  echo "fetch-pinned: corrupt cache entry for ${pin_name} (${reason}: '${cache_file}'); refusing to use cached file. Recovery: remove '${cache_dir}' or delete the Actions cache key '${cache_key}' (gh cache delete ${cache_key})" >&2
  exit 1
}

cache_dir=""
cache_file=""
if [ "$offline" -eq 1 ]; then
  rc_cd=0
  resolved_cd="$(resolve_cache_dir "$sha256")" || rc_cd=$?
  if [ "$rc_cd" -ne 0 ]; then
    echo "fetch-pinned: --offline requires RUNNER_TOOL_CACHE to be an absolute non-root path (got '${RUNNER_TOOL_CACHE:-}')" >&2
    exit 1
  fi
  cache_dir="$resolved_cd"
  cache_file="${cache_dir}/${archive_name}"
  if [ -L "$cache_dir" ] || { [ -e "$cache_dir" ] && [ ! -d "$cache_dir" ]; }; then
    fail_corrupt_cache "cache directory is a symlink or non-directory"
  fi
  if [ -L "$cache_file" ] || [ -d "$cache_file" ] || { [ -e "$cache_file" ] && [ ! -f "$cache_file" ]; }; then
    fail_corrupt_cache "symlink, directory, or non-regular file"
  fi
  if [ ! -e "$cache_file" ]; then
    echo "fetch-pinned: offline cache miss for ${pin_name}: expected verified file at '${cache_file}' (network download disabled by --offline)" >&2
    exit 1
  fi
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
  fail_corrupt_cache "expected ${sha256}, got ${cached_sha}"
elif [ -n "${RUNNER_TOOL_CACHE:-}" ]; then
  rc_cd=0
  resolved_cd="$(resolve_cache_dir "$sha256")" || rc_cd=$?
  if [ "$rc_cd" -eq 0 ]; then
    cache_dir="$resolved_cd"
    cache_file="${cache_dir}/${archive_name}"
    if [ -L "$cache_dir" ] || { [ -e "$cache_dir" ] && [ ! -d "$cache_dir" ]; }; then
      fail_corrupt_cache "cache directory is a symlink or non-directory"
    fi
    mkdir -p "$cache_dir"
    if [ -L "$cache_file" ] || [ -d "$cache_file" ] || { [ -e "$cache_file" ] && [ ! -f "$cache_file" ]; }; then
      fail_corrupt_cache "symlink, directory, or non-regular file"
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
      fail_corrupt_cache "expected ${sha256}, got ${cached_sha}"
    fi
  else
    echo "fetch-pinned: ignoring invalid RUNNER_TOOL_CACHE (must be an absolute non-root path): '$RUNNER_TOOL_CACHE'" >&2
  fi
fi

if [ "$offline" -eq 1 ]; then
  echo "fetch-pinned: internal error: --offline cannot download" >&2
  exit 1
fi

dl_target="$tmp"
if [ -n "$cache_file" ]; then
  cache_tmp="$(mktemp "${cache_dir}/.${archive_name}.XXXXXX")"
  dl_target="$cache_tmp"
fi

max_attempts=3
if [ "$num_urls" -ge 3 ]; then
  max_attempts=$((num_urls + 1))
fi
actual=""
last_failure="download"
last_url="$url"
verified=0
: > "$dl_target"
for attempt in $(seq 1 "$max_attempts"); do
  url_idx=$(((attempt - 1) % num_urls))
  cur_url="${urls[$url_idx]}"
  last_url="$cur_url"
  # Do not pass `--retry` to curl: curl 8.14.1 (macOS 27.3) exits 0 on non-retryable
  # transfer errors whenever `--retry` is enabled (#1595). This outer loop handles retries.
  curl_args=(
    -q -fsSL --proto '=https' --tlsv1.2
    --connect-timeout 15
    --speed-limit 131072 --speed-time 20 --max-time 180
    -w '%{http_code}'
  )
  resumed=0
  if [ -s "$dl_target" ]; then
    curl_args+=(-C -)
    resumed=1
  fi
  http_code_file="${dl_target}.httpcode"
  : > "$http_code_file"
  curl "${curl_args[@]}" -o "$dl_target" -- "$cur_url" > "$http_code_file" &
  curl_pid=$!
  curl_rc=0
  wait "$curl_pid" || curl_rc=$?
  curl_pid=""
  http_code="$(tr -d '[:space:]' < "$http_code_file" 2>/dev/null || true)"
  rm -f -- "$http_code_file"
  http_code_file=""
  http_ok=0
  if [ "$http_code" = "200" ] || { [ "$resumed" -eq 1 ] && [ "$http_code" = "206" ]; }; then
    http_ok=1
  fi
  if [ "$curl_rc" -eq 0 ] && [ "$http_ok" -eq 1 ]; then
    actual="$(compute_sha256 "$dl_target")"
    if [ "$actual" = "$sha256" ]; then
      verified=1
      break
    fi
    last_failure="sha256"
    echo "fetch-pinned: attempt ${attempt}/${max_attempts}: SHA256 mismatch for $pin_name ($cur_url: expected $sha256, got $actual)" >&2
    # Corrupt or mismatched bytes must never poison a subsequent resumed attempt.
    : > "$dl_target"
  else
    last_failure="download"
    if [ "$curl_rc" -eq 0 ]; then
      curl_rc=22
    fi
    echo "fetch-pinned: attempt ${attempt}/${max_attempts}: download failed (HTTP ${http_code:-000}, curl rc=${curl_rc}) for $pin_name ($cur_url)" >&2
    # Reset partial file if server refused HTTP Range (rc=33/36 or HTTP 416) or returned a
    # 4xx/5xx error on a fresh download; retain partial bytes after cut/timed-out transfers.
    if [ "$curl_rc" -eq 33 ] || [ "$curl_rc" -eq 36 ] || [ "$http_code" = "416" ] \
       || { [ "$resumed" -eq 0 ] && [[ "$http_code" =~ ^[45][0-9][0-9]$ ]]; }; then
      : > "$dl_target"
    fi
  fi
  if [ "$attempt" -lt "$max_attempts" ]; then
    sleep 1
  fi
done

if [ "$verified" -ne 1 ]; then
  if [ "$last_failure" = "sha256" ]; then
    echo "fetch-pinned: failed after ${max_attempts} attempts for $pin_name ($last_url; last SHA256 mismatch: expected $sha256, got $actual)" >&2
  else
    echo "fetch-pinned: failed after ${max_attempts} attempts for $pin_name ($last_url; last attempt download failed)" >&2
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
