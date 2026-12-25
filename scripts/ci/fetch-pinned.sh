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
# Always reads sibling scripts/ci/pins.tsv (no env-var override).
set -euo pipefail

script_dir="$(cd "$(dirname -- "$0")" && pwd)"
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
  if [ -z "$pin_name" ] || [[ "$pin_name" == *$'\n'* ]] || [[ ! "$pin_name" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
    echo "fetch-pinned: invalid pin name: '$pin_name'" >&2
    exit 2
  fi
fi

if [ ! -f "$pins_file" ] || [ ! -r "$pins_file" ]; then
  echo "fetch-pinned: pins file missing or unreadable: '$pins_file'" >&2
  exit 2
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

validate_metal_pair_list() {
  local raw="$1" seen="," item rest="$1"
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
    if [[ ! "$item" =~ ^[0-9]+\.[0-9]+@[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
      return 1
    fi
    case "$seen" in
      *",${item},"*) return 1 ;;
    esac
    seen="${seen}${item},"
  done
  return 0
}

validate_probe_rejects_list() {
  local raw="$1" rest="$1" item seen=","
  if [ -z "$raw" ] || [[ "$raw" == *, ]] || [[ "$raw" == ,* ]]; then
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
    if [[ ! "$item" =~ ^[1-9][0-9]*:(unknown_flag|unsupported_std|min_os_required)$ ]]; then
      return 1
    fi
    case "$seen" in
      *",${item},"*) return 1 ;;
    esac
    seen="${seen}${item},"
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

tab=$'\t'
header_seen=0
row_count=0
kind=""
source_val=""
pin_val=""
any_kind=""
any_source=""
any_pin=""
seen_metal_name=0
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
    if [ "$line" != "name${tab}host${tab}kind${tab}source${tab}pin" ]; then
      echo "fetch-pinned: ${pins_file}:${line_no}: invalid header (expected name<TAB>host<TAB>kind<TAB>source<TAB>pin)" >&2
      exit 2
    fi
    header_seen=1
    continue
  fi

  # Split strictly on tabs and verify exact 5-column count.
  rest="$line"
  c1="${rest%%"$tab"*}"
  [ "$c1" != "$rest" ] || { echo "fetch-pinned: ${pins_file}:${line_no}: expected 5 tab-separated columns" >&2; exit 2; }
  rest="${rest#*"$tab"}"
  c2="${rest%%"$tab"*}"
  [ "$c2" != "$rest" ] || { echo "fetch-pinned: ${pins_file}:${line_no}: expected 5 tab-separated columns" >&2; exit 2; }
  rest="${rest#*"$tab"}"
  c3="${rest%%"$tab"*}"
  [ "$c3" != "$rest" ] || { echo "fetch-pinned: ${pins_file}:${line_no}: expected 5 tab-separated columns" >&2; exit 2; }
  rest="${rest#*"$tab"}"
  c4="${rest%%"$tab"*}"
  [ "$c4" != "$rest" ] || { echo "fetch-pinned: ${pins_file}:${line_no}: expected 5 tab-separated columns" >&2; exit 2; }
  c5="${rest#*"$tab"}"
  case "$c5" in
    *"$tab"*)
      echo "fetch-pinned: ${pins_file}:${line_no}: expected 5 tab-separated columns (found extra tab)" >&2
      exit 2
      ;;
  esac

  if [ -z "$c1" ] || [ -z "$c2" ] || [ -z "$c3" ] || [ -z "$c4" ] || [ -z "$c5" ]; then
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
    archive)
      if ! validate_archive_url_list "$c4"; then
        echo "fetch-pinned: ${pins_file}:${line_no}: archive source URL must start with https:// (unique comma-separated list, got: $c4)" >&2
        exit 2
      fi
      if [ "${#c5}" -ne 64 ] || [[ ! "$c5" =~ ^[0-9a-f]{64}$ ]]; then
        echo "fetch-pinned: ${pins_file}:${line_no}: archive SHA256 must be 64 lowercase hex characters (got: '$c5')" >&2
        exit 2
      fi
      ;;
    xcode-metal-toolchain)
      if [[ "$c4" != /* ]] || [ "$c4" = "/" ] || [[ "$c4" == *#* ]] || [[ "$c4" == *.app ]] || [[ "$c4" == *.app/* ]]; then
        echo "fetch-pinned: ${pins_file}:${line_no}: xcode-metal-toolchain source must be a plain absolute search dir (got: '$c4')" >&2
        exit 2
      fi
      if ! validate_metal_pair_list "$c5"; then
        echo "fetch-pinned: ${pins_file}:${line_no}: xcode-metal-toolchain pin must be unique comma-separated exact N.M@S.T pairs (got: '$c5')" >&2
        exit 2
      fi
      ;;
    metal-probe-rejects)
      if [[ ! "$c4" =~ ^[0-9]+\.[0-9]+$ ]]; then
        echo "fetch-pinned: ${pins_file}:${line_no}: metal-probe-rejects source must be an exact N.M version (got: '$c4')" >&2
        exit 2
      fi
      if ! validate_probe_rejects_list "$c5"; then
        echo "fetch-pinned: ${pins_file}:${line_no}: metal-probe-rejects pin must be unique comma-separated rc:class entries (got: '$c5')" >&2
        exit 2
      fi
      ;;
    runner-label)
      if [ "$c4" != "$c1" ]; then
        echo "fetch-pinned: ${pins_file}:${line_no}: runner-label source must equal name (got name='$c1', source='$c4')" >&2
        exit 2
      fi
      if [[ ! "$c5" =~ ^[0-9]+:[A-Za-z0-9._/@-]+$ ]]; then
        echo "fetch-pinned: ${pins_file}:${line_no}: runner-label pin must be <run-id>:<image-version> (got: '$c5')" >&2
        exit 2
      fi
      ;;
    llvm-aot-toolchain)
      if [[ "$c4" != /* ]] || [ "$c4" = "/" ] || [[ "$c4" == *#* ]]; then
        echo "fetch-pinned: ${pins_file}:${line_no}: llvm-aot-toolchain source must be a plain absolute bin dir (got: '$c4')" >&2
        exit 2
      fi
      if ! validate_llvm_aot_pin "$c5"; then
        echo "fetch-pinned: ${pins_file}:${line_no}: llvm-aot-toolchain pin must be MAJOR:target1,target2,... with unique sm_*/gfx* targets (got: '$c5')" >&2
        exit 2
      fi
      ;;
    *)
      echo "fetch-pinned: ${pins_file}:${line_no}: unknown pin kind '$c3'" >&2
      exit 2
      ;;
  esac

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
    list_lines="${list_lines}${c1}${tab}${c2}${tab}${c3}"$'\n'
  elif [ "$c1" = "$pin_name" ] && [ "$c2" = "$host" ]; then
    kind="$c3"
    source_val="$c4"
    pin_val="$c5"
  elif [ "$c1" = "$pin_name" ] && [ "$c2" = "any" ]; then
    any_kind="$c3"
    any_source="$c4"
    any_pin="$c5"
  fi
  if [ "$mode" != "list" ] && [ "$c1" = "$pin_name" ] && [ "$c3" = "xcode-metal-toolchain" ]; then
    seen_metal_name=1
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

if [ -z "$kind" ] && [ -n "$any_kind" ]; then
  kind="$any_kind"
  source_val="$any_source"
  pin_val="$any_pin"
fi

if [ -z "$kind" ]; then
  if { [ "$mode" = "verify" ] || [ "$mode" = "verify-only" ]; } && [ "$seen_metal_name" -eq 1 ]; then
    echo "fetch-pinned: no xcode-metal-toolchain pin for name='${pin_name}' host='${host}' (absent on this host)" >&2
    exit 3
  fi
  echo "fetch-pinned: no pin entry for name='${pin_name}' host='${host}' in '${pins_file}'" >&2
  exit 2
fi

parse_metal_compiler_version() {
  local output="$1" line rest ver
  while IFS= read -r line; do
    line="${line%$'\r'}"
    case "$line" in
      "Apple metal version "*)
        rest="${line#"Apple metal version "}"
        ver="${rest%%[[:space:]\(]*}"
        if [[ "$ver" =~ ^[0-9]+\.[0-9]+$ ]]; then
          printf '%s' "$ver"
          return 0
        fi
        ;;
    esac
  done <<< "$output"
  return 1
}

parse_metal_full_version() {
  local output="$1" line rest full
  while IFS= read -r line; do
    line="${line%$'\r'}"
    case "$line" in
      "Apple metal version "*)
        if [[ "$line" == *"(metalfe-"* ]]; then
          rest="${line#*(metalfe-}"
          full="${rest%%[\)[:space:]]*}"
          if [[ "$full" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)*$ ]]; then
            printf '%s' "$full"
            return 0
          fi
        fi
        ;;
    esac
  done <<< "$output"
  return 1
}

parse_metal_installed_dir() {
  local output="$1" line rest
  while IFS= read -r line; do
    line="${line%$'\r'}"
    case "$line" in
      "InstalledDir:"*)
        rest="${line#"InstalledDir:"}"
        rest="${rest#"${rest%%[![:space:]]*}"}"
        printf '%s' "$rest"
        return 0
        ;;
    esac
  done <<< "$output"
  return 0
}

parse_sibling_llvm_version() {
  local output="$1" line rest ver
  while IFS= read -r line; do
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    case "$line" in
      "Apple LLVM version "*)
        rest="${line#"Apple LLVM version "}"
        ver="${rest%%[[:space:]\(]*}"
        if [[ "$ver" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)*$ ]]; then
          printf '%s' "$ver"
          return 0
        fi
        ;;
    esac
  done <<< "$output"
  return 1
}

parse_metallib_version() {
  local output="$1" line rest ver
  while IFS= read -r line; do
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    case "$line" in
      "AIR-LLD "*)
        if [[ "$line" == *"(metalfe-"* ]]; then
          rest="${line#*(metalfe-}"
          ver="${rest%%[\)[:space:]]*}"
          if [[ "$ver" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)*$ ]]; then
            printf '%s' "$ver"
            return 0
          fi
        fi
        rest="${line#"AIR-LLD "}"
        ver="${rest%%[[:space:]\(]*}"
        if [[ "$ver" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)*$ ]]; then
          printf '%s' "$ver"
          return 0
        fi
        ;;
      "Apple LLVM version "*)
        rest="${line#"Apple LLVM version "}"
        ver="${rest%%[[:space:]\(]*}"
        if [[ "$ver" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)*$ ]]; then
          printf '%s' "$ver"
          return 0
        fi
        ;;
    esac
  done <<< "$output"
  return 1
}

# Verify the active Metal toolchain against the admitted (compiler@sdk) pair list in pins.tsv.
# Prints: <metal_bin><TAB><metallib_bin><TAB><admitted_ver><TAB><full_ver><TAB><installed_dir><TAB><effective_dev_dir>
# Sets VERIFY_LAST_SDK and VERIFY_LAST_PAIR for single-owner callers (e.g. select_and_verify_metal_toolchain).
# Returns: 0 = present & admitted, 3 = absent, 1 = present but unadmitted/incomplete/mismatched.
VERIFY_LAST_SDK="unknown"
VERIFY_LAST_PAIR="absent@unknown"

verify_metal_toolchain() {
  local admitted="$1"
  VERIFY_LAST_SDK="unknown"
  VERIFY_LAST_PAIR="absent@unknown"
  local xcrun_bin=""
  if [ -n "${DEVELOPER_DIR:-}" ] && [ -x "${DEVELOPER_DIR}/usr/bin/xcrun" ]; then
    xcrun_bin="${DEVELOPER_DIR}/usr/bin/xcrun"
  elif command -v xcrun >/dev/null 2>&1; then
    xcrun_bin="$(command -v xcrun)"
  else
    echo "fetch-pinned: xcrun not found on PATH" >&2
    return 3
  fi

  local sdk_ver=""
  sdk_ver="$("$xcrun_bin" -sdk macosx --show-sdk-version 2>/dev/null | tr -d '\r' || true)"
  if [[ "$sdk_ver" =~ ^[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
    VERIFY_LAST_SDK="$sdk_ver"
  else
    VERIFY_LAST_SDK="unknown"
  fi
  VERIFY_LAST_PAIR="absent@${VERIFY_LAST_SDK}"

  local metal_bin=""
  if ! metal_bin="$("$xcrun_bin" -sdk macosx --find metal 2>/dev/null)" || [ -z "$metal_bin" ]; then
    echo "fetch-pinned: Metal compiler not found via xcrun -sdk macosx --find metal" >&2
    return 3
  fi
  if [[ "$metal_bin" == *$'\t'* ]] || [[ "$metal_bin" == *$'\n'* ]] || [[ "$metal_bin" == *$'\r'* ]]; then
    echo "fetch-pinned: metal path contains tab or newline (refused)" >&2
    return 1
  fi
  if [[ "$metal_bin" != /* ]]; then
    echo "fetch-pinned: metal path must be absolute (got '${metal_bin}')" >&2
    return 1
  fi
  if [ ! -x "$metal_bin" ]; then
    echo "fetch-pinned: Metal compiler not executable: '${metal_bin}'" >&2
    return 3
  fi

  local ver_out="" ver_rc=0
  ver_out="$("$metal_bin" --version 2>&1)" || ver_rc=$?
  local metal_ver=""
  if ! metal_ver="$(parse_metal_compiler_version "$ver_out")"; then
    if [ "$ver_rc" -ne 0 ]; then
      echo "fetch-pinned: Metal toolchain not installed (${metal_bin} --version exited ${ver_rc})" >&2
      return 3
    fi
    VERIFY_LAST_PAIR="unknown@${VERIFY_LAST_SDK}"
    echo "fetch-pinned: cannot parse Apple metal version from '${metal_bin} --version'" >&2
    return 1
  fi
  VERIFY_LAST_PAIR="${metal_ver}@${VERIFY_LAST_SDK}"
  if [ "$ver_rc" -ne 0 ]; then
    echo "fetch-pinned: '${metal_bin} --version' exited ${ver_rc}" >&2
    return 1
  fi

  local metal_full_ver=""
  metal_full_ver="$(parse_metal_full_version "$ver_out" || true)"
  if [ -n "$metal_full_ver" ] && [ "$metal_full_ver" != "$metal_ver" ] && [[ "$metal_full_ver" != "${metal_ver}."* ]]; then
    echo "fetch-pinned: metalfe version '${metal_full_ver}' does not match metal version '${metal_ver}'" >&2
    return 1
  fi

  if [ "$VERIFY_LAST_SDK" = "unknown" ]; then
    echo "fetch-pinned: cannot resolve macOS SDK version via ${xcrun_bin} -sdk macosx --show-sdk-version (got '${sdk_ver}')" >&2
    return 1
  fi

  local pair="${metal_ver}@${VERIFY_LAST_SDK}"
  case ",${admitted}," in
    *",${pair},"*) ;;
    *)
      echo "fetch-pinned: Metal toolchain pair '${pair}' (${metal_bin}) is not in admitted pins.tsv list (${admitted})" >&2
      return 1
      ;;
  esac

  local tool_dir metallib_bin sib sib_path sib_out sib_ver first_sib_ver=""
  tool_dir="$(dirname -- "$metal_bin")"
  metallib_bin="${tool_dir}/metallib"
  if [[ "$metallib_bin" == *$'\t'* ]] || [[ "$metallib_bin" == *$'\n'* ]] || [[ "$metallib_bin" == *$'\r'* ]]; then
    echo "fetch-pinned: metallib path contains tab or newline (refused)" >&2
    return 1
  fi
  if [[ "$metallib_bin" != /* ]]; then
    echo "fetch-pinned: metallib path must be absolute (got '${metallib_bin}')" >&2
    return 1
  fi
  if [ ! -f "$metallib_bin" ] || [ ! -x "$metallib_bin" ]; then
    echo "fetch-pinned: missing sibling metallib beside ${metal_bin}: '${metallib_bin}'" >&2
    return 1
  fi
  local metallib_out="" metallib_ver=""
  if ! metallib_out="$("$metallib_bin" --version 2>&1)"; then
    echo "fetch-pinned: sibling '${metallib_bin} --version' failed" >&2
    return 1
  fi
  if ! metallib_ver="$(parse_metallib_version "$metallib_out")"; then
    echo "fetch-pinned: cannot parse metallib version from '${metallib_bin} --version'" >&2
    return 1
  fi
  if [ "$metallib_ver" != "$metal_ver" ] && [[ "$metallib_ver" != "${metal_ver}."* ]]; then
    echo "fetch-pinned: sibling metallib version '${metallib_ver}' does not match metal version '${metal_ver}'" >&2
    return 1
  fi
  first_sib_ver="$metallib_ver"

  for sib in metal-readobj metal-nm metal-objcopy; do
    sib_path="${tool_dir}/${sib}"
    if [ ! -f "$sib_path" ] || [ ! -x "$sib_path" ]; then
      echo "fetch-pinned: missing required sibling ${sib} beside ${metal_bin}: '${sib_path}'" >&2
      return 1
    fi
    if ! sib_out="$("$sib_path" --version 2>&1)"; then
      echo "fetch-pinned: sibling '${sib_path} --version' failed" >&2
      return 1
    fi
    if ! sib_ver="$(parse_sibling_llvm_version "$sib_out")"; then
      echo "fetch-pinned: cannot parse Apple LLVM version from '${sib_path} --version'" >&2
      return 1
    fi
    if [ "$sib_ver" != "$metal_ver" ] && [[ "$sib_ver" != "${metal_ver}."* ]]; then
      echo "fetch-pinned: sibling ${sib} version '${sib_ver}' does not match metal version '${metal_ver}'" >&2
      return 1
    fi
    if [ -z "$first_sib_ver" ]; then
      first_sib_ver="$sib_ver"
    elif [ "$sib_ver" != "$first_sib_ver" ]; then
      echo "fetch-pinned: sibling ${sib} version '${sib_ver}' differs from earlier sibling version '${first_sib_ver}'" >&2
      return 1
    fi
  done

  local full_ver="$first_sib_ver"
  if [ -n "$metal_full_ver" ]; then
    if [ "$metal_full_ver" != "$first_sib_ver" ]; then
      echo "fetch-pinned: metalfe version '${metal_full_ver}' differs from sibling LLVM version '${first_sib_ver}'" >&2
      return 1
    fi
    full_ver="$metal_full_ver"
  fi

  local installed_dir=""
  installed_dir="$(parse_metal_installed_dir "$ver_out")"
  if [[ "$installed_dir" == *$'\t'* ]] || [[ "$installed_dir" == *$'\n'* ]] || [[ "$installed_dir" == *$'\r'* ]]; then
    echo "fetch-pinned: InstalledDir contains tab or newline (refused)" >&2
    return 1
  fi
  if [ -z "$installed_dir" ] || [[ "$installed_dir" != /* ]]; then
    echo "fetch-pinned: cannot resolve absolute InstalledDir from '${metal_bin} --version' (got '${installed_dir}')" >&2
    return 1
  fi

  local effective_dev_dir="${DEVELOPER_DIR:-}"
  if [ -z "$effective_dev_dir" ] && command -v xcode-select >/dev/null 2>&1; then
    effective_dev_dir="$(xcode-select -p 2>/dev/null || true)"
  fi
  if [[ "$effective_dev_dir" == *$'\t'* ]] || [[ "$effective_dev_dir" == *$'\n'* ]] || [[ "$effective_dev_dir" == *$'\r'* ]]; then
    echo "fetch-pinned: DEVELOPER_DIR contains tab or newline (refused)" >&2
    return 1
  fi
  if [ -z "$effective_dev_dir" ] || [[ "$effective_dev_dir" != /* ]]; then
    echo "fetch-pinned: cannot resolve absolute DEVELOPER_DIR (got '${effective_dev_dir}')" >&2
    return 1
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$metal_bin" "$metallib_bin" "$metal_ver" "$full_ver" "$installed_dir" "$effective_dev_dir"
  return 0
}

list_xcode_candidates() {
  local search_dir="${1%/}" d real_d
  [ -d "$search_dir" ] || return 0
  (
    shopt -s nullglob
    for d in "${search_dir}"/Xcode*.app/Contents/Developer; do
      [ -d "$d" ] || continue
      if real_d="$(cd "$d" 2>/dev/null && pwd -P)"; then
        printf '%s\n' "$real_d"
      fi
    done
  ) | LC_ALL=C sort -u
}

run_verify_with_dev_dir() {
  local dev_dir="$1" admitted="$2" out_file="$3" err_file="$4"
  local had_dev=0 prev_dev="" rc=0
  if [ "${DEVELOPER_DIR+x}" = "x" ]; then
    had_dev=1
    prev_dev="$DEVELOPER_DIR"
  fi
  export DEVELOPER_DIR="$dev_dir"
  verify_metal_toolchain "$admitted" >"$out_file" 2>"$err_file" || rc=$?
  if [ "$had_dev" -eq 1 ]; then
    export DEVELOPER_DIR="$prev_dev"
  else
    unset DEVELOPER_DIR
  fi
  return "$rc"
}

format_verify_err() {
  local err_file="$1" msg=""
  if [ -s "$err_file" ]; then
    msg="$(tr '\r\n' '  ' < "$err_file" | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
  fi
  printf '%s' "$msg"
}

# Single owner for --verify and --verify-only: in CI, keeps an admitted exported DEVELOPER_DIR,
# else discovers <search_dir>/Xcode*.app/Contents/Developer (real paths, LC_ALL=C sorted);
# downloads MetalToolchain only when allow_download=1 and exports DEVELOPER_DIR only when export_env=1.
verify_tmp_dir=""
cleanup_verify_tmp() {
  if [ -n "${verify_tmp_dir:-}" ]; then
    rm -rf -- "$verify_tmp_dir"
    verify_tmp_dir=""
  fi
}

select_and_verify_metal_toolchain() {
  local search_dir="$1" admitted="$2" allow_download="$3" export_env="$4"
  local v_rc=0 v_err="" found_pairs=""
  if [ -z "${CI:-}" ]; then
    verify_metal_toolchain "$admitted"
    return $?
  fi

  verify_tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/fetch-pinned-verify.XXXXXX")"
  trap cleanup_verify_tmp EXIT
  local v_out_file="${verify_tmp_dir}/out"
  local v_err_file="${verify_tmp_dir}/err"

  if [ -n "${DEVELOPER_DIR:-}" ] && [ -d "$DEVELOPER_DIR" ]; then
    local current_dev=""
    if current_dev="$(cd "$DEVELOPER_DIR" 2>/dev/null && pwd -P)"; then
      v_rc=0
      run_verify_with_dev_dir "$current_dev" "$admitted" "$v_out_file" "$v_err_file" || v_rc=$?
      if [ "$v_rc" -eq 0 ]; then
        if [ "$export_env" -eq 1 ] && [ -n "${GITHUB_ENV:-}" ]; then
          printf 'DEVELOPER_DIR=%s\n' "$current_dev" >> "$GITHUB_ENV"
        fi
        cat "$v_out_file"
        cleanup_verify_tmp
        return 0
      fi
      v_err="$(format_verify_err "$v_err_file")"
      echo "fetch-pinned: ignoring exported DEVELOPER_DIR='${current_dev}' (${VERIFY_LAST_PAIR}${v_err:+: ${v_err}}); discovering under '${search_dir}'" >&2
      found_pairs="${found_pairs}  ${current_dev} (exported DEVELOPER_DIR): ${VERIFY_LAST_PAIR}${v_err:+ (${v_err})}"$'\n'
    fi
  fi

  local candidates="" cand="" first_absent_cand=""
  candidates="$(list_xcode_candidates "$search_dir")"
  if [ -z "$candidates" ]; then
    if [ -n "$found_pairs" ]; then
      printf 'fetch-pinned: no Xcode bundles found under '\''%s'\'' for admitted (compiler@sdk) pairs (%s); found:\n%s' "$search_dir" "$admitted" "$found_pairs" >&2
    else
      echo "fetch-pinned: no Xcode bundles found under '${search_dir}' for admitted (compiler@sdk) pairs (${admitted})" >&2
    fi
    cleanup_verify_tmp
    return 1
  fi

  while IFS= read -r cand; do
    [ -n "$cand" ] || continue
    v_rc=0
    run_verify_with_dev_dir "$cand" "$admitted" "$v_out_file" "$v_err_file" || v_rc=$?
    if [ "$v_rc" -eq 0 ]; then
      if [ "$export_env" -eq 1 ] && [ -n "${GITHUB_ENV:-}" ]; then
        printf 'DEVELOPER_DIR=%s\n' "$cand" >> "$GITHUB_ENV"
      fi
      cat "$v_out_file"
      cleanup_verify_tmp
      return 0
    fi
    v_err="$(format_verify_err "$v_err_file")"
    if [ "$v_rc" -eq 3 ] && [ -z "$first_absent_cand" ]; then
      case ",${admitted}," in
        *"@${VERIFY_LAST_SDK},"*) first_absent_cand="$cand" ;;
      esac
    fi
    found_pairs="${found_pairs}  ${cand}: ${VERIFY_LAST_PAIR}${v_err:+ (${v_err})}"$'\n'
  done <<< "$candidates"

  if [ "$allow_download" -eq 1 ] && [ -n "$first_absent_cand" ]; then
    local xb_bin=""
    if [ -x "${first_absent_cand}/usr/bin/xcodebuild" ]; then
      xb_bin="${first_absent_cand}/usr/bin/xcodebuild"
    elif command -v xcodebuild >/dev/null 2>&1; then
      xb_bin="$(command -v xcodebuild)"
    else
      echo "fetch-pinned: xcodebuild not found to download MetalToolchain" >&2
      cleanup_verify_tmp
      return 1
    fi
    if ! DEVELOPER_DIR="$first_absent_cand" "$xb_bin" -downloadComponent MetalToolchain >&2; then
      echo "fetch-pinned: xcodebuild -downloadComponent MetalToolchain failed for '${first_absent_cand}'" >&2
      cleanup_verify_tmp
      return 1
    fi
    v_rc=0
    run_verify_with_dev_dir "$first_absent_cand" "$admitted" "$v_out_file" "$v_err_file" || v_rc=$?
    if [ "$v_rc" -eq 0 ]; then
      if [ "$export_env" -eq 1 ] && [ -n "${GITHUB_ENV:-}" ]; then
        printf 'DEVELOPER_DIR=%s\n' "$first_absent_cand" >> "$GITHUB_ENV"
      fi
      cat "$v_out_file"
      cleanup_verify_tmp
      return 0
    fi
    v_err="$(format_verify_err "$v_err_file")"
    found_pairs="${found_pairs}  ${first_absent_cand} (post-download): ${VERIFY_LAST_PAIR}${v_err:+ (${v_err})}"$'\n'
    printf 'fetch-pinned: post-download verification failed for '\''%s'\'' (admitted: %s); found:\n%s' "$first_absent_cand" "$admitted" "$found_pairs" >&2
    cleanup_verify_tmp
    return "$v_rc"
  fi

  if [ "$allow_download" -eq 0 ] && [ -n "$first_absent_cand" ]; then
    printf 'fetch-pinned: Metal toolchain absent under '\''%s'\'' for admitted (compiler@sdk) pairs (%s); found:\n%s' "$search_dir" "$admitted" "$found_pairs" >&2
    cleanup_verify_tmp
    return 3
  fi

  printf 'fetch-pinned: no Xcode under '\''%s'\'' satisfies admitted (compiler@sdk) pairs (%s); found:\n%s' "$search_dir" "$admitted" "$found_pairs" >&2
  cleanup_verify_tmp
  return 1
}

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

if [ "$mode" = "verify" ] || [ "$mode" = "verify-only" ]; then
  if [ "$kind" = "xcode-metal-toolchain" ]; then
    if [ "$mode" = "verify-only" ]; then
      # Never download or mutate GITHUB_ENV inside build steps (e.g. zig build / qs-aot).
      select_and_verify_metal_toolchain "$source_val" "$pin_val" 0 0
      exit $?
    fi
    select_and_verify_metal_toolchain "$source_val" "$pin_val" 1 1
    exit $?
  elif [ "$kind" = "llvm-aot-toolchain" ]; then
    if [ "$mode" = "verify-only" ]; then
      verify_llvm_aot_toolchain "$source_val" "$pin_val" 0
      exit $?
    fi
    verify_llvm_aot_toolchain "$source_val" "$pin_val" 1
    exit $?
  else
    echo "fetch-pinned: --${mode} is only supported for xcode-metal-toolchain or llvm-aot-toolchain pins (got kind='${kind}' for '${pin_name}')" >&2
    exit 2
  fi
fi

if [ "$mode" = "probe-rejects" ]; then
  if [ "$kind" != "metal-probe-rejects" ]; then
    echo "fetch-pinned: --probe-rejects is only supported for metal-probe-rejects pins (got kind='${kind}' for '${pin_name}')" >&2
    exit 2
  fi
  printf '%s\n' "$pin_val"
  exit 0
fi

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
