#!/usr/bin/env bash
# Checks the installed Metal toolchain against the rows of metal_toolchain.tsv beside this file.
# Usage:
#   metal_toolchain.sh --verify metal-toolchain
#   metal_toolchain.sh --verify-only metal-toolchain
#   metal_toolchain.sh --probe-rejects metal-probe-rejects-<version>
# When CI is set, --verify also downloads an absent toolchain through Xcode and writes DEVELOPER_DIR to GITHUB_ENV.
# --verify-only never does.
# Exit codes: 0 = admitted, 1 = not admitted, 2 = wrong arguments or rows, 3 = absent.
# scripts/ci/fetch-pinned.sh sources this file, and all messages start with its name.
set -euo pipefail

metal_toolchain_tsv="$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/metal_toolchain.tsv"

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

check_pin_name() {
  if [ -z "$1" ] || [[ "$1" == *$'\n'* ]] || [[ ! "$1" =~ ^[a-z0-9][a-z0-9._-]*$ ]]; then
    echo "fetch-pinned: invalid pin name: '$1'" >&2
    exit 2
  fi
}

# Row check for metal_toolchain.tsv: check_metal_row <file:line> <name> <kind> <source> <pin>
check_metal_row() {
  local at="$1" c3="$3" c4="$4" c5="$5"
  case "$c3" in
    xcode-metal-toolchain)
      if [[ "$c4" != /* ]] || [ "$c4" = "/" ] || [[ "$c4" == *#* ]] || [[ "$c4" == *.app ]] || [[ "$c4" == *.app/* ]]; then
        echo "fetch-pinned: ${at}: xcode-metal-toolchain source must be a plain absolute search dir (got: '$c4')" >&2
        exit 2
      fi
      if ! validate_metal_pair_list "$c5"; then
        echo "fetch-pinned: ${at}: xcode-metal-toolchain pin must be unique comma-separated exact N.M@S.T pairs (got: '$c5')" >&2
        exit 2
      fi
      ;;
    metal-probe-rejects)
      if [[ ! "$c4" =~ ^[0-9]+\.[0-9]+$ ]]; then
        echo "fetch-pinned: ${at}: metal-probe-rejects source must be an exact N.M version (got: '$c4')" >&2
        exit 2
      fi
      if ! validate_probe_rejects_list "$c5"; then
        echo "fetch-pinned: ${at}: metal-probe-rejects pin must be unique comma-separated rc:class entries (got: '$c5')" >&2
        exit 2
      fi
      ;;
    *)
      echo "fetch-pinned: ${at}: unknown pin kind '$c3'" >&2
      exit 2
      ;;
  esac
}

# Results of read_pins_file. They add up over several files, so a duplicate row in another file is found too.
tab=$'\t'
kind=""
source_val=""
pin_val=""
any_kind=""
any_source=""
any_pin=""
seen_metal_name=0
seen_keys="|"
list_lines=""

# read_pins_file <file> <row check>: validates every row and keeps the one for $pin_name and $host.
# The caller sets mode, pin_name and host. The row check refuses each kind that does not belong in the file.
read_pins_file() {
  local pins_file="$1" check_row="$2"
  local header_seen=0 row_count=0 line_no=0 raw_line line rest key c1 c2 c3 c4 c5
  if [ ! -f "$pins_file" ] || [ ! -r "$pins_file" ]; then
    echo "fetch-pinned: pins file missing or unreadable: '$pins_file'" >&2
    exit 2
  fi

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
    "$check_row" "${pins_file}:${line_no}" "$c1" "$c3" "$c4" "$c5"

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
}

# select_pin <files>: takes the "any" row if the host has no row of its own. Exits if there is no row.
select_pin() {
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
    echo "fetch-pinned: no pin entry for name='${pin_name}' host='${host}' in $1" >&2
    exit 2
  fi
}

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

# Verify the active Metal toolchain against the admitted (compiler@sdk) pair list in metal_toolchain.tsv.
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
      echo "fetch-pinned: Metal toolchain pair '${pair}' (${metal_bin}) is not in admitted metal_toolchain.tsv list (${admitted})" >&2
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

# Runs $mode on the selected row.
run_metal_mode() {
  case "${mode}:${kind}" in
    verify:xcode-metal-toolchain)
      select_and_verify_metal_toolchain "$source_val" "$pin_val" 1 1
      ;;
    verify-only:xcode-metal-toolchain)
      # Never download or mutate GITHUB_ENV inside build steps (e.g. zig build / qs-aot).
      select_and_verify_metal_toolchain "$source_val" "$pin_val" 0 0
      ;;
    probe-rejects:metal-probe-rejects)
      printf '%s\n' "$pin_val"
      ;;
    probe-rejects:*)
      echo "fetch-pinned: --probe-rejects is only supported for metal-probe-rejects pins (got kind='${kind}' for '${pin_name}')" >&2
      exit 2
      ;;
    *)
      echo "fetch-pinned: --${mode} is only supported for xcode-metal-toolchain or llvm-aot-toolchain pins (got kind='${kind}' for '${pin_name}')" >&2
      exit 2
      ;;
  esac
}

metal_toolchain_main() {
  case "${1:-}" in
    --verify|--verify-only|--probe-rejects) mode="${1#--}" ;;
    *)
      echo "usage: $0 --verify|--verify-only|--probe-rejects <name>" >&2
      exit 2
      ;;
  esac
  if [ "$#" -ne 2 ]; then
    echo "usage: $0 --${mode} <name>" >&2
    exit 2
  fi
  pin_name="$2"
  host="$(uname -s)-$(uname -m)"
  check_pin_name "$pin_name"
  read_pins_file "$metal_toolchain_tsv" check_metal_row
  select_pin "'${metal_toolchain_tsv}'"
  run_metal_mode
}

# A script that sources this file only gets the functions.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  metal_toolchain_main "$@"
fi
