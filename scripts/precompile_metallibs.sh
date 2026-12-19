#!/usr/bin/env bash
# AOT-precompile static Metal shaders into .metallib and an evidence receipt (content-hash + mode keyed).
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: ZIG=<zig_exe> $0 <out_dir> [--depfile <path>] --shader <metal_file>:<mode>[,<mode>]:<std> [...]" >&2
    exit 1
fi

OUT_DIR="$1"
shift
OUT_ZIG="${OUT_DIR}/precompiled_metallibs.zig"
OUT_RECEIPT="${OUT_DIR}/precompiled_metallibs.receipt.json"
DEPFILE=""
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"
READ_DEPFILE_SRC="${SCRIPT_DIR}/read_depfile.zig"

SUCCEEDED=0
TMP_DIR=""
RUN_TEMPS=()
DEP_TMP=""
ZIG_TMP=""
RECEIPT_TMP=""

clear_outputs() {
    if [ -d "${OUT_DIR:-}" ]; then
        if [ -n "${OUT_RECEIPT:-}" ]; then rm -f -- "$OUT_RECEIPT"; fi
        if [ -n "${OUT_ZIG:-}" ]; then rm -f -- "$OUT_ZIG"; fi
    fi
    if [ -n "${DEPFILE:-}" ] && { [ -e "$DEPFILE" ] || [ -L "$DEPFILE" ]; }; then
        rm -f -- "$DEPFILE"
    fi
}

cleanup_outputs() {
    local t
    if [ "${#RUN_TEMPS[@]}" -gt 0 ]; then
        for t in "${RUN_TEMPS[@]}"; do
            if [ -n "$t" ]; then rm -f -- "$t"; fi
        done
    fi
    if [ -n "$TMP_DIR" ]; then
        rm -rf -- "$TMP_DIR"
    fi
    if [ "${SUCCEEDED:-0}" -ne 1 ]; then
        clear_outputs
    fi
}

commit_outputs() {
    if [ -n "$DEPFILE" ]; then
        mv -f -- "$DEP_TMP" "$DEPFILE"
    fi
    mv -f -- "$ZIG_TMP" "$OUT_ZIG"
    mv -f -- "$RECEIPT_TMP" "$OUT_RECEIPT"
    SUCCEEDED=1
}

trap cleanup_outputs EXIT
trap 'cleanup_outputs; exit 143' TERM
trap 'cleanup_outputs; exit 130' INT
trap 'cleanup_outputs; exit 129' HUP

clear_outputs

if [ "$#" -ge 1 ] && [ "$1" = "--depfile" ]; then
    if [ "$#" -lt 2 ]; then
        echo "[quicksilver] ERROR: --depfile requires a path" >&2
        exit 1
    fi
    DEPFILE="$2"
    shift 2
    clear_outputs
fi
mkdir -p "$OUT_DIR"

if [ -z "${ZIG:-}" ] || [ ! -x "$ZIG" ]; then
    echo "[quicksilver] ERROR: ZIG environment variable must point to an executable zig compiler (no PATH lookup)" >&2
    exit 1
fi

LAST_TEMP=""
make_atomic_temp() {
    local target="$1" dir base
    dir="$(dirname -- "$target")"
    base="$(basename -- "$target")"
    mkdir -p "$dir"
    LAST_TEMP="$(mktemp "${dir}/.${base}.XXXXXX")"
    RUN_TEMPS+=("$LAST_TEMP")
}

is_ci_or_required() {
    [ -n "${CI:-}" ] || [ "${QS_REQUIRE_METAL_AOT:-}" = "1" ]
}

stage_stub() {
    make_atomic_temp "$OUT_ZIG"
    ZIG_TMP="$LAST_TEMP"
    cat > "$ZIG_TMP" <<'EOF'
//! Auto-generated AOT precompiled Metal library table (stub: Metal toolchain unavailable or disabled).
pub const Entry = struct {
    name: []const u8,
    source_sha256: [32]u8,
    lang_ver: u32,
    math_mode: c_int,
    metallib: []const u8,
};

pub const entries: []const Entry = &.{};
EOF
}

json_escape() {
    QS_ESC_INPUT="$1" LC_ALL=C awk '
        BEGIN {
            for (i = 1; i < 256; i++) ord[sprintf("%c", i)] = i
            s = ENVIRON["QS_ESC_INPUT"]
            n = length(s)
            for (i = 1; i <= n; i++) {
                c = ord[substr(s, i, 1)]
                if (c == 34) printf "\\\""
                else if (c == 92) printf "\\\\"
                else if (c == 8) printf "\\b"
                else if (c == 12) printf "\\f"
                else if (c == 10) printf "\\n"
                else if (c == 13) printf "\\r"
                else if (c == 9) printf "\\t"
                else if (c < 32 || c == 127) printf "\\u%04x", c
                else printf "%c", c
            }
        }
    '
}

zig_escape() {
    QS_ESC_INPUT="$1" LC_ALL=C awk '
        BEGIN {
            for (i = 1; i < 256; i++) ord[sprintf("%c", i)] = i
            s = ENVIRON["QS_ESC_INPUT"]
            n = length(s)
            for (i = 1; i <= n; i++) {
                c = ord[substr(s, i, 1)]
                if (c == 34) printf "\\\""
                else if (c == 92) printf "\\\\"
                else if (c >= 32 && c < 127) printf "%c", c
                else printf "\\x%02x", c
            }
        }
    '
}

display_shader_path() {
    local p="$1"
    case "$p" in
        "$REPO_ROOT"/*) p="${p#"$REPO_ROOT"/}" ;;
    esac
    while [ "${p#./}" != "$p" ]; do
        p="${p#./}"
    done
    printf '%s' "$p"
}

compute_sha256_hex() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}

sha256_stdin_hex() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 | awk '{print $1}'
    else
        sha256sum | awk '{print $1}'
    fi
}

canonical_path() {
    local p="$1" dir base
    if command -v realpath >/dev/null 2>&1; then
        if realpath "$p" 2>/dev/null; then
            return 0
        fi
    fi
    dir="$(cd "$(dirname "$p")" && pwd -P)" || return 1
    base="$(basename "$p")"
    printf '%s/%s' "$dir" "$base"
}

find_xctoolchain_root() {
    local cur="$1"
    while [ -n "$cur" ] && [ "$cur" != "/" ]; do
        case "$(basename -- "$cur")" in
            *.xctoolchain)
                printf '%s' "$cur"
                return 0
                ;;
        esac
        cur="$(dirname -- "$cur")"
    done
    return 1
}

hex_to_zig_bytes() {
    printf '%s' "$1" | sed 's/../0x&, /g; s/, $//'
}

valid_modes() {
    case "$1" in
        fast|precise) return 0 ;;
        *) return 1 ;;
    esac
}

valid_std() {
    case "$1" in
        metal3.2|metal4) return 0 ;;
        *) return 1 ;;
    esac
}

S_PATHS=()
S_DISPLAY=()
S_NAMES=()
S_SHA=()
S_CANON=()
S_REQUIRES4=()
S_MODE_LISTS=()

JOB_SHADER=()
JOB_NAMES=()
JOB_CONTENT_SHA=()
JOB_MODES=()
JOB_MODE_INTS=()
JOB_STD_FLAGS=()
JOB_LANG_VERS=()
JOB_FLAGS=()
JOB_INCLUDES=()
JOB_STATE=()
JOB_REASON=()
JOB_ARTIFACT_SHA=()

HAS_METAL4=0
METAL4_STD=""
METAL4_LANG_VER="0"
METAL32_STD=""
PRECISE_FLAG=""
FAST_FLAG=""
NO_METAL4_REASON="Metal 4 SDK unavailable (metal_tensor / MetalPerformancePrimitives probe failed)"
TOOLCHAIN_STATE="ok"
TOOLCHAIN_REASON=""
COMPILER_VERSION="absent"
EXCLUDE_ROOT_ARGS=()

# Material: flags NUL compiler version NUL, then for each file (source first):
# path NUL content bytes NUL.
compute_job_content_sha() {
    local j="$1" sidx="$2" file="$3" p
    {
        printf '%s\0' "${JOB_FLAGS[$j]}"
        printf '%s\0' "$COMPILER_VERSION"
        printf '%s\0' "${S_DISPLAY[$sidx]}"
        cat "$file"
        printf '\0'
        if [ -n "${JOB_INCLUDES[$j]}" ]; then
            while IFS= read -r p; do
                [ -n "$p" ] || continue
                printf '%s\0' "$(display_shader_path "$p")"
                cat "$p"
                printf '\0'
            done <<EOF
${JOB_INCLUDES[$j]}
EOF
        fi
    } | sha256_stdin_hex
}

# Escape a depfile target/prerequisite to match Zig 0.17.1 std/Build/Cache/DepTokenizer.zig.
# Any path Zig's DepTokenizer cannot round-trip fails closed with an error naming the path.
depfile_escape_target() {
    DEP_PATH="$1" LC_ALL=C awk '
        BEGIN {
            p = ENVIRON["DEP_PATH"]
            if (length(p) == 0 || index(p, "\n") > 0 || index(p, "\r") > 0 || index(p, "\t") > 0 || index(p, ":") > 0) {
                printf "[quicksilver] ERROR: depfile target path cannot round-trip through Zig DepTokenizer: %s\n", p > "/dev/stderr"
                exit 1
            }
            out = ""
            n = length(p)
            for (i = 1; i <= n; i++) {
                c = substr(p, i, 1)
                if (c == "\\") out = out "\\\\"
                else if (c == " ") out = out "\\ "
                else if (c == "#") out = out "\\#"
                else if (c == "$") out = out "$$"
                else out = out c
            }
            printf "%s", out
        }
    '
}

depfile_escape_prereq() {
    DEP_PATH="$1" LC_ALL=C awk '
        BEGIN {
            p = ENVIRON["DEP_PATH"]
            if (length(p) == 0 || substr(p, 1, 1) == "\"" || index(p, "\n") > 0 || index(p, "\r") > 0 || index(p, "\t") > 0 || index(p, "\\") > 0 || index(p, "#") > 0 || index(p, "$") > 0) {
                printf "[quicksilver] ERROR: depfile prerequisite path cannot round-trip through Zig DepTokenizer: %s\n", p > "/dev/stderr"
                exit 1
            }
            out = ""
            n = length(p)
            for (i = 1; i <= n; i++) {
                c = substr(p, i, 1)
                if (c == " ") out = out "\\ "
                else out = out c
            }
            printf "%s", out
        }
    '
}

# Stage a Zig DepTokenizer-exact depfile into a temp file beside DEPFILE.
stage_depfile() {
    DEP_TMP=""
    [ -n "$DEPFILE" ] || return 0
    local src p k esc target_esc item_esc
    if ! target_esc="$(depfile_escape_target "$OUT_ZIG")"; then
        exit 1
    fi
    esc=""
    local seen_deps=()
    local already d
    if [ "${#S_PATHS[@]}" -gt 0 ]; then
        for src in "${S_PATHS[@]}"; do
            already=0
            if [ "${#seen_deps[@]}" -gt 0 ]; then
                for d in "${seen_deps[@]}"; do
                    [ "$d" = "$src" ] && { already=1; break; }
                done
            fi
            [ "$already" -eq 1 ] && continue
            seen_deps+=("$src")
            if ! item_esc="$(depfile_escape_prereq "$src")"; then
                exit 1
            fi
            esc="${esc} ${item_esc}"
        done
    fi
    k=0
    while [ "$k" -lt "${#JOB_INCLUDES[@]}" ]; do
        if [ -n "${JOB_INCLUDES[$k]}" ]; then
            while IFS= read -r p; do
                [ -n "$p" ] || continue
                already=0
                if [ "${#seen_deps[@]}" -gt 0 ]; then
                    for d in "${seen_deps[@]}"; do
                        [ "$d" = "$p" ] && { already=1; break; }
                    done
                fi
                [ "$already" -eq 1 ] && continue
                seen_deps+=("$p")
                if ! item_esc="$(depfile_escape_prereq "$p")"; then
                    exit 1
                fi
                esc="${esc} ${item_esc}"
            done <<EOF
${JOB_INCLUDES[$k]}
EOF
        fi
        k=$((k + 1))
    done
    make_atomic_temp "$DEPFILE"
    DEP_TMP="$LAST_TEMP"
    printf '%s:%s\n' "$target_esc" "$esc" > "$DEP_TMP"
}

stage_receipt() {
    local i n_compiled=0 n_unverified=0 sidx inc_path inc_sha inc_first
    i=0
    while [ "$i" -lt "${#JOB_SHADER[@]}" ]; do
        case "${JOB_STATE[$i]}" in
            compiled) n_compiled=$((n_compiled + 1)) ;;
            unverified) n_unverified=$((n_unverified + 1)) ;;
            *)
                echo "[quicksilver] ERROR: unexpected job state '${JOB_STATE[$i]}' in stage_receipt" >&2
                exit 1
                ;;
        esac
        i=$((i + 1))
    done
    make_atomic_temp "$OUT_RECEIPT"
    RECEIPT_TMP="$LAST_TEMP"
    {
        printf '{\n'
        printf '  "schema": "quicksilver/metallib-receipt/v3",\n'
        printf '  "toolchain": {"metal4_sdk": %s, "metal_toolchain": "%s", "metal_version": "%s"%s},\n' \
            "$( [ "$HAS_METAL4" -eq 1 ] && printf 'true' || printf 'false' )" \
            "$(json_escape "$TOOLCHAIN_STATE")" \
            "$(json_escape "$COMPILER_VERSION")" \
            "$( [ -n "$TOOLCHAIN_REASON" ] && printf ', "reason": "%s"' "$(json_escape "$TOOLCHAIN_REASON")" || true )"
        printf '  "summary": {"compiled": %d, "unverified": %d},\n' \
            "$n_compiled" "$n_unverified"
        printf '  "evidence": [\n'
        i=0
        while [ "$i" -lt "${#JOB_SHADER[@]}" ]; do
            sidx="${JOB_SHADER[$i]}"
            printf '    {"key": "%s", "source_path": "%s", "source_sha256": "%s", "content_sha256": "%s", "mode": "%s", "status": "%s", "flags": "%s", "includes": [' \
                "$(json_escape "${JOB_CONTENT_SHA[$i]}_${JOB_MODES[$i]}")" "$(json_escape "${S_DISPLAY[$sidx]}")" \
                "$(json_escape "${S_SHA[$sidx]}")" "$(json_escape "${JOB_CONTENT_SHA[$i]}")" \
                "${JOB_MODES[$i]}" "${JOB_STATE[$i]}" "$(json_escape "${JOB_FLAGS[$i]}")"
            inc_first=1
            if [ -n "${JOB_INCLUDES[$i]}" ]; then
                while IFS= read -r inc_path; do
                    [ -n "$inc_path" ] || continue
                    inc_sha="$(compute_sha256_hex "$inc_path")"
                    if [ "$inc_first" -eq 0 ]; then
                        printf ', '
                    fi
                    printf '{"path": "%s", "sha256": "%s"}' "$(json_escape "$(display_shader_path "$inc_path")")" "$inc_sha"
                    inc_first=0
                done <<EOF
${JOB_INCLUDES[$i]}
EOF
            fi
            printf ']'
            if [ "${JOB_STATE[$i]}" = "compiled" ]; then
                printf ', "artifact_sha256": "%s"' "$(json_escape "${JOB_ARTIFACT_SHA[$i]}")"
            else
                printf ', "reason": "%s"' "$(json_escape "${JOB_REASON[$i]}")"
            fi
            if [ "$i" -lt "$(( ${#JOB_SHADER[@]} - 1 ))" ]; then
                printf '},\n'
            else
                printf '}\n'
            fi
            i=$((i + 1))
        done
        printf '  ]\n'
        printf '}\n'
    } > "$RECEIPT_TMP"
}

if [ "$#" -eq 0 ]; then
    echo "[quicksilver] ERROR: precompile_metallibs.sh requires at least one shader input" >&2
    exit 1
fi

S_ARG_PATHS=()
S_ARG_MODES=()
S_ARG_STDS=()
while [ "$#" -gt 0 ]; do
    if [ "$1" != "--shader" ]; then
        echo "[quicksilver] ERROR: precompile arguments must be --shader <path>:<modes>:<std> groups; got: $1" >&2
        exit 1
    fi
    if [ "$#" -lt 2 ]; then
        echo "[quicksilver] ERROR: --shader requires <path>:<modes>:<std>" >&2
        exit 1
    fi
    spec="$2"
    case "$spec" in
        *:*:*) ;;
        *)
            echo "[quicksilver] ERROR: --shader spec must be <path>:<modes>:<std> (missing :<modes>:<std>): $spec" >&2
            exit 1
            ;;
    esac
    std_spec="${spec##*:}"
    rem="${spec%:*}"
    modes_spec="${rem##*:}"
    path_spec="${rem%:*}"
    S_ARG_PATHS+=("$path_spec")
    S_ARG_MODES+=("$modes_spec")
    S_ARG_STDS+=("$std_spec")
    shift 2
done

for idx in "${!S_ARG_PATHS[@]}"; do
    src="${S_ARG_PATHS[$idx]}"
    modes_csv="${S_ARG_MODES[$idx]}"
    std_spec="${S_ARG_STDS[$idx]}"
    if [ -z "$src" ] || [ ! -f "$src" ]; then
        echo "[quicksilver] ERROR: precompile input not found: $src" >&2
        exit 1
    fi
    if [ -z "$modes_csv" ]; then
        echo "[quicksilver] ERROR: empty mode list for shader: $src" >&2
        exit 1
    fi
    if ! valid_std "$std_spec"; then
        echo "[quicksilver] ERROR: unknown shader standard '$std_spec' for $src (allowed: metal3.2, metal4)" >&2
        exit 1
    fi
    modes_norm=""
    case "$modes_csv" in
        ,*|*,|*,,*)
            echo "[quicksilver] ERROR: empty mode token in '$modes_csv' for $src" >&2
            exit 1
            ;;
    esac
    old_ifs="$IFS"
    IFS=','
    set -f
    for m in $modes_csv; do
        if ! valid_modes "$m"; then
            set +f
            IFS="$old_ifs"
            echo "[quicksilver] ERROR: unknown shader mode '$m' for $src (allowed: fast, precise)" >&2
            exit 1
        fi
        case " $modes_norm " in
            *" $m "*) ;;
            *) modes_norm="${modes_norm:+$modes_norm }$m" ;;
        esac
    done
    set +f
    IFS="$old_ifs"
    base="$(basename "$src")"
    requires4=0
    if [ "$std_spec" = "metal4" ]; then
        requires4=1
    fi
    S_PATHS+=("$src")
    S_DISPLAY+=("$(display_shader_path "$src")")
    S_NAMES+=("$base")
    S_SHA+=("$(compute_sha256_hex "$src")")
    S_CANON+=("$(canonical_path "$src")")
    S_REQUIRES4+=("$requires4")
    S_MODE_LISTS+=("$modes_norm")
done

s_count="${#S_PATHS[@]}"
i=0
while [ "$i" -lt "$s_count" ]; do
    j=$((i + 1))
    while [ "$j" -lt "$s_count" ]; do
        dup_kind=""
        if [ "${S_CANON[$i]}" = "${S_CANON[$j]}" ] || [ "${S_PATHS[$i]}" -ef "${S_PATHS[$j]}" ]; then
            dup_kind="canonical path"
        elif [ "${S_NAMES[$i]}" = "${S_NAMES[$j]}" ]; then
            dup_kind="basename (${S_NAMES[$i]})"
        elif [ "${S_SHA[$i]}" = "${S_SHA[$j]}" ]; then
            dup_kind="source sha256 (${S_SHA[$i]})"
        fi
        if [ -n "$dup_kind" ]; then
            echo "[quicksilver] ERROR: duplicate precompile inputs refused: ${S_DISPLAY[$i]} and ${S_DISPLAY[$j]} share a ${dup_kind}" >&2
            exit 1
        fi
        j=$((j + 1))
    done
    i=$((i + 1))
done

si=0
while [ "$si" -lt "$s_count" ]; do
    base="${S_NAMES[$si]}"
    for mode in ${S_MODE_LISTS[$si]}; do
        mode_int=1
        if [ "$mode" = "fast" ]; then
            mode_int=0
        fi
        JOB_SHADER+=("$si")
        JOB_NAMES+=("$base")
        JOB_CONTENT_SHA+=("")
        JOB_MODES+=("$mode")
        JOB_MODE_INTS+=("$mode_int")
        JOB_STD_FLAGS+=("")
        JOB_LANG_VERS+=("0")
        JOB_FLAGS+=("")
        JOB_INCLUDES+=("")
        JOB_STATE+=("pending")
        JOB_REASON+=("")
        JOB_ARTIFACT_SHA+=("")
    done
    si=$((si + 1))
done

FETCH_PINNED="${SCRIPT_DIR}/ci/fetch-pinned.sh"
if [ ! -f "$FETCH_PINNED" ]; then
    echo "[quicksilver] ERROR: scripts/ci/fetch-pinned.sh is required to verify the pinned Metal toolchain" >&2
    exit 1
fi
INSTALLED_DIR=""
verify_rc=0
verify_out="$(bash "$FETCH_PINNED" --verify metal-toolchain)" || verify_rc=$?
if [ "$verify_rc" -eq 0 ]; then
    IFS=$'\t' read -r METAL_BIN METALLIB_BIN ADMITTED_VERSION COMPILER_VERSION INSTALLED_DIR <<< "$verify_out"
    if [ -z "$METAL_BIN" ] || [ -z "$METALLIB_BIN" ] || [ -z "$ADMITTED_VERSION" ] || [ -z "$COMPILER_VERSION" ]; then
        echo "[quicksilver] ERROR: fetch-pinned.sh --verify metal-toolchain returned incomplete output" >&2
        exit 1
    fi
elif [ "$verify_rc" -eq 3 ]; then
    TOOLCHAIN_STATE="absent"
    TOOLCHAIN_REASON="Metal toolchain not installed"
else
    echo "[quicksilver] ERROR: INCOMPLETE / unverified — Metal toolchain verification failed against scripts/ci/pins.tsv (rc=${verify_rc}); failing closed." >&2
    exit 1
fi

if [ "$TOOLCHAIN_STATE" = "ok" ]; then
    # Prevent inherited MACOSX_DEPLOYMENT_TARGET (e.g. 14.0/15.0) from blocking Metal 4.0 compilation.
    unset MACOSX_DEPLOYMENT_TARGET

    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/qs_precompile.XXXXXX")"

    cat > "${TMP_DIR}/probe32.metal" <<'EOF'
#include <metal_stdlib>
using namespace metal;
kernel void qs_probe32() {}
EOF

    PROBE32_LOG="${TMP_DIR}/probe32.log"
    if "$METAL_BIN" -std=metal3.2 -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe32.air" >"$PROBE32_LOG" 2>&1 \
       && "$METALLIB_BIN" "${TMP_DIR}/probe32.air" -o "${TMP_DIR}/probe32.metallib" >>"$PROBE32_LOG" 2>&1; then
        METAL32_STD="-std=metal3.2"
    elif "$METAL_BIN" -std=metal3.2 -mmacosx-version-min=15.0 -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe32.air" >>"$PROBE32_LOG" 2>&1 \
       && "$METALLIB_BIN" "${TMP_DIR}/probe32.air" -o "${TMP_DIR}/probe32.metallib" >>"$PROBE32_LOG" 2>&1; then
        METAL32_STD="-std=metal3.2 -mmacosx-version-min=15.0"
    else
        if [ -s "$PROBE32_LOG" ]; then
            head -n 20 "$PROBE32_LOG" >&2 || true
        fi
        TOOLCHAIN_STATE="absent"
        TOOLCHAIN_REASON="Metal 3.2 probe compile/link failed"
        COMPILER_VERSION="absent"
    fi
fi

if [ "$TOOLCHAIN_STATE" = "absent" ]; then
    echo "INCOMPLETE: Metal toolchain unavailable — AOT metallib verification unverified (${TOOLCHAIN_REASON})" >&2
    j=0
    while [ "$j" -lt "${#JOB_SHADER[@]}" ]; do
        sidx="${JOB_SHADER[$j]}"
        JOB_STATE[j]="unverified"
        JOB_REASON[j]="Metal toolchain unavailable (${TOOLCHAIN_REASON})"
        JOB_CONTENT_SHA[j]="$(compute_job_content_sha "$j" "$sidx" "${S_PATHS[$sidx]}")"
        j=$((j + 1))
    done
    i=0
    while [ "$i" -lt "$s_count" ]; do
        echo "unverified: ${S_DISPLAY[$i]} (Metal toolchain unavailable (${TOOLCHAIN_REASON}))" >&2
        i=$((i + 1))
    done
    if is_ci_or_required; then
        echo "[quicksilver] ERROR: AOT metallib verification is required (CI=${CI:-unset}, QS_REQUIRE_METAL_AOT=${QS_REQUIRE_METAL_AOT:-unset}); failing closed." >&2
        exit 1
    fi
    stage_depfile
    stage_stub
    stage_receipt
    commit_outputs
    exit 0
fi

# shellcheck disable=SC2086
if ! "$METAL_BIN" $METAL32_STD -MMD -MF "${TMP_DIR}/probe32.d" -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe32_md.air" >"$PROBE32_LOG" 2>&1 \
   || [ ! -s "${TMP_DIR}/probe32.d" ]; then
    echo "[quicksilver] ERROR: metal compiler does not support -MMD -MF dependency output; failing closed." >&2
    if [ -s "$PROBE32_LOG" ]; then
        head -n 20 "$PROBE32_LOG" >&2 || true
    fi
    exit 1
fi

if [ ! -f "$READ_DEPFILE_SRC" ]; then
    echo "[quicksilver] ERROR: scripts/read_depfile.zig is required to read compiler -MMD depfiles via std.Build.Cache.DepTokenizer" >&2
    exit 1
fi
READ_DEPFILE_BIN="${TMP_DIR}/read_depfile"
if ! "$ZIG" build-exe "$READ_DEPFILE_SRC" --cache-dir "${TMP_DIR}/zig-cache" -femit-bin="$READ_DEPFILE_BIN" >"${TMP_DIR}/read_depfile.log" 2>&1; then
    echo "[quicksilver] ERROR: failed to build scripts/read_depfile.zig:" >&2
    cat "${TMP_DIR}/read_depfile.log" >&2 || true
    exit 1
fi

SDK_PATH="$(xcrun -sdk macosx --show-sdk-path 2>/dev/null || true)"
if [ -n "$SDK_PATH" ] && [ -d "$SDK_PATH" ]; then
    EXCLUDE_ROOT_ARGS+=(--exclude-root "$(canonical_path "$SDK_PATH")")
fi
METAL_REAL="$(canonical_path "$METAL_BIN")"
if TC_ROOT="$(find_xctoolchain_root "$METAL_REAL")"; then
    EXCLUDE_ROOT_ARGS+=(--exclude-root "$TC_ROOT")
fi
if [ -n "$INSTALLED_DIR" ] && [ -d "$INSTALLED_DIR" ]; then
    INSTALLED_REAL="$(canonical_path "$INSTALLED_DIR")"
    if TC_ROOT2="$(find_xctoolchain_root "$INSTALLED_REAL")"; then
        EXCLUDE_ROOT_ARGS+=(--exclude-root "$TC_ROOT2")
    fi
fi

# shellcheck disable=SC2086
if "$METAL_BIN" $METAL32_STD -O2 -fmetal-math-mode=safe -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_safe.air" >/dev/null 2>&1 \
   && "$METAL_BIN" $METAL32_STD -O2 -fmetal-math-mode=fast -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_fast.air" >/dev/null 2>&1; then
    PRECISE_FLAG="-O2 -fmetal-math-mode=safe"
    FAST_FLAG="-O2 -fmetal-math-mode=fast"
elif "$METAL_BIN" $METAL32_STD -O2 -fmath-mode=safe -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_safe.air" >/dev/null 2>&1 \
   && "$METAL_BIN" $METAL32_STD -O2 -fmath-mode=fast -c "${TMP_DIR}/probe32.metal" -o "${TMP_DIR}/probe_fast.air" >/dev/null 2>&1; then
    PRECISE_FLAG="-O2 -fmath-mode=safe"
    FAST_FLAG="-O2 -fmath-mode=fast"
else
    PRECISE_FLAG="-O2 -fno-fast-math"
    FAST_FLAG="-O2 -ffast-math"
fi

cat > "${TMP_DIR}/probe40.metal" <<'EOF'
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
kernel void qs_probe40() {}
EOF

if "$METAL_BIN" -std=metal4.1 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe40.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe40.air" -o "${TMP_DIR}/probe40.metallib" >/dev/null 2>&1; then
    HAS_METAL4=1
    METAL4_STD="-std=metal4.1"
    METAL4_LANG_VER="0x00040001"
elif "$METAL_BIN" -std=metal4.1 -mmacosx-version-min=27.0 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe40.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe40.air" -o "${TMP_DIR}/probe40.metallib" >/dev/null 2>&1; then
    HAS_METAL4=1
    METAL4_STD="-std=metal4.1 -mmacosx-version-min=27.0"
    METAL4_LANG_VER="0x00040001"
elif "$METAL_BIN" -std=metal4.0 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe40.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe40.air" -o "${TMP_DIR}/probe40.metallib" >/dev/null 2>&1; then
    HAS_METAL4=1
    METAL4_STD="-std=metal4.0"
    METAL4_LANG_VER="0x00040000"
elif "$METAL_BIN" -std=metal4.0 -mmacosx-version-min=26.0 -c "${TMP_DIR}/probe40.metal" -o "${TMP_DIR}/probe40.air" >/dev/null 2>&1 \
   && "$METALLIB_BIN" "${TMP_DIR}/probe40.air" -o "${TMP_DIR}/probe40.metallib" >/dev/null 2>&1; then
    HAS_METAL4=1
    METAL4_STD="-std=metal4.0 -mmacosx-version-min=26.0"
    METAL4_LANG_VER="0x00040000"
fi

si=0
while [ "$si" -lt "$s_count" ]; do
    if [ "${S_REQUIRES4[$si]}" -eq 1 ] && [ "$HAS_METAL4" -ne 1 ]; then
        echo "unverified: ${S_DISPLAY[$si]} (${NO_METAL4_REASON})" >&2
    fi
    si=$((si + 1))
done

j=0
while [ "$j" -lt "${#JOB_SHADER[@]}" ]; do
    sidx="${JOB_SHADER[$j]}"
    if [ "${S_REQUIRES4[$sidx]}" -eq 1 ] && [ "$HAS_METAL4" -ne 1 ]; then
        JOB_STATE[j]="unverified"
        JOB_REASON[j]="$NO_METAL4_REASON"
        JOB_FLAGS[j]=""
        JOB_CONTENT_SHA[j]="$(compute_job_content_sha "$j" "$sidx" "${S_PATHS[$sidx]}")"
    else
        if [ "${S_REQUIRES4[$sidx]}" -eq 1 ]; then
            JOB_STD_FLAGS[j]="$METAL4_STD"
            JOB_LANG_VERS[j]="$METAL4_LANG_VER"
        else
            JOB_STD_FLAGS[j]="$METAL32_STD"
            JOB_LANG_VERS[j]="0"
        fi
        if [ "${JOB_MODES[$j]}" = "fast" ]; then
            JOB_FLAGS[j]="${JOB_STD_FLAGS[$j]} $FAST_FLAG"
        else
            JOB_FLAGS[j]="${JOB_STD_FLAGS[$j]} $PRECISE_FLAG"
        fi
    fi
    j=$((j + 1))
done

j=0
while [ "$j" -lt "${#JOB_SHADER[@]}" ]; do
    if [ "${JOB_STATE[$j]}" = "pending" ]; then
        sidx="${JOB_SHADER[$j]}"
        src="${S_PATHS[$sidx]}"
        inc_dir="$(dirname "$src")"
        air_path="${TMP_DIR}/job_${j}.air"
        tmp_lib="${TMP_DIR}/job_${j}.metallib"
        err_path="${TMP_DIR}/job_${j}.err"
        ok_path="${TMP_DIR}/job_${j}.ok"
        dep_path="${TMP_DIR}/job_${j}.d"
        rm -f "$air_path" "$tmp_lib" "$err_path" "$ok_path" "$dep_path"
        (
            # shellcheck disable=SC2086
            if "$METAL_BIN" ${JOB_FLAGS[$j]} -I "$inc_dir" -MMD -MF "$dep_path" -c "$src" -o "$air_path" >"$err_path" 2>&1 \
               && [ -s "$dep_path" ] \
               && "$METALLIB_BIN" "$air_path" -o "$tmp_lib" >>"$err_path" 2>&1 \
               && [ -s "$tmp_lib" ]; then
                touch "$ok_path"
            else
                rm -f "$tmp_lib"
            fi
        ) &
    fi
    j=$((j + 1))
done
wait

NUM_FAILED=0
FAILED_SHADERS=""
j=0
while [ "$j" -lt "${#JOB_SHADER[@]}" ]; do
    if [ "${JOB_STATE[$j]}" = "pending" ]; then
        sidx="${JOB_SHADER[$j]}"
        tmp_lib="${TMP_DIR}/job_${j}.metallib"
        ok_path="${TMP_DIR}/job_${j}.ok"
        err_path="${TMP_DIR}/job_${j}.err"
        dep_path="${TMP_DIR}/job_${j}.d"
        if [ -f "$ok_path" ] && [ -s "$tmp_lib" ] && [ -s "$dep_path" ]; then
            if [ "${#EXCLUDE_ROOT_ARGS[@]}" -gt 0 ]; then
                md_incs="$("$READ_DEPFILE_BIN" "$dep_path" "${S_PATHS[$sidx]}" "${EXCLUDE_ROOT_ARGS[@]}")" && rd_ok=1 || rd_ok=0
            else
                md_incs="$("$READ_DEPFILE_BIN" "$dep_path" "${S_PATHS[$sidx]}")" && rd_ok=1 || rd_ok=0
            fi
            if [ "$rd_ok" -ne 1 ]; then
                NUM_FAILED=$((NUM_FAILED + 1))
                FAILED_SHADERS="${FAILED_SHADERS} ${JOB_NAMES[$j]}(${JOB_MODES[$j]})"
                rm -f "$tmp_lib"
            else
                JOB_INCLUDES[j]="$md_incs"
                JOB_CONTENT_SHA[j]="$(compute_job_content_sha "$j" "$sidx" "${S_PATHS[$sidx]}")"
                key="${JOB_CONTENT_SHA[$j]}_${JOB_MODES[$j]}"
                lib_path="${OUT_DIR}/${key}.metallib"
                make_atomic_temp "$lib_path"
                lib_tmp="$LAST_TEMP"
                cp -- "$tmp_lib" "$lib_tmp"
                mv -f -- "$lib_tmp" "$lib_path"
                JOB_STATE[j]="compiled"
                JOB_ARTIFACT_SHA[j]="$(compute_sha256_hex "$lib_path")"
            fi
        else
            NUM_FAILED=$((NUM_FAILED + 1))
            echo "[quicksilver] ERROR: AOT precompile failed for ${S_DISPLAY[$sidx]} (${JOB_MODES[$j]}):" >&2
            if [ -s "$err_path" ]; then
                cat "$err_path" >&2
            else
                echo "  (compiler produced no output; expected non-empty depfile and metallib)" >&2
            fi
            FAILED_SHADERS="${FAILED_SHADERS} ${JOB_NAMES[$j]}(${JOB_MODES[$j]})"
        fi
    fi
    j=$((j + 1))
done

if [ "$NUM_FAILED" -gt 0 ]; then
    echo "[quicksilver] ERROR: ${NUM_FAILED} AOT precompile target(s) failed (${FAILED_SHADERS# }); refusing to omit broken shaders" >&2
    exit 1
fi

make_atomic_temp "$OUT_ZIG"
ZIG_TMP="$LAST_TEMP"
{
    cat <<'EOF'
//! Auto-generated AOT precompiled Metal library table.
//! Loaded by `quicksilver` via `newLibraryWithData:` (zero runtime MSL JIT on static shaders).
pub const Entry = struct {
    name: []const u8,
    source_sha256: [32]u8,
    lang_ver: u32,
    math_mode: c_int,
    metallib: []const u8,
};

pub const entries: []const Entry = &.{
EOF
    j=0
    while [ "$j" -lt "${#JOB_SHADER[@]}" ]; do
        if [ "${JOB_STATE[$j]}" = "compiled" ]; then
            sidx="${JOB_SHADER[$j]}"
            base="${JOB_NAMES[$j]}"
            mode_int="${JOB_MODE_INTS[$j]}"
            lang_ver="${JOB_LANG_VERS[$j]}"
            lib_file="${JOB_CONTENT_SHA[$j]}_${JOB_MODES[$j]}.metallib"
            sha_hex="${S_SHA[$sidx]}"
            sha_bytes="$(hex_to_zig_bytes "$sha_hex")"
            cat <<EOF
    .{
        .name = "$(zig_escape "$base")",
        .source_sha256 = .{ ${sha_bytes} },
        .lang_ver = ${lang_ver},
        .math_mode = ${mode_int},
        .metallib = @embedFile("$(zig_escape "$lib_file")"),
    },
EOF
        fi
        j=$((j + 1))
    done
    echo "};"
} > "$ZIG_TMP"

stage_depfile
stage_receipt
commit_outputs
