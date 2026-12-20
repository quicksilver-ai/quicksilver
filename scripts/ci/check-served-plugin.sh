#!/usr/bin/env bash
# Gate owner for served-plugin API compatibility: compiles the pinned served plugin
# (`plugins/qwen4_hint8` by default) against this Quicksilver checkout via semantic analysis
# (`zig build check -Dquicksilver=true -Dprecompile-metal=false`) and proves the bridge was
# actually compiled via the `pub const ext` canary.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

MODE="pr"
REPO_URL=""
SERVED_BRANCH="feat/quicksilver-metal"
PIN_FILE="$ROOT/tests/consumer/served-plugin.pin"
QS_DIR="$ROOT"
PLUGIN_SUBDIR="plugins/qwen4_hint8"
KIT_DIR_OVERRIDE=""
TURBONAX_DIR_OVERRIDE=""
REPORT_FILE=""

usage() {
  cat >&2 <<'EOF'
Usage: scripts/ci/check-served-plugin.sh --repo-url <url> [options]
Options:
  --mode pr|drift          PR gate (default) or main-push drift check
  --repo-url <url>         Fixed plugin repository URL (required; never read from pin file)
  --served-branch <name>   Served branch for --mode drift (default: feat/quicksilver-metal)
  --pin-file <path>        Pin file containing only a 40-hex commit (default: tests/consumer/served-plugin.pin)
  --quicksilver-dir <path> Quicksilver checkout to compile against (default: repo root)
  --plugin-subdir <rel>    Plugin subdirectory inside plugin repo (default: plugins/qwen4_hint8)
  --kit-dir <path>         Pre-staged kit directory (default: run plugin's scripts/fetch-kit.sh)
  --turbonax-dir <path>    Local TurboNAX checkout for offline tests (-Dturbonax=<path>)
  --report-file <path>     Optional markdown report output (used by drift mode)
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --mode) MODE="${2:?missing value for --mode}"; shift 2 ;;
    --repo-url) REPO_URL="${2:?missing value for --repo-url}"; shift 2 ;;
    --served-branch) SERVED_BRANCH="${2:?missing value for --served-branch}"; shift 2 ;;
    --pin-file) PIN_FILE="${2:?missing value for --pin-file}"; shift 2 ;;
    --quicksilver-dir) QS_DIR="${2:?missing value for --quicksilver-dir}"; shift 2 ;;
    --plugin-subdir) PLUGIN_SUBDIR="${2:?missing value for --plugin-subdir}"; shift 2 ;;
    --kit-dir) KIT_DIR_OVERRIDE="${2:?missing value for --kit-dir}"; shift 2 ;;
    --turbonax-dir) TURBONAX_DIR_OVERRIDE="${2:?missing value for --turbonax-dir}"; shift 2 ;;
    --report-file) REPORT_FILE="${2:?missing value for --report-file}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "FAIL: unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

case "$MODE" in
  pr|drift) ;;
  *) echo "FAIL: invalid --mode '$MODE' (expected pr or drift)" >&2; exit 2 ;;
esac

if [ -z "$REPO_URL" ]; then
  echo "FAIL: --repo-url is required (repo URL must be fixed by caller, never read from pin file)" >&2
  exit 2
fi

if [ ! -d "$QS_DIR" ]; then
  echo "FAIL: quicksilver directory does not exist: $QS_DIR" >&2
  exit 2
fi

read_pin_sha() {
  local file="$1"
  if [ -L "$file" ]; then
    echo "FAIL: pin file must not be a symlink: $file" >&2
    return 1
  fi
  if [ ! -f "$file" ]; then
    echo "FAIL: pin file not found: $file" >&2
    return 1
  fi
  local sha=""
  sha="$(python3 - "$file" <<'PY'
import pathlib, re, sys
raw = pathlib.Path(sys.argv[1]).read_bytes()
if b"\r" in raw:
    sys.stderr.write("FAIL: pin file must use LF line endings only\n")
    sys.exit(1)
try:
    text = raw.decode("ascii")
except UnicodeDecodeError:
    sys.stderr.write("FAIL: pin file must be ASCII\n")
    sys.exit(1)
lines = text.splitlines()
if len(lines) != 1 or not re.fullmatch(r"[0-9a-f]{40}", lines[0]):
    sys.stderr.write("FAIL: pin file must contain only a single 40-lowercase-hex commit SHA\n")
    sys.exit(1)
print(lines[0])
PY
)" || return 1
  printf '%s\n' "$sha"
}

PIN_SHA="$(read_pin_sha "$PIN_FILE")"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-served-plugin.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PLUGIN_DIR="$TMP/plugin"
git -C "$TMP" init -q plugin
git -C "$PLUGIN_DIR" fetch -q --no-tags "$REPO_URL" "+refs/heads/*:refs/remotes/origin/*"

GLOBAL_CACHE="${ZIG_GLOBAL_CACHE_DIR:-$TMP/zig-global-cache}"
mkdir -p "$GLOBAL_CACHE"

write_report() {
  local text="$1"
  if [ -n "$REPORT_FILE" ]; then
    mkdir -p "$(dirname "$REPORT_FILE")"
    printf '%s\n' "$text" > "$REPORT_FILE"
  fi
}

relpath_py() {
  python3 -c 'import os, sys; print(os.path.relpath(os.path.realpath(sys.argv[1]), os.path.realpath(sys.argv[2])))' "$1" "$2"
}

stage_kit_for_checkout() {
  local checkout="$1"
  if [ -n "$KIT_DIR_OVERRIDE" ]; then
    if [ ! -d "$KIT_DIR_OVERRIDE" ]; then
      echo "FAIL: --kit-dir does not exist: $KIT_DIR_OVERRIDE" >&2
      return 1
    fi
    printf '%s\n' "$KIT_DIR_OVERRIDE"
    return 0
  fi
  local stager="$checkout/scripts/fetch-kit.sh"
  if [ ! -x "$stager" ]; then
    echo "FAIL: plugin commit is missing executable scripts/fetch-kit.sh" >&2
    return 1
  fi
  MLX_SERVE_KIT_FROM_SOURCE="${MLX_SERVE_KIT_FROM_SOURCE:-1}" "$stager" >&2
  if [ ! -d "$checkout/.kit/kit" ]; then
    echo "FAIL: scripts/fetch-kit.sh did not produce $checkout/.kit/kit" >&2
    return 1
  fi
  printf '%s\n' "$checkout/.kit/kit"
}

prepare_canary_quicksilver() {
  local src_qs="$1"
  local dst_qs="$2"
  rm -rf "$dst_qs"
  mkdir -p "$dst_qs"
  tar -C "$src_qs" \
    --exclude='.git' \
    --exclude='.zig-cache' \
    --exclude='zig-out' \
    --exclude='zig-pkg' \
    -cf - . | tar -C "$dst_qs" -xf -
  python3 - "$dst_qs/src/root.zig" <<'PY'
import pathlib, re, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    sys.stderr.write(f"FAIL: canary copy missing {p}\n")
    sys.exit(1)
lines = p.read_text(encoding="utf-8").splitlines(True)
kept = [l for l in lines if not re.match(r"^\s*pub\s+const\s+ext\b", l)]
if len(kept) == len(lines):
    sys.stderr.write("FAIL: canary could not locate `pub const ext` in src/root.zig\n")
    sys.exit(1)
p.write_text("".join(kept), encoding="utf-8")
PY
}

# Runs semantic check + `pub const ext` bridge canary on the currently checked-out plugin commit.
# Sets CHECK_ERR_MSG on failure and returns non-zero.
CHECK_ERR_MSG=""
run_check_and_canary() {
  local commit_sha="$1"
  local tag="$2"
  local plugin_build_dir="$PLUGIN_DIR/$PLUGIN_SUBDIR"
  if [ ! -f "$plugin_build_dir/build.zig" ]; then
    CHECK_ERR_MSG="served plugin $commit_sha is missing $PLUGIN_SUBDIR/build.zig"
    echo "FAIL: $CHECK_ERR_MSG" >&2
    return 1
  fi

  local kit_dir=""
  if ! kit_dir="$(stage_kit_for_checkout "$PLUGIN_DIR")"; then
    CHECK_ERR_MSG="failed to stage mlx-serve plugin kit for served plugin $commit_sha"
    echo "FAIL: $CHECK_ERR_MSG" >&2
    return 1
  fi

  local extra_args=()
  if [ -n "$TURBONAX_DIR_OVERRIDE" ]; then
    extra_args+=("-Dturbonax=$TURBONAX_DIR_OVERRIDE")
  fi

  local rel_qs=""
  rel_qs="$(relpath_py "$QS_DIR" "$plugin_build_dir")"

  local main_out="" main_rc=0
  main_out="$(
    cd "$plugin_build_dir"
    ZIG_GLOBAL_CACHE_DIR="$GLOBAL_CACHE" \
      zig build check \
        --fork="$rel_qs" \
        -Dquicksilver=true \
        -Dprecompile-metal=false \
        -Dmlx-serve-kit="$kit_dir" \
        --cache-dir "$TMP/cache-main-$tag" \
        ${extra_args[@]+"${extra_args[@]}"} 2>&1
  )" || main_rc=$?
  if [ "$main_rc" -ne 0 ]; then
    echo "$main_out" >&2
    CHECK_ERR_MSG="served plugin $commit_sha does not compile against this head; update tests/consumer/served-plugin.pin to a plugin commit that does"
    echo "FAIL: $CHECK_ERR_MSG" >&2
    return 1
  fi

  # Canary (B1 + bridge-location check): remove `pub const ext` in a scratch copy of Quicksilver.
  local canary_qs="$TMP/qs-canary-$tag"
  prepare_canary_quicksilver "$QS_DIR" "$canary_qs"
  local rel_canary_qs=""
  rel_canary_qs="$(relpath_py "$canary_qs" "$plugin_build_dir")"

  local canary_out="" canary_rc=0
  canary_out="$(
    cd "$plugin_build_dir"
    ZIG_GLOBAL_CACHE_DIR="$GLOBAL_CACHE" \
      zig build check \
        --fork="$rel_canary_qs" \
        -Dquicksilver=true \
        -Dprecompile-metal=false \
        -Dmlx-serve-kit="$kit_dir" \
        --cache-dir "$TMP/cache-canary-$tag" \
        ${extra_args[@]+"${extra_args[@]}"} 2>&1
  )" || canary_rc=$?

  if [ "$canary_rc" -eq 0 ]; then
    CHECK_ERR_MSG="check did not compile the bridge"
    echo "FAIL: $CHECK_ERR_MSG (canary removing pub const ext still succeeded for $commit_sha)" >&2
    return 1
  fi

  if ! grep -Eq '(^|/)src/quicksilver_bridge\.zig:[0-9]+:[0-9]+: error:' <<< "$canary_out"; then
    echo "$canary_out" >&2
    CHECK_ERR_MSG="canary failed for the wrong reason"
    echo "FAIL: $CHECK_ERR_MSG (expected compile error in src/quicksilver_bridge.zig for $commit_sha)" >&2
    return 1
  fi

  echo "PASS served-plugin-check ($tag): $commit_sha compiled and bridge canary failed in src/quicksilver_bridge.zig"
  return 0
}

if [ "$MODE" = "pr" ]; then
  # Fetch the pinned commit if it wasn't already fetched via refs/heads/*, then require branch reachability.
  if ! git -C "$PLUGIN_DIR" rev-parse --verify --quiet "${PIN_SHA}^{commit}" >/dev/null; then
    git -C "$PLUGIN_DIR" fetch -q --no-tags --depth=1 "$REPO_URL" "$PIN_SHA" >/dev/null 2>&1 || true
  fi
  branches=""
  if git -C "$PLUGIN_DIR" rev-parse --verify --quiet "${PIN_SHA}^{commit}" >/dev/null; then
    branches="$(git -C "$PLUGIN_DIR" branch -r --contains "$PIN_SHA" 2>/dev/null || true)"
  fi
  if [ -z "$branches" ]; then
    echo "FAIL: pinned commit $PIN_SHA is not reachable from any branch of $REPO_URL" >&2
    exit 1
  fi
  git -C "$PLUGIN_DIR" checkout -q --detach "$PIN_SHA"
  run_check_and_canary "$PIN_SHA" "pr"
else
  # Drift mode (push to main): verify (1) pin is an ancestor of served branch, and (2) served branch head
  # passes the same semantic check + bridge canary against main.
  if ! SERVED_SHA="$(git -C "$PLUGIN_DIR" rev-parse --verify --quiet "refs/remotes/origin/${SERVED_BRANCH}^{commit}")"; then
    msg="served branch '$SERVED_BRANCH' not found in $REPO_URL"
    echo "FAIL: $msg" >&2
    write_report "Served plugin drift check failed on Quicksilver main: $msg."
    exit 1
  fi

  drift_failures=()
  if ! git -C "$PLUGIN_DIR" rev-parse --verify --quiet "${PIN_SHA}^{commit}" >/dev/null \
     || ! git -C "$PLUGIN_DIR" merge-base --is-ancestor "$PIN_SHA" "$SERVED_SHA"; then
    drift_failures+=("Pinned commit \`$PIN_SHA\` (from \`tests/consumer/served-plugin.pin\`) is not an ancestor of served branch \`$SERVED_BRANCH\` (\`$SERVED_SHA\`).")
  fi

  git -C "$PLUGIN_DIR" checkout -q --detach "$SERVED_SHA"
  if ! run_check_and_canary "$SERVED_SHA" "drift"; then
    drift_failures+=("Served branch \`$SERVED_BRANCH\` (\`$SERVED_SHA\`) failed semantic check against Quicksilver main: $CHECK_ERR_MSG")
  fi

  if [ "${#drift_failures[@]}" -gt 0 ]; then
    qs_head="$(git -C "$QS_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
    report_lines="Served plugin drift detected on Quicksilver \`main\` (\`$qs_head\`):"$'\n'
    report_lines+="- Repo: \`$REPO_URL\`"$'\n'
    report_lines+="- Served branch: \`$SERVED_BRANCH\` (\`$SERVED_SHA\`)"$'\n'
    report_lines+="- Pinned commit: \`$PIN_SHA\`"$'\n\n'"### Findings"$'\n'
    for item in "${drift_failures[@]}"; do
      report_lines+="- $item"$'\n'
    done
    write_report "$report_lines"
    printf '%s\n' "$report_lines" >&2
    exit 1
  fi

  write_report "OK: pin \`$PIN_SHA\` is an ancestor of \`$SERVED_BRANCH\` (\`$SERVED_SHA\`), and \`$SERVED_BRANCH\` passed semantic check and bridge canary."
  echo "PASS served-plugin-drift: pin $PIN_SHA is ancestor of $SERVED_BRANCH ($SERVED_SHA) and served head compiles"
fi
