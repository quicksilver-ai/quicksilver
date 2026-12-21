#!/usr/bin/env bash
# Single owner for served-plugin pin validation, branch reachability, kit/deps cache keys,
# Zig package seeding (`zig build --fetch=all`), semantic check, and `pub const ext` bridge canary.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

MODE="pr"
REPO_URL=""
SERVED_BRANCH=""
PIN_FILE="$ROOT/tests/consumer/served-plugin.pin"
QS_DIR="$ROOT"
PLUGIN_SUBDIR="plugins/qwen4_hint8"
KIT_DIR_OVERRIDE=""
TURBONAX_DIR_OVERRIDE=""
CHECKOUT_DIR=""
KEY_OS=""
KEY_ARCH=""
OUTPUT_FILE=""
REPORT_FILE=""
ZIG_GLOBAL_CACHE_OVERRIDE=""
STUB_KIT=0

usage() {
  cat >&2 <<'EOF'
Usage: scripts/ci/check-served-plugin.sh --mode pr|drift|resolve|seed-deps [options]
Options:
  --mode <mode>              pr (default), drift, resolve, or seed-deps
  --repo-url <url>           Fixed plugin repository URL (never read from pin file)
  --served-branch <name>     Served branch (default for drift: feat/quicksilver-metal)
  --pin-file <path>          Pin file holding only a 40-hex commit (default: tests/consumer/served-plugin.pin)
  --quicksilver-dir <path>   Quicksilver checkout (default: repo root)
  --plugin-subdir <rel>      Plugin subdir inside plugin repo (default: plugins/qwen4_hint8)
  --kit-dir <path>           Pre-staged kit directory (default: run plugin's scripts/fetch-kit.sh)
  --turbonax-dir <path>      Local TurboNAX checkout for offline tests (-Dturbonax=<path>)
  --checkout-dir <path>      Plugin git checkout directory (output for resolve; reused by seed-deps/pr/drift)
  --key-os <os>              Runner OS token for cache keys (required for --mode resolve)
  --key-arch <arch>          Runner arch token for cache keys (required for --mode resolve)
  --output-file <path>       Write key=value outputs (for --mode resolve)
  --report-file <path>       Write markdown status/error report (for drift/resolve)
  --zig-global-cache <path>  Override ZIG_GLOBAL_CACHE_DIR (used by seed-deps/pr/drift)
  --stub-kit                 For --mode seed-deps only: use a scratch placeholder kit manifest so Linux seed jobs can fetch remote URL deps without building the macOS kit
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
    --checkout-dir) CHECKOUT_DIR="${2:?missing value for --checkout-dir}"; shift 2 ;;
    --key-os) KEY_OS="${2:?missing value for --key-os}"; shift 2 ;;
    --key-arch) KEY_ARCH="${2:?missing value for --key-arch}"; shift 2 ;;
    --output-file) OUTPUT_FILE="${2:?missing value for --output-file}"; shift 2 ;;
    --report-file) REPORT_FILE="${2:?missing value for --report-file}"; shift 2 ;;
    --zig-global-cache) ZIG_GLOBAL_CACHE_OVERRIDE="${2:?missing value for --zig-global-cache}"; shift 2 ;;
    --stub-kit) STUB_KIT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "FAIL: unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

case "$MODE" in
  pr|drift|resolve|seed-deps) ;;
  *) echo "FAIL: invalid --mode '$MODE' (expected pr, drift, resolve, or seed-deps)" >&2; exit 2 ;;
esac

if [ "$MODE" = "drift" ] && [ -z "$SERVED_BRANCH" ]; then
  SERVED_BRANCH="feat/quicksilver-metal"
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-served-plugin.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

write_report() {
  local text="$1"
  if [ -n "$REPORT_FILE" ]; then
    mkdir -p "$(dirname "$REPORT_FILE")"
    printf '%s\n' "$text" > "$REPORT_FILE"
  fi
}

fail_with_report() {
  local msg="$1"
  echo "FAIL: $msg" >&2
  write_report "Served plugin check failed: $msg"
  exit 1
}

relpath_py() {
  python3 -c 'import os, sys; print(os.path.relpath(os.path.realpath(sys.argv[1]), os.path.realpath(sys.argv[2])))' "$1" "$2"
}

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

fetch_plugin_branches() {
  local dest="$1"
  rm -rf "$dest"
  mkdir -p "$dest"
  git -C "$dest" init -q
  git -C "$dest" fetch -q --no-tags "$REPO_URL" "+refs/heads/*:refs/remotes/origin/*"
}

verify_branch_reachable() {
  local repo="$1" sha="$2"
  local branches=""
  if git -C "$repo" rev-parse --verify --quiet "${sha}^{commit}" >/dev/null; then
    branches="$(git -C "$repo" branch -r --contains "$sha" 2>/dev/null || true)"
  fi
  if [ -z "$branches" ]; then
    return 1
  fi
  return 0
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

GLOBAL_CACHE="${ZIG_GLOBAL_CACHE_OVERRIDE:-${ZIG_GLOBAL_CACHE_DIR:-$TMP/zig-global-cache}}"
mkdir -p "$GLOBAL_CACHE"

CHECK_ERR_MSG=""
run_check_and_canary() {
  local plugin_repo="$1"
  local commit_sha="$2"
  local tag="$3"
  local plugin_build_dir="$plugin_repo/$PLUGIN_SUBDIR"
  if [ ! -f "$plugin_build_dir/build.zig" ]; then
    CHECK_ERR_MSG="served plugin $commit_sha is missing $PLUGIN_SUBDIR/build.zig"
    echo "FAIL: $CHECK_ERR_MSG" >&2
    return 1
  fi

  local kit_dir=""
  if ! kit_dir="$(stage_kit_for_checkout "$plugin_repo")"; then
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

if [ "$MODE" = "seed-deps" ]; then
  if [ -z "$CHECKOUT_DIR" ] || [ ! -d "$CHECKOUT_DIR" ]; then
    fail_with_report "--mode seed-deps requires an existing --checkout-dir"
  fi
  if [ ! -d "$QS_DIR" ]; then
    fail_with_report "quicksilver directory does not exist: $QS_DIR"
  fi
  plugin_build_dir="$CHECKOUT_DIR/$PLUGIN_SUBDIR"
  if [ ! -f "$plugin_build_dir/build.zig" ] || [ ! -f "$plugin_build_dir/build.zig.zon" ]; then
    fail_with_report "missing $PLUGIN_SUBDIR/build.zig or build.zig.zon in $CHECKOUT_DIR"
  fi
  if [ "$STUB_KIT" -eq 1 ]; then
    if [ -n "$KIT_DIR_OVERRIDE" ]; then
      fail_with_report "--stub-kit cannot be combined with --kit-dir"
    fi
    seed_checkout="$TMP/seed-stub-checkout"
    mkdir -p "$seed_checkout"
    tar -C "$CHECKOUT_DIR" --exclude='.git' --exclude='.kit' --exclude='.kit-src' -cf - . \
      | tar -C "$seed_checkout" -xf -
    mkdir -p "$seed_checkout/.kit/kit"
    cat > "$seed_checkout/.kit/kit/build.zig.zon" <<'ZON'
.{
    .name = .mlx_serve_kit,
    .version = "0.0.0",
    .fingerprint = 0xf5cd6b8ad76ae75f,
    .paths = .{""},
}
ZON
    seed_build_dir="$seed_checkout/$PLUGIN_SUBDIR"
    rel_qs="$(relpath_py "$QS_DIR" "$seed_build_dir")"
    rm -rf "$seed_build_dir/zig-pkg"
    (
      cd "$seed_build_dir"
      ZIG_GLOBAL_CACHE_DIR="$GLOBAL_CACHE" \
        zig build --fetch=all \
          --fork="$rel_qs" \
          --cache-dir "$TMP/cache-fetch"
    )
  else
    kit_dir="$(stage_kit_for_checkout "$CHECKOUT_DIR")"
    rel_qs="$(relpath_py "$QS_DIR" "$plugin_build_dir")"
    # Clear local zig-pkg so Zig always populates $GLOBAL_CACHE/p/ with the verified package archives.
    rm -rf "$plugin_build_dir/zig-pkg"
    (
      cd "$plugin_build_dir"
      ZIG_GLOBAL_CACHE_DIR="$GLOBAL_CACHE" \
        zig build --fetch=all \
          --fork="$rel_qs" \
          -Dquicksilver=true \
          -Dprecompile-metal=false \
          -Dmlx-serve-kit="$kit_dir" \
          --cache-dir "$TMP/cache-fetch"
    )
  fi
  echo "PASS served-plugin-seed-deps: populated $GLOBAL_CACHE/p via zig build --fetch=all"
elif [ "$MODE" = "resolve" ]; then
  if [ -z "$REPO_URL" ]; then
    fail_with_report "--repo-url is required (repo URL must be fixed by caller, never read from pin file)"
  fi
  if [ -z "$CHECKOUT_DIR" ]; then
    fail_with_report "--mode resolve requires --checkout-dir"
  fi
  if [ -z "$KEY_OS" ] || [ -z "$KEY_ARCH" ]; then
    fail_with_report "--mode resolve requires --key-os and --key-arch"
  fi
  if ! PIN_SHA="$(read_pin_sha "$PIN_FILE" 2>&1)"; then
    fail_with_report "$PIN_SHA"
  fi
  if ! fetch_plugin_branches "$CHECKOUT_DIR"; then
    fail_with_report "failed to fetch branches from $REPO_URL"
  fi
  if [ -n "$SERVED_BRANCH" ]; then
    if ! RESOLVED_SHA="$(git -C "$CHECKOUT_DIR" rev-parse --verify --quiet "refs/remotes/origin/${SERVED_BRANCH}^{commit}")"; then
      fail_with_report "served branch '$SERVED_BRANCH' not found in $REPO_URL"
    fi
  else
    if ! verify_branch_reachable "$CHECKOUT_DIR" "$PIN_SHA"; then
      fail_with_report "pinned commit $PIN_SHA is not reachable from any branch of $REPO_URL"
    fi
    RESOLVED_SHA="$PIN_SHA"
  fi
  git -C "$CHECKOUT_DIR" checkout -q --detach "$RESOLVED_SHA"

  for req_meta in KIT_VERSION MLX_SERVE_REF "$PLUGIN_SUBDIR/build.zig.zon"; do
    if [ ! -f "$CHECKOUT_DIR/$req_meta" ]; then
      fail_with_report "resolved commit $RESOLVED_SHA is missing required file $req_meta"
    fi
  done
  kit_ver="$(tr -d '[:space:]' < "$CHECKOUT_DIR/KIT_VERSION")"
  kit_ref="$(tr -d '[:space:]' < "$CHECKOUT_DIR/MLX_SERVE_REF")"
  if [ -z "$kit_ver" ] || ! grep -Eq '^[0-9a-f]{40}$' <<< "$kit_ref"; then
    fail_with_report "resolved commit $RESOLVED_SHA has invalid KIT_VERSION ('$kit_ver') or MLX_SERVE_REF ('$kit_ref')"
  fi
  zon_sha="$(python3 -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()[:16])' "$CHECKOUT_DIR/$PLUGIN_SUBDIR/build.zig.zon")"
  kit_key="qs-served-plugin-kit-v2-${kit_ver}-${kit_ref}-${KEY_OS}-${KEY_ARCH}"
  deps_key="qs-served-plugin-zgc-${zon_sha}-${KEY_OS}-${KEY_ARCH}"

  kv_out="$(printf 'pin_sha=%s\nresolved_sha=%s\nkit_key=%s\ndeps_key=%s\n' "$PIN_SHA" "$RESOLVED_SHA" "$kit_key" "$deps_key")"
  if [ -n "$OUTPUT_FILE" ]; then
    mkdir -p "$(dirname "$OUTPUT_FILE")"
    printf '%s\n' "$kv_out" > "$OUTPUT_FILE"
  fi
  printf '%s\n' "$kv_out"
else
  if [ -z "$REPO_URL" ]; then
    echo "FAIL: --repo-url is required (repo URL must be fixed by caller, never read from pin file)" >&2
    exit 2
  fi
  if [ ! -d "$QS_DIR" ]; then
    echo "FAIL: quicksilver directory does not exist: $QS_DIR" >&2
    exit 2
  fi
  PIN_SHA="$(read_pin_sha "$PIN_FILE")"

  if [ -n "$CHECKOUT_DIR" ]; then
    PLUGIN_DIR="$CHECKOUT_DIR"
    if [ ! -d "$PLUGIN_DIR/.git" ]; then
      fail_with_report "--checkout-dir is not a git repository: $PLUGIN_DIR"
    fi
  else
    PLUGIN_DIR="$TMP/plugin"
    fetch_plugin_branches "$PLUGIN_DIR"
  fi

  if [ "$MODE" = "pr" ]; then
    if ! verify_branch_reachable "$PLUGIN_DIR" "$PIN_SHA"; then
      echo "FAIL: pinned commit $PIN_SHA is not reachable from any branch of $REPO_URL" >&2
      exit 1
    fi
    git -C "$PLUGIN_DIR" checkout -q --detach "$PIN_SHA"
    run_check_and_canary "$PLUGIN_DIR" "$PIN_SHA" "pr"
  else
    if [ -n "$CHECKOUT_DIR" ]; then
      if ! SERVED_SHA="$(git -C "$PLUGIN_DIR" rev-parse --verify --quiet "HEAD^{commit}")"; then
        fail_with_report "--checkout-dir has no valid HEAD commit: $PLUGIN_DIR"
      fi
    else
      if ! SERVED_SHA="$(git -C "$PLUGIN_DIR" rev-parse --verify --quiet "refs/remotes/origin/${SERVED_BRANCH}^{commit}")"; then
        msg="served branch '$SERVED_BRANCH' not found in $REPO_URL"
        echo "FAIL: $msg" >&2
        write_report "Served plugin drift check failed on Quicksilver main: $msg."
        exit 1
      fi
    fi

    drift_failures=()
    if ! git -C "$PLUGIN_DIR" rev-parse --verify --quiet "${PIN_SHA}^{commit}" >/dev/null \
       || ! git -C "$PLUGIN_DIR" merge-base --is-ancestor "$PIN_SHA" "$SERVED_SHA"; then
      drift_failures+=("Pinned commit \`$PIN_SHA\` (from \`tests/consumer/served-plugin.pin\`) is not an ancestor of served branch \`$SERVED_BRANCH\` (\`$SERVED_SHA\`).")
    fi

    git -C "$PLUGIN_DIR" checkout -q --detach "$SERVED_SHA"
    if ! run_check_and_canary "$PLUGIN_DIR" "$SERVED_SHA" "drift"; then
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
fi
