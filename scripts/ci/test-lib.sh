# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# Shared runtime guard for shell test scripts (#538, silent-test-pass rev 3.1).
# Source from a test script run through scripts/ci/run-test; completion is
# recorded by scripts/ci/run-test itself after the script body returns.

# shellcheck disable=SC2154 # set unexported by scripts/ci/run-test before eval
qs_guard_decl="$(declare -p qs_run_test_shell 2>/dev/null || true)"
qs_guard_flags=""
case "$qs_guard_decl" in
  "declare -"*)
    qs_guard_flags="${qs_guard_decl#declare }"
    qs_guard_flags="${qs_guard_flags%% *}"
    ;;
esac

if [ "${qs_run_test_shell:-}" != "1" ] || [ "${#BASH_SOURCE[@]}" -eq 0 ] \
   || [[ "$qs_guard_flags" == *x* ]]; then
  echo "test-lib.sh: ${0:-<script>} must be sourced by a test script run through scripts/ci/run-test" >&2
  exit 1
fi

if [ -n "${qs_test_lib_loaded:-}" ]; then
  echo "test-lib.sh: ${0:-<script>} cannot load test-lib.sh more than once in one shell (run nested tests via scripts/ci/run-test)" >&2
  exit 1
fi
qs_test_lib_loaded=1

# Single-owner guard for embedded Python heredocs in shell test scripts (#646, T7 design D1).
# Appends a top-level completion-marker write to the heredoc body in a private temp file and
# fails closed if Python exits 0 before reaching the end of the block (for example via an
# accidental sys.exit(0), raise SystemExit(0), or os._exit(0)).
# Usage: qs_run_python_block python3 [flags] - [args...] <<'PY'
qs_run_python_block() {
  if [ "$#" -lt 1 ]; then
    echo "test-lib.sh: FAIL: qs_run_python_block requires a python command" >&2
    return 2
  fi
  (
    set -euo pipefail
    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/qs-py-block.XXXXXX")"
    tmp_dir="$(cd "$tmp_dir" && pwd -P)"
    trap 'rm -rf "$tmp_dir"' EXIT
    trap 'rm -rf "$tmp_dir"; trap - INT; kill -INT $$' INT
    trap 'rm -rf "$tmp_dir"; trap - TERM; kill -TERM $$' TERM
    py_file="$tmp_dir/body.py"
    done_file="$tmp_dir/done"
    case "$done_file" in
      *$'\n'*)
        echo "test-lib.sh: FAIL: TMPDIR contains newline" >&2
        exit 1
        ;;
    esac
    cat > "$py_file"
    py_done="$(printf '%s' "$done_file" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g')"
    printf '\nwith __import__("builtins").open("%s", "w") as _qs_py_done:\n    _qs_py_done.write("done\\n")\n' "$py_done" >> "$py_file"
    rc=0
    "$@" < "$py_file" || rc=$?
    if [ "$rc" -ne 0 ]; then
      exit "$rc"
    fi
    if [ ! -f "$done_file" ]; then
      echo "test-lib.sh: FAIL: embedded Python exited 0 without reaching end of block" >&2
      exit 1
    fi
  )
}
