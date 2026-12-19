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
