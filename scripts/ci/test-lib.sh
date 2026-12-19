# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# Shared runtime guard for shell test scripts (#538, silent-test-pass rev 3.1).
# Source from a test script run through scripts/ci/run-test; completion is
# recorded by scripts/ci/run-test itself after the script body returns.

if [ "${qs_run_test_shell:-}" != "1" ] || [ "${#BASH_SOURCE[@]}" -eq 0 ]; then
  echo "test-lib.sh: ${0:-<script>} must be sourced by a test script run through scripts/ci/run-test" >&2
  exit 1
fi
