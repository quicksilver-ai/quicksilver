# SPDX-License-Identifier: Apache-2.0
# Shared runtime guard for shell test scripts (#538).
# Source from a test script and call `qs_test_done` to emit the final stdout marker.
# Marker format (`QS-TEST-DONE <32-hex-nonce>\n`) and nonce regex must stay in
# step with scripts/ci/run-test.

if [ "${#BASH_SOURCE[@]}" -lt 2 ]; then
  echo "test-lib.sh: must be sourced by a test script run through scripts/ci/run-test" >&2
  exit 1
fi

_qs_test_caller="${BASH_SOURCE[${#BASH_SOURCE[@]}-1]}"
_qs_test_self="$(realpath -- "$_qs_test_caller" 2>/dev/null || true)"
if [ -z "${QS_TEST_SCRIPT:-}" ] || [ -z "$_qs_test_self" ] || [ "${QS_TEST_SCRIPT:-}" != "$_qs_test_self" ]; then
  echo "test-lib.sh: ${_qs_test_caller} must be run through scripts/ci/run-test" >&2
  exit 1
fi
if [[ ! "${QS_TEST_NONCE:-}" =~ ^[0-9a-f]{32}$ ]]; then
  echo "test-lib.sh: missing or malformed QS_TEST_NONCE (run through scripts/ci/run-test)" >&2
  exit 1
fi
_QS_TEST_NONCE="$QS_TEST_NONCE"
unset QS_TEST_NONCE _qs_test_caller _qs_test_self

qs_test_done() {
  if [[ ! "${_QS_TEST_NONCE:-}" =~ ^[0-9a-f]{32}$ ]]; then
    echo "test-lib.sh: missing or malformed nonce in qs_test_done" >&2
    exit 1
  fi
  printf 'QS-TEST-DONE %s\n' "$_QS_TEST_NONCE"
}
