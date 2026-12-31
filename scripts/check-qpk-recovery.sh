#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Not Debug: every install takes the SHA-256 of `zig` (185 MB), and a Debug build needs 18 s for it on some Intel CPUs.
(cd packages/quickpack && zig build fault-cli -Doptimize=ReleaseSafe --prefix "$tmp")
scripts/ci/run-test scripts/test-qpk-recovery.sh "$tmp/bin/qpk-fault-cli"
scripts/ci/run-test scripts/test-qpk-bin-and-user-install.sh "$tmp/bin/qpk-fault-cli" "$tmp/bin/qpk-fault-cli"
