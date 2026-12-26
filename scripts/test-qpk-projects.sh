#!/usr/bin/env bash
# Use only fixture sources and the CLI in zig-out/bin. The release dry run (test-qpk-release-dry-run.sh) runs beside this one, not in it.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"
qpk=$PWD/zig-out/bin/qpk
"$qpk" --version
scripts/ci/run-test packages/quickpack/src/resolution_test.sh "$qpk"
scripts/ci/run-test packages/quickpack/src/transaction_test.sh "$qpk"
scripts/ci/run-test packages/quickpack/src/store_policy_test.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-migration.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-patches.sh
scripts/ci/run-test scripts/test-qpk-graph.sh
scripts/ci/run-test scripts/test-adapters.sh
scripts/ci/run-test scripts/test-qpk-licenses.sh
scripts/ci/run-test scripts/test-qpk-license-gate.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-selection.sh
scripts/ci/run-test scripts/test-qpk-metal.sh
scripts/ci/run-test scripts/test-qpk-zig-build-cache.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-target-lock-v4.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-s3-no-recipes.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-device-profile.sh
scripts/ci/run-test scripts/test-tag-qpk-packages.sh
scripts/ci/run-test scripts/test-qpk-notices-symlink.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-argv.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-bin-and-user-install.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-inspect.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-boundary.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-optional-read-class.sh "$qpk"
scripts/ci/run-test scripts/test-package-qpk.sh
scripts/ci/run-test scripts/test-qpk-unknown-device-prompt.py "$qpk"
scripts/ci/run-test scripts/test-qpk-build-prompt.py "$qpk"
scripts/ci/run-test scripts/test-qpk-global-store.py "$qpk"
scripts/ci/run-test scripts/test-qpk-build-mode.py "$qpk"
scripts/ci/run-test scripts/check-skill-docs.py
scripts/ci/run-test scripts/test-qpk-sources.py
scripts/ci/run-test scripts/test-qpk-standalone-install.sh "$qpk"
scripts/ci/run-test scripts/test-qpk-publish-release.py "$qpk"
python3 packages/quickpack/src/gc_test.py "$qpk"
