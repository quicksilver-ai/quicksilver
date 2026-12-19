#!/usr/bin/env bash
# Use only fixture sources and the CLI in zig-out/bin.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"
qpk=$PWD/zig-out/bin/qpk
"$qpk" --version
bash packages/quickpack/src/resolution_test.sh "$qpk"
bash packages/quickpack/src/transaction_test.sh "$qpk"
bash packages/quickpack/src/store_policy_test.sh "$qpk"
bash scripts/test-qpk-migration.sh "$qpk"
bash scripts/test-qpk-patches.sh
bash scripts/test-qpk-graph.sh
bash scripts/test-adapters.sh
bash scripts/test-qpk-licenses.sh
bash scripts/test-qpk-selection.sh
bash scripts/test-qpk-kernel-recipes.sh
bash scripts/test-qpk-device-profile.sh
bash scripts/test-tag-qpk-packages.sh
bash scripts/test-qpk-notices-symlink.sh "$qpk"
python3 scripts/test-qpk-sources.py
python3 packages/quickpack/src/gc_test.py "$qpk"
