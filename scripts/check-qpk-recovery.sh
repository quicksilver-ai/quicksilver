#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
zig build-exe -lc --dep quickpack_skill --dep devmatch --dep qsyaml --dep fsopen \
    -Mroot=packages/quickpack/src/fault_cli.zig \
    -Mquickpack_skill=packages/quickpack/skills/quickpack/SKILL.md \
    -Mdevmatch=packages/quickdevice/src/devmatch.zig \
    -Mqsyaml=packages/qsyaml/src/qsyaml.zig \
    -Mfsopen=packages/fsopen/src/fsopen.zig \
    -femit-bin="$tmp/qpk-test"
scripts/ci/run-test scripts/test-qpk-recovery.sh "$tmp/qpk-test"
scripts/ci/run-test scripts/test-qpk-runtime.sh "$tmp/qpk-test"
