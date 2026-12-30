#!/usr/bin/env bash
# Use only fixture sources and the CLI in zig-out/bin. The release dry run (test-qpk-release-dry-run.sh) runs beside this one, not in it.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"
qpk=$PWD/zig-out/bin/qpk
"$qpk" --version

# Three groups run side by side: almost all of the time goes into a few cold `zig build` calls, one core each. Every group has a home of
# its own, so no two share a qpk store. Zig's global cache stays shared; Zig locks it.
group_build_cache() {
  scripts/ci/run-test scripts/test-qpk-zig-build-cache.sh "$qpk"
}
group_release() {
  scripts/ci/run-test scripts/test-qpk-source-closure.sh "$qpk"
  scripts/ci/run-test scripts/test-tag-qpk-packages.sh
  scripts/ci/run-test scripts/test-qpk-publish-release.py "$qpk"
}
group_rest() {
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
  scripts/ci/run-test scripts/test-qpk-backend-list.sh "$qpk"
  scripts/ci/run-test scripts/test-qpk-metal.sh
  scripts/ci/run-test scripts/test-qpk-target-lock-v4.sh "$qpk"
  scripts/ci/run-test scripts/test-qpk-s3-no-recipes.sh "$qpk"
  scripts/ci/run-test scripts/test-qpk-device-profile.sh
  scripts/ci/run-test scripts/test-qpk-notices-symlink.sh "$qpk"
  scripts/ci/run-test scripts/test-qpk-argv.sh "$qpk"
  scripts/ci/run-test scripts/test-qpk-bin-and-user-install.sh "$qpk"
  scripts/ci/run-test scripts/test-qpk-init-template.py "$qpk"
  scripts/ci/run-test scripts/test-qpk-inspect.sh "$qpk"
  scripts/ci/run-test scripts/test-qpk-boundary.sh "$qpk"
  scripts/ci/run-test scripts/test-qpk-optional-read-class.sh "$qpk"
  scripts/ci/run-test scripts/test-package-qpk.sh
  scripts/ci/run-test scripts/test-qpk-installer-stop.py
  scripts/ci/run-test scripts/test-qpk-unknown-device-prompt.py "$qpk"
  scripts/ci/run-test scripts/test-qpk-build-prompt.py "$qpk"
  scripts/ci/run-test scripts/test-qpk-stop.py "$qpk"
  scripts/ci/run-test scripts/test-qpk-global-store.py "$qpk"
  scripts/ci/run-test scripts/test-qpk-generation.py "$qpk"
  scripts/ci/run-test scripts/test-qpk-build-mode.py "$qpk"
  scripts/ci/run-test scripts/check-skill-docs.py
  scripts/ci/run-test scripts/check-installer-curl-flags.py
  scripts/ci/run-test scripts/test-qpk-sources.py
  python3 packages/quickpack/src/gc_test.py "$qpk"
}

groups=(build_cache release rest)
work=$(mktemp -d "${TMPDIR:-/tmp}/qpk-projects.XXXXXX")
trap 'chmod -R u+w "$work" 2>/dev/null || true; rm -rf "$work"' EXIT
export ZIG_GLOBAL_CACHE_DIR=${ZIG_GLOBAL_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/zig}
pids=()
for g in "${groups[@]}"; do
  mkdir "$work/$g-home"
  (
    set -e
    export HOME=$work/$g-home
    unset ZDOTDIR XDG_CONFIG_HOME XDG_DATA_HOME QUICKPACK_HOME
    "group_$g"
    : > "$work/$g.done"
  ) > "$work/$g.log" 2>&1 &
  pids+=("$!")
done
# Each group's output stays together. A red group is printed last, so that its message is at the end of the log.
# Green needs both: exit status 0, and the mark that only the last line of the group writes.
red=()
for i in "${!groups[@]}"; do
  g=${groups[$i]} rc=0
  wait "${pids[$i]}" || rc=$?
  if [ "$rc" = 0 ] && [ -e "$work/$g.done" ]; then
    echo "=== group $g: passed"
    cat "$work/$g.log"
  else
    red+=("$g")
    echo "=== group $g: FAILED (exit $rc), output below"
  fi
done
for g in ${red[@]+"${red[@]}"}; do
  echo "=== output of the failed group $g"
  cat "$work/$g.log" || echo "group $g left no output"
done
[ "${#red[@]}" = 0 ] || { echo "test-qpk-projects: failed groups: ${red[*]}" >&2; exit 1; }
echo "test-qpk-projects: all ${#groups[@]} groups passed"
