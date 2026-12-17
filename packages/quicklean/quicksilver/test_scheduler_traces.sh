#!/usr/bin/env bash
# Regression tests for CheckSchedulerTraces.lean (verdict-ledger row L42):
#   1. Real fixtures/scheduler-traces replay through SchedulerTrace.replayTrace -> exit 0.
#   2. A corrected.tsv mutated to double-acquire (the L42 drift: the old
#      hand-written literal theorem still passed) -> non-zero exit.
#   3. Malformed rows, an empty file, a comment-only file, a wrong column count,
#      an unknown op/slot/terminal, a missing expected fixture, and an extra
#      unrecognized .tsv fixture -> all fail closed (non-zero exit).
set -euo pipefail
cd -P "$(dirname "$0")"

lake_bin=$(command -v lake 2>/dev/null || true)
if [[ -z "$lake_bin" && -x "$HOME/.elan/bin/lake" ]]; then
  lake_bin="$HOME/.elan/bin/lake"
fi
[[ -n "$lake_bin" ]] || { echo "ERROR: lake not found" >&2; exit 1; }

check() {
  "$lake_bin" env lean --run CheckSchedulerTraces.lean "$@"
}

reject() {
  if "$@" >/dev/null 2>&1; then
    echo "Unexpected success: $*" >&2
    exit 1
  fi
}

# 1. The committed fixtures pass.
check >/dev/null
echo "OK real scheduler trace fixtures verified"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fixtures=fixtures/scheduler-traces

fixture() {
  mkdir -p "$work/$1"
  cp "$fixtures"/*.tsv "$work/$1/"
  echo "$work/$1"
}

# 2. Mutating corrected.tsv to a double-acquire (drop the abort row) must fail.
dir=$(fixture drift)
awk -F '\t' '$1 != "abort"' "$fixtures/corrected.tsv" > "$dir/corrected.tsv"
reject check "$dir"
echo "OK corrected.tsv double-acquire drift rejected"

# 3. Malformed rows and missing/extra fixtures fail closed.
dir=$(fixture malformed)
printf 'acquire\t0\t1\t0\t1\n' > "$dir/corrected.tsv"
reject check "$dir"
echo "OK wrong column count rejected"

dir=$(fixture unknown-op)
sed 's/^abort/abortx/' "$fixtures/corrected.tsv" > "$dir/corrected.tsv"
reject check "$dir"
echo "OK unknown op rejected"

dir=$(fixture bad-int)
sed 's/^abort\t0\t1\t0\t1\tnone/abort\t0\tx\t0\t1\tnone/' "$fixtures/corrected.tsv" > "$dir/corrected.tsv"
reject check "$dir"
echo "OK non-integer field rejected"

dir=$(fixture unknown-terminal)
sed 's/^abort\t0\t1\t0\t1\tnone/abort\t0\t1\t0\t1\tdone/' "$fixtures/corrected.tsv" > "$dir/corrected.tsv"
reject check "$dir"
echo "OK unknown terminal rejected"

dir=$(fixture empty)
: > "$dir/corrected.tsv"
reject check "$dir"
echo "OK empty fixture rejected"

dir=$(fixture header-only)
head -n 2 "$fixtures/corrected.tsv" > "$dir/corrected.tsv"
reject check "$dir"
echo "OK comment-only fixture rejected"

dir=$(fixture missing)
rm "$dir/poisoned-reuse.tsv"
reject check "$dir"
echo "OK missing expected fixture rejected"

dir=$(fixture extra)
printf 'acquire\t0\t1\t0\t1\tnone\n' > "$dir/unexpected.tsv"
reject check "$dir"
echo "OK unrecognized extra tsv rejected"

reject check "$work/does-not-exist"
echo "OK missing fixtures directory rejected"

echo "ALL SCHEDULER TRACE CHECK TESTS PASSED"
