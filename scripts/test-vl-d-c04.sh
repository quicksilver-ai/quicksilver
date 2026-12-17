#!/usr/bin/env bash
# Regression tests for VL-D C04 + workflow-wide pipefail checker (#248).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CHECKER="$ROOT/scripts/check-workflow-pipefail.rb"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/vl-d-c04.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

expect_fail_msg() {
  local label="$1" dir="$2" needle1="$3" needle2="$4"
  local out rc=0
  out=$(ruby "$CHECKER" "$dir" 2>&1) || rc=$?
  if [ "$rc" -ne 0 ] && printf '%s' "$out" | grep -Fq "FAIL:" \
     && printf '%s' "$out" | grep -Fq "$needle1" \
     && printf '%s' "$out" | grep -Fq "$needle2"; then
    pass "$label"
  else
    fail "$label" "rc=$rc expected FAIL+($needle1)+($needle2) got: $out"
  fi
}

# 1. Current repo .github/ tree passes.
if out=$(ruby "$CHECKER" "$ROOT/.github" 2>&1); then
  pass "C04a current .github/ tree passes pipefail check ($out)"
else
  fail "C04a current .github/ tree passes pipefail check" "$out"
fi

# 2. Missing top-level defaults.run.shell (matches pre-fix main workflows) fails closed.
mkdir -p "$TMP/missing-default"
cat > "$TMP/missing-default/bad.yml" <<'YAML'
name: Bad
on: push
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok | tee out.log
YAML
expect_fail_msg "C04b missing defaults.run.shell rejected" "$TMP/missing-default" \
  "bad.yml" "missing or non-pipefail top-level defaults.run.shell"

# 3. Step shell override without -o pipefail fails closed.
mkdir -p "$TMP/bad-step-shell"
cat > "$TMP/bad-step-shell/override.yml" <<'YAML'
name: BadStepShell
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Unsafe override
        shell: bash
        run: echo ok | head -n 1
YAML
expect_fail_msg "C04c step shell override without pipefail rejected" "$TMP/bad-step-shell" \
  "override.yml" "jobs.build.steps[Unsafe override].shell"

# 4. Job defaults.run.shell override without -o pipefail fails closed.
mkdir -p "$TMP/bad-job-shell"
cat > "$TMP/bad-job-shell/job-override.yml" <<'YAML'
name: BadJobShell
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    defaults:
      run:
        shell: bash -e {0}
    steps:
      - run: echo ok
YAML
expect_fail_msg "C04d job shell override without pipefail rejected" "$TMP/bad-job-shell" \
  "job-override.yml" "jobs.build.defaults.run.shell"

# 4b. Composite action under .github/actions/**/action.yml with non-pipefail shell must fail.
mkdir -p "$TMP/bad-composite/workflows" "$TMP/bad-composite/actions/demo"
cat > "$TMP/bad-composite/workflows/ok.yml" <<'YAML'
name: Ok
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
cat > "$TMP/bad-composite/actions/demo/action.yml" <<'YAML'
name: BadComposite
description: Composite action with unsafe bash shell
runs:
  using: composite
  steps:
    - name: Unsafe composite step
      shell: bash
      run: echo ok | head -n 1
YAML
expect_fail_msg "C04i composite action with shell: bash rejected" "$TMP/bad-composite" \
  "actions/demo/action.yml" "runs.steps[Unsafe composite step].shell"

# 4c. Flag negation: +o pipefail or +e after -eo pipefail must fail.
mkdir -p "$TMP/bad-plus-pipefail"
cat > "$TMP/bad-plus-pipefail/neg.yml" <<'YAML'
name: NegPipefail
on: push
defaults:
  run:
    shell: bash -eo pipefail +o pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
expect_fail_msg "C04j +o pipefail negation rejected" "$TMP/bad-plus-pipefail" \
  "neg.yml" "missing or non-pipefail top-level defaults.run.shell"

mkdir -p "$TMP/bad-plus-e"
cat > "$TMP/bad-plus-e/neg.yml" <<'YAML'
name: NegErrexit
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Disable errexit
        shell: bash -eo pipefail +e {0}
        run: echo ok
YAML
expect_fail_msg "C04k +e negation rejected" "$TMP/bad-plus-e" \
  "neg.yml" "jobs.build.steps[Disable errexit].shell"

# 4e. Local uses: pointing outside .github/ must fail closed.
mkdir -p "$TMP/bad-local-uses/workflows"
cat > "$TMP/bad-local-uses/workflows/outside.yml" <<'YAML'
name: OutsideUses
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: External local action
        uses: ./actions/outside
YAML
expect_fail_msg "C04m local uses outside .github/ rejected" "$TMP/bad-local-uses" \
  "outside.yml" "jobs.build.steps[External local action].uses"

# 4f. Local uses: with .. traversal out of .github/ must fail closed.
mkdir -p "$TMP/bad-traversal-uses/workflows"
cat > "$TMP/bad-traversal-uses/workflows/traversal.yml" <<'YAML'
name: TraversalUses
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Dotdot escape 1
        uses: ./.github/../actions/outside
      - name: Dotdot escape 2
        uses: ./.github/actions/../../actions/outside
YAML
expect_fail_msg "C04n local uses .. traversal out of .github/ rejected" "$TMP/bad-traversal-uses" \
  "traversal.yml" "jobs.build.steps[Dotdot escape 1].uses"
expect_fail_msg "C04o nested .. traversal out of .github/ rejected" "$TMP/bad-traversal-uses" \
  "traversal.yml" "jobs.build.steps[Dotdot escape 2].uses"

# 4d. Compliant composite action + re-enabled flags pass.
mkdir -p "$TMP/good-composite/workflows" "$TMP/good-composite/actions/demo"
cat > "$TMP/good-composite/workflows/ok.yml" <<'YAML'
name: Ok
on: push
defaults:
  run:
    shell: bash +e -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
cat > "$TMP/good-composite/actions/demo/action.yml" <<'YAML'
name: GoodComposite
description: Composite action with pipefail
runs:
  using: composite
  steps:
    - name: Safe composite step
      shell: bash -eo pipefail {0}
      run: echo ok
YAML
if out=$(ruby "$CHECKER" "$TMP/good-composite" 2>&1); then
  pass "C04l compliant composite action and re-enabled flags pass ($out)"
else
  fail "C04l compliant composite action and re-enabled flags" "$out"
fi

# 5. C04 qpk skill print smoke: old pipeline masks panic; new snippet fails closed and handles 100 lines.
cat > "$TMP/qpk-panic" <<'SH'
#!/bin/sh
echo "panic: simulated failure" >&2
exit 101
SH
cat > "$TMP/qpk-empty" <<'SH'
#!/bin/sh
exit 0
SH
cat > "$TMP/qpk-ok" <<'SH'
#!/bin/sh
i=1
while [ "$i" -le 100 ]; do
  echo "line $i"
  i=$((i + 1))
done
SH
chmod 755 "$TMP/qpk-panic" "$TMP/qpk-empty" "$TMP/qpk-ok"

if bash -e -c '"$1" skill print | head -n 5 >/dev/null' _ "$TMP/qpk-panic" 2>/dev/null; then
  pass "C04e old bash -e + head -n 5 masks qpk panic (bug reproduced)"
else
  fail "C04e old bash -e + head -n 5" "expected old pattern to mask panic"
fi

if bash -eo pipefail -c 'skill_out=$("$1" skill print); test -n "$skill_out"; printf "%s\n" "$skill_out" | sed -n "1,5p" >/dev/null' _ "$TMP/qpk-panic" 2>/dev/null; then
  fail "C04f new snippet must reject panicking qpk" "unexpected exit 0"
else
  pass "C04f new snippet rejects panicking qpk"
fi

if bash -eo pipefail -c 'skill_out=$("$1" skill print); test -n "$skill_out"; printf "%s\n" "$skill_out" | sed -n "1,5p" >/dev/null' _ "$TMP/qpk-empty" 2>/dev/null; then
  fail "C04g new snippet must reject empty stdout" "unexpected exit 0"
else
  pass "C04g new snippet rejects empty stdout"
fi

if lines=$(bash -eo pipefail -c 'skill_out=$("$1" skill print); test -n "$skill_out"; printf "%s\n" "$skill_out" | sed -n "1,5p"' _ "$TMP/qpk-ok") && [ "$(printf '%s\n' "$lines" | wc -l | tr -d ' ')" = "5" ]; then
  pass "C04h new snippet passes 100-line stdout with 0 SIGPIPE"
else
  fail "C04h new snippet on 100-line stdout" "failed or wrong line count"
fi

echo "VL-D C04 checks: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
