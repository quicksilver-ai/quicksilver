#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"
CHECKER="$ROOT/scripts/check-workflow-pipefail.rb"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/vl-d-c04.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

expect_fail_msg() {
  local label="$1" dir="$2" needle1="$3"
  local out rc=0
  out=$(ruby "$CHECKER" "$dir" 2>&1) || rc=$?
  if [ "$rc" -ne 0 ] && grep -Fq "FAIL: $needle1" <<< "$out"; then
    pass "$label"
  else
    fail "$label" "rc=$rc expected FAIL: $needle1 got: $out"
  fi
}

expect_pass() {
  local label="$1" dir="$2"
  local out
  if out=$(ruby "$CHECKER" "$dir" 2>&1); then
    pass "$label ($out)"
  else
    fail "$label" "$out"
  fi
}

workflow_header() {
  cat <<'YAML'
name: Case
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
YAML
}

expect_pass "C04a current .github/ tree passes pipefail check" "$ROOT/.github"

mkdir -p "$TMP/missing-default/workflows"
cat > "$TMP/missing-default/workflows/bad.yml" <<'YAML'
name: Bad
"on": push
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok | tee out.log
YAML
expect_fail_msg "C04b missing defaults.run.shell rejected" "$TMP/missing-default" \
  "$TMP/missing-default/workflows/bad.yml: jobs.build.steps[index 0].shell: effective shell must equal"

# Step shell "bash" is refused because it is not the allowed string; the runner itself
# runs an explicit bash with pipefail. Refusing it is policy.
mkdir -p "$TMP/bad-step-shell/workflows"
cat > "$TMP/bad-step-shell/workflows/override.yml" <<'YAML'
name: BadStepShell
"on": push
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
  "$TMP/bad-step-shell/workflows/override.yml: jobs.build.steps[Unsafe override].shell:"

mkdir -p "$TMP/bad-job-shell/workflows"
cat > "$TMP/bad-job-shell/workflows/job-override.yml" <<'YAML'
name: BadJobShell
"on": push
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
  "$TMP/bad-job-shell/workflows/job-override.yml: jobs.build.steps[index 0].shell: effective shell must equal"

mkdir -p "$TMP/bad-local-step/workflows"
cat > "$TMP/bad-local-step/workflows/w.yml" <<'YAML'
name: LocalStep
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Local action step
        uses: ./.github/actions/demo
YAML
expect_fail_msg "C04i step-level local uses rejected" "$TMP/bad-local-step" \
  "$TMP/bad-local-step/workflows/w.yml: jobs.build.steps[Local action step].uses: not an allowlisted uses"

mkdir -p "$TMP/bad-plus-pipefail/workflows"
cat > "$TMP/bad-plus-pipefail/workflows/neg.yml" <<'YAML'
name: NegPipefail
"on": push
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
  "$TMP/bad-plus-pipefail/workflows/neg.yml: jobs.build.steps[index 0].shell: effective shell must equal"

mkdir -p "$TMP/bad-plus-e/workflows"
cat > "$TMP/bad-plus-e/workflows/neg.yml" <<'YAML'
name: NegErrexit
"on": push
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
  "$TMP/bad-plus-e/workflows/neg.yml: jobs.build.steps[Disable errexit].shell:"

mkdir -p "$TMP/bad-reenabled/workflows"
cat > "$TMP/bad-reenabled/workflows/ok.yml" <<'YAML'
name: Reenabled
"on": push
defaults:
  run:
    shell: bash +e -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
expect_fail_msg "C04l shell string differing from the allowlist rejected" "$TMP/bad-reenabled" \
  "$TMP/bad-reenabled/workflows/ok.yml: jobs.build.steps[index 0].shell: effective shell must equal"

mkdir -p "$TMP/bad-local-uses/workflows"
cat > "$TMP/bad-local-uses/workflows/outside.yml" <<'YAML'
name: OutsideUses
"on": push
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
  "$TMP/bad-local-uses/workflows/outside.yml: jobs.build.steps[External local action].uses:"

mkdir -p "$TMP/bad-traversal-uses/workflows"
cat > "$TMP/bad-traversal-uses/workflows/traversal.yml" <<'YAML'
name: TraversalUses
"on": push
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
  "$TMP/bad-traversal-uses/workflows/traversal.yml: jobs.build.steps[Dotdot escape 1].uses:"
expect_fail_msg "C04o nested .. traversal out of .github/ rejected" "$TMP/bad-traversal-uses" \
  "$TMP/bad-traversal-uses/workflows/traversal.yml: jobs.build.steps[Dotdot escape 2].uses:"

mkdir -p "$TMP/good-reusable/workflows"
cat > "$TMP/good-reusable/workflows/r.yml" <<'YAML'
name: Reusable
"on":
  workflow_call:
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  select:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
cat > "$TMP/good-reusable/workflows/caller.yml" <<'YAML'
name: Caller
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  route:
    uses: ./.github/workflows/r.yml
  build:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262
      - uses: actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02
      - uses: actions/download-artifact@d3f86a106a0bac45b974a628896c90dbdf5c8093
      - id: pin
        run: |
          zig_cache_dir=$(bash scripts/ci/fetch-pinned.sh --cache-dir zig)
          echo "zig_cache_dir=${zig_cache_dir}" >> "$GITHUB_OUTPUT"
      - uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9
        with:
          path: ${{ steps.pin.outputs.zig_cache_dir }}
          key: test-zig-pin
      - run: echo ok
YAML
expect_pass "C04p job-level reusable workflow and allowlisted actions pass" "$TMP/good-reusable"

mkdir -p "$TMP/bad-cache-tag/workflows"
cat > "$TMP/bad-cache-tag/workflows/w.yml" <<'YAML'
name: BadCacheTag
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - uses: actions/cache@v6
      - run: echo ok
YAML
expect_fail_msg "C04p2 unpinned actions/cache@v6 tag rejected" "$TMP/bad-cache-tag" \
  "$TMP/bad-cache-tag/workflows/w.yml: jobs.build.steps[index 0].uses: not an allowlisted uses"

mkdir -p "$TMP/t-expr-defaults/workflows"
cat > "$TMP/t-expr-defaults/workflows/w.yml" <<'YAML'
name: ExprDefaults
"on": push
defaults:
  run: ${{ fromJSON('{"shell":"sh {0}"}') }}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
expect_fail_msg "T1 expression defaults.run fails" "$TMP/t-expr-defaults" \
  "$TMP/t-expr-defaults/workflows/w.yml: defaults.run: must be a mapping"

mkdir -p "$TMP/t-expr-key/workflows"
cat > "$TMP/t-expr-key/workflows/w.yml" <<'YAML'
name: ExprKey
"on": push
defaults:
  run:
    ${{ 'shell' }}: sh {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
expect_fail_msg "T2 expression mapping key fails" "$TMP/t-expr-key" \
  "$TMP/t-expr-key/workflows/w.yml: defaults.run.\${{ 'shell' }}: mapping key contains \${{"

mkdir -p "$TMP/t-nonmap-job/workflows"
cat > "$TMP/t-nonmap-job/workflows/w.yml" <<'YAML'
name: NonMapJob
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build: not-a-mapping
YAML
expect_fail_msg "T3 non-mapping job fails" "$TMP/t-nonmap-job" \
  "$TMP/t-nonmap-job/workflows/w.yml: jobs.build: must be a mapping"

mkdir -p "$TMP/t-nonmap-step/workflows"
cat > "$TMP/t-nonmap-step/workflows/w.yml" <<'YAML'
name: NonMapStep
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - not-a-mapping
YAML
expect_fail_msg "T4 non-mapping step fails" "$TMP/t-nonmap-step" \
  "$TMP/t-nonmap-step/workflows/w.yml: jobs.build.steps[0]: must be a mapping"

mkdir -p "$TMP/t-nonlist-steps/workflows"
cat > "$TMP/t-nonlist-steps/workflows/w.yml" <<'YAML'
name: NonListSteps
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      run: echo ok
YAML
expect_fail_msg "T5 non-list steps fails" "$TMP/t-nonlist-steps" \
  "$TMP/t-nonlist-steps/workflows/w.yml: jobs.build.steps: must be a list"

mkdir -p "$TMP/t-extra-run-key/workflows"
cat > "$TMP/t-extra-run-key/workflows/w.yml" <<'YAML'
name: ExtraRunKey
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
    extra: 1
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
expect_fail_msg "T6 extra key in defaults.run fails" "$TMP/t-extra-run-key" \
  "$TMP/t-extra-run-key/workflows/w.yml: defaults.run.extra: unexpected key"

mkdir -p "$TMP/t-github-script/workflows"
cat > "$TMP/t-github-script/workflows/w.yml" <<'YAML'
name: GithubScript
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Script action
        uses: actions/github-script@0123456789abcdef0123456789abcdef01234567
YAML
expect_fail_msg "T7 actions/github-script fails" "$TMP/t-github-script" \
  "$TMP/t-github-script/workflows/w.yml: jobs.build.steps[Script action].uses: not an allowlisted uses"

mkdir -p "$TMP/t-nonstring-uses/workflows"
cat > "$TMP/t-nonstring-uses/workflows/w.yml" <<'YAML'
name: NonStringUses
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Numeric uses
        uses: 123
YAML
expect_fail_msg "T8 non-string uses fails" "$TMP/t-nonstring-uses" \
  "$TMP/t-nonstring-uses/workflows/w.yml: jobs.build.steps[Numeric uses].uses: must be a string"

mkdir -p "$TMP/t-arg-symlink/real/workflows" "$TMP/t-arg-symlink/case"
cp "$TMP/good-reusable/workflows/r.yml" "$TMP/t-arg-symlink/real/workflows/r.yml"
ln -s ../real "$TMP/t-arg-symlink/case/github"
expect_fail_msg "T9 symlinked .github argument fails" "$TMP/t-arg-symlink/case/github" \
  "$TMP/t-arg-symlink/case/github: entry root is missing or not a real directory"

mkdir -p "$TMP/t-wf-symlink/github" "$TMP/t-wf-symlink/real-workflows"
cp "$TMP/good-reusable/workflows/r.yml" "$TMP/t-wf-symlink/real-workflows/r.yml"
ln -s ../real-workflows "$TMP/t-wf-symlink/github/workflows"
expect_fail_msg "T10 symlinked workflows directory fails" "$TMP/t-wf-symlink/github" \
  "$TMP/t-wf-symlink/github/workflows: workflows is missing or not a real directory"

mkdir -p "$TMP/t-subfolder/github/workflows/sub"
cp "$TMP/good-reusable/workflows/r.yml" "$TMP/t-subfolder/github/workflows/ok.yml"
printf 'name: Sub\n"on": push\n' > "$TMP/t-subfolder/github/workflows/sub/x.yml"
expect_fail_msg "T11 workflow subfolder entry fails" "$TMP/t-subfolder/github" \
  "$TMP/t-subfolder/github/workflows/sub: entry is not a regular file"

mkdir -p "$TMP/t-nonyaml/github/workflows"
cp "$TMP/good-reusable/workflows/r.yml" "$TMP/t-nonyaml/github/workflows/ok.yml"
printf 'notes\n' > "$TMP/t-nonyaml/github/workflows/README.md"
expect_fail_msg "T12 non-yaml file in workflows fails" "$TMP/t-nonyaml/github" \
  "$TMP/t-nonyaml/github/workflows/README.md: entry name is not *.yml or *.yaml"

mkdir -p "$TMP/t-file-symlink/github/workflows" "$TMP/t-file-symlink/outside"
cp "$TMP/good-reusable/workflows/r.yml" "$TMP/t-file-symlink/outside/ok.yml"
ln -s ../../outside/ok.yml "$TMP/t-file-symlink/github/workflows/link.yml"
expect_fail_msg "T13 symlinked workflow file fails" "$TMP/t-file-symlink/github" \
  "$TMP/t-file-symlink/github/workflows/link.yml: entry is not a regular file"

mkdir -p "$TMP/t-hidden-action/workflows"
cat > "$TMP/t-hidden-action/workflows/w.yml" <<'YAML'
name: HiddenAction
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Hidden local action
        uses: ./.github/actions/.hidden
YAML
expect_fail_msg "T14 dot-directory local action fails" "$TMP/t-hidden-action" \
  "$TMP/t-hidden-action/workflows/w.yml: jobs.build.steps[Hidden local action].uses: not an allowlisted uses"


mkdir -p "$TMP/r01/github/workflows" "$TMP/r01/github/actions" "$TMP/r01/outside"
cat > "$TMP/r01/outside/action.yml" <<'YAML'
name: Outside
description: Unsafe composite outside the repo
runs:
  using: composite
  steps:
    - name: Unsafe outside step
      shell: sh
      run: false | true
YAML
ln -s ../../outside "$TMP/r01/github/actions/x"
cat > "$TMP/r01/github/workflows/w.yml" <<'YAML'
name: R01
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Dir symlink action
        uses: ./.github/actions/x
YAML
expect_fail_msg "R01 dir symlink action refused" "$TMP/r01/github" \
  "$TMP/r01/github/workflows/w.yml: jobs.build.steps[Dir symlink action].uses: not an allowlisted uses"

mkdir -p "$TMP/r02/github/workflows" "$TMP/r02/github/actions/.x"
cat > "$TMP/r02/github/actions/.x/action.yml" <<'YAML'
name: Hidden
description: Hidden composite action
runs:
  using: composite
  steps:
    - name: Unsafe hidden step
      shell: sh
      run: false | true
YAML
cat > "$TMP/r02/github/workflows/w.yml" <<'YAML'
name: R02
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Hidden action folder
        uses: ./.github/actions/.x
YAML
expect_fail_msg "R02 hidden action folder refused" "$TMP/r02/github" \
  "$TMP/r02/github/workflows/w.yml: jobs.build.steps[Hidden action folder].uses: not an allowlisted uses"

mkdir -p "$TMP/r03/github/workflows" "$TMP/r03/github/actions/x"
cat > "$TMP/r03/github/actions/x/action.yml" <<'YAML'
name: CaseComposite
description: Composite with mixed-case using
runs:
  using: Composite
  steps:
    - name: Unsafe composite step
      shell: sh
      run: false | true
YAML
cat > "$TMP/r03/github/workflows/w.yml" <<'YAML'
name: R03
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Using case composite
        uses: ./.github/actions/x
YAML
expect_fail_msg "R03 runs.using case composite refused" "$TMP/r03/github" \
  "$TMP/r03/github/workflows/w.yml: jobs.build.steps[Using case composite].uses: not an allowlisted uses"

mkdir -p "$TMP/r05/github/workflows"
cat > "$TMP/r05/github/workflows/w.yml" <<'YAML'
name: R05
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Write generated action
        run: mkdir -p .github/actions/gen
      - name: Use generated action
        uses: ./.github/actions/gen
YAML
expect_fail_msg "R05 generated local action refused" "$TMP/r05/github" \
  "$TMP/r05/github/workflows/w.yml: jobs.build.steps[Use generated action].uses: not an allowlisted uses"

mkdir -p "$TMP/r06/github/workflows"
cat > "$TMP/r06/github/workflows/w.yml" <<'YAML'
name: R06
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    strategy:
      matrix:
        f: ["+o pipefail"]
    defaults:
      run:
        shell: bash -eo pipefail ${{ matrix.f }} {0}
    steps:
      - name: Matrix shell step
        run: false | true
YAML
expect_fail_msg "R06 matrix-expanded job shell refused" "$TMP/r06/github" \
  "$TMP/r06/github/workflows/w.yml: jobs.build.steps[Matrix shell step].shell: effective shell must equal"

mkdir -p "$TMP/r07/github/workflows"
cat > "$TMP/r07/github/workflows/w.yml" <<'YAML'
name: R07
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Repo path bash
        shell: ./tools/bash -eo pipefail {0}
        run: false | true
YAML
expect_fail_msg "R07 repo path shell refused" "$TMP/r07/github" \
  "$TMP/r07/github/workflows/w.yml: jobs.build.steps[Repo path bash].shell: effective shell must equal"

mkdir -p "$TMP/r08/github/workflows"
cat > "$TMP/r08/github/workflows/w.yml" <<'YAML'
name: R08
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Other ref self repo
        uses: quicksilver-ai/quicksilver/.github/actions/x@v0.0.1
YAML
expect_fail_msg "R08 remote self-repo ref refused" "$TMP/r08/github" \
  "$TMP/r08/github/workflows/w.yml: jobs.build.steps[Other ref self repo].uses: not an allowlisted uses"

mkdir -p "$TMP/r09/github/workflows" "$TMP/r09/github/actions/x"
cat > "$TMP/r09/github/actions/x/action.yml" <<'YAML'
name: DockerAction
description: Local docker action
runs:
  using: docker
  image: Dockerfile
YAML
cat > "$TMP/r09/github/workflows/w.yml" <<'YAML'
name: R09
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Local docker action
        uses: ./.github/actions/x
YAML
expect_fail_msg "R09 local docker action refused" "$TMP/r09/github" \
  "$TMP/r09/github/workflows/w.yml: jobs.build.steps[Local docker action].uses: not an allowlisted uses"

mkdir -p "$TMP/r10/github/workflows" "$TMP/r10/github/actions/a" "$TMP/r10/outside"
cat > "$TMP/r10/outside/action.yml" <<'YAML'
name: Outside
description: Unsafe composite outside the repo
runs:
  using: composite
  steps:
    - name: Unsafe outside step
      shell: sh
      run: false | true
YAML
ln -s ../../outside "$TMP/r10/github/actions/x"
cat > "$TMP/r10/github/actions/a/action.yml" <<'YAML'
name: Nested
description: Composite that calls another action
runs:
  using: composite
  steps:
    - name: Nested step
      uses: ./.github/actions/x
YAML
cat > "$TMP/r10/github/workflows/w.yml" <<'YAML'
name: R10
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Nested composite symlink
        uses: ./.github/actions/a
YAML
expect_fail_msg "R10 nested composite through dir symlink refused" "$TMP/r10/github" \
  "$TMP/r10/github/workflows/w.yml: jobs.build.steps[Nested composite symlink].uses: not an allowlisted uses"

mkdir -p "$TMP/r11/github/workflows" "$TMP/r11/github/actions/x"
cat > "$TMP/r11/github/actions/x/action.yml" <<'YAML'
name: InputShell
description: Composite shell from input
inputs:
  f:
    default: "+o pipefail"
runs:
  using: composite
  steps:
    - name: Input shell step
      shell: bash -eo pipefail ${{ inputs.f }} {0}
      run: false | true
YAML
cat > "$TMP/r11/github/workflows/w.yml" <<'YAML'
name: R11
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Composite shell from input
        uses: ./.github/actions/x
YAML
expect_fail_msg "R11 composite shell from input refused" "$TMP/r11/github" \
  "$TMP/r11/github/workflows/w.yml: jobs.build.steps[Composite shell from input].uses: not an allowlisted uses"

mkdir -p "$TMP/r12/github/workflows"
cat > "$TMP/r12/github/workflows/ok.yml" <<'YAML'
name: R12 ok
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
cat > "$TMP/r12/github/workflows/.h.yml" <<'YAML'
name: R12 hidden
"on": push
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Hidden step
        shell: sh
        run: false | true
YAML
expect_fail_msg "R12 hidden workflow file checked" "$TMP/r12/github" \
  "$TMP/r12/github/workflows/.h.yml: jobs.build.steps[Hidden step].shell: effective shell must equal"

mkdir -p "$TMP/r13/github/workflows" "$TMP/r13/github/actions" "$TMP/r13/outside"
cat > "$TMP/r13/outside/action.yml" <<'YAML'
name: Outside
description: Unsafe composite outside the repo
runs:
  using: composite
  steps:
    - name: Unsafe outside step
      shell: sh
      run: false | true
YAML
ln -s "$TMP/r13/outside" "$TMP/r13/github/actions/x"
cat > "$TMP/r13/github/workflows/w.yml" <<'YAML'
name: R13
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Absolute dir symlink action
        uses: ./.github/actions/x
YAML
expect_fail_msg "R13 absolute dir symlink action refused" "$TMP/r13/github" \
  "$TMP/r13/github/workflows/w.yml: jobs.build.steps[Absolute dir symlink action].uses: not an allowlisted uses"

mkdir -p "$TMP/r14/github/workflows" "$TMP/r14/ci/x"
cat > "$TMP/r14/ci/x/action.yml" <<'YAML'
name: LinkedActions
description: Composite under a symlinked actions folder
runs:
  using: composite
  steps:
    - name: Unsafe linked step
      shell: sh
      run: false | true
YAML
ln -s ../ci "$TMP/r14/github/actions"
cat > "$TMP/r14/github/workflows/w.yml" <<'YAML'
name: R14
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Linked actions folder
        uses: ./.github/actions/x
YAML
expect_fail_msg "R14 symlinked actions folder refused" "$TMP/r14/github" \
  "$TMP/r14/github/workflows/w.yml: jobs.build.steps[Linked actions folder].uses: not an allowlisted uses"

mkdir -p "$TMP/r15/github/workflows" "$TMP/r15/github/actions/outside"
cat > "$TMP/r15/github/actions/outside/action.yml" <<'YAML'
name: SelfRepo
description: Composite reached through the self-repository ref
runs:
  using: composite
  steps:
    - name: Unsafe self repo step
      shell: sh
      run: false | true
YAML
cat > "$TMP/r15/github/workflows/w.yml" <<'YAML'
name: R15
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Self repo ref
        uses: $/actions/outside
YAML
expect_fail_msg "R15 self-repository ref refused" "$TMP/r15/github" \
  "$TMP/r15/github/workflows/w.yml: jobs.build.steps[Self repo ref].uses: not an allowlisted uses"

mkdir -p "$TMP/n1/github/workflows"
cat > "$TMP/n1/github/workflows/w.yml" <<'YAML'
name: N1
"on": push
defaults:
  run:
    shell: bash -eo pipefail -c "set +o pipefail; . $0" {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Shell c trick
        run: false | true
YAML
expect_fail_msg "N1 shell -c trick refused" "$TMP/n1/github" \
  "$TMP/n1/github/workflows/w.yml: jobs.build.steps[Shell c trick].shell: effective shell must equal"

mkdir -p "$TMP/n2/github/workflows"
cat > "$TMP/n2/github/workflows/w.yml" <<'YAML'
name: N2
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Docker step
        uses: docker://alpine:3.20
        with:
          entrypoint: sh
          args: -c "false | true"
YAML
expect_fail_msg "N2 docker:// step refused" "$TMP/n2/github" \
  "$TMP/n2/github/workflows/w.yml: jobs.build.steps[Docker step].uses: not an allowlisted uses"

mkdir -p "$TMP/t-shell-no-run/workflows"
cat > "$TMP/t-shell-no-run/workflows/w.yml" <<'YAML'
name: ShellNoRun
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Shell only step
        shell: bash -eo pipefail {0}
        uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262
YAML
expect_fail_msg "T15 shell on a step without run fails" "$TMP/t-shell-no-run" \
  "$TMP/t-shell-no-run/workflows/w.yml: jobs.build.steps[Shell only step].shell: shell on a step without run"

mkdir -p "$TMP/t-uses-suffix/workflows"
cat > "$TMP/t-uses-suffix/workflows/w.yml" <<'YAML'
name: UsesSuffix
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Long sha
        uses: actions/checkout@11d5960a326750d5838078e36cf38b85af6772620
      - name: Suffix text
        uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262-x
      - name: Newline after sha
        uses: "actions/checkout@11d5960a326750d5838078e36cf38b85af677262\nextra"
YAML
expect_fail_msg "T16 uses with extra characters after the sha fails (long)" "$TMP/t-uses-suffix" \
  "$TMP/t-uses-suffix/workflows/w.yml: jobs.build.steps[Long sha].uses: not an allowlisted uses"
expect_fail_msg "T16 uses with extra characters after the sha fails (suffix)" "$TMP/t-uses-suffix" \
  "$TMP/t-uses-suffix/workflows/w.yml: jobs.build.steps[Suffix text].uses: not an allowlisted uses"
expect_fail_msg "T16 uses with newline after the sha fails" "$TMP/t-uses-suffix" \
  "$TMP/t-uses-suffix/workflows/w.yml: jobs.build.steps[Newline after sha].uses: not an allowlisted uses"

# rev 2.2: 48 combinations of step shell (ok/bad/absent), job defaults.run and
# workflow defaults.run (absent/ok/bad/no-shell).
mkdir -p "$TMP/combos"
combo_pass=0
combo_fail=0
for step_state in ok bad absent; do
  for job_state in absent ok bad no-shell; do
    for wf_state in absent ok bad no-shell; do
      d="$TMP/combos/$step_state-$job_state-$wf_state/workflows"
      mkdir -p "$d"
      f="$d/w.yml"
      {
        printf 'name: Combo\n"on": push\n'
        case "$wf_state" in
          absent) ;;
          ok) printf 'defaults:\n  run:\n    shell: bash -eo pipefail {0}\n' ;;
          bad) printf 'defaults:\n  run:\n    shell: sh {0}\n' ;;
          no-shell) printf 'defaults:\n  run:\n    working-directory: sub\n' ;;
        esac
        printf 'jobs:\n  build:\n    runs-on: ubuntu-24.04\n'
        case "$job_state" in
          absent) ;;
          ok) printf '    defaults:\n      run:\n        shell: bash -eo pipefail {0}\n' ;;
          bad) printf '    defaults:\n      run:\n        shell: sh {0}\n' ;;
          no-shell) printf '    defaults:\n      run:\n        working-directory: sub\n' ;;
        esac
        printf '    steps:\n      - name: Step\n'
        case "$step_state" in
          ok) printf '        shell: bash -eo pipefail {0}\n' ;;
          bad) printf '        shell: sh {0}\n' ;;
          absent) ;;
        esac
        printf '        run: echo ok\n'
      } > "$f"
      expect_pass_row=0
      if [ "$step_state" = "ok" ]; then
        expect_pass_row=1
      elif [ "$step_state" = "absent" ]; then
        if [ "$job_state" != "bad" ] && [ "$job_state" != "no-shell" ] \
           && [ "$wf_state" != "bad" ] && [ "$wf_state" != "no-shell" ] \
           && ! { [ "$job_state" = "absent" ] && [ "$wf_state" = "absent" ]; }; then
          expect_pass_row=1
        fi
      fi
      rc=0
      out=$(ruby "$CHECKER" "$TMP/combos/$step_state-$job_state-$wf_state" 2>&1) || rc=$?
      if [ "$expect_pass_row" -eq 1 ]; then
        if [ "$rc" -eq 0 ]; then
          combo_pass=$((combo_pass + 1))
        else
          combo_fail=$((combo_fail + 1))
          echo "FAIL combo $step_state/$job_state/$wf_state expected PASS got: $out" >&2
        fi
      else
        if [ "$rc" -ne 0 ] && grep -Fq "FAIL: $f: jobs.build.steps[Step].shell: effective shell must equal" <<< "$out"; then
          combo_pass=$((combo_pass + 1))
        else
          combo_fail=$((combo_fail + 1))
          echo "FAIL combo $step_state/$job_state/$wf_state expected FAIL got rc=$rc: $out" >&2
        fi
      fi
    done
  done
done
if [ "$combo_fail" -eq 0 ] && [ "$combo_pass" -eq 48 ]; then
  pass "E1 48 step/job/workflow shell combinations (19 pass, 29 fail)"
else
  fail "E1 48 step/job/workflow shell combinations" "passed=$combo_pass failed=$combo_fail"
fi

mkdir -p "$TMP/p1/workflows"
cat > "$TMP/p1/workflows/w.yml" <<'YAML'
name: P1
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    defaults:
      run:
        working-directory: sub
    steps:
      - run: false | true
YAML
expect_fail_msg "P1 job defaults.run without shell fails" "$TMP/p1" \
  "$TMP/p1/workflows/w.yml: jobs.build.steps[index 0].shell: effective shell must equal"

mkdir -p "$TMP/p2/workflows"
cat > "$TMP/p2/workflows/w.yml" <<'YAML'
name: P2 safe
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
---
name: P2 unsafe
"on": push
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - shell: sh
        run: false | true
YAML
expect_fail_msg "P2 multi-document workflow fails" "$TMP/p2" \
  "$TMP/p2/workflows/w.yml: qsyaml-to-json: MultipleDocuments"

mkdir -p "$TMP/p2-empty/workflows"
: > "$TMP/p2-empty/workflows/w.yml"
expect_fail_msg "P2 empty workflow file fails" "$TMP/p2-empty" \
  "$TMP/p2-empty/workflows/w.yml: qsyaml-to-json: EmptyDocument"

mkdir -p "$TMP/p4/workflows"
cat > "$TMP/p4/workflows/w.yml" <<'YAML'
name: P4
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    defaults:
      run:
        shell: ""
    steps:
      - run: false | true
YAML
expect_fail_msg "P4 empty job shell fails" "$TMP/p4" \
  "$TMP/p4/workflows/w.yml: jobs.build.steps[index 0].shell: effective shell must equal"

mkdir -p "$TMP/p5/workflows"
cat > "$TMP/p5/workflows/w.yml" <<'YAML'
name: P5
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - shell: ""
        run: false | true
YAML
expect_fail_msg "P5 empty step shell fails" "$TMP/p5" \
  "$TMP/p5/workflows/w.yml: jobs.build.steps[index 0].shell: effective shell must equal"

mkdir -p "$TMP/p6/workflows"
cat > "$TMP/p6/workflows/w.yml" <<'YAML'
name: P6
"on": push
defaults: {}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: false | true
YAML
expect_fail_msg "P6 empty workflow defaults fails" "$TMP/p6" \
  "$TMP/p6/workflows/w.yml: jobs.build.steps[index 0].shell: effective shell must equal"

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

# P5: Darkbloom route lanes with an unadmitted macOS fallback label (e.g. macos-15) must be refused;
# an admitted runner-label (xcode-27) passes.
mkdir -p "$TMP/p5-unadmitted/workflows"
cat > "$TMP/p5-unadmitted/workflows/darkbloom-route.yml" <<'YAML'
name: Route
"on":
  workflow_call:
    inputs:
      lanes:
        type: string
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  select:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
cat > "$TMP/p5-unadmitted/workflows/w.yml" <<'YAML'
name: UnadmittedFallback
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  route:
    uses: ./.github/workflows/darkbloom-route.yml
    with:
      lanes: |
        build-and-test-macos macos_arm64 macos-15
  build:
    needs: route
    runs-on: ${{ fromJSON(needs.route.outputs.routes)['build-and-test-macos'] }}
    steps:
      - run: echo ok
YAML
expect_fail_msg "P5a unadmitted macOS fallback label macos-15 refused by workflow checker" "$TMP/p5-unadmitted" \
  "$TMP/p5-unadmitted/workflows/w.yml: jobs.route.with.lanes[build-and-test-macos]: fallback label \"macos-15\" is not an admitted macOS runner-label"

mkdir -p "$TMP/p5-admitted/workflows"
cp "$TMP/p5-unadmitted/workflows/darkbloom-route.yml" "$TMP/p5-admitted/workflows/darkbloom-route.yml"
sed 's/macos-15/xcode-27/' "$TMP/p5-unadmitted/workflows/w.yml" > "$TMP/p5-admitted/workflows/w.yml"
expect_pass "P5b admitted macOS fallback label xcode-27 passes workflow checker" "$TMP/p5-admitted"

make_p5_case() {
  local name="$1" with_block="$2"
  local dir="$TMP/p5-${name}"
  mkdir -p "$dir/workflows"
  cp "$TMP/p5-unadmitted/workflows/darkbloom-route.yml" "$dir/workflows/darkbloom-route.yml"
  cat > "$dir/workflows/w.yml" <<YAML
name: RouteCase
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  route:
    uses: ./.github/workflows/darkbloom-route.yml
${with_block}
  build:
    needs: route
    runs-on: \${{ fromJSON(needs.route.outputs.routes)['build'] }}
    steps:
      - run: echo ok
YAML
  printf '%s' "$dir"
}

d_p5c="$(make_p5_case expr-lanes "    with:
      lanes: \${{ vars.QS_LANES }}")"
expect_fail_msg "P5c expression-only lanes refused by workflow checker" "$d_p5c" \
  "$d_p5c/workflows/w.yml: jobs.route.with.lanes: expressions (\${{ ... }}) are forbidden in darkbloom-route lanes"

d_p5d="$(make_p5_case expr-profile "    with:
      lanes: |
        darwin-arm64 \${{ vars.P }} macos-15")"
expect_fail_msg "P5d expression in lane profile refused by workflow checker" "$d_p5d" \
  "$d_p5d/workflows/w.yml: jobs.route.with.lanes: expressions (\${{ ... }}) are forbidden in darkbloom-route lanes"

d_p5e="$(make_p5_case missing-with '')"
expect_fail_msg "P5e missing with block on darkbloom-route caller refused" "$d_p5e" \
  "$d_p5e/workflows/w.yml: jobs.route.with: darkbloom-route.yml caller must provide a mapping with lanes"

d_p5e2="$(make_p5_case non-string-lanes '    with:
      lanes:
        - build macos_arm64 xcode-27')"
expect_fail_msg "P5e2 non-string lanes value refused by workflow checker" "$d_p5e2" \
  "$d_p5e2/workflows/w.yml: jobs.route.with.lanes: must be a non-empty string"

d_p5f="$(make_p5_case bad-profile '    with:
      lanes: |
        darwin-arm64 macos_x86_64 xcode-27')"
expect_fail_msg "P5f unknown lane profile refused by workflow checker" "$d_p5f" \
  "$d_p5f/workflows/w.yml: jobs.route.with.lanes[darwin-arm64]: unknown profile \"macos_x86_64\""

d_p5f2="$(make_p5_case comment-line '    with:
      lanes: |
        # comment
        build macos_arm64 xcode-27')"
expect_fail_msg "P5f2 comment line in lanes refused (mirrors route parser)" "$d_p5f2" \
  "$d_p5f2/workflows/w.yml: jobs.route.with.lanes[line 1]: expected 3 to 6 fields"

d_p5f3="$(make_p5_case two-fields '    with:
      lanes: |
        build macos_arm64')"
expect_fail_msg "P5f3 2-field lane line without fallback label refused" "$d_p5f3" \
  "$d_p5f3/workflows/w.yml: jobs.route.with.lanes[line 1]: expected 3 to 6 fields"

d_p5g="$(make_p5_case multi-line '    with:
      lanes: |
        first macos_arm64 xcode-27
        second macos_arm64 macos-15')"
expect_fail_msg "P5g second lane with unadmitted fallback refused (kills first-line-only mutant)" "$d_p5g" \
  "$d_p5g/workflows/w.yml: jobs.route.with.lanes[second]: fallback label \"macos-15\" is not an admitted macOS runner-label"

d_p5h_ok="$(make_p5_case count-placement-ok '    with:
      lanes: |
        build macos_arm64 xcode-27 2 cheapest')"
expect_pass "P5h1 lane with count and placement fields passes when token 3 is admitted" "$d_p5h_ok"

d_p5h_bad="$(make_p5_case count-placement-bad '    with:
      lanes: |
        build macos_arm64 macos-15 2 cheapest')"
expect_fail_msg "P5h2 lane with count and placement fields refuses unadmitted token 3" "$d_p5h_bad" \
  "$d_p5h_bad/workflows/w.yml: jobs.route.with.lanes[build]: fallback label \"macos-15\" is not an admitted macOS runner-label"

d_p5i="$(make_p5_case linux-label '    with:
      lanes: |
        build macos_arm64 linux-only-label')"
P5I_PINS="$TMP/p5i-pins.tsv"
cat > "$P5I_PINS" <<'TSV'
name	host	kind	source	pin
linux-only-label	Linux-x86_64	runner-label	linux-only-label	12345:ubuntu-24.04
TSV
rc_p5i=0
out_p5i="$(ruby "$CHECKER" "$d_p5i" "$P5I_PINS" 2>&1)" || rc_p5i=$?
if [ "$rc_p5i" -ne 0 ] && grep -Fq 'fallback label "linux-only-label" is not an admitted macOS runner-label' <<< "$out_p5i"; then
  pass "P5i Linux runner-label row cannot admit a macOS lane"
else
  fail "P5i Linux runner-label must not admit macOS lane" "rc=$rc_p5i out=$out_p5i"
fi

# ── C05 (#624 / #973): deny-by-default actions/cache allowlist (no Zig build/run caches) ──
make_c05_case() {
  local name="$1"
  local d="$TMP/c05-${name}/github"
  mkdir -p "$d/workflows"
  {
    cat <<YAML
name: C05-${name}
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
YAML
    cat
  } > "$d/workflows/w.yml"
  printf '%s' "$d"
}

make_c05_cache_path() {
  local name="$1"
  {
    cat <<'YAML'
      - name: Cache step
        uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9
        with:
YAML
    cat
    cat <<'YAML'
          key: test-key
YAML
  } | make_c05_case "$name"
}

d_c05a="$(make_c05_cache_path dot-zig-cache <<'YAML'
          path: .zig-cache
YAML
)"
expect_fail_msg "C05a .zig-cache refused in actions/cache" "$d_c05a" \
  "$d_c05a/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05b="$(make_c05_cache_path pkg-zig-cache <<'YAML'
          path: |
            ~/.cache/zig/p
            packages/fsopen/.zig-cache
YAML
)"
expect_fail_msg "C05b packages/fsopen/.zig-cache refused in actions/cache" "$d_c05b" \
  "$d_c05b/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05c="$(make_c05_cache_path zig-o <<'YAML'
          path: ~/.cache/zig/o
YAML
)"
expect_fail_msg "C05c ~/.cache/zig/o refused in actions/cache" "$d_c05c" \
  "$d_c05c/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05d="$(make_c05_cache_path zig-o-slash <<'YAML'
          path: ~/.cache/zig/o/
YAML
)"
expect_fail_msg "C05d ~/.cache/zig/o/ refused in actions/cache" "$d_c05d" \
  "$d_c05d/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05e="$(make_c05_cache_path bare-o <<'YAML'
          path: o/
YAML
)"
expect_fail_msg "C05e bare o/ refused in actions/cache" "$d_c05e" \
  "$d_c05e/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05f="$(make_c05_cache_path whole-zig-cache <<'YAML'
          path: ~/.cache/zig
YAML
)"
expect_fail_msg "C05f whole ~/.cache/zig refused in actions/cache (must be .../p)" "$d_c05f" \
  "$d_c05f/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05g="$(make_c05_cache_path whole-global-env <<'YAML'
          path: ${{ env.ZIG_GLOBAL_CACHE_DIR }}
YAML
)"
expect_fail_msg "C05g whole ZIG_GLOBAL_CACHE_DIR refused in actions/cache" "$d_c05g" \
  "$d_c05g/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05h="$(make_c05_cache_path zig-glob <<'YAML'
          path: ~/.cache/zig/*
YAML
)"
expect_fail_msg "C05h ~/.cache/zig/* wildcard refused in actions/cache" "$d_c05h" \
  "$d_c05h/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05i="$(make_c05_cache_path parent-sweep <<'YAML'
          path: ~/.cache
YAML
)"
expect_fail_msg "C05i broad ~/.cache parent dir refused in actions/cache" "$d_c05i" \
  "$d_c05i/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05i2="$(make_c05_cache_path dot-sweep <<'YAML'
          path: .
YAML
)"
expect_fail_msg "C05i2 repo root '.' refused in actions/cache" "$d_c05i2" \
  "$d_c05i2/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05j="$(make_c05_cache_path zig-out <<'YAML'
          path: zig-out
YAML
)"
expect_fail_msg "C05j zig-out refused in actions/cache" "$d_c05j" \
  "$d_c05j/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05k="$(make_c05_cache_path missing-path <<'YAML'
          restore-keys: k-
YAML
)"
expect_fail_msg "C05k actions/cache without with.path refused" "$d_c05k" \
  "$d_c05k/workflows/w.yml: jobs.build.steps[Cache step].with.path: must be a non-empty string"

d_c05l1="$(make_c05_cache_path gh-workspace-expr <<'YAML'
          path: ${{ github.workspace }}
YAML
)"
expect_fail_msg "C05l1 github.workspace expression refused in actions/cache" "$d_c05l1" \
  "$d_c05l1/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05l2="$(make_c05_cache_path gh-workspace-env <<'YAML'
          path: $GITHUB_WORKSPACE
YAML
)"
expect_fail_msg "C05l2 GITHUB_WORKSPACE var refused in actions/cache" "$d_c05l2" \
  "$d_c05l2/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05l3="$(make_c05_cache_path dot-slash-dot <<'YAML'
          path: ./.
YAML
)"
expect_fail_msg "C05l3 ./. refused in actions/cache" "$d_c05l3" \
  "$d_c05l3/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05l4="$(make_c05_cache_path cache-z-glob <<'YAML'
          path: ~/.cache/z*
YAML
)"
expect_fail_msg "C05l4 ~/.cache/z* glob refused in actions/cache" "$d_c05l4" \
  "$d_c05l4/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05l5="$(make_c05_cache_path cache-star-glob <<'YAML'
          path: ~/.cache/*
YAML
)"
expect_fail_msg "C05l5 ~/.cache/* glob refused in actions/cache" "$d_c05l5" \
  "$d_c05l5/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05l6="$(make_c05_cache_path xdg-var-zig <<'YAML'
          path: $XDG_CACHE_HOME/zig
YAML
)"
expect_fail_msg "C05l6 XDG_CACHE_HOME/zig var refused in actions/cache" "$d_c05l6" \
  "$d_c05l6/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05l7="$(make_c05_cache_path xdg-expr-zig <<'YAML'
          path: ${{ env.XDG_CACHE_HOME }}/zig
YAML
)"
expect_fail_msg "C05l7 env.XDG_CACHE_HOME/zig expr refused in actions/cache" "$d_c05l7" \
  "$d_c05l7/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05l8="$(make_c05_case unbacked-step-output <<'YAML'
      - name: Evil step
        id: evil
        run: echo "dir=.zig-cache" >> "$GITHUB_OUTPUT"
      - name: Cache step
        uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9
        with:
          path: ${{ steps.evil.outputs.dir }}
          key: test-key
YAML
)"
expect_fail_msg "C05l8 step output not set from fetch-pinned --cache-dir refused" "$d_c05l8" \
  "$d_c05l8/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05l9="$(make_c05_case clobbered-step-output <<'YAML'
      - name: Spoof pin step
        id: spoof
        run: |
          zig_cache_dir=$(bash scripts/ci/fetch-pinned.sh --cache-dir zig)
          zig_cache_dir=".zig-cache"
          echo "zig_cache_dir=${zig_cache_dir}" >> "$GITHUB_OUTPUT"
      - name: Cache step
        uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9
        with:
          path: ${{ steps.spoof.outputs.zig_cache_dir }}
          key: test-key
YAML
)"
expect_fail_msg "C05l9 reassigned fetch-pinned cache_dir var refused" "$d_c05l9" \
  "$d_c05l9/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05m="$(make_c05_cache_path zig-p-denied <<'YAML'
          path: ~/.cache/zig/p
YAML
)"
expect_fail_msg "C05m ~/.cache/zig/p refused in actions/cache (no Zig cache paths allowed)" "$d_c05m" \
  "$d_c05m/workflows/w.yml: jobs.build.steps[Cache step].with.path: cache path is not allowlisted"

d_c05_ok="$(make_c05_case downloads-and-quicktok <<'YAML'
      - name: Resolve pin
        id: linux-pins
        run: |
          zig_cache_dir=$(bash scripts/ci/fetch-pinned.sh --cache-dir zig)
          echo "zig_cache_dir=${zig_cache_dir}" >> "$GITHUB_OUTPUT"
      - name: Cache step
        uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9
        with:
          path: |
            ${{ steps.linux-pins.outputs.zig_cache_dir }}
            ${{ runner.temp }}/hf-cache
          key: test-key
YAML
)"
expect_pass "C05_ok proven fetch-pinned output and quicktok paths pass" "$d_c05_ok"

# #445 (YAML PR 3): check-workflow-pipefail.rb parses exclusively via qsyaml-to-json
# (single YAML parser, zero Psych / YAML.safe_load in Ruby). Plain typed keys
# (on/yes/y/true, off/no/n/false, 1/01), duplicate keys, anchors/aliases, merge
# keys ('<<'), explicit tags, and non-scalar keys are all refused fail-closed by qsyaml.
make_y445_pair() {
  local case_name="$1"
  local unsafe_key="$2"
  local safe_key="$3"
  local d="$TMP/y445-$case_name"
  mkdir -p "$d/workflows"
  cat > "$d/workflows/ci.yml" <<YAML
name: CI
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  ${unsafe_key}:
    runs-on: ubuntu-24.04
    steps:
      - name: unsafe
        shell: bash -e {0}
        run: false | true
  ${safe_key}:
    runs-on: ubuntu-24.04
    steps:
      - run: echo safe
YAML
  printf '%s' "$d"
}

d_y01="$(make_y445_pair on-true on true)"
expect_fail_msg "Y01 unquoted on:/true: job ids refused by qsyaml N2" "$d_y01" \
  "$d_y01/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y02="$(make_y445_pair yes-true yes true)"
expect_fail_msg "Y02 unquoted yes:/true: job ids refused by qsyaml N2" "$d_y02" \
  "$d_y02/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y03="$(make_y445_pair off-false off false)"
expect_fail_msg "Y03 unquoted off:/false: job ids refused by qsyaml N2" "$d_y03" \
  "$d_y03/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y04="$(make_y445_pair no-false no false)"
expect_fail_msg "Y04 unquoted no:/false: job ids refused by qsyaml N2" "$d_y04" \
  "$d_y04/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y05="$(make_y445_pair y-true y true)"
expect_fail_msg "Y05 unquoted y:/true: job ids refused by qsyaml N2" "$d_y05" \
  "$d_y05/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y06="$(make_y445_pair n-false n false)"
expect_fail_msg "Y06 unquoted n:/false: job ids refused by qsyaml N2" "$d_y06" \
  "$d_y06/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y07="$(make_y445_pair int-octal 1 01)"
expect_fail_msg "Y07 unquoted 1:/01: job ids refused by qsyaml N2" "$d_y07" \
  "$d_y07/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y08="$(make_y445_pair dup-job build build)"
expect_fail_msg "Y08 duplicate job key refused by qsyaml" "$d_y08" \
  "$d_y08/workflows/ci.yml: qsyaml-to-json: DuplicateKey"

d_y09="$(make_y445_pair unquoted-and-quoted-on on '"on"')"
expect_fail_msg "Y09 unquoted on: with quoted \"on\": refused by qsyaml" "$d_y09" \
  "$d_y09/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y09b="$TMP/y445-double-and-single-quoted-on"
mkdir -p "$d_y09b/workflows"
cat > "$d_y09b/workflows/ci.yml" <<'YAML'
name: CI
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  "on":
    runs-on: ubuntu-24.04
    steps:
      - run: echo safe1
  'on':
    runs-on: ubuntu-24.04
    steps:
      - run: echo safe2
YAML
expect_fail_msg "Y09b double-quoted \"on\": and single-quoted 'on': refused as DuplicateKey" "$d_y09b" \
  "$d_y09b/workflows/ci.yml: qsyaml-to-json: DuplicateKey"

d_y10="$TMP/y445-dup-shell"
mkdir -p "$d_y10/workflows"
cat > "$d_y10/workflows/ci.yml" <<'YAML'
name: CI
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: unsafe
        shell: bash -e {0}
        shell: bash -eo pipefail {0}
        run: false | true
YAML
expect_fail_msg "Y10 duplicate shell key inside step refused by qsyaml" "$d_y10" \
  "$d_y10/workflows/ci.yml: qsyaml-to-json: DuplicateKey"

d_y11="$TMP/y445-anchor-merge"
mkdir -p "$d_y11/workflows"
cat > "$d_y11/workflows/ci.yml" <<'YAML'
name: CI
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
x-safe: &safe
  shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: merged
        <<: *safe
        run: echo ok
YAML
expect_fail_msg "Y11 YAML anchors and merge keys refused by qsyaml" "$d_y11" \
  "$d_y11/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y11b="$TMP/y445-unanchored-merge"
mkdir -p "$d_y11b/workflows"
cat > "$d_y11b/workflows/ci.yml" <<'YAML'
name: CI
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: merged
        <<:
          shell: bash -eo pipefail {0}
        run: echo ok
YAML
expect_fail_msg "Y11b unanchored YAML merge key refused by qsyaml" "$d_y11b" \
  "$d_y11b/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y12="$TMP/y445-explicit-tag"
mkdir -p "$d_y12/workflows"
cat > "$d_y12/workflows/ci.yml" <<'YAML'
name: CI
"on": push
defaults:
  run:
    shell: !!str bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
expect_fail_msg "Y12 explicit YAML tags refused by qsyaml" "$d_y12" \
  "$d_y12/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y13="$TMP/y445-nonscalar-key"
mkdir -p "$d_y13/workflows"
cat > "$d_y13/workflows/ci.yml" <<'YAML'
name: CI
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  ? [a, b]
  : runs-on: ubuntu-24.04
    steps:
      - run: echo ok
YAML
expect_fail_msg "Y13 non-scalar mapping key refused by qsyaml" "$d_y13" \
  "$d_y13/workflows/ci.yml: qsyaml-to-json: InvalidYaml"

d_y14="$TMP/y445-safe-quoted-bool-ids"
mkdir -p "$d_y14/workflows"
cat > "$d_y14/workflows/ci.yml" <<'YAML'
name: CI
"on": push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  "on":
    runs-on: ubuntu-24.04
    steps:
      - run: echo on
  "true":
    runs-on: ubuntu-24.04
    steps:
      - run: echo true
  "off":
    runs-on: ubuntu-24.04
    steps:
      - run: echo off
  "false":
    runs-on: ubuntu-24.04
    steps:
      - run: echo false
YAML
expect_pass "Y14 compliant workflows with quoted on/true/off/false job ids pass" "$d_y14"

d_y14b="$(make_y445_pair quoted-on-unsafe-true-safe '"on"' '"true"')"
expect_fail_msg "Y14b quoted \"on\": unsafe job with quoted \"true\": safe job caught" "$d_y14b" \
  "$d_y14b/workflows/ci.yml: jobs.on.steps[unsafe].shell: effective shell must equal"

if grep -Eq 'require[[:space:]]+["'\''](yaml|psych)["'\'']|\bYAML\.|\bPsych\b' "$CHECKER"; then
  fail "Y15 check-workflow-pipefail.rb contains no Ruby YAML/Psych parser" "found YAML/Psych reference in $CHECKER"
else
  pass "Y15 check-workflow-pipefail.rb contains no Ruby YAML/Psych parser"
fi

# ── qpk-source-archive.sh --check-workflow via qsyaml-to-json ────────────────
QSA_SCRIPT="$ROOT/scripts/qpk-source-archive.sh"
if qsa_out="$("$QSA_SCRIPT" --check-workflow 2>&1)"; then
  pass "QSA1 qpk-source-archive.sh --check-workflow passes on repo release-qpk.yml via qsyaml"
else
  fail "QSA1 qpk-source-archive.sh --check-workflow passes on repo release-qpk.yml via qsyaml" "$qsa_out"
fi

qsa_pkgs=()
while IFS= read -r pkg_name; do
  [ -n "$pkg_name" ] && qsa_pkgs+=("$pkg_name")
done < <("$QSA_SCRIPT" --print-packages)
if [ "${#qsa_pkgs[@]}" -lt 2 ]; then
  fail "QSA1b qpk-source-archive.sh --print-packages returned too few packages" "${#qsa_pkgs[@]}"
else
  pass "QSA1b qpk-source-archive.sh --print-packages returned ${#qsa_pkgs[@]} packages"
fi

qsa_unquoted="$TMP/qsa-unquoted-on.yml"
{
  printf 'name: Release Quickpack\non:\n  push:\n    paths:\n'
  for pkg_name in "${qsa_pkgs[@]}"; do
    printf "      - 'packages/%s/**'\n" "$pkg_name"
  done
  printf "      - 'packages/quickpack/qpk-paths.tsv'\n"
} > "$qsa_unquoted"
if qsa_out="$("$QSA_SCRIPT" --check-workflow "$qsa_unquoted" 2>&1)"; then
  fail "QSA2 qpk-source-archive.sh refuses unquoted on: via qsyaml-to-json" "unexpected exit 0"
elif grep -Fq "qsyaml-to-json: InvalidYaml" <<<"$qsa_out"; then
  pass "QSA2 qpk-source-archive.sh refuses unquoted on: via qsyaml-to-json"
else
  fail "QSA2 qpk-source-archive.sh refuses unquoted on: via qsyaml-to-json" "$qsa_out"
fi

qsa_drop="${qsa_pkgs[0]}"
qsa_missing="$TMP/qsa-missing-pkg.yml"
{
  printf 'name: Release Quickpack\n"on":\n  push:\n    paths:\n'
  for pkg_name in "${qsa_pkgs[@]:1}"; do
    printf "      - 'packages/%s/**'\n" "$pkg_name"
  done
  printf "      - 'packages/quickpack/qpk-paths.tsv'\n"
} > "$qsa_missing"
if qsa_out="$("$QSA_SCRIPT" --check-workflow "$qsa_missing" 2>&1)"; then
  fail "QSA3 qpk-source-archive.sh catches missing package path via qsyaml-to-json" "unexpected exit 0"
elif grep -Fq "missing 'packages/${qsa_drop}/**'" <<<"$qsa_out"; then
  pass "QSA3 qpk-source-archive.sh catches missing package path via qsyaml-to-json"
else
  fail "QSA3 qpk-source-archive.sh catches missing package path via qsyaml-to-json" "$qsa_out"
fi

qsa_missing_tsv="$TMP/qsa-missing-tsv.yml"
{
  printf 'name: Release Quickpack\n"on":\n  push:\n    paths:\n'
  for pkg_name in "${qsa_pkgs[@]}"; do
    printf "      - 'packages/%s/**'\n" "$pkg_name"
  done
} > "$qsa_missing_tsv"
if qsa_out="$("$QSA_SCRIPT" --check-workflow "$qsa_missing_tsv" 2>&1)"; then
  fail "QSA3b qpk-source-archive.sh catches missing packages/quickpack/qpk-paths.tsv" "unexpected exit 0"
elif grep -Fq "missing 'packages/quickpack/qpk-paths.tsv'" <<<"$qsa_out"; then
  pass "QSA3b qpk-source-archive.sh catches missing packages/quickpack/qpk-paths.tsv"
else
  fail "QSA3b qpk-source-archive.sh catches missing packages/quickpack/qpk-paths.tsv" "$qsa_out"
fi

qsa_flow_items=""
for pkg_name in "${qsa_pkgs[@]}"; do
  qsa_flow_items="${qsa_flow_items}'packages/${pkg_name}/**', "
done
qsa_flow_items="${qsa_flow_items}'packages/quickpack/qpk-paths.tsv'"
qsa_flow="$TMP/qsa-flow-paths.yml"
cat > "$qsa_flow" <<YAML
name: Release Quickpack
"on":
  push:
    paths: [${qsa_flow_items}]
YAML
if qsa_out="$("$QSA_SCRIPT" --check-workflow "$qsa_flow" 2>&1)"; then
  pass "QSA4 qpk-source-archive.sh parses flow-sequence on.push.paths via qsyaml-to-json"
else
  fail "QSA4 qpk-source-archive.sh parses flow-sequence on.push.paths via qsyaml-to-json" "$qsa_out"
fi

if grep -Eq '\bawk\b' "$QSA_SCRIPT"; then
  fail "QSA5 qpk-source-archive.sh contains no awk workflow parser" "found awk in $QSA_SCRIPT"
else
  pass "QSA5 qpk-source-archive.sh contains no awk workflow parser"
fi

# ── Trigger path-filter parity (pull_request.paths == push.paths, #1178) ─────
make_tp_case() {
  local name="$1"
  local wf_name="$2"
  local body="$3"
  local d="$TMP/tp-${name}"
  mkdir -p "$d/workflows"
  printf '%s\n' "$body" > "$d/workflows/${wf_name}"
  printf '%s' "$d"
}

d_tp1="$(make_tp_case equal-paths aot.yml 'name: AOT
"on":
  pull_request:
    paths: ["build.zig", "packages/quickgroup-*/**"]
  push:
    branches: [main]
    paths: ["packages/quickgroup-*/**", "build.zig"]
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  check:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok')"
expect_pass "TP1 identical pull_request.paths and push.paths pass (order-independent)" "$d_tp1"

d_tp2="$(make_tp_case pr-omits-push-path aot.yml 'name: AOT
"on":
  pull_request:
    paths: ["packages/quickgroup-common/**"]
  push:
    branches: [main]
    paths: ["build.zig", "packages/quickgroup-*/**"]
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  check:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok')"
expect_fail_msg "TP2 pull_request.paths omitting push.paths entries fails closed" "$d_tp2" \
  "$d_tp2/workflows/aot.yml: on.pull_request.paths omits pattern(s) present in on.push.paths: [\"build.zig\", \"packages/quickgroup-*/**\"]"

d_tp3="$(make_tp_case pr-extra-path aot.yml 'name: AOT
"on":
  pull_request:
    paths: ["packages/quickgroup-*/**", "extra/**"]
  push:
    branches: [main]
    paths: ["packages/quickgroup-*/**"]
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  check:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok')"
expect_fail_msg "TP3 pull_request.paths with pattern missing from push.paths fails closed" "$d_tp3" \
  "$d_tp3/workflows/aot.yml: on.pull_request.paths contains pattern(s) missing from on.push.paths: [\"extra/**\"]"

d_tp4="$(make_tp_case asymmetric-paths aot.yml 'name: AOT
"on":
  pull_request:
    paths: ["packages/quickgroup-*/**"]
  push:
    branches: [main]
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  check:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok')"
expect_fail_msg "TP4 asymmetric pull_request.paths vs push without paths fails closed" "$d_tp4" \
  "$d_tp4/workflows/aot.yml: on.pull_request.paths and on.push.paths must both be present or both omitted"

d_tp5="$(make_tp_case quicktok-allowed quicktok.yml 'name: Quicktok
"on":
  pull_request:
    paths: ["packages/quicktok/**"]
  push:
    branches: [main]
    paths: ["packages/quicktok/**", "build.zig", "build.zig.zon"]
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  check:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok')"
expect_pass "TP5 quicktok.yml allowlisted push-only build.zig/build.zig.zon passes" "$d_tp5"

d_tp5b="$(make_tp_case quicktok-extra quicktok.yml 'name: Quicktok
"on":
  pull_request:
    paths: ["packages/quicktok/**"]
  push:
    branches: [main]
    paths: ["packages/quicktok/**", "build.zig", "build.zig.zon", "packages/quickpack/**"]
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  check:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok')"
expect_fail_msg "TP5b quicktok.yml non-allowlisted push-only path fails closed" "$d_tp5b" \
  "$d_tp5b/workflows/quicktok.yml: on.pull_request.paths omits pattern(s) present in on.push.paths: [\"packages/quickpack/**\"]"

d_tp5c="$(make_tp_case quicktok-stale quicktok.yml 'name: Quicktok
"on":
  pull_request:
    paths: ["packages/quicktok/**", "build.zig"]
  push:
    branches: [main]
    paths: ["packages/quicktok/**", "build.zig", "build.zig.zon"]
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  check:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok')"
expect_fail_msg "TP5c stale ALLOWED_PUSH_ONLY_PATHS entry fails closed" "$d_tp5c" \
  "$d_tp5c/workflows/quicktok.yml: ALLOWED_PUSH_ONLY_PATHS entry for quicktok.yml is stale (not push-only): [\"build.zig\"]"

d_tp6="$(make_tp_case dup-path aot.yml 'name: AOT
"on":
  pull_request:
    paths: ["packages/quickgroup-*/**", "packages/quickgroup-*/**"]
  push:
    branches: [main]
    paths: ["packages/quickgroup-*/**"]
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  check:
    runs-on: ubuntu-24.04
    steps:
      - run: echo ok')"
expect_fail_msg "TP6 duplicate path pattern in pull_request.paths fails closed" "$d_tp6" \
  "$d_tp6/workflows/aot.yml: on.pull_request.paths: duplicate path pattern \"packages/quickgroup-*/**\""

echo "VL-D C04 checks: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
