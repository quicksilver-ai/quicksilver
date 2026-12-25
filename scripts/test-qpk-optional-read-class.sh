#!/usr/bin/env bash
# Table-driven class guard for qpk optional reads (qpk-optional-read rev 2.2 §9).
# Covers FAIL ids M02-M12, H02, H04, H05, L01, L02, RT02, A01, LC06,
# plus T3 (#692), T3b, T3c, T6b, T10, and symlinked-HOME runtime anchor.
# Note: LC02, LC03, and LC04 belong to the license-gate test table and are not copied here.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk=${1:-"$repo_root/zig-out/bin/qpk"}
if [[ ! -x "$qpk" ]]; then
    echo "qpk-optional-read-class: missing executable $qpk" >&2
    exit 1
fi

work=$(mktemp -d)
cleanup() {
    chmod -R u+rwx "$work" 2>/dev/null || true
    rm -rf "$work"
}
trap cleanup EXIT

unset QPK_DEVICE QUICKSILVER_ENDPOINT

pass_count=0
fail_count=0

run_expect_fail() {
    local id="$1"
    local dir="$2"
    local needle="$3"
    shift 3
    local log="$work/last.log"
    local rc=0
    (
        cd "$dir"
        "$@"
    ) >"$log" 2>&1 || rc=$?
    if [[ "$rc" -eq 0 ]]; then
        echo "FAIL [$id]: expected non-zero exit, got 0 for: $*" >&2
        cat "$log" >&2
        fail_count=$((fail_count + 1))
        return 1
    fi
    if [[ -n "$needle" ]]; then
        if grep -Fq "$needle" "$log"; then
            :
        else
            echo "FAIL [$id]: stderr/stdout missing '$needle' (rc=$rc)" >&2
            cat "$log" >&2
            fail_count=$((fail_count + 1))
            return 1
        fi
    fi
    echo "PASS [$id]"
    pass_count=$((pass_count + 1))
}

run_expect_code() {
    local id="$1"
    local dir="$2"
    local want_rc="$3"
    local needle="$4"
    shift 4
    local log="$work/last.log"
    local rc=0
    (
        cd "$dir"
        "$@"
    ) >"$log" 2>&1 || rc=$?
    if [[ "$rc" -ne "$want_rc" ]]; then
        echo "FAIL [$id]: expected exit $want_rc, got $rc for: $*" >&2
        cat "$log" >&2
        fail_count=$((fail_count + 1))
        return 1
    fi
    if [[ -n "$needle" ]]; then
        if grep -Fq "$needle" "$log"; then
            :
        else
            echo "FAIL [$id]: output missing '$needle' (rc=$rc)" >&2
            cat "$log" >&2
            fail_count=$((fail_count + 1))
            return 1
        fi
    fi
    echo "PASS [$id]"
    pass_count=$((pass_count + 1))
}

run_expect_fail_without() {
    local id="$1"
    local dir="$2"
    local must_have="$3"
    local must_not_have="$4"
    shift 4
    local log="$work/last.log"
    local rc=0
    (
        cd "$dir"
        "$@"
    ) >"$log" 2>&1 || rc=$?
    if [[ "$rc" -eq 0 ]]; then
        echo "FAIL [$id]: expected non-zero exit, got 0 for: $*" >&2
        cat "$log" >&2
        fail_count=$((fail_count + 1))
        return 1
    fi
    if [[ -n "$must_have" ]] && ! grep -Fq "$must_have" "$log"; then
        echo "FAIL [$id]: output missing '$must_have' (rc=$rc)" >&2
        cat "$log" >&2
        fail_count=$((fail_count + 1))
        return 1
    fi
    if [[ -n "$must_not_have" ]] && grep -Fq "$must_not_have" "$log"; then
        echo "FAIL [$id]: output unexpectedly contained '$must_not_have' (rc=$rc)" >&2
        cat "$log" >&2
        fail_count=$((fail_count + 1))
        return 1
    fi
    echo "PASS [$id]"
    pass_count=$((pass_count + 1))
}

make_mit_pkg() {
    local dir="$1"
    local name="$2"
    mkdir -p "$dir/build"
    printf 'MIT License\nCopyright 2026 Fixture\nPermission is hereby granted, free of charge, without restriction.\n' > "$dir/LICENSE"
    printf 'stub\n' > "$dir/build/default.dylib"
    printf 'stub\n' > "$dir/build/override.dylib"
    cat > "$dir/quickpack.yaml" <<YAML
package:
  name: $name
  version: 0.1.0
  license: MIT
entrypoints:
  default:
    library: build/default.dylib
YAML
}

make_mit_non_native_pkg() {
    local dir="$1"
    mkdir -p "$dir"
    printf 'MIT License\nCopyright 2026 Fixture\nPermission is hereby granted, free of charge, without restriction.\n' > "$dir/LICENSE"
    printf 'all:\n\t@true\n' > "$dir/Makefile"
}

export QUICKPACK_HOME="$work/qpk-home"
mkdir -p "$QUICKPACK_HOME"

# ── Group 1: Policy (M02, M03, M07) ──────────────────────────────────────────
proj_pol="$work/proj-policy"
mkdir -p "$proj_pol/vendor"
make_mit_pkg "$proj_pol/upstream_mit" mitdep
make_mit_non_native_pkg "$proj_pol/vendor/foo"

cat > "$proj_pol/quickpack.yaml" <<'YAML'
package:
  name: pol-app
  version: 0.1.0
  license: Apache-2.0
libs:
  mitdep:
    source: path
    path: upstream_mit
YAML
(cd "$proj_pol" && "$qpk" install >/dev/null 2>&1)

# Now tighten policy to deny MIT, then corrupt / chmod 000 / symlink manifest.
cat > "$proj_pol/good-deny.yaml" <<'YAML'
package:
  name: pol-app
  version: 0.1.0
  license: Apache-2.0
licenses:
  deny:
    - MIT
libs:
  mitdep:
    source: path
    path: upstream_mit
YAML

# Variant A: chmod 000 quickpack.yaml (M03: licenses policy read; scan . still fails on unreadable file)
cp "$proj_pol/good-deny.yaml" "$proj_pol/quickpack.yaml"
chmod 000 "$proj_pol/quickpack.yaml"
run_expect_fail "M03-chmod000" "$proj_pol" "quickpack.yaml" "$qpk" licenses
run_expect_fail "M07-chmod000-dot" "$proj_pol" "quickpack.yaml" "$qpk" scan .
chmod 644 "$proj_pol/quickpack.yaml"

# Variant B: malformed quickpack.yaml (invalid limits: entries: 0)
cat > "$proj_pol/quickpack.yaml" <<'YAML'
package:
  name: pol-app
  version: 0.1.0
  license: Apache-2.0
licenses:
  deny:
    - MIT
limits:
  entries: 0
libs:
  mitdep:
    source: path
    path: upstream_mit
YAML
run_expect_fail "M03-malformed" "$proj_pol" "quickpack.yaml" "$qpk" licenses

# Variant C: symlinked quickpack.yaml
rm -f "$proj_pol/quickpack.yaml"
ln -s good-deny.yaml "$proj_pol/quickpack.yaml"
run_expect_fail "M03-symlink" "$proj_pol" "quickpack.yaml" "$qpk" licenses
run_expect_fail "M07-symlink" "$proj_pol" "quickpack.yaml" "$qpk" scan .

# ── Group 2: Defaults (M04, M05, M06, M09, M10) ──────────────────────────────
proj_def="$work/proj-defaults"
mkdir -p "$proj_def"
make_mit_pkg "$proj_def/upstream_foo" foo
cat > "$proj_def/quickpack.yaml" <<'YAML'
package:
  name: custom-named-app
  version: 9.9.9
  license: MIT
toolchain:
  quicksilver: v0.9.0
  repo: https://example.com/fork.git
scripts:
  greet: echo HELLO-SCRIPT
libs:
  foo:
    source: path
    path: upstream_foo
    entrypoints:
      default:
        library: build/override.dylib
YAML
(cd "$proj_def" && "$qpk" install >/dev/null 2>&1)

chmod 000 "$proj_def/quickpack.yaml"
run_expect_fail "M04-chmod000" "$proj_def" "quickpack.yaml" "$qpk" notices
run_expect_fail "M05-chmod000" "$proj_def" "quickpack.yaml" "$qpk" runtime approve --commit 1111111111111111111111111111111111111111
run_expect_fail "M06-chmod000" "$proj_def" "quickpack.yaml" "$qpk" runtime install --allow-builds
run_expect_fail "M09-chmod000" "$proj_def" "quickpack.yaml" "$qpk" greet
if grep -Fq "unknown command or script" "$work/last.log"; then
    echo "FAIL [M09-chmod000]: diagnostic hid manifest error as unknown command" >&2
    exit 1
fi
run_expect_fail "M10-chmod000" "$proj_def" "quickpack.yaml" "$qpk" resolve foo
run_expect_fail_without "M11-list-chmod000" "$proj_def" "failed to read" "not found" "$qpk" list
run_expect_fail_without "M11-verify-chmod000" "$proj_def" "failed to read" "not found" "$qpk" verify --endpoint cpu
run_expect_fail_without "M11-verify-plain-chmod000" "$proj_def" "failed to read" "not found" "$qpk" verify
chmod 644 "$proj_def/quickpack.yaml"

# Malformed manifest on M04, M05, M06, M09, M10
cat >> "$proj_def/quickpack.yaml" <<'YAML'
limits:
  entries: 0
YAML
run_expect_fail "M04-malformed" "$proj_def" "quickpack.yaml" "$qpk" notices
run_expect_fail "M05-malformed" "$proj_def" "quickpack.yaml" "$qpk" runtime approve --commit 1111111111111111111111111111111111111111
run_expect_fail "M06-malformed" "$proj_def" "quickpack.yaml" "$qpk" runtime install --allow-builds
run_expect_fail "M09-malformed" "$proj_def" "quickpack.yaml" "$qpk" greet
run_expect_fail "M10-malformed" "$proj_def" "quickpack.yaml" "$qpk" resolve foo

# ── Group 3: Scan open (M08) ─────────────────────────────────────────────────
proj_m08="$work/proj-m08"
mkdir -p "$proj_m08/vendor"
make_mit_non_native_pkg "$proj_m08/vendor/foo"
cat > "$proj_m08/quickpack.yaml" <<'YAML'
package:
  name: m08-app
  version: 0.1.0
  license: Apache-2.0
licenses:
  deny:
    - MIT
YAML
printf 'not-a-dir\n' > "$proj_m08/.qpk-history"
run_expect_fail "M08-history-file-dot" "$proj_m08" ".qpk-history" "$qpk" scan .
run_expect_fail "M08-history-file-vendor" "$proj_m08" ".qpk-history" "$qpk" scan vendor/foo

# ── Group 4: Scan root (M12) ─────────────────────────────────────────────────
proj_m12="$work/proj-m12"
mkdir -p "$proj_m12/app/vendor" "$proj_m12/config"
make_mit_non_native_pkg "$proj_m12/app/vendor/foo"
cat > "$proj_m12/quickpack.yaml" <<'YAML'
package:
  name: parent-app
  version: 0.1.0
  license: MIT
YAML
cat > "$proj_m12/config/quickpack.yaml" <<'YAML'
package:
  name: child-app
  version: 0.1.0
  license: Apache-2.0
licenses:
  deny:
    - MIT
YAML
ln -s ../config/quickpack.yaml "$proj_m12/app/quickpack.yaml"
run_expect_fail "M12-symlink-manifest" "$proj_m12/app" "quickpack.yaml" "$qpk" scan vendor/foo

# ── Group 5: Recovery (H02, H04, H05) + T6b ──────────────────────────────────
proj_rec="$work/proj-recovery"
mkdir -p "$proj_rec"
make_mit_pkg "$proj_rec/upstream_r" rdep
cat > "$proj_rec/quickpack.yaml" <<'YAML'
package:
  name: rec-app
  version: 0.1.0
  license: MIT
libs:
  rdep:
    source: path
    path: upstream_r
YAML
(cd "$proj_rec" && "$qpk" install >/dev/null 2>&1)

# H02: dangling symlink pending
mkdir -p "$proj_rec/.qpk-history"
ln -s nonexistent-pending "$proj_rec/.qpk-history/pending"
printf 'v1\nstage=.qpk-history/fake\ninode=1\nprior=\n' > "$proj_rec/.qpk-history/journal"
run_expect_fail "H02-dangling-pending" "$proj_rec" "RecoveryRequired" "$qpk" list
if [[ ! -L "$proj_rec/.qpk-history/pending" ]] || [[ ! -f "$proj_rec/.qpk-history/journal" ]]; then
    echo "FAIL [H02]: recovery modified pending or journal!" >&2
    exit 1
fi
rm -f "$proj_rec/.qpk-history/pending" "$proj_rec/.qpk-history/journal"

# H04a: journal chmod 000
printf 'pending-payload\n' > "$proj_rec/.qpk-history/pending"
printf 'v1\nstage=.qpk-history/fake\ninode=1\nprior=\n' > "$proj_rec/.qpk-history/journal"
chmod 000 "$proj_rec/.qpk-history/journal"
run_expect_fail "H04-journal-chmod000" "$proj_rec" "RecoveryRequired" "$qpk" list
if [[ ! -f "$proj_rec/.qpk-history/pending" ]]; then
    echo "FAIL [H04-chmod000]: recovery deleted pending!" >&2
    exit 1
fi
chmod 644 "$proj_rec/.qpk-history/journal"

# H04b: journal truncated + T6b (reader names `qpk recover`; `qpk recover` prints second exit)
printf 'v1\nstage=' > "$proj_rec/.qpk-history/journal"
pend_before=$(cat "$proj_rec/.qpk-history/pending")
jour_before=$(cat "$proj_rec/.qpk-history/journal")
run_expect_fail "H04-journal-truncated-list" "$proj_rec" "RecoveryRequired" "$qpk" list
if grep -Fq "qpk recover" "$work/last.log"; then
    :
else
    echo "FAIL [T6b-list]: reader RecoveryRequired message missing 'qpk recover'" >&2
    cat "$work/last.log" >&2
    exit 1
fi
if [[ "$(cat "$proj_rec/.qpk-history/pending")" != "$pend_before" ]] || [[ "$(cat "$proj_rec/.qpk-history/journal")" != "$jour_before" ]]; then
    echo "FAIL [H04-truncated-list]: reader modified pending or journal!" >&2
    exit 1
fi
run_expect_fail "H04-journal-truncated-recover" "$proj_rec" "RecoveryRequired" "$qpk" recover
if grep -Fq "move '.qpk-history' aside" "$work/last.log"; then
    :
else
    echo "FAIL [T6b-recover]: RecoveryRequired message missing second recovery exit" >&2
    cat "$work/last.log" >&2
    exit 1
fi
if [[ "$(cat "$proj_rec/.qpk-history/pending")" != "$pend_before" ]] || [[ "$(cat "$proj_rec/.qpk-history/journal")" != "$jour_before" ]]; then
    echo "FAIL [H04-truncated-recover]: recover modified pending or journal!" >&2
    exit 1
fi
# Follow second exit (T6b): move .qpk-history aside, run qpk install, then qpk verify.
mv "$proj_rec/.qpk-history" "$proj_rec/.qpk-history.aside"
(cd "$proj_rec" && "$qpk" install >/dev/null 2>&1 && "$qpk" verify >/dev/null 2>&1)
echo "PASS [T6b-second-exit-verify]"
pass_count=$((pass_count + 1))

# H05: legacy pending (no journal) + live marker chmod 000
mkdir -p "$proj_rec/.qpk-history"
printf 'legacy-pending\n' > "$proj_rec/.qpk-history/pending"
chmod 000 "$proj_rec/.quickpack/.qpk-lock"
run_expect_fail "H05-live-marker-chmod000-list" "$proj_rec" "RecoveryRequired" "$qpk" list
if [[ "$(cat "$proj_rec/.qpk-history/pending")" != "legacy-pending" ]]; then
    echo "FAIL [H05-list]: reader modified pending when live marker was unreadable!" >&2
    exit 1
fi
run_expect_fail "H05-live-marker-chmod000-recover" "$proj_rec" "RecoveryRequired" "$qpk" recover
if [[ "$(cat "$proj_rec/.qpk-history/pending")" != "legacy-pending" ]]; then
    echo "FAIL [H05-recover]: recover modified pending when live marker was unreadable!" >&2
    exit 1
fi
chmod 644 "$proj_rec/.quickpack/.qpk-lock"
rm -f "$proj_rec/.qpk-history/pending"

# ── Group 6: Lock (L01, L02) ─────────────────────────────────────────────────
proj_lock="$work/proj-lock"
mkdir -p "$proj_lock"
make_mit_pkg "$proj_lock/upstream_l" ldep
cat > "$proj_lock/quickpack.yaml" <<'YAML'
package:
  name: lock-app
  version: 0.1.0
  license: MIT
scripts:
  hi: echo RAN-HI
libs:
  ldep:
    source: path
    path: upstream_l
YAML
(cd "$proj_lock" && "$qpk" install >/dev/null 2>&1)
rm -f "$proj_lock/quickpack.lock"
ln -s nonexistent-lock "$proj_lock/quickpack.lock"
run_expect_fail "L01-licenses-dangling-lock" "$proj_lock" "quickpack.lock" "$qpk" licenses
run_expect_fail "L01-run-dangling-lock" "$proj_lock" "quickpack.lock" "$qpk" run hi
run_expect_fail "L02-scan-dangling-lock" "$proj_lock" "quickpack.lock" "$qpk" scan .

# ── Group 7: Stat (RT02, A01) ────────────────────────────────────────────────
# RT02: .quickpack chmod 000 and symlink on `qpk runtime use`
rt_home="$work/rt-home"
mkdir -p "$rt_home"
rt_repo="$work/rt-upstream"
rt_tools="$work/rt-tools"
mkdir -p "$rt_repo" "$rt_tools"
cat > "$rt_tools/zig" <<'SH'
#!/bin/sh
set -eu
mkdir -p zig-out/bin zig-out/lib
cp generation zig-out/bin/qpk
chmod +x zig-out/bin/qpk
cp generation zig-out/lib/libquicksilver.dylib
cp generation zig-out/lib/libquicksilver.so
SH
chmod +x "$rt_tools/zig"

git -C "$rt_repo" init -q -b main
printf 'gen-v1\n' > "$rt_repo/generation"
git -C "$rt_repo" -c commit.gpgsign=false -c user.name=test -c user.email=test@example.invalid add generation
git -C "$rt_repo" -c commit.gpgsign=false -c user.name=test -c user.email=test@example.invalid commit -qm v1
git -C "$rt_repo" tag v1
rt_sha1=$(git -C "$rt_repo" rev-parse HEAD)
rt_url="https://github.com/fixture/quicksilver-symhome.git"

# Install a real verified `v1` runtime slot into `$rt_home` (with `.qpk-runtime` marker).
(
    cd "$work"
    env QUICKPACK_HOME="$rt_home" PATH="$rt_tools:$PATH" \
        GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file \
        GIT_CONFIG_KEY_0="url.file://$rt_repo.insteadOf" GIT_CONFIG_VALUE_0="$rt_url" \
        "$qpk" runtime install v1 --repo "$rt_url" --commit "$rt_sha1" --allow-builds >/dev/null
)

proj_rt02="$work/proj-rt02"
mkdir -p "$proj_rt02/.quickpack"
chmod 000 "$proj_rt02/.quickpack"
run_expect_fail "RT02-store-chmod000" "$proj_rt02" "" env QUICKPACK_HOME="$rt_home" "$qpk" runtime use v1
chmod 755 "$proj_rt02/.quickpack"

rm -rf "$proj_rt02/.quickpack"
mkdir -p "$work/outside-rt-store"
ln -s "$work/outside-rt-store" "$proj_rt02/.quickpack"
run_expect_fail "RT02-store-symlink" "$proj_rt02" ".quickpack" env QUICKPACK_HOME="$rt_home" "$qpk" runtime use v1

# A01: quickpack.yaml symlink / directory in adapted package with allow: ['*']
proj_a01="$work/proj-a01"
mkdir -p "$proj_a01/vendor/badpkg"
cat > "$proj_a01/quickpack.yaml" <<'YAML'
package:
  name: a01-app
  version: 0.1.0
  license: MIT
licenses:
  allow:
    - "*"
YAML
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$proj_a01/vendor/badpkg/LICENSE"
printf 'all:\n\t@true\n' > "$proj_a01/vendor/badpkg/Makefile"
ln -s nonexistent-manifest "$proj_a01/vendor/badpkg/quickpack.yaml"
run_expect_fail "A01-symlink-manifest" "$proj_a01" "quickpack.yaml" "$qpk" adapt vendor/badpkg
rm -f "$proj_a01/vendor/badpkg/quickpack.yaml"
mkdir -p "$proj_a01/vendor/badpkg/quickpack.yaml"
run_expect_fail "A01-dir-manifest" "$proj_a01" "quickpack.yaml" "$qpk" adapt vendor/badpkg

# ── Group 8: Attribution (LC06) ──────────────────────────────────────────────
proj_lc06="$work/proj-lc06"
mkdir -p "$proj_lc06/mono/subpkg"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$proj_lc06/mono/LICENSE"
printf 'IMPORTANT NOTICE\n' > "$proj_lc06/mono/NOTICE"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$proj_lc06/mono/subpkg/LICENSE"
printf 'hello\n' > "$proj_lc06/mono/subpkg/data.txt"
cat > "$proj_lc06/quickpack.yaml" <<'YAML'
package:
  name: lc06-app
  version: 0.1.0
  license: MIT
assets:
  sub:
    source: path
    path: mono
    subdir: subpkg
YAML
chmod 000 "$proj_lc06/mono/NOTICE"
run_expect_fail "LC06-notice-chmod000" "$proj_lc06" "NOTICE" "$qpk" install
chmod 644 "$proj_lc06/mono/NOTICE"
rm -f "$proj_lc06/mono/NOTICE"
ln -s LICENSE "$proj_lc06/mono/NOTICE"
run_expect_fail "LC06-notice-symlink" "$proj_lc06" "NOTICE" "$qpk" install

# ── T3 (#692 kept): symlinked .quickpack, no pending -> scan exits 2 with HIGH + policy ──
proj_t3="$work/proj-t3"
mkdir -p "$proj_t3/vendor" "$work/t3-outside"
make_mit_pkg "$proj_t3/upstream_t3" t3dep
cat > "$proj_t3/quickpack.yaml" <<'YAML'
package:
  name: t3-app
  version: 0.1.0
  license: Apache-2.0
libs:
  t3dep:
    source: path
    path: upstream_t3
YAML
(cd "$proj_t3" && "$qpk" install >/dev/null 2>&1)
cat > "$proj_t3/quickpack.yaml" <<'YAML'
package:
  name: t3-app
  version: 0.1.0
  license: Apache-2.0
licenses:
  deny:
    - MIT
libs:
  t3dep:
    source: path
    path: upstream_t3
YAML
cp -Rp "$proj_t3/.quickpack/." "$work/t3-outside/"
rm -rf "$proj_t3/.quickpack"
ln -s "$work/t3-outside" "$proj_t3/.quickpack"
make_mit_non_native_pkg "$proj_t3/vendor/mitpkg"
run_expect_code "T3-scan-dot-symlink-store" "$proj_t3" 2 "HIGH" "$qpk" scan .

# ── T3b (B1): symlinked .quickpack fails before any write on install/rollback/gc/run ──
proj_t3b="$work/proj-t3b"
target_t3b="$work/t3b-target"
mkdir -p "$proj_t3b" "$target_t3b"
make_mit_pkg "$proj_t3b/upstream_b" bdep
printf 'UNTOUCHED-SENTINEL\n' > "$target_t3b/sentinel.txt"
cat > "$proj_t3b/quickpack.yaml" <<'YAML'
package:
  name: t3b-app
  version: 0.1.0
  license: MIT
scripts:
  greet: echo SHOULD-NOT-RUN
libs:
  bdep:
    source: path
    path: upstream_b
YAML
ln -s "$target_t3b" "$proj_t3b/.quickpack"
run_expect_fail "T3b-install-symlink-store" "$proj_t3b" "PathEscape" "$qpk" install
run_expect_fail "T3b-rollback-symlink-store" "$proj_t3b" "PathEscape" "$qpk" rollback
run_expect_fail "T3b-gc-symlink-store" "$proj_t3b" "PathEscape" "$qpk" gc
run_expect_fail "T3b-run-symlink-store" "$proj_t3b" "PathEscape" "$qpk" run greet
target_entries=$(ls -A "$target_t3b")
if [[ "$target_entries" != "sentinel.txt" ]] || [[ "$(cat "$target_t3b/sentinel.txt")" != "UNTOUCHED-SENTINEL" ]]; then
    echo "FAIL [T3b]: symlink target was modified: $target_entries" >&2
    exit 1
fi
echo "PASS [T3b-target-untouched]"
pass_count=$((pass_count + 1))

# ── T3c (B1): symlinked .quickpack + pending -> open and openScanView both return RecoveryRequired ──
mkdir -p "$proj_t3b/.qpk-history"
printf 'keep-pending-t3c\n' > "$proj_t3b/.qpk-history/pending"
run_expect_fail "T3c-open-symlink-plus-pending" "$proj_t3b" "RecoveryRequired" "$qpk" list
run_expect_fail "T3c-scan-symlink-plus-pending" "$proj_t3b" "RecoveryRequired" "$qpk" scan .
if [[ "$(cat "$proj_t3b/.qpk-history/pending")" != "keep-pending-t3c" ]]; then
    echo "FAIL [T3c]: history pending was modified!" >&2
    exit 1
fi
echo "PASS [T3c-history-untouched]"
pass_count=$((pass_count + 1))

# ── T10: truly missing files preserve existing defaults ──────────────────────
proj_t10="$work/proj-t10"
mkdir -p "$proj_t10/vendor"
make_mit_non_native_pkg "$proj_t10/vendor/mitpkg"
run_expect_code "T10-adapt-no-manifest" "$proj_t10" 0 "adapter=make" "$qpk" adapt vendor/mitpkg
run_expect_code "T10-licenses-no-manifest" "$proj_t10" 0 "0 locked package" "$qpk" licenses
run_expect_code "T10-runtime-approve-no-manifest" "$proj_t10" 0 "approved runtime" "$qpk" runtime approve --commit 2222222222222222222222222222222222222222
run_expect_code "T10-runtime-use-no-store" "$proj_t10" 0 "active Quicksilver runtime" env QUICKPACK_HOME="$rt_home" "$qpk" runtime use v1

# ── Runtime anchor: symlinked HOME install + rollback work, symlinked toolchains/quicksilver/<v> refused ──
real_home="$work/real-home"
sym_home="$work/sym-home"
mkdir -p "$real_home"
ln -s "$real_home" "$sym_home"

printf 'gen-v2\n' > "$rt_repo/generation"
git -C "$rt_repo" -c commit.gpgsign=false -c user.name=test -c user.email=test@example.invalid add generation
git -C "$rt_repo" -c commit.gpgsign=false -c user.name=test -c user.email=test@example.invalid commit -qm v2
rt_sha2=$(git -C "$rt_repo" rev-parse HEAD)

proj_rt_sym="$work/proj-rt-sym"
mkdir -p "$proj_rt_sym"

# Install v1 (sha1), then upgrade to v2 (sha2), then rollback to v1 — all through symlinked HOME!
git -C "$rt_repo" reset --hard -q "$rt_sha1"
run_expect_code "RT-anchor-symhome-install-1" "$proj_rt_sym" 0 "installed Quicksilver" \
    env -u QUICKPACK_HOME HOME="$sym_home" PATH="$rt_tools:$PATH" \
    GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file \
    GIT_CONFIG_KEY_0="url.file://$rt_repo.insteadOf" GIT_CONFIG_VALUE_0="$rt_url" \
    "$qpk" runtime install main --repo "$rt_url" --commit "$rt_sha1" --allow-builds

git -C "$rt_repo" reset --hard -q "$rt_sha2"
run_expect_code "RT-anchor-symhome-install-2" "$proj_rt_sym" 0 "installed Quicksilver" \
    env -u QUICKPACK_HOME HOME="$sym_home" PATH="$rt_tools:$PATH" \
    GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file \
    GIT_CONFIG_KEY_0="url.file://$rt_repo.insteadOf" GIT_CONFIG_VALUE_0="$rt_url" \
    "$qpk" runtime install main --repo "$rt_url" --commit "$rt_sha2" --allow-builds

if [[ "$(cat "$real_home/.quickpack/toolchains/quicksilver/main/bin/qpk")" != "gen-v2" ]]; then
    echo "FAIL [RT-anchor-symhome-install-2]: expected gen-v2" >&2
    exit 1
fi

run_expect_code "RT-anchor-symhome-rollback" "$proj_rt_sym" 0 "" \
    env -u QUICKPACK_HOME HOME="$sym_home" "$qpk" runtime rollback main

if [[ "$(cat "$real_home/.quickpack/toolchains/quicksilver/main/bin/qpk")" != "gen-v1" ]]; then
    echo "FAIL [RT-anchor-symhome-rollback]: rollback did not restore gen-v1" >&2
    exit 1
fi
echo "PASS [RT-anchor-symhome-rollback-verified]"
pass_count=$((pass_count + 1))

# Symlinked toolchains/quicksilver/<v> is refused even through symlinked HOME:
mkdir -p "$work/outside-rt-v2/bin" "$work/outside-rt-v2/lib"
ln -s "$work/outside-rt-v2" "$real_home/.quickpack/toolchains/quicksilver/v2"
run_expect_fail "RT-anchor-symlink-version-refused" "$proj_rt_sym" "PathEscape" \
    env -u QUICKPACK_HOME HOME="$sym_home" "$qpk" runtime use v2

# ── #1086 Row 5: write paths (add, update, remove <dep>) across Cases A-D ────
# Every non-ok/non-match store outcome triggers a clean full walk, exits 0,
# passes `qpk verify` after, and replaces a symlinked kind folder without following it.
row5_outside="$work/row5-outside"
mkdir -p "$row5_outside/libs/dep_a"
printf 'UNTOUCHED-ROW5-SENTINEL\n' > "$row5_outside/libs/sentinel.txt"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$row5_outside/libs/dep_a/LICENSE"

row5_run_case() {
    local case_name="$1"
    local corrupt_kind="$2"
    local op="$3"
    local p="$work/row5-${case_name}-${op}"
    mkdir -p "$p/up_a" "$p/up_b" "$p/up_c" "$p/home"
    printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$p/LICENSE"
    for d in up_a up_b up_c; do
        printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' > "$p/$d/LICENSE"
        printf '%s-v1\n' "$d" > "$p/$d/data.txt"
    done
    cat > "$p/quickpack.yaml" <<'YAML'
package:
  name: row5-app
  version: 0.1.0
  license: MIT
libs:
  dep_a:
    source: path
    path: up_a
  dep_b:
    source: path
    path: up_b
YAML
    (cd "$p" && QUICKPACK_HOME="$p/home" QUICKSILVER_ENDPOINT=cpu "$qpk" install --endpoint cpu --device apple-m4 >/dev/null 2>&1)

    case "$corrupt_kind" in
        A)
            rm -rf "$p/.quickpack/libs/dep_a"
            ln -s "$row5_outside/libs/dep_a" "$p/.quickpack/libs/dep_a"
            ;;
        B)
            rm -rf "$p/.quickpack/libs"
            ln -s "$row5_outside/libs" "$p/.quickpack/libs"
            ;;
        C)
            rm -rf "$p/.quickpack/libs/dep_a"
            printf 'regular-file-at-pkg-slot\n' > "$p/.quickpack/libs/dep_a"
            ;;
        D)
            chmod 000 "$p/.quickpack/libs/dep_a"
            ;;
    esac

    local cmd_rc=0
    case "$op" in
        add)
            (cd "$p" && QUICKPACK_HOME="$p/home" QPK_DEVICE=apple-m4 QUICKSILVER_ENDPOINT=cpu "$qpk" add path:up_c --name dep_c --kind libs --endpoint cpu >"$p/op.log" 2>&1) || cmd_rc=$?
            ;;
        update)
            printf 'up_a-v2\n' > "$p/up_a/data.txt"
            (cd "$p" && QUICKPACK_HOME="$p/home" QUICKSILVER_ENDPOINT=cpu "$qpk" update dep_a --endpoint cpu --device apple-m4 >"$p/op.log" 2>&1) || cmd_rc=$?
            ;;
        remove)
            (cd "$p" && QUICKPACK_HOME="$p/home" QUICKSILVER_ENDPOINT=cpu "$qpk" remove dep_b --endpoint cpu --device apple-m4 >"$p/op.log" 2>&1) || cmd_rc=$?
            ;;
    esac
    if [[ "$cmd_rc" -ne 0 ]]; then
        echo "FAIL [Row5-$case_name-$op]: expected exit 0, got $cmd_rc" >&2
        cat "$p/op.log" >&2
        fail_count=$((fail_count + 1))
        return
    fi

    # Verify clean walk replaced symlinked kind/package without touching outside sentinel.
    if [[ -L "$p/.quickpack/libs" ]] || [[ -L "$p/.quickpack/libs/dep_a" ]]; then
        echo "FAIL [Row5-$case_name-$op]: symlink survived clean walk" >&2
        fail_count=$((fail_count + 1))
        return
    fi
    if [[ "$(cat "$row5_outside/libs/sentinel.txt")" != "UNTOUCHED-ROW5-SENTINEL" ]] || [[ -e "$row5_outside/libs/dep_c" ]]; then
        echo "FAIL [Row5-$case_name-$op]: clean walk followed symlink into outside dir!" >&2
        fail_count=$((fail_count + 1))
        return
    fi

    local ver_rc=0
    (cd "$p" && QUICKPACK_HOME="$p/home" QUICKSILVER_ENDPOINT=cpu "$qpk" verify --endpoint cpu --device apple-m4 >"$p/verify.log" 2>&1) || ver_rc=$?
    if [[ "$ver_rc" -ne 0 ]]; then
        echo "FAIL [Row5-$case_name-$op]: qpk verify failed after clean walk (rc=$ver_rc)" >&2
        cat "$p/verify.log" >&2
        fail_count=$((fail_count + 1))
        return
    fi
    echo "PASS [Row5-$case_name-$op]"
    pass_count=$((pass_count + 1))
}

for op in add update remove; do
    row5_run_case "caseA-pkg-symlink" A "$op"
    row5_run_case "caseB-kind-symlink" B "$op"
    row5_run_case "caseC-pkg-file" C "$op"
    if [[ "$(id -u)" -ne 0 ]]; then
        row5_run_case "caseD-pkg-chmod000" D "$op"
    else
        echo "INCOMPLETE [Row5-caseD-pkg-chmod000-$op]: skipped mode-000 check because uid=0"
    fi
done

echo "qpk-optional-read-class: ALL $pass_count CHECKS PASSED ($fail_count failed)"
if [[ "$fail_count" -ne 0 ]]; then
    exit 1
fi
