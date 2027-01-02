#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "${ROOT}/scripts/ci/test-lib.sh"
QPK_BIN="${ROOT}/zig-out/bin/qpk"
WRAPPER="${ROOT}/scripts/tag-qpk-packages.sh"

if [ ! -x "$QPK_BIN" ]; then
  echo "error: ${QPK_BIN} not found; run 'zig build qpk' first" >&2
  exit 1
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/test-tag-qpk.XXXXXX")"
trap 'chmod -R u+rwx "$TMP" 2>/dev/null || true; rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { PASS=$((PASS + 1)); echo "PASS $1"; }
fail() { FAIL=$((FAIL + 1)); echo "FAIL $1: $2" >&2; }

APACHE_TEXT="Apache License
Version 2.0, January 2004
http://www.apache.org/licenses/"

git_f() {
  local dir="$1"; shift
  git -C "$dir" -c commit.gpgsign=false -c tag.gpgsign=false \
      -c user.name="Fixture Author" -c user.email="fixture@example.invalid" "$@"
}

make_monorepo() {
  local dir="$1"
  mkdir -p "$dir/packages/pkg-a" "$dir/packages/backends/pkg-b"
  printf '%s\n' "$APACHE_TEXT" > "$dir/LICENSE"
  printf '%s\n' "$APACHE_TEXT" > "$dir/packages/pkg-a/LICENSE"
  printf '%s\n' "$APACHE_TEXT" > "$dir/packages/backends/pkg-b/LICENSE"
  cat > "$dir/quickpack.yaml" <<'YAML'
package:
  name: demo-root
  version: 0.1.0
  license: Apache-2.0
  publish: false
YAML
  cat > "$dir/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.1.0
  license: Apache-2.0
YAML
  cat > "$dir/packages/backends/pkg-b/quickpack.yaml" <<'YAML'
package:
  name: pkg-b
  version: 0.2.0
  license: Apache-2.0
YAML
  git_f "$dir" init -q -b main
  git_f "$dir" add -A
  git_f "$dir" commit -qm "init monorepo"
}

assert_zero_tags() {
  local label="$1"; shift
  for repo in "$@"; do
    local tags
    tags="$(git -C "$repo" tag -l)"
    if [ -n "$tags" ]; then
      fail "$label" "expected 0 tags in $repo, found: $tags"
      return 1
    fi
  done
  return 0
}

R1="$TMP/monorepo"
make_monorepo "$R1"
printf 'corrupt: [\n' > "$R1/packages/pkg-a/quickpack.yaml"
rc1=0
out1="$(cd "$R1" && "$QPK_BIN" publish --check 2>&1)" || rc1=$?
if [ "$rc1" -eq 0 ] && grep -Fq "skip . (publish: false)" <<< "$out1" \
   && grep -Fq "ok pkg-a-v0.1.0 (packages/pkg-a)" <<< "$out1" \
   && grep -Fq "ok pkg-b-v0.2.0 (packages/backends/pkg-b)" <<< "$out1" \
   && grep -Fq "2 package manifest(s) valid" <<< "$out1" \
   && assert_zero_tags "T01 --check" "$R1"; then
  pass "T01 --check validates ODB HEAD (ignores working-tree tampering) and creates zero tags"
else
  fail "T01 --check" "rc=$rc1 out=$out1"
fi

git -C "$R1" config --unset user.name || true
git -C "$R1" config --unset user.email || true
HEAD1="$(git -C "$R1" rev-parse HEAD)"
rc2=0
out2="$(cd "$R1" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc2=$?
rc2_obj=0
tag_a_obj="$(git -C "$R1" cat-file -p refs/tags/pkg-a-v0.1.0 2>&1)" || rc2_obj=$?
if [ "$rc2" -eq 0 ] && [ "$rc2_obj" -eq 0 ] \
   && grep -Fq "created annotated tag pkg-a-v0.1.0 -> ${HEAD1}" <<< "$out2" \
   && grep -Fq "created annotated tag pkg-b-v0.2.0 -> ${HEAD1}" <<< "$out2" \
   && grep -Fq "git push origin pkg-b-v0.2.0 pkg-a-v0.1.0" <<< "$out2" \
   && [ "$(git -C "$R1" rev-parse 'refs/tags/pkg-a-v0.1.0^{commit}' 2>/dev/null || true)" = "$HEAD1" ] \
   && [ "$(git -C "$R1" rev-parse 'refs/tags/pkg-b-v0.2.0^{commit}' 2>/dev/null || true)" = "$HEAD1" ] \
   && grep -Eq '^tagger quickpack-release <quickpack-release> [0-9]+ [+-][0-9]{4}$' <<< "$tag_a_obj"; then
  pass "T02 --apply creates annotated tags at HEAD with exact quickpack-release tagger fallback"
else
  fail "T02 --apply" "rc=$rc2 rc_obj=$rc2_obj out=$out2 tag_a=$tag_a_obj"
fi

rc3=0
out3="$(cd "$R1" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc3=$?
if [ "$rc3" -eq 0 ] && grep -Fq "skip pkg-a-v0.1.0 (already points at HEAD)" <<< "$out3" \
   && grep -Fq "nothing to push" <<< "$out3"; then
  pass "T03 --apply is idempotent when tags already point at HEAD"
else
  fail "T03 idempotency" "rc=$rc3 out=$out3"
fi

git_f "$R1" checkout -- packages/pkg-a/quickpack.yaml
printf '# bump commit\n' >> "$R1/packages/pkg-a/quickpack.yaml"
git_f "$R1" add packages/pkg-a/quickpack.yaml
git_f "$R1" commit -qm "second commit"
rc4=0
out4="$(cd "$R1" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc4=$?
if [ "$rc4" -ne 0 ] && grep -Fq "already exists at ${HEAD1}" <<< "$out4" \
   && [ "$(git -C "$R1" rev-parse 'refs/tags/pkg-a-v0.1.0^{commit}')" = "$HEAD1" ]; then
  pass "T04 --apply refuses tag already pointing at an earlier commit and leaves it untouched"
else
  fail "T04 existing tag conflict" "rc=$rc4 out=$out4"
fi

R_BLOB="$TMP/blob-conflict"
make_monorepo "$R_BLOB"
blob_oid="$(git -C "$R_BLOB" hash-object -w --stdin <<< 'not-a-commit')"
git -C "$R_BLOB" update-ref refs/tags/pkg-a-v0.1.0 "$blob_oid"
rc4b=0
out4b="$(cd "$R_BLOB" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc4b=$?
if [ "$rc4b" -ne 0 ] && grep -Fq "does not point to a commit" <<< "$out4b" \
   && [ "$(git -C "$R_BLOB" rev-parse refs/tags/pkg-a-v0.1.0)" = "$blob_oid" ] \
   && [ -z "$(git -C "$R_BLOB" tag -l 'pkg-b-v0.2.0')" ]; then
  pass "T04b --apply refuses pre-existing non-commit tag and creates no other tags"
else
  fail "T04b non-commit tag conflict" "rc=$rc4b out=$out4b"
fi

R_ROLL="$TMP/rollback"
make_monorepo "$R_ROLL"
REAL_GIT="$(command -v git)"
ROLL_BIN="$TMP/roll-git-bin"
mkdir -p "$ROLL_BIN"
cat > "$ROLL_BIN/git" <<SH
#!/bin/sh
prev=""
for a in "\$@"; do
  if [ "\$prev" = "update-ref" ] && [ "\$a" = "--stdin" ]; then
    echo "simulated update-ref failure" >&2
    exit 1
  fi
  prev="\$a"
done
exec "$REAL_GIT" "\$@"
SH
chmod 755 "$ROLL_BIN/git"
rc5=0
out5="$(cd "$R_ROLL" && PATH="$ROLL_BIN:/usr/bin:/bin" "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc5=$?
if [ "$rc5" -ne 0 ] && assert_zero_tags "T05 atomic tx fail" "$R_ROLL"; then
  pass "T05 --apply leaves zero tags when update-ref transaction fails"
else
  fail "T05 rollback" "rc=$rc5 out=$out5"
fi

R_MISMATCH="$TMP/verify-mismatch"
make_monorepo "$R_MISMATCH"
MIS_BIN="$TMP/mismatch-git-bin"
MIS_FLAG="$TMP/mismatch-tagged"
mkdir -p "$MIS_BIN"
cat > "$MIS_BIN/git" <<SH
#!/bin/sh
prev=""
is_update_ref=0
is_verify_tag=0
for a in "\$@"; do
  if [ "\$prev" = "update-ref" ] && [ "\$a" = "--stdin" ]; then is_update_ref=1; fi
  case "\$a" in
    refs/tags/*^{commit}) is_verify_tag=1 ;;
  esac
  prev="\$a"
done
if [ "\$is_update_ref" -eq 1 ]; then
  "$REAL_GIT" "\$@"
  rc=\$?
  if [ "\$rc" -eq 0 ]; then touch "$MIS_FLAG"; fi
  exit "\$rc"
fi
if [ "\$is_verify_tag" -eq 1 ] && [ -e "$MIS_FLAG" ]; then
  printf '0000000000000000000000000000000000000000\n'
  exit 0
fi
exec "$REAL_GIT" "\$@"
SH
chmod 755 "$MIS_BIN/git"
rc5b=0
out5b="$(cd "$R_MISMATCH" && PATH="$MIS_BIN:/usr/bin:/bin" "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc5b=$?
if [ "$rc5b" -ne 0 ] && [ -e "$MIS_FLAG" ] \
   && grep -Fq "does not point at validated commit" <<< "$out5b" \
   && assert_zero_tags "T05b post-create verify mismatch rollback" "$R_MISMATCH"; then
  pass "T05b --apply refuses post-create tag SHA mismatch and deletes the created tag"
else
  fail "T05b post-create verify mismatch" "rc=$rc5b flagged=$(test -e "$MIS_FLAG" && echo yes || echo no) out=$out5b"
fi

R_VAL="$TMP/validation"
make_monorepo "$R_VAL"
cat > "$R_VAL/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.1.0
  license: Apache-2.0
libs:
  bad:
    source: git
    url: https://github.com/quicksilver-ai/quicksilver.git
    rev: "main"
YAML
git_f "$R_VAL" add -A && git_f "$R_VAL" commit -qm "branch dep"
rc6a=0
out6a="$(cd "$R_VAL" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc6a=$?
if [ "$rc6a" -ne 0 ] && grep -Fq "UnpinnedDependency" <<< "$out6a" && assert_zero_tags "T06a branch dep" "$R_VAL"; then
  pass "T06a unpinned branch dependency refused with zero tags"
else
  fail "T06a branch dep" "rc=$rc6a out=$out6a"
fi

cat > "$R_VAL/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.1.0
  license: Apache-2.0
libs:
  dep1:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
YAML
cat > "$R_VAL/quickpack.lock" <<'YAML'
version: 5
sections:
  metal/macos/arm64:
    backend: metal
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages:
      dep1:
        kind: libs
        source: github
        resolved: git+https://github.com/quicksilver-ai/quicksilver.git
        base_identity_sha256: "qpk-base-inputs-v1:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        commit: 5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8
        install_path: .quickpack/libs/dep1
        prepared_sha256: sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        edges:
          - from: "root:pkg-a"
            want: "rev:5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
YAML
git_f "$R_VAL" add -A && git_f "$R_VAL" commit -qm "root lock only"
rc6b=0
out6b="$(cd "$R_VAL" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc6b=$?
if [ "$rc6b" -ne 0 ] && grep -Fq "missing entry for required dependency" <<< "$out6b" && assert_zero_tags "T06b root lock only" "$R_VAL"; then
  pass "T06b package with only root lock refused with zero tags"
else
  fail "T06b root lock only" "rc=$rc6b out=$out6b"
fi

cat > "$R_VAL/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.1.0
  license: Apache-2.0
libs:
  dep1:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
    endpoints: [cuda]
YAML
git_f "$R_VAL" add -A && git_f "$R_VAL" commit -qm "endpoint only"
if (cd "$R_VAL" && "$QPK_BIN" publish --check >/dev/null 2>&1); then
  pass "T06c endpoint-only dependency without own lock accepted"
else
  fail "T06c endpoint-only dep" "expected --check pass"
fi

expect_validation_refused() {
  local label="$1" repo="$2" needle="$3"
  local rc_c=0 out_c="" rc_a=0 out_a=""
  out_c="$(cd "$repo" && "$QPK_BIN" publish --check 2>&1)" || rc_c=$?
  out_a="$(cd "$repo" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc_a=$?
  if [ "$rc_c" -ne 0 ] && grep -Fq "$needle" <<< "$out_c" \
     && [ "$rc_a" -ne 0 ] && grep -Fq "$needle" <<< "$out_a" \
     && assert_zero_tags "$label" "$repo"; then
    pass "$label"
  else
    fail "$label" "rc_c=$rc_c rc_a=$rc_a want='$needle' check=$out_c apply=$out_a"
  fi
}

R_M1="$TMP/val-non-apache"
make_monorepo "$R_M1"
git_f "$R_M1" remote add origin "https://github.com/quicksilver-ai/quicksilver.git"
cat > "$R_M1/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.1.0
  license: MIT
YAML
git_f "$R_M1" add -A && git_f "$R_M1" commit -qm "non-apache"
expect_validation_refused "T06d official quicksilver-ai/* non-Apache license refused with exact message and zero tags" "$R_M1" "package.license must have Apache-2.0, the license of our own code"

# A package with code under MIT says so and has its text, and may be published. Without the text it may not.
cat > "$R_M1/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.1.0
  license: Apache-2.0 AND MIT
YAML
git_f "$R_M1" add -A && git_f "$R_M1" commit -qm "apache and mit"
expect_validation_refused "T06d 'Apache-2.0 AND MIT' without the text of MIT refused" "$R_M1" "no NOTICE or LICENSE file has the text of MIT"
cat > "$R_M1/packages/pkg-a/NOTICE" <<'TXT'
Copyright (c) 2026 Example
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software, to deal in the Software without restriction.
TXT
git_f "$R_M1" add -A && git_f "$R_M1" commit -qm "the text of mit"
rc_m1=0; out_m1="$(cd "$R_M1" && "$QPK_BIN" publish --check 2>&1)" || rc_m1=$?
if [ "$rc_m1" -eq 0 ]; then
  pass "T06d an official package may declare 'Apache-2.0 AND MIT'"
else
  fail "T06d 'Apache-2.0 AND MIT'" "rc=$rc_m1 out=$out_m1"
fi

R_M2="$TMP/val-missing-lic"
make_monorepo "$R_M2"
cat > "$R_M2/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.1.0
YAML
git_f "$R_M2" add -A && git_f "$R_M2" commit -qm "missing-lic"
expect_validation_refused "T06e missing license refused with exact message and zero tags" "$R_M2" "package.license must be a valid SPDX license identifier"

R_M2B="$TMP/val-third-party-mit"
make_monorepo "$R_M2B"
cat > "$R_M2B/packages/pkg-a/LICENSE" <<'TXT'
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
TXT
cat > "$R_M2B/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.1.0
  license: MIT
YAML
git_f "$R_M2B" add -A && git_f "$R_M2B" commit -qm "third-party mit"
if (cd "$R_M2B" && "$QPK_BIN" publish --check >/dev/null 2>&1); then
  pass "T06e2 third-party valid SPDX license (MIT) accepted by publish --check"
else
  fail "T06e2 third-party MIT" "expected --check pass for third-party MIT package"
fi

R_M3="$TMP/val-bad-semver"
make_monorepo "$R_M3"
cat > "$R_M3/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: "1.2"
  license: Apache-2.0
YAML
git_f "$R_M3" add -A && git_f "$R_M3" commit -qm "bad-semver"
expect_validation_refused "T06f invalid SemVer refused with exact message and zero tags" "$R_M3" "invalid SemVer package.version"

R_M4="$TMP/val-bad-name"
make_monorepo "$R_M4"
cat > "$R_M4/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: bad/name
  version: 0.1.0
  license: Apache-2.0
YAML
git_f "$R_M4" add -A && git_f "$R_M4" commit -qm "bad-name"
expect_validation_refused "T06g invalid package name refused with exact message and zero tags" "$R_M4" "invalid package.name"

R_M5="$TMP/val-missing-name"
make_monorepo "$R_M5"
cat > "$R_M5/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  version: 0.1.0
  license: Apache-2.0
YAML
git_f "$R_M5" add -A && git_f "$R_M5" commit -qm "missing-name"
expect_validation_refused "T06h missing explicit package.name refused with exact message and zero tags" "$R_M5" "must declare explicit package.name"

R_M6="$TMP/val-missing-ver"
make_monorepo "$R_M6"
cat > "$R_M6/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  license: Apache-2.0
YAML
git_f "$R_M6" add -A && git_f "$R_M6" commit -qm "missing-ver"
expect_validation_refused "T06i missing explicit package.version refused with exact message and zero tags" "$R_M6" "must declare explicit package.version"

R_M7="$TMP/val-dup-name"
make_monorepo "$R_M7"
cat > "$R_M7/packages/backends/pkg-b/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.2.0
  license: Apache-2.0
YAML
git_f "$R_M7" add -A && git_f "$R_M7" commit -qm "dup-name"
expect_validation_refused "T06j duplicate package name refused with exact message and zero tags" "$R_M7" "duplicate package name 'pkg-a'"

R_M8="$TMP/val-dot-name"
make_monorepo "$R_M8"
cat > "$R_M8/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: .bad
  version: 0.2.0
  license: Apache-2.0
YAML
git_f "$R_M8" add -A && git_f "$R_M8" commit -qm "dot-name"
expect_validation_refused "T06k leading-dot package name (.bad) refused by update-ref on --check and --apply with zero tags" "$R_M8" "package '.bad' (tag '.bad-v0.2.0')"

R_M9="$TMP/val-lock-tag"
make_monorepo "$R_M9"
cat > "$R_M9/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.1.0-rc.lock
  license: Apache-2.0
YAML
git_f "$R_M9" add -A && git_f "$R_M9" commit -qm "lock-tag"
expect_validation_refused "T06l .lock tag suffix refused by update-ref on --check and --apply with zero tags" "$R_M9" "package 'pkg-a' (tag 'pkg-a-v0.1.0-rc.lock')"

R_M10="$TMP/val-namemax"
make_monorepo "$R_M10"
LONG_NAME="$(python3 -c 'print("a" * 128)')"
LONG_VER="$(python3 -c 'print("0.1.0-" + "b" * 140)')"
cat > "$R_M10/packages/pkg-a/quickpack.yaml" <<YAML
package:
  name: ${LONG_NAME}
  version: ${LONG_VER}
  license: Apache-2.0
YAML
git_f "$R_M10" add -A && git_f "$R_M10" commit -qm "namemax-tag"
expect_validation_refused "T06m overlong release version refused on --check and --apply with zero tags" "$R_M10" "release version '${LONG_VER}' for '${LONG_NAME}' is too long (146 bytes; max 128 bytes)"

R_M11="$TMP/val-existing-tag"
make_monorepo "$R_M11"
OLD_H11="$(git -C "$R_M11" rev-parse HEAD)"
git_f "$R_M11" tag -a pkg-a-v0.1.0 -m "old release" "$OLD_H11"
printf '# second\n' >> "$R_M11/packages/pkg-a/quickpack.yaml"
git_f "$R_M11" add -A && git_f "$R_M11" commit -qm "second commit"
rc6n_c=0; out6n_c="$(cd "$R_M11" && "$QPK_BIN" publish --check 2>&1)" || rc6n_c=$?
rc6n_a=0; out6n_a="$(cd "$R_M11" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc6n_a=$?
if [ "$rc6n_c" -ne 0 ] && grep -Fq "package 'pkg-a' (tag 'pkg-a-v0.1.0')" <<< "$out6n_c" \
   && [ "$rc6n_a" -ne 0 ] && grep -Fq "package 'pkg-a' (tag 'pkg-a-v0.1.0')" <<< "$out6n_a" \
   && [ "$(git -C "$R_M11" rev-parse 'refs/tags/pkg-a-v0.1.0^{commit}')" = "$OLD_H11" ] \
   && [ -z "$(git -C "$R_M11" tag -l 'pkg-b-v0.2.0')" ]; then
  pass "T06n existing tag at earlier commit refused by --check and --apply with zero new refs"
else
  fail "T06n existing tag conflict" "rc_c=$rc6n_c rc_a=$rc6n_a check=$out6n_c apply=$out6n_a"
fi

R_M12="$TMP/val-df-conflict"
make_monorepo "$R_M12"
H12="$(git -C "$R_M12" rev-parse HEAD)"
git -C "$R_M12" update-ref refs/tags/pkg-a-v0.1.0/sub "$H12"
rc6o_c=0; out6o_c="$(cd "$R_M12" && "$QPK_BIN" publish --check 2>&1)" || rc6o_c=$?
rc6o_a=0; out6o_a="$(cd "$R_M12" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc6o_a=$?
if [ "$rc6o_c" -ne 0 ] && grep -Fq "package 'pkg-a' (tag 'pkg-a-v0.1.0')" <<< "$out6o_c" \
   && [ "$rc6o_a" -ne 0 ] && grep -Fq "package 'pkg-a' (tag 'pkg-a-v0.1.0')" <<< "$out6o_a" \
   && [ "$(git -C "$R_M12" rev-parse refs/tags/pkg-a-v0.1.0/sub)" = "$H12" ] \
   && [ -z "$(git -C "$R_M12" tag -l 'pkg-a-v0.1.0')" ] \
   && [ -z "$(git -C "$R_M12" tag -l 'pkg-b-v0.2.0')" ]; then
  pass "T06o D/F ref conflict refused by --check and --apply with zero new refs"
else
  fail "T06o D/F conflict" "rc_c=$rc6o_c rc_a=$rc6o_a check=$out6o_c apply=$out6o_a"
fi

R_M13="$TMP/val-odd-ident"
make_monorepo "$R_M13"
git -C "$R_M13" config --local user.name "$(printf 'Alice <bad>\nline2')"
git -C "$R_M13" config --local user.email "alice@example.invalid"
H13="$(git -C "$R_M13" rev-parse HEAD)"
rc6p_c=0; out6p_c="$(cd "$R_M13" && "$QPK_BIN" publish --check 2>&1)" || rc6p_c=$?
tags_after_check="$(git -C "$R_M13" tag -l)"
rc6p_a=0; out6p_a="$(cd "$R_M13" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc6p_a=$?
tag_p_obj="$(git -C "$R_M13" cat-file -p refs/tags/pkg-a-v0.1.0 2>/dev/null || true)"
if [ "$rc6p_c" -eq 0 ] && [ -z "$tags_after_check" ] \
   && [ "$rc6p_a" -eq 0 ] \
   && [ "$(git -C "$R_M13" rev-parse 'refs/tags/pkg-a-v0.1.0^{commit}')" = "$H13" ] \
   && grep -Eq '^tagger Alice badline2 <alice@example\.invalid> [0-9]+ [+-][0-9]{4}$' <<< "$tag_p_obj"; then
  pass "T06p user.name with < and newline sanitized via GIT_COMMITTER_IDENT matches in --check and --apply"
else
  fail "T06p odd user.name" "rc_c=$rc6p_c tags_c=$tags_after_check rc_a=$rc6p_a tag=$tag_p_obj check=$out6p_c apply=$out6p_a"
fi

R_M14="$TMP/val-empty-ident"
make_monorepo "$R_M14"
git -C "$R_M14" config --local user.name "$(printf '<\n>')"
git -C "$R_M14" config --local user.email "alice@example.invalid"
expect_validation_refused "T06q disallowed-only user.name refused equally by --check and --apply with zero tags" "$R_M14" "GIT_COMMITTER_IDENT failed"

R_M15="$TMP/val-check-tag-objs"
make_monorepo "$R_M15"
git -C "$R_M15" config --local user.name "Release Checker"
git -C "$R_M15" config --local user.email "checker@example.invalid"
HEAD15="$(git -C "$R_M15" rev-parse HEAD)"
before_objs_file="$TMP/t06r-before.txt"
after_objs_file="$TMP/t06r-after.txt"
git -C "$R_M15" cat-file --batch-all-objects --batch-check='%(objecttype) %(objectname)' | sort > "$before_objs_file"
rc6r=0
out6r="$(cd "$R_M15" && "$QPK_BIN" publish --check 2>&1)" || rc6r=$?
git -C "$R_M15" cat-file --batch-all-objects --batch-check='%(objecttype) %(objectname)' | sort > "$after_objs_file"
new_tag_oids="$(comm -13 "$before_objs_file" "$after_objs_file" | awk '$1 == "tag" { print $2 }')"
new_tag_count=0
seen_pkg_a=0
seen_pkg_b=0
bad_tag_obj=""
while IFS= read -r oid; do
  [ -n "$oid" ] || continue
  new_tag_count=$((new_tag_count + 1))
  tag_body="$(git -C "$R_M15" cat-file tag "$oid" 2>&1 || true)"
  if ! grep -Fxq "object ${HEAD15}" <<< "$tag_body" \
     || ! grep -Fxq "type commit" <<< "$tag_body" \
     || ! grep -Eq '^tagger Release Checker <checker@example\.invalid> [0-9]+ [+-][0-9]{4}$' <<< "$tag_body"; then
    bad_tag_obj="${bad_tag_obj}[${oid}: ${tag_body}]"
  fi
  if grep -Fxq "tag pkg-a-v0.1.0" <<< "$tag_body"; then
    seen_pkg_a=$((seen_pkg_a + 1))
  elif grep -Fxq "tag pkg-b-v0.2.0" <<< "$tag_body"; then
    seen_pkg_b=$((seen_pkg_b + 1))
  else
    bad_tag_obj="${bad_tag_obj}[unexpected tag ${oid}: ${tag_body}]"
  fi
done <<< "$new_tag_oids"
if [ "$rc6r" -eq 0 ] && [ "$new_tag_count" -eq 2 ] && [ "$seen_pkg_a" -eq 1 ] && [ "$seen_pkg_b" -eq 1 ] \
   && [ -z "$bad_tag_obj" ] && assert_zero_tags "T06r --check leaves zero refs" "$R_M15"; then
  pass "T06r --check builds unreferenced annotated tag objects with expected tagger for each pending tag and leaves zero refs"
else
  fail "T06r --check tag objects" "rc=$rc6r count=$new_tag_count a=$seen_pkg_a b=$seen_pkg_b bad=$bad_tag_obj out=$out6r"
fi

R_ISO="$TMP/isolated"
R_OTHER="$TMP/other-poison-repo"
make_monorepo "$R_ISO"
printf '* filter=evil\n' > "$R_ISO/.gitattributes"
git_f "$R_ISO" add .gitattributes && git_f "$R_ISO" commit -qm "add gitattributes filter"
make_monorepo "$R_OTHER"
HOOK_SENTINEL="$TMP/hook-ran"
SMUDGE_SENTINEL="$TMP/smudge-ran"
mkdir -p "$TMP/poison-hooks" "$TMP/poison-tmpl/hooks" "$R_ISO/.git/hooks"
cat > "$TMP/poison-hooks/reference-transaction" <<SH
#!/bin/sh
touch "$HOOK_SENTINEL"
SH
cp "$TMP/poison-hooks/reference-transaction" "$TMP/poison-tmpl/hooks/reference-transaction"
chmod 755 "$TMP/poison-hooks/reference-transaction" "$TMP/poison-tmpl/hooks/reference-transaction"
cat > "$TMP/poison-global.cfg" <<EOF
[filter "evil"]
  smudge = touch "$SMUDGE_SENTINEL" && cat
[core]
  hooksPath = $TMP/poison-hooks
[tag]
  gpgSign = true
[gpg]
  program = /bin/false
EOF
ISO_HEAD="$(git -C "$R_ISO" rev-parse HEAD)"
R_BAD_COMMIT_REPO="$TMP/bad-replace-src"
make_monorepo "$R_BAD_COMMIT_REPO"
printf 'package:\n  name: broken\n  version: 0.1.0\n  license: MIT\n' > "$R_BAD_COMMIT_REPO/packages/pkg-a/quickpack.yaml"
git_f "$R_BAD_COMMIT_REPO" add -A && git_f "$R_BAD_COMMIT_REPO" commit -qm "bad replace"
BAD_SHA="$(git -C "$R_BAD_COMMIT_REPO" rev-parse HEAD)"
git -C "$R_ISO" fetch -q "$R_BAD_COMMIT_REPO" "$BAD_SHA"
git -C "$R_ISO" update-ref "refs/replace/${ISO_HEAD}" "$BAD_SHA"
cp "$TMP/poison-hooks/reference-transaction" "$R_ISO/.git/hooks/reference-transaction"
chmod 755 "$R_ISO/.git/hooks/reference-transaction"

if (cd "$R_ISO" && \
    GIT_DIR="$R_OTHER/.git" \
    GIT_OBJECT_DIRECTORY="$R_OTHER/.git/objects" \
    GIT_CONFIG_GLOBAL="$TMP/poison-global.cfg" \
    GIT_CONFIG_SYSTEM="$TMP/poison-global.cfg" \
    GIT_TEMPLATE_DIR="$TMP/poison-tmpl" \
    GIT_CONFIG_PARAMETERS="'tag.gpgSign=true' 'gpg.program=/bin/false'" \
    GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=tag.gpgSign GIT_CONFIG_VALUE_0=true \
    "$QPK_BIN" publish --check >"$TMP/iso-check.log" 2>&1) \
   && (cd "$R_ISO" && \
    GIT_DIR="$R_OTHER/.git" \
    GIT_OBJECT_DIRECTORY="$R_OTHER/.git/objects" \
    GIT_CONFIG_GLOBAL="$TMP/poison-global.cfg" \
    GIT_CONFIG_SYSTEM="$TMP/poison-global.cfg" \
    GIT_TEMPLATE_DIR="$TMP/poison-tmpl" \
    GIT_CONFIG_PARAMETERS="'tag.gpgSign=true' 'gpg.program=/bin/false'" \
    GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=tag.gpgSign GIT_CONFIG_VALUE_0=true \
    "$QPK_BIN" publish --apply --tag-only >"$TMP/iso-apply.log" 2>&1) \
   && [ ! -e "$HOOK_SENTINEL" ] && [ ! -e "$SMUDGE_SENTINEL" ] \
   && [ "$(git -C "$R_ISO" rev-parse 'refs/tags/pkg-a-v0.1.0^{commit}')" = "$ISO_HEAD" ] \
   && assert_zero_tags "T07 poisoned env leaves other repo untouched" "$R_OTHER"; then
  pass "T07 poisoned GIT_DIR/OBJECT_DIRECTORY/CONFIG_*/TEMPLATE_DIR/refs/replace ignored on successful --check and --apply"
else
  fail "T07 poisoned env isolation" "check=$(cat "$TMP/iso-check.log" 2>/dev/null) apply=$(cat "$TMP/iso-apply.log" 2>/dev/null)"
fi

R_SUB="$TMP/subdir-refuse"
make_monorepo "$R_SUB"
rc_s1=0
out_s1="$(cd "$R_SUB/packages/pkg-a" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc_s1=$?
if [ "$rc_s1" -ne 0 ] && grep -Eiq "top of the git worktree|subdirectory" <<< "$out_s1" \
   && assert_zero_tags "T08 subdir refused" "$R_SUB"; then
  pass "T08 design#1: qpk publish --apply from subdirectory refused with zero tags"
else
  fail "T08 design#1 subdir refused" "rc=$rc_s1 out=$out_s1"
fi

R_DOTGIT="$TMP/dotgit-refuse"
make_monorepo "$R_DOTGIT"
R_BARE="$TMP/bare-refuse.git"
git clone -q --bare "$R_DOTGIT" "$R_BARE"
rc_s2a=0
out_s2a="$(cd "$R_DOTGIT/.git" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc_s2a=$?
rc_s2b=0
out_s2b="$(cd "$R_BARE" && "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc_s2b=$?
# qpk runs git with safe.bareRepository=explicit. A git that knows it refuses the bare repository, and qpk
# passes git's words on after its own two lines; an older git says that it is no worktree. The words of git
# differ between its versions, so only qpk's lines are checked, and that a line of git follows them.
bare_lines=$'qpk publish: git cannot read the current directory\nqpk: git exited with code 128\n'
if [ "$rc_s2a" -ne 0 ] && grep -Fq "not inside a git worktree" <<< "$out_s2a" \
   && [ "$rc_s2b" -ne 0 ] \
   && { grep -Fq "not inside a git worktree" <<< "$out_s2b" || [[ "$out_s2b" == *"$bare_lines"?* ]]; } \
   && assert_zero_tags "T09 .git and bare refused" "$R_DOTGIT" "$R_BARE"; then
  pass "T09 design#2: qpk publish --apply inside .git and inside bare repo refused with zero tags"
else
  fail "T09 design#2 .git/bare refused" "rc_dot=$rc_s2a out_dot=$out_s2a rc_bare=$rc_s2b out_bare=$out_s2b"
fi

R_ARGS="$TMP/deleted-args"
make_monorepo "$R_ARGS"
check_refused_qpk_args() {
  local label="$1"; shift
  local rc=0 out=""
  out="$(cd "$R_ARGS" && "$QPK_BIN" publish "$@" 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && grep -Eiq "unknown option|expected exactly one mode flag|unexpected extra argument|cannot be used together" <<< "$out" \
     && assert_zero_tags "$label" "$R_ARGS"; then
    pass "$label"
  else
    fail "$label" "rc=$rc out=$out"
  fi
}
check_refused_qpk_args "T10a design#3: --all refused" --all
check_refused_qpk_args "T10b design#3: --root x refused" --root x
check_refused_qpk_args "T10c design#3: --root= refused" --root=
check_refused_qpk_args "T10d design#3: --repo x refused" --repo x
check_refused_qpk_args "T10e design#3: --dry-run refused" --dry-run
check_refused_qpk_args "T10f design#3: --tag refused" --tag
check_refused_qpk_args "T10g design#3: path arg '.' refused" .
check_refused_qpk_args "T10h design#3: two mode flags refused" --check --apply
check_refused_qpk_args "T10i design#3: zero mode flags refused"
check_refused_qpk_args "T10k design#3: --all --apply refused" --all --apply
check_refused_qpk_args "T10l design#3: --all --check refused" --all --check

R_WARGS="$TMP/wrapper-deleted-args"
make_monorepo "$R_WARGS"
mkdir -p "$R_WARGS/scripts" "$R_WARGS/zig-out/bin"
cp "$WRAPPER" "$R_WARGS/scripts/tag-qpk-packages.sh"
chmod 755 "$R_WARGS/scripts/tag-qpk-packages.sh"
cp "$QPK_BIN" "$R_WARGS/zig-out/bin/qpk"
chmod 755 "$R_WARGS/zig-out/bin/qpk"
rc_w1=0; out_w1="$(bash "$R_WARGS/scripts/tag-qpk-packages.sh" --root x 2>&1)" || rc_w1=$?
rc_w2=0; out_w2="$(bash "$R_WARGS/scripts/tag-qpk-packages.sh" 2>&1)" || rc_w2=$?
rc_w3=0; out_w3="$(bash "$R_WARGS/scripts/tag-qpk-packages.sh" --dry-run 2>&1)" || rc_w3=$?
rc_w4=0; out_w4="$(bash "$R_WARGS/scripts/tag-qpk-packages.sh" --all --apply 2>&1)" || rc_w4=$?
if [ "$rc_w1" -ne 0 ] && grep -Fq "usage:" <<< "$out_w1" \
   && [ "$rc_w2" -ne 0 ] && grep -Fq "usage:" <<< "$out_w2" \
   && [ "$rc_w3" -ne 0 ] && grep -Fq "usage:" <<< "$out_w3" \
   && [ "$rc_w4" -ne 0 ] && grep -Fq "usage:" <<< "$out_w4" \
   && assert_zero_tags "T10j wrapper deleted args" "$R_WARGS"; then
  pass "T10j design#3: wrapper refuses --root x, no argument, --dry-run, and --all --apply with zero tags"
else
  fail "T10j wrapper deleted args" "rc1=$rc_w1 rc2=$rc_w2 rc3=$rc_w3 rc4=$rc_w4 out1=$out_w1 out2=$out_w2 out3=$out_w3 out4=$out_w4"
fi

R_ROOTTAG="$TMP/root-tag-fail-closed"
make_monorepo "$R_ROOTTAG"
cat > "$R_ROOTTAG/quickpack.yaml" <<'YAML'
package:
  name: root-pub
  version: 1.0.0
  license: Apache-2.0
YAML
git_f "$R_ROOTTAG" add -A && git_f "$R_ROOTTAG" commit -qm "publishable root in monorepo"
FAIL_LS_BIN="$TMP/fail-ls-tree"
mkdir -p "$FAIL_LS_BIN"
# It prints the root manifest first: a list that stops early must not make the root the only package.
cat > "$FAIL_LS_BIN/git" <<SH
#!/bin/sh
for a in "\$@"; do
  if [ "\$a" = "ls-tree" ]; then
    printf '100644 blob %s\tquickpack.yaml\0' "$(git -C "$R_ROOTTAG" rev-parse HEAD:quickpack.yaml)"
    echo "simulated ls-tree failure" >&2
    exit 1
  fi
done
exec "$REAL_GIT" "\$@"
SH
chmod 755 "$FAIL_LS_BIN/git"
rc_s4=0
out_s4="$(cd "$R_ROOTTAG" && PATH="$FAIL_LS_BIN:/usr/bin:/bin" "$QPK_BIN" publish --apply --tag-only 2>&1)" || rc_s4=$?
if [ "$rc_s4" -ne 0 ] && grep -Fq "git ls-tree failed for commit" <<< "$out_s4" \
   && assert_zero_tags "T11 root tag scope fail closed" "$R_ROOTTAG"; then
  pass "T11 design#4: root tag-name check git failure refuses run with zero tags (no unscoped v1.0.0)"
else
  fail "T11 design#4 root tag-name fail closed" "rc=$rc_s4 out=$out_s4"
fi

R_WRAP="$TMP/wrapper-checkout"
make_monorepo "$R_WRAP"
mkdir -p "$R_WRAP/scripts" "$R_WRAP/zig-out/bin"
cp "$WRAPPER" "$R_WRAP/scripts/tag-qpk-packages.sh"
chmod 755 "$R_WRAP/scripts/tag-qpk-packages.sh"
cp "$QPK_BIN" "$R_WRAP/zig-out/bin/qpk"
chmod 755 "$R_WRAP/zig-out/bin/qpk"
FAKE_QPK_BIN="$TMP/fake-qpk-bin"
FAKE_QPK_SENTINEL="$TMP/fake-qpk-called"
mkdir -p "$FAKE_QPK_BIN"
cat > "$FAKE_QPK_BIN/qpk" <<SH
#!/bin/sh
touch "$FAKE_QPK_SENTINEL"
echo "fake qpk must never run" >&2
exit 99
SH
chmod 755 "$FAKE_QPK_BIN/qpk"
WRAP_HEAD="$(git -C "$R_WRAP" rev-parse HEAD)"
if (cd "$TMP" && QPK="$FAKE_QPK_BIN/qpk" PATH="$FAKE_QPK_BIN:$PATH" bash "$R_WRAP/scripts/tag-qpk-packages.sh" --check >"$TMP/wrap-check.log" 2>&1) \
   && (cd "$TMP" && QPK="$FAKE_QPK_BIN/qpk" PATH="$FAKE_QPK_BIN:$PATH" bash "$R_WRAP/scripts/tag-qpk-packages.sh" --apply >"$TMP/wrap-apply.log" 2>&1) \
   && [ ! -e "$FAKE_QPK_SENTINEL" ] \
   && [ "$(git -C "$R_WRAP" rev-parse 'refs/tags/pkg-a-v0.1.0^{commit}')" = "$WRAP_HEAD" ]; then
  pass "T12 design#5: wrapper runs its checkout's zig-out/bin/qpk, ignoring QPK env and PATH"
else
  fail "T12 design#5 wrapper qpk pinning" "sentinel=$(test -e "$FAKE_QPK_SENTINEL" && echo yes || echo no) log=$(cat "$TMP/wrap-check.log" "$TMP/wrap-apply.log" 2>/dev/null)"
fi

rm -f "$R_WRAP/zig-out/bin/qpk"
rc_wmiss=0
out_wmiss="$(QPK="$QPK_BIN" PATH="$(dirname "$QPK_BIN"):$PATH" bash "$R_WRAP/scripts/tag-qpk-packages.sh" --check 2>&1)" || rc_wmiss=$?
if [ "$rc_wmiss" -ne 0 ] && grep -Fq "zig build qpk" <<< "$out_wmiss"; then
  pass "T12b design#5: wrapper refuses when checkout zig-out/bin/qpk is missing"
else
  fail "T12b wrapper missing qpk" "rc=$rc_wmiss out=$out_wmiss"
fi

R_CR="$(printf '%s/repo-cr\r' "$TMP")"
make_monorepo "$R_CR"
CR_HEAD="$(git -C "$R_CR" rev-parse HEAD)"
out_cr="$(cd "$R_CR" && "$QPK_BIN" publish --apply --tag-only 2>&1)"
if [ "$(git -C "$R_CR" rev-parse 'refs/tags/pkg-a-v0.1.0^{commit}')" = "$CR_HEAD" ] \
   && [ "$(git -C "$R_CR" rev-parse 'refs/tags/pkg-b-v0.2.0^{commit}')" = "$CR_HEAD" ]; then
  pass "T13 design#6: repository whose top path ends in \\r is tagged by --apply"
else
  fail "T13 design#6 trailing CR repo" "out=$out_cr"
fi

R_MONO_MIX="$TMP/monorepo-root-skip-unlocked"
make_monorepo "$R_MONO_MIX"
cat > "$R_MONO_MIX/packages/pkg-a/quickpack.yaml" <<'YAML'
package:
  name: pkg-a
  version: 0.1.0
  license: Apache-2.0
libs:
  dep1:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
YAML
git_f "$R_MONO_MIX" add -A && git_f "$R_MONO_MIX" commit -qm "unlocked pkg-a"
mkdir -p "$R_MONO_MIX/scripts" "$R_MONO_MIX/zig-out/bin"
cp "$WRAPPER" "$R_MONO_MIX/scripts/tag-qpk-packages.sh"
chmod 755 "$R_MONO_MIX/scripts/tag-qpk-packages.sh"
cp "$QPK_BIN" "$R_MONO_MIX/zig-out/bin/qpk"
chmod 755 "$R_MONO_MIX/zig-out/bin/qpk"
rc_mix=0
out_mix="$(bash "$R_MONO_MIX/scripts/tag-qpk-packages.sh" --check 2>&1)" || rc_mix=$?
if [ "$rc_mix" -ne 0 ] \
   && grep -Fq "package 'demo-root' has publish: false (not publishable)" <<< "$out_mix" \
   && grep -Fq "missing entry for required dependency 'dep1'" <<< "$out_mix" \
   && grep -Fq "error: packages/pkg-a: qpk publish validation failed" <<< "$out_mix" \
   && assert_zero_tags "T14 mixed monorepo --check" "$R_MONO_MIX"; then
  pass "T14 wrapper --check skips publish:false root and refuses unlocked package with exact reason"
else
  fail "T14 mixed monorepo --check" "rc=$rc_mix out=$out_mix"
fi

# T15a (Red test): package with a ../ path in build.zig.zon is refused by qpk publish --check.
R_ZON_ESC="$TMP/repo-zon-escape"
make_monorepo "$R_ZON_ESC"
cat > "$R_ZON_ESC/packages/pkg-a/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void { _ = b; }
ZIG
cat > "$R_ZON_ESC/packages/pkg-a/build.zig.zon" <<'ZON'
.{
    .name = .pkg_a,
    .version = "0.1.0",
    .paths = .{ "build.zig", "build.zig.zon" },
    .dependencies = .{
        .sibling = .{ .path = "../pkg-b" },
    },
}
ZON
git_f "$R_ZON_ESC" add -A && git_f "$R_ZON_ESC" commit -qm "zon parent escape"
rc_15a=0; out_15a="$(cd "$R_ZON_ESC" && "$QPK_BIN" publish --check 2>&1)" || rc_15a=$?
if [ "$rc_15a" -ne 0 ] \
   && grep -Fq "build.zig.zon contains path escaping package directory ('../pkg-b')" <<< "$out_15a" \
   && [ "${out_15a##*$'\n'}" = "error: NotStandalone" ] \
   && assert_zero_tags "T15a zon ../ escape" "$R_ZON_ESC"; then
  pass "T15a standalone gate refuses ../ path in build.zig.zon"
else
  fail "T15a zon ../ escape" "rc=$rc_15a out=$out_15a"
fi

# T15b: package whose manifest invokes `zig build` without a build.zig in its folder is refused.
R_NO_BZ="$TMP/repo-no-build-zig"
make_monorepo "$R_NO_BZ"
cat >> "$R_NO_BZ/packages/pkg-a/quickpack.yaml" <<'YAML'
scripts:
  build: zig build -Doptimize=ReleaseFast
YAML
git_f "$R_NO_BZ" add -A && git_f "$R_NO_BZ" commit -qm "zig build without build.zig"
rc_15b=0; out_15b="$(cd "$R_NO_BZ" && "$QPK_BIN" publish --check 2>&1)" || rc_15b=$?
if [ "$rc_15b" -ne 0 ] \
   && grep -Fq "manifest runs 'zig build' without a build.zig" <<< "$out_15b" \
   && assert_zero_tags "T15b missing build.zig" "$R_NO_BZ"; then
  pass "T15b standalone gate refuses zig build script without build.zig"
else
  fail "T15b missing build.zig" "rc=$rc_15b out=$out_15b"
fi

# T15c: package whose build.zig fails when built in isolation is refused; valid standalone build.zig passes.
R_ISO_FAIL="$TMP/repo-iso-fail"
make_monorepo "$R_ISO_FAIL"
cat > "$R_ISO_FAIL/packages/pkg-a/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("missing_root.zig"),
        .target = b.graph.host,
    });
    const lib = b.addLibrary(.{ .name = "broken", .linkage = .static, .root_module = mod });
    b.installArtifact(lib);
}
ZIG
git_f "$R_ISO_FAIL" add -A && git_f "$R_ISO_FAIL" commit -qm "broken standalone build.zig"
rc_15c=0; out_15c="$(cd "$R_ISO_FAIL" && "$QPK_BIN" publish --check 2>&1)" || rc_15c=$?
if [ "$rc_15c" -ne 0 ] \
   && grep -Fq "isolated standalone 'zig build' failed" <<< "$out_15c" \
   && assert_zero_tags "T15c broken isolated build" "$R_ISO_FAIL"; then
  pass "T15c standalone gate refuses build.zig that fails isolated zig build"
else
  fail "T15c broken isolated build" "rc=$rc_15c out=$out_15c"
fi

R_ISO_OK="$TMP/repo-iso-ok"
make_monorepo "$R_ISO_OK"
cat > "$R_ISO_OK/packages/pkg-a/root.zig" <<'ZIG'
pub fn answer() u32 { return 42; }
ZIG
cat > "$R_ISO_OK/packages/pkg-a/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    const mod = b.createModule(.{
        .root_source_file = b.path("root.zig"),
        .target = b.graph.host,
    });
    const lib = b.addLibrary(.{ .name = "ok_pkg", .linkage = .static, .root_module = mod });
    b.installArtifact(lib);
}
ZIG
cat > "$R_ISO_OK/packages/pkg-a/build.zig.zon" <<'ZON'
.{
    .name = .pkg_a,
    .version = "0.1.0",
    .fingerprint = 0x99d9aa202ce8f2de,
    .minimum_zig_version = "0.17.1",
    .paths = .{ "build.zig", "build.zig.zon", "root.zig" },
    .dependencies = .{},
}
ZON
git_f "$R_ISO_OK" add -A && git_f "$R_ISO_OK" commit -qm "valid standalone build.zig"
rc_15d=0; out_15d="$(cd "$R_ISO_OK" && "$QPK_BIN" publish --check 2>&1)" || rc_15d=$?
if [ "$rc_15d" -eq 0 ] \
   && grep -Fq "ok pkg-a-v0.1.0 (packages/pkg-a)" <<< "$out_15d"; then
  pass "T15d standalone gate accepts valid standalone build.zig + build.zig.zon"
else
  fail "T15d valid standalone build" "rc=$rc_15d out=$out_15d"
fi

# T16 (#1291): packages that need each other are published from one commit, without a lock.
# pkg-a builds with pkg-b, and pkg-b with pkg-c.
R_ONE="$TMP/repo-one-commit"
make_monorepo "$R_ONE"
rm -r "$R_ONE/packages/backends/pkg-b" # It is in packages/ here.
git_f "$R_ONE" remote add origin "https://github.com/quicksilver-ai/quicksilver.git"
# zig_lib <folder> <name> <version> <root.zig> [<dependency> <path in build.zig.zon>]
zig_lib() {
  local dir="$R_ONE/$1" id="${2//-/_}" dep="${5:-}" path="${6:-}" fingerprint import="" entry=""
  mkdir -p "$dir"
  # The upper half of a fingerprint is the checksum of the name.
  fingerprint="$(python3 -c 'import sys, zlib; print(hex(zlib.crc32(sys.argv[1].encode()) << 32 | 0x2ce8f2de))' "$id")"
  printf '%s\n' "$4" > "$dir/root.zig"
  if [ -n "$dep" ]; then
    entry=".${dep//-/_} = .{ .path = \"$path\" },"
    import="mod.addImport(\"$dep\", b.dependency(\"${dep//-/_}\", .{}).module(\"$dep\"));"
  fi
  cat > "$dir/build.zig" <<ZIG
const std = @import("std");
pub fn build(b: *std.Build) void {
    const mod = b.addModule("$2", .{ .root_source_file = b.path("root.zig"), .target = b.graph.host });
    $import
    b.installArtifact(b.addLibrary(.{ .name = "$id", .linkage = .static, .root_module = mod }));
}
ZIG
  cat > "$dir/build.zig.zon" <<ZON
.{
    .name = .$id,
    .version = "$3",
    .fingerprint = $fingerprint,
    .minimum_zig_version = "0.17.1",
    .paths = .{""},
    .dependencies = .{ $entry },
}
ZON
}
# manifest_of <folder> <name> <version> <more package fields> [<dependency> <its folder> <range>]
manifest_of() {
  {
    printf 'package:\n  name: %s\n  version: %s\n  license: Apache-2.0\n%s' "$2" "$3" "$4"
    if [ -n "${5:-}" ]; then
      printf 'libs:\n  %s:\n    source: github\n    repo: quicksilver-ai/quicksilver\n    subdir: %s\n    version: "%s"\n' "$5" "$6" "$7"
    fi
  } > "$R_ONE/$1/quickpack.yaml"
}
A=packages/pkg-a B=packages/pkg-b C=packages/pkg-c D=packages/backends/pkg-d
zig_lib "$C" pkg-c 0.3.1 'pub const number: u32 = 40;'
zig_lib "$B" pkg-b 0.2.0 'pub const number: u32 = @import("pkg-c").number + 1;' pkg-c ../pkg-c
zig_lib "$A" pkg-a 0.1.0 'export fn answer() u32 { return @import("pkg-b").number + 1; }' pkg-b ../pkg-b
cp "$R_ONE/LICENSE" "$R_ONE/$C/LICENSE"
manifest_of "$C" pkg-c 0.3.1 ""
manifest_of "$B" pkg-b 0.2.0 "" pkg-c "$C" "^0.3.0"
manifest_of "$A" pkg-a 0.1.0 "" pkg-b "$B" "^0.2.0"
git_f "$R_ONE" add -A && git_f "$R_ONE" commit -qm "packages that need each other"
# The working folder of a neighbour does not count.
printf 'this is not zig\n' > "$R_ONE/$C/root.zig"
rc_16=0; out_16="$(cd "$R_ONE" && "$QPK_BIN" publish --check 2>&1)" || rc_16=$?
if [ "$rc_16" -eq 0 ] && grep -Fq "3 package manifest(s) valid" <<< "$out_16" && assert_zero_tags "T16a" "$R_ONE"; then
  pass "T16a packages that need each other pass from one commit, without a lock and from its files only"
else
  fail "T16a one commit" "rc=$rc_16 out=$out_16"
fi
# The same broken file in the commit stops the packages that need it: the build really uses it.
git_f "$R_ONE" add -A && git_f "$R_ONE" commit -qm "broken pkg-c"
rc_16=0; out_16="$(cd "$R_ONE" && "$QPK_BIN" publish --check --package pkg-a 2>&1)" || rc_16=$?
if [ "$rc_16" -ne 0 ] && grep -Fq "pkg-a: isolated standalone 'zig build' failed" <<< "$out_16"; then
  pass "T16b the test build compiles the neighbours of the commit"
else
  fail "T16b broken neighbour" "rc=$rc_16 out=$out_16"
fi
git_f "$R_ONE" revert --no-edit HEAD > /dev/null

manifest_of "$B" pkg-b 0.2.0 "" pkg-c "$C" "^0.4.0"
git_f "$R_ONE" add -A && git_f "$R_ONE" commit -qm "range"
expect_validation_refused "T16c a neighbour outside the range is refused, also two levels down" "$R_ONE" "pkg-a: 'pkg-b' needs 'pkg-c' ^0.4.0, but this commit has 0.3.1"

manifest_of "$B" pkg-b 0.2.0 "" pkg-c "$C" "^0.3.0"
manifest_of "$C" pkg-c 0.3.1 $'  publish: false\n'
git_f "$R_ONE" add -A && git_f "$R_ONE" commit -qm "not public"
expect_validation_refused "T16d a neighbour with publish: false is refused" "$R_ONE" "pkg-b: 'pkg-b' needs 'pkg-c', but '$C/quickpack.yaml' has publish: false"

# In a user's project every package lies beside the others, so the path to a neighbour must be ../<its name>.
manifest_of "$C" pkg-c 0.3.1 ""
zig_lib "$D" pkg-d 0.1.0 'pub const number: u32 = @import("pkg-c").number;' pkg-c ../../pkg-c
manifest_of "$D" pkg-d 0.1.0 "" pkg-c "$C" "^0.3.0"
git_f "$R_ONE" add -A && git_f "$R_ONE" commit -qm "another depth"
expect_validation_refused "T16e a path to a neighbour that only works in the repository is refused" "$R_ONE" "write ../pkg-c in build.zig.zon"

# T17 (#1291): a package outside packages/ is published only when --folder names its folder. The root here is a
# package too, and there is no packages/, so its tag has no name in it.
R_DIR="$TMP/repo-folder"
mkdir -p "$R_DIR/src" "$R_DIR/tests/fixture"
printf '%s\n' "$APACHE_TEXT" | tee "$R_DIR/LICENSE" "$R_DIR/src/LICENSE" > "$R_DIR/tests/fixture/LICENSE"
printf 'package:\n  name: whole\n  version: 1.0.0\n  license: Apache-2.0\n' > "$R_DIR/quickpack.yaml"
printf 'package:\n  name: core\n  version: 0.3.0\n  license: Apache-2.0\n' > "$R_DIR/src/quickpack.yaml"
printf 'package:\n  name: stray\n  version: 0.1.0\n  license: Apache-2.0\n' > "$R_DIR/tests/fixture/quickpack.yaml"
git_f "$R_DIR" init -q -b main
git_f "$R_DIR" add -A
git_f "$R_DIR" commit -qm "init"
rc_17=0; out_17="$(cd "$R_DIR" && "$QPK_BIN" publish --check 2>&1)" || rc_17=$?
if [ "$rc_17" -eq 0 ] && grep -Fq "ok v1.0.0 (.)" <<< "$out_17" && grep -Fq "1 package manifest(s) valid" <<< "$out_17"; then
  pass "T17a without --folder, src/ and a fixture are no packages, and the tag of the root stays"
else
  fail "T17a without --folder" "rc=$rc_17 out=$out_17"
fi
rc_17=0; out_17="$(cd "$R_DIR" && "$QPK_BIN" publish --check --folder src 2>&1)" || rc_17=$?
if [ "$rc_17" -eq 0 ] && grep -Fq "ok core-v0.3.0 (src)" <<< "$out_17" && grep -Fq "1 package manifest(s) valid" <<< "$out_17" \
   && assert_zero_tags "T17b" "$R_DIR"; then
  pass "T17b --folder checks the package in that folder, and no other one"
else
  fail "T17b --folder src" "rc=$rc_17 out=$out_17"
fi
# refused_folder <folder> <text> [<argument>...]
refused_folder() {
  local folder="$1" text="$2" rc=0 out
  shift 2
  out="$(cd "$R_DIR" && "$QPK_BIN" publish --apply --tag-only --folder "$folder" "$@" 2>&1)" || rc=$?
  if [ "$rc" -ne 0 ] && grep -Fq -- "$text" <<< "$out" && assert_zero_tags "T17c" "$R_DIR"; then
    pass "T17c --folder $folder $* is refused"
  else
    fail "T17c --folder $folder $*" "rc=$rc out=$out"
  fi
}
ln -s src "$R_DIR/link"
git_f "$R_DIR" add -A && git_f "$R_DIR" commit -qm "link"
mkdir "$R_DIR/new"
cp "$R_DIR/src/quickpack.yaml" "$R_DIR/new/quickpack.yaml"
for folder in ../repo-folder/src "$R_DIR/src" src/../src ./src src/ .; do
  refused_folder "$folder" "must be a folder inside the repository"
done
for folder in tests link new; do refused_folder "$folder" "no quickpack.yaml in folder '$folder' of the commit"; done
refused_folder src "--package" --package core
rc_17=0; out_17="$(cd "$R_DIR" && "$QPK_BIN" publish --apply --tag-only --folder src 2>&1)" || rc_17=$?
if [ "$rc_17" -eq 0 ] && [ "$(git -C "$R_DIR" tag -l)" = "core-v0.3.0" ]; then
  pass "T17d --folder tags only the package in that folder, with its name in the tag"
else
  fail "T17d --folder tag" "rc=$rc_17 tags=$(git -C "$R_DIR" tag -l) out=$out_17"
fi

# T18 (#2090): a package that --package leaves out is not called `publish: false`, an unknown name is named, and
# the push line names the remote of --remote.
R_SEL="$TMP/select"
make_monorepo "$R_SEL"
rc_18=0; out_18="$(cd "$R_SEL" && "$QPK_BIN" publish --check --package pkg-a 2>&1)" || rc_18=$?
if [ "$rc_18" -eq 0 ] && grep -Fq "ok pkg-a-v0.1.0 (packages/pkg-a)" <<< "$out_18" \
   && grep -Fq "skip packages/backends/pkg-b (not selected by --package)" <<< "$out_18" \
   && grep -Fq "skip . (not selected by --package)" <<< "$out_18" \
   && ! grep -Fq "(publish: false)" <<< "$out_18"; then
  pass "T18a --package says why the other packages are skipped"
else
  fail "T18a --package skip reason" "rc=$rc_18 out=$out_18"
fi
rc_18=0; out_18="$(cd "$R_SEL" && "$QPK_BIN" publish --check --package pkg-x 2>&1)" || rc_18=$?
if [ "$rc_18" -ne 0 ] && grep -Fq "qpk publish: --package 'pkg-x' names no package of commit" <<< "$out_18" \
   && grep -Fq "its packages are: demo-root pkg-b pkg-a" <<< "$out_18"; then
  pass "T18b an unknown --package is named, with the packages of the commit"
else
  fail "T18b unknown --package" "rc=$rc_18 out=$out_18"
fi
rc_18=0; out_18="$(cd "$R_SEL" && "$QPK_BIN" publish --apply --tag-only --remote upstream 2>&1)" || rc_18=$?
if [ "$rc_18" -eq 0 ] && grep -Fxq "git push upstream pkg-b-v0.2.0 pkg-a-v0.1.0" <<< "$out_18" \
   && ! grep -Fq "git push origin" <<< "$out_18"; then
  pass "T18c --tag-only --remote prints the push to that remote"
else
  fail "T18c --tag-only --remote" "rc=$rc_18 out=$out_18"
fi

echo "tag-qpk-packages tests: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
