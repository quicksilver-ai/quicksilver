#!/usr/bin/env bash
# Red-first class guard for license-gate rev 3 (#273, D1-D6).
# Tests every hiding vector (E02, E03b, E04, E05, E06, E09-utf16le/be, R03, R04,
# E21, E30, E31, E32, E15, E12, E22, FIFO, W1, W2) in both the published tree and
# dependency slots via `qpk publish --check` and `qpk licenses`, plus D1-D6 scope
# rows (install/adapt/scan no-gate, 3 GiB sparse weights shard, D6(b') .qpk-lock
# mismatch, D4(a) notices drift). One qpk process per check. Local fixtures only.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk=${1:-"$repo_root/zig-out/bin/qpk"}
if [[ ! -x "$qpk" ]]; then
    echo "test-qpk-license-gate: missing executable $qpk" >&2
    exit 1
fi

work=$(mktemp -d)
cleanup() {
    chmod -R u+rwx "$work" 2>/dev/null || true
    rm -rf "$work"
}
trap cleanup EXIT

export QUICKPACK_HOME="$work/qpk-home"
mkdir -p "$QUICKPACK_HOME"
export QPK_DEVICE="apple-m4"
export QUICKSILVER_ENDPOINT="metal"

tree_sha_of() {
    qs_run_python_block python3 - "$1" <<'PY'
import hashlib, os, sys
root = sys.argv[1]
entries = []
for dp, dns, fns in os.walk(root):
    dns.sort(); fns.sort()
    for d in dns:
        p = os.path.join(dp, d)
        entries.append((os.path.relpath(p, root).replace(os.sep, "/"), "D", os.lstat(p).st_mode & 0o7757, p))
    for f in fns:
        p = os.path.join(dp, f)
        entries.append((os.path.relpath(p, root).replace(os.sep, "/"), "F", os.lstat(p).st_mode & 0o7757, p))
entries.sort(key=lambda e: e[0])
h = hashlib.sha256()
for rel, kind, mode, p in entries:
    if kind == "F":
        fh = hashlib.sha256(open(p, "rb").read()).hexdigest()
        h.update(f"F\0{rel}\0{mode:o}\0{fh}\n".encode())
    else:
        h.update(f"D\0{rel}\0{mode:o}\n".encode())
print("sha256-tree-v2:" + h.hexdigest())
PY
}

pass_count=0
fail_count=0

git_fixture() {
    local dir="$1"
    shift
    git -C "$dir" -c commit.gpgsign=false -c tag.gpgsign=false \
        -c user.name=fixture -c user.email=fixture@example.invalid "$@"
}

make_v4_github_lock() {
    qs_run_python_block python3 - "$1" "$2" "$3" "$4" "$5" "$6" <<'PY'
import hashlib, struct, sys
proj, kind, dep, repo, commit, tree_sha = sys.argv[1:7]
h = hashlib.sha256()
for s in ("qpk-base-inputs-v1", "name", dep, "kind", kind, "source", "github", "repo", repo):
    b = s.encode()
    h.update(struct.pack("<Q", len(b)) + b)
base_id = "qpk-base-inputs-v1:" + h.hexdigest()
print(f"""version: 5
sections:
  metal/macos/arm64:
    backend: metal
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages:
      {dep}:
        kind: {kind}
        source: github
        resolved: git+https://github.com/{repo}.git
        base_identity_sha256: "{base_id}"
        commit: {commit}
        install_path: .quickpack/{kind}/{dep}
        prepared_sha256: {tree_sha}
        edges:
          - from: "root:{proj}"
            want: "rev:{commit}"
""", end="")
PY
}

seal_lock() {
    python3 "$repo_root/scripts/ci/seal-fixture-lock.py" "$1"
}

# In two parts, so that qpk does not read the lines of this script as its license.
SPDX="SPDX-License-Identifier"":"

APACHE_TEXT="Apache License
Version 2.0, January 2004
http://www.apache.org/licenses/LICENSE-2.0"

MIT_TEXT="MIT License
Copyright (c) 2026 Fixture Authors
Permission is hereby granted, free of charge, without restriction."

GPL_TEXT="GNU GENERAL PUBLIC LICENSE
Version 3, 29 June 2007"

PIN_SHA="5576a7e4a1b0c6f0d9e8f7a6b5c4d3e2f1a0b9c8"
TREE_SHA_A="sha256-tree-v2:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
TREE_SHA_B="sha256-tree-v2:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

expect_blocked() {
    local id="$1"
    local dir="$2"
    local needle="$3"
    shift 3
    local log="$work/case.log"
    local rc=0
    (
        cd "$dir"
        "$@"
    ) >"$log" 2>&1 || rc=$?
    if [[ "$rc" -eq 0 ]]; then
        echo "FAIL [$id]: expected non-zero (blocked), got 0" >&2
        cat "$log" >&2
        fail_count=$((fail_count + 1))
        return 0
    fi
    if [[ -n "$needle" ]]; then
        if grep -Fq "$needle" "$log"; then
            :
        else
            echo "FAIL [$id]: output missing '$needle' (rc=$rc)" >&2
            cat "$log" >&2
            fail_count=$((fail_count + 1))
            return 0
        fi
    fi
    echo "PASS [$id]"
    pass_count=$((pass_count + 1))
}

expect_pass() {
    local id="$1"
    local dir="$2"
    shift 2
    local log="$work/case.log"
    local rc=0
    (
        cd "$dir"
        "$@"
    ) >"$log" 2>&1 || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        echo "FAIL [$id]: expected exit 0, got $rc" >&2
        cat "$log" >&2
        fail_count=$((fail_count + 1))
        return 0
    fi
    echo "PASS [$id]"
    pass_count=$((pass_count + 1))
}

# Writes a hiding-vector payload into target directory $1.
# $2 is the case id; $3 is the permissive SPDX label ("Apache-2.0" or "MIT").
plant_vector() {
    local dir="$1"
    local vec="$2"
    local perm_spdx="$3"
    case "$vec" in
        E02)
            # Padded past 256 KiB + 4096 bytes so both 4 KiB prefix and 1-chunk readers miss it.
            qs_run_python_block python3 - "$dir/padded.c" <<'PY'
import sys
with open(sys.argv[1], "wb") as f:
    f.write(b"// clean header\n")
    f.write(b"/* " + b"A" * (270 * 1024) + b" */\n")
    f.write(b"// SPDX-License-Identifier" b": GPL-3.0-only\n")
    f.write(b"int hidden(void) { return 0; }\n")
PY
            ;;
        E03b)
            # Identifier straddling a non-final window boundary (`safe_end = 262144`):
            # File is > 256 KiB + STREAM_TAIL_RESERVE (~266 KiB) so window 1 has `eof == false`.
            # `marker_part` ends at byte 262144 (`safe_end`), "-3.0-only\n"
            # follows inside the reserve tail, and 40 KiB of trailing bytes keep `eof == false`.
            qs_run_python_block python3 - "$dir/split_chunk.c" <<'PY'
import sys
marker_part = b"// SPDX-License-Identifier" b": GPL"
pad_len = 256 * 1024 - len(marker_part)
with open(sys.argv[1], "wb") as f:
    f.write(b"x" * pad_len)
    f.write(marker_part)
    f.write(b"-3.0-only\nint split_ok(void) { return 0; }\n")
    f.write(b"/* " + b"y" * (40 * 1024) + b" */\n")
PY
            ;;
        E04)
            cat > "$dir/dual_spdx.c" <<EOF
// ${SPDX} ${perm_spdx}
// ${SPDX} GPL-3.0-only
int dual(void) { return 0; }
EOF
            ;;
        E05)
            cat > "$dir/x.go" <<EOF
// ${SPDX} GPL-3.0-only
package hidden
EOF
            ;;
        E06)
            cat > "$dir/helper" <<EOF
# ${SPDX} GPL-3.0-only
echo hidden
EOF
            ;;
        E09-utf16le)
            qs_run_python_block python3 - "$dir/notice_le.txt" <<'PY'
import sys
text = "// SPDX-License-Identifier" ": GPL-3.0-only\n"
with open(sys.argv[1], "wb") as f:
    f.write(b"\xff\xfe" + text.encode("utf-16-le"))
PY
            ;;
        E09-utf16be)
            qs_run_python_block python3 - "$dir/notice_be.txt" <<'PY'
import sys
text = "// SPDX-License-Identifier" ": GPL-3.0-only\n"
with open(sys.argv[1], "wb") as f:
    f.write(b"\xfe\xff" + text.encode("utf-16-be"))
PY
            ;;
        R03)
            cat > "$dir/LICENSE" <<EOF
${SPDX} ${perm_spdx}

${GPL_TEXT}
EOF
            ;;
        R04)
            qs_run_python_block python3 - "$dir/LICENSE" "$perm_spdx" <<'PY'
import sys
with open(sys.argv[1], "wb") as f:
    if sys.argv[2] == "Apache-2.0":
        f.write(b"Apache License\nVersion 2.0, January 2004\n")
    else:
        f.write(b"MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
    f.write(b"\n" + b"padding line\n" * 6000)
    f.write(b"\nGNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n")
PY
            ;;
        E21)
            local deep="$dir"
            local i=0
            while [[ "$i" -lt 40 ]]; do
                deep="$deep/d"
                i=$((i + 1))
            done
            mkdir -p "$deep"
            printf '// %s GPL-3.0-only\nint deep_fn(void) { return 0; }\n' "$SPDX" > "$deep/deep.c"
            ;;
        E30)
            mkdir -p "$dir/third_party/x"
            printf '%s\n' "$GPL_TEXT" > "$dir/third_party/x/COPYING"
            ;;
        E31)
            mkdir -p "$dir/third_party/x"
            cat > "$dir/third_party/x/LICENSE.txt" <<EOF
${SPDX} ${perm_spdx}

${GPL_TEXT}
EOF
            ;;
        E32)
            mkdir -p "$dir/third_party/crate"
            cat > "$dir/third_party/crate/Cargo.toml" <<'TOML'
[package]
name = "hidden-gpl"
version = "0.1.0"
license = "GPL-3.0"
TOML
            ;;
        E15)
            printf '// %s GPL-3.0-only\n' "$SPDX" > "$dir/real.dat"
            ln -s real.dat "$dir/link.c"
            ;;
        E12)
            printf '// %s GPL-3.0-only\n' "$SPDX" > "$dir/secret.c"
            chmod 000 "$dir/secret.c"
            ;;
        E22)
            mkdir -p "$dir/locked_dir"
            printf '// %s GPL-3.0-only\n' "$SPDX" > "$dir/locked_dir/hidden.c"
            chmod 000 "$dir/locked_dir"
            ;;
        FIFO)
            mkfifo "$dir/trap.fifo"
            ;;
        *)
            echo "unknown vector: $vec" >&2
            exit 2
            ;;
    esac
}

# Create a publishable git repo at $1 with Apache-2.0 root license.
make_pub_tree_repo() {
    local dir="$1"
    mkdir -p "$dir"
    printf '%s\n' "$APACHE_TEXT" > "$dir/LICENSE"
    printf 'pub const ok = 1;\n' > "$dir/lib.zig"
    cat > "$dir/quickpack.yaml" <<'YAML'
package:
  name: pub-app
  version: 1.0.0
  license: Apache-2.0
YAML
}

commit_pub_repo() {
    local dir="$1"
    git_fixture "$dir" init -q -b main
    git_fixture "$dir" add -A
    git_fixture "$dir" commit -qm init
}

# Create a publishable git repo at $1 with a locked MIT dependency in .quickpack/libs/dep
# and matching committed THIRD_PARTY_NOTICES.md + matching .quickpack/.qpk-lock (D6(b') + D4(a)).
# $3 is an optional `licenses:` section, in the form that `qpk` writes (starts with a newline).
make_pub_dep_repo() {
    local dir="$1"
    local vec="$2"
    local policy="${3:-}"
    mkdir -p "$dir/.quickpack/libs/dep"
    printf '%s\n' "$APACHE_TEXT" > "$dir/LICENSE"
    printf 'pub const ok = 1;\n' > "$dir/lib.zig"
    cat > "$dir/quickpack.yaml" <<YAML
package:
  name: pub-dep-app
  version: 1.0.0
  license: Apache-2.0${policy}
libs:
  dep:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "${PIN_SHA}"
YAML
    printf '%s\n' "$MIT_TEXT" > "$dir/.quickpack/libs/dep/LICENSE"
    printf 'pub const dep_ok = 1;\n' > "$dir/.quickpack/libs/dep/dep.zig"
    local dep_sha
    dep_sha=$(tree_sha_of "$dir/.quickpack/libs/dep")
    make_v4_github_lock pub-dep-app libs dep quicksilver-ai/quicksilver "$PIN_SHA" "$dep_sha" > "$dir/quickpack.lock"
    seal_lock "$dir"
    cp "$dir/quickpack.lock" "$dir/.quickpack/.qpk-lock"

    # Generate valid UTF-8 notices and citations BEFORE planting unreadable/symlink/UTF-16 vectors so
    # attribution generation or embedded-NUL scanning never masks gate tests.
    (cd "$dir" && "$qpk" notices --write >/dev/null 2>&1) || true
    (cd "$dir" && "$qpk" citations --write >/dev/null 2>&1) || true
    if [[ -n "$vec" ]]; then
        plant_vector "$dir/.quickpack/libs/dep" "$vec" "MIT"
        case "$vec" in
            E12|E15|E22|FIFO) ;;
            *)
                dep_sha=$(tree_sha_of "$dir/.quickpack/libs/dep")
                make_v4_github_lock pub-dep-app libs dep quicksilver-ai/quicksilver "$PIN_SHA" "$dep_sha" > "$dir/quickpack.lock"
                seal_lock "$dir"
                cp "$dir/quickpack.lock" "$dir/.quickpack/.qpk-lock"
                ;;
        esac
    fi
    # Commit ONLY project files (NOT .quickpack/) to exercise D6(b') worktree store gating.
    git_fixture "$dir" init -q -b main
    printf '.quickpack/\n' > "$dir/.gitignore"
    git_fixture "$dir" add .gitignore quickpack.yaml quickpack.lock LICENSE lib.zig
    if [[ -f "$dir/THIRD_PARTY_NOTICES.md" ]]; then
        git_fixture "$dir" add THIRD_PARTY_NOTICES.md
    fi
    if [[ -f "$dir/CITATIONS.md" ]]; then
        git_fixture "$dir" add CITATIONS.md
    fi
    git_fixture "$dir" commit -qm init
}

# ── 0. Clean twin controls (must PASS both publish --check and licenses) ─────
clean_root="$work/clean-root"
make_pub_tree_repo "$clean_root"
commit_pub_repo "$clean_root"
expect_pass "CLEAN-root-publish" "$clean_root" "$qpk" publish --check
expect_pass "CLEAN-root-licenses" "$clean_root" "$qpk" licenses

clean_dep="$work/clean-dep"
make_pub_dep_repo "$clean_dep" ""
expect_pass "CLEAN-dep-publish" "$clean_dep" "$qpk" publish --check
expect_pass "CLEAN-dep-licenses" "$clean_dep" "$qpk" licenses

# Returns the offending filename needle expected in gate output for vector $1.
vector_needle() {
    case "$1" in
        E02) printf 'padded.c' ;;
        E03b) printf 'split_chunk.c' ;;
        E04) printf 'dual_spdx.c' ;;
        E05) printf 'x.go' ;;
        E06) printf 'helper' ;;
        E09-utf16le) printf 'notice_le.txt' ;;
        E09-utf16be) printf 'notice_be.txt' ;;
        R03) printf 'LICENSE' ;;
        R04) printf 'LICENSE' ;;
        E21) printf 'deep.c' ;;
        E30) printf 'COPYING' ;;
        E31) printf 'LICENSE.txt' ;;
        E32) printf 'Cargo.toml' ;;
        E15) printf 'link.c' ;;
        E12) printf 'secret.c' ;;
        E22) printf 'locked_dir' ;;
        FIFO) printf 'trap.fifo' ;;
        *) printf '' ;;
    esac
}

# ── 1. Red-first table: committed hiding vectors in published tree & dep slot ─
for vec in E02 E03b E04 E05 E06 E09-utf16le E09-utf16be R03 R04 E21 E30 E31 E32 E15; do
    needle=$(vector_needle "$vec")
    rdir="$work/root-$vec"
    make_pub_tree_repo "$rdir"
    if [[ "$vec" == "E03b" ]]; then
        cat >> "$rdir/quickpack.yaml" <<'YAML'
licenses:
  allow_unknown: true
YAML
    fi
    plant_vector "$rdir" "$vec" "Apache-2.0"
    commit_pub_repo "$rdir"
    if [[ "$vec" == "E03b" ]]; then
        # Must detect full `GPL-3.0-only` across the non-final window boundary even under `allow_unknown: true`
        # (kills both truncation-to-GPL and stopping at `safe_end` with SpdxLineTooLong/REFUSED).
        expect_blocked "${vec}-root-publish" "$rdir" "GPL-3.0-only" "$qpk" publish --check
        expect_blocked "${vec}-root-licenses" "$rdir" "GPL-3.0-only" "$qpk" licenses
    else
        expect_blocked "${vec}-root-publish" "$rdir" "$needle" "$qpk" publish --check
        expect_blocked "${vec}-root-licenses" "$rdir" "$needle" "$qpk" licenses
    fi

    ddir="$work/dep-$vec"
    if [[ "$vec" == "E03b" ]]; then
        make_pub_dep_repo "$ddir" "$vec" $'\nlicenses:\n  allow_unknown: true'
        expect_blocked "${vec}-dep-publish" "$ddir" "GPL-3.0-only" "$qpk" publish --check
        expect_blocked "${vec}-dep-licenses" "$ddir" "GPL-3.0-only" "$qpk" licenses
    else
        make_pub_dep_repo "$ddir" "$vec"
        expect_blocked "${vec}-dep-publish" "$ddir" "$needle" "$qpk" publish --check
        expect_blocked "${vec}-dep-licenses" "$ddir" "$needle" "$qpk" licenses
    fi
done

# ── 2. Non-committable FS vectors (E12 mode-000 file, E22 mode-000 dir, FIFO) ─
# In live project tree via `qpk licenses`, and in dep slot via BOTH `publish --check` and `licenses`.
if [[ "$(id -u)" -ne 0 ]]; then
    for vec in E12 E22; do
        needle=$(vector_needle "$vec")
        rdir="$work/live-$vec"
        make_pub_tree_repo "$rdir"
        plant_vector "$rdir" "$vec" "Apache-2.0"
        expect_blocked "${vec}-live-licenses" "$rdir" "$needle" "$qpk" licenses

        ddir="$work/dep-$vec"
        make_pub_dep_repo "$ddir" "$vec"
        expect_blocked "${vec}-dep-publish" "$ddir" "$needle" "$qpk" publish --check
        expect_blocked "${vec}-dep-licenses" "$ddir" "$needle" "$qpk" licenses
    done
fi

rdir_fifo="$work/live-FIFO"
make_pub_tree_repo "$rdir_fifo"
plant_vector "$rdir_fifo" FIFO "Apache-2.0"
expect_blocked "FIFO-live-licenses" "$rdir_fifo" "trap.fifo" "$qpk" licenses

ddir_fifo="$work/dep-FIFO"
make_pub_dep_repo "$ddir_fifo" FIFO
expect_blocked "FIFO-dep-publish" "$ddir_fifo" "trap.fifo" "$qpk" publish --check
expect_blocked "FIFO-dep-licenses" "$ddir_fifo" "trap.fifo" "$qpk" licenses

# ── 3. D4/D5: allow: ["*"] and allow_unknown do NOT waive refusals (E15/E12/FIFO) ─
wild_dir="$work/wild-refusal"
make_pub_dep_repo "$wild_dir" "E15" $'\nlicenses:\n  allow_unknown: true\n  allow:\n    - "*"'
expect_blocked "D4-wild-refusal-publish" "$wild_dir" "link.c" "$qpk" publish --check
expect_blocked "D4-wild-refusal-licenses" "$wild_dir" "link.c" "$qpk" licenses

# ── 4. W1: Dependency's own waive: entry is IGNORED and named in the report ──
w1_dir="$work/case-W1"
make_pub_dep_repo "$w1_dir" ""
printf '// %s GPL-3.0-only\nint w1(void) { return 0; }\n' "$SPDX" > "$w1_dir/.quickpack/libs/dep/gpl_file.c"
w1_sha=$(shasum -a 256 "$w1_dir/.quickpack/libs/dep/gpl_file.c" | awk '{print $1}')
cat > "$w1_dir/.quickpack/libs/dep/quickpack.yaml" <<YAML
package:
  name: dep
  version: 0.1.0
  license: MIT
licenses:
  waive:
    - package: dep
      path: gpl_file.c
      sha256: "${w1_sha}"
      reason: "self-waiver must be ignored"
YAML
w1_dep_sha=$(tree_sha_of "$w1_dir/.quickpack/libs/dep")
make_v4_github_lock pub-dep-app libs dep quicksilver-ai/quicksilver "$PIN_SHA" "$w1_dep_sha" > "$w1_dir/quickpack.lock"
seal_lock "$w1_dir"
cp "$w1_dir/quickpack.lock" "$w1_dir/.quickpack/.qpk-lock"
git_fixture "$w1_dir" add quickpack.lock
git_fixture "$w1_dir" commit -qm "lock W1 dep digest"
expect_blocked "W1-dep-waiver-ignored-publish" "$w1_dir" "ignored" "$qpk" publish --check
expect_blocked "W1-dep-waiver-ignored-licenses" "$w1_dir" "ignored" "$qpk" licenses

# ── 5. W2: Root waiver matching SHA-256 passes & is recorded; mutated file blocks ─
w2_dir="$work/case-W2"
make_pub_tree_repo "$w2_dir"
printf '// %s GPL-3.0-only\nint fixture_str(void) { return 0; }\n' "$SPDX" > "$w2_dir/fixture.c"
w2_sha=$(shasum -a 256 "$w2_dir/fixture.c" | awk '{print $1}')
cat > "$w2_dir/quickpack.yaml" <<YAML
package:
  name: pub-app
  version: 1.0.0
  license: Apache-2.0
licenses:
  waive:
    - package: pub-app
      path: fixture.c
      sha256: "${w2_sha}"
      reason: "test fixture string"
YAML
commit_pub_repo "$w2_dir"
expect_pass "W2-matching-waiver-publish" "$w2_dir" "$qpk" publish --check
expect_pass "W2-matching-waiver-licenses" "$w2_dir" "$qpk" licenses

# Change 1 byte in fixture.c -> SHA-256 no longer matches -> MUST block!
printf '// %s GPL-3.0-only\nint fixture_str(void) { return 1; }\n' "$SPDX" > "$w2_dir/fixture.c"
git_fixture "$w2_dir" add fixture.c
git_fixture "$w2_dir" commit -qm "mutate waived file"
expect_blocked "W2-stale-waiver-publish" "$w2_dir" "fixture.c" "$qpk" publish --check
expect_blocked "W2-stale-waiver-licenses" "$w2_dir" "fixture.c" "$qpk" licenses

# ── 6. Scope rows (D1, D2(a), D3(a), D4(a), D6(b')) ──────────────────────────
# 6a. D1 + D2(a): qpk install of GPL-3.0 dep under deny: [GPL-3.0] -> exit 0,
#     no `license:` in lock, no `.quickpack/THIRD_PARTY_NOTICES.md`.
scope_dir="$work/scope-install-gpl"
mkdir -p "$scope_dir/upstream_gpl"
printf '%s\n' "$GPL_TEXT" > "$scope_dir/upstream_gpl/COPYING"
printf 'pub const x = 1;\n' > "$scope_dir/upstream_gpl/lib.zig"
cat > "$scope_dir/quickpack.yaml" <<'YAML'
package:
  name: scope-app
  version: 1.0.0
  license: Apache-2.0
licenses:
  deny:
    - GPL-3.0
libs:
  gpldep:
    source: path
    path: upstream_gpl
YAML
expect_pass "SCOPE-install-gpl-exit0" "$scope_dir" "$qpk" install --endpoint cpu --no-build
if [[ ! -f "$scope_dir/quickpack.lock" ]]; then
    echo "FAIL [SCOPE-install-no-lock-license]: quickpack.lock missing after install" >&2
    fail_count=$((fail_count + 1))
elif grep -Fq "license:" "$scope_dir/quickpack.lock"; then
    echo "FAIL [SCOPE-install-no-lock-license]: quickpack.lock still wrote license: field" >&2
    cat "$scope_dir/quickpack.lock" >&2
    fail_count=$((fail_count + 1))
else
    echo "PASS [SCOPE-install-no-lock-license]"
    pass_count=$((pass_count + 1))
fi
if [[ ! -f "$scope_dir/quickpack.lock" || ! -d "$scope_dir/.quickpack" ]]; then
    echo "FAIL [SCOPE-install-no-store-notices]: install did not complete (missing lock or .quickpack)" >&2
    fail_count=$((fail_count + 1))
elif [[ -e "$scope_dir/.quickpack/THIRD_PARTY_NOTICES.md" ]]; then
    echo "FAIL [SCOPE-install-no-store-notices]: install wrote .quickpack/THIRD_PARTY_NOTICES.md" >&2
    fail_count=$((fail_count + 1))
else
    echo "PASS [SCOPE-install-no-store-notices]"
    pass_count=$((pass_count + 1))
fi

# 6b. D1: qpk adapt and qpk scan on GPL tree -> exit 0, no license output / no license block.
adapt_log="$work/scope-adapt.log"
adapt_rc=0
(cd "$scope_dir" && "$qpk" adapt upstream_gpl --name gpldep) >"$adapt_log" 2>&1 || adapt_rc=$?
if [[ "$adapt_rc" -ne 0 ]] || grep -Fq "LICENSE BLOCKED" "$adapt_log"; then
    echo "FAIL [SCOPE-adapt-gpl-no-gate]: rc=$adapt_rc" >&2
    cat "$adapt_log" >&2
    fail_count=$((fail_count + 1))
else
    echo "PASS [SCOPE-adapt-gpl-no-gate]"
    pass_count=$((pass_count + 1))
fi

scan_log="$work/scope-scan.log"
scan_rc=0
(cd "$scope_dir" && "$qpk" scan upstream_gpl) >"$scan_log" 2>&1 || scan_rc=$?
if [[ "$scan_rc" -ne 0 ]] || grep -Fq "license-compliance" "$scan_log"; then
    echo "FAIL [SCOPE-scan-gpl-no-gate]: rc=$scan_rc" >&2
    cat "$scan_log" >&2
    fail_count=$((fail_count + 1))
else
    echo "PASS [SCOPE-scan-gpl-no-gate]"
    pass_count=$((pass_count + 1))
fi

# 6c. D1: publish --check on project with GPL dep blocks naming dep + file.
pub_gpl="$work/scope-publish-gpl"
make_pub_dep_repo "$pub_gpl" "E30"
expect_blocked "SCOPE-publish-gpl-names-dep" "$pub_gpl" "dep" "$qpk" publish --check
expect_blocked "SCOPE-publish-gpl-names-file" "$pub_gpl" "COPYING" "$qpk" publish --check

# 6d. D3(a): Weights dep with GPL root LICENSE -> blocked.
w_lic="$work/scope-weights-gpl-license"
mkdir -p "$w_lic/.quickpack/weights/modelw"
printf '%s\n' "$APACHE_TEXT" > "$w_lic/LICENSE"
cat > "$w_lic/quickpack.yaml" <<YAML
package:
  name: weights-app
  version: 1.0.0
  license: Apache-2.0
weights:
  modelw:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "${PIN_SHA}"
YAML
printf '%s\n' "$GPL_TEXT" > "$w_lic/.quickpack/weights/modelw/LICENSE"
printf 'weights-bytes\n' > "$w_lic/.quickpack/weights/modelw/model.safetensors"
make_v4_github_lock weights-app weights modelw quicksilver-ai/quicksilver "$PIN_SHA" "$TREE_SHA_A" > "$w_lic/quickpack.lock"
seal_lock "$w_lic"
cp "$w_lic/quickpack.lock" "$w_lic/.quickpack/.qpk-lock"
(cd "$w_lic" && "$qpk" notices --write >/dev/null 2>&1) || true
(cd "$w_lic" && "$qpk" citations --write >/dev/null 2>&1) || true
git_fixture "$w_lic" init -q -b main
printf '.quickpack/\n' > "$w_lic/.gitignore"
git_fixture "$w_lic" add .gitignore quickpack.yaml quickpack.lock LICENSE
if [[ -f "$w_lic/THIRD_PARTY_NOTICES.md" ]]; then
    git_fixture "$w_lic" add THIRD_PARTY_NOTICES.md
fi
if [[ -f "$w_lic/CITATIONS.md" ]]; then
    git_fixture "$w_lic" add CITATIONS.md
fi
git_fixture "$w_lic" commit -qm init
expect_blocked "SCOPE-weights-gpl-license-publish" "$w_lic" "modelw" "$qpk" publish --check
expect_blocked "SCOPE-weights-gpl-license-licenses" "$w_lic" "modelw" "$qpk" licenses

# 6e. D3(a): Weights dep with GPL SPDX line 3 GiB into a sparse shard -> blocked!
w_sparse="$work/scope-weights-3gib-sparse"
mkdir -p "$w_sparse/.quickpack/weights/sparsew"
printf '%s\n' "$APACHE_TEXT" > "$w_sparse/LICENSE"
cat > "$w_sparse/quickpack.yaml" <<YAML
package:
  name: sparse-app
  version: 1.0.0
  license: Apache-2.0
weights:
  sparsew:
    source: github
    repo: quicksilver-ai/quicksilver
    rev: "${PIN_SHA}"
YAML
printf '%s\n' "$MIT_TEXT" > "$w_sparse/.quickpack/weights/sparsew/LICENSE"
qs_run_python_block python3 - "$w_sparse/.quickpack/weights/sparsew/shard-00001.safetensors" <<'PY'
import sys
with open(sys.argv[1], "wb") as f:
    f.seek(3 * 1024 * 1024 * 1024)
    f.write(b"// SPDX-License-Identifier" b": GPL-3.0-only\n")
PY
make_v4_github_lock sparse-app weights sparsew quicksilver-ai/quicksilver "$PIN_SHA" "$TREE_SHA_A" > "$w_sparse/quickpack.lock"
seal_lock "$w_sparse"
cp "$w_sparse/quickpack.lock" "$w_sparse/.quickpack/.qpk-lock"
(cd "$w_sparse" && "$qpk" notices --write >/dev/null 2>&1) || true
(cd "$w_sparse" && "$qpk" citations --write >/dev/null 2>&1) || true
git_fixture "$w_sparse" init -q -b main
printf '.quickpack/\n' > "$w_sparse/.gitignore"
git_fixture "$w_sparse" add .gitignore quickpack.yaml quickpack.lock LICENSE
if [[ -f "$w_sparse/THIRD_PARTY_NOTICES.md" ]]; then
    git_fixture "$w_sparse" add THIRD_PARTY_NOTICES.md
fi
if [[ -f "$w_sparse/CITATIONS.md" ]]; then
    git_fixture "$w_sparse" add CITATIONS.md
fi
git_fixture "$w_sparse" commit -qm init
expect_blocked "SCOPE-weights-3gib-sparse-publish" "$w_sparse" "shard-00001.safetensors" "$qpk" publish --check
expect_blocked "SCOPE-weights-3gib-sparse-licenses" "$w_sparse" "shard-00001.safetensors" "$qpk" licenses

# 6f. D6(b'): Missing dependency slot -> publish --check fails with `run \`qpk install --frozen\``.
miss_slot="$work/scope-missing-slot"
make_pub_dep_repo "$miss_slot" ""
rm -rf "$miss_slot/.quickpack/libs/dep"
expect_blocked "SCOPE-missing-slot-publish" "$miss_slot" "qpk install --frozen" "$qpk" publish --check

# 6g. D6(b'): Stale .quickpack/.qpk-lock (sha256 mismatch vs quickpack.lock) -> fails with `qpk install --frozen`
#     in BOTH `qpk publish --check` and `qpk licenses` (exit 2, never prints `-> OK` on stale bytes).
stale_lock="$work/scope-stale-qpk-lock"
make_pub_dep_repo "$stale_lock" ""
make_v4_github_lock pub-dep-app libs dep quicksilver-ai/quicksilver "$PIN_SHA" "$TREE_SHA_B" > "$stale_lock/.quickpack/.qpk-lock"
expect_blocked "SCOPE-stale-qpk-lock-publish" "$stale_lock" "qpk install --frozen" "$qpk" publish --check
stale_lic_log="$work/stale-licenses.log"
stale_lic_rc=0
(cd "$stale_lock" && "$qpk" licenses) >"$stale_lic_log" 2>&1 || stale_lic_rc=$?
if [[ "$stale_lic_rc" -ne 2 ]] || ! grep -Fq "qpk install --frozen" "$stale_lic_log" || grep -Fq "[libs] dep" "$stale_lic_log"; then
    echo "FAIL [SCOPE-stale-qpk-lock-licenses]: expected exit 2 with qpk install --frozen and no dep OK (rc=$stale_lic_rc)" >&2
    cat "$stale_lic_log" >&2
    fail_count=$((fail_count + 1))
else
    echo "PASS [SCOPE-stale-qpk-lock-licenses]"
    pass_count=$((pass_count + 1))
fi

# 6h. D4(a) + N6 + #2035: Committed THIRD_PARTY_NOTICES.md & CITATIONS.md match -> passes;
#     edit 1 byte -> fails with `qpk notices --write` / `qpk citations --write`;
#     publish --apply auto-refreshes stale working-tree files before requiring commit;
#     leftover stale THIRD_PARTY_NOTICES.md or CITATIONS.md on a 0-dep package -> fails publish --check.
notices_dir="$work/scope-notices"
make_pub_dep_repo "$notices_dir" ""
expect_pass "SCOPE-notices-match-publish" "$notices_dir" "$qpk" publish --check
printf ' ' >> "$notices_dir/THIRD_PARTY_NOTICES.md"
git_fixture "$notices_dir" add THIRD_PARTY_NOTICES.md
git_fixture "$notices_dir" commit -qm "drift 1 byte in notices"
expect_blocked "SCOPE-notices-drift-publish" "$notices_dir" "qpk notices --write" "$qpk" publish --check

# publish --apply refreshes stale working-tree notices and tells the user to commit before tagging.
expect_blocked "SCOPE-notices-apply-refresh" "$notices_dir" "refreshed THIRD_PARTY_NOTICES.md" "$qpk" publish --apply --tag-only
if [ -n "$(git_fixture "$notices_dir" tag -l)" ]; then
    echo "FAIL [SCOPE-notices-apply-refresh-no-tag]: unexpected tag created during refresh" >&2
    fail_count=$((fail_count + 1))
else
    echo "PASS [SCOPE-notices-apply-refresh-no-tag]"
    pass_count=$((pass_count + 1))
fi
if (cd "$notices_dir" && "$qpk" notices) | cmp -s - "$notices_dir/THIRD_PARTY_NOTICES.md"; then
    echo "PASS [SCOPE-notices-apply-refresh-bytes]"
    pass_count=$((pass_count + 1))
else
    echo "FAIL [SCOPE-notices-apply-refresh-bytes]: refreshed THIRD_PARTY_NOTICES.md differs from qpk notices" >&2
    fail_count=$((fail_count + 1))
fi
git_fixture "$notices_dir" add THIRD_PARTY_NOTICES.md
git_fixture "$notices_dir" commit -qm "commit refreshed notices"
expect_pass "SCOPE-notices-after-refresh-publish" "$notices_dir" "$qpk" publish --check

# Drift 1 byte in CITATIONS.md -> publish --check blocks; publish --apply auto-refreshes working tree.
printf ' ' >> "$notices_dir/CITATIONS.md"
git_fixture "$notices_dir" add CITATIONS.md
git_fixture "$notices_dir" commit -qm "drift 1 byte in citations"
expect_blocked "SCOPE-citations-drift-publish" "$notices_dir" "qpk citations --write" "$qpk" publish --check
expect_blocked "SCOPE-citations-apply-refresh" "$notices_dir" "refreshed CITATIONS.md" "$qpk" publish --apply --tag-only
if [ -n "$(git_fixture "$notices_dir" tag -l)" ]; then
    echo "FAIL [SCOPE-citations-apply-refresh-no-tag]: unexpected tag created during refresh" >&2
    fail_count=$((fail_count + 1))
else
    echo "PASS [SCOPE-citations-apply-refresh-no-tag]"
    pass_count=$((pass_count + 1))
fi
if (cd "$notices_dir" && "$qpk" citations) | cmp -s - "$notices_dir/CITATIONS.md"; then
    echo "PASS [SCOPE-citations-apply-refresh-bytes]"
    pass_count=$((pass_count + 1))
else
    echo "FAIL [SCOPE-citations-apply-refresh-bytes]: refreshed CITATIONS.md differs from qpk citations" >&2
    fail_count=$((fail_count + 1))
fi
git_fixture "$notices_dir" add CITATIONS.md
git_fixture "$notices_dir" commit -qm "commit refreshed citations"
expect_pass "SCOPE-citations-after-refresh-publish" "$notices_dir" "$qpk" publish --check

# #2090: a refused publish leaves the attribution files alone, and says which file it could not refresh.
expect_file() {
    local id="$1"
    if cmp -s "$2" "$3"; then
        echo "PASS [$id]"
        pass_count=$((pass_count + 1))
    else
        echo "FAIL [$id]: $3 changed" >&2
        fail_count=$((fail_count + 1))
    fi
}
printf ' ' >> "$notices_dir/THIRD_PARTY_NOTICES.md"
git_fixture "$notices_dir" commit -qam "drift 1 byte in notices again"
cp "$notices_dir/THIRD_PARTY_NOTICES.md" "$work/committed-notices.md"
expect_blocked "SCOPE-refresh-after-preflight" "$notices_dir" "requires --yes" "$qpk" publish --apply </dev/null
expect_file "SCOPE-refresh-after-preflight-bytes" "$work/committed-notices.md" "$notices_dir/THIRD_PARTY_NOTICES.md"

# CITATIONS.md is right at HEAD, but the refresh would write it as well.
cp "$work/committed-notices.md" "$notices_dir/THIRD_PARTY_NOTICES.md"
printf 'my own edit\n' >> "$notices_dir/CITATIONS.md"
cp "$notices_dir/CITATIONS.md" "$work/edited-citations.md"
expect_blocked "SCOPE-refresh-keeps-edit" "$notices_dir" "'CITATIONS.md' has changes that are not committed" "$qpk" publish --apply --tag-only
expect_file "SCOPE-refresh-keeps-edit-bytes" "$work/edited-citations.md" "$notices_dir/CITATIONS.md"
expect_file "SCOPE-refresh-keeps-edit-notices" "$work/committed-notices.md" "$notices_dir/THIRD_PARTY_NOTICES.md"

# The same for a file that git does not have at all: an ignored one, and an untracked one that the settings hide.
for hidden in ignored untracked; do
    hidden_dir="$work/scope-refresh-$hidden"
    make_pub_dep_repo "$hidden_dir" ""
    git_fixture "$hidden_dir" rm -q --cached THIRD_PARTY_NOTICES.md
    if [[ "$hidden" == ignored ]]; then
        printf 'THIRD_PARTY_NOTICES.md\n' >> "$hidden_dir/.gitignore"
    else
        git_fixture "$hidden_dir" config status.showUntrackedFiles no
    fi
    git_fixture "$hidden_dir" commit -qam "notices are not committed"
    printf 'my own notices\n' > "$hidden_dir/THIRD_PARTY_NOTICES.md"
    cp "$hidden_dir/THIRD_PARTY_NOTICES.md" "$work/own-notices.md"
    expect_blocked "SCOPE-refresh-keeps-$hidden" "$hidden_dir" "'THIRD_PARTY_NOTICES.md' has changes that are not committed" "$qpk" publish --apply --tag-only
    expect_file "SCOPE-refresh-keeps-$hidden-bytes" "$work/own-notices.md" "$hidden_dir/THIRD_PARTY_NOTICES.md"
done

# A CITATIONS.md over the limit of 64 MiB cannot be read back, so neither file is written.
cp "$work/committed-notices.md" "$notices_dir/THIRD_PARTY_NOTICES.md"
dd if=/dev/zero of="$notices_dir/CITATIONS.md" bs=1048576 count=65 2>/dev/null
git_fixture "$notices_dir" commit -qam "citations over the limit"
expect_blocked "SCOPE-refresh-names-file" "$notices_dir" "could not refresh 'CITATIONS.md'" "$qpk" publish --apply --tag-only
expect_file "SCOPE-refresh-all-or-nothing" "$work/committed-notices.md" "$notices_dir/THIRD_PARTY_NOTICES.md"

# A dependency's file over the limit of 128 KiB is named with its package.
for big in "CITATION.cff citations" "NOTICE notices" "LICENSE notices"; do
    big_file=${big% *}
    big_cmd=${big#* }
    big_dir="$work/scope-big-$big_file"
    make_pub_dep_repo "$big_dir" ""
    { cat "$big_dir/.quickpack/libs/dep/LICENSE"; dd if=/dev/zero bs=1024 count=129 2>/dev/null | tr '\0' 'x'; } > "$work/big-file"
    cp "$work/big-file" "$big_dir/.quickpack/libs/dep/$big_file"
    big_sha=$(tree_sha_of "$big_dir/.quickpack/libs/dep")
    make_v4_github_lock pub-dep-app libs dep quicksilver-ai/quicksilver "$PIN_SHA" "$big_sha" > "$big_dir/quickpack.lock"
    seal_lock "$big_dir"
    cp "$big_dir/quickpack.lock" "$big_dir/.quickpack/.qpk-lock"
    expect_blocked "SCOPE-big-$big_file" "$big_dir" "'$big_file' of 'dep' is larger than 128 KiB" "$qpk" "$big_cmd"
done

zero_notices="$work/scope-notices-zero-deps"
make_pub_tree_repo "$zero_notices"
printf '# Third-Party Software Notices\n\nStale leftover notice from removed dep.\n' > "$zero_notices/THIRD_PARTY_NOTICES.md"
commit_pub_repo "$zero_notices"
expect_blocked "SCOPE-notices-stale-zero-deps-publish" "$zero_notices" "THIRD_PARTY_NOTICES.md" "$qpk" publish --check

zero_citations="$work/scope-citations-zero-deps"
make_pub_tree_repo "$zero_citations"
printf '# Citations\n\nStale leftover citation from removed dep.\n' > "$zero_citations/CITATIONS.md"
commit_pub_repo "$zero_citations"
expect_blocked "SCOPE-citations-stale-zero-deps-publish" "$zero_citations" "CITATIONS.md" "$qpk" publish --check

# 6i. N5: Empty SPDX value (nothing after `:`) -> recorded as UNKNOWN and blocked.
empty_spdx="$work/scope-empty-spdx"
make_pub_tree_repo "$empty_spdx"
printf '// %s\nint empty_spdx(void) { return 0; }\n' "$SPDX" > "$empty_spdx/empty_spdx.c"
commit_pub_repo "$empty_spdx"
expect_blocked "SCOPE-empty-spdx-publish" "$empty_spdx" "empty_spdx.c" "$qpk" publish --check
expect_blocked "SCOPE-empty-spdx-licenses" "$empty_spdx" "empty_spdx.c" "$qpk" licenses

# 6j. Multi-section lock fail-closed: on a 2-section lock, host-detection failure or no matching
#     section MUST refuse instead of silently falling back to sections[0].
make_two_section_lock() {
    qs_run_python_block python3 - "$1" "$2" "$3" "$4" "$5" "$6" <<'PY'
import hashlib, struct, sys
proj, kind, dep, repo, commit, tree_sha = sys.argv[1:7]
h = hashlib.sha256()
for s in ("qpk-base-inputs-v1", "name", dep, "kind", kind, "source", "github", "repo", repo):
    b = s.encode()
    h.update(struct.pack("<Q", len(b)) + b)
base_id = "qpk-base-inputs-v1:" + h.hexdigest()
print(f"""version: 5
sections:
  cuda/windows/x86_64:
    backend: cuda
    os: windows
    arch: x86_64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages:
      {dep}:
        kind: {kind}
        source: github
        resolved: git+https://github.com/{repo}.git
        base_identity_sha256: "{base_id}"
        commit: {commit}
        install_path: .quickpack/{kind}/{dep}
        prepared_sha256: {tree_sha}
        edges:
          - from: "root:{proj}"
            want: "rev:{commit}"
  rocm/windows/x86_64:
    backend: rocm
    os: windows
    arch: x86_64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages:
      {dep}:
        kind: {kind}
        source: github
        resolved: git+https://github.com/{repo}.git
        base_identity_sha256: "{base_id}"
        commit: {commit}
        install_path: .quickpack/{kind}/{dep}
        prepared_sha256: {tree_sha}
        edges:
          - from: "root:{proj}"
            want: "rev:{commit}"
""", end="")
PY
}

two_sec_nomatch="$work/scope-2sec-nomatch"
make_pub_dep_repo "$two_sec_nomatch" ""
make_two_section_lock pub-dep-app libs dep quicksilver-ai/quicksilver "$PIN_SHA" "$TREE_SHA_A" > "$two_sec_nomatch/quickpack.lock"
cp "$two_sec_nomatch/quickpack.lock" "$two_sec_nomatch/.quickpack/.qpk-lock"
git_fixture "$two_sec_nomatch" add quickpack.lock
git_fixture "$two_sec_nomatch" commit -qm "2-section lock with no matching host section"
expect_blocked "SCOPE-2sec-nomatch-licenses" "$two_sec_nomatch" "no lock section for" "$qpk" licenses
expect_blocked "SCOPE-2sec-nomatch-publish" "$two_sec_nomatch" "no lock section for" "$qpk" publish --check

two_sec_probefail="$work/scope-2sec-probefail"
make_pub_dep_repo "$two_sec_probefail" ""
make_two_section_lock pub-dep-app libs dep quicksilver-ai/quicksilver "$PIN_SHA" "$TREE_SHA_A" > "$two_sec_probefail/quickpack.lock"
cp "$two_sec_probefail/quickpack.lock" "$two_sec_probefail/.quickpack/.qpk-lock"
printf 'not: [valid_yaml\n' > "$two_sec_probefail/quickdevice.yaml"
git_fixture "$two_sec_probefail" add quickpack.lock quickdevice.yaml
git_fixture "$two_sec_probefail" commit -qm "2-section lock with broken quickdevice.yaml host probe"
expect_blocked "SCOPE-2sec-probefail-licenses" "$two_sec_probefail" "InvalidYaml" env -u QPK_DEVICE -u QUICKSILVER_ENDPOINT "$qpk" licenses
expect_blocked "SCOPE-2sec-probefail-publish" "$two_sec_probefail" "InvalidYaml" env -u QPK_DEVICE -u QUICKSILVER_ENDPOINT "$qpk" publish --check

# ── 7. Target-section-only selection (#1026 + #1008 B1 ruling) ───────────────
make_metal_cuda_lock() {
    qs_run_python_block python3 - "$1" "$2" "$3" "$4" "$5" "$6" "$7" <<'PY'
import hashlib, struct, sys
proj, kind, dep, repo, commit, sha_metal, sha_cuda = sys.argv[1:8]
h = hashlib.sha256()
for s in ("qpk-base-inputs-v1", "name", dep, "kind", kind, "source", "github", "repo", repo):
    b = s.encode()
    h.update(struct.pack("<Q", len(b)) + b)
base_id = "qpk-base-inputs-v1:" + h.hexdigest()
print(f"""version: 5
sections:
  metal/macos/arm64:
    backend: metal
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages:
      {dep}:
        kind: {kind}
        source: github
        resolved: git+https://github.com/{repo}.git
        base_identity_sha256: "{base_id}"
        commit: {commit}
        install_path: .quickpack/{kind}/{dep}
        prepared_sha256: {sha_metal}
        edges:
          - from: "root:{proj}"
            want: "rev:{commit}"
  cuda/linux/x86_64:
    backend: cuda
    os: linux
    arch: x86_64
    build_mode: no-build
    resolution: "0000000000000000000000000000000000000000000000000000000000000000"
    packages:
      {dep}:
        kind: {kind}
        source: github
        resolved: git+https://github.com/{repo}.git
        base_identity_sha256: "{base_id}"
        commit: {commit}
        install_path: .quickpack/{kind}/{dep}
        prepared_sha256: {sha_cuda}
        edges:
          - from: "root:{proj}"
            want: "rev:{commit}"
""", end="")
PY
}

# 7a. Metal + CUDA lock with metal installed: publish, licenses, notices, and scan ALL pass
#     on metal/macos/arm64 and report `sections not covered: cuda/linux/x86_64`.
tsec_dir="$work/tsec-metal-cuda"
make_pub_dep_repo "$tsec_dir" ""
tsec_metal_sha=$(tree_sha_of "$tsec_dir/.quickpack/libs/dep")
make_metal_cuda_lock pub-dep-app libs dep quicksilver-ai/quicksilver "$PIN_SHA" "$tsec_metal_sha" "$TREE_SHA_B" > "$tsec_dir/quickpack.lock"
seal_lock "$tsec_dir"
cp "$tsec_dir/quickpack.lock" "$tsec_dir/.quickpack/.qpk-lock"
(cd "$tsec_dir" && "$qpk" notices --write --endpoint metal --device apple-m4 >/dev/null 2>&1)
(cd "$tsec_dir" && "$qpk" citations --write --endpoint metal --device apple-m4 >/dev/null 2>&1)
git_fixture "$tsec_dir" add quickpack.lock THIRD_PARTY_NOTICES.md CITATIONS.md
git_fixture "$tsec_dir" commit -qm "metal+cuda lock with distinct digests"

for sub_cmd in "publish --check" "licenses" "notices" "citations" "scan"; do
    tlog="$work/tsec-4a-${sub_cmd%% *}.log"
    trc=0
    # shellcheck disable=SC2086
    (cd "$tsec_dir" && "$qpk" $sub_cmd --endpoint metal --device apple-m4) >"$tlog" 2>&1 || trc=$?
    if [[ "$trc" -ne 0 ]] || ! grep -Fq "sections not covered: cuda/linux/x86_64" "$tlog"; then
        echo "FAIL [T-SEC-4a-${sub_cmd%% *}]: rc=$trc (expected 0 and uncovered cuda/linux/x86_64)" >&2
        cat "$tlog" >&2
        fail_count=$((fail_count + 1))
    else
        echo "PASS [T-SEC-4a-${sub_cmd%% *}]"
        pass_count=$((pass_count + 1))
    fi
done

# 7b. Missing target section (`--endpoint cpu --device apple-m4`): ALL five commands refuse with NoSectionForBackend.
for sub_cmd in "publish --check" "licenses" "notices" "citations" "scan"; do
    # shellcheck disable=SC2086
    expect_blocked "T-SEC-4b-${sub_cmd%% *}" "$tsec_dir" "no lock section for cpu/macos/arm64" "$qpk" $sub_cmd --endpoint cpu --device apple-m4
done

# 7c. Per-section digest mismatch: store `.qpk-lock` has `dep` at CUDA's digest ($TREE_SHA_B) under
#     `metal/macos/arm64` (and `cuda/linux/x86_64` has $TREE_SHA_B), while `quickpack.lock` expects
#     `$tsec_metal_sha` for `metal/macos/arm64` -> BOTH publish and licenses MUST refuse (no findEntry fallback).
tsec_mismatch="$work/tsec-digest-mismatch"
cp -R "$tsec_dir" "$tsec_mismatch"
make_metal_cuda_lock pub-dep-app libs dep quicksilver-ai/quicksilver "$PIN_SHA" "$TREE_SHA_B" "$TREE_SHA_B" > "$tsec_mismatch/.quickpack/.qpk-lock"
expect_blocked "T-SEC-4c-publish" "$tsec_mismatch" "HashMismatch for section metal/macos/arm64" "$qpk" publish --check --endpoint metal --device apple-m4
expect_blocked "T-SEC-4c-licenses" "$tsec_mismatch" "HashMismatch for section metal/macos/arm64" "$qpk" licenses --endpoint metal --device apple-m4

# 7d. Byte-level tamper of an installed dep while keeping `.quickpack/.qpk-lock` untouched:
#     BOTH `qpk publish --check` and `qpk licenses` MUST re-hash and refuse with HashMismatch.
tamper_dir="$work/tsec-byte-tamper"
make_pub_dep_repo "$tamper_dir" ""
expect_pass "TAMPER-control-publish" "$tamper_dir" "$qpk" publish --check
expect_pass "TAMPER-control-licenses" "$tamper_dir" "$qpk" licenses
printf 'pub const tampered = 2;\n' >> "$tamper_dir/.quickpack/libs/dep/dep.zig"
expect_blocked "TAMPER-publish-hash-mismatch" "$tamper_dir" "HashMismatch" "$qpk" publish --check
expect_blocked "TAMPER-licenses-hash-mismatch" "$tamper_dir" "HashMismatch" "$qpk" licenses

# #2090: after the refresh, the printed `qpk publish` runs as pasted, with the options of the first one.
again_dir="$work/scope-notices-again"
make_pub_dep_repo "$again_dir" ""
printf ' ' >> "$again_dir/THIRD_PARTY_NOTICES.md"
git_fixture "$again_dir" commit -qam "drift 1 byte in notices"
expect_blocked "REMEDY-publish-again-refresh" "$again_dir" "refreshed THIRD_PARTY_NOTICES.md" "$qpk" publish --apply --tag-only
# shellcheck disable=SC2016  # the backquotes are in the printed text
again_cmd=$(sed -n 's/.*and re-run `\(qpk [^`]*\)`$/\1/p' "$work/case.log")
git_fixture "$again_dir" commit -qam "commit refreshed notices"
mkdir -p "$work/again-path"
ln -sf "$qpk" "$work/again-path/qpk"
again_rc=0
(cd "$again_dir" && PATH="$work/again-path:$PATH" GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
    GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid sh -c "$again_cmd") >"$work/case.log" 2>&1 || again_rc=$?
if [[ -z "$again_cmd" || "$again_rc" -ne 0 || -z "$(git_fixture "$again_dir" tag -l)" ]]; then
    echo "FAIL [REMEDY-publish-again]: '$again_cmd' (rc=$again_rc) did not make the local tag" >&2
    cat "$work/case.log" >&2
    fail_count=$((fail_count + 1))
else
    echo "PASS [REMEDY-publish-again]"
    pass_count=$((pass_count + 1))
fi

echo "test-qpk-license-gate: $pass_count passed, $fail_count failed"
if [[ "$fail_count" -ne 0 ]]; then
    exit 1
fi
