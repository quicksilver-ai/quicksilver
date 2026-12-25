#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# End-to-end CLI tests for #1550 Part 1:
#   - `bin:` command linking/unlinking in QPK_INSTALL_DIR / ~/.local/bin
#   - Foreign file / foreign symlink refusal (never overwrite or unlink)
#   - Outside-project auto-user-global install/add/uninstall (zero `.qpk-history` in CWD)
#   - Inside-project `-g` override vs local install
#   - First-party short names + unknown short name table listing
#   - Pre-download Zig version check (`qsrv`) before any network/git access
#   - `qpk --version` commit SHA + Homebrew/script dual-install notice
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk=${1:-$repo_root/zig-out/bin/qpk}
case "$qpk" in
    /*) ;;
    *) qpk="$PWD/$qpk" ;;
esac
if [ ! -x "$qpk" ]; then
    echo "FAIL: qpk binary not found or not executable at $qpk" >&2
    exit 1
fi

work=$(cd "$(mktemp -d)" && pwd -P)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT

pass_count=0
fail_count=0

note_pass() {
    pass_count=$((pass_count + 1))
}

note_fail() {
    echo "FAIL [$1]: $2" >&2
    if [ -f "$work/out.log" ]; then
        sed 's/^/  | /' "$work/out.log" >&2
    fi
    fail_count=$((fail_count + 1))
}

assert_contains() {
    local id=$1
    local needle=$2
    if ! grep -Fq -- "$needle" "$work/out.log"; then
        note_fail "$id" "expected output to contain: $needle"
        return 1
    fi
    return 0
}

assert_not_contains() {
    local id=$1
    local needle=$2
    if grep -Fq -- "$needle" "$work/out.log"; then
        note_fail "$id" "expected output NOT to contain: $needle"
        return 1
    fi
    return 0
}

# Build a small local fixture package that declares `bin:`.
pkg_dir="$work/hello-pkg"
mkdir -p "$pkg_dir/bin"
cat >"$pkg_dir/quickpack.yaml" <<'EOF'
package:
  name: hello-pkg
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  hello-cmd: bin/hello
EOF
cat >"$pkg_dir/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
cat >"$pkg_dir/bin/hello" <<'EOF'
#!/bin/sh
echo "hello-from-qpk-bin"
EOF
chmod 0755 "$pkg_dir/bin/hello"

# 1. qpk --version prints version + commit SHA (and no dual-install notice in clean env)
clean_home="$work/home1"
clean_qpk_home="$work/qpk-home1"
clean_bin="$work/bin1"
mkdir -p "$clean_home" "$clean_qpk_home"
if HOME="$clean_home" QUICKPACK_HOME="$clean_qpk_home" QPK_INSTALL_DIR="$clean_bin" PATH="/usr/bin:/bin" \
    "$qpk" --version >"$work/out.log" 2>&1; then
    if grep -Eq 'qpk [0-9]+\.[0-9]+\.[0-9]+ \([0-9a-f]{7,40}\)' "$work/out.log" \
        && assert_not_contains "version-clean" "both Homebrew qpk"; then
        note_pass
    else
        note_fail "version-sha" "missing commit SHA in qpk --version"
    fi
else
    note_fail "version-sha" "qpk --version exited non-zero"
fi

# 2. Dual-install notice when both Homebrew qpk and script qpk exist
brew_cellar="$work/homebrew/Cellar/qpk/0.7.0/bin"
brew_bin="$work/homebrew/bin"
mkdir -p "$brew_cellar" "$brew_bin" "$clean_bin"
printf '#!/bin/sh\necho brew\n' >"$brew_cellar/qpk"
printf '#!/bin/sh\necho script\n' >"$clean_bin/qpk"
chmod 0755 "$brew_cellar/qpk" "$clean_bin/qpk"
ln -s "$brew_cellar/qpk" "$brew_bin/qpk"
if HOME="$clean_home" QUICKPACK_HOME="$clean_qpk_home" QPK_INSTALL_DIR="$clean_bin" \
    PATH="$brew_bin:$clean_bin:/usr/bin:/bin" "$qpk" --version >"$work/out.log" 2>&1; then
    if assert_contains "dual-install" "both Homebrew qpk" \
        && assert_contains "dual-install" "active on PATH: $brew_bin/qpk" \
        && assert_contains "dual-install" "brew uninstall qpk"; then
        note_pass
    fi
else
    note_fail "dual-install" "qpk --version failed in dual-install check"
fi
rm -f "$clean_bin/qpk"

# 3. Outside-project install defaults to user-global, links bin:, leaves zero CWD artifacts
empty_cwd="$work/empty-cwd"
mkdir -p "$empty_cwd"
u_home="$work/home-user"
u_qpk_home="$work/qpk-home-user"
mkdir -p "$u_home" "$u_qpk_home"
if (cd "$empty_cwd" && HOME="$u_home" QUICKPACK_HOME="$u_qpk_home" QPK_INSTALL_DIR="" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
    if assert_contains "auto-global-install" "no project here: installed for your user"; then
        if [ -e "$empty_cwd/.qpk-history" ] || [ -e "$empty_cwd/quickpack.yaml" ] || [ -e "$empty_cwd/.quickpack" ]; then
            note_fail "auto-global-clean-cwd" "stray project files created in empty CWD"
        elif [ ! -L "$u_home/.local/bin/hello-cmd" ]; then
            note_fail "auto-global-bin-link" "expected symlink at $u_home/.local/bin/hello-cmd"
        elif [ "$("$u_home/.local/bin/hello-cmd")" != "hello-from-qpk-bin" ]; then
            note_fail "auto-global-bin-exec" "linked command produced unexpected output"
        else
            note_pass
        fi
    fi
else
    note_fail "auto-global-install" "qpk install path:... failed outside project"
fi

# 4. Outside-project uninstall removes global package + unlinks bin: + leaves zero CWD artifacts
if (cd "$empty_cwd" && HOME="$u_home" QUICKPACK_HOME="$u_qpk_home" QPK_INSTALL_DIR="" \
    "$qpk" uninstall hello-pkg >"$work/out.log" 2>&1); then
    if assert_contains "auto-global-uninstall" "no project here: removed for your user"; then
        if [ -e "$empty_cwd/.qpk-history" ] || [ -L "$u_home/.local/bin/hello-cmd" ]; then
            note_fail "auto-global-uninstall-clean" "symlink or stray CWD history remained after uninstall"
        else
            note_pass
        fi
    fi
else
    note_fail "auto-global-uninstall" "qpk uninstall hello-pkg failed outside project"
fi

# 5. Foreign regular file in bin dir is refused and preserved untouched
f_bin="$work/foreign-bin"
mkdir -p "$f_bin"
printf 'foreign-user-binary\n' >"$f_bin/hello-cmd"
rc=0
(cd "$empty_cwd" && HOME="$u_home" QUICKPACK_HOME="$u_qpk_home" QPK_INSTALL_DIR="$f_bin" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) || rc=$?
if [ "$rc" -ne 0 ] \
    && assert_contains "foreign-file" "not managed by qpk" \
    && [ "$(cat "$f_bin/hello-cmd")" = "foreign-user-binary" ]; then
    note_pass
else
    note_fail "foreign-file" "expected refusal preserving foreign file (rc=$rc)"
fi

# 6. Foreign symlink in bin dir is refused and preserved untouched
rm -f "$f_bin/hello-cmd"
ln -s "/bin/sh" "$f_bin/hello-cmd"
rc=0
(cd "$empty_cwd" && HOME="$u_home" QUICKPACK_HOME="$u_qpk_home" QPK_INSTALL_DIR="$f_bin" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) || rc=$?
if [ "$rc" -ne 0 ] \
    && assert_contains "foreign-symlink" "points outside qpk store" \
    && [ "$(readlink "$f_bin/hello-cmd")" = "/bin/sh" ]; then
    note_pass
else
    note_fail "foreign-symlink" "expected refusal preserving foreign symlink (rc=$rc)"
fi

# 7. Inside a project: local install does NOT link into user bin; `-g` installs globally & links
proj_dir="$work/my-proj"
proj_bin="$work/proj-bin"
proj_home="$work/proj-home"
proj_qpk_home="$work/proj-qpk-home"
mkdir -p "$proj_dir" "$proj_bin" "$proj_home" "$proj_qpk_home"
cat >"$proj_dir/quickpack.yaml" <<'EOF'
package:
  name: my-proj
  version: 0.1.0
EOF
if (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qpk_home" QPK_INSTALL_DIR="$proj_bin" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
    if [ -L "$proj_bin/hello-cmd" ]; then
        note_fail "inside-project-local" "local project install unexpectedly linked into user bin dir"
    elif [ ! -d "$proj_dir/.quickpack/libs/hello-pkg" ]; then
        note_fail "inside-project-local" "local project install did not populate .quickpack/libs/hello-pkg"
    else
        note_pass
    fi
else
    note_fail "inside-project-local" "local project install failed"
fi

if (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qpk_home" QPK_INSTALL_DIR="$proj_bin" \
    "$qpk" install -g "path:$pkg_dir" >"$work/out.log" 2>&1); then
    if [ ! -L "$proj_bin/hello-cmd" ]; then
        note_fail "inside-project-global" "install -g did not link hello-cmd"
    elif assert_not_contains "inside-project-global" "no project here:"; then
        note_pass
    fi
else
    note_fail "inside-project-global" "install -g failed inside project"
fi

# 8. Unknown short name outside a project lists all available short names
fresh_home="$work/fresh-home"
fresh_qpk_home="$work/fresh-qpk-home"
mkdir -p "$fresh_home" "$fresh_qpk_home"
rc=0
(cd "$empty_cwd" && HOME="$fresh_home" QUICKPACK_HOME="$fresh_qpk_home" \
    "$qpk" install nonexistent-pkg >"$work/out.log" 2>&1) || rc=$?
if [ "$rc" -ne 0 ] \
    && assert_contains "unknown-short-name" "unknown package short name" \
    && assert_contains "unknown-short-name" "qsrv" \
    && assert_contains "unknown-short-name" "quickserve" \
    && assert_contains "unknown-short-name" "quickdevice"; then
    note_pass
else
    note_fail "unknown-short-name" "expected unknown short name listing (rc=$rc)"
fi

# 9. Pre-download Zig check: missing zig fails before any network/git call (git stub never invoked)
no_zig_dir="$work/no-zig-path"
mkdir -p "$no_zig_dir"
git_sentinel="$work/git-was-called"
cat >"$no_zig_dir/git" <<EOF
#!/bin/sh
echo called >"$git_sentinel"
exit 99
EOF
chmod 0755 "$no_zig_dir/git"
rc=0
(cd "$empty_cwd" && HOME="$fresh_home" QUICKPACK_HOME="$fresh_qpk_home" PATH="$no_zig_dir" \
    "$qpk" install qsrv >"$work/out.log" 2>&1) || rc=$?
if [ "$rc" -ne 0 ] \
    && [ ! -e "$git_sentinel" ] \
    && assert_contains "zig-missing" "not found on PATH" \
    && assert_contains "zig-missing" "ziglang.org/download"; then
    note_pass
else
    note_fail "zig-missing" "expected pre-download missing-zig error with zero git calls (rc=$rc)"
fi

# 10. Pre-download Zig check: wrong zig version fails before any network/git call
wrong_zig_dir="$work/wrong-zig-path"
mkdir -p "$wrong_zig_dir"
cat >"$wrong_zig_dir/zig" <<'EOF'
#!/bin/sh
echo "0.14.0"
EOF
cat >"$wrong_zig_dir/git" <<EOF
#!/bin/sh
echo called >"$git_sentinel"
exit 99
EOF
chmod 0755 "$wrong_zig_dir/zig" "$wrong_zig_dir/git"
rc=0
(cd "$empty_cwd" && HOME="$fresh_home" QUICKPACK_HOME="$fresh_qpk_home" PATH="$wrong_zig_dir" \
    "$qpk" install qsrv >"$work/out.log" 2>&1) || rc=$?
if [ "$rc" -ne 0 ] \
    && [ ! -e "$git_sentinel" ] \
    && assert_contains "zig-wrong-ver" "found Zig '0.14.0'" \
    && assert_contains "zig-wrong-ver" "ziglang.org/download"; then
    note_pass
else
    note_fail "zig-wrong-ver" "expected pre-download wrong-zig error with zero git calls (rc=$rc)"
fi

# 11. Warm --frozen install of a Zig-built project dependency succeeds with NO zig on PATH
warm_home="$work/warm-home"
warm_qpk_home="$work/warm-qpk-home"
warm_proj="$work/warm-proj"
warm_dep="$work/warm-zig-dep"
stub_zig_dir="$work/stub-zig-bin"
mkdir -p "$warm_home" "$warm_qpk_home" "$warm_proj" "$warm_dep" "$stub_zig_dir"
cat >"$stub_zig_dir/zig" <<'EOF'
#!/bin/sh
if [ "${1:-}" = "version" ]; then
    echo "0.17.1"
    exit 0
fi
echo "built-ok" > built.txt
EOF
chmod 0755 "$stub_zig_dir/zig"
cat >"$warm_dep/quickpack.yaml" <<'EOF'
package:
  name: warm-zig-dep
  version: 0.1.0
  kind: lib
  license: Apache-2.0
EOF
cat >"$warm_dep/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
cat >"$warm_proj/quickpack.yaml" <<EOF
package:
  name: warm-proj
  version: 0.1.0
libs:
  warm-zig-dep:
    source: path
    path: $warm_dep
    build: zig build
EOF
if (cd "$warm_proj" && HOME="$warm_home" QUICKPACK_HOME="$warm_qpk_home" PATH="$stub_zig_dir:/usr/bin:/bin" \
    "$qpk" approve warm-zig-dep --endpoint cpu >"$work/out.log" 2>&1 \
    && HOME="$warm_home" QUICKPACK_HOME="$warm_qpk_home" PATH="$stub_zig_dir:/usr/bin:/bin" \
    "$qpk" install --allow-builds --endpoint cpu >"$work/out.log" 2>&1); then
    if (cd "$warm_proj" && HOME="$warm_home" QUICKPACK_HOME="$warm_qpk_home" PATH="/usr/bin:/bin" \
        "$qpk" install --frozen --endpoint cpu >"$work/out.log" 2>&1); then
        note_pass
    else
        note_fail "warm-frozen-no-zig" "warm --frozen install failed when zig was absent from PATH"
    fi
else
    note_fail "warm-frozen-no-zig" "initial build setup for warm-frozen test failed"
fi

# 12. Cross-package bin: name clash is refused and first package's symlink stays intact
own_home="$work/own-home"
own_qpk_home="$work/own-qpk-home"
own_bin="$work/own-bin"
pkg_a="$work/pkg-a"
pkg_b="$work/pkg-b"
mkdir -p "$own_home" "$own_qpk_home" "$own_bin" "$pkg_a/bin" "$pkg_b/bin"
cat >"$pkg_a/quickpack.yaml" <<'EOF'
package:
  name: pkg-a
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  shared-cmd: bin/a
  drop-cmd: bin/drop
EOF
cat >"$pkg_a/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
printf '#!/bin/sh\necho from-a\n' >"$pkg_a/bin/a"
printf '#!/bin/sh\necho from-drop\n' >"$pkg_a/bin/drop"
chmod 0755 "$pkg_a/bin/a" "$pkg_a/bin/drop"

cat >"$pkg_b/quickpack.yaml" <<'EOF'
package:
  name: pkg-b
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  shared-cmd: bin/b
EOF
cat >"$pkg_b/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
printf '#!/bin/sh\necho from-b\n' >"$pkg_b/bin/b"
chmod 0755 "$pkg_b/bin/b"

if (cd "$empty_cwd" && HOME="$own_home" QUICKPACK_HOME="$own_qpk_home" QPK_INSTALL_DIR="$own_bin" \
    "$qpk" install "path:$pkg_a" >"$work/out.log" 2>&1); then
    rc=0
    (cd "$empty_cwd" && HOME="$own_home" QUICKPACK_HOME="$own_qpk_home" QPK_INSTALL_DIR="$own_bin" \
        "$qpk" install "path:$pkg_b" >"$work/out.log" 2>&1) || rc=$?
    if [ "$rc" -ne 0 ] \
        && assert_contains "bin-owner-clash" "already owned by package 'pkg-a'" \
        && [ "$("$own_bin/shared-cmd")" = "from-a" ]; then
        note_pass
    else
        note_fail "bin-owner-clash" "expected pkg-b clash refusal preserving pkg-a link (rc=$rc)"
    fi
else
    note_fail "bin-owner-clash" "failed to install pkg-a"
fi

# 13. User's own manual symlink into the store survives reinstall and uninstall,
#     and upgrading pkg-a to drop `drop-cmd` removes ONLY `drop-cmd`
ln -s "$own_qpk_home/global/.quickpack/libs/pkg-a/bin/a" "$own_bin/user-manual-alias"
cat >"$pkg_a/quickpack.yaml" <<'EOF'
package:
  name: pkg-a
  version: 0.2.0
  kind: lib
  license: Apache-2.0
bin:
  shared-cmd: bin/a
EOF
if (cd "$empty_cwd" && HOME="$own_home" QUICKPACK_HOME="$own_qpk_home" QPK_INSTALL_DIR="$own_bin" \
    "$qpk" install "path:$pkg_a" >"$work/out.log" 2>&1); then
    if [ -L "$own_bin/drop-cmd" ]; then
        note_fail "upgrade-drops-cmd" "dropped command drop-cmd was not removed on upgrade"
    elif [ ! -L "$own_bin/shared-cmd" ] || [ ! -L "$own_bin/user-manual-alias" ]; then
        note_fail "upgrade-preserves-user-alias" "shared-cmd or user-manual-alias disappeared on upgrade"
    else
        if (cd "$empty_cwd" && HOME="$own_home" QUICKPACK_HOME="$own_qpk_home" QPK_INSTALL_DIR="$own_bin" \
            "$qpk" uninstall pkg-a >"$work/out.log" 2>&1); then
            if [ -L "$own_bin/shared-cmd" ]; then
                note_fail "uninstall-removes-owned" "shared-cmd remained after uninstall"
            elif [ ! -L "$own_bin/user-manual-alias" ]; then
                note_fail "uninstall-preserves-user-alias" "user's own symlink into store was deleted on uninstall"
            else
                note_pass
            fi
        else
            note_fail "uninstall-pkg-a" "failed to uninstall pkg-a"
        fi
    fi
else
    note_fail "upgrade-pkg-a" "failed to upgrade pkg-a"
fi

# 14. Relative QPK_INSTALL_DIR is rejected with clear message naming QPK_INSTALL_DIR and the path
rc=0
(cd "$empty_cwd" && HOME="$own_home" QUICKPACK_HOME="$own_qpk_home" QPK_INSTALL_DIR="rel/bin" \
    "$qpk" install "path:$pkg_a" >"$work/out.log" 2>&1) || rc=$?
if [ "$rc" -ne 0 ] \
    && assert_contains "rel-install-dir" "QPK_INSTALL_DIR must be an absolute path" \
    && assert_contains "rel-install-dir" "rel/bin"; then
    note_pass
else
    note_fail "rel-install-dir" "expected refusal naming QPK_INSTALL_DIR and rel/bin (rc=$rc)"
fi

# 15. Relative file: spec outside a project resolves against caller CWD before user-global switch
rel_cwd="$work/rel-file-cwd"
rel_home="$work/rel-file-home"
rel_qpk_home="$work/rel-file-qpk-home"
rel_bin="$work/rel-file-bin"
mkdir -p "$rel_cwd" "$rel_home" "$rel_qpk_home" "$rel_bin"
if (cd "$rel_cwd" && HOME="$rel_home" QUICKPACK_HOME="$rel_qpk_home" QPK_INSTALL_DIR="$rel_bin" \
    "$qpk" install "file:../hello-pkg" >"$work/out.log" 2>&1); then
    if [ -L "$rel_bin/hello-cmd" ] && [ "$("$rel_bin/hello-cmd")" = "hello-from-qpk-bin" ]; then
        note_pass
    else
        note_fail "rel-file-spec" "relative file:../hello-pkg did not link hello-cmd"
    fi
else
    note_fail "rel-file-spec" "relative file:../hello-pkg failed outside project"
fi

# 16. Automatic PATH setup when qpk links commands into ~/.local/bin not on PATH:
#     writes env/env.fish, updates ~/.zshenv & ~/.profile idempotently, preserves pre-existing env,
#     and honors --no-modify-path and QPK_NO_MODIFY_PATH=1.
# shellcheck disable=SC2016  # qpk writes $HOME itself into the profile
env_line='. "$HOME/.local/bin/env"'
path_home="$work/path-zsh-home"
path_qpk_home="$work/path-zsh-qpk-home"
mkdir -p "$path_home" "$path_qpk_home"
if (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
    HOME="$path_home" QUICKPACK_HOME="$path_qpk_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
    if [ -f "$path_home/.local/bin/env" ] \
        && [ -f "$path_home/.local/bin/env.fish" ] \
        && [ "$(grep -Fxc "$env_line" "$path_home/.zshenv")" = "1" ] \
        && assert_contains "path-setup-zsh" "updated shell profile: $path_home/.zshenv" \
        && assert_contains "path-setup-zsh" "$env_line"; then
        # Second run is idempotent (still 1 line, no duplicate) and preserves existing env file
        printf '# custom uv env\n' >"$path_home/.local/bin/env"
        if (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
            HOME="$path_home" QUICKPACK_HOME="$path_qpk_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
            "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
            if [ "$(grep -Fxc "$env_line" "$path_home/.zshenv")" = "1" ] \
                && [ "$(cat "$path_home/.local/bin/env")" = "# custom uv env" ]; then
                note_pass
            else
                note_fail "path-setup-idempotent" "second run duplicated profile line or overwrote existing env"
            fi
        else
            note_fail "path-setup-idempotent" "second install failed"
        fi
    else
        note_fail "path-setup-zsh" "expected env, env.fish, and single .zshenv line"
    fi
else
    note_fail "path-setup-zsh" "install failed during PATH setup check"
fi

# 16b. --no-modify-path and QPK_NO_MODIFY_PATH=1 leave shell profiles untouched
nomod_home1="$work/nomod-home1"
nomod_qh1="$work/nomod-qh1"
nomod_home2="$work/nomod-home2"
nomod_qh2="$work/nomod-qh2"
mkdir -p "$nomod_home1" "$nomod_qh1" "$nomod_home2" "$nomod_qh2"
if (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR \
    HOME="$nomod_home1" QUICKPACK_HOME="$nomod_qh1" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    "$qpk" install --no-modify-path "path:$pkg_dir" >"$work/out.log" 2>&1) \
    && [ ! -e "$nomod_home1/.zshenv" ] \
    && (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u ZDOTDIR \
    HOME="$nomod_home2" QUICKPACK_HOME="$nomod_qh2" SHELL="/bin/bash" PATH="/usr/bin:/bin" \
    QPK_NO_MODIFY_PATH=1 "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) \
    && [ ! -e "$nomod_home2/.profile" ]; then
    note_pass
else
    note_fail "path-no-modify" "--no-modify-path or QPK_NO_MODIFY_PATH=1 unexpectedly wrote shell profile"
fi

# 17. Zig installed in ~/.local/bin (not on PATH) is found by pre-download check AND child build
fb_home="$work/fb-zig-home"
fb_qh="$work/fb-zig-qh"
fb_proj="$work/fb-zig-proj"
mkdir -p "$fb_home/.local/bin" "$fb_qh" "$fb_proj"
cp "$stub_zig_dir/zig" "$fb_home/.local/bin/zig"
chmod 0755 "$fb_home/.local/bin/zig"
cat >"$fb_proj/quickpack.yaml" <<EOF
package:
  name: fb-zig-proj
  version: 0.1.0
libs:
  warm-zig-dep:
    source: path
    path: $warm_dep
    build: zig build
EOF
if (cd "$fb_proj" && env -u QPK_INSTALL_DIR HOME="$fb_home" QUICKPACK_HOME="$fb_qh" PATH="/usr/bin:/bin" \
    "$qpk" approve warm-zig-dep --endpoint cpu >"$work/out.log" 2>&1 \
    && env -u QPK_INSTALL_DIR HOME="$fb_home" QUICKPACK_HOME="$fb_qh" PATH="/usr/bin:/bin" \
    "$qpk" install --allow-builds --endpoint cpu >"$work/out.log" 2>&1); then
    note_pass
else
    note_fail "zig-fallback-local-bin" "zig in ~/.local/bin (off PATH) was not found during preflight/build"
fi

echo "test-qpk-bin-and-user-install: $pass_count passed, $fail_count failed"
[ "$fail_count" -eq 0 ]
