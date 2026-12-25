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
        && [ "$("$own_bin/shared-cmd")" = "from-a" ] \
        && ! grep -q 'pkg-b' "$own_qpk_home/global/quickpack.yaml" \
        && ! grep -q 'pkg-b' "$own_qpk_home/global/quickpack.lock" \
        && [ ! -e "$own_qpk_home/global/.quickpack/libs/pkg-b" ]; then
        note_pass
    else
        note_fail "bin-owner-clash" "expected pkg-b clash refusal before publish preserving pkg-a link (rc=$rc)"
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
# shellcheck disable=SC2016  # qpk writes $HOME itself into the fish conf.d snippet
fish_env_line='source "$HOME/.local/bin/env.fish"'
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

# 18. fish without ~/.config/fish/conf.d creates conf.d/qpk.fish cleanly (matching install-qpk.sh)
fish_home="$work/fish-no-confd-home"
fish_qh="$work/fish-no-confd-qh"
mkdir -p "$fish_home" "$fish_qh"
if (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
    HOME="$fish_home" QUICKPACK_HOME="$fish_qh" SHELL="/usr/bin/fish" PATH="/usr/bin:/bin" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) \
    && [ -f "$fish_home/.config/fish/conf.d/qpk.fish" ] \
    && [ "$(cat "$fish_home/.config/fish/conf.d/qpk.fish")" = "$fish_env_line" ] \
    && [ -f "$fish_qh/global/quickpack.yaml" ]; then
    note_pass
else
    note_fail "fish-missing-confd" "fish without ~/.config/fish/conf.d failed or did not create qpk.fish"
fi

# 19. zsh with missing ZDOTDIR creates parent dir and .zshenv; read-only parent skips with note
#     while still committing quickpack.yaml + quickpack.lock + bin links
zdot_home="$work/zdot-missing-home"
zdot_dir="$work/zdot-missing-cfg/nested"
zdot_qh="$work/zdot-missing-qh"
mkdir -p "$zdot_home" "$zdot_qh"
if (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u XDG_CONFIG_HOME \
    HOME="$zdot_home" QUICKPACK_HOME="$zdot_qh" ZDOTDIR="$zdot_dir" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) \
    && [ -f "$zdot_dir/.zshenv" ] \
    && [ "$(cat "$zdot_dir/.zshenv")" = "$env_line" ]; then
    ro_parent="$work/zdot-ro-parent"
    ro_home="$work/zdot-ro-home"
    ro_qh="$work/zdot-ro-qh"
    mkdir -p "$ro_parent" "$ro_home" "$ro_qh"
    chmod 555 "$ro_parent"
    ro_rc=0
    (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u XDG_CONFIG_HOME \
        HOME="$ro_home" QUICKPACK_HOME="$ro_qh" ZDOTDIR="$ro_parent/sub" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
        "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) || ro_rc=$?
    chmod 755 "$ro_parent"
    if [ "$ro_rc" -eq 0 ] \
        && assert_contains "zdot-ro" "skipped read-only shell profile" \
        && [ -f "$ro_qh/global/quickpack.yaml" ] \
        && [ -L "$ro_home/.local/bin/hello-cmd" ]; then
        note_pass
    else
        note_fail "zdot-ro" "read-only ZDOTDIR parent failed install or skipped manifest commit (rc=$ro_rc)"
    fi
else
    note_fail "zdot-missing" "zsh with missing ZDOTDIR failed to create $zdot_dir/.zshenv"
fi

# 20. Byte-identical parity between scripts/install-qpk.sh and qpk for env, env.fish, and
#     shell start-file lines across zsh, bash, fish, and sh (default ~/.local/bin).
parity_root="$work/parity"
mkdir -p "$parity_root"
parity_ok=1
for spec in "zsh:/bin/zsh:.zshenv" "bash:/bin/bash:.profile" "fish:/usr/bin/fish:.config/fish/conf.d/qpk.fish" "sh:/bin/sh:.profile"; do
    sname="${spec%%:*}"
    rest="${spec#*:}"
    spath="${rest%%:*}"
    rcrel="${rest#*:}"
    shared_home="$parity_root/shared-$sname-home"
    ref_dir="$parity_root/ref-$sname"
    qkh="$parity_root/qpk-$sname-qh"
    rm -rf "$shared_home" "$ref_dir" "$qkh"
    mkdir -p "$shared_home" "$ref_dir" "$qkh"
    if ! qs_run_python_block python3 - "$repo_root/scripts/install-qpk.sh" "$shared_home" "$spath" <<'PY'
import errno, os, re, secrets, sys
from pathlib import Path

inst_src = Path(sys.argv[1]).read_text(encoding="utf-8")
home_dir = Path(sys.argv[2]).resolve()
shell_path = sys.argv[3]
m = re.search(r"exec python3 -I - \"\$@\" <<'PY'\n(.*)\nPY\n?$", inst_src, re.S)
assert m, "could not extract python body from install-qpk.sh"
py_body = m.group(1)
end_idx = py_body.index("\ndef check_homebrew_conflict")
start_idx = py_body.index("def write_text_atomic_if_changed")
helpers_src = py_body[start_idx:end_idx]

d = (home_dir / ".local" / "bin").resolve()
d.mkdir(parents=True, exist_ok=True)
ns = {
    "errno": errno,
    "os": os,
    "secrets": secrets,
    "Path": Path,
    "dest": d,
    "modify_path": True,
    "sync_fd": lambda fd: None,
    "fsync_path": lambda p, is_dir=False: None,
}
os.environ["HOME"] = str(home_dir)
os.environ["SHELL"] = shell_path
os.environ["PATH"] = "/usr/bin:/bin"
for k in ("QPK_INSTALL_DIR", "ZDOTDIR", "XDG_CONFIG_HOME", "QPK_NO_MODIFY_PATH"):
    os.environ.pop(k, None)
exec(helpers_src, ns)
ns["write_env_files"]()
ns["configure_shell_path"]()
PY
    then
        parity_ok=0
        break
    fi
    cp "$shared_home/.local/bin/env" "$ref_dir/env"
    cp "$shared_home/.local/bin/env.fish" "$ref_dir/env.fish"
    cp "$shared_home/$rcrel" "$ref_dir/rc"
    rm -rf "$shared_home"
    mkdir -p "$shared_home"
    if ! (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
        HOME="$shared_home" QUICKPACK_HOME="$qkh" SHELL="$spath" PATH="/usr/bin:/bin" \
        "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
        parity_ok=0
        break
    fi
    if ! cmp -s "$ref_dir/env" "$shared_home/.local/bin/env" \
        || ! cmp -s "$ref_dir/env.fish" "$shared_home/.local/bin/env.fish" \
        || ! cmp -s "$ref_dir/rc" "$shared_home/$rcrel"; then
        parity_ok=0
        break
    fi
done
if [ "$parity_ok" -eq 1 ]; then
    note_pass
else
    note_fail "env-rc-parity" "qpk and install-qpk.sh env/env.fish/start-file outputs differed"
fi

# 21. Pre-publish bin validation: ForeignCommandExists and missing bin: targets fail BEFORE
#     publishing into .quickpack/, quickpack.lock, or quickpack.yaml, leaving nothing half done.
clash_home="$work/clash-consist-home"
clash_qh="$work/clash-consist-qh"
clash_bin="$work/clash-consist-bin"
mkdir -p "$clash_home" "$clash_qh" "$clash_bin"
printf '#!/bin/sh\necho user-owned\n' >"$clash_bin/hello-cmd"
chmod 0755 "$clash_bin/hello-cmd"
clash_rc=0
(cd "$empty_cwd" && HOME="$clash_home" QUICKPACK_HOME="$clash_qh" QPK_INSTALL_DIR="$clash_bin" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) || clash_rc=$?
missing_bin_pkg="$work/missing-bin-pkg"
mkdir -p "$missing_bin_pkg"
cat >"$missing_bin_pkg/quickpack.yaml" <<'EOF'
package:
  name: missing-bin-pkg
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  ghost-cmd: bin/does-not-exist
EOF
cat >"$missing_bin_pkg/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
miss_home="$work/miss-bin-home"
miss_qh="$work/miss-bin-qh"
miss_bin="$work/miss-bin-dir"
mkdir -p "$miss_home" "$miss_qh" "$miss_bin"
miss_rc=0
(cd "$empty_cwd" && HOME="$miss_home" QUICKPACK_HOME="$miss_qh" QPK_INSTALL_DIR="$miss_bin" \
    "$qpk" install "path:$missing_bin_pkg" >"$work/out.log" 2>&1) || miss_rc=$?
if [ "$clash_rc" -ne 0 ] \
    && ! grep -q 'hello-pkg' "$clash_qh/global/quickpack.yaml" 2>/dev/null \
    && [ ! -e "$clash_qh/global/quickpack.lock" ] \
    && [ ! -e "$clash_qh/global/.quickpack/libs/hello-pkg" ] \
    && [ "$("$clash_bin/hello-cmd")" = "user-owned" ] \
    && [ "$miss_rc" -ne 0 ] \
    && ! grep -q 'missing-bin-pkg' "$miss_qh/global/quickpack.yaml" 2>/dev/null \
    && [ ! -e "$miss_qh/global/quickpack.lock" ] \
    && [ ! -e "$miss_qh/global/.quickpack/libs/missing-bin-pkg" ]; then
    note_pass
else
    note_fail "prepublish-bin-validation" "refused command name or missing bin target published half-done state (clash_rc=$clash_rc miss_rc=$miss_rc)"
fi

# 22. `qpk add` in user install does not attempt to link build-produced bin: targets
#     before `qpk install --allow-builds` builds them.
build_bin_pkg="$work/build-bin-pkg"
mkdir -p "$build_bin_pkg"
cat >"$build_bin_pkg/quickpack.yaml" <<'EOF'
package:
  name: build-bin-pkg
  version: 0.1.0
  kind: lib
  license: Apache-2.0
entrypoints:
  default:
    library: built/demo-cli
    symbol: demo_entry
    build: mkdir -p built && printf '#!/bin/sh\necho built-bin-ok\n' > built/demo-cli && chmod 0755 built/demo-cli
bin:
  demo-cli: built/demo-cli
EOF
cat >"$build_bin_pkg/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
add_home="$work/add-build-bin-home"
add_qh="$work/add-build-bin-qh"
add_bin="$work/add-build-bin-dir"
mkdir -p "$add_home" "$add_qh" "$add_bin"
if (cd "$empty_cwd" && HOME="$add_home" QUICKPACK_HOME="$add_qh" QPK_INSTALL_DIR="$add_bin" \
    "$qpk" add "path:$build_bin_pkg" >"$work/out.log" 2>&1) \
    && [ ! -e "$add_bin/demo-cli" ] \
    && (cd "$empty_cwd" && HOME="$add_home" QUICKPACK_HOME="$add_qh" QPK_INSTALL_DIR="$add_bin" \
        "$qpk" approve -g build-bin-pkg >"$work/out.log" 2>&1) \
    && (cd "$empty_cwd" && HOME="$add_home" QUICKPACK_HOME="$add_qh" QPK_INSTALL_DIR="$add_bin" \
        "$qpk" install -g --allow-builds >"$work/out.log" 2>&1) \
    && [ -L "$add_bin/demo-cli" ] \
    && [ "$("$add_bin/demo-cli")" = "built-bin-ok" ]; then
    note_pass
else
    note_fail "add-skips-unbuilt-bin" "qpk add failed on unbuilt bin: target or subsequent qpk install failed to link it"
fi

# 23. `qpk update -g` syncs bin: links (links added command, removes dropped command from bin dir and ledger).
upd_pkg="$work/upd-bin-pkg"
mkdir -p "$upd_pkg/bin"
cat >"$upd_pkg/quickpack.yaml" <<'EOF'
package:
  name: upd-bin-pkg
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  upd-a: bin/a
EOF
cat >"$upd_pkg/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
printf '#!/bin/sh\necho from-upd-a\n' >"$upd_pkg/bin/a"
printf '#!/bin/sh\necho from-upd-b\n' >"$upd_pkg/bin/b"
chmod 0755 "$upd_pkg/bin/a" "$upd_pkg/bin/b"
upd_home="$work/upd-bin-home"
upd_qh="$work/upd-bin-qh"
upd_bin="$work/upd-bin-dir"
mkdir -p "$upd_home" "$upd_qh" "$upd_bin"
if (cd "$empty_cwd" && HOME="$upd_home" QUICKPACK_HOME="$upd_qh" QPK_INSTALL_DIR="$upd_bin" \
    "$qpk" install "path:$upd_pkg" >"$work/out.log" 2>&1) \
    && [ -L "$upd_bin/upd-a" ] \
    && [ "$("$upd_bin/upd-a")" = "from-upd-a" ]; then
    cat >"$upd_pkg/quickpack.yaml" <<'EOF'
package:
  name: upd-bin-pkg
  version: 0.2.0
  kind: lib
  license: Apache-2.0
bin:
  upd-b: bin/b
EOF
    if (cd "$empty_cwd" && HOME="$upd_home" QUICKPACK_HOME="$upd_qh" QPK_INSTALL_DIR="$upd_bin" \
        "$qpk" update -g upd-bin-pkg >"$work/out.log" 2>&1) \
        && [ -L "$upd_bin/upd-b" ] \
        && [ "$("$upd_bin/upd-b")" = "from-upd-b" ] \
        && [ ! -e "$upd_bin/upd-a" ] && [ ! -L "$upd_bin/upd-a" ] \
        && ! grep -q 'upd-a' "$upd_qh/global/.qpk-bin-links.tsv" \
        && grep -q 'upd-b' "$upd_qh/global/.qpk-bin-links.tsv"; then
        note_pass
    else
        note_fail "update-syncs-bins" "qpk update -g did not link upd-b or remove upd-a from bin dir and ledger"
    fi
else
    note_fail "update-syncs-bins-setup" "initial install of upd-bin-pkg v1 failed"
fi

# 24. #1624: `qpk update -g` on a package whose `bin:` target is a build output must build
#     the updated version before checking/linking commands (never fail with BinTargetNotFound
#     or link an unbuilt version).
upd_built_pkg="$work/upd-built-pkg"
mkdir -p "$upd_built_pkg"
cat >"$upd_built_pkg/quickpack.yaml" <<'EOF'
package:
  name: upd-built-pkg
  version: 0.1.0
  kind: lib
  license: Apache-2.0
entrypoints:
  default:
    library: built/demo-cli
    symbol: demo_entry
    build: sh build.sh
bin:
  demo-cli: built/demo-cli
EOF
cat >"$upd_built_pkg/build.sh" <<'EOF'
#!/bin/sh
set -eu
mkdir -p built
ver=$(cat version.txt)
printf '#!/bin/sh\necho "built-%s"\n' "$ver" > built/demo-cli
chmod 0755 built/demo-cli
EOF
chmod 0755 "$upd_built_pkg/build.sh"
printf 'v1\n' >"$upd_built_pkg/version.txt"
cat >"$upd_built_pkg/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
ub_home="$work/upd-built-home"
ub_qh="$work/upd-built-qh"
ub_bin="$work/upd-built-dir"
mkdir -p "$ub_home" "$ub_qh" "$ub_bin"
if (cd "$empty_cwd" && HOME="$ub_home" QUICKPACK_HOME="$ub_qh" QPK_INSTALL_DIR="$ub_bin" \
    "$qpk" add "path:$upd_built_pkg" >"$work/out.log" 2>&1) \
    && (cd "$empty_cwd" && HOME="$ub_home" QUICKPACK_HOME="$ub_qh" QPK_INSTALL_DIR="$ub_bin" \
        "$qpk" approve -g upd-built-pkg >"$work/out.log" 2>&1) \
    && (cd "$empty_cwd" && HOME="$ub_home" QUICKPACK_HOME="$ub_qh" QPK_INSTALL_DIR="$ub_bin" \
        "$qpk" install -g --allow-builds >"$work/out.log" 2>&1) \
    && [ -L "$ub_bin/demo-cli" ] \
    && [ "$("$ub_bin/demo-cli")" = "built-v1" ]; then
    sed -i.bak 's/version: 0.1.0/version: 0.2.0/' "$upd_built_pkg/quickpack.yaml" && rm -f "$upd_built_pkg/quickpack.yaml.bak"
    printf 'v2\n' >"$upd_built_pkg/version.txt"
    if (cd "$empty_cwd" && HOME="$ub_home" QUICKPACK_HOME="$ub_qh" QPK_INSTALL_DIR="$ub_bin" \
        "$qpk" approve -g upd-built-pkg >"$work/out.log" 2>&1) \
        && (cd "$empty_cwd" && HOME="$ub_home" QUICKPACK_HOME="$ub_qh" QPK_INSTALL_DIR="$ub_bin" \
            "$qpk" update -g upd-built-pkg >"$work/out.log" 2>&1) \
        && [ -L "$ub_bin/demo-cli" ] \
        && [ "$("$ub_bin/demo-cli")" = "built-v2" ]; then
        note_pass
    else
        note_fail "update-builds-bin-target" "qpk update -g failed on built bin: target (log: $(tr '\n' ' ' <"$work/out.log"))"
    fi
else
    note_fail "update-builds-bin-target-setup" "initial built install of upd-built-pkg v1 failed (log: $(tr '\n' ' ' <"$work/out.log"))"
fi

# 25. #1624 (row 8): `qpk lock -g` must only write quickpack.lock and NEVER publish an
#     unbuilt generation or overwrite the live built `.quickpack/` tree (nor flip build_mode to no-build).
lock_home="$work/lock-nopub-home"
lock_qh="$work/lock-nopub-qh"
lock_bin="$work/lock-nopub-dir"
mkdir -p "$lock_home" "$lock_qh" "$lock_bin"
printf 'v1\n' >"$upd_built_pkg/version.txt"
sed -i.bak 's/version: 0.2.0/version: 0.1.0/' "$upd_built_pkg/quickpack.yaml" && rm -f "$upd_built_pkg/quickpack.yaml.bak"
if (cd "$empty_cwd" && HOME="$lock_home" QUICKPACK_HOME="$lock_qh" QPK_INSTALL_DIR="$lock_bin" \
    "$qpk" add "path:$upd_built_pkg" >"$work/out.log" 2>&1) \
    && (cd "$empty_cwd" && HOME="$lock_home" QUICKPACK_HOME="$lock_qh" QPK_INSTALL_DIR="$lock_bin" \
        "$qpk" approve -g upd-built-pkg >"$work/out.log" 2>&1) \
    && (cd "$empty_cwd" && HOME="$lock_home" QUICKPACK_HOME="$lock_qh" QPK_INSTALL_DIR="$lock_bin" \
        "$qpk" install -g --allow-builds >"$work/out.log" 2>&1) \
    && [ "$("$lock_bin/demo-cli")" = "built-v1" ]; then
    if (cd "$empty_cwd" && HOME="$lock_home" QUICKPACK_HOME="$lock_qh" QPK_INSTALL_DIR="$lock_bin" \
        "$qpk" lock -g >"$work/out.log" 2>&1) \
        && [ -x "$lock_qh/global/.quickpack/libs/upd-built-pkg/built/demo-cli" ] \
        && [ "$("$lock_bin/demo-cli")" = "built-v1" ] \
        && ! grep -q 'build_mode: no-build' "$lock_qh/global/quickpack.lock"; then
        note_pass
    else
        note_fail "lock-does-not-publish" "qpk lock -g published an unbuilt generation or flipped lock build_mode to no-build (demo-cli exists=$(test -e "$lock_qh/global/.quickpack/libs/upd-built-pkg/built/demo-cli" && echo yes || echo no), lock_no_build=$(grep -c 'build_mode: no-build' "$lock_qh/global/quickpack.lock" || true))"
    fi
else
    note_fail "lock-does-not-publish-setup" "initial built install for row-8 test failed (log: $(tr '\n' ' ' <"$work/out.log"))"
fi

# 26. #1624 (unfiltered update -> install --frozen): an unfiltered `qpk update` must NOT
#     rewrite a built lock section to `build_mode: no-build`, so a subsequent cold
#     `qpk install --frozen` still builds (or materializes built outputs).
proj_pkg="$work/proj-built-lib"
mkdir -p "$proj_pkg"
cat >"$proj_pkg/quickpack.yaml" <<'EOF'
package:
  name: proj-built-lib
  version: 0.1.0
  kind: lib
  license: Apache-2.0
entrypoints:
  default:
    library: built/artifact.txt
    symbol: demo_entry
    build: mkdir -p built && printf 'built-ok\n' > built/artifact.txt
EOF
cat >"$proj_pkg/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
proj_dir="$work/proj-frozen-after-update"
proj_home="$work/proj-frozen-home"
proj_qh="$work/proj-frozen-qh"
mkdir -p "$proj_dir" "$proj_home" "$proj_qh"
cat >"$proj_dir/quickpack.yaml" <<EOF
package:
  name: consumer-proj
  version: 0.1.0
  license: Apache-2.0
libs:
  proj-built-lib:
    source: path
    path: $proj_pkg
EOF
if (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qh" "$qpk" approve proj-built-lib >"$work/out.log" 2>&1) \
    && (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qh" "$qpk" install --allow-builds >"$work/out.log" 2>&1) \
    && [ -f "$proj_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ]; then
    if (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qh" "$qpk" update >"$work/out.log" 2>&1) \
        && rm -rf "$proj_dir/.quickpack" \
        && (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qh" "$qpk" install --frozen >"$work/out.log" 2>&1) \
        && [ -f "$proj_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ]; then
        note_pass
    else
        note_fail "frozen-after-unfiltered-update" "unfiltered qpk update flipped section to no-build or left frozen install unbuilt (artifact=$(test -f "$proj_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" && echo yes || echo no), lock_no_build=$(grep -c 'build_mode: no-build' "$proj_dir/quickpack.lock" || true))"
    fi
else
    note_fail "frozen-after-unfiltered-update-setup" "initial project built install failed (log: $(tr '\n' ' ' <"$work/out.log"))"
fi

echo "test-qpk-bin-and-user-install: $pass_count passed, $fail_count failed"
[ "$fail_count" -eq 0 ]
