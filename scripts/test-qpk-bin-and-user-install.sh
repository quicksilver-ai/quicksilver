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
chmod 0755 "$brew_cellar/qpk"
ln -s "$brew_cellar/qpk" "$brew_bin/qpk"
# What install-qpk.sh leaves in the folder. The printed command removes all of it but the env files.
script_bin="$work/script's bin"
mkdir -p "$script_bin/.qpk-generations/gen-1"
ln -s gen-1 "$script_bin/.qpk-generations/current"
for tool in qpk quickdevice; do
    printf '#!/bin/sh\necho script\n' >"$script_bin/.qpk-generations/gen-1/$tool"
    chmod 0755 "$script_bin/.qpk-generations/gen-1/$tool"
    ln -s ".qpk-generations/current/$tool" "$script_bin/$tool"
done
touch "$script_bin/.qpk-install.lock" "$script_bin/qpk-env" "$script_bin/qpk-env.fish"
if HOME="$clean_home" QUICKPACK_HOME="$clean_qpk_home" QPK_INSTALL_DIR="$script_bin" \
    PATH="$brew_bin:$script_bin:/usr/bin:/bin" "$qpk" --version >"$work/out.log" 2>&1; then
    if assert_contains "dual-install" "both Homebrew qpk" \
        && assert_contains "dual-install" "active on PATH: $brew_bin/qpk" \
        && assert_contains "dual-install" "brew uninstall qpk"; then
        # shellcheck disable=SC2016  # the backquotes are in the printed text
        dual_remove=$(sed -n 's/.* or `\(rm .*\)`$/\1/p' "$work/out.log")
        sh -c "$dual_remove"
        if [ "$(ls -A "$script_bin")" = "$(printf 'qpk-env\nqpk-env.fish')" ]; then
            note_pass
        else
            note_fail "dual-install" "the printed command left: $(ls -A "$script_bin")"
        fi
    fi
else
    note_fail "dual-install" "qpk --version failed in dual-install check"
fi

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

# 8. A plain name outside a project, without a registry that answers, changes nothing
fresh_home="$work/fresh-home"
fresh_qpk_home="$work/fresh-qpk-home"
mkdir -p "$fresh_home" "$fresh_qpk_home"
rc=0
(cd "$empty_cwd" && HOME="$fresh_home" QUICKPACK_HOME="$fresh_qpk_home" QPK_REGISTRY_URL=http://127.0.0.1:1 \
    "$qpk" install nonexistent-pkg >"$work/out.log" 2>&1) || rc=$?
if [ "$rc" -ne 0 ] \
    && [ ! -e "$fresh_qpk_home/global/quickpack.yaml" ] \
    && assert_contains "no-registry" "no answer from the registry" \
    && assert_contains "no-registry" "qpk install -g <owner>/<repo>"; then
    note_pass
else
    note_fail "no-registry" "expected the reason and the form with an address (rc=$rc)"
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
#     writes qpk-env/qpk-env.fish, updates ~/.zshenv & ~/.profile idempotently, leaves foreign env
#     untouched, and honors --no-modify-path and QPK_NO_MODIFY_PATH=1.
# shellcheck disable=SC2016  # qpk writes $HOME itself into the profile
env_line='. "$HOME/.local/bin/qpk-env"'
# shellcheck disable=SC2016  # qpk writes $HOME itself into the fish conf.d snippet
fish_env_line='source "$HOME/.local/bin/qpk-env.fish"'
path_home="$work/path-zsh-home"
path_qpk_home="$work/path-zsh-qpk-home"
mkdir -p "$path_home" "$path_qpk_home"
if (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
    HOME="$path_home" QUICKPACK_HOME="$path_qpk_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
    if [ -f "$path_home/.local/bin/qpk-env" ] \
        && [ -f "$path_home/.local/bin/qpk-env.fish" ] \
        && [ ! -e "$path_home/.local/bin/env" ] \
        && [ "$(grep -Fxc "$env_line" "$path_home/.zshenv")" = "1" ] \
        && assert_contains "path-setup-zsh" "updated shell profile: $path_home/.zshenv" \
        && assert_contains "path-setup-zsh" "$env_line"; then
        # Second run is idempotent (still 1 line, no duplicate) and leaves foreign env untouched
        printf '# custom uv env\n' >"$path_home/.local/bin/env"
        if (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
            HOME="$path_home" QUICKPACK_HOME="$path_qpk_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
            "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
            if [ "$(grep -Fxc "$env_line" "$path_home/.zshenv")" = "1" ] \
                && [ "$(cat "$path_home/.local/bin/env")" = "# custom uv env" ]; then
                note_pass
            else
                note_fail "path-setup-idempotent" "second run duplicated profile line or modified foreign env"
            fi
        else
            note_fail "path-setup-idempotent" "second install failed"
        fi
    else
        note_fail "path-setup-zsh" "expected qpk-env, qpk-env.fish, and single .zshenv line"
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

# 17b. That folder is only on the PATH of the build: a command linked there still needs the shell setup.
if (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
    HOME="$fb_home" QUICKPACK_HOME="$fb_qh" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) \
    && [ -L "$fb_home/.local/bin/hello-cmd" ] \
    && grep -Fxq "$env_line" "$fb_home/.zshenv" \
    && grep -Fxq "  $env_line" "$work/out.log"; then
    note_pass
else
    note_fail "zig-fallback-path-setup" "a command linked beside zig in ~/.local/bin (off PATH) got no shell PATH setup"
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

# 19b. Nothing after the commit fails an install (#1809): with a command folder that cannot be
#      written, qpk exits 0, records the package and names the repair command, which then works.
pc_home="$work/post-commit-home"
pc_bin="$work/post-commit-bin"
pc_qh="$work/post-commit-qh"
mkdir -p "$pc_home" "$pc_bin" "$pc_qh"
chmod 555 "$pc_bin"
pc_rc=0
(cd "$empty_cwd" && env -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
    HOME="$pc_home" QPK_INSTALL_DIR="$pc_bin" QUICKPACK_HOME="$pc_qh" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    "$qpk" add -g "path:$pkg_dir" >"$work/out.log" 2>&1) || pc_rc=$?
chmod 755 "$pc_bin"
if [ "$pc_rc" -eq 0 ] \
    && grep -Fq "hello-pkg" "$pc_qh/global/quickpack.yaml" \
    && grep -Fq "to repair, run: qpk recover -g" "$work/out.log" \
    && [ ! -e "$pc_bin/hello-cmd" ] \
    && (cd "$empty_cwd" && HOME="$pc_home" QPK_INSTALL_DIR="$pc_bin" QUICKPACK_HOME="$pc_qh" \
        "$qpk" recover -g >"$work/post-commit-recover.log" 2>&1) \
    && [ "$("$pc_bin/hello-cmd")" = "hello-from-qpk-bin" ]; then
    note_pass
else
    note_fail "post-commit-links" "unwritable command folder failed a committed install or was not repaired (rc=$pc_rc)"
fi

# 20. Byte-identical parity between scripts/install-qpk.sh and qpk for qpk-env, qpk-env.fish,
#     and shell start-file lines across zsh, bash, fish, and sh (#1819), plus shared rules:
#     foreign env/env.fish untouched, stale qpk-env replaced, symlinked qpk-env refused with
#     non-fatal note, special-char QPK_INSTALL_DIR quoting (space, ', \, $), symlinked/dangling/
#     dir start files, relative ZDOTDIR/XDG_CONFIG_HOME, and reserved bin: names refused.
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
import errno, os, re, secrets, stat, sys
from pathlib import Path

inst_src = Path(sys.argv[1]).read_text(encoding="utf-8")
home_dir = Path(sys.argv[2]).resolve()
shell_path = sys.argv[3]
m = re.search(r"exec python3 -I - \"\$@\" <<'PY'\n(.*)\nPY\n?$", inst_src, re.S)
assert m, "could not extract python body from install-qpk.sh"
py_body = m.group(1)
m_abs = re.search(r"(?m)^def parse_abs_env_dir\(.*?\n(?=\S)", py_body, re.S)
assert m_abs, "could not locate parse_abs_env_dir in install-qpk.sh"
end_idx = py_body.index("\ndef check_homebrew_conflict")
m_start = re.search(r"(?m)^def write_owned_env_file\(", py_body)
assert m_start, "could not locate write_owned_env_file in install-qpk.sh"
helpers_src = m_abs.group(0) + "\n" + py_body[m_start.start():end_idx]

d = (home_dir / ".local" / "bin").resolve()
d.mkdir(parents=True, exist_ok=True)
ns = {
    "errno": errno,
    "os": os,
    "secrets": secrets,
    "stat": stat,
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
posix_ok, fish_ok, env_notes = ns["write_env_files"]()
assert posix_ok and fish_ok and env_notes == [], f"unexpected env status: {posix_ok}, {fish_ok}, {env_notes}"
ns["configure_shell_path"](posix_ok, fish_ok)
PY
    then
        parity_ok=0
        break
    fi
    cp "$shared_home/.local/bin/qpk-env" "$ref_dir/qpk-env"
    cp "$shared_home/.local/bin/qpk-env.fish" "$ref_dir/qpk-env.fish"
    cp "$shared_home/$rcrel" "$ref_dir/rc"
    rm -rf "$shared_home"
    mkdir -p "$shared_home"
    if ! (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
        HOME="$shared_home" QUICKPACK_HOME="$qkh" SHELL="$spath" PATH="/usr/bin:/bin" \
        "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
        parity_ok=0
        break
    fi
    if ! cmp -s "$ref_dir/qpk-env" "$shared_home/.local/bin/qpk-env" \
        || ! cmp -s "$ref_dir/qpk-env.fish" "$shared_home/.local/bin/qpk-env.fish" \
        || ! cmp -s "$ref_dir/rc" "$shared_home/$rcrel"; then
        parity_ok=0
        break
    fi
done

# 20b. Parity: foreign env/env.fish stay untouched while stale qpk-env is replaced (with and without --no-modify-path).
if [ "$parity_ok" -eq 1 ]; then
    for mode in "modify" "nomodify"; do
        inst_home="$parity_root/keep-inst-$mode"
        qpk_home="$parity_root/keep-qpk-$mode"
        qpk_qh="$parity_root/keep-qh-$mode"
        rm -rf "$inst_home" "$qpk_home" "$qpk_qh"
        mkdir -p "$inst_home/.local/bin" "$qpk_home/.local/bin" "$qpk_qh"
        printf '# foreign env %s\nexport FOO=1\n' "$mode" >"$inst_home/.local/bin/env"
        printf '# foreign fish %s\nset -gx FOO 1\n' "$mode" >"$inst_home/.local/bin/env.fish"
        printf '# stale qpk-env\n' >"$inst_home/.local/bin/qpk-env"
        cp "$inst_home/.local/bin/env" "$qpk_home/.local/bin/env"
        cp "$inst_home/.local/bin/env.fish" "$qpk_home/.local/bin/env.fish"
        cp "$inst_home/.local/bin/qpk-env" "$qpk_home/.local/bin/qpk-env"
        if ! qs_run_python_block python3 - "$repo_root/scripts/install-qpk.sh" "$inst_home" "$mode" <<'PY'
import errno, os, re, secrets, stat, sys
from pathlib import Path

inst_src = Path(sys.argv[1]).read_text(encoding="utf-8")
home_dir = Path(sys.argv[2]).resolve()
modify = (sys.argv[3] == "modify")
m = re.search(r"exec python3 -I - \"\$@\" <<'PY'\n(.*)\nPY\n?$", inst_src, re.S)
py_body = m.group(1)
m_abs = re.search(r"(?m)^def parse_abs_env_dir\(.*?\n(?=\S)", py_body, re.S)
end_idx = py_body.index("\ndef check_homebrew_conflict")
m_start = re.search(r"(?m)^def write_owned_env_file\(", py_body)
helpers_src = m_abs.group(0) + "\n" + py_body[m_start.start():end_idx]

d = (home_dir / ".local" / "bin").resolve()
ns = {
    "errno": errno,
    "os": os,
    "secrets": secrets,
    "stat": stat,
    "Path": Path,
    "dest": d,
    "modify_path": modify,
    "sync_fd": lambda fd: None,
    "fsync_path": lambda p, is_dir=False: None,
}
os.environ["HOME"] = str(home_dir)
os.environ["SHELL"] = "/bin/zsh"
os.environ["PATH"] = "/usr/bin:/bin"
for k in ("QPK_INSTALL_DIR", "ZDOTDIR", "XDG_CONFIG_HOME", "QPK_NO_MODIFY_PATH"):
    os.environ.pop(k, None)
exec(helpers_src, ns)
posix_ok, fish_ok, env_notes = ns["write_env_files"]()
assert posix_ok and fish_ok and env_notes == [], f"unexpected env notes: {env_notes}"
ns["configure_shell_path"](posix_ok, fish_ok)
PY
        then
            parity_ok=0
            break
        fi
        if [ "$mode" = "nomodify" ]; then
            if ! (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
                HOME="$qpk_home" QUICKPACK_HOME="$qpk_qh" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
                "$qpk" install --no-modify-path "path:$pkg_dir" >"$work/out.log" 2>&1); then
                parity_ok=0
                break
            fi
        else
            if ! (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
                HOME="$qpk_home" QUICKPACK_HOME="$qpk_qh" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
                "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
                parity_ok=0
                break
            fi
        fi
        if ! cmp -s "$inst_home/.local/bin/env" "$qpk_home/.local/bin/env" \
            || ! cmp -s "$inst_home/.local/bin/env.fish" "$qpk_home/.local/bin/env.fish" \
            || ! grep -Fq "export FOO=1" "$inst_home/.local/bin/env" \
            || ! grep -Fq "$inst_home/.local/bin" "$inst_home/.local/bin/qpk-env" \
            || ! grep -Fq "$qpk_home/.local/bin" "$qpk_home/.local/bin/qpk-env"; then
            parity_ok=0
            break
        fi
        if [ "$mode" = "modify" ]; then
            if ! cmp -s "$inst_home/.zshenv" "$qpk_home/.zshenv"; then
                parity_ok=0
                break
            fi
        elif [ -e "$inst_home/.zshenv" ] || [ -e "$qpk_home/.zshenv" ]; then
            parity_ok=0
            break
        fi
    done
fi

# 20c. Parity: symlink at qpk-env is refused with a non-fatal note and manual export PATH command
#      (and start file is not modified to source the symlinked qpk-env).
if [ "$parity_ok" -eq 1 ]; then
    inst_home="$parity_root/sym-env-inst"
    qpk_home="$parity_root/sym-env-qpk"
    qpk_qh="$parity_root/sym-env-qh"
    rm -rf "$inst_home" "$qpk_home" "$qpk_qh"
    mkdir -p "$inst_home/.local/bin" "$qpk_home/.local/bin" "$qpk_qh"
    ln -s "$parity_root/no-such-target" "$inst_home/.local/bin/qpk-env"
    ln -s "$parity_root/no-such-target" "$qpk_home/.local/bin/qpk-env"
    if ! qs_run_python_block python3 - "$repo_root/scripts/install-qpk.sh" "$inst_home" <<'PY'
import errno, os, re, secrets, stat, sys
from pathlib import Path

inst_src = Path(sys.argv[1]).read_text(encoding="utf-8")
home_dir = Path(sys.argv[2]).resolve()
m = re.search(r"exec python3 -I - \"\$@\" <<'PY'\n(.*)\nPY\n?$", inst_src, re.S)
py_body = m.group(1)
m_abs = re.search(r"(?m)^def parse_abs_env_dir\(.*?\n(?=\S)", py_body, re.S)
end_idx = py_body.index("\ndef check_homebrew_conflict")
m_start = re.search(r"(?m)^def write_owned_env_file\(", py_body)
helpers_src = m_abs.group(0) + "\n" + py_body[m_start.start():end_idx]

d = (home_dir / ".local" / "bin").resolve()
ns = {
    "errno": errno,
    "os": os,
    "secrets": secrets,
    "stat": stat,
    "Path": Path,
    "dest": d,
    "modify_path": True,
    "sync_fd": lambda fd: None,
    "fsync_path": lambda p, is_dir=False: None,
}
os.environ["HOME"] = str(home_dir)
os.environ["SHELL"] = "/bin/zsh"
os.environ["PATH"] = "/usr/bin:/bin"
for k in ("QPK_INSTALL_DIR", "ZDOTDIR", "XDG_CONFIG_HOME", "QPK_NO_MODIFY_PATH"):
    os.environ.pop(k, None)
exec(helpers_src, ns)
posix_ok, fish_ok, env_notes = ns["write_env_files"]()
assert not posix_ok, "expected symlinked qpk-env refusal"
assert any("refused to overwrite non-regular file" in n and "export PATH=" in n for n in env_notes), f"missing note: {env_notes!r}"
_, active_cmd, updated, _ = ns["configure_shell_path"](posix_ok, fish_ok)
assert updated == [], f"unexpected start-file update: {updated}"
assert "export PATH=" in active_cmd, f"expected manual export PATH cmd, got: {active_cmd!r}"
PY
    then
        parity_ok=0
    fi
    if [ "$parity_ok" -eq 1 ]; then
        if ! (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
            HOME="$qpk_home" QUICKPACK_HOME="$qpk_qh" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
            "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) \
            || [ ! -L "$inst_home/.local/bin/qpk-env" ] || [ ! -L "$qpk_home/.local/bin/qpk-env" ] \
            || [ -e "$inst_home/.zshenv" ] || [ -e "$qpk_home/.zshenv" ] \
            || ! grep -Fq "refused to overwrite non-regular file" "$work/out.log" \
            || ! grep -Fq "export PATH=" "$work/out.log"; then
            parity_ok=0
        fi
    fi
fi

# 20d. Parity on custom QPK_INSTALL_DIR AND default HOME/.local/bin containing space, single quote,
#      backslash, and $: byte-identical qpk-env, qpk-env.fish, .zshenv, and qpk.fish, and
#      sourcing qpk-env adds the dir.
if [ "$parity_ok" -eq 1 ]; then
    weird_ref="$parity_root/weird-ref"
    rm -rf "$weird_ref"
    mkdir -p "$weird_ref"
    for wspec in "zsh:/bin/zsh:.zshenv" "fish:/usr/bin/fish:.config/fish/conf.d/qpk.fish"; do
        wsname="${wspec%%:*}"
        wrest="${wspec#*:}"
        wspath="${wrest%%:*}"
        wrcrel="${wrest#*:}"
        # shellcheck disable=SC2016  # literal $var in special-char directory name
        weird_dir="$parity_root/bin-$wsname with 'quote' \\slash \$var"
        weird_home="$parity_root/weird-home-$wsname"
        weird_qh="$parity_root/weird-qh-$wsname"
        rm -rf "$weird_dir" "$weird_home"
        mkdir -p "$weird_dir" "$weird_home" "$weird_qh"
        if ! qs_run_python_block python3 - "$repo_root/scripts/install-qpk.sh" "$weird_home" "$weird_dir" "$wspath" <<'PY'
import errno, os, re, secrets, stat, sys
from pathlib import Path

inst_src = Path(sys.argv[1]).read_text(encoding="utf-8")
home_dir = Path(sys.argv[2]).resolve()
dest_dir = Path(sys.argv[3]).resolve()
shell_path = sys.argv[4]
m = re.search(r"exec python3 -I - \"\$@\" <<'PY'\n(.*)\nPY\n?$", inst_src, re.S)
py_body = m.group(1)
m_abs = re.search(r"(?m)^def parse_abs_env_dir\(.*?\n(?=\S)", py_body, re.S)
end_idx = py_body.index("\ndef check_homebrew_conflict")
m_start = re.search(r"(?m)^def write_owned_env_file\(", py_body)
helpers_src = m_abs.group(0) + "\n" + py_body[m_start.start():end_idx]

ns = {
    "errno": errno,
    "os": os,
    "secrets": secrets,
    "stat": stat,
    "Path": Path,
    "dest": dest_dir,
    "modify_path": True,
    "sync_fd": lambda fd: None,
    "fsync_path": lambda p, is_dir=False: None,
}
os.environ["HOME"] = str(home_dir)
os.environ["SHELL"] = shell_path
os.environ["PATH"] = "/usr/bin:/bin"
for k in ("ZDOTDIR", "XDG_CONFIG_HOME", "QPK_NO_MODIFY_PATH"):
    os.environ.pop(k, None)
exec(helpers_src, ns)
posix_ok, fish_ok, env_notes = ns["write_env_files"]()
assert posix_ok and fish_ok and env_notes == [], f"unexpected notes: {env_notes}"
ns["configure_shell_path"](posix_ok, fish_ok)
PY
        then
            parity_ok=0
            break
        fi
        cp "$weird_dir/qpk-env" "$weird_ref/qpk-env.$wsname"
        cp "$weird_dir/qpk-env.fish" "$weird_ref/qpk-env.fish.$wsname"
        cp "$weird_home/$wrcrel" "$weird_ref/rc.$wsname"
        rm -rf "$weird_home" "$weird_dir/qpk-env" "$weird_dir/qpk-env.fish"
        mkdir -p "$weird_home"
        if ! (cd "$empty_cwd" && env -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
            HOME="$weird_home" QUICKPACK_HOME="$weird_qh" QPK_INSTALL_DIR="$weird_dir" SHELL="$wspath" PATH="/usr/bin:/bin" \
            "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
            parity_ok=0
            break
        fi
        if ! cmp -s "$weird_ref/qpk-env.$wsname" "$weird_dir/qpk-env" \
            || ! cmp -s "$weird_ref/qpk-env.fish.$wsname" "$weird_dir/qpk-env.fish" \
            || ! cmp -s "$weird_ref/rc.$wsname" "$weird_home/$wrcrel"; then
            parity_ok=0
            break
        fi
        if [ "$wsname" = "zsh" ]; then
            # Sourcing qpk-env in POSIX sh puts weird_dir on PATH.
            sourced_path=$(env HOME="$weird_home" PATH="/usr/bin:/bin" sh -c '. "$1" && printf "%s" "$PATH"' _ "$weird_dir/qpk-env" 2>/dev/null || true)
            case ":$sourced_path:" in
                *":$weird_dir:"*) ;;
                *) parity_ok=0; break ;;
            esac
        fi
    done

    # Also check default ~/.local/bin parity when HOME itself contains space, ', \, and $.
    if [ "$parity_ok" -eq 1 ]; then
        # shellcheck disable=SC2016  # literal $var in special-char HOME path
        weird_home_def="$parity_root/home with 'quote' \\slash \$var"
        weird_home_qh="$parity_root/weird-home-def-qh"
        rm -rf "$weird_home_def"
        mkdir -p "$weird_home_def/.local/bin" "$weird_home_qh"
        if ! qs_run_python_block python3 - "$repo_root/scripts/install-qpk.sh" "$weird_home_def" <<'PY'
import errno, os, re, secrets, stat, sys
from pathlib import Path

inst_src = Path(sys.argv[1]).read_text(encoding="utf-8")
home_dir = Path(sys.argv[2]).resolve()
m = re.search(r"exec python3 -I - \"\$@\" <<'PY'\n(.*)\nPY\n?$", inst_src, re.S)
py_body = m.group(1)
m_abs = re.search(r"(?m)^def parse_abs_env_dir\(.*?\n(?=\S)", py_body, re.S)
end_idx = py_body.index("\ndef check_homebrew_conflict")
m_start = re.search(r"(?m)^def write_owned_env_file\(", py_body)
helpers_src = m_abs.group(0) + "\n" + py_body[m_start.start():end_idx]

d = (home_dir / ".local" / "bin").resolve()
ns = {
    "errno": errno,
    "os": os,
    "secrets": secrets,
    "stat": stat,
    "Path": Path,
    "dest": d,
    "modify_path": True,
    "sync_fd": lambda fd: None,
    "fsync_path": lambda p, is_dir=False: None,
}
os.environ["HOME"] = str(home_dir)
os.environ["SHELL"] = "/bin/zsh"
os.environ["PATH"] = "/usr/bin:/bin"
for k in ("QPK_INSTALL_DIR", "ZDOTDIR", "XDG_CONFIG_HOME", "QPK_NO_MODIFY_PATH"):
    os.environ.pop(k, None)
exec(helpers_src, ns)
posix_ok, fish_ok, env_notes = ns["write_env_files"]()
assert posix_ok and fish_ok and env_notes == [], f"unexpected notes: {env_notes}"
ns["configure_shell_path"](posix_ok, fish_ok)
PY
        then
            parity_ok=0
        else
            cp "$weird_home_def/.local/bin/qpk-env" "$weird_ref/home-qpk-env"
            cp "$weird_home_def/.local/bin/qpk-env.fish" "$weird_ref/home-qpk-env.fish"
            cp "$weird_home_def/.zshenv" "$weird_ref/home-zshenv"
            rm -rf "$weird_home_def"
            mkdir -p "$weird_home_def"
            if ! (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
                HOME="$weird_home_def" QUICKPACK_HOME="$weird_home_qh" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
                "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) \
                || ! cmp -s "$weird_ref/home-qpk-env" "$weird_home_def/.local/bin/qpk-env" \
                || ! cmp -s "$weird_ref/home-qpk-env.fish" "$weird_home_def/.local/bin/qpk-env.fish" \
                || ! cmp -s "$weird_ref/home-zshenv" "$weird_home_def/.zshenv"; then
                parity_ok=0
            fi
        fi
    fi
fi

# 20e. Parity on symlinked, dangling-symlink, read-only-target, and directory start files:
#      writable symlink to a non-UTF-8 file is followed and appended byte-identically;
#      dangling/ro/dir skip with note.
if [ "$parity_ok" -eq 1 ]; then
    sym_inst_home="$parity_root/sym-rc-inst"
    sym_qpk_home="$parity_root/sym-rc-qpk"
    sym_qpk_qh="$parity_root/sym-rc-qh"
    sym_dots="$parity_root/sym-rc-dots"
    rm -rf "$sym_inst_home" "$sym_qpk_home" "$sym_qpk_qh" "$sym_dots"
    mkdir -p "$sym_inst_home/.local/bin" "$sym_qpk_home" "$sym_qpk_qh" "$sym_dots"
    printf '# shared dotfile caf\351\n' >"$sym_dots/inst-zshenv"
    printf '# shared dotfile caf\351\n' >"$sym_dots/qpk-zshenv"
    ln -s "$sym_dots/inst-zshenv" "$sym_inst_home/.zshenv"
    ln -s "$sym_dots/qpk-zshenv" "$sym_qpk_home/.zshenv"
    if ! qs_run_python_block python3 - "$repo_root/scripts/install-qpk.sh" "$sym_inst_home" "$sym_dots/inst-zshenv" <<'PY'
import errno, os, re, secrets, stat, sys
from pathlib import Path

inst_src = Path(sys.argv[1]).read_text(encoding="utf-8")
home_dir = Path(sys.argv[2]).resolve()
expected_real = Path(sys.argv[3]).resolve()
m = re.search(r"exec python3 -I - \"\$@\" <<'PY'\n(.*)\nPY\n?$", inst_src, re.S)
py_body = m.group(1)
m_abs = re.search(r"(?m)^def parse_abs_env_dir\(.*?\n(?=\S)", py_body, re.S)
end_idx = py_body.index("\ndef check_homebrew_conflict")
m_start = re.search(r"(?m)^def write_owned_env_file\(", py_body)
helpers_src = m_abs.group(0) + "\n" + py_body[m_start.start():end_idx]

d = (home_dir / ".local" / "bin").resolve()
ns = {
    "errno": errno,
    "os": os,
    "secrets": secrets,
    "stat": stat,
    "Path": Path,
    "dest": d,
    "modify_path": True,
    "sync_fd": lambda fd: None,
    "fsync_path": lambda p, is_dir=False: None,
}
os.environ["HOME"] = str(home_dir)
os.environ["SHELL"] = "/bin/zsh"
os.environ["PATH"] = "/usr/bin:/bin"
for k in ("QPK_INSTALL_DIR", "ZDOTDIR", "XDG_CONFIG_HOME", "QPK_NO_MODIFY_PATH"):
    os.environ.pop(k, None)
exec(helpers_src, ns)
posix_ok, fish_ok, _ = ns["write_env_files"]()
_, _, updated, _ = ns["configure_shell_path"](posix_ok, fish_ok)
assert updated == [expected_real], f"expected real path {expected_real}, got {updated}"
PY
    then
        parity_ok=0
    fi
    if [ "$parity_ok" -eq 1 ]; then
        if ! (cd "$empty_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
            HOME="$sym_qpk_home" QUICKPACK_HOME="$sym_qpk_qh" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
            "$qpk" add -g "path:$pkg_dir" >"$work/out.log" 2>&1) \
            || [ ! -L "$sym_inst_home/.zshenv" ] || [ ! -L "$sym_qpk_home/.zshenv" ] \
            || [ ! -f "$sym_qpk_qh/global/quickpack.yaml" ] \
            || ! grep -Fq "updated shell profile: $sym_dots/qpk-zshenv" "$work/out.log" \
            || ! cmp -s "$sym_dots/inst-zshenv" "$sym_dots/qpk-zshenv" \
            || ! grep -Fxq "$env_line" "$sym_dots/qpk-zshenv"; then
            parity_ok=0
        fi
    fi

    # Start files that cannot be updated: both programs skip them, exit 0 and print the same notes.
    for badrc in "dangling" "dir" "ro-target" "env-symlink"; do
        [ "$parity_ok" -eq 1 ] || break
        b_inst="$parity_root/badrc-inst-$badrc"
        b_qpk="$parity_root/badrc-qpk-$badrc"
        b_qh="$parity_root/badrc-qh-$badrc"
        b_expect="skipped read-only shell profile $b_qpk/.zshenv"
        mkdir -p "$b_inst" "$b_qpk" "$b_qh" "$b_inst-bin" "$b_qpk-bin"
        for b_home in "$b_inst" "$b_qpk"; do
            case "$badrc" in
                dangling) ln -s "$parity_root/missing-rc" "$b_home/.zshenv" ;;
                dir) mkdir "$b_home/.zshenv" ;;
                ro-target)
                    printf '# read-only dotfile\n' >"$b_home/dotfile"
                    chmod 444 "$b_home/dotfile"
                    ln -s "$b_home/dotfile" "$b_home/.zshenv"
                    ;;
                env-symlink)
                    ln -s "$parity_root/missing-rc" "$b_home-bin/qpk-env"
                    b_expect="refused to overwrite non-regular file $b_qpk-bin/qpk-env"
                    ;;
            esac
        done
        if ! qs_run_python_block python3 - "$repo_root/scripts/install-qpk.sh" "$b_inst" >"$work/inst-notes" <<'PY'
import errno, os, re, secrets, stat, sys
from pathlib import Path

inst_src = Path(sys.argv[1]).read_text(encoding="utf-8")
m = re.search(r"exec python3 -I - \"\$@\" <<'PY'\n(.*)\nPY\n?$", inst_src, re.S)
py_body = m.group(1)
m_abs = re.search(r"(?m)^def parse_abs_env_dir\(.*?\n(?=\S)", py_body, re.S)
end_idx = py_body.index("\ndef check_homebrew_conflict")
m_start = re.search(r"(?m)^def write_owned_env_file\(", py_body)
helpers_src = m_abs.group(0) + "\n" + py_body[m_start.start():end_idx]

d = Path(sys.argv[2] + "-bin")
ns = {
    "errno": errno,
    "os": os,
    "secrets": secrets,
    "stat": stat,
    "Path": Path,
    "dest": d,
    "modify_path": True,
    "sync_fd": lambda fd: None,
    "fsync_path": lambda p, is_dir=False: None,
}
os.environ["HOME"] = sys.argv[2]
os.environ["SHELL"] = "/bin/zsh"
os.environ["PATH"] = "/usr/bin:/bin"
for k in ("QPK_INSTALL_DIR", "ZDOTDIR", "XDG_CONFIG_HOME", "QPK_NO_MODIFY_PATH"):
    os.environ.pop(k, None)
exec(helpers_src, ns)
posix_ok, fish_ok, env_notes = ns["write_env_files"]()
_, _, updated, notes = ns["configure_shell_path"](posix_ok, fish_ok)
assert updated == [], f"unexpected update: {updated}"
print("\n".join(env_notes + notes))
PY
        then
            parity_ok=0
            break
        fi
        if ! (cd "$empty_cwd" && env -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
            HOME="$b_qpk" QPK_INSTALL_DIR="$b_qpk-bin" QUICKPACK_HOME="$b_qh" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
            "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) \
            || [ -e "$parity_root/missing-rc" ] \
            || ! grep -Fq "$b_expect" "$work/out.log" \
            || ! diff <(sed "s|$b_inst|$b_qpk|g" "$work/inst-notes") <(grep "^qpk: note: " "$work/out.log") >&2; then
            echo "start-file notes differ or are missing in case '$badrc'" >&2
            parity_ok=0
            break
        fi
    done
fi

# A home that can be entered but not listed: qpk names each bash start file it skips.
if [ "$parity_ok" -eq 1 ]; then
    nolist_home="$parity_root/nolist-home"
    mkdir -p "$nolist_home" "$nolist_home-bin" "$nolist_home-qh"
    printf '# bashrc\n' >"$nolist_home/.bashrc"
    chmod 111 "$nolist_home"
    if ! (cd "$empty_cwd" && env -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
        HOME="$nolist_home" QPK_INSTALL_DIR="$nolist_home-bin" QUICKPACK_HOME="$nolist_home-qh" SHELL="/bin/bash" PATH="/usr/bin:/bin" \
        "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) \
        || ! grep -Fq "skipped read-only shell profile $nolist_home/.bashrc;" "$work/out.log" \
        || grep -Fq "$nolist_home/.bash_" "$work/out.log"; then
        echo "expected a note for the skipped .bashrc and none for files that do not exist" >&2
        parity_ok=0
    fi
fi

# 20f. Parity on relative ZDOTDIR / XDG_CONFIG_HOME: leave CWD empty on both.
if [ "$parity_ok" -eq 1 ]; then
    for relspec in "ZDOTDIR:/bin/zsh:.zshenv:$env_line" "XDG_CONFIG_HOME:/usr/bin/fish:.config/fish/conf.d/qpk.fish:$fish_env_line"; do
        rvar="${relspec%%:*}"
        rest="${relspec#*:}"
        rshell="${rest%%:*}"
        rest2="${rest#*:}"
        rcrel="${rest2%%:*}"
        rline="${rest2#*:}"
        inst_home="$parity_root/rel-inst-$rvar"
        inst_cwd="$parity_root/rel-inst-cwd-$rvar"
        qpk_home="$parity_root/rel-qpk-$rvar"
        qpk_cwd="$parity_root/rel-qpk-cwd-$rvar"
        qpk_qh="$parity_root/rel-qh-$rvar"
        rm -rf "$inst_home" "$inst_cwd" "$qpk_home" "$qpk_cwd" "$qpk_qh"
        mkdir -p "$inst_home/.local/bin" "$inst_cwd" "$qpk_home" "$qpk_cwd" "$qpk_qh"
        if ! (cd "$inst_cwd" && qs_run_python_block python3 - "$repo_root/scripts/install-qpk.sh" "$inst_home" "$rvar" "$rshell" "$rline" <<'PY'
import errno, os, re, secrets, stat, sys
from pathlib import Path

inst_src = Path(sys.argv[1]).read_text(encoding="utf-8")
home_dir = Path(sys.argv[2]).resolve()
env_var, shell_path, expected_line = sys.argv[3], sys.argv[4], sys.argv[5]
m = re.search(r"exec python3 -I - \"\$@\" <<'PY'\n(.*)\nPY\n?$", inst_src, re.S)
py_body = m.group(1)
m_abs = re.search(r"(?m)^def parse_abs_env_dir\(.*?\n(?=\S)", py_body, re.S)
end_idx = py_body.index("\ndef check_homebrew_conflict")
m_start = re.search(r"(?m)^def write_owned_env_file\(", py_body)
helpers_src = m_abs.group(0) + "\n" + py_body[m_start.start():end_idx]

d = (home_dir / ".local" / "bin").resolve()
ns = {
    "errno": errno,
    "os": os,
    "secrets": secrets,
    "stat": stat,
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
os.environ[env_var] = "rel"
exec(helpers_src, ns)
posix_ok, fish_ok, _ = ns["write_env_files"]()
_, active_cmd, updated, notes = ns["configure_shell_path"](posix_ok, fish_ok)
assert updated == [], f"unexpected updated profiles: {updated}"
assert active_cmd == expected_line, f"active_cmd mismatch: {active_cmd!r} != {expected_line!r}"
assert any(env_var in str(n) and expected_line in str(n) for n in notes), f"missing skip note: {notes!r}"
PY
        ); then
            parity_ok=0
            break
        fi
        if ! (cd "$qpk_cwd" && env -u QPK_INSTALL_DIR -u QPK_NO_MODIFY_PATH -u ZDOTDIR -u XDG_CONFIG_HOME \
            HOME="$qpk_home" QUICKPACK_HOME="$qpk_qh" SHELL="$rshell" PATH="/usr/bin:/bin" \
            "$rvar=rel" "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1); then
            parity_ok=0
            break
        fi
        if [ -n "$(ls -A "$inst_cwd")" ] || [ -n "$(ls -A "$qpk_cwd")" ] \
            || [ -e "$inst_home/$rcrel" ] || [ -e "$qpk_home/$rcrel" ] \
            || ! grep -Fq "$rvar" "$work/out.log" \
            || ! grep -Fq "$rline" "$work/out.log"; then
            parity_ok=0
            break
        fi
    done
fi

# 20g. Reserved bin command names (qpk-env, qpk-env.fish, env, env.fish) are refused by qpk.
if [ "$parity_ok" -eq 1 ]; then
    for rname in "qpk-env" "qpk-env.fish" "env" "env.fish"; do
        rpkg="$parity_root/res-pkg-$rname"
        rqh="$parity_root/res-qh-$rname"
        rhome="$parity_root/res-home-$rname"
        rm -rf "$rpkg" "$rqh" "$rhome"
        mkdir -p "$rpkg/bin" "$rqh" "$rhome"
        printf '#!/bin/sh\necho nope\n' >"$rpkg/bin/tool"
        chmod 0755 "$rpkg/bin/tool"
        cat >"$rpkg/quickpack.yaml" <<EOF
package:
  name: res-pkg
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  $rname: bin/tool
EOF
        printf 'Apache License, Version 2.0\n' >"$rpkg/LICENSE"
        if (cd "$empty_cwd" && HOME="$rhome" QUICKPACK_HOME="$rqh" "$qpk" install "path:$rpkg" >"$work/out.log" 2>&1); then
            parity_ok=0
            break
        fi
    done
fi
if [ "$parity_ok" -eq 1 ]; then
    note_pass
else
    note_fail "env-rc-parity" "qpk and install-qpk.sh qpk-env/start-file/quoting/reserved-bin parity failed"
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

# 22. #1624 (row 5, D1, D4): `qpk add` builds like `qpk install`. When unapproved on non-TTY,
#     it refuses pre-publish with zero manifest/lock/store/link mutation and prints the exact
#     pasteable remedy (`qpk approve -g <spec> && qpk install -g <spec>`). Running that exact
#     printed line builds and links `demo-cli`, and a subsequent unapproved re-add preserves v1.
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
qpk_shim_dir="$work/qpk-shim-bin"
mkdir -p "$add_home" "$add_qh" "$add_bin" "$qpk_shim_dir"
ln -sf "$qpk" "$qpk_shim_dir/qpk"
add_unapproved_rc=0
(cd "$empty_cwd" && HOME="$add_home" QUICKPACK_HOME="$add_qh" QPK_INSTALL_DIR="$add_bin" \
    "$qpk" add "path:$build_bin_pkg" >"$work/add-unapproved.log" 2>&1) || add_unapproved_rc=$?
add_remedy=$(grep -E '^[[:space:]]+qpk approve -g .* && qpk install -g ' "$work/add-unapproved.log" | head -n 1 | sed 's/^[[:space:]]*//' || true)
if [ "$add_unapproved_rc" -ne 0 ] \
    && grep -q 'BuildApprovalRequired' "$work/add-unapproved.log" \
    && [ -n "$add_remedy" ] \
    && ! grep -q 'build-bin-pkg' "$add_qh/global/quickpack.yaml" 2>/dev/null \
    && [ ! -e "$add_qh/global/quickpack.lock" ] \
    && [ ! -e "$add_bin/demo-cli" ] \
    && (cd "$empty_cwd" && PATH="$qpk_shim_dir:$PATH" HOME="$add_home" QUICKPACK_HOME="$add_qh" QPK_INSTALL_DIR="$add_bin" \
        sh -c "$add_remedy" >"$work/out.log" 2>&1) \
    && [ -L "$add_bin/demo-cli" ] \
    && [ "$("$add_bin/demo-cli")" = "built-bin-ok" ]; then
    # Re-add with changed build command while unapproved must refuse pre-publish and preserve live v1.
    sed -i.bak 's/built-bin-ok/built-bin-v2/' "$build_bin_pkg/quickpack.yaml" && rm -f "$build_bin_pkg/quickpack.yaml.bak"
    readd_rc=0
    (cd "$empty_cwd" && HOME="$add_home" QUICKPACK_HOME="$add_qh" QPK_INSTALL_DIR="$add_bin" \
        "$qpk" add "path:$build_bin_pkg" >"$work/out.log" 2>&1) || readd_rc=$?
    if [ "$readd_rc" -ne 0 ] && [ "$("$add_bin/demo-cli")" = "built-bin-ok" ]; then
        note_pass
    else
        note_fail "add-readd-preserves-v1" "unapproved re-add clobbered live v1 (readd_rc=$readd_rc)"
    fi
else
    note_fail "add-builds-and-remedy" "qpk add unapproved refusal or pasted remedy failed (rc=$add_unapproved_rc remedy='$add_remedy' log=$(tr '\n' ' ' <"$work/add-unapproved.log"))"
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
    "$qpk" approve -g "path:$upd_built_pkg" >"$work/out.log" 2>&1) \
    && (cd "$empty_cwd" && HOME="$ub_home" QUICKPACK_HOME="$ub_qh" QPK_INSTALL_DIR="$ub_bin" \
        "$qpk" add "path:$upd_built_pkg" >"$work/out.log" 2>&1) \
    && [ -L "$ub_bin/demo-cli" ] \
    && [ "$("$ub_bin/demo-cli")" = "built-v1" ]; then
    sed -i.bak 's/version: 0.1.0/version: 0.2.0/' "$upd_built_pkg/quickpack.yaml" && rm -f "$upd_built_pkg/quickpack.yaml.bak"
    printf 'v2\n' >"$upd_built_pkg/version.txt"
    # Unapproved update must refuse pre-publish leaving v1 working, and print exact pasteable remedy.
    upd_unapproved_rc=0
    (cd "$empty_cwd" && HOME="$ub_home" QUICKPACK_HOME="$ub_qh" QPK_INSTALL_DIR="$ub_bin" \
        "$qpk" update -g upd-built-pkg >"$work/upd-unapproved.log" 2>&1) || upd_unapproved_rc=$?
    upd_remedy=$(grep -E '^[[:space:]]+qpk approve -g --update upd-built-pkg && qpk update -g upd-built-pkg$' "$work/upd-unapproved.log" | head -n 1 | sed 's/^[[:space:]]*//' || true)
    if [ "$upd_unapproved_rc" -ne 0 ] \
        && grep -q 'BuildApprovalRequired' "$work/upd-unapproved.log" \
        && [ -n "$upd_remedy" ] \
        && [ "$("$ub_bin/demo-cli")" = "built-v1" ] \
        && (cd "$empty_cwd" && PATH="$qpk_shim_dir:$PATH" HOME="$ub_home" QUICKPACK_HOME="$ub_qh" QPK_INSTALL_DIR="$ub_bin" \
            sh -c "$upd_remedy" >"$work/out.log" 2>&1) \
        && [ -L "$ub_bin/demo-cli" ] \
        && [ "$("$ub_bin/demo-cli")" = "built-v2" ]; then
        note_pass
    else
        note_fail "update-builds-bin-target" "qpk update -g unapproved refusal or pasted remedy failed (rc=$upd_unapproved_rc remedy='$upd_remedy' log: $(tr '\n' ' ' <"$work/upd-unapproved.log"))"
    fi
else
    note_fail "update-builds-bin-target-setup" "initial built install of upd-built-pkg v1 failed (log: $(tr '\n' ' ' <"$work/out.log"))"
fi

# 25. #1624 (row 8): `qpk lock -g` and project-scope `qpk lock` must only write quickpack.lock
#     and NEVER publish an unbuilt generation or overwrite the live built `.quickpack/` tree
#     (nor flip build_mode to no-build).
lock_home="$work/lock-nopub-home"
lock_qh="$work/lock-nopub-qh"
lock_bin="$work/lock-nopub-dir"
mkdir -p "$lock_home" "$lock_qh" "$lock_bin"
printf 'v1\n' >"$upd_built_pkg/version.txt"
sed -i.bak 's/version: 0.2.0/version: 0.1.0/' "$upd_built_pkg/quickpack.yaml" && rm -f "$upd_built_pkg/quickpack.yaml.bak"
if (cd "$empty_cwd" && HOME="$lock_home" QUICKPACK_HOME="$lock_qh" QPK_INSTALL_DIR="$lock_bin" \
    "$qpk" approve -g "path:$upd_built_pkg" >"$work/out.log" 2>&1) \
    && (cd "$empty_cwd" && HOME="$lock_home" QUICKPACK_HOME="$lock_qh" QPK_INSTALL_DIR="$lock_bin" \
        "$qpk" add "path:$upd_built_pkg" >"$work/out.log" 2>&1) \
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

# 27. #1624 (row 8 project scope): `qpk lock` in a project updates quickpack.lock without
#     touching `.quickpack/`, keeps `build_mode: build`, and `qpk verify` reports lock-ahead mismatch.
printf 'v2-change\n' >"$proj_pkg/extra.txt"
verify_ahead_rc=0
if (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qh" "$qpk" lock >"$work/out.log" 2>&1) \
    && [ -f "$proj_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ] \
    && ! grep -q 'build_mode: no-build' "$proj_dir/quickpack.lock"; then
    (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qh" "$qpk" verify >"$work/out.log" 2>&1) || verify_ahead_rc=$?
    if [ "$verify_ahead_rc" -ne 0 ]; then
        note_pass
    else
        note_fail "project-lock-ahead-verify" "qpk verify did not report mismatch after qpk lock advanced lockfile ahead of .quickpack/"
    fi
else
    note_fail "project-lock-no-publish" "project qpk lock clobbered built tree or downgraded build_mode"
fi
rm -f "$proj_pkg/extra.txt"

# 28. #1624 (rows 2 & 7, D5): `--no-build` refuses in user scope on built `bin:` targets
#     with CommandNotBuilt and the step that builds them (preserving live v1 and `build_mode: build`), while project-scope
#     `--no-build` succeeds, prints skipped-build notice, preserves `build_mode: build`, and
#     allows both warm and cold `install --frozen` afterward.
nb_inst_rc=0
nb_upd_rc=0
(cd "$empty_cwd" && HOME="$lock_home" QUICKPACK_HOME="$lock_qh" QPK_INSTALL_DIR="$lock_bin" \
    "$qpk" install -g --no-build >"$work/nb-inst.log" 2>&1) || nb_inst_rc=$?
(cd "$empty_cwd" && HOME="$lock_home" QUICKPACK_HOME="$lock_qh" QPK_INSTALL_DIR="$lock_bin" \
    "$qpk" update -g --no-build upd-built-pkg >"$work/nb-upd.log" 2>&1) || nb_upd_rc=$?
nb_step='qpk: upd-built-pkg is not built, and this command runs no builds; run `qpk update -g upd-built-pkg`, which builds it'
if [ "$nb_inst_rc" -ne 0 ] && grep -Fqx "$nb_step" "$work/nb-inst.log" && [ "$(tail -n 1 "$work/nb-inst.log")" = "error: CommandNotBuilt" ] \
    && [ "$nb_upd_rc" -ne 0 ] && grep -Fqx "$nb_step" "$work/nb-upd.log" && [ "$(tail -n 1 "$work/nb-upd.log")" = "error: CommandNotBuilt" ] \
    && [ "$("$lock_bin/demo-cli")" = "built-v1" ] \
    && ! grep -q 'build_mode: no-build' "$lock_qh/global/quickpack.lock" \
    && (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qh" "$qpk" lock >"$work/nb-lock.log" 2>&1) \
    && (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qh" "$qpk" install --no-build >"$work/nb-proj.log" 2>&1) \
    && grep -q 'skipped build' "$work/nb-proj.log" \
    && ! grep -q 'build_mode: no-build' "$proj_dir/quickpack.lock" \
    && (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qh" "$qpk" install --frozen >"$work/nb-warm.log" 2>&1) \
    && [ -f "$proj_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ] \
    && rm -rf "$proj_dir/.quickpack" \
    && (cd "$proj_dir" && HOME="$proj_home" QUICKPACK_HOME="$proj_qh" "$qpk" install --frozen >"$work/nb-cold.log" 2>&1) \
    && [ -f "$proj_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ]; then
    note_pass
else
    note_fail "no-build-policy-d5" "D5 --no-build policy failed (nb_inst_rc=$nb_inst_rc nb_upd_rc=$nb_upd_rc inst=$(tr '\n' ' ' <"$work/nb-inst.log") upd=$(tr '\n' ' ' <"$work/nb-upd.log") warm=$(tr '\n' ' ' <"$work/nb-warm.log") cold=$(tr '\n' ' ' <"$work/nb-cold.log"))"
fi

# 29. #1624 (row 12 & D2): `cd $QUICKPACK_HOME/global && qpk rollback` (without `-g`) reconciles
#     command links back to v1 and removes v2-only commands.
rb_pkg="$work/rb-bin-pkg"
mkdir -p "$rb_pkg/bin"
cat >"$rb_pkg/quickpack.yaml" <<'EOF'
package:
  name: rb-bin-pkg
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  rb-v1: bin/v1
EOF
cat >"$rb_pkg/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
printf '#!/bin/sh\necho rb-v1\n' >"$rb_pkg/bin/v1"
printf '#!/bin/sh\necho rb-v2\n' >"$rb_pkg/bin/v2"
chmod 0755 "$rb_pkg/bin/v1" "$rb_pkg/bin/v2"
rb_home="$work/rb-home"
rb_qh="$work/rb-qh"
rb_bin="$work/rb-bin"
mkdir -p "$rb_home" "$rb_qh" "$rb_bin"
if (cd "$empty_cwd" && HOME="$rb_home" QUICKPACK_HOME="$rb_qh" QPK_INSTALL_DIR="$rb_bin" \
    "$qpk" install "path:$rb_pkg" >"$work/out.log" 2>&1) \
    && [ "$("$rb_bin/rb-v1")" = "rb-v1" ]; then
    cat >"$rb_pkg/quickpack.yaml" <<'EOF'
package:
  name: rb-bin-pkg
  version: 0.2.0
  kind: lib
  license: Apache-2.0
bin:
  rb-v2: bin/v2
EOF
    if (cd "$empty_cwd" && HOME="$rb_home" QUICKPACK_HOME="$rb_qh" QPK_INSTALL_DIR="$rb_bin" \
        "$qpk" update -g rb-bin-pkg >"$work/out.log" 2>&1) \
        && [ "$("$rb_bin/rb-v2")" = "rb-v2" ] \
        && [ ! -L "$rb_bin/rb-v1" ] \
        && (cd "$rb_qh/global" && HOME="$rb_home" QUICKPACK_HOME="$rb_qh" QPK_INSTALL_DIR="$rb_bin" \
            "$qpk" rollback >"$work/out.log" 2>&1) \
        && [ -L "$rb_bin/rb-v1" ] \
        && [ "$("$rb_bin/rb-v1")" = "rb-v1" ] \
        && [ ! -e "$rb_bin/rb-v2" ] && [ ! -L "$rb_bin/rb-v2" ]; then
        note_pass
    else
        note_fail "rollback-reconciles-user-scope" "cd global && qpk rollback failed to reconcile links back to v1 (log: $(tr '\n' ' ' <"$work/out.log"))"
    fi
else
    note_fail "rollback-reconciles-setup" "rollback test setup failed"
fi

# 30. #1624 (row 14 & D2): `cd $QUICKPACK_HOME/global && qpk clean` (without `-g`) removes
#     all ledger-owned command symlinks and never touches user-owned files.
printf '#!/bin/sh\necho user-tool\n' >"$rb_bin/user-tool"
chmod 0755 "$rb_bin/user-tool"
if (cd "$rb_qh/global" && HOME="$rb_home" QUICKPACK_HOME="$rb_qh" QPK_INSTALL_DIR="$rb_bin" \
    "$qpk" clean >"$work/out.log" 2>&1) \
    && [ ! -e "$rb_qh/global/.quickpack" ] \
    && [ ! -e "$rb_bin/rb-v1" ] && [ ! -L "$rb_bin/rb-v1" ] \
    && [ "$("$rb_bin/user-tool")" = "user-tool" ]; then
    note_pass
else
    note_fail "clean-unlinks-user-scope" "cd global && qpk clean left dangling symlink or touched user-owned file"
fi

# 31. #1624 (D3): transitive dependencies declaring `bin:` are NEVER linked into user bin dir.
trans_leaf="$work/trans-leaf"
trans_root="$work/trans-root"
mkdir -p "$trans_leaf/bin" "$trans_root/bin"
cat >"$trans_leaf/quickpack.yaml" <<'EOF'
package:
  name: trans-leaf
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  leaf-cmd: bin/leaf-cmd
EOF
cat >"$trans_leaf/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
printf '#!/bin/sh\necho leaf\n' >"$trans_leaf/bin/leaf-cmd"
chmod 0755 "$trans_leaf/bin/leaf-cmd"
cat >"$trans_root/quickpack.yaml" <<EOF
package:
  name: trans-root
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  root-cmd: bin/root-cmd
libs:
  trans-leaf:
    source: path
    path: $trans_leaf
EOF
cat >"$trans_root/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
printf '#!/bin/sh\necho root\n' >"$trans_root/bin/root-cmd"
chmod 0755 "$trans_root/bin/root-cmd"
d3_home="$work/d3-home"
d3_qh="$work/d3-qh"
d3_bin="$work/d3-bin"
mkdir -p "$d3_home" "$d3_qh" "$d3_bin"
if (cd "$empty_cwd" && HOME="$d3_home" QUICKPACK_HOME="$d3_qh" QPK_INSTALL_DIR="$d3_bin" \
    "$qpk" install "path:$trans_root" >"$work/out.log" 2>&1) \
    && [ -L "$d3_bin/root-cmd" ] \
    && [ "$("$d3_bin/root-cmd")" = "root" ] \
    && [ ! -e "$d3_bin/leaf-cmd" ] && [ ! -L "$d3_bin/leaf-cmd" ] \
    && ! grep -q 'leaf-cmd' "$d3_qh/global/.qpk-bin-links.tsv"; then
    note_pass
else
    note_fail "transitive-bin-not-linked-d3" "D3 violated: transitive bin: command was linked or root-cmd failed"
fi

# 32. #1624 (row 4 & row 9): forced full-walk on `install --weight` and clean-path `remove`
#     preserve sibling built commands in user scope and unlink removed commands.
rw_drop="$work/rw-drop"
rw_weight="$work/rw-weight"
mkdir -p "$rw_drop/bin" "$rw_weight"
cat >"$rw_drop/quickpack.yaml" <<'EOF'
package:
  name: rw-drop
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  drop-cmd: bin/drop-cmd
EOF
cat >"$rw_drop/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
printf '#!/bin/sh\necho drop\n' >"$rw_drop/bin/drop-cmd"
chmod 0755 "$rw_drop/bin/drop-cmd"
printf 'weights-data\n' >"$rw_weight/model.bin"
cat >"$rw_weight/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
r49_home="$work/r49-home"
r49_qh="$work/r49-qh"
r49_bin="$work/r49-bin"
mkdir -p "$r49_home" "$r49_qh" "$r49_bin"
if (cd "$empty_cwd" && HOME="$r49_home" QUICKPACK_HOME="$r49_qh" QPK_INSTALL_DIR="$r49_bin" \
    "$qpk" approve -g "path:$upd_built_pkg" >"$work/out.log" 2>&1) \
    && (cd "$empty_cwd" && HOME="$r49_home" QUICKPACK_HOME="$r49_qh" QPK_INSTALL_DIR="$r49_bin" \
        "$qpk" install "path:$upd_built_pkg" >"$work/out.log" 2>&1) \
    && (cd "$empty_cwd" && HOME="$r49_home" QUICKPACK_HOME="$r49_qh" QPK_INSTALL_DIR="$r49_bin" \
        "$qpk" install "path:$rw_drop" >"$work/out.log" 2>&1) \
    && [ "$("$r49_bin/demo-cli")" = "built-v1" ] \
    && [ "$("$r49_bin/drop-cmd")" = "drop" ]; then
    # Add an optional weight to global manifest and remove .quickpack to force cross-section full walk on --weight.
    cat >>"$r49_qh/global/quickpack.yaml" <<EOF

weights:
  opt-w:
    source: path
    path: $rw_weight
    optional: true
EOF
    rm -rf "$r49_qh/global/.quickpack/libs/rw-drop"
    if (cd "$empty_cwd" && HOME="$r49_home" QUICKPACK_HOME="$r49_qh" QPK_INSTALL_DIR="$r49_bin" \
        "$qpk" install -g --weight opt-w >"$work/out.log" 2>&1) \
        && [ "$("$r49_bin/demo-cli")" = "built-v1" ] \
        && [ -f "$r49_qh/global/.quickpack/weights/opt-w/model.bin" ]; then
        # Now corrupt live store with an unexpected dir to force clean-path remove of rw-drop.
        mkdir -p "$r49_qh/global/.quickpack/libs/unexpected-cross"
        if (cd "$empty_cwd" && HOME="$r49_home" QUICKPACK_HOME="$r49_qh" QPK_INSTALL_DIR="$r49_bin" \
            "$qpk" remove -g rw-drop >"$work/out.log" 2>&1) \
            && [ ! -e "$r49_bin/drop-cmd" ] && [ ! -L "$r49_bin/drop-cmd" ] \
            && [ "$("$r49_bin/demo-cli")" = "built-v1" ]; then
            note_pass
        else
            note_fail "clean-remove-preserves-built-row9" "clean-path remove did not preserve demo-cli or unlink drop-cmd (log: $(tr '\n' ' ' <"$work/out.log"))"
        fi
    else
        note_fail "weight-fullwalk-preserves-built-row4" "install --weight full walk lost built demo-cli (log: $(tr '\n' ' ' <"$work/out.log"))"
    fi
else
    note_fail "row4-row9-setup" "row 4/9 test setup failed"
fi

# 33. #1624 (rows 1 & 13) + #1628 point 2: crash between publish and reconcile leaves
#     .qpk-bins-dirty (repaired by `qpk recover` and retries post-publish conflict), and
#     ENOSPC on post-publish shared-store maintenance leaves commands linked and manifest written.
qpk_fault="${2:-$(dirname "$qpk")/qpk-fault-cli}"
if [ -x "$qpk_fault" ]; then
    flt_home="$work/flt-home"
    flt_qh="$work/flt-qh"
    flt_bin="$work/flt-bin"
    mkdir -p "$flt_home" "$flt_qh" "$flt_bin"
    # 33a: full disk after publish (#1628 point 2) must NOT leave commands unlinked or manifest unwritten.
    if (cd "$empty_cwd" && HOME="$flt_home" QUICKPACK_HOME="$flt_qh" QPK_INSTALL_DIR="$flt_bin" \
        "$qpk" approve -g "path:$upd_built_pkg" >"$work/out.log" 2>&1) \
        && (cd "$empty_cwd" && HOME="$flt_home" QUICKPACK_HOME="$flt_qh" QPK_INSTALL_DIR="$flt_bin" \
            QPK_TEST_FAILPOINT=enospc:post-publish-store "$qpk_fault" install --rebuild "path:$upd_built_pkg" >"$work/enospc.log" 2>&1) \
        && grep -q 'upd-built-pkg' "$flt_qh/global/quickpack.yaml" \
        && [ -L "$flt_bin/demo-cli" ] \
        && [ "$("$flt_bin/demo-cli")" = "built-v1" ]; then
        note_pass
    else
        note_fail "enospc-after-publish-1628" "full disk after publish aborted manifest write or left demo-cli unlinked (log: $(tr '\n' ' ' <"$work/enospc.log"))"
    fi

    # 33a2: a failed history cleanup after an install and a failed report after a rollback are notes (#1809).
    ac_dir="$work/after-commit"
    mkdir -p "$ac_dir" "$work/ac-home" "$work/ac-qh"
    printf 'package:\n  name: ac\n  version: 0.1.0\n' >"$ac_dir/quickpack.yaml"
    ac_run() { (cd "$ac_dir" && HOME="$work/ac-home" QUICKPACK_HOME="$work/ac-qh" "$@"); }
    if ac_run env QPK_TEST_FAILPOINT=enospc:history-cleanup "$qpk_fault" add "path:$pkg_dir" >"$work/ac1.log" 2>&1 \
        && grep -Fq 'to repair, run: qpk gc' "$work/ac1.log" \
        && grep -Fq 'hello-pkg' "$ac_dir/quickpack.yaml" \
        && ac_run "$qpk" gc >"$work/out.log" 2>&1 \
        && ac_run "$qpk" remove hello-pkg >"$work/out.log" 2>&1 \
        && ac_run env QPK_TEST_FAILPOINT=enospc:rollback-report "$qpk_fault" rollback >"$work/ac2.log" 2>&1 \
        && grep -Fq 'to repair, run: qpk verify' "$work/ac2.log" \
        && [ -d "$ac_dir/.quickpack/libs/hello-pkg" ]; then
        note_pass
    else
        note_fail "after-commit-notes" "a step after the commit failed the command (log: $(cat "$work"/ac[12].log | tr '\n' ' '))"
    fi

    # 33b: crash between publish and reconcile leaves .qpk-bins-dirty; conflict repeats until cleared;
    #      `qpk recover` reconciles links and clears .qpk-bins-dirty.
    cr_pkg="$work/cr-bin-pkg"
    mkdir -p "$cr_pkg/bin"
    cat >"$cr_pkg/quickpack.yaml" <<'EOF'
package:
  name: cr-bin-pkg
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  cr-v1: bin/v1
EOF
    cat >"$cr_pkg/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
    printf '#!/bin/sh\necho cr-v1\n' >"$cr_pkg/bin/v1"
    printf '#!/bin/sh\necho cr-v2\n' >"$cr_pkg/bin/v2"
    chmod 0755 "$cr_pkg/bin/v1" "$cr_pkg/bin/v2"
    cr_home="$work/cr-home"
    cr_qh="$work/cr-qh"
    cr_bin="$work/cr-bin"
    mkdir -p "$cr_home" "$cr_qh" "$cr_bin"
    crash_rc=0
    conflict1_rc=0
    conflict2_rc=0
    if (cd "$empty_cwd" && HOME="$cr_home" QUICKPACK_HOME="$cr_qh" QPK_INSTALL_DIR="$cr_bin" \
        "$qpk" install "path:$cr_pkg" >"$work/out.log" 2>&1) \
        && [ "$("$cr_bin/cr-v1")" = "cr-v1" ]; then
        cat >"$cr_pkg/quickpack.yaml" <<'EOF'
package:
  name: cr-bin-pkg
  version: 0.2.0
  kind: lib
  license: Apache-2.0
bin:
  cr-v2: bin/v2
EOF
        (cd "$empty_cwd" && HOME="$cr_home" QUICKPACK_HOME="$cr_qh" QPK_INSTALL_DIR="$cr_bin" \
            QPK_TEST_FAILPOINT=crash:after-publish-before-bins "$qpk_fault" update -g cr-bin-pkg >"$work/out.log" 2>&1) || crash_rc=$?
        # Plant a conflicting user file at cr-v2 before recovery.
        printf '#!/bin/sh\necho external\n' >"$cr_bin/cr-v2"
        chmod 0755 "$cr_bin/cr-v2"
        (cd "$cr_qh/global" && HOME="$cr_home" QUICKPACK_HOME="$cr_qh" QPK_INSTALL_DIR="$cr_bin" \
            "$qpk" recover >"$work/clash1.log" 2>&1) || conflict1_rc=$?
        (cd "$cr_qh/global" && HOME="$cr_home" QUICKPACK_HOME="$cr_qh" QPK_INSTALL_DIR="$cr_bin" \
            "$qpk" recover >"$work/clash2.log" 2>&1) || conflict2_rc=$?
        rm -f "$cr_bin/cr-v2"
        if [ "$crash_rc" -eq 86 ] \
            && [ "$conflict1_rc" -ne 0 ] && grep -q 'ForeignCommandExists' "$work/clash1.log" \
            && [ "$conflict2_rc" -ne 0 ] && grep -q 'ForeignCommandExists' "$work/clash2.log" \
            && [ -f "$cr_qh/global/.qpk-bins-dirty" ] \
            && (cd "$cr_qh/global" && HOME="$cr_home" QUICKPACK_HOME="$cr_qh" QPK_INSTALL_DIR="$cr_bin" \
                "$qpk" recover >"$work/rec-ok.log" 2>&1) \
            && [ ! -e "$cr_qh/global/.qpk-bins-dirty" ] \
            && [ -L "$cr_bin/cr-v2" ] && [ "$("$cr_bin/cr-v2")" = "cr-v2" ] \
            && [ ! -e "$cr_bin/cr-v1" ] && [ ! -L "$cr_bin/cr-v1" ]; then
            note_pass
        else
            note_fail "crash-after-publish-recover" "crash/conflict recovery failed (crash_rc=$crash_rc c1=$conflict1_rc c2=$conflict2_rc rec=$(tr '\n' ' ' <"$work/rec-ok.log"))"
        fi
    else
        note_fail "crash-after-publish-setup" "crash recovery test setup failed"
    fi
fi

# 34. Build-state single-decider table across {lock, install, install --no-build,
#     install --frozen, update, rollback} (warm & cold), 1-byte tampered unbuilt tree
#     failing closed with HashMismatch, and stale pre-fix lockfile (`built: false` under
#     `build_mode: build`) failing with ResolutionDrift naming `qpk lock`.
bs_dir="$work/bs-proj"
bs_home="$work/bs-home"
bs_qh="$work/bs-qh"
mkdir -p "$bs_dir" "$bs_home" "$bs_qh"
cat >"$bs_dir/quickpack.yaml" <<EOF
package:
  name: bs-consumer
  version: 0.1.0
  license: Apache-2.0
libs:
  proj-built-lib:
    source: path
    path: $proj_pkg
EOF
bs_ok=1
if (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" approve proj-built-lib >"$work/out.log" 2>&1) \
    && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install >"$work/out.log" 2>&1) \
    && [ -f "$bs_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ] \
    && [ -f "$bs_dir/.quickpack/.qpk-receipt" ] \
    && grep -q 'built: true' "$bs_dir/quickpack.lock"; then
    cp "$bs_dir/quickpack.lock" "$work/bs-base.lock"
    # 34a. `qpk lock` preserves byte-identical lockfile; warm & cold `--frozen` pass.
    if ! ( (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" lock >"$work/out.log" 2>&1) \
        && cmp -s "$work/bs-base.lock" "$bs_dir/quickpack.lock" \
        && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --frozen >"$work/out.log" 2>&1) \
        && rm -rf "$bs_dir/.quickpack" \
        && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --frozen >"$work/out.log" 2>&1) \
        && [ -f "$bs_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ] ); then
        bs_ok=0; note_fail "build-state-lock" "qpk lock drifted lockfile or broke warm/cold --frozen"
    fi
    # 34b. `install --no-build` keeps byte-identical lockfile, writes no receipt, `verify` fails closed,
    #      1-byte tamper in unbuilt tree fails `--frozen` with HashMismatch, clean unbuilt tree builds on warm `--frozen`.
    if [ "$bs_ok" -eq 1 ]; then
        nb_verify_rc=0
        tamper_rc=0
        if (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --no-build >"$work/out.log" 2>&1) \
            && cmp -s "$work/bs-base.lock" "$bs_dir/quickpack.lock" \
            && [ ! -e "$bs_dir/.quickpack/.qpk-receipt" ] \
            && [ ! -e "$bs_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ]; then
            (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" verify >"$work/bs-v.log" 2>&1) || nb_verify_rc=$?
            # Tamper 1 byte in unbuilt LICENSE (preserving length): warm --frozen MUST fail closed with HashMismatch.
            cp "$bs_dir/.quickpack/libs/proj-built-lib/LICENSE" "$work/bs-lic.bak"
            chmod 644 "$bs_dir/.quickpack/libs/proj-built-lib/LICENSE"
            printf 'X' | dd of="$bs_dir/.quickpack/libs/proj-built-lib/LICENSE" bs=1 count=1 conv=notrunc 2>/dev/null
            (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --frozen >"$work/bs-tamper.log" 2>&1) || tamper_rc=$?
            cp "$work/bs-lic.bak" "$bs_dir/.quickpack/libs/proj-built-lib/LICENSE"
            if [ "$nb_verify_rc" -eq 0 ] \
                || [ "$tamper_rc" -eq 0 ] || ! grep -q 'HashMismatch' "$work/bs-tamper.log" \
                || ! (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --frozen >"$work/out.log" 2>&1) \
                || [ ! -f "$bs_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ] \
                || ! cmp -s "$work/bs-base.lock" "$bs_dir/quickpack.lock"; then
                bs_ok=0; note_fail "build-state-nobuild-tamper" "nb_verify_rc=$nb_verify_rc tamper_rc=$tamper_rc tamper_log=$(tr '\n' ' ' <"$work/bs-tamper.log")"
            fi
        else
            bs_ok=0; note_fail "build-state-nobuild" "install --no-build mutated lockfile or wrote receipt"
        fi
    fi
    # 34c. Unfiltered `update` keeps byte-identical lockfile; warm & cold `--frozen` pass.
    if [ "$bs_ok" -eq 1 ]; then
        if ! ( (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" update >"$work/out.log" 2>&1) \
            && cmp -s "$work/bs-base.lock" "$bs_dir/quickpack.lock" \
            && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --frozen >"$work/out.log" 2>&1) \
            && [ -f "$bs_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ] \
            && rm -rf "$bs_dir/.quickpack" \
            && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --frozen >"$work/out.log" 2>&1) \
            && [ -f "$bs_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ] ); then
            bs_ok=0; note_fail "build-state-update" "unfiltered update drifted lockfile or broke warm/cold --frozen"
        fi
    fi
    # 34d. `rollback`: built -> `--no-build` -> `rollback` restores the built generation. A rollback to one that
    #      is not built works too, says so, and the next `install` builds it (#1801).
    if [ "$bs_ok" -eq 1 ]; then
        if (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --no-build >"$work/out.log" 2>&1) \
            && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" rollback >"$work/out.log" 2>&1) \
            && [ -f "$bs_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ]; then
            # shellcheck disable=SC2016  # the backticks are part of the message
            if ! ( (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --no-build >"$work/out.log" 2>&1) \
                && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install >"$work/out.log" 2>&1) \
                && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" rollback >"$work/bs-rb2.log" 2>&1) \
                && grep -Fq 'proj-built-lib is not built; run `qpk install`' "$work/bs-rb2.log" \
                && [ ! -e "$bs_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ] \
                && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install >"$work/out.log" 2>&1) \
                && [ -f "$bs_dir/.quickpack/libs/proj-built-lib/built/artifact.txt" ] ); then
                bs_ok=0; note_fail "build-state-rollback-unbuilt" "rollback to a generation that is not built failed or did not say so"
            fi
        else
            bs_ok=0; note_fail "build-state-rollback" "rollback from --no-build to built generation failed"
        fi
    fi
    # 34e. Stale pre-fix lockfile (`build_mode: build` with `built: true` removed and a valid
    #      pre-fix `qpk-resolution-v5` fingerprint) fails warm `--frozen`, cold `--frozen`, and
    #      `verify` with ResolutionDrift naming `qpk lock` (NOT HashMismatch), and `qpk lock` repairs it.
    if [ "$bs_ok" -eq 1 ]; then
        qs_run_python_block python3 - "$work/bs-base.lock" "$bs_dir/quickpack.lock" "$proj_pkg" <<'PY'
import hashlib, struct, sys

base_lock_path, out_lock_path, proj_pkg = sys.argv[1], sys.argv[2], sys.argv[3]
base_text = open(base_lock_path).read()
project = (
    "schema: 1\n"
    "package:\n"
    "  name: bs-consumer\n"
    "  version: 0.1.0\n"
    "  license: Apache-2.0\n"
    "\n"
    "libs:\n"
    "  proj-built-lib:\n"
    "    source: path\n"
    f"    path: {proj_pkg}\n"
)
recipes = hashlib.sha256(b"").digest()

def compute_res(text: str) -> str:
    lines = text.splitlines()
    sec_key = next(ln.strip().rstrip(":").strip('"') for ln in lines if ln.startswith("  ") and not ln.startswith("    ") and ln.strip().endswith(":"))
    build_mode = next(ln.split(":", 1)[1].strip().strip('"') for ln in lines if ln.startswith("    build_mode:"))
    pkg_start = next(i for i, ln in enumerate(lines) if ln == "    packages:")
    pkg_block = "\n".join(ln[4:] for ln in lines[pkg_start:]) + "\n"
    h = hashlib.sha256()
    for field in (b"qpk-resolution-v5", project.encode(), sec_key.encode(), build_mode.encode(), recipes, pkg_block.encode()):
        h.update(struct.pack("<Q", len(field)))
        h.update(field)
    return h.hexdigest()

live_res = next(ln.split(":", 1)[1].strip().strip('"') for ln in base_text.splitlines() if ln.startswith("    resolution:"))
assert compute_res(base_text) == live_res, f"resolution helper mismatch: got={compute_res(base_text)} want={live_res}"

stale_lines = [ln for ln in base_text.splitlines() if ln.strip() != "built: true"]
stale_res = compute_res("\n".join(stale_lines) + "\n")
stale_valid = [
    f'    resolution: "{stale_res}"' if ln.startswith("    resolution:") else ln
    for ln in stale_lines
]
open(out_lock_path, "w").write("\n".join(stale_valid) + "\n")
PY
        stale_warm_rc=0
        stale_verify_rc=0
        stale_cold_rc=0
        (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --frozen >"$work/stale-warm.log" 2>&1) || stale_warm_rc=$?
        (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" verify >"$work/stale-verify.log" 2>&1) || stale_verify_rc=$?
        rm -rf "$bs_dir/.quickpack"
        (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --frozen >"$work/stale-cold.log" 2>&1) || stale_cold_rc=$?
        if [ "$stale_warm_rc" -ne 0 ] && grep -q 'qpk lock' "$work/stale-warm.log" && grep -q 'ResolutionDrift' "$work/stale-warm.log" && ! grep -q 'HashMismatch' "$work/stale-warm.log" \
            && [ "$stale_verify_rc" -ne 0 ] && grep -q 'qpk lock' "$work/stale-verify.log" && grep -q 'ResolutionDrift' "$work/stale-verify.log" && ! grep -q 'HashMismatch' "$work/stale-verify.log" \
            && [ "$stale_cold_rc" -ne 0 ] && grep -q 'qpk lock' "$work/stale-cold.log" && grep -q 'ResolutionDrift' "$work/stale-cold.log" && ! grep -q 'HashMismatch' "$work/stale-cold.log" \
            && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" lock >"$work/out.log" 2>&1) \
            && cmp -s "$work/bs-base.lock" "$bs_dir/quickpack.lock" \
            && (cd "$bs_dir" && HOME="$bs_home" QUICKPACK_HOME="$bs_qh" "$qpk" install --frozen >"$work/out.log" 2>&1); then
            note_pass
        else
            note_fail "build-state-stale-lock" "stale lock check failed (warm=$stale_warm_rc verify=$stale_verify_rc cold=$stale_cold_rc w=$(tr '\n' ' ' <"$work/stale-warm.log") v=$(tr '\n' ' ' <"$work/stale-verify.log") c=$(tr '\n' ' ' <"$work/stale-cold.log"))"
        fi
    fi
else
    note_fail "build-state-setup" "build-state table setup failed"
fi

# 35. Transitive build approval: printed remedy for `qpk install path:<root>` approves
#     builds in `<root>`'s dependency closure (re-runnable idempotently), and
#     `qpk approve --update <root>` approves transitive builds for `<root>`.
tba_leaf="$work/tba-leaf"
tba_root="$work/tba-root"
mkdir -p "$tba_leaf" "$tba_root/bin"
cat >"$tba_leaf/quickpack.yaml" <<'EOF'
package:
  name: tba-leaf
  version: 0.1.0
  kind: lib
  license: Apache-2.0
entrypoints:
  default:
    library: built/artifact.txt
    symbol: demo_entry
    build: mkdir -p built && printf 'leaf-v1\n' > built/artifact.txt
EOF
cat >"$tba_leaf/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
cat >"$tba_root/quickpack.yaml" <<EOF
package:
  name: tba-root
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  tba-cli: bin/tba-cli
libs:
  tba-leaf:
    source: path
    path: $tba_leaf
EOF
cat >"$tba_root/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
printf '#!/bin/sh\necho tba-ok\n' >"$tba_root/bin/tba-cli"
chmod 0755 "$tba_root/bin/tba-cli"
tba_home="$work/tba-home"
tba_qh="$work/tba-qh"
tba_bin="$work/tba-bin"
tba_shim="$work/tba-shim"
mkdir -p "$tba_home" "$tba_qh" "$tba_bin" "$tba_shim"
ln -sf "$qpk" "$tba_shim/qpk"
tba_rc1=0
(cd "$empty_cwd" && HOME="$tba_home" QUICKPACK_HOME="$tba_qh" QPK_INSTALL_DIR="$tba_bin" \
    "$qpk" install "path:$tba_root" </dev/null >"$work/tba1.log" 2>&1) || tba_rc1=$?
tba_remedy=$(grep -E '^[[:space:]]+qpk approve' "$work/tba1.log" | head -n1 | sed 's/^[[:space:]]*//')
if [ "$tba_rc1" -ne 0 ] && [ -n "$tba_remedy" ] \
    && (cd "$empty_cwd" && HOME="$tba_home" QUICKPACK_HOME="$tba_qh" QPK_INSTALL_DIR="$tba_bin" PATH="$tba_shim:$PATH" \
        sh -c "$tba_remedy" </dev/null >"$work/tba2.log" 2>&1) \
    && (cd "$empty_cwd" && HOME="$tba_home" QUICKPACK_HOME="$tba_qh" QPK_INSTALL_DIR="$tba_bin" PATH="$tba_shim:$PATH" \
        sh -c "$tba_remedy" </dev/null >"$work/tba3.log" 2>&1) \
    && [ "$("$tba_bin/tba-cli")" = "tba-ok" ]; then
    # Mutate leaf source and verify `qpk approve -g --update tba-root && qpk update -g tba-root` works.
    printf 'v2-leaf\n' >"$tba_leaf/extra.txt"
    if (cd "$empty_cwd" && HOME="$tba_home" QUICKPACK_HOME="$tba_qh" QPK_INSTALL_DIR="$tba_bin" \
        "$qpk" approve -g --update tba-root </dev/null >"$work/tba4.log" 2>&1) \
        && (cd "$empty_cwd" && HOME="$tba_home" QUICKPACK_HOME="$tba_qh" QPK_INSTALL_DIR="$tba_bin" \
            "$qpk" update -g tba-root </dev/null >"$work/tba5.log" 2>&1) \
        && [ "$("$tba_bin/tba-cli")" = "tba-ok" ]; then
        note_pass
    else
        note_fail "transitive-approve-update" "approve --update failed to approve transitive build (log: $(tr '\n' ' ' <"$work/tba4.log") $(tr '\n' ' ' <"$work/tba5.log"))"
    fi
else
    note_fail "transitive-approve-spec" "printed remedy failed for transitive build (rc1=$tba_rc1 remedy=$tba_remedy log2=$(tr '\n' ' ' <"$work/tba2.log") log3=$(tr '\n' ' ' <"$work/tba3.log"))"
fi

# 36. `cd $QUICKPACK_HOME/global && qpk gc` passes home env to openGenerationWrite,
#     reconciling `.qpk-bins-dirty` and restoring user-scope command links.
gc_home="$work/gc-home"
gc_qh="$work/gc-qh"
gc_bin="$work/gc-bin"
mkdir -p "$gc_home" "$gc_qh" "$gc_bin"
if (cd "$empty_cwd" && HOME="$gc_home" QUICKPACK_HOME="$gc_qh" QPK_INSTALL_DIR="$gc_bin" \
    "$qpk" install "path:$rw_drop" >"$work/out.log" 2>&1) \
    && [ "$("$gc_bin/drop-cmd")" = "drop" ]; then
    rm -f "$gc_bin/drop-cmd"
    : >"$gc_qh/global/.qpk-bins-dirty"
    if (cd "$gc_qh/global" && HOME="$gc_home" QUICKPACK_HOME="$gc_qh" QPK_INSTALL_DIR="$gc_bin" \
        "$qpk" gc >"$work/gc-dirty.log" 2>&1) \
        && [ ! -e "$gc_qh/global/.qpk-bins-dirty" ] \
        && [ -L "$gc_bin/drop-cmd" ] \
        && [ "$("$gc_bin/drop-cmd")" = "drop" ]; then
        note_pass
    else
        note_fail "gc-reconciles-bins-dirty" "cd global && qpk gc did not reconcile .qpk-bins-dirty (log: $(tr '\n' ' ' <"$work/gc-dirty.log"))"
    fi
else
    note_fail "gc-reconciles-setup" "gc dirty test setup failed"
fi

# 37. `qpk approve quickdevice` inside a project whose quickpack.yaml declares `quickdevice`
#     approves the locked pin instead of expanding the first-party short name.
qd_pkg="$work/local-qd"
qd_proj="$work/qd-proj"
qd_home="$work/qd-home"
qd_qh="$work/qd-qh"
mkdir -p "$qd_pkg" "$qd_proj" "$qd_home" "$qd_qh"
cat >"$qd_pkg/quickpack.yaml" <<'EOF'
package:
  name: quickdevice
  version: 0.1.0
  kind: lib
  license: Apache-2.0
entrypoints:
  default:
    library: built/qd.txt
    symbol: qd_init
    build: mkdir -p built && printf 'local-qd-pin\n' > built/qd.txt
EOF
cat >"$qd_pkg/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
cat >"$qd_proj/quickpack.yaml" <<EOF
package:
  name: qd-consumer
  version: 0.1.0
  license: Apache-2.0
libs:
  quickdevice:
    source: path
    path: $qd_pkg
EOF
if (cd "$qd_proj" && HOME="$qd_home" QUICKPACK_HOME="$qd_qh" "$qpk" approve quickdevice >"$work/qd-app.log" 2>&1) \
    && (cd "$qd_proj" && HOME="$qd_home" QUICKPACK_HOME="$qd_qh" "$qpk" install >"$work/qd-inst.log" 2>&1) \
    && [ -f "$qd_proj/.quickpack/libs/quickdevice/built/qd.txt" ] \
    && [ "$(cat "$qd_proj/.quickpack/libs/quickdevice/built/qd.txt")" = "local-qd-pin" ]; then
    note_pass
else
    note_fail "approve-short-name-locked-pin" "qpk approve quickdevice did not approve declared local pin (app=$(tr '\n' ' ' <"$work/qd-app.log") inst=$(tr '\n' ' ' <"$work/qd-inst.log"))"
fi

# 37b. Short-name alias (`qsrv` -> declared `quickserve` local path): on a fresh checkout with
#      a committed `build_mode: build` lock, `qpk approve qsrv` resolves to the declared
#      `quickserve` dependency rather than expanding the remote short name, and `qpk install --frozen`
#      builds and materializes the locked local pin.
qsrv_home="$work/qsrv-home"
qsrv_qh_author="$work/qsrv-qh-author"
qsrv_qh="$work/qsrv-qh"
qsrv_pkg="$work/qsrv-local-pkg"
qsrv_proj="$work/qsrv-proj"
mkdir -p "$qsrv_home" "$qsrv_qh_author" "$qsrv_qh" "$qsrv_pkg" "$qsrv_proj"
cat >"$qsrv_pkg/quickpack.yaml" <<'EOF'
package:
  name: quickserve
  version: 0.1.0
  kind: lib
  license: Apache-2.0
entrypoints:
  default:
    library: built/qsrv.txt
    symbol: qsrv_init
    build: mkdir -p built && printf 'local-qsrv-pin\n' > built/qsrv.txt
EOF
cat >"$qsrv_pkg/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
cat >"$qsrv_proj/quickpack.yaml" <<EOF
package:
  name: qsrv-consumer
  version: 0.1.0
  license: Apache-2.0
libs:
  quickserve:
    source: path
    path: $qsrv_pkg
EOF
: >"$work/qsrv-lock.log"
: >"$work/qsrv-app.log"
: >"$work/qsrv-inst.log"
if (cd "$qsrv_proj" && HOME="$qsrv_home" QUICKPACK_HOME="$qsrv_qh_author" "$qpk" approve quickserve >"$work/qsrv-lock.log" 2>&1) \
    && (cd "$qsrv_proj" && HOME="$qsrv_home" QUICKPACK_HOME="$qsrv_qh_author" "$qpk" install >>"$work/qsrv-lock.log" 2>&1) \
    && rm -rf "$qsrv_proj/.quickpack" "$qsrv_proj/.qpk-history" \
    && (cd "$qsrv_proj" && HOME="$qsrv_home" QUICKPACK_HOME="$qsrv_qh" "$qpk" approve qsrv >"$work/qsrv-app.log" 2>&1) \
    && (cd "$qsrv_proj" && HOME="$qsrv_home" QUICKPACK_HOME="$qsrv_qh" "$qpk" install --frozen >"$work/qsrv-inst.log" 2>&1) \
    && [ -f "$qsrv_proj/.quickpack/libs/quickserve/built/qsrv.txt" ] \
    && [ "$(cat "$qsrv_proj/.quickpack/libs/quickserve/built/qsrv.txt")" = "local-qsrv-pin" ]; then
    note_pass
else
    note_fail "approve-qsrv-alias-locked-pin" "qpk approve qsrv did not approve declared local quickserve pin (lock=$(tr '\n' ' ' <"$work/qsrv-lock.log") app=$(tr '\n' ' ' <"$work/qsrv-app.log") inst=$(tr '\n' ' ' <"$work/qsrv-inst.log"))"
fi

# 38. Rows 4 & 9 missing approval: forced full-walk `install -g --weight` and clean-path
#     `remove -g` fail closed with BuildApprovalRequired without mutating live store or bins.
rm -rf "$r49_qh/approvals"
r49_w_rc=0
r49_rm_rc=0
# Re-install rw-drop first (still needs no build), then remove demo-cli's approval and force full walks.
if (cd "$empty_cwd" && HOME="$r49_home" QUICKPACK_HOME="$r49_qh" QPK_INSTALL_DIR="$r49_bin" \
    "$qpk" install "path:$rw_drop" >"$work/out.log" 2>&1) \
    && [ "$("$r49_bin/demo-cli")" = "built-v1" ] \
    && [ "$("$r49_bin/drop-cmd")" = "drop" ]; then
    rm -rf "$r49_qh/global/.quickpack/libs/rw-drop"
    (cd "$empty_cwd" && HOME="$r49_home" QUICKPACK_HOME="$r49_qh" QPK_INSTALL_DIR="$r49_bin" \
        "$qpk" install -g --weight opt-w </dev/null >"$work/r49-w-noapp.log" 2>&1) || r49_w_rc=$?
    mkdir -p "$r49_qh/global/.quickpack/libs/unexpected-cross2"
    (cd "$empty_cwd" && HOME="$r49_home" QUICKPACK_HOME="$r49_qh" QPK_INSTALL_DIR="$r49_bin" \
        "$qpk" remove -g rw-drop </dev/null >"$work/r49-rm-noapp.log" 2>&1) || r49_rm_rc=$?
    if [ "$r49_w_rc" -ne 0 ] && grep -q 'BuildApprovalRequired' "$work/r49-w-noapp.log" \
        && [ "$r49_rm_rc" -ne 0 ] && grep -q 'BuildApprovalRequired' "$work/r49-rm-noapp.log" \
        && [ "$("$r49_bin/demo-cli")" = "built-v1" ] \
        && [ -L "$r49_bin/drop-cmd" ] \
        && grep -q 'rw-drop' "$r49_qh/global/quickpack.yaml"; then
        note_pass
    else
        note_fail "row4-row9-missing-approval" "missing approval did not fail closed (w_rc=$r49_w_rc rm_rc=$r49_rm_rc w=$(tr '\n' ' ' <"$work/r49-w-noapp.log") rm=$(tr '\n' ' ' <"$work/r49-rm-noapp.log"))"
    fi
else
    note_fail "row4-row9-missing-approval-setup" "row 4/9 missing-approval setup failed"
fi

# 39. Rows 12 & 14 explicit `-g`: `qpk rollback -g` and `qpk clean -g` from outside global dir.
rbg_home="$work/rbg-home"
rbg_qh="$work/rbg-qh"
rbg_bin="$work/rbg-bin"
mkdir -p "$rbg_home" "$rbg_qh" "$rbg_bin"
cat >"$rb_pkg/quickpack.yaml" <<'EOF'
package:
  name: rb-bin-pkg
  version: 0.1.0
  kind: lib
  license: Apache-2.0
bin:
  rb-v1: bin/v1
EOF
if (cd "$empty_cwd" && HOME="$rbg_home" QUICKPACK_HOME="$rbg_qh" QPK_INSTALL_DIR="$rbg_bin" \
    "$qpk" install "path:$rb_pkg" >"$work/out.log" 2>&1) \
    && [ "$("$rbg_bin/rb-v1")" = "rb-v1" ]; then
    cat >"$rb_pkg/quickpack.yaml" <<'EOF'
package:
  name: rb-bin-pkg
  version: 0.2.0
  kind: lib
  license: Apache-2.0
bin:
  rb-v2: bin/v2
EOF
    printf '#!/bin/sh\necho keep-me\n' >"$rbg_bin/keep-me"
    chmod 0755 "$rbg_bin/keep-me"
    if (cd "$empty_cwd" && HOME="$rbg_home" QUICKPACK_HOME="$rbg_qh" QPK_INSTALL_DIR="$rbg_bin" \
        "$qpk" update -g rb-bin-pkg >"$work/out.log" 2>&1) \
        && [ "$("$rbg_bin/rb-v2")" = "rb-v2" ] \
        && (cd "$empty_cwd" && HOME="$rbg_home" QUICKPACK_HOME="$rbg_qh" QPK_INSTALL_DIR="$rbg_bin" \
            "$qpk" rollback -g >"$work/out.log" 2>&1) \
        && [ "$("$rbg_bin/rb-v1")" = "rb-v1" ] \
        && [ ! -e "$rbg_bin/rb-v2" ] && [ ! -L "$rbg_bin/rb-v2" ] \
        && (cd "$empty_cwd" && HOME="$rbg_home" QUICKPACK_HOME="$rbg_qh" QPK_INSTALL_DIR="$rbg_bin" \
            "$qpk" clean -g >"$work/out.log" 2>&1) \
        && [ ! -e "$rbg_qh/global/.quickpack" ] \
        && [ ! -e "$rbg_bin/rb-v1" ] && [ ! -L "$rbg_bin/rb-v1" ] \
        && [ "$("$rbg_bin/keep-me")" = "keep-me" ]; then
        note_pass
    else
        note_fail "rollback-g-and-clean-g" "explicit rollback -g or clean -g failed (log: $(tr '\n' ' ' <"$work/out.log"))"
    fi
else
    note_fail "rollback-g-and-clean-g-setup" "rollback -g / clean -g test setup failed"
fi

# `qslv` is a second link to `qsrv` (#1996). The fixture takes the `bin:` map of the real
# quickserve manifest. Both links come and go together, also by the short name `qslv`.
qslv_home="$work/qslv-home"
qslv_qh="$work/qslv-qh"
qslv_bin="$work/qslv-bin"
qslv_pkg="$work/qslv-src/quickserve" # qpk names a `path:` package after its folder.
mkdir -p "$qslv_home" "$qslv_qh" "$qslv_bin" "$qslv_pkg/zig-out/bin"
{
    printf 'package:\n  name: quickserve\n  version: 0.1.0\n  kind: lib\n  license: Apache-2.0\n'
    awk '/^bin:/ {p=1; print; next} p && /^[^ ]/ {exit} p && NF' "$repo_root/packages/quickserve/quickpack.yaml"
} >"$qslv_pkg/quickpack.yaml"
echo 'Apache License, Version 2.0' >"$qslv_pkg/LICENSE"
printf '#!/bin/sh\necho "qsrv stub $*"\n' >"$qslv_pkg/zig-out/bin/qsrv"
chmod 0755 "$qslv_pkg/zig-out/bin/qsrv"
if (cd "$empty_cwd" && HOME="$qslv_home" QUICKPACK_HOME="$qslv_qh" QPK_INSTALL_DIR="$qslv_bin" \
    "$qpk" install "path:$qslv_pkg" >"$work/out.log" 2>&1) \
    && [ -L "$qslv_bin/qsrv" ] && [ -L "$qslv_bin/qslv" ] \
    && [ "$(readlink "$qslv_bin/qsrv")" = "$(readlink "$qslv_bin/qslv")" ] \
    && [ "$("$qslv_bin/qslv" --version)" = "qsrv stub --version" ] \
    && (cd "$empty_cwd" && HOME="$qslv_home" QUICKPACK_HOME="$qslv_qh" QPK_INSTALL_DIR="$qslv_bin" \
        "$qpk" uninstall qslv >"$work/out.log" 2>&1) \
    && [ ! -L "$qslv_bin/qsrv" ] && [ ! -L "$qslv_bin/qslv" ]; then
    note_pass
else
    note_fail "qslv-second-link" "qsrv and qslv were not linked to one file, or not both removed"
fi

# After a change of QPK_INSTALL_DIR, uninstall also removes the links in the old folder, and only
# the links that qpk made there (#2029).
move_home="$work/move-home"
move_qh="$work/move-qh"
move_old="$work/move-old"
move_new="$work/move-new"
mkdir -p "$move_home" "$move_qh" "$move_old" "$move_new"
if (cd "$empty_cwd" && HOME="$move_home" QUICKPACK_HOME="$move_qh" QPK_INSTALL_DIR="$move_old" \
    "$qpk" install "path:$pkg_dir" >"$work/out.log" 2>&1) \
    && [ -L "$move_old/hello-cmd" ] \
    && ln -s "$(readlink "$move_old/hello-cmd")" "$move_old/my-own" \
    && (cd "$empty_cwd" && HOME="$move_home" QUICKPACK_HOME="$move_qh" QPK_INSTALL_DIR="$move_new" \
        "$qpk" uninstall hello-pkg >"$work/out.log" 2>&1) \
    && [ ! -L "$move_old/hello-cmd" ] && [ -L "$move_old/my-own" ]; then
    note_pass
else
    note_fail "changed-install-dir" "the link in the old folder stayed, or a link of the user went"
fi

# An old folder that qpk cannot change does not stop a command, and a later one removes the link.
if [ "$(id -u)" -ne 0 ]; then
    move() {
        (cd "$empty_cwd" && HOME="$move_home" QUICKPACK_HOME="$move_qh" QPK_INSTALL_DIR="$1" "$qpk" "${@:2}" >"$work/out.log" 2>&1)
    }
    cp -R "$pkg_dir" "$work/later-pkg"
    sed 's/hello-/later-/' "$pkg_dir/quickpack.yaml" >"$work/later-pkg/quickpack.yaml"
    if move "$move_old" install "path:$pkg_dir" \
        && chmod 0555 "$move_old" \
        && move "$move_new" uninstall hello-pkg \
        && [ -L "$move_old/hello-cmd" ] \
        && assert_contains "read-only-old-dir" "a later command tries again" \
        && assert_contains "read-only-old-dir" "$move_qh/global/.qpk-bin-links.tsv" \
        && chmod 0755 "$move_old" \
        && move "$move_new" install "path:$work/later-pkg" \
        && [ ! -L "$move_old/hello-cmd" ] && [ -L "$move_new/later-cmd" ]; then
        note_pass
    else
        note_fail "read-only-old-dir" "an old folder that qpk cannot change stopped the command, or its link was forgotten"
    fi
    chmod 0755 "$move_old"
fi

# A package from a subfolder of its repository that also installs the quickpack.yaml of the
# repository (#2061): the commands are those of the package, and a second install keeps them.
sub_home="$work/sub-home"
sub_qh="$work/sub-qh"
sub_bin="$work/sub-bin"
sub_repo="$work/sub-repo"
mkdir -p "$sub_home" "$sub_qh/global" "$sub_bin" "$sub_repo/packages/subtool/bin"
echo 'Apache License, Version 2.0' >"$sub_repo/LICENSE"
printf 'package:\n  name: whole-repo\n  version: 9.0.0\n  license: Apache-2.0\n' >"$sub_repo/quickpack.yaml"
printf 'package:\n  name: subtool\n  version: 0.1.0\n  kind: lib\n  license: Apache-2.0\nbin:\n  subtool: bin/subtool\n' \
    >"$sub_repo/packages/subtool/quickpack.yaml"
printf '#!/bin/sh\necho subtool-runs\n' >"$sub_repo/packages/subtool/bin/subtool"
chmod 0755 "$sub_repo/packages/subtool/bin/subtool"
git -C "$sub_repo" init -q -b main
git -C "$sub_repo" add -A
git -C "$sub_repo" -c user.email=test@example.invalid -c user.name=fixture commit -q --no-gpg-sign -m subtool
cat >"$sub_qh/global/quickpack.yaml" <<YAML
package:
  name: global
  version: 0.1.0
libs:
  subtool:
    source: git
    url: https://example.invalid/subtool.git
    rev: "$(git -C "$sub_repo" rev-parse HEAD)"
    subdir: packages/subtool
    files:
      - LICENSE
      - quickpack.yaml
      - packages/subtool
YAML
sub_qpk() {
    (cd "$empty_cwd" && HOME="$sub_home" QUICKPACK_HOME="$sub_qh" QPK_INSTALL_DIR="$sub_bin" \
        GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.file://$sub_repo.insteadOf" \
        GIT_CONFIG_VALUE_0=https://example.invalid/subtool.git "$qpk" "$@" >"$work/out.log" 2>&1)
}
if sub_qpk lock -g && sub_qpk install -g && [ "$("$sub_bin/subtool" 2>&1)" = "subtool-runs" ]; then
    note_pass
else
    note_fail "subfolder-package-command" "the command of a package in a subfolder was not linked"
fi
if sub_qpk install -g && [ "$("$sub_bin/subtool" 2>&1)" = "subtool-runs" ]; then
    note_pass
else
    note_fail "subfolder-package-command-kept" "a second install did not keep the command"
fi

# A package whose own quickpack.yaml cannot be read is refused by name, before anything is installed.
mkdir -p "$sub_repo/packages/broken"
echo 'Apache License, Version 2.0' >"$sub_repo/packages/broken/LICENSE"
printf 'package:\n  name: "broken\n' >"$sub_repo/packages/broken/quickpack.yaml"
git -C "$sub_repo" add -A
git -C "$sub_repo" -c user.email=test@example.invalid -c user.name=fixture commit -q --no-gpg-sign -m broken
cat >"$sub_qh/global/quickpack.yaml" <<YAML
package:
  name: global
  version: 0.1.0
libs:
  broken:
    source: git
    url: https://example.invalid/subtool.git
    rev: "$(git -C "$sub_repo" rev-parse HEAD)"
    subdir: packages/broken
YAML
if sub_qpk lock -g; then
    note_fail "broken-package-manifest" "a package with an unreadable quickpack.yaml was accepted"
elif assert_contains "broken-package-manifest" "cannot read quickpack.yaml of 'broken'"; then
    note_pass
fi

# The command that a message names repairs the state, for the packages of the user and for a project (#2090).
rem_pkg="$work/rem-pkg"
mkdir -p "$rem_pkg"
printf 'package:\n  name: rem-pkg\n  version: 0.1.0\n  kind: lib\n  license: Apache-2.0\nentrypoints:\n  default:\n    library: built/ok\n    symbol: rem_init\n    build: mkdir -p built && echo ok > built/ok\n' >"$rem_pkg/quickpack.yaml"
echo 'Apache License, Version 2.0' >"$rem_pkg/LICENSE"
mkdir -p "$work/rem-home" "$work/rem-qh" "$work/rem-bin" "$work/rem-path" "$work/rem-project"
# The messages say `qpk`; the program under test can have another name.
ln -s "$qpk" "$work/rem-path/qpk"
rem_qpk() {
    (cd "$rem_cwd" && HOME="$work/rem-home" QUICKPACK_HOME="$work/rem-qh" QPK_INSTALL_DIR="$work/rem-bin" \
        PATH="$work/rem-path:$PATH" "$@" >"$work/out.log" 2>&1)
}
rem_pass() {
    echo "PASS remedy-$1$rem_g"
    note_pass
}
# `rem_check <case> <reason> <command>`: `qpk verify` fails with the reason and names the command;
# the command repairs the state.
rem_check() {
    if rem_qpk "$qpk" verify $rem_g; then
        note_fail "remedy-$1$rem_g" "qpk verify accepted the broken state"
    elif assert_contains "remedy-$1$rem_g" "$2" && assert_contains "remedy-$1$rem_g" "\`$3\`"; then
        if rem_qpk sh -c "$3" && rem_qpk "$qpk" verify $rem_g; then
            rem_pass "$1"
        else
            note_fail "remedy-$1$rem_g" "$3 did not repair the state"
        fi
    fi
}
printf 'package:\n  name: rem-project\n  version: 0.1.0\n' >"$work/rem-project/quickpack.yaml"
for rem_g in -g ""; do
    if [ -n "$rem_g" ]; then
        rem_cwd=$empty_cwd rem_dir="$work/rem-qh/global" rem_s=" -g"
    else
        rem_cwd="$work/rem-project" rem_dir="$work/rem-project" rem_s=""
    fi
    if ! { rem_qpk "$qpk" add $rem_g --no-install "path:$rem_pkg" && rem_qpk "$qpk" lock $rem_g \
        && rem_qpk "$qpk" approve $rem_g rem-pkg && rem_qpk "$qpk" install $rem_g --no-build; }; then
        note_fail "remedy-setup$rem_g" "the setup failed"
        continue
    fi
    if [ -n "$rem_g" ]; then
        # Without -g in a folder without a project, qpk works on the packages of the user: the note says -g.
        if ! rem_qpk "$qpk" install --no-build "path:$rem_pkg"; then
            note_fail "remedy-no-project" "the install without a project failed"
        elif assert_contains "remedy-no-project" "skipped build" \
            && assert_contains "remedy-no-project" "run \`qpk install -g\`"; then
            rem_pass no-project
        fi
    fi

    # Nothing is built yet, so in a v4 lock both digests are the same.
    awk '/^version: 5$/ { print "version: 4"; next }
        /^ +build_mode: / { next }
        /^ +prepared_sha256: / { line = $0; sub(/prepared_sha256/, "sha256", line); print line }
        { print }' "$rem_dir/quickpack.lock" >"$work/rem.lock"
    cp "$work/rem.lock" "$rem_dir/quickpack.lock"
    rem_check old-lock "is a v4 lockfile" "qpk lock$rem_s"

    rem_built="$rem_dir/.quickpack/libs/rem-pkg/built/ok"
    if ! rem_qpk "$qpk" install $rem_g --no-build || [ -e "$rem_built" ]; then
        note_fail "remedy-not-built$rem_g" "install --no-build failed, or built the package"
    elif assert_contains "remedy-not-built$rem_g" "skipped build for 'rem-pkg'" \
        && assert_contains "remedy-not-built$rem_g" "run \`qpk install$rem_s\`"; then
        if rem_qpk sh -c "qpk install$rem_s" && [ -e "$rem_built" ] && rem_qpk "$qpk" verify $rem_g; then
            rem_pass not-built
        else
            note_fail "remedy-not-built$rem_g" "qpk install$rem_s did not build the package"
        fi
    fi

    if [ -x "$qpk_fault" ]; then
        rem_rc=0
        rem_qpk env QPK_TEST_FAILPOINT=crash:pending "$qpk_fault" install $rem_g --rebuild || rem_rc=$?
        if [ "$rem_rc" -ne 86 ]; then
            note_fail "remedy-interrupted$rem_g" "the install ended with $rem_rc, not at the crash"
        else
            rem_check interrupted "RecoveryRequired" "qpk recover$rem_s"
        fi
    fi
done

echo "test-qpk-bin-and-user-install: $pass_count passed, $fail_count failed"
[ "$fail_count" -eq 0 ]
