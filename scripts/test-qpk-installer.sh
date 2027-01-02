#!/usr/bin/env bash
# Native staging rehearsal. Run after package-qpk.sh in a clean checkout,
# or pass `--from-source-only` (E3, #905) to exercise only the source-archive
# `--from-source` build without requiring a prebuilt binary release tarball.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"

make_stamped_installer() {
  # The installer with the public key file $2 in place of the built-in keys.
  local out_path="$1"
  local pub_key="$2"
  qs_run_python_block python3 - "$PWD/scripts/install-qpk.sh" "$out_path" "$pub_key" <<'PY'
import os, re, sys
from pathlib import Path
src = Path(sys.argv[1]).read_text(encoding='utf-8')
dst = Path(sys.argv[2])
key = Path(sys.argv[3]).read_text(encoding='utf-8').strip()
out, n = re.subn(r"(?ms)^release_keys = '''\n.*?^'''", lambda _: f"release_keys = '''\n{key}\n'''", src)
assert n == 1, 'failed to replace release_keys'
dst.write_text(out, encoding='utf-8')
os.chmod(dst, 0o755)
PY
}

make_key() {
  ssh-keygen -q -t ed25519 -N '' -C 'installer test' -f "$1" </dev/null
}

# Lists and signs the files of the release folder $1 with the key $2, as `qpk publish` does.
list_and_sign() {
  cp "$2.pub" "$1/release.pub"
  (
    cd "$1"
    shasum -a 256 -- *.tar.gz provenance.json install-qpk.sh release.pub > SHA256SUMS
    shasum -a 256 -c SHA256SUMS >/dev/null
  )
  # ssh-keygen would ask before it replaces a signature.
  rm -f "$1/SHA256SUMS.sig"
  ssh-keygen -q -Y sign -n qpk-release -f "$2" "$1/SHA256SUMS" </dev/null
}

run_from_source_rehearsal() {
  local work_dir="$1"
  local rel_dir="$2"
  local ver="$3"
  local dev_ver="$4"
  local install_dir="$5"
  local key="$6"
  local rev_commit="$7"
  local archive_name="$8" # quickpack-<version>-bootstrap, or the name in an older release

  scripts/qpk-source-archive.sh --check-workflow
  scripts/qpk-source-archive.sh "$rel_dir/$archive_name.tar.gz"
  printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","commit":"%s","zig":"0.17.1","quickdevice":"%s"}\n' "$ver" "$rev_commit" "$dev_ver" > "$rel_dir/provenance.json"
  cp scripts/install-qpk.sh "$rel_dir/install-qpk.sh"
  list_and_sign "$rel_dir" "$key"
  # The real installer refuses the key of this test.
  if QPK_INSTALL_DIR="$install_dir" \
      scripts/install-qpk.sh --release-dir "$rel_dir" --version "$ver" --from-source >/dev/null 2>&1; then
    echo "unexpected success: install-qpk.sh accepted a key that is not built in" >&2
    exit 1
  fi
  local stamped_inst="$work_dir/install-qpk-from-source-test.sh"
  make_stamped_installer "$stamped_inst" "$key.pub"
  QPK_INSTALL_DIR="$install_dir" "$stamped_inst" --release-dir "$rel_dir" --version "$ver" --from-source
  local qpk_out dev_out
  qpk_out="$("$install_dir/qpk" --version 2>&1)"
  dev_out="$("$install_dir/quickdevice" --version 2>&1)"
  grep -Fq "qpk $ver" <<< "$qpk_out"
  grep -Fq "quickdevice $dev_ver" <<< "$dev_out"
  mkdir -p "$work_dir/host-rev-check"
  (
    cd "$work_dir/host-rev-check"
    "$install_dir/qpk" init host-rev-check
    QPK_DEVICE=apple-m4 "$install_dir/qpk" add backend:metal --endpoint metal --no-install
    grep -Fq "rev: $rev_commit" quickpack.yaml
    if grep -Fq "rev: main" quickpack.yaml; then
      echo "from-source qpk resolved backend:metal to main instead of $rev_commit" >&2
      exit 1
    fi
  )
  echo "PASS E3 --from-source rehearsal: qpk $ver + quickdevice $dev_ver built from source archive ($work_dir)"
}

if [[ "${1:-}" == "--from-source-only" ]]; then
  version=$(awk '/^  version: / {print $2; exit}' packages/quickpack/quickpack.yaml)
  device=$(awk '/^  version: / {print $2; exit}' packages/quickdevice/quickpack.yaml)
  commit=$(git rev-parse HEAD)
  work=$(cd "$(mktemp -d)" && pwd -P)
  trap 'rm -rf "$work"' EXIT
  export HOME="$work/home"
  mkdir -p "$HOME"
  unset ZDOTDIR XDG_CONFIG_HOME QPK_NO_MODIFY_PATH || true
  release="$work/staged source release"
  install_dir="$work/bin with spaces"
  mkdir -p "$release" "$install_dir"
  make_key "$work/release-key"
  # The release has the source archive of the package too. It holds only its own folder, so it cannot build alone.
  git archive --format=tar.gz -o "$release/quickpack-$version-source.tar.gz" HEAD:packages/quickpack
  run_from_source_rehearsal "$work" "$release" "$version" "$device" "$install_dir" "$work/release-key" "$commit" "quickpack-$version-bootstrap"
else
version=${1:?version}
target=${2:?target}
case "$(uname -s)-$(uname -m)/$target" in
  Darwin-arm64/darwin-arm64|Linux-aarch64/linux-arm64|Linux-x86_64/linux-x86_64) ;;
  *) echo "Native host required for $target" >&2; exit 1 ;;
esac
work=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$work"' EXIT
export HOME="$work/home"
mkdir -p "$HOME"
unset ZDOTDIR XDG_CONFIG_HOME QPK_NO_MODIFY_PATH || true
export QPK_INSTALL_DIR="$work/bin with spaces"
release="$work/staged release"
mkdir -p "$release" "$QPK_INSTALL_DIR"
name="qpk-$version-$target.tar.gz"
cp "zig-out/packages/$name" "$release/"
scripts/qpk-source-archive.sh --check-workflow
scripts/qpk-source-archive.sh "$release/quickpack-$version-bootstrap.tar.gz"
device=$(awk '/^  version: / {print $2; exit}' packages/quickdevice/quickpack.yaml)
commit=$(git rev-parse HEAD)
printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","commit":"%s","zig":"0.17.1","quickdevice":"%s"}\n' "$version" "$commit" "$device" > "$release/provenance.json"
cp "$release/provenance.json" "$work/provenance.valid.json"
make_key "$work/release-key"
make_key "$work/other-key"
cp scripts/install-qpk.sh "$release/install-qpk.sh"
TEST_INSTALLER="$work/install-qpk-test.sh"
make_stamped_installer "$TEST_INSTALLER" "$work/release-key.pub"
sign_release() {
  list_and_sign "$release" "$work/release-key"
}
install_staged() {
  "$TEST_INSTALLER" --release-dir "$release" --version "$version"
}
check_tool_versions() {
  local dir="$1" qpk_out dev_out
  qpk_out="$("$dir/qpk" --version 2>&1)"
  dev_out="$("$dir/quickdevice" --version 2>&1)"
  grep -Fq "qpk $version" <<< "$qpk_out"
  grep -Fq "quickdevice $device" <<< "$dev_out"
}
# Every failed run goes through here: it must end without a Python traceback. The bad cases are
# collected, so that one run of this test names all of them.
tracebacks='' wrong_messages='' unexpected_successes=''
expect_refusal() {
  refusal_status=0
  refusal=$("$@" 2>&1) || refusal_status=$?
  printf '%s\n' "$refusal"
  if [[ $refusal_status -eq 0 ]]; then unexpected_successes+=" $case_name"; fi
  if grep -Fq Traceback <<< "$refusal"; then tracebacks+=" $case_name"; fi
}
expect_message() {
  if grep -Fq -- "$1" <<< "$refusal"; then return; fi
  echo "$case_name: expected '$1'" >&2
  wrong_messages+=" $case_name"
}
expect_failure() {
  expect_refusal "$TEST_INSTALLER" --release-dir "$release" --version "$version" "$@"
  for tool in qpk quickdevice; do cmp "$work/$tool" "$QPK_INSTALL_DIR/$tool"; done
}
sign_release
install_staged
for tool in qpk quickdevice; do
  printf 'previous %s\n' "$tool" > "$work/$tool"
  cp "$work/$tool" "$QPK_INSTALL_DIR/$tool"
done
# Force the second activation to fail after replacing the companion.
rm "$QPK_INSTALL_DIR/qpk"
mkdir "$QPK_INSTALL_DIR/qpk"
case_name=activation-failure
expect_refusal install_staged
cmp "$work/quickdevice" "$QPK_INSTALL_DIR/quickdevice"
rmdir "$QPK_INSTALL_DIR/qpk"
cp "$work/qpk" "$QPK_INSTALL_DIR/qpk"
# scripts/test-qpk-installer-stop.py has all cases of the signature. These show that the installed tools stay.
case_name=untrusted-publisher
list_and_sign "$release" "$work/other-key"
expect_failure
expect_message 'SHA256SUMS is not signed by a key of quicksilver-ai'
sign_release
case_name=signature
printf bad > "$release/SHA256SUMS.sig"
expect_failure
expect_message 'has no SSH signature'
sign_release
case_name='key-not-built-in'
expect_refusal scripts/install-qpk.sh --release-dir "$release" --version "$version"
expect_message 'SHA256SUMS is not signed by a key of quicksilver-ai'
for tool in qpk quickdevice; do cmp "$work/$tool" "$QPK_INSTALL_DIR/$tool"; done
# The PATH of this run has only what the installer needs before its first download.
case_name=missing-curl
bare_bin="$work/bare-bin"
mkdir "$bare_bin"
for tool in python3 uname ssh-keygen; do
  # shellcheck disable=SC2016  # the written script expands $@
  printf '#!/bin/sh\nexec "%s" "$@"\n' "$(command -v "$tool")" > "$bare_bin/$tool"
  chmod +x "$bare_bin/$tool"
done
expect_refusal env PATH="$bare_bin" scripts/install-qpk.sh --version "$version"
expect_message 'curl was not found'
case_name=missing-release-file
mv "$release/SHA256SUMS.sig" "$work/SHA256SUMS.sig"
expect_failure
expect_message 'install-qpk.sh: unexpected error: FileNotFoundError: '
mv "$work/SHA256SUMS.sig" "$release/SHA256SUMS.sig"
case_name=tampered-source
bootstrap_archive="$release/quickpack-$version-bootstrap.tar.gz"
mv "$bootstrap_archive" "$work/original.tar.gz"
head -c 40 "$work/original.tar.gz" > "$bootstrap_archive"
expect_failure --from-source
rm "$bootstrap_archive"
case_name=two-source-archives
# A release before 0.7.8 has no bootstrap archive. Its source archive has one of two names.
source_archive="$release/quickpack-$version-source.tar.gz"
mv "$work/original.tar.gz" "$source_archive"
cp "$source_archive" "$release/qpk-$version-source.tar.gz"
sign_release
expect_failure --from-source
expect_message 'expected one source archive in the release, found 2'
case_name=no-source-archive
# An archive of another package does not count.
rm "$release/qpk-$version-source.tar.gz"
mv "$source_archive" "$release/quickserve-$version-source.tar.gz"
sign_release
expect_failure --from-source
expect_message 'expected one source archive in the release, found 0'
mv "$release/quickserve-$version-source.tar.gz" "$source_archive"
sign_release
case_name=partial
head -c 40 "zig-out/packages/$name" > "$release/$name"
expect_failure
case_name=wrong-architecture
# A signed package with an incompatible executable must fail native validation.
mkdir "$work/wrong"
tar -xzf "zig-out/packages/$name" -C "$work/wrong" quickdevice
printf '\177ELF\002\001\001\000\000\000\000\000\000\000\000\000\002\000\363\000' > "$work/wrong/qpk"
chmod +x "$work/wrong/qpk"
COPYFILE_DISABLE=1 tar -czf "$release/$name" -C "$work/wrong" qpk quickdevice
sign_release
expect_failure
case_name=script-masquerading-as-cli
printf '#!/bin/sh\necho "qpk %s"\n' "$version" > "$work/wrong/qpk"
COPYFILE_DISABLE=1 tar -czf "$release/$name" -C "$work/wrong" qpk quickdevice
sign_release
expect_failure
case_name=program-does-not-run
# A cut executable keeps its valid header, and the system cannot run it.
tar -xzOf "zig-out/packages/$name" qpk > "$work/whole-qpk"
head -c 16384 "$work/whole-qpk" > "$work/wrong/qpk"
COPYFILE_DISABLE=1 tar -czf "$release/$name" -C "$work/wrong" qpk quickdevice
sign_release
expect_failure
expect_message 'the new qpk does not run on this machine'
case_name=program-says-why-it-does-not-run
# As on a Linux without glibc: the program starts, says why it stops, and exits with 127.
cat > "$work/no-library.c" <<'C'
#include <stdio.h>
int main(void) {
  fputs("first line\nqpk: error while loading shared libraries: libc.so.6\n\n", stderr);
  return 127;
}
C
"${ZIG:-zig}" cc -o "$work/wrong/qpk" "$work/no-library.c"
COPYFILE_DISABLE=1 tar -czf "$release/$name" -C "$work/wrong" qpk quickdevice
sign_release
expect_failure
expect_message 'qpk exited with 127: qpk: error while loading shared libraries: libc.so.6'
if [[ $target == linux-* ]]; then expect_message 'the new qpk does not run on this machine (the Linux archives need glibc)'; fi
case_name=unsafe-archive
rm "$work/wrong/qpk"
ln -s /bin/sh "$work/wrong/qpk"
COPYFILE_DISABLE=1 tar -czf "$release/$name" -C "$work/wrong" qpk quickdevice
sign_release
expect_failure
case_name=wrong-toolchain
ZIG=/usr/bin/false expect_failure --from-source
expect_message 'source install requires Zig 0.17.1'
case_name=source-build-fails
# shellcheck disable=SC2016  # the written script expands $1
printf '#!/bin/sh\ntest "$1" = version && echo 0.17.1\n' > "$work/zig-no-build"
chmod +x "$work/zig-no-build"
ZIG="$work/zig-no-build" expect_failure --from-source
expect_message 'the build from source failed'
case_name=missing-provenance-commit
printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","zig":"0.17.1","quickdevice":"%s"}\n' "$version" "$device" > "$release/provenance.json"
sign_release
expect_failure --from-source
case_name=malformed-provenance-commit
printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","commit":"main","zig":"0.17.1","quickdevice":"%s"}\n' "$version" "$device" > "$release/provenance.json"
sign_release
expect_failure --from-source
run_from_source_rehearsal "$work" "$release" "$version" "$device" "$QPK_INSTALL_DIR" "$work/release-key" "$commit" "quickpack-$version-source"

# Restore the valid binary archive (unsafe-archive test above replaced it) before crash tests.
cp "zig-out/packages/$name" "$release/$name"
sign_release

# Crash-safe atomic pair activation and recovery tests.
run_expect_crash() {
  local status=0
  "$@" || status=$?
  if [[ $status -ne 99 ]]; then
    echo "expected crash exit 99 for $case_name, got $status" >&2
    exit 1
  fi
}

case_name=fault-hook-without-release-dir
QPK_INSTALL_FAULT=between_tool_renames expect_refusal scripts/install-qpk.sh --version "$version"
case_name=invalid-fault-hook
QPK_INSTALL_FAULT=bogus expect_refusal install_staged

# 1. Crash between tool renames during legacy regular-file upgrade must never expose a mixed pair.
legacy_dir="$work/legacy bin with spaces"
mkdir -p "$legacy_dir"
for tool in qpk quickdevice; do
  cp "$work/$tool" "$legacy_dir/$tool"
done
case_name=crash-between-tool-renames-legacy-recover
QPK_INSTALL_DIR="$legacy_dir" QPK_INSTALL_FAULT=between_tool_renames run_expect_crash install_staged
test -f "$legacy_dir/.qpk-generations/journal.json"
for tool in qpk quickdevice; do cmp "$work/$tool" "$legacy_dir/$tool"; done
QPK_INSTALL_DIR="$legacy_dir" scripts/install-qpk.sh --recover
test ! -e "$legacy_dir/.qpk-generations/journal.json"
for tool in qpk quickdevice; do cmp "$work/$tool" "$legacy_dir/$tool"; done

case_name=crash-between-tool-renames-legacy-reinstall
QPK_INSTALL_DIR="$legacy_dir" QPK_INSTALL_FAULT=between_tool_renames run_expect_crash install_staged
for tool in qpk quickdevice; do cmp "$work/$tool" "$legacy_dir/$tool"; done
QPK_INSTALL_DIR="$legacy_dir" install_staged
test ! -e "$legacy_dir/.qpk-generations/journal.json"
check_tool_versions "$legacy_dir"

# 2. Steady-state crash before and after the atomic current-generation swap.
gen_before=$(readlink "$legacy_dir/.qpk-generations/current")
case_name=crash-before-current-swap
QPK_INSTALL_DIR="$legacy_dir" QPK_INSTALL_FAULT=before_current_swap run_expect_crash install_staged
test -f "$legacy_dir/.qpk-generations/journal.json"
test "$(readlink "$legacy_dir/.qpk-generations/current")" = "$gen_before"
QPK_INSTALL_DIR="$legacy_dir" scripts/install-qpk.sh --recover
test ! -e "$legacy_dir/.qpk-generations/journal.json"
test "$(readlink "$legacy_dir/.qpk-generations/current")" = "$gen_before"
test "$(find "$legacy_dir/.qpk-generations" -maxdepth 1 -type d -name 'gen-*' | wc -l | tr -d ' ')" = 1

case_name=crash-after-current-swap
QPK_INSTALL_DIR="$legacy_dir" QPK_INSTALL_FAULT=after_current_swap run_expect_crash install_staged
test -f "$legacy_dir/.qpk-generations/journal.json"
gen_after=$(readlink "$legacy_dir/.qpk-generations/current")
test "$gen_after" != "$gen_before"
QPK_INSTALL_DIR="$legacy_dir" scripts/install-qpk.sh --recover
test ! -e "$legacy_dir/.qpk-generations/journal.json"
test "$(readlink "$legacy_dir/.qpk-generations/current")" = "$gen_after"
test "$(find "$legacy_dir/.qpk-generations" -maxdepth 1 -type d -name 'gen-*' | wc -l | tr -d ' ')" = 1
check_tool_versions "$legacy_dir"

# 2b. Nothing after the generation swap fails the run (#1809): neither a cleanup error nor a
#     reader that closes the output early.
case_name=cleanup-error-after-swap
post_commit_bad=''
status=0
cleanup_out=$(QPK_INSTALL_DIR="$legacy_dir" QPK_INSTALL_FAULT=cleanup_error install_staged 2>&1) || status=$?
if [[ $status -ne 0 ]] || ! grep -Fq 'to repair, run install-qpk.sh --recover' <<< "$cleanup_out" ||
   [[ "$(readlink "$legacy_dir/.qpk-generations/current")" = "$gen_after" ]]; then
  post_commit_bad="cleanup error (status $status): $cleanup_out"
fi
QPK_INSTALL_DIR="$legacy_dir" scripts/install-qpk.sh --recover
test ! -e "$legacy_dir/.qpk-generations/journal.json"
check_tool_versions "$legacy_dir"

case_name=closed-output
status=0
QPK_INSTALL_DIR="$legacy_dir" install_staged | head -n 1 >/dev/null || status=$?
if [[ $status -ne 0 ]]; then
  post_commit_bad="$post_commit_bad closed output (status $status)"
fi
check_tool_versions "$legacy_dir"
if [[ -n "$post_commit_bad" ]]; then
  echo "failed after the swap: $post_commit_bad" >&2
  exit 1
fi

# 3. Crash between tool links on a fresh install directory leaves no runnable partial pair.
fresh_dir="$work/fresh bin with spaces"
mkdir -p "$fresh_dir"
case_name=crash-between-tool-renames-fresh
QPK_INSTALL_DIR="$fresh_dir" QPK_INSTALL_FAULT=between_tool_renames run_expect_crash install_staged
test ! -e "$fresh_dir/qpk"
test ! -e "$fresh_dir/quickdevice"
QPK_INSTALL_DIR="$fresh_dir" scripts/install-qpk.sh --recover
test ! -L "$fresh_dir/qpk"
test ! -L "$fresh_dir/quickdevice"
test ! -e "$fresh_dir/.qpk-generations/journal.json"
QPK_INSTALL_DIR="$fresh_dir" install_staged
check_tool_versions "$fresh_dir"

# 4. Concurrent writers serialize under .qpk-install.lock and leave one complete generation.
lock_ready="$work/lock-ready"
lock_release="$work/lock-release"
python3 - "$legacy_dir/.qpk-install.lock" "$lock_ready" "$lock_release" <<'PY' &
import fcntl, sys, time
from pathlib import Path
lock_path, ready_path, release_path = map(Path, sys.argv[1:4])
with lock_path.open('a') as fh:
    fcntl.flock(fh, fcntl.LOCK_EX)
    ready_path.write_text('locked')
    deadline = time.monotonic() + 10.0
    while not release_path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
PY
holder_pid=$!
for _ in $(seq 1 100); do
  [[ -f "$lock_ready" ]] && break
  sleep 0.02
done
test -f "$lock_ready"
QPK_INSTALL_DIR="$legacy_dir" install_staged &
blocked_pid=$!
sleep 0.2
kill -0 "$blocked_pid"
touch "$lock_release"
wait "$holder_pid"
wait "$blocked_pid"

QPK_INSTALL_DIR="$legacy_dir" install_staged &
w1=$!
QPK_INSTALL_DIR="$legacy_dir" install_staged &
w2=$!
wait "$w1"
wait "$w2"
test ! -e "$legacy_dir/.qpk-generations/journal.json"
test "$(find "$legacy_dir/.qpk-generations" -maxdepth 1 -type d -name 'gen-*' | wc -l | tr -d ' ')" = 1
check_tool_versions "$legacy_dir"

# 5. Zero-arg / piped plain `sh` install.
expected_posix_line=". \"\$HOME/.local/bin/qpk-env\""
expected_fish_line="source \"\$HOME/.local/bin/qpk-env.fish\""
pipe_home="$work/pipe-home"
mkdir -p "$pipe_home"
pipe_out=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$pipe_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
grep -Fq "Installed qpk $version and quickdevice in $pipe_home/.local/bin" <<< "$pipe_out"
grep -Fq "$expected_posix_line" <<< "$pipe_out"
test -f "$pipe_home/.local/bin/qpk-env"
test -f "$pipe_home/.local/bin/qpk-env.fish"
test ! -e "$pipe_home/.local/bin/env"
test ! -e "$pipe_home/.local/bin/env.fish"
grep -Fxq "$expected_posix_line" "$pipe_home/.profile"
check_tool_versions "$pipe_home/.local/bin"
# Fresh POSIX sh sourcing ~/.profile finds qpk on PATH.
sh_qpk_ver=$(env HOME="$pipe_home" PATH="/usr/bin:/bin" sh -c '. "$HOME/.profile" && qpk --version' 2>&1)
grep -Fq "qpk $version" <<< "$sh_qpk_ver"

# A piped install of a release with another key and that key's release.pub installs nothing.
other_key_dir="$work/other-key-release"
cp -R "$release" "$other_key_dir"
list_and_sign "$other_key_dir" "$work/other-key"
other_key_home="$work/other-key-home"
mkdir -p "$other_key_home"
case_name=piped-other-key
expect_refusal env -u QPK_INSTALL_DIR HOME="$other_key_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
  sh -s -- --release-dir "$other_key_dir" < "$TEST_INSTALLER"
expect_message 'SHA256SUMS is not signed by a key of quicksilver-ai'
test ! -e "$other_key_home/.local/bin/qpk"

# 5b. Multi-page GitHub releases selection using shared >100-entry fixture
#     (scripts/test_releases_fixture.py, shared with scripts/test-qpk-publish-release.py):
#     feed raw HTTP responses with 301 redirect + Link: rel="next" header so the single
#     resolve_latest_version() pagination/header/origin/cap code path is exercised end-to-end.
pages_dir="$work/releases-pages"
mkdir -p "$pages_dir"
python3 scripts/test_releases_fixture.py "$pages_dir" "$version"
qs_run_python_block python3 - "$pages_dir" <<'PY'
from pathlib import Path
import sys
d = Path(sys.argv[1])
p1 = (d / 'page-1.json').read_text(encoding='utf-8')
p2 = (d / 'page-2.json').read_text(encoding='utf-8')
(d / 'page-1.http').write_text(
    'HTTP/1.1 301 Moved Permanently\r\n'
    'Location: https://api.github.com/repos/quicksilver-ai/quicksilver/releases?per_page=100&page=1\r\n\r\n'
    'HTTP/1.1 200 OK\r\n'
    'Content-Type: application/json\r\n'
    'Link: <https://api.github.com/repos/quicksilver-ai/quicksilver/releases?per_page=100&page=2>; rel="next"\r\n\r\n'
    + p1,
    encoding='utf-8',
)
(d / 'page-2.http').write_text(
    'HTTP/1.1 200 OK\r\n'
    'Content-Type: application/json\r\n\r\n'
    + p2,
    encoding='utf-8',
)
(d / 'page-1.json').unlink()
(d / 'page-2.json').unlink()
PY
paged_home="$work/paged-home"
mkdir -p "$paged_home"
paged_out=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$paged_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
    QPK_RELEASES_JSON_DIR="$pages_dir" \
    sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER"
)
grep -Fq "Installed qpk $version and quickdevice in $paged_home/.local/bin" <<< "$paged_out"
check_tool_versions "$paged_home/.local/bin"

# Foreign-origin Link: rel="next" MUST fail closed.
foreign_pages="$work/releases-pages-foreign"
mkdir -p "$foreign_pages"
printf 'HTTP/1.1 200 OK\r\nLink: <https://evil.example/repos/x/y/releases?page=2>; rel="next"\r\n\r\n[]' > "$foreign_pages/page-1.http"
case_name=foreign-next-page
expect_refusal env -u QPK_INSTALL_DIR HOME="$paged_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
  QPK_RELEASES_JSON_DIR="$foreign_pages" \
  sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER"
expect_message "unexpected GitHub pagination Link target"

# Infinite Link: rel="next" loop MUST fail closed at the 50-page cap.
loop_pages="$work/releases-pages-loop"
mkdir -p "$loop_pages"
printf 'HTTP/1.1 200 OK\r\nLink: <https://api.github.com/repos/quicksilver-ai/quicksilver/releases?per_page=100&page=2>; rel="next"\r\n\r\n[{"tag_name":"other-v0.1.0","draft":false,"prerelease":false}]' > "$loop_pages/loop.http"
case_name=endless-pages
expect_refusal env -u QPK_INSTALL_DIR HOME="$paged_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
  QPK_RELEASES_JSON_DIR="$loop_pages" \
  sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER"
expect_message "exceeded cap (50 pages)"

# QPK_RELEASES_JSON_DIR must be refused without --release-dir.
case_name=releases-json-without-release-dir
expect_refusal env QPK_RELEASES_JSON_DIR="$pages_dir" sh -s -- --no-modify-path < scripts/install-qpk.sh

# Page set containing only non-qpk tags and drafts fails closed.
empty_qpk_pages="$work/releases-pages-none"
mkdir -p "$empty_qpk_pages"
python3 scripts/test_releases_fixture.py "$empty_qpk_pages" "$version"
rm -f "$empty_qpk_pages/page-2.json"
case_name=no-qpk-release
expect_refusal env -u QPK_INSTALL_DIR HOME="$paged_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
  QPK_RELEASES_JSON_DIR="$empty_qpk_pages" \
  sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER"
expect_message "no published qpk-v* release found"

# 5c. Explicit dash run when dash is installed (e.g. Ubuntu CI).
if command -v dash >/dev/null 2>&1; then
  dash_home="$work/dash-home"
  mkdir -p "$dash_home"
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$dash_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
    dash -s -- --release-dir "$release" < "$TEST_INSTALLER" >/dev/null
  check_tool_versions "$dash_home/.local/bin"
fi

# 6. Shell PATH profile matrix (zsh, ZDOTDIR zsh, bash, fish, sh):
#    first run, idempotent second run, already in PATH, --no-modify-path, QPK_NO_MODIFY_PATH=1, read-only rc.
# 6a. zsh (~/.zshenv) first run + idempotent second run.
zsh_home="$work/zsh-home"
mkdir -p "$zsh_home"
zsh_out1=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$zsh_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
grep -Fq "qpk: updated shell profile: $zsh_home/.zshenv" <<< "$zsh_out1"
grep -Fq "Note: new shells have qpk on PATH automatically. To use qpk in this shell now, run:" <<< "$zsh_out1"
grep -Fq "$expected_posix_line" <<< "$zsh_out1"
grep -Fq "Note: run 'qpk --help' for available commands and usage." <<< "$zsh_out1"
test "$(grep -Fxc "$expected_posix_line" "$zsh_home/.zshenv")" = 1
if command -v zsh >/dev/null 2>&1; then
  zsh_ver=$(env HOME="$zsh_home" PATH="/usr/bin:/bin" zsh -c 'qpk --version' 2>&1)
  grep -Fq "qpk $version" <<< "$zsh_ver"
fi
# Second run leaves ~/.zshenv unchanged (still 1 line, no "qpk: updated shell profile").
zsh_out2=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$zsh_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
test "$(grep -Fxc "$expected_posix_line" "$zsh_home/.zshenv")" = 1
if grep -Fq "qpk: updated shell profile:" <<< "$zsh_out2"; then
  echo "second zsh run unexpectedly modified profile" >&2
  exit 1
fi

# 6b. zsh with ZDOTDIR.
zdot_home="$work/zdot-home"
zdot_dir="$work/zdot-cfg"
mkdir -p "$zdot_home" "$zdot_dir"
env -u QPK_INSTALL_DIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
  HOME="$zdot_home" ZDOTDIR="$zdot_dir" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
  sh -s -- --release-dir "$release" < "$TEST_INSTALLER" >/dev/null
grep -Fxq "$expected_posix_line" "$zdot_dir/.zshenv"
test ! -e "$zdot_home/.zshenv"

# 6c. bash (~/.profile + existing ~/.bashrc, non-existent ~/.bash_profile stays absent) + idempotent second run.
bash_home="$work/bash-home"
mkdir -p "$bash_home"
printf '# existing bashrc\n' > "$bash_home/.bashrc"
env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
  HOME="$bash_home" SHELL="/bin/bash" PATH="/usr/bin:/bin" \
  sh -s -- --release-dir "$release" < "$TEST_INSTALLER" >/dev/null
grep -Fxq "$expected_posix_line" "$bash_home/.profile"
grep -Fxq "$expected_posix_line" "$bash_home/.bashrc"
test ! -e "$bash_home/.bash_profile"
bash_ver=$(env HOME="$bash_home" PATH="/usr/bin:/bin" bash -lc 'qpk --version' 2>&1)
grep -Fq "qpk $version" <<< "$bash_ver"
bash_out2=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$bash_home" SHELL="/bin/bash" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
test "$(grep -Fxc "$expected_posix_line" "$bash_home/.profile")" = 1
test "$(grep -Fxc "$expected_posix_line" "$bash_home/.bashrc")" = 1
if grep -Fq "qpk: updated shell profile:" <<< "$bash_out2"; then
  echo "second bash run unexpectedly modified profile" >&2
  exit 1
fi

# 6d. fish (conf.d/qpk.fish) + idempotent second run + optional live fish check + SHELL unset fallback.
fish_home="$work/fish-home"
mkdir -p "$fish_home"
fish_out=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$fish_home" SHELL="/usr/bin/fish" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
grep -Fq "$expected_fish_line" <<< "$fish_out"
grep -Fxq "$expected_fish_line" "$fish_home/.config/fish/conf.d/qpk.fish"
grep -Fq "set -gx PATH" "$fish_home/.local/bin/qpk-env.fish"
fish_out2=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$fish_home" SHELL="/usr/bin/fish" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
test "$(grep -Fxc "$expected_fish_line" "$fish_home/.config/fish/conf.d/qpk.fish")" = 1
if grep -Fq "qpk: updated shell profile:" <<< "$fish_out2"; then
  echo "second fish run unexpectedly modified profile" >&2
  exit 1
fi
if command -v fish >/dev/null 2>&1; then
  # shellcheck disable=SC2016  # fish expands $HOME inside -c
  fish_ver=$(env HOME="$fish_home" PATH="/usr/bin:/bin" fish -c 'source "$HOME/.config/fish/conf.d/qpk.fish"; qpk --version' 2>&1)
  grep -Fq "qpk $version" <<< "$fish_ver"
fi
unset_shell_home="$work/unset-shell-home"
mkdir -p "$unset_shell_home"
env -u SHELL -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
  HOME="$unset_shell_home" PATH="/usr/bin:/bin" \
  sh -s -- --release-dir "$release" < "$TEST_INSTALLER" >/dev/null
grep -Fxq "$expected_posix_line" "$unset_shell_home/.profile"

# 6e. Already in PATH: no start file created or modified.
inpath_home="$work/inpath-home"
mkdir -p "$inpath_home/.local/bin"
inpath_out=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$inpath_home" SHELL="/bin/zsh" PATH="$inpath_home/.local/bin:/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
test ! -e "$inpath_home/.zshenv"
if grep -Fq "qpk: updated shell profile:" <<< "$inpath_out"; then
  echo "already-in-PATH run unexpectedly updated profile" >&2
  exit 1
fi
grep -Fq "Note: run 'qpk --help' for available commands and usage." <<< "$inpath_out"

# 6f. --no-modify-path and QPK_NO_MODIFY_PATH=1 leave start files untouched.
nomod_home="$work/nomod-home"
mkdir -p "$nomod_home"
nomod_out=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$nomod_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER"
)
test ! -e "$nomod_home/.zshenv"
grep -Fq "To use qpk in this shell, run:" <<< "$nomod_out"
if grep -Fq "new shells have qpk on PATH automatically" <<< "$nomod_out"; then
  echo "--no-modify-path unexpectedly claimed new shells have qpk on PATH automatically" >&2
  exit 1
fi
grep -Fq "Note: run 'qpk --help' for available commands and usage." <<< "$nomod_out"

nomod_env_home="$work/nomod-env-home"
mkdir -p "$nomod_env_home"
env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME \
  HOME="$nomod_env_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
  QPK_NO_MODIFY_PATH=1 \
  sh -s -- --release-dir "$release" < "$TEST_INSTALLER" >/dev/null
test ! -e "$nomod_env_home/.zshenv"

# 6g. Read-only start file: install succeeds, file untouched, note printed.
ro_home="$work/ro-home"
mkdir -p "$ro_home"
printf '# locked profile\n' > "$ro_home/.zshenv"
chmod 444 "$ro_home/.zshenv"
ro_out=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$ro_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
chmod 644 "$ro_home/.zshenv"
test "$(cat "$ro_home/.zshenv")" = "# locked profile"
grep -Fq "read-only shell profile" <<< "$ro_out"
check_tool_versions "$ro_home/.local/bin"

# 6h. Homebrew conflict detection: refuses when a Homebrew qpk is already on PATH and QPK_INSTALL_DIR is unset.
brew_home="$work/brew-home"
brew_cellar="$work/fake-homebrew/Cellar/qpk/0.6.0/bin"
brew_bin="$work/fake-homebrew/bin"
mkdir -p "$brew_home" "$brew_cellar" "$brew_bin"
printf '#!/bin/sh\necho "qpk 0.6.0"\n' > "$brew_cellar/qpk"
chmod +x "$brew_cellar/qpk"
ln -s "$brew_cellar/qpk" "$brew_bin/qpk"
case_name=homebrew-conflict
expect_refusal env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
  HOME="$brew_home" SHELL="/bin/sh" PATH="$brew_bin:/usr/bin:/bin" \
  sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
expect_message "Homebrew"
test ! -e "$brew_home/.local/bin/qpk"

# 6i. Relative QPK_INSTALL_DIR is rejected with the shared rule naming QPK_INSTALL_DIR.
case_name=relative-install-dir
expect_refusal env -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
  HOME="$brew_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
  QPK_INSTALL_DIR="rel/bin" \
  sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER"
expect_message "QPK_INSTALL_DIR must be an absolute path"

# 6j. Foreign env / env.fish (e.g. uv) are never touched; qpk-env / qpk-env.fish are owned
#     by qpk (written even with --no-modify-path, replaced when stale/different, and refused
#     with a non-fatal manual-PATH note if symlinked). Symlinked start files are followed (#1819).
env_keep_home="$work/env-keep-home"
mkdir -p "$env_keep_home/.local/bin"
printf '# custom tool posix env\nexport FOO=bar\n' > "$env_keep_home/.local/bin/env"
printf '# custom tool fish env\nset -gx FOO bar\n' > "$env_keep_home/.local/bin/env.fish"
# shellcheck disable=SC2016  # literal $PATH in stale qpk-env fixture
printf '# stale qpk-env from moved home\nexport PATH="/old/home/.local/bin:$PATH"\n' > "$env_keep_home/.local/bin/qpk-env"
cp "$env_keep_home/.local/bin/env" "$work/env-keep-orig"
cp "$env_keep_home/.local/bin/env.fish" "$work/env-keep-orig.fish"
env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
  HOME="$env_keep_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
  sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER" >/dev/null
cmp "$work/env-keep-orig" "$env_keep_home/.local/bin/env"
cmp "$work/env-keep-orig.fish" "$env_keep_home/.local/bin/env.fish"
grep -Fq "$env_keep_home/.local/bin" "$env_keep_home/.local/bin/qpk-env"
test -f "$env_keep_home/.local/bin/qpk-env.fish"
test ! -e "$env_keep_home/.zshenv"

# Symlinked start file (~/.zshenv -> dotfiles/zshenv) is followed and updated (printing real path); foreign env stays untouched.
mkdir -p "$work/dotfiles"
printf '# dotfile zshenv\n' > "$work/dotfiles/zshenv"
ln -s "$work/dotfiles/zshenv" "$env_keep_home/.zshenv"
sym_rc_out=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$env_keep_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
cmp "$work/env-keep-orig" "$env_keep_home/.local/bin/env"
cmp "$work/env-keep-orig.fish" "$env_keep_home/.local/bin/env.fish"
test -L "$env_keep_home/.zshenv"
grep -Fxq "$expected_posix_line" "$work/dotfiles/zshenv"
grep -Fq "qpk: updated shell profile: $work/dotfiles/zshenv" <<< "$sym_rc_out"

# Symlink at qpk-env is refused with a non-fatal note and manual export PATH command (not wired into .zshenv).
sym_env_home="$work/sym-qpk-env-home"
mkdir -p "$sym_env_home/.local/bin"
ln -s "$work/does-not-exist" "$sym_env_home/.local/bin/qpk-env"
sym_env_out=$(
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$sym_env_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
test -L "$sym_env_home/.local/bin/qpk-env"
test ! -e "$sym_env_home/.zshenv"
grep -Fq "refused to overwrite non-regular file" <<< "$sym_env_out"
grep -Fq "$sym_env_home/.local/bin/qpk-env" <<< "$sym_env_out"
grep -Fq "export PATH=" <<< "$sym_env_out"
if grep -Fq "$expected_posix_line" <<< "$sym_env_out"; then
  echo "symlinked qpk-env should not tell user to source broken qpk-env: $sym_env_out" >&2
  exit 1
fi
check_tool_versions "$sym_env_home/.local/bin"

# 6k. Relative ZDOTDIR (zsh), relative XDG_CONFIG_HOME (fish), and relative/empty HOME
#     never write into CWD (#1819).
rel_zdot_home="$work/rel-zdot-home"
rel_zdot_cwd="$work/rel-zdot-cwd"
mkdir -p "$rel_zdot_home" "$rel_zdot_cwd"
rel_zdot_out=$(
  cd "$rel_zdot_cwd"
  env -u QPK_INSTALL_DIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$rel_zdot_home" ZDOTDIR="rel" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
test -z "$(ls -A "$rel_zdot_cwd")"
test ! -e "$rel_zdot_home/.zshenv"
grep -Fq "ZDOTDIR" <<< "$rel_zdot_out"
grep -Fq "$expected_posix_line" <<< "$rel_zdot_out"
check_tool_versions "$rel_zdot_home/.local/bin"

rel_xdg_home="$work/rel-xdg-home"
rel_xdg_cwd="$work/rel-xdg-cwd"
mkdir -p "$rel_xdg_home" "$rel_xdg_cwd"
rel_xdg_out=$(
  cd "$rel_xdg_cwd"
  env -u QPK_INSTALL_DIR -u ZDOTDIR -u QPK_NO_MODIFY_PATH \
    HOME="$rel_xdg_home" XDG_CONFIG_HOME="rel" SHELL="/usr/bin/fish" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
test -z "$(ls -A "$rel_xdg_cwd")"
test ! -e "$rel_xdg_home/.config/fish/conf.d/qpk.fish"
grep -Fq "XDG_CONFIG_HOME" <<< "$rel_xdg_out"
grep -Fq "$expected_fish_line" <<< "$rel_xdg_out"
check_tool_versions "$rel_xdg_home/.local/bin"

rel_home_cwd="$work/rel-home-cwd"
mkdir -p "$rel_home_cwd"
for bad_home in "rel" ""; do
  bad_home_rc=0
  bad_home_err=$(
    cd "$rel_home_cwd"
    env -u QPK_INSTALL_DIR -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
      HOME="$bad_home" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
      sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER" 2>&1
  ) || bad_home_rc=$?
  if [[ "$bad_home_rc" -eq 0 ]]; then
    echo "expected refusal for HOME='$bad_home' when QPK_INSTALL_DIR is unset" >&2
    exit 1
  fi
  grep -Fq "HOME must be an absolute path" <<< "$bad_home_err"
  test -z "$(ls -A "$rel_home_cwd")"
done

rel_home_custom_dest="$work/rel-home-custom-dest"
mkdir -p "$rel_home_custom_dest"
rel_home_custom_out=$(
  cd "$rel_home_cwd"
  env -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="rel" QPK_INSTALL_DIR="$rel_home_custom_dest" SHELL="/bin/zsh" PATH="/usr/bin:/bin" \
    sh -s -- --release-dir "$release" < "$TEST_INSTALLER"
)
test -z "$(ls -A "$rel_home_cwd")"
grep -Fq "HOME is not an absolute path" <<< "$rel_home_custom_out"
check_tool_versions "$rel_home_custom_dest"

# 6l. Non-writable install folder (or unwritable .qpk-generations) fails cleanly without
#     a Python traceback and names the folder (#1820).
if [[ "$(id -u)" -ne 0 ]]; then
  ro_dest="$work/ro-install-dir"
  ro_dest_home="$work/ro-dest-home"
  mkdir -p "$ro_dest" "$ro_dest_home"
  chmod 555 "$ro_dest"
  case_name=read-only-install-dir
  expect_refusal env -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$ro_dest_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
    QPK_INSTALL_DIR="$ro_dest" \
    sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER"
  chmod 755 "$ro_dest"
  expect_message "$ro_dest"
  expect_message "QPK_INSTALL_DIR"

  ro_parent="$work/ro-install-parent"
  mkdir -p "$ro_parent"
  chmod 555 "$ro_parent"
  ro_nested="$ro_parent/nested/bin"
  case_name=read-only-parent
  expect_refusal env -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$ro_dest_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
    QPK_INSTALL_DIR="$ro_nested" \
    sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER"
  chmod 755 "$ro_parent"
  expect_message "$ro_nested"
  expect_message "QPK_INSTALL_DIR"

  chmod 555 "$ro_dest"
  case_name=read-only-recover
  expect_refusal env -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$ro_dest_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
    QPK_INSTALL_DIR="$ro_dest" \
    sh -s -- --recover < "$TEST_INSTALLER"
  chmod 755 "$ro_dest"
  expect_message "$ro_dest"
  expect_message "QPK_INSTALL_DIR"

  ro_gens_dest="$work/ro-gens-dest"
  mkdir -p "$ro_gens_dest/.qpk-generations"
  chmod 555 "$ro_gens_dest/.qpk-generations"
  case_name=read-only-generations
  expect_refusal env -u ZDOTDIR -u XDG_CONFIG_HOME -u QPK_NO_MODIFY_PATH \
    HOME="$ro_dest_home" SHELL="/bin/sh" PATH="/usr/bin:/bin" \
    QPK_INSTALL_DIR="$ro_gens_dest" \
    sh -s -- --release-dir "$release" --no-modify-path < "$TEST_INSTALLER"
  chmod 755 "$ro_gens_dest/.qpk-generations"
  expect_message "$ro_gens_dest"
  expect_message "QPK_INSTALL_DIR"
fi

# 7. Download fault handling (#1595): never passes --retry to curl; 404 (even with curl exit 0)
#    and cut downloads (curl exit 18) fail with plain download messages (never checksum mismatch);
#    transient 503 retries in Python and succeeds.
dl_fake_bin="$work/dl-fake-bin"
dl_state="$work/dl-state"
mkdir -p "$dl_fake_bin" "$dl_state"
cat > "$dl_fake_bin/curl" <<'SH'
#!/bin/sh
set -eu
out_file=""
prev=""
url=""
limits=0
for a in "$@"; do
  case "$a" in
    --retry) echo "unexpected --retry flag" >&2; exit 99 ;;
    --connect-timeout|--speed-limit|--speed-time) limits=$((limits + 1)) ;;
  esac
  if [ "$prev" = "-o" ]; then out_file="$a"; fi
  prev="$a"
  url="$a"
done
mode="$(cat "$DL_MODE_FILE")"
case "$mode" in
  404_exit0)
    printf 'not found' > "$out_file"
    printf '404'
    exit 0
    ;;
  stall)
    # curl gives up on a server that sends nothing only with these three limits. Without them it
    # hangs; here it ends with 97, so that the test does not.
    printf '000'
    if [ "$limits" -eq 3 ]; then exit 28; fi
    exit 97
    ;;
  ctrl_c)
    # The parent is the Python process of the installer.
    kill -INT "$PPID"
    printf '000'
    exit 28
    ;;
  cut_exit18)
    printf 'truncated' > "$out_file"
    printf '200'
    exit 18
    ;;
  offline)
    echo x >> "$DL_COUNT_FILE"
    echo 'curl: (6) Could not resolve host: api.github.com' >&2
    printf '000'
    exit 6
    ;;
  redirect_offline)
    echo 'curl: (7) Failed to connect to release-assets.githubusercontent.com port 443' >&2
    printf '302'
    exit 7
    ;;
  bad_certificate)
    printf 'curl: (60) SSL certificate problem: certificate is not yet valid\nMore details here: https://curl.se/docs/sslcerts.html\n\nTo learn more, visit the web page.\n' >&2
    printf '000'
    exit 60
    ;;
  403)
    echo 'curl: (22) The requested URL returned error: 403' >&2
    printf '403'
    exit 22
    ;;
  only_sums)
    case "$url" in
      */SHA256SUMS) cp "$DL_RELEASE_DIR/SHA256SUMS" "$out_file"; printf '200' ;;
      *) printf '404'; exit 22 ;;
    esac
    ;;
  503_then_200)
    count=0
    if [ -f "$DL_COUNT_FILE" ]; then count="$(cat "$DL_COUNT_FILE")"; fi
    count=$((count + 1))
    printf '%s' "$count" > "$DL_COUNT_FILE"
    if [ "$count" -eq 1 ]; then
      printf '503'
      exit 22
    fi
    case "$url" in
      */releases/download/*)
        fname="$(basename "$url")"
        cp "$DL_RELEASE_DIR/$fname" "$out_file"
        printf '200'
        exit 0
        ;;
      *)
        # Behind an HTTPS proxy, curl prints the answer of the proxy first, unless it gets the flag (#2109).
        {
          case " $* " in *" --suppress-connect-headers "*) ;; *) printf 'HTTP/1.1 200 Connection established\r\n\r\n' ;; esac
          printf 'HTTP/1.1 200 OK\r\n\r\n'
          printf '[{"tag_name":"qpk-v%s","draft":false,"prerelease":false}]' "$DL_VERSION"
        } > "$out_file"
        printf '200'
        exit 0
        ;;
    esac
    ;;
  *)
    echo "unknown mode: $mode" >&2
    exit 98
    ;;
esac
SH
chmod +x "$dl_fake_bin/curl"

# 7a. HTTP 404 with curl exit 0 fails with plain HTTP 404 message (never checksum mismatch).
printf '404_exit0' > "$dl_state/mode"
case_name=download-404
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl404-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" \
  sh -s -- --version "$version" --no-modify-path < scripts/install-qpk.sh
expect_message "HTTP 404"
expect_message "there is no qpk release $version; https://github.com/quicksilver-ai/quicksilver/releases lists the versions"
if grep -Fq "checksum" <<< "$refusal"; then
  echo "HTTP 404 must not turn into a checksum error: $refusal" >&2
  exit 1
fi

# 7b. Cut download (curl exit 18) fails with plain curl exit 18 message (never checksum mismatch).
printf 'cut_exit18' > "$dl_state/mode"
case_name=download-cut
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl18-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" \
  sh -s -- --version "$version" --no-modify-path < scripts/install-qpk.sh
expect_message "curl exited 18"
if grep -Fq "checksum" <<< "$refusal"; then
  echo "cut download must not turn into a checksum error: $refusal" >&2
  exit 1
fi

# 7b2. A server that stops sending ends the download.
printf 'stall' > "$dl_state/mode"
case_name=download-stalls
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl-stall-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" \
  sh -s -- --version "$version" --no-modify-path < scripts/install-qpk.sh
expect_message "curl exited 28"

# 7b3. Without a connection, the message has the reason that curl gives, and what to check.
printf 'offline' > "$dl_state/mode"
case_name=download-offline
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl-offline-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" DL_COUNT_FILE="$dl_state/tries" \
  sh -s -- --no-modify-path < scripts/install-qpk.sh
expect_message "curl exited 6: Could not resolve host: api.github.com (https://api.github.com/"
expect_message "check the network, the proxy and the clock of this computer, then run the installer again"
if [[ $(wc -l < "$dl_state/tries") -ne 3 ]]; then wrong_messages+=" $case_name(not 3 tries)"; fi

printf 'redirect_offline' > "$dl_state/mode"
case_name=download-redirect-offline
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl-redirect-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" \
  sh -s -- --version "$version" --no-modify-path < scripts/install-qpk.sh
expect_message "curl exited 7: Failed to connect to release-assets.githubusercontent.com port 443 (https://github.com/"
expect_message "check the network, the proxy and the clock of this computer"

printf 'bad_certificate' > "$dl_state/mode"
case_name=download-bad-certificate
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl-certificate-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" \
  sh -s -- --version "$version" --no-modify-path < scripts/install-qpk.sh
expect_message "curl exited 60: SSL certificate problem: certificate is not yet valid (https://github.com/"
expect_message "check the network, the proxy and the clock of this computer"

# 7b4. If GitHub refuses the list of releases, --version works without it. A refused file has no such advice.
printf '403' > "$dl_state/mode"
case_name='release-list-403'
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl403-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" \
  sh -s -- --no-modify-path < scripts/install-qpk.sh
expect_message "GitHub releases page 1: HTTP 403 (https://api.github.com/"
expect_message "run the installer with --version X.Y.Z"
case_name='release-file-403'
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl403-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" \
  sh -s -- --version "$version" --no-modify-path < scripts/install-qpk.sh
expect_message "SHA256SUMS: HTTP 403 (https://github.com/"
if grep -Fq -- "--version X.Y.Z" <<< "$refusal"; then wrong_messages+=" $case_name(names --version)"; fi

# 7b5. A release that lacks one file is not called unknown.
printf 'only_sums' > "$dl_state/mode"
case_name='release-lacks-a-file'
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl-lacks-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" DL_RELEASE_DIR="$release" \
  sh -s -- --version "$version" --no-modify-path < scripts/install-qpk.sh
expect_message "SHA256SUMS.sig: HTTP 404 (https://github.com/"
if grep -Fq "there is no qpk release" <<< "$refusal"; then wrong_messages+=" $case_name(calls it unknown)"; fi

# 7b6. Ctrl-C ends the run in one line, with the usual status 130.
printf 'ctrl_c' > "$dl_state/mode"
case_name=ctrl-c
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl-ctrl-c-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" \
  sh -s -- --version "$version" --no-modify-path < scripts/install-qpk.sh
expect_message "install-qpk.sh: stopped"
if [[ $refusal_status -ne 130 ]]; then wrong_messages+=" $case_name(status $refusal_status)"; fi

# 7c. Transient HTTP 503 retries in Python and succeeds (without passing --retry to curl);
#     stops cleanly at the signature check, because the real installer does not have the key of this
#     test (proving both API resolution and asset fetch retried and succeeded without --retry). The
#     release list also arrives behind an HTTPS proxy.
printf '503_then_200' > "$dl_state/mode"
rm -f "$dl_state/count"
case_name=download-503-once
expect_refusal env -u QPK_INSTALL_DIR \
  HOME="$work/dl503-home" PATH="$dl_fake_bin:/usr/bin:/bin" \
  DL_MODE_FILE="$dl_state/mode" DL_COUNT_FILE="$dl_state/count" \
  DL_RELEASE_DIR="$release" DL_VERSION="$version" \
  sh -s -- --no-modify-path < scripts/install-qpk.sh
expect_message 'SHA256SUMS is not signed by a key of quicksilver-ai'
test "$(cat "$dl_state/count")" -ge 3

# 8. A macOS older than the programs need is named before one of them runs.
if [[ "$(uname -s)" == Darwin ]]; then
  case_name=old-macos
  old_macos_bin="$work/old-macos-bin"
  mkdir "$old_macos_bin"
  printf '#!/bin/sh\necho 14.6.1\n' > "$old_macos_bin/sw_vers"
  chmod +x "$old_macos_bin/sw_vers"
  expect_refusal env PATH="$old_macos_bin:$PATH" QPK_INSTALL_DIR="$work/old-macos-install" \
    "$TEST_INSTALLER" --release-dir "$release" --version "$version" --no-modify-path
  expect_message "qpk $version needs macOS 15.0 or newer (this machine runs 14.6.1)"
fi

if [[ -n "$tracebacks$wrong_messages$unexpected_successes" ]]; then
  echo "unexpected successes:${unexpected_successes:- none}" >&2
  echo "installer failures with a Python traceback:${tracebacks:- none}" >&2
  echo "installer failures without the expected message:${wrong_messages:- none}" >&2
  exit 1
fi
fi
