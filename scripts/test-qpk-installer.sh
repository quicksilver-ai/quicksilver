#!/usr/bin/env bash
# Native staging rehearsal. Run after package-qpk.sh in a clean checkout,
# or pass `--from-source-only` (E3, #905) to exercise only the source-archive
# `--from-source` build without requiring a prebuilt binary release tarball.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"

run_from_source_rehearsal() {
  local work_dir="$1"
  local rel_dir="$2"
  local ver="$3"
  local dev_ver="$4"
  local install_dir="$5"
  local priv_key="$6"
  local pub_key="$7"
  local pub_sha="$8"
  local rev_commit="$9"

  scripts/qpk-source-archive.sh --check-workflow
  scripts/qpk-source-archive.sh "$rel_dir/qpk-$ver-source.tar.gz"
  printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","commit":"%s","zig":"0.17.1","quickdevice":"%s"}\n' "$ver" "$rev_commit" "$dev_ver" > "$rel_dir/provenance.json"
  cp scripts/install-qpk.sh "$rel_dir/install-qpk.sh"
  cp "$pub_key" "$rel_dir/release.pem"
  (
    cd "$rel_dir"
    shasum -a 256 -- *.tar.gz provenance.json install-qpk.sh release.pem > SHA256SUMS
    openssl dgst -sha256 -sign "$priv_key" -out SHA256SUMS.sig SHA256SUMS
    openssl dgst -sha256 -verify release.pem -signature SHA256SUMS.sig SHA256SUMS >/dev/null
    shasum -a 256 -c SHA256SUMS >/dev/null
  )
  QPK_INSTALL_DIR="$install_dir" QPK_RELEASE_KEY="$pub_key" QPK_RELEASE_KEY_SHA256="$pub_sha" \
    scripts/install-qpk.sh --release-dir "$rel_dir" --version "$ver" --from-source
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
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  release="$work/staged source release"
  install_dir="$work/bin with spaces"
  mkdir -p "$release" "$install_dir"
  openssl genrsa -out "$work/private.pem" 2048 2>/dev/null
  openssl rsa -in "$work/private.pem" -pubout -out "$work/raw-public.pem" 2>/dev/null
  openssl pkey -pubin -in "$work/raw-public.pem" -outform PEM -out "$work/public.pem"
  pub_sha=$(openssl pkey -pubin -in "$work/public.pem" -outform DER | shasum -a 256 | awk '{print $1}')
  run_from_source_rehearsal "$work" "$release" "$version" "$device" "$install_dir" "$work/private.pem" "$work/public.pem" "$pub_sha" "$commit"
else
version=${1:?version}
target=${2:?target}
case "$(uname -s)-$(uname -m)/$target" in
  Darwin-arm64/darwin-arm64|Linux-aarch64/linux-arm64|Linux-x86_64/linux-x86_64) ;;
  *) echo "Native host required for $target" >&2; exit 1 ;;
esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export QPK_INSTALL_DIR="$work/bin with spaces" QPK_RELEASE_KEY="$work/public.pem"
release="$work/staged release"
mkdir -p "$release" "$QPK_INSTALL_DIR"
name="qpk-$version-$target.tar.gz"
cp "zig-out/packages/$name" "$release/"
scripts/qpk-source-archive.sh --check-workflow
scripts/qpk-source-archive.sh "$release/qpk-$version-source.tar.gz"
device=$(awk '/^  version: / {print $2; exit}' packages/quickdevice/quickpack.yaml)
commit=$(git rev-parse HEAD)
printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","commit":"%s","zig":"0.17.1","quickdevice":"%s"}\n' "$version" "$commit" "$device" > "$release/provenance.json"
cp "$release/provenance.json" "$work/provenance.valid.json"
openssl genrsa -out "$work/private.pem" 2048
openssl rsa -in "$work/private.pem" -pubout -out "$work/raw-public.pem"
openssl pkey -pubin -in "$work/raw-public.pem" -outform PEM -out "$QPK_RELEASE_KEY"
cp scripts/install-qpk.sh "$release/install-qpk.sh"
cp "$QPK_RELEASE_KEY" "$release/release.pem"
export QPK_RELEASE_KEY_SHA256
QPK_RELEASE_KEY_SHA256=$(openssl pkey -pubin -in "$QPK_RELEASE_KEY" -outform DER | shasum -a 256 | awk '{print $1}')
sign_release() (
  cd "$release"
  shasum -a 256 -- *.tar.gz provenance.json install-qpk.sh release.pem > SHA256SUMS
  openssl dgst -sha256 -sign "$work/private.pem" -out SHA256SUMS.sig SHA256SUMS
  openssl dgst -sha256 -verify release.pem -signature SHA256SUMS.sig SHA256SUMS >/dev/null
  shasum -a 256 -c SHA256SUMS >/dev/null
)
install_staged() {
  scripts/install-qpk.sh --release-dir "$release" --version "$version" "$@"
}
check_tool_versions() {
  local dir="$1" qpk_out dev_out
  qpk_out="$("$dir/qpk" --version 2>&1)"
  dev_out="$("$dir/quickdevice" --version 2>&1)"
  grep -Fq "qpk $version" <<< "$qpk_out"
  grep -Fq "quickdevice $device" <<< "$dev_out"
}
expect_failure() {
  if install_staged "$@"; then echo "unexpected success: $case_name" >&2; exit 1; fi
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
if install_staged; then echo 'expected activation failure' >&2; exit 1; fi
cmp "$work/quickdevice" "$QPK_INSTALL_DIR/quickdevice"
rmdir "$QPK_INSTALL_DIR/qpk"
cp "$work/qpk" "$QPK_INSTALL_DIR/qpk"
case_name=untrusted-publisher
openssl genrsa -out "$work/other.pem" 2048
openssl dgst -sha256 -sign "$work/other.pem" -out "$release/SHA256SUMS.sig" "$release/SHA256SUMS"
expect_failure
case_name=signature
printf bad > "$release/SHA256SUMS.sig"
expect_failure
sign_release
case_name=unpinned-throwaway-key
if (unset QPK_RELEASE_KEY_SHA256; install_staged); then
  echo "unexpected success: $case_name" >&2; exit 1
fi
for tool in qpk quickdevice; do cmp "$work/$tool" "$QPK_INSTALL_DIR/$tool"; done
case_name=mismatched-key-fingerprint
QPK_RELEASE_KEY_SHA256=0000000000000000000000000000000000000000000000000000000000000000 expect_failure
case_name=malformed-key-fingerprint
QPK_RELEASE_KEY_SHA256=not-a-sha256 expect_failure
case_name=override-without-release-dir
if scripts/install-qpk.sh --version "$version"; then
  echo "unexpected success: $case_name" >&2; exit 1
fi
for tool in qpk quickdevice; do cmp "$work/$tool" "$QPK_INSTALL_DIR/$tool"; done
case_name=signed-release-pem-mismatch
openssl rsa -in "$work/other.pem" -pubout -out "$release/release.pem"
(
  cd "$release"
  shasum -a 256 -- *.tar.gz provenance.json install-qpk.sh release.pem > SHA256SUMS
  openssl dgst -sha256 -sign "$work/private.pem" -out SHA256SUMS.sig SHA256SUMS
)
expect_failure
cp "$QPK_RELEASE_KEY" "$release/release.pem"
sign_release
case_name=tampered-source
source_archive="$release/qpk-$version-source.tar.gz"
mv "$source_archive" "$work/original.tar.gz"
head -c 40 "$work/original.tar.gz" > "$source_archive"
expect_failure --from-source
mv "$work/original.tar.gz" "$source_archive"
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
case_name=unsafe-archive
rm "$work/wrong/qpk"
ln -s /bin/sh "$work/wrong/qpk"
COPYFILE_DISABLE=1 tar -czf "$release/$name" -C "$work/wrong" qpk quickdevice
sign_release
expect_failure
case_name=wrong-toolchain
ZIG=/usr/bin/false expect_failure --from-source
case_name=missing-provenance-commit
printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","zig":"0.17.1","quickdevice":"%s"}\n' "$version" "$device" > "$release/provenance.json"
sign_release
expect_failure --from-source
case_name=malformed-provenance-commit
printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","commit":"main","zig":"0.17.1","quickdevice":"%s"}\n' "$version" "$device" > "$release/provenance.json"
sign_release
expect_failure --from-source
run_from_source_rehearsal "$work" "$release" "$version" "$device" "$QPK_INSTALL_DIR" "$work/private.pem" "$QPK_RELEASE_KEY" "$QPK_RELEASE_KEY_SHA256" "$commit"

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
if QPK_INSTALL_FAULT=between_tool_renames scripts/install-qpk.sh --version "$version"; then
  echo "unexpected success: $case_name" >&2; exit 1
fi
case_name=invalid-fault-hook
if QPK_INSTALL_FAULT=bogus install_staged; then
  echo "unexpected success: $case_name" >&2; exit 1
fi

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
fi
