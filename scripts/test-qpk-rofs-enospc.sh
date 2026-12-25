#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Real-volume integration tests for #1628 (read-only EROFS mounts & full ENOSPC volumes, zero mocked errno).
# Usage: scripts/ci/run-test scripts/test-qpk-rofs-enospc.sh [/abs/path/to/qpk]
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"

qpk="${1:-$root/zig-out/bin/qpk}"
[[ -x "$qpk" ]] || { echo "FAIL: missing executable qpk at $qpk" >&2; exit 1; }

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "SKIP: real-volume hdiutil DMG harness requires macOS (Linux mount requires CAP_SYS_ADMIN)"
else

work=$(mktemp -d "${TMPDIR:-/tmp}/qpk-rofs-enospc.XXXXXX")
mounts=()

cleanup() {
  local m=""
  for m in "${mounts[@]:-}"; do
    [[ -n "$m" && -d "$m" ]] && hdiutil detach -force "$m" >/dev/null 2>&1 || true
  done
  chmod -R u+rwX "$work" >/dev/null 2>&1 || true
  rm -rf "$work" >/dev/null 2>&1 || true
}
trap cleanup EXIT

attach_ro_dmg() {
  local src_dir="$1"
  local dmg_path="$2"
  local mount_pt="$3"
  mkdir -p "$mount_pt"
  hdiutil create -quiet -fs HFS+ -format UDZO -srcfolder "$src_dir" "$dmg_path"
  hdiutil attach -quiet -readonly -nobrowse -mountpoint "$mount_pt" "$dmg_path"
  mounts+=("$mount_pt")
}

attach_small_rw_dmg() {
  local size_spec="$1"
  local dmg_path="$2"
  local mount_pt="$3"
  mkdir -p "$mount_pt"
  hdiutil create -quiet -size "$size_spec" -fs HFS+ -volname "qpksmall" "$dmg_path"
  hdiutil attach -quiet -nobrowse -mountpoint "$mount_pt" "$dmg_path"
  mounts+=("$mount_pt")
}

# Build a small reusable fixture library package (~512 KiB payload so a small volume fills mid-copy).
pkg_dir="$work/big-pkg"
mkdir -p "$pkg_dir/data"
cat > "$pkg_dir/quickpack.yaml" <<'EOF'
package:
  name: big-pkg
  version: 0.1.0
  license: Apache-2.0
EOF
dd if=/dev/zero of="$pkg_dir/data/blob1.bin" bs=1024 count=256 2>/dev/null
dd if=/dev/zero of="$pkg_dir/data/blob2.bin" bs=1024 count=256 2>/dev/null

# Also build a CLI tool package with `bin:` for `qpk install -g` tests.
tool_dir="$work/hello-cmd"
mkdir -p "$tool_dir/bin"
cat > "$tool_dir/quickpack.yaml" <<'EOF'
package:
  name: hello-cmd
  version: 0.1.0
  license: Apache-2.0
bin:
  hello-cmd: bin/hello.sh
EOF
cat > "$tool_dir/bin/hello.sh" <<'EOF'
#!/bin/sh
echo "hello-from-rofs-test"
EOF
chmod 0755 "$tool_dir/bin/hello.sh"

# Seed a clean project + populated writable QUICKPACK_HOME first.
seed_home="$work/seed-qpk-home"
mkdir -p "$seed_home"
proj_seed="$work/proj-seed"
mkdir -p "$proj_seed"
cat > "$proj_seed/quickpack.yaml" <<EOF
package:
  name: proj-seed
  version: 0.1.0
  license: Apache-2.0
libs:
  big-pkg:
    source: path
    path: ../big-pkg
EOF
HOME="$work/seed-user-home" QUICKPACK_HOME="$seed_home" \
  env -C "$proj_seed" "$qpk" install --endpoint cpu --no-build >/dev/null

# ── Test 1: rofs-offline-install (with .lock AND without .lock/.staging) ──
ro_store_with_lock="$work/mnt-ro-with-lock"
attach_ro_dmg "$seed_home" "$work/store-with-lock.dmg" "$ro_store_with_lock"

proj_ro1="$work/proj-ro1"
mkdir -p "$proj_ro1"
cp "$proj_seed/quickpack.yaml" "$proj_seed/quickpack.lock" "$proj_ro1/"
HOME="$work/seed-user-home" QUICKPACK_HOME="$ro_store_with_lock" \
  env -C "$proj_ro1" "$qpk" install --offline --frozen --endpoint cpu >/dev/null
HOME="$work/seed-user-home" QUICKPACK_HOME="$ro_store_with_lock" \
  env -C "$proj_ro1" "$qpk" verify --endpoint cpu >/dev/null

# Snapshot without .lock and without .staging/ to verify EROFS unlocked read-only store open.
seed_nolock="$work/seed-qpk-nolock"
cp -R "$seed_home" "$seed_nolock"
chmod -R u+w "$seed_nolock"
rm -rf "$seed_nolock/store/.lock" "$seed_nolock/store/.staging"
ro_store_nolock="$work/mnt-ro-nolock"
attach_ro_dmg "$seed_nolock" "$work/store-nolock.dmg" "$ro_store_nolock"

proj_ro2="$work/proj-ro2"
mkdir -p "$proj_ro2"
cp "$proj_seed/quickpack.yaml" "$proj_seed/quickpack.lock" "$proj_ro2/"
HOME="$work/seed-user-home" QUICKPACK_HOME="$ro_store_nolock" \
  env -C "$proj_ro2" "$qpk" install --offline --frozen --endpoint cpu >/dev/null
HOME="$work/seed-user-home" QUICKPACK_HOME="$ro_store_nolock" \
  env -C "$proj_ro2" "$qpk" verify --endpoint cpu >/dev/null
echo "PASS 1: rofs-offline-install succeeded on real read-only volumes (with and without .lock/.staging)"

# ── Test 2: rofs-store-path-and-gc (store path + dry-run ok; mutating gc fails closed) ──
ro_store_path=$(HOME="$work/seed-user-home" QUICKPACK_HOME="$ro_store_with_lock" \
  env -C "$proj_ro1" "$qpk" store path)
[[ "$ro_store_path" == "$ro_store_with_lock/store" ]] || {
  echo "FAIL 2p: expected store path '$ro_store_with_lock/store', got: $ro_store_path" >&2
  exit 1
}

gc_dry_out=$(HOME="$work/seed-user-home" QUICKPACK_HOME="$ro_store_with_lock" \
  env -C "$proj_ro1" "$qpk" store gc --dry-run 2>&1)
grep -Fq "would remove" <<<"$gc_dry_out" || { echo "FAIL 2a: expected dry-run summary, got: $gc_dry_out" >&2; exit 1; }

gc_mut_rc=0
gc_mut_out=$(HOME="$work/seed-user-home" QUICKPACK_HOME="$ro_store_with_lock" \
  env -C "$proj_ro1" "$qpk" store gc 2>&1) || gc_mut_rc=$?
if [[ "$gc_mut_rc" -eq 0 ]] || ! grep -Fq "read-only filesystem" <<<"$gc_mut_out"; then
  echo "FAIL 2b: expected mutating gc to fail closed on ROFS (rc=$gc_mut_rc): $gc_mut_out" >&2
  exit 1
fi
echo "PASS 2: rofs-store-path-and-gc (store path & dry-run ok on ROFS; mutating gc fails closed)"

# ── Test 3: eacces-shared-lock-fails-closed ──
if [[ "$(id -u)" -ne 0 ]]; then
  eacces_home="$work/eacces-home"
  cp -R "$seed_home" "$eacces_home"
  chmod 0000 "$eacces_home/store/.lock"
  proj_ea="$work/proj-eacces"
  mkdir -p "$proj_ea"
  cp "$proj_seed/quickpack.yaml" "$proj_seed/quickpack.lock" "$proj_ea/"
  ea_rc=0
  HOME="$work/seed-user-home" QUICKPACK_HOME="$eacces_home" \
    env -C "$proj_ea" "$qpk" install --offline --frozen --endpoint cpu >/dev/null 2>&1 || ea_rc=$?
  chmod 0600 "$eacces_home/store/.lock"
  if [[ "$ea_rc" -eq 0 ]]; then
    echo "FAIL 3: GlobalStore.open(.shared) must NOT run unlocked on EACCES" >&2
    exit 1
  fi
  echo "PASS 3: eacces-shared-lock-fails-closed (mode 0000 .lock refused)"
fi

# ── Test 4: full-store-halfway-write (real small volume hits ENOSPC mid-copy) ──
small_store_mnt="$work/mnt-small-store"
attach_small_rw_dmg "4m" "$work/small-store.dmg" "$small_store_mnt"
small_qpk_home="$small_store_mnt/qpk-home"
mkdir -p "$small_qpk_home"

# Initialize empty store first while space is available.
init_proj="$work/proj-init-small"
mkdir -p "$init_proj"
cat > "$init_proj/quickpack.yaml" <<'EOF'
package:
  name: init-small
  version: 0.1.0
  license: Apache-2.0
EOF
HOME="$work/seed-user-home" QUICKPACK_HOME="$small_qpk_home" \
  env -C "$init_proj" "$qpk" install --endpoint cpu --no-build >/dev/null

# Fill the real small HFS+ volume until it hits ENOSPC, then free ~160 KiB so writing
# the ~512 KiB `big-pkg` into `store/.staging/` starts cleanly and fails HALFWAY with ENOSPC!
dd if=/dev/zero of="$small_store_mnt/filler.bin" bs=65536 >/dev/null 2>&1 || true
dd if=/dev/zero of="$small_store_mnt/pad160k.bin" bs=1024 count=160 >/dev/null 2>&1 || true
rm -f "$small_store_mnt/pad160k.bin"
# Ensure at least ~128 KiB free by trimming filler if pad160k didn't fit.
qs_run_python_block python3 - "$small_store_mnt/filler.bin" "$small_store_mnt" <<'PY'
import os, sys
filler, mnt = sys.argv[1], sys.argv[2]
st = os.statvfs(mnt)
free_b = st.f_bavail * st.f_frsize
target_free = 160 * 1024
if free_b < target_free and os.path.exists(filler):
    sz = os.path.getsize(filler)
    shrink = min(sz, target_free - free_b)
    os.truncate(filler, sz - shrink)
PY

proj_full="$work/proj-full"
mkdir -p "$proj_full"
cp "$proj_seed/quickpack.yaml" "$proj_full/"
full_out=$(HOME="$work/seed-user-home" QUICKPACK_HOME="$small_qpk_home" \
  env -C "$proj_full" "$qpk" install --endpoint cpu --no-build 2>&1)
grep -Fq "no space left on device" <<<"$full_out" || {
  printf 'FAIL 4a: expected no-space cache warning on halfway store write, got:\n%s\n' "$full_out" >&2
  exit 1
}
# Project install must still pass full bit-for-bit verification!
HOME="$work/seed-user-home" QUICKPACK_HOME="$small_qpk_home" \
  env -C "$proj_full" "$qpk" verify --endpoint cpu >/dev/null
# Shared store must have ZERO partial entries in src/ or leftover temp dirs in .staging/!
if [[ -n "$(ls -A "$small_qpk_home/store/src" 2>/dev/null || true)" ]]; then
  echo "FAIL 4b: partial entry leaked into store/src after halfway ENOSPC" >&2
  exit 1
fi
if [[ -n "$(ls -A "$small_qpk_home/store/.staging" 2>/dev/null || true)" ]]; then
  echo "FAIL 4c: leftover staging dir remained in store/.staging after halfway ENOSPC" >&2
  exit 1
fi
echo "PASS 4: full-store-halfway-write (warned on ENOSPC mid-write, zero partial store entries, project verified)"

# ── Test 5: rofs-and-full-home-global-install ──
ro_home_src="$work/ro-home-src"
mkdir -p "$ro_home_src"
printf '# existing zsh config\n' > "$ro_home_src/.zshenv"
ro_home_mnt="$work/mnt-ro-home"
attach_ro_dmg "$ro_home_src" "$work/ro-home.dmg" "$ro_home_mnt"

g_qpk_home="$work/global-qpk-home"
g_bin_dir="$work/global-bin"
mkdir -p "$g_qpk_home" "$g_bin_dir"
ro_g_out=$(HOME="$ro_home_mnt" QUICKPACK_HOME="$g_qpk_home" QPK_INSTALL_DIR="$g_bin_dir" \
  SHELL=/bin/zsh PATH="/usr/bin:/bin" \
  "$qpk" install -g --endpoint cpu "path:$tool_dir" 2>&1)
grep -Fq "skipped read-only shell profile" <<<"$ro_g_out" || {
  printf 'FAIL 5a: expected read-only shell profile note, got:\n%s\n' "$ro_g_out" >&2
  exit 1
}
[[ "$("$g_bin_dir/hello-cmd")" == "hello-from-rofs-test" ]] || { echo "FAIL 5b: linked command failed" >&2; exit 1; }

# Full writable HOME (0 bytes free on real small volume) -> warns with no-space note and still links cleanly!
full_home_mnt="$work/mnt-full-home"
attach_small_rw_dmg "2m" "$work/full-home.dmg" "$full_home_mnt"
dd if=/dev/zero of="$full_home_mnt/fill.bin" bs=65536 >/dev/null 2>&1 || true
dd if=/dev/zero of="$full_home_mnt/fill2.bin" bs=512 >/dev/null 2>&1 || true

g_qpk_home2="$work/global-qpk-home2"
g_bin_dir2="$work/global-bin2"
mkdir -p "$g_qpk_home2" "$g_bin_dir2"
full_g_out=$(HOME="$full_home_mnt" QUICKPACK_HOME="$g_qpk_home2" QPK_INSTALL_DIR="$g_bin_dir2" \
  SHELL=/bin/zsh PATH="/usr/bin:/bin" \
  "$qpk" install -g --endpoint cpu "path:$tool_dir" 2>&1)
grep -Fq "no space left on device" <<<"$full_g_out" || {
  printf 'FAIL 5c: expected no-space shell profile note, got:\n%s\n' "$full_g_out" >&2
  exit 1
}
[[ "$("$g_bin_dir2/hello-cmd")" == "hello-from-rofs-test" ]] || { echo "FAIL 5d: linked command failed under full HOME" >&2; exit 1; }
echo "PASS 5: rofs-and-full-home-global-install (qpk install -g succeeded on both real ROFS HOME and real full HOME)"

# Build a small buildable package whose build command writes a ~320 KiB artifact plus a version stamp
# read from $QPK_ROFS_STAMP_FILE so `--rebuild` produces a distinct built tree for the same build_key.
build_pkg="$work/build-pkg"
mkdir -p "$build_pkg"
stamp_file="$work/build-stamp.txt"
printf 'v1\n' > "$stamp_file"
cat > "$build_pkg/LICENSE" <<'EOF'
Apache License, Version 2.0
EOF
cat > "$build_pkg/quickpack.yaml" <<EOF
package:
  name: build-pkg
  version: 0.1.0
  kind: lib
  license: Apache-2.0
entrypoints:
  default:
    library: built/stamp.txt
    symbol: bp_init
    build: mkdir -p built && cp "$stamp_file" built/stamp.txt && dd if=/dev/zero of=built/payload.bin bs=1024 count=320 2>/dev/null
EOF

# ── Test 6: full-store-approved-build (tryPublishBuilt hits real ENOSPC mid-copy) ──
small_built_mnt="$work/mnt-small-built"
attach_small_rw_dmg "4m" "$work/small-built.dmg" "$small_built_mnt"
small_built_home="$small_built_mnt/qpk-home"
mkdir -p "$small_built_home"

proj_build_full="$work/proj-build-full"
mkdir -p "$proj_build_full"
cat > "$proj_build_full/quickpack.yaml" <<EOF
package:
  name: proj-build-full
  version: 0.1.0
  license: Apache-2.0
libs:
  build-pkg:
    source: path
    path: ../build-pkg
EOF
# Approve while space is available so the approval file is persisted cleanly, then fill volume to ~160 KiB free
# (enough for tiny source entry, not enough for the ~320 KiB built artifact in store/built/).
HOME="$work/seed-user-home" QUICKPACK_HOME="$small_built_home" \
  env -C "$proj_build_full" "$qpk" approve build-pkg --endpoint cpu >/dev/null

dd if=/dev/zero of="$small_built_mnt/filler.bin" bs=65536 >/dev/null 2>&1 || true
qs_run_python_block python3 - "$small_built_mnt/filler.bin" "$small_built_mnt" <<'PY'
import os, sys
filler, mnt = sys.argv[1], sys.argv[2]
st = os.statvfs(mnt)
free_b = st.f_bavail * st.f_frsize
target_free = 160 * 1024
if free_b < target_free and os.path.exists(filler):
    sz = os.path.getsize(filler)
    shrink = min(sz, target_free - free_b)
    os.truncate(filler, sz - shrink)
PY

build_full_out=$(HOME="$work/seed-user-home" QUICKPACK_HOME="$small_built_home" \
  env -C "$proj_build_full" "$qpk" install --endpoint cpu 2>&1)
grep -Fq "skipped shared-store build cache write for 'build-pkg' (no space left on device)" <<<"$build_full_out" || {
  printf 'FAIL 6a: expected no-space warning on tryPublishBuilt, got:\n%s\n' "$build_full_out" >&2
  exit 1
}
[[ "$(cat "$proj_build_full/.quickpack/libs/build-pkg/built/stamp.txt")" == "v1" ]] || {
  echo "FAIL 6b: approved build artifact missing from project after ENOSPC store skip" >&2
  exit 1
}
HOME="$work/seed-user-home" QUICKPACK_HOME="$small_built_home" \
  env -C "$proj_build_full" "$qpk" verify --endpoint cpu >/dev/null
if [[ -n "$(ls -A "$small_built_home/store/built" 2>/dev/null || true)" ]]; then
  echo "FAIL 6c: partial entry leaked into store/built after ENOSPC" >&2
  exit 1
fi
if [[ -n "$(ls -A "$small_built_home/store/.staging" 2>/dev/null || true)" ]]; then
  echo "FAIL 6d: leftover staging dir remained in store/.staging after ENOSPC" >&2
  exit 1
fi
echo "PASS 6: full-store-approved-build (tryPublishBuilt warned on ENOSPC, zero partial built/staging entries, project verified)"

# ── Test 7: rebuild-rofs-and-full-store (tryRefreshBuiltOnRebuild skips cleanly & keeps old built/<key>) ──
# 7a. Read-only store with pre-seeded v1 build -> `--rebuild` commits v2 to project & keeps v1 in store.
rb_seed_home="$work/rb-seed-home"
mkdir -p "$rb_seed_home"
proj_rb_seed="$work/proj-rb-seed"
mkdir -p "$proj_rb_seed"
cp "$proj_build_full/quickpack.yaml" "$proj_rb_seed/"
printf 'v1\n' > "$stamp_file"
HOME="$work/seed-user-home" QUICKPACK_HOME="$rb_seed_home" \
  env -C "$proj_rb_seed" "$qpk" approve build-pkg --endpoint cpu >/dev/null
HOME="$work/seed-user-home" QUICKPACK_HOME="$rb_seed_home" \
  env -C "$proj_rb_seed" "$qpk" install --endpoint cpu >/dev/null
rb_key=$(find "$rb_seed_home/store/built" -mindepth 1 -maxdepth 1 -type d -exec basename {} \;)
[[ -n "$rb_key" ]] || { echo "FAIL 7a-setup: missing seeded store/built/<key>" >&2; exit 1; }
[[ "$(cat "$rb_seed_home/store/built/$rb_key/tree/built/stamp.txt")" == "v1" ]] || {
  echo "FAIL 7a-setup: seeded built stamp was not v1" >&2
  exit 1
}

ro_rb_mnt="$work/mnt-ro-rebuild"
attach_ro_dmg "$rb_seed_home" "$work/ro-rebuild.dmg" "$ro_rb_mnt"
proj_rb_ro="$work/proj-rb-ro"
mkdir -p "$proj_rb_ro"
cp "$proj_rb_seed/quickpack.yaml" "$proj_rb_seed/quickpack.lock" "$proj_rb_ro/"
printf 'v2-rofs\n' > "$stamp_file"
rb_ro_out=$(HOME="$work/seed-user-home" QUICKPACK_HOME="$ro_rb_mnt" \
  env -C "$proj_rb_ro" "$qpk" install --rebuild --endpoint cpu 2>&1)
grep -Fq "skipped shared-store build refresh (read-only store)" <<<"$rb_ro_out" || {
  printf 'FAIL 7a: expected ROFS rebuild refresh skip note, got:\n%s\n' "$rb_ro_out" >&2
  exit 1
}
[[ "$(cat "$proj_rb_ro/.quickpack/libs/build-pkg/built/stamp.txt")" == "v2-rofs" ]] || {
  echo "FAIL 7a: project install did not commit rebuilt v2-rofs artifact" >&2
  exit 1
}
HOME="$work/seed-user-home" QUICKPACK_HOME="$ro_rb_mnt" \
  env -C "$proj_rb_ro" "$qpk" verify --endpoint cpu >/dev/null
[[ "$(cat "$ro_rb_mnt/store/built/$rb_key/tree/built/stamp.txt")" == "v1" ]] || {
  echo "FAIL 7a: ROFS cached store/built/<key> changed unexpectedly" >&2
  exit 1
}

# 7b. Full writable store with pre-seeded v1 build -> `--rebuild` hits real ENOSPC mid-stage,
#     commits v2 to project, keeps the OLD v1 store/built/<key> intact, and leaves .staging/ empty.
full_rb_mnt="$work/mnt-full-rebuild"
attach_small_rw_dmg "4m" "$work/full-rebuild.dmg" "$full_rb_mnt"
full_rb_home="$full_rb_mnt/qpk-home"
mkdir -p "$full_rb_home"
proj_rb_full="$work/proj-rb-full"
mkdir -p "$proj_rb_full"
cp "$proj_build_full/quickpack.yaml" "$proj_rb_full/"
printf 'v1\n' > "$stamp_file"
HOME="$work/seed-user-home" QUICKPACK_HOME="$full_rb_home" \
  env -C "$proj_rb_full" "$qpk" approve build-pkg --endpoint cpu >/dev/null
HOME="$work/seed-user-home" QUICKPACK_HOME="$full_rb_home" \
  env -C "$proj_rb_full" "$qpk" install --endpoint cpu >/dev/null
rb_full_key=$(find "$full_rb_home/store/built" -mindepth 1 -maxdepth 1 -type d -exec basename {} \;)
[[ -n "$rb_full_key" ]] || { echo "FAIL 7b-setup: missing seeded full-store built/<key>" >&2; exit 1; }
[[ "$(cat "$full_rb_home/store/built/$rb_full_key/tree/built/stamp.txt")" == "v1" ]] || {
  echo "FAIL 7b-setup: seeded full-store built stamp was not v1" >&2
  exit 1
}

dd if=/dev/zero of="$full_rb_mnt/filler.bin" bs=65536 >/dev/null 2>&1 || true
qs_run_python_block python3 - "$full_rb_mnt/filler.bin" "$full_rb_mnt" <<'PY'
import os, sys
filler, mnt = sys.argv[1], sys.argv[2]
st = os.statvfs(mnt)
free_b = st.f_bavail * st.f_frsize
target_free = 160 * 1024
if free_b < target_free and os.path.exists(filler):
    sz = os.path.getsize(filler)
    shrink = min(sz, target_free - free_b)
    os.truncate(filler, sz - shrink)
PY

printf 'v2-enospc\n' > "$stamp_file"
rb_full_out=$(HOME="$work/seed-user-home" QUICKPACK_HOME="$full_rb_home" \
  env -C "$proj_rb_full" "$qpk" install --rebuild --endpoint cpu 2>&1)
grep -Fq "skipped shared-store build refresh (no space left on device)" <<<"$rb_full_out" || {
  printf 'FAIL 7b: expected ENOSPC rebuild refresh skip note, got:\n%s\n' "$rb_full_out" >&2
  exit 1
}
[[ "$(cat "$proj_rb_full/.quickpack/libs/build-pkg/built/stamp.txt")" == "v2-enospc" ]] || {
  echo "FAIL 7b: project install did not commit rebuilt v2-enospc artifact" >&2
  exit 1
}
HOME="$work/seed-user-home" QUICKPACK_HOME="$full_rb_home" \
  env -C "$proj_rb_full" "$qpk" verify --endpoint cpu >/dev/null
[[ "$(cat "$full_rb_home/store/built/$rb_full_key/tree/built/stamp.txt")" == "v1" ]] || {
  echo "FAIL 7b: old v1 store/built/<key> was clobbered instead of kept intact on ENOSPC" >&2
  exit 1
}
if [[ -n "$(ls -A "$full_rb_home/store/.staging" 2>/dev/null || true)" ]]; then
  echo "FAIL 7b: leftover staging dir remained in store/.staging after ENOSPC rebuild refresh" >&2
  exit 1
fi
echo "PASS 7: rebuild-rofs-and-full-store (project v2 committed, old v1 built/<key> intact, .staging/ clean)"

echo "test-qpk-rofs-enospc: ALL 7 REAL-VOLUME CHECKS PASSED"
fi
