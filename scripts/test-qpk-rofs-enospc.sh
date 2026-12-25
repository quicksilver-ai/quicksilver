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

# ── Test 2: rofs-gc-dry-run-and-mutating ──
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
echo "PASS 2: rofs-gc-dry-run-and-mutating (dry-run ok on ROFS; mutating gc fails closed)"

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
  echo "FAIL 4a: expected no-space cache warning on halfway store write, got:\n$full_out" >&2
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
  echo "FAIL 5a: expected read-only shell profile note, got:\n$ro_g_out" >&2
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
  echo "FAIL 5c: expected no-space shell profile note, got:\n$full_g_out" >&2
  exit 1
}
[[ "$("$g_bin_dir2/hello-cmd")" == "hello-from-rofs-test" ]] || { echo "FAIL 5d: linked command failed under full HOME" >&2; exit 1; }
echo "PASS 5: rofs-and-full-home-global-install (qpk install -g succeeded on both real ROFS HOME and real full HOME)"

echo "test-qpk-rofs-enospc: ALL 5 REAL-VOLUME CHECKS PASSED"
fi
