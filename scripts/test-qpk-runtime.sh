#!/usr/bin/env bash
# Use real Git, a disposable home and a fixture compiler. No network or external builds.
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"
qpk=$1
work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT
cd "$work"
export QUICKPACK_HOME="$PWD/runtime home"
case "$(uname -s)" in
  Darwin) lib_name="libquicksilver.dylib" ;;
  *) lib_name="libquicksilver.so" ;;
esac
real_lib="$repo_root/zig-out/lib/$lib_name"
mkdir tools
cat > tools/zig <<SH
#!/bin/sh
set -eu
echo built >> "$work/zig-ran"
mkdir -p zig-out/bin zig-out/lib
cp generation zig-out/bin/qpk
cp generation zig-out/lib/libquicksilver.fixture
if [ -f "$real_lib" ]; then
  cp "$real_lib" "zig-out/lib/$lib_name"
else
  cp generation "zig-out/lib/$lib_name"
fi
SH
chmod +x tools/zig
export PATH="$PWD/tools:$PATH"
git init -q upstream
commit() {
  echo "$1" > upstream/generation
  git -C upstream add generation
  git -C upstream -c user.name=test -c user.email=test@example.invalid commit -qm "$1"
}
commit prior
prior_sha=$(git -C upstream rev-parse HEAD)
url=https://github.com/fixture/quicksilver.git
export GIT_CONFIG_COUNT=1 GIT_ALLOW_PROTOCOL=file
export GIT_CONFIG_KEY_0="url.file://$PWD/upstream.insteadOf" GIT_CONFIG_VALUE_0="$url"
installed=$QUICKPACK_HOME/toolchains/quicksilver/latest
check() {
  for base in "$installed" "$QUICKPACK_HOME/current" .quickpack/runtime; do
    test "$(cat "$base/bin/qpk")" = "$1"
    test "$(cat "$base/lib/libquicksilver.fixture")" = "$1"
  done
}
fault() {
  point=$1
  shift
  rc=0
  QPK_TEST_FAILPOINT="$point" "$qpk" "$@" >log 2>&1 || rc=$?
  case "$point" in
    crash:*) test "$rc" = 86 || { cat log; exit 1; } ;;
    enospc:*)
      if [ "$rc" -eq 0 ] || ! grep -q NoSpaceLeft log; then
        cat log
        exit 1
      fi
      ;;
    fail:*)
      if [ "$rc" -eq 0 ] || ! grep -q SyncFailed log; then
        cat log
        exit 1
      fi
      ;;
  esac
  echo "PASS $point"
}
"$qpk" init consumer

# R26: runtime build approval must be bound to an exact 40-char commit SHA.
marker="$work/zig-ran"
if "$qpk" runtime install latest --repo "$url" >log 2>&1; then exit 1; fi
test ! -e "$installed"
test ! -e "$marker"
# Bare --allow-builds on a floating ref without --commit or prior `runtime approve` MUST fail before building.
if "$qpk" runtime install latest --repo "$url" --allow-builds >log 2>&1; then cat log; exit 1; fi
grep -q "unapproved commit $prior_sha" log
test ! -e "$installed"
test ! -e "$marker"
# User approves `prior_sha`, then upstream moves to `moved_sha`: neither permit nor stale `--commit` may build `moved_sha`.
"$qpk" runtime approve latest --repo "$url" --commit "$prior_sha"
commit moved
moved_sha=$(git -C upstream rev-parse HEAD)
if "$qpk" runtime install latest --repo "$url" --allow-builds >log 2>&1; then cat log; exit 1; fi
grep -q "unapproved commit $moved_sha" log
test ! -e "$installed"
test ! -e "$marker"
if "$qpk" runtime install latest --repo "$url" --commit "$prior_sha" --allow-builds >log 2>&1; then cat log; exit 1; fi
grep -q "resolved to commit $moved_sha, but approval is bound to $prior_sha" log
test ! -e "$installed"
test ! -e "$marker"
# Reset upstream back to prior_sha: approved permit now matches and builds `prior`!
git -C upstream reset --hard -q "$prior_sha"
"$qpk" runtime install latest --repo "$url" --allow-builds
test -f "$marker"
check prior
echo 'PASS R26 commit-bound runtime approval'

# #502: Python binding finds qpk-installed runtime lib/libquicksilver.* with QUICKSILVER_LIB unset.
grep -q '^lib_dir=lib$' "$installed/.qpk-runtime"
outside_dir="$work/outside"
mkdir -p "$outside_dir"
py_check='
import os, sys
from pathlib import Path
import quicksilver as qs
want_real = Path(sys.argv[1]).resolve()
found = Path(qs.find_library()).resolve()
assert found == want_real, f"expected {want_real}, got {found}"
if os.environ.get("QPK_TEST_LOAD_REAL") == "1":
    lib = qs.load_lib()
    assert int(lib.qs_abi_version()) == qs.QUICKSILVER_ABI_VERSION
'
load_real=0
if [ -f "$real_lib" ]; then load_real=1; fi
site_pkg="$work/site_packages"
mkdir -p "$site_pkg"
cp -R "$repo_root/bindings/python/quicksilver" "$site_pkg/quicksilver"
(cd "$outside_dir" && env -u QUICKSILVER_LIB -u QPK_RUNTIME_LIB QPK_TEST_LOAD_REAL="$load_real" \
  PYTHONPATH="$site_pkg" python3 -c "$py_check" "$installed/lib/$lib_name")
(cd "$work" && env -u QUICKSILVER_LIB -u QPK_RUNTIME_LIB -u QUICKPACK_HOME QPK_TEST_LOAD_REAL="$load_real" \
  PYTHONPATH="$site_pkg" python3 -c "$py_check" "$installed/lib/$lib_name")
(cd "$outside_dir" && env -u QUICKSILVER_LIB -u QUICKPACK_HOME QPK_RUNTIME_LIB="$installed/lib/$lib_name" \
  QPK_TEST_LOAD_REAL="$load_real" PYTHONPATH="$site_pkg" \
  python3 -c "$py_check" "$installed/lib/$lib_name")
which_out=$(cd "$outside_dir" && env -u QUICKSILVER_LIB -u QPK_RUNTIME_LIB "$qpk" runtime which)
test "$(python3 -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$which_out")" = \
     "$(python3 -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$installed/lib/$lib_name")"
run_proj="$work/run_proj"
mkdir -p "$run_proj"
cat > "$run_proj/quickpack.yaml" <<YAML
package:
  name: py-runtime-run
  version: 0.1.0
  license: MIT
scripts:
  check-py: python3 check_lib.py
  check-none: python3 -c 'import os; assert "QPK_RUNTIME_LIB" not in os.environ, os.environ.get("QPK_RUNTIME_LIB")'
YAML
cat > "$run_proj/check_lib.py" <<'PY'
import os
from pathlib import Path
import quicksilver as qs
want = Path(os.environ["QPK_TEST_WANT_LIB"]).resolve()
found = Path(qs.find_library()).resolve()
assert found == want, f"expected {want}, got {found}"
qpk_rt = os.environ.get("QPK_RUNTIME_LIB")
assert qpk_rt, "QPK_RUNTIME_LIB not exported by qpk run"
assert Path(qpk_rt).resolve() == want, f"QPK_RUNTIME_LIB mismatch: {qpk_rt} vs {want}"
if os.environ.get("QPK_TEST_LOAD_REAL") == "1":
    lib = qs.load_lib()
    assert int(lib.qs_abi_version()) == qs.QUICKSILVER_ABI_VERSION
PY
(cd "$run_proj" && env -u QUICKSILVER_LIB QPK_RUNTIME_LIB="/nonexistent/stale.dylib" \
  QPK_TEST_WANT_LIB="$installed/lib/$lib_name" QPK_TEST_LOAD_REAL="$load_real" \
  PYTHONPATH="$site_pkg" "$qpk" run check-py)
# (f) No runtime installed -> `qpk run` exports no QPK_RUNTIME_LIB and still runs child (D6):
(cd "$run_proj" && env -u QUICKSILVER_LIB QPK_RUNTIME_LIB="/nonexistent/stale.dylib" \
  QUICKPACK_HOME="$work/empty_home" "$qpk" run check-none)
# (g) Relative QUICKSILVER_LIB exports an absolute canonical QPK_RUNTIME_LIB (B1 / P2):
mkdir -p "$run_proj/rel_lib" "$run_proj/child_sub"
cp "$installed/lib/$lib_name" "$run_proj/rel_lib/$lib_name"
cat > "$run_proj/check_abs.py" <<'PY'
import os
from pathlib import Path
import quicksilver as qs
qpk_rt = os.environ.get("QPK_RUNTIME_LIB", "")
assert qpk_rt.startswith("/"), f"QPK_RUNTIME_LIB must be absolute, got {qpk_rt!r}"
os.chdir("child_sub")
want = Path(os.environ["QPK_TEST_WANT_LIB"]).resolve()
found = Path(qs.find_library()).resolve()
assert found == want, f"after chdir expected {want}, got {found}"
PY
cat > "$run_proj/quickpack.yaml" <<YAML
package:
  name: py-runtime-run
  version: 0.1.0
  license: MIT
scripts:
  check-py: python3 check_lib.py
  check-none: python3 -c 'import os; assert "QPK_RUNTIME_LIB" not in os.environ, os.environ.get("QPK_RUNTIME_LIB")'
  check-abs: python3 check_abs.py
YAML
(cd "$run_proj" && env QUICKSILVER_LIB="rel_lib/$lib_name" \
  QPK_TEST_WANT_LIB="$run_proj/rel_lib/$lib_name" \
  PYTHONPATH="$site_pkg" "$qpk" run check-abs)
# (h) Pinned project A != current B: `qpk run` and `qpk runtime which` both select pin A (O10 / P3):
rt_b="$QUICKPACK_HOME/toolchains/quicksilver/vB"
cp -R "$installed" "$rt_b"
ln -sfn "$rt_b" "$QUICKPACK_HOME/current"
mkdir -p "$run_proj/.quickpack"
ln -sfn "$installed" "$run_proj/.quickpack/runtime"
which_pin=$(cd "$run_proj" && env -u QUICKSILVER_LIB -u QPK_RUNTIME_LIB "$qpk" runtime which)
test "$(python3 -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$which_pin")" = \
     "$(python3 -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).resolve())' "$installed/lib/$lib_name")"
(cd "$run_proj" && env -u QUICKSILVER_LIB \
  QPK_TEST_WANT_LIB="$installed/lib/$lib_name" QPK_TEST_LOAD_REAL="$load_real" \
  PYTHONPATH="$site_pkg" "$qpk" run check-py)
ln -sfn "$installed" "$QUICKPACK_HOME/current"
rm -rf "$rt_b" "$run_proj/.quickpack/runtime"
# (i) Manifest toolchain.quicksilver mismatch refused BEFORE build or current re-link (M5 / N3 / kills M6):
tc_proj="$work/tc_proj"
mkdir -p "$tc_proj"
cat > "$tc_proj/quickpack.yaml" <<'YAML'
package:
  name: tc-pinned
  version: 0.1.0
  license: MIT
toolchain:
  quicksilver: v-pinned-only
  repo: https://github.com/fixture/quicksilver.git
YAML
if (cd "$tc_proj" && "$qpk" runtime use latest) >"$work/tc_use.log" 2>&1; then
  cat "$work/tc_use.log" >&2
  echo "ERROR: runtime use ignored manifest toolchain.quicksilver!" >&2
  exit 1
fi
grep -q "disagrees with quickpack.yaml toolchain.quicksilver" "$work/tc_use.log"
rm -f "$marker"
if (cd "$tc_proj" && "$qpk" runtime install latest --repo "$url" --commit "$prior_sha" --allow-builds) >"$work/tc_inst.log" 2>&1; then
  cat "$work/tc_inst.log" >&2
  echo "ERROR: runtime install ignored manifest toolchain.quicksilver!" >&2
  exit 1
fi
grep -q "disagrees with quickpack.yaml toolchain.quicksilver" "$work/tc_inst.log"
test ! -e "$marker"
# (j) Malformed quickpack.yaml fails closed in `qpk runtime use` and `qpk runtime install`:
bad_tc_proj="$work/bad_tc_proj"
mkdir -p "$bad_tc_proj"
printf 'package:\n  name: [unterminated\n' > "$bad_tc_proj/quickpack.yaml"
if (cd "$bad_tc_proj" && "$qpk" runtime use latest) >"$work/bad_tc_use.log" 2>&1; then
  cat "$work/bad_tc_use.log" >&2
  echo "ERROR: runtime use ignored malformed quickpack.yaml!" >&2
  exit 1
fi
rm -f "$marker"
if (cd "$bad_tc_proj" && "$qpk" runtime install latest --repo "$url" --commit "$prior_sha" --allow-builds) >"$work/bad_tc_inst.log" 2>&1; then
  cat "$work/bad_tc_inst.log" >&2
  echo "ERROR: runtime install ignored malformed quickpack.yaml!" >&2
  exit 1
fi
test ! -e "$marker"

# T9 (#1106 part 2): `runtime install v2` with `.quickpack/runtime` a directory is refused BEFORE build starts, and `current` stays v1.
t9_proj="$work/t9_proj"
mkdir -p "$t9_proj/.quickpack/runtime"
cur_before=$(readlink "$QUICKPACK_HOME/current")
rm -f "$marker"
if (cd "$t9_proj" && "$qpk" runtime install v2 --repo "$url" --commit "$prior_sha" --allow-builds) >"$work/t9_inst.log" 2>&1; then
  cat "$work/t9_inst.log" >&2
  echo "ERROR: T9 runtime install succeeded despite directory at .quickpack/runtime!" >&2
  exit 1
fi
test ! -e "$marker"
test "$(readlink "$QUICKPACK_HOME/current")" = "$cur_before"
grep -q "nothing switched" "$work/t9_inst.log"
echo 'PASS T9 runtime install refuses directory at .quickpack/runtime before build'

echo 'PASS #502 / py-runtime: Python binding and qpk run resolve runtime library identically'

# R24: hf deps without immutable commit/sha256 pins fail closed before fetch/build.
r24_dir="$work/r24"
mkdir -p "$r24_dir"
cat > "$r24_dir/quickpack.yaml" <<'YAML'
package:
  name: r24-hf
  version: 0.1.0
  license: MIT
weights:
  unpinned_hf:
    source: hf
    repo: fixture/model
YAML
if (cd "$r24_dir" && "$qpk" install) >log 2>&1; then cat log; exit 1; fi
grep -q "UnboundEdge" log
grep -q "qpk lock" log
cat > "$r24_dir/quickpack.yaml" <<'YAML'
package:
  name: r24-hf-floating
  version: 0.1.0
  license: MIT
weights:
  floating_hf:
    source: hf
    repo: fixture/model
    rev: main
YAML
if (cd "$r24_dir" && "$qpk" install) >log 2>&1; then cat log; exit 1; fi
grep -q "UnboundEdge" log
grep -q "qpk lock" log
test ! -d "$r24_dir/.quickpack/weights/floating_hf"
echo 'PASS R24 unpinned and floating hf refused'

commit replacement
replacement_sha=$(git -C upstream rev-parse HEAD)
# #53: ENOSPC during cold-move of a fresh runtime version leaves target absent and
# active runtime pointers untouched; clean re-run installs and activates the distinct version.
cold_ver=coldtest
cold_installed=$QUICKPACK_HOME/toolchains/quicksilver/$cold_ver
git -C upstream tag "$cold_ver" "$replacement_sha"
"$qpk" runtime approve "$cold_ver" --repo "$url" --commit "$replacement_sha"
current_before=$(readlink "$QUICKPACK_HOME/current")
pin_before=$(readlink .quickpack/runtime)
fault enospc:runtime-cold-move runtime install "$cold_ver" --repo "$url" --commit "$replacement_sha" --allow-builds
test ! -e "$cold_installed"
test "$(readlink "$QUICKPACK_HOME/current")" = "$current_before"
test "$(readlink .quickpack/runtime)" = "$pin_before"
check prior
"$qpk" runtime install "$cold_ver" --repo "$url" --commit "$replacement_sha" --allow-builds
test -f "$cold_installed/bin/qpk"
test "$(cat "$cold_installed/bin/qpk")" = replacement
test "$(cat "$QUICKPACK_HOME/current/bin/qpk")" = replacement
test "$(cat .quickpack/runtime/bin/qpk)" = replacement
test "$(readlink "$QUICKPACK_HOME/current")" != "$current_before"
test "$(readlink .quickpack/runtime)" != "$pin_before"
"$qpk" runtime use latest
check prior
echo 'PASS enospc:runtime-cold-move-rerun'

update=(runtime update latest --repo "$url" --commit "$replacement_sha" --allow-builds)
for point in crash:runtime-locked crash:runtime-fetched crash:runtime-built enospc:runtime-marker crash:runtime-prepared; do
  fault "$point" "${update[@]}"
  check prior
done
fault crash:runtime-activated "${update[@]}"
check replacement
export GIT_ALLOW_PROTOCOL=
mv upstream unavailable
fault crash:runtime-rollback-ready runtime rollback latest
check replacement
fault crash:runtime-rolled-back runtime rollback latest
check prior
"$qpk" runtime use latest
check prior
if "$qpk" runtime rollback latest >log 2>&1; then exit 1; fi
check prior

# Keep an open reader fd across sequential single-process updates and rollbacks.
mv unavailable upstream
export GIT_ALLOW_PROTOCOL=file
exec 7< "$installed/bin/qpk"
"$qpk" "${update[@]}"
"$qpk" "${update[@]}"
read -r held <&7
exec 7<&-
test "$held" = prior
check replacement
export GIT_ALLOW_PROTOCOL=
"$qpk" runtime rollback latest
check replacement
"$qpk" runtime rollback latest
check prior
echo 'PASS runtime sequential updates and held reader'

# Verify journaled runtime exchange recovery: corrupt swap-back and healthy commit.
export GIT_ALLOW_PROTOCOL=file
rt_hist=$QUICKPACK_HOME/toolchains/quicksilver/.history/latest
fault crash:runtime-exchanged "${update[@]}"
test -f "$rt_hist/pending"
test -f "$rt_hist/journal"
# D7(b): `qpk run` and `qpk runtime which` refuse while a recovery is pending and never run recovery.
if (cd "$run_proj" && env -u QUICKSILVER_LIB "$qpk" run check-none) >"$work/pending_run.log" 2>&1; then
  cat "$work/pending_run.log" >&2
  echo "ERROR: qpk run succeeded while runtime recovery was pending!" >&2
  exit 1
fi
grep -q "recovery is pending" "$work/pending_run.log"
if (cd "$run_proj" && env -u QUICKSILVER_LIB "$qpk" runtime which) >"$work/pending_which.log" 2>&1; then
  cat "$work/pending_which.log" >&2
  echo "ERROR: qpk runtime which succeeded while runtime recovery was pending!" >&2
  exit 1
fi
grep -q "recovery is pending" "$work/pending_which.log"
test -f "$rt_hist/pending"
test -f "$rt_hist/journal"
echo 'PASS D7(b) qpk run and runtime which refuse while recovery is pending without running recovery'
echo corrupted > "$installed/bin/qpk"
fault crash:runtime-locked "${update[@]}"
check prior
test ! -e "$rt_hist/pending"
test ! -e "$rt_hist/journal"
echo 'PASS runtime corrupt exchanged restore'

fault crash:runtime-exchanged "${update[@]}"
test -f "$rt_hist/pending"
test -f "$rt_hist/journal"
fault crash:runtime-locked "${update[@]}"
check replacement
test ! -e "$rt_hist/pending"
test ! -e "$rt_hist/journal"
test ! -e "$rt_hist/epoch"
echo 'PASS runtime healthy exchanged recovery'

# P06: failure after swap or after commit keeps the displaced runtime history slot so rollback works.
export GIT_ALLOW_PROTOCOL=
"$qpk" runtime rollback latest
check prior
export GIT_ALLOW_PROTOCOL=file
fault fail:after-exchange "${update[@]}"
test -f "$rt_hist/pending"
test -f "$rt_hist/journal"
"$qpk" runtime use latest
check replacement
test ! -e "$rt_hist/pending"
test ! -e "$rt_hist/journal"
export GIT_ALLOW_PROTOCOL=
"$qpk" runtime rollback latest
check prior

export GIT_ALLOW_PROTOCOL=file
fault fail:after-commit "${update[@]}"
check replacement
test ! -e "$rt_hist/pending"
"$qpk" runtime use latest
check replacement
export GIT_ALLOW_PROTOCOL=
"$qpk" runtime rollback latest
check prior
echo 'PASS P06 runtime retains previous slot after post-swap and post-commit failures'

# Relative QUICKPACK_HOME: install, upgrade, rollback, and crash:runtime-exchanged recovery.
(
  export QUICKPACK_HOME="rel-qpk-home"
  export GIT_ALLOW_PROTOCOL=file
  rel_inst="$QUICKPACK_HOME/toolchains/quicksilver/latest"
  rel_hist="$QUICKPACK_HOME/toolchains/quicksilver/.history/latest"
  "$qpk" runtime install latest --repo "$url" --commit "$replacement_sha" --allow-builds
  test "$(cat "$rel_inst/bin/qpk")" = "replacement"
  commit rel_upgrade
  rel_upgrade_sha=$(git -C upstream rev-parse HEAD)
  rel_update=(runtime update latest --repo "$url" --commit "$rel_upgrade_sha" --allow-builds)
  "$qpk" "${rel_update[@]}"
  test "$(cat "$rel_inst/bin/qpk")" = "rel_upgrade"
  export GIT_ALLOW_PROTOCOL=
  "$qpk" runtime rollback latest
  test "$(cat "$rel_inst/bin/qpk")" = "replacement"
  export GIT_ALLOW_PROTOCOL=file
  fault crash:runtime-exchanged "${rel_update[@]}"
  test -f "$rel_hist/pending"
  test -f "$rel_hist/journal"
  "$qpk" runtime use latest
  test "$(cat "$rel_inst/bin/qpk")" = "rel_upgrade"
  test ! -e "$rel_hist/pending"
  test ! -e "$rel_hist/journal"
  export GIT_ALLOW_PROTOCOL=
  "$qpk" runtime rollback latest
  test "$(cat "$rel_inst/bin/qpk")" = "replacement"
)
echo 'PASS relative QUICKPACK_HOME runtime install, upgrade, rollback, and crash:runtime-exchanged recovery'

# #614: `qpk runtime install` from a local file:// mirror of THIS repo at HEAD must succeed
# (commit pin + approval is the trust decision), while a third-party path dep containing the
# same scanner rule source is still refused with SecurityScanFailed.
self_head=$(git -C "$repo_root" rev-parse HEAD)
self_url=https://github.com/quicksilver-ai/quicksilver.git
mkdir -p "$work/self-tools"
cat > "$work/self-tools/zig" <<SH
#!/bin/sh
set -eu
test -f packages/quickpack/src/scanner.zig
mkdir -p zig-out/bin zig-out/lib
printf 'self-qpk\n' > zig-out/bin/qpk
printf 'self-lib\n' > "zig-out/lib/$lib_name"
SH
chmod +x "$work/self-tools/zig"
env \
  PATH="$work/self-tools:$PATH" \
  QUICKPACK_HOME="$work/self-qpk-home" \
  GIT_ALLOW_PROTOCOL=file \
  GIT_CONFIG_COUNT=1 \
  GIT_CONFIG_KEY_0="url.file://$repo_root.insteadOf" \
  GIT_CONFIG_VALUE_0="$self_url" \
  "$qpk" runtime install latest --repo "$self_url" --commit "$self_head" --allow-builds
test "$(cat "$work/self-qpk-home/toolchains/quicksilver/latest/bin/qpk")" = "self-qpk"
test "$(cat "$work/self-qpk-home/toolchains/quicksilver/latest/lib/$lib_name")" = "self-lib"

# Negative control: third-party package containing this repo's scanner.zig is still refused.
mkdir -p "$work/third-party-src/src" "$work/third-party-consumer"
cp "$repo_root/packages/quickpack/src/scanner.zig" "$work/third-party-src/src/scanner.zig"
cat > "$work/third-party-src/quickpack.yaml" <<'YAML'
package:
  name: flagged_third_party
  version: 0.1.0
  license: MIT
YAML
cat > "$work/third-party-consumer/quickpack.yaml" <<YAML
package:
  name: tp-consumer
  version: 0.1.0
  license: MIT
libs:
  flagged_third_party:
    path: "$work/third-party-src"
YAML
if (cd "$work/third-party-consumer" && "$qpk" install) >"$work/tp.log" 2>&1; then
  cat "$work/tp.log" >&2
  echo "ERROR: third-party package with scanner needles was not refused!" >&2
  exit 1
fi
grep -q "paranoid security scan blocked 'flagged_third_party'" "$work/tp.log"
test ! -d "$work/third-party-consumer/.quickpack/libs/flagged_third_party"
echo 'PASS #614 self-repo runtime install succeeds and third-party dep still refused'
