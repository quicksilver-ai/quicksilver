#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# End-to-end guard for #1078: qpk sets ZIG_LOCAL_CACHE_DIR to a private temp dir
# for package builds so default and custom `zig build` commands leave no `.zig-cache`
# inside the package tree, while undeclared compiled binaries remain blocked by scan.
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo/scripts/ci/test-lib.sh"

qpk=$repo/zig-out/bin/qpk
if [[ $# -gt 0 ]]; then
  qpk=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
fi
[[ -x $qpk ]] || { echo "Missing executable $qpk" >&2; exit 1; }

work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT

export HOME="$work/home"
export QUICKPACK_HOME="$work/qpk-home"
mkdir -p "$HOME" "$QUICKPACK_HOME"

mit_license=$'MIT License\nPermission is hereby granted, free of charge, without restriction.\n'

# ── Z1: Zig fixture package with NO `build:` (uses default Zig adapter command) ──
mkdir -p "$work/z1/upstream/zig_default"
printf '%s' "$mit_license" > "$work/z1/upstream/zig_default/LICENSE"
cat > "$work/z1/upstream/zig_default/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    _ = b.standardOptimizeOption(.{});
    const wf = b.addWriteFiles();
    _ = wf.add("default.txt", "built-default\n");
    b.getInstallStep().dependOn(&b.addInstallDirectory(.{
        .source_dir = wf.getDirectory(),
        .install_dir = .prefix,
        .install_subdir = "share",
    }).step);
}
ZIG
cat > "$work/z1/quickpack.yaml" <<'YAML'
package:
  name: z1-default-zig
  version: 0.1.0
  license: MIT
kernels:
  zig_default:
    source: path
    path: ./upstream/zig_default
YAML

cd "$work/z1"
"$qpk" approve zig_default --endpoint cpu
"$qpk" install --endpoint cpu --allow-builds
"$qpk" verify --endpoint cpu
"$qpk" scan --endpoint cpu
[[ -f .quickpack/kernels/zig_default/zig-out/share/default.txt ]]
[[ ! -e .quickpack/kernels/zig_default/.zig-cache ]]
echo "PASS Z1: Zig fixture with no build: builds cleanly and leaves no .zig-cache"

# ── Z2: Zig fixture package whose own `build:` is a plain `zig build` ──
mkdir -p "$work/z2/upstream/zig_custom"
printf '%s' "$mit_license" > "$work/z2/upstream/zig_custom/LICENSE"
cat > "$work/z2/upstream/zig_custom/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    _ = b.standardOptimizeOption(.{});
    const wf = b.addWriteFiles();
    _ = wf.add("custom.txt", "built-custom\n");
    b.getInstallStep().dependOn(&b.addInstallDirectory(.{
        .source_dir = wf.getDirectory(),
        .install_dir = .prefix,
        .install_subdir = "share",
    }).step);
}
ZIG
cat > "$work/z2/quickpack.yaml" <<'YAML'
package:
  name: z2-custom-zig
  version: 0.1.0
  license: MIT
kernels:
  zig_custom:
    source: path
    path: ./upstream/zig_custom
    build: zig build
YAML

cd "$work/z2"
"$qpk" approve zig_custom --endpoint cpu
"$qpk" install --endpoint cpu --allow-builds
"$qpk" verify --endpoint cpu
"$qpk" scan --endpoint cpu
[[ -f .quickpack/kernels/zig_custom/zig-out/share/custom.txt ]]
[[ ! -e .quickpack/kernels/zig_custom/.zig-cache ]]
echo "PASS Z2: Zig fixture with plain 'build: zig build' builds cleanly and leaves no .zig-cache"

# ── Z3a: Compiled binary left in the package outside declared outputs is STILL blocked ──
mkdir -p "$work/z3a/upstream/rogue_bin"
printf '%s' "$mit_license" > "$work/z3a/upstream/rogue_bin/LICENSE"
printf 'int main(void) { return 0; }\n' > "$work/z3a/upstream/rogue_bin/main.c"
cat > "$work/z3a/quickpack.yaml" <<'YAML'
package:
  name: z3a-rogue-bin
  version: 0.1.0
  license: MIT
kernels:
  rogue_bin:
    source: path
    path: ./upstream/rogue_bin
    build: "cc main.c -o rogue"
YAML

cd "$work/z3a"
"$qpk" approve rogue_bin --endpoint cpu
set +e
"$qpk" install --endpoint cpu --allow-builds >"$work/z3a.log" 2>&1
z3a_rc=$?
set -e
if [[ $z3a_rc -eq 0 ]]; then
  echo "FAIL Z3a: undeclared compiled binary unexpectedly passed install scan" >&2
  cat "$work/z3a.log" >&2
  exit 1
fi
grep -Fq "rogue" "$work/z3a.log"
grep -Fq "unexpected-native-binary" "$work/z3a.log"
grep -Fq "SecurityScanFailed" "$work/z3a.log"
echo "PASS Z3a: undeclared compiled binary in kernel package is still blocked"

# ── Z3b: Backend package leaving an extra binary outside its declared library is STILL blocked ──
case "$(uname -s)" in
  Darwin) lib_ext=dylib; link_flag=-dynamiclib ;;
  *)      lib_ext=so;    link_flag=-shared ;;
esac
mkdir -p "$work/z3b/upstream/be_rogue"
printf '%s' "$mit_license" > "$work/z3b/upstream/be_rogue/LICENSE"
printf 'int ok(void) { return 1; }\n' > "$work/z3b/upstream/be_rogue/be.c"
printf 'int main(void) { return 0; }\n' > "$work/z3b/upstream/be_rogue/extra.c"
cat > "$work/z3b/quickpack.yaml" <<YAML
package:
  name: z3b-backend-rogue
  version: 0.1.0
  license: MIT
backends:
  be_rogue:
    source: path
    path: ./upstream/be_rogue
    adapter:
      kind: raw_asset
      entrypoints:
        cpu:
          library: libquickmetal.$lib_ext
          symbol: ok
          build: "cc -fPIC $link_flag be.c -o libquickmetal.$lib_ext && cc extra.c -o rogue_helper"
YAML

cd "$work/z3b"
"$qpk" approve be_rogue --endpoint cpu
set +e
"$qpk" install --endpoint cpu --allow-builds >"$work/z3b.log" 2>&1
z3b_rc=$?
set -e
if [[ $z3b_rc -eq 0 ]]; then
  echo "FAIL Z3b: extra undeclared binary next to declared backend library unexpectedly passed scan" >&2
  cat "$work/z3b.log" >&2
  exit 1
fi
grep -Fq "rogue_helper" "$work/z3b.log"
grep -Fq "unexpected-native-binary" "$work/z3b.log"
grep -Fq "SecurityScanFailed" "$work/z3b.log"
echo "PASS Z3b: extra binary outside declared backend output is still blocked"

# ── Z4: `qpk add backend:metal` drops the special `--cache-dir` flag ──
mkdir -p "$work/z4"
cd "$work/z4"
GIT_TERMINAL_PROMPT=0 \
GIT_CONFIG_COUNT=1 \
GIT_ALLOW_PROTOCOL=file \
GIT_CONFIG_KEY_0="url.file://$repo.insteadOf" \
GIT_CONFIG_VALUE_0="https://github.com/quicksilver-ai/quicksilver.git" \
QUICKSILVER_ENDPOINT=metal \
QPK_DEVICE=apple-m4 \
  "$qpk" init z4-app
GIT_TERMINAL_PROMPT=0 \
GIT_CONFIG_COUNT=1 \
GIT_ALLOW_PROTOCOL=file \
GIT_CONFIG_KEY_0="url.file://$repo.insteadOf" \
GIT_CONFIG_VALUE_0="https://github.com/quicksilver-ai/quicksilver.git" \
QUICKSILVER_ENDPOINT=metal \
QPK_DEVICE=apple-m4 \
  "$qpk" add backend:metal
grep -Fq "zig build quickmetal -Doptimize=ReleaseFast" quickpack.yaml
if grep -Fq -- "--cache-dir" quickpack.yaml; then
  echo "FAIL Z4: backend:metal still writes special --cache-dir flag:" >&2
  cat quickpack.yaml >&2
  exit 1
fi
echo "PASS Z4: backend:metal omits special --cache-dir flag"
echo "test-qpk-zig-build-cache: ALL CHECKS PASSED"
