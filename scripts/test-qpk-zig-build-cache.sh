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

# ── Z5 (#1548): fetched Zig dependency with relative `.path` sub-package builds cleanly ──
# Build a fixture tarball `dep_parent.tar.gz` whose `build.zig.zon` depends on a local
# relative `.path = "subpkg"` sub-package (mirroring Quicksilver's own `build.zig.zon`),
# fetch it into `z5_consumer/build.zig.zon`, and verify `qpk install --allow-builds`
# succeeds with a relative `ZIG_LOCAL_PKG_DIR` while leaving no `zig-pkg` or `.zig-cache`
# inside the installed package tree.
mkdir -p "$work/z5/serve" "$work/z5/src/dep_parent/subpkg" "$work/z5/upstream/z5_consumer"
(cd "$work/z5/src/dep_parent/subpkg" && zig init >/dev/null 2>&1)
cat > "$work/z5/src/dep_parent/subpkg/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    _ = b.addModule("subpkg", .{ .root_source_file = b.path("src/root.zig") });
}
ZIG
cat > "$work/z5/src/dep_parent/subpkg/src/root.zig" <<'ZIG'
pub const answer: u32 = 42;
ZIG

(cd "$work/z5/src/dep_parent" && zig init >/dev/null 2>&1)
dep_parent_fp=$(awk '/\.fingerprint = / {gsub(/,.*/, "", $3); print $3; exit}' "$work/z5/src/dep_parent/build.zig.zon")
cat > "$work/z5/src/dep_parent/build.zig.zon" <<ZON
.{
    .name = .dep_parent,
    .version = "0.1.0",
    .fingerprint = $dep_parent_fp,
    .paths = .{ "build.zig", "build.zig.zon", "src", "subpkg" },
    .dependencies = .{
        .subpkg = .{ .path = "subpkg" },
    },
}
ZON
cat > "$work/z5/src/dep_parent/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    const sub = b.dependency("subpkg", .{});
    const mod = b.addModule("dep_parent", .{
        .root_source_file = b.path("src/root.zig"),
    });
    mod.addImport("subpkg", sub.module("subpkg"));
}
ZIG
cat > "$work/z5/src/dep_parent/src/root.zig" <<'ZIG'
const subpkg = @import("subpkg");
pub fn value() u32 {
    return subpkg.answer;
}
ZIG

tar -czf "$work/z5/serve/dep_parent.tar.gz" -C "$work/z5/src" dep_parent

z5_port_file="$work/z5/http.port"
python3 -c '
import functools, http.server, os, socketserver, sys
root, pf = sys.argv[1], sys.argv[2]
class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args): pass
h = functools.partial(Quiet, directory=root)
# Not HTTPServer: it asks for the name of its address first, which can take many seconds on a CI Mac.
srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), h)
srv.daemon_threads = True
tmp = pf + ".tmp"
with open(tmp, "w") as f:
    f.write(str(srv.server_address[1]) + "\n")
os.replace(tmp, pf)
srv.serve_forever()
' "$work/z5/serve" "$z5_port_file" &
z5_srv_pid=$!
trap 'kill "$z5_srv_pid" 2>/dev/null || true; chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT
for _ in $(seq 1 600); do
  [[ -s "$z5_port_file" ]] && break
  kill -0 "$z5_srv_pid" 2>/dev/null || break
  sleep 0.1
done
[[ -s "$z5_port_file" ]] || { echo "FAIL Z5: the local web server did not start" >&2; exit 1; }
z5_port=$(cat "$z5_port_file")

printf '%s' "$mit_license" > "$work/z5/upstream/z5_consumer/LICENSE"
(cd "$work/z5/upstream/z5_consumer" && zig init >/dev/null 2>&1)
(cd "$work/z5/upstream/z5_consumer" && ZIG_LOCAL_CACHE_DIR="$work/z5/init-cache" zig fetch --save=dep_parent "http://127.0.0.1:${z5_port}/dep_parent.tar.gz" >/dev/null)
rm -rf "$work/z5/upstream/z5_consumer/.zig-cache" "$work/z5/upstream/z5_consumer/zig-pkg"
cat > "$work/z5/upstream/z5_consumer/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    const dep = b.dependency("dep_parent", .{});
    _ = dep.module("dep_parent");
    const wf = b.addWriteFiles();
    _ = wf.add("z5.txt", "built-with-relative-local-pkg\n");
    b.getInstallStep().dependOn(&b.addInstallDirectory(.{
        .source_dir = wf.getDirectory(),
        .install_dir = .prefix,
        .install_subdir = "share",
    }).step);
}
ZIG
cat > "$work/z5/quickpack.yaml" <<'YAML'
package:
  name: z5-relative-local-pkg
  version: 0.1.0
  license: MIT
kernels:
  z5_consumer:
    source: path
    path: ./upstream/z5_consumer
    build: zig build
YAML

cd "$work/z5"
"$qpk" approve z5_consumer --endpoint cpu
"$qpk" install --endpoint cpu --allow-builds
"$qpk" verify --endpoint cpu
"$qpk" scan --endpoint cpu
[[ -f .quickpack/kernels/z5_consumer/zig-out/share/z5.txt ]]
[[ ! -e .quickpack/kernels/z5_consumer/.zig-cache ]]
[[ ! -e .quickpack/kernels/z5_consumer/zig-pkg ]]
echo "PASS Z5: fetched Zig dep with relative .path sub-package builds cleanly and leaves no zig-pkg"

# ── Z7a: what locks and approvals hold for a package in a subfolder does not change ──
# The two pinned values are from the qpk before the build started in the subfolder.
z7a_repo="$work/z7a/repo"
mkdir -p "$z7a_repo/packages/part" "$work/z7a/app"
printf '%s' "$mit_license" > "$z7a_repo/LICENSE"
cat > "$z7a_repo/packages/part/quickpack.yaml" <<'YAML'
package:
  name: part
  version: 0.1.0
  kind: lib
  license: MIT
entrypoints:
  default:
    library: out/part.txt
    symbol: part_init
    build: mkdir -p out && echo built > out/part.txt
YAML
git -C "$z7a_repo" init -q -b main
git -C "$z7a_repo" add -A
GIT_AUTHOR_DATE='2026-01-01T00:00:00Z' GIT_COMMITTER_DATE='2026-01-01T00:00:00Z' \
  git -C "$z7a_repo" -c user.email=test@example.invalid -c user.name=fixture commit -q --no-gpg-sign -m part
z7a_commit=$(git -C "$z7a_repo" rev-parse HEAD)
cat > "$work/z7a/app/quickpack.yaml" <<YAML
package:
  name: z7a-app
  version: 0.1.0
  license: MIT
libs:
  part:
    source: git
    url: https://example.invalid/part.git
    rev: "$z7a_commit"
    subdir: packages/part
    files:
      - LICENSE
      - packages/part
YAML
cd "$work/z7a/app"
# PATH is part of an approval.
z7a_qpk() {
  PATH=/usr/bin:/bin GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.file://$z7a_repo.insteadOf" \
    GIT_CONFIG_VALUE_0=https://example.invalid/part.git "$qpk" "$@"
}
z7a_qpk lock --endpoint cpu
z7a_approved=$(z7a_qpk approve part --endpoint cpu 2>&1)
z7a_line="cd 'packages/part' && mkdir -p out && echo built > out/part.txt"
grep -Fq "$z7a_line" <<<"$z7a_approved"
z7a_permit=$(sed -n 's/.* build cd .*(\([0-9a-f]\{64\}\))$/\1/p' <<<"$z7a_approved")
z7a_prepared=$(sed -n 's/^ *prepared_sha256: *//p' quickpack.lock)
z7a_want_prepared=sha256-tree-v2:0bb0179c860c08239f91ac60e2a4948cac343dd36a9617c91c34c6aac47b45d4
z7a_want_permit=ccb0f8c8a40520388c42da1231f0bbb8d63c4a4334e3985f2e3802989e849a95
if [[ $z7a_prepared != "$z7a_want_prepared" ]]; then
  echo "FAIL Z7a: the lock of a package in a subfolder changed: '$z7a_prepared'" >&2
  z7a_failed=1
fi
# The approval also covers the system.
if [[ $(uname -sm) == "Darwin arm64" && $z7a_permit != "$z7a_want_permit" ]]; then
  echo "FAIL Z7a: the approval of a package in a subfolder changed: '$z7a_permit'" >&2
  z7a_failed=1
fi
[[ -z ${z7a_failed:-} ]] || exit 1
z7a_qpk install --endpoint cpu
cp quickpack.lock before.lock
rm -rf .quickpack
z7a_qpk install --frozen --endpoint cpu
cmp before.lock quickpack.lock
z7a_qpk lock --endpoint cpu
cmp before.lock quickpack.lock
echo "PASS Z7a: the lock and the approval of a package in a subfolder stay the same"

# ── Z7: a package in a subfolder of its repository builds in that folder and leaves no work folders ──
z7_sub=packages/closure_lib
z7_repo="$work/z7/repo"
mkdir -p "$z7_repo/$z7_sub" "$work/z7/app"
printf '%s' "$mit_license" > "$z7_repo/LICENSE"
(cd "$z7_repo/$z7_sub" && zig init >/dev/null 2>&1)
(cd "$z7_repo/$z7_sub" && ZIG_LOCAL_CACHE_DIR="$work/z7/init-cache" zig fetch --save=dep_parent "http://127.0.0.1:${z5_port}/dep_parent.tar.gz" >/dev/null)
rm -rf "$z7_repo/$z7_sub/.zig-cache" "$z7_repo/$z7_sub/zig-pkg"
cat > "$z7_repo/$z7_sub/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    const dep = b.dependency("dep_parent", .{});
    const lib = b.addLibrary(.{
        .name = "closure_lib",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = b.standardTargetOptions(.{}),
            .optimize = .ReleaseSmall,
        }),
    });
    lib.root_module.addImport("dep_parent", dep.module("dep_parent"));
    b.installArtifact(lib);
}
ZIG
cat > "$z7_repo/$z7_sub/src/root.zig" <<'ZIG'
const dep_parent = @import("dep_parent");
export fn closure_lib_value() u32 {
    return dep_parent.value();
}
ZIG
cat > "$z7_repo/$z7_sub/quickpack.yaml" <<'YAML'
package:
  name: closure_lib
  version: 0.1.0
  kind: lib
  license: MIT
entrypoints:
  default:
    library: zig-out/lib/libclosure_lib{ext}
    symbol: closure_lib_value
    build: zig build
YAML
git -C "$z7_repo" init -q -b main
git -C "$z7_repo" add -A
git -C "$z7_repo" -c user.email=test@example.invalid -c user.name=fixture commit -q --no-gpg-sign -m closure
z7_commit=$(git -C "$z7_repo" rev-parse HEAD)
cat > "$work/z7/app/quickpack.yaml" <<YAML
package:
  name: z7-closure
  version: 0.1.0
  license: MIT
libs:
  closure_lib:
    source: git
    url: https://example.invalid/closure.git
    rev: "$z7_commit"
    subdir: $z7_sub
    files:
      - LICENSE
      - $z7_sub
YAML

cd "$work/z7/app"
z7_qpk() {
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.file://$z7_repo.insteadOf" \
    GIT_CONFIG_VALUE_0=https://example.invalid/closure.git "$qpk" "$@"
}
z7_qpk approve closure_lib
# The saved text of the command is part of locks and approvals of earlier versions.
grep -Fq "cd '$z7_sub' && zig build" .quickpack/libs/closure_lib/.quickpack-adapted.yaml 2>/dev/null ||
  z7_qpk install --no-build
grep -Fq "cd '$z7_sub' && zig build" .quickpack/libs/closure_lib/.quickpack-adapted.yaml
z7_qpk install --allow-builds
z7_qpk verify
z7_tree=.quickpack/libs/closure_lib
[[ -n $(find "$z7_tree/$z7_sub/zig-out/lib" -name 'libclosure_lib.*') ]]
z7_left=$(find "$z7_tree" \( -name zig-pkg -o -name zig-local-pkg -o -name .zig-cache -o -name 'zig-local-cache' \) -print)
if [[ -n $z7_left ]]; then
  echo "FAIL Z7: the build left work folders of Zig in the installed package:" >&2
  echo "$z7_left" >&2
  exit 1
fi
kill "$z5_srv_pid" 2>/dev/null || true
echo "PASS Z7: a package in a subfolder builds there and leaves no work folders of Zig"

# ── Z6 (#1928): data files install on every path, a match in one is printed once, a script is refused ──
mkdir -p "$work/z6/upstream/mixed/data" "$work/z6/app"
printf '%s' "$mit_license" > "$work/z6/upstream/mixed/LICENSE"
# A container that holds text, a table with the executable bit that the build reads, and UTF-16 text.
printf 'a.txt\0\0\0 sudo make install\n' > "$work/z6/upstream/mixed/data/notes.bin"
{ head -c 2000 /dev/zero | tr '\0' '\237'; printf '\0\0\200\077'; } > "$work/z6/upstream/mixed/data/table"
chmod 755 "$work/z6/upstream/mixed/data/table"
printf '\377\376h\0i\0\n\0' > "$work/z6/upstream/mixed/data/utf16.txt"
cat > "$work/z6/upstream/mixed/quickpack.yaml" <<'YAML'
package:
  name: mixed
  version: 0.1.0
  kind: lib
  license: MIT
YAML
z6_manifest() {
  printf 'package:\n  name: z6-app\n  version: 0.1.0\n  license: MIT\nlibs:\n  mixed:\n    source: path\n    path: ../upstream/mixed\n'
}
z6_install() { # <case> <findings expected once each>...
  local name=$1 log="$work/z6-$1.log" want n
  shift
  "$qpk" install --endpoint cpu --allow-builds >"$log" 2>&1 || { echo "FAIL Z6 $name: install refused" >&2; cat "$log" >&2; exit 1; }
  for want in "$@"; do
    n=$(grep -F '[WARN]' "$log" | grep -Fc "$want" || true)
    [[ $n == 1 ]] || { echo "FAIL Z6 $name: '$want' printed $n times, want 1" >&2; cat "$log" >&2; exit 1; }
  done
  "$qpk" verify --endpoint cpu
  "$qpk" scan --endpoint cpu
}
notes='data/notes.bin:1 (priv-escalation)'
utf16='data/utf16.txt (embedded-nul-in-text)'
cd "$work/z6/app"
export QUICKSILVER_ENDPOINT=cpu # `qpk patch edit` has no --endpoint
z6_manifest > quickpack.yaml
z6_install source "$notes" "$utf16"

"$qpk" patch edit mixed data/table
printf 'x\0\0 export LD_PRELOAD=/tmp/x.so\n' > patches/mixed/data/extra.bin
cat patches/mixed/data/extra.bin >> patches/mixed/data/table
rm patches/mixed/data/extra.bin
# The table keeps its executable bit in the package, so the new text in it is refused there.
if "$qpk" install --endpoint cpu >"$work/z6-patched-exec.log" 2>&1; then
  echo "FAIL Z6: a HIGH pattern in an executable file passed" >&2
  exit 1
fi
grep -Fq 'data/table' "$work/z6-patched-exec.log"
grep -Fq 'so-injection' "$work/z6-patched-exec.log"
rm -rf patches .quickpack quickpack.lock
z6_manifest > quickpack.yaml
"$qpk" install --endpoint cpu >/dev/null 2>&1
"$qpk" patch edit mixed data/notes.bin
printf 'x\0\0 export LD_PRELOAD=/tmp/x.so\n' >> patches/mixed/data/notes.bin
z6_install patched "$notes" 'data/notes.bin:2 (so-injection)' "$utf16"

# The build names the data that it reads and writes, and its output holds a match too.
rm -rf patches .quickpack quickpack.lock
z6_manifest > quickpack.yaml
printf '    build: mkdir -p built && cat data/table data/notes.bin > built/out.bin && dd if=/dev/zero of=built/zero.bin bs=1024 count=8\n' >> quickpack.yaml
"$qpk" approve mixed --endpoint cpu
z6_install built "$notes" 'built/out.bin:1 (priv-escalation)' "$utf16"
rm -rf .quickpack
z6_install stored-build "$notes" 'built/out.bin:1 (priv-escalation)' "$utf16"

rm -rf .quickpack quickpack.lock
z6_manifest > quickpack.yaml
printf '    adapter:\n      kind: raw_asset\n' >> quickpack.yaml
z6_install adapted "$notes" "$utf16"

# The same bytes with a script ending are refused.
cp "$work/z6/upstream/mixed/data/notes.bin" "$work/z6/upstream/mixed/data/notes.sh"
rm -rf .quickpack quickpack.lock
z6_manifest > quickpack.yaml
if "$qpk" install --endpoint cpu >"$work/z6-script.log" 2>&1; then
  echo "FAIL Z6: a script with a HIGH pattern passed" >&2
  exit 1
fi
grep -Fq 'data/notes.sh:1 (priv-escalation)' "$work/z6-script.log"
grep -Fq "SecurityScanFailed" "$work/z6-script.log"
echo "PASS Z6: data files install on every path, their matches are printed once, scripts are refused"
echo "test-qpk-zig-build-cache: ALL CHECKS PASSED"
