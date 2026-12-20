#!/usr/bin/env bash
# Verifies qpk's standalone build root (`packages/quickpack/build.zig` + `build.zig.zon`),
# source-archive isolation, installer `--from-source` (tag-style archive & 0.6.0 refusal),
# and lazy root forwarding without `packages/quickpack`.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"

zig_bin=${ZIG:-zig}
version=$(awk '/^  version: / {print $2; exit}' packages/quickpack/quickpack.yaml)
device=$(awk '/^  version: / {print $2; exit}' packages/quickdevice/quickpack.yaml)

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) target=darwin-arm64 ;;
  Linux-aarch64) target=linux-arm64 ;;
  Linux-x86_64) target=linux-x86_64 ;;
  *) echo "Unsupported host $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# T1: Release source archive (from single-owner scripts/qpk-source-archive.sh --prefix)
#     built offline into an empty prefix installs ONLY bin/qpk and bin/quickdevice,
#     passes smoke checks, and installs cleanly through install-qpk.sh --from-source.
archive="$work/qpk-$version-source.tar.gz"
scripts/qpk-source-archive.sh --prefix="quicksilver-qpk-v$version/" "$archive"

mkdir -p "$work/t1-src" "$work/t1-prefix" "$work/t1-cache"
tar -xzf "$archive" -C "$work/t1-src"
top_dir="$work/t1-src/quicksilver-qpk-v$version"
test -f "$top_dir/packages/quickpack/build.zig"

(
  cd "$top_dir/packages/quickpack"
  ZIG_GLOBAL_CACHE_DIR="$work/t1-cache" "$zig_bin" build -Doptimize=ReleaseSafe --prefix "$work/t1-prefix"
)

actual_files=$(cd "$work/t1-prefix" && find . -type f -o -type l | sed 's|^\./||' | sort)
expected_files=$(printf 'bin/qpk\nbin/quickdevice\n')
if [[ "$actual_files" != "$expected_files" ]]; then
  echo "FAIL T1: prefix contents mismatch:" >&2
  printf 'expected:\n%s\nactual:\n%s\n' "$expected_files" "$actual_files" >&2
  exit 1
fi
qpk_t1_out=$("$work/t1-prefix/bin/qpk" --version 2>&1)
grep -Fq "qpk $version" <<<"$qpk_t1_out"
"$work/t1-prefix/bin/quickdevice" probe --no-overlay --no-metal --json >/dev/null
echo "PASS T1a: tag-style archive default build installs only bin/qpk and bin/quickdevice"

# T1b: Real installer --from-source against the tag-style archive with a throwaway signing key.
release="$work/release"
install_dir="$work/install bin"
mkdir -p "$release" "$install_dir"
cp "$archive" "$release/qpk-$version-source.tar.gz"
cp scripts/install-qpk.sh "$release/install-qpk.sh"
printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","zig":"0.17.1","quickdevice":"%s"}\n' "$version" "$device" > "$release/provenance.json"
openssl genrsa -out "$work/priv.pem" 2048 2>/dev/null
openssl rsa -in "$work/priv.pem" -pubout -out "$work/raw-pub.pem" 2>/dev/null
openssl pkey -pubin -in "$work/raw-pub.pem" -outform PEM -out "$release/release.pem" 2>/dev/null
key_sha=$(openssl pkey -pubin -in "$release/release.pem" -outform DER | shasum -a 256 | awk '{print $1}')
(
  cd "$release"
  shasum -a 256 "qpk-$version-source.tar.gz" provenance.json install-qpk.sh release.pem > SHA256SUMS
  openssl dgst -sha256 -sign "$work/priv.pem" -out SHA256SUMS.sig SHA256SUMS
)
QPK_INSTALL_DIR="$install_dir" \
QPK_RELEASE_KEY="$release/release.pem" \
QPK_RELEASE_KEY_SHA256="$key_sha" \
  bash scripts/install-qpk.sh --release-dir "$release" --version "$version" --from-source
qpk_t1b_out=$("$install_dir/qpk" --version 2>&1)
grep -Fq "qpk $version" <<<"$qpk_t1b_out"
qdev_t1b_out=$("$install_dir/quickdevice" --version 2>&1)
grep -Fq "quickdevice $device" <<<"$qdev_t1b_out"
echo "PASS T1b: install-qpk.sh --from-source succeeds on tag-style archive ($target)"

# T2: Package-graph isolation — building ONLY the qpk package closure (from single-owner
#     scripts/qpk-source-archive.sh --print-packages) succeeds with zero root files, and adding
#     a `b.path("../../src/x")` reference inside packages/quickpack/build.zig fails the build.
qpk_pkg_raw=$(scripts/qpk-source-archive.sh --print-packages)
qpk_packages=()
while IFS= read -r pkg; do
  [[ -n "$pkg" ]] && qpk_packages+=("$pkg")
done <<<"$qpk_pkg_raw"
[[ ${#qpk_packages[@]} -gt 0 ]] || { echo "FAIL T2: empty package list from scripts/qpk-source-archive.sh" >&2; exit 1; }

mkdir -p "$work/t2/packages" "$work/t2-prefix" "$work/t2-cache"
for pkg in "${qpk_packages[@]}"; do
  cp -R "$top_dir/packages/$pkg" "$work/t2/packages/$pkg"
done
(
  cd "$work/t2/packages/quickpack"
  ZIG_GLOBAL_CACHE_DIR="$work/t2-cache" "$zig_bin" build --prefix "$work/t2-prefix"
)
echo "PASS T2a: packages/{${qpk_packages[*]}} builds with zero root files"

# T2c (PG-Q S1): Building quickpack inside a foreign git repository (or vendored subdir)
#                must fall back to `rev: main`, never leaking the foreign repo's HEAD SHA.
mkdir -p "$work/t2-foreign/vendor/quicksilver/packages" "$work/t2-foreign-prefix" "$work/t2-foreign-consumer"
for pkg in "${qpk_packages[@]}"; do
  cp -R "$top_dir/packages/$pkg" "$work/t2-foreign/vendor/quicksilver/packages/$pkg"
done
(
  cd "$work/t2-foreign"
  git init -q
  git config user.email test@example.invalid
  git config user.name fixture
  git add .
  git commit -qm "foreign repo commit"
)
foreign_sha=$(git -C "$work/t2-foreign" rev-parse HEAD)
(
  cd "$work/t2-foreign/vendor/quicksilver/packages/quickpack"
  ZIG_GLOBAL_CACHE_DIR="$work/t2-cache" "$zig_bin" build --prefix "$work/t2-foreign-prefix"
)
(
  cd "$work/t2-foreign-consumer"
  QUICKPACK_HOME="$work/t2-foreign-home" "$work/t2-foreign-prefix/bin/qpk" init foreign_consumer
  QUICKPACK_HOME="$work/t2-foreign-home" "$work/t2-foreign-prefix/bin/qpk" add backend:metal --no-install
  grep -Fq "rev: main" quickpack.yaml
  if grep -Fq "$foreign_sha" quickpack.yaml; then
    echo "FAIL T2c: foreign git repo HEAD ($foreign_sha) leaked into backend:metal rev" >&2
    exit 1
  fi
)
echo "PASS T2c: foreign git repo falls back to backend:metal rev=main (no foreign SHA leak)"

# T2d (#775): `-Dhost-rev` rejects empty/whitespace/malformed/short-SHA/refs-pull inputs via
#             manifest.zig's single-owner comptime check (from both packages/quickpack and the
#             repo root build), accepts 'main', and ambient `GIT_DIR` does not break
#             `qpk-host-rev` detection.
for bad_rev in "" "   " "--upload-pack=evil" "abcdef" "abc1234" "refs/pull/1/head" "^0.1.0" "foo bar"; do
  if (cd "$work/t2/packages/quickpack" && ZIG_GLOBAL_CACHE_DIR="$work/t2-cache" "$zig_bin" build -Dhost-rev="$bad_rev" --prefix "$work/t2-bad-rev" >"$work/t2-bad-rev.log" 2>&1); then
    echo "FAIL T2d: -Dhost-rev='$bad_rev' unexpectedly succeeded" >&2
    exit 1
  fi
  grep -Fq "invalid -Dhost-rev" "$work/t2-bad-rev.log"
done
if (cd "$PWD" && ZIG_GLOBAL_CACHE_DIR="$work/t2-cache" "$zig_bin" build qpk -Dhost-rev=abc1234 -Dprecompile-metal=false --prefix "$work/t2-root-bad" >"$work/t2-root-bad.log" 2>&1); then
  echo "FAIL T2d: root zig build qpk -Dhost-rev=abc1234 unexpectedly succeeded" >&2
  exit 1
fi
grep -Fq "invalid -Dhost-rev" "$work/t2-root-bad.log"
(
  cd "$work/t2/packages/quickpack"
  ZIG_GLOBAL_CACHE_DIR="$work/t2-cache" "$zig_bin" build -Dhost-rev=main --prefix "$work/t2-main-rev"
)
(
  cd "$PWD/packages/quickpack"
  GIT_DIR="$work/nonexistent-git-dir" GIT_WORK_TREE="$work/nonexistent-wt" \
    ZIG_GLOBAL_CACHE_DIR="$work/t2-cache" "$zig_bin" build --prefix "$work/t2-gitdir-prefix"
)
host_head=$(git -C "$PWD" rev-parse HEAD)
mkdir -p "$work/t2-gitdir-consumer"
(
  cd "$work/t2-gitdir-consumer"
  QUICKPACK_HOME="$work/t2-gitdir-home" "$work/t2-gitdir-prefix/bin/qpk" init gitdir_consumer
  QUICKPACK_HOME="$work/t2-gitdir-home" "$work/t2-gitdir-prefix/bin/qpk" add backend:metal --no-install
  grep -Fq "rev: $host_head" quickpack.yaml
)
echo "PASS T2d: -Dhost-rev validation fails closed and qpk-host-rev ignores ambient GIT_DIR"

python3 - "$work/t2/packages/quickpack/build.zig" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
src = p.read_text()
needle = '    b.getInstallStep().dependOn(&install_qpk.step);'
assert needle in src
injected = '    b.getInstallStep().dependOn(&b.addInstallFile(b.path("../../src/x"), "share/escape").step);\n'
p.write_text(src.replace(needle, injected + needle, 1))
PY
if (cd "$work/t2/packages/quickpack" && ZIG_GLOBAL_CACHE_DIR="$work/t2-cache" "$zig_bin" build --prefix "$work/t2-prefix-fail" 2>"$work/t2-fail.log"); then
  echo "FAIL T2b: b.path('../../src/x') in packages/quickpack/build.zig unexpectedly succeeded" >&2
  exit 1
fi
echo "PASS T2b: b.path('../../src/x') in packages/quickpack/build.zig fails isolated build"

# T3: A broken `@import` added to the repo ROOT build.zig does NOT break packages/quickpack build.
mkdir -p "$work/t3-src" "$work/t3-prefix" "$work/t3-cache"
tar -xzf "$archive" -C "$work/t3-src"
t3_top="$work/t3-src/quicksilver-qpk-v$version"
printf '\nconst _root_only_break = @import("src/nonexistent_root_only_file.zig");\n' >> "$t3_top/build.zig"
(
  cd "$t3_top/packages/quickpack"
  ZIG_GLOBAL_CACHE_DIR="$work/t3-cache" "$zig_bin" build --prefix "$work/t3-prefix"
)
echo "PASS T3: root build.zig @import break does not affect packages/quickpack build"

# T4: An old 0.6.0-layout archive (no packages/quickpack/build.zig) is refused with a clear 0.6.0 message.
old_release="$work/old-release"
old_tree="$work/old-tree"
mkdir -p "$old_release" "$old_tree"
cp "$top_dir/build.zig" "$top_dir/build.zig.zon" "$old_tree/"
COPYFILE_DISABLE=1 tar -czf "$old_release/qpk-0.6.0-source.tar.gz" -C "$old_tree" build.zig build.zig.zon
cp scripts/install-qpk.sh "$old_release/install-qpk.sh"
cp "$release/release.pem" "$old_release/release.pem"
printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v0.6.0","zig":"0.17.1","quickdevice":"%s"}\n' "$device" > "$old_release/provenance.json"
(
  cd "$old_release"
  shasum -a 256 qpk-0.6.0-source.tar.gz provenance.json install-qpk.sh release.pem > SHA256SUMS
  openssl dgst -sha256 -sign "$work/priv.pem" -out SHA256SUMS.sig SHA256SUMS
)
if QPK_INSTALL_DIR="$work/old-install" \
   QPK_RELEASE_KEY="$old_release/release.pem" \
   QPK_RELEASE_KEY_SHA256="$key_sha" \
   bash scripts/install-qpk.sh --release-dir "$old_release" --version 0.6.0 --from-source >"$work/t4.log" 2>&1; then
  echo "FAIL T4: old-layout archive unexpectedly succeeded" >&2
  exit 1
fi
grep -Fq "no packages/quickpack/build.zig in the source archive" "$work/t4.log"
grep -Fq "0.6.0" "$work/t4.log"
echo "PASS T4: old-layout 0.6.0 source archive refused with clear message"

# T4b (N4): A source archive whose build installs an extra file outside bin/ (e.g. lib/libextra.dylib)
#           is refused by install-qpk.sh --from-source.
extra_release="$work/extra-release"
extra_src="$work/extra-src"
mkdir -p "$extra_release" "$extra_src"
tar -xzf "$archive" -C "$extra_src"
extra_top="$extra_src/quicksilver-qpk-v$version"
python3 - "$extra_top/packages/quickpack/build.zig" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
src = p.read_text()
needle = '    b.getInstallStep().dependOn(&install_qpk.step);'
assert needle in src
injected = '    b.getInstallStep().dependOn(&b.addInstallFile(b.path("build.zig.zon"), "lib/libextra.dylib").step);\n'
p.write_text(src.replace(needle, injected + needle, 1))
PY
COPYFILE_DISABLE=1 tar -czf "$extra_release/qpk-$version-source.tar.gz" -C "$extra_src" "quicksilver-qpk-v$version"
cp scripts/install-qpk.sh "$extra_release/install-qpk.sh"
cp "$release/release.pem" "$extra_release/release.pem"
printf '{"repository":"quicksilver-ai/quicksilver","tag":"qpk-v%s","zig":"0.17.1","quickdevice":"%s"}\n' "$version" "$device" > "$extra_release/provenance.json"
(
  cd "$extra_release"
  shasum -a 256 "qpk-$version-source.tar.gz" provenance.json install-qpk.sh release.pem > SHA256SUMS
  openssl dgst -sha256 -sign "$work/priv.pem" -out SHA256SUMS.sig SHA256SUMS
)
if QPK_INSTALL_DIR="$work/extra-install" \
   QPK_RELEASE_KEY="$extra_release/release.pem" \
   QPK_RELEASE_KEY_SHA256="$key_sha" \
   bash scripts/install-qpk.sh --release-dir "$extra_release" --version "$version" --from-source >"$work/t4b.log" 2>&1; then
  echo "FAIL T4b: source archive emitting extra lib/libextra.dylib unexpectedly succeeded" >&2
  exit 1
fi
grep -Fq "unexpected source-build prefix contents" "$work/t4b.log"
echo "PASS T4b: install-qpk.sh --from-source refuses extra prefix output outside bin/"

# T5: Partial root checkout without packages/quickpack still configures and builds `zig build lib` (lazy dep),
#     while `zig build qpk`, `qpk-patch-probe`, and `quickpack-test` fail with a clear message (N2).
mkdir -p "$work/t5-src" "$work/t5-prefix" "$work/t5-cache"
t5_full_archive="$work/t5-full-repo.tar.gz"
git archive --format=tar.gz --prefix="quicksilver-qpk-v$version/" HEAD > "$t5_full_archive"
tar -xzf "$t5_full_archive" -C "$work/t5-src"
t5_top="$work/t5-src/quicksilver-qpk-v$version"
rm -rf "$t5_top/packages/quickpack"
(
  cd "$t5_top"
  ZIG_GLOBAL_CACHE_DIR="$work/t5-cache" "$zig_bin" build lib -Dprecompile-metal=false --prefix "$work/t5-prefix"
)
for missing_step in qpk qpk-patch-probe quickpack-test; do
  if (cd "$t5_top" && ZIG_GLOBAL_CACHE_DIR="$work/t5-cache" "$zig_bin" build "$missing_step" --prefix "$work/t5-prefix" >"$work/t5-$missing_step.log" 2>&1); then
    echo "FAIL T5: zig build $missing_step unexpectedly succeeded without packages/quickpack" >&2
    exit 1
  fi
  grep -Fq "packages/quickpack is not in this tree" "$work/t5-$missing_step.log"
done
echo "PASS T5: partial root without packages/quickpack builds lib and fails qpk/qpk-patch-probe/quickpack-test clearly"

# T6: release-qpk.yml on.pull_request.paths covers every packages/* entry from
#     scripts/qpk-source-archive.sh --print-packages (and fails closed if one is dropped),
#     and scripts/qpk-source-archive.sh works without --prefix under /bin/bash (Bash 3.2 set -u).
/bin/bash scripts/qpk-source-archive.sh "$work/t6-noprefix.tar.gz"
grep -Fxq "packages/qsenv/src/qsenv.zig" <<<"$(tar -tzf "$work/t6-noprefix.tar.gz")"
scripts/qpk-source-archive.sh --check-workflow
grep -Fv "packages/qsenv/**" .github/workflows/release-qpk.yml > "$work/release-qpk-missing.yml"
if scripts/qpk-source-archive.sh --check-workflow "$work/release-qpk-missing.yml" >"$work/t6-fail.log" 2>&1; then
  echo "FAIL T6: --check-workflow unexpectedly passed with packages/qsenv/** removed" >&2
  exit 1
fi
grep -Fq "packages/qsenv/**" "$work/t6-fail.log"
echo "PASS T6: release-qpk.yml on.pull_request.paths matches qpk-source-archive.sh package closure"
