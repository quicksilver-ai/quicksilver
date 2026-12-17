#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
script="$root/scripts/tag-qpk-packages.sh"
qpk="$root/zig-out/bin/qpk"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
export GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid
export GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid
export GIT_TERMINAL_PROMPT=0

git_fx() {
  local repo=$1
  shift
  git -C "$repo" -c commit.gpgsign=false -c tag.gpgsign=false \
    -c user.name=fixture -c user.email=fixture@example.invalid "$@"
}

git_bare() {
  local repo=$1
  shift
  git --git-dir="$repo" -c commit.gpgsign=false -c tag.gpgsign=false \
    -c user.name=fixture -c user.email=fixture@example.invalid "$@"
}

pkg_manifest() {
  local dir=$1 name=$2 version=$3 license=${4:-Apache-2.0}
  mkdir -p "$dir"
  {
    echo 'package:'
    echo "  name: $name"
    echo "  version: $version"
    echo '  kind: lib'
    [ -n "$license" ] && echo "  license: $license"
    echo 'scripts:'
    echo '  build: true'
  } > "$dir/quickpack.yaml"
}

base=$work/base
pkg_manifest "$base" quicksilver 0.1.0
cat >> "$base/quickpack.yaml" <<'YAML'
entrypoints:
  default:
    library: zig-out/lib/libquicksilver.so
    symbol: qs_ext_init_backend
    build: zig build lib -Doptimize=ReleaseFast
libs:
  quickbatch:
    source: github
    repo: quicksilver-ai/quicksilver
    subdir: packages/quickbatch
    version: "^0.1.0"
backends:
  quickmetal:
    source: "backend:metal"
    endpoints: [metal]
YAML
pkg_manifest "$base/packages/quickbatch" quickbatch 0.1.0
pkg_manifest "$base/packages/backends/quickmetal" quickmetal 0.1.0

out=$(bash "$script" --check --root "$base")
grep -Fq 'ok quicksilver@0.1.0 (.)' <<<"$out"
grep -Fq 'ok quickbatch@0.1.0 (packages/quickbatch)' <<<"$out"
grep -Fq 'ok quickmetal@0.1.0 (packages/backends/quickmetal)' <<<"$out"
grep -Fq '3 package manifest(s) valid' <<<"$out"
echo 'check discovery passed'

expect_check_fail() {
  local desc=$1 dir=$2 needle=$3
  if out=$(bash "$script" --check --root "$dir" 2>&1); then
    echo "expected check failure: $desc" >&2
    exit 1
  fi
  grep -Fq "$needle" <<<"$out" || { echo "missing '$needle' for $desc:" >&2; echo "$out" >&2; exit 1; }
}

bad=$work/bad
mutate() {
  rm -rf "$bad"
  cp -R "$base" "$bad"
  eval "$1"
  expect_check_fail "$2" "$bad" "$3"
}
mutate 'sed -i.bak "s/^  license: Apache-2.0/  license: MIT/" "$bad/packages/quickbatch/quickpack.yaml"' 'non-Apache license' 'package.license must be Apache-2.0'
mutate 'sed -i.bak "s/^  license: Apache-2.0//" "$bad/packages/quickbatch/quickpack.yaml"' 'missing license' 'package.license must be Apache-2.0'
mutate 'sed -i.bak "s/version: 0.1.0/version: 1.2/" "$bad/packages/quickbatch/quickpack.yaml"' 'invalid semver' 'invalid SemVer package.version'
mutate 'sed -i.bak "s/name: quickbatch/name: bad\/name/" "$bad/packages/quickbatch/quickpack.yaml"' 'invalid name' 'invalid package.name'
mutate 'printf "libs:\n  sibling:\n    source: path\n    path: ../x\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'source: path' 'source: path is not allowed'
mutate 'printf "libs:\n  sibling:\n    source: github\n    repo: quicksilver-ai/quicksilver\n    subdir: packages/quickdraft\n    rev: main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'rev: main sibling' "floating rev 'main'"
mutate 'printf "libs:\n  sibling:\n    source: github\n    repo: https://github.com/quicksilver-ai/quicksilver.git\n    subdir: packages/quickdraft\n    rev: main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'rev: main sibling url' "floating rev 'main'"
mutate 'printf "libs:\n  quickdraft: github:quicksilver-ai/quicksilver//packages/quickdraft@main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'shorthand floating sibling' "floating ref 'main'"
mutate 'printf "libs:\n  sibling:\n    source: git\n    url: ssh://git@github.com/quicksilver-ai/quicksilver.git\n    subdir: packages/quickdraft\n    rev: main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'ssh url floating sibling' "floating rev 'main'"
mutate 'printf "libs:\n  sibling:\n    source: git\n    url: ssh://git@github.com:22/quicksilver-ai/quicksilver.git\n    subdir: packages/quickdraft\n    rev: main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'ssh url with port floating sibling' "floating rev 'main'"
mutate 'printf "libs:\n  sibling:\n    source: git\n    url: git://github.com/quicksilver-ai/quicksilver.git\n    subdir: packages/quickdraft\n    rev: main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'git url floating sibling' "floating rev 'main'"
mutate 'printf "libs:\n  sibling:\n    source: git\n    url: https://user@github.com/quicksilver-ai/quicksilver.git\n    subdir: packages/quickdraft\n    rev: main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'https userinfo url floating sibling' "floating rev 'main'"
mutate 'printf "libs:\n  sibling:\n    source: git\n    url: ssh://git@github.com/quicksilver-ai/quicksilver.git\n    subdir: packages/quickdraft\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'ssh url sibling without rev' 'sibling dependency must declare version or tag'
mutate 'printf "libs:\n  quickdraft: git+ssh://git@github.com/quicksilver-ai/quicksilver.git\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'git+ssh sibling shorthand without ref (HEAD)' "floating ref 'HEAD'"
mutate 'printf "libs:\n  quickdraft: git+git@github.com:quicksilver-ai/quicksilver.git\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'git+git@ sibling shorthand without ref (HEAD)' "floating ref 'HEAD'"
mutate 'printf "libs:\n  quickdraft: git+git@github.com:quicksilver-ai/quicksilver.git@main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'git+git@ sibling shorthand floating main' "floating ref 'main'"
mutate 'printf "libs:\n  quickdraft:\n    source: git+git@github.com:quicksilver-ai/quicksilver.git@master\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'source git+git@ sibling shorthand floating master' "floating ref 'master'"
mutate 'printf "libs:\n  quickdraft: git+ssh://git@github.com/quicksilver-ai/quicksilver.git//packages/quickdraft@refs/heads/main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'git+ssh sibling shorthand subdir refs/heads/main' "floating ref 'refs/heads/main'"
mutate 'printf "libs:\n  quickdraft: git+github.com/quicksilver-ai/quicksilver@main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'git+github.com sibling shorthand floating main' "floating ref 'main'"
mutate 'printf "libs:\n  quickdraft: git:github.com/quicksilver-ai/quicksilver//packages/quickdraft@main\n" >> "$bad/packages/quickbatch/quickpack.yaml"' 'git:github.com sibling shorthand subdir floating main' "floating ref 'main'"
mutate 'rm "$bad/packages/quickbatch/quickpack.yaml"' 'missing manifest' 'packages/quickbatch: missing quickpack.yaml'
mutate 'mkdir -p "$bad/packages/quickformats"' 'empty package dir' 'packages/quickformats: missing quickpack.yaml'
mutate 'mkdir -p "$bad/packages/backends/quickcuda"' 'empty backend dir' 'packages/backends/quickcuda: missing quickpack.yaml'
mutate 'sed -i.bak "s/name: quickmetal/name: quickbatch/" "$bad/packages/backends/quickmetal/quickpack.yaml"' 'duplicate package name' "duplicate package name 'quickbatch'"
echo 'check validation passed'

other=$work/other
cp -R "$base" "$other"
printf 'libs:\n  other:\n    source: github\n    repo: davidtai/turbonax\n    rev: main\n' >> "$other/packages/quickbatch/quickpack.yaml"
bash "$script" --check --root "$other" >/dev/null
echo 'non-sibling deps passed'

pinned=$work/pinned
cp -R "$base" "$pinned"
cat >> "$pinned/packages/quickbatch/quickpack.yaml" <<'YAML'
libs:
  sibling_ssh:
    source: git
    url: ssh://git@github.com/quicksilver-ai/quicksilver.git
    subdir: packages/quickdraft
    rev: 0123456789abcdef0123456789abcdef01234567
  sibling_ssh_port:
    source: git
    url: ssh://git@github.com:22/quicksilver-ai/quicksilver.git
    subdir: packages/quickdraft
    rev: v0.2.0
  sibling_git:
    source: git
    url: git://github.com/quicksilver-ai/quicksilver.git
    subdir: packages/quickdraft
    tag: v0.2.0
  sibling_https_user:
    source: git
    url: https://user@github.com/quicksilver-ai/quicksilver.git
    subdir: packages/quickdraft
    version: "^0.1.0"
  sibling_shorthand_ssh:
    source: git+ssh://git@github.com/quicksilver-ai/quicksilver.git@0123456789abcdef0123456789abcdef01234567
  sibling_shorthand_scp:
    source: git+git@github.com:quicksilver-ai/quicksilver.git@v0.2.0
  non_sibling_ssh:
    source: git
    url: ssh://git@github.com/davidtai/turbonax.git
    rev: main
YAML
bash "$script" --check --root "$pinned" >/dev/null
echo 'pinned and non-sibling URL forms passed'

repo=$work/repo
cp -R "$base" "$repo"
git_fx "$repo" init -q -b main
git_fx "$repo" add .
git_fx "$repo" commit -qm 'initial packages'
head_sha=$(git_fx "$repo" rev-parse HEAD)
out=$(QPK="$qpk" bash "$script" --root "$repo")
grep -Fq "would create quicksilver@0.1.0 -> $head_sha" <<<"$out"
grep -Fq "would create quickbatch@0.1.0 -> $head_sha" <<<"$out"
grep -Fq "would create quickmetal@0.1.0 -> $head_sha" <<<"$out"
grep -Fq 'git push origin quicksilver@0.1.0 quickbatch@0.1.0 quickmetal@0.1.0' <<<"$out"
test -z "$(git_fx "$repo" tag -l)"
echo 'dry run passed'

mirror=$work/mirror.git
git_bare "$mirror" init -q --bare
git_fx "$repo" push -q "$mirror" main:refs/heads/main
git_bare "$mirror" symbolic-ref HEAD refs/heads/main
out=$(QPK="$qpk" bash "$script" --apply --root "$repo" --repo "$mirror")
grep -Fq "created annotated tag quicksilver@0.1.0 -> $head_sha" <<<"$out"
for tag in quicksilver@0.1.0 quickbatch@0.1.0 quickmetal@0.1.0; do
  test "$(git_bare "$mirror" cat-file -t "refs/tags/$tag")" = tag
  test "$(git_bare "$mirror" rev-parse "$tag^{commit}")" = "$head_sha"
  git_bare "$mirror" cat-file -p "refs/tags/$tag" | grep -Fq "Release $tag"
done
grep -Fq 'git push origin quicksilver@0.1.0 quickbatch@0.1.0 quickmetal@0.1.0' <<<"$out"
test -z "$(git_fx "$repo" tag -l)"
test -z "$(git_bare "$mirror" for-each-ref --format='%(refname)' refs/remotes)"
echo 'apply on bare mirror passed'

out=$(QPK="$qpk" bash "$script" --apply --root "$repo" --repo "$mirror")
grep -Fq 'skip quicksilver@0.1.0 (already points at HEAD)' <<<"$out"
grep -Fq 'all 3 package tag(s) already point at HEAD; nothing to push' <<<"$out"
echo 'idempotency passed'

git_fx "$repo" checkout -q -b next
sed -i.bak 's/version: 0.1.0/version: 0.2.0/' "$repo/packages/quickbatch/quickpack.yaml"
rm "$repo/packages/quickbatch/quickpack.yaml.bak"
git_fx "$repo" add .
git_fx "$repo" commit -qm 'bump quickbatch'
git_fx "$repo" push -q "$mirror" next:refs/heads/main
new_sha=$(git_fx "$repo" rev-parse HEAD)
git_bare "$mirror" tag -a 'quickbatch@0.2.0' -m 'Release quickbatch@0.2.0' "$new_sha"
if out=$(QPK="$qpk" bash "$script" --apply --root "$repo" --repo "$mirror" 2>&1); then
  echo 'expected fail-closed on shifted tags' >&2
  exit 1
fi
grep -Fq "tag quicksilver@0.1.0 already exists at $head_sha, not HEAD $new_sha" <<<"$out"
test "$(git_bare "$mirror" rev-parse 'quickbatch@0.2.0^{commit}')" = "$new_sha"
test "$(git_bare "$mirror" rev-parse 'quickmetal@0.1.0^{commit}')" = "$head_sha"
test -z "$(git_bare "$mirror" tag -l 'quickmetal@0.2.0')"
if out=$(QPK="$qpk" bash "$script" --root "$repo" --repo "$mirror" 2>&1); then
  echo 'expected dry-run fail-closed on shifted tags' >&2
  exit 1
fi
grep -Fq "tag quicksilver@0.1.0 already exists at $head_sha, not HEAD $new_sha" <<<"$out"
echo 'fail-closed passed'

plain=$work/plain
cp -R "$base" "$plain"
git_fx "$plain" init -q -b main
git_fx "$plain" add .
git_fx "$plain" commit -qm 'plain'
out=$(QPK="$qpk" bash "$script" --apply --root "$plain")
grep -Fq 'created annotated tag quickbatch@0.1.0' <<<"$out"
test "$(git_fx "$plain" cat-file -t 'refs/tags/quickbatch@0.1.0')" = tag
echo 'default repo apply passed'

out=$(QPK="$qpk" bash "$script" --root "$plain" --dry-run)
grep -Fq 'publish-check quicksilver@0.1.0: ok' <<<"$out"
grep -Fq 'publish-check quickbatch@0.1.0: ok' <<<"$out"
grep -Fq 'publish-check quickmetal@0.1.0: ok' <<<"$out"
grep -Fq 'all 3 package tag(s) already point at HEAD; nothing to push' <<<"$out"
failing_qpk=$work/failing-qpk
printf '#!/bin/sh\nexit 3\n' > "$failing_qpk"
chmod 755 "$failing_qpk"
if out=$(QPK="$failing_qpk" bash "$script" --root "$plain" 2>&1); then
  echo 'expected qpk publish gate failure' >&2
  exit 1
fi
grep -Fq 'qpk publish --dry-run failed for quicksilver@0.1.0' <<<"$out"
nobin=$work/nobin
mkdir -p "$nobin"
ln -s "$(command -v python3)" "$nobin/python3"
ln -s "$(command -v git)" "$nobin/git"
if out=$(env -u QPK PATH="$nobin" /bin/bash "$script" --root "$plain" 2>&1); then
  echo 'expected missing-qpk failure' >&2
  exit 1
fi
grep -Fq 'qpk executable not found' <<<"$out"

# --skip-publish-check must never silently pass.
if out=$(bash "$script" --apply --root "$plain" --skip-publish-check 2>&1); then
  echo 'expected --apply --skip-publish-check to be refused' >&2
  exit 1
fi
grep -Fq -e '--skip-publish-check is refused with --apply' <<<"$out"
if out=$(bash "$script" --root "$plain" --skip-publish-check 2>&1); then
  echo 'expected unverified dry-run to exit non-zero' >&2
  exit 1
fi
grep -Fq 'publish check skipped; result is unverified' <<<"$out"
grep -Fq 'dry-run result is unverified' <<<"$out"
out=$(bash "$script" --root "$plain" --skip-publish-check --allow-skip-publish-check-for-tests 2>&1)
grep -Fq 'publish check skipped; result is unverified' <<<"$out"
grep -Fq 'all 3 package tag(s) already point at HEAD; nothing to push' <<<"$out"
if out=$(bash "$script" --check --root "$plain" --skip-publish-check 2>&1); then
  echo 'expected --check --skip-publish-check to be rejected' >&2
  exit 1
fi
echo 'publish gate passed'

echo 'tag-qpk-packages tests passed'
