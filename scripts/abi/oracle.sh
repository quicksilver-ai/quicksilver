#!/usr/bin/env bash
# The stock MLX oracle for scripts/abi/parity.py, built without any MLX source build:
#   scripts/abi/oracle.sh [--profile NAME] <mlx-c checkout> <stage dir>
# 1. The prebuilt MLX 0.33.0 library, its headers and mlx.metallib come from the mlx-metal wheel,
#    pinned (URL + SHA-256) in scripts/ci/pins.tsv and fetched by scripts/ci/fetch-pinned.sh.
# 2. The C API is an mlx-c commit plus an ordered list of patch files, both read from
#    scripts/abi/oracle-profiles.tsv (default profile `quicksilver`). The checkout must be that
#    commit with no local edits; each patch must match its SHA-256 and is applied with git apply
#    to a copy, which is compiled against the wheel's library into <stage>/lib/libmlxc.dylib.
# <stage>/include and <stage>/lib form the stock provider prefix that parity.py and
# scripts/check-math-order.sh link against, so the same parity.c case program runs on both sides.
# <stage>/oracle.txt records the wheel, the profile, the commit, every C++ default a patch passes
# (checked against the wheel's headers) and every applied patch.
set -euo pipefail
cd "$(dirname "$0")/../.."
profile=quicksilver
if [[ ${1:-} == --profile ]]; then
  profile=${2:?--profile needs a name}
  shift 2
fi
headers=${1:?provide the mlx-c checkout}
stage=${2:?provide an empty or missing stage directory}
[[ $# -eq 2 ]] || { echo "usage: $0 [--profile NAME] <mlx-c checkout> <stage dir>" >&2; exit 2; }
[[ ! -e $stage || -z $(ls -A "$stage") ]] || { echo "oracle: $stage is not empty" >&2; exit 1; }

# The profile: its commit, then its patches in step order, each SHA-checked. The quicksilver
# profile's commit must be the one scripts/check-mlx-abi.sh pins.
plan=$(python3 -I - scripts/abi/oracle-profiles.tsv "$profile" scripts/check-mlx-abi.sh <<'PY'
import hashlib, pathlib, re, sys
table, profile, abi_check = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
fail = lambda msg: sys.exit(f"oracle: {table}: {msg}")
rows = [l for l in table.read_text().splitlines() if l and not l.startswith('#')]
if not rows or rows[0] != "profile\tstep\tkind\tvalue\tsha256":
    fail("bad header")
steps = []
for line in rows[1:]:
    cols = line.split('\t')
    if len(cols) != 5 or not all(cols):
        fail(f"expected 5 non-empty tab-separated columns: {line!r}")
    if cols[0] == profile:
        steps.append(cols)
if not steps:
    fail(f"no profile {profile!r}")
if [s[1] for s in steps] != [str(i) for i in range(len(steps))]:
    fail(f"profile {profile!r} steps must be 0..{len(steps)-1} in order")
commit_row, patches = steps[0], steps[1:]
if commit_row[2] != "mlx-c" or not re.fullmatch(r"[0-9a-f]{40}", commit_row[3]) or commit_row[4] != "-":
    fail(f"profile {profile!r} step 0 must be: mlx-c <40-hex commit> -")
if profile == "quicksilver":
    pin = re.search(r"^pin=([0-9a-f]{40})$", abi_check.read_text(), re.M)
    if not pin or pin.group(1) != commit_row[3]:
        fail(f"quicksilver commit {commit_row[3]} is not the pin in {abi_check}")
print("commit", commit_row[3])
for _, step, kind, rel, sha in patches:
    if kind != "patch" or not re.fullmatch(r"mlx-c-patches/[A-Za-z0-9._-]+\.patch", rel):
        fail(f"step {step} must be: patch mlx-c-patches/<name>.patch <sha256>")
    path = (table.parent / rel).resolve()  # absolute: git -C <stage> apply reads it
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha:
        fail(f"step {step}: {rel} has SHA-256 {got}, expected {sha}")
    print("patch", path, sha)
PY
)
commit=$(sed -n 's/^commit //p' <<<"$plan")
[[ $(git -C "$headers" rev-parse HEAD) == "$commit" ]] || { echo "oracle: $headers is not mlx-c $commit (profile $profile)" >&2; exit 1; }
[[ -z $(git -C "$headers" status --porcelain) ]] || { echo "oracle: $headers has local edits" >&2; exit 1; }

mkdir -p "$stage/lib" "$stage/wheel"
stage=$(cd "$stage" && pwd -P)
wheel_sha=$(bash scripts/ci/fetch-pinned.sh --sha256 mlx-metal)
if [ -n "${CI:-}" ]; then
  bash scripts/ci/fetch-pinned.sh --offline mlx-metal "$stage/mlx_metal.whl"
else
  bash scripts/ci/fetch-pinned.sh mlx-metal "$stage/mlx_metal.whl"
fi
python3 -I -m zipfile -e "$stage/mlx_metal.whl" "$stage/wheel"
for f in libmlx.dylib libjaccl.dylib mlx.metallib; do
  cp "$stage/wheel/mlx/lib/$f" "$stage/lib/$f"
done

cp -R "$headers" "$stage/include"
{
  echo "oracle: MLX 0.33.0 from mlx-metal wheel $wheel_sha"
  echo "oracle: profile $profile, mlx-c $commit"
} > "$stage/oracle.txt"

# A patch line that passes a C++ default carries `/* default of <header> <function>(<param>) */`.
# The wheel's header must declare that function with that parameter defaulted to the same value.
patches=()
while read -r kind path _; do
  [[ $kind == patch ]] && patches+=("$path")
done <<<"$plan"
python3 -I - "$stage/wheel/mlx/include" ${patches[@]+"${patches[@]}"} >> "$stage/oracle.txt" <<'PY'
import pathlib, re, sys
include = pathlib.Path(sys.argv[1])
marker = re.compile(r"\+\s*(.+?),\s*/\* default of (mlx/[\w/]+\.h) (\w+)\((\w+)\) \*/")
for patch in map(pathlib.Path, sys.argv[2:]):
    for line in patch.read_text().splitlines():
        if "/* default of" not in line:
            continue
        m = marker.fullmatch(line)
        if not m:
            sys.exit(f"oracle: {patch.name}: malformed default marker: {line!r}")
        value, header, func, param = m.groups()
        decls = re.findall(rf"MLX_API[^;(]*\b{func}\(([^;]*)\);", (include / header).read_text())
        found = [d.group(1) for d in (re.search(rf"\b{param} = ([^,]+?),?\s*$", decl, re.M) for decl in decls) if d]
        if found != [value]:
            sys.exit(f"oracle: {patch.name}: {header} declares {func}({param}) defaults {found}, the patch passes {value}")
        print(f"oracle: default {func}({param}) = {value}, as {header} declares")
PY
while read -r kind path sha; do
  [[ $kind == patch ]] || continue
  git -C "$stage/include" apply --check "$path"
  git -C "$stage/include" apply "$path"
  echo "oracle: patch $(basename "$path") $sha" >> "$stage/oracle.txt"
done <<<"$plan"

SECONDS=0
objs=()
for src in "$stage"/include/mlx/c/*.cpp; do
  obj="$stage/wheel/$(basename "$src" .cpp).o"
  clang++ -std=c++20 -O2 -fPIC -I"$stage/include" -I"$stage/wheel/mlx/include" -c "$src" -o "$obj"
  objs+=("$obj")
done
clang++ -shared -o "$stage/lib/libmlxc.dylib" "${objs[@]}" -L"$stage/lib" -lmlx \
  -Wl,-rpath,@loader_path -install_name @rpath/libmlxc.dylib
echo "oracle: mlx-c compiled in ${SECONDS}s" >> "$stage/oracle.txt"
cat "$stage/oracle.txt"
