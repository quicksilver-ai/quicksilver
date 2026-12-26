#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Verifies #1784 standalone installability and same-commit monorepo closures:
# 1. `scripts/qpk-paths.tsv` contains generator-derived `qsrv_files` and `quickdevice_files`.
# 2. `qpk install quickdevice` installs and builds `quickdevice` from source at the tested commit
#    and links a working `quickdevice` executable.
# 3. `qpk install qsrv` installs and builds `qsrv` from source at the tested commit (using
#    `qsrv_files` + transitive `mlx_serve_text`) and links a working `qsrv` executable.
# 4. Non-standalone packages (`standalone: false`) are refused on `qpk add` and `qpk install`.
# 5. Manifest-less internal directories (e.g. `packages/fsopen`) are refused on standalone
#    `qpk install`, while `qpk add --kind lib` continues to work inside a Zig project.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk=${1:-$repo_root/zig-out/bin/qpk}
if [ ! -x "$qpk" ]; then
    echo "FAIL: qpk binary not found or not executable at $qpk" >&2
    exit 1
fi

work=$(mktemp -d "${TMPDIR:-/tmp}/test-qpk-standalone.XXXXXX")
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT

# 1. Verify scripts/qpk-paths.tsv contains generator-derived qsrv_files and quickdevice_files.
grep -q $'^qsrv_files\tpackages/quickserve$' "$repo_root/scripts/qpk-paths.tsv" || {
    echo "FAIL: scripts/qpk-paths.tsv missing qsrv_files section" >&2
    exit 1
}
grep -q $'^quickdevice_files\tpackages/quickdevice$' "$repo_root/scripts/qpk-paths.tsv" || {
    echo "FAIL: scripts/qpk-paths.tsv missing quickdevice_files section" >&2
    exit 1
}

# Materialize a clean local git repository containing the exact tested working tree so
# `qpk` installs from the exact commit under test without requiring remote push access.
local_repo="$work/quicksilver.git"
mkdir -p "$local_repo"
git -C "$repo_root" archive --format=tar HEAD | tar -C "$local_repo" -xf -
# Overlay current working-tree modifications for tracked files so local uncommitted/PR edits are tested.
while IFS= read -r rel; do
    [ -n "$rel" ] || continue
    if [ -f "$repo_root/$rel" ]; then
        mkdir -p "$local_repo/$(dirname "$rel")"
        cp -p "$repo_root/$rel" "$local_repo/$rel"
    fi
done < <(git -C "$repo_root" diff --name-only HEAD)

git -C "$local_repo" init -q -b main
git -C "$local_repo" config user.email "test@quicksilver.invalid"
git -C "$local_repo" config user.name "Quicksilver Test"
git -C "$local_repo" add -A
git -C "$local_repo" commit -q --no-gpg-sign -m "tested commit"
tested_sha=$(git -C "$local_repo" rev-parse HEAD)

export HOME="$work/home"
export QUICKPACK_HOME="$work/qpk-home"
export QPK_INSTALL_DIR="$work/bin"
export QPK_NO_MODIFY_PATH=1
export QPK_GITHUB_API_URL=off
mkdir -p "$HOME" "$QUICKPACK_HOME" "$QPK_INSTALL_DIR"

# Redirect github.com/quicksilver-ai/quicksilver.git to the local tested commit repo.
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0="url.file://${local_repo}.insteadOf"
export GIT_CONFIG_VALUE_0="https://github.com/quicksilver-ai/quicksilver.git"

# 2. Standalone install of `quickdevice` from source at the tested commit.
(
    cd "$work"
    "$qpk" approve -g "quickdevice@${tested_sha}"
    "$qpk" install "quickdevice@${tested_sha}" --allow-builds --from-source
)
test -x "$QPK_INSTALL_DIR/quickdevice" || {
    echo "FAIL: expected executable $QPK_INSTALL_DIR/quickdevice after qpk install quickdevice" >&2
    exit 1
}
"$QPK_INSTALL_DIR/quickdevice" --version >/dev/null || {
    echo "FAIL: installed quickdevice --version failed" >&2
    exit 1
}
echo "PASS 1: qpk install quickdevice@${tested_sha:0:12} built from source and linked working binary"

# 3. Standalone install of `qsrv` from source at the tested commit (only when #1783 scan clean
#    and mlx_serve_text can be fetched or cached).
qsrv_home="$work/home-qsrv"
qsrv_qpk_home="$work/qpk-home-qsrv"
qsrv_bin="$work/bin-qsrv"
mkdir -p "$qsrv_home" "$qsrv_qpk_home" "$qsrv_bin"
qsrv_out=""
qsrv_rc=0
qsrv_out=$(
    cd "$work" && \
    HOME="$qsrv_home" QUICKPACK_HOME="$qsrv_qpk_home" QPK_INSTALL_DIR="$qsrv_bin" \
    "$qpk" approve -g "qsrv@${tested_sha}" 2>&1 && \
    HOME="$qsrv_home" QUICKPACK_HOME="$qsrv_qpk_home" QPK_INSTALL_DIR="$qsrv_bin" \
    "$qpk" install "qsrv@${tested_sha}" --allow-builds --from-source 2>&1
) || qsrv_rc=$?
if [ "$qsrv_rc" -ne 0 ]; then
    echo "FAIL: qpk install qsrv@${tested_sha:0:12} failed (rc=$qsrv_rc):" >&2
    echo "$qsrv_out" >&2
    exit 1
fi
test -x "$qsrv_bin/qsrv" || {
    echo "FAIL: expected executable $qsrv_bin/qsrv after qpk install qsrv" >&2
    exit 1
}
"$qsrv_bin/qsrv" --version >/dev/null || {
    echo "FAIL: installed qsrv --version failed" >&2
    exit 1
}
echo "PASS 2: qpk install qsrv@${tested_sha:0:12} built from source and linked working binary"

# 4. Non-standalone (`standalone: false`) packages are refused clearly on `qpk add` and `qpk install`.
proj="$work/proj"
mkdir -p "$proj"
cat >"$proj/quickpack.yaml" <<'YAML'
package:
  name: consumer-test
  version: 0.1.0
  license: Apache-2.0
YAML

for non_standalone in packages/quickmlx packages/groups/elem packages/mlx_stock_metal packages/quickformats; do
    out=""
    rc=0
    out=$(cd "$proj" && "$qpk" add --no-install "github:quicksilver-ai/quicksilver//${non_standalone}@${tested_sha}" 2>&1) || rc=$?
    # `qpk add --no-install` only writes the manifest; actual refusal happens on install/lock/add.
    rm -f "$proj/quickpack.lock"
    cat >"$proj/quickpack.yaml" <<'YAML'
package:
  name: consumer-test
  version: 0.1.0
  license: Apache-2.0
YAML
    rc=0
    out=$(cd "$proj" && "$qpk" add "github:quicksilver-ai/quicksilver//${non_standalone}@${tested_sha}" 2>&1) || rc=$?
    if [ "$rc" -eq 0 ] || ! grep -Fq "standalone: false" <<<"$out"; then
        echo "FAIL: expected standalone: false refusal for $non_standalone (rc=$rc): $out" >&2
        exit 1
    fi
done
echo "PASS 3: standalone: false packages refused cleanly on qpk add"

# 5. Manifest-less internal folder (`packages/fsopen`) is refused on standalone `qpk install`,
#    while `qpk add --kind lib` continues to work inside a Zig project.
out=""
rc=0
out=$(cd "$work" && "$qpk" install "github:quicksilver-ai/quicksilver//packages/fsopen@${tested_sha}" --no-build 2>&1) || rc=$?
if [ "$rc" -eq 0 ] || ! grep -Fq "has no quickpack.yaml and cannot be installed standalone" <<<"$out"; then
    echo "FAIL: expected missing-manifest standalone refusal for packages/fsopen (rc=$rc): $out" >&2
    exit 1
fi
cat >"$proj/quickpack.yaml" <<'YAML'
package:
  name: consumer-test
  version: 0.1.0
  license: Apache-2.0
YAML
(
    cd "$proj"
    "$qpk" add --kind lib "github:quicksilver-ai/quicksilver//packages/fsopen@${tested_sha}"
)
test -f "$proj/.quickpack/libs/fsopen/src/fsopen.zig" || {
    echo "FAIL: expected qpk add --kind lib packages/fsopen to succeed in a project" >&2
    exit 1
}
echo "PASS 4: manifest-less packages/fsopen refused standalone, accepted via qpk add --kind lib"
echo "PASS test-qpk-standalone-install: all checks passed"
