#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Installs what packages/quicktok takes from another repository, for `qpk publish` of quicktok and of every
# package that builds with it. qpk reads it in packages/quicktok/.quickpack and checks it against quickpack.lock.
# Git ignores that folder, so the checkout stays clean.
#
# usage: bash scripts/quicktok/prepare-publish.sh <qpk>
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
[[ $# -eq 1 ]] || { echo "usage: bash scripts/quicktok/prepare-publish.sh <qpk>" >&2; exit 2; }

"$repo_root/scripts/quicktok/fetch-adapter.sh" "$1"
installed="$repo_root/packages/quicktok/.quickpack"
rm -rf "$installed"
cp -R "$repo_root/.quickpack/quicktok/.quickpack" "$installed"
