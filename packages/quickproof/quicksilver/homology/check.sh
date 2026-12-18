#!/usr/bin/env bash
# Generate METAL-HOMOLOGY.tsv fresh from compiler ASTs (L46 / #238).
# Fails closed when MLX_SRC is missing; status column stays unverified until the verdict ledger folds it.
# Also fails when a committed binding parse-tree export (targets/bindings/*.parsed.json) is stale.
set -euo pipefail

DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QS_DIR="$(cd -P "$DIR/.." && pwd)"
REPO_ROOT="${QP_SOURCE:-${QUICKSILVER_ROOT:-$(cd -P "$QS_DIR/../../.." && pwd)}}"

output_path=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --output) output_path="$2"; shift 2 ;;
        *) echo "Usage: check.sh [--output FILE]" >&2; exit 2 ;;
    esac
done

python3 "$DIR/generate.py" --binding-exports-only --map "$QS_DIR/targets/homology-map.tsv"

if [[ -z ${MLX_SRC:-} || ! -d ${MLX_SRC:-} ]]; then
    echo "INCOMPLETE: MLX_SRC must point to the pinned Stock MLX 0.33.0 checkout (Metal homology AST generation unverified)" >&2
    exit 1
fi

if [[ -z ${METALEAN:-} ]]; then
    # shellcheck source=../dependencies.sh
    source "$QS_DIR/dependencies.sh"
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if [[ -z $output_path ]]; then
    if [[ -n ${QP_OUTPUT:-} ]]; then
        output_path="$QP_OUTPUT/METAL-HOMOLOGY.tsv"
    else
        output_path="$tmp/METAL-HOMOLOGY.tsv"
    fi
fi

python3 "$DIR/generate.py" \
    --repo-root "$REPO_ROOT" \
    --metalean "$METALEAN" \
    --mlx-src "$MLX_SRC" \
    --map "$QS_DIR/targets/homology-map.tsv" \
    --preludes "$QS_DIR/targets/mlx-preludes.json" \
    --output "$output_path"
