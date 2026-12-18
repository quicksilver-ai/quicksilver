#!/usr/bin/env bash
# check-generated.sh CHECKED REGENERATED: compares the checked-in copies of generated Lean with
# the files the pinned generator wrote in this run (README.md).
#
# CHECKED mirrors the generator's `lean/` folder (gate/generated/Gen/X.lean is lean/Gen/X.lean).
# Every file in CHECKED must exist in REGENERATED with the same bytes; anything else fails: an edit,
# a file the generator no longer writes, a link or other non-file entry. A generated file with no
# checked-in copy is fine. With no CHECKED folder there is nothing to compare. The copies are
# never built: the ledger only reads what the job builds from REGENERATED.
set -euo pipefail
checked=${1:?usage: check-generated.sh CHECKED REGENERATED}
regen=${2:?usage: check-generated.sh CHECKED REGENERATED}
[[ -d $regen ]] || { echo "check-generated: $regen is not a folder" >&2; exit 1; }
if [[ ! -e $checked ]]; then
    echo "check-generated: no checked-in generated Lean"
    exit 0
fi
[[ -d $checked && ! -L $checked ]] || { echo "check-generated: $checked is not a folder" >&2; exit 1; }
fail=0
n=0
while IFS= read -r -d '' f; do
    rel=${f#"$checked"/}
    n=$((n + 1))
    if [[ -L $f || ! -f $f ]]; then
        echo "check-generated: $rel is not a regular file" >&2
        fail=1
    elif [[ -L $regen/$rel || ! -f $regen/$rel ]]; then
        echo "check-generated: $rel is checked in, but the pinned generator did not write it" >&2
        fail=1
    elif ! cmp -s "$f" "$regen/$rel"; then
        echo "check-generated: $rel differs from the regenerated file:" >&2
        diff -u "$regen/$rel" "$f" | head -40 >&2 || true
        fail=1
    fi
done < <(find "$checked" -mindepth 1 ! -type d -print0 | sort -z)
if [[ $fail -ne 0 ]]; then
    echo "check-generated: FAIL (checked-in generated Lean must equal the regenerated files)" >&2
    exit 1
fi
echo "check-generated: $n checked-in files equal the regenerated ones"
