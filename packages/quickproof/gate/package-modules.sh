#!/usr/bin/env bash
# package-modules.sh DIR: every module the built Lake package in DIR holds, one per line, sorted
# (README, "The package check"). Lake alone says what the package is: the list is every .olean in
# the library folders of `lake env`'s LEAN_PATH (the package's and its dependencies' build output),
# without the toolchain's own library. Source files are not read, so no file name is special.
# Fails when the package has built no module.
set -euo pipefail
cd "$1"
toolchain=$(cd -P "$(lean --print-libdir)" && pwd)
IFS=: read -ra dirs <<<"$(lake env printenv LEAN_PATH)"
list=$(for d in "${dirs[@]}"; do
    [[ -d $d && $(cd -P "$d" && pwd) != "$toolchain" ]] || continue
    (cd "$d" && find . -type f -name '*.olean') | sed -e 's|^\./||' -e 's|\.olean$||' -e 's|/|.|g'
done | sort -u)
[[ -n $list ]] || { echo "package-modules: Lake has built no module in $1" >&2; exit 1; }
printf '%s\n' "$list"
