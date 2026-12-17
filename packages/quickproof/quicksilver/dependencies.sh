# Resolve each edge from the active project lock, including versioned slots.
qp_package=$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
qp_parent=quickproof
case "$qp_package" in
    */.quickpack/libs/*)
        qp_parent=${qp_package##*/}
        qp_project=${qp_package%/.quickpack/libs/*} ;;
    *)
        if [[ -n ${QUICKPACK_ROOT:-} ]]; then
            qp_project=$(cd "$QUICKPACK_ROOT/.." && pwd -P)
        elif [[ -d $qp_package/.quickpack ]]; then
            qp_project=$qp_package
        else
            qp_project=$(cd "$qp_package/../.." && pwd -P)
        fi ;;
esac
qp_resolve() (
    cd "$qp_project" || exit 1
    qpk_bin=${QPK_BIN:-qpk}
    if [[ -z ${QPK_BIN:-} && -x ./zig-out/bin/qpk ]]; then qpk_bin=./zig-out/bin/qpk; fi
    path=$("$qpk_bin" path "$1" --from "$qp_parent") || exit 1
    [[ -f $path/quickpack.yaml ]] || exit 1
    cd "$path" && pwd -P
)
ZIGLEAN=$(qp_resolve ziglean) && METALEAN=$(qp_resolve metalean) && CLANGLEAN=$(qp_resolve clanglean) || {
    echo "Missing QuickProof dependencies in $qp_project. Run qpk install quickproof from the repository or qpk install inside QuickProof." >&2
    exit 1
}
export ZIGLEAN METALEAN CLANGLEAN
