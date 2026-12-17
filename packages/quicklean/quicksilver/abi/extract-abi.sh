#!/usr/bin/env bash
# Two-sided C (clanglean) + Zig (ziglean) ABI AST extraction, positive control,
# two-sided mutations, and managed-array lifecycle trace fixture verification.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
abi_dir=$(cd -P "$(dirname "$0")" && pwd)
ql_dir=$(cd -P "$abi_dir/.." && pwd)
mode=${1:---check}
case "$mode" in --check|--write|--test) ;; *) echo 'Usage: extract-abi.sh [--check|--write|--test]' >&2; exit 2;; esac

: "${MLX_C_SRC:?Set MLX_C_SRC to the pinned mlx-c checkout path}"

if [[ -z ${ZIGLEAN:-} || -z ${CLANGLEAN:-} ]]; then
    source "$ql_dir/dependencies.sh"
fi
repo=$(cd -P "${QL_SOURCE:-${QUICKSILVER_ROOT:-$ql_dir/../../..}}" && pwd)

mlx_pin=$(jq -r '.mlx_c.commit' "$abi_dir/pins.json")
[[ $(git -C "$MLX_C_SRC" rev-parse HEAD) == "$mlx_pin" ]] || { echo "Expected mlx-c commit $mlx_pin" >&2; exit 1; }
python3 - "$abi_dir/pins.json" "$MLX_C_SRC" <<'PY'
import importlib.util, json, pathlib, sys
spec = importlib.util.spec_from_file_location("mc", pathlib.Path(sys.argv[1]).parent / "merge-coverage.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)
pins = json.loads(pathlib.Path(sys.argv[1]).read_text())
mc.verify_pin(pins["mlx_c"], pathlib.Path(sys.argv[2]), "mlx-c")
PY

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

clang_path=$PATH
if [[ $(uname -s) == Darwin && -x /usr/bin/clang && -x /usr/bin/clang++ ]]; then
    mkdir -p "$work/ccbin"
    ln -s /usr/bin/clang "$work/ccbin/clang"
    ln -s /usr/bin/clang++ "$work/ccbin/clang++"
    clang_path="$work/ccbin:$PATH"
fi

zig build-exe "$ZIGLEAN/inspect.zig" -O Debug -femit-bin="$work/ziglean-inspect"

symbol="mlx_array_new_data_managed_payload"
c_hdr="$MLX_C_SRC/mlx/c/array.h"
zig_src="$repo/src/mlx_compat/mlx.zig"

extract_pair() {
    local inc_root=$1 hdr_file=$2 zfile=$3 out_lean=$4
    printf '#include <mlx/c/array.h>\n' > "$work/unit.c"
    PATH="$clang_path" bash "$CLANGLEAN/dump.sh" --lang c -I "$inc_root" --abi-decls --prefix "$symbol" "$work/unit.c" > "$work/c-abi.jsonl"
    "$work/ziglean-inspect" --abi-fns --prefix "$symbol" "$zfile" > "$work/zig-abi.jsonl"
    python3 "$abi_dir/emit-abi-lean.py" \
        "$abi_dir/abi-prelude.lean.in" \
        "$symbol" \
        "$hdr_file" \
        "$work/c-abi.jsonl" \
        "$zfile" \
        "$work/zig-abi.jsonl" \
        "$out_lean"
}

extract_pair "$MLX_C_SRC" "$c_hdr" "$zig_src" "$work/GeneratedAbi.lean"
if [[ $mode == --write ]]; then
    cp "$work/GeneratedAbi.lean" "$ql_dir/QuicksilverProofs/GeneratedAbi.lean"
    echo "Wrote $ql_dir/QuicksilverProofs/GeneratedAbi.lean"
else
    diff -u "$ql_dir/QuicksilverProofs/GeneratedAbi.lean" "$work/GeneratedAbi.lean"
    echo "C and Zig ABI AST extraction passed"
fi

[[ $mode == --test ]] || exit 0

lake=${LAKE_BIN:-$(command -v lake || echo "$HOME/.elan/bin/lake")}

combine() {
    local gen_lean=$1
    cat "$gen_lean" > "$work/Fixture.lean"
    sed '1{/^import QuicksilverProofs.GeneratedAbi/d;}' "$ql_dir/QuicksilverProofs/AbiContract.lean" >> "$work/Fixture.lean"
}

# 1. Positive control: extracted C + Zig signatures satisfy the independent ABI contract.
combine "$work/GeneratedAbi.lean"
(cd "$ql_dir" && "$lake" env lean "$work/Fixture.lean")
echo "ABI positive control passed"

# 2. Verify committed runtime lifecycle trace fixture against AbiContract.lean.
python3 - "$ql_dir/fixtures/abi-managed-payload-trace.tsv" "$work/Fixture.lean" "$work/TraceCheck.lean" <<'PY'
import pathlib, sys
fixture = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
if not fixture or fixture[0] != "op\thandle\tsrc\tdtor_calls":
    sys.exit("Invalid abi-managed-payload-trace.tsv header")
events = []
for lineno, line in enumerate(fixture[1:], 2):
    op, h, src, dtor = line.split("\t")
    hi, si, di = int(h), int(src), int(dtor)
    if op == "create":
        ev = f".create {hi}"
    elif op == "retain":
        ev = f".retain {hi} {si}"
    elif op == "read":
        ev = f".read {hi}"
    elif op == "release":
        ev = f".release {hi}"
    else:
        sys.exit(f"Unknown trace op at line {lineno}: {op}")
    events.append((ev, di))
ev_list = ", ".join(ev for ev, _ in events)
dtor_list = ", ".join(str(d) for _, d in events)
base = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")
check = f"""
namespace QuicksilverProofs.AbiContract
def fixtureTrace : List ManagedEvent := [{ev_list}]
def fixtureDtorCounts : List Nat := [{dtor_list}]
theorem fixture_matches_smoke : fixtureTrace = smokeManagedTrace := by decide
theorem fixture_dtor_counts_match :
    traceDtorCounts ManagedState.init fixtureTrace = some fixtureDtorCounts := by decide
theorem fixture_terminal_valid :
    (replayManaged ManagedState.init fixtureTrace).any validTerminal = true := by decide
end QuicksilverProofs.AbiContract
"""
pathlib.Path(sys.argv[3]).write_text(base + "\n" + check, encoding="utf-8")
PY
(cd "$ql_dir" && "$lake" env lean "$work/TraceCheck.lean")
echo "Managed-payload lifecycle trace fixture verified in Lean"

# 3. Two-sided AST mutations: every C header and Zig source mutation must fail at the named theorem.
while IFS='|' read -r side before after theorem; do
    [[ -n $side ]] || continue
    case "$side" in
        c)
            rm -rf "$work/hdr"
            mkdir -p "$work/hdr/mlx"
            cp -R "$MLX_C_SRC/mlx/c" "$work/hdr/mlx/c"
            bash "$CLANGLEAN/mutate.sh" "$c_hdr" "$before" "$after" "$work/hdr/mlx/c/array.h"
            extract_pair "$work/hdr" "$work/hdr/mlx/c/array.h" "$zig_src" "$work/MutatedAbi.lean"
            ;;
        zig)
            bash "$ZIGLEAN/mutate.sh" "$zig_src" "$before" "$after" "$work/mutated.zig"
            extract_pair "$MLX_C_SRC" "$c_hdr" "$work/mutated.zig" "$work/MutatedAbi.lean"
            ;;
        *)
            echo "Unknown mutation side: $side" >&2
            exit 2
            ;;
    esac
    combine "$work/MutatedAbi.lean"
    rc=0
    (cd "$ql_dir" && "$lake" env lean "$work/Fixture.lean") >"$work/log" 2>&1 || rc=$?
    if [[ $rc != 1 ]] || ! awk -v expected="$theorem" '
        NR==FNR { if ($1=="theorem") name=$2; theorem[FNR]=name; next }
        /Fixture.lean:[0-9]+:[0-9]+: error:/ {
            split($0,f,":"); got=theorem[f[2]]
            if (got==expected) found=1
            else bad=1
        }
        END {exit !(found && !bad)}
    ' "$work/Fixture.lean" "$work/log"; then
        cat "$work/log" >&2
        echo "Unexpected ABI mutation result ($side: $before -> $after) for $theorem" >&2
        exit 1
    fi
    echo "Rejected $side ABI mutation for $theorem ($before -> $after)"
done < "$abi_dir/abi-mutations.txt"
