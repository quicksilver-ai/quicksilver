#!/usr/bin/env bash
# Fixture tests of the proof gate (README.md). Needs Lean 4.32.2 on PATH and python3.
# Builds a copy of fixtures/ in a scratch folder, runs ProofGate.lean on one module at a time,
# and checks every verdict, plus check-generated.sh on an edited copy.
set -euo pipefail
gate=$(cd -P "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R "$gate/fixtures" "$work/fixtures"
(cd "$work/fixtures" && lake build 2>&1 | tail -3)

RUN=(test-commit test-run test-workflow)
failures=0
fail() {
    echo "FAIL: $*" >&2
    failures=$((failures + 1))
}

# manifest NAME [THEOREM MODULE]...: writes $work/NAME.json listing those theorems.
manifest() {
    local name=$1
    shift
    python3 -I - "$work/$name.json" "$@" <<'PY'
import json, sys
path, args = sys.argv[1], sys.argv[2:]
thms = [{"name": args[i], "module": args[i + 1]} for i in range(0, len(args), 2)]
json.dump({"schema": "quickproof/proof-gate-manifest/v2", "theorems": thms}, open(path, "w"))
PY
}

# The fixture pin: the pinned library's names as Fixtures/Claim.lean declares them, and the sha256
# of each claim's and check's closure as `ProofGate.lean --hashes` computes it from that module.
PINNED=(Gen.Pairs.PairClaim Gen.Pairs.LawfulPairClaim Llvmlean.Equiv.check Llvmlean.Lawful.check_law)
pin_names() {
    printf '%s\n' "# a fixture pin" "claim all_float_models Gen.Pairs.PairClaim" \
        "claim lawful_float_models Gen.Pairs.LawfulPairClaim" "check Llvmlean.Equiv.check" \
        "check Llvmlean.Lawful.check_law" "family ${1:-Gen.Pairs.Pair.family}"
}
{
    pin_names
    for d in "${PINNED[@]}"; do echo "def $d -"; done
} >"$work/unhashed.pin"
(cd "$work/fixtures" && lake env lean --run "$gate/ProofGate.lean" --hashes "$work/unhashed.pin" Fixtures.Claim) >"$work/defs.txt"
[[ $(grep -cE '^def [A-Za-z_.]+ [0-9a-f]{64}$' "$work/defs.txt") -eq 4 ]] && echo "ok: --hashes gives every pinned sha256" ||
    { fail "--hashes"; cat "$work/defs.txt" >&2; }
# pin NAME [FAMILY]: writes $work/NAME.pin, with FAMILY as the pair table.
pin() {
    { pin_names "${2:-}"; cat "$work/defs.txt"; } >"$work/$1.pin"
}
pin default
PIN=$work/default.pin

# gate NAME: runs ProofGate.lean on $work/NAME.json with $PIN, writes $work/NAME.out.json, sets rc.
gate() {
    rm -f "$work/$1.out.json"
    rc=0
    (cd "$work/fixtures" && lake env lean --run "$gate/ProofGate.lean" "$work/$1.json" "$work/$1.out.json" \
        "$PIN" "${RUN[@]}" llvmlean-commit llvm-sha air-sha) >"$work/$1.log" 2>&1 || rc=$?
}

# expect NAME RC [THEOREM VERDICT REASON-PART]...: checks the exit code, that the output is a v2
# document of this run whose ok records carry every label and whose refused records carry none,
# and each theorem's verdict and a part of its reason ("-" for an empty reason).
expect() {
    local name=$1 want=$2
    shift 2
    gate "$name"
    if [[ $rc -ne $want ]]; then
        fail "$name: exit $rc, expected $want"
        cat "$work/$name.log" >&2
        return
    fi
    if python3 -I - "$work/$name.out.json" "${RUN[@]}" "$@" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
run = dict(zip(["commit_sha", "run_id", "workflow_identity"], sys.argv[2:5]))
want = sys.argv[5:]
LABELS = ["pair_id", "op_family", "proved_shape", "claim_kind"]
KEYS = {"name", *LABELS, "axioms", "verdict", "reason", *run}
bad = doc["schema"] != "quickproof/proof-gate/v2" or any(doc[k] != v for k, v in run.items())
for r in doc["records"]:
    if set(r) != KEYS or any(r[k] != v for k, v in run.items()) or \
            any((r[k] != "") != (r["verdict"] == "ok") for k in LABELS):
        print(f"  malformed record {r}", file=sys.stderr)
        bad = True
got = {r["name"]: r for r in doc["records"]}
bad = bad or len(got) != len(want) // 3
for i in range(0, len(want), 3):
    name, verdict, part = want[i:i + 3]
    r = got.get(name)
    if r is None or r["verdict"] != verdict or (r["reason"] != "" if part == "-" else part not in r["reason"]):
        print(f"  {name}: got {r and (r['verdict'], r['reason'])}, expected ({verdict!r}, {part!r})", file=sys.stderr)
        bad = True
for r in doc["records"]:
    print(f"    {r['name']}: {r['verdict']} {r['reason'] or ''} axioms={r['axioms']}")
sys.exit(1 if bad else 0)
PY
    then echo "ok: $name"; else fail "$name: verdicts"; fi
}

# labels NAME THEOREM PAIR_ID OP_FAMILY PROVED_SHAPE CLAIM_KIND: the labels of THEOREM's record.
labels() {
    python3 -I - "$work/$1.out.json" "${@:2}" <<'PY' && echo "ok: $1 labels of ${2##*.}" || fail "$1: labels of $2"
import json, sys
path, name, *want = sys.argv[1:]
r = {r["name"]: r for r in json.load(open(path))["records"]}[name]
got = [r[k] for k in ["pair_id", "op_family", "proved_shape", "claim_kind"]]
if got != want:
    print(f"  {name}: labels {got}, expected {want}", file=sys.stderr)
    sys.exit(1)
PY
}

# run_fails NAME THEOREM MODULE PART...: the package check fails the whole run (exit 1, THEOREM
# refused for it) with every PART among the problems in the log.
run_fails() {
    local name=$1 thm=$2 mod=$3
    shift 3
    manifest "$name" "$thm" "$mod"
    expect "$name" 1 "$thm" refused "the generator package fails the gate's check"
    for part in "$@"; do
        grep -qF "proof gate: package: $part" "$work/$name.log" ||
            { fail "$name: no problem '$part'"; cat "$work/$name.log" >&2; }
    done
}

F=Fixtures
# The package check covers every module the import loads outside the toolchain (Lean's own header):
# the theorem modules and everything they import.
run_fails sorry $F.Sorry.leak $F.Sorry "$F.Sorry.leak depends on sorryAx"
run_fails sorryax $F.SorryAx.leak $F.SorryAx "$F.SorryAx.leak depends on sorryAx"
run_fails added-axiom $F.AddedAxiom.leak $F.AddedAxiom "$F.AddedAxiom.leak depends on $F.AddedAxiom.myAx"
run_fails by-as-sorry $F.ByAsSorry.leak $F.ByAsSorry "$F.ByAsSorry.leak depends on sorryAx"
# An axiom or sorry reached only through a lemma of an imported module, one or two steps away.
run_fails via-import $F.AxiomUser.viaImport $F.AxiomUser "$F.AxiomUser.viaImport depends on $F.AxiomBase.baseAx" \
    "$F.AxiomUser.viaImportSorry depends on sorryAx" "$F.AxiomUser.deep depends on $F.AxiomBase.baseAx"
# Native.leak uses implemented_by to make native_decide prove fls = true.
run_fails native $F.Native.leak $F.Native "$F.Native.fls has @[implemented_by]"
run_fails csimp $F.CSimpSorry.t $F.CSimpSorry "$F.CSimpSorry.check_eq has @[csimp]"
# A module named lakefile, imported by the theorem's module.
run_fails lakefile-module $F.LakefileUser.t $F.LakefileUser "$F.lakefile.check_eq has @[csimp]"
run_fails scoped-csimp $F.ScopedCSimp.none $F.ScopedCSimp "$F.ScopedCSimp.check_eq has a scoped @[csimp]"
run_fails local-csimp $F.LocalCSimp.none $F.LocalCSimp "$F.LocalCSimp.check_eq depends on $F.LocalCSimp.hidden"
# A package `initialize` is refused before the import that would run it: in a theorem module, and
# in a module it imports whose .olean is a symlink. (Building InitUser ran it: drop that marker.)
rm -f "$work/fixtures/init-ran.txt"
run_fails init $F.InitRuns.none $F.InitRuns "$F.InitRuns has an \`initialize\`"
olean=$work/fixtures/.lake/build/lib/lean/Fixtures/InitRuns.olean
mkdir -p "$work/olean-outside"
mv "$olean" "$work/olean-outside/"
ln -s "$work/olean-outside/InitRuns.olean" "$olean"
run_fails init-symlinked $F.InitUser.t $F.InitUser "$F.InitRuns has an \`initialize\`"
[[ -e $work/fixtures/init-ran.txt ]] && fail "the package initializer ran inside the gate" ||
    echo "ok: the package initializer did not run"
# Hand axioms: a bv_decide name or the right name with another type has no native_decide form.
run_fails forge $F.Forge.wrongName $F.Forge "$F.Forge.wrongName depends on $F.Forge.wrongName._native.bv_decide.ax_1" \
    "$F.Forge.wrongType depends on $F.Forge.wrongType._native.native_decide.ax_1"
# The gate evaluates every native_decide axiom the package reaches: the right name and type for a
# false claim, with the axiom keyword or from meta code, fails the run; from meta code for a true
# claim, it is ok. The evaluation decides, not the spelling.
evalfalse="a native_decide axiom's statement evaluates to false"
run_fails forged $F.Forged.forged $F.Forged "$F.Forged.forged._native.native_decide.ax_1: $evalfalse"
run_fails ax-sneak $F.AxSneak.sneak $F.AxSneak "$F.AxSneak.sneak._native.native_decide.ax_1: $evalfalse"
manifest ax-honest $F.AxHonest.honest $F.AxHonest
expect ax-honest 0 $F.AxHonest.honest ok -
# The generated forms of both claim kinds pass, and each record's labels come from the statement:
# pair_id (the constructor), op_family (the pair table), proved_shape and claim_kind (the claim).
# A theorem's own native_decide axiom is allowed; another theorem's is not.
manifest native-ok $F.NativeOk.nd $F.NativeOk $F.NativeOk.law $F.NativeOk $F.NativeOk.viaExact $F.NativeOk \
    $F.NativeOk.borrow $F.NativeOk
expect native-ok 1 $F.NativeOk.nd ok - $F.NativeOk.law ok - $F.NativeOk.viaExact ok - \
    $F.NativeOk.borrow refused "$F.NativeOk.nd._native.native_decide"
labels native-ok $F.NativeOk.nd qs_rms__rms_looped rms_norm H=256,M=1 all_float_models
labels native-ok $F.NativeOk.law qs_gemv_op0__gemv_t gemv H=5,M=1 lawful_float_models
labels native-ok $F.NativeOk.viaExact qs_rms__rms_looped rms_norm H=8,M=1 all_float_models
# The kind comes from the statement alone, whatever the proof's form; a native_decide result is
# allowed only of a pinned check: not of the claim itself, nor of a check the pin does not give.
manifest heads $F.Heads.weakened $F.Heads $F.Heads.wrapped $F.Heads $F.Heads.anyArgs $F.Heads \
    $F.Heads.direct $F.Heads $F.Heads.unpinned $F.Heads $F.Heads.badId $F.Heads
expect heads 1 $F.Heads.weakened ok - $F.Heads.wrapped ok - $F.Heads.anyArgs ok - \
    $F.Heads.direct refused "outside the allowed set" \
    $F.Heads.unpinned refused "outside the allowed set" \
    $F.Heads.badId refused "the pair_id qs_bad' is not"
labels heads $F.Heads.weakened qs_rms__rms_looped rms_norm H=4,M=1 lawful_float_models
labels heads $F.Heads.wrapped qs_rms__rms_looped rms_norm H=4,M=1 all_float_models
# The pinned definitions: a pin without their sha256 and a pin with another sha256 fail the run.
PIN=$work/unhashed.pin
run_fails unhashed $F.Plain.plain $F.Plain "pinned definition Gen.Pairs.PairClaim has no sha256 in llvmlean.pin"
sed -E 's/^(def Gen.Pairs.LawfulPairClaim ).*/\10000000000000000000000000000000000000000000000000000000000000000/' \
    "$work/default.pin" >"$work/edited.pin"
PIN=$work/edited.pin
run_fails edited-hash $F.Plain.plain $F.Plain "pinned definition Gen.Pairs.LawfulPairClaim has sha256"
PIN=$work/default.pin
# library NAME SED DEFS...: a copy of the fixtures whose Claim.lean has the edit SED, rebuilt and
# gated with the default pin. The run fails with exactly the def lines DEFS differing, or passes
# when DEFS is empty: a def line covers everything its claim or check reaches in the package.
library() {
    local name=$1 edit=$2
    shift 2
    rm -rf "$work/$name"
    cp -R "$work/fixtures" "$work/$name"
    sed -E "$edit" "$gate/fixtures/Fixtures/Claim.lean" >"$work/$name/Fixtures/Claim.lean"
    cmp -s "$gate/fixtures/Fixtures/Claim.lean" "$work/$name/Fixtures/Claim.lean" && { fail "$name: the edit changed nothing"; return; }
    (cd "$work/$name" && lake build Fixtures.Plain 2>&1 | tail -1)
    manifest "$name" $F.Plain.plain $F.Plain
    rc=0
    (cd "$work/$name" && lake env lean --run "$gate/ProofGate.lean" "$work/$name.json" "$work/$name.out.json" \
        "$PIN" "${RUN[@]}" llvmlean-commit llvm-sha air-sha) >"$work/$name.log" 2>&1 || rc=$?
    local got want
    got=$(sed -nE 's/^proof gate: package: pinned definition ([^ ]+) has sha256 .*/\1/p' "$work/$name.log" | sort | tr '\n' ' ')
    want=$(printf '%s\n' "$@" | sed '/^$/d' | sort | tr '\n' ' ')
    if [[ $got == "$want" && $rc -eq $(( $# > 0 ? 1 : 0 )) ]]; then echo "ok: $name changes [${want% }]"
    else fail "$name: exit $rc, def lines [${got% }], expected [${want% }]"; cat "$work/$name.log" >&2; fi
}
# A law dropped from the law set, and a named law's body edited: the lawful claim reaches both.
library dropped-law '/  add_zero :/d' Gen.Pairs.LawfulPairClaim
library law-body 's/mul x one = x/mul one x = x/' Gen.Pairs.LawfulPairClaim
# A helper of check_law edited: check_law and the lawful claim that reaches it.
library check-helper 's/lf == 5/lf == 6/' Llvmlean.Lawful.check_law Gen.Pairs.LawfulPairClaim
# check edited: everything that reaches it.
library check-body 's/ f == g$/ f == g \&\& true/' "${PINNED[@]}"
# A package constant no claim or check reaches: no def line changes.
library unrelated 's/def unrelated : Nat := 1/def unrelated : Nat := 2/'
# The exact axioms Lean 4.32.2 reports for a native_decide proof: its own axiom only (no
# Lean.trustCompiler or other axiom that would refuse the first real theorem).
python3 -I - "$work/native-ok.out.json" <<'PY' && echo "ok: nd lists exactly its own native_decide axiom" || fail "nd axioms"
import json, sys
got = {r["name"]: r["axioms"] for r in json.load(open(sys.argv[1]))["records"]}
want = ["Fixtures.NativeOk.nd._native.native_decide.ax_1_1"]
if got["Fixtures.NativeOk.nd"] != want:
    print(f"  nd axioms {got['Fixtures.NativeOk.nd']}, expected {want}", file=sys.stderr)
    sys.exit(1)
PY
manifest not-claim $F.Plain.notClaim $F.Plain
expect not-claim 1 $F.Plain.notClaim refused "statement is not in claim form"
# The claim and the pair table must come from the library, not from a theorem module.
pin copy-table $F.BadFam.copy
PIN=$work/copy-table.pin
manifest claim-in-module $F.Claim.none $F.Claim $F.FamUser.t $F.FamUser
expect claim-in-module 1 $F.Claim.none refused missing $F.FamUser.t refused "Gen.Pairs.PairClaim is declared in a theorem module"
PIN=$work/default.pin
manifest table-in-module $F.Claim.none $F.Claim $F.FamUser.t $F.FamUser
expect table-in-module 1 $F.Claim.none refused "generator package" $F.FamUser.t refused \
    "the pair table Gen.Pairs.Pair.family is declared in a theorem module"
# The pair table is a list literal of (constructor, "op family") that lists every constructor once,
# or the run fails.
for t in "missing does not list Gen.Pairs.Pair.qs_bad'" \
    "twice lists Gen.Pairs.Pair.qs_rms__rms_looped twice" \
    "computed is not a list literal" \
    "emptyFamily: the op family \"\" of Gen.Pairs.Pair.qs_rms__rms_looped is not a label" \
    "otherType: Nat is not an enumeration" \
    "nope is not a definition"; do
    table=${t%%[ :]*}
    pin "table-$table" "$F.BadFam.$table"
    PIN=$work/table-$table.pin
    run_fails "table-$table" $F.FamUser.t $F.FamUser "the pair table $F.BadFam.$t"
done
# A good table over another pair type than the claim takes: the statement is refused.
pin table-otherPairs $F.BadFam.otherPairs
PIN=$work/table-otherPairs.pin
manifest table-otherPairs $F.FamUser.t $F.FamUser
expect table-otherPairs 1 $F.FamUser.t refused "does not take the pair type $F.BadFam.OtherPair"
PIN=$work/default.pin
# A statement that cannot be proved in the generated form does not build: native_decide on a false
# check, and a lawful proof of the all-models claim.
for stmt in "PairClaim .qs_rms__rms_looped ⟨3, 1⟩ := check_sound _ _ _ _ (by native_decide)" \
    "PairClaim .qs_rms__rms_looped ⟨5, 1⟩ := check_sound_lawful _ _ _ _ (by native_decide)"; do
    printf 'import Fixtures.Claim\nopen Gen.Pairs Llvmlean.Equiv Llvmlean.Lawful\ntheorem bad : %s\n' "$stmt" >"$work/bad.lean"
    (cd "$work/fixtures" && lake env lean "$work/bad.lean") >/dev/null 2>&1 &&
        fail "builds: $stmt" || echo "ok: does not build: $stmt"
done
# The documented limit: skipKernelTC passes the axiom check (the text guard refuses it, below).
manifest skip-kernel $F.SkipKernel.leak $F.SkipKernel
expect skip-kernel 0 $F.SkipKernel.leak ok -
manifest decide-kernel $F.DecideKernel.dk1 $F.DecideKernel $F.DecideKernel.dk2 $F.DecideKernel
expect decide-kernel 0 $F.DecideKernel.dk1 ok - $F.DecideKernel.dk2 ok -
manifest maxrec $F.MaxRec.big $F.MaxRec
expect maxrec 0 $F.MaxRec.big ok -
manifest plain $F.Plain.plain $F.Plain $F.Plain.em $F.Plain
expect plain 0 $F.Plain.plain ok - $F.Plain.em ok -
# The axiom walk is transitive: an ok record lists the axioms its lemmas use (Classical.em is
# proved from propext, Classical.choice and Quot.sound).
python3 -I - "$work/plain.out.json" <<'PY' && echo "ok: em lists the axioms of its lemmas" || fail "em axioms"
import json, sys
got = {r["name"]: r["axioms"] for r in json.load(open(sys.argv[1]))["records"]}
want = ["Classical.choice", "Quot.sound", "propext"]
if sorted(got["Fixtures.Plain.em"]) != want or got["Fixtures.Plain.plain"] != []:
    print(f"  axioms {got}, expected em {want} and plain []", file=sys.stderr)
    sys.exit(1)
PY
manifest not-theorem $F.Plain.plain $F.Plain $F.Plain.notThm $F.Plain $F.Plain.nope $F.Plain
expect not-theorem 1 $F.Plain.plain ok - $F.Plain.notThm refused "not a theorem" \
    $F.Plain.nope refused "missing from the environment"
manifest other-module $F.DecideKernel.dk1 $F.Importer $F.Importer.uses $F.Importer
expect other-module 1 $F.DecideKernel.dk1 refused "declared in module $F.DecideKernel" $F.Importer.uses ok -
manifest no-module $F.Plain.plain $F.Nope
expect no-module 1 $F.Plain.plain refused "module import failed"
manifest empty
expect empty 0
# The checked-in pin reads, and with no theorem (today's pin) its unset sha256s fail nothing.
PIN=$gate/llvmlean.pin
expect empty 0
PIN=$work/default.pin

# --shapes prints the labels each manifest theorem states, decoded as the gate decodes them, in
# manifest order; a theorem not in claim form fails the command.
manifest shapes $F.NativeOk.nd $F.NativeOk $F.NativeOk.law $F.NativeOk $F.Plain.plain $F.Plain
(cd "$work/fixtures" && lake env lean --run "$gate/ProofGate.lean" --shapes "$PIN" "$work/shapes.json" test-commit) \
    >"$work/shapes.out" 2>&1 && python3 -I - "$work/shapes.out" <<'PY' && echo "ok: --shapes" || { fail "--shapes"; cat "$work/shapes.out" >&2; }
import json, sys
doc = json.load(open(sys.argv[1]))
want = {"schema": "quickproof/proved-shapes/v1", "llvmlean_commit": "test-commit", "shapes": [
    {"name": "Fixtures.NativeOk.nd", "pair_id": "qs_rms__rms_looped", "op_family": "rms_norm",
     "proved_shape": "H=256,M=1", "claim_kind": "all_float_models"},
    {"name": "Fixtures.NativeOk.law", "pair_id": "qs_gemv_op0__gemv_t", "op_family": "gemv",
     "proved_shape": "H=5,M=1", "claim_kind": "lawful_float_models"},
    {"name": "Fixtures.Plain.plain", "pair_id": "qs_rms__rms_looped", "op_family": "rms_norm",
     "proved_shape": "H=4,M=1", "claim_kind": "all_float_models"}]}
if doc != want:
    print(f"  got {doc}", file=sys.stderr)
    sys.exit(1)
PY
manifest shapes-bad $F.Plain.plain $F.Plain $F.Plain.notClaim $F.Plain
(cd "$work/fixtures" && lake env lean --run "$gate/ProofGate.lean" --shapes "$PIN" "$work/shapes-bad.json" test-commit) \
    >"$work/shapes-bad.out" 2>&1 && fail "--shapes passes a statement not in claim form" ||
    { grep -q "statement is not in claim form" "$work/shapes-bad.out" && echo "ok: --shapes refuses a statement not in claim form" ||
      { fail "--shapes refusal: wrong reason"; cat "$work/shapes-bad.out" >&2; }; }

# The state of the gate until the first ir_equiv theorem: an empty manifest gives a valid file.
echo "--- the empty-but-valid proof-gate.json:"
cat "$work/empty.out.json"
echo "---"

# A manifest the gate cannot read writes nothing.
manifest twice $F.Plain.plain $F.Plain $F.Plain.plain $F.Plain
gate twice
[[ $rc -ne 0 && ! -e $work/twice.out.json ]] && echo "ok: twice" || fail "twice: exit $rc"
# A v1 manifest, an entry without its module, and an entry with a label field: the labels come only
# from the theorems.
printf '{"schema": "quickproof/proof-gate-manifest/v2", "theorems": [{"name": "x"}]}' >"$work/short.json"
printf '{"schema": "quickproof/proof-gate-manifest/v1", "theorems": [{"name": "%s", "module": "%s"}]}' \
    $F.Plain.plain $F.Plain >"$work/v1.json"
for k in op_family proved_shape pair_id claim_kind; do
    printf '{"schema": "quickproof/proof-gate-manifest/v2", "theorems": [{"name": "%s", "module": "%s", "%s": "x"}]}' \
        $F.Plain.plain $F.Plain $k >"$work/label-$k.json"
done
for m in short v1 label-op_family label-proved_shape label-pair_id label-claim_kind; do
    gate $m
    [[ $rc -ne 0 && ! -e $work/$m.out.json ]] && echo "ok: manifest $m refused" || fail "manifest $m: exit $rc"
done
# An empty run field, or a pin without one line per claim kind and one family line, is refused
# before anything is read.
nogate() {
    rm -f "$work/no.json"
    rc=0
    (cd "$work/fixtures" && lake env lean --run "$gate/ProofGate.lean" "$work/plain.json" "$work/no.json" \
        "$@" a b c) >"$work/no.log" 2>&1 || rc=$?
    [[ $rc -eq 2 && ! -e $work/no.json ]]
}
nogate "$PIN" test-commit "" test-workflow && echo "ok: empty run_id" || fail "empty run_id: exit $rc"
grep -v '^claim lawful' "$PIN" >"$work/p-nolawful.pin"
sed 's/^claim lawful_float_models/claim all_float_models/' "$PIN" >"$work/p-twice.pin"
sed 's/^claim lawful_float_models/claim some_float_models/' "$PIN" >"$work/p-unknown.pin"
grep -v '^family' "$PIN" >"$work/p-nofamily.pin"
{ cat "$PIN"; echo "family $F.BadFam.copy"; } >"$work/p-twofamilies.pin"
grep -v '^check' "$PIN" >"$work/p-nocheck.pin"
grep -v '^def Llvmlean.Equiv.check ' "$PIN" >"$work/p-nodef.pin"
sed 's/^\(def Llvmlean.Equiv.check \).*/\1abc/' "$PIN" >"$work/p-badhash.pin"
sed 's/^claim lawful_float_models Gen.Pairs.LawfulPairClaim$/& extra/' "$PIN" >"$work/p-long.pin"
{ cat "$PIN"; echo "check Llvmlean.Equiv.check"; } >"$work/p-checktwice.pin"
{ cat "$PIN"; echo "def Llvmlean.Lawful.LawfulModel -"; } >"$work/p-extradef.pin"
{ cat "$PIN"; echo "chekc Llvmlean.Equiv.checkCopy"; } >"$work/p-typo.pin"
for p in nolawful twice unknown nofamily twofamilies nocheck nodef badhash long checktwice extradef typo; do
    nogate "$work/p-$p.pin" "${RUN[@]}" && echo "ok: pin $p refused" || { fail "pin $p: exit $rc"; cat "$work/no.log" >&2; }
done

# text-guard.py on a copy of the fixture sources (no build output). The clean tree holds only the
# modules with no escape; each case adds one file or one manifest module.
guard() {
    python3 -I "$gate/text-guard.py" "$1" "$work/$2.json" >"$work/guard.log" 2>&1
}
clean=$work/guard-clean
mkdir -p "$clean/Fixtures"
cp "$gate/fixtures/lakefile.toml" "$clean/"
cp "$gate/fixtures/Fixtures/"{Claim,Plain,DecideKernel,Importer,Sorry,MaxRec}.lean "$clean/Fixtures/"
manifest guard-plain $F.Plain.plain $F.Plain $F.Importer.uses $F.Importer $F.MaxRec.big $F.MaxRec
manifest guard-native $F.Plain.plain $F.Plain $F.Importer.uses $F.Importer $F.MaxRec.big $F.MaxRec \
    $F.NativeOk.nd $F.NativeOk
manifest guard-native-ib $F.Plain.plain $F.Plain $F.Native.leak $F.Native
manifest guard-nosrc $F.Nope.x $F.Nope
guard "$clean" guard-plain && echo "ok: text guard passes a clean tree (maxRecDepth and maxHeartbeats allowed)" ||
    { fail "text guard on a clean tree"; cat "$work/guard.log" >&2; }
# refused FILE TEXT: the clean tree plus Fixtures/FILE holding TEXT (or a fixture's text) must fail.
refused() {
    local t=$work/guard-$1
    rm -rf "$t"
    cp -R "$clean" "$t"
    if [[ -f $gate/fixtures/Fixtures/$1.lean ]]; then cp "$gate/fixtures/Fixtures/$1.lean" "$t/Fixtures/"
    else printf '%s\n' "$2" >"$t/Fixtures/$1.lean"; fi
    guard "$t" guard-plain && fail "text guard passes $1" || echo "ok: text guard refuses $1 (${2:-fixture})"
}
refused SkipKernel ""
refused ByAsSorry ""
refused Native ""
refused Forge ""
refused AxiomWord "axiom a : True"
# native_decide passes in a theorem module only; implemented_by stays refused there.
t=$work/guard-nd
rm -rf "$t"
cp -R "$clean" "$t"
cp "$gate/fixtures/Fixtures/NativeOk.lean" "$t/Fixtures/"
guard "$t" guard-native && echo "ok: text guard allows native_decide in a theorem module" ||
    { fail "native_decide in a theorem module"; cat "$work/guard.log" >&2; }
guard "$t" guard-plain && fail "text guard passes native_decide outside theorem modules" ||
    echo "ok: text guard refuses native_decide outside theorem modules"
cp "$gate/fixtures/Fixtures/Native.lean" "$t/Fixtures/"
rm "$t/Fixtures/NativeOk.lean"
guard "$t" guard-native-ib && fail "text guard passes implemented_by next to native_decide" ||
    echo "ok: text guard refuses implemented_by next to native_decide in a theorem module"
refused PpAll "set_option pp.all true in theorem t : True := trivial"
refused Unsafe "unsafe def u : Nat := 1"
refused Extern "@[extern \"c_fn\"] opaque e : Nat → Nat"
refused Comment "-- skipKernelTC in a comment still fails"
# Symlinks: a symlinked directory inside the tree (it could hide a theorem module from the guard)
# and a theorem module reached through one are refused; so is a symlink to a file outside the tree.
t=$work/guard-symdir
rm -rf "$t" "$work/outside"
cp -R "$clean" "$t"
mkdir -p "$work/outside/Fixtures"
cp "$gate/fixtures/Fixtures/NativeOk.lean" "$work/outside/Fixtures/"
ln -s "$work/outside/Fixtures" "$t/Hidden"
guard "$t" guard-plain && fail "text guard passes a symlinked directory" ||
    { grep -q "Hidden: is a symlink" "$work/guard.log" && echo "ok: text guard refuses a symlinked directory" ||
      { fail "symlinked directory: wrong reason"; cat "$work/guard.log" >&2; }; }
manifest guard-hidden $F.Plain.plain $F.Plain Hidden.NativeOk.nd Hidden.NativeOk
guard "$t" guard-hidden && fail "text guard passes a theorem module behind a symlink" ||
    { grep -q "theorem module Hidden.NativeOk has no source file inside" "$work/guard.log" &&
      echo "ok: text guard refuses a theorem module behind a symlink" ||
      { fail "module behind a symlink: wrong reason"; cat "$work/guard.log" >&2; }; }
t=$work/guard-symfile
rm -rf "$t"
cp -R "$clean" "$t"
ln -s "$work/outside/Fixtures/NativeOk.lean" "$t/Fixtures/Linked.lean"
guard "$t" guard-plain && fail "text guard passes a symlinked file" || echo "ok: text guard refuses a symlinked file"
t=$work/guard-lakefile
cp -R "$clean" "$t"
printf '\n[leanOptions]\ndebug.byAsSorry = true\n' >>"$t/lakefile.toml"
guard "$t" guard-plain && fail "text guard passes a lakefile debug option" || echo "ok: text guard refuses a lakefile debug option"
guard "$clean" guard-nosrc && fail "text guard passes a theorem module with no source" || echo "ok: text guard refuses a theorem module with no source"
# A theorem module path with a symlink component is refused even when it resolves inside the tree.
t=$work/guard-alias
cp -R "$clean" "$t"
ln -s Fixtures "$t/Alias"
manifest guard-alias $F.Plain.plain Alias.Plain
guard "$t" guard-alias && fail "text guard passes a theorem module path with a symlink component" ||
    { grep -q "theorem module Alias.Plain has no source file inside" "$work/guard.log" &&
      echo "ok: text guard refuses a theorem module path with a symlink component" ||
      { fail "symlink component: wrong reason"; cat "$work/guard.log" >&2; }; }
# .lake/build itself is checked before the walk skips its contents.
t=$work/guard-buildlink
cp -R "$clean" "$t"
mkdir -p "$t/.lake"
ln -s "$work/outside" "$t/.lake/build"
guard "$t" guard-plain && fail "text guard passes a symlinked .lake/build" ||
    { grep -q ".lake/build: is a symlink" "$work/guard.log" && echo "ok: text guard refuses a symlinked .lake/build" ||
      { fail "symlinked .lake/build: wrong reason"; cat "$work/guard.log" >&2; }; }
mkdir -p "$clean/.lake/build"
printf 'skipKernelTC\n' >"$clean/.lake/build/x.trace"
guard "$clean" guard-plain && echo "ok: text guard skips build output" || fail "text guard reads build output"

# check-generated.sh: equal copies pass; an edit, a stale file or a link fails; no folder passes.
regen=$work/regen
checked=$work/checked
mkdir -p "$regen/Gen" "$checked/Gen"
printf 'def a := 1\n' >"$regen/Gen/A.lean"
printf 'def b := 2\n' >"$regen/Gen/B.lean"
cp "$regen/Gen/A.lean" "$checked/Gen/A.lean"
bash "$gate/check-generated.sh" "$checked" "$regen" >/dev/null && echo "ok: generated copy equal" || fail "equal copy"
printf 'def a := 2\n' >"$checked/Gen/A.lean"
bash "$gate/check-generated.sh" "$checked" "$regen" 2>/dev/null && fail "edited copy passes" || echo "ok: edited copy fails"
cp "$regen/Gen/A.lean" "$checked/Gen/A.lean"
printf 'def c := 3\n' >"$checked/Gen/C.lean"
bash "$gate/check-generated.sh" "$checked" "$regen" 2>/dev/null && fail "stale copy passes" || echo "ok: stale copy fails"
rm "$checked/Gen/C.lean"
ln -s "$regen/Gen/B.lean" "$checked/Gen/B.lean"
bash "$gate/check-generated.sh" "$checked" "$regen" 2>/dev/null && fail "linked copy passes" || echo "ok: linked copy fails"
bash "$gate/check-generated.sh" "$work/none" "$regen" >/dev/null && echo "ok: no copies" || fail "no copies"

if [[ $failures -ne 0 ]]; then
    echo "test-proofgate: $failures failures" >&2
    exit 1
fi
echo "test-proofgate: all cases passed"
