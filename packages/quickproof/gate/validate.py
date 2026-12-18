"""Validate a proof-gate.json (schema quickproof/proof-gate/v1); see README.md.

    python3 -I validate.py FILE COMMIT_SHA RUN_ID WORKFLOW_IDENTITY

Fails (exit 1) unless the file is a valid document for that CI run: the schema, the three run
fields at the top equal to the arguments, and every record well formed, with unique names and
the same run fields as the top. An `ok` record has an empty reason and only allowed axioms (the
core set, Lean.ofReduceBool, and the theorem's own native_decide axiom); a
`refused` record has a reason. Readers apply the same rules; an empty `records` list is valid.
"""
import json
import sys

ALLOWED = {"propext", "Classical.choice", "Quot.sound", "Lean.ofReduceBool"}
RUN_FIELDS = ("commit_sha", "run_id", "workflow_identity")
TOP_KEYS = {"schema", "generator", "records", *RUN_FIELDS}
RECORD_KEYS = {"name", "op_family", "proved_shape", "axioms", "verdict", "reason", *RUN_FIELDS}


def allowed_axiom(theorem, axiom):
    """An allowed axiom, or the theorem's own native_decide axiom (`<theorem>._native.native_decide.ax_*`).
    ProofGate.lean also checks that axiom's type; a reader can only check its name."""
    own = f"{theorem}._native.native_decide.ax_"
    return axiom in ALLOWED or (axiom.startswith(own) and "." not in axiom[len(own):])


def problems(doc, run):
    if not isinstance(doc, dict) or doc.get("schema") != "quickproof/proof-gate/v1":
        return ["schema is not quickproof/proof-gate/v1"]
    if set(doc) != TOP_KEYS:
        return [f"top-level keys are not {sorted(TOP_KEYS)}"]
    if not all(run.values()):
        return ["an expected run field is empty"]
    out = [f"top-level {k} is {doc.get(k)!r}, expected {v!r}" for k, v in run.items() if doc.get(k) != v]
    gen = doc.get("generator")
    if not isinstance(gen, dict) or not all(isinstance(gen.get(k), str) and gen.get(k)
                                            for k in ("llvmlean_commit", "llvm_sha256", "air_manifest_sha256")):
        out.append("generator block is missing a field")
    records = doc.get("records")
    if not isinstance(records, list):
        return out + ["records is not a list"]
    names = set()
    for i, r in enumerate(records):
        where = f"record {i}"
        if not isinstance(r, dict) or set(r) != RECORD_KEYS:
            out.append(f"{where}: keys are not {sorted(RECORD_KEYS)}")
            continue
        if not all(isinstance(r[k], str) for k in RECORD_KEYS - {"axioms"}):
            out.append(f"{where}: a field is not a string")
            continue
        where = f"record {r['name']}"
        if r["name"] in names:
            out.append(f"{where}: listed twice")
        names.add(r["name"])
        out += [f"{where}: {k} is {r[k]!r}, expected {v!r}" for k, v in run.items() if r[k] != v]
        axioms = r["axioms"]
        if not isinstance(axioms, list) or not all(isinstance(a, str) for a in axioms):
            out.append(f"{where}: axioms is not a list of names")
            continue
        if r["verdict"] == "ok":
            if r["reason"]:
                out.append(f"{where}: ok with a reason")
            bad = [a for a in axioms if not allowed_axiom(r["name"], a)]
            if bad:
                out.append(f"{where}: ok with axioms {sorted(bad)}")
        elif r["verdict"] == "refused":
            if not r["reason"]:
                out.append(f"{where}: refused without a reason")
        else:
            out.append(f"{where}: verdict {r['verdict']!r}")
    return out


def main(argv):
    if len(argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    path, *values = argv[1:]
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    found = problems(doc, dict(zip(RUN_FIELDS, values)))
    for p in found:
        print(f"proof-gate.json: {p}", file=sys.stderr)
    if found:
        return 1
    n = len(doc["records"])
    ok = sum(r["verdict"] == "ok" for r in doc["records"])
    print(f"proof-gate.json is valid: {n} records, {ok} ok, {n - ok} refused")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
