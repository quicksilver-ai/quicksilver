# Proof gate

The proof gate is meant to be the only source of `proved` for an `ir_equiv` obligation. It becomes
the only source when the ledger readers take `proved` from it; until then, `Obligation.lean` still
marks an `irEquiv` claim on its own. An `ir_equiv` theorem
states that a kernel's LLVM IR (Apple AIR) means what its Lean model says. A CI job regenerates
every such statement and proof from a pinned generator, builds them in a scratch folder, and checks
each theorem in the Lean kernel and for axioms. It writes one record per theorem to
`proof-gate.json`. The ledger marks an `ir_equiv` row `proved` only when that file has an `ok`
record for the theorem from the same CI run. A row with no such record stays `unverified`.

No generator writes `ir_equiv` theorems yet. Until one does, the job runs every step, passes, and
writes a valid `proof-gate.json` with an empty `records` list.

## What the gate trusts

The gate trusts four pinned things and nothing in the pull request text:

| Pin | Where | Checked by |
|---|---|---|
| The generator, llvmlean, at one commit | `llvmlean.pin`, `commit` | `run.sh`: the fetched `HEAD` must be that commit |
| LLVM 16.0.4, the owner of IR validity | `llvmlean.pin`, `llvm_sha256` | `run.sh` compares it with llvmlean's own pin; llvmlean's `llvm16.sh` checks the tarball's sha256 |
| The AIR inputs | `llvmlean.pin`, `air_manifest_sha256` | `run.sh` checks the sha256 of llvmlean's `admission/manifest.tsv`; `admission.sh check` checks each input's sha256 and LLVM verdict |
| Lean 4.32.2 | the CI job's install step | the release zip's sha256 |

**A change to `llvmlean.pin` is a gate-surface change.** So is a change to any other file in this
folder. `receipt_v2.rb` lists `packages/quickproof/gate/` as gate surface. A pull request that
changes it must change nothing outside the gate surface.

## The CI job, step by step

`run.sh OUT` runs these steps in the `lean-proofs` job, before the step that writes the ledger:

1. It fetches llvmlean at the pinned commit into a scratch folder. It checks the LLVM and AIR
   pins against the files at that commit.
2. It fetches LLVM 16.0.4 and runs llvmlean's admission check on every AIR input.
3. It runs llvmlean's `test-lean.sh`. This script translates the AIR inputs to Lean in `lean/Gen`
   and builds the Lean package. Every statement and proof that the gate checks comes from this
   build.
4. It runs `check-generated.sh` (see "Checked-in copies").
5. It reads the generator's theorem manifest, `lean/theorems.json` in the generator's tree. When
   the generator writes no manifest, the gate uses an empty one. Theorem names, op families and
   proved shapes come only from this manifest. Each entry gives `name`, `op_family`,
   `proved_shape` and `module`, under the schema `quickproof/proof-gate-manifest/v1`.
6. It runs the text guard, `text-guard.py` (see "The text guard").
7. It runs `ProofGate.lean` in the scratch build (see the next section).
8. It validates `OUT` with `validate.py`. The job fails if any step fails or any theorem is
   refused. A failure before step 7 writes no `OUT`, so every row stays `unverified`.

The job runs on the `macos_arm64` lane of `lean-proofs`. The LLVM it uses is the pinned macOS
arm64 build of 16.0.4.

CI uploads `OUT` as the artifact `proof-gate` and sets `QP_PROOF_GATE` to its path for the later
steps of the job.

## The theorem check

The Lean kernel checks every declaration when step 3 builds the regenerated modules.
`ProofGate.lean` imports every module that the manifest lists and judges each theorem. It refuses
a theorem when one of these is true:

- The theorem is missing from the environment.
- The name is not a theorem.
- The theorem is declared in another module than the one the manifest lists.
- The theorem depends on an axiom outside `propext`, `Classical.choice` and `Quot.sound`.

The axiom list comes from a walk over the type and body of every constant the theorem uses. Lean's
own `collectAxioms` takes the axioms of an imported constant from a table in its .olean file, so
the gate does not use it. `sorryAx`, `Lean.ofReduceBool` and the axiom that `native_decide` adds
are all outside the allowed set.

A manifest that the program cannot read writes no file and fails the job. Examples are a wrong
schema, a missing field, and a name listed twice.

`ProofGate.lean` does not replay the modules through the kernel a second time, because a replay
would re-run every `decide +kernel` check. So a declaration added with the kernel check off
(`debug.skipKernelTC`) passes the axiom check. Two things exclude it. The built text comes only
from the pinned generator, and the text guard refuses the option.

## The text guard

`text-guard.py` reads the generator's Lean package after regeneration. That is the regenerated
sources and the pinned Lean library they import. It skips build output in `.lake/build`, but it
does not skip comments. It fails the job in these cases:

| Rule | Where |
|---|---|
| `set_option` with any option outside the allow-list below | every Lean file |
| the words `unsafe`, `implemented_by`, `extern`, `native_decide` | every Lean file |
| `skipKernelTC` | every file |
| a `debug.` option | lakefiles |
| a manifest module with no source file in the package | the manifest |

The allowed options are `maxRecDepth`, `maxHeartbeats` and `synthInstance.maxHeartbeats`. They
only raise elaboration limits, and generated `decide +kernel` proofs need them. None of them can
turn a check off. Every other option is refused, `debug.skipKernelTC` and `debug.byAsSorry`
included. A change to either list is a gate-surface change.

The guard reads text, so it can only keep a theorem from `proved`, never grant it. It does not see
an option that is set in another way, for example by code that runs at build time. The threat it
covers is a generator that emits an escape by mistake. The generated text comes only from the
pinned generator, so a hand-written forgery would have to come in through a pin bump, which is
reviewed as a gate-surface change.

## proof-gate.json

The file has the schema `quickproof/proof-gate/v1`. These field names were agreed with the ledger
readers (`Obligation.lean` and the ledger writer):

```json
{
  "schema": "quickproof/proof-gate/v1",
  "commit_sha": "<github.sha>",
  "run_id": "<github.run_id>",
  "workflow_identity": "<github.workflow_ref>",
  "generator": {"llvmlean_commit": "...", "llvm_sha256": "...", "air_manifest_sha256": "..."},
  "records": [
    {"name": "...", "op_family": "...", "proved_shape": "...", "axioms": ["propext"],
     "verdict": "ok", "reason": "",
     "commit_sha": "...", "run_id": "...", "workflow_identity": "..."}
  ]
}
```

`verdict` is `ok` or `refused`. A refused record gives its `reason`. The writer and every reader
apply two rules and fail closed on a break. Each record `name` is unique. Each record's
`commit_sha`, `run_id` and `workflow_identity` equal the top-level fields. A reader takes `proved`
only from an `ok` record whose name, op family, proved shape and three run fields match its row.

## Checked-in copies

The job never builds checked-in generated Lean for the ledger. A copy may still be kept for
reading in `generated/`, with the paths of the generator's `lean/` folder. For example,
`generated/Gen/QsRms.lean` is a copy of `lean/Gen/QsRms.lean`. `check-generated.sh` fails the job
when a copy differs from the regenerated file in any byte. It also fails when the generator no
longer writes the file, and when an entry is not a regular file. Today there are no copies.

## Tests

`test-proofgate.sh` runs in CI before the gate. It builds the fixture package in `fixtures/` in a
scratch folder and runs `ProofGate.lean` on one module at a time.

| Fixture | Expected verdict |
|---|---|
| `sorry`, `sorryAx`, an axiom added through the API, `native_decide`, `debug.byAsSorry` | refused for the axiom |
| a theorem added with `debug.skipKernelTC` | ok: this documents the limit, and the text guard refuses it |
| `decide +kernel`, `decide +kernel` under `set_option maxRecDepth` and `maxHeartbeats`, a plain theorem, a theorem that uses only the allowed axioms | ok |
| an added axiom or `sorry` reached only through a lemma of an imported module, one or two steps away | refused for that axiom |
| a name that is missing, a definition, a theorem listed under the wrong module, a module that does not exist | refused |
| an empty manifest | ok, with an empty `records` list |

The test also checks these failures: a manifest that lists a name twice, a manifest with a
missing field, an empty run field, and `validate.py` on a record from another run. It also checks
`check-generated.sh` on an edited copy, a stale copy and a linked copy. The text guard must pass
a clean copy of the fixtures that uses `maxRecDepth` and `maxHeartbeats`. It must refuse copies
that add `debug.skipKernelTC`, `debug.byAsSorry`, `pp.all`, `native_decide` with
`implemented_by`, `unsafe`, `extern`, `skipKernelTC` in a comment, or a lakefile `debug.` option.
It must also refuse a theorem module with no source.

To run the tests locally, put Lean 4.32.2 on `PATH` and run `bash test-proofgate.sh`. To run the
gate itself, also put Zig 0.17.1 on `PATH`, set `GATE_COMMIT_SHA`, `GATE_RUN_ID` and
`GATE_WORKFLOW_IDENTITY`, and run `bash run.sh OUT`.

## Known limits

- The gate checks the kernel and the axioms. It does not check that a theorem's statement says what
  the obligation means. The pinned generator owns the statement.
- The gate trusts the pinned generator commit. Code in that tree can disable kernel checking; pin
  bumps are gate-surface changes and are reviewed for it.
- The gate does not replay the built modules through the kernel. A declaration added with the
  kernel check off is excluded only by regeneration and the text guard. A replay in the job would
  close this, at the cost of a second kernel check of every proof. Two known cases get an `ok`
  record for `theorem leak : False`, and both need hand-written code in the pinned generator tree:
  - Code that turns the kernel check off through the options API, with the option name built at
    elaboration time (for example `"skip" ++ "KernelTC"`), so the text guard does not see it.
  - A forged .olean that stores `P : False := P` as a partial definition and proves a theorem
    from `P`.

  The gate is expected to give `ok` in both cases. The review of the pin bump that brings such code
  is the check that catches it.
- The AIR inputs are llvmlean's own `admission/air` files at the pinned commit, not the metallib
  this repository builds. The link from a theorem to the built artifact is the readers' job.
- The Lean release itself is trusted.
