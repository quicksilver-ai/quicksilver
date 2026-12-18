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
   the generator writes no manifest, the gate uses an empty one. Each entry gives only `name` and
   `module`, under the schema `quickproof/proof-gate-manifest/v2`; an entry with any other field
   is refused. The labels come only from the theorems (see "The label check").
6. It runs the text guard, `text-guard.py` (see "The text guard").
7. It runs `ProofGate.lean` in the scratch build, with `llvmlean.pin` (see the next section).
   The job fails if any step fails or any theorem is refused. A failure before step 7 writes no
   `OUT`, so every row stays `unverified`. `Audit.lean` is the only reader of `OUT`.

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
- The theorem depends on an axiom that is not allowed (see below).
- The statement is not in claim form (see "The label check").

The axiom list comes from a walk over the type and body of every constant the theorem uses. Lean's
own `collectAxioms` takes the axioms of an imported constant from a table in its .olean file, so
the gate does not use it.

The allowed axioms are `propext`, `Classical.choice`, `Quot.sound` and `Lean.ofReduceBool`, plus
the theorem's own `native_decide` axiom. David ruled that Lean's compiled evaluator certifies
`proved`, so a theorem may be proved with `native_decide`. In Lean 4.32, `native_decide` runs the
compiled `decide` of the goal and adds one axiom that states the result
(`Lean/Meta/Native.lean:75-82`). A generated theorem is
`check_sound _ _ _ _ (by native_decide)`, so the goal is the check, not the statement. The gate
allows the axiom only when both of these are true:

- Its name is `<theorem>._native.native_decide.ax_<n>`, under the theorem's own name. A theorem
  cannot use another theorem's evaluation, and `bv_decide`'s axioms are not allowed.
- Its type is exactly `@Eq Bool (@Decidable.decide P _) true`, where `P` is
  `@Eq Bool (c args) true` for a check function `c` the pin names (`check` lines), on any
  arguments.

The kernel checked that the theorem derives its statement from the axiom, whatever lemma sits at
the head of the proof. The name and type do not decide whether the axiom is true. The
gate decides that itself, in the package check below: it compiles `decide P` and runs it, the same
way `native_decide` does (`Lean/Meta/Native.lean:44-71`). A theorem's own axiom is allowed only
when that evaluation gave `true`. So an axiom with the right name and type for a false `P` fails
the run, however it was declared.

`sorryAx` and every other axiom are refused.

### The package check

Compiled evaluation can be changed by code in the package: a `@[csimp]` lemma swaps one function
for another when code is compiled, and `@[implemented_by]` and `@[extern]` replace a function's
compiled body. The gate's own evaluation uses the same compiled code, so it would agree with a
false answer. `ProofGate.lean` checks every declaration of every package module the import
loads: the theorem modules and everything they import, not only the declarations the theorems use.
No list is written or read. The modules are the imported environment's own header (Lean's record
of what the import loaded), less the toolchain's: a module is the toolchain's when the folder of the
`.olean` that the search path resolves is in the toolchain's `lib/lean`. So a module cannot escape
the check by its file name (a module named `lakefile`), by a symlinked `.olean`, or by being
imported only indirectly. A package module that no theorem imports is not checked: it cannot
change what is compiled or evaluated for the theorems.

The run fails, and no theorem is ok, when:

- a declaration has `@[csimp]`, global or scoped, `@[implemented_by]` or `@[extern]`. The allowlist
  for these attributes is empty. The gate reads them from the environment's attribute tables: the
  global csimp table, and the scoped csimp entries of every namespace.
- a declaration depends on an axiom outside the allowed set (`sorryAx` included) that does not have
  `native_decide`'s form. A local `@[csimp]` leaves no entry in the .olean, so the gate cannot see
  the attribute. But a `@[csimp]` lemma can only be unsound through an axiom, and this rule refuses
  that axiom.
- a `native_decide` axiom that the package reaches evaluates to false, or cannot be evaluated. The
  gate evaluates every axiom of `native_decide`'s form that the package reaches, the theorems' own
  included. It does this only when the rules above find nothing, so package code runs only when
  nothing can change what it computes.
- a package module has an `initialize` procedure. Compiling and running `decide P` needs the
  environment extensions, and loading them runs the modules' `initialize` procedures
  (`Lean/Compiler/InitAttr.lean:159-196`). So the gate first imports the modules without
  extensions, which runs no package code, and refuses the run if any of them has one. (Building
  the package also runs an imported module's `initialize`; that happens in the build, from the
  pinned tree, not in the gate.)

A manifest that the program cannot read writes no file and fails the job. Examples are a wrong
schema, a missing field, and a name listed twice.

`ProofGate.lean` does not replay the modules through the kernel a second time, because a replay
would re-run every `decide +kernel` check. So a declaration added with the kernel check off
(`debug.skipKernelTC`) passes the axiom check. Two things exclude it. The built text comes only
from the pinned generator, and the text guard refuses the option.

## The label check

The gate reads a theorem's labels from its statement, never from the manifest. `ProofGate.lean` is
the only reader of these `llvmlean.pin` lines:

| Line | Meaning |
|---|---|
| `claim all_float_models Gen.Pairs.PairClaim` | a theorem stating this claim has claim kind `all_float_models`: equal in every float model |
| `claim lawful_float_models Gen.Pairs.LawfulPairClaim` | claim kind `lawful_float_models`: equal in every float model that satisfies the float laws |
| `check Llvmlean.Equiv.check`, `check Llvmlean.Lawful.check_law` | the functions a `native_decide` result may evaluate |
| `family Gen.Pairs.Pair.family` | the pair table: each pair constructor and its op family |
| `def NAME SHA256` | the sha256 of a claim's or a check's closure |

The pin is a closed format: every line is blank, a `#` comment, or starts with one of these
keywords or run.sh's (`repo`, `commit`, `llvm_sha256`, `air_manifest_sha256`). Each kind has
exactly one claim line, and each claim and each check has exactly one `def` line, with no `def`
line for anything else. Every generated
theorem must state exactly `<claim> <pair> <shape>` for one kind's claim. The gate reads that type
without reducing it:

- The claim gives `claim_kind`. Any other head is refused, `Llvmlean.Equiv.PairEquivClaim` stated
  directly included. The claim must take the pair type and a structure, and must not be declared
  in a theorem module.
- `<pair>` must be a field-less constructor of the pair type. `pair_id` is its last name
  component, which must be `[A-Za-z0-9_]` starting with a letter, for example
  `qs_rms_norm_mlx_bf16__rms_loopedbfloat16`. `op_family` is the pair table's entry for it.
- `<shape>` must be the shape structure's constructor applied to a `Nat` literal for every field.
  The proved shape is `<field>=<value>` joined by `,` in field order, for example `H=256,M=1`.

A statement in any other form is refused. `proof-gate.json` writes the decoded labels.

The pair table is a definition outside the theorem modules, of type `List (P × String)` with `P`
an enumeration, whose value is a list literal of `(constructor, "op family")`. It must list every
constructor of `P` exactly once, and every op family must be a label. Anything else fails the run.

The `def` lines pin what the claims and the checks mean. A def line's sha256 is of the claim's or
check's closure: the constant and every constant it reaches through types, values and
constructors whose module is a package module (the toolchain pin covers Lean's own), sorted by
name, each written as text: its type, and its value for a definition (not a theorem's proof),
without binder names. So the lawful claim's line covers `LawfulPairEquivClaim`, the law set
`Llvmlean.Lawful.LawfulModel` and every named law, and a check's line covers the semantics it
runs. A run that imports a theorem fails when a pinned name is missing, its sha256 differs, or the
pin gives `-`. So a change to a claim, a check, a law or any helper they reach changes the pin. At
today's commit none of these names exist, so the pin gives `-`, and the pin bump that brings the
first theorems sets the values: `lake env lean --run ProofGate.lean --hashes llvmlean.pin
<module>...` prints the `def` lines, from the same function the check uses.

`lake env lean --run ProofGate.lean --shapes llvmlean.pin <manifest> <commit>` prints the labels
every theorem of the manifest states (`quickproof/proved-shapes/v1`: name, pair_id, op_family,
proved_shape, claim_kind), decoded with the same function the gate uses, in manifest order. A
theorem not in claim form fails the command. The GPU precision probe reads a vendored copy of this
output, made at a pin's commit.

## The text guard

`text-guard.py` reads the generator's Lean package after regeneration. That is the regenerated
sources and the pinned Lean library they import. It does not read the contents of `.lake/build`:
that is what Lake built from the sources the guard reads. It checks the `.lake/build` entry
itself like every other entry, so it cannot be a symlink. It does not skip comments. It fails the
job in these cases:

| Rule | Where |
|---|---|
| `set_option` with any option outside the allow-list below | every Lean file |
| the words `unsafe`, `implemented_by`, `extern`, `axiom` | every Lean file |
| the word `native_decide` | every Lean file except the manifest's theorem modules |
| `skipKernelTC` | every file |
| a `debug.` option | lakefiles |
| a symlink, to a file or a directory, or an entry that is not a regular file | every entry under the package folder |
| a manifest module with no source file in the package, or whose path has a symlink component or resolves outside the folder | the manifest |

The allowed options are `maxRecDepth`, `maxHeartbeats` and `synthInstance.maxHeartbeats`. They
only raise elaboration limits, and generated `decide +kernel` proofs need them. None of them can
turn a check off. Every other option is refused, `debug.skipKernelTC` and `debug.byAsSorry`
included. A change to either list is a gate-surface change.

`implemented_by` and `extern` stay refused next to `native_decide`, because they would swap the
compiled body that `native_decide` runs. The word `axiom` is refused because generated text never
needs to declare an axiom. The guard does not follow symlinks, so it refuses them: a symlinked
directory could hide a module from it.

The guard is defence in depth. The decisions that make a theorem `proved` are in `ProofGate.lean`:
its own evaluation of each `native_decide` result and its package check. The guard reads text, so
it can only keep a theorem from `proved`, never grant it. It does not see
an option that is set in another way, for example by code that runs at build time. The threat it
covers is a generator that emits an escape by mistake. The generated text comes only from the
pinned generator, so a hand-written forgery would have to come in through a pin bump, which is
reviewed as a gate-surface change.

## proof-gate.json

The file has the schema `quickproof/proof-gate/v2`. `Audit.lean` is its only reader, and refuses
v1:

```json
{
  "schema": "quickproof/proof-gate/v2",
  "commit_sha": "<github.sha>",
  "run_id": "<github.run_id>",
  "workflow_identity": "<github.workflow_ref>",
  "generator": {"llvmlean_commit": "...", "llvm_sha256": "...", "air_manifest_sha256": "..."},
  "records": [
    {"name": "...", "pair_id": "...", "op_family": "...", "proved_shape": "...",
     "claim_kind": "all_float_models", "axioms": ["propext"], "verdict": "ok", "reason": "",
     "commit_sha": "...", "run_id": "...", "workflow_identity": "..."}
  ]
}
```

`verdict` is `ok` or `refused`. A refused record gives its `reason` and empty labels. The reader
fails closed when a record `name` is not unique, when a record's `commit_sha`, `run_id` or
`workflow_identity` differs from the top-level fields, or when an `ok` record has an empty label
or an unknown `claim_kind`. A row is `proved` only from an `ok` record whose name, pair_id, op
family, proved shape, claim kind and three run fields match it. A `lawful_float_models` row must
carry the caveat `float_laws_assumed`, and only such a row may; its covering tests (the GPU
probes of the float laws) must pass like every caveat's. Until those probes are registered in
`targets/caveats.json`, a lawful row names an unregistered caveat and the audit fails.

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
| `sorry`, `sorryAx`, an axiom added through the API, `debug.byAsSorry`; the same reached only through a lemma of an imported module, one or two steps away | the run fails, naming the axiom |
| a theorem added with `debug.skipKernelTC` | ok: this documents the limit, and the text guard refuses it |
| `check_sound` with `decide +kernel` (also under `set_option maxRecDepth` and `maxHeartbeats`), `rfl` or core axioms only; the generated `native_decide` form of both kinds, also built by `exact`, wrapped in `id`, on literal arguments, and a lawful claim through `all_models_implies_lawful` | ok, with the labels of the statement |
| a theorem that reuses another theorem's `native_decide` result; `native_decide` on the claim itself; on a check the pin does not name | refused |
| a pair whose constructor name has a character outside `[A-Za-z0-9_]` | refused |
| a pin without the sha256s, or with another sha256; a library copy with a law dropped, a named law's body edited, a helper of `check_law` edited, or `check` edited | the run fails, with exactly the def lines whose closure reaches the edit |
| a library copy with an edit to a package constant no claim or check reaches | ok: no def line changes |
| a pair table that misses or repeats a constructor, is computed, has an empty op family, is not over an enumeration, or does not exist | the run fails |
| a hand axiom with `bv_decide`'s name, or with the right name and another type | the run fails |
| a `native_decide` result with the right name and type for a false claim, declared with the `axiom` keyword or from meta code without it | the run fails: the gate's own evaluation gives false |
| the same, declared from meta code for a true claim | ok: the evaluation decides, not the spelling |
| a sorry-proved `@[csimp]` lemma, also in a module named `lakefile` that the theorem's module imports; a sound scoped `@[csimp]` lemma; a local `@[csimp]` lemma proved by an axiom declared from meta code; a declaration with `@[implemented_by]`; a module with `initialize`, also an imported one whose `.olean` is a symlink (it must not run) | the run fails |
| a statement not in claim form; a claim declared in a theorem module | refused |
| a pair table declared in a theorem module | the run fails |
| `native_decide` on a false check; a lawful proof of the all-models claim | fails to build |
| a name that is missing, a definition, a theorem listed under the wrong module, a module that does not exist | refused |
| an empty manifest | ok, with an empty `records` list |

The test also checks these failures: a manifest that lists a name twice, a manifest with a
missing field, a v1 manifest, a manifest entry with a label field, an empty run field, and a pin
that misses or repeats a claim kind, a check, the family line or a `def` line, has a `def` line
for another name, or has an unknown keyword (a typo such as `chekc`). It checks that
the checked-in pin reads, and that `--hashes` prints every pinned sha256. It also checks
`check-generated.sh` on an edited copy, a stale copy and a linked copy. The text guard must pass
a clean copy of the fixtures that uses `maxRecDepth` and `maxHeartbeats`. It must refuse copies
that add `debug.skipKernelTC`, `debug.byAsSorry`, `pp.all`, `native_decide` with
`implemented_by`, `unsafe`, `extern`, `axiom`, `skipKernelTC` in a comment, or a lakefile `debug.`
option. It must refuse `native_decide` outside a theorem module and pass it inside one. It must
refuse a symlinked directory, a symlinked file, a theorem module reached through a symlink (to a
folder outside the tree, or to one inside it), a symlinked `.lake/build`, and a theorem module
with no source.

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
- The Lean release itself is trusted, and so are its compiler and runtime: a `native_decide` proof
  is as sound as the compiled code that evaluated it (David's ruling).
- The gate evaluates each `native_decide` result with the same compiled code that produced it. The
  package check refuses the ways the package itself can change that code (`@[csimp]`,
  `@[implemented_by]`, `@[extern]`, an unsound axiom, a false `native_decide` result) and refuses
  package `initialize` code. Deliberate tampering inside the pinned tree in other ways stays under
  the trust anchor above.
