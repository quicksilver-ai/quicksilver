/-
  The proof gate's theorem check (gate/README.md). Run inside the regenerated build:

    lake env lean --run ProofGate.lean MANIFEST OUT COMMIT_SHA RUN_ID WORKFLOW_IDENTITY \
      LLVMLEAN_COMMIT LLVM_SHA256 AIR_MANIFEST_SHA256

  MANIFEST is the generator's theorem manifest (`quickproof/proof-gate-manifest/v1`): one entry
  per theorem with its name, op_family, proved_shape and module. The program imports every listed
  module, then:

  1. re-checks in the kernel every declaration of every imported module that does not come from
     the Lean release, the way the release's `leanchecker` does (each module is replayed into the
     environment its own imports give). A declaration added with the kernel check off fails here.
  2. judges each theorem. It is refused when it is missing from the environment, is not a
     theorem, is declared in another module than the one listed, when step 1 failed, or when it
     depends on any axiom outside propext, Classical.choice and Quot.sound (sorryAx,
     Lean.ofReduceBool and the axioms native_decide adds included). The axioms come from walking the bodies (`axiomsOf`).

  It writes OUT (`quickproof/proof-gate/v1`), one record per theorem, and exits 1 if any theorem
  is refused. A manifest it cannot read (bad schema, a missing field, a name listed twice) writes
  nothing and fails.
-/
import Lean

open Lean

/-- The axioms a `proved` theorem may depend on. -/
def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

structure Entry where
  name : String
  opFamily : String
  provedShape : String
  module : String

def field (j : Json) (key : String) : Except String String :=
  match j.getObjValAs? String key with
  | .ok v => if v.isEmpty then .error s!"empty `{key}`" else .ok v
  | .error _ => .error s!"missing string `{key}`"

def readManifest (path : String) : IO (Array Entry) := do
  let j ← IO.ofExcept (Json.parse (← IO.FS.readFile path))
  let schema ← IO.ofExcept (field j "schema")
  unless schema == "quickproof/proof-gate-manifest/v1" do
    throw (IO.userError s!"manifest schema {schema}")
  let thms ← IO.ofExcept (j.getObjValAs? (Array Json) "theorems")
  let mut out := #[]
  for t in thms do
    let e : Entry := {
      name := ← IO.ofExcept (field t "name"),
      opFamily := ← IO.ofExcept (field t "op_family"),
      provedShape := ← IO.ofExcept (field t "proved_shape"),
      module := ← IO.ofExcept (field t "module") }
    if out.any (·.name == e.name) then throw (IO.userError s!"theorem {e.name} is listed twice")
    out := out.push e
  return out

/-- Replays every declaration of `module` through the kernel, into the environment its imports
  give. The same steps as `replayFromImports` in the Lean release's `leanchecker`. -/
unsafe def replayModule (module : Name) : IO Unit := do
  let mFile ← findOLean module
  let mut fnames := #[mFile]
  let sFile := OLeanLevel.server.adjustFileName mFile
  if (← sFile.pathExists) then
    fnames := fnames.push sFile
    let pFile := OLeanLevel.private.adjustFileName mFile
    if (← pFile.pathExists) then
      fnames := fnames.push pFile
  let parts ← readModuleDataParts fnames
  if h : parts.size = 0 then throw <| IO.userError "failed to read module data" else
  let (mod, _) := parts[0]
  let (_, s) ← importModulesCore mod.imports |>.run
  let env ← finalizeImport s mod.imports {} 0 false false (isModule := true)
  let mut newConstants := {}
  -- The last ("most private") part holds every constant of the module.
  for name in parts[parts.size-1].1.constNames, ci in parts[parts.size-1].1.constants do
    newConstants := newConstants.insert name ci
  let env' ← env.replay newConstants
  env'.freeRegions

/-- The imported modules whose .olean is not in the Lean release: every one is re-checked. -/
def packageModules (env : Environment) : IO (Array Name) := do
  let lib := ((← findSysroot) / "lib" / "lean").toString ++ "/"
  env.header.moduleNames.filterM fun m => do
    return !((← findOLean m).toString.startsWith lib)

/-- The axioms `n` depends on, found by walking the type and body of every constant it uses (the
  cases of `Lean.CollectAxioms.collect`). It reads no precomputed table: `Lean.collectAxioms` takes
  the axioms of an imported constant from a table stored in its .olean, not from its body. The
  bodies walked here are the ones the kernel re-check replays. -/
def axiomsOf (env : Environment) (n : Name) : Array Name := Id.run do
  let env := env.setExporting false
  let mut seen : NameSet := {}
  let mut todo := #[n]
  let mut axs : NameSet := {}
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c then continue
    seen := seen.insert c
    let uses := match env.find? c with
      | some (.axiomInfo v) => v.type.getUsedConstants
      | some (.defnInfo v) => v.type.getUsedConstants ++ v.value.getUsedConstants
      | some (.thmInfo v) => v.type.getUsedConstants ++ v.value.getUsedConstants
      | some (.opaqueInfo v) => v.type.getUsedConstants ++ v.value.getUsedConstants
      | some (.inductInfo v) => v.type.getUsedConstants ++ v.ctors.toArray
      | some (.ctorInfo v) => v.type.getUsedConstants
      | some (.recInfo v) => v.type.getUsedConstants
      | some (.quotInfo _) | none => #[]
    if let some (.axiomInfo _) := env.find? c then axs := axs.insert c
    todo := todo ++ uses
  return axs.toArray.qsort Name.lt

/-- The verdict on one theorem: the axioms found, and the reason it is refused (empty when ok).
  `kernel` is the first kernel re-check failure, if any. -/
def judge (env : Environment) (kernel : Option String) (e : Entry) : Array Name × String :=
  let n := e.name.toName
  let env := env.setExporting false
  match env.find? n with
  | none => (#[], "missing from the environment")
  | some (.thmInfo _) =>
    let declaredIn := (env.getModuleIdxFor? n).bind (env.header.moduleNames[·]?)
    if declaredIn != some e.module.toName then
      (#[], s!"declared in module {declaredIn.getD .anonymous}, not in the listed module {e.module}")
    else
      let axs := axiomsOf env n
      match kernel, axs.toList.filter (fun a => !allowedAxioms.contains a) with
      | some err, _ => (axs, s!"kernel re-check failed: {err}")
      | none, [] => (axs, "")
      | none, bad => (axs, s!"depends on axioms outside propext, Classical.choice, Quot.sound: {bad}")
  | some _ => (#[], "not a theorem")

unsafe def main (args : List String) : IO UInt32 := do
  let [manifest, outPath, commitSha, runId, workflowIdentity, llvmleanCommit, llvmSha, airSha] := args
    | IO.eprintln "usage: ProofGate MANIFEST OUT COMMIT_SHA RUN_ID WORKFLOW_IDENTITY LLVMLEAN_COMMIT LLVM_SHA256 AIR_MANIFEST_SHA256"
      return 2
  for (v, what) in [(commitSha, "commit_sha"), (runId, "run_id"), (workflowIdentity, "workflow_identity")] do
    if v.isEmpty then
      IO.eprintln s!"proof gate: empty {what}"
      return 2
  let entries ← readManifest manifest
  let modules := entries.foldl (fun acc e => if acc.contains e.module then acc else acc.push e.module) #[]
  initSearchPath (← findSysroot)
  -- Every listed module is imported and re-checked, or every theorem is refused with the error.
  let mut judgeAll : Entry → Array Name × String := fun _ => (#[], "missing from the environment")
  if !modules.isEmpty then
    try
      let env ← importModules (modules.map fun m => { module := m.toName }) {}
      let mut kernel : Option String := none
      for m in ← packageModules env do
        try replayModule m
        catch err =>
          kernel := kernel <|> some s!"{m}: {err}"
      let k := kernel
      judgeAll := judge env k
    catch err =>
      let msg := err.toString
      judgeAll := fun _ => (#[], s!"module import failed: {msg}")
  let mut records := #[]
  let mut refused := 0
  for e in entries do
    let (axs, reason) := judgeAll e
    if !reason.isEmpty then refused := refused + 1
    records := records.push <| Json.mkObj [
      ("name", e.name), ("op_family", e.opFamily), ("proved_shape", e.provedShape),
      ("axioms", toJson (axs.map toString)),
      ("verdict", if reason.isEmpty then "ok" else "refused"), ("reason", reason),
      ("commit_sha", commitSha), ("run_id", runId), ("workflow_identity", workflowIdentity)]
  let doc := Json.mkObj [
    ("schema", "quickproof/proof-gate/v1"),
    ("commit_sha", commitSha), ("run_id", runId), ("workflow_identity", workflowIdentity),
    ("generator", Json.mkObj [("llvmlean_commit", llvmleanCommit), ("llvm_sha256", llvmSha), ("air_manifest_sha256", airSha)]),
    ("records", Json.arr records)]
  IO.FS.writeFile outPath (doc.pretty ++ "\n")
  IO.println s!"proof gate: {entries.size} theorems, {entries.size - refused} ok, {refused} refused"
  return if refused == 0 then 0 else 1
