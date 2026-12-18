/-
  The proof gate's theorem check (gate/README.md). Run inside the regenerated build:

    lake env lean --run ProofGate.lean MANIFEST OUT CLAIM PACKAGE COMMIT_SHA RUN_ID \
      WORKFLOW_IDENTITY LLVMLEAN_COMMIT LLVM_SHA256 AIR_MANIFEST_SHA256

  CLAIM is the claim every theorem states (README, "The label check"). PACKAGE is a file listing
  every module of the generator's Lean package (package-modules.sh); every declaration in them is
  checked (README, "The package check"), and a problem fails the run.

  MANIFEST is the generator's theorem manifest (`quickproof/proof-gate-manifest/v1`): one entry
  per theorem with its name, op_family, proved_shape and module. The program imports every listed
  module and judges each theorem. A theorem is refused when it is missing from the environment, is
  not a theorem, is declared in another module than the one listed, or depends on any axiom
  outside propext, Classical.choice and Quot.sound (sorryAx, Lean.ofReduceBool and the axioms
  native_decide adds included). The axioms come from walking the bodies (`axiomsOf`).

  The kernel checked every declaration when the job built the regenerated modules. This program
  does not re-check them: a declaration added with the kernel check off (`debug.skipKernelTC`)
  passes here, and only run.sh's text guard (text-guard.py) and the regeneration exclude it.

  It writes OUT (`quickproof/proof-gate/v1`), one record per theorem, and exits 1 if any theorem
  is refused. A manifest it cannot read (bad schema, a missing field, a name listed twice) writes
  nothing and fails.
-/
import Lean

open Lean

/-- The axioms a `proved` theorem may depend on. -/
def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound, ``Lean.ofReduceBool]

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

/-- The axioms the declarations `ns` depend on, found by walking the type and body of every constant it uses (the
  cases of `Lean.CollectAxioms.collect`). It reads no precomputed table: `Lean.collectAxioms` takes
  the axioms of an imported constant from a table stored in its .olean, not from its body. -/
def axiomsOf (env : Environment) (ns : Array Name) : Array Name := Id.run do
  let env := env.setExporting false
  let mut seen : NameSet := {}
  let mut todo := ns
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

/-- If axiom `a` has the form of the axioms `native_decide` adds (Lean 4.32,
  Lean/Meta/Native.lean:75-82), the declaration it is named for, `P` and the `decide P` term: named
  `thm._native.native_decide.ax_*`, of type exactly `@Eq Bool (@Decidable.decide P _) true`, and with
  no universe parameters. The form alone does not decide: the gate evaluates `decide P` itself
  (`evalDecide`) and accepts the axiom only when it is `true`. -/
def nativeDecide? (env : Environment) (a : Name) : Option (Name × Expr × Expr) :=
  match a with
  | .str (.str (.str thm "_native") "native_decide") s =>
    if !s.startsWith "ax_" then none else
    match env.find? a with
    | some (.axiomInfo v) =>
      if !v.levelParams.isEmpty then none else
      match v.type.getAppFnArgs with
      | (``Eq, #[.const ``Bool [], d, .const ``Bool.true []]) =>
        match d.getAppFnArgs with
        | (``Decidable.decide, #[p, _]) => if d.hasLevelParam then none else some (thm, p, d)
        | _ => none
      | _ => none
    | _ => none
  | _ => none

/-- `a`'s `decide P` term if it is theorem `thm`'s own native_decide axiom: of native_decide's form,
  named for `thm`, so a theorem cannot use another theorem's evaluation, and with `P` the theorem's
  own statement `stmt`. -/
def ownNativeDecide? (env : Environment) (thm : Name) (stmt : Expr) (a : Name) : Option Expr :=
  match nativeDecide? env a with
  | some (t, p, d) => if t == thm && p == stmt then some d else none
  | none => none

/-- Compiles and runs the closed Bool term `d` in `env`, the way `native_decide` does
  (Lean/Meta/Native.lean:44-71). This is the compiled evaluation David ruled certifies `proved`,
  run by the gate itself, so an axiom with native_decide's name and type but a false `P` is
  refused however it was declared. -/
unsafe def evalDecide (env : Environment) (d : Expr) : IO (Except String Bool) := do
  let name := `_proofGate.evalDecide
  let decl := Declaration.defnDecl {
    name, levelParams := [], type := mkConst ``Bool, value := d, hints := .abbrev, safety := .safe }
  let act : CoreM Bool := do
    modifyEnv (markMeta · name)
    withOptions (Elab.async.set · false) do
    withOptions (Compiler.compiler.postponeCompile.set · false) do
    withOptions (Compiler.compiler.relaxedMetaCheck.set · true) do
      addAndCompile decl
    evalConst Bool name
  try
    let (b, _) ← act.toIO { fileName := "<proof-gate>", fileMap := default } { env }
    return .ok b
  catch err => return .error (toString err)

/-- Why an evaluation result refuses its axiom, or none when it is `true`. -/
def evalProblem : Except String Bool → Option String
  | .ok true => none
  | .ok false => some "a native_decide axiom's statement evaluates to false"
  | .error msg => some s!"could not evaluate a native_decide axiom's statement: {msg}"

/-- The `initialize` procedures of the modules `mods`. Importing a module with its environment
  extensions runs them (Lean/Compiler/InitAttr.lean:159-196), so the gate reads them from an import
  without extensions, and refuses the run before any package code can run. -/
def initProblems (env : Environment) (mods : Array Name) : Array String := Id.run do
  let mut out := #[]
  for m in mods do
    let some i := env.getModuleIdx? m | continue
    let ext := regularInitAttr.ext
    for (decl, _) in ext.getModuleEntries env i ++ ext.getModuleIREntries env i do
      out := out.push s!"{m} has an `initialize` ({decl}), which would run inside the gate"
  return out

/-- What the package check found. `problems` fail the run. `natives` are the native_decide axioms
  the package reaches, with their `decide P` terms; each must evaluate to true. -/
structure PackageCheck where
  problems : Array String := #[]
  natives : Array (Name × Expr) := #[]

/-- The check of the generator's own Lean package, `pkg` (every module Lake built for it, not only
  what the theorems use). `@[csimp]` (global or scoped), `@[implemented_by]` and `@[extern]` can
  change what compiled evaluation computes, native_decide's and the gate's own, so none is allowed
  today. A local `@[csimp]` leaves no entry in the .olean, and can only be unsound through an
  axiom: so every axiom the package reaches must be in `allowedAxioms` or have native_decide's form,
  and the gate evaluates every one of the latter. -/
def packageCheck (env : Environment) (pkg : Array Name) : PackageCheck := Id.run do
  let env := env.setExporting false
  let mut out := #[]
  let mut decls := #[]
  for m in pkg do
    match (env.getModuleIdx? m).bind (env.header.moduleData[·]?) with
    | none => out := out.push s!"package module {m} is not in the environment"
    | some md => decls := decls ++ md.constNames
  let scopedCSimp := (Compiler.CSimp.ext.ext.getState env).scopedEntries.map.fold
    (fun (s : NameSet) _ es => es.foldl (fun s e => s.insert e.thmName) s) {}
  for n in decls do
    if Compiler.hasCSimpAttribute env n then out := out.push s!"{n} has @[csimp]"
    if scopedCSimp.contains n then out := out.push s!"{n} has a scoped @[csimp]"
    if (Compiler.getImplementedBy? env n).isSome then out := out.push s!"{n} has @[implemented_by]"
    if isExtern env n then out := out.push s!"{n} has @[extern]"
  -- One walk over everything the package reaches; only when it reaches a refused axiom, find
  -- which declarations do.
  let mut natives := #[]
  let mut bad := #[]
  for a in axiomsOf env decls do
    if allowedAxioms.contains a then continue
    match nativeDecide? env a with
    | some (_, _, d) => natives := natives.push (a, d)
    | none => bad := bad.push a
  if !bad.isEmpty then
    for n in decls do
      for a in axiomsOf env #[n] do
        if bad.contains a then out := out.push s!"{n} depends on {a}"
  return { problems := out, natives }

/-- A Nat literal as a statement holds it: a raw literal, or `@OfNat.ofNat Nat n (instOfNatNat n)`
  (what `256` elaborates to). -/
def natLit? (e : Expr) : Option Nat :=
  match e with
  | .lit (.natVal n) => some n
  | _ =>
    match e.getAppFnArgs with
    | (``OfNat.ofNat, #[.const ``Nat [], .lit (.natVal n), inst]) =>
      if inst == mkApp (.const ``instOfNatNat []) (.lit (.natVal n)) then some n else none
    | _ => none

/-- Reads the op family and the proved shape from a statement of the form `claim fam shape`, with
  no reduction. `fam` must be a field-less constructor of `claim`'s first parameter type, and
  `shape` the constructor of the structure that is `claim`'s second parameter type, applied to a
  Nat literal for every field. The op family is the constructor's last name component; the proved
  shape is `field=value` joined by `,` in field order. Any other form is refused. -/
def decodeClaim (env : Environment) (claim : Name) (claimModules : Array Name) (stmt : Expr) :
    Except String (String × String) := do
  let bad (why : String) : Except String (String × String) :=
    .error s!"statement is not in {claim} form: {why}"
  let (head, args) := stmt.getAppFnArgs
  unless stmt.getAppFn.isConst && head == claim do return ← bad "another head"
  let some (.defnInfo ci) := env.find? claim | return ← bad s!"{claim} is not a definition"
  if let some m := (env.getModuleIdxFor? claim).bind (env.header.moduleNames[·]?) then
    if claimModules.contains m then return ← bad s!"{claim} is declared in a theorem module"
  let .forallE _ (.const famInd []) (.forallE _ (.const shapeInd []) _ _) _ := ci.type
    | return ← bad s!"{claim} does not take an inductive and a structure"
  let #[fam, shape] := args | return ← bad "not exactly 2 arguments"
  let .const famCtor [] := fam | return ← bad "the op family is not a constructor"
  let some (.ctorInfo fc) := env.find? famCtor | return ← bad "the op family is not a constructor"
  unless fc.induct == famInd && fc.numParams == 0 && fc.numFields == 0 do
    return ← bad "the op family is not a field-less constructor of the family type"
  let .str _ famStr := famCtor | return ← bad "the op family constructor has no name"
  let (shapeCtor, vals) := shape.getAppFnArgs
  let some (.ctorInfo sc) := env.find? shapeCtor | return ← bad "the shape is not a constructor"
  let some info := getStructureInfo? env shapeInd | return ← bad "the shape type is not a structure"
  unless sc.induct == shapeInd && sc.numParams == 0 && vals.size == info.fieldNames.size do
    return ← bad "the shape is not the shape structure's constructor with every field"
  let mut fields := #[]
  let mut ty := sc.type
  for f in info.fieldNames, v in vals do
    let .forallE _ (.const ``Nat []) rest _ := ty | return ← bad s!"shape field {f} is not a Nat"
    ty := rest
    let some n := natLit? v | return ← bad s!"shape field {f} is not a Nat literal"
    fields := fields.push s!"{f}={n}"
  return (famStr, ",".intercalate fields.toList)

structure Verdict where
  axioms : Array Name := #[]
  reason : String := ""
  opFamily : String
  provedShape : String
  /-- The theorem's own native_decide axioms and their `decide P` terms, which the gate must
    evaluate to `true` before the verdict is ok. -/
  evals : Array (Name × Expr) := #[]

/-- The verdict on one theorem. `reason` is empty when it is ok. Its op family and proved shape
  are the ones decoded from the statement; a manifest label that differs is refused. -/
def judge (env : Environment) (claim : Name) (claimModules : Array Name) (e : Entry) : Verdict :=
  let refuse (why : String) : Verdict :=
    { reason := why, opFamily := e.opFamily, provedShape := e.provedShape }
  let n := e.name.toName
  let env := env.setExporting false
  match env.find? n with
  | none => refuse "missing from the environment"
  | some (.thmInfo t) =>
    let declaredIn := (env.getModuleIdxFor? n).bind (env.header.moduleNames[·]?)
    if declaredIn != some e.module.toName then
      refuse s!"declared in module {declaredIn.getD .anonymous}, not in the listed module {e.module}"
    else
      let axs := axiomsOf env #[n]
      let evals := axs.filterMap fun a => (a, ·) <$> ownNativeDecide? env n t.type a
      let allowed (a : Name) := allowedAxioms.contains a || (ownNativeDecide? env n t.type a).isSome
      match axs.toList.filter (!allowed ·) with
      | bad@(_ :: _) => { refuse s!"depends on axioms outside the allowed set: {bad}" with axioms := axs }
      | [] =>
        match decodeClaim env claim claimModules t.type with
        | .error why => { refuse why with axioms := axs }
        | .ok (fam, shape) =>
          if fam != e.opFamily || shape != e.provedShape then
            { refuse s!"the manifest says {e.opFamily} {e.provedShape}, the statement says {fam} {shape}" with axioms := axs }
          else
            { axioms := axs, opFamily := fam, provedShape := shape, evals }
  | some _ => refuse "not a theorem"

unsafe def main (args : List String) : IO UInt32 := do
  let [manifest, outPath, claimArg, packageArg, commitSha, runId, workflowIdentity, llvmleanCommit, llvmSha, airSha] := args
    | IO.eprintln "usage: ProofGate MANIFEST OUT CLAIM PACKAGE COMMIT_SHA RUN_ID WORKFLOW_IDENTITY LLVMLEAN_COMMIT LLVM_SHA256 AIR_MANIFEST_SHA256"
      return 2
  let claim := claimArg.toName
  if claim.isAnonymous then
    IO.eprintln "proof gate: empty claim"
    return 2
  for (v, what) in [(commitSha, "commit_sha"), (runId, "run_id"), (workflowIdentity, "workflow_identity")] do
    if v.isEmpty then
      IO.eprintln s!"proof gate: empty {what}"
      return 2
  let entries ← readManifest manifest
  -- PACKAGE lists every module of the generator's Lean package, one per line.
  let pkg := ((← IO.FS.readFile packageArg).splitOn "\n").filterMap fun l =>
    let l := l.trimAscii.toString
    if l.isEmpty then none else some l.toName
  let modules := entries.foldl (fun acc e => if acc.contains e.module then acc else acc.push e.module) #[]
  let imports := pkg.foldl (fun acc m => if acc.contains m then acc else acc.push m) (modules.map (·.toName))
  initSearchPath (← findSysroot)
  -- A package problem refuses the whole run: no theorem is ok, and the job fails.
  let failRun (problems : Array String) : IO (Option String) := do
    for p in problems do IO.eprintln s!"proof gate: package: {p}"
    if h : 0 < problems.size then
      let more := if problems.size > 1 then s!" (and {problems.size - 1} more)" else ""
      return some s!"the generator package fails the gate's check: {problems[0]}{more}"
    return none
  -- Every module is imported, or every theorem is refused with the import error. Compiling and
  -- running native_decide terms needs the environment extensions, and loading them runs the
  -- modules' `initialize` procedures; so a first import without them, which runs no package code,
  -- must show none.
  let mut env? : Except String (Option Environment) := .ok none
  let mut runProblem : Option String := none
  if !imports.isEmpty then
    try
      let bare ← importModules (imports.map fun m => { module := m }) {}
      runProblem ← failRun (initProblems bare imports)
      if runProblem.isNone then
        enableInitializersExecution
        env? := .ok (some (← importModules (imports.map fun m => { module := m }) {} (loadExts := true)))
    catch err => env? := .error err.toString
  -- Each native_decide axiom is evaluated once, by the package check or by a theorem's verdict.
  let mut evaluated : Std.HashMap Name (Except String Bool) := {}
  match env?, runProblem with
  | .ok (some env), none =>
    let pc := packageCheck env pkg.toArray
    let mut problems := pc.problems
    -- Package code runs only when no attribute or axiom can change what it computes.
    if problems.isEmpty then
      for (a, d) in pc.natives do
        let r ← evaluated.get? a |>.getDM (evalDecide env d)
        evaluated := evaluated.insert a r
        if let some why := evalProblem r then problems := problems.push s!"{a}: {why}"
    runProblem ← failRun problems
  | .error msg, none => if !pkg.isEmpty && modules.isEmpty then runProblem := some s!"module import failed: {msg}"
  | _, _ => pure ()
  let mut records := #[]
  let mut refused := 0
  for e in entries do
    let refuse (why : String) : Verdict := { reason := why, opFamily := e.opFamily, provedShape := e.provedShape }
    let mut v := match env?, runProblem with
      | _, some why => refuse why
      | .error msg, none => refuse s!"module import failed: {msg}"
      | .ok none, none => refuse "missing from the environment"
      | .ok (some env), none => judge env claim (modules.map String.toName) e
    -- The gate evaluates every native_decide term it accepted, and requires true.
    if v.reason.isEmpty then
      if let .ok (some env) := env? then
        for (a, d) in v.evals do
          let r ← evaluated.get? a |>.getDM (evalDecide env d)
          evaluated := evaluated.insert a r
          if let some why := evalProblem r then v := { v with reason := why }
    if !v.reason.isEmpty then refused := refused + 1
    records := records.push <| Json.mkObj [
      ("name", e.name), ("op_family", v.opFamily), ("proved_shape", v.provedShape),
      ("axioms", toJson (v.axioms.map toString)),
      ("verdict", if v.reason.isEmpty then "ok" else "refused"), ("reason", v.reason),
      ("commit_sha", commitSha), ("run_id", runId), ("workflow_identity", workflowIdentity)]
  let doc := Json.mkObj [
    ("schema", "quickproof/proof-gate/v1"),
    ("commit_sha", commitSha), ("run_id", runId), ("workflow_identity", workflowIdentity),
    ("generator", Json.mkObj [("llvmlean_commit", llvmleanCommit), ("llvm_sha256", llvmSha), ("air_manifest_sha256", airSha)]),
    ("records", Json.arr records)]
  IO.FS.writeFile outPath (doc.pretty ++ "\n")
  IO.println s!"proof gate: {entries.size} theorems, {entries.size - refused} ok, {refused} refused"
  if let some why := runProblem then
    IO.eprintln s!"proof gate: FAIL: {why}"
    return 1
  return if refused == 0 then 0 else 1
