/-
  The proof gate's theorem check (gate/README.md). Run inside the regenerated build:

    lake env lean --run ProofGate.lean MANIFEST OUT PIN COMMIT_SHA RUN_ID \
      WORKFLOW_IDENTITY LLVMLEAN_COMMIT LLVM_SHA256 AIR_MANIFEST_SHA256

  PIN is llvmlean.pin. Its `claim` lines name the two claim kinds and its `family` line the pair
  table (README, "The label check"). Every declaration in every imported module outside the
  toolchain is checked (README, "The package check"), and a problem fails the run.

  MANIFEST is the generator's theorem manifest (`quickproof/proof-gate-manifest/v2`): one entry
  per theorem with its name and module, and nothing else. The program imports every listed module
  and judges each theorem. A theorem is refused when it is missing from the environment, is not a
  theorem, is declared in another module than the one listed, is not in one kind's form, or
  depends on an axiom outside the allowed set. The axioms come from walking the bodies
  (`axiomsOf`). Its pair_id, op_family, proved_shape and claim_kind come only from its statement
  and its proof, never from the manifest.

  The kernel checked every declaration when the job built the regenerated modules. This program
  does not re-check them: a declaration added with the kernel check off (`debug.skipKernelTC`)
  passes here, and only run.sh's text guard (text-guard.py) and the regeneration exclude it.

  It writes OUT (`quickproof/proof-gate/v2`), one record per theorem, and exits 1 if any theorem
  is refused. A pin or manifest it cannot read (bad schema, a missing or extra field, a name
  listed twice) writes nothing and fails.
-/
import Lean

open Lean

/-- The axioms a `proved` theorem may depend on. -/
def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound, ``Lean.ofReduceBool]

structure Entry where
  name : String
  module : String

def field (j : Json) (key : String) : Except String String :=
  match j.getObjValAs? String key with
  | .ok v => if v.isEmpty then .error s!"empty `{key}`" else .ok v
  | .error _ => .error s!"missing string `{key}`"

def readManifest (path : String) : IO (Array Entry) := do
  let j ← IO.ofExcept (Json.parse (← IO.FS.readFile path))
  let schema ← IO.ofExcept (field j "schema")
  unless schema == "quickproof/proof-gate-manifest/v2" do
    throw (IO.userError s!"manifest schema {schema}")
  let thms ← IO.ofExcept (j.getObjValAs? (Array Json) "theorems")
  let mut out := #[]
  for t in thms do
    let keys := (← IO.ofExcept t.getObj?).toArray.map (·.1)
    if let some k := keys.find? (!["name", "module"].contains ·) then
      throw (IO.userError s!"manifest entry has field `{k}`: an entry gives only name and module")
    let e : Entry := { name := ← IO.ofExcept (field t "name"), module := ← IO.ofExcept (field t "module") }
    if out.any (·.name == e.name) then throw (IO.userError s!"theorem {e.name} is listed twice")
    out := out.push e
  return out

/-- The claim kinds a ledger row can carry. The pin names each one's claim, once. -/
def kindNames : List String := ["all_float_models", "lawful_float_models"]

/-- llvmlean.pin's lines for this program. `kinds`: each kind's claim. `checks`: the check
  functions a native_decide result may evaluate. `family`: the pair table. `defs`: the sha256 of
  each claim's and check's closure (`closureText`), `none` while the pin gives `-`. -/
structure Pin where
  kinds : Array (String × Name)
  checks : Array Name
  family : Name
  defs : Array (Name × Option String)

/-- The keywords of llvmlean.pin's lines: run.sh's four, then this program's four. -/
def pinKeywords : List String :=
  ["repo", "commit", "llvm_sha256", "air_manifest_sha256", "claim", "check", "family", "def"]

/-- Reads the `claim KIND CLAIM`, `check FN`, `family TABLE` and `def NAME SHA256` lines of
  llvmlean.pin. The pin is a closed format: a line is blank, a `#` comment, or starts with one of
  `pinKeywords` (run.sh reads the other four). Every kind of `kindNames` exactly once, at least one
  check, one family line, and exactly one def line for each claim and check, and no other. -/
def readPin (path : String) : IO Pin := do
  let err (msg : String) : IO.Error := IO.userError s!"llvmlean.pin: {msg}"
  let mut kinds := #[]
  let mut checks := #[]
  let mut family := #[]
  let mut defs := #[]
  for line in (← IO.FS.readFile path).splitOn "\n" do
    let name (s : String) : IO Name := do
      let n := s.toName
      if n.isAnonymous || n.toString != s then throw (err s!"malformed name {s}")
      return n
    match (line.splitOn " ").filter (!·.isEmpty) with
    | ["claim", k, c] =>
      unless kindNames.contains k do throw (err s!"unknown claim kind {k}")
      kinds := kinds.push (k, ← name c)
    | ["check", c] => checks := checks.push (← name c)
    | ["family", t] => family := family.push (← name t)
    | ["def", d, h] =>
      unless h == "-" || (h.length == 64 && h.all fun c => c.isDigit || ('a' ≤ c && c ≤ 'f')) do
        throw (err s!"the sha256 of {d} is not 64 lowercase hex digits or -")
      defs := defs.push (← name d, if h == "-" then none else some h)
    | w :: _ =>
      if w.startsWith "#" then pure ()
      else if ["claim", "check", "family", "def"].contains w then throw (err s!"malformed {w} line: {line}")
      else unless pinKeywords.contains w do throw (err s!"unknown keyword {w}")
    | [] => pure ()
  for k in kindNames do
    unless (kinds.filter (·.1 == k)).size == 1 do throw (err s!"needs exactly one claim line for {k}")
  let #[f] := family | throw (err "needs exactly one family line")
  let names := kinds.map (·.2) ++ checks
  if checks.isEmpty then throw (err "needs a check line")
  for n in names ++ defs.map (·.1) do
    unless (names.filter (· == n)).size ≤ 1 && (defs.filter (·.1 == n)).size ≤ 1 do
      throw (err s!"{n} is named twice")
  if let some n := names.find? (fun n => !defs.any (·.1 == n)) then
    throw (err s!"{n} has no def line")
  if let some (n, _) := defs.find? (fun d => !names.contains d.1) then
    throw (err s!"def line for {n}, which is no claim or check")
  return { kinds, checks, family := f, defs }

/-- An expression as text, for a def line's sha256, with binder names and metadata left out, so
  the text changes only when what the expression says changes. -/
partial def exprText : Expr → String
  | .bvar i => s!"#{i}"
  | .fvar f => s!"(fvar {f.name})"
  | .mvar m => s!"(mvar {m.name})"
  | .sort u => s!"(Sort {u})"
  | .const n us => s!"(const {n} {us})"
  | .app f a => s!"({exprText f} {exprText a})"
  | .lam _ t b bi => s!"(fun {bi.toUInt64} {exprText t} {exprText b})"
  | .forallE _ t b bi => s!"(pi {bi.toUInt64} {exprText t} {exprText b})"
  | .letE _ t v b nd => s!"(let {nd} {exprText t} {exprText v} {exprText b})"
  | .lit (.natVal n) => s!"(nat {n})"
  | .lit (.strVal s) => s!"(str {s.quote})"
  | .mdata _ e => exprText e
  | .proj s i e => s!"(proj {s} {i} {exprText e})"

/-- One constant as text: its kind, universe parameters, type, and value where the value is what it
  means (a definition's or opaque's body; not a theorem's proof). Recursors and quotients are
  derived from what they come from, so they add only their kind. -/
def declText (env : Environment) (n : Name) : Option String :=
  match env.find? n with
  | some (.defnInfo d) => some s!"def {d.levelParams} {exprText d.type} {exprText d.value}"
  | some (.opaqueInfo d) => some s!"opaque {d.levelParams} {exprText d.type} {exprText d.value}"
  | some (.thmInfo d) => some s!"theorem {d.levelParams} {exprText d.type}"
  | some (.axiomInfo d) => some s!"axiom {d.levelParams} {exprText d.type}"
  | some (.inductInfo i) => some s!"inductive {i.levelParams} {i.numParams} {i.numIndices} {exprText i.type} {i.ctors}"
  | some (.ctorInfo c) => some s!"ctor {c.levelParams} {exprText c.type}"
  | some (.recInfo _) => some "recursor"
  | some (.quotInfo _) => some "quotient"
  | none => none

/-- `n` and every constant it reaches through types, values and constructors whose module is in
  `pkg` (the package modules: the toolchain pin covers the rest), sorted by name. -/
def closure (env : Environment) (pkg : Array Name) (n : Name) : Array Name := Id.run do
  let inPkg (c : Name) : Bool := match env.getModuleIdxFor? c with
    | some i => (env.header.moduleNames[i]?).any pkg.contains
    | none => true
  let mut seen : NameSet := {}
  let mut todo := #[n]
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c || (c != n && !inPkg c) then continue
    seen := seen.insert c
    todo := todo ++ match env.find? c with
      | some (.defnInfo v) => v.type.getUsedConstants ++ v.value.getUsedConstants
      | some (.opaqueInfo v) => v.type.getUsedConstants ++ v.value.getUsedConstants
      | some (.thmInfo v) => v.type.getUsedConstants
      | some (.axiomInfo v) => v.type.getUsedConstants
      | some (.inductInfo v) => v.type.getUsedConstants ++ v.ctors.toArray
      | some (.ctorInfo v) => v.type.getUsedConstants.push v.induct
      | _ => #[]
  return seen.toArray.qsort Name.lt

/-- The text a def line's sha256 is of: every constant of `n`'s closure, by name, as `declText`.
  So a change to anything a claim or a check means in the package, a named law or a helper
  included, changes its def line. -/
def closureText (env : Environment) (pkg : Array Name) (n : Name) : Option String := do
  let _ ← declText env n
  return "\n".intercalate ((closure env pkg n).toList.map fun c => s!"{c} {(declText env c).getD ""}")

/-- The sha256 of `s`, by `shasum -a 256` (run.sh uses it for the AIR manifest's). -/
def sha256 (s : String) : IO String := do
  let child ← IO.Process.spawn { cmd := "shasum", args := #["-a", "256"], stdin := .piped, stdout := .piped }
  child.stdin.putStr s
  let (_, child) ← child.takeStdin
  let out ← child.stdout.readToEnd
  unless (← child.wait) == 0 do throw (IO.userError "shasum failed")
  return (out.splitOn " ").headD ""

/-- The claims and checks whose closure sha256 is not the pinned one: a change to a claim, a check
  or the law set changes the pin, or the run fails. -/
def defProblems (env : Environment) (pkg : Array Name) (pin : Pin) : IO (Array String) := do
  let mut out := #[]
  for (n, want) in pin.defs do
    match closureText env pkg n, want with
    | none, _ => out := out.push s!"pinned definition {n} is missing"
    | some _, none => out := out.push s!"pinned definition {n} has no sha256 in llvmlean.pin (def {n} -)"
    | some t, some h =>
      let got ← sha256 t
      if got != h then out := out.push s!"pinned definition {n} has sha256 {got}, llvmlean.pin gives {h}"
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

/-- Whether `a` is theorem `thm`'s own native_decide axiom: of native_decide's form, named for
  `thm`, so a theorem cannot use another theorem's evaluation, and with `P` exactly
  `@Eq Bool (c args) true` for a pinned check function `c`. The kernel checked that the theorem
  derives its statement from it, and the gate checks it evaluates to true. -/
def ownNativeCheck (env : Environment) (checks : Array Name) (thm : Name) (a : Name) : Bool :=
  match nativeDecide? env a with
  | some (t, p, _) =>
    t == thm && match p.getAppFnArgs with
      | (``Eq, #[.const ``Bool [], c, .const ``Bool.true []]) =>
        match c.getAppFn with
        | .const f [] => checks.contains f
        | _ => false
      | _ => false
  | none => false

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

/-- The imported modules that are not the toolchain's: every module of `env`'s header (Lean's own
  list of what the import loaded) whose .olean, as the search path resolves it, is not in a folder
  of the toolchain's lib/lean. No other list exists, so no module the theorems import can be left
  out. -/
def packageModules (env : Environment) : IO (Array Name) := do
  let lib := (← realPathNormalized (← getLibDir (← findSysroot))).toString
  env.header.moduleNames.filterM fun m => do
    let dir := (← realPathNormalized ((← findOLean m).parent.getD ".")).toString
    return dir != lib && !dir.startsWith (lib ++ "/")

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

/-- The check of the package modules `pkg` (`packageModules`: every imported module outside the
  toolchain, not only the theorem modules). `@[csimp]` (global or scoped), `@[implemented_by]` and `@[extern]` can
  change what compiled evaluation computes, native_decide's and the gate's own, so none is allowed
  today. A local `@[csimp]` leaves no entry in the .olean, and can only be unsound through an
  axiom: so every axiom the package reaches must be in `allowedAxioms` or have native_decide's form,
  and the gate evaluates every one of the latter. -/
def packageCheck (env : Environment) (pkg : Array Name) : PackageCheck := Id.run do
  let env := env.setExporting false
  let mut out := #[]
  let decls := pkg.flatMap fun m =>
    ((env.getModuleIdx? m).bind (env.header.moduleData[·]?)).elim #[] (·.constNames)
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

/-- Whether `s` can be a pair_id or an op family: [A-Za-z0-9_] only, starting with a letter. -/
def isLabel (s : String) : Bool :=
  match s.toList with
  | c :: cs => c.isAlpha && cs.all (fun c => c.isAlphanum || c == '_')
  | [] => false

/-- The module `n` is declared in. -/
def declaredIn (env : Environment) (n : Name) : Option Name :=
  (env.getModuleIdxFor? n).bind (env.header.moduleNames[·]?)

/-- The pair table: the pair type, and each pair constructor's op family. -/
structure Table where
  pairType : Name
  family : NameMap String

/-- Reads the pin's pair table with no reduction: a definition outside the theorem modules, of type
  `List (P × String)`, whose value is a list literal of `(constructor, "op family")`. Every
  constructor of the inductive `P` appears exactly once, and every op family is a label. -/
def decodeTable (env : Environment) (table : Name) (thmModules : Array Name) : Except String Table := do
  let some (.defnInfo d) := env.find? table | throw s!"the pair table {table} is not a definition"
  if (declaredIn env table).any thmModules.contains then
    throw s!"the pair table {table} is declared in a theorem module"
  let notType := s!"the pair table {table} is not of type List (P × String)"
  let (``List, #[elemTy]) := d.type.getAppFnArgs | throw notType
  let (``Prod, #[.const p [], .const ``String []]) := elemTy.getAppFnArgs | throw notType
  let some (.inductInfo ind) := env.find? p | throw notType
  unless ind.numParams == 0 && ind.numIndices == 0 && ind.ctors.all (fun c =>
      match env.find? c with | some (.ctorInfo ci) => ci.numFields == 0 | _ => false) do
    throw s!"the pair table {table}: {p} is not an enumeration (field-less constructors only)"
  let mut family : NameMap String := {}
  let mut rest := d.value
  repeat
    match rest.getAppFnArgs with
    | (``List.nil, #[t]) =>
      unless t == elemTy do throw s!"the pair table {table} is not a list literal"
      break
    | (``List.cons, #[t, entry, tl]) =>
      unless t == elemTy do throw s!"the pair table {table} is not a list literal"
      let (``Prod.mk, #[_, _, .const c [], .lit (.strVal fam)]) := entry.getAppFnArgs
        | throw s!"the pair table {table} has an entry that is not a literal (constructor, \"op family\")"
      unless ind.ctors.contains c do throw s!"the pair table {table}: {c} is not a constructor of {p}"
      if family.contains c then throw s!"the pair table {table} lists {c} twice"
      unless isLabel fam do throw s!"the pair table {table}: the op family \"{fam}\" of {c} is not a label"
      family := family.insert c fam
      rest := tl
    | _ => throw s!"the pair table {table} is not a list literal"
  if let some c := ind.ctors.find? (!family.contains ·) then
    throw s!"the pair table {table} does not list {c}"
  return { pairType := p, family }

/-- What a theorem's statement says: the record's labels. -/
structure Labels where
  pairId : String
  opFamily : String
  provedShape : String
  kind : String

/-- Reads a statement `claim pair shape` with no reduction. `claim` is one kind's claim, which
  gives the claim kind: a definition outside the theorem modules, taking the table's pair type and
  a structure. `pair` is a field-less constructor of the pair type; the pair_id is its last name
  component, which must be a label, and the op family is the table's. `shape` is the structure's
  constructor applied to a Nat literal for every field; the proved shape is `field=value` joined
  by `,` in field order. -/
def decodeStatement (env : Environment) (pin : Pin) (table : Table) (thmModules : Array Name)
    (stmt : Expr) : Except String Labels := do
  let bad (why : String) : String := s!"statement is not in claim form: {why}"
  let .const head _ := stmt.getAppFn | throw (bad "its head is not a constant")
  let some (kind, _) := pin.kinds.find? (·.2 == head) | throw (bad s!"{head} is no kind's claim")
  let some (.defnInfo ci) := env.find? head | throw (bad s!"{head} is not a definition")
  if (declaredIn env head).any thmModules.contains then
    throw (bad s!"{head} is declared in a theorem module")
  let .forallE _ (.const pairInd []) (.forallE _ (.const shapeInd []) _ _) _ := ci.type
    | throw (bad s!"{head} does not take an inductive and a structure")
  unless pairInd == table.pairType do throw (bad s!"{head} does not take the pair type {table.pairType}")
  let #[pair, shape] := stmt.getAppArgs | throw (bad "not exactly 2 arguments")
  let .const pairCtor [] := pair | throw (bad "the pair is not a constructor")
  let some (.ctorInfo pc) := env.find? pairCtor | throw (bad "the pair is not a constructor")
  unless pc.induct == pairInd && pc.numParams == 0 && pc.numFields == 0 do
    throw (bad "the pair is not a field-less constructor of the pair type")
  let .str _ pairId := pairCtor | throw (bad "the pair constructor has no name")
  unless isLabel pairId do
    throw (bad s!"the pair_id {pairId} is not [A-Za-z0-9_] starting with a letter")
  let some opFamily := table.family.find? pairCtor | throw (bad s!"{pairCtor} is not in the pair table")
  let (shapeCtor, vals) := shape.getAppFnArgs
  let some (.ctorInfo sc) := env.find? shapeCtor | throw (bad "the shape is not a constructor")
  let some info := getStructureInfo? env shapeInd | throw (bad "the shape type is not a structure")
  unless sc.induct == shapeInd && sc.numParams == 0 && vals.size == info.fieldNames.size do
    throw (bad "the shape is not the shape structure's constructor with every field")
  let mut fields := #[]
  let mut ty := sc.type
  for f in info.fieldNames, v in vals do
    let .forallE _ (.const ``Nat []) rest _ := ty | throw (bad s!"shape field {f} is not a Nat")
    ty := rest
    let some n := natLit? v | throw (bad s!"shape field {f} is not a Nat literal")
    fields := fields.push s!"{f}={n}"
  return { pairId, opFamily, provedShape := ",".intercalate fields.toList, kind }

structure Verdict where
  axioms : Array Name := #[]
  reason : String := ""
  labels : Option Labels := none

/-- The verdict on one theorem. `reason` is empty when it is ok; then `labels` holds what its
  statement says. `evaluated` holds the native_decide axioms the package check evaluated to
  `true`: a theorem's own one, of a pinned check, is allowed only if it is there. -/
def judge (env : Environment) (pin : Pin) (table : Table) (thmModules : Array Name)
    (evaluated : NameSet) (e : Entry) : Verdict :=
  let n := e.name.toName
  let env := env.setExporting false
  match env.find? n with
  | none => { reason := "missing from the environment" }
  | some (.thmInfo t) =>
    let mod := declaredIn env n
    if mod != some e.module.toName then
      { reason := s!"declared in module {mod.getD .anonymous}, not in the listed module {e.module}" }
    else
      let axs := axiomsOf env #[n]
      let checked := do
        let labels ← decodeStatement env pin table thmModules t.type
        let allowed (a : Name) := allowedAxioms.contains a ||
          (evaluated.contains a && ownNativeCheck env pin.checks n a)
        match axs.toList.filter (!allowed ·) with
        | bad@(_ :: _) => throw s!"depends on axioms outside the allowed set: {bad}"
        | [] => pure labels
      match checked with
      | .error why => { reason := why, axioms := axs }
      | .ok labels => { axioms := axs, labels := some labels }
  | some _ => { reason := "not a theorem" }

/-- `--hashes PIN MODULE...`: prints the `def` lines of PIN with the sha256 of each definition in
  MODULE's import (no package code runs), for a pin bump. -/
def printHashes (pinPath : String) (modules : List String) : IO UInt32 := do
  let pin ← readPin pinPath
  initSearchPath (← findSysroot)
  let env ← importModules (modules.map ({ module := ·.toName : Import })).toArray {}
  let pkg ← packageModules env
  let env := env.setExporting false
  for (n, _) in pin.defs do
    match closureText env pkg n with
    | some t => IO.println s!"def {n} {← sha256 t}"
    | none => IO.println s!"def {n} -"
  return 0

/-- `--shapes PIN MANIFEST LLVMLEAN_COMMIT`: prints the labels every theorem of MANIFEST states, as
  `quickproof/proved-shapes/v1`, decoded the way the gate decodes them (`decodeStatement`), in
  manifest order (no package code runs). The vendored copy the GPU precision probe reads is this
  output at a pin's commit; a statement the gate would refuse fails the command. -/
def printShapes (pinPath manifest llvmleanCommit : String) : IO UInt32 := do
  let pin ← readPin pinPath
  let entries ← readManifest manifest
  let thmModules := entries.foldl (fun acc e => if acc.contains e.module.toName then acc else acc.push e.module.toName) #[]
  initSearchPath (← findSysroot)
  let env := (← importModules (thmModules.map ({ module := · : Import })) {}).setExporting false
  let table ← IO.ofExcept (decodeTable env pin.family thmModules)
  let mut shapes := #[]
  for e in entries do
    let some (.thmInfo t) := env.find? e.name.toName | throw (IO.userError s!"{e.name} is not a theorem")
    let l ← IO.ofExcept (decodeStatement env pin table thmModules t.type)
    shapes := shapes.push <| Json.mkObj [("name", e.name), ("pair_id", l.pairId),
      ("op_family", l.opFamily), ("proved_shape", l.provedShape), ("claim_kind", l.kind)]
  IO.println (Json.mkObj [("schema", "quickproof/proved-shapes/v1"),
    ("llvmlean_commit", llvmleanCommit), ("shapes", Json.arr shapes)]).pretty
  return 0

unsafe def main (args : List String) : IO UInt32 := do
  if let "--hashes" :: pinPath :: modules := args then return ← printHashes pinPath modules
  if let ["--shapes", pinPath, manifest, llvmleanCommit] := args then
    return ← printShapes pinPath manifest llvmleanCommit
  let [manifest, outPath, pinPath, commitSha, runId, workflowIdentity, llvmleanCommit, llvmSha, airSha] := args
    | IO.eprintln "usage: ProofGate MANIFEST OUT PIN COMMIT_SHA RUN_ID WORKFLOW_IDENTITY LLVMLEAN_COMMIT LLVM_SHA256 AIR_MANIFEST_SHA256"
      return 2
  for (v, what) in [(commitSha, "commit_sha"), (runId, "run_id"), (workflowIdentity, "workflow_identity")] do
    if v.isEmpty then
      IO.eprintln s!"proof gate: empty {what}"
      return 2
  let pin ← try readPin pinPath catch err =>
    IO.eprintln s!"proof gate: {err}"
    return 2
  let entries ← readManifest manifest
  let modules := entries.foldl (fun acc e => if acc.contains e.module then acc else acc.push e.module) #[]
  let thmModules := modules.map String.toName
  let imports := thmModules.map ({ module := · : Import })
  initSearchPath (← findSysroot)
  -- A package problem refuses the whole run: no theorem is ok, and the job fails.
  let failRun (problems : Array String) : IO (Option String) := do
    for p in problems do IO.eprintln s!"proof gate: package: {p}"
    if h : 0 < problems.size then
      let more := if problems.size > 1 then s!" (and {problems.size - 1} more)" else ""
      return some s!"the generator package fails the gate's check: {problems[0]}{more}"
    return none
  -- Every theorem module is imported, or every theorem is refused with the import error. The
  -- package modules are the import's own header (`packageModules`). Compiling and running
  -- native_decide terms needs the environment extensions, and loading them runs the modules'
  -- `initialize` procedures; so a first import without them, which runs no package code, must
  -- show none.
  let mut env? : Except String (Option Environment) := .ok none
  let mut runProblem : Option String := none
  let mut pkg := #[]
  if !imports.isEmpty then
    try
      let bare ← importModules imports {}
      pkg ← packageModules bare
      IO.println s!"proof gate: {pkg.size} package modules in the import"
      runProblem ← failRun (initProblems bare pkg)
      if runProblem.isNone then
        enableInitializersExecution
        env? := .ok (some (← importModules imports {} (loadExts := true)))
    catch err => env? := .error err.toString
  -- The native_decide axioms the package reaches that evaluate to true.
  let mut evaluated : NameSet := {}
  let mut table : Table := { pairType := .anonymous, family := {} }
  if let (.ok (some env), none) := (env?, runProblem) then
    let pc := packageCheck env pkg
    let mut problems := pc.problems ++ (← defProblems (env.setExporting false) pkg pin)
    match decodeTable (env.setExporting false) pin.family thmModules with
    | .ok t => table := t
    | .error msg => problems := problems.push msg
    -- Package code runs only when no attribute or axiom can change what it computes.
    if problems.isEmpty then
      for (a, d) in pc.natives do
        match ← evalDecide env d with
        | .ok true => evaluated := evaluated.insert a
        | .ok false => problems := problems.push s!"{a}: a native_decide axiom's statement evaluates to false"
        | .error msg => problems := problems.push s!"{a}: could not evaluate a native_decide axiom's statement: {msg}"
    runProblem ← failRun problems
  let mut records := #[]
  let mut refused := 0
  for e in entries do
    let v : Verdict := match env?, runProblem with
      | _, some why => { reason := why }
      | .error msg, none => { reason := s!"module import failed: {msg}" }
      | .ok none, none => { reason := "missing from the environment" }
      | .ok (some env), none => judge env pin table thmModules evaluated e
    if !v.reason.isEmpty then refused := refused + 1
    let label (f : Labels → String) : Json := (v.labels.map f).getD ""
    records := records.push <| Json.mkObj [
      ("name", e.name), ("pair_id", label (·.pairId)), ("op_family", label (·.opFamily)),
      ("proved_shape", label (·.provedShape)), ("claim_kind", label (·.kind)),
      ("axioms", toJson (v.axioms.map toString)),
      ("verdict", if v.reason.isEmpty then "ok" else "refused"), ("reason", v.reason),
      ("commit_sha", commitSha), ("run_id", runId), ("workflow_identity", workflowIdentity)]
  let doc := Json.mkObj [
    ("schema", "quickproof/proof-gate/v2"),
    ("commit_sha", commitSha), ("run_id", runId), ("workflow_identity", workflowIdentity),
    ("generator", Json.mkObj [("llvmlean_commit", llvmleanCommit), ("llvm_sha256", llvmSha), ("air_manifest_sha256", airSha)]),
    ("records", Json.arr records)]
  IO.FS.writeFile outPath (doc.pretty ++ "\n")
  IO.println s!"proof gate: {entries.size} theorems, {entries.size - refused} ok, {refused} refused"
  if let some why := runProblem then
    IO.eprintln s!"proof gate: FAIL: {why}"
    return 1
  return if refused == 0 then 0 else 1
