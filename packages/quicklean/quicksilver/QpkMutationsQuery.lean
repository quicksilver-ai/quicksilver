import Lean

/-!
Environment query for `qpk-mutations.py` (verdict-ledger row L16).

The mutation gate derives the theorem inventory and each theorem's declaration
range from Lean's environment, never from source text. Lexical scraping misses
multiline binders, nested namespaces, dotted names, formatting, doc comments
and `private`.

Usage:

  lake env lean --run QpkMutationsQuery.lean list [--source <file>]
      Print `DECLARED <name>` for every theorem declared by
      `QuicksilverProofs.Quickpack` (or, with `--source`, by the elaborated
      file's module). A name is relative to the module namespace.

  lake env lean --run QpkMutationsQuery.lean spans [--source <file>]
      Print `THM <name> <start> <end>` for every such theorem using Lean's own
      declaration ranges (`Lean.findDeclarationRanges?`). Fails if the set is
      empty or any range is missing.
-/

open Lean

private def moduleName : Name := `QuicksilverProofs.Quickpack

private def namespacePrefix : Name := `QuicksilverProofs.Quickpack

/-- Drop the leading `_private.<module>.<n>.` prefix from a private name. -/
private def userComponents (comps : List Name) : List Name :=
  match comps with
  | `_private :: _ :: _ :: rest => rest
  | _ => comps

/-- Name relative to the module namespace (e.g. `Inner.inner_hidden`,
`Deep.dotted_hidden`, `untouched_pin`), or the full name when the declaration
was made outside the module namespace. -/
private def relativeName (name : Name) : String :=
  let comps := userComponents name.components
  let ns := namespacePrefix.components
  if ns.length <= comps.length && comps.take ns.length == ns then
    let tail := comps.drop ns.length
    if tail.isEmpty then
      String.intercalate "." (comps.map Name.toString)
    else
      String.intercalate "." (tail.map Name.toString)
  else
    String.intercalate "." (comps.map Name.toString)

private structure Theorem where
  name : Name
  short : String
  startLine : Nat
  endLine : Nat

/-- Every user-declared theorem whose declaring module is `moduleName`
(`QpkMutantProbe` with `--source`), with its declaration range. Selection is by
declaring module (`getModuleIdxFor?`), never by namespace depth, so theorems in
nested namespaces and under dotted names are included. Compiler-generated
auxiliary theorems (equations, proof guts, `sizeOf_spec`, ...) carry no
declaration range and are not user declarations. -/
private unsafe def loadTheorems (source? : Option String) : IO (Array Theorem) := do
  enableInitializersExecution
  let loaded ← match source? with
    | none =>
      let env ← importModules #[{ module := moduleName }] {}
      pure (env, "QuicksilverProofs/Quickpack.lean", false)
    | some file =>
      let source ← IO.FS.readFile file
      let some env ← Elab.runFrontend source {} file `QpkMutantProbe 0 none none false #[] #[] false
        | throw (IO.userError s!"failed to elaborate {file}")
      pure (env, file, true)
  let (env, fileName, sourceMode) := loaded
  let owner : Option ModuleIdx := if sourceMode then none else
    env.header.moduleNames.findIdx? (· == moduleName)
  let ctx : Core.Context := { fileName := fileName, fileMap := FileMap.ofString "" }
  let state : Core.State := { env := env }
  let (out, _) ← (do
    let mut acc : Array Theorem := #[]
    for (name, info) in env.constants do
      if !info.isTheorem then continue
      if env.getModuleIdxFor? name != owner then continue
      let some r ← Lean.findDeclarationRanges? name | continue
      acc := acc.push {
        name := name
        short := relativeName name
        startLine := r.range.pos.line
        endLine := r.range.endPos.line
      }
    pure acc
  : CoreM _).toIO ctx state
  return out

unsafe def main (args : List String) : IO UInt32 := do
  let parsed : Option (String × Option String) := match args with
    | [mode] => some (mode, none)
    | [mode, "--source", file] => some (mode, some file)
    | _ => none
  let some (mode, source?) := parsed
    | do
      IO.eprintln "usage: lean --run QpkMutationsQuery.lean list|spans [--source <file>]"
      return 2
  if mode != "list" && mode != "spans" then
    IO.eprintln "usage: lean --run QpkMutationsQuery.lean list|spans [--source <file>]"
    return 2
  let theorems ← loadTheorems source?
  match mode with
  | "list" =>
    for t in theorems do
      IO.println s!"DECLARED {t.short}"
    return 0
  | _ =>
    if theorems.isEmpty then
      IO.eprintln "no theorems declared by the module"
      return 1
    for t in theorems do
      IO.println s!"THM {t.short} {t.startLine} {t.endLine}"
    return 0
