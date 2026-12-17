import Lean

/-!
Environment query for `qpk-mutations.py` (verdict-ledger row L16).

The mutation gate derives the theorem inventory and each theorem's declaration
range from Lean's environment, never from source text. Lexical scraping misses
multiline binders, formatting, doc comments and `private`.

Usage:

  lake env lean --run QpkMutationsQuery.lean list [--source <file>]
      Print `DECLARED <name>` for every theorem in the
      `QuicksilverProofs.Quickpack` namespace. Without `--source` the compiled
      `QuicksilverProofs.Quickpack` module is imported; with `--source` the file
      is elaborated as a fresh module.

  lake env lean --run QpkMutationsQuery.lean spans [--source <file>]
      Print `THM <name> <start> <end>` for every such theorem using Lean's own
      declaration ranges (`Lean.findDeclarationRanges?`). Fails if the set is
      empty or any range is missing.
-/

open Lean

private def moduleName : Name := `QuicksilverProofs.Quickpack

/-- Short name of a user-declared theorem in the Quickpack namespace, public or
private; `none` for compiler-generated auxiliary declarations and other names. -/
private def userTheoremName (name : Name) : Option String := Id.run do
  -- `components` are outermost-first. Private declarations are
  -- `_private.<module>.<n>.<fullName>`; drop the private prefix so the user
  -- name is checked like a public one.
  let userComps :=
    match name.components with
    | `_private :: _ :: _ :: rest => rest
    | comps => comps
  let nsComps := moduleName.components
  let rev := userComps.reverse
  match rev with
  | short :: rest =>
    if rest.reverse == nsComps && !short.toString.isEmpty then
      return some short.toString
    return none
  | _ => return none

/-- Every theorem constant in the `QuicksilverProofs.Quickpack` namespace, with
its short name. -/
private def declaredTheorems (env : Environment) : Array (Name × String) := Id.run do
  let mut out : Array (Name × String) := #[]
  for (name, info) in env.constants do
    if !info.isTheorem then continue
    match userTheoremName name with
    | some short => out := out.push (name, short)
    | none => pure ()
  return out

private def rangesOf (env : Environment) (fileName : String) (names : Array Name) :
    IO (Array (Name × Option (Nat × Nat))) := do
  let ctx : Core.Context := { fileName := fileName, fileMap := FileMap.ofString "" }
  let state : Core.State := { env := env }
  let (out, _) ← (do
    let mut acc : Array (Name × Option (Nat × Nat)) := #[]
    for name in names do
      let r ← Lean.findDeclarationRanges? name
      acc := acc.push (name, r.map (fun x => (x.range.pos.line, x.range.endPos.line)))
    pure acc
  : CoreM _).toIO ctx state
  return out

private structure Loaded where
  env : Environment
  fileName : String

private unsafe def load (source? : Option String) : IO Loaded := do
  enableInitializersExecution
  match source? with
  | none =>
    let env ← importModules #[{ module := moduleName }] {}
    return { env := env, fileName := "QuicksilverProofs/Quickpack.lean" }
  | some file =>
    let source ← IO.FS.readFile file
    let some env ← Elab.runFrontend source {} file `QpkMutantProbe 0 none none false #[] #[] false
      | throw (IO.userError s!"failed to elaborate {file}")
    return { env := env, fileName := file }

private unsafe def run (mode : String) (source? : Option String) : IO UInt32 := do
  let loaded ← load source?
  let names := declaredTheorems loaded.env
  match mode with
  | "list" =>
    for (_, short) in names do
      IO.println s!"DECLARED {short}"
    return 0
  | "spans" =>
    if names.isEmpty then
      IO.eprintln "no theorems declared in QuicksilverProofs.Quickpack"
      return 1
    let rs ← rangesOf loaded.env loaded.fileName (names.map (·.1))
    for (name, r?) in rs do
      match r? with
      | some (a, b) =>
        match userTheoremName name with
        | some short => IO.println s!"THM {short} {a} {b}"
        | none => pure ()
      | none =>
        IO.eprintln s!"missing declaration range for {name}"
        return 1
    return 0
  | _ =>
    IO.eprintln "usage: lean --run QpkMutationsQuery.lean list|spans [--source <file>]"
    return 2

unsafe def main (args : List String) : IO UInt32 := do
  match args with
  | [mode] => run mode none
  | [mode, "--source", file] => run mode (some file)
  | _ =>
    IO.eprintln "usage: lean --run QpkMutationsQuery.lean list|spans [--source <file>]"
    return 2
