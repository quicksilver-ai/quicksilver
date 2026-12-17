import QuicksilverProofs.SchedulerTrace

/-!
Fixture replay checker for the scheduler traces (verdict-ledger row L42).

Reads `fixtures/scheduler-traces/*.tsv` directly from disk, parses every row
strictly, and replays each trace through the formally verified
`QuicksilverProofs.SchedulerTrace.replayTrace`. No trace literal is copied
into Lean, so editing a fixture and the Zig scheduler together cannot leave a
hand-written theorem proving an old literal.

Usage:

  lake env lean --run CheckSchedulerTraces.lean [fixtures_dir]

The default fixtures directory is `fixtures/scheduler-traces`, relative to the
current directory. Exits 0 only if every expected fixture exists, parses, and
replays to its expected outcome, and no unrecognized `.tsv` file is present.
-/

open QuicksilverProofs.SchedulerProtocol
open QuicksilverProofs.SchedulerTrace

namespace CheckSchedulerTraces

/-- Expected replay outcome of a fixture file. -/
inductive Expected where
  | accepted
  | rejected
  deriving DecidableEq, Repr

/-- The fixture set. Every `.tsv` in the fixtures directory must appear here
and be a positive or negative trace. -/
def expectedFixtures : List (String × Expected) :=
  [ ("corrected.tsv", .accepted)
  , ("reset-recovery.tsv", .accepted)
  , ("double-acquire.tsv", .rejected)
  , ("repeated-signal.tsv", .rejected)
  , ("premature-retire.tsv", .rejected)
  , ("poisoned-reuse.tsv", .rejected)
  ]

private def splitLines (text : String) : List String :=
  let parts := text.splitOn "\n"
  if text.endsWith "\n" then
    match parts.getLast? with
    | some "" => parts.dropLast
    | _ => parts
  else
    parts

/-- Strictly parse a fixture file: a leading `#` header comment block followed
by at least one 6-column record `op\tslot\tgen\twait\tsignal\tterminal`. Blank
lines, comments after records, wrong column counts, unknown `op`/`slot`/
`terminal` values and non-integer fields all fail closed. -/
def parseFixture (fileName : String) (text : String) : Except String (List TraceRecord) :=
  if text.isEmpty then
    .error s!"{fileName}: empty fixture file"
  else
    go fileName (splitLines text) 1 false []
where
  go (fileName : String) : List String → Nat → Bool → List TraceRecord → Except String (List TraceRecord)
    | [], _, hasHeader, acc =>
      if !hasHeader then
        .error s!"{fileName}: missing header comment line"
      else if acc.isEmpty then
        .error s!"{fileName}: no trace records"
      else
        .ok acc.reverse
    | line :: rest, lineNo, hasHeader, acc =>
      if line.isEmpty then
        .error s!"{fileName}:{lineNo}: blank line"
      else if line.startsWith "#" then
        if acc.isEmpty then
          go fileName rest (lineNo + 1) true acc
        else
          .error s!"{fileName}:{lineNo}: comment after trace records"
      else
        let fields := line.splitOn "\t"
        if fields.length != 6 then
          .error s!"{fileName}:{lineNo}: expected 6 columns, got {fields.length}"
        else
          match parseRecordFields fields with
          | none => .error s!"{fileName}:{lineNo}: malformed record '{line}'"
          | some record => go fileName rest (lineNo + 1) hasHeader (record :: acc)

/-- Replay one parsed fixture and compare with its expected outcome. -/
private def checkFixture (dir : System.FilePath) (name : String) (expected : Expected) :
    IO (Option String) := do
  let path : System.FilePath := s!"{dir.toString}/{name}"
  if !(← path.pathExists) then
    return some s!"{name}: missing expected fixture file"
  let text ← IO.FS.readFile path
  match parseFixture name text with
  | .error err => return some err
  | .ok records =>
    match replayTrace State.init records, expected with
    | .ok _, .accepted =>
      IO.println s!"ACCEPTED {name} ({records.length} records)"
      return none
    | .ok _, .rejected =>
      return some s!"{name}: expected rejected, but replay accepted ({records.length} records)"
    | .error err, .accepted =>
      return some s!"{name}: expected accepted, but replay rejected at event {err.eventIndex} ({repr err.reason})"
    | .error err, .rejected =>
      IO.println s!"REJECTED {name} ({records.length} records) event={err.eventIndex} reason={repr err.reason}"
      return none

/-- Fail closed on any `.tsv` in the directory that is not in the expected
fixture set. -/
private def extraFixtures (dir : System.FilePath) : IO (List String) := do
  let entries ← dir.readDir
  let mut extra : List String := []
  for entry in entries do
    if entry.fileName.endsWith ".tsv" then
      if !(expectedFixtures.any (fun (n, _) => n == entry.fileName)) then
        extra := extra ++ [entry.fileName]
  return extra

def check (dir : System.FilePath) : IO UInt32 := do
  let mut errors : List String := []
  if !(← dir.pathExists) || !(← dir.isDir) then
    IO.eprintln s!"missing fixtures directory: {dir.toString}"
    return 1
  for (name, fileName) in expectedFixtures do
    match ← checkFixture dir name fileName with
    | none => pure ()
    | some err => errors := errors ++ [err]
  for fileName in ← extraFixtures dir do
    errors := errors ++ [s!"{fileName}: unrecognized .tsv fixture"]
  if !errors.isEmpty then
    for err in errors do
      IO.eprintln s!"ERROR {err}"
    return 1
  IO.println s!"ALL SCHEDULER TRACE FIXTURES VERIFIED ({expectedFixtures.length} files)"
  return 0

end CheckSchedulerTraces

def main (args : List String) : IO UInt32 := do
  match args with
  | [] => CheckSchedulerTraces.check "fixtures/scheduler-traces"
  | [d] => CheckSchedulerTraces.check d
  | _ =>
    IO.eprintln "usage: lake env lean --run CheckSchedulerTraces.lean [fixtures_dir]"
    return 2
