"""Require each weakened policy to fail in its named theorem, after a green baseline."""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUERY = HERE / "QpkMutationsQuery.lean"

CASES = [
    ("untouched_pin", "slot ∈ selectedClosure", "True"),
    ("shared_pin", "slot ∉ retainedClosure", "True"),
    ("unknown_rejected", "observation == some true", "observation != some false"),
    ("first_wins", "candidate.score ≥ other.score", "candidate.score > other.score"),
    ("winner_sound", "if eligible candidate then", "if true then"),
    ("offline_plan", "else .refuse", "else .fetch"),
    ("frozen_preserves", "⟨decision, disk⟩", "⟨decision, some wanted⟩"),
    ("canonical_twice", "ids.mergeSort", "(0 :: ids).mergeSort"),
    ("release_exists", "if fits wanted v then some v", "if false then some v"),
    ("override_last", "if change.applies then change.choice else current", "current"),
    ("exact_source", "candidate.repo = wanted.repo", "True"),
    ("exact_source", "candidate.tag = wanted.tag", "True"),
    ("range_sound", "wanted.lower ≤ version", "True"),
    ("range_sound", "version < wanted.upper", "True"),
    ("sharing_exact", "left.pin = right.pin", "True"),
    ("sharing_exact", "left.version = right.version", "True"),

    ("offline_exact", "decide (disk = some wanted)", "true"),
    ("offline_exact", "decide (entry.1 ∈ cache)", "true"),
    ("patch_revokes", "decide (c.approval = some c.pin)", "true"),
    ("interrupted", "a.durable = true", "True"),
    ("switched", "a.candidate, r.active", "a.candidate, a.candidate"),
    ("stale_after_rollback", "⟨r.epoch + 1, r.backup", "⟨0, r.backup"),
    ("protected_survive", "r.active :: r.backup ::", "r.active ::"),
    ("protected_survive", "(pins ++ leases)", "pins"),
    ("frozen_invalid", "decide (disk = some wanted) then .fetch else .refuse", "true then .fetch else .refuse"),
    ("highest_compatible", "chosen ≥ v", "True"),
    ("override_miss", "else current", "else change.choice"),
    ("rejected_keeps_roots", "(reject : allowed bad = false)", "(reject : True)"),
]


def run_query(lake, source):
    """Return {theorem: (start_line, end_line)} from the Lean environment."""
    result = subprocess.run(
        [lake, "env", "lean", "--run", str(QUERY), "spans", "--source", str(source)],
        cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if result.returncode:
        sys.exit(result.stdout)
    ranges = {}
    for line in result.stdout.splitlines():
        m = re.match(r"^THM (\S+) (\d+) (\d+)$", line)
        if m:
            ranges[m[1]] = (int(m[2]), int(m[3]))
    if not ranges:
        sys.exit("No theorems reported by the Lean environment query")
    return ranges


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lake", help="path to the lake binary")
    parser.add_argument("--source", type=Path,
                        help="elaborate this file instead of importing the compiled Quickpack module")
    parser.add_argument("--cases", type=Path, help="JSON list of [theorem, old, new] cases")
    args = parser.parse_args()

    source_path = args.source.resolve() if args.source else HERE / "QuicksilverProofs/Quickpack.lean"
    source = source_path.read_text()
    cases = [tuple(case) for case in json.loads(args.cases.read_text())] if args.cases else CASES

    if not cases:
        sys.exit("Empty mutation set")
    ranges = run_query(args.lake, source_path)
    for theorem, _, _ in cases:
        if theorem not in ranges:
            sys.exit(f"Mutation case references unknown theorem: {theorem}")
    uncovered = sorted(set(ranges) - {theorem for theorem, _, _ in cases})
    if uncovered:
        sys.exit(f"Uncovered theorem: {', '.join(uncovered)}")

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "Mutant.lean"

        def check(code):
            path.write_text(code)
            return subprocess.run([args.lake, "env", "lean", str(path)],
                                  cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        baseline = check(source)
        if baseline.returncode:
            sys.exit(baseline.stdout)
        for theorem, old, new in cases:
            if old not in source:
                sys.exit(f"Missing mutation site: {old}")
            mutated = source.replace(old, new, 1)
            if len(mutated.splitlines()) != len(source.splitlines()):
                sys.exit(f"Mutation changes line numbering: {old}")
            result = check(mutated)
            errors = [int(n) for n in re.findall(r"Mutant\.lean:(\d+):\d+: error", result.stdout)]
            start, end = ranges[theorem]
            named = [line for line in errors if start <= line <= end]
            # Every error must sit inside a declared theorem's range, and the
            # named theorem must be among the rejected theorems. Mutations to
            # shared definitions cascade into dependent theorems too, so
            # errors outside the named theorem are allowed there, never stray.
            stray = [line for line in errors
                     if not any(s <= line <= e for s, e in ranges.values())]
            if result.returncode != 1 or not errors or not named or stray:
                sys.exit(f"Expected rejection by {theorem} (lines {start}-{end}) for {old}\n{result.stdout}")
            print(f"Rejected by {theorem}: {old} -> {new}")


if __name__ == "__main__":
    main()
