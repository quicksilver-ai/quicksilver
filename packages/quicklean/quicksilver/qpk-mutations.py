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

# Each case is (named theorem, old, new, allowed cascade theorems). A mutation
# counts as killed only when every error lands inside the named theorem or one
# of the theorem names listed explicitly for that case; any other theorem
# failing is an unlisted cascade and fails the gate closed.
CASES = [
    ("untouched_pin", "slot ∈ selectedClosure", "True", ()),
    ("shared_pin", "slot ∉ retainedClosure", "True", ()),
    ("unknown_rejected", "observation == some true", "observation != some false", ("winner_sound",)),
    ("first_wins", "candidate.score ≥ other.score", "candidate.score > other.score", ()),
    ("winner_sound", "if eligible candidate then", "if true then", ()),
    ("offline_plan", "else .refuse", "else .fetch", ("frozen_invalid",)),
    ("frozen_preserves", "⟨decision, disk⟩", "⟨decision, some wanted⟩", ()),
    ("canonical_twice", "ids.mergeSort", "(0 :: ids).mergeSort", ()),
    ("release_exists", "if fits wanted v then some v", "if false then some v", ("highest_compatible",)),
    ("override_last", "if change.applies then change.choice else current", "current", ()),
    ("exact_source", "candidate.repo = wanted.repo", "True", ()),
    ("exact_source", "candidate.tag = wanted.tag", "True", ()),
    ("range_sound", "wanted.lower ≤ version", "True", ()),
    ("range_sound", "version < wanted.upper", "True", ()),
    ("sharing_exact", "left.pin = right.pin", "True", ()),
    ("sharing_exact", "left.version = right.version", "True", ()),

    ("offline_exact", "decide (disk = some wanted)", "true", ("frozen_invalid",)),
    ("offline_exact", "decide (entry.1 ∈ cache)", "true", ()),
    ("patch_revokes", "decide (c.approval = some c.pin)", "true", ("switched",)),
    ("interrupted", "a.durable = true", "True", ("switched",)),
    ("switched", "a.candidate, r.active", "a.candidate, a.candidate", ()),
    ("stale_after_rollback", "⟨r.epoch + 1, r.backup", "⟨0, r.backup", ()),
    ("protected_survive", "r.active :: r.backup ::", "r.active ::", ()),
    ("protected_survive", "(pins ++ leases)", "pins", ()),
    ("frozen_invalid", "decide (disk = some wanted) then .fetch else .refuse", "true then .fetch else .refuse", ()),
    ("highest_compatible", "chosen ≥ v", "True", ()),
    ("override_miss", "else current", "else change.choice", ()),
    ("rejected_keeps_roots", "(reject : allowed bad = false)", "(reject : True)", ()),
]


def normalize_case(case):
    """Return (theorem, old, new, allowed cascades) for a 3- or 4-item case."""
    if len(case) == 3:
        theorem, old, new = case
        cascades = ()
    elif len(case) == 4:
        theorem, old, new, cascades = case
        if not isinstance(cascades, (list, tuple)):
            sys.exit(f"Allowed cascades for {theorem} must be a list of theorem names")
        cascades = tuple(cascades)
    else:
        sys.exit(f"Malformed mutation case: {case!r}")
    return theorem, old, new, cascades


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
    parser.add_argument("--cases", type=Path,
                        help="JSON list of [theorem, old, new] or [theorem, old, new, [cascades]] cases")
    args = parser.parse_args()

    source_path = args.source.resolve() if args.source else HERE / "QuicksilverProofs/Quickpack.lean"
    source = source_path.read_text()
    raw_cases = json.loads(args.cases.read_text()) if args.cases else CASES
    cases = [normalize_case(case) for case in raw_cases]

    if not cases:
        sys.exit("Empty mutation set")
    ranges = run_query(args.lake, source_path)
    for theorem, _, _, cascades in cases:
        if theorem not in ranges:
            sys.exit(f"Mutation case references unknown theorem: {theorem}")
        for cascade in cascades:
            if cascade not in ranges:
                sys.exit(f"Mutation case for {theorem} lists unknown allowed cascade: {cascade}")
            if cascade == theorem:
                sys.exit(f"Mutation case for {theorem} lists itself as an allowed cascade")
    uncovered = sorted(set(ranges) - {theorem for theorem, _, _, _ in cases})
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
        for theorem, old, new, cascades in cases:
            if old not in source:
                sys.exit(f"Missing mutation site: {old}")
            mutated = source.replace(old, new, 1)
            if len(mutated.splitlines()) != len(source.splitlines()):
                sys.exit(f"Mutation changes line numbering: {old}")
            result = check(mutated)
            errors = [int(n) for n in re.findall(r"Mutant\.lean:(\d+):\d+: error", result.stdout)]
            start, end = ranges[theorem]
            allowed = {theorem, *cascades}
            named = [line for line in errors if start <= line <= end]
            disallowed = []
            for line in errors:
                owner = next((name for name, (s, e) in ranges.items()
                              if s <= line <= e), None)
                if owner not in allowed:
                    disallowed.append(f"{line}:{owner or 'stray'}")
            if result.returncode != 1 or not errors or not named or disallowed:
                reason = (f"unlisted cascade {', '.join(disallowed)}" if disallowed
                          else f"lines {start}-{end}")
                sys.exit(f"Expected rejection by {theorem} ({reason}) for {old}\n{result.stdout}")
            print(f"Rejected by {theorem}: {old} -> {new}")


if __name__ == "__main__":
    main()
