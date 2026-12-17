r"""Regression tests for qpk-mutations.py (verdict-ledger row L16).

Each scenario must fail closed:
  1. A theorem with multiline binders and a `private` theorem (uncovered) fail
     the gate. The old regex-based scraping (`^theorem (\S+) `) missed both
     when binders were on the next line or the declaration was private, and
     passed.
  2. An empty mutation set fails.
  3. A mutation whose error lands outside the named theorem fails.
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "qpk-mutations.py"
SOURCE = HERE / "QuicksilverProofs/Quickpack.lean"

spec = importlib.util.spec_from_file_location("qpk_mutations", SCRIPT)
qpk_mutations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qpk_mutations)


def run(lake, source, cases):
    with tempfile.TemporaryDirectory() as directory:
        cases_path = Path(directory) / "cases.json"
        cases_path.write_text(json.dumps(cases))
        return subprocess.run(
            [sys.executable, str(SCRIPT), lake, "--source", str(source), "--cases", str(cases_path)],
            cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )


def expect_failure(result, needle, label):
    if result.returncode == 0:
        sys.exit(f"{label}: expected failure, got success:\n{result.stdout}")
    if needle not in result.stdout:
        sys.exit(f"{label}: expected {needle!r} in output:\n{result.stdout}")
    print(f"OK {label}")


def main():
    lake = sys.argv[1] if len(sys.argv) > 1 else shutil.which("lake")
    if not lake:
        sys.exit("lake not found on PATH")

    cases = qpk_mutations.CASES

    # 1. Multiline-binder theorem added to a copy of Quickpack.lean must be
    #    reported as uncovered.
    with tempfile.TemporaryDirectory() as directory:
        copy = Path(directory) / "QuickpackWithMultiline.lean"
        text = SOURCE.read_text()
        marker = "end QuicksilverProofs.Quickpack"
        if marker not in text:
            sys.exit("Quickpack.lean end marker not found")
        copy.write_text(text.replace(
            marker,
            "theorem new_policy\n  (x : Nat) : x = x := rfl\n\n"
            "private theorem hidden_policy (x : Nat) : x = x := rfl\n\n" + marker,
            1,
        ))
        result = run(lake, copy, cases)
        expect_failure(
            result,
            "Uncovered theorem: hidden_policy, new_policy",
            "multiline-binder and private theorems uncovered",
        )

    # 2. An empty mutation set fails before touching Lean.
    result = run(lake, SOURCE, [])
    expect_failure(result, "Empty mutation set", "empty mutation set")

    # 3. A mutation whose error lands in a different theorem than the one named
    #    must be rejected, even when coverage is complete.
    with tempfile.TemporaryDirectory() as directory:
        synthetic = Path(directory) / "Synthetic.lean"
        synthetic.write_text(
            "import Std\n\n"
            "namespace QuicksilverProofs.Quickpack\n\n"
            "theorem alpha (x : Nat) : x = x := by rfl\n\n"
            "theorem beta (x y : Nat) : x + y = y + x := by omega\n\n"
            "end QuicksilverProofs.Quickpack\n"
        )
        # The `alpha` case mutates `beta`'s statement, so any error lands in
        # `beta`, outside `alpha`'s declaration range.
        wrong = [
            ("alpha", "x + y = y + x", "x + y = y + x + 1"),
            ("beta", ":= by omega", ":= by rfl"),
        ]
        result = run(lake, synthetic, wrong)
        expect_failure(result, "Expected rejection by alpha", "error outside named theorem")


if __name__ == "__main__":
    main()
