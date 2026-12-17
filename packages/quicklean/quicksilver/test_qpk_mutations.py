r"""Regression tests for qpk-mutations.py (verdict-ledger row L16).

Each scenario must fail closed:
  1. A theorem with multiline binders, a `private` theorem, a theorem in a
     nested namespace and a dotted theorem name, all uncovered, fail the gate.
     The old regex scraping (`^theorem (\S+) `) missed the multiline-binder
     and private theorems and passed the copy.
  2. An empty mutation set fails.
  3. A mutation whose error lands outside the named theorem fails.
  4. A cascade into another theorem passes only when that theorem is listed in
     the case's allowed cascade list; an unlisted cascade fails closed, and an
     allowed list naming an unknown theorem fails closed.
"""
import importlib.util
import json
import re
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

    # 1. Multiline binders, a `private` theorem, a nested namespace and a
    #    dotted name. All must be reported as uncovered.
    with tempfile.TemporaryDirectory() as directory:
        copy = Path(directory) / "QuickpackWithExtra.lean"
        text = SOURCE.read_text()
        marker = "end QuicksilverProofs.Quickpack"
        if marker not in text:
            sys.exit("Quickpack.lean end marker not found")
        extra = (
            "theorem new_policy\n  (x : Nat) : x = x := rfl\n\n"
            "private theorem hidden_policy (x : Nat) : x = x := rfl\n\n"
            "namespace Inner\n\ntheorem inner_hidden (x : Nat) : x = x := rfl\n\nend Inner\n\n"
            "theorem Deep.dotted_hidden (x : Nat) : x = x := rfl\n\n"
        )
        copy.write_text(text.replace(marker, extra + marker, 1))

        # The old regex inventory missed the multiline-binder and private
        # theorems; this is why the old gate passed this copy.
        old_declared = set(re.findall(r"^theorem (\S+) ", copy.read_text(), re.M))
        for missed in ("new_policy", "hidden_policy"):
            if missed in old_declared:
                sys.exit(f"old regex unexpectedly matched {missed}")

        result = run(lake, copy, cases)
        expect_failure(
            result,
            "Uncovered theorem: Deep.dotted_hidden, Inner.inner_hidden, hidden_policy, new_policy",
            "multiline, private, nested-namespace and dotted theorems uncovered",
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

    # 4. A mutation to a shared definition breaks both dependent theorems. It
    #    passes only when the other theorem is listed as an allowed cascade for
    #    that case; unlisted, it fails closed.
    with tempfile.TemporaryDirectory() as directory:
        cascade = Path(directory) / "Cascade.lean"
        cascade.write_text(
            "import Std\n\n"
            "namespace QuicksilverProofs.Quickpack\n\n"
            "def shared (x : Nat) : Bool := decide (x = 0)\n\n"
            "theorem gamma (x : Nat) : shared x = true ↔ x = 0 := by\n"
            "  simp [shared]\n\n"
            "theorem delta (x : Nat) : shared x = true → x = 0 := by\n"
            "  intro h\n"
            "  simpa [shared] using h\n\n"
            "end QuicksilverProofs.Quickpack\n"
        )
        delta_case = ("delta", "shared x = true → x = 0", "shared x = true → x = 1")
        gamma_case = ("gamma", "decide (x = 0)", "decide (x = 1)")

        result = run(lake, cascade, [delta_case, gamma_case])
        expect_failure(result, "unlisted cascade", "unlisted cascade fails closed")

        result = run(lake, cascade, [delta_case, gamma_case + (["delta"],)])
        if result.returncode != 0:
            sys.exit(f"listed cascade rejected:\n{result.stdout}")
        print("OK listed cascade accepted")

        result = run(lake, cascade, [delta_case, gamma_case + (["missing_theorem"],)])
        expect_failure(result, "unknown allowed cascade: missing_theorem", "unknown allowed cascade")


if __name__ == "__main__":
    main()
