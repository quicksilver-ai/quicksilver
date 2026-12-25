#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tests of scripts/ci/compat-suites.sh with stand-ins for downloads, git, the builds, the self-check and the suites (#1484 item 1)."""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NAMES = ("compat-suites.sh", "compat-suites.requirements.txt", "compat-suites.git-requirements.txt")
MLX_C_PIN = "a" * 40

# The Python of the environment: pip only writes to the log, all else runs in the real one with the site-packages of this copy.
PYTHON = """#!/bin/sh
root=$(cd "$(dirname "$0")/.." && pwd -P)
case " $* " in *" -m pip "*) echo "pip $*" >> "$STUB_LOG"; [ "${STUB_FAIL:-}" != pip ]; exit ;; esac
[ "$1" != -I ] || shift
PYTHONPATH="$root/lib/python3.12/site-packages" exec "%s" "$@"
""" % sys.executable

FETCH = """#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
case $1 in
  --sha256) cat "$here/$2.sha" ;;
  cpython-3.12) echo "fetch $1" >> "$STUB_LOG"; cp "$here/python.tar.gz" "$2" ;;
  *) echo "fetch $1" >> "$STUB_LOG"; echo data > "$2" ;;
esac
"""

# git init/fetch/checkout/rev-parse, as compat-suites.sh calls them. A checkout has the folders that a run copies.
GIT = """#!/usr/bin/env bash
set -eu
if [ "$1" = init ]; then mkdir -p "$3/python/tests"; exit 0; fi
dir=$2
case $3 in
  fetch) echo "git $*" >> "$STUB_LOG" ;;
  checkout) echo "$6" > "$dir/HEAD" ;;
  rev-parse) if [ "${STUB_FAIL:-}" = commit ]; then echo wrong; else cat "$dir/HEAD"; fi ;;
  *) exit 9 ;;
esac
"""

BUILD = """#!/usr/bin/env bash
set -eu
while [ $# -gt 0 ]; do case $1 in --qs) qs=$2 ;; --stock) stock=$2 ;; --out) out=$2 ;; esac; shift 2; done
mkdir -p "$out/qs/mlx/lib" "$out/stock/mlx/lib"
cp "$stock/lib/libmlxc.dylib" "$out/stock/mlx/lib/"
cp "$qs" "$out/qs/mlx/lib/"
: > "$out/qs/mlx/__init__.py"
echo "__version__ = '${STUB_VERSION:-0.33.0+quicksilver}'" > "$out/qs/mlx/core.py"
"""

ORACLE = """#!/usr/bin/env bash
set -eu
echo "oracle $(cat "$1/HEAD")" >> "$STUB_LOG"
[ "${STUB_FAIL:-}" != oracle ]
mkdir -p "$2/lib"
echo stock > "$2/lib/libmlxc.dylib"
"""

SMOKE = """import os, pathlib, sys
pkg = pathlib.Path(sys.argv[2])
with open(os.environ["STUB_LOG"], "a") as f:
    print("suite", sys.argv[1], pkg.name, *sorted(p.name for p in (pkg / "mlx/lib").iterdir()), file=f)
print("detail of", pkg.name)
sys.exit(1 if f"{sys.argv[1]}-{pkg.name}" in os.environ.get("STUB_RED", "").split() else 0)
"""

SELFCHECKS = ["suite selfcheck stock libmlxc.dylib", "suite selfcheck qs libquicksilver.dylib"]

CHECKER = """import os, subprocess, sys
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
import mlx.core
child = subprocess.run([a["--python"], "-c", "import mlx.core; print(mlx.core.__file__)"], env={}, stdout=subprocess.PIPE, text=True).stdout.strip()
same = os.path.realpath(child) == os.path.realpath(mlx.core.__file__)
folder = os.path.isdir(a.get("--tests-dir") or a["--omlx-dir"])
with open(os.environ["STUB_LOG"], "a") as f:
    print("suite", a["--suite"], same, folder, os.path.isdir(os.environ["TIKTOKEN_ENCODINGS_BASE"]), file=f)
sys.exit(1 if a["--suite"] in os.environ.get("STUB_RED", "").split() else 0)
"""


def write(path: pathlib.Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)


class CompatSuitesTests(unittest.TestCase):
    def setUp(self) -> None:
        td = tempfile.TemporaryDirectory(prefix="test-compat-suites.")
        self.addCleanup(td.cleanup)
        self.tmp = pathlib.Path(td.name).resolve()
        self.ci = self.tmp / "repo" / "scripts" / "ci"
        self.home = self.tmp / "home"
        self.log = self.tmp / "log"
        self.lib = self.tmp / "lib" / "libquicksilver.dylib"
        self.ci.mkdir(parents=True)
        for name in NAMES:
            shutil.copy(REPO_ROOT / "scripts" / "ci" / name, self.ci / name)
        write(self.ci / "fetch-pinned.sh", FETCH, 0o755)
        write(self.ci / "cpython-3.12.sha", "1" * 64 + "\n")
        write(self.ci / "o200k-base-vocab.sha", "2" * 64 + "\n")
        write(self.ci / "mlx-metal.sha", "5" * 64 + "\n")
        write(self.ci / "check-compat-suites.py", CHECKER)
        write(self.tmp / "repo/scripts/abi/oracle.sh", ORACLE, 0o755)
        write(self.tmp / "repo/scripts/abi/oracle-profiles.tsv", "profile\n")
        write(self.tmp / "repo/bindings/mlx/tests/smoke_test.py", SMOKE)
        write(self.tmp / "repo/scripts/check-mlx-abi.sh", f"pin={MLX_C_PIN}\n")
        write(self.tmp / "repo/bindings/mlx/build.sh", BUILD, 0o755)
        write(self.tmp / "bin/git", GIT, 0o755)
        write(self.lib, "library\n")
        write(self.tmp / "stage/python/bin/python3.12", PYTHON, 0o755)
        (self.tmp / "stage/python/lib/python3.12/site-packages").mkdir(parents=True)
        with tarfile.open(self.ci / "python.tar.gz", "w:gz") as tar:
            tar.add(self.tmp / "stage/python", "python")

    def call(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        self.log.write_text("", encoding="utf-8")
        base = {"PATH": f"{self.tmp}/bin:{os.environ['PATH']}", "QS_COMPAT_SUITES_HOME": str(self.home), "STUB_LOG": str(self.log)}
        full = {**os.environ, **base, **env}
        return subprocess.run(
            ["/bin/bash", str(self.ci / "compat-suites.sh"), *args], env=full, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False
        )

    def prepare(self) -> pathlib.Path:
        res = self.call("prepare")
        self.assertEqual(res.returncode, 0, res.stderr)
        folder = pathlib.Path(res.stdout.strip())
        self.assertEqual(folder.parent, self.home)
        self.assertTrue((folder / "inputs.txt").is_file())
        return folder

    def suites(self) -> list[str]:
        return [ln for ln in self.log.read_text(encoding="utf-8").splitlines() if ln.startswith("suite ")]

    def test_01_prepare_makes_the_inputs_once(self) -> None:
        first = self.prepare()
        log = self.log.read_text(encoding="utf-8")
        self.assertIn("--require-hashes", log)
        self.assertIn(f"mlx-c.git {MLX_C_PIN}", log)
        self.assertIn(f"oracle {MLX_C_PIN}", log)
        self.assertEqual(self.prepare(), first)
        self.assertEqual(self.log.read_text(encoding="utf-8"), "")
        self.assertEqual([p.name for p in self.home.iterdir()], [first.name])

    def test_02_each_changed_input_gives_another_key(self) -> None:
        seen = {self.prepare()}
        changes = {
            **{self.ci / n: "\n# changed\n" for n in NAMES},
            self.ci / "cpython-3.12.sha": None,
            self.ci / "o200k-base-vocab.sha": None,
            self.ci / "mlx-metal.sha": None,
            self.tmp / "repo/scripts/abi/oracle.sh": "\n# changed\n",
            self.tmp / "repo/scripts/abi/oracle-profiles.tsv": "# changed\n",
            self.tmp / "repo/scripts/check-mlx-abi.sh": None,
        }
        for n, (path, added) in enumerate(changes.items(), start=2):
            text = path.read_text(encoding="utf-8")
            path.write_text(text + added if added else text.replace(MLX_C_PIN, "b" * 40).replace("1" * 64, "3" * 64).replace("2" * 64, "4" * 64).replace("5" * 64, "6" * 64), encoding="utf-8")
            seen.add(self.prepare())
            self.assertEqual(len(seen), n, f"same key after a change of {path.name}")

    def test_03_half_made_prepare_is_not_used(self) -> None:
        for fail in ("pip", "commit", "oracle"):
            res = self.call("prepare", STUB_FAIL=fail)
            self.assertNotEqual(res.returncode, 0, fail)
            self.assertEqual(list(self.home.iterdir()), [], fail)
            res = self.call("run", str(self.lib), str(self.tmp / f"out-{fail}"), STUB_FAIL=fail)
            self.assertNotEqual(res.returncode, 0, fail)
            self.assertEqual(self.suites(), [], fail)
        # A prepare that was killed cannot clean up. What it left is ignored, and the next one starts again.
        folder = self.prepare()
        half = self.home / f".new-{folder.name}.killed"
        folder.rename(half)
        (half / "inputs.txt").unlink()
        self.assertEqual(self.prepare(), folder)
        self.assertIn("fetch cpython-3.12", self.log.read_text(encoding="utf-8"))

    def test_04_run_tests_the_given_library_and_leaves_the_inputs_alone(self) -> None:
        out = self.tmp / "out"
        res = self.call("run", str(self.lib), str(out))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.suites(), [*SELFCHECKS, "suite mlx True True True", "suite omlx True True True"])
        self.assertFalse((self.prepare() / "python/lib/python3.12/site-packages/mlx").exists())
        self.assertFalse((out / "python").exists())

    def test_05_all_checks_run_and_one_failure_is_red(self) -> None:
        for n, red in enumerate(("mlx", "omlx", "mlx omlx", "selfcheck-stock", "selfcheck-qs", "selfcheck-stock selfcheck-qs mlx omlx")):
            res = self.call("run", str(self.lib), str(self.tmp / f"out{n}"), STUB_RED=red)
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertEqual([ln.split()[1] for ln in self.suites()], ["selfcheck", "selfcheck", "mlx", "omlx"], red)
            self.assertIn(f"FAILED: {red}.", res.stderr)
            for backend in ("stock", "qs"):
                self.assertEqual(f"detail of {backend}" in res.stderr, f"selfcheck-{backend}" in red.split(), red)

    def test_06_another_mlx_stops_the_run(self) -> None:
        res = self.call("run", str(self.lib), str(self.tmp / "out"), STUB_VERSION="0.33.0")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertIn("another mlx", res.stderr)
        self.assertEqual(self.suites(), SELFCHECKS)

    def test_07_wrong_arguments(self) -> None:
        full = self.tmp / "full"
        write(full / "file", "x")
        for args in ((), ("prepare", "x"), ("run", str(self.lib)), ("run", str(self.tmp / "none.dylib"), str(self.tmp / "o")), ("run", str(self.lib), str(full))):
            self.assertNotEqual(self.call(*args).returncode, 0, args)
        self.assertTrue((full / "file").is_file())
        self.assertIn("absolute", self.call("prepare", QS_COMPAT_SUITES_HOME="relative").stderr)


if __name__ == "__main__":
    unittest.main()
