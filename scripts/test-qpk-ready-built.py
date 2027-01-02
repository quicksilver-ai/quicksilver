#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A new user without Zig and without a compiler installs packages from their public releases (#1641).

For each package, with an empty home folder: the public qpk, `qpk init`, the install, `qpk verify`. qpk must take the
ready-built archive. Each library of the package is then loaded and must have the symbol that the manifest names, and
each program must answer --version. A second empty home folder repeats the install from the same lock. Zig and every
compiler on PATH fail and leave a mark.

  test-qpk-ready-built.py --qpk-version X.Y.Z <name>...
      For Linux and macOS. Set GH_TOKEN where many users share one address. A name with a folder in packages/ is
      installed by its address, as packages/README.md shows, in the version of this checkout or a newer one that fits.
      The plain name can mean a commit, which has no archive. Any other name, such as qsrv, goes to `qpk install`.
"""

import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

INSTALLER = "https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh"
PACKAGES = Path(__file__).resolve().parent.parent / "packages"
COMPILERS = ("zig", "cc", "gcc", "g++", "c++", "clang", "clang++", "ld", "make", "cmake", "xcodebuild", "xcrun")
EXT = ".dylib" if platform.system() == "Darwin" else ".so"
LOAD = "import ctypes, sys; getattr(ctypes.CDLL(sys.argv[1]), sys.argv[2])"
start, failed, count = time.monotonic(), [], 0


def record(step, ok, note=""):
    global count
    count += 1
    if not ok:
        failed.append(step)
    print(f"{time.monotonic() - start:7.1f}s {'PASS' if ok else 'FAIL'} {step}" + (f" - {note}" if note else ""), flush=True)
    return ok


class User:
    """With the public qpk of this version, or with another one in the folder `path`. With `zig`, compilers work."""

    def __init__(self, work, name, version="", path="", env=None, zig=""):
        self.name, self.mark = name, work / name / "compiler-was-called"
        # qpk starts each build with an empty cache. With six test groups side by side on a small machine of GitHub, two builds took 530 s.
        self.seconds = 1800 if zig else 600
        home, traps, self.project = work / name / "home", work / name / "traps", work / name / "project"
        for folder in (home, traps, self.project):
            folder.mkdir(parents=True)
        for tool in () if zig else COMPILERS:
            (traps / tool).write_text(f"#!/bin/sh\necho \"{tool} $*\" >> '{self.mark}'\nexit 99\n")
            (traps / tool).chmod(0o755)
        folders = [os.path.dirname(zig) if zig else str(traps), str(path), f"{home}/.local/bin", "/usr/bin", "/bin"]
        self.env = {
            "HOME": str(home), "USER": "user", "SHELL": "/bin/bash", "LANG": "C.UTF-8", "GIT_TERMINAL_PROMPT": "0",
            "PATH": ":".join(filter(None, folders)), "GH_TOKEN": os.environ.get("GH_TOKEN", ""), **(env or {}),
        }
        self.ready = (not version or self.check(f"curl -fsSL {INSTALLER} | sh -s -- --version {version}")) and self.check("qpk --version")

    def run(self, command):
        print(f"{time.monotonic() - start:7.1f}s [{self.name}] $ {command}", flush=True)
        r = subprocess.run(["/bin/bash", "-o", "pipefail", "-c", command], cwd=self.project, env=self.env, timeout=self.seconds,
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in r.stdout.splitlines()[-100:]:
            print("          | " + line[:400], flush=True)
        return r.returncode, r.stdout

    def check(self, command):
        rc, _ = self.run(command)
        return record(f"{self.name}: {command}", rc == 0, f"exit {rc}")

    def install(self, command, package=None):
        """Returns the name of the package behind a plain name such as qsrv, or None."""
        rc, text = self.run(command)
        ok = record(f"{self.name}: {command}", rc == 0, f"exit {rc}")
        taken = re.findall(r"(?m)^qpk: ([\w.-]+): ready-built for (.+)$", text)
        folders = {p.name for p in self.project.glob(".quickpack/*/*") if (p / "quickpack.yaml").is_file()}
        package = package or next((n for n, _ in taken if n in folders), None)
        ok = record(f"{self.name}: qpk took the ready-built archive", package in dict(taken), "; ".join(map(" ".join, taken)) or "no such line") and ok
        called = self.mark.read_text().split("\n")[0] if self.mark.exists() else ""
        ok = record(f"{self.name}: nothing was compiled", not called and "qpk: building" not in text, called) and ok
        return package if ok else None

    def use(self, package):
        """Loads the libraries and starts the programs that the manifest declares."""
        folder = next(self.project.glob(f".quickpack/*/{package}"))
        text = (folder / "quickpack.yaml").read_text()
        libraries = set(re.findall(r"(?m)^    library: (\S+)\n    symbol: (\S+)", text))
        programs = re.search(r"(?m)^bin:\n((?:  .+\n?)+)", text)
        programs = set(re.findall(r"(?m)^  [\w.-]+: (\S+)", programs[1])) if programs else set()
        record(f"{self.name}: {package} declares something to use", bool(libraries or programs), f"{len(libraries)} libraries, {len(programs)} programs")
        for library, symbol in sorted(libraries):
            file = folder / library.replace("{ext}", EXT)
            r = subprocess.run([sys.executable, "-I", "-c", LOAD, str(file), symbol], env=self.env, capture_output=True, text=True, check=False)
            record(f"{self.name}: {file.name} loads and has {symbol}", r.returncode == 0, r.stderr.strip().split("\n")[-1])
        for program in sorted(programs):
            self.check(f"'{folder / program}' --version")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qpk-version", required=True)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix="qpk-ready-built."))
    try:
        for name in args.names:
            first = User(work, name, args.qpk_version)
            if not first.ready or not first.check("qpk init"):
                continue
            manifest = PACKAGES / name / "quickpack.yaml"
            if manifest.is_file():
                version = re.search(r"(?m)^  version: (\S+)$", manifest.read_text())[1]
                address = f"github:quicksilver-ai/quicksilver//packages/{name}@^{version}"
                if not first.check(f"qpk add --no-install --kind lib '{address}'") or not first.check("qpk lock"):
                    continue
                package = first.install("qpk install", name)
            else:
                package = first.install(f"qpk install {name}")
            if not package:
                continue
            first.check("qpk verify")
            first.use(package)
            second = User(work, f"{name}-again", args.qpk_version)
            for file in ("quickpack.yaml", "quickpack.lock"):
                shutil.copyfile(first.project / file, second.project / file)
            if second.ready and second.install("qpk install --frozen", package):
                second.use(package)
    finally:
        clean(work)
    finish()


def clean(work):
    subprocess.run(["chmod", "-R", "u+rwX", str(work)], check=False, stderr=subprocess.DEVNULL)
    shutil.rmtree(work, ignore_errors=True)


def finish():
    for step in failed:
        print(f"FAIL {step}")
    print(f"RESULT {'FAIL' if failed else 'PASS'} {count} checks, {len(failed)} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
