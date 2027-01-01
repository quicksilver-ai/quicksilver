#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""Cross-language environment variable name check against qsenv.TABLE.

Reads the authoritative variable name list from `qsenv-gen-docs --print-names`
and scans non-Zig repository files (bindings, public C headers, scripts, CI
workflows) for `QPK_*`, `QUICKSILVER_*`, `QUICKPACK_*`, `QUICKDEVICE_*`, and
`QS_*` names, failing on any name not present in `qsenv.TABLE`, not `#define`d by a
tracked C/C++/Metal header (those headers own their macro names), or not in the
explicit non-runtime constant/fixture list below.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

NAME_RE = re.compile(r"\b(?:QPK|QUICKSILVER|QUICKPACK|QUICKDEVICE|QS)_[A-Z0-9_]+\b")

# Non-runtime constants, compiler macros, installer knobs, CI harness variables,
# and dynamic qpk child-env examples that intentionally live outside qsenv.TABLE.
NON_TABLE_PREFIXES = (
    # C/Python/Metal ABI & capability constants (packages/quicksilver-core/include/quicksilver_backend.h, include/quicksilver_ext.h, bindings/)
    "QS_ACCEL_",
    "QS_BACKEND_",
    "QS_DTYPE_",
    "QS_LANG_",
    "QS_MEM_",
    "QS_OP_FLAG_",
    "QS_PLUGIN_",
    "QUICKSILVER_ABI_",
    "QUICKSILVER_VERSION_",
    # Dynamic per-dependency qpk run exports (`QPK_<KIND>_<UPPER_NAME>`, `QPK_ENTRY_*`)
    "QPK_ENTRY_",
    "QPK_LIB_",
    # CI distribution checksum vars (`QPK_ZIG_*_SHA256`) and test failpoints (`QPK_TEST_*`)
    "QPK_ZIG_",
    "QPK_TEST_",
    "QPK_PATCH_DIFF_",
)

NON_TABLE_EXACT = {
    # Header include guard & Metal shader compile-policy macros
    "QS_FAST_MATH",
    "QS_FP_CONTRACT_ON",
    "QS_REQUIRE_PRECISE",
    # QsMathMode enum constants in packages/quicksilver-core/include/quicksilver_backend.h (exact only; never prefix QS_MATH_
    # so mistyped env vars such as QS_MATH_ORDER still fail closed).
    "QS_MATH_FAST",
    "QS_MATH_PRECISE",
    "QS_MATH_MLX_SAFE",
    "QS_MATH_MLX_STOCK",
    # QsThreading enum constant in packages/quickengine/include/quickengine.h
    "QS_THREADING_OWN_THREAD",
    # QsVerdictCode enum constants in packages/quickengine/include/quickengine.h
    "QS_VERDICT_FAILED",
    "QS_VERDICT_OK",
    "QS_VERDICT_UNSUPPORTED",
    # QsEventKind and QsReason enum constants in packages/quickengine/include/quickengine.h
    "QS_EVENT_FINISHED",
    "QS_EVENT_PREFILLED",
    "QS_EVENT_TOKENS",
    "QS_REASON_CANCELLED",
    "QS_REASON_LENGTH",
    # Standalone installer & release-qpk.yml packaging variables
    "QPK_ARCHIVE",
    "QPK_INSTALL_DIR",
    "QPK_INSTALL_FAULT",
    "QPK_NO_MODIFY_PATH",
    "QPK_RELEASES_JSON_DIR",
    "QPK_RELEASE_PUBLIC_PEM",
    "QPK_SIGNING_KEY_PEM",
    "QPK_VERSION",
    # CI test harness & host build-tool toggles (outside runtime qsenv)
    "QS_AOT_CACHE_DIR",
    "QS_COMPAT_SUITES_HOME",
    "QS_GATE_RECEIPT_FILE",
    "QS_GPU_RUNNER_FIXTURE_BIN",
    "QS_REQUIRE_METAL_AOT",
    "QS_REQUIRE_NAX",
    "QS_TEST_HIDE_NAX",
    # Recipe-declared QPK_SETTING_* keys tested in scripts/
    "QPK_SETTING_NAX",
    "QPK_SETTING_TILE",
    # Script-local shell variables & test fixtures
    "QPK_BIN",
    "QPK_EP",
    "QPK_FAULT_CLI",
    "QPK_FEATURES",
    "QPK_GPU_FAMILY",
    "QPK_KEEP_EVIDENCE",
    "QPK_KERNEL_FIXTURE",
    "QPK_VENDOR",
    "QS_AOT",
    "QS_EP",
    "QS_LANES",
    "QS_METAL_TESTS",
}

SCAN_DIRS = ("bindings", "scripts", ".github/workflows")
# Headers that own macro names: a name `#define`d in one of these is a macro, not an env var.
MACRO_DIRS = ("include", "packages")
MACRO_SUFFIXES = (".h", ".hpp", ".metal")
DEFINE_RE = re.compile(
    r"^[ \t]*#[ \t]*define[ \t]+((?:QPK|QUICKSILVER|QUICKPACK|QUICKDEVICE|QS)_[A-Z0-9_]+)", re.M
)
SCAN_SINGLE_FILES = ("packages/quicksilver-core/include/quicksilver_backend.h",)
SKIP_SUFFIXES = (".zig", ".metal", ".metallib", ".air", ".png", ".jpg", ".pdf", ".tar.gz")


def load_table_names(names_exe: str) -> set[str]:
    proc = subprocess.run(
        [names_exe, "--print-names"],
        capture_output=True,
        text=True,
        check=True,
    )
    names = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    if not names:
        raise RuntimeError(f"{names_exe} --print-names returned an empty list")
    return names


def load_header_macros(repo_root: Path) -> set[str]:
    """Macro names `#define`d by tracked headers under MACRO_DIRS (fails closed if git fails)."""
    out = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "-z", "--", *MACRO_DIRS],
        capture_output=True, check=True,
    ).stdout.decode()
    macros: set[str] = set()
    for rel in out.split("\0"):
        if rel.endswith(MACRO_SUFFIXES):
            text = (repo_root / rel).read_text(encoding="utf-8", errors="ignore")
            macros.update(DEFINE_RE.findall(text))
    return macros


def is_allowed(name: str, table_names: set[str], macros: frozenset[str] | set[str] = frozenset()) -> bool:
    if name in table_names or name in macros:
        return True
    # A name ending in "_" that is a strict prefix of a header macro is that macro family
    # (e.g. "QS_GREEDY_ARGMAX_" in scripts that match kernel names by prefix).
    if name.endswith("_") and any(m.startswith(name) and m != name for m in macros):
        return True
    if name in NON_TABLE_EXACT:
        return True
    return any(name.startswith(prefix) for prefix in NON_TABLE_PREFIXES)


def scan_file(path: Path, rel: str, table_names: set[str], macros: frozenset[str] | set[str] = frozenset()) -> list[str]:
    findings: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        return [f"{rel}:0: unreadable file ({exc})"]
    for lineno, line in enumerate(text.splitlines(), 1):
        for match in NAME_RE.finditer(line):
            name = match.group(0)
            if not is_allowed(name, table_names, macros):
                findings.append(
                    f"{rel}:{lineno}: unknown env name '{name}' (not in qsenv.TABLE)"
                )
    return findings


def unreadable(exc: OSError) -> None:
    raise exc  # os.walk leaves an unreadable folder out without a word


def iter_non_zig_files(repo_root: Path) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    for single in SCAN_SINGLE_FILES:
        p = repo_root / single
        if not p.is_file():
            raise FileNotFoundError(f"missing scan file: {single}")
        out.append((p, single))
    for sub in SCAN_DIRS:
        base = repo_root / sub
        if not base.is_dir():
            raise FileNotFoundError(f"missing scan dir: {sub}")
        for dirpath, dirnames, filenames in os.walk(base, onerror=unreadable):
            dirnames[:] = sorted(
                d for d in dirnames if d not in (".git", ".zig-cache", "__pycache__", ".build")
            )
            for fname in sorted(filenames):
                if fname.endswith(SKIP_SUFFIXES):
                    continue
                if fname == "check-env-names.py":
                    continue
                p = Path(dirpath) / fname
                rel = p.relative_to(repo_root).as_posix()
                out.append((p, rel))
    return out


def run_self_test(table_names: set[str]) -> int:
    with tempfile.TemporaryDirectory(prefix="qs-env-names-selftest-") as td:
        root = Path(td)
        bad = root / "bad.sh"
        bad.write_text("#!/usr/bin/env bash\nQPK_DEVICEX=foo\n", encoding="utf-8")
        bad_findings = scan_file(bad, "bad.sh", table_names)
        if not any("QPK_DEVICEX" in f for f in bad_findings):
            print("FAIL self-test: QPK_DEVICEX was not caught", file=sys.stderr)
            return 1

        good = root / "good.sh"
        good.write_text("#!/usr/bin/env bash\nQPK_DEVICE=apple-m5\n", encoding="utf-8")
        good_findings = scan_file(good, "good.sh", table_names)
        if good_findings:
            print(f"FAIL self-test: valid QPK_DEVICE rejected: {good_findings}", file=sys.stderr)
            return 1

        # Header-owned macro names: defined names and their "_"-ending family prefixes pass;
        # undefined names and non-"_" partial names still fail.
        macros = {"QS_SELFTEST_MACRO_TG256"}
        ok_py = root / "ok.py"
        ok_py.write_text('X = ("QS_SELFTEST_MACRO_TG256", "QS_SELFTEST_MACRO_")\n', encoding="utf-8")
        if scan_file(ok_py, "ok.py", table_names, macros):
            print("FAIL self-test: header-defined macro name rejected", file=sys.stderr)
            return 1
        bad_py = root / "bad.py"
        bad_py.write_text('X = ("QS_SELFTEST_UNDEFINED", "QS_SELFTEST_MAC")\n', encoding="utf-8")
        got = scan_file(bad_py, "bad.py", table_names, macros)
        if not (any("QS_SELFTEST_UNDEFINED" in f for f in got) and any("'QS_SELFTEST_MAC'" in f for f in got)):
            print(f"FAIL self-test: undefined or partial macro name accepted: {got}", file=sys.stderr)
            return 1

        # Exact QsMathMode enum constants pass, while mistyped env vars like QS_MATH_ORDER fail closed.
        bad_math = root / "bad_math.sh"
        bad_math.write_text("#!/usr/bin/env bash\nQS_MATH_ORDER=1\n", encoding="utf-8")
        math_findings = scan_file(bad_math, "bad_math.sh", table_names)
        if not any("QS_MATH_ORDER" in f for f in math_findings):
            print("FAIL self-test: mistyped QS_MATH_ORDER was not caught", file=sys.stderr)
            return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names-exe", required=True, help="Path to qsenv-gen-docs binary")
    ap.add_argument("--repo-root", default=".", help="Repository root to scan")
    ap.add_argument("--self-test", action="store_true", help="Run negative/positive fixture self-test")
    args = ap.parse_args()

    table_names = load_table_names(args.names_exe)
    if args.self_test:
        rc = run_self_test(table_names)
        if rc != 0:
            return rc

    repo_root = Path(args.repo_root).resolve()
    findings: list[str] = []
    try:
        files_to_scan = iter_non_zig_files(repo_root)
        macros = load_header_macros(repo_root)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"check-env-names: FAIL ({exc})", file=sys.stderr)
        return 1
    for path, rel in files_to_scan:
        findings.extend(scan_file(path, rel, table_names, macros))

    if findings:
        for line in findings:
            print(line, file=sys.stderr)
        print(f"check-env-names: FAIL ({len(findings)} unknown env name(s))", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
