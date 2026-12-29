#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check that scripts/install-qpk.sh gives curl the same flags as qpk (#2109).

tools.zig owns them: CURL_FLAGS for each download, CURL_HEADER_FLAGS where the response headers are
read. The installer runs before there is a qpk, so it needs its own copy. The check first proves on
changed copies of both files that it refuses a difference.

Usage: check-installer-curl-flags.py [repository root]
"""
from __future__ import annotations

import ast
import pathlib
import re
import sys

OWNER = "packages/quickpack/src/tools.zig"
INSTALLER = "scripts/install-qpk.sh"
LISTS = {"CURL_FLAGS": "curl_flags", "CURL_HEADER_FLAGS": "curl_header_flags"}
# The one curl command of the installer: the flags of qpk, then what only the installer needs.
COMMAND = "['curl', *curl_flags, '--proto', '=https', '-w', '%{http_code}']"
WITH_HEADERS = "if include_headers:\n    cmd.extend(curl_header_flags)"


def problems(owner: str, installer: str) -> list[str]:
    tree = ast.parse(installer.split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0])
    found = []
    for zig_name, name in LISTS.items():
        zig = re.search(rf"^const {zig_name} = \[_\]\[\]const u8\{{(.*)\}};$", owner, re.M)
        if zig is None:
            found.append(f"{OWNER}: no one-line list {zig_name}")
            continue
        want = re.findall(r'"([^"]*)"', zig.group(1))
        got = [ast.unparse(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == name]
        if got != [str(want)]:
            found.append(f"{INSTALLER}: {name} is {got}, but {zig_name} in {OWNER} is {want}")
    commands = [ast.unparse(n) for n in ast.walk(tree)
                if isinstance(n, (ast.List, ast.Tuple)) and n.elts and isinstance(n.elts[0], ast.Constant) and n.elts[0].value == "curl"]
    if commands != [COMMAND]:
        found.append(f"{INSTALLER}: the curl commands are {commands}, expected only {COMMAND}")
    if WITH_HEADERS not in [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.If)]:
        found.append(f"{INSTALLER}: curl does not get curl_header_flags where the headers are read")
    return found


def accepted_differences(owner: str, installer: str) -> list[str]:
    """Changes one thing at a time, and returns each change that the check does not refuse."""
    changes = [
        ("owner", '"--suppress-connect-headers"', '"--other"'),
        ("owner", '"--speed-time", "60"', '"--speed-time", "61"'),
        ("installer", ", '--suppress-connect-headers']", "]"),
        ("installer", "'--speed-time', '60'", "'--speed-time', '61'"),
        ("installer", "'-g', '-L'", "'-L', '-g'"),
        ("installer", "cmd.extend(curl_header_flags)", "cmd.append('-i')"),
        ("installer", "['curl', *curl_flags, ", "['curl', '-q', '-fsSL', "),
    ]
    accepted = []
    for where, old, new in changes:
        text = {"owner": owner, "installer": installer}
        changed = text[where].replace(old, new)
        if changed == text[where] or not problems(**{**text, where: changed}):
            accepted.append(f"{where}: {old} -> {new}")
    return accepted


def main(argv: list[str]) -> int:
    root = pathlib.Path(argv[1]) if len(argv) > 1 else pathlib.Path(__file__).resolve().parent.parent
    owner, installer = ((root / name).read_text(encoding="utf-8") for name in (OWNER, INSTALLER))
    found = problems(owner, installer)
    if not found:
        found = [f"does not refuse this change: {change}" for change in accepted_differences(owner, installer)]
    for problem in found:
        print(f"check-installer-curl-flags: {problem}", file=sys.stderr)
    if not found:
        print("check-installer-curl-flags: OK")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
