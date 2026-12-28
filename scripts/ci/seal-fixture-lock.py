#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes the real resolution fingerprint into the quickpack.lock of a test project.

A test that writes its lock by hand, because it needs files that `qpk lock` would refuse, calls this
afterwards. It covers only the plain manifests and locks of those tests; `qpk publish --check` on an
unchanged test project shows that the result is right. Usage: seal-fixture-lock.py <project folder>
"""

import hashlib
from pathlib import Path
import re
import struct
import sys


def manifest_text(text: str) -> str:
    """The text that LockSection.fingerprint hashes for the manifest.

    The manifest must have its sections and names in the order that `qpk` writes: `licenses:` first,
    then the dependencies with `kernels:` before `libs:`.
    """
    text = re.sub(r'"([^"*\n]+)"', r"\1", text)  # "*" keeps its quotes
    text = re.sub(r"^( *)endpoints: \[(\w+)\]$", r"\1endpoints:\n\1  - \2", text, flags=re.M)
    return "schema: 1\n" + re.sub(r"^(?!package:)(\w+:)$", r"\n\1", text, flags=re.M)


def fingerprint(manifest: str, key: str, packages: str) -> str:
    digest = hashlib.sha256()
    no_recipes = hashlib.sha256().digest()
    fields = (b"qpk-resolution-v5", manifest.encode(), key.encode(), b"no-build", no_recipes, packages.encode())
    for field in fields:
        digest.update(struct.pack("<Q", len(field)) + field)
    return digest.hexdigest()


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: seal-fixture-lock.py <project folder>", file=sys.stderr)
        return 2
    project = Path(sys.argv[1])
    manifest = manifest_text((project / "quickpack.yaml").read_text())
    lock = project / "quickpack.lock"
    head, *sections = re.split(r"^(?=  \S+:$)", lock.read_text(), flags=re.M)
    sealed = [head]
    for section in sections:
        key = section.split(":\n", 1)[0].strip()
        packages = re.sub(r"^    ", "", section[section.index("    packages:") :].replace('"', ""), flags=re.M)
        section, count = re.subn(r'resolution: "[0-9a-f]{64}"', f'resolution: "{fingerprint(manifest, key, packages)}"', section)
        assert count == 1, f"{lock}: section {key} has {count} resolution lines"
        sealed.append(section)
    assert len(sealed) > 1, f"{lock}: no sections"
    lock.write_text("".join(sealed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
