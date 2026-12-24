#!/usr/bin/env python3
"""Which kernels of stock MLX's own metallib does our build not have? Compares names, prints what is missing.

  kernel-list.py <mlx.metallib of the pinned wheel> <our .metallib or .air files...>
Exit 1 if a name is missing. Needs the Metal toolchain (metal-nm)."""
import re
import subprocess
import sys


def names(paths):
    found = set()
    for path in paths:
        out = subprocess.run(["xcrun", "metal-nm", path], capture_output=True, text=True, check=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[-2] == "T" and re.fullmatch(r"[A-Za-z]\w*", parts[-1]):
                found.add(parts[-1])
    return found


def main(argv):
    stock, ours = names(argv[1:2]), names(argv[2:])
    if not stock:
        sys.exit("no kernels read from the stock metallib")
    missing = sorted(stock - ours)
    print(f"stock {len(stock)} kernels, ours has {len(stock) - len(missing)} of them, missing {len(missing)}")
    for name in missing[:200]:
        print("  missing", name)
    return bool(missing)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
