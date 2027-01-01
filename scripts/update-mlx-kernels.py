#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Take MLX's Metal kernels from another MLX commit, with qpk.

  update-mlx-kernels.py <full MLX commit sha>   pin that commit, replace the kernels, say what changed
  update-mlx-kernels.py --check                 the committed kernels are the ones quickpack.lock pins (needs network or qpk's store)

The pin is the `rev` in scripts/mlx-kernels/quickpack.yaml; qpk resolves it into quickpack.lock there. It is not in the package
itself: qpk would download these files for every user of the package. The kernels are committed too, so that a plain `zig build`
needs neither qpk nor a network. MLX's C++ that chooses the kernels is fetched beside them and only compared: our routes in
packages/quickmlx/src/stock_*.zig follow it line by line, so a changed file there means a route to read again. Set QPK to a built qpk (`zig build` in packages/quickpack) if it is not on PATH."""
import filecmp
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG = ROOT / "packages" / "mlx_stock_metal"
PIN = ROOT / "scripts" / "mlx-kernels"
KERNELS = pathlib.Path("mlx/backend/metal/kernels")
UNITS = ROOT / "packages" / "quickgroup-catalog" / "src" / "metal_units.zig"
REV = re.compile(r"(?m)^(\s*rev:\s*)([0-9a-f]{40})$")


def qpk(cwd, *args):
    r = subprocess.run([os.environ.get("QPK", "qpk"), *args, "--endpoint", "metal"], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"qpk {args[0]} failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")


def fetch(tmp, rev):
    """Installs the pinned files at rev into a scratch project; returns its folder."""
    d = pathlib.Path(tmp, rev)
    (d / "adapters").mkdir(parents=True)
    d.joinpath("quickpack.yaml").write_text(REV.sub(rf"\g<1>{rev}", PIN.joinpath("quickpack.yaml").read_text()))
    shutil.copy(PIN / "adapters" / "mlx.yaml", d / "adapters" / "mlx.yaml")
    qpk(d, "lock")
    return d


def files(root):
    return {str(p.relative_to(root)): p for p in sorted(root.rglob("*")) if p.is_file()}


def changes(old, new):
    a, b = files(old), files(new)
    return sorted(set(b) - set(a)), sorted(set(a) - set(b)), sorted(f for f in set(a) & set(b) if not filecmp.cmp(a[f], b[f], shallow=False))


def show(title, diff):
    print(title + ": " + (", ".join(f"{len(d)} {w}" for d, w in zip(diff, ("new", "gone", "changed")) if d) or "no change"))
    for d, w in zip(diff, ("new", "gone", "changed")):
        for f in d:
            print(f"  {w:8} {f}")


def main(argv):
    if len(argv) != 1 or not re.fullmatch(r"--check|[0-9a-f]{40}", argv[0]):
        sys.exit(__doc__)
    pinned = REV.search(PIN.joinpath("quickpack.yaml").read_text())[2]
    check = argv[0] == "--check"
    with tempfile.TemporaryDirectory() as tmp:
        old = fetch(tmp, pinned)
        new = old if check or argv[0] == pinned else fetch(tmp, argv[0])
        got = new / ".quickpack" / "kernels" / "mlx_kernels" / KERNELS
        want = {f: p for f, p in files(got).items() if p.suffix in (".h", ".metal")}
        if check:
            have = {f: p for f, p in files(PKG / KERNELS).items() if not f.endswith(".sha256")}
            bad = sorted(set(want) ^ set(have)) + sorted(f for f in set(want) & set(have) if want[f].read_bytes() != have[f].read_bytes())
            lock = PIN.joinpath("quickpack.lock").read_text()
            if bad or pinned not in lock:
                sys.exit("the committed kernels are not the pinned ones: " + (", ".join(bad) or "quickpack.lock has another commit"))
            print(f"{len(want)} kernel files are those of MLX {pinned}")
            return
        shutil.rmtree(PKG / KERNELS)
        for f, p in want.items():
            dst = PKG / KERNELS / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
            dst.with_name(dst.name + ".sha256").write_text(f"{hashlib.sha256(dst.read_bytes()).hexdigest()}\n")
        for f in ("quickpack.yaml", "quickpack.lock"):
            shutil.copyfile(new / f, PIN / f)
        print(f"MLX {pinned} -> {argv[0]}, {len(want)} kernel files")
        if new != old:
            show("kernels", changes(old / ".quickpack/kernels/mlx_kernels" / KERNELS, got))
            show("C++ that chooses kernels (read our routes again)", changes(*(d / ".quickpack/kernels/mlx_routes" for d in (old, new))))
    groups_dir = ROOT / "packages" / "groups"
    if groups_dir.is_dir():
        unit_names = {p.name[:-len(".unit")] for p in groups_dir.rglob("*.unit")}
        for f in sorted(want):
            stem = pathlib.Path(f).stem
            if f.endswith(".metal") and f"qs_mlx_{stem}.metal" not in unit_names and f"qs_mlx_all_{stem}.metal" not in unit_names:
                print(f"  not built: {f} has no .unit sidecar under packages/groups/")


if __name__ == "__main__":
    main(sys.argv[1:])
