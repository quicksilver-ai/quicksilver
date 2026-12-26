#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression suite for explicit Lock v5 `build_mode` ownership (#1355, #1272).

Verifies every writer and verifier against the single-owner `sectionBuildMode` invariant:
  1. Filtered `qpk install b` (no-build dep) on a `build` lock keeps `build_mode: build`
     and non-null `resolution` (`verify` rc 0, `install --frozen` rc 0).
  2. `qpk add c --no-install` + `qpk install c`, and direct `qpk add path:../c`, on a
     `build` lock keep `build_mode: build` and non-null `resolution`.
  3. `qpk remove` (both current-triple dep and other-backend dep) on a `build` lock keeps
     `build_mode: build` and non-null `resolution` (never downgrades to `no-build`).
  4. Filtered `qpk update b` on a `build` lock keeps `build_mode: build` and `resolution`.
  5. `qpk patch edit b data` + `qpk install b` on a `build` lock keeps `build_mode: build`.
  6. Filtered `qpk install a` (dep with `build:`) on a `build` lock keeps `build_mode: build`.
  7. Filtered `qpk install a` (dep with `build:`) on a `no-build` lock escalates to a full
     install for that section in `build` mode, prints a one-line notice, builds all section
     roots, and writes `build_mode: build` with valid `resolution`.
  8. Empty section gets the mode of the run (`qpk lock` -> `no-build`, `--allow-builds` ->
     `build`); flipping `build_mode:` fails `verify`/`--frozen` with `ResolutionDrift`;
     editing `licenses:` still fails `verify` with `ResolutionDrift` (`build_mode` is not
     evidence of freshness).
"""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HANG_LIMIT_S = 300


def chmod_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, _, filenames in os.walk(root):
        try:
            os.chmod(dirpath, 0o700)
        except OSError:
            pass
        for fn in filenames:
            fp = Path(dirpath) / fn
            if not fp.is_symlink():
                try:
                    os.chmod(fp, 0o600)
                except OSError:
                    pass


def make_env(qpk_home: Path) -> dict:
    qpk_home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["HOME"] = str(qpk_home)
    env["QUICKPACK_HOME"] = str(qpk_home)
    env["QPK_DEVICE"] = "apple-m4"
    env.pop("QUICKSILVER_ENDPOINT", None)
    env.pop("QPK_ENDPOINT", None)
    return env


def run_qpk(qpk: str, args: list, cwd: Path, env: dict, expect_ok: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run([qpk, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
    if expect_ok and r.returncode != 0:
        raise AssertionError(f"qpk {' '.join(args)} failed (rc={r.returncode}):\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    if not expect_ok and r.returncode == 0:
        raise AssertionError(f"qpk {' '.join(args)} unexpectedly succeeded:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r


def make_pkg(pkg_dir: Path, name: str, extra_text: str = "v1\n") -> None:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "LICENSE").write_text(
        "MIT License\nPermission is hereby granted, free of charge, without restriction.\n"
    )
    (pkg_dir / "data").write_text(extra_text)
    yaml = f"package:\n  name: {name}\n  version: 0.1.0\n  license: MIT\n"
    (pkg_dir / "quickpack.yaml").write_text(yaml)


def assert_section_mode(lock_path: Path, expected_mode: str, want_resolution: bool = True) -> str:
    text = lock_path.read_text()
    assert f"    build_mode: {expected_mode}\n" in text, f"expected build_mode: {expected_mode} in:\n{text}"
    if want_resolution:
        assert re.search(r'^    resolution: "[0-9a-f]{64}"$', text, re.M), f"expected non-null resolution in:\n{text}"
        assert "    resolution: null\n" not in text, f"unexpected null resolution in:\n{text}"
    return text


def verify_and_frozen(qpk: str, proj: Path, env: dict) -> None:
    run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj, env)
    run_qpk(qpk, ["install", "--frozen", "--endpoint", "cpu"], proj, env)


def setup_build_project(root: Path, name: str, pkg_a: Path, pkg_b: Path, qpk: str, env: dict, extra_yaml: str = "") -> Path:
    proj = root / name
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
    (proj / "quickpack.yaml").write_text(
        f"package:\n"
        f"  name: {name}\n"
        f"  version: 0.1.0\n"
        f"  license: MIT\n"
        f"libs:\n"
        f"  a:\n"
        f"    source: path\n"
        f"    path: {pkg_a}\n"
        f"    build: \"echo built-a > marker-a\"\n"
        f"  b:\n"
        f"    source: path\n"
        f"    path: {pkg_b}\n"
        f"{extra_yaml}"
    )
    run_qpk(qpk, ["approve", "a", "--endpoint", "cpu"], proj, env)
    run_qpk(qpk, ["install", "--endpoint", "cpu"], proj, env)
    assert_section_mode(proj / "quickpack.lock", "build")
    verify_and_frozen(qpk, proj, env)
    return proj


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test-qpk-build-mode.py <path-to-qpk>", file=sys.stderr)
        return 2
    qpk = str(Path(sys.argv[1]).resolve())

    with tempfile.TemporaryDirectory(prefix="qpk-build-mode-") as td:
        root = Path(td).resolve()
        try:
            env = make_env(root / "home")
            pkg_a = root / "pkg-a"
            pkg_b = root / "pkg-b"
            pkg_c = root / "pkg-c"
            pkg_d = root / "pkg-d"
            pkg_metal = root / "pkg-metal"
            make_pkg(pkg_a, "a")
            make_pkg(pkg_b, "b")
            make_pkg(pkg_c, "c")
            make_pkg(pkg_d, "d")
            make_pkg(pkg_metal, "metal_only")

            # 1. Filtered `qpk install b` (no-build dep) on a `build` lock.
            p1 = setup_build_project(root, "p1-install-b", pkg_a, pkg_b, qpk, env)
            run_qpk(qpk, ["install", "b", "--endpoint", "cpu"], p1, env)
            assert_section_mode(p1 / "quickpack.lock", "build")
            verify_and_frozen(qpk, p1, env)
            print("PASS 1: filtered `qpk install b` keeps build_mode=build and resolution")

            # 2a. `qpk add c --no-install` + `qpk install c` on a `build` lock.
            p2a = setup_build_project(root, "p2a-add-noinstall", pkg_a, pkg_b, qpk, env)
            run_qpk(qpk, ["add", f"path:{pkg_c}", "--name", "c", "--kind", "lib", "--no-install"], p2a, env)
            run_qpk(qpk, ["install", "c", "--endpoint", "cpu"], p2a, env)
            assert_section_mode(p2a / "quickpack.lock", "build")
            verify_and_frozen(qpk, p2a, env)

            # 2b. Direct `qpk add path:../c` on a `build` lock.
            p2b = setup_build_project(root, "p2b-add-direct", pkg_a, pkg_b, qpk, env)
            run_qpk(qpk, ["add", f"path:{pkg_c}", "--name", "c", "--kind", "lib", "--endpoint", "cpu"], p2b, env)
            assert_section_mode(p2b / "quickpack.lock", "build")
            verify_and_frozen(qpk, p2b, env)
            print("PASS 2: `qpk add --no-install` + `install c` and direct `qpk add` keep build_mode=build")

            # 3a. `qpk remove b` (current-triple dep) on a `build` lock.
            p3a = setup_build_project(root, "p3a-remove-cur", pkg_a, pkg_b, qpk, env)
            run_qpk(qpk, ["remove", "b", "--endpoint", "cpu"], p3a, env)
            assert_section_mode(p3a / "quickpack.lock", "build")
            verify_and_frozen(qpk, p3a, env)

            # 3b. `qpk remove metal_only` (other-backend dep) on a `build` lock must NOT downgrade to `no-build`.
            extra_metal = (
                f"  metal_only:\n"
                f"    source: path\n"
                f"    path: {pkg_metal}\n"
                f"    endpoints: [metal]\n"
            )
            p3b = setup_build_project(root, "p3b-remove-other-be", pkg_a, pkg_b, qpk, env, extra_yaml=extra_metal)
            run_qpk(qpk, ["remove", "metal_only", "--endpoint", "cpu"], p3b, env)
            assert_section_mode(p3b / "quickpack.lock", "build")
            verify_and_frozen(qpk, p3b, env)
            print("PASS 3: `qpk remove` (current-triple and other-backend) keeps build_mode=build")

            # 4. Filtered `qpk update b` on a `build` lock.
            p4 = setup_build_project(root, "p4-update-b", pkg_a, pkg_b, qpk, env)
            (pkg_b / "data").write_text("v2\n")
            run_qpk(qpk, ["update", "b", "--endpoint", "cpu"], p4, env)
            assert_section_mode(p4 / "quickpack.lock", "build")
            verify_and_frozen(qpk, p4, env)
            (pkg_b / "data").write_text("v1\n")
            print("PASS 4: filtered `qpk update b` keeps build_mode=build and resolution")

            # 5. `qpk patch edit b data` + `qpk install b` on a `build` lock.
            p5 = setup_build_project(root, "p5-patch-b", pkg_a, pkg_b, qpk, env)
            patch_env = dict(env, QUICKSILVER_ENDPOINT="cpu")
            run_qpk(qpk, ["patch", "edit", "b", "data"], p5, patch_env)
            (p5 / "patches/b/data").write_text("patched-b\n")
            run_qpk(qpk, ["install", "b", "--endpoint", "cpu"], p5, env)
            assert_section_mode(p5 / "quickpack.lock", "build")
            verify_and_frozen(qpk, p5, env)
            print("PASS 5: `qpk patch edit b data` + `qpk install b` keeps build_mode=build and resolution")

            # 6. Filtered `qpk install a` (dep WITH `build:`) on a `build` lock.
            p6 = setup_build_project(root, "p6-install-a-on-build", pkg_a, pkg_b, qpk, env)
            run_qpk(qpk, ["install", "a", "--endpoint", "cpu"], p6, env)
            assert_section_mode(p6 / "quickpack.lock", "build")
            verify_and_frozen(qpk, p6, env)
            print("PASS 6: filtered `qpk install a` on a build lock keeps build_mode=build and resolution")

            # 7. Filtered `qpk install a` (dep WITH `build:`) on a `no-build` lock escalates to full build install.
            p7 = root / "p7-escalate-nobuild"
            p7.mkdir()
            (p7 / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
            (p7 / "quickpack.yaml").write_text(
                f"package:\n"
                f"  name: p7-escalate\n"
                f"  version: 0.1.0\n"
                f"  license: MIT\n"
                f"libs:\n"
                f"  a:\n"
                f"    source: path\n"
                f"    path: {pkg_a}\n"
                f"    build: \"echo built-a > marker-a\"\n"
                f"  b:\n"
                f"    source: path\n"
                f"    path: {pkg_b}\n"
                f"  d:\n"
                f"    source: path\n"
                f"    path: {pkg_d}\n"
                f"    build: \"echo built-d > marker-d\"\n"
            )
            run_qpk(qpk, ["lock", "--endpoint", "cpu"], p7, env)
            assert_section_mode(p7 / "quickpack.lock", "no-build")
            run_qpk(qpk, ["approve", "a", "--endpoint", "cpu"], p7, env)
            run_qpk(qpk, ["approve", "d", "--endpoint", "cpu"], p7, env)
            r_esc = run_qpk(qpk, ["install", "a", "--endpoint", "cpu"], p7, env)
            esc_out = r_esc.stdout + r_esc.stderr
            assert "switching section" in esc_out or "full install" in esc_out, f"expected escalation notice:\n{esc_out}"
            assert_section_mode(p7 / "quickpack.lock", "build")
            assert (p7 / ".quickpack/libs/a/marker-a").read_text() == "built-a\n"
            assert (p7 / ".quickpack/libs/d/marker-d").read_text() == "built-d\n"
            verify_and_frozen(qpk, p7, env)
            print("PASS 7: filtered build on no-build section escalates to full build install with notice")

            # 8. Empty section mode, tampered build_mode refusal, and stale-section freshness.
            p8 = root / "p8-empty-and-verify"
            p8.mkdir()
            (p8 / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
            (p8 / "quickpack.yaml").write_text(
                "package:\n  name: p8-empty\n  version: 0.1.0\n  license: MIT\n"
            )
            run_qpk(qpk, ["lock", "--endpoint", "cpu"], p8, env)
            assert_section_mode(p8 / "quickpack.lock", "no-build")
            run_qpk(qpk, ["install", "--allow-builds", "--endpoint", "cpu"], p8, env)
            assert_section_mode(p8 / "quickpack.lock", "build")

            # Flipping `build_mode: build` -> `build_mode: no-build` on p1 (which has `built: true`
            # on `a`) is refused at parse/validate with LockfileMalformed (no-build section cannot
            # contain built entries).
            p1_lock = p1 / "quickpack.lock"
            orig_lock = p1_lock.read_text()
            p1_lock.write_text(orig_lock.replace("    build_mode: build\n", "    build_mode: no-build\n", 1))
            r_fv = run_qpk(qpk, ["verify", "--endpoint", "cpu"], p1, env, expect_ok=False)
            assert "LockfileMalformed" in (r_fv.stdout + r_fv.stderr), r_fv.stdout + r_fv.stderr
            assert "'a' is marked built: true, but the section has build_mode: no-build" in r_fv.stderr, r_fv.stderr
            p1_lock.write_text(orig_lock)

            # Flipping `build_mode: build` -> `build_mode: no-build` on p8 (empty section, no
            # `built: true` entries) reaches checkFingerprintInDir and MUST fail ResolutionDrift
            # (proving verifiers read section.buildMode() and never guess {false, true}).
            p8_lock = p8 / "quickpack.lock"
            orig_p8 = p8_lock.read_text()
            p8_lock.write_text(orig_p8.replace("    build_mode: build\n", "    build_mode: no-build\n", 1))
            r_p8_v = run_qpk(qpk, ["verify", "--endpoint", "cpu"], p8, env, expect_ok=False)
            assert "ResolutionDrift" in (r_p8_v.stdout + r_p8_v.stderr), r_p8_v.stdout + r_p8_v.stderr
            r_p8_f = run_qpk(qpk, ["install", "--frozen", "--endpoint", "cpu"], p8, env, expect_ok=False)
            assert "ResolutionDrift" in (r_p8_f.stdout + r_p8_f.stderr), r_p8_f.stdout + r_p8_f.stderr
            p8_lock.write_text(orig_p8)

            # Global manifest edit (`licenses:`) keeps `build_mode: build` stale -> verify MUST fail ResolutionDrift.
            p1_yaml = p1 / "quickpack.yaml"
            p1_yaml.write_text(p1_yaml.read_text() + "licenses:\n  allow:\n    - MIT\n")
            r_stale = run_qpk(qpk, ["verify", "--endpoint", "cpu"], p1, env, expect_ok=False)
            assert "ResolutionDrift" in (r_stale.stdout + r_stale.stderr), r_stale.stdout + r_stale.stderr
            print("PASS 8: empty section mode, build_mode flip refusal, and stale-section freshness")
        finally:
            chmod_tree_writable(root)

    print("PASS test-qpk-build-mode: all #1355 build_mode ownership checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
