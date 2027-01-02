#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for #1272 per-user content-addressed store, Lock v5, and global mode.

Verifies:
  1. Two projects sharing `$QUICKPACK_HOME/store/` execute a package build ONCE, reuse
     `store/built/<build_key>/` via handle-based CoW clone (independent inodes), and produce
     byte-identical portable Lock v5 `quickpack.lock` (`version: 5`, no post-build `sha256:`,
     zero `$QUICKPACK_HOME/store` paths in manifest, lockfile, `qpk path`, or `qpk run` env).
  2. Mutating a file in Project A's `.quickpack/` does NOT mutate `$QUICKPACK_HOME/store/` or
     Project B, and causes `qpk verify` in Project A to fail closed via `.quickpack/.qpk-receipt`.
  3. Deleting `.quickpack/.qpk-receipt` for a built package causes `qpk verify` to fail closed.
  4. Isolated scratch build (#1315 item 3 Option A): a detached background child spawned by a
     `build:` command writing late into its build directory never reaches `.quickpack/` or
     `store/built/<build_key>/tree/`, and `qpk verify` passes bit-for-bit.
  5. `--local` opts out of `$QUICKPACK_HOME/store/` completely (nothing written to `store/`).
  6. `--rebuild` ignores `store/built/<build_key>`, executes the build fresh, updates the
     project's `.quickpack/.qpk-receipt`, and refreshes `store/built/`. With the name of a
     package, only that package and what it needs are built again.
  7. `-g` / `--global` (`add -g`, `install -g`, `list -g`, `verify -g`, `path -g`) works from
     an empty directory with no local `quickpack.yaml`, and `qpk path -g` prints
     `$QUICKPACK_HOME/global/.quickpack/...` (never `$QUICKPACK_HOME/store/...`).
  8. Store tamper detection (#1877): a damaged `store/built/` or `store/src/` entry is never used.
     `qpk install` names the package, gets or builds it again and replaces the entry; with
     `--offline` it fails with `StoreCorrupted`, names the package and changes nothing. Two
     installs that find the same damaged entry at once both succeed.
  9. `qpk store path` and `qpk store gc [--dry-run] [--all]` sweep orphan `.staging/` dirs,
     retain entries referenced by CWD + `$QUICKPACK_HOME/global/`, and remove everything on `--all`.
 10. Lockfile v4 -> v5 policy matrix:
     - `verify`, `install --frozen`, `run` refuse v4 with migration hint, and no rollback leads to it;
     - `list`, `tree` allow v4;
     - `lock` and `install` rewrite v4 -> v5 and print a one-line migration notice.
 11. Concurrent `qpk install` + `qpk store gc` under `flock` complete cleanly with zero
     corruption and passing `qpk verify`.
 12. Pre-fetch `store/src` fast path (B1): a tampered lockfile with `prepared_sha256` edited
     in one project cannot poison `store/built/` for an honest project using `source: url`.
 13. Non-built package receipt refusal (B2): a forged `.quickpack/.qpk-receipt` entry cannot
     override `prepared_sha256` for a source-only (non-built) package.
 14. Dropping `build:` on a package then running filtered `qpk install <pkg>` prunes the
     stale `.qpk-receipt` entry cleanly so `verifyGenerationEntries` and `qpk verify` pass.
 15. Store marker `key == dir name` check: moving a valid `store/built/<keyA>` entry to
     `store/built/<keyB>` is never used when an install wants `<keyB>`; the install builds again.
"""

import concurrent.futures
import hashlib
import http.server
import io
import os
import shutil
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path


MIT_LICENSE = (
    "MIT License\n\n"
    "Copyright (c) 2026 Fixture Authors\n\n"
    "Permission is hereby granted, free of charge, to any person obtaining a copy\n"
    "of this software and associated documentation files (the \"Software\"), to deal\n"
    "in the Software without restriction.\n"
)


def run_qpk(qpk: str, args: list[str], cwd: Path, env: dict[str, str], check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [qpk, *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"qpk {' '.join(args)} failed (rc={proc.returncode}) in {cwd}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def make_env(qpk_home: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["QUICKPACK_HOME"] = str(qpk_home)
    env["QUICKSILVER_ENDPOINT"] = "cpu"
    env.pop("QPK_DEVICE", None)
    return env


SHLIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
SHLIB_BYTES = (
    b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01\x00\x00\x00\x00\x06\x00\x00\x00"
    if sys.platform == "darwin"
    else (b"\x7fELF\x02\x01" + b"\x00" * 10 + b"\x03" + b"\x00" * 47)
)


def emit_shlib_cmd(rel_stem: str) -> str:
    # Double-escaped for YAML double-quoted `build: "..."` strings so sh receives `\ooo`.
    octal = "".join(f"\\\\{b:03o}" for b in SHLIB_BYTES)
    return f"printf '{octal}' > {rel_stem}{SHLIB_EXT}"


def make_buildable_pkg(pkg_dir: Path, counter_file: Path, tag: str = "v1") -> None:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "LICENSE").write_text(MIT_LICENSE)
    (pkg_dir / "src.txt").write_text(f"source-{tag}\n")
    (pkg_dir / "quickpack.yaml").write_text(
        f"package:\n"
        f"  name: demobuild\n"
        f"  version: 0.1.0\n"
        f"  license: MIT\n"
        f"entrypoints:\n"
        f"  default:\n"
        f"    library: out/libdemo{{ext}}\n"
        f"    build: \"mkdir -p out && {emit_shlib_cmd('out/libdemo')} && echo built-{tag}-$(date +%s%N) > out/artifact.txt && echo x >> {counter_file}\"\n"
    )


def write_project_manifest(proj_dir: Path, name: str, pkg_dir: Path) -> None:
    proj_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "quickpack.yaml").write_text(
        f"package:\n"
        f"  name: {name}\n"
        f"  version: 0.1.0\n"
        f"  license: MIT\n"
        f"scripts:\n"
        f"  dumpenv: \"env\"\n"
        f"libs:\n"
        f"  demobuild:\n"
        f"    source: path\n"
        f"    path: {pkg_dir}\n"
    )


def count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    return len([ln for ln in p.read_text().splitlines() if ln.strip()])


def make_writable_tree(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o700)
        for fn in filenames:
            fp = Path(dirpath) / fn
            if not fp.is_symlink():
                os.chmod(fp, 0o600)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test-qpk-global-store.py <path-to-qpk>", file=sys.stderr)
        return 2
    qpk = str(Path(sys.argv[1]).resolve())

    with tempfile.TemporaryDirectory(prefix="qpk-global-store-") as td:
        root = Path(td).resolve()
        qpk_home = root / "home"
        env = make_env(qpk_home)

        pkg_dir = root / "pkg-demobuild"
        counter = root / "build.count"
        make_buildable_pkg(pkg_dir, counter)

        # ── 1. Two projects share store/src and store/built: build runs ONCE ──
        proj_a = root / "proj-a"
        proj_b = root / "proj-b"
        write_project_manifest(proj_a, "shared-app", pkg_dir)
        write_project_manifest(proj_b, "shared-app", pkg_dir)

        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_a, env)
        run_qpk(qpk, ["approve", "demobuild", "--endpoint", "cpu"], proj_a, env)
        r_a = run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_a, env)
        assert count_lines(counter) == 1, f"expected 1 build, got {count_lines(counter)}"

        # Lock v5 checks: version: 5, prepared_sha256 present, NO post-build sha256:, NO store path.
        lock_a = (proj_a / "quickpack.lock").read_text()
        assert "\nversion: 5\n" in lock_a, lock_a
        assert "prepared_sha256:" in lock_a, lock_a
        assert "\n        sha256:" not in lock_a, f"v5 lock must not emit post-build sha256:\n{lock_a}"
        assert str(qpk_home / "store") not in lock_a, f"store path leaked into lock:\n{lock_a}"
        assert (proj_a / ".quickpack" / ".qpk-receipt").is_file(), "missing .quickpack/.qpk-receipt"

        # Project B installs the same dependency: reuses global permit + store/built -> 0 new builds!
        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_b, env)
        r_b = run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_b, env)
        assert count_lines(counter) == 1, f"expected cached build reuse (still 1), got {count_lines(counter)}"
        assert "materialized from shared store" in (r_b.stdout + r_b.stderr), r_b.stderr

        lock_b = (proj_b / "quickpack.lock").read_text()
        assert lock_a == lock_b, f"portable v5 locks diverged!\nA:\n{lock_a}\nB:\n{lock_b}"

        # Independent inodes (CoW clone or copy — NEVER hard link or symlink out of project).
        art_a = proj_a / ".quickpack" / "libs" / "demobuild" / "out" / "artifact.txt"
        art_b = proj_b / ".quickpack" / "libs" / "demobuild" / "out" / "artifact.txt"
        assert art_a.read_text() == art_b.read_text(), "built artifact content mismatch"
        st_a, st_b = os.lstat(art_a), os.lstat(art_b)
        assert not stat.S_ISLNK(st_a.st_mode) and not stat.S_ISLNK(st_b.st_mode)
        assert st_a.st_ino != st_b.st_ino, "projects must NOT share hard-linked inodes"
        assert st_a.st_nlink == 1 and st_b.st_nlink == 1, "projects must NOT use hard links"

        # Path-isolation invariant across `qpk path` and `qpk run` env.
        p_out = run_qpk(qpk, ["path", "demobuild"], proj_a, env).stdout.strip()
        assert p_out == ".quickpack/libs/demobuild", f"unexpected qpk path: {p_out}"
        env_out = run_qpk(qpk, ["run", "--endpoint", "cpu", "dumpenv"], proj_a, env).stdout
        assert str(qpk_home / "store") not in env_out, f"store path leaked into qpk run env:\n{env_out}"

        # Verify passes in both projects.
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_a, env)
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_b, env)
        print("PASS 1: shared store single build, CoW isolation, byte-identical v5 locks, path isolation")

        # ── 2 & 3. Project mutation caught via .qpk-receipt; deleting receipt fails closed ──
        orig_art = art_a.read_text()
        art_a.write_text("tampered-in-project-a\n")
        # Project B and store are completely unaffected!
        assert art_b.read_text() == orig_art, "mutating project A mutated project B!"
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_b, env)
        bad_va = run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_a, env, check=False)
        assert bad_va.returncode != 0, "qpk verify should fail on tampered built file"

        # Restore file, then delete `.qpk-receipt` -> verify must STILL fail closed!
        art_a.write_text(orig_art)
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_a, env)
        (proj_a / ".quickpack" / ".qpk-receipt").unlink()
        bad_norec = run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_a, env, check=False)
        assert bad_norec.returncode != 0, "qpk verify should fail closed when .qpk-receipt is deleted"
        print("PASS 2-3: CoW mutation isolation + receipt tamper/deletion fail-closed")

        # ── 4. Isolated scratch build (#1315 item 3 Option A): setsid detached child late-write ──
        late_pkg = root / "pkg-late-child"
        late_pkg.mkdir()
        (late_pkg / "LICENSE").write_text(MIT_LICENSE)
        late_marker = root / "detached-child-ran"
        late_spawner = root / "spawn-late-child.py"
        # Spawn a child in its OWN session (setsid / start_new_session=True) so it survives the
        # build runner's process-group kill. It keeps an ALREADY-OPEN writable fd to
        # `out/late_drop.txt` (which even chmod 0444 cannot block on the same inode!) AND holds
        # `build_work` as its CWD. After `qpk install` finishes, it writes `"LATE\n"` to that fd,
        # attempts to create `out/late_drop2.txt`, and writes `late_marker` to prove it ran.
        # Only copying `build_work` -> fresh-inode `build_clean` blocks this late write.
        late_spawner.write_text(
            "import os, pathlib, subprocess, sys, time\n"
            "if len(sys.argv) == 2 and sys.argv[1] == '--child':\n"
            "    time.sleep(0.35)\n"
            "    os.write(3, b'LATE\\n')\n"
            "    os.close(3)\n"
            "    try:\n"
            "        pathlib.Path('out/late_drop2.txt').write_text('LATE2\\n')\n"
            "    except OSError:\n"
            "        pass\n"
            "    pathlib.Path(os.environ['LATE_MARKER']).write_text('ran\\n')\n"
            "else:\n"
            "    pathlib.Path('out').mkdir(parents=True, exist_ok=True)\n"
            "    pathlib.Path('out/ok.txt').write_text('ok\\n')\n"
            f"    pathlib.Path('out/liblate{SHLIB_EXT}').write_bytes({SHLIB_BYTES!r})\n"
            "    fd = os.open('out/late_drop.txt', os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)\n"
            "    if fd != 3:\n"
            "        os.dup2(fd, 3)\n"
            "        os.close(fd)\n"
            "    os.set_inheritable(3, True)\n"
            "    env_c = dict(os.environ)\n"
            "    env_c['LATE_MARKER'] = sys.argv[1]\n"
            "    subprocess.Popen(\n"
            "        [sys.executable, __file__, '--child'],\n"
            "        pass_fds=(3,),\n"
            "        start_new_session=True,\n"
            "        stdin=subprocess.DEVNULL,\n"
            "        stdout=subprocess.DEVNULL,\n"
            "        stderr=subprocess.DEVNULL,\n"
            "        env=env_c,\n"
            "    )\n"
            "    os.close(3)\n"
        )
        (late_pkg / "quickpack.yaml").write_text(
            "package:\n"
            "  name: latepkg\n"
            "  version: 0.1.0\n"
            "  license: MIT\n"
            "entrypoints:\n"
            "  default:\n"
            "    library: out/liblate{ext}\n"
            f"    build: \"'{sys.executable}' '{late_spawner}' '{late_marker}'\"\n"
        )
        proj_late = root / "proj-late"
        proj_late.mkdir()
        (proj_late / "quickpack.yaml").write_text(
            f"package:\n  name: late-app\n  version: 0.1.0\n  license: MIT\n"
            f"libs:\n  latepkg:\n    source: path\n    path: {late_pkg}\n"
        )
        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_late, env)
        run_qpk(qpk, ["approve", "latepkg", "--endpoint", "cpu"], proj_late, env)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_late, env)
        # Wait for the setsid child to actually execute after qpk install returned.
        deadline = time.monotonic() + 5.0
        while not late_marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert late_marker.exists(), "setsid detached build child did not run after build exit"
        drop_file = proj_late / ".quickpack" / "libs" / "latepkg" / "out" / "late_drop.txt"
        assert drop_file.read_text() == "", f"setsid child wrote through open fd into .quickpack: {drop_file.read_text()!r}"
        assert not (proj_late / ".quickpack" / "libs" / "latepkg" / "out" / "late_drop2.txt").exists(), \
            "setsid child created late_drop2.txt inside .quickpack/!"
        # Also verify no late write reached any entry under store/built/.
        for p in (qpk_home / "store" / "built").rglob("late_drop.txt"):
            assert p.read_text() == "", f"setsid child corrupted store/built entry via open fd: {p}"
        for p in (qpk_home / "store" / "built").rglob("late_drop2.txt"):
            raise AssertionError(f"setsid child escaped into shared store: {p}")
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_late, env)
        print("PASS 4: isolated scratch build blocks setsid detached child late writes (including open fd)")

        # ── 4b. A child that makes its folders below $HOME again and again, as Python does for its cache ──
        home_pkg = root / "pkg-home-child"
        home_pkg.mkdir()
        (home_pkg / "LICENSE").write_text(MIT_LICENSE)
        home_stop = root / "home-child-stop"
        home_done = root / "home-child-done"
        home_spawner = root / "spawn-home-child.py"
        home_spawner.write_text(
            "import os, pathlib, subprocess, sys, time\n"
            f"stop, done = pathlib.Path({str(home_stop)!r}), pathlib.Path({str(home_done)!r})\n"
            "if sys.argv[1:] == ['--child']:\n"
            "    late = os.path.join(os.environ['HOME'], 'late', 'cache')\n"
            "    end = time.monotonic() + 60\n"
            "    made = 0\n"
            "    while not stop.exists() and time.monotonic() < end:\n"
            "        try:\n"
            "            if not os.path.isdir(late):\n"
            "                os.makedirs(late, exist_ok=True)\n"
            "                made += 1\n"
            "        except OSError:\n"
            "            pass\n"
            "    part = done.with_name(done.name + '.part')\n"
            "    part.write_text(str(made))\n"
            "    os.replace(part, done)\n"
            "else:\n"
            "    os.mkdir('out')\n"
            f"    pathlib.Path('out/libhome{SHLIB_EXT}').write_bytes({SHLIB_BYTES!r})\n"
            "    subprocess.Popen([sys.executable, __file__, '--child'], start_new_session=True,\n"
            "        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            "    while not os.path.isdir(os.path.join(os.environ['HOME'], 'late', 'cache')):\n"
            "        time.sleep(0.01)\n"
        )
        (home_pkg / "quickpack.yaml").write_text(
            "package:\n  name: homepkg\n  version: 0.1.0\n  license: MIT\n"
            "entrypoints:\n  default:\n    library: out/libhome{ext}\n"
            f"    build: \"'{sys.executable}' '{home_spawner}'\"\n"
        )
        proj_home = root / "proj-home-child"
        proj_home.mkdir()
        (proj_home / "quickpack.yaml").write_text(
            f"package:\n  name: home-app\n  version: 0.1.0\n  license: MIT\n"
            f"libs:\n  homepkg:\n    source: path\n    path: {home_pkg}\n"
        )
        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_home, env)
        run_qpk(qpk, ["approve", "homepkg", "--endpoint", "cpu"], proj_home, env)
        try:
            run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_home, env)
        finally:
            home_stop.write_text("")
        deadline = time.monotonic() + 30.0
        while not home_done.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert int(home_done.read_text()) >= 2, "the child did not make its folder again after qpk removed it"
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_home, env)
        run_qpk(qpk, ["gc"], proj_home, env)
        left = [p.name for p in (proj_home / ".qpk-history").iterdir() if p.name != ".lock"]
        assert left == [], f"a build child left folders that qpk gc keeps: {left}"
        print("PASS 4b: a build child that lives on cannot put a folder into the installed packages")

        # ── 5. `--local` bypasses `$QUICKPACK_HOME/store/` completely ──
        local_home = root / "home-local"
        local_env = make_env(local_home)
        proj_local = root / "proj-local"
        write_project_manifest(proj_local, "local-app", pkg_dir)
        run_qpk(qpk, ["lock", "--local", "--endpoint", "cpu"], proj_local, local_env)
        run_qpk(qpk, ["approve", "demobuild", "--endpoint", "cpu"], proj_local, local_env)
        run_qpk(qpk, ["install", "--local", "--endpoint", "cpu"], proj_local, local_env)
        assert not (local_home / "store").exists(), "--local must not create or populate $QUICKPACK_HOME/store/"
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_local, local_env)
        print("PASS 5: --local bypasses shared store completely")

        # ── 6. `--rebuild` forces fresh build and refreshes receipt + store ──
        before_builds = count_lines(counter)
        before_art = art_b.read_text()
        time.sleep(0.05)
        run_qpk(qpk, ["install", "--rebuild", "--endpoint", "cpu"], proj_b, env)
        assert count_lines(counter) == before_builds + 1, "--rebuild did not run build fresh"
        assert art_b.read_text() != before_art, "--rebuild did not update project artifact"
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_b, env)
        print("PASS 6: --rebuild forces fresh build and updates project receipt + store")

        # ── 6b. `install <name> --rebuild` builds only that package and what it needs ──
        rb_counts = {name: root / f"{name}.count" for name in ("rbnamed", "rbneeded", "rbother")}

        def path_libs(*names: str) -> str:
            return "libs:\n" + "".join(f"  {n}:\n    source: path\n    path: {root / f'pkg-{n}'}\n" for n in names)

        for name, count in rb_counts.items():
            pkg = root / f"pkg-{name}"
            pkg.mkdir()
            (pkg / "LICENSE").write_text(MIT_LICENSE)
            build = f"mkdir -p out && {emit_shlib_cmd('out/librb')} && echo x >> {count} && cp {count} out/artifact.txt"
            (pkg / "quickpack.yaml").write_text(
                f"package:\n  name: {name}\n  version: 0.1.0\n  license: MIT\n"
                f"entrypoints:\n  default:\n    library: out/librb{{ext}}\n    build: \"{build}\"\n"
                + (path_libs("rbneeded") if name == "rbnamed" else "")
            )
        proj_rb = root / "proj-rebuild-one"
        proj_rb.mkdir()
        (proj_rb / "quickpack.yaml").write_text(
            "package:\n  name: rebuild-app\n  version: 0.1.0\n  license: MIT\n" + path_libs("rbnamed", "rbother")
        )

        def rb_state() -> dict[str, tuple[int, int, str]]:
            """For each package: how often it was built, the build that is installed, its receipt entry."""
            receipt = (proj_rb / ".quickpack" / ".qpk-receipt").read_text()
            state = {}
            for name, count in rb_counts.items():
                entry = re.search(rf'^  "?libs/{name}"?:\n(?:    .*\n)+', receipt, re.M)
                assert entry, receipt
                installed = count_lines(proj_rb / ".quickpack" / "libs" / name / "out" / "artifact.txt")
                state[name] = (count_lines(count), installed, entry.group(0))
            return state

        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_rb, env)
        for name in rb_counts:
            run_qpk(qpk, ["approve", name, "--endpoint", "cpu"], proj_rb, env)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_rb, env)
        first = rb_state()
        assert all(s[:2] == (1, 1) for s in first.values()), first
        run_qpk(qpk, ["install", "rbnamed", "--rebuild", "--endpoint", "cpu"], proj_rb, env)
        second = rb_state()
        for name in ("rbnamed", "rbneeded"):
            assert second[name][:2] == (2, 2) and second[name][2] != first[name][2], (name, first, second)
        assert second["rbother"] == first["rbother"], (first, second)
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_rb, env)
        print("PASS 6b: install <name> --rebuild builds only that package and what it needs")

        # ── 7. `-g` / `--global` works from an empty directory ──
        empty_dir = root / "empty-cwd"
        empty_dir.mkdir()
        run_qpk(qpk, ["add", "-g", f"path:{pkg_dir}", "--kind", "lib", "--name", "demobuild", "--endpoint", "cpu"], empty_dir, env)
        run_qpk(qpk, ["install", "-g", "--endpoint", "cpu"], empty_dir, env)
        g_list = run_qpk(qpk, ["list", "-g", "--endpoint", "cpu"], empty_dir, env).stdout + \
            run_qpk(qpk, ["list", "-g", "--endpoint", "cpu"], empty_dir, env).stderr
        assert "demobuild" in g_list, g_list
        run_qpk(qpk, ["verify", "-g", "--endpoint", "cpu"], empty_dir, env)
        g_path = run_qpk(qpk, ["path", "-g", "demobuild"], empty_dir, env).stdout.strip()
        expected_g_path = str(qpk_home / "global" / ".quickpack" / "libs" / "demobuild")
        assert g_path == expected_g_path, f"unexpected qpk path -g: {g_path} != {expected_g_path}"
        assert str(qpk_home / "store") not in g_path, "qpk path -g leaked store path"
        assert Path(g_path).is_dir()
        print("PASS 7: -g/--global add/install/list/verify/path from empty CWD")

        # ── 8 & 9. Store tamper detection -> StoreCorrupted -> healed by `qpk store gc` ──
        store_path_out = run_qpk(qpk, ["store", "path"], empty_dir, env).stdout.strip()
        assert store_path_out == str(qpk_home / "store"), store_path_out
        # The receipt names the two entries that a "shared-app" project uses.
        receipt_b = (proj_b / ".quickpack" / ".qpk-receipt").read_text()

        def receipt_entry(bucket: str, field: str) -> Path:
            m = re.search(field + r':\s*"?([0-9a-f]{64})"?', receipt_b)
            assert m, receipt_b
            return qpk_home / "store" / bucket / m.group(1)

        demobuild_built = receipt_entry("built", "build_key")
        demobuild_src = receipt_entry("src", "prepared_sha256")
        assert demobuild_built.is_dir() and demobuild_src.is_dir()

        def damage(entry: Path, rel: str) -> None:
            make_writable_tree(entry)
            (entry / "tree" / rel).write_text("CORRUPTED-STORE-BYTES\n")

        def locked_project(name: str) -> Path:
            proj = root / name
            write_project_manifest(proj, "shared-app", pkg_dir)
            # The lock of a finished install: `build_mode: build`, so `--offline` reads the built entry too.
            shutil.copy(proj_b / "quickpack.lock", proj / "quickpack.lock")
            return proj

        for label, entry, rel, builds in (
            ("built", demobuild_built, "out/artifact.txt", 1),
            ("src", demobuild_src, "src.txt", 0),
        ):
            p_off, p_on, p_next = (locked_project(f"proj-dmg-{label}-{n}") for n in ("off", "on", "next"))
            damage(entry, rel)
            r = run_qpk(qpk, ["install", "--offline", "--endpoint", "cpu"], p_off, env, check=False)
            out = r.stdout + r.stderr
            assert r.returncode != 0 and "StoreCorrupted" in out, out
            assert "stored copy of 'demobuild' is damaged" in out and "without `--offline`" in out, out
            assert (entry / "tree" / rel).read_text() == "CORRUPTED-STORE-BYTES\n", "--offline must not change the store"

            before = count_lines(counter)
            r = run_qpk(qpk, ["install", "--endpoint", "cpu"], p_on, env)
            assert "stored copy of 'demobuild' is damaged" in r.stdout + r.stderr, r.stderr
            assert count_lines(counter) == before + builds, f"{label}: {count_lines(counter)} builds, before {before}"
            run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_on, env)

            # The replaced entry passes the full digest check of an offline install, without a build.
            r = run_qpk(qpk, ["install", "--offline", "--endpoint", "cpu"], p_next, env)
            assert "damaged" not in r.stdout + r.stderr, r.stderr
            assert count_lines(counter) == before + builds
            run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_next, env)

            # The same project again: it was installed before the damage.
            damage(entry, rel)
            r = run_qpk(qpk, ["install", "--endpoint", "cpu"], p_next, env)
            assert "stored copy of 'demobuild' is damaged" in r.stdout + r.stderr, r.stderr
            assert count_lines(counter) == before + 2 * builds
            run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_next, env)

        # `--rebuild` skips the built entry but still reads the source entry.
        damage(demobuild_src, "src.txt")
        run_qpk(qpk, ["install", "--rebuild", "--endpoint", "cpu"], p_on, env)
        assert (demobuild_src / "tree" / "src.txt").read_text() == "source-v1\n"

        # Two projects install the same damaged package at once: both succeed, and the entry is good after.
        pair = [locked_project(f"proj-dmg-pair-{i}") for i in range(2)]
        checker = locked_project("proj-dmg-pair-check")

        def install_at(barrier: threading.Barrier, proj: Path) -> subprocess.CompletedProcess[str]:
            barrier.wait()
            return run_qpk(qpk, ["install", "--endpoint", "cpu"], proj, env)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for _ in range(12):
                for entry, rel in ((demobuild_built, "out/artifact.txt"), (demobuild_src, "src.txt")):
                    for proj in (*pair, checker):
                        run_qpk(qpk, ["clean"], proj, env)
                    damage(entry, rel)
                    barrier = threading.Barrier(2)
                    for f in [ex.submit(install_at, barrier, p) for p in pair]:
                        f.result()
                    run_qpk(qpk, ["install", "--offline", "--endpoint", "cpu"], checker, env)
        for proj in pair:
            run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj, env)

        # `qpk store gc` removes a damaged entry too.
        proj_c = locked_project("proj-c")
        damage(demobuild_built, "out/artifact.txt")

        # Also plant an orphan staging dir to verify gc sweeps it.
        orphan_stg = qpk_home / "store" / ".staging" / "s-orphan-test"
        orphan_stg.mkdir(parents=True)
        (orphan_stg / "junk").write_text("orphan\n")

        dry_gc = run_qpk(qpk, ["store", "gc", "--dry-run"], empty_dir, env)
        assert orphan_stg.exists(), "--dry-run must not delete staging dir"
        assert demobuild_built.exists(), "--dry-run must not delete corrupted entry"
        assert "would remove" in (dry_gc.stdout + dry_gc.stderr)

        real_gc = run_qpk(qpk, ["store", "gc"], empty_dir, env)
        assert not orphan_stg.exists(), "gc must sweep orphan staging dir"
        assert not demobuild_built.exists(), "gc must remove corrupted built entry"
        # After gc healed the store, Project C installs cleanly!
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_c, env)
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_c, env)

        # `qpk store gc --all` removes every src and built entry.
        run_qpk(qpk, ["store", "gc", "--all"], empty_dir, env)
        assert list((qpk_home / "store" / "src").iterdir()) == []
        assert list((qpk_home / "store" / "built").iterdir()) == []
        print("PASS 8-9: store tamper detection, store path, store gc [--dry-run] [--all]")

        # ── 10. Lockfile v4 -> v5 refusal & migration matrix ──
        proj_v4 = root / "proj-v4"
        write_project_manifest(proj_v4, "v4-mig-app", pkg_dir)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_v4, env)
        v5_text = (proj_v4 / "quickpack.lock").read_text()
        # Craft a valid main-installed v4 lockfile for a built package:
        # `version: 4`, no `build_mode:` / `built:`, `sha256:` = built tree digest,
        # `prepared_sha256:` = pre-build digest, mirrored in `.quickpack/.qpk-lock` and no `.qpk-receipt`.
        receipt_txt = (proj_v4 / ".quickpack/.qpk-receipt").read_text()
        m_built_hex = re.search(r'built_tree_sha256:\s*"?([0-9a-f]{64})"?', receipt_txt)
        assert m_built_hex, receipt_txt
        built_v4_digest = f"sha256-tree-v2:{m_built_hex.group(1)}"
        v4_text = (
            v5_text.replace("version: 5\n", "version: 4\n")
            .replace("    build_mode: build\n", "")
            .replace("    build_mode: no-build\n", "")
            .replace("        built: true\n", "")
            .replace(
                "        prepared_sha256:",
                f"        sha256: {built_v4_digest}\n        prepared_sha256:",
            )
        )
        (proj_v4 / "quickpack.lock").write_text(v4_text)
        (proj_v4 / ".quickpack/.qpk-lock").write_text(v4_text)
        (proj_v4 / ".quickpack/.qpk-receipt").unlink()

        # Strict commands refuse v4 with LegacyLockfile + migration hint.
        for strict_args in (
            ["verify", "--endpoint", "cpu"],
            ["install", "--frozen", "--endpoint", "cpu"],
            ["run", "--endpoint", "cpu", "dumpenv"],
        ):
            r = run_qpk(qpk, strict_args, proj_v4, env, check=False)
            out = r.stdout + r.stderr
            assert r.returncode != 0, f"expected v4 refusal for {strict_args}: {out}"
            assert "v4 lockfile" in out and "migrate to v5" in out, f"missing v4 hint for {strict_args}: {out}"

        # Read-only inspect commands (`list`, `tree`, `licenses`) allow v4 (even with built dep!).
        run_qpk(qpk, ["list", "--endpoint", "cpu"], proj_v4, env)
        run_qpk(qpk, ["tree"], proj_v4, env)
        r_lic = run_qpk(qpk, ["licenses", "--endpoint", "cpu"], proj_v4, env)
        lic_out = r_lic.stdout + r_lic.stderr
        assert "MISMATCH" not in lic_out, f"v4 licenses should verify cleanly without store mismatch:\n{lic_out}"
        assert "demobuild" in lic_out, f"v4 licenses missing demobuild:\n{lic_out}"
        # A v4 lock has no `resolution`, and notices are published, so they wait for the migration.
        r_not = run_qpk(qpk, ["notices", "--endpoint", "cpu"], proj_v4, env, check=False)
        not_out = r_not.stdout + r_not.stderr
        assert r_not.returncode != 0 and "qpk cannot confirm the entries" in not_out, f"v4 notices:\n{not_out}"

        # Mutating command (`lock`) rewrites v4 -> v5 and prints one-line migration notice.
        r_mig = run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_v4, env)
        mig_out = r_mig.stdout + r_mig.stderr
        assert "migrated quickpack.lock from v4 to v5" in mig_out, mig_out
        v5_mig = (proj_v4 / "quickpack.lock").read_text()
        assert "\nversion: 5\n" in v5_mig
        # The v4 lock had a built package, so the section keeps builds (#1801).
        assert "\n    build_mode: build\n" in v5_mig and "\n        built: true\n" in v5_mig, v5_mig
        r_new = run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_v4, env)
        assert "will not go back to the version that is replaced now: an older qpk wrote its lock" in r_new.stderr, r_new.stderr
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_v4, env)
        r_not = run_qpk(qpk, ["notices", "--endpoint", "cpu"], proj_v4, env)
        assert "demobuild" in r_not.stdout, f"notices after the migration:\n{r_not.stdout}{r_not.stderr}"
        # The v4 installation was the only older one.
        r_back = run_qpk(qpk, ["rollback"], proj_v4, env, check=False)
        assert r_back.returncode != 0 and "NoPreviousInstallation" in r_back.stderr, r_back.stderr
        print("PASS 10: Lockfile v4 -> v5 refusal, read-only allow, and rewrite migration notice")

        # ── 11. Concurrent `qpk install` + `qpk store gc` under flock ──
        conc_projs = []
        for idx in range(4):
            cp = root / f"proj-conc-{idx}"
            write_project_manifest(cp, "shared-app", pkg_dir)
            run_qpk(qpk, ["lock", "--endpoint", "cpu"], cp, env)
            conc_projs.append(cp)

        def worker(idx: int) -> None:
            if idx == 4:
                run_qpk(qpk, ["store", "gc"], empty_dir, env)
            else:
                run_qpk(qpk, ["install", "--endpoint", "cpu"], conc_projs[idx], env)
                run_qpk(qpk, ["verify", "--endpoint", "cpu"], conc_projs[idx], env)

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            futs = [ex.submit(worker, i) for i in range(5)]
            for f in futs:
                f.result()
        print("PASS 11: concurrent qpk install + qpk store gc under flock")

        # ── 12. B1: tampered lockfile cannot poison store/built via pre-fetch store/src hit ──
        served = root / "served"
        served.mkdir()

        def make_tar_gz(dest: Path, src_text: str) -> str:
            with tarfile.open(dest, "w:gz") as tf:
                for rel, content in (
                    ("pkg/LICENSE", MIT_LICENSE.encode()),
                    ("pkg/quickpack.yaml", b"package:\n  name: up\n  version: 0.1.0\n  license: MIT\n"),
                    ("pkg/src.txt", src_text.encode()),
                ):
                    ti = tarfile.TarInfo(name=rel)
                    ti.size = len(content)
                    ti.mode = 0o644
                    tf.addfile(ti, io.BytesIO(content))
            return hashlib.sha256(dest.read_bytes()).hexdigest()

        sha_v1 = make_tar_gz(served / "v1.tar.gz", "source-v1\n")
        sha_v2 = make_tar_gz(served / "v2.tar.gz", "source-v2\n")

        class QuietHandler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args, **kw):
                super().__init__(*args, directory=str(served), **kw)
            def log_message(self, format, *args):
                pass
            def do_GET(self):
                requested.append(self.path)
                super().do_GET()

        requested: list[str] = []
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler) as server:
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            base_url = f"http://127.0.0.1:{server.server_port}"
            try:
                b1_home = root / "home-b1"
                b1_env = make_env(b1_home)

                def write_url_proj(pdir: Path, name: str, tar_name: str, tar_sha: str) -> None:
                    pdir.mkdir(parents=True, exist_ok=True)
                    (pdir / "LICENSE").write_text(MIT_LICENSE)
                    (pdir / "quickpack.yaml").write_text(
                        f"package:\n"
                        f"  name: {name}\n"
                        f"  version: 0.1.0\n"
                        f"  license: MIT\n"
                        f"libs:\n"
                        f"  up:\n"
                        f"    source: url\n"
                        f"    url: {base_url}/{tar_name}\n"
                        f"    subdir: pkg\n"
                        f"    sha256: {tar_sha}\n"
                        f"    build: \"mkdir -p out && cp src.txt out/artifact.txt\"\n"
                    )

                p_v1 = root / "b1-p1"
                write_url_proj(p_v1, "b1-app", "v1.tar.gz", sha_v1)
                run_qpk(qpk, ["approve", "up", "--endpoint", "cpu"], p_v1, b1_env)
                run_qpk(qpk, ["install", "--endpoint", "cpu"], p_v1, b1_env)
                lock_v1 = (p_v1 / "quickpack.lock").read_text()
                m_prep_v1 = re.search(r"prepared_sha256:\s*(sha256-tree-v2:[0-9a-f]{64})", lock_v1)
                assert m_prep_v1, lock_v1
                prep_v1 = m_prep_v1.group(1)

                # P2 locks v2.tar.gz, edits ONLY prepared_sha256 to prep_v1, then installs.
                p_v2_tampered = root / "b1-p2"
                write_url_proj(p_v2_tampered, "b1-app", "v2.tar.gz", sha_v2)
                run_qpk(qpk, ["lock", "--endpoint", "cpu"], p_v2_tampered, b1_env)
                run_qpk(qpk, ["approve", "up", "--endpoint", "cpu"], p_v2_tampered, b1_env)
                lock_v2_txt = (p_v2_tampered / "quickpack.lock").read_text()
                tampered_lock = re.sub(
                    r"prepared_sha256:\s*sha256-tree-v2:[0-9a-f]{64}",
                    f"prepared_sha256: {prep_v1}",
                    lock_v2_txt,
                    count=1,
                )
                assert tampered_lock != lock_v2_txt
                (p_v2_tampered / "quickpack.lock").write_text(tampered_lock)
                run_qpk(qpk, ["install", "--endpoint", "cpu"], p_v2_tampered, b1_env)

                # P3 (honest v2 project) MUST build/receive source-v2, never poisoned source-v1!
                p_v2_honest = root / "b1-p3"
                write_url_proj(p_v2_honest, "b1-app", "v2.tar.gz", sha_v2)
                run_qpk(qpk, ["lock", "--endpoint", "cpu"], p_v2_honest, b1_env)
                run_qpk(qpk, ["install", "--endpoint", "cpu"], p_v2_honest, b1_env)
                got_art = (p_v2_honest / ".quickpack/libs/up/out/artifact.txt").read_text()
                assert got_art == "source-v2\n", f"B1 store poisoning: honest v2 project got {got_art!r}"
                run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_v2_honest, b1_env)

                # #1877: a damaged source copy of a downloaded package is downloaded again.
                src_v1 = b1_home / "store" / "src" / prep_v1.removeprefix("sha256-tree-v2:")
                damage(src_v1, "src.txt")
                run_qpk(qpk, ["clean"], p_v1, b1_env)
                requested.clear()
                r_dl = run_qpk(qpk, ["install", "--frozen", "--endpoint", "cpu"], p_v1, b1_env)
                assert "stored copy of 'up' is damaged" in r_dl.stdout + r_dl.stderr, r_dl.stderr
                assert requested == ["/v1.tar.gz"], requested
                assert (src_v1 / "tree" / "src.txt").read_text() == "source-v1\n"
                assert (p_v1 / "quickpack.lock").read_text() == lock_v1
                run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_v1, b1_env)

                # ── 12b. #2287: a package without a quickpack.yaml is downloaded once ──
                def raw_tar_gz(dest: Path, src_text: str) -> str:
                    with tarfile.open(dest, "w:gz") as tf:
                        for rel, content in (("pkg/LICENSE", MIT_LICENSE.encode()), ("pkg/src.txt", src_text.encode())):
                            ti = tarfile.TarInfo(name=rel)
                            ti.size = len(content)
                            ti.mode = 0o644
                            tf.addfile(ti, io.BytesIO(content))
                    return hashlib.sha256(dest.read_bytes()).hexdigest()

                raw_home = root / "home-raw"
                raw_env = make_env(raw_home)
                sha_r1 = raw_tar_gz(served / "r1.tar.gz", "source-r1\n")
                sha_r2 = raw_tar_gz(served / "r2.tar.gz", "source-r2\n")
                no_record = "does not say that its copy of 'up' comes from this source"
                artifact = ".quickpack/libs/up/out/artifact.txt"

                def install_again(project: Path, *flags: str) -> tuple[list[str], str]:
                    """The downloads and the output of an install into an empty project."""
                    run_qpk(qpk, ["clean"], project, raw_env)
                    requested.clear()
                    r = run_qpk(qpk, ["install", *flags, "--endpoint", "cpu"], project, raw_env)
                    run_qpk(qpk, ["verify", "--endpoint", "cpu"], project, raw_env)
                    return list(requested), r.stdout + r.stderr

                p_r1 = root / "raw-p1"
                write_url_proj(p_r1, "raw-app", "r1.tar.gz", sha_r1)
                run_qpk(qpk, ["approve", "up", "--endpoint", "cpu"], p_r1, raw_env)
                run_qpk(qpk, ["install", "--endpoint", "cpu"], p_r1, raw_env)
                lock_r1 = (p_r1 / "quickpack.lock").read_text()
                assert "adapter: raw_asset" in lock_r1, lock_r1
                prep_r1 = re.search(r"prepared_sha256:\s*sha256-tree-v2:([0-9a-f]{64})", lock_r1).group(1)
                for flags in ([], ["--frozen"], ["--offline"]):
                    got, _ = install_again(p_r1, *flags)
                    assert got == [], (flags, got)
                    assert (p_r1 / artifact).read_text() == "source-r1\n"
                    assert (p_r1 / "quickpack.lock").read_text() == lock_r1

                # A lock that names the source r2 and the prepared files of r1 gets nothing from the store.
                p_r2_tampered = root / "raw-p2"
                write_url_proj(p_r2_tampered, "raw-app", "r2.tar.gz", sha_r2)
                run_qpk(qpk, ["lock", "--endpoint", "cpu"], p_r2_tampered, raw_env)
                run_qpk(qpk, ["approve", "up", "--endpoint", "cpu"], p_r2_tampered, raw_env)
                lock_r2 = (p_r2_tampered / "quickpack.lock").read_text()
                (p_r2_tampered / "quickpack.lock").write_text(
                    re.sub(r"(prepared_sha256:\s*sha256-tree-v2:)[0-9a-f]{64}", rf"\g<1>{prep_r1}", lock_r2, count=1)
                )
                got, out = install_again(p_r2_tampered)
                # Nothing confirms this lock (#2077), so its digests do not choose files, and the right one comes back.
                assert got == ["/r2.tar.gz"] and "`prepared_sha256` of 'up' was not what qpk derives" in out, (got, out)
                assert (p_r2_tampered / artifact).read_text() == "source-r2\n"
                p_r2_honest = root / "raw-p3"
                write_url_proj(p_r2_honest, "raw-app", "r2.tar.gz", sha_r2)
                (p_r2_honest / "quickpack.lock").write_text(lock_r2)
                got, _ = install_again(p_r2_honest)
                assert got == [], got
                # The install also records the build, so compare with the project whose lock nobody changed.
                assert (p_r2_tampered / "quickpack.lock").read_text() == (p_r2_honest / "quickpack.lock").read_text()
                assert (p_r2_honest / artifact).read_text() == "source-r2\n"

                # Without a good record, a stored package is downloaded once more, and offline it is used as before.
                entry = raw_home / "store" / "src" / prep_r1
                for text in (None, "format=v1\n", "\0" * 5000):
                    entry.chmod(0o755)
                    (entry / "origin").chmod(0o644)
                    (entry / "origin").unlink()
                    if text is not None:
                        (entry / "origin").write_text(text)
                    got, _ = install_again(p_r1, "--offline")
                    assert got == [], got
                    got, out = install_again(p_r1, "--frozen")
                    assert got == ["/r1.tar.gz"] and no_record in out, (text, got, out)
                    got, out = install_again(p_r1, "--frozen")
                    assert got == [] and no_record not in out, (text, got, out)
                assert not list((raw_home / "store" / ".staging").iterdir())
            finally:
                server.shutdown()
                srv_thread.join()
        print("PASS 12: B1 tampered lockfile cannot poison store/built via pre-fetch store/src hit")
        print("PASS 12b: an adapted package is downloaded once, and only a matching record of the store saves the download")

        # ── 13. B2: forged .qpk-receipt entry cannot override lock for non-built package ──
        plain_pkg = root / "pkg-plain"
        plain_pkg.mkdir()
        (plain_pkg / "LICENSE").write_text(MIT_LICENSE)
        (plain_pkg / "data.txt").write_text("original-plain\n")
        (plain_pkg / "quickpack.yaml").write_text(
            "package:\n  name: plain\n  version: 0.1.0\n  license: MIT\n"
        )
        p_b2 = root / "proj-b2"
        p_b2.mkdir()
        (p_b2 / "LICENSE").write_text(MIT_LICENSE)
        (p_b2 / "quickpack.yaml").write_text(
            f"package:\n"
            f"  name: b2-app\n"
            f"  version: 0.1.0\n"
            f"  license: MIT\n"
            f"libs:\n"
            f"  plain:\n"
            f"    source: path\n"
            f"    path: {plain_pkg}\n"
        )
        run_qpk(qpk, ["install", "--endpoint", "cpu"], p_b2, env)
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_b2, env)
        b2_lock = (p_b2 / "quickpack.lock").read_text()
        m_plain_prep = re.search(r"prepared_sha256:\s*sha256-tree-v2:([0-9a-f]{64})", b2_lock)
        assert m_plain_prep, b2_lock
        plain_prep_hex = m_plain_prep.group(1)

        # Tamper installed file -> verify fails.
        installed_plain = p_b2 / ".quickpack/libs/plain"
        (installed_plain / "data.txt").write_text("TAMPERED-PLAIN\n")
        r_b2_fail1 = run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_b2, env, check=False)
        assert r_b2_fail1.returncode != 0

        # Compute sha256-tree-v2 of tampered tree and forge a .qpk-receipt entry for libs/plain.
        tree_entries = []
        for dp, dns, fns in os.walk(installed_plain):
            dns.sort()
            fns.sort()
            for d in dns:
                p = os.path.join(dp, d)
                tree_entries.append((os.path.relpath(p, installed_plain).replace(os.sep, "/"), "D", os.lstat(p).st_mode & 0o7757, p))
            for f in fns:
                p = os.path.join(dp, f)
                tree_entries.append((os.path.relpath(p, installed_plain).replace(os.sep, "/"), "F", os.lstat(p).st_mode & 0o7757, p))
        tree_entries.sort(key=lambda e: e[0])
        th = hashlib.sha256()
        for rel, kind, mode, p in tree_entries:
            if kind == "F":
                fh = hashlib.sha256(open(p, "rb").read()).hexdigest()
                th.update(f"F\0{rel}\0{mode:o}\0{fh}\n".encode())
            else:
                th.update(f"D\0{rel}\0{mode:o}\n".encode())
        forged_tree_hex = th.hexdigest()
        (p_b2 / ".quickpack/.qpk-receipt").write_text(
            "format: 1\n"
            "entries:\n"
            "  - kind: libs\n"
            "    name: plain\n"
            f"    build_key: {'a' * 64}\n"
            f"    prepared_sha256: {plain_prep_hex}\n"
            f"    built_tree_sha256: {forged_tree_hex}\n"
        )
        r_b2_forged = run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_b2, env, check=False)
        assert r_b2_forged.returncode != 0, (
            f"B2 forged .qpk-receipt bypassed verify for non-built package!\n"
            f"STDOUT:\n{r_b2_forged.stdout}\nSTDERR:\n{r_b2_forged.stderr}"
        )
        print("PASS 13: B2 forged .qpk-receipt refused for non-built package")

        # ── 14. N1: filtered install after a package drops its `build:` prunes stale receipt ──
        pa_dir = root / "n1-pa"
        pb_dir = root / "n1-pb"
        for d, nm in ((pa_dir, "pa"), (pb_dir, "pb")):
            d.mkdir()
            (d / "LICENSE").write_text(MIT_LICENSE)
            (d / "src.txt").write_text(f"{nm}-v1\n")
            (d / "quickpack.yaml").write_text(
                f"package:\n  name: {nm}\n  version: 0.1.0\n  license: MIT\n"
            )
        p_n1 = root / "proj-n1"
        p_n1.mkdir()
        (p_n1 / "LICENSE").write_text(MIT_LICENSE)
        (p_n1 / "quickpack.yaml").write_text(
            f"package:\n"
            f"  name: n1-app\n"
            f"  version: 0.1.0\n"
            f"  license: MIT\n"
            f"libs:\n"
            f"  pa:\n"
            f"    source: path\n"
            f"    path: {pa_dir}\n"
            f"    build: \"mkdir -p out && cp src.txt out/artifact.txt\"\n"
            f"  pb:\n"
            f"    source: path\n"
            f"    path: {pb_dir}\n"
        )
        run_qpk(qpk, ["lock", "--endpoint", "cpu"], p_n1, env)
        run_qpk(qpk, ["approve", "pa", "--endpoint", "cpu"], p_n1, env)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], p_n1, env)
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_n1, env)
        assert (p_n1 / ".quickpack/.qpk-receipt").exists()

        # Now pa drops its `build:` step (ships prebuilt file directly) and user runs filtered `qpk install pa`.
        (pa_dir / "out").mkdir()
        (pa_dir / "out/artifact.txt").write_text("prebuilt-v2\n")
        (p_n1 / "quickpack.yaml").write_text(
            f"package:\n"
            f"  name: n1-app\n"
            f"  version: 0.1.0\n"
            f"  license: MIT\n"
            f"libs:\n"
            f"  pa:\n"
            f"    source: path\n"
            f"    path: {pa_dir}\n"
            f"  pb:\n"
            f"    source: path\n"
            f"    path: {pb_dir}\n"
        )
        run_qpk(qpk, ["install", "pa", "--endpoint", "cpu"], p_n1, env)
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_n1, env)
        assert not (p_n1 / ".quickpack/.qpk-receipt").exists(), "stale receipt must be pruned when no built packages remain"
        assert (p_n1 / ".quickpack/libs/pa/out/artifact.txt").read_text() == "prebuilt-v2\n"

        # Also cover `qpk install --no-build pa` and `qpk update pa` pruning stale receipts on partial runs.
        (p_n1 / "quickpack.yaml").write_text(
            f"package:\n"
            f"  name: n1-app\n"
            f"  version: 0.1.0\n"
            f"  license: MIT\n"
            f"libs:\n"
            f"  pa:\n"
            f"    source: path\n"
            f"    path: {pa_dir}\n"
            f"    build: \"mkdir -p out && cp src.txt out/artifact.txt\"\n"
            f"  pb:\n"
            f"    source: path\n"
            f"    path: {pb_dir}\n"
        )
        run_qpk(qpk, ["approve", "pa", "--endpoint", "cpu"], p_n1, env)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], p_n1, env)
        assert (p_n1 / ".quickpack/.qpk-receipt").exists()
        run_qpk(qpk, ["install", "--no-build", "pa", "--endpoint", "cpu"], p_n1, env)
        assert not (p_n1 / ".quickpack/.qpk-receipt").exists()
        # Lock keeps `built: true`; verify fails closed on the unbuilt tree, and warm `--frozen` rebuilds it.
        v1 = run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_n1, env, check=False)
        assert v1.returncode != 0, f"expected verify to fail on unbuilt tree:\n{v1.stdout}\n{v1.stderr}"
        run_qpk(qpk, ["install", "--frozen", "--endpoint", "cpu"], p_n1, env)
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_n1, env)
        assert (p_n1 / ".quickpack/.qpk-receipt").exists()
        # `update pa` keeps the build of the unchanged `pa` (#1801). A changed `pa` is not built, and
        # its receipt entry goes.
        run_qpk(qpk, ["update", "pa", "--endpoint", "cpu"], p_n1, env)
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_n1, env)
        (pa_dir / "src.txt").write_text("pa-v2\n")
        r_upd = run_qpk(qpk, ["update", "pa", "--endpoint", "cpu"], p_n1, env)
        assert "pa is not built; run `qpk install --endpoint cpu`" in r_upd.stdout + r_upd.stderr, r_upd.stderr
        assert not (p_n1 / ".quickpack/.qpk-receipt").exists()
        v2 = run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_n1, env, check=False)
        assert v2.returncode != 0, f"expected verify to fail for a package that is not built:\n{v2.stdout}\n{v2.stderr}"
        run_qpk(qpk, ["approve", "pa", "--endpoint", "cpu"], p_n1, env)
        run_qpk(qpk, ["install", "--frozen", "--endpoint", "cpu"], p_n1, env)
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], p_n1, env)
        assert (p_n1 / ".quickpack/.qpk-receipt").exists()
        print("PASS 14: N1 partial install/no-build/update prunes stale .qpk-receipt cleanly")

        # ── 15. Marker key == dir name check (global_store.zig:330) ──
        # Produce two distinct valid store/built/<key> entries for the same `prepared_sha256`
        # (via consumer build: overrides), move valid <keyA> to <keyB>, and verify an install
        # wanting <keyB> refuses the entry (`marker key mismatch`) and builds again.
        home_k = root / "home-keycheck"
        env_k = make_env(home_k)
        proj_k1 = root / "proj-k1"
        proj_k1.mkdir()
        (proj_k1 / "quickpack.yaml").write_text(
            f"package:\n"
            f"  name: keycheck-1\n"
            f"  version: 0.1.0\n"
            f"  license: MIT\n"
            f"libs:\n"
            f"  demobuild:\n"
            f"    source: path\n"
            f"    path: {pkg_dir}\n"
            f"    build: \"mkdir -p out && {emit_shlib_cmd('out/libdemo')} && cp src.txt out/artifact.txt && echo k1 > out/tag.txt\"\n"
        )
        proj_k2 = root / "proj-k2"
        proj_k2.mkdir()
        (proj_k2 / "quickpack.yaml").write_text(
            f"package:\n"
            f"  name: keycheck-2\n"
            f"  version: 0.1.0\n"
            f"  license: MIT\n"
            f"libs:\n"
            f"  demobuild:\n"
            f"    source: path\n"
            f"    path: {pkg_dir}\n"
            f"    build: \"mkdir -p out && {emit_shlib_cmd('out/libdemo')} && cp src.txt out/artifact.txt && echo k2 > out/tag.txt\"\n"
        )
        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_k1, env_k)
        run_qpk(qpk, ["approve", "demobuild", "--endpoint", "cpu"], proj_k1, env_k)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_k1, env_k)

        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_k2, env_k)
        run_qpk(qpk, ["approve", "demobuild", "--endpoint", "cpu"], proj_k2, env_k)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_k2, env_k)

        m_k1 = re.search(r'build_key:\s*"?([0-9a-f]{64})"?', (proj_k1 / ".quickpack/.qpk-receipt").read_text())
        m_k2 = re.search(r'build_key:\s*"?([0-9a-f]{64})"?', (proj_k2 / ".quickpack/.qpk-receipt").read_text())
        assert m_k1 and m_k2, "missing build_key in receipts"
        key_a, key_b = m_k1.group(1), m_k2.group(1)
        assert key_a != key_b, "expected distinct build keys for distinct consumer build commands"

        built_root = home_k / "store" / "built"
        # Replace store/built/<key_b> with valid store/built/<key_a> (marker.key == key_a != key_b,
        # while marker.prepared_sha256 and tree hash still match).
        make_writable_tree(built_root / key_b)
        shutil.rmtree(built_root / key_b)
        os.rename(built_root / key_a, built_root / key_b)

        shutil.rmtree(proj_k2 / ".quickpack")
        r_bad_key = run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_k2, env_k)
        out_bad_key = r_bad_key.stdout + r_bad_key.stderr
        assert "marker key mismatch" in out_bad_key, out_bad_key
        assert (proj_k2 / ".quickpack/libs/demobuild/out/tag.txt").read_text() == "k2\n", "used the build of another key"
        assert f"build_key={key_b}\n" in (built_root / key_b / "marker").read_text()
        print("PASS 15: moved store/built/<key> entry refused (marker key mismatch) and built again")

        # ── 16. Built shared-library verifier (#1315) still holds on a store/built hit ──
        # Build `demobuild` cleanly into a fresh store (`proj_shlib_a`), then replace
        # `store/built/<key>/tree/out/libdemo{ext}` with plain text AND update `marker`'s
        # `tree_sha256` to match (simulating a digest-consistent store entry produced without
        # shared-library validation). Installing `proj_shlib_b` takes the `store/built` hit
        # (build counter stays 1!) and MUST fail closed in `verifyBuiltSharedLibrary`.
        home_sh = root / "home-shlib-hit"
        env_sh = make_env(home_sh)
        sh_counter = root / "shlib-hit-counter.txt"
        sh_pkg = root / "pkg-shlib-hit"
        make_buildable_pkg(sh_pkg, sh_counter, tag="shlib")
        proj_sh_a = root / "proj-shlib-a"
        write_project_manifest(proj_sh_a, "shlib-a", sh_pkg)
        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_sh_a, env_sh)
        run_qpk(qpk, ["approve", "demobuild", "--endpoint", "cpu"], proj_sh_a, env_sh)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_sh_a, env_sh)
        assert count_lines(sh_counter) == 1

        m_sh_k = re.search(r'build_key:\s*"?([0-9a-f]{64})"?', (proj_sh_a / ".quickpack/.qpk-receipt").read_text())
        assert m_sh_k
        sh_entry = home_sh / "store" / "built" / m_sh_k.group(1)
        sh_tree = sh_entry / "tree"
        make_writable_tree(sh_entry)
        (sh_tree / "out" / f"libdemo{SHLIB_EXT}").write_text("not-a-valid-shlib\n")
        # Recompute canonical sha256-tree-v2 (with owner-write restored) and update marker.
        sh_entries = []
        for dp, dns, fns in os.walk(sh_tree):
            dns.sort()
            fns.sort()
            for d in dns:
                p = os.path.join(dp, d)
                sh_entries.append((os.path.relpath(p, sh_tree).replace(os.sep, "/"), "D", (os.lstat(p).st_mode | 0o200) & 0o7757, p))
            for f in fns:
                p = os.path.join(dp, f)
                sh_entries.append((os.path.relpath(p, sh_tree).replace(os.sep, "/"), "F", (os.lstat(p).st_mode | 0o200) & 0o7757, p))
        sh_entries.sort(key=lambda e: e[0])
        sh_h = hashlib.sha256()
        for rel, kind, mode, p in sh_entries:
            if kind == "F":
                fh = hashlib.sha256(open(p, "rb").read()).hexdigest()
                sh_h.update(f"F\0{rel}\0{mode:o}\0{fh}\n".encode())
            else:
                sh_h.update(f"D\0{rel}\0{mode:o}\n".encode())
        new_tree_hex = sh_h.hexdigest()
        marker_p = sh_entry / "marker"
        marker_txt = re.sub(r"tree_sha256=[0-9a-f]{64}", f"tree_sha256={new_tree_hex}", marker_p.read_text())
        marker_p.write_text(marker_txt)

        proj_sh_b = root / "proj-shlib-b"
        write_project_manifest(proj_sh_b, "shlib-b", sh_pkg)
        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_sh_b, env_sh)
        r_sh_hit = run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_sh_b, env_sh, check=False)
        out_sh_hit = r_sh_hit.stdout + r_sh_hit.stderr
        assert r_sh_hit.returncode != 0, f"expected built-library verifier refusal on store/built hit:\n{out_sh_hit}"
        assert count_lines(sh_counter) == 1, f"expected store/built hit without re-running build (counter={count_lines(sh_counter)})"
        assert "not a valid" in out_sh_hit.lower() or "shared library" in out_sh_hit.lower(), out_sh_hit
        print("PASS 16: #1315 built shared-library verifier holds on store/built hit")

        # ── 17. #1398: `qpk clean` + `qpk install --offline` materializes from per-user store ──
        # Install a buildable + patched package into a fresh home/project, clean `.quickpack/`,
        # trap `git`/`curl`/`wget` on PATH, and prove:
        #   (a) `qpk install --offline` succeeds with zero network calls and zero rebuilds;
        #   (b) `qpk install --offline --local` after `qpk clean` fails closed with `StoreMiss`;
        #   (c) `qpk store gc --all` + `qpk install --offline` fails closed with `StoreMiss`.
        home_off = root / "home-offline-1398"
        env_off = make_env(home_off)
        off_counter = root / "offline-build-counter.txt"
        off_pkg = root / "pkg-offline-1398"
        make_buildable_pkg(off_pkg, off_counter, tag="off1398")
        proj_off = root / "proj-offline-1398"
        write_project_manifest(proj_off, "offline-1398", off_pkg)
        # Also attach a replacement patch so offline clone exercises patched prepared trees.
        (proj_off / "patches").mkdir(exist_ok=True)
        (proj_off / "patches" / "note.txt").write_text("patched-offline\n")
        (proj_off / "quickpack.yaml").write_text(
            (proj_off / "quickpack.yaml").read_text()
            + "    patches:\n"
            + "      - replace: note.txt\n"
            + "        path: patches/note.txt\n"
        )
        # Create trap_bin BEFORE approve/install so PATH stays identical across approve -> install -> --offline
        # (build permits bind PATH), then drop trap scripts into trap_bin right before `--offline`.
        trap_bin = root / "trap-bin-1398"
        trap_bin.mkdir()
        net_flag = root / "net-attempt-1398"
        env_off_trapped = env_off.copy()
        env_off_trapped["PATH"] = f"{trap_bin}:{env_off['PATH']}"

        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_off, env_off_trapped)
        run_qpk(qpk, ["approve", "demobuild", "--endpoint", "cpu"], proj_off, env_off_trapped)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_off, env_off_trapped)
        assert count_lines(off_counter) == 1
        assert (proj_off / ".quickpack/libs/demobuild/note.txt").read_text() == "patched-offline\n"
        lock_before_off = (proj_off / "quickpack.lock").read_text()

        for tool in ("git", "curl", "wget"):
            tpath = trap_bin / tool
            tpath.write_text(f"#!/bin/sh\ntouch '{net_flag}'\nexit 97\n")
            os.chmod(tpath, 0o755)

        # Warm `.quickpack/` with a read-only `QUICKPACK_HOME`: `--offline` must NOT open
        # the shared store and must succeed with exit 0.
        ro_home = root / "ro-home-offline-1398"
        ro_home.mkdir()
        os.chmod(ro_home, 0o500)
        try:
            env_ro = env_off_trapped.copy()
            env_ro["QUICKPACK_HOME"] = str(ro_home)
            r_warm_ro = run_qpk(qpk, ["install", "--offline", "--endpoint", "cpu"], proj_off, env_ro)
            assert "verified 1 locked packages from local store" in (r_warm_ro.stdout + r_warm_ro.stderr)
            assert not net_flag.exists()
        finally:
            os.chmod(ro_home, 0o700)

        run_qpk(qpk, ["clean"], proj_off, env_off_trapped)
        assert not (proj_off / ".quickpack").exists()
        r_off = run_qpk(qpk, ["install", "--offline", "--endpoint", "cpu"], proj_off, env_off_trapped)
        assert not net_flag.exists(), "qpk install --offline invoked a network tool!"
        assert count_lines(off_counter) == 1, f"expected store/built hit without rebuild (counter={count_lines(off_counter)})"
        assert (proj_off / ".quickpack/libs/demobuild/note.txt").read_text() == "patched-offline\n"
        assert (proj_off / "quickpack.lock").read_text() == lock_before_off
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_off, env_off_trapped)

        # `store/src` hit + `store/built` miss under `--offline` MUST fail `StoreMiss` without
        # executing the build command or leaving partial `.quickpack/libs/demobuild`.
        built_off_dir = home_off / "store" / "built"
        assert built_off_dir.is_dir(), "expected store/built to exist"
        for child in list(built_off_dir.iterdir()):
            make_writable_tree(child)
            shutil.rmtree(child)
        run_qpk(qpk, ["clean"], proj_off, env_off_trapped)
        assert not (proj_off / ".quickpack").exists()
        r_built_miss = run_qpk(qpk, ["install", "--offline", "--endpoint", "cpu"], proj_off, env_off_trapped, check=False)
        out_built_miss = r_built_miss.stdout + r_built_miss.stderr
        assert r_built_miss.returncode != 0, f"expected StoreMiss when store/built misses under --offline:\n{out_built_miss}"
        assert "StoreMiss" in out_built_miss, out_built_miss
        assert "unavailable object" in out_built_miss and "demobuild" in out_built_miss, out_built_miss
        assert re.search(r"sha256=[0-9a-f]{64}", out_built_miss), out_built_miss
        assert count_lines(off_counter) == 1, f"--offline ran build on store/built miss (counter={count_lines(off_counter)})"
        assert not (proj_off / ".quickpack/libs/demobuild").exists(), "partial .quickpack/libs/demobuild left after built StoreMiss"
        assert not net_flag.exists()

        # `--local` opts out of shared store -> `--offline --local` after clean MUST fail StoreMiss.
        run_qpk(qpk, ["clean"], proj_off, env_off_trapped)
        r_off_loc = run_qpk(qpk, ["install", "--offline", "--local", "--endpoint", "cpu"], proj_off, env_off_trapped, check=False)
        assert r_off_loc.returncode != 0 and "StoreMiss" in (r_off_loc.stdout + r_off_loc.stderr)
        assert not net_flag.exists()

        # Clearing shared store (`qpk store gc --all`) -> `--offline` MUST fail StoreMiss.
        run_qpk(qpk, ["store", "gc", "--all"], proj_off, env_off_trapped)
        r_off_gc = run_qpk(qpk, ["install", "--offline", "--endpoint", "cpu"], proj_off, env_off_trapped, check=False)
        assert r_off_gc.returncode != 0 and "StoreMiss" in (r_off_gc.stdout + r_off_gc.stderr)
        assert not net_flag.exists()

        # Mixed-section offline fail-closed check: depa exists ONLY in `.quickpack/` (installed
        # via `--local`), depb exists ONLY in the per-user shared store (`.quickpack/libs/depb`
        # removed), and `git`/`curl`/`wget` are trapped on PATH. `qpk install --offline` MUST
        # fail `StoreMiss` naming `depa`, make zero network attempts, leave `depa` untouched,
        # and not materialize `depb`.
        home_mix = root / "home-offline-mix-1398"
        env_mix = make_env(home_mix)
        env_mix_trapped = env_mix.copy()
        env_mix_trapped["PATH"] = f"{trap_bin}:{env_mix['PATH']}"
        dep_mix_a = root / "dep-mix-a-1398"
        dep_mix_b = root / "dep-mix-b-1398"
        dep_mix_a.mkdir()
        dep_mix_b.mkdir()
        (dep_mix_a / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
        (dep_mix_a / "a.txt").write_text("v1-a\n")
        (dep_mix_b / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
        (dep_mix_b / "b.txt").write_text("v1-b\n")
        proj_mix = root / "proj-mix-1398"
        proj_mix.mkdir()
        (proj_mix / "quickpack.yaml").write_text(
            "package:\n"
            "  name: mix-1398\n"
            "  version: 0.1.0\n"
            "  license: MIT\n"
            "libs:\n"
            "  depa:\n"
            "    source: path\n"
            f"    path: {dep_mix_a}\n"
            "  depb:\n"
            "    source: path\n"
            f"    path: {dep_mix_b}\n"
        )
        run_qpk(qpk, ["install", "--local", "--endpoint", "cpu"], proj_mix, env_mix_trapped)
        proj_mix_b_seed = root / "proj-mix-b-seed-1398"
        proj_mix_b_seed.mkdir()
        (proj_mix_b_seed / "quickpack.yaml").write_text(
            "package:\n"
            "  name: mix-b-seed-1398\n"
            "  version: 0.1.0\n"
            "  license: MIT\n"
            "libs:\n"
            "  depb:\n"
            "    source: path\n"
            f"    path: {dep_mix_b}\n"
        )
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_mix_b_seed, env_mix_trapped)
        shutil.rmtree(proj_mix / ".quickpack/libs/depb")
        assert (proj_mix / ".quickpack/libs/depa/a.txt").read_text() == "v1-a\n"
        assert not (proj_mix / ".quickpack/libs/depb").exists()
        r_mix = run_qpk(qpk, ["install", "--offline", "--endpoint", "cpu"], proj_mix, env_mix_trapped, check=False)
        out_mix = r_mix.stdout + r_mix.stderr
        assert r_mix.returncode != 0, f"expected StoreMiss on mixed local/shared offline install:\n{out_mix}"
        assert "StoreMiss" in out_mix, out_mix
        assert "unavailable object" in out_mix and "depa" in out_mix, out_mix
        assert re.search(r"sha256=[0-9a-f]{64}", out_mix), out_mix
        assert (proj_mix / ".quickpack/libs/depa/a.txt").read_text() == "v1-a\n"
        assert not (proj_mix / ".quickpack/libs/depb").exists()
        assert not net_flag.exists()
        print("PASS 17: #1398 qpk clean && qpk install --offline materializes from per-user shared store")

        # ── 18. Two dots inside a file name are fine in the shared store and in its staging folder ──
        dots_pkg = root / "pkg-dots"
        (dots_pkg / "sub..dir").mkdir(parents=True)
        (dots_pkg / "LICENSE").write_text(MIT_LICENSE)
        (dots_pkg / "a..b").write_text("dots\n")
        (dots_pkg / "sub..dir" / "c..d").write_text("more\n")
        dots_home = root / "home-dots"
        dots_env = make_env(dots_home)
        proj_dots = root / "proj-dots"
        write_project_manifest(proj_dots, "dots-app", dots_pkg)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_dots, dots_env)
        run_qpk(qpk, ["clean"], proj_dots, dots_env)
        r_dots = run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_dots, dots_env)
        assert "materialized from shared store" in (r_dots.stdout + r_dots.stderr), r_dots.stderr
        assert (proj_dots / ".quickpack/libs/demobuild/a..b").read_text() == "dots\n"
        assert (proj_dots / ".quickpack/libs/demobuild/sub..dir/c..d").read_text() == "more\n"
        run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_dots, dots_env)
        dots_left = dots_home / "store" / ".staging" / "s-000001"
        dots_left.mkdir()
        (dots_left / "a..b").write_text("left by a killed install\n")
        run_qpk(qpk, ["store", "gc"], proj_dots, dots_env)
        assert not dots_left.exists(), "store gc kept a staging tree with 'a..b' in it"
        print("PASS 18: names with two dots inside install through the shared store, and store gc removes them")

        # ── 19. A store folder that is a link is refused, and the message names it ──
        link_home = root / "home-link"
        link_home.mkdir()
        link_target = root / "store-elsewhere"
        link_target.mkdir()
        (link_home / "store").symlink_to(link_target)
        for args in (["install", "--endpoint", "cpu"], ["store", "gc"]):
            r_link = run_qpk(qpk, args, proj_dots, make_env(link_home), check=False)
            out_link = r_link.stdout + r_link.stderr
            assert r_link.returncode != 0, f"qpk {args} accepted a linked store:\n{out_link}"
            want = f"'{link_home / 'store'}': the store must not be a link"
            assert out_link.count(want) == 1, f"qpk {args}: expected one line with {want!r}:\n{out_link}"
        assert not any(link_target.iterdir()), "qpk wrote through the linked store folder"
        print("PASS 19: a linked store folder is refused with its path")

        # ── 20. A build that lets others write a file or a folder is still found in the store ──
        open_pkg = root / "pkg-open-modes"
        open_count = root / "open-modes.count"
        make_buildable_pkg(open_pkg, open_count)
        open_yaml = open_pkg / "quickpack.yaml"
        open_yaml.write_text(open_yaml.read_text().replace(
            "&& echo x >>", "&& mkdir -p out/open && chmod 777 out/open && chmod 666 out/artifact.txt && echo x >>"))
        assert "chmod 777" in open_yaml.read_text()
        open_env = make_env(root / "home-open-modes")
        proj_open = root / "proj-open-modes"
        write_project_manifest(proj_open, "open-modes-app", open_pkg)
        run_qpk(qpk, ["lock", "--endpoint", "cpu"], proj_open, open_env)
        run_qpk(qpk, ["approve", "demobuild", "--endpoint", "cpu"], proj_open, open_env)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_open, open_env)
        built_open = proj_open / ".quickpack/libs/demobuild/out"
        want_modes = [(stat.S_IMODE((built_open / n).stat().st_mode), n) for n in ("open", "artifact.txt")]
        assert want_modes == [(0o757, "open"), (0o646, "artifact.txt")] or want_modes == [(0o777, "open"), (0o666, "artifact.txt")], want_modes
        for args in (["install", "--endpoint", "cpu"], ["install", "--offline", "--endpoint", "cpu"]):
            run_qpk(qpk, ["clean"], proj_open, open_env)
            r_open = run_qpk(qpk, args, proj_open, open_env)
            assert "damaged" not in r_open.stderr and "corruption" not in r_open.stderr, r_open.stderr
            assert count_lines(open_count) == 1, f"qpk {args} did not use the stored build ({count_lines(open_count)} builds)"
            run_qpk(qpk, ["verify", "--endpoint", "cpu"], proj_open, open_env)
        print("PASS 20: a stored build keeps its digest when others may write some of its files")

        # ── 21. `qpk store gc` names a lock that it cannot read, and removes nothing ──
        gc_home = root / "home-gc-lock"
        gc_env = make_env(gc_home)
        proj_gc = root / "proj-gc-lock"
        write_project_manifest(proj_gc, "gc-lock-app", dots_pkg)
        run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_gc, gc_env)
        stored = sorted(p.name for p in (gc_home / "store" / "src").iterdir())
        assert stored, "the test needs a package in the store"
        own_lock = gc_home / "global" / "quickpack.lock"
        own_lock.parent.mkdir(exist_ok=True)
        for lock, shown in ((own_lock, f"{gc_home}/global/quickpack.lock"), (proj_gc / "quickpack.lock", "quickpack.lock")):
            before = lock.read_bytes() if lock.exists() else None
            lock.write_text("version: 5\nsections: {}\nextra: 1\n")
            r_gc = run_qpk(qpk, ["store", "gc"], proj_gc, gc_env, check=False)
            assert r_gc.returncode != 0, f"store gc accepted a damaged {shown}"
            assert f"qpk store: malformed {shown} (" in r_gc.stderr and "line 3, key 'extra'" in r_gc.stderr, r_gc.stderr
            assert sorted(p.name for p in (gc_home / "store" / "src").iterdir()) == stored, "store gc removed a package"
            if before is None:
                lock.unlink()
            else:
                lock.write_bytes(before)
        run_qpk(qpk, ["store", "gc"], proj_gc, gc_env)
        print("PASS 21: store gc names the lock that it cannot read")

        # ── 22. A package may have 64 levels of folders, with the shared store and without it ──
        deep_pkg = root / "pkg-deep"
        deep = deep_pkg.joinpath(*["d"] * 64)
        deep.mkdir(parents=True)
        (deep_pkg / "LICENSE").write_text(MIT_LICENSE)
        for case, args in (("shared", []), ("local", ["--local"])):
            deep_env = make_env(root / f"home-deep-{case}")
            proj_deep = root / f"proj-deep-{case}"
            write_project_manifest(proj_deep, "deep-app", deep_pkg)
            installed = proj_deep.joinpath(".quickpack", "libs", "demobuild", *["d"] * 64, "leaf.txt")
            # The second install moves the first store into the history.
            for text in ("one\n", "two\n"):
                (deep / "leaf.txt").write_text(text)
                run_qpk(qpk, ["update" if installed.exists() else "install", *args, "--endpoint", "cpu"], proj_deep, deep_env)
                assert installed.read_text() == text, case
            run_qpk(qpk, ["clean"], proj_deep, deep_env)
            run_qpk(qpk, ["store", "gc", "--all"], proj_deep, deep_env)
            left = [p for p in proj_deep.joinpath(".qpk-history").iterdir() if p.name.startswith((".trash-", ".tmp-"))]
            assert not left, (case, left)
        print("PASS 22: a package with 64 levels of folders installs and goes away again")

        # ── 23. A package with a file that its owner may not write is not stored, and the install says so ──
        fixed_pkg = root / "pkg-read-only-file"
        fixed_pkg.mkdir()
        (fixed_pkg / "LICENSE").write_text(MIT_LICENSE)
        (fixed_pkg / "fixed.txt").write_text("fixed\n")
        (fixed_pkg / "fixed.txt").chmod(0o444)
        fixed_home = root / "home-read-only-file"
        proj_fixed = root / "proj-read-only-file"
        write_project_manifest(proj_fixed, "read-only-file-app", fixed_pkg)
        r_fixed = run_qpk(qpk, ["install", "--endpoint", "cpu"], proj_fixed, make_env(fixed_home))
        note = ("qpk: note: 'demobuild' was not put into the shared store: it has a file or folder that its owner may not write, "
                "so an install with --offline cannot take it from there\n")
        assert r_fixed.stderr.count(note) == 1, r_fixed.stderr
        fixed_bucket = fixed_home / "store" / "src"
        assert not fixed_bucket.exists() or not any(fixed_bucket.iterdir()), list(fixed_bucket.iterdir())
        print("PASS 23: a package that the shared store cannot keep is named")

    print("PASS test-qpk-global-store: all #1272 + #1315-item-3 + #1398 checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
