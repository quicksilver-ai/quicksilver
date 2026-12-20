#!/usr/bin/env bash
# scripts/ci/run-test scripts/test-qpk-recovery.sh /absolute/path/to/test-qpk
# Requires Python 3.9+ and a test build implementing QPK_TEST_FAILPOINT.
# crash:locked (in Generation.open after recover), staged, draft, pending,
# exchanged, published, before-manifest exit immediately with status 86.
# enospc:stage, draft, publish return NoSpaceLeft. fail:after-exchange and
# fail:after-commit return SyncFailed between rename/unlink and trailing fsync.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"
python3 -I - "${1:-./zig-out/bin/qpk}" <<'PY'
import os
import json
import shlex
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve(strict=True)
install = ("install",)
rollback = ("rollback",)
data = "kernels/fixture/data"
lock = Path("quickpack.lock")
manifest_file = Path("quickpack.yaml")
pending = Path(".qpk-history/pending")
journal_meta = Path(".qpk-history/journal")
epoch_file = Path(".qpk-history/epoch")
draft = Path(".qpk-history/draft")
patch = Path("replacement")
source = Path("upstream/data")


def require(ok, message):
    if not ok:
        raise RuntimeError(f"{Path.cwd().name}: {message}")


def start(args, fault=None, extra_env=None):
    env = dict(PATH=os.environ["PATH"], HOME=str(Path.cwd() / "home"),
               QUICKPACK_HOME=str(Path.cwd() / "qpk-home"),
               TMPDIR=str(Path.cwd() / "tmp"), LC_ALL="C")
    if fault:
        env["QPK_TEST_FAILPOINT"] = fault
    if extra_env:
        env.update(extra_env)
    return subprocess.Popen([binary, *args], env=env, start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, text=True)


def stop(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.communicate(timeout=5)


def finish(proc, fault=None):
    try:
        log, _ = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        stop(proc)
        raise
    code = proc.returncode
    if fault in ("NoSpaceLeft", "SyncFailed"):
        ok = code > 0 and code != 86 and fault in log
    else:
        ok = code == (86 if fault else 0)
    require(ok, f"{proc.args} expected {fault or 'success'}, exit {code}\n{log}")
    return log


def expected_fault(fault):
    if not fault:
        return None
    if fault.startswith("enospc:"):
        return "NoSpaceLeft"
    if fault.startswith("fail:"):
        return "SyncFailed"
    return fault


def run(args=install, fault=None):
    return finish(start(args, fault), expected_fault(fault))


def snapshot(fd):
    def read(path):
        with os.fdopen(os.open(path, os.O_RDONLY, dir_fd=fd), "rb") as f:
            return f.read()
    return read(data), read(".qpk-lock"), read("THIRD_PARTY_NOTICES.md")


def live():
    fd = os.open(".quickpack", os.O_RDONLY | os.O_DIRECTORY)
    try:
        return snapshot(fd)
    finally:
        os.close(fd)


def consistent(expected):
    require(live() == expected, "unexpected live generation")
    require(lock.read_bytes() == expected[1], "external lock differs from generation")
    require(not pending.exists(), "pending journal survived recovery")
    require(not journal_meta.exists(), "journal metadata survived recovery")
    require(not epoch_file.exists(), "legacy epoch file should not be written")
    require(source.read_bytes() == b"original\n", "patch modified upstream")


def check_previous_slot_exists():
    prev_path = Path(".quickpack/.qpk-previous")
    require(prev_path.is_file(), "missing .quickpack/.qpk-previous")
    slot_id = prev_path.read_text().strip()
    slot_dir = Path(".qpk-history") / slot_id / "store"
    require(slot_dir.is_dir(), f"history slot {slot_dir} missing")


def seed(root, name):
    project = root / name
    project.mkdir()
    os.chdir(project)
    for d in ("home", "tmp", "upstream", "upstream2", "qpk-home"):
        Path(d).mkdir()
    source.write_text("original\n")
    Path("upstream/LICENSE").write_text(
        "MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
    Path("upstream2/data").write_text("extra\n")
    Path("upstream2/LICENSE").write_text(
        "MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
    barrier = shlex.quote(str(project / "home"))
    command = f"echo ready > {barrier}/ready; read token < {barrier}/gate"
    manifest_file.write_text(f"""package:
  name: recovery
  version: 0.1.0
scripts:
  show: 'cat "$QPK_KERNEL_FIXTURE/data"'
kernels:
  fixture:
    source: path
    path: upstream
    build: {json.dumps(command)}
    patches:
      - replace: data
        path: replacement
""")
    patch.write_text("old\n")
    run()
    old = live()
    require(old[0] == b"old\n" and old[1] and old[2], "invalid baseline")
    consistent(old)
    patch.write_text("new\n")
    return old


def inject(root, args, fault):
    name = args[0] + "-" + fault.replace(":", "-")
    old = seed(root, name)
    before = old
    if args == rollback:
        run()
        before = live()
        require(before[0] == b"new\n" and before[1] != old[1], "upgrade missing")
        consistent(before)
    run(args, fault)
    after = live()
    exchanged_faults = ("crash:exchanged", "crash:published", "fail:after-exchange", "fail:after-commit")
    if fault in exchanged_faults:
        if args == rollback:
            require(after == old, "rollback exposed unexpected generation")
        else:
            require(after[0] == b"new\n" and after[1] != old[1] and after[2],
                    "incomplete upgrade")
    else:
        require(after == before, "failed transaction changed live state")
    external = after if fault in ("crash:published", "fail:after-commit") else before
    require(lock.read_bytes() == external[1], "wrong pre-recovery external lock")
    require(pending.exists() == (fault in ("crash:pending", "crash:exchanged", "fail:after-exchange")),
            "unexpected pending state")
    if pending.exists():
        journal = pending.read_bytes()
        require(journal and journal != before[1], "invalid journal candidate")
        if fault in ("crash:exchanged", "fail:after-exchange"):
            require(journal == after[1], "journal differs from exchanged lock")
    require(draft.exists() == (fault == "crash:draft"), "unexpected draft state")
    # Force recovery twice without permitting an install to hide journal errors.
    for _ in range(2):
        run(install, "crash:locked")
        consistent(after)
    check_previous_slot_exists()
    run(("gc", "--dry-run"))
    if after == old:
        run()
        upgraded = live()
        require(upgraded[0] == b"new\n" and upgraded[1] != old[1], "retry failed")
        consistent(upgraded)
        require(not draft.exists(), "stale draft after retry")
    Path("upstream").rename("unavailable")
    patch.unlink()
    run(rollback)
    require(live() == old and lock.read_bytes() == old[1] and not pending.exists(),
            "offline rollback failed")
    print("PASS", name, flush=True)


def corrupt_exchanged_restores_prior(root):
    for mode in ("payload", "marker", "noncanonical"):
        old = seed(root, f"corrupt-exchanged-{mode}")
        run(install, "crash:exchanged")
        require(pending.exists() and journal_meta.exists(), "missing journal state after exchange")
        if mode == "payload":
            (Path(".quickpack") / data).write_bytes(b"corrupted\n")
        elif mode == "marker":
            Path(".quickpack/.qpk-lock").write_bytes(b"not-valid-lock\n")
        else:
            bad = pending.read_bytes().replace(
                b"install_path: .quickpack/kernels/fixture",
                b"install_path: .quickpack/libs/fixture")
            require(bad != pending.read_bytes(), "fixture install_path not rewritten")
            pending.write_bytes(bad)
            Path(".quickpack/.qpk-lock").write_bytes(bad)
        for _ in range(2):
            run(install, "crash:locked")
            consistent(old)
        run()
        upgraded = live()
        require(upgraded[0] == b"new\n" and upgraded[1] != old[1], "retry after corrupt restore failed")
        consistent(upgraded)
        print(f"PASS corrupt-exchanged-{mode}", flush=True)


def p07_first_install_after_crash_exchanged(root):
    old = seed(root, "p07-first-install-after-exchanged")
    run(install, "crash:exchanged")
    require(pending.exists() and journal_meta.exists(), "missing journal after exchange")
    # P07: the very first `qpk install` recovers before reading and succeeds.
    run(install)
    upgraded = live()
    require(upgraded[0] == b"new\n" and upgraded[1] != old[1], "first install did not converge")
    consistent(upgraded)
    check_previous_slot_exists()
    print("PASS p07-first-install-after-exchanged", flush=True)


def p08_add_and_remove_manifest_after_commit(root):
    all_crashes = (
        "crash:locked", "crash:staged", "crash:draft", "crash:pending",
        "crash:exchanged", "crash:published", "crash:before-manifest",
    )
    for point in all_crashes:
        seed(root, f"p08-add-{point.replace(':', '-')}")
        patch.write_text("old\n")
        run()
        before_yaml = manifest_file.read_bytes()
        run(("add", "path:upstream2", "--name", "extra"), point)
        require(manifest_file.read_bytes() == before_yaml,
                f"qpk add mutated quickpack.yaml on {point}")
        if point in ("crash:published", "crash:before-manifest"):
            # Lock committed with extra, manifest still lacks it: --frozen refuses, install repairs.
            proc = start(("install", "--frozen"))
            out, _ = proc.communicate(timeout=30)
            require(proc.returncode != 0 and "ResolutionDrift" in out,
                    f"expected ResolutionDrift on {point}, got rc={proc.returncode}\n{out}")
            run(install)
            require(lock.read_bytes() == Path(".quickpack/.qpk-lock").read_bytes(),
                    "install did not repair post-commit manifest window")
        else:
            run(("list",))
            require(lock.read_bytes() == Path(".quickpack/.qpk-lock").read_bytes(),
                    f"store/lock diverged after recovery from {point}")

    for point in all_crashes:
        seed(root, f"p08-remove-{point.replace(':', '-')}")
        patch.write_text("old\n")
        run(("add", "path:upstream2", "--name", "extra"))
        before_yaml = manifest_file.read_bytes()
        run(("remove", "extra"), point)
        require(manifest_file.read_bytes() == before_yaml,
                f"qpk remove mutated quickpack.yaml on {point}")
        run(install)
        require(lock.read_bytes() == Path(".quickpack/.qpk-lock").read_bytes(),
                f"install did not converge after remove {point}")
    print("PASS p08-manifest-after-commit", flush=True)


def p05_frozen_after_swap_keeps_previous(root):
    old = seed(root, "p05-frozen-after-swap")
    patch.write_text("old\n")
    os.link("quickpack.lock", "lock-inode")
    # Cold package dir inside live store forces frozen staging + swap.
    import shutil
    shutil.rmtree(".quickpack/kernels/fixture")
    run(("install", "--frozen"), "fail:after-exchange")
    require(pending.exists() and journal_meta.exists(), "frozen after-exchange lost journal")
    check_previous_slot_exists()
    # Next command converges and keeps lock inode untouched.
    run(("install", "--frozen"))
    require(os.path.samefile("quickpack.lock", "lock-inode"), "frozen recovery replaced lock inode")
    consistent(old)
    check_previous_slot_exists()
    run(("gc", "--dry-run"))
    print("PASS p05-frozen-after-swap", flush=True)


def readers_recover_after_exchange(root):
    cases = (
        ("verify", ("verify",), None),
        ("offline", ("install", "--offline"), None),
        ("run", ("run", "show"), "new\n"),
        ("tree", ("tree",), "fixture"),
        ("gc", ("gc", "--dry-run"), "qpk gc:"),
        ("scan", ("scan",), None),
    )
    for label, cmd, want in cases:
        old = seed(root, f"reader-recover-{label}")
        run(install, "crash:exchanged")
        require(pending.exists() and journal_meta.exists(), "missing journal before reader recovery")
        exchanged = live()
        require(exchanged[0] == b"new\n" and exchanged[1] != old[1], "unexpected exchanged state")
        require(lock.read_bytes() == old[1], "external lock changed before reader recovery")
        proc = start(cmd)
        out, _ = proc.communicate(timeout=30)
        require(proc.returncode == 0, f"{cmd} failed after crash:exchanged (rc={proc.returncode})\n{out}")
        if want is not None:
            require(want in out, f"{cmd} output missing {want!r}:\n{out}")
        consistent(exchanged)
        print(f"PASS reader-recover-{label}", flush=True)

    # Corrupt exchanged generation recovered by a reader (qpk list) restores prior snapshot.
    old = seed(root, "reader-recover-corrupt-list")
    run(install, "crash:exchanged")
    (Path(".quickpack") / data).write_bytes(b"corrupted\n")
    proc = start(("list",))
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"list failed on corrupt exchanged recovery (rc={proc.returncode})\n{out}")
    consistent(old)
    print("PASS reader-recover-corrupt-list", flush=True)

    # Recovery errors MUST propagate on runtime approve/install and script shorthand (never silently swallowed).
    seed(root, "runtime-propagates-recovery-err")
    Path(".qpk-history").mkdir(exist_ok=True)
    pending.write_bytes(b"corrupt-unrecoverable-pending\n")
    journal_meta.write_text("v1\nstage=.qpk-history/missing\ninode=999999\nprior=\n")
    proc = start(("runtime", "approve", "--commit", "0" * 40))
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode != 0, f"runtime approve swallowed recovery error!\n{out}")
    proc2 = start(("nonexistent-shorthand",))
    out2, _ = proc2.communicate(timeout=30)
    require(proc2.returncode != 0 and "unknown command or script" not in out2,
            f"shorthand swallowed recovery error!\n{out2}")
    print("PASS runtime-propagates-recovery-err", flush=True)


def property_single_process(root):
    """G6 class guard: ~61 single-process fault cases across install, filtered
    install, add, remove, rollback, and frozen install."""
    import shutil

    common_install_faults = (
        "crash:locked", "crash:staged", "crash:draft", "crash:pending",
        "crash:exchanged", "crash:published",
        "enospc:stage", "enospc:draft", "enospc:publish",
        "fail:after-exchange", "fail:after-commit",
    )
    manifest_faults = common_install_faults + ("crash:before-manifest",)
    rollback_faults = (
        "crash:locked", "crash:draft", "crash:pending", "crash:exchanged",
        "crash:published", "enospc:draft", "enospc:publish",
        "fail:after-exchange", "fail:after-commit",
    )
    frozen_faults = (
        "crash:locked", "crash:staged", "crash:pending", "crash:exchanged",
        "fail:after-exchange", "fail:after-commit",
    )

    cases = 0

    def verify_invariants(case_id, old_yaml, expect_prev_gen):
        # One recovery command converges any pending transaction.
        run(("list",))
        require(not pending.exists(), f"{case_id}: pending survived recovery")
        require(not journal_meta.exists(), f"{case_id}: journal survived recovery")
        require(not epoch_file.exists(), f"{case_id}: epoch file written")
        cur_lock = lock.read_bytes()
        store_lock = Path(".quickpack/.qpk-lock").read_bytes()
        require(cur_lock == store_lock, f"{case_id}: quickpack.lock != .quickpack/.qpk-lock")
        check_previous_slot_exists()
        run(("gc", "--dry-run"))
        # Manifest is either unchanged or updated; in any case `qpk install` repairs convergence.
        cur_yaml = manifest_file.read_bytes()
        if cur_yaml == old_yaml:
            run(install)
            require(lock.read_bytes() == Path(".quickpack/.qpk-lock").read_bytes(),
                    f"{case_id}: install repair failed")
        if expect_prev_gen:
            run(rollback)
            require(lock.read_bytes() == Path(".quickpack/.qpk-lock").read_bytes(),
                    f"{case_id}: rollback lock/store mismatch")
            require(not pending.exists() and not journal_meta.exists(),
                    f"{case_id}: rollback left journal behind")

    # 1. Full install (11 cases)
    for fault in common_install_faults:
        cid = f"prop-install-{fault.replace(':', '-')}"
        seed(root, cid)
        old_yaml = manifest_file.read_bytes()
        run(install, fault)
        verify_invariants(cid, old_yaml, expect_prev_gen=True)
        cases += 1

    # 2. Filtered install (11 cases)
    for fault in common_install_faults:
        cid = f"prop-filtered-{fault.replace(':', '-')}"
        seed(root, cid)
        old_yaml = manifest_file.read_bytes()
        run(("install", "fixture"), fault)
        verify_invariants(cid, old_yaml, expect_prev_gen=True)
        cases += 1

    # 3. qpk add (12 cases)
    for fault in manifest_faults:
        cid = f"prop-add-{fault.replace(':', '-')}"
        seed(root, cid)
        patch.write_text("old\n")
        run()
        old_yaml = manifest_file.read_bytes()
        run(("add", "path:upstream2", "--name", "extra"), fault)
        require(manifest_file.read_bytes() == old_yaml,
                f"{cid}: add mutated quickpack.yaml on fault {fault}")
        verify_invariants(cid, old_yaml, expect_prev_gen=True)
        cases += 1

    # 4. qpk remove (12 cases)
    for fault in manifest_faults:
        cid = f"prop-remove-{fault.replace(':', '-')}"
        seed(root, cid)
        patch.write_text("old\n")
        run(("add", "path:upstream2", "--name", "extra"))
        old_yaml = manifest_file.read_bytes()
        run(("remove", "extra"), fault)
        require(manifest_file.read_bytes() == old_yaml,
                f"{cid}: remove mutated quickpack.yaml on fault {fault}")
        verify_invariants(cid, old_yaml, expect_prev_gen=True)
        cases += 1

    # 5. qpk rollback (9 cases)
    for fault in rollback_faults:
        cid = f"prop-rollback-{fault.replace(':', '-')}"
        seed(root, cid)
        run()
        old_yaml = manifest_file.read_bytes()
        run(rollback, fault)
        verify_invariants(cid, old_yaml, expect_prev_gen=True)
        cases += 1

    # 6. qpk install --frozen cold store (6 cases)
    for fault in frozen_faults:
        cid = f"prop-frozen-{fault.replace(':', '-')}"
        seed(root, cid)
        patch.write_text("old\n")
        run()
        old_yaml = manifest_file.read_bytes()
        shutil.rmtree(".quickpack/kernels/fixture")
        run(("install", "--frozen"), fault)
        # Note: the manually emptied live store cannot be rolled back into if displaced;
        # verify lock/store agreement, .qpk-previous slot retention, gc, and frozen repair.
        run(("list",))
        require(not pending.exists() and not journal_meta.exists(), f"{cid}: journal survived")
        require(lock.read_bytes() == Path(".quickpack/.qpk-lock").read_bytes(), f"{cid}: lock mismatch")
        check_previous_slot_exists()
        run(("gc", "--dry-run"))
        run(("install", "--frozen"))
        run(("verify",))
        require(manifest_file.read_bytes() == old_yaml, f"{cid}: frozen mutated manifest")
        cases += 1

    require(cases >= 60, f"expected >= 60 property cases, ran {cases}")
    print(f"PASS property-single-process ({cases} cases)", flush=True)


original = Path.cwd()
with tempfile.TemporaryDirectory(prefix="qpk-recovery-") as tmp:
    root = Path(tmp).resolve()
    try:
        for args in (install, rollback):
            if args == install:
                for fault in ("crash:locked", "crash:staged", "enospc:stage"):
                    inject(root, args, fault)
            for fault in ("crash:draft", "crash:pending", "crash:exchanged",
                          "crash:published", "enospc:draft", "enospc:publish",
                          "fail:after-exchange", "fail:after-commit"):
                inject(root, args, fault)
        corrupt_exchanged_restores_prior(root)
        p07_first_install_after_crash_exchanged(root)
        p08_add_and_remove_manifest_after_commit(root)
        p05_frozen_after_swap_keeps_previous(root)
        readers_recover_after_exchange(root)
        property_single_process(root)
    finally:
        os.chdir(original)
PY
