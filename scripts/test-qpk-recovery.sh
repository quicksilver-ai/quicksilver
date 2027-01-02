#!/usr/bin/env bash
# scripts/ci/run-test scripts/test-qpk-recovery.sh /absolute/path/to/test-qpk
# Requires Python 3.9+ and a test build implementing QPK_TEST_FAILPOINT.
# crash:locked (in Generation.open after recover), lookup, slot-made, slot-written, staged, draft,
# pending, exchanged, restore-*, published, link-made, before-manifest, delete-* exit immediately
# with status 86.
# enospc:trash-move: the rename into the trash finds no space.
# enospc:stage, draft, publish return NoSpaceLeft. fail:after-exchange and
# fail:after-commit return SyncFailed between rename/unlink and trailing fsync.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$root/scripts/ci/test-lib.sh"
qs_run_python_block python3 -I - "${1:-./zig-out/bin/qpk}" <<'PY'
import hashlib
import os
import json
import re
import shlex
import shutil
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve(strict=True)
HANG_LIMIT_S = 300
install = ("install", "--no-build")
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
    proc.communicate(timeout=30)


def finish(proc, fault=None):
    try:
        log, _ = proc.communicate(timeout=HANG_LIMIT_S)
    except subprocess.TimeoutExpired:
        stop(proc)
        raise
    code = proc.returncode
    if fault in ("NoSpaceLeft", "SyncFailed"):
        ok = code > 0 and code != 86 and fault in log
    else:
        ok = code == (86 if fault else 0)
    require(ok, f"{proc.args} expected {fault or 'success'}, exit {code}\n{log}")
    if fault == "NoSpaceLeft":
        require("to free space, run: qpk gc" in log, f"{proc.args}: a full disk without the way to free space\n{log}")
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
    return read(data), read(".qpk-lock")


def live():
    fd = os.open(".quickpack", os.O_RDONLY | os.O_DIRECTORY)
    try:
        return snapshot(fd)
    finally:
        os.close(fd)


def side_by_side(cases):
    """Run [(function, argument)] in up to 4 processes. Each case has a project folder and a home of its own, and each process its own
    working directory. Every case must run to its end: a failure or a lost process fails the test."""
    jobs = min(4, os.cpu_count() or 1)
    sys.stdout.flush()
    workers = []
    for n in range(jobs):
        reader, writer = os.pipe()
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                os.close(reader)
                for case, argument in cases[n::jobs]:
                    case(argument)
                    os.write(writer, b".")
                code = 0
            except BaseException:
                import traceback
                traceback.print_exc()
            finally:
                os._exit(code)
        os.close(writer)
        workers.append((pid, reader))
    ended = 0
    failed = []
    for pid, reader in workers:
        with os.fdopen(reader, "rb") as f:
            ended += len(f.read())
        _, status = os.waitpid(pid, 0)
        if status != 0:
            failed.append(status)
    require(not failed and ended == len(cases), f"{ended} of {len(cases)} cases passed, failed processes: {failed}")


def consistent(expected):
    require(live() == expected, "unexpected live generation")
    require(lock.read_bytes() == expected[1], "external lock differs from generation")
    require(not pending.exists(), "pending journal survived recovery")
    require(not journal_meta.exists(), "journal metadata survived recovery")
    require(not epoch_file.exists(), "legacy epoch file should not be written")
    require(source.read_bytes() == b"original\n", "patch modified upstream")


def check_previous(expected=None):
    """The pointer names a whole older generation, or it does not exist (#1801)."""
    prev_path = Path(".quickpack/.qpk-previous")
    require(expected in (None, prev_path.is_file()), f"expected an older generation: {expected}")
    if prev_path.is_file():
        slot_dir = Path(".qpk-history") / prev_path.read_text() / "store"
        require((slot_dir / ".qpk-lock").is_file(), f"history slot {slot_dir} holds no generation")


def leftovers():
    """What a killed command leaves in `.qpk-history`; the next command that takes the lock removes it."""
    return sorted(p.name for p in Path(".qpk-history").iterdir()
                  if p.name.startswith((".tmp-", ".trash-", "kept-", "restore.tmp", ".restore.tmp")))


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
    require(old[0] == b"old\n" and old[1], "invalid baseline")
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
    slots_before = sorted(p.name for p in Path(".qpk-history").iterdir() if p.name.startswith("qpk-"))
    run(args, fault)
    after = live()
    if fault in ("enospc:stage", "enospc:copy-extract"):
        slots_after = sorted(p.name for p in Path(".qpk-history").iterdir() if p.name.startswith("qpk-"))
        require(slots_after == slots_before,
                f"{fault} leaked staging slot in .qpk-history: {slots_before} -> {slots_after}")
    exchanged_faults = ("crash:exchanged", "crash:published", "fail:after-exchange", "fail:after-commit")
    if fault in exchanged_faults:
        if args == rollback:
            require(after == old, "rollback exposed unexpected generation")
        else:
            require(after[0] == b"new\n" and after[1] != old[1],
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
    check_previous(after != old)  # `old` is the first generation.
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
        for first in (True, False):
            log = run(install, "crash:locked")
            require(("so that change was taken back" in log) == first, f"recovery does not say what it did:\n{log}")
            consistent(old)
        run()
        upgraded = live()
        require(upgraded[0] == b"new\n" and upgraded[1] != old[1], "retry after corrupt restore failed")
        consistent(upgraded)
        print(f"PASS corrupt-exchanged-{mode}", flush=True)
    # A warm `--frozen` whose files are good passes, also if it cannot renew the old lock in the store.
    seed(root, "refresh-without-space")
    run()
    store_lock = Path(".quickpack/.qpk-lock")
    frozen, old_copy = ("install", "--frozen", "--no-build"), b"version: 4\nsections: {}\n"
    store_lock.write_bytes(old_copy)
    log = finish(start(frozen, "enospc:refresh"))
    require("could not be written again (NoSpaceLeft)" in log and store_lock.read_bytes() == old_copy, f"no note:\n{log}")
    run(frozen)
    require(store_lock.read_bytes() == lock.read_bytes(), "the next --frozen did not renew the lock in the store")
    print("PASS refresh-without-space", flush=True)
    # After the swap an error stays one, and the next command recovers.
    store_lock.write_bytes(old_copy)
    run(frozen, "fail:after-exchange")
    run(frozen)
    consistent(live())
    require(store_lock.read_bytes() == lock.read_bytes(), "no recovery after an error behind the swap")
    # A kill between the swap and the removal leaves the replaced files. gc removes them, although their lock is old.
    run(("gc",))
    slots = lambda: {p.name for p in Path(".qpk-history").glob("qpk-*")}
    before = slots()
    store_lock.write_bytes(old_copy)
    run(frozen, "crash:published")
    left = slots() - before
    require(len(left) == 1, f"the kill left {left}, so this case tests nothing")
    run(("recover",))
    require(f"would remove .qpk-history/{min(left)}" in run(("gc", "--dry-run")), "gc --dry-run does not count the replaced files")
    run(("gc",))
    require(slots() == before, f"gc kept the replaced files: {before} -> {slots()}")
    print("PASS refresh-stopped", flush=True)
    # The same during a rollback: recovery returns to the generation and lock from before it (#1801).
    seed(root, "corrupt-exchanged-rollback")
    run()
    upgraded = live()
    run(rollback, "crash:exchanged")
    (Path(".quickpack") / data).write_bytes(b"corrupted\n")
    run(("recover",))
    consistent(upgraded)
    print("PASS corrupt-exchanged-rollback", flush=True)


def p07_first_install_after_crash_exchanged(root):
    old = seed(root, "p07-first-install-after-exchanged")
    run(install, "crash:exchanged")
    require(pending.exists() and journal_meta.exists(), "missing journal after exchange")
    # P07: the very first `qpk install` recovers before reading and succeeds.
    run(install)
    upgraded = live()
    require(upgraded[0] == b"new\n" and upgraded[1] != old[1], "first install did not converge")
    consistent(upgraded)
    check_previous(True)
    print("PASS p07-first-install-after-exchanged", flush=True)


def p08_add_and_remove_manifest_after_commit(root):
    all_crashes = (
        "crash:locked", "crash:staged", "crash:draft", "crash:pending",
        "crash:exchanged", "crash:published", "crash:before-manifest",
        "enospc:manifest-write",
    )
    for point in all_crashes:
        seed(root, f"p08-add-{point.replace(':', '-')}")
        patch.write_text("old\n")
        run()
        before_yaml = manifest_file.read_bytes()
        run(("add", "path:upstream2", "--name", "extra"), point)
        require(manifest_file.read_bytes() == before_yaml,
                f"qpk add mutated quickpack.yaml on {point}")
        if point in ("crash:published", "crash:before-manifest", "enospc:manifest-write"):
            # Lock committed with extra, manifest still lacks it: --frozen refuses, install repairs.
            proc = start(("install", "--frozen"))
            out, _ = proc.communicate(timeout=HANG_LIMIT_S)
            require(proc.returncode != 0 and "ResolutionDrift" in out,
                    f"expected ResolutionDrift on {point}, got rc={proc.returncode}\n{out}")
            run(install)
            require(lock.read_bytes() == Path(".quickpack/.qpk-lock").read_bytes(),
                    "install did not repair post-commit manifest window")
        else:
            run(("recover",))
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
    # The displaced store lacks the package, and it was the first one: nothing to go back to.
    check_previous(False)
    # Next command converges and keeps lock inode untouched.
    run(("install", "--frozen"))
    require(os.path.samefile("quickpack.lock", "lock-inode"), "frozen recovery replaced lock inode")
    consistent(old)
    check_previous(False)
    run(("gc", "--dry-run"))
    print("PASS p05-frozen-after-swap", flush=True)


def readers_recover_after_exchange(root):
    # Read-only commands NEVER run recovery (#1522): on an unrecovered `crash:exchanged`,
    # every reader fails closed with `RecoveryRequired` leaving `pending`/`journal`
    # byte-identical; `qpk recover` then converges cleanly.
    ro_cases = (
        ("verify", ("verify",), None),
        ("run", ("run", "show"), "new\n"),
        ("tree", ("tree",), "fixture"),
        ("gc-dry", ("gc", "--dry-run"), "qpk gc:"),
        ("scan", ("scan",), None),
        ("list", ("list",), None),
    )
    for label, cmd, want in ro_cases:
        old = seed(root, f"reader-refuse-{label}")
        run(install, "crash:exchanged")
        require(pending.exists() and journal_meta.exists(), "missing journal before reader check")
        p_bytes = pending.read_bytes()
        j_bytes = journal_meta.read_bytes()
        exchanged = live()
        require(exchanged[0] == b"new\n" and exchanged[1] != old[1], "unexpected exchanged state")
        require(lock.read_bytes() == old[1], "external lock changed before reader check")
        proc = start(cmd)
        out, _ = proc.communicate(timeout=HANG_LIMIT_S)
        require(proc.returncode != 0 and "RecoveryRequired" in out,
                f"{cmd} must fail with RecoveryRequired (rc={proc.returncode})\n{out}")
        require(pending.read_bytes() == p_bytes and journal_meta.read_bytes() == j_bytes,
                f"{cmd} modified pending/journal on read-only path!")
        require(lock.read_bytes() == old[1], f"{cmd} modified quickpack.lock on read-only path!")
        run(("recover",))
        consistent(exchanged)
        proc2 = start(cmd)
        out2, _ = proc2.communicate(timeout=HANG_LIMIT_S)
        require(proc2.returncode == 0, f"{cmd} failed after recover (rc={proc2.returncode})\n{out2}")
        if want is not None:
            require(want in out2, f"{cmd} output missing {want!r}:\n{out2}")
        print(f"PASS reader-refuse-then-recover-{label}", flush=True)

    # Writer command (`install --offline`) takes LOCK_EX and recovers directly.
    old = seed(root, "writer-recover-offline")
    run(install, "crash:exchanged")
    exchanged = live()
    proc_off = start(("install", "--offline"))
    out_off, _ = proc_off.communicate(timeout=HANG_LIMIT_S)
    require(proc_off.returncode == 0, f"install --offline failed after crash:exchanged\n{out_off}")
    consistent(exchanged)
    print("PASS writer-recover-offline", flush=True)

    # Corrupt exchanged generation: reader returns RecoveryRequired leaving files intact;
    # `qpk recover` restores prior snapshot.
    old = seed(root, "corrupt-exchanged-recover")
    run(install, "crash:exchanged")
    (Path(".quickpack") / data).write_bytes(b"corrupted\n")
    p_bytes = pending.read_bytes()
    j_bytes = journal_meta.read_bytes()
    proc = start(("list",))
    out, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode != 0 and "RecoveryRequired" in out,
            f"list must return RecoveryRequired on corrupt exchanged state (rc={proc.returncode})\n{out}")
    require(pending.read_bytes() == p_bytes and journal_meta.read_bytes() == j_bytes,
            "list modified pending/journal!")
    run(("recover",))
    consistent(old)
    print("PASS corrupt-exchanged-recover", flush=True)

    # Recovery errors MUST propagate on runtime approve and script shorthand (never silently swallowed).
    seed(root, "runtime-propagates-recovery-err")
    Path(".qpk-history").mkdir(exist_ok=True)
    pending.write_bytes(b"corrupt-unrecoverable-pending\n")
    journal_meta.write_text("v1\nstage=.qpk-history/missing\ninode=999999\nprior=\n")
    proc = start(("runtime", "approve", "--commit", "0" * 40))
    out, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode != 0, f"runtime approve swallowed recovery error!\n{out}")
    proc2 = start(("nonexistent-shorthand",))
    out2, _ = proc2.communicate(timeout=HANG_LIMIT_S)
    require(proc2.returncode != 0 and "unknown command or script" not in out2,
            f"shorthand swallowed recovery error!\n{out2}")
    print("PASS runtime-propagates-recovery-err", flush=True)


def property_single_process(root):
    """G6 class guard: ~61 single-process fault cases across install, filtered
    install, add, remove, rollback, and frozen install."""
    import shutil

    common_install_faults = (
        "crash:locked", "crash:slot-made", "crash:slot-written", "crash:staged", "crash:draft", "crash:pending",
        "crash:exchanged", "crash:published",
        "enospc:stage", "enospc:draft", "enospc:publish",
        "fail:after-exchange", "fail:after-commit",
    )
    manifest_faults = common_install_faults + ("crash:before-manifest", "enospc:manifest-write")
    rollback_faults = (
        "crash:locked", "crash:draft", "crash:pending", "crash:exchanged",
        "crash:published", "enospc:draft", "enospc:publish",
        "fail:after-exchange", "fail:after-commit",
    )
    frozen_faults = (
        "crash:locked", "crash:staged", "crash:pending", "crash:exchanged",
        "fail:after-exchange", "fail:after-commit",
    )

    cases = []

    def verify_invariants(case_id, old_yaml, expect_prev_gen):
        # One recovery command converges any pending transaction.
        run(("recover",))
        require(not pending.exists(), f"{case_id}: pending survived recovery")
        require(not journal_meta.exists(), f"{case_id}: journal survived recovery")
        require(not epoch_file.exists(), f"{case_id}: epoch file written")
        require(not leftovers(), f"{case_id}: the next command left {leftovers()}")
        cur_lock = lock.read_bytes()
        store_lock = Path(".quickpack/.qpk-lock").read_bytes()
        require(cur_lock == store_lock, f"{case_id}: quickpack.lock != .quickpack/.qpk-lock")
        check_previous()
        run(("gc", "--dry-run"))
        # Manifest is either unchanged or updated; in any case `qpk install` repairs convergence.
        cur_yaml = manifest_file.read_bytes()
        if cur_yaml == old_yaml:
            run(install)
            require(lock.read_bytes() == Path(".quickpack/.qpk-lock").read_bytes(),
                    f"{case_id}: install repair failed")
        if expect_prev_gen:
            run(rollback)
            store_lock = Path(".quickpack/.qpk-lock").read_bytes()
            if lock.read_bytes() != store_lock:
                # The older lock does not fit quickpack.yaml, so it confirms nothing (#2077). Only `resolution` differs,
                # and a full install completes the lock.
                unsealed = re.sub(rb"(?m)^    resolution: .*$", b"    resolution: null", store_lock)
                require(unsealed != store_lock and lock.read_bytes() == unsealed,
                        f"{case_id}: rollback lock/store mismatch")
                run(install)
                require(b"resolution: null" not in lock.read_bytes()
                        and lock.read_bytes() == Path(".quickpack/.qpk-lock").read_bytes(),
                        f"{case_id}: install did not complete the lock after the rollback")
            require(not pending.exists() and not journal_meta.exists(),
                    f"{case_id}: rollback left journal behind")

    # 1. Full install (11 cases)
    def full_install(fault):
        cid = f"prop-install-{fault.replace(':', '-')}"
        seed(root, cid)
        old_yaml = manifest_file.read_bytes()
        run(install, fault)
        verify_invariants(cid, old_yaml, expect_prev_gen=True)
    cases += [(full_install, fault) for fault in common_install_faults]

    # 2. Filtered install (11 cases)
    def filtered_install(fault):
        cid = f"prop-filtered-{fault.replace(':', '-')}"
        seed(root, cid)
        old_yaml = manifest_file.read_bytes()
        run(("install", "--no-build", "fixture"), fault)
        verify_invariants(cid, old_yaml, expect_prev_gen=True)
    cases += [(filtered_install, fault) for fault in common_install_faults]

    # 3. qpk add (12 cases)
    def add(fault):
        cid = f"prop-add-{fault.replace(':', '-')}"
        seed(root, cid)
        patch.write_text("old\n")
        run()
        old_yaml = manifest_file.read_bytes()
        run(("add", "path:upstream2", "--name", "extra"), fault)
        require(manifest_file.read_bytes() == old_yaml,
                f"{cid}: add mutated quickpack.yaml on fault {fault}")
        verify_invariants(cid, old_yaml, expect_prev_gen=True)
    cases += [(add, fault) for fault in manifest_faults]

    # 4. qpk remove (12 cases)
    def remove(fault):
        cid = f"prop-remove-{fault.replace(':', '-')}"
        seed(root, cid)
        patch.write_text("old\n")
        run(("add", "path:upstream2", "--name", "extra"))
        old_yaml = manifest_file.read_bytes()
        run(("remove", "extra"), fault)
        require(manifest_file.read_bytes() == old_yaml,
                f"{cid}: remove mutated quickpack.yaml on fault {fault}")
        verify_invariants(cid, old_yaml, expect_prev_gen=True)
    cases += [(remove, fault) for fault in manifest_faults]

    # 5. qpk rollback (9 cases)
    def rollback_case(fault):
        cid = f"prop-rollback-{fault.replace(':', '-')}"
        seed(root, cid)
        run()
        old_yaml = manifest_file.read_bytes()
        run(rollback, fault)
        verify_invariants(cid, old_yaml, expect_prev_gen=True)
    cases += [(rollback_case, fault) for fault in rollback_faults]

    # 6. qpk install --frozen cold store (6 cases)
    def frozen_install(fault):
        cid = f"prop-frozen-{fault.replace(':', '-')}"
        seed(root, cid)
        patch.write_text("old\n")
        run()
        old_yaml = manifest_file.read_bytes()
        shutil.rmtree(".quickpack/kernels/fixture")
        run(("install", "--frozen"), fault)
        # Note: the manually emptied live store cannot be rolled back into if displaced;
        # verify lock/store agreement, .qpk-previous slot retention, gc, and frozen repair.
        run(("recover",))
        require(not pending.exists() and not journal_meta.exists(), f"{cid}: journal survived")
        require(lock.read_bytes() == Path(".quickpack/.qpk-lock").read_bytes(), f"{cid}: lock mismatch")
        check_previous()
        run(("gc", "--dry-run"))
        run(("install", "--frozen"))
        run(("verify",))
        require(manifest_file.read_bytes() == old_yaml, f"{cid}: frozen mutated manifest")
    cases += [(frozen_install, fault) for fault in frozen_faults]

    side_by_side(cases)
    require(len(cases) >= 60, f"expected >= 60 property cases, ran {len(cases)}")
    print(f"PASS property-single-process ({len(cases)} cases)", flush=True)


def t6_optional_read_recovery(root):
    """T6 (qpk-optional-read rev 2.2 §9): refused/malformed journal artifacts,
    out-of-history stage=/prior= paths, missing prior= (H06), and runtime
    absolute + symlinked-HOME realpath recovery."""
    import hashlib

    def expect_recovery_required(label, cmd, extra_env=None):
        proc = start(cmd, extra_env=extra_env)
        out, _ = proc.communicate(timeout=HANG_LIMIT_S)
        require(proc.returncode != 0 and "RecoveryRequired" in out,
                f"{label}: expected RecoveryRequired, got rc={proc.returncode}\n{out}")
        return out

    # 1. Journal chmod 000 after crash:exchanged -> RecoveryRequired, files intact;
    #    after restoring permissions, recovery converges cleanly.
    old = seed(root, "t6-journal-chmod000")
    run(install, "crash:exchanged")
    exchanged = live()
    p_bytes = pending.read_bytes()
    j_bytes = journal_meta.read_bytes()
    os.chmod(journal_meta, 0o000)
    try:
        expect_recovery_required("t6-journal-chmod000", ("recover",))
        require(pending.read_bytes() == p_bytes, "t6-journal-chmod000: pending modified")
        require(live() == exchanged, "t6-journal-chmod000: live modified")
    finally:
        os.chmod(journal_meta, 0o644)
    require(journal_meta.read_bytes() == j_bytes, "t6-journal-chmod000: journal modified")
    run(("recover",))
    consistent(exchanged)
    print("PASS t6-journal-chmod000", flush=True)

    # 2. Truncated journal -> RecoveryRequired, files intact.
    seed(root, "t6-journal-truncated")
    run(install, "crash:exchanged")
    exchanged = live()
    p_bytes = pending.read_bytes()
    journal_meta.write_text("v1\nstage=")
    expect_recovery_required("t6-journal-truncated", ("recover",))
    require(pending.read_bytes() == p_bytes, "t6-journal-truncated: pending modified")
    require(live() == exchanged, "t6-journal-truncated: live modified")
    print("PASS t6-journal-truncated", flush=True)

    # 3. Live marker chmod 000 with legacy pending (no journal) -> RecoveryRequired, pending intact.
    seed(root, "t6-live-marker-chmod000")
    Path(".qpk-history").mkdir(exist_ok=True)
    pending.write_bytes(b"legacy-pending\n")
    marker = Path(".quickpack/.qpk-lock")
    os.chmod(marker, 0o000)
    try:
        expect_recovery_required("t6-live-marker-chmod000", ("recover",))
        require(pending.read_bytes() == b"legacy-pending\n", "t6-live-marker-chmod000: pending deleted")
    finally:
        os.chmod(marker, 0o644)
    print("PASS t6-live-marker-chmod000", flush=True)

    # 4. Dangling symlink pending -> RecoveryRequired, journal intact.
    seed(root, "t6-dangling-pending")
    Path(".qpk-history").mkdir(exist_ok=True)
    os.symlink("does-not-exist", pending)
    journal_meta.write_text("v1\nstage=.qpk-history/fake\ninode=1\nprior=\n")
    expect_recovery_required("t6-dangling-pending", ("recover",))
    require(pending.is_symlink() and journal_meta.exists(), "t6-dangling-pending: journal deleted")
    print("PASS t6-dangling-pending", flush=True)

    # 5. Out-of-history stage= and prior= (relative and absolute) -> RecoveryRequired.
    bad_journals = (
        ("rel-stage", "v1\nstage=../outside/store\ninode=1\nprior=\n"),
        ("abs-stage", "v1\nstage=/tmp/outside/store\ninode=1\nprior=\n"),
        ("dotdot-stage", "v1\nstage=.qpk-history/../outside/store\ninode=1\nprior=\n"),
        ("rel-prior", "v1\nstage=.qpk-history/qpk-abc123/store\ninode=1\nprior=../outside/lock\n"),
        ("abs-prior", "v1\nstage=.qpk-history/qpk-abc123/store\ninode=1\nprior=/tmp/outside/lock\n"),
    )
    for tag, body in bad_journals:
        seed(root, f"t6-bad-{tag}")
        Path(".qpk-history").mkdir(exist_ok=True)
        pending.write_bytes(b"pending-stay\n")
        journal_meta.write_text(body)
        expect_recovery_required(f"t6-bad-{tag}", ("recover",))
        require(pending.read_bytes() == b"pending-stay\n", f"t6-bad-{tag}: pending modified")
        print(f"PASS t6-bad-{tag}", flush=True)

    # 6. H06 strict: journal names prior= inside history, but file is missing when live is corrupt -> RecoveryRequired.
    seed(root, "t6-missing-prior")
    run(install, "crash:exchanged")
    (Path(".quickpack") / data).write_bytes(b"corrupted\n")
    j_txt = journal_meta.read_text()
    prior_line = [ln for ln in j_txt.splitlines() if ln.startswith("prior=")][0]
    prior_path = Path(prior_line[len("prior="):])
    require(prior_path.exists(), "expected prior= file to exist after crash:exchanged")
    prior_path.unlink()
    expect_recovery_required("t6-missing-prior", ("recover",))
    require(pending.exists() and journal_meta.exists(), "t6-missing-prior: journal/pending deleted")
    print("PASS t6-missing-prior", flush=True)


def t7_publication_class(root):
    """#1106 part 2 / #977 item 2 (qpk-publication-class rev 3.1): T6a, T8, T13."""
    qp_home = root / "t7-home"
    qp_home.mkdir()
    rt_env = {"QUICKPACK_HOME": str(qp_home)}

    # T6a: plant `.qpk-history/.trash-abc123/x`, remove `.quickpack`, run `qpk gc` -> exit 0; trash gone.
    t6a_dir = root / "t7-t6a"
    t6a_dir.mkdir()
    os.chdir(t6a_dir)
    trash_p = t6a_dir / ".qpk-history" / ".trash-abc123"
    trash_p.mkdir(parents=True)
    (trash_p / "x").write_text("stale\n")
    proc = start(("gc",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode == 0, f"T6a: expected gc exit 0, got {proc.returncode}\n{out}")
    require(not trash_p.exists(), "T6a: .trash-abc123 not swept by gc")
    print("PASS T6a-gc-sweeps-trash-without-live-store", flush=True)

    # T8: `clean` with a non-empty chmod 0500 subdirectory in `.quickpack` -> exit 0; live gone; no .trash-* left; later gc exits 0.
    t8_dir = root / "t7-t8"
    t8_dir.mkdir()
    os.chdir(t8_dir)
    locked_sub = t8_dir / ".quickpack" / "locked-sub"
    locked_sub.mkdir(parents=True)
    manifest_file.write_text("package:\n  name: t8\n")
    (locked_sub / "payload.txt").write_text("cannot-unlink-without-chmod\n")
    os.chmod(locked_sub, 0o500)
    proc = start(("clean",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode == 0, f"T8: clean failed: rc={proc.returncode}\n{out}")
    require(not (t8_dir / ".quickpack").exists(), "T8: live .quickpack still exists after clean")
    if (t8_dir / ".qpk-history").exists():
        leftover = [n for n in os.listdir(t8_dir / ".qpk-history") if n.startswith(".trash-")]
        require(not leftover, f"T8: .trash-* left behind after clean: {leftover}")
    proc = start(("gc",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode == 0, f"T8: later gc failed: rc={proc.returncode}\n{out}")
    print("PASS T8-clean-chmod0500-subdir-and-gc", flush=True)

    # T13: `clean` with `.quickpack` and no `.qpk-history`; `clean` with no `.quickpack` -> both exit 0.
    t13_dir = root / "t7-t13"
    t13_dir.mkdir()
    os.chdir(t13_dir)
    (t13_dir / ".quickpack").mkdir()
    manifest_file.write_text("package:\n  name: t13\n")
    proc = start(("clean",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode == 0, f"T13 (no history): clean failed: rc={proc.returncode}\n{out}")
    require(not (t13_dir / ".quickpack").exists(), "T13 (no history): .quickpack not removed")
    proc = start(("clean",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode == 0, f"T13 (no live): clean failed: rc={proc.returncode}\n{out}")
    print("PASS T13-clean-edge-cases", flush=True)


def t15_enospc_gc_and_clean(root):
    # Roll back to gen1 then install gen3 so gen2 becomes an unreachable history slot
    # that `qpk gc` can delete.
    seed(root, "t15-enospc-gc-clean")
    patch.write_text("gen1\n")
    run(install)
    patch.write_text("gen2\n")
    run(install)
    # Roll back to gen1 and install gen3 so gen2 is now an unreachable history slot.
    run(rollback)
    patch.write_text("gen3\n")
    run(install)
    snap_before_gc = live()
    hist_dir = Path(".qpk-history")
    slots_before = sorted(p.name for p in hist_dir.iterdir() if p.name.startswith("qpk-"))
    require(len(slots_before) >= 2, f"expected >=2 history slots before gc, got {slots_before}")

    # If even the rename finds no space, `gc` deletes the slot where it is. A kill at any step of that
    # leaves something that the next `gc` finishes.
    spare = Path("spare-history")
    shutil.copytree(hist_dir, spare, symlinks=True)
    full = "enospc:trash-move"
    for step in ("lock", "contents", "files", "store", None):
        shutil.rmtree(hist_dir)
        shutil.copytree(spare, hist_dir, symlinks=True)
        fault = f"{full},crash:delete-{step}" if step else full
        proc = start(("gc",), fault)
        out, _ = proc.communicate(timeout=HANG_LIMIT_S)
        require(proc.returncode == (86 if step else 0), f"gc with {fault}: rc={proc.returncode}\n{out}")
        if step:
            run(("gc",))
        consistent(snap_before_gc)
        slots_after_gc = sorted(p.name for p in hist_dir.iterdir() if p.name.startswith("qpk-"))
        require(len(slots_after_gc) == len(slots_before) - 1,
                f"gc with {fault} left the unreachable slot: {slots_before} -> {slots_after_gc}")
        check_previous(True)
        run(("verify",))
    print("PASS t15-enospc-gc", flush=True)

    # The same for `clean`. The store without its lock file does not count as installed.
    for step in ("lock", "contents", None):
        run(install)
        fault = f"{full},crash:delete-{step}" if step else full
        proc = start(("clean",), fault)
        out, _ = proc.communicate(timeout=HANG_LIMIT_S)
        require(proc.returncode == (86 if step else 0), f"clean with {fault}: rc={proc.returncode}\n{out}")
        if step:
            run(("clean",))
        require(not Path(".quickpack").exists(), f"clean with {fault} did not remove .quickpack")
    print("PASS t15-enospc-clean", flush=True)

    # `uninstall --weight` removes the older version that holds the weight, and the pointer moves on to
    # the one before it. On a full disk it can only be written after the removal. A kill in between
    # leaves a pointer to nothing: no way back, but the project itself is whole.
    manifest_file.write_text(manifest_file.read_text() +
                             "weights:\n  w:\n    source: path\n    path: upstream2\n    optional: true\n")
    for late_kill in (False, True):
        if Path(".quickpack").exists():
            run(("clean",))
        run(("gc",))
        run(install)
        run(("install", "--no-build", "--weight", "w"))
        first = Path(".quickpack/.qpk-previous").read_text()
        fault = "enospc:pointer-first" + (",crash:pointer-late" if late_kill else "")
        proc = start(("uninstall", "--weight", "w"), fault)
        out, _ = proc.communicate(timeout=HANG_LIMIT_S)
        require(proc.returncode == (86 if late_kill else 0), f"uninstall with {fault}: rc={proc.returncode}\n{out}")
        require(not Path(".quickpack/weights/w").exists(), f"uninstall with {fault} kept the weight")
        held = [str(p) for p in Path(".qpk-history").glob("*/store/weights/w")]
        require(not held, f"uninstall with {fault} kept older copies: {held}")
        now = Path(".quickpack/.qpk-previous").read_text()
        if late_kill:
            require(now != first and not Path(".qpk-history", now).exists(), f"no kill before the pointer: {first} -> {now}")
        else:
            require(now == first, f"the pointer did not move on: {first} -> {now}")
            check_previous(True)
        run(("verify",))
        run(("gc",))
        run(("verify",))
        if not late_kill:
            run(rollback)
            run(("verify",))
        run(install)
    print("PASS t15-enospc-weight-pointer", flush=True)

    # A kill after the commit and before the removal keeps the older version. A second uninstall removes it.
    run(("clean",))
    run(("gc",))
    run(install)
    run(("install", "--no-build", "--weight", "w"))
    proc = start(("uninstall", "--weight", "w"), "crash:published")
    out, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode == 86, f"uninstall with a kill after the commit: rc={proc.returncode}\n{out}")
    run(("gc",))
    require(not Path(".quickpack/weights/w").exists(), "the killed uninstall did not commit")
    require(list(Path(".qpk-history").glob("*/store/weights/w")), "the killed uninstall removed the older version")
    run(("uninstall", "--weight", "w"))
    held = [str(p) for p in Path(".qpk-history").glob("*/store/weights/w")]
    require(not held, f"a second uninstall kept older copies: {held}")
    check_previous(True)
    run(("verify",))
    run(rollback)
    run(("verify",))
    run(install)
    print("PASS t15-killed-weight-uninstall", flush=True)

    # The shared store is optional, so a full disk never fails the install, also not after the entry
    # got its name there.
    patch.write_text("not in the store yet\n")
    proc = start(install, "enospc:store-published")
    out, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode == 0 and "skipped shared-store source cache write" in out,
            f"install with a full disk after the store publish: rc={proc.returncode}\n{out}")
    require(live()[0] == b"not in the store yet\n", "the install did not commit")
    run(("verify",))
    print("PASS t15-enospc-store-published", flush=True)


def t16_enospc_patch_edit_manifest(root):
    # #1397: `qpk patch edit` hitting ENOSPC on manifest write leaves quickpack.yaml
    # unchanged, cleans up a newly created orphan patch file, and preserves a pre-existing
    # file kept by `qpk patch remove`; clean retries succeed in both cases.
    seed(root, "t16-enospc-patch-edit")
    overlay = Path("patches/fixture/data")
    old_yaml = manifest_file.read_bytes()
    require(not overlay.exists(), "overlay should not exist before fresh patch edit")

    run(("patch", "edit", "fixture", "data"), "enospc:manifest-write")
    require(manifest_file.read_bytes() == old_yaml,
            "patch edit mutated quickpack.yaml on enospc:manifest-write")
    require(not overlay.exists(),
            "patch edit leaked newly created orphan file on enospc:manifest-write")

    # Clean retry succeeds and creates + registers the overlay.
    run(("patch", "edit", "fixture", "data"))
    require(overlay.exists(), "clean retry of patch edit did not create overlay")
    overlay.write_text("user-custom-edit\n")
    run(("patch", "remove", "fixture", "patches/fixture/data"))
    require(overlay.read_text() == "user-custom-edit\n",
            "patch remove did not preserve kept overlay file")

    # ENOSPC while re-registering a pre-existing file must NOT delete user's kept file.
    yaml_removed = manifest_file.read_bytes()
    run(("patch", "edit", "fixture", "data"), "enospc:manifest-write")
    require(manifest_file.read_bytes() == yaml_removed,
            "patch edit re-register mutated quickpack.yaml on enospc:manifest-write")
    require(overlay.exists() and overlay.read_text() == "user-custom-edit\n",
            "patch edit deleted or modified pre-existing file on enospc:manifest-write")

    # Clean retry re-registers the kept file without overwriting user edits.
    run(("patch", "edit", "fixture", "data"))
    require(overlay.read_text() == "user-custom-edit\n",
            "clean retry of patch edit overwrote kept user edits")
    run(("install", "--no-build", "fixture"))
    require(Path(".quickpack/kernels/fixture/data").read_text() == "user-custom-edit\n",
            "re-registered overlay did not apply on install")
    run(("verify",))
    print("PASS t16-enospc-patch-edit-manifest", flush=True)


def t17_patch_edit_post_rename_sync_preserves_overlay(root):
    # #1402: if `qpk patch edit` fails AFTER `quickpack.yaml` was renamed (post-rename
    # parent fsync failure), the newly created overlay file MUST NOT be deleted because
    # `quickpack.yaml` on disk already points to it.
    seed(root, "t17-patch-edit-post-rename")
    overlay = Path("patches/fixture/data")
    require(not overlay.exists(), "overlay should not exist before fresh patch edit")

    run(("patch", "edit", "fixture", "data"), "fail:manifest-post-rename-sync")
    require("patches/fixture/data" in manifest_file.read_text(),
            "post-rename fault should occur after quickpack.yaml was renamed")
    require(overlay.exists(),
            "#1402: post-rename manifest sync failure deleted newly created patch file already referenced by quickpack.yaml")
    # Because both quickpack.yaml and the overlay file are intact, a subsequent install succeeds.
    run(("install", "--no-build", "fixture"))
    run(("verify",))
    print("PASS t17-patch-edit-post-rename-sync", flush=True)


def t18_project_lock_concurrency_and_reclaim(root):
    import fcntl
    import time

    # (a) Reader started while LOCK_EX is held waits, prints holder PID, then succeeds on unlock.
    seed(root, "t18-lock-wait-reader-and-writer")
    lock_path = Path(".qpk-history/.lock")
    require(lock_path.exists(), "expected .qpk-history/.lock after install")
    lf_fd = os.open(lock_path, os.O_RDWR)
    try:
        fcntl.flock(lf_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.ftruncate(lf_fd, 0)
        os.pwrite(lf_fd, b"999999\n", 0)

        p_read = start(("list",))
        p_write = start(("install", "--no-build"))
        time.sleep(0.35)
        require(p_read.poll() is None, "reader did not wait on held LOCK_EX")
        require(p_write.poll() is None, "writer did not wait on held LOCK_EX")
    finally:
        fcntl.flock(lf_fd, fcntl.LOCK_UN)
        os.close(lf_fd)

    out_r, _ = p_read.communicate(timeout=HANG_LIMIT_S)
    out_w, _ = p_write.communicate(timeout=HANG_LIMIT_S)
    require(p_read.returncode == 0, f"reader failed after unlock: {out_r}")
    require("waiting for project lock held by pid 999999 (or a download it started)" in out_r,
            f"reader missing wait message:\n{out_r}")
    require(p_write.returncode == 0, f"writer failed after unlock: {out_w}")
    require("waiting for project lock held by another qpk process (last writer pid 999999, or a download it started)" in out_w,
            f"writer missing wait message:\n{out_w}")
    print("PASS t18a-lock-wait-reader-and-writer", flush=True)

    # (b) Legacy project with crashed `journal` and NO `.lock` file: `qpk list` returns
    #     RecoveryRequired and leaves journal byte-identical.
    seed(root, "t18-legacy-journal-no-lock")
    lock_path = Path(".qpk-history/.lock")
    if lock_path.exists():
        lock_path.unlink()
    j_body = b"v1\nstage=.qpk-history/qpk-legacy1\ninode=12345\nprior=\n"
    journal_meta.write_bytes(j_body)
    p_leg = start(("list",))
    out_leg, _ = p_leg.communicate(timeout=HANG_LIMIT_S)
    require(p_leg.returncode != 0 and "RecoveryRequired" in out_leg,
            f"expected RecoveryRequired on legacy journal without .lock:\n{out_leg}")
    require(journal_meta.read_bytes() == j_body, "reader modified legacy journal!")
    require(not lock_path.exists(), "read-only list created .qpk-history/.lock!")
    print("PASS t18b-legacy-journal-no-lock", flush=True)

    # (c) `qpk run` script invoking `qpk install --frozen` MUST NOT deadlock (LOCK_SH dropped before spawn).
    seed(root, "t18-run-script-calls-install")
    cur_yaml = manifest_file.read_text()
    reinstall_cmd = f"{shlex.quote(str(binary))} install --frozen --no-build"
    manifest_file.write_text(cur_yaml.replace(
        "  show: 'cat \"$QPK_KERNEL_FIXTURE/data\"'",
        f"  show: 'cat \"$QPK_KERNEL_FIXTURE/data\"'\n  reinstall: {json.dumps(reinstall_cmd)}",
    ))
    run(("install", "--no-build"))
    p_run = start(("run", "reinstall"))
    out_run, _ = p_run.communicate(timeout=HANG_LIMIT_S)
    require(p_run.returncode == 0, f"qpk run calling qpk install failed or deadlocked:\n{out_run}")
    print("PASS t18c-run-script-no-deadlock", flush=True)

    # (d) `qpk gc` reclaims abandoned unpublished `qpk-*` slots (missing store/.qpk-lock)
    #     both with an active store and when first install crashed before `.quickpack` existed.
    seed(root, "t18-gc-reclaim-unpublished")
    abandoned = Path(".qpk-history/qpk-ABAND1/store/weights/big")
    abandoned.mkdir(parents=True)
    (abandoned / "shard.bin").write_bytes(b"abandoned-bytes")
    run(("gc",))
    require(not Path(".qpk-history/qpk-ABAND1").exists(), "gc failed to reclaim abandoned unpublished slot")

    # First-ever install crashed before `.quickpack` existed: gc still reclaims unpublished slot.
    first_crash = root / "t18-gc-first-crash"
    first_crash.mkdir()
    os.chdir(first_crash)
    ab2 = first_crash / ".qpk-history/qpk-CRASH1/store/weights/big"
    ab2.mkdir(parents=True)
    (ab2 / "shard.bin").write_bytes(b"first-crash")
    run(("gc",))
    require(not (first_crash / ".qpk-history/qpk-CRASH1").exists(),
            "gc failed to reclaim abandoned slot when .quickpack does not exist yet")
    print("PASS t18d-gc-reclaim-unpublished", flush=True)


def t19_two_commands_at_once_lose_nothing(root):
    """#1976: one command stops at a pause point, another one runs, then the first goes on."""
    import time

    def paused(args, point, env=None):
        proc = start(args, f"pause:{point}", env)
        _, status = os.waitpid(proc.pid, os.WUNTRACED)
        require(os.WIFSTOPPED(status), f"{args} did not reach {point}")
        return proc

    def resume(proc):
        os.kill(proc.pid, signal.SIGCONT)
        out, _ = proc.communicate(timeout=HANG_LIMIT_S)
        return proc.returncode, out

    def folder(name):
        path = root / name
        path.mkdir()
        os.chdir(path)
        for sub in ("home", "tmp"):
            (path / sub).mkdir()

    def package(name):
        pkg = Path(name).resolve()
        (pkg / "bin").mkdir(parents=True)
        (pkg / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
        (pkg / "bin" / name).write_text(f"#!/bin/sh\necho {name}\n")
        (pkg / "bin" / name).chmod(0o755)
        (pkg / "quickpack.yaml").write_text(
            f"package:\n  name: {name}\n  version: 1.0.0\n  kind: lib\n  license: MIT\nbin:\n  {name}: bin/{name}\n")
        return f"path:{pkg}"

    point = "before-manifest-create"

    folder("t19-init")
    first = paused(("init", "first"), point)
    run(("init", "second"))
    code, log = resume(first)
    require(code == 1 and "already exists" in log, f"init did not refuse the new manifest (exit {code}):\n{log}")
    require("name: second" in manifest_file.read_text(), "init replaced a manifest that another command had written")
    print("PASS t19a-init", flush=True)

    folder("t19-init-template")
    first = paused(("init", "--template", "model-zig", "first"), point)
    run(("init", "second"))
    code, log = resume(first)
    require(code == 1 and "already exists" in log, f"init did not refuse the new manifest (exit {code}):\n{log}")
    require(not Path("build.zig").exists(), "init wrote template files into the project of another command")
    print("PASS t19a-init-template", flush=True)

    folder("t19-first-user-package")
    specs = [package("one"), package("two")]
    first = paused(("add", "-g", specs[0], "--no-install", "--kind", "lib"), point)
    run(("add", "-g", specs[1], "--no-install", "--kind", "lib"))
    code, log = resume(first)
    require(code == 0, f"the first add failed:\n{log}")
    user = Path("qpk-home/global/quickpack.yaml").read_text()
    require("  one:\n" in user and "  two:\n" in user, f"a user package was lost:\n{user}")
    print("PASS t19b-first-user-package", flush=True)

    folder("t19-adapt")
    Path("repo").mkdir()
    Path("repo/Cargo.toml").write_text('[package]\nname = "repo"\nversion = "1.0.0"\n')
    first = paused(("adapt", "repo", "--write"), point)
    Path("repo/quickpack.yaml").write_text("package:\n  name: mine\n")
    code, log = resume(first)
    require(code == 0 and "already has a native" in log, f"adapt did not see the new manifest (exit {code}):\n{log}")
    require("name: mine" in Path("repo/quickpack.yaml").read_text(), "adapt replaced a manifest that another command had written")
    print("PASS t19c-adapt", flush=True)

    folder("t19-clean")
    specs = [package("one"), package("two")]
    links = {"QPK_INSTALL_DIR": str(Path("links").resolve())}
    add = ("install", "-g", "--no-modify-path")
    finish(start((*add, specs[0]), extra_env=links))
    require(Path("links/one").exists(), "the first command was not linked")
    first = paused(("clean", "-g"), "clean-before-links", links)
    second = start((*add, specs[1]), extra_env=links)
    # The install either waits for the lock or has finished by then; both are fine.
    end = time.monotonic() + 3
    while second.poll() is None and time.monotonic() < end:
        time.sleep(0.05)
    code, log = resume(first)
    require(code == 0, f"clean failed:\n{log}")
    finish(second)
    names = sorted(link.name for link in Path("links").iterdir() if link.is_symlink())
    require("two" in names, "clean removed the command of a package that was installed after it")
    # `one` is still in the manifest, so the install may have brought it back. No link may point nowhere.
    for name in names:
        require(Path("links", name).exists() and subprocess.check_output([f"links/{name}"], text=True) == f"{name}\n",
                f"the command {name} does not work")
    print("PASS t19d-clean", flush=True)


# t20: a folder of `.qpk-history` that is not finished has a name of its own, so no later command keeps it.
def slots():
    return sorted(p.name for p in Path(".qpk-history").iterdir() if p.name.startswith("qpk-"))


def t20a_killed_install(root):
    # An install that is killed before it is finished leaves no slot, and `gc` counts what it left.
    for point in ("crash:slot-made", "crash:slot-written"):
        old = seed(root, f"t20-{point.replace(':', '-')}")
        before = slots()
        run(install, point)
        require(len(leftovers()) == 1 and slots() == before, f"{point}: {leftovers()}, slots {before} -> {slots()}")
        log = run(("gc", "--dry-run"))
        require("would remove 1 leftover(s)" in log and len(leftovers()) == 1, f"{point}: gc --dry-run:\n{log}")
        log = run(("gc",))
        require("removed 1 leftover(s)" in log and not leftovers() and slots() == before, f"{point}: gc:\n{log}")
        consistent(old)
    print("PASS t20a-install", flush=True)


def t20b_killed_lookup(root):
    # `qpk add` downloads a git package to find its kind. A kill there leaves no slot either.
    seed(root, "t20-lookup")
    repo = Path("repo").resolve()
    repo.mkdir()
    (repo / "quickpack.yaml").write_text("package:\n  name: looked\n  version: 1.0.0\n  kind: lib\n  license: MIT\n")
    (repo / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "one"]):
        subprocess.run([*git, *args], check=True)
    url = "https://example.invalid/looked.git"
    add = ("add", f"git+{url}@main", "--name", "looked")
    env = {"GIT_ALLOW_PROTOCOL": "file:https", "GIT_CONFIG_COUNT": "1",
           "GIT_CONFIG_KEY_0": f"url.file://{repo}.insteadOf", "GIT_CONFIG_VALUE_0": url}
    before = slots()
    proc = start(add, "crash:lookup", env)
    log, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode == 86, f"the lookup was not reached (exit {proc.returncode}):\n{log}")
    require(len(leftovers()) == 1 and slots() == before, f"a killed lookup: {leftovers()}, slots {before} -> {slots()}")
    finish(start(add, extra_env=env))
    require(not leftovers() and Path(".quickpack/libs/looked/LICENSE").exists(), f"add after a killed lookup left {leftovers()}")
    print("PASS t20b-lookup", flush=True)


def t20c_killed_recovery(root):
    # Recovery puts the earlier `quickpack.lock` back too, also if it is killed on the way.
    for point in ("crash:restore-written", "crash:restore-exchanged"):
        old = seed(root, f"t20-{point.replace(':', '-')}")
        run(install, "crash:exchanged")
        (Path(".quickpack") / data).write_bytes(b"corrupted\n")
        lock.write_bytes(b"# edited after the kill\n" + old[1])
        run(("recover",), point)
        require(lock.read_bytes() != old[1] and "restore.tmp" in leftovers(), f"{point}: the kill came at another step")
        run(("recover",))
        consistent(old)
        require(not leftovers(), f"{point}: recovery left {leftovers()}")
    print("PASS t20c-restore", flush=True)


def t20f_killed_clean(root):
    # `qpk clean` moves the store aside before it becomes trash. After a kill there, the next command removes it.
    seed(root, "t20-clean-kept")
    run(("clean",), "crash:clean-kept")
    require([n[:5] for n in leftovers()] == ["kept-"] and not Path(".quickpack").exists(), f"the kill came at another step: {leftovers()}")
    log = run(("gc", "--dry-run"))
    require("would remove 1 leftover(s)" in log and len(leftovers()) == 1, f"gc --dry-run:\n{log}")
    log = run(("gc",))
    require("removed 1 leftover(s)" in log and not leftovers(), f"gc left {leftovers()}:\n{log}")
    # A folder of qpk itself stays, and qpk says once where it is.
    Path(".qpk-history/kept-abcdef/store/src").mkdir(parents=True)
    log = run(("gc",))
    require(log.count("'kept-abcdef'") == 1 and Path(".qpk-history/kept-abcdef/store/src").exists(), f"gc and a kept home:\n{log}")
    # A folder that qpk cannot open stays too. The dry run names it and goes on.
    locked = Path(".qpk-history/kept-locked")
    locked.mkdir()
    locked.chmod(0)
    log = run(("gc", "--dry-run"))
    locked.chmod(0o700)
    require("cannot look into 'kept-locked'" in log, f"gc --dry-run and a folder without permission:\n{log}")
    print("PASS t20f-clean", flush=True)


def t20d_unfinished_link(root):
    # The repair of the command links removes a link that got no command name.
    seed(root, "t20-link")
    pkg = Path("tool").resolve()
    (pkg / "bin").mkdir(parents=True)
    (pkg / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
    (pkg / "bin/tool").write_text("#!/bin/sh\necho tool\n")
    (pkg / "bin/tool").chmod(0o755)
    (pkg / "quickpack.yaml").write_text("package:\n  name: tool\n  version: 1.0.0\n  kind: lib\n  license: MIT\nbin:\n  tool: bin/tool\n")
    links = {"QPK_INSTALL_DIR": str(Path("links").resolve())}
    proc = start(("install", "-g", "--no-modify-path", f"path:{pkg}"), "crash:link-made", links)
    log, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode == 86 and [p.name[:9] for p in Path("links").iterdir()] == [".qpk-bin-"], f"no unfinished link:\n{log}")
    finish(start(("recover", "-g"), extra_env=links))
    require([p.name for p in Path("links").iterdir()] == ["tool"], f"links after the repair: {list(Path('links').iterdir())}")
    print("PASS t20d-link", flush=True)


def t20e_build_lives_on(root):
    import time

    # The build of a killed qpk may still write. That stops no later command, and in the end nothing is left.
    old = seed(root, "t20-build-lives-on")
    home = Path("home").resolve()
    os.mkfifo(home / "gate")
    build = f'echo ready > {home}/ready; read token < {home}/gate; mkdir -p "$HOME/late" sub; echo x > "$HOME/late/f"; echo x > sub/f; echo done > {home}/done'
    text = manifest_file.read_text()
    old_build = next(line for line in text.splitlines() if line.startswith("    build: "))
    manifest_file.write_text(text.replace(old_build, f"    build: {json.dumps(build)}"))
    run(("approve", "fixture"))
    proc = start(("install", "--allow-builds"))
    end = time.monotonic() + HANG_LIMIT_S
    while not (home / "ready").exists():
        if proc.poll() is not None or time.monotonic() > end:
            stop(proc)
            require(False, "the build did not start")
        time.sleep(0.02)
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=HANG_LIMIT_S)
    require(leftovers(), "the killed install left nothing")
    run(("gc",))
    try:
        gate = os.open(home / "gate", os.O_WRONLY | os.O_NONBLOCK)
    except OSError:
        gate = None  # The build ended together with qpk.
    if gate is not None:
        os.write(gate, b"go\n")
        os.close(gate)
        end = time.monotonic() + 30
        while not (home / "done").exists() and time.monotonic() < end:
            run(("gc",))
            time.sleep(0.02)
    proc.stdout.close()
    run(("gc",))
    require(not leftovers(), f"after the build ended, gc left {leftovers()}")
    consistent(old)
    print("PASS t20e-build-lives-on", flush=True)


def t21_temporary_folder_of_publish(root):
    # The large files of `qpk publish` are where `qpk store gc` finds them after a kill.
    import time

    seed(root, "t21-publish")  # Its install makes the shared store.
    staging, tmp = Path("qpk-home/store/.staging").resolve(), Path("tmp").resolve()
    env = {"HOME": str(Path("home").resolve()), "QUICKPACK_HOME": str(Path("qpk-home").resolve()), "TMPDIR": str(tmp)}
    repo = Path("repo").resolve()
    repo.mkdir()
    os.chdir(repo)
    manifest_file.write_text("package:\n  name: pub\n  version: 1.0.0\n  kind: lib\n  license: MIT\n")
    Path("LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "one"]):
        subprocess.run([*git, *args], check=True)

    def folders():
        return sorted(p.name for p in staging.iterdir()) + sorted(p.name for p in tmp.iterdir())

    before = folders()
    proc = start(("publish", "--check"), "crash:publish-staged", env)
    log, _ = proc.communicate(timeout=HANG_LIMIT_S)
    left = [name for name in folders() if name not in before]
    require(proc.returncode == 86 and len(left) == 1 and left[0].startswith("t-"), f"publish (exit {proc.returncode}) left {left}:\n{log}")
    finish(start(("store", "gc"), extra_env=env))
    require(not list(staging.iterdir()), f"store gc left {list(staging.iterdir())}")

    # While `qpk publish` runs, `qpk store gc` waits for it.
    first = start(("publish", "--check"), "pause:publish-staged", env)
    _, status = os.waitpid(first.pid, os.WUNTRACED)
    require(os.WIFSTOPPED(status), "publish did not reach the pause")
    second = start(("store", "gc"), extra_env=env)
    time.sleep(0.5)
    used = list(staging.iterdir())
    waits = second.poll() is None
    os.kill(first.pid, signal.SIGCONT)
    first.communicate(timeout=HANG_LIMIT_S)
    log = finish(second)
    require(waits and len(used) == 1, f"store gc did not wait for publish: {used}")
    line = f"qpk: waiting for another qpk process that uses the shared store ({env['QUICKPACK_HOME']}/store/.lock)...\n"
    require(log.count(line) == 1, f"store gc did not say once that it waits:\n{log}")
    require(not list(staging.iterdir()), f"publish left {list(staging.iterdir())}")
    print("PASS t21-publish-temporary-folder", flush=True)


def t22_slot_of_qpk_060(root):
    # qpk 0.6.0 wrote locks of version 1 with v1 digests. Its store and its slot are not damaged, but no
    # rollback restores them (#2090).
    seed(root, "t22-qpk-060")
    run()
    slot = Path(".qpk-history") / Path(".quickpack/.qpk-previous").read_text()
    for store in (Path(".quickpack"), slot / "store"):
        own = store / ".qpk-lock"
        text = own.read_text()
        m = re.search(r"^    packages:\n((?:      .*\n)+)", text, flags=re.M)
        require(m, f"no packages in {own}:\n{text}")
        pkgs = "\n".join(line[4:] for line in m.group(1).splitlines()) + "\n"
        pkgs = re.sub(r"^    (?:base_identity_sha256|source_sha256): .*\n", "", pkgs, flags=re.M)
        pkgs = re.sub(r"^    edges:\n(?:      .*\n)+", "    required_by:\n      - recovery\n", pkgs, flags=re.M)
        pkgs, n = re.subn(r'^    prepared_sha256: "?sha256-tree-v2:([0-9a-f]{64})"?$', r"    sha256: \1", pkgs, flags=re.M)
        require(n == 1, f"no digest in {own}:\n{text}")
        own.chmod(0o644)
        own.write_text("version: 1\npackages:\n" + pkgs)
    digest = slot / "digest"
    v1 = digest.read_text().strip().removeprefix("sha256-tree-v2:")
    digest.chmod(0o644)
    digest.write_text(v1 + "\n")

    proc = start(rollback)
    log, _ = proc.communicate(timeout=HANG_LIMIT_S)
    require(proc.returncode != 0 and f"qpk rollback: cannot go back to {slot}: " in log and log.endswith("error: PreviousTooOld\n"),
            f"rollback to a slot of qpk 0.6.0 (exit {proc.returncode}):\n{log}")
    require("qpk lock" not in log, f"rollback asks for `qpk lock`, which cannot change the slot:\n{log}")

    patch.write_text("newer\n")
    log = run()
    require("legacy v1 tree digest" not in log and "do not match their lock" not in log, f"a store of qpk 0.6.0 called damaged:\n{log}")
    require(not Path(".quickpack/.qpk-previous").exists(), "the new store points to a slot that no rollback restores")
    # Only the user knows if they are still wanted.
    old, log = slots(), run(("gc",))
    require(len(old) == 2 and slots() == old and log.count("qpk gc: kept ") == 2, f"gc left {slots()} of {old}:\n{log}")
    print("PASS t22-slot-of-qpk-060", flush=True)


original = Path.cwd()
with tempfile.TemporaryDirectory(prefix="qpk-recovery-") as tmp:
    root = Path(tmp).resolve()
    try:
        for args in (install, rollback):
            if args == install:
                for fault in ("crash:locked", "crash:staged", "enospc:stage", "enospc:copy-extract"):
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
        t6_optional_read_recovery(root)
        t7_publication_class(root)
        t15_enospc_gc_and_clean(root)
        t16_enospc_patch_edit_manifest(root)
        t17_patch_edit_post_rename_sync_preserves_overlay(root)
        t18_project_lock_concurrency_and_reclaim(root)
        t19_two_commands_at_once_lose_nothing(root)
        t20a_killed_install(root)
        t20b_killed_lookup(root)
        t20c_killed_recovery(root)
        t20d_unfinished_link(root)
        t20e_build_lives_on(root)
        t20f_killed_clean(root)
        t21_temporary_folder_of_publish(root)
        t22_slot_of_qpk_060(root)
    finally:
        os.chdir(original)
        for cur, dirs, files in os.walk(root):
            try:
                os.chmod(cur, 0o700)
            except OSError:
                pass
            for fn in files:
                p = Path(cur) / fn
                if not p.is_symlink():
                    try:
                        os.chmod(p, 0o600)
                    except OSError:
                        pass
PY
