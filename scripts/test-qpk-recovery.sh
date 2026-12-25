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
qs_run_python_block python3 -I - "${1:-./zig-out/bin/qpk}" <<'PY'
import hashlib
import os
import json
import shlex
import shutil
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve(strict=True)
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
            out, _ = proc.communicate(timeout=30)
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
    check_previous_slot_exists()
    # Next command converges and keeps lock inode untouched.
    run(("install", "--frozen"))
    require(os.path.samefile("quickpack.lock", "lock-inode"), "frozen recovery replaced lock inode")
    consistent(old)
    check_previous_slot_exists()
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
        out, _ = proc.communicate(timeout=30)
        require(proc.returncode != 0 and "RecoveryRequired" in out,
                f"{cmd} must fail with RecoveryRequired (rc={proc.returncode})\n{out}")
        require(pending.read_bytes() == p_bytes and journal_meta.read_bytes() == j_bytes,
                f"{cmd} modified pending/journal on read-only path!")
        require(lock.read_bytes() == old[1], f"{cmd} modified quickpack.lock on read-only path!")
        run(("recover",))
        consistent(exchanged)
        proc2 = start(cmd)
        out2, _ = proc2.communicate(timeout=30)
        require(proc2.returncode == 0, f"{cmd} failed after recover (rc={proc2.returncode})\n{out2}")
        if want is not None:
            require(want in out2, f"{cmd} output missing {want!r}:\n{out2}")
        print(f"PASS reader-refuse-then-recover-{label}", flush=True)

    # Writer command (`install --offline`) takes LOCK_EX and recovers directly.
    old = seed(root, "writer-recover-offline")
    run(install, "crash:exchanged")
    exchanged = live()
    proc_off = start(("install", "--offline"))
    out_off, _ = proc_off.communicate(timeout=30)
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
    out, _ = proc.communicate(timeout=30)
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
        check_previous_slot_exists()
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
        out, _ = proc.communicate(timeout=30)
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

    # 7. Runtime journal recovery: absolute stage= under toolchainsRoot recovers;
    #    symlinked HOME realpath form recovers; absolute stage= outside history gives RecoveryRequired.
    rt_case = root / "t6-runtime-anchor"
    rt_case.mkdir()
    os.chdir(rt_case)
    real_home = rt_case / "real-home"
    real_home.mkdir()
    sym_home = rt_case / "sym-home"
    os.symlink(real_home, sym_home)
    tc_real = real_home / ".quickpack/toolchains/quicksilver"
    tc_sym = sym_home / ".quickpack/toolchains/quicksilver"
    ver = "v1"
    hist_rt = tc_real / ".history" / ver
    # Install a genuine verified runtime slot via `qpk runtime install` (single owner of .qpk-runtime).
    lib_name = "libquicksilver.dylib" if sys.platform == "darwin" else "libquicksilver.so"
    tools_dir = rt_case / "tools"
    tools_dir.mkdir()
    fake_zig = tools_dir / "zig"
    fake_zig.write_text(
        f"#!/bin/sh\nset -eu\nmkdir -p zig-out/bin zig-out/lib\n"
        f"printf '#!/bin/sh\\necho rt-v1\\n' > zig-out/bin/qpk\nchmod +x zig-out/bin/qpk\n"
        f"printf 'lib-payload\\n' > zig-out/lib/{lib_name}\n"
    )
    os.chmod(fake_zig, 0o755)
    upstream = rt_case / "upstream"
    subprocess.run(["git", "init", "-q", str(upstream)], check=True)
    (upstream / "gen").write_text("v1\n")
    subprocess.run(["git", "-C", str(upstream), "add", "gen"], check=True)
    subprocess.run(
        ["git", "-C", str(upstream), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
         "commit", "-qm", "v1"],
        check=True,
    )
    subprocess.run(["git", "-C", str(upstream), "tag", ver], check=True)
    commit_sha = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    fixture_url = "https://github.com/fixture/quicksilver.git"
    rt_install_env = {
        "HOME": str(real_home),
        "QUICKPACK_HOME": "",
        "PATH": f"{tools_dir}:{os.environ['PATH']}",
        "GIT_ALLOW_PROTOCOL": "file",
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.file://{upstream}.insteadOf",
        "GIT_CONFIG_VALUE_0": fixture_url,
    }
    proc = start(("runtime", "approve", ver, "--repo", fixture_url, "--commit", commit_sha), extra_env=rt_install_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"t6-rt-approve failed: rc={proc.returncode}\n{out}")
    proc = start(
        ("runtime", "install", ver, "--repo", fixture_url, "--commit", commit_sha, "--allow-builds"),
        extra_env=rt_install_env,
    )
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"t6-rt-install failed: rc={proc.returncode}\n{out}")

    stage_rt = hist_rt / "qpk-stage1"
    for d in (stage_rt / "bin", stage_rt / "lib"):
        d.mkdir(parents=True)

    # For a stage-not-exchanged (stage inode == journal inode, live != stage), recovery cleans pending/journal
    # without running verify_fn, proving both normalization and recovery end-to-end!
    st_ino = os.lstat(stage_rt).st_ino
    rt_env_sym = {"HOME": str(sym_home), "QUICKPACK_HOME": ""}

    # 7a: absolute stage= using symlinked HOME path recovers cleanly.
    (hist_rt / "pending").write_text("v1\nversion=v1\n")
    (hist_rt / "journal").write_text(
        f"v1\nstage={tc_sym}/.history/{ver}/qpk-stage1\ninode={st_ino}\nprior=\nkeep=1\n"
    )
    proc = start(("runtime", "use", ver), extra_env=rt_env_sym)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"t6-rt-abs-sym failed: rc={proc.returncode}\n{out}")
    require(not (hist_rt / "pending").exists() and not (hist_rt / "journal").exists(),
            "t6-rt-abs-sym: journal not cleaned after recovery")
    print("PASS t6-rt-abs-sym", flush=True)

    # 7b: absolute stage= written with realpath (resolved) recovers when invoked through symlinked HOME!
    tc_canonical = tc_real.resolve()
    (hist_rt / "pending").write_text("v1\nversion=v1\n")
    (hist_rt / "journal").write_text(
        f"v1\nstage={tc_canonical}/.history/{ver}/qpk-stage1\ninode={st_ino}\nprior=\nkeep=1\n"
    )
    proc = start(("runtime", "use", ver), extra_env=rt_env_sym)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"t6-rt-abs-realpath failed: rc={proc.returncode}\n{out}")
    require(not (hist_rt / "pending").exists() and not (hist_rt / "journal").exists(),
            "t6-rt-abs-realpath: journal not cleaned after recovery")
    print("PASS t6-rt-abs-realpath", flush=True)

    # 7c: runtime absolute stage= outside history gives RecoveryRequired!
    (hist_rt / "pending").write_text("v1\nversion=v1\n")
    (hist_rt / "journal").write_text(
        f"v1\nstage=/tmp/outside-history/qpk-stage1\ninode={st_ino}\nprior=\nkeep=1\n"
    )
    expect_recovery_required("t6-rt-abs-outside", ("runtime", "use", ver), extra_env=rt_env_sym)
    require((hist_rt / "pending").exists() and (hist_rt / "journal").exists(),
            "t6-rt-abs-outside: recovery modified journal/pending")
    print("PASS t6-rt-abs-outside", flush=True)


def t7_publication_class(root):
    """#1106 part 2 / #977 item 2 (qpk-publication-class rev 3.1): T1-T6, T8, T10, T11, T13, T14."""
    # Build two valid runtime slots v1 and v2 under a scratch QUICKPACK_HOME.
    rt_root = root / "t7-rt"
    qp_home = rt_root / "qp-home"
    tc_root = qp_home / "toolchains" / "quicksilver"
    lib_name = "libquicksilver.dylib" if sys.platform == "darwin" else "libquicksilver.so"
    for ver in ("v1", "v2"):
        slot = tc_root / ver
        (slot / "bin").mkdir(parents=True)
        (slot / "lib").mkdir(parents=True)
        bin_f = slot / "bin" / "qpk"
        lib_f = slot / "lib" / lib_name
        bin_f.write_text(f"#!/bin/sh\necho {ver}\n")
        os.chmod(bin_f, 0o755)
        lib_f.write_text(f"lib-{ver}\n")
        os.chmod(lib_f, 0o644)
        bin_sha = hashlib.sha256(bin_f.read_bytes()).hexdigest()
        file_sha = hashlib.sha256(lib_f.read_bytes()).hexdigest()
        lib_sha = hashlib.sha256(f"F\x00{lib_name}\x00644\x00{file_sha}\n".encode()).hexdigest()
        (slot / ".qpk-runtime").write_text(
            f"v1\nversion={ver}\ncommit={'0'*40}\nepoch=1\n"
            f"bin_dir=bin\nlib_dir=lib\nbin_sha256={bin_sha}\nlib_sha256={lib_sha}\n"
        )
    rt_env = {"QUICKPACK_HOME": str(qp_home)}

    def select_v1():
        proc = start(("runtime", "use", "v1"), extra_env=rt_env)
        out, _ = proc.communicate(timeout=30)
        require(proc.returncode == 0, f"t7-select-v1 failed: rc={proc.returncode}\n{out}")
        v1_t = os.readlink(qp_home / "current")
        require(v1_t.endswith("/v1"), f"t7-select-v1 unexpected current: {v1_t}")
        return v1_t

    seed(root, "t7-pub-order")
    v1_target = select_v1()
    require(os.readlink(Path(".quickpack/runtime")) == v1_target, "t7: initial pin not v1")

    # T1: `.quickpack` chmod 500, then `use v2` -> rc != 0; current and pin stay v1; "nothing switched".
    os.chmod(".quickpack", 0o500)
    try:
        proc = start(("runtime", "use", "v2"), extra_env=rt_env)
        out, _ = proc.communicate(timeout=30)
        require(proc.returncode != 0, f"T1: expected failure\n{out}")
        require("nothing switched" in out, f"T1: expected 'nothing switched' in output:\n{out}")
        require(os.readlink(qp_home / "current") == v1_target, "T1: current switched before pin!")
        require(os.readlink(Path(".quickpack/runtime")) == v1_target, "T1: pin changed!")
    finally:
        os.chmod(".quickpack", 0o755)
    print("PASS T1-chmod500-nothing-switched", flush=True)

    # T2: `.quickpack` chmod 000, then `use v2` -> refused at open; current stays v1.
    os.chmod(".quickpack", 0o000)
    try:
        proc = start(("runtime", "use", "v2"), extra_env=rt_env)
        out, _ = proc.communicate(timeout=30)
        require(proc.returncode != 0, f"T2: expected failure\n{out}")
        require(".quickpack" in out, f"T2: expected .quickpack diagnostic:\n{out}")
        require(os.readlink(qp_home / "current") == v1_target, "T2: current switched!")
    finally:
        os.chmod(".quickpack", 0o755)
    print("PASS T2-chmod000-refused-at-open", flush=True)

    # T3: `.quickpack/runtime` is a directory, then `use v2` -> refused by preflight; current stays v1.
    Path(".quickpack/runtime").unlink()
    Path(".quickpack/runtime").mkdir()
    try:
        proc = start(("runtime", "use", "v2"), extra_env=rt_env)
        out, _ = proc.communicate(timeout=30)
        require(proc.returncode != 0, f"T3: expected failure\n{out}")
        require("nothing switched" in out, f"T3: expected 'nothing switched':\n{out}")
        require(os.readlink(qp_home / "current") == v1_target, "T3: current switched!")
    finally:
        Path(".quickpack/runtime").rmdir()
    select_v1()
    print("PASS T3-pin-is-dir-preflight", flush=True)

    # T4: `~/.quickpack/current` is a directory, then `use v2` -> refused by preflight; pin stays v1.
    (qp_home / "current").unlink()
    (qp_home / "current").mkdir()
    try:
        proc = start(("runtime", "use", "v2"), extra_env=rt_env)
        out, _ = proc.communicate(timeout=30)
        require(proc.returncode != 0, f"T4: expected failure\n{out}")
        require("nothing switched" in out, f"T4: expected 'nothing switched':\n{out}")
        require(os.readlink(Path(".quickpack/runtime")) == v1_target, "T4: pin switched before current preflight!")
    finally:
        (qp_home / "current").rmdir()
    select_v1()
    print("PASS T4-current-is-dir-preflight", flush=True)

    # T6b: `crash:pin-staged`, then `use v2` -> leftover exists only under `.qpk-history/.trash-*`.
    before_store = set(os.listdir(".quickpack"))
    proc = start(("runtime", "use", "v2"), fault="crash:pin-staged", extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 86, f"T6b: expected rc 86, got {proc.returncode}\n{out}")
    require(set(os.listdir(".quickpack")) == before_store,
            f"T6b: unexpected leftover inside .quickpack: {set(os.listdir('.quickpack')) - before_store}")
    trash_entries = [n for n in os.listdir(".qpk-history") if n.startswith(".trash-")]
    require(len(trash_entries) == 1, f"T6b: expected 1 .trash-* entry in .qpk-history, got {trash_entries}")
    require(os.readlink(qp_home / "current") == v1_target, "T6b: current switched on crash:pin-staged")
    require(os.readlink(Path(".quickpack/runtime")) == v1_target, "T6b: pin switched on crash:pin-staged")
    # Re-running `use v1` sweeps the leftover `.trash-*` entry.
    select_v1()
    require(not [n for n in os.listdir(".qpk-history") if n.startswith(".trash-")],
            "T6b: setPin did not sweep leftover .trash-*")
    print("PASS T6b-crash-pin-staged-only-in-history-trash", flush=True)

    # T5: `enospc:before-current`, then `use v2` -> pin v2, current v1, step-3 message; re-run converges both.
    proc = start(("runtime", "use", "v2"), fault="enospc:before-current", extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode != 0, f"T5: expected failure\n{out}")
    require("project pinned to v2; ~/.quickpack/current not switched (NoSpaceLeft); run: qpk runtime use v2" in out,
            f"T5: unexpected step-3 message:\n{out}")
    require(os.readlink(Path(".quickpack/runtime")).endswith("/v2"), "T5: pin did not move to v2")
    require(os.readlink(qp_home / "current") == v1_target, "T5: current moved despite enospc:before-current")
    proc = start(("runtime", "use", "v2"), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T5 re-run failed: rc={proc.returncode}\n{out}")
    require(os.readlink(Path(".quickpack/runtime")).endswith("/v2"), "T5 re-run: pin not v2")
    require(os.readlink(qp_home / "current").endswith("/v2"), "T5 re-run: current not v2")
    select_v1()
    print("PASS T5-enospc-before-current-and-rerun", flush=True)

    # T11: regular-file or symlinked `.quickpack`, then `use v2` -> refused at open; current stays v1.
    for kind_label in ("regular-file", "symlink"):
        case_dir = root / f"t7-t11-{kind_label}"
        case_dir.mkdir()
        os.chdir(case_dir)
        if kind_label == "regular-file":
            Path(".quickpack").write_text("not a dir\n")
        else:
            target_dir = case_dir / "real-store"
            target_dir.mkdir()
            os.symlink(target_dir, ".quickpack")
        proc = start(("runtime", "use", "v2"), extra_env=rt_env)
        out, _ = proc.communicate(timeout=30)
        require(proc.returncode != 0, f"T11 ({kind_label}): expected failure\n{out}")
        require(os.readlink(qp_home / "current") == v1_target, f"T11 ({kind_label}): current switched!")
    print("PASS T11-regular-and-symlink-store-refused", flush=True)

    # T6a: plant `.qpk-history/.trash-abc123/x`, remove `.quickpack`, run `qpk gc` -> exit 0; trash gone.
    t6a_dir = root / "t7-t6a"
    t6a_dir.mkdir()
    os.chdir(t6a_dir)
    trash_p = t6a_dir / ".qpk-history" / ".trash-abc123"
    trash_p.mkdir(parents=True)
    (trash_p / "x").write_text("stale\n")
    proc = start(("gc",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T6a: expected gc exit 0, got {proc.returncode}\n{out}")
    require(not trash_p.exists(), "T6a: .trash-abc123 not swept by gc")
    print("PASS T6a-gc-sweeps-trash-without-live-store", flush=True)

    # T8: `clean` with a non-empty chmod 0500 subdirectory in `.quickpack` -> exit 0; live gone; no .trash-* left; later gc exits 0.
    t8_dir = root / "t7-t8"
    t8_dir.mkdir()
    os.chdir(t8_dir)
    locked_sub = t8_dir / ".quickpack" / "locked-sub"
    locked_sub.mkdir(parents=True)
    (locked_sub / "payload.txt").write_text("cannot-unlink-without-chmod\n")
    os.chmod(locked_sub, 0o500)
    proc = start(("clean",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T8: clean failed: rc={proc.returncode}\n{out}")
    require(not (t8_dir / ".quickpack").exists(), "T8: live .quickpack still exists after clean")
    if (t8_dir / ".qpk-history").exists():
        leftover = [n for n in os.listdir(t8_dir / ".qpk-history") if n.startswith(".trash-")]
        require(not leftover, f"T8: .trash-* left behind after clean: {leftover}")
    proc = start(("gc",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T8: later gc failed: rc={proc.returncode}\n{out}")
    print("PASS T8-clean-chmod0500-subdir-and-gc", flush=True)

    # T13: `clean` with `.quickpack` and no `.qpk-history`; `clean` with no `.quickpack` -> both exit 0.
    t13_dir = root / "t7-t13"
    t13_dir.mkdir()
    os.chdir(t13_dir)
    (t13_dir / ".quickpack").mkdir()
    proc = start(("clean",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T13 (no history): clean failed: rc={proc.returncode}\n{out}")
    require(not (t13_dir / ".quickpack").exists(), "T13 (no history): .quickpack not removed")
    proc = start(("clean",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T13 (no live): clean failed: rc={proc.returncode}\n{out}")
    print("PASS T13-clean-edge-cases", flush=True)

    # T14: `init`, `runtime use v2`, then `gc` -> gc exits 0.
    t14_dir = root / "t7-t14"
    t14_dir.mkdir()
    os.chdir(t14_dir)
    proc = start(("init", "t14-app"), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T14 init failed: rc={proc.returncode}\n{out}")
    proc = start(("runtime", "use", "v2"), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T14 runtime use failed: rc={proc.returncode}\n{out}")
    require((t14_dir / ".qpk-history").is_dir(), "T14: setPin did not create .qpk-history")
    proc = start(("gc",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T14 gc failed after init+use: rc={proc.returncode}\n{out}")
    print("PASS T14-init-runtime-use-gc-exits-0", flush=True)

    # T10: two project installs, `use v2`, then `rollback` -> prints restored pin and warns manifest disagreement.
    seed(root, "t7-t10")
    select_v1()
    # Second install captures prior generation (pinned to v1) into history slot.
    source.write_text("gen-two\n")
    proc = start(("install", "--no-build"), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T10 second install failed: rc={proc.returncode}\n{out}")
    # Update manifest toolchain.quicksilver to v2 and switch pin to v2.
    m_text = manifest_file.read_text()
    manifest_file.write_text(m_text + "\ntoolchain:\n  quicksilver: v2\n")
    proc = start(("runtime", "use", "v2"), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T10 runtime use v2 failed: rc={proc.returncode}\n{out}")
    require(os.readlink(Path(".quickpack/runtime")).endswith("/v2"), "T10: pin not v2 before rollback")
    # Rollback restores gen-one (pinned to v1), prints restored pin, and warns about manifest mismatch with v2.
    proc = start(("rollback",), extra_env=rt_env)
    out, _ = proc.communicate(timeout=30)
    require(proc.returncode == 0, f"T10 rollback failed: rc={proc.returncode}\n{out}")
    require(os.readlink(Path(".quickpack/runtime")).endswith("/v1"), "T10: rollback did not restore v1 pin")
    require("restored runtime pin -> v1" in out, f"T10: missing restored pin notice:\n{out}")
    require("disagrees with quickpack.yaml toolchain.quicksilver 'v2'" in out,
            f"T10: missing manifest disagreement warning:\n{out}")
    print("PASS T10-rollback-restored-pin-and-manifest-warning", flush=True)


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

    # 1. ENOSPC during `qpk gc` delete preserves live store, history, and passes `qpk verify`.
    run(("gc",), "enospc:gc-delete")
    consistent(snap_before_gc)
    slots_after_fail = sorted(p.name for p in hist_dir.iterdir() if p.name.startswith("qpk-"))
    require(slots_after_fail == slots_before,
            f"enospc:gc-delete altered history slots: {slots_before} -> {slots_after_fail}")
    run(("verify",))

    # Re-running `qpk gc` cleanly succeeds and removes the unreachable slot.
    run(("gc",))
    consistent(snap_before_gc)
    slots_after_gc = sorted(p.name for p in hist_dir.iterdir() if p.name.startswith("qpk-"))
    require(len(slots_after_gc) < len(slots_before),
            f"clean qpk gc did not remove unreachable slot: {slots_before} -> {slots_after_gc}")
    run(("verify",))
    print("PASS t15-enospc-gc-delete", flush=True)

    # 2. ENOSPC during `qpk clean` preserves live `.quickpack/` intact and passes `qpk verify`.
    run(("clean",), "enospc:clean")
    consistent(snap_before_gc)
    run(("verify",))

    # Re-running `qpk clean` removes `.quickpack/` cleanly.
    run(("clean",))
    require(not Path(".quickpack").exists(), "qpk clean did not remove .quickpack")
    print("PASS t15-enospc-clean", flush=True)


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

    out_r, _ = p_read.communicate(timeout=30)
    out_w, _ = p_write.communicate(timeout=30)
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
    out_leg, _ = p_leg.communicate(timeout=30)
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
    out_run, _ = p_run.communicate(timeout=30)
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
