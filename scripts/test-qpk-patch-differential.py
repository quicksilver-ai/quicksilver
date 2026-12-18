#!/usr/bin/env python3
"""Seeded differential test of the quickpack patcher against strict `git apply -p1`.

Usage: test-qpk-patch-differential.py <qpk-patch-probe> [--cases N] [--seed S] [--git PATH]

Environment:
  QPK_PATCH_DIFF_CASES  number of generated cases (default 600)
  QPK_PATCH_DIFF_SEED   seed (default 20261217)
"""
import os
import random
import shutil
import stat
import subprocess
import sys
import tempfile

PROBE = sys.argv[1] if len(sys.argv) > 1 else "zig-out/bin/qpk-patch-probe"
GIT = "git"
CASES = int(os.environ.get("QPK_PATCH_DIFF_CASES", "600"))
SEED = int(os.environ.get("QPK_PATCH_DIFF_SEED", "20261217"))

# Appendix A: rules where qpk may refuse a patch that git applies.
REFUSAL_ALLOWLIST = {"R1", "R2", "R2a", "R3", "R4", "R6", "R7", "R8", "R9"}
MAX_LINES = 8


def isolated_env(home):
    env = dict(os.environ)
    env.update({
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "HOME": home,
        "GIT_CEILING_DIRECTORIES": "/",
        "GIT_TERMINAL_PROMPT": "0",
    })
    return env


def norm_files(files):
    out = {}
    for k, v in files.items():
        if isinstance(v, tuple):
            out[k] = (v[0], bool(v[1]))
        else:
            out[k] = (v, False)
    return out


def expected_dirs(files):
    dirs = set()
    for rel in files:
        parts = rel.split("/")
        for i in range(1, len(parts)):
            dirs.add("/".join(parts[:i]))
    return dirs


def snapshot(d):
    """Return (files, dirs): files = {rel: (bytes, exec)}, dirs = set(rel)."""
    files = {}
    dirs = set()
    for dp, dn, fn in os.walk(d):
        dn.sort()
        rel_dp = os.path.relpath(dp, d)
        if rel_dp != ".":
            dirs.add(rel_dp.replace(os.sep, "/"))
        for f in sorted(fn):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, d).replace(os.sep, "/")
            st = os.lstat(p)
            files[rel] = (open(p, "rb").read(), bool(stat.S_IMODE(st.st_mode) & 0o111))
    return files, dirs


def write_tree(d, files):
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)
    for rel, data in files.items():
        if isinstance(data, tuple):
            data, exec_bit = data
        else:
            exec_bit = False
        full = os.path.join(d, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(data)
        if exec_bit:
            os.chmod(full, 0o755)


LINE_POOL = [
    b"a\n", b"b\n", b"c\n", b"\n", b"a\r\n", b"b\r\n", b"one\n", b"two\n",
    b"-- x\n", b"--- x\n", b"+++ x\n", b"@@ x\n", b"\\ x\n", b"x\n",
]


def random_content(rng):
    n = rng.randint(0, MAX_LINES)
    lines = []
    for i in range(n):
        if rng.random() < 0.25:
            lines.append(b"line%d\n" % i)
        elif rng.random() < 0.2:
            lines.append(rng.choice(LINE_POOL))
        else:
            lines.append(b"l%d\n" % rng.randint(0, 3))
    if rng.random() < 0.15:
        return b"".join(lines) + rng.choice([b"tail", b"tail\r"])
    return b"".join(lines)


def random_files(rng):
    files = {}
    for rel in ("src/v.txt", "src/w.txt"):
        if rng.random() < 0.8:
            files[rel] = random_content(rng)
    if rng.random() < 0.35:
        files["src/deep/f"] = random_content(rng)
    if rng.random() < 0.2:
        files["src/e.txt"] = b""
    if rng.random() < 0.2:
        files["src/s.sh"] = (random_content(rng), True)
    return files


def mutate_files(rng, old):
    new = dict(old)
    # Delete a file.
    if len(new) > 1 and rng.random() < 0.25:
        victim = rng.choice(sorted(new))
        del new[victim]
    # Create a file.
    if rng.random() < 0.3:
        new["src/new.txt"] = random_content(rng)
    # Modify files.
    for rel in list(new):
        if rng.random() < 0.7:
            data = new[rel]
            exec_bit = False
            if isinstance(data, tuple):
                data, exec_bit = data
            lines = data.splitlines(keepends=True)
            if lines and rng.random() < 0.7:
                i = rng.randrange(len(lines))
                lines[i] = b"m%d\n" % rng.randint(0, 99)
            if rng.random() < 0.35 and lines:
                del lines[rng.randrange(len(lines))]
            if rng.random() < 0.35:
                lines.insert(rng.randint(0, len(lines)), b"ins\n")
            new[rel] = (b"".join(lines), True) if exec_bit else b"".join(lines)
    # Drop empty old file to allow a pure create of empty file via git.
    if not new or new == old:
        new["src/chg.txt"] = b"z\n"
    return new


def mutate_patch(rng, patch):
    """Mutate patch text in one of the ways listed in paths.tsv."""
    lines = patch.splitlines(keepends=True)
    if not lines:
        return patch, False
    kind = rng.randrange(6)
    if kind == 0:
        # Change new_start on a hunk header line.
        idxs = [i for i, l in enumerate(lines) if l.startswith(b"@@ -")]
        if not idxs:
            return patch, False
        i = rng.choice(idxs)
        line = lines[i].decode()
        try:
            inner = line.split("@@")[1].strip().split()
            old_part, new_part = inner[0], inner[1]
            new_start = int(new_part[1:].split(",")[0])
            delta = rng.choice([1, -1, 2])
            bumped = max(1, new_start + delta)
            if new_part.startswith("+"):
                rest = new_part[1:]
                if "," in rest:
                    _, cnt = rest.split(",", 1)
                    new_part2 = "+%d,%s" % (bumped, cnt)
                else:
                    new_part2 = "+%d" % bumped
                lines[i] = ("@@ %s %s @@\n" % (old_part, new_part2)).encode() if line.endswith("\n") else ("@@ %s %s @@" % (old_part, new_part2)).encode()
                return b"".join(lines), True
        except Exception:
            return patch, False
        return patch, False
    if kind == 1:
        # Drop the final newline of the patch file.
        if patch.endswith(b"\n"):
            return patch[:-1], True
        return patch, False
    if kind == 2:
        # Change a/ prefix to src/ on --- and diff --git.
        out = patch.replace(b"--- a/", b"--- src/")
        if out == patch:
            return patch, False
        return out, True
    if kind == 3:
        # Change count in a hunk header.
        idxs = [i for i, l in enumerate(lines) if l.startswith(b"@@ -")]
        if not idxs:
            return patch, False
        i = rng.choice(idxs)
        line = lines[i]
        want = rng.choice([b",1", b",2", b",3", b",9"])
        # find '+'
        plus = line.find(b" +")
        if plus < 0:
            return patch, False
        head = line[:plus]
        tail = line[plus:]
        # alter old count: replace after ','
        comma = head.find(b",")
        if comma > 0:
            head = head[:comma] + want + b" "
        else:
            head = head + want + b" "
        return b"".join(lines[:i] + [head + tail] + lines[i + 1:]), True
    if kind == 4:
        # Insert a hunk-like line after a complete hunk.
        idxs = [i for i, l in enumerate(lines) if l.startswith(b"@@ -")]
        if not idxs:
            return patch, False
        i = rng.choice(idxs)
        j = i + 1
        while j < len(lines) and not lines[j].startswith((b"@@ ", b"--- ", b"diff --git ")):
            j += 1
        lines.insert(j, b"+junk\n")
        return b"".join(lines), True
    if kind == 5:
        # Duplicate a blank line between two hunks.
        idxs = [i for i, l in enumerate(lines) if l.startswith(b"@@ -")]
        if len(idxs) < 2:
            return patch, False
        i = idxs[1]
        lines.insert(i, b"\n")
        return b"".join(lines), True
    return patch, False


def main():
    tmp = tempfile.mkdtemp(prefix="qpkpatchdiff.")
    try:
        home = os.path.join(tmp, "home")
        os.makedirs(home)
        env = isolated_env(home)
        cases_dir = os.path.join(tmp, "cases")
        os.makedirs(cases_dir)
        repo = os.path.join(tmp, "repo")
        os.makedirs(repo)
        subprocess.run([GIT, "-C", repo, "init", "-q"], env=env, check=True)
        subprocess.run([GIT, "-C", repo, "config", "user.name", "t"], env=env, check=True)
        subprocess.run([GIT, "-C", repo, "config", "user.email", "t@example.invalid"], env=env, check=True)
        subprocess.run([GIT, "-C", repo, "config", "core.autocrlf", "false"], env=env, check=True)

        rng = random.Random(SEED)
        cases = []
        for idx in range(CASES):
            unified = rng.choice(["-U1", "-U3", "-U3", "-U1"])
            old = random_files(rng)
            new = mutate_files(rng, old)
            # generate patch using repo at root: write_tree(repo...) conflicts with .git; use work subdir? Use repo tree directly with git add -A and diff HEAD~1..HEAD.
            patch, ok = gen_patch_at_repo(repo, env, old, new, unified)
            if not ok:
                continue
            mutated = None
            if rng.random() < 0.35:
                mutated = mutate_patch(rng, patch)
                if mutated[1]:
                    patch = mutated[0]
            cid = "c%04d" % len(cases)
            cd = os.path.join(cases_dir, cid)
            os.makedirs(cd)
            write_tree(os.path.join(cd, "old"), old)
            with open(os.path.join(cd, "p.patch"), "wb") as f:
                f.write(patch)
            write_tree(os.path.join(cd, "new"), new)
            cases.append({"id": cid, "old": old, "new": new, "unmutated": mutated is None or not mutated[1]})

        # Run the probe on all cases.
        proc = subprocess.run([PROBE, cases_dir], capture_output=True, text=True)
        if proc.returncode != 0:
            print("probe failed:", proc.returncode, proc.stderr, file=sys.stderr)
            return 1
        results = {}
        for line in proc.stdout.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2:
                results[parts[0]] = parts[1:]

        failures = 0
        git_refusals = 0
        qpk_refusals = 0
        for c in cases:
            cid = c["id"]
            cd = os.path.join(cases_dir, cid)
            res = results.get(cid)
            if res is None:
                print("FAIL %s: no probe result" % cid); failures += 1; continue
            qpk_ok = res[0] == "OK"
            qpk_rule = res[2] if len(res) > 2 else ""
            # git apply
            git_tree = os.path.join(cd, "git_tree")
            write_tree(git_tree, {k: (v if isinstance(v, tuple) else (v, False)) for k, v in c["old"].items()})
            gp = subprocess.run([GIT, "-C", git_tree, "apply", "-p1", "--whitespace=nowarn", os.path.join(cd, "p.patch")], env=env, capture_output=True)
            git_ok = gp.returncode == 0
            if not git_ok:
                git_refusals += 1
            if qpk_ok:
                # qpk applied: git must apply too.
                if not git_ok:
                    print("FAIL %s: qpk applied but git refuses: %s" % (cid, gp.stderr.decode()[:120])); failures += 1; continue
                qpk_tree = os.path.join(cd, "old")
                qfiles, qdirs = snapshot(qpk_tree)
                gfiles, gdirs = snapshot(git_tree)
                if qfiles != gfiles or qdirs != gdirs:
                    print("FAIL %s: tree mismatch qpk vs git" % cid); failures += 1; continue
                if c["unmutated"]:
                    nf, nd = snapshot(os.path.join(cd, "new"))
                    nf = norm_files(nf)
                    if qfiles != nf or qdirs != nd:
                        print("FAIL %s: unmutated case result != new tree" % cid); failures += 1; continue
                # -R round trip on qpk's result: must recover the original tree.
                rev = os.path.join(cd, "rev_tree")
                write_tree(rev, {k: (v if isinstance(v, tuple) else (v, False)) for k, v in qfiles.items()})
                rp = subprocess.run([GIT, "-C", rev, "apply", "-R", "-p1", "--whitespace=nowarn", os.path.join(cd, "p.patch")], env=env, capture_output=True)
                rf, rd = snapshot(rev)
                oldf = norm_files(c["old"])
                oldd = expected_dirs(c["old"])
                if rp.returncode != 0 or rf != oldf or rd != oldd:
                    print("FAIL %s: git apply -R round trip failed rc=%d: %s" % (cid, rp.returncode, rp.stderr.decode()[:120])); failures += 1; continue
            else:
                qpk_refusals += 1
                if git_ok:
                    if qpk_rule not in REFUSAL_ALLOWLIST:
                        print("FAIL %s: qpk refused (rule %s) but git applies and rule not in Appendix A: %s" % (cid, qpk_rule, res)); failures += 1; continue
                    if c["unmutated"]:
                        print("FAIL %s: unmutated case refused by qpk (%s): %s" % (cid, qpk_rule, res)); failures += 1; continue
                # If git refuses, qpk must refuse: qpk_ok is false here, so fine.
        print("cases=%d failures=%d (git_refused=%d qpk_refused=%d) seed=%d git=%s" % (
            len(cases), failures, git_refusals, qpk_refusals, SEED,
            subprocess.run([GIT, "--version"], env=env, capture_output=True, text=True).stdout.strip()))
        return 1 if failures else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def gen_patch_at_repo(repo, env, old, new, unified):
    """Git diff between old and new trees in a scratch repo."""
    remove_tracked_work(repo)
    _materialize(repo, old)
    subprocess.run([GIT, "-C", repo, "add", "-A"], env=env, check=True)
    tree_old = subprocess.run([GIT, "-C", repo, "write-tree"], env=env, check=True, capture_output=True, text=True).stdout.strip()
    commit_old = subprocess.run([GIT, "-C", repo, "commit-tree", tree_old, "-m", "old"], env=env, check=True, capture_output=True, text=True).stdout.strip()
    remove_tracked_work(repo)
    _materialize(repo, new)
    subprocess.run([GIT, "-C", repo, "add", "-A"], env=env, check=True)
    tree_new = subprocess.run([GIT, "-C", repo, "write-tree"], env=env, check=True, capture_output=True, text=True).stdout.strip()
    commit_new = subprocess.run([GIT, "-C", repo, "commit-tree", tree_new, "-p", commit_old, "-m", "new"], env=env, check=True, capture_output=True, text=True).stdout.strip()
    patch = subprocess.run(
        [GIT, "-C", repo, "diff", "--no-renames", "--no-color", "--no-ext-diff", unified, commit_old, commit_new],
        env=env, check=True, capture_output=True,
    ).stdout
    return patch, len(patch) > 0


def _materialize(root, files):
    for rel, data in files.items():
        if isinstance(data, tuple):
            data, exec_bit = data
        else:
            exec_bit = False
        full = os.path.join(root, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(data)
        if exec_bit:
            os.chmod(full, 0o755)


def remove_tracked_work(repo):
    for name in os.listdir(repo):
        if name == ".git":
            continue
        p = os.path.join(repo, name)
        if os.path.isdir(p):
            shutil.rmtree(p)
        else:
            os.remove(p)


if __name__ == "__main__":
    sys.exit(main())
