#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Hermetic local-loopback dry-run rehearsal for `.github/workflows/release-qpk.yml`.

Runs inside an ephemeral temp directory with zero writes to the repository, zero
contact with github.com/origin, zero real tags, zero GitHub Releases, and zero
uploaded artifacts. All ephemeral keys (one signs the release, one the tag) are
created inside the temp directory and deleted in `finally`.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.parse


def run_cmd(cmd, cwd=None, env=None, check=True):
    p = subprocess.run(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise AssertionError(
            f"cmd failed (rc={p.returncode}): {cmd}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_field(repo: str, package: str, field: str) -> str:
    path = os.path.join(repo, "packages", package, "quickpack.yaml")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(f"  {field}: "):
                return line.split()[1].strip()
    raise AssertionError(f"missing package {field} in {path}")


def other_release_tags(repo: str, package: str) -> list[str]:
    """The release tag of every other package in packages/ that may be published."""
    tags = []
    for other in sorted(os.listdir(os.path.join(repo, "packages"))):
        path = os.path.join(repo, "packages", other, "quickpack.yaml")
        if other == package or not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            fields = dict(re.findall(r"(?m)^  (name|version|tag_prefix|publish): (\S+)$", f.read().split("\n\n")[0]))
        if fields.get("publish") != "false":
            tags.append(f"{fields.get('tag_prefix', fields['name'])}-v{fields['version']}")
    return tags


class RehearsalState:
    def __init__(self, repo_slug: str, storage_dir: str, bare_remote: str):
        self.repo_slug = repo_slug
        self.storage_dir = storage_dir
        self.bare_remote = bare_remote
        self.lock = threading.Lock()
        self.releases: dict[str, dict] = {}
        self.tag_verify_hits = 0

    def asset_path(self, tag: str, name: str) -> str:
        d = os.path.join(self.storage_dir, tag)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, name)


def start_loopback_standin(state: RehearsalState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            tag_prefix = f"/repos/{state.repo_slug}/git/tags/"
            if path.startswith(tag_prefix):
                tag_sha = path[len(tag_prefix):]
                with state.lock:
                    state.tag_verify_hits += 1
                cat = subprocess.run(
                    ["git", "--git-dir", state.bare_remote, "cat-file", "tag", tag_sha],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                )
                if cat.returncode != 0:
                    self._send_json(404, {"message": "Not Found"})
                    return
                obj_sha = ""
                obj_type = ""
                for line in cat.stdout.splitlines():
                    if line.startswith("object "):
                        obj_sha = line.split(" ", 1)[1].strip()
                    elif line.startswith("type "):
                        obj_type = line.split(" ", 1)[1].strip()
                    elif line == "":
                        break
                has_sig = "-----BEGIN SSH SIGNATURE-----" in cat.stdout
                self._send_json(
                    200,
                    {
                        "sha": tag_sha,
                        "object": {"type": obj_type, "sha": obj_sha},
                        "verification": {
                            "verified": has_sig,
                            "reason": "valid" if has_sig else "unsigned",
                        },
                    },
                )
                return

            if path.startswith("/download/"):
                parts = path[len("/download/"):].split("/", 1)
                if len(parts) != 2:
                    self.send_error(404)
                    return
                tag = urllib.parse.unquote(parts[0])
                aname = urllib.parse.unquote(parts[1])
                with state.lock:
                    rel = state.releases.get(tag)
                    if not rel or aname not in rel["assets"]:
                        self.send_error(404)
                        return
                    fpath = rel["assets"][aname]
                with open(fpath, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path.startswith("/_gh/view/"):
                tag = urllib.parse.unquote(path[len("/_gh/view/"):])
                with state.lock:
                    rel = state.releases.get(tag)
                    if not rel:
                        self._send_json(404, {"error": "not found"})
                        return
                    resp = {
                        "tagName": tag,
                        "isDraft": rel["isDraft"],
                        "targetCommitish": rel["targetCommitish"],
                        "assets": [{"name": k} for k in sorted(rel["assets"].keys())],
                    }
                self._send_json(200, resp)
                return

            self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            path = urllib.parse.urlparse(self.path).path

            if path == "/_gh/create":
                req = json.loads(raw.decode("utf-8"))
                tag = req["tag"]
                with state.lock:
                    if tag in state.releases:
                        self._send_json(422, {"error": "already exists"})
                        return
                    state.releases[tag] = {
                        "tag_name": tag,
                        "isDraft": bool(req.get("draft", True)),
                        "targetCommitish": req.get("target", ""),
                        "assets": {},
                    }
                self._send_json(201, {"ok": True})
                return

            if path.startswith("/_gh/upload/"):
                parts = path[len("/_gh/upload/"):].split("/", 1)
                tag = urllib.parse.unquote(parts[0])
                aname = urllib.parse.unquote(parts[1])
                with state.lock:
                    rel = state.releases.get(tag)
                    if not rel or not rel["isDraft"]:
                        self._send_json(403, {"error": "invalid state"})
                        return
                    dest = state.asset_path(tag, aname)
                    with open(dest, "wb") as f:
                        f.write(raw)
                    rel["assets"][aname] = dest
                self._send_json(200, {"ok": True})
                return

            if path == "/_gh/publish":
                req = json.loads(raw.decode("utf-8"))
                tag = req["tag"]
                with state.lock:
                    rel = state.releases.get(tag)
                    if not rel:
                        self._send_json(404, {"error": "missing release"})
                        return
                    rel["isDraft"] = False
                self._send_json(200, {"ok": True})
                return

            self.send_error(404)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def write_mock_gh(bin_dir: str, port: int):
    gh_path = os.path.join(bin_dir, "gh")
    script = f"""#!/usr/bin/env python3
import json, os, sys, urllib.error, urllib.parse, urllib.request

BASE = "http://127.0.0.1:{port}"
args = sys.argv[1:]
if args == ["--version"]:
    print("gh version 2.60.0-rehearsal")
    sys.exit(0)
if args[:1] == ["api"] and args[2:] == ["--jq", ".verification.verified"]:
    with urllib.request.urlopen(f"{{BASE}}/{{args[1]}}") as r:
        print(json.dumps(json.load(r)["verification"]["verified"]))
    sys.exit(0)
if len(args) < 2 or args[0] != "release":
    sys.stderr.write("mock gh: unsupported args: " + repr(args) + "\\n")
    sys.exit(2)

sub = args[1]
if sub == "view":
    tag = args[2]
    try:
        with urllib.request.urlopen(f"{{BASE}}/_gh/view/{{urllib.parse.quote(tag)}}") as r:
            sys.stdout.write(r.read().decode("utf-8"))
            sys.exit(0)
    except urllib.error.HTTPError as e:
        sys.stderr.write(f"release not found: {{tag}} ({{e.code}})\\n")
        sys.exit(1)

if sub == "create":
    tag = args[2]
    draft = "--draft" in args
    target = args[args.index("--target") + 1] if "--target" in args else ""
    data = json.dumps({{"tag": tag, "draft": draft, "target": target}}).encode("utf-8")
    req = urllib.request.Request(f"{{BASE}}/_gh/create", data=data, method="POST")
    with urllib.request.urlopen(req):
        sys.exit(0)

if sub == "upload":
    tag = args[2]
    i = 3
    files = []
    while i < len(args):
        if args[i] == "--repo":
            i += 2
            continue
        if args[i].startswith("-"):
            i += 1
            continue
        files.append(args[i])
        i += 1
    for fpath in files:
        name = os.path.basename(fpath)
        with open(fpath, "rb") as f:
            payload = f.read()
        req = urllib.request.Request(
            f"{{BASE}}/_gh/upload/{{urllib.parse.quote(tag)}}/{{urllib.parse.quote(name)}}",
            data=payload,
            method="POST",
        )
        with urllib.request.urlopen(req):
            pass
    sys.exit(0)

if sub == "download":
    tag = args[2]
    out_dir = args[args.index("--dir") + 1]
    os.makedirs(out_dir, exist_ok=True)
    with urllib.request.urlopen(f"{{BASE}}/_gh/view/{{urllib.parse.quote(tag)}}") as r:
        meta = json.loads(r.read().decode("utf-8"))
    for a in meta.get("assets", []):
        aname = a["name"]
        url = f"{{BASE}}/download/{{urllib.parse.quote(tag)}}/{{urllib.parse.quote(aname)}}"
        with urllib.request.urlopen(url) as dr:
            with open(os.path.join(out_dir, aname), "wb") as wf:
                wf.write(dr.read())
    sys.exit(0)

if sub == "edit":
    tag = args[2]
    if "--draft=false" in args:
        data = json.dumps({{"tag": tag}}).encode("utf-8")
        req = urllib.request.Request(f"{{BASE}}/_gh/publish", data=data, method="POST")
        with urllib.request.urlopen(req):
            sys.exit(0)
    sys.exit(0)

sys.stderr.write("mock gh: unhandled subcommand " + sub + "\\n")
sys.exit(2)
"""
    with open(gh_path, "w", encoding="utf-8") as f:
        f.write(script)
    os.chmod(gh_path, 0o755)


def mirror_tokenizer(repo: str, work: str) -> dict[str, str]:
    """Fetches the one package that the source of qsrv needs from another repository, at its pinned commit.

    Returns the environment that sends git to the local copy. So this is the only access to a network, and
    `qpk publish` runs with GIT_ALLOW_PROTOCOL=file like for quickpack.
    """
    with open(os.path.join(repo, "packages/quicktok/quickpack.yaml"), "r", encoding="utf-8") as f:
        text = f.read()
    found = re.findall(r'(?m)^  mlx_serve_text:\n    source: github\n    repo: (\S+)\n(?:    .*\n)*?    rev: "([0-9a-f]{40})"$', text)
    assert len(found) == 1, f"expected one pinned mlx_serve_text in packages/quicktok/quickpack.yaml, found {found}"
    slug, commit = found[0]
    url = f"https://github.com/{slug}.git"
    mirror = os.path.join(work, "mlx-serve-text.git")
    run_cmd(["git", "init", "-q", "--bare", mirror])
    run_cmd(["git", "fetch", "-q", "--depth", "1", url, commit], cwd=mirror, env={**os.environ, "GIT_ALLOW_PROTOCOL": "https"})
    # git names a commit by the hash of its content, so this is the pinned content.
    assert run_cmd(["git", "rev-parse", "FETCH_HEAD"], cwd=mirror).stdout.strip() == commit
    run_cmd(["git", "update-ref", "refs/heads/main", commit], cwd=mirror)
    run_cmd(["git", "config", "uploadpack.allowAnySHA1InWant", "true"], cwd=mirror)
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.file://{mirror}.insteadOf",
        "GIT_CONFIG_VALUE_0": url,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="Checked-out repository root")
    parser.add_argument("--publish-args", required=True, help="File from prepare-qpk-release.sh --publish-args")
    parser.add_argument("--qpk", required=True, help="Path to freshly packaged host qpk binary")
    parser.add_argument("--target", required=True, choices=["linux-x86_64", "linux-arm64", "darwin-arm64"])
    args = parser.parse_args()

    repo = os.path.abspath(args.repo)
    qpk = os.path.abspath(args.qpk)
    assert os.access(qpk, os.X_OK), f"missing executable qpk: {qpk}"

    # The same arguments as in the real publish: package, source archive, assets.
    with open(args.publish_args, "r", encoding="utf-8") as f:
        publish_args = f.read().splitlines()
    assert len(publish_args) % 2 == 0, publish_args
    values = {"--package": [], "--source-archive": [], "--asset": []}
    for flag, value in zip(publish_args[::2], publish_args[1::2]):
        values[flag].append(value)
    (package,), src_archives = values["--package"], values["--source-archive"]
    # Without a source archive, `qpk publish` packs the folder of the package itself.
    assert len(src_archives) == (1 if package == "quickpack" else 0), src_archives
    prepared = {os.path.basename(p): p for p in [*src_archives, *values["--asset"]]}
    for p in prepared.values():
        assert os.path.isfile(p) and os.path.getsize(p) > 0, f"missing prepared asset: {p}"

    qpk_ver = package_field(repo, "quickpack", "version")
    qd_ver = package_field(repo, "quickdevice", "version")
    tag = f"{package_field(repo, package, 'tag_prefix')}-v{package_field(repo, package, 'version')}"

    work = os.path.realpath(tempfile.mkdtemp(prefix="qpk-release-rehearsal."))
    srv = None
    try:
        # 1. Generate ephemeral keys inside temp dir (never written to repo or uploaded).
        ssh_key = os.path.join(work, "id_ed25519")
        sign_key = os.path.join(work, "ephemeral-sign")
        for key in (ssh_key, sign_key):
            run_cmd(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", key])
        with open(f"{sign_key}.pub", "r", encoding="utf-8") as f:
            sign_pub = " ".join(f.read().split()[:2])

        # 2. Create an isolated single-commit bare remote + worktree from repo HEAD (`--no-tags`
        #    so pre-bump dry runs against an existing version do not collide with historical tags).
        #    Zero writes to the real repo or remote; `origin` rewrites to local bare_remote.
        bare_remote = os.path.join(work, "bare-origin.git")
        run_cmd(["git", "init", "--bare", "-b", "main", bare_remote])
        run_cmd(["git", "config", "receive.shallowUpdate", "true"], cwd=bare_remote)
        clone_dir = os.path.join(work, "clone")
        run_cmd(["git", "clone", "--depth", "1", "--no-tags", f"file://{repo}", clone_dir])
        run_cmd(["git", "checkout", "-B", "main"], cwd=clone_dir)
        run_cmd(["git", "remote", "set-url", "origin", bare_remote], cwd=clone_dir)
        run_cmd(["git", "push", "--no-verify", "-u", "origin", "main"], cwd=clone_dir)
        run_cmd(["git", "config", "user.name", "Release Rehearsal"], cwd=clone_dir)
        run_cmd(["git", "config", "user.email", "rehearsal@example.invalid"], cwd=clone_dir)
        run_cmd(["git", "config", "gpg.format", "ssh"], cwd=clone_dir)
        run_cmd(["git", "config", "user.signingkey", ssh_key], cwd=clone_dir)
        run_cmd(["git", "config", "commit.gpgsign", "false"], cwd=clone_dir)
        run_cmd(["git", "remote", "set-url", "origin", "https://github.com/quicksilver-ai/quicksilver.git"], cwd=clone_dir)
        run_cmd(
            ["git", "config", f"url.file://{bare_remote}.insteadOf", "https://github.com/quicksilver-ai/quicksilver.git"],
            cwd=clone_dir,
        )
        head_sha = run_cmd(["git", "rev-parse", "HEAD"], cwd=clone_dir).stdout.strip()

        # 3. Run `qpk publish --check` on the isolated clone. git reads local files only.
        chk_env = os.environ.copy()
        chk_env["HOME"] = os.path.join(work, "home")
        chk_env["QUICKPACK_HOME"] = os.path.join(work, "qpk-home")
        os.makedirs(chk_env["HOME"], exist_ok=True)
        os.makedirs(chk_env["QUICKPACK_HOME"], exist_ok=True)
        if package == "quickserve":
            chk_env.update(mirror_tokenizer(repo, work))
        chk_env["GIT_ALLOW_PROTOCOL"] = "file"
        r_net = run_cmd(["git", "ls-remote", "https://github.com/someone/else.git"], cwd=work, env=chk_env, check=False)
        assert r_net.returncode != 0 and "transport 'https' not allowed" in r_net.stderr, r_net.stderr
        if package == "quickserve":
            run_cmd([os.path.join(clone_dir, "scripts/quicktok/prepare-publish.sh"), qpk], cwd=clone_dir, env=chk_env)
        r_chk = run_cmd(
            [qpk, "publish", "--check", "--package", package, *(a for p in src_archives for a in ("--source-archive", p))],
            cwd=clone_dir,
            env=chk_env,
            check=False,
        )
        if r_chk.returncode != 0:
            sys.stderr.write(r_chk.stdout)
            sys.stderr.write(r_chk.stderr)
            if "LicenseCheckFailed" in r_chk.stderr:
                sys.stderr.write(
                    "\nrehearse-qpk-release: waiver pins in packages/quickpack/quickpack.yaml may be stale.\n"
                    "Run `scripts/prepare-qpk-release.sh --print-waivers` to inspect covered findings and refreshed pins.\n"
                )
            sys.exit(r_chk.returncode)
        assert f"ok {tag}" in r_chk.stdout, r_chk.stdout
        print(f"rehearse-qpk-release: PASS --check ({tag})")

        # 4. Start loopback stand-in + mock gh and execute the exact `qpk publish --apply`.
        storage = os.path.join(work, "standin-storage")
        os.makedirs(storage)
        state = RehearsalState("quicksilver-ai/quicksilver", storage, bare_remote)
        srv = start_loopback_standin(state)
        port = srv.server_port

        mock_bin = os.path.join(work, "mock-bin")
        os.makedirs(mock_bin)
        write_mock_gh(mock_bin, port)

        pub_env = chk_env.copy()
        pub_env["PATH"] = mock_bin + ":" + pub_env.get("PATH", "/usr/bin:/bin")
        pub_env["QPK_GITHUB_API_URL"] = f"http://127.0.0.1:{port}"
        pub_env["GH_TOKEN"] = "ghs_rehearsal_ephemeral_token"
        pub_env["GITHUB_REPOSITORY"] = state.repo_slug

        # The state in which publish-qpk-release.sh starts: a checkout of the commit of the run, while main
        # has moved on. There is no tag yet; qpk makes and pushes it.
        later = run_cmd(["git", "commit-tree", "-p", "HEAD", "-m", "later", "HEAD^{tree}"], cwd=clone_dir).stdout.strip()
        run_cmd(["git", "push", "--no-verify", "origin", f"{later}:refs/heads/main"], cwd=clone_dir)
        run_cmd(["git", "checkout", "--detach"], cwd=clone_dir)
        if package == "quickserve":
            # The packages that it names are public before it. Here each one has its tag at the same commit.
            for other in other_release_tags(repo, package):
                run_cmd(["git", "push", "--no-verify", "origin", f"{head_sha}:refs/tags/{other}"], cwd=clone_dir)

        r_pub = run_cmd(
            [qpk, "publish", "--apply", "--yes", *publish_args, "--sign-key", sign_key],
            cwd=clone_dir,
            env=pub_env,
            check=False,
        )
        if r_pub.returncode != 0:
            sys.stderr.write(r_pub.stdout)
            sys.stderr.write(r_pub.stderr)
            if "LicenseCheckFailed" in r_pub.stderr:
                sys.stderr.write(
                    "\nrehearse-qpk-release: waiver pins in packages/quickpack/quickpack.yaml may be stale.\n"
                    "Run `scripts/prepare-qpk-release.sh --print-waivers` to inspect covered findings and refreshed pins.\n"
                )
            sys.exit(r_pub.returncode)
        assert f"published {tag}" in r_pub.stdout, r_pub.stdout
        assert "is not a built-in key" in r_pub.stderr, "qpk did not warn about the rehearsal key: " + r_pub.stderr
        assert state.tag_verify_hits == 1, f"expected 1 tag verify call, got {state.tag_verify_hits}"
        tagged = run_cmd(["git", "rev-parse", f"refs/tags/{tag}^{{commit}}"], cwd=bare_remote).stdout.strip()
        assert tagged == head_sha, f"{tag} names {tagged}, not {head_sha}"

        rel = state.releases.get(tag)
        assert rel is not None and rel["isDraft"] is False, rel
        assert rel["targetCommitish"] == head_sha, rel

        # What prepare-qpk-release.sh lists, and what qpk adds. test-qpk-release-dry-run.sh checks that list.
        source = f"{package}-{package_field(repo, package, 'version')}-source.tar.gz"
        expected_uploaded = sorted({*prepared, source, "release.pub", "release.json", "SHA256SUMS", "SHA256SUMS.sig"})
        got_uploaded = sorted(rel["assets"].keys())
        assert got_uploaded == expected_uploaded, f"asset set mismatch:\n  got:      {got_uploaded}\n  expected: {expected_uploaded}"

        # Verify the signature + SHA256SUMS + release.json digests against uploaded and prepared files.
        signers = os.path.join(work, "allowed_signers")
        with open(signers, "w", encoding="utf-8") as f:
            f.write(f"quicksilver-ai {sign_pub}\n")
        with open(rel["assets"]["SHA256SUMS"], "rb") as f:
            verify = subprocess.run(
                ["ssh-keygen", "-Y", "verify", "-f", signers, "-I", "quicksilver-ai", "-n", "qpk-release",
                 "-s", rel["assets"]["SHA256SUMS.sig"]],
                stdin=f, capture_output=True, text=True,
            )
        assert verify.returncode == 0, verify.stdout + verify.stderr
        sums_map: dict[str, str] = {}
        with open(rel["assets"]["SHA256SUMS"], "r", encoding="utf-8") as sf:
            for line in sf:
                line = line.strip()
                if not line:
                    continue
                digest, fname = line.split("  ", 1)
                sums_map[fname] = digest
        for fname in expected_uploaded:
            if fname in ("SHA256SUMS", "SHA256SUMS.sig"):
                continue
            assert fname in sums_map, f"missing {fname} in SHA256SUMS"
            assert sums_map[fname] == sha256_file(rel["assets"][fname]), f"SHA256SUMS mismatch for {fname}"
        for fname, path in prepared.items():
            assert sums_map[fname] == sha256_file(path), f"uploaded {fname} differs from the prepared one"

        meta = json.load(open(rel["assets"]["release.json"], "r", encoding="utf-8"))
        assert meta["schema"] == 1 and meta["package"] == package and meta["tag"] == tag and meta["commit"] == head_sha, meta
        print(f"rehearse-qpk-release: PASS loopback publish of {tag} ({len(got_uploaded)} assets, SHA256SUMS + sig verified)")
        if package != "quickpack":
            # What a user gets from such a release: scripts/test-qsrv-install.py.
            hosts = sorted((a["os"], a["arch"]) for a in meta["assets"] if a["kind"] == "prebuilt")
            assert hosts == [("linux", "arm64"), ("linux", "x86_64"), ("macos", "arm64")], meta["assets"]
            # A source install takes the folder alone and then the packages that it names.
            assert meta["source_layout"] == "package_root", meta
            named = {d["package"]: d["commit"] for d in meta["dependencies"]}
            assert {"quickpack", "quicktok", "fsopen"} <= named.keys() and set(named.values()) == {head_sha}, meta
            return

        # 5. Install from the staged stand-in release directory with install-qpk.sh --release-dir.
        # First verify that the unmodified installer refuses the ephemeral rehearsal key, then run a
        # temp copy that has this key instead.
        rel_dir = os.path.join(storage, tag)
        inst_home = os.path.join(work, "inst-home")
        inst_dest = os.path.join(work, "inst-dest")
        os.makedirs(inst_home)
        os.makedirs(inst_dest)
        inst_env = os.environ.copy()
        inst_env["HOME"] = inst_home
        inst_env["QPK_INSTALL_DIR"] = inst_dest

        unmod_inst = prepared["install-qpk.sh"]
        r_unmod = run_cmd(
            ["sh", unmod_inst, "--release-dir", rel_dir, "--no-modify-path"],
            env=inst_env,
            check=False,
        )
        assert r_unmod.returncode != 0 and "SHA256SUMS is not signed by a key of quicksilver-ai" in r_unmod.stderr, r_unmod.stderr

        inst_src = open(unmod_inst, "r", encoding="utf-8").read()
        stamped_inst = os.path.join(work, "install-qpk-rehearsal.sh")
        stamped_src, n_sub = re.subn(r"(?m)^ssh-ed25519 \S+$", sign_pub, inst_src)
        assert n_sub >= 1, "found no release key in install-qpk.sh"
        with open(stamped_inst, "w", encoding="utf-8") as sf:
            sf.write(stamped_src)
        os.chmod(stamped_inst, 0o755)
        run_cmd(
            [
                "sh",
                stamped_inst,
                "--release-dir",
                rel_dir,
                "--no-modify-path",
            ],
            env=inst_env,
        )
        r_qpk = run_cmd([os.path.join(inst_dest, "qpk"), "--version"])
        r_qd = run_cmd([os.path.join(inst_dest, "quickdevice"), "--version"])
        got_qpk = r_qpk.stdout + r_qpk.stderr
        got_qd = r_qd.stdout + r_qd.stderr
        assert f"qpk {qpk_ver}" in got_qpk, got_qpk
        assert f"quickdevice {qd_ver}" in got_qd, got_qd
        print(f"rehearse-qpk-release: PASS install-qpk.sh --release-dir ({args.target}: qpk {qpk_ver}, quickdevice {qd_ver})")
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
