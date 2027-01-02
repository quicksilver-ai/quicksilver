#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end local GitHub stand-in tests for #1549 (`qpk publish --apply` + pinned consumer install).

Covers:
  T1: --check plan (zero mutations), non-TTY --yes gate, dirty worktree refusal,
      non-default branch refusal, full publish with real SSH-signed annotated tag,
      source tarball license/notice inclusion, release.json, SHA256SUMS + SHA256SUMS.sig.
  T2: Crash after every step (after tag push, after draft create, after asset upload)
      and clean idempotent resume on the second run.
  T3: Immutability refusals: already-public version, tampered draft asset, corrupted
      re-download asset (draft stays unpublished), moved remote tag.
  T4: Multi-package monorepo isolation: one package fails, the other completes cleanly,
      nothing is left half-public.
  T5: Publish -> consumer install round-trip: `^` range chooses public release (ignoring draft),
      lockfile v5 records `tag` + `archive_sha256`, `--frozen` passes, then fails closed after
      asset mutation or tag move; ready-built asset selection vs `--from-source`.
  T6: `package.tag_prefix` custom tag prefix (e.g. `tag_prefix: qpk` -> `qpk-v0.1.0`).
  T23: The run dies after a step that worked: the next run continues, a public version stays as it
      is, and a package that stops in the middle leaves the others complete.
  T24: `qpk key` generate, select, list, show and export.
  T27: `qpk registry` orgs, show and history.
  T28: `qpk registry` register, add and remove, with a server that checks the signatures.
  T29: `qpk registry` invite, promote, demote, transfer, revoke, alias, describe and rotate.
  T30: `qpk publish --register`.
  T31: `qpk registry delete` asks for the name.
  T32: packages that need each other, published in order from one commit.
  T32: `qpk add` says once what it takes for this machine, also for a model.
"""

from __future__ import annotations

import hashlib
import http.server
import json
import os
from pathlib import Path
import platform
import pty
import re
import select
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_releases_fixture import build_paginated_releases

APACHE_TEXT = (
    "Apache License\n"
    "Version 2.0, January 2004\n"
    "http://www.apache.org/licenses/\n"
)


class StandInState:
    def __init__(self, repo_slug: str, storage_dir: str, remote_dir: str):
        self.repo_slug = repo_slug
        self.storage_dir = storage_dir
        self.remote_dir = remote_dir
        self.lock = threading.Lock()
        # tag -> {"tag_name": str, "isDraft": bool, "prerelease": bool, "targetCommitish": str, "assets": {name: path}}
        self.releases: dict[str, dict] = {}
        # (step, tag): the step does nothing (`fail_on`), or works (`fail_after`), and the answer is an error.
        self.fail_on: dict[tuple[str, str], str] = {}
        self.fail_after: set[tuple[str, str]] = set()
        self.corrupt_download: set[tuple[str, str]] = set()
        self.releases_http_override: int | None = None
        self.releases_http_headers: dict[str, str] = {}
        self.releases_infinite_link: bool = False
        self.paginated_prefix_entries: list[dict] = []
        self.releases_api_hits: int = 0
        self.releases_api_page1_hits: int = 0
        self.releases_api_auth_headers: list[str | None] = []
        self.tag_verify_hits: int = 0
        self.tag_verify_override: dict | None = None

    def asset_path(self, tag: str, name: str) -> str:
        d = os.path.join(self.storage_dir, tag)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, name)


def start_standin_server(state: StandInState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj, extra_headers: dict[str, str] | None = None):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_done(self, code: int, step: str, tag: str):
            with state.lock:
                lost = (step, tag) in state.fail_after
                state.fail_after.discard((step, tag))
            if lost:
                self._send_json(500, {"error": f"connection lost after {step}"})
            else:
                self._send_json(code, {"ok": True})

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            base_url = self.headers.get("X-Standin-Base") or f"http://127.0.0.1:{self.server.server_port}"

            # As on GitHub, upper and lower case are the same in the name of a repository.
            if path.lower() == f"/repos/{state.repo_slug}/releases":
                per_page = int(qs.get("per_page", ["100"])[0])
                page = int(qs.get("page", ["1"])[0])
                with state.lock:
                    state.releases_api_hits += 1
                    if page == 1:
                        state.releases_api_page1_hits += 1
                    state.releases_api_auth_headers.append(self.headers.get("Authorization"))
                    if state.releases_http_override is not None:
                        self._send_json(
                            state.releases_http_override,
                            {"message": "API rate limit exceeded"},
                            extra_headers=dict(state.releases_http_headers),
                        )
                        return
                    if state.releases_infinite_link:
                        next_url = f"{base_url}/repos/{state.repo_slug}/releases?per_page={per_page}&page={page + 1}"
                        self._send_json(
                            200,
                            [{"tag_name": f"loop-v0.{page}.0", "draft": False, "prerelease": False, "assets": []}],
                            extra_headers={"Link": f'<{next_url}>; rel="next"'},
                        )
                        return
                    all_entries = list(state.paginated_prefix_entries)
                    for tag, rel in sorted(state.releases.items()):
                        assets = []
                        for aname in sorted(rel["assets"].keys()):
                            assets.append({
                                "name": aname,
                                "browser_download_url": f"{base_url}/download/{urllib.parse.quote(tag)}/{urllib.parse.quote(aname)}",
                            })
                        all_entries.append({
                            "tag_name": tag,
                            "draft": rel["isDraft"],
                            "prerelease": bool(rel.get("prerelease", False)),
                            "target_commitish": rel["targetCommitish"],
                            "assets": assets,
                        })
                start = (page - 1) * per_page
                page_items = all_entries[start : start + per_page]
                headers = {}
                if start + per_page < len(all_entries):
                    next_url = f"{base_url}/repos/{state.repo_slug}/releases?per_page={per_page}&page={page + 1}"
                    headers["Link"] = f'<{next_url}>; rel="next"'
                self._send_json(200, page_items, extra_headers=headers)
                return

            tag_api_prefix = f"/repos/{state.repo_slug}/git/tags/"
            if path.lower().startswith(tag_api_prefix):
                tag_sha = path[len(tag_api_prefix):]
                with state.lock:
                    state.tag_verify_hits += 1
                    override = dict(state.tag_verify_override) if state.tag_verify_override is not None else None
                if override is not None and "http" in override:
                    self._send_json(override["http"], {"message": "Server Error"})
                    return
                cat = subprocess.run(
                    ["git", "--git-dir", state.remote_dir, "cat-file", "tag", tag_sha],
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
                has_sig = (
                    "-----BEGIN SSH SIGNATURE-----" in cat.stdout
                    or "-----BEGIN PGP SIGNATURE-----" in cat.stdout
                )
                verified = has_sig
                reason = "valid" if has_sig else "unsigned"
                if override is not None:
                    if "object_sha" in override:
                        obj_sha = override["object_sha"]
                    if "object_type" in override:
                        obj_type = override["object_type"]
                    if "verified" in override:
                        verified = bool(override["verified"])
                    if "reason" in override:
                        reason = override["reason"]
                self._send_json(
                    200,
                    {
                        "sha": tag_sha,
                        "object": {"type": obj_type, "sha": obj_sha},
                        "verification": {"verified": verified, "reason": reason},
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
                    corrupt = (tag, aname) in state.corrupt_download
                with open(fpath, "rb") as f:
                    data = f.read()
                if corrupt:
                    data = data + b"CORRUPTED"
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path.startswith("/_gh/view/"):
                tag = urllib.parse.unquote(path[len("/_gh/view/"):])
                with state.lock:
                    err = state.fail_on.pop((qs.get("for", ["view"])[0], tag), None)
                    if err:
                        self._send_json(500, {"error": err})
                        return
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
                    err = state.fail_on.pop(("create", tag), None)
                    if err:
                        self._send_json(500, {"error": err})
                        return
                    if tag in state.releases:
                        self._send_json(422, {"error": "already exists"})
                        return
                    state.releases[tag] = {
                        "tag_name": tag,
                        "isDraft": bool(req.get("draft", True)),
                        "targetCommitish": req.get("target", ""),
                        "assets": {},
                    }
                self._send_done(201, "create", tag)
                return

            if path.startswith("/_gh/upload/"):
                parts = path[len("/_gh/upload/"):].split("/", 1)
                tag = urllib.parse.unquote(parts[0])
                aname = urllib.parse.unquote(parts[1])
                with state.lock:
                    err = state.fail_on.pop(("upload", tag), None)
                    if err:
                        self._send_json(500, {"error": err})
                        return
                    rel = state.releases.get(tag)
                    if not rel:
                        self._send_json(404, {"error": "missing release"})
                        return
                    if not rel["isDraft"]:
                        self._send_json(403, {"error": "immutable public release"})
                        return
                    dest = state.asset_path(tag, aname)
                    with open(dest, "wb") as f:
                        f.write(raw)
                    rel["assets"][aname] = dest
                self._send_done(200, "upload", tag)
                return

            if path == "/_gh/publish":
                req = json.loads(raw.decode("utf-8"))
                tag = req["tag"]
                with state.lock:
                    err = state.fail_on.pop(("publish", tag), None)
                    if err:
                        self._send_json(500, {"error": err})
                        return
                    rel = state.releases.get(tag)
                    if not rel:
                        self._send_json(404, {"error": "missing release"})
                        return
                    rel["isDraft"] = False
                self._send_done(200, "publish", tag)
                return

            self.send_error(404)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def write_mock_gh(bin_dir: str, port: int, log_path: str):
    gh_path = os.path.join(bin_dir, "gh")
    script = f"""#!/usr/bin/env python3
import json, os, sys, urllib.error, urllib.parse, urllib.request

BASE = "http://127.0.0.1:{port}"
LOG_PATH = {log_path!r}
args = sys.argv[1:]
with open(LOG_PATH, "a", encoding="utf-8") as lf:
    lf.write(json.dumps({{
        "args": args,
        "GH_TOKEN": os.environ.get("GH_TOKEN"),
        "GITHUB_TOKEN": os.environ.get("GITHUB_TOKEN"),
        "GH_REPO": os.environ.get("GH_REPO"),
    }}) + "\\n")
if args == ["--version"]:
    print("gh version 2.60.0-standin")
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
        sys.stderr.write("release not found\\n" if e.code == 404 else e.read().decode("utf-8", "replace") + "\\n")
        sys.exit(1)

if sub == "create":
    tag = args[2]
    draft = "--draft" in args
    target = ""
    if "--target" in args:
        target = args[args.index("--target") + 1]
    data = json.dumps({{"tag": tag, "draft": draft, "target": target}}).encode("utf-8")
    req = urllib.request.Request(f"{{BASE}}/_gh/create", data=data, method="POST")
    try:
        with urllib.request.urlopen(req):
            sys.exit(0)
    except urllib.error.HTTPError as e:
        sys.stderr.write(e.read().decode("utf-8", "replace") + "\\n")
        sys.exit(1)

if sub == "upload":
    tag = args[2]
    files = []
    i = 3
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
        try:
            with urllib.request.urlopen(req):
                pass
        except urllib.error.HTTPError as e:
            sys.stderr.write(e.read().decode("utf-8", "replace") + "\\n")
            sys.exit(1)
    sys.exit(0)

if sub == "download":
    tag = args[2]
    out_dir = args[args.index("--dir") + 1]
    os.makedirs(out_dir, exist_ok=True)
    try:
        with urllib.request.urlopen(f"{{BASE}}/_gh/view/{{urllib.parse.quote(tag)}}?for=download") as r:
            meta = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        sys.stderr.write(json.loads(e.read().decode("utf-8"))["error"] + "\\n")
        sys.exit(1)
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
        try:
            with urllib.request.urlopen(req):
                sys.exit(0)
        except urllib.error.HTTPError as e:
            sys.stderr.write(e.read().decode("utf-8", "replace") + "\\n")
            sys.exit(1)
    sys.exit(0)

sys.stderr.write("mock gh: unhandled subcommand " + sub + "\\n")
sys.exit(2)
"""
    with open(gh_path, "w") as f:
        f.write(script)
    os.chmod(gh_path, 0o755)


def write_api_redirect_curl(bin_dir: str, real_curl: str, port: int):
    """Test-only curl shim redirecting api.github.com & github.com/<slug>/releases/download -> local stand-in."""
    curl_path = os.path.join(bin_dir, "curl")
    script = f"""#!/usr/bin/env python3
import os, sys
raw_args = sys.argv[1:]
rewrote_api = any("https://api.github.com" in a for a in raw_args)
args = [
    a.replace("https://api.github.com", "http://127.0.0.1:{port}")
     .replace("https://github.com/demo/monorepo/releases/download", "http://127.0.0.1:{port}/download")
    for a in raw_args
]
cleaned = []
i = 0
while i < len(args):
    if args[i] in ("--proto", "--proto-redir") and i + 1 < len(args) and args[i + 1] == "=https":
        cleaned.extend([args[i], "=http"])
        i += 2
        continue
    cleaned.append(args[i])
    i += 1
if rewrote_api:
    cleaned = cleaned[:1] + ["-H", "X-Standin-Base: https://api.github.com"] + cleaned[1:]
os.execv({real_curl!r}, [{real_curl!r}] + cleaned)
"""
    with open(curl_path, "w") as f:
        f.write(script)
    os.chmod(curl_path, 0o755)


def run_cmd(cmd, cwd=None, env=None, check=True):
    p = subprocess.run(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise AssertionError(f"cmd failed (rc={p.returncode}): {cmd}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def init_signed_repo(work: str, remote_dir: str, repo_dir: str, ssh_key: str, allowed_signers: str):
    run_cmd(["git", "init", "--bare", "-b", "main", remote_dir])
    os.makedirs(repo_dir, exist_ok=True)
    run_cmd(["git", "init", "-b", "main"], cwd=repo_dir)
    run_cmd(["git", "config", "user.name", "Release Tester"], cwd=repo_dir)
    run_cmd(["git", "config", "user.email", "release@example.invalid"], cwd=repo_dir)
    run_cmd(["git", "config", "gpg.format", "ssh"], cwd=repo_dir)
    run_cmd(["git", "config", "user.signingkey", ssh_key], cwd=repo_dir)
    run_cmd(["git", "config", "gpg.ssh.allowedSignersFile", allowed_signers], cwd=repo_dir)
    run_cmd(["git", "config", "commit.gpgsign", "false"], cwd=repo_dir)
    run_cmd(["git", "remote", "add", "origin", "https://github.com/demo/monorepo.git"], cwd=repo_dir)
    run_cmd(["git", "config", f"url.file://{remote_dir}.insteadOf", "https://github.com/demo/monorepo.git"], cwd=repo_dir)


def assets_of(state: StandInState, tag: str) -> dict[str, bytes]:
    return {name: Path(path).read_bytes() for name, path in state.releases[tag]["assets"].items()}


def assert_public_and_complete(state: StandInState, tag: str):
    assets = assets_of(state, tag)
    assert state.releases[tag]["isDraft"] is False, tag
    sums = dict(reversed(line.split()) for line in assets.pop("SHA256SUMS").decode().splitlines())
    assert sums == {name: hashlib.sha256(data).hexdigest() for name, data in assets.items()}, (tag, sums)
    assert "release.json" in assets and len(assets) == 2, (tag, sorted(assets))


def test_run_dies_after_a_step(qpk: str, work: str, ssh_key: str, allowed_signers: str, base_env: dict[str, str]):
    """T23, in a repository of its own with the packages one, two and three."""
    remote_dir, repo_dir, bin_dir = (os.path.join(work, d) for d in ("remote.git", "repo", "bin"))
    os.makedirs(bin_dir)
    state = StandInState("demo/monorepo", os.path.join(work, "storage"), remote_dir)
    srv = start_standin_server(state)
    write_mock_gh(bin_dir, srv.server_port, os.path.join(work, "gh.jsonl"))
    env = base_env | {
        "PATH": bin_dir + ":" + base_env["PATH"],
        "QPK_GITHUB_API_URL": f"http://127.0.0.1:{srv.server_port}",
    }
    init_signed_repo(work, remote_dir, repo_dir, ssh_key, allowed_signers)
    Path(repo_dir, "LICENSE").write_text(APACHE_TEXT)
    Path(repo_dir, "quickpack.yaml").write_text("package:\n  name: root\n  version: 1.0.0\n  license: Apache-2.0\n  publish: false\n")
    for name in ("one", "two", "three"):
        package = Path(repo_dir, "packages", name)
        package.mkdir(parents=True)
        (package / "quickpack.yaml").write_text(f"package:\n  name: {name}\n  version: 1.0.0\n  license: Apache-2.0\n")
    run_cmd(["git", "add", "-A"], cwd=repo_dir)
    run_cmd(["git", "commit", "-m", "packages"], cwd=repo_dir)
    run_cmd(["git", "push", "-u", "origin", "main"], cwd=repo_dir)

    def publish(*args: str, message: str | None = None, protocols: str = "file"):
        r = run_cmd([qpk, "publish", "--apply", "--yes", *args], cwd=repo_dir, env=env | {"GIT_ALLOW_PROTOCOL": protocols},
                    check=message is None)
        if message is not None:
            assert r.returncode != 0 and message in r.stderr, f"{args}: rc {r.returncode}\n{r.stdout}\n{r.stderr}"
        return r

    one = ("--package", "one")
    tag = "one-v1.0.0"
    failed_row = ("a program that qpk started did not succeed\n"
                  "  If no line above says what to do: correct what it reports, then run the command again\nerror: CommandFailed\n")
    # A remote that git cannot reach is named as such. git must be allowed to try https, or it refuses it unasked.
    r = publish(*one, "--remote", "https://127.0.0.1:1/x.git", protocols="file:https",
                message="qpk publish --apply: failed to query remote 'https://127.0.0.1:1/x.git' HEAD\nqpk: git exited with code 128\n")
    assert "switch to that branch" not in r.stderr, r.stderr
    assert "\nqpk: there is no connection to that server; check the network and the proxy, then run the command again\n" in r.stderr, r.stderr
    assert r.stderr.endswith("git could not read the remote\n  If no line above says what to do: check the network, the name of the remote"
                             " and your access to it, then run the command again\nerror: RemoteQueryFailed\n"), r.stderr
    # A folder whose .git names no repository: git says so, and qpk does not call it a folder outside a worktree.
    broken = Path(work, "broken")
    broken.mkdir()
    (broken / ".git").write_text("gitdir: /nonexistent-qpk-repository\n")
    r = run_cmd([qpk, "publish", "--check"], cwd=broken, env=env, check=False)
    assert r.returncode != 0 and (
        "qpk publish: git cannot read the current directory\nqpk: git exited with code 128\nfatal: not a git repository: ") in r.stderr, r.stderr
    assert "not inside a git worktree" not in r.stderr and r.stderr.endswith(failed_row), r.stderr
    print("PASS T23c: a git failure names git, with git's words, and not a wrong cause")
    # The tag exists on this machine only.
    hook = Path(remote_dir, "hooks", "pre-receive")
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    publish(*one, message="failed to push tag")
    hook.unlink()
    run_cmd(["git", "rev-parse", "--verify", f"refs/tags/{tag}"], cwd=repo_dir)
    assert run_cmd(["git", "ls-remote", "--tags", remote_dir]).stdout == "" and not state.releases

    # GitHub has the draft, then one of its files, then the public release, but the answer is lost.
    state.fail_after.add(("create", tag))
    publish(*one, message="connection lost after create")
    assert state.releases[tag]["isDraft"] is True and not state.releases[tag]["assets"]
    # An unanswered question is not "there is no release": the draft is still there.
    state.fail_on[("view", tag)] = "no connection"
    publish(*one, message=f"cannot tell whether release '{tag}' exists")
    assert not state.releases[tag]["assets"]
    state.fail_after.add(("upload", tag))
    publish(*one, message="connection lost after upload")
    assert state.releases[tag]["isDraft"] is True and len(state.releases[tag]["assets"]) == 1
    # GitHub refuses the files of the draft: the message names that step and GitHub's answer, without the login.
    state.fail_on[("download", tag)] = "HTTP 403: Resource not accessible (https://user:tok3n@api.github.com/repos/demo/monorepo)"
    r = publish(*one, message=f"qpk publish: cannot download the files of draft '{tag}' to check them\nqpk: gh exited with code 1\n"
                              "HTTP 403: Resource not accessible (https://api.github.com/repos/demo/monorepo)\n")
    assert "tok3n" not in r.stderr and r.stderr.endswith(failed_row), r.stderr
    assert state.releases[tag]["isDraft"] is True and len(state.releases[tag]["assets"]) == 1
    state.fail_after.add(("publish", tag))
    publish(*one, message="connection lost after publish")
    assert_public_and_complete(state, tag)
    before = assets_of(state, tag)
    publish(*one, message="already public")
    assert assets_of(state, tag) == before
    print("PASS T23a: a run that dies after a step continues, and a public version stays as it is")

    # All packages: one is public, two stops in the middle, three is not touched by that.
    state.fail_after.add(("upload", "two-v1.0.0"))
    r = publish(message="connection lost after upload")
    assert "published three-v1.0.0" in r.stdout and "published two-v1.0.0" not in r.stdout, r.stdout
    assert_public_and_complete(state, "three-v1.0.0")
    assert state.releases["two-v1.0.0"]["isDraft"] is True and len(state.releases["two-v1.0.0"]["assets"]) == 1
    assert "resumed draft" in publish("--package", "two").stdout
    assert_public_and_complete(state, "two-v1.0.0")
    assert assets_of(state, tag) == before
    srv.shutdown()
    print("PASS T23b: a package that stops in the middle leaves the others complete, and a second run completes it")


def test_packages_from_one_commit(qpk: str, work: str, ssh_key: str, allowed_signers: str, base_env: dict[str, str]):
    """T32 (#1291): a package that needs another one of its repository follows its release."""
    remote_dir, repo_dir, bin_dir = (os.path.join(work, d) for d in ("remote.git", "repo", "bin"))
    os.makedirs(bin_dir)
    state = StandInState("demo/monorepo", os.path.join(work, "storage"), remote_dir)
    srv = start_standin_server(state)
    write_mock_gh(bin_dir, srv.server_port, os.path.join(work, "gh.jsonl"))
    env = base_env | {
        "PATH": bin_dir + ":" + base_env["PATH"],
        "QPK_GITHUB_API_URL": f"http://127.0.0.1:{srv.server_port}",
    }
    init_signed_repo(work, remote_dir, repo_dir, ssh_key, allowed_signers)
    Path(repo_dir, "LICENSE").write_text(APACHE_TEXT)
    Path(repo_dir, "quickpack.yaml").write_text("package:\n  name: root\n  version: 1.0.0\n  license: Apache-2.0\n  publish: false\n")

    def package(name: str, version: str, text: str, *needs: str):
        folder = Path(repo_dir, "packages", name)
        folder.mkdir(parents=True, exist_ok=True)
        libs = "".join(
            f"  {need}:\n    source: github\n    repo: demo/monorepo\n    subdir: packages/{need}\n    version: \"^1.0.0\"\n" for need in needs
        )
        (folder / "quickpack.yaml").write_text(
            f"package:\n  name: {name}\n  version: {version}\n  license: Apache-2.0\n" + ("libs:\n" + libs if needs else "")
        )
        (folder / "text.txt").write_text(text)

    def commit() -> str:
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "packages"], cwd=repo_dir)
        run_cmd(["git", "push", "-u", "origin", "main"], cwd=repo_dir)
        return run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()

    def publish(name: str, message: str | None = None):
        r = run_cmd([qpk, "publish", "--apply", "--yes", "--package", name], cwd=repo_dir, env=env, check=message is None)
        if message is not None:
            assert r.returncode != 0 and message in r.stderr, f"{name}: rc {r.returncode}\n{r.stdout}\n{r.stderr}"
            assert r.stderr.endswith("\nerror: DependencyNotReady\n"), r.stderr

    def dependencies(tag: str):
        return json.loads(Path(state.asset_path(tag, "release.json")).read_text()).get("dependencies")

    # The names sort the other way round, so the order comes from the packages and not from the alphabet.
    package("low", "1.0.0", "low 1\n")
    package("above", "1.0.0", "above 1\n", "low")
    first = commit()
    publish("above", message="'above' needs 'low' 1.0.0, which has no release yet; publish 'low' first")
    assert not state.releases and run_cmd(["git", "ls-remote", "--tags", remote_dir]).stdout == ""
    publish("low")
    publish("above")
    low = {"package": "low", "version": "1.0.0", "tag": "low-v1.0.0", "commit": first}
    assert dependencies("low-v1.0.0") is None
    assert dependencies("above-v1.0.0") == [low]
    print("PASS T32a: two packages come from one commit in order, and release.json names the commit of the other one")

    # Another commit: low is the same there, so its release still fits.
    package("above", "1.0.1", "above 2\n", "low")
    commit()
    publish("above")
    assert dependencies("above-v1.0.1") == [low]
    # Now low has other files than its release.
    package("low", "1.0.0", "low changed\n")
    package("above", "1.0.2", "above 3\n", "low")
    commit()
    publish("above", message="'above' needs 'low', which changed since its release 'low-v1.0.0'")
    assert "above-v1.0.2" not in state.releases
    srv.shutdown()
    print("PASS T32b: a release of an earlier commit counts only while the folder is the same")


def registry_time(seconds: int) -> str:
    """The time `seconds` from now, as the registry writes it."""
    return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() + seconds))


def assert_no_private_key(keys: Path, texts: list[str]):
    """No line of a private key in the folder `keys` is in one of `texts`."""
    lines = [line for key in keys.iterdir() for line in key.read_text().splitlines() if not line.startswith("-----")]
    assert len(lines) >= 5, lines
    for text in texts:
        assert not any(line in text for line in lines), "a private key left its file"


def test_publish_register(qpk: str, work: str, ssh_key: str, allowed_signers: str, base_env: dict[str, str]):
    """T30: `qpk publish --register` lists the repository after the release, and only then."""
    remote_dir, repo_dir, bin_dir, home = (os.path.join(work, d) for d in ("remote.git", "repo", "bin", "home"))
    os.makedirs(bin_dir)
    os.makedirs(home)
    state = StandInState("demo/monorepo", os.path.join(work, "storage"), remote_dir)
    github = start_standin_server(state)
    write_mock_gh(bin_dir, github.server_port, os.path.join(work, "gh.jsonl"))
    org: dict = {"_id": "demo", "repos": [], "principals": []}
    asked: list[dict] = []
    down: list[str] = []
    texts: list[str] = []  # what qpk sent to the registry and said
    nonce = "0123456789abcdef" * 3

    class Registry(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def answer(self, status: int, value):
            body = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.answer(200, [org])

        def do_POST(self):
            texts.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
            got = json.loads(texts[-1])
            if self.path in down:
                self.answer(502, {"error": "down"})
            elif self.path == "/api/challenge":
                asked.append(got | {"public": sorted(tag for tag, release in state.releases.items() if not release["isDraft"])})
                self.answer(200, {"nonce": nonce, "fingerprint": got["actor"], "command": "",
                                  "message": f"qsrv.ai|{got['action']}|{got['org']}|{got['repo']}|{got['actor']}|-|||{registry_time(300)}|{nonce}"})
            else:
                org["repos"].append(asked[-1]["repo"])
                self.answer(200, {"org": "demo", "repo": asked[-1]["repo"], "action": "add"})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Registry)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {name: value for name, value in base_env.items() if name != "XDG_CONFIG_HOME"} | {
        "HOME": home,
        "PATH": bin_dir + ":" + base_env["PATH"],
        "QPK_GITHUB_API_URL": f"http://127.0.0.1:{github.server_port}",
        "QPK_REGISTRY_URL": f"http://127.0.0.1:{server.server_port}",
    }
    init_signed_repo(work, remote_dir, repo_dir, ssh_key, allowed_signers)
    Path(repo_dir, "LICENSE").write_text(APACHE_TEXT)

    def commit(version: str):
        Path(repo_dir, "quickpack.yaml").write_text(f"package:\n  name: one\n  version: {version}\n  license: Apache-2.0\n")
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", version], cwd=repo_dir)
        run_cmd(["git", "push", "-u", "origin", "main"], cwd=repo_dir)

    def publish(*args: str, message: str | None = None):
        r = run_cmd([qpk, "publish", *args, "--register"], cwd=repo_dir, env=env, check=message is None)
        texts.append(r.stdout + r.stderr)
        if message is not None:
            assert r.returncode != 0 and message in r.stderr, f"{args}: rc {r.returncode}\n{r.stdout}\n{r.stderr}"
        return r

    commit("1.0.0")
    apply = ("--apply", "--yes")
    # Nothing on GitHub changes when the listing would be refused.
    publish(*apply, message="--register needs a signed release")
    run_cmd([qpk, "key", "generate", "owner"], cwd=repo_dir, env=env)
    run_cmd([qpk, "key", "select", "owner"], cwd=repo_dir, env=env)
    run_cmd([qpk, "config", "set", "publish.sign", "true"], cwd=repo_dir, env=env)
    publish(*apply, message="is not a member")
    assert not state.releases and run_cmd(["git", "ls-remote", "--tags", remote_dir]).stdout == ""
    shown = run_cmd([qpk, "key", "show"], cwd=repo_dir, env=env).stdout
    fingerprint = shown.split("fingerprint: ")[1].strip()
    org["principals"].append({"key": "k", "fingerprint": fingerprint, "role": "member", "alias": "", "addedAt": None})

    assert "gets demo/monorepo after the release" in publish("--check").stderr
    # A release that fails is not listed. A listing that fails leaves the release as it is.
    state.fail_after.add(("create", "v1.0.0"))
    publish(*apply, message="connection lost after create")
    assert not asked and not org["repos"], asked
    down.append("/api/challenge")
    r = publish(*apply, message="to list it, run `qpk registry add --key ")
    assert "https://github.com/demo/monorepo/releases/tag/v1.0.0\n" in r.stderr, r.stderr
    assert state.releases["v1.0.0"]["isDraft"] is False and not org["repos"]
    down.clear()
    assert run_cmd([qpk, "registry", "add", "demo/monorepo"], cwd=repo_dir, env=env).stdout == "added demo/monorepo\n"

    # #2090: the printed listing, pasted as it is, signs with the key of the release, not with the selected one.
    run_cmd([qpk, "key", "generate", "release"], cwd=repo_dir, env=env)
    release_fp = run_cmd([qpk, "key", "show", "release"], cwd=repo_dir, env=env).stdout.split("fingerprint: ")[1].strip()
    org["principals"].append({"key": "r", "fingerprint": release_fp, "role": "member", "alias": "", "addedAt": None})
    org["repos"].clear()
    asked.clear()
    commit("1.0.1")
    down.append("/api/challenge")
    r = publish(*apply, "--sign-key", str(Path(home, ".config/qpk/keys/release")), message="to list it, run `")
    command = r.stderr.split("to list it, run `")[1].split("`")[0]
    down.clear()
    pasted = subprocess.run(["sh", "-c", command], cwd=repo_dir, env=env | {"PATH": f"{Path(qpk).parent}:{env['PATH']}"},
                            capture_output=True, text=True, timeout=120)
    assert pasted.returncode == 0 and [a["actor"] for a in asked] == [release_fp], f"{command}: {asked}\n{pasted.stderr}"

    org["repos"].clear()
    asked.clear()
    commit("1.1.0")
    assert "added demo/monorepo\n" in publish(*apply).stdout
    assert [(a["action"], a["repo"], "v1.1.0" in a["public"]) for a in asked] == [("add", "monorepo", True)], asked

    # A new user finds the repository in the listing, trusts the key of the publisher, and gets exactly this version.
    user, project = Path(work, "user"), Path(work, "project")
    user.mkdir()
    project.mkdir()
    (project / "quickpack.yaml").write_text("package:\n  name: app\n  version: 0.1.0\n  license: Apache-2.0\n")
    user_env = env | {
        "HOME": str(user),
        "QUICKPACK_HOME": str(user / "qpk-home"),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.file://{remote_dir}.insteadOf",
        "GIT_CONFIG_VALUE_0": "https://github.com/demo/monorepo.git",
    }

    def as_user(*args: str) -> subprocess.CompletedProcess:
        return run_cmd([qpk, *args], cwd=project, env=user_env)

    shown = as_user("registry", "show", "demo").stdout
    listed = shown.split("repository: ")[1].splitlines()[0]
    allowed = user / ".config/qpk/allowed_signers"
    assert listed == "demo/monorepo" and not allowed.exists(), shown
    as_user("trust", "add", "demo", run_cmd([qpk, "key", "export"], cwd=repo_dir, env=env).stdout.strip())
    trusted = allowed.read_text()
    as_user("add", "--endpoint", "cpu", "--kind", "lib", "--name", "one", f"github:{listed}@^1.1.0")
    as_user("verify", "--endpoint", "cpu")
    assert "tag: v1.1.0\n" in (project / "quickpack.lock").read_text()
    assert "version: 1.1.0\n" in (project / ".quickpack/libs/one/quickpack.yaml").read_text()
    assert allowed.read_text() == trusted

    commit("1.2.0")
    assert "lists demo/monorepo already" in publish(*apply).stderr and len(asked) == 1, asked
    assert state.releases["v1.2.0"]["isDraft"] is False
    published = [data.decode("latin-1") for tag in state.releases for data in assets_of(state, tag).values()]
    assert_no_private_key(Path(home, ".config/qpk/keys"), texts + published + [Path(work, "gh.jsonl").read_text()])
    github.shutdown()
    server.shutdown()
    print("PASS T30: qpk publish --register lists the repository after the release, and only then")


def test_key_commands(qpk: str, work: str, base_env: dict[str, str]):
    """T24: `qpk key` makes, selects and shows keys, and `qpk publish --check` takes the selected one."""
    home, repo = os.path.join(work, "home"), os.path.join(work, "repo")
    os.makedirs(home)
    os.makedirs(repo)
    run_cmd(["git", "init", "-q", "-b", "main"], cwd=repo)
    Path(repo, "LICENSE").write_text(APACHE_TEXT)
    Path(repo, "quickpack.yaml").write_text("package:\n  name: keyed\n  version: 1.0.0\n  license: Apache-2.0\n")
    run_cmd(["git", "add", "-A"], cwd=repo)
    run_cmd(["git", "-c", "user.name=T", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
             "commit", "-q", "-m", "keyed"], cwd=repo)
    run_cmd(["git", "remote", "add", "origin", "https://github.com/demo/keyed.git"], cwd=repo)
    env = {name: value for name, value in base_env.items() if name != "XDG_CONFIG_HOME"} | {"HOME": home}
    keys = Path(home, ".config", "qpk", "keys")

    def key(*args: str, refused: str | None = None):
        r = run_cmd([qpk, "key", *args], cwd=repo, env=env, check=refused is None)
        if refused is not None:
            assert r.returncode != 0 and refused in r.stderr, f"key {args}: rc {r.returncode}\n{r.stdout}\n{r.stderr}"
        return r

    assert key("list").stdout == ""
    key("export", refused="no key is selected")
    made = key("generate", "first")
    assert (keys / "first").stat().st_mode & 0o777 == 0o600 and keys.stat().st_mode & 0o777 == 0o700
    assert sorted(p.name for p in keys.iterdir()) == ["first"], "only the key itself stays in the folder"
    private = (keys / "first").read_bytes()
    key("generate", "first", refused="never replaces a key")
    assert (keys / "first").read_bytes() == private
    key("generate", "../out", refused="is not a key name")
    key("select", "missing", refused="there is no key 'missing'")
    # An ssh-keygen that fails: its words come out, and the error keeps its name.
    broken_bin = Path(work, "broken-bin")
    broken_bin.mkdir()
    (broken_bin / "ssh-keygen").write_text("#!/bin/sh\necho 'ssh-keygen: cannot write the key' >&2\nexit 1\n")
    (broken_bin / "ssh-keygen").chmod(0o755)
    r = run_cmd([qpk, "key", "generate", "third"], cwd=repo, env=env | {"PATH": f"{broken_bin}:{env['PATH']}"}, check=False)
    assert r.returncode != 0 and "qpk key: ssh-keygen failed\nqpk: ssh-keygen exited with code 1\nssh-keygen: cannot write the key\n" in r.stderr, r.stderr
    assert r.stderr.endswith("\nerror: SshKeygenFailed\n") and not (keys / "third").exists(), r.stderr

    # OpenSSH reads the exported line, and names the same fingerprint.
    line = key("export", "first").stdout
    assert len(line.split()) == 2 and line.count("\n") == 1, line
    pub = Path(work, "qsrv.pub")
    pub.write_text(line)
    first = run_cmd(["ssh-keygen", "-lf", str(pub)]).stdout.split()[1]
    assert f"fingerprint: {first}\n" in made.stdout and first in key("show", str(keys / "first")).stdout

    # Selecting does not turn signing on. A repository can have its own key.
    assert "qpk config set publish.sign true" in key("select", "first").stderr
    key("generate", "second")
    key("select", "--local", "second")
    rows = [row.split("\t") for row in key("list").stdout.splitlines()]
    assert [(row[0], row[3:]) for row in rows] == [("first", []), ("second", ["selected (local)"])], rows
    assert rows[1][2] in key("show").stdout and key("export").stdout == key("export", "second").stdout
    assert "this repository has its own key" in key("select", "first").stderr

    run_cmd([qpk, "config", "set", "publish.sign", "true"], cwd=repo, env=env)
    run_cmd([qpk, "publish", "--check"], cwd=repo, env=env)
    (keys / "second").chmod(0o644)
    assert first in key("list", refused="other users can read").stdout, "an unusable key hides the others"
    r = run_cmd([qpk, "publish", "--check"], cwd=repo, env=env, check=False)
    assert r.returncode != 0 and "other users can read" in r.stderr, r.stderr
    print("PASS T24: qpk key makes, selects, lists and exports keys, and never replaces one")


def test_publish_asks_for_a_kind(qpk: str, work: str, base_env: dict[str, str]):
    """T33: `qpk publish` warns about a package without `kind:`, and each kind that the warning offers ends it (#2473)."""
    os.makedirs(work)
    run_cmd(["git", "init", "-q", "-b", "main"], cwd=work)
    run_cmd(["git", "remote", "add", "origin", "https://github.com/demo/plain.git"], cwd=work)
    Path(work, "LICENSE").write_text(APACHE_TEXT)

    def check(kind: str) -> str:
        Path(work, "quickpack.yaml").write_text(f"package:\n  name: plain\n  version: 1.0.0\n{kind}  license: Apache-2.0\n")
        run_cmd(["git", "add", "-A"], cwd=work)
        run_cmd(["git", "-c", "user.name=T", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                 "commit", "-q", "-m", "plain"], cwd=work)
        r = run_cmd([qpk, "publish", "--check"], cwd=work, env=base_env)
        assert "ok v1.0.0" in r.stdout, r.stdout
        return r.stderr

    warned = check("")
    assert "'plain' names no kind" in warned and "`kind: kernel`" in warned, warned
    for kind in ("kernel", "lib"):
        said = check(f"  kind: {kind}\n")
        assert "names no kind" not in said, said
    print("PASS T33: qpk publish warns about a package without a kind, and a named kind ends the warning")


def test_registry_reads(qpk: str, base_env: dict[str, str]):
    """T27: `qpk registry` shows what the registry says, and no control character of it reaches the terminal."""
    member = {"key": "k", "fingerprint": "SHA256:abc", "role": "owner", "alias": "ann", "addedAt": None}
    acme = {"_id": "acme", "repos": ["tool"], "principals": [member], "key": "k", "fingerprint": "SHA256:abc",
            "description": "tools\x1b[2J\u009b"}
    event = {"_id": "1", "org": "acme", "actor": "SHA256:abc", "action": "add", "repo": "tool", "target": "", "at": "2026-12-30T00:00:00Z"}
    answers = {"/api/orgs": [acme], "/api/orgs/acme/history": [event], "/api/orgs/other/history": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            found = self.path in answers
            body = json.dumps(answers[self.path]).encode() if found else b"slow\x1bdown"
            self.send_response(200 if found else 429)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env = base_env | {"QPK_REGISTRY_URL": f"http://127.0.0.1:{server.server_port}"}

        def registry(*args: str, refused: str | None = None) -> str:
            r = run_cmd([qpk, "registry", *args], env=env, check=refused is None)
            assert all(c in "\n\t" or " " <= c <= "~" for c in r.stdout + r.stderr), (args, r.stdout, r.stderr)
            if refused is not None:
                assert r.returncode != 0 and refused in r.stderr, f"registry {args}: rc {r.returncode}\n{r.stdout}\n{r.stderr}"
            return r.stdout

        assert registry("orgs").startswith("acme\t1 repositories\t1 members\ttools\\x1b[2J")
        shown = registry("show", "Acme")
        assert "repository: acme/tool\n" in shown and "owner: SHA256:abc ann\n" in shown, shown
        assert registry("history", "acme") == "2026-12-30T00:00:00Z\tadd\ttool\t\tby SHA256:abc\n"
        assert json.loads(registry("orgs", "--json"))[0]["description"] == acme["description"]
        assert json.loads(registry("show", "acme", "--json"))["principals"] == [member]
        assert json.loads(registry("history", "acme", "--json"))[0]["action"] == "add"
        assert json.loads(registry("history", "other", "--json")) == []
        registry("show", "other", refused="has no organization 'other'")
        registry("history", "../orgs", refused="is not the name of an organization")
        registry("history", "busy", refused="HTTP 429): slow\\x1bdown")
        server.shutdown()
    # No server: curl's exit is named, and the error keeps its name.
    r = run_cmd([qpk, "registry", "orgs"], env=base_env | {"QPK_REGISTRY_URL": "http://127.0.0.1:1"}, check=False)
    assert r.returncode != 0 and "qpk: no answer from the registry (http://127.0.0.1:1/api/orgs)\nqpk: curl exited with code 7\n" in r.stderr, r.stderr
    assert "\nqpk: there is no connection to that server; check the network and the proxy, then run the command again\n" in r.stderr, r.stderr
    assert r.stderr.endswith("\nerror: RegistryUnreachable\n"), r.stderr
    print("PASS T27: qpk registry shows organizations, members and changes, as text and as JSON")


def test_registry_changes(qpk: str, work: str, base_env: dict[str, str]):
    """T28: `qpk registry` signs only the change that the user asked for, and only that change is made."""
    env = {name: value for name, value in base_env.items() if name != "XDG_CONFIG_HOME"} | {"HOME": work}
    run_cmd([qpk, "key", "generate", "owner"], cwd=work, env=env)
    public = run_cmd([qpk, "key", "export", "owner"], cwd=work, env=env).stdout
    pub, signers = Path(work, "qsrv.pub"), Path(work, "signers")
    pub.write_text(public)
    signers.write_text("owner " + public)

    def fingerprint_of(path: Path) -> str:
        return run_cmd(["ssh-keygen", "-lf", str(path)]).stdout.split()[1]

    fingerprint = fingerprint_of(pub)
    members = [{"key": "k", "fingerprint": fingerprint, "role": "owner", "alias": "", "addedAt": None}]
    nonce = "0123456789abcdef" * 3
    asked: dict = {}
    made: list[str] = []
    lie: dict = {}
    sent: list[tuple[str, str]] = []  # each POST: its path and its body
    printed: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            body = json.dumps([{"_id": "acme", "repos": [], "principals": members}]).encode()
            self.send_response(200 if self.path == "/api/orgs" else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            text = self.rfile.read(int(self.headers["Content-Length"])).decode()
            sent.append((self.path, text))
            got = json.loads(text)
            status = 200
            if lie.get("refuse") == self.path:
                status, answer = lie["status"], {"error": "refused by the test"}
            elif self.path == "/api/challenge":
                asked.clear()
                asked.update(got)
                action = lie.get("action", got["action"])
                if "publicKey" in got:
                    Path(work, "got.pub").write_text(got["publicKey"] + "\n")
                    subject = fingerprint_of(Path(work, "got.pub"))
                elif action == "rotate":
                    subject = fingerprint_of(pub)
                else:
                    subject = fingerprint if action == "register" else got.get("target", "-")
                text = urllib.parse.quote(got.get("description", ""), safe="-_.!~*()")
                message = (f"qsrv.ai|{action}|{got['org']}|{got.get('repo', '-')}|{fingerprint}|{subject}|{got.get('alias', '')}|{text}"
                           f"|{registry_time(lie.get('seconds', 300))}|{nonce}")
                asked["message"] = message
                answer = {"nonce": nonce, "message": message, "fingerprint": fingerprint, "command": f"touch {work}/executed"}
            else:
                assert self.path == "/api/confirm" and got["nonce"] == nonce, (self.path, got)
                Path(work, "sig").write_text(got["signature"])
                # The signature is for the registry only: it can never pass for the signature of a release.
                check, as_release = (subprocess.run(["ssh-keygen", "-Y", "verify", "-f", str(signers), "-I", "owner", "-n", namespace,
                                                     "-s", os.path.join(work, "sig")], input=asked["message"], capture_output=True, text=True)
                                     for namespace in ("qsrv.ai-registry-v1", "qpk-release"))
                assert as_release.returncode != 0, as_release.stdout
                if check.returncode != 0:
                    status, answer = 403, {"error": check.stderr}
                else:
                    made.append(asked["message"].rsplit("|", 2)[0])
                    if "lost" in lie:
                        self.close_connection = True
                        return
                    answer = {"org": asked["org"], "repo": asked.get("repo", ""), "action": asked["action"]}
            body = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env["QPK_REGISTRY_URL"] = f"http://127.0.0.1:{server.server_port}"

        def registry(*args: str, refused: str | None = None) -> str:
            r = run_cmd([qpk, "registry", *args], cwd=work, env=env, check=refused is None)
            printed.append(r.stdout + r.stderr)
            if refused is not None:
                assert r.returncode != 0 and refused in r.stderr, f"registry {args}: rc {r.returncode}\n{r.stdout}\n{r.stderr}"
            return r.stdout

        registry("register", "acme", refused="no key is selected")
        assert registry("register", "Acme", "--key", "owner") == "registered acme\n"
        run_cmd([qpk, "key", "select", "owner"], cwd=work, env=env)
        assert registry("add", "Acme/Tool") == "added acme/tool\n"
        assert registry("remove", "acme/tool") == "removed acme/tool\n"
        assert made == [f"qsrv.ai|register|acme|-|{fingerprint}|{fingerprint}||",
                        f"qsrv.ai|add|acme|tool|{fingerprint}|-||",
                        f"qsrv.ai|remove|acme|tool|{fingerprint}|-||"], made

        # T29: members. qpk finds a member by the alias, and signs the fingerprint.
        made.clear()
        run_cmd([qpk, "key", "generate", "ann"], cwd=work, env=env)
        ann_pub = Path(work, "ann.pub")
        ann_pub.write_text(run_cmd([qpk, "key", "export", "ann"], cwd=work, env=env).stdout)
        ann = fingerprint_of(ann_pub)
        assert registry("invite", "acme", "./ann.pub") == "invited to acme\n"
        registry("promote", "acme", "ann", refused="'ann' is not a member")
        members.append({"key": "k", "fingerprint": ann, "role": "member", "alias": "Ann", "addedAt": None})
        for action in ("promote", "demote", "transfer"):
            registry(action, "acme", "ann")
        registry("revoke", "acme", ann)
        registry("alias", "acme", "boss")
        registry("alias", "acme", "")
        registry("describe", "acme", "Ann's 100% | tools")
        assert made == [f"qsrv.ai|{action}|acme|-|{fingerprint}|{ann}||" for action in ("invite", "promote", "demote", "transfer", "revoke")] + [
            f"qsrv.ai|alias|acme|-|{fingerprint}|-|boss|",
            f"qsrv.ai|alias|acme|-|{fingerprint}|-||",
            f"qsrv.ai|describe|acme|-|{fingerprint}|-||Ann%27s%20100%25%20%7C%20tools"], made

        # The registry reads the new key of an owner from GitHub; another member sends it.
        made.clear()
        registry("rotate", "acme", "ann", refused="qpk does not sign this text")
        pub.write_text(ann_pub.read_text())
        assert registry("rotate", "acme", "ann") == "changed the key in acme\n" and "publicKey" not in asked, asked
        members[0]["role"] = "member"
        registry("rotate", "acme", "ann")
        assert asked["publicKey"] + "\n" == ann_pub.read_text(), asked
        assert made == [f"qsrv.ai|rotate|acme|-|{fingerprint}|{ann}||"] * 2, made
        print("PASS T29: qpk registry invites, changes and removes members, and replaces keys")

        # delete is forever: a script needs --yes, and a user types the name.
        made.clear()
        registry("delete", "acme", refused="it needs --yes")

        def delete_typing(typed: bytes) -> tuple[int, str]:
            master, slave = pty.openpty()
            proc = subprocess.Popen([qpk, "registry", "delete", "acme"], cwd=work, env=env, stdin=slave, stdout=slave, stderr=slave)
            os.close(slave)
            said, answered, deadline = b"", False, time.monotonic() + 60
            while time.monotonic() < deadline:
                if select.select([master], [], [], 0.2)[0]:
                    try:
                        chunk = os.read(master, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    said += chunk
                    if not answered and b"to delete it: " in said:
                        os.write(master, typed + b"\n")
                        answered = True
                elif proc.poll() is not None:
                    break
            else:
                proc.kill()
            os.close(master)
            return proc.wait(timeout=60), said.decode("utf-8", "replace")

        for typed in (b"", b"y", b"yes"):
            rc, said = delete_typing(typed)
            assert rc != 0 and "nothing changed" in said and not made, (typed, rc, said, made)
        rc, said = delete_typing(b"acme")
        assert rc == 0 and "deleted acme" in said, (rc, said)
        assert registry("delete", "acme", "--yes") == "deleted acme\n"
        assert made == [f"qsrv.ai|delete|acme|-|{fingerprint}|-||"] * 2, made
        print("PASS T31: qpk registry delete asks for the name")

        done = len(made)
        for seconds in (-1, 7 * 60):
            lie["seconds"] = seconds
            registry("add", "acme/tool", refused="Is the clock of this computer right?")
        lie.clear()
        registry("add", "acme", refused="write the repository as <org>/<repo>")
        registry("add", "acme/a/b", refused="is not the name of a repository")
        lie["action"] = "remove"
        registry("add", "acme/tool", refused="qpk does not sign this text")
        lie.clear()
        run_cmd([qpk, "key", "generate", "other"], cwd=work, env=env)
        registry("add", "acme/tool", "--key", "other", refused="wants a signature of the key")
        # An alias that its owner changed names nobody any more.
        members[1]["alias"] = "Anna"
        registry("revoke", "acme", "ann", refused="'ann' is not a member")

        # The registry decides who may do what. qpk asks once, says what it answers, and never says that a change is made.
        # 403: no right, or the member was removed after the challenge. 409: somebody else changed it. 410: used or too old.
        for path, status in [("/api/challenge", 403), *(("/api/confirm", status) for status in (403, 409, 410, 429, 503))]:
            lie.update(refuse=path, status=status)
            before = len(sent)
            assert registry("remove", "acme/tool", refused=f"HTTP {status}): {{\"error\": \"refused by the test\"}}") == ""
            assert ("qpk registry history acme" in printed[-1]) == (path == "/api/confirm"), printed[-1]
            assert [p for p, _ in sent[before:]] == ["/api/challenge", "/api/confirm"][:1 + (path == "/api/confirm")], sent[before:]
        lie.clear()
        assert len(made) == done and not Path(work, "executed").exists(), made
        # The change is made, but the answer gets lost. qpk does not try again by itself.
        lie["lost"] = True
        before = len(sent)
        assert registry("add", "acme/tool", refused="qpk registry history acme") == ""
        assert len(made) == done + 1 and [p for p, _ in sent[before:]] == ["/api/challenge", "/api/confirm"], (made, sent[before:])

        # A listing or a role makes no key trusted, and a private key stays in its file.
        config = Path(work, ".config", "qpk")
        assert not (config / "allowed_signers").exists() and run_cmd([qpk, "trust", "list"], cwd=work, env=env).stdout == run_cmd(
            [qpk, "trust", "list"], cwd=work, env=env | {"HOME": os.path.join(work, "nobody")}).stdout
        assert_no_private_key(config / "keys", printed + [text for _, text in sent])
        server.shutdown()
    print("PASS T28: qpk registry registers, adds and removes, and signs no other text")


def main():
    qpk = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin", "qpk"))
    assert os.access(qpk, os.X_OK), f"missing qpk binary: {qpk}"
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    work = os.path.realpath(tempfile.mkdtemp(prefix="test-qpk-publish-rel."))
    try:
        ssh_key = os.path.join(work, "id_ed25519")
        run_cmd(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", ssh_key])
        allowed_signers = os.path.join(work, "allowed_signers")
        pub_ssh = open(ssh_key + ".pub", "r", encoding="utf-8").read().strip()
        with open(allowed_signers, "w", encoding="utf-8") as sf:
            sf.write(f"release@example.invalid {pub_ssh}\n")

        # An OpenSSL key. qpk neither signs with one nor accepts its signature.
        openssl_key = os.path.join(work, "release-sign.pem")
        run_cmd(["openssl", "genrsa", "-out", openssl_key, "2048"])

        storage = os.path.join(work, "standin-storage")
        os.makedirs(storage)
        remote_dir = os.path.join(work, "remote.git")
        repo_dir = os.path.join(work, "monorepo")
        state = StandInState("demo/monorepo", storage, remote_dir)
        srv = start_standin_server(state)
        port = srv.server_port
        api_url = f"http://127.0.0.1:{port}"

        mock_bin = os.path.join(work, "mock-bin")
        os.makedirs(mock_bin)
        gh_log = os.path.join(work, "gh.jsonl")
        write_mock_gh(mock_bin, port, gh_log)

        base_env = os.environ.copy()
        base_env["HOME"] = os.path.join(work, "home")
        base_env["QUICKPACK_HOME"] = os.path.join(work, "qpk-home")
        os.makedirs(base_env["HOME"], exist_ok=True)
        os.makedirs(base_env["QUICKPACK_HOME"], exist_ok=True)
        base_env["PATH"] = mock_bin + ":" + base_env.get("PATH", "/usr/bin:/bin")
        base_env["QPK_GITHUB_API_URL"] = api_url
        base_env["GIT_ALLOW_PROTOCOL"] = "file"
        # Exercise GH_TOKEN pass-through and GH_REPO stripping (#1549 review items 2 & 10)
        base_env["GH_TOKEN"] = "ghs_test_token_1549"
        base_env["GH_REPO"] = "evil/hijack"

        keys_dir = os.path.join(work, "t24")
        os.makedirs(keys_dir)
        test_key_commands(qpk, keys_dir, base_env)
        test_publish_asks_for_a_kind(qpk, os.path.join(work, "t33"), base_env)
        test_registry_reads(qpk, base_env)
        registry_dir = os.path.join(work, "t28")
        os.makedirs(registry_dir)
        test_registry_changes(qpk, registry_dir, base_env)
        listing_dir = os.path.join(work, "t30")
        os.makedirs(listing_dir)
        test_publish_register(qpk, listing_dir, ssh_key, allowed_signers, base_env)
        one_commit_dir = os.path.join(work, "t32")
        os.makedirs(one_commit_dir)
        test_packages_from_one_commit(qpk, one_commit_dir, ssh_key, allowed_signers, base_env)

        # ── Build monorepo with pkg-a (0.1.0), pkg-b (0.2.0), and custom-prefix pkg-qpk (tag_prefix: qpk) ──
        init_signed_repo(work, remote_dir, repo_dir, ssh_key, allowed_signers)

        with open(os.path.join(repo_dir, "LICENSE"), "w") as f:
            f.write(APACHE_TEXT)
        with open(os.path.join(repo_dir, "NOTICE"), "w") as f:
            f.write("Demo Notice\n")
        with open(os.path.join(repo_dir, "CITATIONS.md"), "w") as f:
            f.write("# Citations\n\nDemo Citations\n")
        with open(os.path.join(repo_dir, "quickpack.yaml"), "w") as f:
            f.write("package:\n  name: demo-root\n  version: 0.1.0\n  license: Apache-2.0\n  publish: false\n")

        for rel_path, yaml_body in [
            ("packages/pkg-a", "package:\n  name: pkg-a\n  version: 0.1.0\n  license: Apache-2.0\n"),
            ("packages/pkg-b", "package:\n  name: pkg-b\n  version: 0.2.0\n  license: Apache-2.0\n"),
            ("packages/pkg-qpk", "package:\n  name: pkg-qpk\n  tag_prefix: qpk\n  version: 0.3.0\n  license: Apache-2.0\n"),
        ]:
            pdir = os.path.join(repo_dir, rel_path)
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "quickpack.yaml"), "w") as f:
                f.write(yaml_body)
            with open(os.path.join(pdir, "hello.txt"), "w") as f:
                f.write(f"hello from {rel_path}\n")

        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "initial monorepo"], cwd=repo_dir)
        run_cmd(["git", "push", "-u", "origin", "main"], cwd=repo_dir)
        head_sha = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()

        # ── T1a: --check creates 0 tags and 0 releases ──
        r_chk = run_cmd([qpk, "publish", "--check"], cwd=repo_dir, env=base_env)
        assert "ok pkg-a-v0.1.0" in r_chk.stdout, r_chk.stdout
        assert "ok pkg-b-v0.2.0" in r_chk.stdout, r_chk.stdout
        assert "ok qpk-v0.3.0" in r_chk.stdout, r_chk.stdout
        assert len(state.releases) == 0
        print("PASS T1a: --check validates packages with <pkg>-v<ver> and package.tag_prefix without mutating")

        # ── T1b: non-TTY without --yes refused ──
        r_noyes = run_cmd([qpk, "publish", "--apply", "--package", "pkg-a"], cwd=repo_dir, env=base_env, check=False)
        assert r_noyes.returncode != 0 and "--yes" in r_noyes.stderr
        print("PASS T1b: non-TTY --apply without --yes fails closed")

        # ── T1c: dirty worktree refused ──
        dirty_file = os.path.join(repo_dir, "untracked.tmp")
        with open(dirty_file, "w") as f:
            f.write("dirty\n")
        r_dirty = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-a"], cwd=repo_dir, env=base_env, check=False)
        os.remove(dirty_file)
        assert r_dirty.returncode != 0 and "not clean" in r_dirty.stderr
        print("PASS T1c: dirty worktree fails closed")

        # ── T1d: non-default branch refused ──
        run_cmd(["git", "checkout", "-b", "feature/not-main"], cwd=repo_dir)
        r_br = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-a"], cwd=repo_dir, env=base_env, check=False)
        run_cmd(["git", "checkout", "main"], cwd=repo_dir)
        run_cmd(["git", "branch", "-D", "feature/not-main"], cwd=repo_dir)
        assert r_br.returncode != 0 and "default branch is 'main'" in r_br.stderr
        print("PASS T1d: non-default branch fails closed")

        # ── T1d2: main moved after the checkout: HEAD is still on it, so the next check (gh) is reached (#2023) ──
        mover = os.path.join(work, "mover")
        run_cmd(["git", "clone", "-q", remote_dir, mover])
        run_cmd(["git", "-c", "user.name=Mover", "-c", "user.email=mover@example.invalid", "-c", "commit.gpgsign=false",
                 "commit", "-q", "--allow-empty", "-m", "main moves on"], cwd=mover)
        run_cmd(["git", "push", "-q", "origin", "main"], cwd=mover)
        no_gh_bin = os.path.join(work, "no-gh-bin")
        os.makedirs(no_gh_bin)
        with open(os.path.join(no_gh_bin, "gh"), "w") as f:
            f.write("#!/bin/sh\nexit 1\n")
        os.chmod(os.path.join(no_gh_bin, "gh"), 0o755)
        r_moved = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-a"], cwd=repo_dir,
                          env={**base_env, "PATH": no_gh_bin + ":" + base_env["PATH"]}, check=False)
        run_cmd(["git", "push", "-q", "--force", "origin", "main"], cwd=repo_dir)
        assert r_moved.returncode != 0 and "`gh` CLI is required" in r_moved.stderr, r_moved.stderr
        assert "is not on" not in r_moved.stderr, r_moved.stderr
        print("PASS T1d2: a main that moved after the checkout is fetched before the comparison")

        # ── T1f (#2084): --check refuses the flags that --apply refuses, with the same message ──
        flags_dir = os.path.join(work, "t1f")
        os.makedirs(flags_dir)
        own_pub = os.path.join(flags_dir, "release.pub")
        shutil.copyfile(ssh_key + ".pub", own_pub)
        same_name = os.path.join(flags_dir, "pkg-a-0.1.0-source.tar.gz")
        with tarfile.open(same_name, "w:gz"):
            pass
        bad_key = os.path.join(flags_dir, "bad.key")
        with open(bad_key, "w", encoding="utf-8") as f:
            f.write("-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n-----END OPENSSH PRIVATE KEY-----\n")
        os.chmod(bad_key, 0o600)
        # A real key, but other users can read it.
        open_key = os.path.join(flags_dir, "open.key")
        shutil.copyfile(ssh_key, open_key)
        shutil.copyfile(ssh_key + ".pub", open_key + ".pub")
        os.chmod(open_key, 0o640)
        for flags, message in [
            (["--sign-key", ssh_key, "--asset", own_pub], "do not pass --asset release.pub"),
            (["--no-sign", "--asset", own_pub, "--asset", own_pub], "already has a file 'release.pub'"),
            (["--no-sign", "--asset", same_name], "already has a file 'pkg-a-0.1.0-source.tar.gz'"),
            (["--sign-key", bad_key], "failed to derive SSH public key"),
            (["--sign-key", openssl_key], "is not an OpenSSH key; generate one with `ssh-keygen -t ed25519`"),
            (["--sign-key", open_key], "other users can read the signing key"),
        ]:
            for mode in (["--check"], ["--apply", "--yes"]):
                r_flags = run_cmd([qpk, "publish", *mode, "--package", "pkg-a", *flags], cwd=repo_dir, env=base_env, check=False)
                assert r_flags.returncode != 0 and message in r_flags.stderr, f"{mode} {flags}: rc {r_flags.returncode}\n{r_flags.stderr}"
        run_cmd([qpk, "publish", "--check", "--package", "pkg-a", "--sign-key", ssh_key], cwd=repo_dir, env=base_env)
        r_both = run_cmd([qpk, "publish", "--check", "--apply", "--package", "pkg-a"], cwd=repo_dir, env=base_env, check=False)
        assert r_both.returncode != 0 and "'--check' and '--apply' cannot be used together" in r_both.stderr, r_both.stderr
        assert len(state.releases) == 0, "a refused publish must not create a release"
        print("PASS T1f (#2084): publish --check refuses the flags that --apply refuses")

        # ── T1e: an OpenSSH key publishes pkg-a ──
        r_pub = run_cmd(
            [qpk, "publish", "--apply", "--yes", "--package", "pkg-a", "--sign-key", ssh_key],
            cwd=repo_dir,
            env=base_env,
        )
        assert "published pkg-a-v0.1.0" in r_pub.stdout, r_pub.stdout
        rel_a = state.releases["pkg-a-v0.1.0"]
        assert rel_a["isDraft"] is False
        assert rel_a["targetCommitish"] == head_sha
        for expected_asset in ["pkg-a-0.1.0-source.tar.gz", "release.json", "release.pub", "SHA256SUMS", "SHA256SUMS.sig"]:
            assert expected_asset in rel_a["assets"], f"missing {expected_asset}"
        # Verify signed tag object contains SSH SIGNATURE
        tag_obj = run_cmd(["git", "cat-file", "-p", "refs/tags/pkg-a-v0.1.0"], cwd=repo_dir).stdout
        assert "-----BEGIN SSH SIGNATURE-----" in tag_obj, tag_obj
        # Verify SSH signature on SHA256SUMS against published release.pub
        t1e_signers = os.path.join(work, "t1e-verify-signers")
        rel_a_pub = open(rel_a["assets"]["release.pub"], "r", encoding="utf-8").read().strip()
        with open(t1e_signers, "w", encoding="utf-8") as sf:
            sf.write(f"demo {rel_a_pub}\n")
        with open(rel_a["assets"]["SHA256SUMS"], "rb") as sf_in:
            r_ssh_v = subprocess.run(
                [
                    "ssh-keygen", "-Y", "verify",
                    "-f", t1e_signers, "-I", "demo", "-n", "qpk-release",
                    "-s", rel_a["assets"]["SHA256SUMS.sig"],
                ],
                stdin=sf_in,
                capture_output=True,
                text=True,
            )
        assert r_ssh_v.returncode == 0, f"ssh-keygen verify failed: {r_ssh_v.stdout}\n{r_ssh_v.stderr}"
        # The source archive has LICENSE and NOTICE of the top folder. It does not have the generated
        # CITATIONS.md of the top folder, because a git install of the same commit does not copy it.
        with tarfile.open(rel_a["assets"]["pkg-a-0.1.0-source.tar.gz"], "r:gz") as tf:
            names = [m.name.lstrip("./") for m in tf.getmembers()]
            assert "LICENSE" in names and "NOTICE" in names and "CITATIONS.md" not in names and "quickpack.yaml" in names, names
        print("PASS T1e: OpenSSH publish with SSH-signed tag, LICENSE/NOTICE, release.json, release.pub, SHA256SUMS.sig")

        # ── T3a: already-public version refused ──
        r_dup = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-a"], cwd=repo_dir, env=base_env, check=False)
        assert r_dup.returncode != 0 and "already public" in r_dup.stderr
        print("PASS T3a: re-publishing public version refused")

        # ── T2: crash after EVERY step on pkg-qpk (tag_prefix: qpk -> qpk-v0.3.0) & clean resume ──
        # Crash 1: fail at draft create (tag already pushed!)
        state.fail_on[("create", "qpk-v0.3.0")] = "injected crash after tag push"
        r_c1 = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-qpk"], cwd=repo_dir, env=base_env, check=False)
        assert r_c1.returncode != 0
        assert "qpk-v0.3.0" not in state.releases

        # Crash 2: fail at upload (draft created, no assets yet!)
        state.fail_on[("upload", "qpk-v0.3.0")] = "injected crash after draft create"
        r_c2 = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-qpk"], cwd=repo_dir, env=base_env, check=False)
        assert r_c2.returncode != 0
        assert state.releases["qpk-v0.3.0"]["isDraft"] is True

        # Crash 3: fail at publish (draft has all assets uploaded!)
        state.fail_on[("publish", "qpk-v0.3.0")] = "injected crash before public flip"
        r_c3 = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-qpk"], cwd=repo_dir, env=base_env, check=False)
        assert r_c3.returncode != 0
        assert state.releases["qpk-v0.3.0"]["isDraft"] is True

        # Tampered draft asset check (T3b): corrupt asset in draft -> must refuse to resume!
        rel_qpk_src = state.releases["qpk-v0.3.0"]["assets"]["pkg-qpk-0.3.0-source.tar.gz"]
        with open(rel_qpk_src, "rb") as f:
            orig_bytes = f.read()
        with open(rel_qpk_src, "wb") as f:
            f.write(orig_bytes + b"TAMPERED")
        r_tamper = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-qpk"], cwd=repo_dir, env=base_env, check=False)
        assert r_tamper.returncode != 0 and "digest differs" in r_tamper.stderr
        assert "delete the draft release 'qpk-v0.3.0', then publish again" in r_tamper.stderr, r_tamper.stderr
        assert state.releases["qpk-v0.3.0"]["isDraft"] is True
        # Restore original bytes
        with open(rel_qpk_src, "wb") as f:
            f.write(orig_bytes)

        # Corrupted re-download check (T3c): corrupt download response -> draft stays unpublished!
        state.corrupt_download.add(("qpk-v0.3.0", "release.json"))
        r_cdl = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-qpk"], cwd=repo_dir, env=base_env, check=False)
        state.corrupt_download.discard(("qpk-v0.3.0", "release.json"))
        assert r_cdl.returncode != 0 and "digest" in r_cdl.stderr
        assert state.releases["qpk-v0.3.0"]["isDraft"] is True

        # Clean resume completes and publishes qpk-v0.3.0!
        r_ok = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-qpk"], cwd=repo_dir, env=base_env)
        assert "published qpk-v0.3.0" in r_ok.stdout and "resumed draft" in r_ok.stdout
        assert state.releases["qpk-v0.3.0"]["isDraft"] is False
        print("PASS T2+T3b+T3c+T6: crash-after-every-step resume, tampered draft/download refusal, and tag_prefix: qpk")

        # ── T4: Multi-package isolation: pkg-a already public (fails), pkg-b succeeds completely ──
        r_multi = run_cmd([qpk, "publish", "--apply", "--yes"], cwd=repo_dir, env=base_env, check=False)
        assert r_multi.returncode != 0
        # The command ends with the first error of a package, and with what helps against that one.
        assert r_multi.stderr.endswith("\nerror: ReleaseAlreadyPublished\n"), r_multi.stderr
        assert "published pkg-b-v0.2.0" in r_multi.stdout, r_multi.stdout
        assert state.releases["pkg-b-v0.2.0"]["isDraft"] is False
        print("PASS T4: multi-package isolation — pkg-b published cleanly despite pkg-a/qpk already-public refusals")

        crash_dir = os.path.join(work, "t23")
        os.makedirs(crash_dir)
        test_run_dies_after_a_step(qpk, crash_dir, ssh_key, allowed_signers, base_env)

        # ── T3d: Moved tag on remote refused ──
        with open(os.path.join(repo_dir, "packages/pkg-b/quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-b\n  version: 0.2.1\n  license: Apache-2.0\n")
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "bump pkg-b 0.2.1"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
        # Pre-create tag pkg-b-v0.2.1 on OLD commit head_sha on remote
        run_cmd(["git", "tag", "pkg-b-v0.2.1", head_sha], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "refs/tags/pkg-b-v0.2.1"], cwd=repo_dir)
        run_cmd(["git", "tag", "-d", "pkg-b-v0.2.1"], cwd=repo_dir)
        r_moved = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-b"], cwd=repo_dir, env=base_env, check=False)
        assert r_moved.returncode != 0 and "already points to" in r_moved.stderr
        assert "raise the version in quickpack.yaml" in r_moved.stderr and r_moved.stderr.endswith("\nerror: TagMoved\n"), r_moved.stderr
        print("PASS T3d: moved remote tag refused")

        # ── T5: Publish -> Consumer install (`^` range ignores draft, locks tag+archive_sha256, --frozen) ──
        # Add an unpublished DRAFT pkg-a-v0.9.0 pointing at current HEAD to prove `^0.1.0` ignores drafts!
        new_head = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()
        run_cmd(["git", "tag", "pkg-a-v0.9.0", new_head], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "refs/tags/pkg-a-v0.9.0"], cwd=repo_dir)
        state.releases["pkg-a-v0.9.0"] = {
            "tag_name": "pkg-a-v0.9.0",
            "isDraft": True,
            "targetCommitish": new_head,
            "assets": {},
        }

        consumer = os.path.join(work, "consumer")
        os.makedirs(consumer)
        with open(os.path.join(consumer, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: consumer-app\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "libs:\n"
                "  pkg-a:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-a\n"
                "    version: \"^0.1.0\"\n"
            )
        c_env = base_env.copy()
        c_env["GIT_CONFIG_COUNT"] = "1"
        c_env["GIT_CONFIG_KEY_0"] = f"url.file://{remote_dir}.insteadOf"
        c_env["GIT_CONFIG_VALUE_0"] = "https://github.com/demo/monorepo.git"

        run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer, env=c_env)
        lock_txt = open(os.path.join(consumer, "quickpack.lock")).read()
        assert "tag: pkg-a-v0.1.0" in lock_txt, lock_txt
        assert "archive_sha256: " in lock_txt, lock_txt
        assert "pkg-a-v0.9.0" not in lock_txt, lock_txt

        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=consumer, env=c_env)
        assert os.path.isfile(os.path.join(consumer, ".quickpack/libs/pkg-a/hello.txt"))

        # Tamper hosted archive -> --frozen MUST FAIL CLOSED!
        state.corrupt_download.add(("pkg-a-v0.1.0", "pkg-a-0.1.0-source.tar.gz"))
        r_f_asset = run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=consumer, env=c_env, check=False)
        state.corrupt_download.discard(("pkg-a-v0.1.0", "pkg-a-0.1.0-source.tar.gz"))
        assert r_f_asset.returncode != 0 and "digest mismatch" in r_f_asset.stderr, r_f_asset.stderr

        # Move remote git tag pkg-a-v0.1.0 to new_head -> --frozen MUST FAIL CLOSED!
        run_cmd(["git", "tag", "-f", "pkg-a-v0.1.0", new_head], cwd=repo_dir)
        run_cmd(["git", "push", "--force", "origin", "refs/tags/pkg-a-v0.1.0"], cwd=repo_dir)
        r_f_tag = run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=consumer, env=c_env, check=False)
        assert r_f_tag.returncode != 0 and "moved" in r_f_tag.stderr, r_f_tag.stderr
        print("PASS T5: consumer ^ range ignores draft, locks tag+archive_sha256, --frozen catches asset/tag tamper")

        # Verify GH_TOKEN passed through and GH_REPO stripped in mock gh invocations
        gh_calls = [json.loads(line) for line in open(gh_log, encoding="utf-8") if line.strip()]
        assert len(gh_calls) > 0
        assert all(c["GH_TOKEN"] == "ghs_test_token_1549" for c in gh_calls), gh_calls
        assert all(c["GH_REPO"] is None for c in gh_calls), gh_calls
        print("PASS T10a: GH_TOKEN passed to gh child and inherited GH_REPO stripped")

        # ── T7: Unsigned existing tag (lightweight, unsigned annotated, unsigned remote) MUST be refused ──
        with open(os.path.join(repo_dir, "packages/pkg-b/quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-b\n  version: 0.2.2\n  license: Apache-2.0\n")
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "bump pkg-b 0.2.2"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
        t7_head = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()

        # T7a: pre-existing lightweight tag at HEAD -> refused
        run_cmd(["git", "tag", "pkg-b-v0.2.2", t7_head], cwd=repo_dir)
        r_lw = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-b"], cwd=repo_dir, env=base_env, check=False)
        assert r_lw.returncode != 0 and "not an annotated tag" in r_lw.stderr, r_lw.stderr
        assert "pkg-b-v0.2.2" not in state.releases
        run_cmd(["git", "tag", "-d", "pkg-b-v0.2.2"], cwd=repo_dir)

        # T7b: pre-existing unsigned annotated tag at HEAD (same shape as --tag-only / git mktag) -> refused
        run_cmd(["git", "tag", "-a", "pkg-b-v0.2.2", "-m", "unsigned", t7_head], cwd=repo_dir)
        r_ua = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-b"], cwd=repo_dir, env=base_env, check=False)
        assert r_ua.returncode != 0 and "unsigned" in r_ua.stderr, r_ua.stderr
        assert "let git sign tags" in r_ua.stderr and r_ua.stderr.endswith("\nerror: UnsignedTag\n"), r_ua.stderr
        # git makes no second tag with this name, so the advice names the removal.
        assert "`git tag -d <tag>`" in r_ua.stderr and "`git push <remote> :refs/tags/<tag>`" in r_ua.stderr, r_ua.stderr
        assert "pkg-b-v0.2.2" not in state.releases

        # T7c: pre-existing unsigned remote tag (deleted locally) -> fetched & refused
        run_cmd(["git", "push", "origin", "refs/tags/pkg-b-v0.2.2"], cwd=repo_dir)
        run_cmd(["git", "tag", "-d", "pkg-b-v0.2.2"], cwd=repo_dir)
        r_ur = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-b"], cwd=repo_dir, env=base_env, check=False)
        assert r_ur.returncode != 0 and "unsigned" in r_ur.stderr, r_ur.stderr
        assert "pkg-b-v0.2.2" not in state.releases
        # Clean up unsigned remote tag for T7d-f
        run_cmd(["git", "push", "origin", ":refs/tags/pkg-b-v0.2.2"], cwd=repo_dir)
        run_cmd(["git", "tag", "-d", "pkg-b-v0.2.2"], cwd=repo_dir, check=False)

        # T7d: newly pushed signed tag where GitHub reports verified=false -> refused with reason AND remote tag deleted!
        state.tag_verify_override = {"verified": False, "reason": "unknown_key"}
        r_unv = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-b"], cwd=repo_dir, env=base_env, check=False)
        state.tag_verify_override = None
        assert r_unv.returncode != 0 and "unknown_key" in r_unv.stderr, r_unv.stderr
        assert "pkg-b-v0.2.2" not in state.releases
        ls_after_del = run_cmd(["git", "ls-remote", "origin", "refs/tags/pkg-b-v0.2.2"], cwd=repo_dir).stdout.strip()
        assert ls_after_del == "", f"expected newly pushed unverified remote tag to be deleted, got: {ls_after_del}"

        # T7g: GitHub does not answer the question about a good tag -> that is the error, not the tag
        state.tag_verify_override = {"http": 500}
        r_ask = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-b"], cwd=repo_dir, env=base_env, check=False)
        state.tag_verify_override = None
        assert r_ask.returncode != 0 and "verification query failed" in r_ask.stderr, r_ask.stderr
        assert "git tag -d" not in r_ask.stderr and r_ask.stderr.endswith("\nerror: CommandFailed\n"), r_ask.stderr
        assert "pkg-b-v0.2.2" not in state.releases

        # T7e: pre-existing remote signed tag where GitHub reports verified=false -> refused with reason AND remote tag NOT deleted!
        run_cmd(["git", "push", "origin", "refs/tags/pkg-b-v0.2.2"], cwd=repo_dir)
        state.tag_verify_override = {"verified": False, "reason": "expired_key"}
        r_pre = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-b"], cwd=repo_dir, env=base_env, check=False)
        state.tag_verify_override = None
        assert r_pre.returncode != 0 and "expired_key" in r_pre.stderr, r_pre.stderr
        assert "pkg-b-v0.2.2" not in state.releases
        ls_kept = run_cmd(["git", "ls-remote", "origin", "refs/tags/pkg-b-v0.2.2"], cwd=repo_dir).stdout.strip()
        assert "refs/tags/pkg-b-v0.2.2" in ls_kept, "pre-existing remote tag must NOT be deleted on verification failure"
        run_cmd(["git", "push", "origin", ":refs/tags/pkg-b-v0.2.2"], cwd=repo_dir)

        # T7f: newly pushed signed tag where GitHub reports mismatched object.sha -> refused AND remote tag deleted!
        state.tag_verify_override = {"object_sha": "0" * 40, "verified": True, "reason": "valid"}
        r_sha = run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-b"], cwd=repo_dir, env=base_env, check=False)
        state.tag_verify_override = None
        assert r_sha.returncode != 0 and "expected commit" in r_sha.stderr, r_sha.stderr
        assert "pkg-b-v0.2.2" not in state.releases
        ls_sha_del = run_cmd(["git", "ls-remote", "origin", "refs/tags/pkg-b-v0.2.2"], cwd=repo_dir).stdout.strip()
        assert ls_sha_del == "", f"expected mismatched-commit newly pushed tag to be deleted, got: {ls_sha_del}"
        run_cmd(["git", "tag", "-d", "pkg-b-v0.2.2"], cwd=repo_dir, check=False)
        assert state.tag_verify_hits >= 5, f"expected GitHub tag verify API to run, hits={state.tag_verify_hits}"
        print("PASS T7: lightweight, unsigned, GitHub-unverified (rollback vs preserve pre-existing), and mismatched-commit tags refused")

        # ── T8+T9+T11: Shared >100-entry Link pagination + prerelease filtering + 403 rate-limit reset + 50-page cap
        #    + 1-walk per-run ReleaseListingCache + 0-API-call locked/--frozen installs + GH_TOKEN auth header ──
        # Restore pkg-a-v0.1.0 back to its original commit head_sha for consumer tests
        run_cmd(["git", "tag", "-f", "pkg-a-v0.1.0", head_sha], cwd=repo_dir)
        run_cmd(["git", "push", "--force", "origin", "refs/tags/pkg-a-v0.1.0"], cwd=repo_dir)

        # Add a prerelease pkg-a-v0.8.0-rc.1 and 100+ page-1 entries from the shared fixture so real releases land on page 2!
        run_cmd(["git", "tag", "pkg-a-v0.8.0-rc.1", new_head], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "refs/tags/pkg-a-v0.8.0-rc.1"], cwd=repo_dir)
        state.releases["pkg-a-v0.8.0-rc.1"] = {
            "tag_name": "pkg-a-v0.8.0-rc.1",
            "isDraft": False,
            "prerelease": True,
            "targetCommitish": new_head,
            "assets": {},
        }
        state.paginated_prefix_entries = build_paginated_releases(qpk_version="0.6.0")[:100]

        # T8a: HTTP 403 rate limit with X-RateLimit-Reset MUST fail closed and print reset timestamp
        state.releases_http_override = 403
        state.releases_http_headers = {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1999999999"}
        consumer_rl = os.path.join(work, "consumer-rl")
        os.makedirs(consumer_rl)
        with open(os.path.join(consumer_rl, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: consumer-rl\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "libs:\n"
                "  pkg-a:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-a\n"
                "    version: \"^0.1.0\"\n"
            )
        r_403 = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_rl, env=c_env, check=False)
        state.releases_http_override = None
        state.releases_http_headers = {}
        assert r_403.returncode != 0 and "rate limit" in r_403.stderr and "1999999999" in r_403.stderr, r_403.stderr

        # T8a2: Infinite Link: rel="next" MUST fail closed naming the 50-page cap
        state.releases_infinite_link = True
        r_cap = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_rl, env=c_env, check=False)
        state.releases_infinite_link = False
        assert r_cap.returncode != 0 and "50 pages" in r_cap.stderr, r_cap.stderr

        # T8b + T9 + T11: With QPK_GITHUB_API_URL UNSET (production default via curl shim),
        # consumer with 3 subdir deps on 1 repo (`pkg-a`, `pkg-b`, `pkg-qpk`):
        #   - `qpk lock` makes EXACTLY 1 API walk (page-1 hit count == 1) with Bearer GH_TOKEN!
        #   - `qpk install --frozen` makes ZERO Releases API calls!
        #   - cold locked `qpk install` (fresh QUICKPACK_HOME + deleted .quickpack) makes ZERO Releases API calls!
        real_curl = shutil.which("curl")
        assert real_curl is not None
        curl_shim_dir = os.path.join(work, "curl-shim")
        os.makedirs(curl_shim_dir)
        write_api_redirect_curl(curl_shim_dir, real_curl, port)

        consumer_prod = os.path.join(work, "consumer-prod")
        os.makedirs(consumer_prod)
        with open(os.path.join(consumer_prod, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: consumer-prod\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "libs:\n"
                "  pkg-a:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-a\n"
                "    version: \"^0.1.0\"\n"
                "  pkg-b:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-b\n"
                "    version: \"^0.2.0\"\n"
                "  pkg-qpk:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-qpk\n"
                "    version: \"^0.3.0\"\n"
            )
        prod_env = c_env.copy()
        prod_env.pop("QPK_GITHUB_API_URL", None)
        prod_env["PATH"] = curl_shim_dir + ":" + prod_env["PATH"]
        with state.lock:
            state.releases_api_hits = 0
            state.releases_api_page1_hits = 0
            state.releases_api_auth_headers.clear()
        run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_prod, env=prod_env)
        assert state.releases_api_page1_hits == 1, f"expected 1 Releases API walk for 3 deps on 1 repo, got {state.releases_api_page1_hits} (total hits={state.releases_api_hits})"
        assert all(h == "Bearer ghs_test_token_1549" for h in state.releases_api_auth_headers), state.releases_api_auth_headers
        prod_lock = open(os.path.join(consumer_prod, "quickpack.lock")).read()
        assert "tag: pkg-a-v0.1.0" in prod_lock, prod_lock
        assert "tag: pkg-b-v0.2.0" in prod_lock, prod_lock
        assert "tag: qpk-v0.3.0" in prod_lock, prod_lock
        assert "pkg-a-v0.8.0-rc.1" not in prod_lock, prod_lock
        assert "pkg-a-v0.9.0" not in prod_lock, prod_lock
        assert prod_lock.count("archive_sha256: ") == 3, prod_lock

        with state.lock:
            state.releases_api_hits = 0
            state.releases_api_page1_hits = 0
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=consumer_prod, env=prod_env)
        assert state.releases_api_hits == 0, f"expected 0 Releases API calls on --frozen install, got {state.releases_api_hits}"

        # Cold locked install (fresh QUICKPACK_HOME, no .quickpack) -> still ZERO Releases API calls!
        shutil.rmtree(os.path.join(consumer_prod, ".quickpack"))
        cold_env = prod_env.copy()
        cold_env["QUICKPACK_HOME"] = os.path.join(work, "qpk-home-cold")
        os.makedirs(cold_env["QUICKPACK_HOME"], exist_ok=True)
        with state.lock:
            state.releases_api_hits = 0
            state.releases_api_page1_hits = 0
        run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=consumer_prod, env=cold_env)
        assert state.releases_api_hits == 0, f"expected 0 Releases API calls on cold locked install, got {state.releases_api_hits}"
        assert os.path.isfile(os.path.join(consumer_prod, ".quickpack/libs/pkg-a/hello.txt"))
        assert os.path.isfile(os.path.join(consumer_prod, ".quickpack/libs/pkg-b/hello.txt"))
        assert os.path.isfile(os.path.join(consumer_prod, ".quickpack/libs/pkg-qpk/hello.txt"))
        print("PASS T8+T9+T11: 1-walk ReleaseListingCache, 0-API locked/--frozen installs, GH_TOKEN auth, rate-limit reset, 50-page cap, tag_prefix")

        # ── T10b + T12: `--repo` bound to `--remote` URL + end-to-end compatibility between
        #    `qpk publish --apply` and `scripts/install-qpk.sh --release-dir` ──
        quickdevice_bin = os.path.join(os.path.dirname(qpk), "quickdevice")
        if os.access(quickdevice_bin, os.X_OK):
            sys_name = platform.system()
            mach = platform.machine()
            target = (
                "darwin-arm64" if (sys_name == "Darwin" and mach == "arm64")
                else ("linux-arm64" if mach in ("aarch64", "arm64") else "linux-x86_64")
            )
            qpk_ver_r = run_cmd([qpk, "--version"])
            qpk_ver = (qpk_ver_r.stdout + qpk_ver_r.stderr).split()[1]
            qd_ver_r = run_cmd([quickdevice_bin, "--version"])
            qd_ver = (qd_ver_r.stdout + qd_ver_r.stderr).split()[1]
            with open(os.path.join(repo_dir, "packages/pkg-qpk/quickpack.yaml"), "w") as f:
                f.write(f"package:\n  name: pkg-qpk\n  version: {qpk_ver}\n  tag_prefix: qpk\n  license: Apache-2.0\n")
            run_cmd(["git", "add", "-A"], cwd=repo_dir)
            run_cmd(["git", "commit", "-m", f"bump pkg-qpk {qpk_ver}"], cwd=repo_dir)
            run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
            t12_commit = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()

            # Bind an official GitHub-style remote URL (backed locally via repo insteadOf) to verify
            # `--repo quicksilver-ai/quicksilver`, the warning about a key that is not built in, and
            # end-to-end compatibility with `scripts/install-qpk.sh`.
            run_cmd(["git", "remote", "add", "gh_origin", "https://github.com/quicksilver-ai/quicksilver.git"], cwd=repo_dir)
            run_cmd(["git", "config", "--add", f"url.file://{remote_dir}.insteadOf", "https://github.com/quicksilver-ai/quicksilver.git"], cwd=repo_dir)

            t12_stage = os.path.join(work, "t12-assets")
            os.makedirs(t12_stage)
            bin_tar = os.path.join(t12_stage, f"qpk-{qpk_ver}-{target}.tar.gz")
            with tarfile.open(bin_tar, "w:gz") as tf:
                tf.add(qpk, arcname="qpk")
                tf.add(quickdevice_bin, arcname="quickdevice")
            prov_path = os.path.join(t12_stage, "provenance.json")
            with open(prov_path, "w", encoding="utf-8") as pf:
                json.dump({
                    "repository": "quicksilver-ai/quicksilver",
                    "tag": f"qpk-v{qpk_ver}",
                    "commit": t12_commit,
                    "zig": "0.17.1",
                    "quickdevice": qd_ver,
                }, pf)
            inst_copy = os.path.join(t12_stage, "install-qpk.sh")
            shutil.copy2(os.path.join(repo_root, "scripts/install-qpk.sh"), inst_copy)

            # T26: without a key, --apply stops before the tag, and --check says so and passes.
            unsigned = [qpk, "publish", "--remote", "gh_origin", "--package", "pkg-qpk"]
            r_unsigned = run_cmd([*unsigned, "--apply", "--yes"], cwd=repo_dir, env=base_env, check=False)
            assert r_unsigned.returncode != 0 and "refuses unsigned quicksilver-ai releases" in r_unsigned.stderr, r_unsigned.stderr
            assert run_cmd(["git", "tag", "-l", f"qpk-v{qpk_ver}"], cwd=repo_dir).stdout == ""
            assert f"qpk-v{qpk_ver}" not in state.releases
            assert "warning: --apply will stop" in run_cmd([*unsigned, "--check"], cwd=repo_dir, env=base_env).stderr
            assert "--apply will stop" not in run_cmd([*unsigned, "--check", "--no-sign"], cwd=repo_dir, env=base_env).stderr

            # quicksilver-ai has no exception for an OpenSSL key either.
            r_openssl = run_cmd([
                qpk, "publish", "--check", "--remote", "gh_origin", "--package", "pkg-qpk",
                "--sign-key", openssl_key,
            ], cwd=repo_dir, env=base_env, check=False)
            assert r_openssl.returncode != 0 and "is not an OpenSSH key" in r_openssl.stderr, r_openssl.stderr

            # The qpk archive gets the same scan as every other archive.
            extra_tar = os.path.join(t12_stage, "extra", os.path.basename(bin_tar))
            os.makedirs(os.path.dirname(extra_tar))
            with tarfile.open(extra_tar, "w:gz") as tf:
                tf.add(qpk, arcname="qpk")
                tf.add(quickdevice_bin, arcname="quickdevice")
                tf.add(quickdevice_bin, arcname="lib/helper")
            for tar, ok in ((bin_tar, True), (extra_tar, False)):
                r_aux = run_cmd([
                    qpk, "publish", "--check", "--remote", "gh_origin", "--package", "pkg-qpk",
                    "--sign-key", ssh_key, "--asset", tar,
                ], cwd=repo_dir, env=base_env, check=False)
                assert (r_aux.returncode == 0) == ok, r_aux.stderr
                assert not ok or "is not a built-in key, so qpk will refuse this release" in r_aux.stderr, r_aux.stderr
                assert ok or ("security scan blocked" in r_aux.stderr and "lib/helper" in r_aux.stderr), r_aux.stderr

            gh_log_before = len(open(gh_log, encoding="utf-8").readlines())
            orig_t12_slug = state.repo_slug
            state.repo_slug = "quicksilver-ai/quicksilver"
            try:
                run_cmd([
                    qpk, "publish", "--apply", "--yes", "--remote", "gh_origin", "--package", "pkg-qpk",
                    "--sign-key", ssh_key,
                    "--asset", bin_tar,
                    "--asset", prov_path,
                    "--asset", inst_copy,
                ], cwd=repo_dir, env=base_env)
            finally:
                state.repo_slug = orig_t12_slug
            gh_t12_calls = [
                json.loads(line)
                for line in open(gh_log, encoding="utf-8").readlines()[gh_log_before:]
                if line.strip()
            ]
            rel_calls = [c for c in gh_t12_calls if c["args"] and c["args"][0] == "release"]
            assert len(rel_calls) >= 4, rel_calls
            for c in rel_calls:
                assert "--repo" in c["args"], c
                assert c["args"][c["args"].index("--repo") + 1] == "quicksilver-ai/quicksilver", c
                assert c["GH_REPO"] is None, c
            pub_rel_dir = os.path.join(storage, f"qpk-v{qpk_ver}")
            t12_home = os.path.join(work, "t12-home")
            t12_dest = os.path.join(work, "t12-dest")
            os.makedirs(t12_home)
            os.makedirs(t12_dest)
            inst_env = os.environ.copy()
            inst_env["HOME"] = t12_home
            inst_env["QPK_INSTALL_DIR"] = t12_dest
            unmod_inst_path = os.path.join(repo_root, "scripts/install-qpk.sh")
            r_unmod_t12 = run_cmd([
                "sh", unmod_inst_path, "--release-dir", pub_rel_dir, "--no-modify-path",
            ], env=inst_env, check=False)
            assert r_unmod_t12.returncode != 0, "unmodified install-qpk.sh must refuse the test key"
            assert "SHA256SUMS is not signed by a key of quicksilver-ai" in r_unmod_t12.stderr, r_unmod_t12.stderr
            stamped_t12 = os.path.join(work, "install-qpk-t12.sh")
            stamped_src, n_sub = re.subn(
                r"(?m)^ssh-ed25519 \S+$",
                " ".join(pub_ssh.split()[:2]),
                open(unmod_inst_path, "r", encoding="utf-8").read(),
            )
            assert n_sub in (1, 2), "failed to put the test key into install-qpk.sh"
            with open(stamped_t12, "w", encoding="utf-8") as sf:
                sf.write(stamped_src)
            os.chmod(stamped_t12, 0o755)
            run_cmd([
                "sh", stamped_t12,
                "--release-dir", pub_rel_dir,
                "--no-modify-path",
            ], env=inst_env)
            assert os.access(os.path.join(t12_dest, "qpk"), os.X_OK)
            inst_qpk_r = run_cmd([os.path.join(t12_dest, "qpk"), "--version"])
            assert qpk_ver in (inst_qpk_r.stdout + inst_qpk_r.stderr)
            print("PASS T10b+T12: --repo bound to --remote URL and install-qpk.sh --release-dir installs cleanly from qpk publish --apply release")

        # ── T13: Per-package release filter in a multi-package repo ──
        # Repo already has public releases (pkg-b-v0.2.0, qpk-v*). Add pkg-tagonly with
        # ONLY a version tag (pkg-tagonly-v0.1.0) and NO public release. Consumer resolving
        # both pkg-b (^0.2.0) and pkg-tagonly (^0.1.0) must resolve pkg-b to its public
        # release (ignoring unreleased tag pkg-b-v0.2.1) and pkg-tagonly to its git tag.
        os.makedirs(os.path.join(repo_dir, "packages/pkg-tagonly"), exist_ok=True)
        with open(os.path.join(repo_dir, "packages/pkg-tagonly/quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-tagonly\n  version: 0.1.0\n  license: Apache-2.0\n")
        with open(os.path.join(repo_dir, "packages/pkg-tagonly/LICENSE"), "w") as f:
            f.write("Apache License, Version 2.0\n")
        with open(os.path.join(repo_dir, "packages/pkg-tagonly/tagonly.txt"), "w") as f:
            f.write("tagonly-ok\n")
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-tagonly 0.1.0"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
        tagonly_head = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()
        run_cmd(["git", "tag", "pkg-tagonly-v0.1.0", tagonly_head], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "refs/tags/pkg-tagonly-v0.1.0"], cwd=repo_dir)

        consumer_t13 = os.path.join(work, "consumer-t13")
        os.makedirs(consumer_t13)
        with open(os.path.join(consumer_t13, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: consumer-t13\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "libs:\n"
                "  pkg-b:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-b\n"
                "    version: \"^0.2.0\"\n"
                "  pkg-tagonly:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-tagonly\n"
                "    version: \"^0.1.0\"\n"
            )
        run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_t13, env=c_env)
        run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=consumer_t13, env=c_env)
        t13_lock = open(os.path.join(consumer_t13, "quickpack.lock")).read()
        assert "tag: pkg-b-v0.2.0" in t13_lock, t13_lock
        assert "pkg-b-v0.2.1" not in t13_lock, t13_lock
        assert "tag: pkg-tagonly-v0.1.0" in t13_lock, t13_lock
        assert os.path.isfile(os.path.join(consumer_t13, ".quickpack/libs/pkg-tagonly/tagonly.txt"))
        print("PASS T13: per-package release filter resolves released pkg-b and tags-only pkg-tagonly in same repo")

        # ── Helper to build a real host executable (Mach-O arm64 ad-hoc signed / ELF64) for #1641 ──
        sys_name = os.uname().sysname
        mach_name = os.uname().machine
        if sys_name == "Darwin" and mach_name == "arm64":
            host_plat = "darwin-arm64"
            host_os = "macos"
            host_arch = "arm64"
        elif mach_name in ("aarch64", "arm64"):
            host_plat = "linux-arm64"
            host_os = "linux"
            host_arch = "arm64"
        else:
            host_plat = "linux-x86_64"
            host_os = "linux"
            host_arch = "x86_64"

        def sha256_file(path: str) -> str:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
            return h.hexdigest()

        def compile_tiny_host_bin(out_bin: str, min_macos: str = "15.0"):
            os.makedirs(os.path.dirname(out_bin), exist_ok=True)
            src_c = os.path.join(work, "tiny_main.c")
            with open(src_c, "w") as f:
                f.write("int main(void) { return 0; }\n")
            zig_bin = shutil.which("zig")
            if host_os == "macos":
                if zig_bin:
                    run_cmd([zig_bin, "cc", "-O2", "-target", f"aarch64-macos.{min_macos}", src_c, "-o", out_bin])
                else:
                    run_cmd(["cc", "-O2", f"-mmacosx-version-min={min_macos}", src_c, "-o", out_bin])
            else:
                if zig_bin:
                    run_cmd([zig_bin, "cc", "-O2", src_c, "-o", out_bin])
                else:
                    run_cmd(["cc", "-O2", src_c, "-o", out_bin])
            os.chmod(out_bin, 0o755)
            return sha256_file(out_bin)

        # ── T14: Lock records chosen release archive (`--from-source` vs prebuilt, #1651 + #1641) ──
        os.makedirs(os.path.join(repo_dir, "packages/pkg-prebuilt"), exist_ok=True)
        with open(os.path.join(repo_dir, "packages/pkg-prebuilt/quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: pkg-prebuilt\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "bin:\n"
                "  pkg-prebuilt-cli: zig-out/bin/pkg-prebuilt-cli\n"
            )
        with open(os.path.join(repo_dir, "packages/pkg-prebuilt/LICENSE"), "w") as f:
            f.write("Apache License, Version 2.0\n")
        with open(os.path.join(repo_dir, "packages/pkg-prebuilt/origin.txt"), "w") as f:
            f.write("from-source-archive\n")
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-prebuilt 0.1.0"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)

        pb_stage = os.path.join(work, "t14-prebuilt-stage")
        os.makedirs(pb_stage)
        with open(os.path.join(pb_stage, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: pkg-prebuilt\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "bin:\n"
                "  pkg-prebuilt-cli: zig-out/bin/pkg-prebuilt-cli\n"
            )
        with open(os.path.join(pb_stage, "LICENSE"), "w") as f:
            f.write("Apache License, Version 2.0\n")
        with open(os.path.join(pb_stage, "origin.txt"), "w") as f:
            f.write("from-prebuilt-archive\n")
        pb_bin_sha = compile_tiny_host_bin(os.path.join(pb_stage, "zig-out/bin/pkg-prebuilt-cli"))
        pb_tar = os.path.join(work, f"pkg-prebuilt-0.1.0-{host_plat}.tar.gz")
        run_cmd(["tar", "-C", pb_stage, "-czf", pb_tar, "quickpack.yaml", "LICENSE", "origin.txt", "zig-out/bin/pkg-prebuilt-cli"])
        pb_meta = {
            "schema": 1,
            "kind": "prebuilt",
            "os": host_os,
            "arch": host_arch,
            "binaries": [{"path": "zig-out/bin/pkg-prebuilt-cli", "sha256": pb_bin_sha}],
            "toolchain": {"zig": "0.17.1"},
        }
        if host_os == "macos":
            pb_meta["min_os"] = "15.0"
        with open(pb_tar + ".meta.json", "w") as f:
            json.dump(pb_meta, f)

        # Generate two Ed25519 SSH keys for third-party Git-style SSH signing tests (#1550).
        ssh_sign_priv = os.path.join(work, "t14-id-demo")
        ssh_other_priv = os.path.join(work, "t14-id-other")
        run_cmd(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", ssh_sign_priv])
        run_cmd(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", ssh_other_priv])
        ssh_sign_pub = ssh_sign_priv + ".pub"
        ssh_other_pub = ssh_other_priv + ".pub"
        ssh_sign_fp = run_cmd(["ssh-keygen", "-lf", ssh_sign_pub]).stdout.strip().split()[1]
        ssh_other_fp = run_cmd(["ssh-keygen", "-lf", ssh_other_pub]).stdout.strip().split()[1]
        assert ssh_sign_fp.startswith("SHA256:") and ssh_other_fp.startswith("SHA256:") and ssh_sign_fp != ssh_other_fp

        # Configure repo-local signing via `qpk config` (stored inside .git/, never dirtying worktree!)
        # so `qpk publish --apply` signs SHA256SUMS and uploads release.pub automatically.
        run_cmd([qpk, "config", "set", "--local", "publish.signing_key", ssh_sign_priv], cwd=repo_dir, env=base_env)
        # T26: a selected key that does not sign is no reason to publish without a signature.
        forgot = [qpk, "publish", "--package", "pkg-prebuilt", "--asset", pb_tar]
        r_forgot = run_cmd([*forgot, "--apply", "--yes"], cwd=repo_dir, env=base_env, check=False)
        assert r_forgot.returncode != 0 and "publish.sign is not true" in r_forgot.stderr, r_forgot.stderr
        assert run_cmd(["git", "tag", "-l", "pkg-prebuilt-v0.1.0"], cwd=repo_dir).stdout == ""
        assert "pkg-prebuilt-v0.1.0" not in state.releases
        assert "warning: --apply will stop" in run_cmd([*forgot, "--check"], cwd=repo_dir, env=base_env).stderr
        print("PASS T26: a release without a signature needs --no-sign, for quicksilver-ai and when a key is selected")
        run_cmd([qpk, "config", "set", "--local", "publish.sign", "true"], cwd=repo_dir, env=base_env)
        r_cfg_get = run_cmd([qpk, "config", "get", "publish.signing_key"], cwd=repo_dir, env=base_env)
        assert r_cfg_get.stdout.strip() == ssh_sign_priv, r_cfg_get.stdout
        r_cfg_list = run_cmd([qpk, "config", "list"], cwd=repo_dir, env=base_env)
        assert "publish.sign=true (local)" in r_cfg_list.stdout, r_cfg_list.stdout

        run_cmd([
            qpk, "publish", "--apply", "--yes", "--package", "pkg-prebuilt",
            "--asset", pb_tar,
        ], cwd=repo_dir, env=base_env)
        assert "release.pub" in state.releases["pkg-prebuilt-v0.1.0"]["assets"], state.releases["pkg-prebuilt-v0.1.0"]["assets"]
        assert "SHA256SUMS.sig" in state.releases["pkg-prebuilt-v0.1.0"]["assets"]

        consumer_t14 = os.path.join(work, "consumer-t14")
        os.makedirs(consumer_t14)
        with open(os.path.join(consumer_t14, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: consumer-t14\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "libs:\n"
                "  pkg-prebuilt:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-prebuilt\n"
                "    version: \"^0.1.0\"\n"
            )
        t14_home = os.path.join(work, "t14-user-home")
        os.makedirs(t14_home, exist_ok=True)
        t14_env = c_env.copy()
        t14_env["HOME"] = t14_home
        t14_env.pop("XDG_CONFIG_HOME", None)
        t14_env["QUICKPACK_HOME"] = os.path.join(work, "t14-qpk-home")
        os.makedirs(t14_env["QUICKPACK_HOME"], exist_ok=True)
        # Register third-party publisher via `qpk trust add` (allowed_signers, no manual .pem files).
        r_trust_add = run_cmd([qpk, "trust", "add", "demo", ssh_sign_pub], env=t14_env)
        assert ssh_sign_fp in r_trust_add.stdout, r_trust_add.stdout
        r_trust_list = run_cmd([qpk, "trust", "list"], env=t14_env)
        assert "demo" in r_trust_list.stdout and ssh_sign_fp in r_trust_list.stdout, r_trust_list.stdout

        # 14a+14b: lock --from-source -> plain install & cold plain --frozen (fresh QUICKPACK_HOME) replay source archive!
        run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_env)
        t14_lock_src = open(os.path.join(consumer_t14, "quickpack.lock")).read()
        assert "archive_name: pkg-prebuilt-0.1.0-source.tar.gz" in t14_lock_src, t14_lock_src
        assert "archive_kind: source" in t14_lock_src, t14_lock_src
        run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_env)
        assert open(os.path.join(consumer_t14, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-source-archive"
        shutil.rmtree(os.path.join(consumer_t14, ".quickpack"))
        t14_cold_env = t14_env.copy()
        t14_cold_env["QUICKPACK_HOME"] = os.path.join(work, "t14-cold-qpk-home")
        os.makedirs(t14_cold_env["QUICKPACK_HOME"], exist_ok=True)
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_cold_env)
        assert open(os.path.join(consumer_t14, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-source-archive"

        # 14c+14d: plain `qpk lock` relocks prebuilt under D3 (platform-independent lockfile:
        # `archive_kind: prebuilt`, NO `archive_name:`, `archive_sha256` == source archive SHA-256)
        # -> plain install gets prebuilt, while `qpk install --from-source` (warm + cold --frozen)
        # refuses with clear relock command!
        run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_env)
        t14_lock_pb = open(os.path.join(consumer_t14, "quickpack.lock")).read()
        src_tar_sha = sha256_file(state.releases["pkg-prebuilt-v0.1.0"]["assets"]["pkg-prebuilt-0.1.0-source.tar.gz"])
        assert "archive_name:" not in t14_lock_pb, f"D3 lockfile must not pin machine-specific prebuilt archive_name:\n{t14_lock_pb}"
        assert "archive_kind: prebuilt" in t14_lock_pb, t14_lock_pb
        assert f'archive_sha256: "{src_tar_sha}"' in t14_lock_pb or f"archive_sha256: {src_tar_sha}" in t14_lock_pb, t14_lock_pb
        shutil.rmtree(os.path.join(consumer_t14, ".quickpack"))
        r_pb_inst = run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_env)
        assert "ready-built for " in r_pb_inst.stderr, r_pb_inst.stderr
        assert open(os.path.join(consumer_t14, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-prebuilt-archive"
        t14_receipt = open(os.path.join(consumer_t14, ".quickpack/.qpk-receipt")).read()
        assert "build_mode: prebuilt" in t14_receipt, t14_receipt
        assert f"prebuilt_asset: pkg-prebuilt-0.1.0-{host_plat}.tar.gz" in t14_receipt, t14_receipt
        run_cmd([qpk, "verify", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_env)

        # #2090: the last dependency is taken out of quickpack.yaml by hand, and the old lock is committed with it.
        no_deps = os.path.join(work, "consumer-t14-no-deps")
        os.makedirs(no_deps)
        shutil.copyfile(os.path.join(consumer_t14, "quickpack.lock"), os.path.join(no_deps, "quickpack.lock"))
        Path(no_deps, "quickpack.yaml").write_text(Path(consumer_t14, "quickpack.yaml").read_text().split("libs:\n")[0])
        Path(no_deps, "LICENSE").write_text(APACHE_TEXT)
        run_cmd(["git", "init", "-q", "-b", "main"], cwd=no_deps)
        run_cmd(["git", "add", "-A"], cwd=no_deps)
        run_cmd(["git", "-c", "user.name=T", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                 "commit", "-q", "-m", "no dependencies"], cwd=no_deps)
        run_cmd(["git", "remote", "add", "origin", "https://github.com/demo/consumer.git"], cwd=no_deps)
        r_no_deps = run_cmd([qpk, "publish", "--check", "--endpoint", "cpu"], cwd=no_deps, env=t14_env, check=False)
        assert r_no_deps.returncode != 0, r_no_deps.stdout + r_no_deps.stderr
        assert "still has dependency 'pkg-prebuilt'" in r_no_deps.stderr and "qpk lock" in r_no_deps.stderr, r_no_deps.stderr
        assert "error: ResolutionDrift" in r_no_deps.stderr, r_no_deps.stderr

        # Verify `toolchain` was stripped from emitted release.json if present (and verify T15a adds one).
        pub_rj_text = open(state.releases["pkg-prebuilt-v0.1.0"]["assets"]["release.json"]).read()
        assert '"toolchain"' not in pub_rj_text, pub_rj_text

        # Warm contradiction
        r_warm_c = run_cmd([qpk, "install", "--from-source", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_env, check=False)
        assert r_warm_c.returncode != 0, r_warm_c.stdout + r_warm_c.stderr
        assert "pkg-prebuilt" in r_warm_c.stderr and "qpk lock --endpoint cpu --from-source" in r_warm_c.stderr, r_warm_c.stderr

        # Cold --frozen contradiction
        shutil.rmtree(os.path.join(consumer_t14, ".quickpack"))
        r_cold_c = run_cmd([qpk, "install", "--frozen", "--from-source", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_env, check=False)
        assert r_cold_c.returncode != 0, r_cold_c.stdout + r_cold_c.stderr
        assert "pkg-prebuilt" in r_cold_c.stderr and "qpk lock --endpoint cpu --from-source" in r_cold_c.stderr, r_cold_c.stderr

        # 14e: tampering + backward compatibility —
        #   (1) stripping archive_kind without updating `resolution:` must fail closed
        #       with resolution drift (proves archive mode is covered by the v5 resolution fingerprint);
        #   (2) a genuine pre-#1651 v5 lockfile (without archive_name/archive_kind AND with its
        #       matching qpk-resolution-v5 digest) replays cleanly on cold --frozen install.
        live_lock_pb = open(os.path.join(consumer_t14, "quickpack.lock")).read()
        old_lock_lines = [
            ln for ln in live_lock_pb.splitlines()
            if not ln.lstrip().startswith(("archive_name:", "archive_kind:"))
        ]
        with open(os.path.join(consumer_t14, "quickpack.lock"), "w") as f:
            f.write("\n".join(old_lock_lines) + "\n")
        r_tamper = run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_cold_env, check=False)
        assert r_tamper.returncode != 0 and "resolution drift" in r_tamper.stderr, r_tamper.stderr

        def _compute_t14_v5_resolution(lock_text: str) -> str:
            lines = lock_text.splitlines()
            sec_key = next(ln.strip().rstrip(":").strip('"') for ln in lines if ln.startswith("  ") and not ln.startswith("    ") and ln.strip().endswith(":"))
            build_mode = next(ln.split(":", 1)[1].strip().strip('"') for ln in lines if ln.startswith("    build_mode:"))
            pkg_start = next(i for i, ln in enumerate(lines) if ln == "    packages:")
            pkg_block = "\n".join(ln[4:] for ln in lines[pkg_start:]) + "\n"
            project = (
                "schema: 1\n"
                "package:\n"
                "  name: consumer-t14\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "\n"
                "libs:\n"
                "  pkg-prebuilt:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-prebuilt\n"
                "    version: ^0.1.0\n"
            )
            recipes = hashlib.sha256(b"").digest()
            h = hashlib.sha256()
            for field in (
                b"qpk-resolution-v5",
                project.encode(),
                sec_key.encode(),
                build_mode.encode(),
                recipes,
                pkg_block.encode(),
            ):
                h.update(struct.pack("<Q", len(field)))
                h.update(field)
            return h.hexdigest()

        live_res = next(ln.split(":", 1)[1].strip().strip('"') for ln in live_lock_pb.splitlines() if ln.startswith("    resolution:"))
        got_live_res = _compute_t14_v5_resolution(live_lock_pb)
        assert got_live_res == live_res, f"helper mismatch: got={got_live_res} want={live_res}\n{live_lock_pb}"
        old_res = _compute_t14_v5_resolution("\n".join(old_lock_lines) + "\n")
        old_lock_valid = [
            f'    resolution: "{old_res}"' if ln.startswith("    resolution:") else ln
            for ln in old_lock_lines
        ]
        with open(os.path.join(consumer_t14, "quickpack.lock"), "w") as f:
            f.write("\n".join(old_lock_valid) + "\n")
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_cold_env)
        assert open(os.path.join(consumer_t14, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-prebuilt-archive"
        # Restore D3 prebuilt lock for downstream D3 cross-machine test.
        with open(os.path.join(consumer_t14, "quickpack.lock"), "w") as f:
            f.write(live_lock_pb)

        # 14f (#2077): nothing confirms a lock without a resolution. A plain install derives its entries from
        # the release again. A right lock comes out byte for byte, with the archive that the user chose; the
        # tag confirms the commit, so a wrong digest of the files is replaced; another archive is refused.
        def t14_install(text, check=True):
            with open(os.path.join(consumer_t14, "quickpack.lock"), "w") as f:
                f.write(text)
            r = run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_env, check=check)
            return r, open(os.path.join(consumer_t14, "quickpack.lock")).read()

        run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_env)
        live_lock_src = open(os.path.join(consumer_t14, "quickpack.lock")).read()
        assert "archive_kind: source" in live_lock_src, live_lock_src
        for right in (live_lock_pb, live_lock_src):
            unproven = re.sub(r"(?m)^    resolution: .*$", "    resolution: null", right)
            assert unproven != right
            r_same, got = t14_install(unproven)
            assert got == right, f"{r_same.stderr}\n{got}\n{right}"
            digest = re.search(r"(?m)^        prepared_sha256: .*:([0-9a-f]{64})", unproven)[1]
            r_digest, got = t14_install(unproven.replace(digest, "0" * 64))
            assert got == right and "has another digest than in quickpack.lock" in r_digest.stderr, r_digest.stderr
            # Letters: without quotes, YAML reads 64 zeros as a number.
            archive = unproven.replace(src_tar_sha, "a" * 64)
            assert archive != unproven
            r_archive, got = t14_install(archive, check=False)
            assert r_archive.returncode != 0 and "digest mismatch" in r_archive.stderr and got == archive, r_archive.stderr
        # Without the release, nothing can compare the archive, so the lock stays incomplete.
        t14_env["QPK_GITHUB_API_URL"] = "off"
        r_off, got = t14_install(unproven)
        t14_env["QPK_GITHUB_API_URL"] = c_env["QPK_GITHUB_API_URL"]
        assert "could not compare its archive" in r_off.stderr and "resolution: null" in got, f"{r_off.stderr}\n{got}"
        # A patch that is new since the lock changes the kind of the archive, whether the lock is confirmed or not.
        t14_yaml = os.path.join(consumer_t14, "quickpack.yaml")
        t14_text = open(t14_yaml).read()
        with open(os.path.join(consumer_t14, "fix.txt"), "w") as f:
            f.write("patched\n")
        patched = []
        for text in (live_lock_pb, re.sub(r"(?m)^    resolution: .*$", "    resolution: null", live_lock_pb)):
            with open(t14_yaml, "w") as f:
                f.write(t14_text)
            t14_install(live_lock_pb)
            with open(os.path.join(consumer_t14, "quickpack.lock"), "w") as f:
                f.write(text)
            with open(t14_yaml, "w") as f:
                f.write(t14_text + "    patches:\n      - replace: origin.txt\n        path: fix.txt\n")
            run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_t14, env=t14_env)
            patched.append(open(os.path.join(consumer_t14, "quickpack.lock")).read())
        assert patched[0] == patched[1] and "archive_kind: source" in patched[1], "\n".join(patched)
        with open(t14_yaml, "w") as f:
            f.write(t14_text)
        with open(os.path.join(consumer_t14, "quickpack.lock"), "w") as f:
            f.write(live_lock_pb)
        print("PASS T14: D3 platform-independent lock remembers --from-source vs prebuilt, refuses contradicting flags, and preserves old-lock compatibility")

        # ── T15 (#1641): publish --check negative matrix, zero-Zig empty-HOME install, signature & D2/D3 ──
        # T15a: publish --check --asset negative checks with specific stderr assertions.
        bad_meta_dir = os.path.join(work, "t15-neg")
        os.makedirs(bad_meta_dir, exist_ok=True)
        # 1. Missing min_os on macOS (or min_os on Linux) refused.
        bad_minos_meta = os.path.join(bad_meta_dir, "bad-minos.meta.json")
        with open(bad_minos_meta, "w") as f:
            if host_os == "macos":
                json.dump({"os": "macos", "arch": "arm64", "binaries": [{"path": "zig-out/bin/pkg-prebuilt-cli", "sha256": pb_bin_sha}]}, f)
            else:
                json.dump({"os": "linux", "arch": host_arch, "min_os": "6.0", "binaries": [{"path": "zig-out/bin/pkg-prebuilt-cli", "sha256": pb_bin_sha}]}, f)
        r_bad_mo = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", f"{pb_tar}={bad_minos_meta}"], cwd=repo_dir, env=base_env, check=False)
        assert r_bad_mo.returncode != 0, "expected publish --check to refuse invalid min_os"
        if host_os == "macos":
            assert "requires 'min_os'" in r_bad_mo.stderr, r_bad_mo.stderr
        else:
            assert "cannot set 'min_os'" in r_bad_mo.stderr, r_bad_mo.stderr

        # 2. Tampered binary SHA-256 refused.
        bad_sha_meta = os.path.join(bad_meta_dir, "bad-sha.meta.json")
        m_bad_sha = dict(pb_meta)
        m_bad_sha["binaries"] = [{"path": "zig-out/bin/pkg-prebuilt-cli", "sha256": "0" * 64}]
        with open(bad_sha_meta, "w") as f:
            json.dump(m_bad_sha, f)
        r_bad_sha = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", f"{pb_tar}={bad_sha_meta}"], cwd=repo_dir, env=base_env, check=False)
        assert r_bad_sha.returncode != 0 and "digest mismatch" in r_bad_sha.stderr, r_bad_sha.stderr

        # 3. Undeclared extra native binary inside tarball refused (`unexpected-native-binary`).
        sneaky_dir = os.path.join(bad_meta_dir, "sneaky")
        sneaky_stage = os.path.join(sneaky_dir, "stage")
        shutil.copytree(pb_stage, sneaky_stage)
        shutil.copyfile(os.path.join(sneaky_stage, "zig-out/bin/pkg-prebuilt-cli"), os.path.join(sneaky_stage, "zig-out/bin/sneaky"))
        sneaky_tar = os.path.join(sneaky_dir, f"pkg-prebuilt-0.1.0-{host_plat}.tar.gz")
        run_cmd(["tar", "-C", sneaky_stage, "-czf", sneaky_tar, "quickpack.yaml", "LICENSE", "origin.txt", "zig-out/bin/pkg-prebuilt-cli", "zig-out/bin/sneaky"])
        r_sneaky = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", f"{sneaky_tar}={pb_tar}.meta.json"], cwd=repo_dir, env=base_env, check=False)
        assert r_sneaky.returncode != 0 and "unexpected-native-binary" in r_sneaky.stderr, r_sneaky.stderr

        # 4. Overlapping prebuilt assets (valid filenames: wildcard gpu_families + apple10) refused.
        ov_dir = os.path.join(bad_meta_dir, "ov")
        os.makedirs(ov_dir, exist_ok=True)
        pb_tar_gpu = os.path.join(ov_dir, f"pkg-prebuilt-0.1.0-{host_plat}-apple10.tar.gz")
        shutil.copyfile(pb_tar, pb_tar_gpu)
        ov_meta = dict(pb_meta)
        ov_meta["gpu_families"] = ["apple10"]
        ov_meta_path = os.path.join(ov_dir, "ov.meta.json")
        with open(ov_meta_path, "w") as f:
            json.dump(ov_meta, f)
        r_ov = run_cmd([
            qpk, "publish", "--check", "--package", "pkg-prebuilt",
            "--asset", f"{pb_tar}={pb_tar}.meta.json",
            "--asset", f"{pb_tar_gpu}={ov_meta_path}",
        ], cwd=repo_dir, env=base_env, check=False)
        assert r_ov.returncode != 0 and "overlapping prebuilt assets" in r_ov.stderr, r_ov.stderr

        # 4b. On macOS, Mach-O minos > claimed min_os refused by publish --check.
        if host_os == "macos":
            hi_dir = os.path.join(bad_meta_dir, "himinos")
            hi_stage = os.path.join(hi_dir, "stage")
            shutil.copytree(pb_stage, hi_stage)
            hi_bin_sha = compile_tiny_host_bin(os.path.join(hi_stage, "zig-out/bin/pkg-prebuilt-cli"), min_macos="15.2")
            hi_tar = os.path.join(hi_dir, f"pkg-prebuilt-0.1.0-{host_plat}.tar.gz")
            run_cmd(["tar", "-C", hi_stage, "-czf", hi_tar, "quickpack.yaml", "LICENSE", "origin.txt", "zig-out/bin/pkg-prebuilt-cli"])
            hi_meta = dict(pb_meta)
            hi_meta["min_os"] = "15.0"
            hi_meta["binaries"] = [{"path": "zig-out/bin/pkg-prebuilt-cli", "sha256": hi_bin_sha}]
            hi_meta_path = os.path.join(hi_dir, "hi-minos.meta.json")
            with open(hi_meta_path, "w") as f:
                json.dump(hi_meta, f)
            r_hi = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", f"{hi_tar}={hi_meta_path}"], cwd=repo_dir, env=base_env, check=False)
            assert r_hi.returncode != 0 and "failed Mach-O/ELF inspection" in r_hi.stderr, r_hi.stderr

        # 4c. Setuid (mode 04755), symlink, and `..` traversal tarballs refused by single-owner archive validator.
        def _make_bad_tar(out_path: str, kind_case: str):
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with tarfile.open(out_path, "w:gz") as tf:
                for rel in ("quickpack.yaml", "LICENSE", "origin.txt", "zig-out/bin/pkg-prebuilt-cli"):
                    full = os.path.join(pb_stage, rel)
                    ti = tf.gettarinfo(full, arcname=rel)
                    if kind_case == "setuid" and rel == "zig-out/bin/pkg-prebuilt-cli":
                        ti.mode = 0o4755
                    with open(full, "rb") as fh:
                        tf.addfile(ti, fh)
                if kind_case == "symlink":
                    li = tarfile.TarInfo("evil-link")
                    li.type = tarfile.SYMTYPE
                    li.linkname = "LICENSE"
                    tf.addfile(li)
                elif kind_case == "traversal":
                    ti = tarfile.TarInfo("../escape.txt")
                    ti.size = 3
                    import io as pyio
                    tf.addfile(ti, pyio.BytesIO(b"bad"))

        for bad_case in ("setuid", "symlink", "traversal"):
            bt_dir = os.path.join(bad_meta_dir, f"bad-{bad_case}")
            bt_tar = os.path.join(bt_dir, f"pkg-prebuilt-0.1.0-{host_plat}.tar.gz")
            _make_bad_tar(bt_tar, bad_case)
            r_bt = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", f"{bt_tar}={pb_tar}.meta.json"], cwd=repo_dir, env=base_env, check=False)
            assert r_bt.returncode != 0 and "rejected by archive validator" in r_bt.stderr, f"{bad_case}: {r_bt.stderr}"

        # 4d. Filename mismatch vs metadata (including gpu_families), archive manifest version/kind
        #     mismatch, unexpected abi, unchecked .tgz, and rogue non-qpk- bin/qpk tarball refused.
        other_plat = "linux-x86_64" if host_os == "macos" else "darwin-arm64"
        bad_fname_tar = os.path.join(bad_meta_dir, f"pkg-prebuilt-0.1.0-{other_plat}.tar.gz")
        shutil.copyfile(pb_tar, bad_fname_tar)
        r_bfn = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", f"{bad_fname_tar}={pb_tar}.meta.json"], cwd=repo_dir, env=base_env, check=False)
        assert r_bfn.returncode != 0 and "does not match expected" in r_bfn.stderr, r_bfn.stderr

        # gpu_families mismatch: filename carries -metal-apple10 while receipt declares apple9 (or no families).
        bad_gpu_meta = os.path.join(bad_meta_dir, "bad-gpu.meta.json")
        m_bad_gpu = dict(pb_meta)
        m_bad_gpu["backend"] = "metal"
        m_bad_gpu["gpu_families"] = ["apple9"]
        with open(bad_gpu_meta, "w") as f:
            json.dump(m_bad_gpu, f)
        bad_gpu_tar = os.path.join(bad_meta_dir, f"pkg-prebuilt-0.1.0-{host_plat}-metal-apple10.tar.gz")
        shutil.copyfile(pb_tar, bad_gpu_tar)
        r_bgpu = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", f"{bad_gpu_tar}={bad_gpu_meta}"], cwd=repo_dir, env=base_env, check=False)
        assert r_bgpu.returncode != 0 and "does not match expected" in r_bgpu.stderr, r_bgpu.stderr

        bad_ver_dir = os.path.join(bad_meta_dir, "badver")
        bad_ver_stage = os.path.join(bad_ver_dir, "stage")
        shutil.copytree(pb_stage, bad_ver_stage)
        with open(os.path.join(bad_ver_stage, "quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-prebuilt\n  version: 9.9.9\n  license: Apache-2.0\nbin:\n  pkg-prebuilt-cli: zig-out/bin/pkg-prebuilt-cli\n")
        bad_ver_tar = os.path.join(bad_ver_dir, f"pkg-prebuilt-0.1.0-{host_plat}.tar.gz")
        run_cmd(["tar", "-C", bad_ver_stage, "-czf", bad_ver_tar, "quickpack.yaml", "LICENSE", "origin.txt", "zig-out/bin/pkg-prebuilt-cli"])
        r_bv = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", f"{bad_ver_tar}={pb_tar}.meta.json"], cwd=repo_dir, env=base_env, check=False)
        assert r_bv.returncode != 0 and "manifest package.version" in r_bv.stderr, r_bv.stderr

        bad_kind_dir = os.path.join(bad_meta_dir, "badkind")
        bad_kind_stage = os.path.join(bad_kind_dir, "stage")
        shutil.copytree(pb_stage, bad_kind_stage)
        with open(os.path.join(bad_kind_stage, "quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-prebuilt\n  version: 0.1.0\n  kind: model\n  license: Apache-2.0\nbin:\n  pkg-prebuilt-cli: zig-out/bin/pkg-prebuilt-cli\n")
        bad_kind_tar = os.path.join(bad_kind_dir, f"pkg-prebuilt-0.1.0-{host_plat}.tar.gz")
        run_cmd(["tar", "-C", bad_kind_stage, "-czf", bad_kind_tar, "quickpack.yaml", "LICENSE", "origin.txt", "zig-out/bin/pkg-prebuilt-cli"])
        r_bk = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", f"{bad_kind_tar}={pb_tar}.meta.json"], cwd=repo_dir, env=base_env, check=False)
        assert r_bk.returncode != 0 and "manifest package.kind" in r_bk.stderr, r_bk.stderr

        bad_abi_meta = os.path.join(bad_meta_dir, "bad-abi.meta.json")
        m_bad_abi = dict(pb_meta)
        m_bad_abi["abi"] = {"backend_abi": 8}
        with open(bad_abi_meta, "w") as f:
            json.dump(m_bad_abi, f)
        r_babi = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", f"{pb_tar}={bad_abi_meta}"], cwd=repo_dir, env=base_env, check=False)
        assert r_babi.returncode != 0 and "without backend/model package.kind must omit 'abi'" in r_babi.stderr, r_babi.stderr

        bad_tgz = os.path.join(bad_meta_dir, "rogue.tgz")
        with open(bad_tgz, "wb") as f:
            f.write(b"not-an-allowlisted-auxiliary")
        r_tgz = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", bad_tgz], cwd=repo_dir, env=base_env, check=False)
        assert r_tgz.returncode != 0 and "unsupported extra asset" in r_tgz.stderr, r_tgz.stderr

        # Rogue tarball containing bin/qpk without a qpk- prefix (and on a non-qpk package) must NOT bypass receipt validation.
        rogue_aux_stage = os.path.join(bad_meta_dir, "rogue-aux-stage")
        os.makedirs(os.path.join(rogue_aux_stage, "bin"), exist_ok=True)
        with open(os.path.join(rogue_aux_stage, "bin/qpk"), "wb") as f:
            f.write(b"fake-qpk")
        rogue_aux_tar = os.path.join(bad_meta_dir, "rogue-0.1.0.tar.gz")
        run_cmd(["tar", "-C", rogue_aux_stage, "-czf", rogue_aux_tar, "bin/qpk"])
        r_raux = run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", rogue_aux_tar], cwd=repo_dir, env=base_env, check=False)
        assert r_raux.returncode != 0 and "requires a build receipt" in r_raux.stderr, r_raux.stderr

        # 5. Valid publish --check --asset passes cleanly.
        run_cmd([qpk, "publish", "--check", "--package", "pkg-prebuilt", "--asset", pb_tar], cwd=repo_dir, env=base_env)

        # T15b: Zero-Zig empty-$HOME install of a package with `scripts: build: zig build ...`
        #       succeeds via signed prebuilt without Zig on PATH and without --allow-builds!
        os.makedirs(os.path.join(repo_dir, "packages/pkg-zerozig"), exist_ok=True)
        with open(os.path.join(repo_dir, "packages/pkg-zerozig/quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: pkg-zerozig\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "bin:\n"
                "  pkg-zerozig: zig-out/bin/pkg-zerozig\n"
                "scripts:\n"
                "  build: zig build -Doptimize=ReleaseFast\n"
            )
        with open(os.path.join(repo_dir, "packages/pkg-zerozig/LICENSE"), "w") as f:
            f.write("Apache License, Version 2.0\n")
        with open(os.path.join(repo_dir, "packages/pkg-zerozig/build.zig"), "w") as f:
            f.write("const std = @import(\"std\");\npub fn build(_: *std.Build) void {}\n")
        with open(os.path.join(repo_dir, "packages/pkg-zerozig/src.txt"), "w") as f:
            f.write("source-needs-zig\n")
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-zerozig 0.1.0"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)

        zz_stage = os.path.join(work, "t15-zerozig-stage")
        os.makedirs(zz_stage)
        shutil.copyfile(os.path.join(repo_dir, "packages/pkg-zerozig/quickpack.yaml"), os.path.join(zz_stage, "quickpack.yaml"))
        shutil.copyfile(os.path.join(repo_dir, "packages/pkg-zerozig/LICENSE"), os.path.join(zz_stage, "LICENSE"))
        zz_bin_sha = compile_tiny_host_bin(os.path.join(zz_stage, "zig-out/bin/pkg-zerozig"))
        zz_tar = os.path.join(work, f"pkg-zerozig-0.1.0-{host_plat}.tar.gz")
        run_cmd(["tar", "-C", zz_stage, "-czf", zz_tar, "quickpack.yaml", "LICENSE", "zig-out/bin/pkg-zerozig"])
        zz_meta = {
            "schema": 1,
            "kind": "prebuilt",
            "os": host_os,
            "arch": host_arch,
            "binaries": [{"path": "zig-out/bin/pkg-zerozig", "sha256": zz_bin_sha}],
        }
        if host_os == "macos":
            zz_meta["min_os"] = "15.0"
        with open(zz_tar + ".meta.json", "w") as f:
            json.dump(zz_meta, f)

        # Publish pkg-zerozig using configured SSH signing (no manual --sign-key / release.pub).
        run_cmd([
            qpk, "publish", "--apply", "--yes", "--package", "pkg-zerozig",
            "--asset", zz_tar,
        ], cwd=repo_dir, env=base_env)

        # Build a clean PATH containing git/curl/tar/openssl/ssh-keygen/sh but NO zig anywhere.
        nozig_bin = os.path.join(work, "t15-nozig-bin")
        os.makedirs(nozig_bin, exist_ok=True)
        for tool_name in ("git", "curl", "tar", "gzip", "openssl", "ssh-keygen", "cp", "sh"):
            tp = shutil.which(tool_name)
            if tp:
                os.symlink(tp, os.path.join(nozig_bin, tool_name))
        empty_home = os.path.join(work, "t15-empty-home")
        os.makedirs(empty_home, exist_ok=True)
        consumer_zz = os.path.join(work, "consumer-t15-zz")
        os.makedirs(consumer_zz, exist_ok=True)
        with open(os.path.join(consumer_zz, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: consumer-zz\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "libs:\n"
                "  pkg-zerozig:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-zerozig\n"
                "    version: \"^0.1.0\"\n"
            )
        zz_home = os.path.join(work, "t15-zz-home")
        os.makedirs(zz_home, exist_ok=True)
        zz_env = c_env.copy()
        zz_env["HOME"] = zz_home
        zz_env.pop("XDG_CONFIG_HOME", None)
        zz_env["QUICKPACK_HOME"] = os.path.join(zz_home, ".quickpack")
        zz_env["PATH"] = nozig_bin
        run_cmd([qpk, "trust", "add", "demo", ssh_sign_pub], env=zz_env)
        r_zz_lock = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_zz, env=zz_env)
        assert "pkg-zerozig: ready-built for " in r_zz_lock.stderr, r_zz_lock.stderr
        r_zz = run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=consumer_zz, env=zz_env)
        assert "pkg-zerozig: ready-built for " in r_zz.stderr, r_zz.stderr
        assert os.path.isfile(os.path.join(consumer_zz, ".quickpack/libs/pkg-zerozig/zig-out/bin/pkg-zerozig"))
        run_cmd([os.path.join(consumer_zz, ".quickpack/libs/pkg-zerozig/zig-out/bin/pkg-zerozig")])
        run_cmd([qpk, "verify", "--endpoint", "cpu"], cwd=consumer_zz, env=zz_env)

        # T15c: Unknown third-party publisher without TTY falls back to source (including D3 --frozen
        # replay on fresh HOME!), while --trust-publisher <owner>=<fp> accepts ready-built without
        # mutating allowed_signers (and mismatches fail closed).
        consumer_d2 = os.path.join(work, "consumer-t15-d2")
        os.makedirs(consumer_d2, exist_ok=True)
        shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_d2, "quickpack.yaml"))
        d2_env = c_env.copy()
        d2_env["HOME"] = empty_home
        d2_env.pop("XDG_CONFIG_HOME", None)
        d2_env["QUICKPACK_HOME"] = os.path.join(work, "t15-d2-qpk-home")
        r_d2 = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_d2, env=d2_env)
        assert "third-party ready-built package has no trusted publisher key" in r_d2.stderr, r_d2.stderr
        assert ssh_sign_fp in r_d2.stderr, r_d2.stderr
        run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=consumer_d2, env=d2_env)
        assert open(os.path.join(consumer_d2, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-source-archive"
        # D3 --frozen replay from Device A's lock on fresh HOME (no TTY) must fall back to locked source!
        consumer_d2_frozen = os.path.join(work, "consumer-t15-d2-frozen")
        os.makedirs(consumer_d2_frozen, exist_ok=True)
        shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_d2_frozen, "quickpack.yaml"))
        shutil.copyfile(os.path.join(consumer_t14, "quickpack.lock"), os.path.join(consumer_d2_frozen, "quickpack.lock"))
        d2_frozen_env = d2_env.copy()
        d2_frozen_env["QUICKPACK_HOME"] = os.path.join(work, "t15-d2-frozen-qpk-home")
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=consumer_d2_frozen, env=d2_frozen_env)
        assert open(os.path.join(consumer_d2_frozen, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-source-archive"
        assert not os.path.exists(os.path.join(empty_home, ".config/qpk/allowed_signers"))
        # Scriptable --trust-publisher match -> locks and installs ready-built without writing allowed_signers.
        consumer_tp_flag = os.path.join(work, "consumer-t15-tp-flag")
        os.makedirs(consumer_tp_flag, exist_ok=True)
        shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_tp_flag, "quickpack.yaml"))
        tp_flag_env = d2_env.copy()
        tp_flag_env["QUICKPACK_HOME"] = os.path.join(work, "t15-tp-flag-qpk-home")
        r_tp_lock = run_cmd([qpk, "lock", "--endpoint", "cpu", "--trust-publisher", f"demo={ssh_sign_fp}"], cwd=consumer_tp_flag, env=tp_flag_env)
        assert "ready-built for " in r_tp_lock.stderr, r_tp_lock.stderr
        r_tp_flag = run_cmd([qpk, "install", "--endpoint", "cpu", "--trust-publisher", f"demo={ssh_sign_fp}"], cwd=consumer_tp_flag, env=tp_flag_env)
        assert "ready-built for " in r_tp_flag.stderr, r_tp_flag.stderr
        assert open(os.path.join(consumer_tp_flag, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-prebuilt-archive"
        assert not os.path.exists(os.path.join(empty_home, ".config/qpk/allowed_signers"))
        # Scriptable --trust-publisher mismatch -> fails closed!
        r_tp_bad = run_cmd([qpk, "lock", "--endpoint", "cpu", "--trust-publisher", f"demo={ssh_other_fp}"], cwd=consumer_tp_flag, env=tp_flag_env, check=False)
        assert r_tp_bad.returncode != 0 and ssh_sign_fp in r_tp_bad.stderr and ssh_other_fp in r_tp_bad.stderr, r_tp_bad.stderr
        # Repeatable --trust-publisher for the same owner during key rotation (#1867 item 4):
        # passing old + new fingerprint accepts the release signed by the second key.
        r_tp_rot = run_cmd(
            [
                qpk, "lock", "--endpoint", "cpu",
                "--trust-publisher", f"demo={ssh_other_fp}",
                "--trust-publisher", f"demo={ssh_sign_fp}",
            ],
            cwd=consumer_tp_flag,
            env=tp_flag_env,
        )
        assert "ready-built for " in r_tp_rot.stderr, r_tp_rot.stderr

        # `qpk add --trust-publisher` (Blocking 3): first-contact `add` accepts `--trust-publisher`
        # and installs ready-built without writing `allowed_signers`.
        consumer_tp_add = os.path.join(work, "consumer-t15-tp-add")
        os.makedirs(consumer_tp_add, exist_ok=True)
        with open(os.path.join(consumer_tp_add, "quickpack.yaml"), "w") as f:
            f.write("package:\n  name: consumer-t15-tp-add\n  version: 0.1.0\n  license: Apache-2.0\n")
        tp_add_env = d2_env.copy()
        tp_add_env["QUICKPACK_HOME"] = os.path.join(work, "t15-tp-add-qpk-home")
        r_tp_add = run_cmd([
            qpk, "add", "--endpoint", "cpu", "--kind", "lib", "--name", "pkg-prebuilt",
            "--version", "^0.1.0", "--subdir", "packages/pkg-prebuilt",
            "--trust-publisher", f"demo={ssh_sign_fp}",
            "github:demo/monorepo",
        ], cwd=consumer_tp_add, env=tp_add_env)
        assert "ready-built for " in r_tp_add.stderr, r_tp_add.stderr
        assert open(os.path.join(consumer_tp_add, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-prebuilt-archive"
        assert not os.path.exists(os.path.join(empty_home, ".config/qpk/allowed_signers"))

        # T32: `qpk add` without --kind looks up the kind first. It says once, and rightly, what it takes for this machine.
        def add_alone(case: str, spec: str, env: dict[str, str]) -> tuple[str, str]:
            project = os.path.join(work, f"consumer-t32-{case}")
            os.makedirs(project)
            Path(project, "quickpack.yaml").write_text("package:\n  name: t32\n  version: 0.1.0\n  license: Apache-2.0\n")
            r = run_cmd([qpk, "add", "--endpoint", "cpu", spec], cwd=project,
                        env=env | {"QUICKPACK_HOME": os.path.join(work, f"t32-{case}-qpk-home")})
            return project, r.stderr

        # A ready-built model has ABI numbers that packages of other kinds, except backends, must not have.
        model_dir = os.path.join(repo_dir, "packages/pkg-model")
        os.makedirs(model_dir)
        Path(model_dir, "quickpack.yaml").write_text(
            "package:\n  name: pkg-model\n  version: 0.1.0\n  kind: model\n  license: Apache-2.0\n"
            "bin:\n  pkg-model-cli: zig-out/bin/pkg-model-cli\n")
        Path(model_dir, "LICENSE").write_text("Apache License, Version 2.0\n")
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-model 0.1.0"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
        model_stage = os.path.join(work, "t32-stage")
        os.makedirs(model_stage)
        for name in ("quickpack.yaml", "LICENSE"):
            shutil.copyfile(os.path.join(model_dir, name), os.path.join(model_stage, name))
        model_sha = compile_tiny_host_bin(os.path.join(model_stage, "zig-out/bin/pkg-model-cli"))
        model_tar = os.path.join(work, f"pkg-model-0.1.0-{host_plat}.tar.gz")
        run_cmd(["tar", "-C", model_stage, "-czf", model_tar, "quickpack.yaml", "LICENSE", "zig-out/bin/pkg-model-cli"])
        Path(model_tar + ".meta.json").write_text(json.dumps(pb_meta | {
            "binaries": [{"path": "zig-out/bin/pkg-model-cli", "sha256": model_sha}],
            "abi": {"engine_abi": 2, "model_abi": 3},
        }))
        run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-model", "--asset", model_tar], cwd=repo_dir, env=base_env)

        # This one declares no kind, so it stays a kernel, the first guess of qpk for `github:`.
        no_kind = "github:demo/monorepo//packages/pkg-prebuilt@^0.1.0"
        for case, spec, folder in (("model", "github:demo/monorepo//packages/pkg-model@^0.1.0", "models/pkg-model"),
                                   ("no-kind", no_kind, "kernels/pkg-prebuilt")):
            project, said = add_alone(case, spec, t14_env)
            assert said.count("ready-built for ") == 1 and "using the source archive" not in said, f"{case}:\n{said}"
            assert os.path.isdir(os.path.join(project, ".quickpack", folder, "zig-out/bin")), said
        _, said = add_alone("unknown-publisher", no_kind, d2_env)
        assert said.count("third-party ready-built package has no trusted publisher key") == 1 and "ready-built for " not in said, said
        print("PASS T32: qpk add says once what it takes for this machine, also for a model")

        # T15d: Known publisher tampered sig AND wrong-key sig BOTH fail closed for BOTH
        # ready-built AND `--from-source` (naming both fingerprints and `qpk trust remove`).
        consumer_bad_sig = os.path.join(work, "consumer-t15-badsig")
        os.makedirs(consumer_bad_sig, exist_ok=True)
        shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_bad_sig, "quickpack.yaml"))
        badsig_env = t14_env.copy()
        badsig_env["QUICKPACK_HOME"] = os.path.join(work, "t15-badsig-qpk-home")
        sig_file = state.releases["pkg-prebuilt-v0.1.0"]["assets"]["SHA256SUMS.sig"]
        sums_file = state.releases["pkg-prebuilt-v0.1.0"]["assets"]["SHA256SUMS"]
        orig_sig = open(sig_file, "rb").read()
        try:
            with open(sig_file, "wb") as f:
                f.write(b"-----BEGIN SSH SIGNATURE-----\nCORRUPT\n-----END SSH SIGNATURE-----\n")
            r_bs = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_bad_sig, env=badsig_env, check=False)
            assert r_bs.returncode != 0, "expected tampered SHA256SUMS.sig to fail closed"
            assert "SHA256SUMS.sig verification failed" in r_bs.stderr and "qpk trust add demo" in r_bs.stderr and "qpk trust remove demo --fingerprint" in r_bs.stderr, r_bs.stderr
            # `--from-source` MUST NOT bypass signature check for a known publisher!
            r_bs_src = run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=consumer_bad_sig, env=badsig_env, check=False)
            assert r_bs_src.returncode != 0, "expected tampered SHA256SUMS.sig to fail closed even with --from-source"
            assert "SHA256SUMS.sig verification failed" in r_bs_src.stderr, r_bs_src.stderr

            # Sign SHA256SUMS with a different SSH key -> must fail closed naming BOTH fingerprints (prebuilt & --from-source)!
            if os.path.exists(sig_file):
                os.remove(sig_file)
            run_cmd(["ssh-keygen", "-Y", "sign", "-f", ssh_other_priv, "-n", "qpk-release", sums_file])
            r_wrong_k = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_bad_sig, env=badsig_env, check=False)
            assert r_wrong_k.returncode != 0, "expected wrong SSH key for known publisher to fail closed"
            assert ssh_other_fp in r_wrong_k.stderr and ssh_sign_fp in r_wrong_k.stderr, r_wrong_k.stderr
            assert "qpk trust add demo" in r_wrong_k.stderr and "qpk trust remove demo --fingerprint" in r_wrong_k.stderr, r_wrong_k.stderr
            r_wrong_k_src = run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=consumer_bad_sig, env=badsig_env, check=False)
            assert r_wrong_k_src.returncode != 0, "expected wrong SSH key for known publisher to fail closed even with --from-source"
            assert ssh_other_fp in r_wrong_k_src.stderr and ssh_sign_fp in r_wrong_k_src.stderr, r_wrong_k_src.stderr

            # Unknown publisher + MATCHING `--trust-publisher demo=<ssh_sign_fp>` + real `release.pub`
            # (ssh_sign_pub) + `SHA256SUMS.sig` signed by DIFFERENT key (`ssh_other_priv`):
            # MUST fail closed (proves signature is verified against `release.pub` BEFORE trusting `--trust-publisher`!).
            consumer_tp_forged = os.path.join(work, "consumer-t15-tp-forged")
            os.makedirs(consumer_tp_forged, exist_ok=True)
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_tp_forged, "quickpack.yaml"))
            tp_forged_env = d2_env.copy()
            tp_forged_env["QUICKPACK_HOME"] = os.path.join(work, "t15-tp-forged-qpk-home")
            r_tp_forged = run_cmd(
                [qpk, "lock", "--endpoint", "cpu", "--trust-publisher", f"demo={ssh_sign_fp}"],
                cwd=consumer_tp_forged,
                env=tp_forged_env,
                check=False,
            )
            assert r_tp_forged.returncode != 0, "matching --trust-publisher MUST refuse SHA256SUMS.sig signed by another key"
            assert "SHA256SUMS.sig does not match release.pub" in r_tp_forged.stderr, r_tp_forged.stderr
        finally:
            with open(sig_file, "wb") as f:
                f.write(orig_sig)

        # T15e: Ambiguous release.json (2 matching prebuilts, validly signed) fails closed naming both assets.
        consumer_amb = os.path.join(work, "consumer-t15-amb")
        os.makedirs(consumer_amb, exist_ok=True)
        shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_amb, "quickpack.yaml"))
        amb_env = t14_env.copy()
        amb_env["QUICKPACK_HOME"] = os.path.join(work, "t15-amb-qpk-home")
        rel_json_file = state.releases["pkg-prebuilt-v0.1.0"]["assets"]["release.json"]
        orig_rel_json = open(rel_json_file, "rb").read()
        orig_sums = open(sums_file, "rb").read()

        def resign_release_json(obj):
            raw = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
            with open(rel_json_file, "wb") as f:
                f.write(raw)
            new_rj_sha = hashlib.sha256(raw).hexdigest()
            new_lines = []
            for ln in orig_sums.decode("utf-8").splitlines():
                if ln.endswith("  release.json"):
                    new_lines.append(f"{new_rj_sha}  release.json")
                else:
                    new_lines.append(ln)
            with open(sums_file, "wb") as f:
                f.write(("\n".join(new_lines) + "\n").encode("utf-8"))
            if os.path.exists(sig_file):
                os.remove(sig_file)
            run_cmd(["ssh-keygen", "-Y", "sign", "-f", ssh_sign_priv, "-n", "qpk-release", sums_file])

        try:
            rel_obj = json.loads(orig_rel_json.decode("utf-8"))
            pb_entries = [a for a in rel_obj["assets"] if a.get("kind") == "prebuilt"]
            assert len(pb_entries) == 1, rel_obj

            # An incomplete release names its tag, repository and file, for a new lock and for a frozen replay (#2090).
            pb_name = pb_entries[0]["name"]
            pb_assets = state.releases["pkg-prebuilt-v0.1.0"]["assets"]
            release_of = f"release 'pkg-prebuilt-v0.1.0' of '{state.repo_slug}'"

            def sign_sums(lines):
                with open(sums_file, "wb") as f:
                    f.write(("\n".join(lines) + "\n").encode("utf-8"))
                if os.path.exists(sig_file):
                    os.remove(sig_file)
                run_cmd(["ssh-keygen", "-Y", "sign", "-f", ssh_sign_priv, "-n", "qpk-release", sums_file])

            def refused_release(case, lock, want):
                project = os.path.join(work, f"consumer-incomplete-{case}")
                os.makedirs(project)
                shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(project, "quickpack.yaml"))
                if lock:
                    shutil.copyfile(os.path.join(consumer_t14, "quickpack.lock"), os.path.join(project, "quickpack.lock"))
                env = t14_env | {"QUICKPACK_HOME": os.path.join(work, f"incomplete-{case}-home")}
                step = ["install", "--frozen"] if lock else ["lock"]
                r = run_cmd([qpk, *step, "--endpoint", "cpu"], cwd=project, env=env, check=False)
                assert r.returncode != 0 and want in r.stderr, f"{case}: expected {want!r} in:\n{r.stderr}"

            sums_lines = orig_sums.decode("utf-8").splitlines()
            sign_sums([ln for ln in sums_lines if not ln.endswith(f"  {pb_name}")])
            for lock in (False, True):
                refused_release(f"unlisted-{lock}", lock, f"{release_of} is incomplete: SHA256SUMS does not list '{pb_name}'")
            sign_sums([f"{'0' * 64}  {pb_name}" if ln.endswith(f"  {pb_name}") else ln for ln in sums_lines])
            for lock in (False, True):
                refused_release(f"digest-{lock}", lock, f"{release_of} is inconsistent: SHA256SUMS has a different digest for '{pb_name}'")
            sign_sums(sums_lines)
            for name, lock in ((pb_name, False), ("SHA256SUMS", True)):
                kept_asset = pb_assets.pop(name)
                try:
                    refused_release(f"missing-{lock}", lock, f"{release_of} is incomplete: '{name}' is not uploaded")
                finally:
                    pb_assets[name] = kept_asset

            # A new lock does not use a release without SHA256SUMS, and says so.
            project = os.path.join(work, "consumer-incomplete-no-sums")
            os.makedirs(project)
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(project, "quickpack.yaml"))
            kept_asset = pb_assets.pop("SHA256SUMS")
            try:
                r_no_sums = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=project,
                                    env=t14_env | {"QUICKPACK_HOME": os.path.join(work, "incomplete-no-sums-home")}, check=False)
            finally:
                pb_assets["SHA256SUMS"] = kept_asset
            want = f"{release_of} is incomplete: 'SHA256SUMS' is not uploaded, so qpk does not use this release"
            assert want in r_no_sums.stderr, r_no_sums.stderr
            print("PASS T15 (#2090): an incomplete release names its tag, repository and file")

            dup_entry = dict(pb_entries[0])
            dup_entry["name"] = "pkg-prebuilt-0.1.0-dup-match.tar.gz"
            rel_obj["assets"].append(dup_entry)
            resign_release_json(rel_obj)
            r_amb = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_amb, env=amb_env, check=False)
            assert r_amb.returncode != 0, "expected ambiguous prebuilts to fail closed"
            assert pb_entries[0]["name"] in r_amb.stderr and dup_entry["name"] in r_amb.stderr, r_amb.stderr

            # T15f: No matching prebuilt (different os, validly signed) prints one-line fallback note and builds/extracts source.
            other_os = "linux" if host_os == "macos" else "macos"
            rel_obj2 = json.loads(orig_rel_json.decode("utf-8"))
            for a in rel_obj2["assets"]:
                if a.get("kind") == "prebuilt":
                    a["os"] = other_os
                    if other_os == "linux":
                        a.pop("min_os", None)
                    else:
                        a["min_os"] = "15.0"
            resign_release_json(rel_obj2)
            consumer_nomatch = os.path.join(work, "consumer-t15-nomatch")
            os.makedirs(consumer_nomatch, exist_ok=True)
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_nomatch, "quickpack.yaml"))
            nm_env = t14_env.copy()
            nm_env["QUICKPACK_HOME"] = os.path.join(work, "t15-nomatch-qpk-home")
            r_nm = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_nomatch, env=nm_env)
            assert "no ready-built package for this machine: using the source archive" in r_nm.stderr, r_nm.stderr
            _, said = add_alone("no-match", no_kind, t14_env)
            assert said.count("no ready-built package for this machine: using the source archive") == 1 and "ready-built for " not in said, said
            # Cross-machine lock identity (D3): Device C's lock (no matching prebuilt) MUST be
            # byte-identical to Device A's lock (prebuilt selected), including `archive_kind: prebuilt`
            # and `resolution:` digest, and BOTH must refuse `--from-source` identically!
            lock_device_a = open(os.path.join(consumer_t14, "quickpack.lock")).read()
            lock_device_c = open(os.path.join(consumer_nomatch, "quickpack.lock")).read()
            assert lock_device_c == lock_device_a, f"Device A vs Device C lockfiles diverged:\n--- A ---\n{lock_device_a}\n--- C ---\n{lock_device_c}"
            r_c_fs = run_cmd([qpk, "install", "--from-source", "--endpoint", "cpu"], cwd=consumer_nomatch, env=nm_env, check=False)
            assert r_c_fs.returncode != 0 and "--from-source contradicts locked archive" in r_c_fs.stderr, r_c_fs.stderr
            run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=consumer_nomatch, env=nm_env)
            assert open(os.path.join(consumer_nomatch, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-source-archive"

            # T15g (D3 cross-machine --frozen replay): using the EXACT SAME unmodified quickpack.lock
            # locked on Device A (which took Prebuilt A), Device C (no matching prebuilt) replays
            # `qpk install --frozen` cleanly via source fallback AND Device B (different matching
            # Prebuilt B) replays `qpk install --frozen` cleanly taking Prebuilt B!
            consumer_d3_c = os.path.join(work, "consumer-t15-d3-device-c")
            os.makedirs(consumer_d3_c, exist_ok=True)
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_d3_c, "quickpack.yaml"))
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.lock"), os.path.join(consumer_d3_c, "quickpack.lock"))
            d3_c_env = t14_env.copy()
            d3_c_env["QUICKPACK_HOME"] = os.path.join(work, "t15-d3-c-home")
            r_d3c = run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=consumer_d3_c, env=d3_c_env)
            assert "no ready-built package for this machine: using the source archive" in r_d3c.stderr, r_d3c.stderr
            assert open(os.path.join(consumer_d3_c, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-source-archive"
            run_cmd([qpk, "verify", "--endpoint", "cpu"], cwd=consumer_d3_c, env=d3_c_env)

            # T15h (patches on a prebuilt-capable github dep): locking on Device A (with matching
            # prebuilt restored) MUST force source, write identical lock to Device C (no prebuilt),
            # and replay cleanly with `--frozen` on Device C with the patch applied to source!
            with open(rel_json_file, "wb") as f:
                f.write(orig_rel_json)
            with open(sums_file, "wb") as f:
                f.write(orig_sums)
            with open(sig_file, "wb") as f:
                f.write(orig_sig)
            patch_a = os.path.join(work, "consumer-t15-patch-a")
            os.makedirs(os.path.join(patch_a, "patches"), exist_ok=True)
            with open(os.path.join(patch_a, "patches/origin.patch"), "w") as f:
                f.write(
                    "--- a/origin.txt\n"
                    "+++ b/origin.txt\n"
                    "@@ -1 +1 @@\n"
                    "-from-source-archive\n"
                    "+from-patched-source\n"
                )
            with open(os.path.join(patch_a, "quickpack.yaml"), "w") as f:
                f.write(
                    "package:\n"
                    "  name: consumer-patch\n"
                    "  version: 0.1.0\n"
                    "  license: Apache-2.0\n"
                    "libs:\n"
                    "  pkg-prebuilt:\n"
                    "    source: github\n"
                    "    repo: demo/monorepo\n"
                    "    subdir: packages/pkg-prebuilt\n"
                    "    version: \"^0.1.0\"\n"
                    "    patches:\n"
                    "      - patches/origin.patch\n"
                )
            pa_env = t14_env.copy()
            pa_env["QUICKPACK_HOME"] = os.path.join(work, "t15-patch-a-home")
            run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=patch_a, env=pa_env)
            lock_patch_a = open(os.path.join(patch_a, "quickpack.lock")).read()
            assert "archive_kind: source" in lock_patch_a, lock_patch_a
            run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=patch_a, env=pa_env)
            assert open(os.path.join(patch_a, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-patched-source"

            # A patch that comes after the lock keeps the release: the lock names the same archive as a
            # lock written with the patch. Without the patch, it names the first archive again.
            late = os.path.join(work, "consumer-t15-patch-late")
            os.makedirs(os.path.join(late, "patches"))
            shutil.copy(os.path.join(patch_a, "patches/origin.patch"), os.path.join(late, "patches"))
            with open(os.path.join(patch_a, "quickpack.yaml")) as f, open(os.path.join(late, "quickpack.yaml"), "w") as g:
                g.write(f.read().replace("    patches:\n      - patches/origin.patch\n", ""))
            late_env = dict(pa_env, QUICKPACK_HOME=os.path.join(work, "t15-patch-late-home"))

            def release_fields(folder):
                return re.findall(r"^\s+(?:commit|tag|archive_\w+): .*$", open(os.path.join(folder, "quickpack.lock")).read(), re.M)

            run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=late, env=late_env)
            run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=late, env=late_env)
            unpatched = release_fields(late)
            run_cmd([qpk, "patch", "add", "pkg-prebuilt", "patches/origin.patch"], cwd=late, env=late_env)
            run_cmd([qpk, "install", "pkg-prebuilt", "--endpoint", "cpu"], cwd=late, env=late_env)
            assert release_fields(late) == release_fields(patch_a), (release_fields(late), release_fields(patch_a))
            assert open(os.path.join(late, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-patched-source"
            run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=late, env=late_env)
            run_cmd([qpk, "patch", "remove", "pkg-prebuilt", "patches/origin.patch"], cwd=late, env=late_env)
            run_cmd([qpk, "install", "pkg-prebuilt", "--endpoint", "cpu"], cwd=late, env=late_env)
            assert release_fields(late) == unpatched, (release_fields(late), unpatched)
            run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=late, env=late_env)

            # Now switch release.json to Device C (no matching prebuilt): replay Device A's lock
            # with `--frozen` AND lock fresh on Device C to confirm byte-identical locks!
            resign_release_json(rel_obj2)
            patch_c = os.path.join(work, "consumer-t15-patch-c")
            shutil.copytree(patch_a, patch_c)
            shutil.rmtree(os.path.join(patch_c, ".quickpack"), ignore_errors=True)
            pc_env = t14_env.copy()
            pc_env["QUICKPACK_HOME"] = os.path.join(work, "t15-patch-c-home")
            run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=patch_c, env=pc_env)
            assert open(os.path.join(patch_c, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-patched-source"
            run_cmd([qpk, "verify", "--endpoint", "cpu"], cwd=patch_c, env=pc_env)
            os.remove(os.path.join(patch_c, "quickpack.lock"))
            run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=patch_c, env=pc_env)
            lock_patch_c = open(os.path.join(patch_c, "quickpack.lock")).read()
            assert lock_patch_c == lock_patch_a, f"Patched Device A vs Device C locks diverged:\n--- A ---\n{lock_patch_a}\n--- C ---\n{lock_patch_c}"

            # Device B: validly signed release.json serves Prebuilt B (distinct content + filename).
            pb_b_stage = os.path.join(work, "t15-d3-pb-b-stage")
            shutil.copytree(pb_stage, pb_b_stage)
            with open(os.path.join(pb_b_stage, "origin.txt"), "w") as f:
                f.write("from-prebuilt-device-b\n")
            pb_b_name = f"pkg-prebuilt-0.1.0-{host_plat}-alt.tar.gz"
            pb_b_tar = os.path.join(work, pb_b_name)
            run_cmd(["tar", "-C", pb_b_stage, "-czf", pb_b_tar, "quickpack.yaml", "LICENSE", "origin.txt", "zig-out/bin/pkg-prebuilt-cli"])
            pb_b_sha = sha256_file(pb_b_tar)
            state.releases["pkg-prebuilt-v0.1.0"]["assets"][pb_b_name] = pb_b_tar
            rel_obj_b = json.loads(orig_rel_json.decode("utf-8"))
            for a in rel_obj_b["assets"]:
                if a.get("kind") == "prebuilt":
                    a["name"] = pb_b_name
                    a["sha256"] = pb_b_sha
            raw_b = (json.dumps(rel_obj_b, indent=2) + "\n").encode("utf-8")
            with open(rel_json_file, "wb") as f:
                f.write(raw_b)
            new_rj_sha_b = hashlib.sha256(raw_b).hexdigest()
            sums_b_lines = []
            for ln in orig_sums.decode("utf-8").splitlines():
                if ln.endswith("  release.json"):
                    sums_b_lines.append(f"{new_rj_sha_b}  release.json")
                elif ln.endswith(f"  pkg-prebuilt-0.1.0-{host_plat}.tar.gz"):
                    sums_b_lines.append(f"{pb_b_sha}  {pb_b_name}")
                else:
                    sums_b_lines.append(ln)
            with open(sums_file, "wb") as f:
                f.write(("\n".join(sums_b_lines) + "\n").encode("utf-8"))
            if os.path.exists(sig_file):
                os.remove(sig_file)
            run_cmd(["ssh-keygen", "-Y", "sign", "-f", ssh_sign_priv, "-n", "qpk-release", sums_file])

            consumer_d3_b = os.path.join(work, "consumer-t15-d3-device-b")
            os.makedirs(consumer_d3_b, exist_ok=True)
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_d3_b, "quickpack.yaml"))
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.lock"), os.path.join(consumer_d3_b, "quickpack.lock"))
            d3_b_env = t14_env.copy()
            d3_b_env["QUICKPACK_HOME"] = os.path.join(work, "t15-d3-b-home")
            r_d3b = run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=consumer_d3_b, env=d3_b_env)
            assert "ready-built for " in r_d3b.stderr, r_d3b.stderr
            assert open(os.path.join(consumer_d3_b, ".quickpack/libs/pkg-prebuilt/origin.txt")).read().strip() == "from-prebuilt-device-b"
            assert pb_b_name in open(os.path.join(consumer_d3_b, ".quickpack/.qpk-receipt")).read()
            run_cmd([qpk, "verify", "--endpoint", "cpu"], cwd=consumer_d3_b, env=d3_b_env)
        finally:
            state.releases["pkg-prebuilt-v0.1.0"]["assets"].pop(f"pkg-prebuilt-0.1.0-{host_plat}-alt.tar.gz", None)
            with open(rel_json_file, "wb") as f:
                f.write(orig_rel_json)
            with open(sums_file, "wb") as f:
                f.write(orig_sums)
            with open(sig_file, "wb") as f:
                f.write(orig_sig)

        print("PASS T15 (#1641): publish --check negative matrix, zero-Zig empty-HOME ready-built install, D2 third-party fallback, tampered-sig & ambiguous fail-closed, and no-match source fallback")

        # ── T18 (#1836): a ready-built package whose entrypoint also has a build command ──
        # A plain install marks it as built, although no build runs here: the lock is the same on every machine, and
        # one without an archive must build it.
        ep_manifest = (
            "package:\n"
            "  name: pkg-ep\n"
            "  version: 0.1.0\n"
            "  license: Apache-2.0\n"
            "bin:\n"
            "  pkg-ep-cli: zig-out/bin/pkg-ep-cli\n"
            "entrypoints:\n"
            "  default:\n"
            "    library: zig-out/lib/libpkgep{ext}\n"
            "    symbol: pkg_ep\n"
            "    build: zig build -Doptimize=ReleaseFast\n"
        )
        ep_repo = os.path.join(repo_dir, "packages/pkg-ep")
        ep_stage = os.path.join(work, "t18-stage")
        for d in (ep_repo, ep_stage):
            os.makedirs(d)
            with open(os.path.join(d, "quickpack.yaml"), "w") as f:
                f.write(ep_manifest)
            with open(os.path.join(d, "LICENSE"), "w") as f:
                f.write("Apache License, Version 2.0\n")
        with open(os.path.join(ep_repo, "build.zig"), "w") as f:
            f.write("const std = @import(\"std\");\npub fn build(_: *std.Build) void {}\n")
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-ep 0.1.0"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
        ep_bin_sha = compile_tiny_host_bin(os.path.join(ep_stage, "zig-out/bin/pkg-ep-cli"))
        ep_tar = os.path.join(work, f"pkg-ep-0.1.0-{host_plat}.tar.gz")
        run_cmd(["tar", "-C", ep_stage, "-czf", ep_tar, "quickpack.yaml", "LICENSE", "zig-out/bin/pkg-ep-cli"])
        ep_meta = {
            "schema": 1,
            "kind": "prebuilt",
            "os": host_os,
            "arch": host_arch,
            "binaries": [{"path": "zig-out/bin/pkg-ep-cli", "sha256": ep_bin_sha}],
        }
        if host_os == "macos":
            ep_meta["min_os"] = "15.0"
        with open(ep_tar + ".meta.json", "w") as f:
            json.dump(ep_meta, f)
        run_cmd([
            qpk, "publish", "--apply", "--yes", "--package", "pkg-ep",
            "--asset", ep_tar,
        ], cwd=repo_dir, env=base_env)

        ep_yaml = open(os.path.join(consumer_t14, "quickpack.yaml")).read().replace("pkg-prebuilt", "pkg-ep")
        ep_failures = []

        def ep_run(case, project, env, steps):
            for step in steps:
                r = run_cmd([qpk, *step, "--endpoint", "cpu"], cwd=project, env=env, check=False)
                if r.returncode != 0:
                    ep_failures.append(f"{case}: qpk {' '.join(step)}: rc {r.returncode}: {r.stderr.strip()[-300:]}")

        def ep_project(case, yaml):
            project = os.path.join(work, f"consumer-t18-{case}")
            os.makedirs(project)
            with open(os.path.join(project, "quickpack.yaml"), "w") as f:
                f.write(yaml)
            env = t14_env.copy()
            env["QUICKPACK_HOME"] = os.path.join(work, f"t18-{case}-home")
            return project, env

        for case, yaml, steps in (
            ("lock", ep_yaml, (["lock"], ["install"], ["verify"], ["install", "--frozen"], ["update"], ["verify"])),
            ("add", ep_yaml.split("libs:")[0], (
                ["add", "github:demo/monorepo//packages/pkg-ep@^0.1.0"], ["verify"], ["install"], ["verify"],
            )),
        ):
            project, env = ep_project(case, yaml)
            ep_run(case, project, env, steps)
            lock_text = open(os.path.join(project, "quickpack.lock")).read()
            if "build_mode: build\n" not in lock_text or lock_text.count("built: true") != 1:
                ep_failures.append(f"{case}: the lock does not say that the package has a build:\n{lock_text}")

        # Only a source, and a lock without builds: a library that is not there is an error, and the package is named.
        lib_pkg = os.path.join(work, "t18-library")
        os.makedirs(lib_pkg)
        with open(os.path.join(lib_pkg, "quickpack.yaml"), "w") as f:
            f.write("package:\n  name: has-library\n  version: 0.1.0\n  license: Apache-2.0\nentrypoints:\n  default:\n"
                    "    library: zig-out/lib/libhas{ext}\n    build: make\n")
        with open(os.path.join(lib_pkg, "LICENSE"), "w") as f:
            f.write("Apache License, Version 2.0\n")
        lib_yaml = ep_yaml.split("libs:")[0] + f"libs:\n  has-library:\n    source: path\n    path: {lib_pkg}\n"
        for case, yaml, first in (
            ("library-new", lib_yaml, ["lock"]), ("library-there", lib_yaml, ["install", "--no-build"]),
            ("library-source", lib_yaml + "    source_only: true\n", ["lock"]),
        ):
            project, env = ep_project(case, yaml)
            ep_run(case, project, env, (first,))
            if case == "library-source":
                ep_run(case, project, env, (["install", "--frozen"], ["install", "--frozen"]))
                continue
            for how in ("--frozen", "--offline"):
                r = run_cmd([qpk, "install", how, "--endpoint", "cpu"], cwd=project, env=env, check=False)
                if r.returncode == 0 or "'has-library' is installed without its library" not in r.stderr or "error: NotBuilt" not in r.stderr:
                    ep_failures.append(f"{case}: qpk install {how}: rc {r.returncode}: {r.stderr.strip()[-400:]}")
            ep_run(case, project, env, (["install", "--frozen", "--no-build"],))

        # A build of another package puts the whole section into build mode. Then both entries are marked.
        local_pkg = os.path.join(work, "t18-local")
        os.makedirs(local_pkg)
        with open(os.path.join(local_pkg, "quickpack.yaml"), "w") as f:
            f.write("package:\n  name: local\n  version: 0.1.0\n  license: Apache-2.0\n")
        with open(os.path.join(local_pkg, "LICENSE"), "w") as f:
            f.write("Apache License, Version 2.0\n")
        project, env = ep_project(
            "mixed",
            ep_yaml + f"  local:\n    source: path\n    path: {local_pkg}\n    build: \"echo built > marker\"\n",
        )
        ep_run("mixed", project, env, (["lock"], ["approve", "local"]))
        # Nothing of the ready-built package is built here, so it needs no approval, and its program is no fault.
        for step in (["approve", "pkg-ep"], ["approve", "--update", "pkg-ep"]):
            r = run_cmd([qpk, *step, "--endpoint", "cpu"], cwd=project, env=env, check=False)
            if r.returncode == 0 or "error: NoMatchingBuild" not in r.stderr or "[HIGH]" in r.stderr:
                ep_failures.append(f"mixed: qpk {' '.join(step)}: rc {r.returncode}: {r.stderr.strip()[-300:]}")
        ep_run("mixed", project, env, (["install"], ["verify"], ["install", "--frozen"]))
        lock_text = open(os.path.join(project, "quickpack.lock")).read()
        if "build_mode: build\n" not in lock_text or lock_text.count("built: true") != 2:
            ep_failures.append(f"mixed: expected a build section with two marked entries:\n{lock_text}")
        if not os.path.isfile(os.path.join(project, ".quickpack/libs/local/marker")):
            ep_failures.append("mixed: the local package was not built")

        # A native program in a source is refused. Only the ready-built package above may have one.
        shutil.copy(os.path.join(ep_stage, "zig-out/bin/pkg-ep-cli"), os.path.join(local_pkg, "tool"))
        for step in (["approve", "local"], ["approve", "--update", "local"]):
            r = run_cmd([qpk, *step, "--endpoint", "cpu"], cwd=project, env=env, check=False)
            if r.returncode == 0 or "tool (unexpected-native-binary)" not in r.stderr:
                ep_failures.append(f"mixed: qpk {' '.join(step)} took a source with a native program: rc {r.returncode}: {r.stderr.strip()[-300:]}")
        if open(os.path.join(project, "quickpack.lock")).read() != lock_text:
            ep_failures.append("mixed: a refused approval changed the lock file")
        assert not ep_failures, "\n".join(ep_failures)
        print("PASS T18 (#1836): install of a ready-built package with a build command, alone and beside a built package")

        # ── T15i (#1550): only the built-in keys count for quicksilver-ai/*; a missing ssh-keygen ──
        # The release of pkg-prebuilt appears under quicksilver-ai/monorepo. This qpk has the tracked keys,
        # and its user tries to trust the key of that release in every way there is.
        orig_slug = state.repo_slug
        off_assets = state.releases["pkg-prebuilt-v0.1.0"]["assets"]
        off_env = base_env.copy()
        off_env["HOME"] = os.path.join(work, "t15i-official-home")
        off_env.pop("XDG_CONFIG_HOME", None)
        off_env["QUICKPACK_HOME"] = os.path.join(work, "t15i-qpk-home")
        off_env["GIT_CONFIG_COUNT"] = "2"
        off_projects = []
        for i, owner in enumerate(("quicksilver-ai", "Quicksilver-AI")):
            off_env[f"GIT_CONFIG_KEY_{i}"] = f"url.file://{remote_dir}.insteadOf"
            off_env[f"GIT_CONFIG_VALUE_{i}"] = f"https://github.com/{owner}/monorepo.git"
            for name, patches in (("plain", ""), ("patched", "    patches:\n      - patches/p.patch\n")):
                project = os.path.join(work, f"consumer-t15i-{name}-{i}")
                os.makedirs(os.path.join(project, "patches"))
                with open(os.path.join(project, "patches/p.patch"), "w") as f:
                    f.write("--- a/origin.txt\n+++ b/origin.txt\n@@ -1 +1 @@\n-from-source-archive\n+patched\n")
                with open(os.path.join(project, "quickpack.yaml"), "w") as f:
                    f.write(
                        "package:\n"
                        "  name: consumer-t15i\n"
                        "  version: 0.1.0\n"
                        "  license: Apache-2.0\n"
                        "libs:\n"
                        "  pkg-prebuilt:\n"
                        "    source: github\n"
                        f"    repo: {owner}/monorepo\n"
                        "    subdir: packages/pkg-prebuilt\n"
                        "    version: \"^0.1.0\"\n"
                        f"{patches}"
                    )
                off_projects.append(project)
        os.makedirs(os.path.join(off_env["HOME"], ".config/qpk"))
        try:
            state.repo_slug = "quicksilver-ai/monorepo"
            for owner in ("quicksilver-ai", "Quicksilver-AI"):
                r_tr_off = run_cmd([qpk, "trust", "add", owner, ssh_sign_pub], env=off_env, check=False)
                assert r_tr_off.returncode != 0 and "reserved" in r_tr_off.stderr, r_tr_off.stderr
                r_tp_off = run_cmd([qpk, "lock", "--endpoint", "cpu", "--trust-publisher", f"{owner}={ssh_sign_fp}"], cwd=off_projects[0], env=off_env, check=False)
                assert r_tp_off.returncode != 0 and "--trust-publisher refuses 'quicksilver-ai'" in r_tp_off.stderr, r_tp_off.stderr
            # A line that the user writes into the file does not count.
            with open(os.path.join(off_env["HOME"], ".config/qpk/allowed_signers"), "w", encoding="utf-8") as f:
                f.write("quicksilver-ai " + " ".join(open(ssh_sign_pub, encoding="utf-8").read().split()[:2]) + "\n")

            # The signature covers SHA256SUMS, so the source archive and a patched package are refused too.
            openssl_sig = os.path.join(work, "t15i-openssl.sig")
            run_cmd(["openssl", "dgst", "-sha256", "-sign", openssl_key, "-out", openssl_sig, sums_file])
            for signature, message in (
                (sig_file, f"signed with unrecognized key {ssh_sign_fp}"),
                (openssl_sig, "This release has only the old OpenSSL signature (release.pem)"),
                (None, "missing SHA256SUMS.sig"),
            ):
                if signature:
                    off_assets["SHA256SUMS.sig"] = signature
                else:
                    del off_assets["SHA256SUMS.sig"]
                for project in off_projects:
                    for flags in ([], ["--from-source"]):
                        r_off = run_cmd([qpk, "lock", "--endpoint", "cpu", *flags], cwd=project, env=off_env, check=False)
                        assert r_off.returncode != 0 and message in r_off.stderr, (project, flags, message, r_off.stderr)
                        # A newer qpk can help with an unknown or old signature, but not without one.
                        assert ("packages/quickpack/README.md#install" in r_off.stderr) == (signature is not None), r_off.stderr
                        assert not os.path.exists(os.path.join(project, "quickpack.lock")), (project, flags, message)
        finally:
            state.repo_slug = orig_slug
            off_assets["SHA256SUMS.sig"] = sig_file

        # Missing ssh-keygen on PATH: known publisher fails closed; unknown publisher falls back to source.
        nossh_known_dir = os.path.join(work, "consumer-t15i-nossh-known")
        os.makedirs(nossh_known_dir)
        shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(nossh_known_dir, "quickpack.yaml"))
        nossh_bin = os.path.join(work, "t15i-nossh-bin")
        os.makedirs(nossh_bin, exist_ok=True)
        for tool_name in ("git", "curl", "tar", "gzip", "openssl", "cp", "sh"):
            tp = shutil.which(tool_name)
            if tp:
                os.symlink(tp, os.path.join(nossh_bin, tool_name))
        nossh_known_env = t14_env.copy()
        nossh_known_env["PATH"] = nossh_bin
        r_nossh_known = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=nossh_known_dir, env=nossh_known_env, check=False)
        assert r_nossh_known.returncode != 0 and "ssh-keygen" in r_nossh_known.stderr, r_nossh_known.stderr

        nossh_unk_dir = os.path.join(work, "consumer-t15i-nossh-unk")
        os.makedirs(nossh_unk_dir, exist_ok=True)
        shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(nossh_unk_dir, "quickpack.yaml"))
        nossh_unk_env = d2_env.copy()
        nossh_unk_env["PATH"] = nossh_bin
        nossh_unk_env["QUICKPACK_HOME"] = os.path.join(work, "t15i-nossh-unk-home")
        r_nossh_unk = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=nossh_unk_dir, env=nossh_unk_env)
        assert "ssh-keygen not found" in r_nossh_unk.stderr, r_nossh_unk.stderr

        # `qpk trust remove demo --fingerprint <non-matching>` fails closed without mutating (#1867);
        #    `qpk trust remove demo` removes the trusted entry and restores unknown fallback.
        bad_fp = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        r_tr_rm_miss = run_cmd([qpk, "trust", "remove", "demo", "--fingerprint", bad_fp], env=t14_env, check=False)
        assert r_tr_rm_miss.returncode != 0, "non-matching --fingerprint must fail closed"
        assert bad_fp in r_tr_rm_miss.stderr and "demo" in r_tr_rm_miss.stderr, r_tr_rm_miss.stderr
        assert ssh_sign_fp in run_cmd([qpk, "trust", "list"], env=t14_env).stdout
        r_tr_rm = run_cmd([qpk, "trust", "remove", "demo"], env=t14_env)
        assert "removed 1 key(s)" in r_tr_rm.stdout, r_tr_rm.stdout
        assert run_cmd([qpk, "trust", "list"], env=t14_env).stdout.strip() == ""

        # T15j (#1550 archive kind-use agreement & no ready-built binaries in unsigned source):
        #    On an unknown third-party publisher (fresh HOME, no allowed_signers):
        #    (a) source_archive pointing to a kind:"prebuilt" asset -> refused (InvalidReleaseMetadata).
        #    (b) relabelling the prebuilt tarball as kind:"source" + source_archive -> refused
        #        (contains ready-built binary; never installs unsigned prebuilt tree).
        try:
            # (a) source_archive points to kind:"prebuilt" asset
            pb_asset_name = f"pkg-prebuilt-0.1.0-{host_plat}.tar.gz"
            rel_bad_kind = json.loads(orig_rel_json.decode("utf-8"))
            rel_bad_kind["source_archive"] = pb_asset_name
            resign_release_json(rel_bad_kind)
            consumer_bk = os.path.join(work, "consumer-t15j-badkind")
            os.makedirs(consumer_bk, exist_ok=True)
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_bk, "quickpack.yaml"))
            bk_env = d2_env.copy()
            bk_env["QUICKPACK_HOME"] = os.path.join(work, "t15j-bk-home")
            r_bk = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_bk, env=bk_env, check=False)
            assert r_bk.returncode != 0 and "source_archive" in r_bk.stderr, r_bk.stderr

            # (b) prebuilt tarball relabelled as kind:"source" + source_archive (with clean metadata)
            rel_relabel = json.loads(orig_rel_json.decode("utf-8"))
            pb_sha_only = [a["sha256"] for a in rel_relabel["assets"] if a["name"] == pb_asset_name][0]
            rel_relabel["source_archive"] = pb_asset_name
            rel_relabel["assets"] = [{"name": pb_asset_name, "sha256": pb_sha_only, "kind": "source"}]
            resign_release_json(rel_relabel)
            consumer_rl = os.path.join(work, "consumer-t15j-relabel")
            os.makedirs(consumer_rl, exist_ok=True)
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_rl, "quickpack.yaml"))
            rl_env = d2_env.copy()
            rl_env["QUICKPACK_HOME"] = os.path.join(work, "t15j-rl-home")
            r_rl = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_rl, env=rl_env, check=False)
            assert r_rl.returncode != 0, f"relabelled prebuilt tarball MUST be refused as source:\n{r_rl.stdout}\n{r_rl.stderr}"
            assert not os.path.exists(os.path.join(consumer_rl, ".quickpack/libs/pkg-prebuilt/origin.txt"))

            # (c) kind:"source" archive with NO Mach-O/ELF binary, ONLY a compiled Metal `.metallib`
            # (`MTLB` magic) -> MUST be refused by `verifySourceReleaseTreeHasNoBinaries` with exact
            # filename and working fix ("remove ... from the source archive").
            mtlb_stage = os.path.join(work, "t15j-mtlb-stage")
            os.makedirs(mtlb_stage, exist_ok=True)
            with open(os.path.join(mtlb_stage, "quickpack.yaml"), "w") as f:
                f.write("package:\n  name: pkg-prebuilt\n  version: 0.1.0\n  license: Apache-2.0\n")
            with open(os.path.join(mtlb_stage, "LICENSE"), "w") as f:
                f.write("Apache License, Version 2.0\n")
            with open(os.path.join(mtlb_stage, "kernels.metallib"), "wb") as f:
                f.write(b"MTLB\x00\x00\x00\x00\x01\x00\x00\x00")
            mtlb_name = "pkg-prebuilt-0.1.0-mtlb-source.tar.gz"
            mtlb_tar = os.path.join(work, mtlb_name)
            run_cmd(["tar", "-C", mtlb_stage, "-czf", mtlb_tar, "quickpack.yaml", "LICENSE", "kernels.metallib"])
            mtlb_sha = sha256_file(mtlb_tar)
            state.releases["pkg-prebuilt-v0.1.0"]["assets"][mtlb_name] = mtlb_tar
            rel_mtlb = json.loads(orig_rel_json.decode("utf-8"))
            rel_mtlb["source_archive"] = mtlb_name
            rel_mtlb["assets"] = [{"name": mtlb_name, "sha256": mtlb_sha, "kind": "source"}]
            raw_m = (json.dumps(rel_mtlb, indent=2) + "\n").encode("utf-8")
            with open(rel_json_file, "wb") as f:
                f.write(raw_m)
            rj_m_sha = hashlib.sha256(raw_m).hexdigest()
            sums_m_lines = [f"{rj_m_sha}  release.json", f"{mtlb_sha}  {mtlb_name}"]
            for ln in orig_sums.decode("utf-8").splitlines():
                if ln.endswith("  release.pub"):
                    sums_m_lines.append(ln)
            with open(sums_file, "wb") as f:
                f.write(("\n".join(sums_m_lines) + "\n").encode("utf-8"))
            if os.path.exists(sig_file):
                os.remove(sig_file)
            run_cmd(["ssh-keygen", "-Y", "sign", "-f", ssh_sign_priv, "-n", "qpk-release", sums_file])
            consumer_mtlb = os.path.join(work, "consumer-t15j-mtlb")
            os.makedirs(consumer_mtlb, exist_ok=True)
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(consumer_mtlb, "quickpack.yaml"))
            mtlb_env = d2_env.copy()
            mtlb_env["QUICKPACK_HOME"] = os.path.join(work, "t15j-mtlb-home")
            r_mtlb = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=consumer_mtlb, env=mtlb_env, check=False)
            assert r_mtlb.returncode != 0, f"source archive with .metallib MUST be refused:\n{r_mtlb.stdout}\n{r_mtlb.stderr}"
            assert "compiled Metal library" in r_mtlb.stderr and "kernels.metallib" in r_mtlb.stderr and "remove" in r_mtlb.stderr, r_mtlb.stderr
        finally:
            state.releases["pkg-prebuilt-v0.1.0"]["assets"].pop("pkg-prebuilt-0.1.0-mtlb-source.tar.gz", None)
            with open(rel_json_file, "wb") as f:
                f.write(orig_rel_json)
            with open(sums_file, "wb") as f:
                f.write(orig_sums)
            with open(sig_file, "wb") as f:
                f.write(orig_sig)

        print("PASS T15i (#1550): only the built-in keys for quicksilver-ai, SSH config/trust lifecycle, --trust-publisher, dual-fingerprint mismatch, missing ssh-keygen, --from-source signature enforcement, and source-archive kind/binary refusal")

        # ── T15k (#1550): a known publisher's files come only from a signed release or a named commit ──
        def t15k_env(who, home=None):
            env = c_env.copy()
            env["HOME"] = os.path.join(work, f"t15k-{who}")
            env["XDG_CONFIG_HOME"] = os.path.join(work, f"t15k-{who}", "xdg")
            env["QUICKPACK_HOME"] = os.path.join(work, f"t15k-{home or who}-store")
            os.makedirs(env["XDG_CONFIG_HOME"], exist_ok=True)
            return env

        def t15k_project(name, *lines):
            project = os.path.join(work, f"consumer-t15k-{name}")
            os.makedirs(project)
            with open(os.path.join(project, "quickpack.yaml"), "w") as f:
                f.write("package:\n  name: consumer\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n  dep:\n")
                f.writelines(f"    {line}\n" for line in lines)
            return project

        def t15k_refused(project, env, *expect, flags=()):
            r = run_cmd([qpk, "lock", "--endpoint", "cpu", *flags], cwd=project, env=env, check=False)
            assert r.returncode != 0 and not os.path.exists(os.path.join(project, "quickpack.lock")), r.stderr
            for text in ("refusing 'dep' from 'demo/monorepo'", *expect):
                assert text in r.stderr, (project, text, r.stderr)

        known, unknown = t15k_env("known"), t15k_env("unknown")
        run_cmd([qpk, "trust", "add", "demo", ssh_sign_pub], env=known)
        branch = run_cmd(["git", "--git-dir", remote_dir, "symbolic-ref", "--short", "HEAD"]).stdout.strip()
        branch_head = run_cmd(["git", "--git-dir", remote_dir, "rev-parse", "HEAD"]).stdout.strip()
        by_repo = ("source: github", "repo: demo/monorepo")
        by_url = ("source: git", "url: https://github.com/demo/monorepo.git")
        tag = "pkg-tagonly-v0.1.0"
        subdir = "subdir: packages/pkg-tagonly"
        no_release = (f"'{tag}' has no public release", f"rev: {tagonly_head}")
        not_signed = ("is not a signed release", f"rev: {branch_head}")
        with_files = ("cannot be used with `files:`", f"rev: {tagonly_head}")
        for name, lines, expect in (
            ("rev-tag", (*by_repo, subdir, f"rev: {tag}"), no_release),
            ("tag", (*by_repo, subdir, f"tag: {tag}"), no_release),
            ("branch", (*by_repo, subdir, f"rev: {branch}"), not_signed),
            ("no-ref", (*by_repo, subdir), not_signed),
            ("files", (*by_repo, f"tag: {tag}", "files: [packages/pkg-tagonly, LICENSE]"), with_files),
            ("url-tag", (*by_url, subdir, f"tag: {tag}"), no_release),
            ("url-branch", (*by_url, subdir, f"rev: {branch}"), not_signed),
        ):
            project = t15k_project(name, *lines)
            t15k_refused(project, known, *expect)
            # An unknown publisher works as before, and its lock keeps installing after the key is known.
            run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=project, env=unknown)
            before = open(os.path.join(project, "quickpack.lock")).read()
            run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=project, env=known)
            run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=project, env=known)
            assert open(os.path.join(project, "quickpack.lock")).read() == before, name

        # The name of the dependency selects the tags of a range, so this one is called pkg-tagonly.
        def t15k_range(name):
            project = t15k_project(name, *by_repo, subdir, 'version: "^0.1.0"')
            path = os.path.join(project, "quickpack.yaml")
            text = open(path).read()
            with open(path, "w") as f:
                f.write(text.replace("  dep:\n", "  pkg-tagonly:\n"))
            return project

        def t15k_range_refused(project, env, *expect, flags=()):
            r = run_cmd([qpk, "lock", "--endpoint", "cpu", *flags], cwd=project, env=env, check=False)
            assert r.returncode != 0, r.stderr
            for text in ("refusing 'pkg-tagonly' from 'demo/monorepo'", f"rev: {tagonly_head}", *expect):
                assert text in r.stderr, (project, text, r.stderr)

        t15k_filled = t15k_range("range-unknown")
        run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=t15k_filled, env=unknown)
        t15k_new = t15k_range("range")
        t15k_range_refused(t15k_new, known, "has no public release")
        # The same with a store that already holds the files, so the result is the same on every machine.
        filled = {**t15k_env("known", home="unknown")}
        t15k_range_refused(t15k_new, filled, "has no public release")
        t15k_range_refused(t15k_new, {**known, "QPK_GITHUB_API_URL": "off"}, "QPK_GITHUB_API_URL=off")
        t15k_range_refused(t15k_new, unknown, "has no public release", flags=("--trust-publisher", f"demo={ssh_sign_fp}"))
        # `qpk update` looks for a new version, so an old lock does not help.
        r_update = run_cmd([qpk, "update", "--endpoint", "cpu"], cwd=t15k_filled, env=known, check=False)
        assert r_update.returncode != 0 and "refusing 'pkg-tagonly'" in r_update.stderr, r_update.stderr
        state.releases[tag] = {"isDraft": False, "prerelease": False, "targetCommitish": tagonly_head, "assets": {}}
        try:
            t15k_range_refused(t15k_new, known, "without release.json or SHA256SUMS")
        finally:
            state.releases.pop(tag)

        # What stays allowed: a named commit, and the signed release behind a tag, also by its git URL.
        project = t15k_project("commit", *by_repo, subdir, f"rev: {tagonly_head}")
        run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=project, env=known)
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=project, env=known)
        for name, source in (("signed", by_repo), ("url-signed", by_url)):
            project = t15k_project(name, *source, "subdir: packages/pkg-prebuilt", "tag: pkg-prebuilt-v0.1.0")
            run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=project, env=known)
            lock_text = open(os.path.join(project, "quickpack.lock")).read()
            assert "tag: pkg-prebuilt-v0.1.0" in lock_text and "archive_sha256:" in lock_text, lock_text
            run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=project, env=known)
            assert os.path.isfile(os.path.join(project, ".quickpack/libs/dep/origin.txt")), name

        # A plain name has no version. From a publisher that must sign, it takes the newest public release, as a range.
        plain = {"pkg-prebuilt": "packages/pkg-prebuilt", "pkg-tagonly": "packages/pkg-tagonly", "root": ""}
        plain_yaml = "package:\n  name: consumer\n  version: 0.1.0\n  license: Apache-2.0\n"

        class PlainNames(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                body = json.dumps({"names": list(plain), "repo": "demo/monorepo", "subdir": plain[self.path.rpartition("/")[2]]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        release_commit = run_cmd(["git", "--git-dir", remote_dir, "rev-parse", "pkg-prebuilt-v0.1.0^{commit}"]).stdout.strip()
        assert release_commit != branch_head
        # Newer, but a prerelease; and the release of the whole repository, which nobody signed.
        extra_tags = {"pkg-prebuilt-v0.1.9": True, "v0.3.0": False}
        for name, prerelease in extra_tags.items():
            run_cmd(["git", "--git-dir", remote_dir, "tag", name, branch_head])
            state.releases[name] = {"isDraft": False, "prerelease": prerelease, "targetCommitish": branch_head, "assets": {}}
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), PlainNames) as names_server:
            threading.Thread(target=names_server.serve_forever, daemon=True).start()

            def t15k_plain(case, *args, check=True, **more):
                env = {**t15k_env("known", home=f"plain-{case}"), "QPK_REGISTRY_URL": f"http://127.0.0.1:{names_server.server_port}",
                       "QPK_INSTALL_DIR": os.path.join(work, f"t15k-plain-{case}-commands"), **more}
                project = os.path.join(work, f"consumer-t15k-plain-{case}")
                if not os.path.exists(project):
                    os.makedirs(project)
                    Path(project, "quickpack.yaml").write_text(plain_yaml)
                r = run_cmd([qpk, *args, "--endpoint", "cpu"], cwd=project, env=env, check=check)
                return r, Path(env["QUICKPACK_HOME"], "global") if "-g" in args else Path(project)

            for case, args in enumerate((["install"], ["add"], ["install", "-g"], ["add", "-g"])):
                _, scope = t15k_plain(case, *args, "pkg-prebuilt")
                declared, locked = (scope / "quickpack.yaml").read_text(), (scope / "quickpack.lock").read_text()
                assert re.search(r'version: "?\^0\.1\.0"?\n', declared) and "rev:" not in declared, declared
                assert f"commit: {release_commit}" in locked and "tag: pkg-prebuilt-v0.1.0" in locked and "archive_sha256:" in locked, locked
                t15k_plain(case, "update", *args[1:])
                assert (scope / "quickpack.lock").read_text() == locked, args
            # Without a public release, and with --from-source, nothing changes: no branch and no other tag is taken.
            for case, args, more, said in (
                ("tagonly", ["pkg-tagonly"], {}, f"'{branch}' is not a signed release"),
                ("source", ["--from-source", "pkg-prebuilt"], {}, f"'{branch}' is not a signed release"),
                ("off", ["pkg-prebuilt"], {"QPK_GITHUB_API_URL": "off"}, f"'{branch}' is not a signed release"),
                ("root", ["root"], {}, "'v0.3.0' has a release without release.json or SHA256SUMS"),
            ):
                r, scope = t15k_plain(case, "install", *args, check=False, **more)
                assert r.returncode != 0 and said in r.stderr and not (scope / "quickpack.lock").exists(), (case, r.stderr)
                assert (scope / "quickpack.yaml").read_text() == plain_yaml, case
            names_server.shutdown()
        for name in extra_tags:
            state.releases.pop(name)
            run_cmd(["git", "--git-dir", remote_dir, "tag", "-d", name])
        print("PASS T15k (#1550): a known publisher needs a signed release or a named commit; unknown publishers and existing locks work as before")

        # ── T15l (#1550): files that are already there serve a dependency only if it could fetch them itself ──
        pdir_two = os.path.join(repo_dir, "packages/pkg-two")
        os.makedirs(pdir_two)
        two_heads = {}
        for ver in ("0.1.0", "0.1.1"):
            with open(os.path.join(pdir_two, "quickpack.yaml"), "w") as f:
                f.write(f"package:\n  name: pkg-two\n  version: {ver}\n  license: Apache-2.0\n")
            run_cmd(["git", "add", "-A"], cwd=repo_dir)
            run_cmd(["git", "commit", "-m", f"add pkg-two {ver}"], cwd=repo_dir)
            run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
            two_heads[ver] = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()
        two_old = "pkg-two-v0.1.0"
        run_cmd(["git", "tag", two_old, two_heads["0.1.0"]], cwd=repo_dir)
        run_cmd(["git", "push", "origin", f"refs/tags/{two_old}"], cwd=repo_dir)
        run_cmd([qpk, "publish", "--apply", "--yes", "--package", "pkg-two", "--sign-key", ssh_sign_priv], cwd=repo_dir, env=base_env)
        signed_tag = "pkg-prebuilt-v0.1.0"
        signed_head = run_cmd(["git", "rev-parse", f"{signed_tag}^{{commit}}"], cwd=repo_dir).stdout.strip()

        def t15l_edge(pkg, ref):
            return f"  {pkg}:\n    source: github\n    repo: demo/monorepo\n    subdir: packages/{pkg}\n    {ref}\n"

        def t15l_write(folder, name, libs):
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "quickpack.yaml"), "w") as f:
                f.write(f"package:\n  name: {name}\n  version: 0.1.0\n  license: Apache-2.0\nlibs:\n{libs}")

        def t15l_project(case, *edges):
            """A project with one local package per edge; each package has that edge as its dependency."""
            project = os.path.join(work, f"consumer-t15l-{case}")
            libs = ""
            for i, edge in enumerate(edges):
                folder = os.path.join(work, f"t15l-{case}-{i}")
                t15l_write(folder, f"local-{i}", edge)
                libs += f"  local-{i}:\n    source: path\n    path: {folder}\n"
            t15l_write(project, "consumer", libs)
            return project

        def t15l_lock_text(project):
            with open(os.path.join(project, "quickpack.lock")) as f:
                return f.read()

        def t15l_run(project, env, *args, refused=None):
            r = run_cmd([qpk, *args, "--endpoint", "cpu"], cwd=project, env=env, check=False)
            if refused is None:
                assert r.returncode == 0, (project, args, r.stderr)
            else:
                assert r.returncode != 0 and all(text in r.stderr for text in refused), (project, args, refused, r.returncode, r.stderr)
            return r

        fails = []

        def t15l_case(name, check):
            try:
                check()
            except AssertionError as err:
                fails.append(name)
                print(f"FAIL T15l {name}: {str(err)[-1500:]}")

        named, ranged = t15l_edge("pkg-tagonly", f"rev: {tagonly_head}"), t15l_edge("pkg-tagonly", 'version: "^0.1.0"')
        no_signed = ("refusing 'pkg-tagonly' from 'demo/monorepo'", f"rev: {tagonly_head}")

        # The same two edges in both orders: neither order may take the git files for the range.
        def same_pass(order):
            edges = (named, ranged) if order == "named-first" else (ranged, named)
            project = t15l_project(f"pass-{order}", *edges)
            t15l_run(project, known, "lock", refused=no_signed)
            t15l_run(project, unknown, "lock")

        # With a signed release both orders take it, and the lock says so.
        def same_pass_signed(order):
            edges = [t15l_edge("pkg-prebuilt", f"rev: {signed_head}"), t15l_edge("pkg-prebuilt", 'version: "^0.1.0"')]
            project = t15l_project(f"signed-{order}", *(edges if order == "named-first" else edges[::-1]))
            t15l_run(project, known, "lock")
            text = t15l_lock_text(project)
            assert f"tag: {signed_tag}" in text and text.count("archive_sha256:") == 1, text
            t15l_run(project, known, "install", "--frozen")

        for order in ("named-first", "range-first"):
            t15l_case(f"same pass, {order}", lambda o=order: same_pass(o))
            t15l_case(f"same pass with a signed release, {order}", lambda o=order: same_pass_signed(o))

        # The user's own manifest names the commit for every dependency on that repository.
        def own_manifest():
            project = t15l_project("own", ranged)
            with open(os.path.join(project, "quickpack.yaml"), "a") as f:
                f.write(named)
            t15l_run(project, known, "lock")

        t15l_case("commit in the user's manifest", own_manifest)

        # An earlier pass fetched the old version from git for the edge that names it. The next pass moves
        # the range to that version, whose release is not signed.
        def earlier_pass():
            project = t15l_project("restart", t15l_edge("pkg-two", 'version: "^0.1.0"'), t15l_edge("pkg-two", f"rev: {two_heads['0.1.0']}"))
            state.releases[two_old] = {"isDraft": False, "prerelease": False, "targetCommitish": two_heads["0.1.0"], "assets": {}}
            try:
                t15l_run(project, known, "lock", refused=("refusing 'pkg-two' from 'demo/monorepo'", f"rev: {two_heads['0.1.0']}"))
            finally:
                state.releases.pop(two_old)

        t15l_case("files of an earlier pass", earlier_pass)

        # A package that a partial run keeps: its files came from git before the publisher was known.
        def kept_package():
            project = t15l_project("kept", ranged)
            t15l_run(project, unknown, "lock")
            t15l_run(project, unknown, "install")
            before = t15l_lock_text(project)
            other = os.path.join(work, "t15l-kept-new")
            t15l_write(other, "local-new", ranged)
            t15l_run(project, known, "add", "--name", "local-new", other, refused=no_signed)
            assert t15l_lock_text(project) == before
            t15l_run(project, known, "install", "--frozen")

        t15l_case("kept package", kept_package)

        # The signed release holds the same files as the kept package, so it can serve the new edge.
        def kept_package_signed(command):
            project = t15l_project(f"kept-signed-{command}", t15l_edge("pkg-prebuilt", f"rev: {signed_head}"))
            t15l_run(project, known, "install")
            before = t15l_lock_text(project)
            other = os.path.join(work, f"t15l-kept-signed-{command}", "local-new")
            t15l_write(other, "local-new", t15l_edge("pkg-prebuilt", 'version: "^0.1.0"'))
            r = t15l_run(project, known, command, other)
            assert "pkg-prebuilt" in before and "local-new" in t15l_lock_text(project), r.stderr
            t15l_run(project, known, "install", "--frozen")

        for command in ("add", "install"):
            t15l_case(f"kept package with a signed release, {command}", lambda c=command: kept_package_signed(c))

        # The same, but the signed release is a closure, so it holds other files than the package folder.
        pdir_three = os.path.join(repo_dir, "packages/pkg-three")
        os.makedirs(pdir_three)
        with open(os.path.join(pdir_three, "quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-three\n  version: 0.1.0\n  license: Apache-2.0\n")
        pdir_four = os.path.join(repo_dir, "packages/pkg-four")
        os.makedirs(pdir_four)
        with open(os.path.join(pdir_four, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n  name: pkg-four\n  version: 0.1.0\n  license: Apache-2.0\n"
                "entrypoints:\n  default:\n    library: built/out.txt\n    symbol: demo_init\n"
                "    build: mkdir -p built && echo built > built/out.txt\n"
            )
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-three and pkg-four"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
        three_head = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_dir).stdout.strip()
        run_cmd(["git", "tag", "pkg-four-v0.1.0", three_head], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "refs/tags/pkg-four-v0.1.0"], cwd=repo_dir)
        three_tar = os.path.join(work, "pkg-three-0.1.0-source.tar.gz")
        run_cmd(["tar", "-C", repo_dir, "-czf", three_tar, "LICENSE", "packages/pkg-three"])
        run_cmd(
            [qpk, "publish", "--apply", "--yes", "--package", "pkg-three", "--source-archive", three_tar, "--sign-key", ssh_sign_priv],
            cwd=repo_dir, env=base_env,
        )

        def kept_package_other_files():
            project = t15l_project("kept-other", t15l_edge("pkg-three", f"rev: {three_head}"))
            t15l_run(project, known, "install")
            before = t15l_lock_text(project)
            other = os.path.join(work, "t15l-kept-other-new")
            t15l_write(other, "local-new", t15l_edge("pkg-three", 'version: "^0.1.0"'))
            add = ("add", "--name", "local-new", other)
            r = t15l_run(project, known, *add, refused=("'pkg-three' in 'local-new' needs the signed release", three_head))
            assert t15l_lock_text(project) == before and "archive_sha256:" not in before
            t15l_run(project, known, "install", "--frozen")
            # The printed steps, and nothing else.
            assert "run `qpk add --endpoint cpu --name local-new --no-install " in r.stderr, r.stderr
            assert "`, then `qpk lock --endpoint cpu` and `qpk install --endpoint cpu`." in r.stderr, r.stderr
            t15l_run(project, known, *add, "--no-install")
            t15l_run(project, known, "lock")
            t15l_run(project, known, "install")
            assert "tag: pkg-three-v0.1.0" in t15l_lock_text(project) and "archive_sha256:" in t15l_lock_text(project)
            t15l_run(project, known, "verify")

        t15l_case("kept package, signed release with other files", kept_package_other_files)

        # The same stop in `qpk update <name>`, whose way out is another one.
        def kept_package_update():
            project = t15l_project("kept-update", t15l_edge("pkg-three", f"rev: {three_head}"), t15l_edge("pkg-prebuilt", 'version: "^0.1.0"'))
            t15l_run(project, known, "lock")
            t15l_run(project, known, "install")
            t15l_write(os.path.join(work, "t15l-kept-update-1"), "local-1", t15l_edge("pkg-three", 'version: "^0.1.0"'))
            before = t15l_lock_text(project)
            needs = "'pkg-three' in 'local-1' needs the signed release"
            t15l_run(project, known, "update", "local-1", refused=(needs, "run `qpk update --endpoint cpu` without a name."))
            t15l_run(project, known, "lock", "local-1", refused=(needs, "run `qpk lock --endpoint cpu` without a name, then `qpk install --endpoint cpu`."))
            for step in ("update", "lock"):
                with open(os.path.join(project, "quickpack.lock"), "w") as f:
                    f.write(before)
                t15l_run(project, known, step)
                assert "tag: pkg-three-v0.1.0" in t15l_lock_text(project), step
                t15l_run(project, known, "install")
            t15l_run(project, known, "install", "--frozen")

        t15l_case("kept package in an update", kept_package_update)

        # #2090: pasted as printed, the update takes the signed files in the section of the command. Without
        # `--endpoint cpu` this device gets metal.
        def kept_package_update_pasted():
            env = known | {"QPK_DEVICE": "apple-m4"}
            project = t15l_project("kept-pasted", t15l_edge("pkg-three", f"rev: {three_head}"), t15l_edge("pkg-prebuilt", 'version: "^0.1.0"'))
            t15l_run(project, env, "lock")
            t15l_run(project, env, "install")
            t15l_write(os.path.join(work, "t15l-kept-pasted-1"), "local-1", t15l_edge("pkg-three", 'version: "^0.1.0"'))
            r = t15l_run(project, env, "update", "local-1", refused=("'pkg-three' in 'local-1' needs the signed release",))
            command = r.stderr.split("To take the signed files, run `")[1].split("`")[0]
            pasted = subprocess.run(["sh", "-c", command], cwd=project, env=env | {"PATH": f"{os.path.dirname(qpk)}:{env['PATH']}"},
                                    capture_output=True, text=True, timeout=120)
            assert pasted.returncode == 0, (command, pasted.stderr)
            cpu = re.search(r"^  cpu/\S+:\n(?:(?: {3,}.*)?\n)*", t15l_lock_text(project), re.M)
            assert cpu and "tag: pkg-three-v0.1.0" in cpu.group(0), (command, t15l_lock_text(project))
            t15l_run(project, env, "install", "--frozen")

        t15l_case("kept package in an update, pasted", kept_package_update_pasted)

        def kept_package_approve():
            project = t15l_project("kept-approve", t15l_edge("pkg-three", f"rev: {three_head}"))
            t15l_run(project, known, "install")
            other = os.path.join(work, "t15l-kept-approve-new")
            t15l_write(other, "local-new", t15l_edge("pkg-three", 'version: "^0.1.0"'))
            r = t15l_run(project, known, "approve", f"path:{other}", refused=("needs the signed release",))
            # The general advice of a failed command starts at its last message, `qpk approve: ...`.
            steps = re.findall(r"`(qpk [^`]+)`", r.stderr.split("\nqpk approve: ")[0])
            assert steps == [f"qpk add --endpoint cpu --no-install path:{other}", "qpk lock --endpoint cpu", "qpk install --endpoint cpu"], r.stderr
            for step in steps:
                run_cmd([qpk, *step.split()[1:]], cwd=project, env=known)
            assert "tag: pkg-three-v0.1.0" in t15l_lock_text(project)

        t15l_case("kept package in an approval", kept_package_approve)

        # A weight that a model already brought in, at a commit from git.
        def kept_weight():
            model = os.path.join(work, "t15l-kept-weight-model")
            t15l_write(model, "model", t15l_edge("pkg-three", f"rev: {three_head}"))
            with open(os.path.join(model, "quickpack.yaml")) as f:
                text = f.read()
            with open(os.path.join(model, "quickpack.yaml"), "w") as f:
                f.write(text.replace("libs:\n", "weights:\n"))
            project = os.path.join(work, "consumer-t15l-kept-weight")
            os.makedirs(project)
            path = os.path.join(project, "quickpack.yaml")
            with open(path, "w") as f:
                f.write(
                    "package:\n  name: consumer\n  version: 0.1.0\n  license: Apache-2.0\n"
                    f"models:\n  model:\n    source: path\n    path: {model}\nweights:\n"
                    + t15l_edge("pkg-three", 'version: "^0.1.0"') + "    optional: true\n"
                )
            t15l_run(project, known, "lock")
            t15l_run(project, known, "install")
            weight = ("install", "--weight", "pkg-three")
            t15l_run(project, known, *weight, refused=(
                f"needs the signed release, which holds other files than the installed package at commit {three_head}",
                "declare 'pkg-three' in quickpack.yaml with `rev:` set to that commit, then run the same command again.",
            ))
            with open(path) as f:
                text = f.read()
            with open(path, "w") as f:
                f.write(text.replace('version: "^0.1.0"', f"rev: {three_head}"))
            t15l_run(project, known, *weight)

        t15l_case("kept weight", kept_weight)

        # A yes at the trust prompt counts for other packages from the next command. The first package has
        # a lock record, so nothing asks about its publisher before the prompt.
        def on_terminal(project, env, *args):
            master, slave = pty.openpty()
            proc = subprocess.Popen([qpk, *args, "--endpoint", "cpu"], cwd=project, env=env, stdin=slave, stdout=slave, stderr=slave)
            os.close(slave)
            said, answered, deadline = b"", False, time.monotonic() + 300
            while time.monotonic() < deadline:
                if select.select([master], [], [], 0.2)[0]:
                    try:
                        chunk = os.read(master, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    said += chunk
                    if not answered and b"Trust publisher 'demo'" in said and b"[y/N]" in said:
                        os.write(master, b"y\n")
                        answered = True
                elif proc.poll() is not None:
                    break
            else:
                proc.kill()
            os.close(master)
            return proc.wait(timeout=60), said.decode("utf-8", "replace"), answered

        def prompt_in_both_orders():
            results = []
            for order in ("signed-first", "signed-last"):
                env = t15k_env(f"prompt-{order}")
                signed, plain = t15l_edge("pkg-prebuilt", 'version: "^0.1.0"'), ranged
                project = t15l_project(f"prompt-{order}", signed)
                t15l_run(project, env, "lock")
                plain_dir = os.path.join(work, f"t15l-prompt-{order}-plain")
                t15l_write(plain_dir, "plain", plain)
                path = os.path.join(project, "quickpack.yaml")
                with open(path) as f:
                    head, first = f.read().split("libs:\n")
                second = f"  plain:\n    source: path\n    path: {plain_dir}\n"
                with open(path, "w") as f:
                    f.write(head + "libs:\n" + (second + first if order == "signed-first" else first + second))
                rc, said, answered = on_terminal(project, env, "lock")
                assert answered, said
                assert rc == 0, (order, said)
                results.append(sorted(re.findall(r"^\s+(?:commit|tag|archive_sha256): .*$", t15l_lock_text(project), re.M)))
                # The next command knows the publisher.
                t15l_run(project, env, "update", refused=no_signed)
            assert results[0] == results[1], results

        t15l_case("a yes at the trust prompt, both orders", prompt_in_both_orders)

        # `qpk approve` gives no permit for files that one of the dependencies may not have.
        def approve(order):
            edges = [t15l_edge("pkg-four", f"rev: {three_head}"), t15l_edge("pkg-four", 'version: "^0.1.0"')]
            inner = ""
            for i, edge in enumerate(edges if order == "named-first" else edges[::-1]):
                folder = os.path.join(work, f"t15l-approve-{order}-part-{i}")
                t15l_write(folder, f"part-{i}", edge)
                inner += f"  part-{i}:\n    source: path\n    path: {folder}\n"
            project = t15l_project(f"approve-{order}", inner)
            t15l_run(project, unknown, "lock")
            t15l_run(project, known, "approve", "--update", "local-0", refused=("refusing 'pkg-four' from 'demo/monorepo'",))
            t15l_run(project, unknown, "approve", "--update", "local-0")

        for order in ("named-first", "range-first"):
            t15l_case(f"approve, {order}", lambda o=order: approve(o))

        # Without the lock's digest the store must not serve the range either.
        def stored():
            project = t15k_range("store-pinned")
            path = os.path.join(project, "quickpack.yaml")
            with open(path) as f:
                text = f.read()
            with open(path, "w") as f:
                f.write(text.replace('version: "^0.1.0"', f"rev: {tagonly_head}"))
            t15l_run(project, known, "lock")
            with open(path, "w") as f:
                f.write(text)
            t15l_run(project, known, "lock", refused=no_signed)

        t15l_case("files in the shared store", stored)

        assert not fails, f"T15l failed: {fails}"
        print("PASS T15l (#1550): reused files meet the rule of each dependency, in every order")

        # ── T16 (#1808): Auto-built source archive passes same ODB comparison as --source-archive ──
        # In-tree `.gitattributes` `export-ignore` and `export-subst` must fail closed BEFORE
        # any tag or release is created; a non-mutating `.gitattributes` publishes cleanly.
        for slug_tag, pkg_name, attr_body, expect_substr in [
            ("pkg-attr-ignore-v0.1.0", "pkg-attr-ignore", "needed.txt export-ignore\n", "missing committed package file 'needed.txt'"),
            ("pkg-attr-subst-v0.1.0", "pkg-attr-subst", "subst.txt export-subst\n", "file 'subst.txt' differs from the tagged commit"),
        ]:
            pdir = os.path.join(repo_dir, "packages", pkg_name)
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "quickpack.yaml"), "w") as f:
                f.write(f"package:\n  name: {pkg_name}\n  version: 0.1.0\n  license: Apache-2.0\n")
            with open(os.path.join(pdir, "needed.txt"), "w") as f:
                f.write("keep-me\n")
            with open(os.path.join(pdir, "subst.txt"), "w") as f:
                f.write("commit=$Format:%H$\n")
            with open(os.path.join(pdir, ".gitattributes"), "w") as f:
                f.write(attr_body)
            run_cmd(["git", "add", "-A"], cwd=repo_dir)
            run_cmd(["git", "commit", "-m", f"add {pkg_name} for #1808"], cwd=repo_dir)
            run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)

            r_bad_attr = run_cmd(
                [qpk, "publish", "--apply", "--yes", "--package", pkg_name],
                cwd=repo_dir,
                env=base_env,
                check=False,
            )
            assert r_bad_attr.returncode != 0, f"expected #1808 refusal for {pkg_name}:\n{r_bad_attr.stdout}\n{r_bad_attr.stderr}"
            assert expect_substr in r_bad_attr.stderr, (
                f"expected {expect_substr!r} in stderr for {pkg_name}:\n{r_bad_attr.stderr}"
            )
            assert slug_tag not in state.releases, f"refused {pkg_name} must not create release"
            r_tag_chk = run_cmd(["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{slug_tag}"], cwd=repo_dir, check=False)
            assert r_tag_chk.returncode != 0, f"refused {pkg_name} must not create local tag {slug_tag}"

        # Control: harmless `.gitattributes` that does not alter archive bytes still publishes cleanly.
        pdir_ok = os.path.join(repo_dir, "packages/pkg-attr-safe")
        os.makedirs(pdir_ok, exist_ok=True)
        with open(os.path.join(pdir_ok, "quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-attr-safe\n  version: 0.1.0\n  license: Apache-2.0\n")
        with open(os.path.join(pdir_ok, "data.txt"), "w") as f:
            f.write("exact-bytes\n")
        with open(os.path.join(pdir_ok, ".gitattributes"), "w") as f:
            f.write("*.txt diff=default\n")
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-attr-safe for #1808 control"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
        r_ok_attr = run_cmd(
            [qpk, "publish", "--apply", "--yes", "--package", "pkg-attr-safe"],
            cwd=repo_dir,
            env=base_env,
        )
        assert "published pkg-attr-safe-v0.1.0" in r_ok_attr.stdout, r_ok_attr.stdout
        print("PASS T16 (#1808): auto-built source archive rejects .gitattributes export-ignore/export-subst before tag/release and accepts non-mutating .gitattributes")

        # ── T17 (#1865): Concurrent `qpk trust` writers & undecodable-key consistent refusal ──
        t17_home = os.path.join(work, "t17-trust-home")
        os.makedirs(t17_home, exist_ok=True)
        t17_env = base_env.copy()
        t17_env["HOME"] = t17_home
        t17_env.pop("XDG_CONFIG_HOME", None)
        run_cmd([qpk, "trust", "add", "evict-me", ssh_sign_pub], env=t17_env)
        procs = [
            subprocess.Popen(
                [qpk, "trust", "add", f"pub-{i}", ssh_sign_pub if i % 2 == 0 else ssh_other_pub],
                env=t17_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for i in range(6)
        ]
        procs.append(
            subprocess.Popen(
                [qpk, "trust", "remove", "evict-me"],
                env=t17_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
        for p in procs:
            out_s, err_s = p.communicate(timeout=300)
            assert p.returncode == 0, f"concurrent qpk trust failed (rc={p.returncode}): {out_s}\n{err_s}"
        listed_t17 = run_cmd([qpk, "trust", "list"], env=t17_env).stdout
        for i in range(6):
            assert f"pub-{i}\t" in listed_t17, f"lost concurrent entry pub-{i}:\n{listed_t17}"
        assert "evict-me\t" not in listed_t17, f"removed entry evict-me reappeared:\n{listed_t17}"

        # Corrupt one line with valid base64 that is not a decodable SSH key:
        # EVERY reader (`trust list`, `trust remove`, `trust remove --fingerprint`) must refuse with line number.
        as_t17 = os.path.join(t17_home, ".config/qpk/allowed_signers")
        with open(as_t17, "a", encoding="utf-8") as af:
            af.write("corrupt ssh-ed25519 AAAAAAAAAAAAAAAAAAAAAAAA\n")
        for cmd_args in [
            [qpk, "trust", "list"],
            [qpk, "trust", "remove", "pub-0"],
            [qpk, "trust", "remove", "pub-0", "--fingerprint", ssh_sign_fp],
        ]:
            r_cor = run_cmd(cmd_args, env=t17_env, check=False)
            assert r_cor.returncode != 0, f"expected undecodable key refusal for {cmd_args}"
            assert "line 7" in r_cor.stderr and "undecodable SSH public key" in r_cor.stderr, r_cor.stderr

        print("PASS T17 (#1865): concurrent qpk trust writers, undecodable key refusal")

        # ── T18 (#1784 PR B): `source_only: true` skipped on ready-built install, walked on --from-source ──
        pdir_so_rt = os.path.join(repo_dir, "packages/pkg-so-rt")
        os.makedirs(pdir_so_rt, exist_ok=True)
        with open(os.path.join(pdir_so_rt, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: pkg-so-rt\n"
                "  version: 0.1.0\n"
                "  kind: lib\n"
                "  license: Apache-2.0\n"
            )
        pdir_so = os.path.join(repo_dir, "packages/pkg-so-pb")
        os.makedirs(pdir_so, exist_ok=True)
        so_manifest = (
            "package:\n"
            "  name: pkg-so-pb\n"
            "  version: 0.1.0\n"
            "  kind: lib\n"
            "  license: Apache-2.0\n"
            "bin:\n"
            "  so-tool: bin/so-tool\n"
            "scripts:\n"
            "  build: \"echo built-from-source > built.marker\"\n"
            "libs:\n"
            "  untagged-build-lib:\n"
            "    source: github\n"
            "    repo: demo/monorepo\n"
            "    subdir: packages/untagged-build-lib\n"
            "    version: \"^9.9.9\"\n"
            "    endpoints: [cpu]\n"
            "    source_only: true\n"
            "  pkg-so-rt:\n"
            "    source: github\n"
            "    repo: demo/monorepo\n"
            "    subdir: packages/pkg-so-rt\n"
            "    version: \"^0.1.0\"\n"
            "    endpoints: [cpu]\n"
        )
        with open(os.path.join(pdir_so, "quickpack.yaml"), "w") as f:
            f.write(so_manifest)
        os.makedirs(os.path.join(pdir_so, "bin"), exist_ok=True)
        with open(os.path.join(pdir_so, "bin/so-tool"), "w") as f:
            f.write("#!/bin/sh\necho ok\n")
        os.chmod(os.path.join(pdir_so, "bin/so-tool"), 0o755)
        pdir_untagged = os.path.join(repo_dir, "packages/untagged-build-lib")
        os.makedirs(pdir_untagged, exist_ok=True)
        with open(os.path.join(pdir_untagged, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: untagged-build-lib\n"
                "  version: 0.1.0\n"
                "  publish: false\n"
                "  kind: lib\n"
                "  license: Apache-2.0\n"
            )
        pdir_so_missing = os.path.join(repo_dir, "packages/pkg-so-missing")
        os.makedirs(os.path.join(pdir_so_missing, "bin"), exist_ok=True)
        so_missing_manifest = (
            "package:\n"
            "  name: pkg-so-missing\n"
            "  version: 0.1.0\n"
            "  kind: lib\n"
            "  license: Apache-2.0\n"
            "bin:\n"
            "  so-missing-tool: bin/so-missing-tool\n"
            "libs:\n"
            "  missing-ext-dep:\n"
            "    source: github\n"
            "    repo: demo/monorepo\n"
            "    version: \"^8.8.8\"\n"
            "    endpoints: [cpu]\n"
        )
        with open(os.path.join(pdir_so_missing, "quickpack.yaml"), "w") as f:
            f.write(so_missing_manifest)
        with open(os.path.join(pdir_so_missing, "bin/so-missing-tool"), "w") as f:
            f.write("#!/bin/sh\necho ok\n")
        os.chmod(os.path.join(pdir_so_missing, "bin/so-missing-tool"), 0o755)
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-so-pb and pkg-so-missing for #1784 PR B"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)

        def make_so_prebuilt(pkg_name: str, bin_rel: str, manifest_text: str, files={}):
            st_dir = os.path.join(work, f"so-pb-stage-{pkg_name}-{hashlib.sha256(manifest_text.encode()).hexdigest()[:8]}")
            os.makedirs(os.path.join(st_dir, os.path.dirname(bin_rel)), exist_ok=True)
            with open(os.path.join(st_dir, "quickpack.yaml"), "w") as f:
                f.write(manifest_text)
            with open(os.path.join(st_dir, "LICENSE"), "w") as f:
                f.write(APACHE_TEXT)
            for rel, text in files.items():
                with open(os.path.join(st_dir, rel), "w") as f:
                    f.write(text)
            bpath = os.path.join(st_dir, bin_rel)
            shutil.copyfile(os.path.join(pb_stage, "zig-out/bin/pkg-prebuilt-cli"), bpath)
            os.chmod(bpath, 0o755)
            bsha = hashlib.sha256(open(bpath, "rb").read()).hexdigest()
            aname = f"{pkg_name}-0.1.0-{host_plat}.tar.gz"
            atar = os.path.join(st_dir, aname)
            run_cmd(["tar", "-C", st_dir, "-czf", atar, "LICENSE", "quickpack.yaml", bin_rel, *files])
            asha = hashlib.sha256(open(atar, "rb").read()).hexdigest()
            mobj = {
                "schema": 1,
                "kind": "prebuilt",
                "name": aname,
                "sha256": asha,
                "os": host_os,
                "arch": host_arch,
                "binaries": [{"path": bin_rel, "sha256": bsha}],
                "toolchain": {"zig": "0.17.1"},
            }
            if host_os == "macos":
                mobj["min_os"] = "15.0"
            mpath = os.path.join(st_dir, f"{aname}.meta.json")
            with open(mpath, "w") as f:
                json.dump(mobj, f)
            return atar, mpath

        # B2: `qpk publish --check` refuses a prebuilt archive whose manifest declares a
        # non-source_only same-repo `publish: false` sibling (single owner in qpk publish, no Python reader).
        bad_so_manifest = so_manifest.replace("    source_only: true\n", "")
        bad_so_tar, bad_so_meta = make_so_prebuilt("pkg-so-pb", "bin/so-tool", bad_so_manifest)
        r_bad_pub = run_cmd(
            [qpk, "publish", "--check", "--package", "pkg-so-pb", "--asset", f"{bad_so_tar}={bad_so_meta}"],
            cwd=repo_dir,
            env=base_env,
            check=False,
        )
        assert r_bad_pub.returncode != 0 and "source_only: true" in r_bad_pub.stderr and "untagged-build-lib" in r_bad_pub.stderr, (
            f"B2 publish --check must refuse non-source_only publish:false sibling: rc={r_bad_pub.returncode}\n{r_bad_pub.stderr}"
        )

        # An archive must hold each file that its manifest names for a dependency that users install.
        no_file_tar, no_file_meta = make_so_prebuilt("pkg-so-pb", "bin/so-tool", so_manifest + "    patches: [gone.patch]\n")
        r_no_file = run_cmd(
            [qpk, "publish", "--check", "--package", "pkg-so-pb", "--asset", f"{no_file_tar}={no_file_meta}"],
            cwd=repo_dir,
            env=base_env,
            check=False,
        )
        assert r_no_file.returncode != 0 and "names the file 'gone.patch'" in r_no_file.stderr, (
            f"publish --check must refuse an archive without a named file: rc={r_no_file.returncode}\n{r_no_file.stderr}"
        )

        # Publish pkg-so-rt (runtime dep signed with ssh_sign_priv so demo trust verifies both).
        r_pub_so_rt = run_cmd(
            [qpk, "publish", "--apply", "--yes", "--package", "pkg-so-rt", "--sign-key", ssh_sign_priv],
            cwd=repo_dir,
            env=base_env,
        )
        assert "published pkg-so-rt-v0.1.0" in r_pub_so_rt.stdout, r_pub_so_rt.stdout

        # Publish pkg-so-pb (package-root auto-built source archive + signed ready-built asset).
        so_pb_tar, so_meta_path = make_so_prebuilt("pkg-so-pb", "bin/so-tool", so_manifest)
        run_cmd(
            [qpk, "publish", "--check", "--package", "pkg-so-pb", "--asset", f"{so_pb_tar}={so_meta_path}"],
            cwd=repo_dir,
            env=base_env,
        )
        r_pub_so = run_cmd(
            [
                qpk, "publish", "--apply", "--yes", "--package", "pkg-so-pb",
                "--asset", f"{so_pb_tar}={so_meta_path}",
                "--sign-key", ssh_sign_priv,
            ],
            cwd=repo_dir,
            env=base_env,
        )
        assert "published pkg-so-pb-v0.1.0" in r_pub_so.stdout, r_pub_so.stdout

        # Also publish pkg-so-missing (B3: ready-built package omitting source_only on an untagged dep).
        so_miss_tar, so_miss_meta = make_so_prebuilt("pkg-so-missing", "bin/so-missing-tool", so_missing_manifest)
        r_pub_miss = run_cmd(
            [
                qpk, "publish", "--apply", "--yes", "--package", "pkg-so-missing",
                "--asset", f"{so_miss_tar}={so_miss_meta}",
                "--sign-key", ssh_sign_priv,
            ],
            cwd=repo_dir,
            env=base_env,
        )
        assert "published pkg-so-missing-v0.1.0" in r_pub_miss.stdout, r_pub_miss.stdout

        so_consumer_yaml = (
            "package:\n"
            "  name: consumer-t18-pb\n"
            "  version: 0.1.0\n"
            "  license: Apache-2.0\n"
            "libs:\n"
            "  pkg-so-pb:\n"
            "    source: github\n"
            "    repo: demo/monorepo\n"
            "    subdir: packages/pkg-so-pb\n"
            "    version: \"^0.1.0\"\n"
        )
        t18_env = t14_env.copy()
        t18_env["QUICKPACK_HOME"] = os.path.join(work, "t18-qpk-home")
        os.makedirs(t18_env["QUICKPACK_HOME"], exist_ok=True)
        run_cmd([qpk, "trust", "add", "demo", ssh_sign_pub], env=t18_env)

        # Row 1: lock + install + warm `--frozen` (preflight uses single skipsSourceOnlyChild predicate).
        c_so_pb = os.path.join(work, "consumer-t18-pb")
        os.makedirs(c_so_pb, exist_ok=True)
        with open(os.path.join(c_so_pb, "quickpack.yaml"), "w") as f:
            f.write(so_consumer_yaml)
        run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=c_so_pb, env=t18_env)
        lock_so_pb = open(os.path.join(c_so_pb, "quickpack.lock")).read()
        assert "pkg-so-pb:" in lock_so_pb, lock_so_pb
        assert "pkg-so-rt:" in lock_so_pb, f"non-source_only runtime dep pkg-so-rt must still be walked:\n{lock_so_pb}"
        assert "untagged-build-lib:" not in lock_so_pb, f"source_only dep must be skipped:\n{lock_so_pb}"
        run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=c_so_pb, env=t18_env)
        assert not os.path.exists(os.path.join(c_so_pb, ".quickpack/libs/untagged-build-lib"))
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_so_pb, env=t18_env)

        # Row 3a: warm `--offline` replay.
        run_cmd([qpk, "install", "--offline", "--endpoint", "cpu"], cwd=c_so_pb, env=t18_env)

        # Row 2: cold `--frozen` replay (clean project + fresh QUICKPACK_HOME).
        t18_cold_env = t14_env.copy()
        t18_cold_env["QUICKPACK_HOME"] = os.path.join(work, "t18-cold-home")
        os.makedirs(t18_cold_env["QUICKPACK_HOME"], exist_ok=True)
        run_cmd([qpk, "trust", "add", "demo", ssh_sign_pub], env=t18_cold_env)
        run_cmd([qpk, "clean"], cwd=c_so_pb, env=t18_cold_env)
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_so_pb, env=t18_cold_env)

        # Row 4: `qpk update pkg-so-pb`.
        run_cmd([qpk, "update", "pkg-so-pb", "--endpoint", "cpu"], cwd=c_so_pb, env=t18_env)
        lock_after_upd = open(os.path.join(c_so_pb, "quickpack.lock")).read()
        assert "untagged-build-lib:" not in lock_after_upd and "pkg-so-rt:" in lock_after_upd, lock_after_upd

        # Row 5 + Row 3b: no-match host (D3 lock equality, --frozen and cold --offline refuse).
        so_rel_json_path = state.asset_path("pkg-so-pb-v0.1.0", "release.json")
        so_sums_path = state.asset_path("pkg-so-pb-v0.1.0", "SHA256SUMS")
        so_sig_path = state.asset_path("pkg-so-pb-v0.1.0", "SHA256SUMS.sig")
        orig_so_rel = open(so_rel_json_path, "rb").read()
        orig_so_sums = open(so_sums_path, "rb").read()
        orig_so_sig = open(so_sig_path, "rb").read()
        try:
            other_os = "linux" if host_os == "macos" else "macos"
            so_rel_mut = json.loads(orig_so_rel.decode("utf-8"))
            for a_ent in so_rel_mut["assets"]:
                if a_ent.get("kind") == "prebuilt":
                    a_ent["os"] = other_os
                    if other_os == "linux":
                        a_ent.pop("min_os", None)
                    else:
                        a_ent["min_os"] = "15.0"
            mut_bytes = (json.dumps(so_rel_mut, indent=2) + "\n").encode("utf-8")
            with open(so_rel_json_path, "wb") as f:
                f.write(mut_bytes)
            mut_sha = hashlib.sha256(mut_bytes).hexdigest()
            new_sums_lines = []
            for ln in orig_so_sums.decode("utf-8").splitlines():
                if ln.endswith("  release.json"):
                    new_sums_lines.append(f"{mut_sha}  release.json")
                else:
                    new_sums_lines.append(ln)
            with open(so_sums_path, "wb") as f:
                f.write(("\n".join(new_sums_lines) + "\n").encode("utf-8"))
            if os.path.exists(so_sig_path):
                os.remove(so_sig_path)
            run_cmd(["ssh-keygen", "-Y", "sign", "-f", ssh_sign_priv, "-n", "qpk-release", so_sums_path])

            c_so_nm = os.path.join(work, "consumer-t18-nomatch")
            os.makedirs(c_so_nm, exist_ok=True)
            with open(os.path.join(c_so_nm, "quickpack.yaml"), "w") as f:
                f.write(so_consumer_yaml)
            nm_t18_env = t14_env.copy()
            nm_t18_env["QUICKPACK_HOME"] = os.path.join(work, "t18-nomatch-home")
            os.makedirs(nm_t18_env["QUICKPACK_HOME"], exist_ok=True)
            run_cmd([qpk, "trust", "add", "demo", ssh_sign_pub], env=nm_t18_env)
            run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=c_so_nm, env=nm_t18_env)
            lock_so_nm = open(os.path.join(c_so_nm, "quickpack.lock")).read()
            assert lock_so_nm == lock_so_pb, f"D3 lockfiles diverged between ready-built and no-match hosts:\n--- PB ---\n{lock_so_pb}\n--- NM ---\n{lock_so_nm}"

            r_nm_frozen = run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_so_nm, env=nm_t18_env, check=False)
            assert (
                r_nm_frozen.returncode != 0
                and "has no ready-built release asset available" in r_nm_frozen.stderr
                and "untagged-build-lib" in r_nm_frozen.stderr
                and "`qpk lock --endpoint cpu --from-source` or `qpk update --endpoint cpu --from-source pkg-so-pb`" in r_nm_frozen.stderr
                and "qpk install --from-source" not in r_nm_frozen.stderr
                and "UnboundEdge" not in r_nm_frozen.stderr
            ), f"expected B1 refusal on no-match host: rc={r_nm_frozen.returncode}\n{r_nm_frozen.stderr}"
            assert not os.path.exists(os.path.join(c_so_nm, ".quickpack/libs/pkg-so-pb/built.marker"))

            # Row 3b (B1-r): cold `--offline` on no-match host (store/src populated) MUST also refuse with B1 message!
            run_cmd([qpk, "clean"], cwd=c_so_nm, env=nm_t18_env)
            r_nm_off = run_cmd([qpk, "install", "--offline", "--endpoint", "cpu"], cwd=c_so_nm, env=nm_t18_env, check=False)
            assert (
                r_nm_off.returncode != 0
                and "an online install fetches the ready-built asset" in r_nm_off.stderr
                and "untagged-build-lib" in r_nm_off.stderr
                and "`qpk lock --endpoint cpu --from-source` or `qpk update --endpoint cpu --from-source pkg-so-pb`" in r_nm_off.stderr
                and "qpk install --from-source" not in r_nm_off.stderr
                and "UnboundEdge" not in r_nm_off.stderr
            ), f"expected B1-r refusal on cold --offline (no-match host): rc={r_nm_off.returncode}\n{r_nm_off.stderr}"
            assert not os.path.exists(os.path.join(c_so_nm, ".quickpack/libs/pkg-so-pb/built.marker"))
        finally:
            with open(so_rel_json_path, "wb") as f:
                f.write(orig_so_rel)
            with open(so_sums_path, "wb") as f:
                f.write(orig_so_sums)
            with open(so_sig_path, "wb") as f:
                f.write(orig_so_sig)

        # Row 3c: cold `--offline` on matching host (store/src populated).
        run_cmd([qpk, "clean"], cwd=c_so_pb, env=nm_t18_env)
        r_pb_off = run_cmd([qpk, "install", "--offline", "--endpoint", "cpu"], cwd=c_so_pb, env=nm_t18_env, check=False)
        assert (
            r_pb_off.returncode != 0
            and "an online install fetches the ready-built asset" in r_pb_off.stderr
            and "untagged-build-lib" in r_pb_off.stderr
            and "`qpk lock --endpoint cpu --from-source` or `qpk update --endpoint cpu --from-source pkg-so-pb`" in r_pb_off.stderr
            and "qpk install --from-source" not in r_pb_off.stderr
            and "UnboundEdge" not in r_pb_off.stderr
        ), f"expected B1-r refusal on cold --offline (matching host): rc={r_pb_off.returncode}\n{r_pb_off.stderr}"
        assert not os.path.exists(os.path.join(c_so_pb, ".quickpack/libs/pkg-so-pb/built.marker"))

        # Row 3d: `QPK_GITHUB_API_URL=off` cold install against `.prebuilt` lock.
        apioff_env = t18_env.copy()
        apioff_env["QPK_GITHUB_API_URL"] = "off"
        apioff_env["QUICKPACK_HOME"] = os.path.join(work, "t18-apioff-home")
        os.makedirs(apioff_env["QUICKPACK_HOME"], exist_ok=True)
        run_cmd([qpk, "trust", "add", "demo", ssh_sign_pub], env=apioff_env)
        run_cmd([qpk, "clean"], cwd=c_so_pb, env=apioff_env)
        r_apioff = run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=c_so_pb, env=apioff_env, check=False)
        assert (
            r_apioff.returncode != 0
            and "an online install fetches the ready-built asset" in r_apioff.stderr
            and "untagged-build-lib" in r_apioff.stderr
            and "`qpk lock --endpoint cpu --from-source` or `qpk update --endpoint cpu --from-source pkg-so-pb`" in r_apioff.stderr
            and "qpk install --from-source" not in r_apioff.stderr
            and "UnboundEdge" not in r_apioff.stderr
        ), f"expected B1-r refusal on QPK_GITHUB_API_URL=off: rc={r_apioff.returncode}\n{r_apioff.stderr}"
        assert not os.path.exists(os.path.join(c_so_pb, ".quickpack/libs/pkg-so-pb/built.marker"))

        # Row 3e: untrusted third-party publisher fallback.
        untrusted_env = t14_env.copy()
        untrusted_env["HOME"] = os.path.join(work, "t18-untrusted-user-home")
        os.makedirs(untrusted_env["HOME"], exist_ok=True)
        untrusted_env["QUICKPACK_HOME"] = os.path.join(work, "t18-untrusted-home")
        os.makedirs(untrusted_env["QUICKPACK_HOME"], exist_ok=True)
        run_cmd([qpk, "clean"], cwd=c_so_pb, env=untrusted_env)
        r_untrusted = run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_so_pb, env=untrusted_env, check=False)
        assert (
            r_untrusted.returncode != 0
            and "has no ready-built release asset available" in r_untrusted.stderr
            and "untagged-build-lib" in r_untrusted.stderr
            and "`qpk lock --endpoint cpu --from-source` or `qpk update --endpoint cpu --from-source pkg-so-pb`" in r_untrusted.stderr
            and "qpk install --from-source" not in r_untrusted.stderr
            and "UnboundEdge" not in r_untrusted.stderr
        ), f"expected B1-r refusal on untrusted publisher fallback: rc={r_untrusted.returncode}\n{r_untrusted.stderr}"
        assert not os.path.exists(os.path.join(c_so_pb, ".quickpack/libs/pkg-so-pb/built.marker"))

        # Restore c_so_pb online install so state stays clean.
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_so_pb, env=t18_env)

        # Row 6: `--from-source` on the EXACT SAME GitHub dependency walks `source_only: true` dep!
        c_so_src = os.path.join(work, "consumer-t18-src")
        os.makedirs(c_so_src, exist_ok=True)
        with open(os.path.join(c_so_src, "quickpack.yaml"), "w") as f:
            f.write(so_consumer_yaml)
        r_so_src = run_cmd([qpk, "lock", "--local", "--endpoint", "cpu", "--from-source"], cwd=c_so_src, env=t18_env, check=False)
        assert r_so_src.returncode != 0 and "untagged-build-lib" in r_so_src.stderr, (
            f"--from-source on github dep must walk source_only dep: rc={r_so_src.returncode}\n{r_so_src.stderr}"
        )

        # Row 7: ready-built package at depth 2 (`consumer -> mid-lib -> pkg-so-pb -> untagged-build-lib`).
        mid_dir = os.path.join(work, "mid-lib-t18")
        os.makedirs(mid_dir, exist_ok=True)
        with open(os.path.join(mid_dir, "LICENSE"), "w") as f:
            f.write(APACHE_TEXT)
        with open(os.path.join(mid_dir, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: mid-lib\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "libs:\n"
                "  pkg-so-pb:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-so-pb\n"
                "    version: \"^0.1.0\"\n"
            )
        c_so_d2 = os.path.join(work, "consumer-t18-depth2")
        os.makedirs(c_so_d2, exist_ok=True)
        with open(os.path.join(c_so_d2, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: consumer-t18-d2\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "libs:\n"
                "  mid-lib:\n"
                "    source: path\n"
                f"    path: {mid_dir}\n"
            )
        run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=c_so_d2, env=t18_env)
        lock_d2 = open(os.path.join(c_so_d2, "quickpack.lock")).read()
        assert "pkg-so-pb:" in lock_d2 and "pkg-so-rt:" in lock_d2 and "untagged-build-lib:" not in lock_d2, lock_d2
        run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=c_so_d2, env=t18_env)
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_so_d2, env=t18_env)

        # Row 8 (B3): ready-built package missing `source_only: true` emits clear requester + publisher fix message.
        c_so_miss = os.path.join(work, "consumer-t18-missing-flag")
        os.makedirs(c_so_miss, exist_ok=True)
        with open(os.path.join(c_so_miss, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: consumer-t18-missing\n"
                "  version: 0.1.0\n"
                "  license: Apache-2.0\n"
                "libs:\n"
                "  pkg-so-missing:\n"
                "    source: github\n"
                "    repo: demo/monorepo\n"
                "    subdir: packages/pkg-so-missing\n"
                "    version: \"^0.1.0\"\n"
            )
        r_miss = run_cmd([qpk, "lock", "--local", "--endpoint", "cpu"], cwd=c_so_miss, env=t18_env, check=False)
        assert (
            r_miss.returncode != 0
            and "ready-built package 'pkg-so-missing'" in r_miss.stderr
            and "missing-ext-dep" in r_miss.stderr
            and "source_only: true" in r_miss.stderr
        ), f"expected B3 ready-built requester diagnostic: rc={r_miss.returncode}\n{r_miss.stderr}"

        print("PASS T18 (#1784 PR B): lock/install/warm+cold --frozen/--offline/update/no-match/from-source/depth-2 + B2 publish & B3 diagnostics")

        # ── T19 (#1810): single-owner validator rejects +build and >128-char derived names in --check and --apply ──
        long_pkg_name = "p" * 115
        for pkg_dir_name, pkg_name, pkg_ver, expect_substr in [
            ("pkg-build-meta", "pkg-build-meta", "0.1.0+build.1", "SemVer +build metadata is not allowed"),
            ("pkg-long-name", long_pkg_name, "0.1.0", "is too long (135 bytes; max 128 bytes)"),
        ]:
            pdir = os.path.join(repo_dir, "packages", pkg_dir_name)
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "quickpack.yaml"), "w") as f:
                f.write(f"package:\n  name: {pkg_name}\n  version: {pkg_ver}\n  license: Apache-2.0\n")
            run_cmd(["git", "add", "-A"], cwd=repo_dir)
            run_cmd(["git", "commit", "-m", f"add {pkg_dir_name} for #1810"], cwd=repo_dir)
            run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
            for mode_args in (["--check"], ["--apply", "--yes"]):
                r_ref = run_cmd(
                    [qpk, "publish", *mode_args, "--package", pkg_name],
                    cwd=repo_dir,
                    env=base_env,
                    check=False,
                )
                assert r_ref.returncode != 0 and expect_substr in r_ref.stderr, (
                    f"expected #1810 refusal for {pkg_name} {mode_args}: rc={r_ref.returncode}\n{r_ref.stderr}"
                )
            tag_name = f"{pkg_name}-v{pkg_ver}"
            assert tag_name not in state.releases, f"refused {pkg_name} must not create release"
            r_tag_chk = run_cmd(["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{tag_name}"], cwd=repo_dir, check=False)
            assert r_tag_chk.returncode != 0, f"refused {pkg_name} must not create local tag"

        # B1+B3: already-published release with +build version (safe source_archive) or >128-char
        # source_archive refuses at install with a clear diagnostic naming tag, field, bad value,
        # rule, and republish guidance (never bare `error: CommandFailed`).
        pb_rel_json_p = state.asset_path("pkg-prebuilt-v0.1.0", "release.json")
        pb_sums_p = state.asset_path("pkg-prebuilt-v0.1.0", "SHA256SUMS")
        pb_sig_p = state.asset_path("pkg-prebuilt-v0.1.0", "SHA256SUMS.sig")
        orig_pb_rel = open(pb_rel_json_p, "rb").read()
        orig_pb_sums = open(pb_sums_p, "rb").read()
        orig_pb_sig = open(pb_sig_p, "rb").read()
        try:
            t19_c = os.path.join(work, "consumer-t19-diag")
            os.makedirs(t19_c, exist_ok=True)
            shutil.copyfile(os.path.join(consumer_t14, "quickpack.yaml"), os.path.join(t19_c, "quickpack.yaml"))
            t19_env = t14_env.copy()
            t19_env["QUICKPACK_HOME"] = os.path.join(work, "t19-qpk-home")
            os.makedirs(t19_env["QUICKPACK_HOME"], exist_ok=True)

            for mut_kind, mut_fn, expect_fields in [
                (
                    "plus-build-version",
                    lambda obj: obj.update({"version": "0.1.0+build.1"}),
                    ("pkg-prebuilt-v0.1.0", "invalid version '0.1.0+build.1'", "1..128 ASCII", "republish without +build"),
                ),
                (
                    "long-source-archive",
                    lambda obj: obj.update({"source_archive": ("x" * 125) + ".tar.gz"}),
                    ("pkg-prebuilt-v0.1.0", "invalid source_archive", "1..128 ASCII", "republish with a shorter"),
                ),
            ]:
                mut_obj = json.loads(orig_pb_rel.decode("utf-8"))
                mut_fn(mut_obj)
                mut_b = (json.dumps(mut_obj, indent=2) + "\n").encode("utf-8")
                with open(pb_rel_json_p, "wb") as f:
                    f.write(mut_b)
                mut_sha = hashlib.sha256(mut_b).hexdigest()
                sums_lines = [
                    f"{mut_sha}  release.json" if ln.endswith("  release.json") else ln
                    for ln in orig_pb_sums.decode("utf-8").splitlines()
                ]
                with open(pb_sums_p, "wb") as f:
                    f.write(("\n".join(sums_lines) + "\n").encode("utf-8"))
                if os.path.exists(pb_sig_p):
                    os.remove(pb_sig_p)
                run_cmd(["ssh-keygen", "-Y", "sign", "-f", ssh_sign_priv, "-n", "qpk-release", pb_sums_p])

                r_inst_bad = run_cmd([qpk, "lock", "--local", "--endpoint", "cpu"], cwd=t19_c, env=t19_env, check=False)
                assert r_inst_bad.returncode != 0, f"expected install refusal for {mut_kind}"
                for needle in expect_fields:
                    assert needle in r_inst_bad.stderr, (
                        f"missing {needle!r} in stderr for {mut_kind}:\n{r_inst_bad.stderr}"
                    )
        finally:
            with open(pb_rel_json_p, "wb") as f:
                f.write(orig_pb_rel)
            with open(pb_sums_p, "wb") as f:
                f.write(orig_pb_sums)
            with open(pb_sig_p, "wb") as f:
                f.write(orig_pb_sig)

        print("PASS T19 (#1810): publish --check/--apply and install share single-owner version/asset validation with clear diagnostics")

        # ── T20 (#1807): explicit `source_layout` (`package_root` | `closure`) + legacy probe ──
        # 1. Auto-built package-root archive with vendored same-named inner dir (`zlib/zlib` hijack).
        pdir_pr = os.path.join(repo_dir, "packages/pkg-layout-pr")
        os.makedirs(os.path.join(pdir_pr, "packages/pkg-layout-pr"), exist_ok=True)
        with open(os.path.join(pdir_pr, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: pkg-layout-pr\n"
                "  version: 0.1.0\n"
                "  kind: lib\n"
                "  license: Apache-2.0\n"
            )
        with open(os.path.join(pdir_pr, "origin.txt"), "w") as f:
            f.write("real-package-root\n")
        with open(os.path.join(pdir_pr, "packages/pkg-layout-pr/quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: hijacked-inner\n"
                "  version: 0.1.0\n"
                "  kind: lib\n"
                "  license: Apache-2.0\n"
            )
        with open(os.path.join(pdir_pr, "packages/pkg-layout-pr/origin.txt"), "w") as f:
            f.write("hijacked-inner\n")

        # 2. Monorepo closure package (`packages/pkg-layout-cl` + sibling `packages/pkg-layout-helper`).
        pdir_cl = os.path.join(repo_dir, "packages/pkg-layout-cl")
        pdir_cl_h = os.path.join(repo_dir, "packages/pkg-layout-helper")
        os.makedirs(pdir_cl, exist_ok=True)
        os.makedirs(pdir_cl_h, exist_ok=True)
        with open(os.path.join(pdir_cl_h, "helper.txt"), "w") as f:
            f.write("sibling-helper-ok\n")
        with open(os.path.join(pdir_cl, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n"
                "  name: pkg-layout-cl\n"
                "  version: 0.1.0\n"
                "  kind: lib\n"
                "  license: Apache-2.0\n"
                "scripts:\n"
                "  check_helper: cat ../pkg-layout-helper/helper.txt\n"
            )
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-layout-pr and pkg-layout-cl for #1807"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)

        r_pub_pr = run_cmd(
            [qpk, "publish", "--apply", "--yes", "--package", "pkg-layout-pr", "--sign-key", ssh_sign_priv],
            cwd=repo_dir,
            env=base_env,
        )
        assert "published pkg-layout-pr-v0.1.0" in r_pub_pr.stdout, r_pub_pr.stdout
        rel_pr_json = json.loads(open(state.asset_path("pkg-layout-pr-v0.1.0", "release.json"), "rb").read().decode("utf-8"))
        assert rel_pr_json.get("source_layout") == "package_root", rel_pr_json
        assert "source_subdir" not in rel_pr_json, rel_pr_json

        # Build supplied closure tarball for pkg-layout-cl.
        cl_tar = os.path.join(work, "pkg-layout-cl-0.1.0-source.tar.gz")
        run_cmd(
            ["tar", "-C", repo_dir, "-czf", cl_tar, "LICENSE", "quickpack.yaml", "packages/pkg-layout-cl", "packages/pkg-layout-helper"],
        )
        r_pub_cl = run_cmd(
            [
                qpk, "publish", "--apply", "--yes", "--package", "pkg-layout-cl",
                "--source-archive", cl_tar, "--sign-key", ssh_sign_priv,
            ],
            cwd=repo_dir,
            env=base_env,
        )
        assert "published pkg-layout-cl-v0.1.0" in r_pub_cl.stdout, r_pub_cl.stdout
        rel_cl_json = json.loads(open(state.asset_path("pkg-layout-cl-v0.1.0", "release.json"), "rb").read().decode("utf-8"))
        assert rel_cl_json.get("source_layout") == "closure", rel_cl_json
        assert rel_cl_json.get("source_subdir") == "packages/pkg-layout-cl", rel_cl_json

        t20_home = os.path.join(work, "t20-user-home")
        os.makedirs(t20_home, exist_ok=True)
        t20_env = t14_env.copy()
        t20_env["HOME"] = t20_home
        t20_env["QUICKPACK_HOME"] = os.path.join(work, "t20-qpk-home")
        os.makedirs(t20_env["QUICKPACK_HOME"], exist_ok=True)
        run_cmd([qpk, "trust", "add", "demo", ssh_sign_pub], env=t20_env)

        # 20a: package_root blocks vendored inner folder hijack (stays at root even with dep.subdir set).
        c_pr = os.path.join(work, "consumer-t20-pr")
        os.makedirs(c_pr, exist_ok=True)
        with open(os.path.join(c_pr, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n  name: c-t20-pr\n  version: 0.1.0\n  license: Apache-2.0\n"
                "libs:\n  pkg-layout-pr:\n    source: github\n    repo: demo/monorepo\n"
                "    subdir: packages/pkg-layout-pr\n    version: \"^0.1.0\"\n"
            )
        run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=c_pr, env=t20_env)
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_pr, env=t20_env)
        assert open(os.path.join(c_pr, ".quickpack/libs/pkg-layout-pr/origin.txt")).read().strip() == "real-package-root"
        # `package.kind` and `package.header` were never part of the lock fingerprint. If they were,
        # every lock written by an earlier qpk for a project that sets them would be refused.
        with open(os.path.join(c_pr, "quickpack.yaml")) as f:
            c_pr_yaml = f.read()
        with open(os.path.join(c_pr, "quickpack.yaml"), "w") as f:
            f.write(c_pr_yaml.replace("  version: 0.1.0\n", "  version: 0.1.0\n  kind: lib\n  header: include/c.h\n", 1))
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_pr, env=t20_env)

        # 20b: closure refuses missing subdir and mismatched subdir with exact guidance.
        c_cl_nosub = os.path.join(work, "consumer-t20-cl-nosub")
        os.makedirs(c_cl_nosub, exist_ok=True)
        with open(os.path.join(c_cl_nosub, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n  name: c-t20-nosub\n  version: 0.1.0\n  license: Apache-2.0\n"
                "libs:\n  pkg-layout-cl:\n    source: github\n    repo: demo/monorepo\n"
                "    version: \"^0.1.0\"\n"
            )
        r_nosub = run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=c_cl_nosub, env=t20_env, check=False)
        assert r_nosub.returncode != 0 and "source_layout=closure (package at 'packages/pkg-layout-cl')" in r_nosub.stderr and "set subdir: packages/pkg-layout-cl" in r_nosub.stderr, r_nosub.stderr

        c_cl_badsub = os.path.join(work, "consumer-t20-cl-badsub")
        os.makedirs(c_cl_badsub, exist_ok=True)
        with open(os.path.join(c_cl_badsub, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n  name: c-t20-badsub\n  version: 0.1.0\n  license: Apache-2.0\n"
                "libs:\n  pkg-layout-cl:\n    source: github\n    repo: demo/monorepo\n"
                "    subdir: packages/wrong-dir\n    version: \"^0.1.0\"\n"
            )
        r_badsub = run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=c_cl_badsub, env=t20_env, check=False)
        assert r_badsub.returncode != 0 and "packages/wrong-dir" in r_badsub.stderr and "update subdir: packages/pkg-layout-cl" in r_badsub.stderr, r_badsub.stderr

        # 20c: closure with matching subdir + aliased dep name (`my-cl-alias`, preserving `qpk add --name`)
        # succeeds across lock/frozen/offline and preserves sibling helper + synthesized monorepo_closure adapter!
        c_cl_ok = os.path.join(work, "consumer-t20-cl-ok")
        os.makedirs(c_cl_ok, exist_ok=True)
        with open(os.path.join(c_cl_ok, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n  name: c-t20-ok\n  version: 0.1.0\n  license: Apache-2.0\n"
                "libs:\n  my-cl-alias:\n    source: github\n    repo: demo/monorepo\n"
                "    subdir: packages/pkg-layout-cl\n    version: \"^0.1.0\"\n"
            )
        run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=c_cl_ok, env=t20_env)
        lock_cl = open(os.path.join(c_cl_ok, "quickpack.lock")).read()
        assert "adapter: monorepo_closure" in lock_cl, lock_cl
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_cl_ok, env=t20_env)
        assert os.path.isfile(os.path.join(c_cl_ok, ".quickpack/libs/my-cl-alias/packages/pkg-layout-helper/helper.txt"))
        assert os.path.isfile(os.path.join(c_cl_ok, ".quickpack/libs/my-cl-alias/.quickpack-adapted.yaml"))
        run_cmd([qpk, "clean"], cwd=c_cl_ok, env=t20_env)
        run_cmd([qpk, "install", "--offline", "--endpoint", "cpu"], cwd=c_cl_ok, env=t20_env)
        assert os.path.isfile(os.path.join(c_cl_ok, ".quickpack/libs/my-cl-alias/packages/pkg-layout-helper/helper.txt"))

        # `qpk add` takes the kind from the package, not from the repository's root quickpack.yaml in the closure.
        c_cl_add = os.path.join(work, "consumer-t20-cl-add")
        os.makedirs(c_cl_add)
        with open(os.path.join(c_cl_add, "quickpack.yaml"), "w") as f:
            f.write("package:\n  name: c-t20-add\n  version: 0.1.0\n  license: Apache-2.0\n")
        run_cmd([qpk, "add", "--endpoint", "cpu", "github:demo/monorepo//packages/pkg-layout-cl@^0.1.0"], cwd=c_cl_add, env=t20_env)
        cl_add_yaml = open(os.path.join(c_cl_add, "quickpack.yaml")).read()
        assert "\nlibs:\n  pkg-layout-cl:" in cl_add_yaml, cl_add_yaml
        assert os.path.isdir(os.path.join(c_cl_add, ".quickpack/libs/pkg-layout-cl/packages/pkg-layout-cl"))

        # A closure's build command runs in the package folder and can read a sibling.
        pdir_clb = os.path.join(repo_dir, "packages/pkg-layout-build")
        os.makedirs(pdir_clb)
        with open(os.path.join(pdir_clb, "answer.c"), "w") as f:
            f.write("int cl_answer(void) { return 42; }\n")
        clb_build = "cp ../pkg-layout-helper/helper.txt marker.txt && mkdir -p out && cc -shared -fPIC answer.c -o out/libclanswer"
        with open(os.path.join(pdir_clb, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n  name: pkg-layout-build\n  version: 0.1.0\n  kind: lib\n  license: Apache-2.0\n"
                "entrypoints:\n  default:\n    library: out/libclanswer{ext}\n    symbol: cl_answer\n"
                f"    build:\n      macos: {clb_build}.dylib\n      linux: {clb_build}.so\n"
            )
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-layout-build"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
        clb_tar = os.path.join(work, "pkg-layout-build-0.1.0-source.tar.gz")
        run_cmd(["tar", "-C", repo_dir, "-czf", clb_tar, "LICENSE", "packages/pkg-layout-build", "packages/pkg-layout-helper"])
        run_cmd(
            [
                qpk, "publish", "--apply", "--yes", "--package", "pkg-layout-build",
                "--source-archive", clb_tar, "--sign-key", ssh_sign_priv,
            ],
            cwd=repo_dir,
            env=base_env,
        )
        c_clb = os.path.join(work, "consumer-t20-cl-build")
        os.makedirs(c_clb)
        with open(os.path.join(c_clb, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n  name: c-t20-build\n  version: 0.1.0\n  license: Apache-2.0\n"
                "libs:\n  pkg-layout-build:\n    source: github\n    repo: demo/monorepo\n"
                "    subdir: packages/pkg-layout-build\n    version: \"^0.1.0\"\n"
            )
        for step in (["lock", "--from-source"], ["approve", "pkg-layout-build"], ["install"], ["install", "--frozen"]):
            run_cmd([qpk, *step, "--endpoint", "cpu"], cwd=c_clb, env=t20_env)
        clb_slot = os.path.join(c_clb, ".quickpack/libs/pkg-layout-build/packages/pkg-layout-build")
        assert open(os.path.join(clb_slot, "marker.txt")).read() == "sibling-helper-ok\n"
        assert os.path.isfile(os.path.join(clb_slot, "out/libclanswer" + (".dylib" if host_os == "macos" else ".so")))

        # The paths in a consumer's `patches:` start at the root of the closure, not at the package folder.
        for pkg, path, old, new, applies in (
            ("pkg-layout-cl", "packages/pkg-layout-helper/helper.txt", "sibling-helper-ok", "sibling-patched", True),
            ("pkg-layout-build", "answer.c", "int cl_answer(void) { return 42; }", "int cl_answer(void) { return 43; }", False),
        ):
            c_cl_pt = os.path.join(work, f"consumer-t20-patch-{pkg}")
            os.makedirs(c_cl_pt)
            with open(os.path.join(c_cl_pt, "fix.patch"), "w") as f:
                f.write(f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-{old}\n+{new}\n")
            with open(os.path.join(c_cl_pt, "quickpack.yaml"), "w") as f:
                f.write(
                    "package:\n  name: c-t20-patch\n  version: 0.1.0\n  license: Apache-2.0\n"
                    f"libs:\n  {pkg}:\n    source: github\n    repo: demo/monorepo\n"
                    f"    subdir: packages/{pkg}\n    version: \"^0.1.0\"\n    patches:\n      - fix.patch\n"
                )
            r_pt = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=c_cl_pt, env=t20_env, check=False)
            assert (r_pt.returncode == 0) == applies, r_pt.stderr
            if applies:
                run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_cl_pt, env=t20_env)
                assert open(os.path.join(c_cl_pt, ".quickpack/libs", pkg, path)).read() == new + "\n"
            else:
                assert "patch error" in r_pt.stderr and "does not exist as a regular file" in r_pt.stderr, r_pt.stderr

        # An explicit consumer `adapter:` still wins over the closure's own manifest.
        c_cl_ov = os.path.join(work, "consumer-t20-cl-overlay")
        os.makedirs(c_cl_ov, exist_ok=True)
        with open(os.path.join(c_cl_ov, "quickpack.yaml"), "w") as f:
            f.write(
                "package:\n  name: c-t20-ov\n  version: 0.1.0\n  license: Apache-2.0\n"
                "libs:\n  pkg-layout-cl:\n    source: github\n    repo: demo/monorepo\n"
                "    subdir: packages/pkg-layout-cl\n    version: \"^0.1.0\"\n"
                "    adapter:\n      language: c-from-consumer\n"
            )
        r_ov = run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=c_cl_ov, env=t20_env)
        assert "using your adapter: setting instead of the package's own packages/pkg-layout-cl/quickpack.yaml" in r_ov.stderr, r_ov.stderr
        assert "adapter: overlay" in open(os.path.join(c_cl_ov, "quickpack.lock")).read()
        run_cmd([qpk, "install", "--frozen", "--endpoint", "cpu"], cwd=c_cl_ov, env=t20_env)
        assert "c-from-consumer" in open(os.path.join(c_cl_ov, ".quickpack/libs/pkg-layout-cl/.quickpack-adapted.yaml")).read()
        # It works on the package folder, as for a git source with `subdir:`.
        assert "name: pkg-layout-cl" in open(os.path.join(c_cl_ov, ".quickpack/libs/pkg-layout-cl/quickpack.yaml")).read()
        assert not os.path.exists(os.path.join(c_cl_ov, ".quickpack/libs/pkg-layout-cl/packages"))

        # 20d: Legacy release.json omitting `source_layout` resolves unique match (root or subdir) and refuses 0 matches.
        cl_rel_p = state.asset_path("pkg-layout-cl-v0.1.0", "release.json")
        cl_sums_p = state.asset_path("pkg-layout-cl-v0.1.0", "SHA256SUMS")
        cl_sig_p = state.asset_path("pkg-layout-cl-v0.1.0", "SHA256SUMS.sig")
        orig_cl_rel = open(cl_rel_p, "rb").read()
        orig_cl_sums = open(cl_sums_p, "rb").read()
        orig_cl_sig = open(cl_sig_p, "rb").read()
        try:
            def resign_cl(mut_dict):
                mb = (json.dumps(mut_dict, indent=2) + "\n").encode("utf-8")
                with open(cl_rel_p, "wb") as f:
                    f.write(mb)
                msha = hashlib.sha256(mb).hexdigest()
                lines = [
                    f"{msha}  release.json" if ln.endswith("  release.json") else ln
                    for ln in orig_cl_sums.decode("utf-8").splitlines()
                ]
                with open(cl_sums_p, "wb") as f:
                    f.write(("\n".join(lines) + "\n").encode("utf-8"))
                if os.path.exists(cl_sig_p):
                    os.remove(cl_sig_p)
                run_cmd(["ssh-keygen", "-Y", "sign", "-f", ssh_sign_priv, "-n", "qpk-release", cl_sums_p])

            leg_d = json.loads(orig_cl_rel.decode("utf-8"))
            leg_d.pop("source_layout", None)
            leg_d.pop("source_subdir", None)
            resign_cl(leg_d)

            c_leg_ok = os.path.join(work, "consumer-t20-leg-ok")
            os.makedirs(c_leg_ok, exist_ok=True)
            with open(os.path.join(c_leg_ok, "quickpack.yaml"), "w") as f:
                f.write(
                    "package:\n  name: c-t20-leg\n  version: 0.1.0\n  license: Apache-2.0\n"
                    "libs:\n  pkg-layout-cl:\n    source: github\n    repo: demo/monorepo\n"
                    "    subdir: packages/pkg-layout-cl\n    version: \"^0.1.0\"\n"
                )
            run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=c_leg_ok, env=t20_env)
            assert "adapter: monorepo_closure" in open(os.path.join(c_leg_ok, "quickpack.lock")).read()

            # Wrong package name in release.json (0 matching candidates) -> refused!
            leg_bad = dict(leg_d)
            leg_bad["package"] = "wrong-package-name"
            resign_cl(leg_bad)
            c_leg_bad = os.path.join(work, "consumer-t20-leg-bad")
            os.makedirs(c_leg_bad, exist_ok=True)
            with open(os.path.join(c_leg_bad, "quickpack.yaml"), "w") as f:
                f.write(
                    "package:\n  name: c-t20-leg-bad\n  version: 0.1.0\n  license: Apache-2.0\n"
                    "libs:\n  pkg-layout-cl:\n    source: github\n    repo: demo/monorepo\n"
                    "    subdir: packages/pkg-layout-cl\n    version: \"^0.1.0\"\n"
                )
            r_leg_bad = run_cmd([qpk, "lock", "--from-source", "--endpoint", "cpu"], cwd=c_leg_bad, env=t20_env, check=False)
            assert r_leg_bad.returncode != 0 and "wrong-package-name" in r_leg_bad.stderr, r_leg_bad.stderr
        finally:
            with open(cl_rel_p, "wb") as f:
                f.write(orig_cl_rel)
            with open(cl_sums_p, "wb") as f:
                f.write(orig_cl_sums)
            with open(cl_sig_p, "wb") as f:
                f.write(orig_cl_sig)
        print("PASS T20 (#1807): source_layout package_root|closure, hijack prevention, alias preservation, monorepo_closure offline replay, and legacy probe")

        # ── T22 (#1807): one lock for every machine. A trusts the publisher and takes the ready-built archive;
        # C does not, so it takes the source archive (a closure) ──
        both_yaml = (
            "package:\n  name: pkg-layout-both\n  version: 0.1.0\n  kind: lib\n  license: Apache-2.0\n"
            "bin:\n  both-tool: bin/both-tool\n"
            # The files that it names for its dependency are its own on both machines.
            "libs:\n  pkg-layout-pr:\n    source: github\n    repo: demo/monorepo\n    subdir: packages/pkg-layout-pr\n"
            "    version: \"^0.1.0\"\n    endpoints: [cpu]\n    patches: [fix.patch]\n"
        )
        both_files = {"fix.patch": "--- a/origin.txt\n+++ b/origin.txt\n@@ -1 +1 @@\n-real-package-root\n+patched-by-both\n"}
        pdir_both = os.path.join(repo_dir, "packages/pkg-layout-both")
        os.makedirs(pdir_both)
        with open(os.path.join(pdir_both, "quickpack.yaml"), "w") as f:
            f.write(both_yaml)
        with open(os.path.join(pdir_both, "fix.patch"), "w") as f:
            f.write(both_files["fix.patch"])
        run_cmd(["git", "add", "-A"], cwd=repo_dir)
        run_cmd(["git", "commit", "-m", "add pkg-layout-both"], cwd=repo_dir)
        run_cmd(["git", "push", "origin", "main"], cwd=repo_dir)
        both_src = os.path.join(work, "pkg-layout-both-0.1.0-source.tar.gz")
        run_cmd(["tar", "-C", repo_dir, "-czf", both_src, "LICENSE", "quickpack.yaml", "packages/pkg-layout-both", "packages/pkg-layout-helper"])

        # A ready-built archive with another quickpack.yaml is refused.
        bad_tar, bad_meta = make_so_prebuilt("pkg-layout-both", "bin/both-tool", both_yaml + "scripts:\n  extra: echo extra\n", both_files)
        r_bad_both = run_cmd(
            [
                qpk, "publish", "--check", "--package", "pkg-layout-both",
                "--source-archive", both_src, "--asset", f"{bad_tar}={bad_meta}",
            ],
            cwd=repo_dir,
            env=base_env,
            check=False,
        )
        assert r_bad_both.returncode != 0 and "differs from the package's quickpack.yaml" in r_bad_both.stderr, r_bad_both.stderr

        both_tar, both_meta = make_so_prebuilt("pkg-layout-both", "bin/both-tool", both_yaml, both_files)
        run_cmd(
            [
                qpk, "publish", "--apply", "--yes", "--package", "pkg-layout-both",
                "--source-archive", both_src, "--asset", f"{both_tar}={both_meta}", "--sign-key", ssh_sign_priv,
            ],
            cwd=repo_dir,
            env=base_env,
        )

        def both_hosts(case, sha_pin=None):
            pin = f"    sha256: \"{sha_pin}\"\n" if sha_pin else ""
            hosts = {}
            for host in ("a", "c"):
                env = t14_env.copy()
                env["HOME"] = os.path.join(work, f"t22-{case}-{host}-user")
                env["QUICKPACK_HOME"] = os.path.join(work, f"t22-{case}-{host}-home")
                env.pop("XDG_CONFIG_HOME", None)
                project = os.path.join(work, f"consumer-t22-{case}-{host}")
                for d in (env["HOME"], env["QUICKPACK_HOME"], project):
                    os.makedirs(d)
                if host == "a":
                    run_cmd([qpk, "trust", "add", "demo", ssh_sign_pub], env=env)
                with open(os.path.join(project, "quickpack.yaml"), "w") as f:
                    f.write(
                        "package:\n  name: c-t22\n  version: 0.1.0\n  license: Apache-2.0\n"
                        "libs:\n  pkg-layout-both:\n    source: github\n    repo: demo/monorepo\n"
                        "    subdir: packages/pkg-layout-both\n    version: \"^0.1.0\"\n" + pin
                    )
                hosts[host] = (project, env)

            def lock_text(host):
                with open(os.path.join(hosts[host][0], "quickpack.lock")) as f:
                    return f.read()

            for project, env in hosts.values():
                run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=project, env=env)
            locked = lock_text("a")
            assert locked == lock_text("c"), f"{case}: the lock depends on the machine:\n--- A ---\n{locked}\n--- C ---\n{lock_text('c')}"
            assert "adapter: monorepo_closure" in locked, locked
            # The scan accepts the declared program of a ready-built package, as the install did (#1958).
            for step in (["install", "--frozen"], ["verify"], ["install", "--frozen"], ["install"], ["verify"], ["lock"], ["scan", ".quickpack"]):
                for host, (project, env) in hosts.items():
                    run_cmd([qpk, *step, "--endpoint", "cpu"], cwd=project, env=env)
                    assert lock_text(host) == locked, f"{case}: qpk {' '.join(step)} on {host} changed the lock:\n{lock_text(host)}"
            for host, (project, env) in hosts.items():
                with open(os.path.join(project, ".quickpack/libs/pkg-layout-pr/origin.txt")) as f:
                    assert f.read() == "patched-by-both\n", f"{case}: {host} has not applied the patch of the package"
            slot = ".quickpack/libs/pkg-layout-both"
            assert os.path.isfile(os.path.join(hosts["a"][0], slot, "bin/both-tool")), "A did not take the ready-built archive"
            assert os.path.isdir(os.path.join(hosts["c"][0], slot, "packages/pkg-layout-helper")), "C did not take the source archive"
            return locked

        both_lock = both_hosts("closure")
        both_source_sha = re.search(r"^\s+source_sha256: \"?([^\"\n]+)\"?$", both_lock, re.M).group(1)
        both_hosts("pin", both_source_sha)

        # The same for a release that does not say its layout.
        both_paths = {n: state.asset_path("pkg-layout-both-v0.1.0", n) for n in ("release.json", "SHA256SUMS", "SHA256SUMS.sig")}
        both_rel = json.loads(open(both_paths["release.json"], "rb").read())
        del both_rel["source_layout"], both_rel["source_subdir"]
        both_rel_bytes = (json.dumps(both_rel, indent=2) + "\n").encode("utf-8")
        with open(both_paths["release.json"], "wb") as f:
            f.write(both_rel_bytes)
        both_sums = open(both_paths["SHA256SUMS"]).read().splitlines()
        with open(both_paths["SHA256SUMS"], "w") as f:
            for ln in both_sums:
                f.write((f"{hashlib.sha256(both_rel_bytes).hexdigest()}  release.json" if ln.endswith("  release.json") else ln) + "\n")
        os.remove(both_paths["SHA256SUMS.sig"])
        run_cmd(["ssh-keygen", "-Y", "sign", "-f", ssh_sign_priv, "-n", "qpk-release", both_paths["SHA256SUMS"]])
        assert both_hosts("legacy") == both_lock
        print("PASS T22 (#1807): a closure release with a ready-built archive gives one lock on every machine, and a different quickpack.yaml is refused")

        # T23 (#2090): a release cannot follow each setting of a dependency, and qpk says which.
        files_note = "qpk: pkg-layout-both: 'docs/extra' under files: is not installed; the archive of the release does not hold it"
        build_note = "qpk: pkg-layout-both: its build: does not run, because the release has a ready-built archive"

        def lock_text_t23(project):
            with open(os.path.join(project, "quickpack.lock")) as f:
                return f.read()

        for host in ("a", "c"):
            env = t14_env.copy()
            env["HOME"] = os.path.join(work, f"t22-closure-{host}-user")
            env["QUICKPACK_HOME"] = os.path.join(work, f"t22-closure-{host}-home")
            env.pop("XDG_CONFIG_HOME", None)
            project = os.path.join(work, f"consumer-t23-{host}")
            os.makedirs(project)
            with open(os.path.join(project, "quickpack.yaml"), "w") as f:
                f.write(
                    "package:\n  name: c-t23\n  version: 0.1.0\n  license: Apache-2.0\n"
                    "libs:\n  pkg-layout-both:\n    source: github\n    repo: demo/monorepo\n"
                    "    subdir: packages/pkg-layout-both\n    version: \"^0.1.0\"\n    build: touch built-by-project\n"
                    "    files: [packages/pkg-layout-both, packages/pkg-layout-helper, docs/extra]\n"
                )
            locked = run_cmd([qpk, "lock", "--endpoint", "cpu"], cwd=project, env=env)
            assert locked.stderr.count(files_note) == 1, locked.stderr
            assert locked.stderr.count("under files:") == 1, locked.stderr
            built = os.path.join(project, ".quickpack/libs/pkg-layout-both/built-by-project")
            if host == "a":
                installed = run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=project, env=env)
                assert installed.stderr.count(build_note) == 1, installed.stderr
                assert "qpk lock --endpoint cpu --from-source" in installed.stderr, installed.stderr
                assert not os.path.exists(built), "the build ran on a ready-built archive"
                # #2090: pasted as printed, the lock from source is for the target of the install, also when the
                # environment names another one.
                command = installed.stderr.split(build_note)[1].split("run `")[1].split("`")[0]
                pasted = subprocess.run(
                    ["sh", "-c", command], cwd=project, capture_output=True, text=True, timeout=120,
                    env=env | {"QUICKSILVER_ENDPOINT": "metal", "PATH": f"{os.path.dirname(qpk)}:{env['PATH']}"},
                )
                cpu = re.search(r"^  cpu/\S+:\n(?:(?: {3,}.*)?\n)*", lock_text_t23(project), re.M)
                assert pasted.returncode == 0 and cpu and "archive_kind: source" in cpu.group(0), (command, pasted.stderr)
            else:
                # No archive fits, so the package comes from its source and the build of the project runs.
                run_cmd([qpk, "approve", "pkg-layout-both", "--endpoint", "cpu"], cwd=project, env=env)
                installed = run_cmd([qpk, "install", "--endpoint", "cpu"], cwd=project, env=env)
                assert build_note not in locked.stderr + installed.stderr, installed.stderr
                assert os.path.exists(built), "the build did not run on the source"
        print("PASS T23 (#2090): paths under files: that a release does not hold, and a build: that a ready-built archive does not run, are named")

        # ── T21 (#1844): 6-path source-archive exact-set-equality owner in --check and --apply ──
        # 21a (Finding #5): supplied --source-archive with extra empty dir refused on --check.
        empty_stage = os.path.join(work, "t21-empty-stage")
        os.makedirs(os.path.join(empty_stage, "packages/pkg-layout-cl/extra-empty-dir"), exist_ok=True)
        shutil.copyfile(os.path.join(repo_dir, "LICENSE"), os.path.join(empty_stage, "LICENSE"))
        shutil.copyfile(os.path.join(pdir_cl, "quickpack.yaml"), os.path.join(empty_stage, "packages/pkg-layout-cl/quickpack.yaml"))
        empty_tar = os.path.join(empty_stage + "-out", "pkg-layout-cl-0.1.0-source.tar.gz")
        os.makedirs(empty_stage + "-out")
        run_cmd(["tar", "-C", empty_stage, "-czf", empty_tar, "."])
        r_empty_chk = run_cmd(
            [qpk, "publish", "--check", "--package", "pkg-layout-cl", "--source-archive", empty_tar],
            cwd=repo_dir,
            env=base_env,
            check=False,
        )
        assert r_empty_chk.returncode != 0 and "extra-empty-dir" in r_empty_chk.stderr, r_empty_chk.stderr

        # 21b (Finding #3): --check now catches auto-built .gitattributes export-ignore (previously only --apply).
        r_chk_ignore = run_cmd(
            [qpk, "publish", "--check", "--package", "pkg-attr-ignore"],
            cwd=repo_dir,
            env=base_env,
            check=False,
        )
        assert r_chk_ignore.returncode != 0 and "missing committed package file 'needed.txt'" in r_chk_ignore.stderr, r_chk_ignore.stderr

        # 21c (Finding #1 + #3): export-ignored injected root LICENSE refused on --check.
        r_iso_1 = os.path.join(work, "t21-repo-exp-lic")
        os.makedirs(os.path.join(r_iso_1, "packages/pkg-exp-lic"), exist_ok=True)
        run_cmd(["git", "init", "-b", "main"], cwd=r_iso_1)
        run_cmd(["git", "config", "user.name", "Test"], cwd=r_iso_1)
        run_cmd(["git", "config", "user.email", "test@example.com"], cwd=r_iso_1)
        with open(os.path.join(r_iso_1, "LICENSE"), "w") as f:
            f.write(APACHE_TEXT)
        with open(os.path.join(r_iso_1, "packages/pkg-exp-lic/quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-exp-lic\n  version: 0.1.0\n  license: Apache-2.0\n")
        with open(os.path.join(r_iso_1, "packages/pkg-exp-lic/.gitattributes"), "w") as f:
            f.write("LICENSE export-ignore\n")
        run_cmd(["git", "add", "-A"], cwd=r_iso_1)
        run_cmd(["git", "commit", "-m", "init"], cwd=r_iso_1)
        r_el = run_cmd([qpk, "publish", "--check", "--package", "pkg-exp-lic"], cwd=r_iso_1, env=base_env, check=False)
        assert r_el.returncode != 0 and "missing committed package file 'LICENSE'" in r_el.stderr, r_el.stderr

        # 21d (Finding #6): repo without any root LICENSE refused on auto-built --check.
        r_iso_nolic = os.path.join(work, "t21-repo-nolic")
        os.makedirs(os.path.join(r_iso_nolic, "packages/pkg-nolic"), exist_ok=True)
        run_cmd(["git", "init", "-b", "main"], cwd=r_iso_nolic)
        run_cmd(["git", "config", "user.name", "Test"], cwd=r_iso_nolic)
        run_cmd(["git", "config", "user.email", "test@example.com"], cwd=r_iso_nolic)
        with open(os.path.join(r_iso_nolic, "packages/pkg-nolic/quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-nolic\n  version: 0.1.0\n  license: Apache-2.0\n")
        run_cmd(["git", "add", "-A"], cwd=r_iso_nolic)
        run_cmd(["git", "commit", "-m", "init"], cwd=r_iso_nolic)
        r_nl = run_cmd([qpk, "publish", "--check", "--package", "pkg-nolic"], cwd=r_iso_nolic, env=base_env, check=False)
        assert r_nl.returncode != 0 and "missing root LICENSE" in r_nl.stderr, r_nl.stderr

        # 21e (Finding #2): committed mode-160000 gitlink refused on --check naming path + fix.
        r_iso_gl = os.path.join(work, "t21-repo-gitlink")
        os.makedirs(os.path.join(r_iso_gl, "packages/pkg-gl"), exist_ok=True)
        run_cmd(["git", "init", "-b", "main"], cwd=r_iso_gl)
        run_cmd(["git", "config", "user.name", "Test"], cwd=r_iso_gl)
        run_cmd(["git", "config", "user.email", "test@example.com"], cwd=r_iso_gl)
        with open(os.path.join(r_iso_gl, "LICENSE"), "w") as f:
            f.write(APACHE_TEXT)
        with open(os.path.join(r_iso_gl, "packages/pkg-gl/quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-gl\n  version: 0.1.0\n  license: Apache-2.0\n")
        run_cmd(["git", "add", "-A"], cwd=r_iso_gl)
        run_cmd(["git", "commit", "-m", "init"], cwd=r_iso_gl)
        gl_sha = run_cmd(["git", "rev-parse", "HEAD"], cwd=r_iso_gl).stdout.strip()
        run_cmd(["git", "update-index", "--add", "--cacheinfo", f"160000,{gl_sha},packages/pkg-gl/submod"], cwd=r_iso_gl)
        run_cmd(["git", "commit", "-m", "add gitlink"], cwd=r_iso_gl)
        r_gl = run_cmd([qpk, "publish", "--check", "--package", "pkg-gl"], cwd=r_iso_gl, env=base_env, check=False)
        assert r_gl.returncode != 0 and "packages/pkg-gl/submod" in r_gl.stderr and "gitlink" in r_gl.stderr, r_gl.stderr

        # 21f (Finding #4): committed symlink refused on BOTH auto-built and supplied --check naming path + fix.
        r_iso_sym = os.path.join(work, "t21-repo-symlink")
        os.makedirs(os.path.join(r_iso_sym, "packages/pkg-sym"), exist_ok=True)
        run_cmd(["git", "init", "-b", "main"], cwd=r_iso_sym)
        run_cmd(["git", "config", "user.name", "Test"], cwd=r_iso_sym)
        run_cmd(["git", "config", "user.email", "test@example.com"], cwd=r_iso_sym)
        with open(os.path.join(r_iso_sym, "LICENSE"), "w") as f:
            f.write(APACHE_TEXT)
        with open(os.path.join(r_iso_sym, "packages/pkg-sym/quickpack.yaml"), "w") as f:
            f.write("package:\n  name: pkg-sym\n  version: 0.1.0\n  license: Apache-2.0\n")
        os.symlink("quickpack.yaml", os.path.join(r_iso_sym, "packages/pkg-sym/bad-link.txt"))
        run_cmd(["git", "add", "-A"], cwd=r_iso_sym)
        run_cmd(["git", "commit", "-m", "add symlink"], cwd=r_iso_sym)
        r_sym_auto = run_cmd([qpk, "publish", "--check", "--package", "pkg-sym"], cwd=r_iso_sym, env=base_env, check=False)
        assert r_sym_auto.returncode != 0 and "packages/pkg-sym/bad-link.txt" in r_sym_auto.stderr and "symlink" in r_sym_auto.stderr, r_sym_auto.stderr
        sym_sup_tar = os.path.join(work, "pkg-sym-0.1.0-source.tar.gz")
        run_cmd(["tar", "-C", r_iso_sym, "-czf", sym_sup_tar, "LICENSE", "packages/pkg-sym/quickpack.yaml"])
        r_sym_sup = run_cmd([qpk, "publish", "--check", "--package", "pkg-sym", "--source-archive", sym_sup_tar], cwd=r_iso_sym, env=base_env, check=False)
        assert r_sym_sup.returncode != 0 and "packages/pkg-sym/bad-link.txt" in r_sym_sup.stderr and "symlink" in r_sym_sup.stderr, r_sym_sup.stderr
        print("PASS T21 (#1844): all 6 source-archive exact-set-equality findings refused on --check (export-ignored LICENSE, gitlink, --check auto-verify, committed symlink, extra empty dir, missing root LICENSE)")

        srv.shutdown()
        print("test-qpk-publish-release: ALL CHECKS PASSED")
    finally:
        for root_d, dirs, files in os.walk(work):
            for name in dirs + files:
                p = os.path.join(root_d, name)
                if not os.path.islink(p):
                    try:
                        os.chmod(p, os.stat(p).st_mode | stat.S_IRWXU)
                    except OSError:
                        pass
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
