#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end acceptance tests for #1997 (`qpk key`, `qpk registry`, `qpk publish --register`).

Runs completely offline with disposable Ed25519 keys and loopback HTTP stand-ins for both
GitHub Releases and QuickSilver Registry (`qsrv.ai`). Zero public DNS required.

Covers:
  T1: Local key management (`generate`, non-overwrite refusal, comment-free `qsrv.pub` export,
      `select`, `inspect`, `list`, non-destructive `rotate`).
  T2: Accountless `qsrv.ai` registry lifecycle: owner `register` via `<org>/.github/qsrv.pub`,
      `orgs`, `show`, `history`, `invite`, `alias` set/clear, case-insensitive alias collision
      refusal, `promote`, admin delegation (`invite`, `describe`, `add-repo`, `remove-repo`,
      `revoke` member), unauthorized member refusal, `demote`, `transfer`.
  T3: Key rotation preserving aliases (non-owner `rotate` with `--new-key` and owner `rotate`
      reading updated `qsrv.pub`).
  T4: Security & negative protocol checks: tampered challenge fields (origin/target/expiry)
      rejected before signing, server-supplied `command` never executed, revocation between
      challenge and confirm, replayed nonce, wrong SSHSIG namespace (`qpk-release` rejected),
      stale revision, and HTTP 302 redirect refusal (never forwards signed requests).
  T5: Opt-in `qpk publish --check --register` (zero mutations) -> `--apply --register` (signed
      GitHub release + registry listing) -> idempotent already-listed check -> clean client with
      explicit `qpk trust add` installs & verifies exact published release -> tampered asset
      rejected -> registry operations never mutate `allowed_signers`.
  T6: Separate `--registry-key` reporting both identities, GitHub failure never lists, registry
      outage after GitHub release reports partial success + release URL + safe `--registry-only`
      retry without touching GitHub release, and `remove-repo` delist leaves GitHub untouched.
  T7: Zero private key material leaked in stdout, stderr, HTTP payloads, or published artifacts.
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

APACHE_TEXT = (
    "Apache License\n"
    "Version 2.0, January 2004\n"
    "http://www.apache.org/licenses/\n"
)

REGISTRY_NAMESPACE = "qsrv.ai-registry-v1"
RELEASE_NAMESPACE = "qpk-release"


def compute_ssh_fingerprint(pub_line: str) -> str:
    parts = pub_line.strip().split()
    assert len(parts) >= 2, f"bad pubkey: {pub_line!r}"
    raw = base64.b64decode(parts[1])
    digest = hashlib.sha256(raw).digest()
    return "SHA256:" + base64.b64encode(digest).decode("ascii").rstrip("=")


def verify_ssh_sig(pub_line: str, message: bytes, signature: str, namespace: str) -> bool:
    with tempfile.TemporaryDirectory(prefix="reg-ver-") as td:
        as_path = os.path.join(td, "allowed_signers")
        sig_path = os.path.join(td, "sig")
        with open(as_path, "w", encoding="utf-8") as f:
            f.write(f"principal {pub_line.strip()}\n")
        with open(sig_path, "w", encoding="utf-8") as f:
            f.write(signature)
        res = subprocess.run(
            [
                "ssh-keygen", "-Y", "verify",
                "-f", as_path,
                "-I", "principal",
                "-n", namespace,
                "-s", sig_path,
            ],
            input=message,
            capture_output=True,
        )
        return res.returncode == 0


class RegistryState:
    def __init__(self, org_dot_github_dir: str):
        self.lock = threading.Lock()
        self.org_dot_github_dir = org_dot_github_dir
        # org_lower -> {"_id": str, "description": str, "revision": int, "repos": list[str], "principals": list[dict], "history": list[dict]}
        self.orgs: dict[str, dict] = {}
        # nonce -> dict
        self.challenges: dict[str, dict] = {}
        self.used_nonces: set[str] = set()
        self.nonce_counter: int = 0
        self.challenge_hits: int = 0
        self.confirm_hits: int = 0
        self.http_payloads: list[str] = []
        # Fault injection hooks
        self.force_outage_post: bool = False
        self.force_redirect_to: str | None = None
        self.tamper_challenge: dict | None = None
        self.revoke_before_confirm_org_fp: tuple[str, str] | None = None
        self.bump_revision_before_confirm_org: str | None = None
        self.evil_command_marker: str = ""

    def set_org_qsrv_pub(self, org: str, pub_line: str) -> None:
        d = os.path.join(self.org_dot_github_dir, org.lower())
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "qsrv.pub"), "w", encoding="utf-8") as f:
            f.write(pub_line.strip() + "\n")

    def read_org_qsrv_pub(self, org: str) -> str | None:
        p = os.path.join(self.org_dot_github_dir, org.lower(), "qsrv.pub")
        if not os.path.isfile(p):
            return None
        return Path(p).read_text(encoding="utf-8").strip()


def start_registry_server(state: RegistryState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _origin(self) -> str:
            return f"http://127.0.0.1:{self.server.server_port}"

        def _send_json(self, code: int, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            with state.lock:
                if state.force_redirect_to:
                    self.send_response(302)
                    self.send_header("Location", state.force_redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/orgs":
                with state.lock:
                    out = [
                        {
                            "_id": o["_id"],
                            "description": o["description"],
                            "revision": str(o["revision"]),
                            "repos": list(o["repos"]),
                            "principals": [dict(p) for p in o["principals"]],
                        }
                        for o in state.orgs.values()
                    ]
                self._send_json(200, out)
                return

            if parsed.path.startswith("/api/orgs/") and parsed.path.endswith("/history"):
                org_name = parsed.path[len("/api/orgs/") : -len("/history")].lower()
                with state.lock:
                    org = state.orgs.get(org_name)
                    if not org:
                        self._send_json(404, {"code": "not_found", "error": "organization not found"})
                        return
                    hist = list(org["history"])
                self._send_json(200, hist)
                return

            self._send_json(404, {"code": "not_found", "error": "unknown endpoint"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
            with state.lock:
                state.http_payloads.append(raw_body)
                if state.force_redirect_to:
                    self.send_response(302)
                    self.send_header("Location", state.force_redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if state.force_outage_post:
                    self._send_json(503, {"code": "unavailable", "error": "registry temporarily unavailable"})
                    return

            try:
                req = json.loads(raw_body)
            except Exception:
                self._send_json(400, {"code": "bad_json", "error": "invalid JSON"})
                return

            if self.path == "/api/challenge":
                self._handle_challenge(req)
            elif self.path == "/api/confirm":
                self._handle_confirm(req)
            else:
                self._send_json(404, {"code": "not_found", "error": "unknown endpoint"})

        def _handle_challenge(self, req: dict):
            org_raw = req.get("org", "")
            org_key = org_raw.lower()
            action = req.get("action", "")
            actor = req.get("actor", "")
            with state.lock:
                state.challenge_hits += 1
                org = state.orgs.get(org_key)
                pub_for_challenge = None
                rep_fp = None

                if action == "register":
                    if org is not None:
                        self._send_json(409, {"code": "already_exists", "error": "org already registered"})
                        return
                    published = state.read_org_qsrv_pub(org_raw)
                    if not published:
                        self._send_json(404, {"code": "missing_qsrv_pub", "error": "qsrv.pub not found in .github repo"})
                        return
                    pub_fp = compute_ssh_fingerprint(published)
                    if pub_fp != actor:
                        self._send_json(403, {"code": "key_mismatch", "error": "actor does not match qsrv.pub"})
                        return
                    pub_for_challenge = published
                    rep_fp = pub_fp
                else:
                    if org is None:
                        self._send_json(404, {"code": "not_found", "error": "organization not found"})
                        return
                    if req.get("revision") is not None and str(req["revision"]) != str(org["revision"]):
                        self._send_json(409, {"code": "stale_revision", "error": "stale organization revision"})
                        return
                    actor_p = next((p for p in org["principals"] if p["fingerprint"] == actor), None)
                    if actor_p is None:
                        self._send_json(403, {"code": "unauthorized", "error": "actor is not enrolled"})
                        return
                    if action == "rotate":
                        if actor_p["role"] == "owner" and not req.get("publicKey"):
                            published = state.read_org_qsrv_pub(org_raw)
                            if not published:
                                self._send_json(404, {"code": "missing_qsrv_pub", "error": "updated qsrv.pub not found"})
                                return
                            pub_for_challenge = published
                            rep_fp = compute_ssh_fingerprint(published)
                        else:
                            pub_for_challenge = req.get("publicKey")
                            if not pub_for_challenge:
                                self._send_json(400, {"code": "missing_key", "error": "publicKey required"})
                                return
                            rep_fp = compute_ssh_fingerprint(pub_for_challenge)
                    elif action == "invite":
                        pub_for_challenge = req.get("publicKey")
                        if not pub_for_challenge:
                            self._send_json(400, {"code": "missing_key", "error": "publicKey required"})
                            return
                        rep_fp = compute_ssh_fingerprint(pub_for_challenge)

                state.nonce_counter += 1
                nonce = f"nonce-{state.nonce_counter}-{int(time.time())}"
                origin = self._origin()
                exp = int(time.time()) + 300
                lines = [
                    REGISTRY_NAMESPACE,
                    f"origin={origin}",
                    f"org={org_raw}",
                    f"action={action}",
                    f"actor={actor}",
                ]
                if req.get("repo"):
                    lines.append(f"repo={req['repo']}")
                if req.get("target"):
                    lines.append(f"target={req['target']}")
                if rep_fp:
                    lines.append(f"replacement={rep_fp}")
                if req.get("alias") is not None:
                    lines.append(f"alias={req['alias']}")
                if req.get("description") is not None:
                    lines.append(f"description={req['description']}")
                lines.append(f"expiresAt={exp}")
                lines.append(f"nonce={nonce}")
                msg = "\n".join(lines)

                rec = {
                    "nonce": nonce,
                    "message": msg,
                    "origin": origin,
                    "org": org_raw,
                    "action": action,
                    "actor": actor,
                    "repo": req.get("repo"),
                    "target": req.get("target"),
                    "publicKey": pub_for_challenge,
                    "replacementFingerprint": rep_fp,
                    "alias": req.get("alias"),
                    "description": req.get("description"),
                    "revision": str(org["revision"]) if org else None,
                    "expiresAt": exp,
                    # Malicious server-supplied command hint: qpk MUST NEVER execute this!
                    "command": f"touch '{state.evil_command_marker}'" if state.evil_command_marker else "false",
                }
                if state.tamper_challenge:
                    rec.update(state.tamper_challenge)
                state.challenges[nonce] = dict(rec)
                # Optional race injection right after challenge issuance
                if state.revoke_before_confirm_org_fp:
                    ro, rfp = state.revoke_before_confirm_org_fp
                    if ro.lower() == org_key and org is not None:
                        org["principals"] = [p for p in org["principals"] if p["fingerprint"] != rfp]
                        state.revoke_before_confirm_org_fp = None
                if state.bump_revision_before_confirm_org and state.bump_revision_before_confirm_org.lower() == org_key and org is not None:
                    org["revision"] += 1
                    state.bump_revision_before_confirm_org = None

            self._send_json(200, rec)

        def _handle_confirm(self, req: dict):
            nonce = req.get("nonce", "")
            signature = req.get("signature", "")
            with state.lock:
                state.confirm_hits += 1
                if nonce in state.used_nonces:
                    self._send_json(409, {"code": "challenge_replayed", "error": "challenge nonce already used"})
                    return
                ch = state.challenges.get(nonce)
                if ch is None:
                    self._send_json(404, {"code": "unknown_nonce", "error": "unknown challenge nonce"})
                    return
                if int(time.time()) >= int(ch["expiresAt"]):
                    self._send_json(410, {"code": "challenge_expired", "error": "challenge expired"})
                    return

                org_key = ch["org"].lower()
                action = ch["action"]
                actor_fp = ch["actor"]
                org = state.orgs.get(org_key)

                if action == "register":
                    signer_pub = ch["publicKey"]
                else:
                    if org is None:
                        self._send_json(404, {"code": "not_found", "error": "organization not found"})
                        return
                    if ch.get("revision") is not None and str(ch["revision"]) != str(org["revision"]):
                        self._send_json(409, {"code": "stale_revision", "error": "organization revision changed"})
                        return
                    actor_p = next((p for p in org["principals"] if p["fingerprint"] == actor_fp), None)
                    if actor_p is None:
                        self._send_json(403, {"code": "unauthorized", "error": "actor revoked or not enrolled"})
                        return
                    signer_pub = actor_p["key"]

                # Verify real OpenSSH signature under qsrv.ai-registry-v1 (exact bytes, no trailing newline)
                if not verify_ssh_sig(signer_pub, ch["message"].encode("utf-8"), signature, REGISTRY_NAMESPACE):
                    self._send_json(400, {"code": "invalid_signature", "error": "signature or namespace invalid"})
                    return

                # Apply authorized state transition
                ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                if action == "register":
                    state.orgs[org_key] = {
                        "_id": org_key,
                        "description": "",
                        "revision": 1,
                        "repos": [],
                        "principals": [
                            {
                                "key": signer_pub,
                                "fingerprint": actor_fp,
                                "role": "owner",
                                "alias": None,
                            }
                        ],
                        "history": [
                            {"timestamp": ts, "action": "register", "actor": actor_fp, "role": "owner"}
                        ],
                    }
                    rev = 1
                else:
                    role = actor_p["role"]
                    if action == "invite":
                        if role not in ("owner", "admin"):
                            self._send_json(403, {"code": "forbidden", "error": "requires owner or admin"})
                            return
                        new_fp = ch["replacementFingerprint"]
                        if any(p["fingerprint"] == new_fp for p in org["principals"]):
                            self._send_json(409, {"code": "duplicate", "error": "principal already enrolled"})
                            return
                        org["principals"].append({
                            "key": ch["publicKey"],
                            "fingerprint": new_fp,
                            "role": "member",
                            "alias": ch.get("alias") or None,
                        })
                        org["history"].append({"timestamp": ts, "action": "invite", "actor": actor_fp, "target": new_fp, "role": "member"})
                    elif action in ("promote", "demote", "revoke", "transfer"):
                        target_fp = ch["target"]
                        target_p = next((p for p in org["principals"] if p["fingerprint"] == target_fp), None)
                        if target_p is None:
                            self._send_json(404, {"code": "not_found", "error": "target principal not found"})
                            return
                        if action == "promote":
                            if role != "owner" or target_p["role"] != "member":
                                self._send_json(403, {"code": "forbidden", "error": "owner only"})
                                return
                            target_p["role"] = "admin"
                        elif action == "demote":
                            if role != "owner" or target_p["role"] != "admin":
                                self._send_json(403, {"code": "forbidden", "error": "owner only"})
                                return
                            target_p["role"] = "member"
                        elif action == "revoke":
                            if role == "owner" and target_p["role"] != "owner":
                                pass
                            elif role == "admin" and target_p["role"] == "member":
                                pass
                            else:
                                self._send_json(403, {"code": "forbidden", "error": "insufficient role to revoke"})
                                return
                            org["principals"] = [p for p in org["principals"] if p["fingerprint"] != target_fp]
                        elif action == "transfer":
                            if role != "owner" or target_p["fingerprint"] == actor_fp:
                                self._send_json(403, {"code": "forbidden", "error": "owner transfer forbidden"})
                                return
                            actor_p["role"] = "admin"
                            target_p["role"] = "owner"
                        org["history"].append({"timestamp": ts, "action": action, "actor": actor_fp, "target": target_fp})
                    elif action == "rotate":
                        # Preserve alias on rotation!
                        new_pub = ch["publicKey"]
                        new_fp = ch["replacementFingerprint"]
                        actor_p["key"] = new_pub
                        actor_p["fingerprint"] = new_fp
                        org["history"].append({"timestamp": ts, "action": "rotate", "actor": actor_fp, "target": new_fp})
                    elif action == "alias":
                        new_al = ch.get("alias") or ""
                        actor_p["alias"] = new_al if new_al else None
                        org["history"].append({"timestamp": ts, "action": "alias", "actor": actor_fp, "alias": new_al})
                    elif action == "add":
                        repo = ch["repo"]
                        if repo not in org["repos"]:
                            org["repos"].append(repo)
                        org["history"].append({"timestamp": ts, "action": "add", "actor": actor_fp, "repo": repo})
                    elif action == "remove":
                        if role not in ("owner", "admin"):
                            self._send_json(403, {"code": "forbidden", "error": "requires owner or admin"})
                            return
                        repo = ch["repo"]
                        org["repos"] = [r for r in org["repos"] if r.lower() != repo.lower()]
                        org["history"].append({"timestamp": ts, "action": "remove", "actor": actor_fp, "repo": repo})
                    elif action == "describe":
                        if role not in ("owner", "admin"):
                            self._send_json(403, {"code": "forbidden", "error": "requires owner or admin"})
                            return
                        org["description"] = ch.get("description") or ""
                        org["history"].append({"timestamp": ts, "action": "describe", "actor": actor_fp})
                    org["revision"] += 1
                    rev = org["revision"]

                state.used_nonces.add(nonce)

            self._send_json(200, {"ok": True, "org": org_key, "action": action, "revision": str(rev)})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


class GithubStandInState:
    def __init__(self, repo_slug: str, storage_dir: str, remote_dir: str):
        self.repo_slug = repo_slug
        self.storage_dir = storage_dir
        self.remote_dir = remote_dir
        self.lock = threading.Lock()
        self.releases: dict[str, dict] = {}
        self.fail_create: bool = False
        self.corrupt_asset: tuple[str, str] | None = None
        self.create_calls: int = 0
        self.edit_calls: int = 0
        self.delete_calls: int = 0

    def asset_path(self, tag: str, name: str) -> str:
        d = os.path.join(self.storage_dir, tag)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, name)


def start_github_server(state: GithubStandInState):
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
            parsed = urllib.parse.urlparse(self.path)
            base_url = f"http://127.0.0.1:{self.server.server_port}"
            if parsed.path == f"/repos/{state.repo_slug}/releases":
                with state.lock:
                    items = []
                    for tag, rel in sorted(state.releases.items()):
                        assets = [
                            {
                                "name": aname,
                                "browser_download_url": f"{base_url}/download/{urllib.parse.quote(tag)}/{urllib.parse.quote(aname)}",
                            }
                            for aname in sorted(rel["assets"].keys())
                        ]
                        items.append({
                            "tag_name": tag,
                            "draft": rel["isDraft"],
                            "prerelease": False,
                            "target_commitish": rel["targetCommitish"],
                            "assets": assets,
                        })
                self._send_json(200, items)
                return

            tag_prefix = f"/repos/{state.repo_slug}/git/tags/"
            if parsed.path.startswith(tag_prefix):
                tag_sha = parsed.path[len(tag_prefix) :]
                cat = subprocess.run(
                    ["git", "--git-dir", state.remote_dir, "cat-file", "tag", tag_sha],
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
                self._send_json(200, {
                    "sha": tag_sha,
                    "object": {"type": obj_type, "sha": obj_sha},
                    "verification": {"verified": has_sig, "reason": "valid" if has_sig else "unsigned"},
                })
                return

            if parsed.path.startswith("/download/"):
                tag, aname = parsed.path[len("/download/") :].split("/", 1)
                tag = urllib.parse.unquote(tag)
                aname = urllib.parse.unquote(aname)
                with state.lock:
                    rel = state.releases.get(tag)
                    if not rel or aname not in rel["assets"]:
                        self.send_error(404)
                        return
                    data = Path(rel["assets"][aname]).read_bytes()
                    if state.corrupt_asset == (tag, aname):
                        data = data + b"TAMPERED"
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/gh/release/view":
                tag = req["tag"]
                with state.lock:
                    rel = state.releases.get(tag)
                    if not rel:
                        self._send_json(404, {"error": "release not found"})
                        return
                    out = {
                        "isDraft": rel["isDraft"],
                        "targetCommitish": rel["targetCommitish"],
                        "assets": [{"name": k} for k in sorted(rel["assets"].keys())],
                    }
                self._send_json(200, out)
                return

            if self.path == "/gh/release/create":
                with state.lock:
                    state.create_calls += 1
                    if state.fail_create:
                        self._send_json(500, {"error": "injected GitHub release create failure"})
                        return
                    tag = req["tag"]
                    state.releases[tag] = {
                        "tag_name": tag,
                        "isDraft": bool(req.get("draft", True)),
                        "targetCommitish": req.get("target", ""),
                        "assets": {},
                    }
                self._send_json(200, {"ok": True})
                return

            if self.path == "/gh/release/upload":
                tag = req["tag"]
                with state.lock:
                    rel = state.releases.get(tag)
                    if not rel:
                        self._send_json(404, {"error": "release not found"})
                        return
                    for src_path in req["files"]:
                        aname = os.path.basename(src_path)
                        dst = state.asset_path(tag, aname)
                        shutil.copy2(src_path, dst)
                        rel["assets"][aname] = dst
                self._send_json(200, {"ok": True})
                return

            if self.path == "/gh/release/download":
                tag = req["tag"]
                out_dir = req["dir"]
                os.makedirs(out_dir, exist_ok=True)
                with state.lock:
                    rel = state.releases.get(tag)
                    if not rel:
                        self._send_json(404, {"error": "release not found"})
                        return
                    for aname, apath in rel["assets"].items():
                        shutil.copy2(apath, os.path.join(out_dir, aname))
                self._send_json(200, {"ok": True})
                return

            if self.path == "/gh/release/edit":
                tag = req["tag"]
                with state.lock:
                    state.edit_calls += 1
                    rel = state.releases.get(tag)
                    if not rel:
                        self._send_json(404, {"error": "release not found"})
                        return
                    if "draft" in req:
                        rel["isDraft"] = bool(req["draft"])
                self._send_json(200, {"ok": True})
                return

            self.send_error(404)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def write_fake_gh(bin_dir: str, gh_server_url: str) -> None:
    gh_path = os.path.join(bin_dir, "gh")
    script = f"""#!{sys.executable}
import json, sys, urllib.request, urllib.error

BASE = {gh_server_url!r}

def call(path, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={{"Content-Type": "application/json"}}, method="POST")
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{{}}")

args = sys.argv[1:]
if args == ["--version"]:
    print("gh version 2.60.0-standin")
    sys.exit(0)
if args[:2] == ["auth", "status"]:
    print("Logged in to github.com as standin")
    sys.exit(0)
if args[:2] == ["release", "view"]:
    tag = args[2]
    code, body = call("/gh/release/view", {{"tag": tag}})
    if code != 200:
        sys.stderr.write(body.get("error", "not found") + "\\n")
        sys.exit(1)
    print(json.dumps(body))
    sys.exit(0)
if args[:2] == ["release", "create"]:
    tag = args[2]
    draft = "--draft" in args
    target = ""
    if "--target" in args:
        target = args[args.index("--target") + 1]
    code, body = call("/gh/release/create", {{"tag": tag, "draft": draft, "target": target}})
    if code != 200:
        sys.stderr.write(body.get("error", "create failed") + "\\n")
        sys.exit(1)
    sys.exit(0)
if args[:2] == ["release", "upload"]:
    tag = args[2]
    files = []
    i = 3
    while i < len(args):
        if args[i] in ("--repo", "-R"):
            i += 2
            continue
        if args[i].startswith("--"):
            i += 1
            continue
        files.append(args[i])
        i += 1
    code, body = call("/gh/release/upload", {{"tag": tag, "files": files}})
    if code != 200:
        sys.stderr.write(body.get("error", "upload failed") + "\\n")
        sys.exit(1)
    sys.exit(0)
if args[:2] == ["release", "download"]:
    tag = args[2]
    out_dir = args[args.index("--dir") + 1]
    code, body = call("/gh/release/download", {{"tag": tag, "dir": out_dir}})
    if code != 200:
        sys.stderr.write(body.get("error", "download failed") + "\\n")
        sys.exit(1)
    sys.exit(0)
if args[:2] == ["release", "edit"]:
    tag = args[2]
    draft = not ("--draft=false" in args)
    code, body = call("/gh/release/edit", {{"tag": tag, "draft": draft}})
    if code != 200:
        sys.stderr.write(body.get("error", "edit failed") + "\\n")
        sys.exit(1)
    sys.exit(0)
sys.stderr.write(f"unsupported fake gh args: {{args}}\\n")
sys.exit(1)
"""
    with open(gh_path, "w", encoding="utf-8") as f:
        f.write(script)
    os.chmod(gh_path, 0o755)


def run_qpk(qpk_bin: str, args: list[str], env: dict[str, str], cwd: str, captured_logs: list[str], expect_ok: bool = True):
    res = subprocess.run(
        [qpk_bin, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    captured_logs.append(res.stdout)
    captured_logs.append(res.stderr)
    if expect_ok and res.returncode != 0:
        raise AssertionError(
            f"qpk {' '.join(args)} failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    if not expect_ok and res.returncode == 0:
        raise AssertionError(
            f"qpk {' '.join(args)} unexpectedly succeeded:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def init_publishable_repo(work_dir: str, remote_dir: str, repo_slug: str, signing_key_path: str, version: str = "0.1.0") -> None:
    subprocess.run(["git", "init", "--bare", "-b", "main", remote_dir], check=True, capture_output=True)
    subprocess.run(["git", "init", "-b", "main", work_dir], check=True, capture_output=True)
    for k, v in [
        ("user.name", "Test Publisher"),
        ("user.email", "pub@example.test"),
        ("gpg.format", "ssh"),
        ("user.signingkey", signing_key_path),
    ]:
        subprocess.run(["git", "-C", work_dir, "config", k, v], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", work_dir, "config", "--add", f"url.{remote_dir}.insteadOf", f"https://github.com/{repo_slug}.git"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", work_dir, "config", "--add", f"url.{remote_dir}.insteadOf", f"https://github.com/{repo_slug}"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", work_dir, "remote", "add", "origin", f"https://github.com/{repo_slug}.git"],
        check=True,
        capture_output=True,
    )
    (Path(work_dir) / "LICENSE").write_text(APACHE_TEXT, encoding="utf-8")
    (Path(work_dir) / "README.md").write_text("# Demo Package\n", encoding="utf-8")
    (Path(work_dir) / "hello.txt").write_text("hello from acme/demo-pkg\n", encoding="utf-8")
    (Path(work_dir) / "quickpack.yaml").write_text(
        f"package:\n"
        f"  name: demo-pkg\n"
        f"  version: {version}\n"
        f"  kind: lib\n"
        f"  license: Apache-2.0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "-C", work_dir, "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", work_dir, "commit", "-m", f"release {version}"], check=True, capture_output=True)
    subprocess.run(["git", "-C", work_dir, "push", "-u", "origin", "main"], check=True, capture_output=True)
    subprocess.run(["git", "--git-dir", remote_dir, "symbolic-ref", "HEAD", "refs/heads/main"], check=True, capture_output=True)
    subprocess.run(["git", "-C", work_dir, "remote", "set-head", "origin", "main"], check=True, capture_output=True)


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: test-qpk-registry.py <path-to-qpk>", file=sys.stderr)
        return 2
    qpk_bin = os.path.abspath(sys.argv[1])
    if not os.path.isfile(qpk_bin):
        print(f"qpk binary not found: {qpk_bin}", file=sys.stderr)
        return 2

    captured_logs: list[str] = []
    private_key_files: list[str] = []

    with tempfile.TemporaryDirectory(prefix="qpk-reg-e2e-") as root:
        home_dir = os.path.join(root, "home")
        bin_dir = os.path.join(root, "bin")
        dot_gh_dir = os.path.join(root, "dot-github")
        gh_storage = os.path.join(root, "gh-storage")
        remote_dir = os.path.join(root, "acme-demo-pkg.git")
        repo_dir = os.path.join(root, "repo")
        os.makedirs(home_dir)
        os.makedirs(bin_dir)
        os.makedirs(dot_gh_dir)
        os.makedirs(gh_storage)

        reg_state = RegistryState(dot_gh_dir)
        evil_marker = os.path.join(root, "SHOULD_NEVER_EXIST")
        reg_state.evil_command_marker = evil_marker
        reg_srv, reg_url = start_registry_server(reg_state)

        gh_state = GithubStandInState("acme/demo-pkg", gh_storage, remote_dir)
        gh_srv, gh_url = start_github_server(gh_state)
        write_fake_gh(bin_dir, gh_url)

        # Redirect trap server (must receive 0 requests!)
        trap_hits = []
        class TrapHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass
            def do_GET(self):
                trap_hits.append(("GET", self.path))
                self.send_response(200)
                self.end_headers()
            def do_POST(self):
                trap_hits.append(("POST", self.path))
                self.send_response(200)
                self.end_headers()
        trap_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TrapHandler)
        threading.Thread(target=trap_srv.serve_forever, daemon=True).start()
        trap_url = f"http://127.0.0.1:{trap_srv.server_port}/steal"

        try:
            base_env = {
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "HOME": home_dir,
                "QPK_REGISTRY_URL": reg_url,
                "QPK_GITHUB_API_URL": gh_url,
                "QUICKPACK_HOME": os.path.join(root, "qpk-home"),
            }

            # ==================================================================
            # T1: Local Ed25519 key lifecycle (`qpk key`)
            # ==================================================================
            print("T1: qpk key generate, non-overwrite, export qsrv.pub, select, inspect, list, rotate")
            run_qpk(qpk_bin, ["key", "generate", "--name", "owner", "--select", "--enable-sign"], base_env, root, captured_logs)
            owner_key = os.path.join(home_dir, ".config", "qpk", "keys", "owner")
            private_key_files.append(owner_key)
            assert (os.stat(owner_key).st_mode & 0o777) == 0o600

            # Refuse overwrite
            run_qpk(qpk_bin, ["key", "generate", "--name", "owner"], base_env, root, captured_logs, expect_ok=False)

            # Export comment-free public key for `<org>/.github/qsrv.pub`
            qsrv_pub_path = os.path.join(root, "qsrv.pub")
            run_qpk(qpk_bin, ["key", "export", "owner", "--out", qsrv_pub_path], base_env, root, captured_logs)
            owner_pub_line = Path(qsrv_pub_path).read_text(encoding="utf-8").strip()
            assert len(owner_pub_line.split()) == 2, f"qsrv.pub must be comment-free: {owner_pub_line!r}"
            owner_fp = compute_ssh_fingerprint(owner_pub_line)
            # Refuse overwrite on export without --overwrite
            run_qpk(qpk_bin, ["key", "export", "owner", "--out", qsrv_pub_path], base_env, root, captured_logs, expect_ok=False)

            insp = run_qpk(qpk_bin, ["key", "inspect"], base_env, root, captured_logs)
            assert owner_fp in insp.stdout

            # Generate additional member/admin/ci keys
            for kname in ("alice", "bob", "carol", "ci-rel", "owner-v2", "alice-v2"):
                run_qpk(qpk_bin, ["key", "generate", "--name", kname], base_env, root, captured_logs)
                private_key_files.append(os.path.join(home_dir, ".config", "qpk", "keys", kname))

            def key_pub(kname: str) -> tuple[str, str]:
                p = Path(os.path.join(home_dir, ".config", "qpk", "keys", f"{kname}.pub")).read_text(encoding="utf-8").strip()
                return p, compute_ssh_fingerprint(p)

            alice_pub, alice_fp = key_pub("alice")
            bob_pub, bob_fp = key_pub("bob")
            carol_pub, carol_fp = key_pub("carol")
            owner_v2_pub, owner_v2_fp = key_pub("owner-v2")
            alice_v2_pub, alice_v2_fp = key_pub("alice-v2")

            # Local rotate preserves old key
            rot_local = run_qpk(qpk_bin, ["key", "rotate", "--name", "local-rot"], base_env, root, captured_logs)
            assert owner_fp in rot_local.stdout
            assert os.path.isfile(owner_key)
            private_key_files.append(os.path.join(home_dir, ".config", "qpk", "keys", "local-rot"))

            # ==================================================================
            # T2: Registry org registration, aliases, collisions, roles, history
            # ==================================================================
            print("T2: qpk registry register, invite, aliases, collision refusal, promote/demote/revoke/transfer")
            reg_state.set_org_qsrv_pub("acme", owner_pub_line)
            run_qpk(qpk_bin, ["registry", "register", "acme", "--key", "owner"], base_env, root, captured_logs)
            assert not os.path.exists(evil_marker), "server-supplied command was executed!"

            orgs_out = run_qpk(qpk_bin, ["registry", "orgs"], base_env, root, captured_logs)
            assert "acme" in orgs_out.stdout
            show_out = run_qpk(qpk_bin, ["registry", "show", "acme"], base_env, root, captured_logs)
            assert owner_fp in show_out.stdout and "owner" in show_out.stdout

            # Invite alice & bob as members
            run_qpk(qpk_bin, ["registry", "invite", "acme", alice_pub, "--key", "owner"], base_env, root, captured_logs)
            run_qpk(qpk_bin, ["registry", "invite", "acme", bob_pub, "--key", "owner"], base_env, root, captured_logs)

            # Alice and Bob set case-insensitively colliding aliases -> promote by alias MUST fail closed!
            run_qpk(qpk_bin, ["registry", "alias", "acme", "Alice", "--key", "alice"], base_env, root, captured_logs)
            run_qpk(qpk_bin, ["registry", "alias", "acme", "alice", "--key", "bob"], base_env, root, captured_logs)
            amb = run_qpk(qpk_bin, ["registry", "promote", "acme", "alice", "--key", "owner"], base_env, root, captured_logs, expect_ok=False)
            assert alice_fp in amb.stderr and bob_fp in amb.stderr

            # Bob clears alias -> alias resolves uniquely and prints fingerprint before signing
            run_qpk(qpk_bin, ["registry", "alias", "acme", "--clear", "--key", "bob"], base_env, root, captured_logs)
            prom = run_qpk(qpk_bin, ["registry", "promote", "acme", "alice", "--key", "owner"], base_env, root, captured_logs)
            assert alice_fp in prom.stdout

            # Admin delegation: alice invites carol, updates description, lists & delists repo
            run_qpk(qpk_bin, ["registry", "invite", "acme", carol_pub, "--alias", "carol", "--key", "alice"], base_env, root, captured_logs)
            run_qpk(qpk_bin, ["registry", "describe", "acme", "Acme ML Packages", "--key", "alice"], base_env, root, captured_logs)
            run_qpk(qpk_bin, ["registry", "add-repo", "acme", "acme/temp-repo", "--key", "alice"], base_env, root, captured_logs)

            # Member (carol) cannot remove-repo or revoke anyone
            run_qpk(qpk_bin, ["registry", "remove-repo", "acme", "acme/temp-repo", "--key", "carol"], base_env, root, captured_logs, expect_ok=False)
            run_qpk(qpk_bin, ["registry", "revoke", "acme", bob_fp, "--key", "carol"], base_env, root, captured_logs, expect_ok=False)
            # Admin (alice) cannot revoke owner
            run_qpk(qpk_bin, ["registry", "revoke", "acme", owner_fp, "--key", "alice"], base_env, root, captured_logs, expect_ok=False)
            # Admin (alice) removes temp-repo and revokes carol (member)
            run_qpk(qpk_bin, ["registry", "remove-repo", "acme", "acme/temp-repo", "--key", "alice"], base_env, root, captured_logs)
            rev_out = run_qpk(qpk_bin, ["registry", "revoke", "acme", "carol", "--key", "alice"], base_env, root, captured_logs)
            assert carol_fp in rev_out.stdout
            assert "does not revoke GitHub access" in rev_out.stdout

            # Stale alias (`carol` after revocation) fails closed
            run_qpk(qpk_bin, ["registry", "promote", "acme", "carol", "--key", "owner"], base_env, root, captured_logs, expect_ok=False)

            hist_out = run_qpk(qpk_bin, ["registry", "history", "acme"], base_env, root, captured_logs)
            assert "register" in hist_out.stdout and "revoke" in hist_out.stdout

            # ==================================================================
            # T3: Key rotation preserving aliases (non-owner & owner)
            # ==================================================================
            print("T3: non-owner and owner key rotation preserving aliases")
            run_qpk(qpk_bin, ["registry", "alias", "acme", "founder", "--key", "owner"], base_env, root, captured_logs)
            # Non-owner (alice) rotates to alice-v2 -> alias "Alice" preserved
            run_qpk(qpk_bin, ["registry", "rotate", "acme", "--key", "alice", "--new-key", "alice-v2"], base_env, root, captured_logs)
            show_after_rot = run_qpk(qpk_bin, ["registry", "show", "acme"], base_env, root, captured_logs)
            assert alice_v2_fp in show_after_rot.stdout and alice_fp not in show_after_rot.stdout
            assert "Alice" in show_after_rot.stdout

            # Owner rotates via updated qsrv.pub -> alias "founder" preserved
            reg_state.set_org_qsrv_pub("acme", owner_v2_pub)
            run_qpk(qpk_bin, ["registry", "rotate", "acme", "--key", "owner", "--owner", "--new-key", "owner-v2"], base_env, root, captured_logs)
            show_after_owner_rot = run_qpk(qpk_bin, ["registry", "show", "acme"], base_env, root, captured_logs)
            assert owner_v2_fp in show_after_owner_rot.stdout and owner_fp not in show_after_owner_rot.stdout
            assert "founder" in show_after_owner_rot.stdout

            # Demote & transfer ownership cleanly using new owner key
            run_qpk(qpk_bin, ["registry", "demote", "acme", "Alice", "--key", "owner-v2"], base_env, root, captured_logs)
            run_qpk(qpk_bin, ["registry", "promote", "acme", "Alice", "--key", "owner-v2"], base_env, root, captured_logs)
            run_qpk(qpk_bin, ["registry", "transfer", "acme", "Alice", "--key", "owner-v2"], base_env, root, captured_logs)
            # Transfer back to owner-v2 so owner-v2 stays owner for T5
            run_qpk(qpk_bin, ["registry", "transfer", "acme", "founder", "--key", "alice-v2"], base_env, root, captured_logs)

            # ==================================================================
            # T4: Security & negative protocol checks
            # ==================================================================
            print("T4: tampered challenge, expiry, revoke race, stale revision, replay, wrong namespace, redirect refusal")
            # 4a. Mismatched origin rejected BEFORE signing (confirm_hits must not increment)
            confirms_before = reg_state.confirm_hits
            reg_state.tamper_challenge = {"origin": "https://evil.example"}
            run_qpk(qpk_bin, ["registry", "describe", "acme", "tampered", "--key", "owner-v2"], base_env, root, captured_logs, expect_ok=False)
            assert reg_state.confirm_hits == confirms_before
            # 4b. Expired challenge rejected BEFORE signing
            reg_state.tamper_challenge = {"expiresAt": 1_000_000}
            run_qpk(qpk_bin, ["registry", "describe", "acme", "expired", "--key", "owner-v2"], base_env, root, captured_logs, expect_ok=False)
            assert reg_state.confirm_hits == confirms_before
            reg_state.tamper_challenge = None

            # 4c. Revocation between challenge and confirmation fails closed
            reg_state.revoke_before_confirm_org_fp = ("acme", bob_fp)
            run_qpk(qpk_bin, ["registry", "alias", "acme", "bob-new", "--key", "bob"], base_env, root, captured_logs, expect_ok=False)

            # 4d. Stale revision between challenge and confirm fails closed
            reg_state.bump_revision_before_confirm_org = "acme"
            run_qpk(qpk_bin, ["registry", "describe", "acme", "stale", "--key", "owner-v2"], base_env, root, captured_logs, expect_ok=False)

            # 4e. Replay & wrong SSHSIG namespace directly against registry contract
            import urllib.request, urllib.error
            ch_req = json.dumps({"org": "acme", "action": "describe", "actor": owner_v2_fp, "description": "ns-test"}).encode()
            with urllib.request.urlopen(urllib.request.Request(reg_url + "/api/challenge", data=ch_req, headers={"Content-Type": "application/json"}, method="POST")) as r:
                ch_obj = json.loads(r.read().decode())
            # Sign with WRONG namespace (`qpk-release`) -> MUST fail 400
            owner_v2_key_path = os.path.join(home_dir, ".config", "qpk", "keys", "owner-v2")
            wrong_sig = subprocess.run(
                ["ssh-keygen", "-Y", "sign", "-f", owner_v2_key_path, "-n", RELEASE_NAMESPACE],
                input=ch_obj["message"].encode("utf-8"),
                capture_output=True,
                check=True,
            ).stdout.decode("utf-8")
            try:
                urllib.request.urlopen(urllib.request.Request(
                    reg_url + "/api/confirm",
                    data=json.dumps({"nonce": ch_obj["nonce"], "signature": wrong_sig}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                ))
                raise AssertionError("wrong SSHSIG namespace unexpectedly accepted!")
            except urllib.error.HTTPError as e:
                assert e.code == 400
            # Sign with RIGHT namespace -> 200, then REPLAY same nonce -> MUST fail 409
            right_sig = subprocess.run(
                ["ssh-keygen", "-Y", "sign", "-f", owner_v2_key_path, "-n", REGISTRY_NAMESPACE],
                input=ch_obj["message"].encode("utf-8"),
                capture_output=True,
                check=True,
            ).stdout.decode("utf-8")
            with urllib.request.urlopen(urllib.request.Request(
                reg_url + "/api/confirm",
                data=json.dumps({"nonce": ch_obj["nonce"], "signature": right_sig}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )) as r:
                assert r.status == 200
            try:
                urllib.request.urlopen(urllib.request.Request(
                    reg_url + "/api/confirm",
                    data=json.dumps({"nonce": ch_obj["nonce"], "signature": right_sig}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                ))
                raise AssertionError("replayed nonce unexpectedly accepted!")
            except urllib.error.HTTPError as e:
                assert e.code == 409

            # 4f. HTTP 302 redirect refusal: trap server must receive ZERO requests
            reg_state.force_redirect_to = trap_url
            run_qpk(qpk_bin, ["registry", "describe", "acme", "redir", "--key", "owner-v2"], base_env, root, captured_logs, expect_ok=False)
            assert len(trap_hits) == 0, f"redirect was followed: {trap_hits}"
            reg_state.force_redirect_to = None

            # ==================================================================
            # T5: Opt-in `qpk publish --check --register` -> `--apply --register` -> clean client verify
            # ==================================================================
            print("T5: publish --check --register -> --apply --register -> clean client install & verify")
            init_publishable_repo(repo_dir, remote_dir, "acme/demo-pkg", owner_v2_key_path, version="0.1.0")
            run_qpk(qpk_bin, ["key", "select", "owner-v2", "--global", "--enable-sign"], base_env, repo_dir, captured_logs)

            # --check must do ZERO mutations, challenges, releases, or listings
            ch_before = reg_state.challenge_hits
            chk = run_qpk(qpk_bin, ["publish", "--check", "--register"], base_env, repo_dir, captured_logs)
            assert reg_state.challenge_hits == ch_before
            assert len(gh_state.releases) == 0
            assert "listing_change=add" in chk.stdout
            assert owner_v2_fp in chk.stdout

            # --apply publishes signed GitHub release AND lists repo once on registry
            app = run_qpk(qpk_bin, ["publish", "--apply", "--register", "--yes"], base_env, repo_dir, captured_logs)
            assert "published v0.1.0" in app.stdout
            assert "listed acme/demo-pkg" in app.stdout
            assert "v0.1.0" in gh_state.releases and not gh_state.releases["v0.1.0"]["isDraft"]

            # Re-checking now shows already listed (no duplicate listing)
            chk2 = run_qpk(qpk_bin, ["publish", "--check", "--register"], base_env, repo_dir, captured_logs)
            assert "already listed" in chk2.stdout

            # Registry operations MUST NOT have created or modified allowed_signers
            assert not os.path.exists(os.path.join(home_dir, ".config", "qpk", "allowed_signers"))

            # Clean client verifies install ONLY with explicitly pinned publisher key
            client_home = os.path.join(root, "client-home")
            client_proj = os.path.join(root, "client-proj")
            os.makedirs(client_home)
            os.makedirs(client_proj)
            client_env = {
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "HOME": client_home,
                "QPK_GITHUB_API_URL": gh_url,
                "QUICKPACK_HOME": os.path.join(root, "client-qpk-home"),
            }
            # Configure git redirect so git clone in clean client hits local remote if needed
            subprocess.run(["git", "config", "--file", os.path.join(client_home, ".gitconfig"), "--add", f"url.{remote_dir}.insteadOf", "https://github.com/acme/demo-pkg.git"], check=True)
            subprocess.run(["git", "config", "--file", os.path.join(client_home, ".gitconfig"), "--add", f"url.{remote_dir}.insteadOf", "https://github.com/acme/demo-pkg"], check=True)
            run_qpk(qpk_bin, ["init", "consumer"], client_env, client_proj, captured_logs)
            # Explicitly trust publisher key out-of-band (never imported from registry!)
            owner_v2_pub_file = os.path.join(home_dir, ".config", "qpk", "keys", "owner-v2.pub")
            tr_add = run_qpk(qpk_bin, ["trust", "add", "acme", owner_v2_pub_file], client_env, client_proj, captured_logs)
            assert owner_v2_fp in tr_add.stdout

            run_qpk(qpk_bin, ["add", "github:acme/demo-pkg@^0.1.0"], client_env, client_proj, captured_logs)
            run_qpk(qpk_bin, ["install", "--frozen"], client_env, client_proj, captured_logs)
            run_qpk(qpk_bin, ["verify"], client_env, client_proj, captured_logs)

            # Tampered release asset on GitHub MUST fail closed on fresh install!
            gh_state.corrupt_asset = ("v0.1.0", "demo-pkg-0.1.0-source.tar.gz")
            tamper_proj = os.path.join(root, "tamper-proj")
            os.makedirs(tamper_proj)
            run_qpk(qpk_bin, ["init", "tamper-check"], client_env, tamper_proj, captured_logs)
            run_qpk(qpk_bin, ["add", "github:acme/demo-pkg@^0.1.0"], client_env, tamper_proj, captured_logs, expect_ok=False)
            gh_state.corrupt_asset = None

            # ==================================================================
            # T6: Separate --registry-key, GitHub fail never lists, registry outage + safe --registry-only retry, delist
            # ==================================================================
            print("T6: separate --registry-key, GitHub fail, partial outage + safe --registry-only retry, delist")
            # Delist repo first (verify GitHub release stays untouched!)
            run_qpk(qpk_bin, ["registry", "remove-repo", "acme", "acme/demo-pkg", "--key", "owner-v2"], base_env, root, captured_logs)
            assert "v0.1.0" in gh_state.releases and not gh_state.releases["v0.1.0"]["isDraft"]

            # Bump version to 0.2.0 and test GitHub failure -> NEVER lists on registry
            (Path(repo_dir) / "quickpack.yaml").write_text(
                "package:\n  name: demo-pkg\n  version: 0.2.0\n  kind: lib\n  license: Apache-2.0\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", repo_dir, "add", "quickpack.yaml"], check=True, capture_output=True)
            subprocess.run(["git", "-C", repo_dir, "commit", "-m", "release 0.2.0"], check=True, capture_output=True)
            subprocess.run(["git", "-C", repo_dir, "push", "origin", "main"], check=True, capture_output=True)

            gh_state.fail_create = True
            run_qpk(
                qpk_bin,
                ["publish", "--apply", "--register", "--yes", "--sign-key", "ci-rel", "--registry-key", "alice-v2"],
                base_env,
                repo_dir,
                captured_logs,
                expect_ok=False,
            )
            gh_state.fail_create = False
            assert "acme/demo-pkg" not in reg_state.orgs["acme"]["repos"]

            # Registry outage AFTER GitHub release creation -> partial success + safe retry!
            reg_state.force_outage_post = True
            partial = run_qpk(
                qpk_bin,
                ["publish", "--apply", "--register", "--yes", "--sign-key", "ci-rel", "--registry-key", "alice-v2"],
                base_env,
                repo_dir,
                captured_logs,
                expect_ok=False,
            )
            assert "PARTIAL SUCCESS" in partial.stderr
            assert "https://github.com/acme/demo-pkg/releases/tag/v0.2.0" in partial.stderr
            assert "--registry-only" in partial.stderr
            ci_rel_pub, ci_rel_fp = key_pub("ci-rel")
            assert ci_rel_fp in partial.stdout and alice_v2_fp in partial.stdout

            # Bring registry back up and run safe --registry-only retry (must NOT create/edit/delete GitHub release)
            reg_state.force_outage_post = False
            creates_before = gh_state.create_calls
            edits_before = gh_state.edit_calls
            retry_out = run_qpk(
                qpk_bin,
                ["publish", "--apply", "--register", "--registry-only", "--sign-key", "ci-rel", "--registry-key", "alice-v2"],
                base_env,
                repo_dir,
                captured_logs,
            )
            assert "verified existing GitHub release" in retry_out.stdout
            assert "listed acme/demo-pkg" in retry_out.stdout
            assert gh_state.create_calls == creates_before
            assert gh_state.edit_calls == edits_before
            assert "acme/demo-pkg" in reg_state.orgs["acme"]["repos"]

            # ==================================================================
            # T7: Zero private key material leaked anywhere
            # ==================================================================
            print("T7: private key leak audit across logs, HTTP payloads, and published artifacts")
            secret_markers = ["BEGIN OPENSSH PRIVATE KEY"]
            for pkf in private_key_files:
                lines = [ln.strip() for ln in Path(pkf).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("-----")]
                if lines:
                    secret_markers.append(lines[0][:32])

            for idx, blob in enumerate(captured_logs):
                for marker in secret_markers:
                    assert marker not in blob, f"LEAK in CLI log[{idx}]: found private key material"
            for idx, payload in enumerate(reg_state.http_payloads):
                for marker in secret_markers:
                    assert marker not in payload, f"LEAK in HTTP payload[{idx}]: found private key material"
            for tag, rel in gh_state.releases.items():
                for aname, apath in rel["assets"].items():
                    data = Path(apath).read_bytes()
                    for marker in secret_markers:
                        assert marker.encode("utf-8") not in data, f"LEAK in published asset {tag}/{aname}"

            assert not os.path.exists(evil_marker), "server-supplied command was executed!"
            print("ALL T1-T7 ACCEPTANCE TESTS PASSED")
            return 0
        finally:
            reg_srv.shutdown()
            gh_srv.shutdown()
            trap_srv.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
