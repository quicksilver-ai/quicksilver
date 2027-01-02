#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""Hermetic local-release-folder E2E smoke test for #1641 ready-built packages.

Stages ready-built archives for `qpk` (+ `quickdevice`), `qsrv`, `quickmetal`,
and `qwen4` into an isolated local release folder signed with an ephemeral SSH
test key (zero network, zero GitHub uploads, zero repository mutations), then
proves:
  1. Unmodified `install-qpk.sh` and normal `qpk` builds refuse the test key.
  2. `qpk` and `quickdevice` install and run from the local release folder with
     no Zig and no Xcode (`env -i PATH=/usr/bin:/bin DEVELOPER_DIR=/nonexistent`).
  3. The dedicated `-Dtest-release-key=<public key>` (`[test-key]`) build of `qpk`
     installs ready-built `qsrv`, `quickmetal`, and `qwen4` from the local
     release folder without invoking Zig (enforced by a failing `zig` trap on
     PATH), records `build_mode: prebuilt`, and passes `qpk verify`.
  4. Installed `quickmetal` (`qs_backend_plugin_init_v3`), installed `qsrv`
     (`--version`), and installed `qwen4` (`qsrv recipe help --engine qwen4`
     loading `libqwen4.dylib` via `qs_engine_plugin_init_v2`) all start cleanly
     without Zig or Xcode.

"No Xcode" does not mean "no Apple tools": the install still needs `git` and `/usr/bin/python3` of
the Command Line Tools. The Command Line Tools have no Metal compiler, and the test checks that.

"Start" means: `qsrv --version`, the init call of quickmetal, and `qsrv recipe help` for qwen4. No
model is loaded. The qpk archive is packed here, not by package-qpk.sh, so its minimum macOS version
is not checked. Without --qpk, --quickdevice and --prebuilt-dir, missing binaries are built into the
repository's zig-out.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse


# Has git and python3, but no Metal compiler.
COMMAND_LINE_TOOLS = "/Library/Developer/CommandLineTools"


def run_cmd(cmd, cwd=None, env=None, check=True):
    p = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        timeout=1800,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    if check and p.returncode != 0:
        raise AssertionError(
            f"cmd failed (rc={p.returncode}): {cmd}\n"
            f"STDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_yaml_version(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("  version: "):
                return line.split()[1].strip()
    raise AssertionError(f"missing package.version in {path}")


def pack_deterministic_tar_gz(src_dir: str, out_path: str) -> None:
    files = []
    for root, dirs, fnames in os.walk(src_dir):
        dirs.sort()
        fnames.sort()
        for fn in fnames:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, src_dir).replace(os.sep, "/")
            files.append((rel, full))
    files.sort(key=lambda item: item[0])
    with tarfile.open(out_path, "w:gz", format=tarfile.USTAR_FORMAT) as tf:
        for rel, full in files:
            st = os.lstat(full)
            ti = tarfile.TarInfo(name=rel)
            ti.size = st.st_size
            ti.mode = 0o755 if (st.st_mode & 0o111) else 0o644
            ti.mtime = 0
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            with open(full, "rb") as f:
                tf.addfile(ti, f)


def pack_package_source(repo: str, package: str, stage: str, out_path: str) -> None:
    """The source archive as `qpk publish` packs it: the folder of the package at HEAD, and the license files of the repository that it lacks."""
    os.makedirs(stage)
    run_cmd(["git", "archive", "-o", f"{stage}.tar", f"HEAD:packages/{package}"], cwd=repo)
    run_cmd(["tar", "-xf", f"{stage}.tar", "-C", stage])
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):    # INJECTED_ROOT_NOTICE_FILES in publish_release.zig
        if os.path.isfile(f"{repo}/{name}") and not os.path.lexists(f"{stage}/{name}"):
            shutil.copyfile(f"{repo}/{name}", f"{stage}/{name}")
    pack_deterministic_tar_gz(stage, out_path)


def public_key(ssh_key: str) -> str:
    """'ssh-ed25519 <key>' of a private key, without the comment."""
    with open(ssh_key + ".pub", encoding="utf-8") as f:
        return " ".join(f.read().split()[:2])


def sign_release_dir(rel_dir: str, ssh_key: str, release_meta: dict) -> None:
    """Write release.json, release.pub, SHA256SUMS, and SHA256SUMS.sig in rel_dir, as `qpk publish` does."""
    with open(os.path.join(rel_dir, "release.pub"), "w", encoding="utf-8") as f:
        f.write(public_key(ssh_key) + "\n")
    with open(os.path.join(rel_dir, "release.json"), "w", encoding="utf-8") as f:
        json.dump(release_meta, f, indent=2)
        f.write("\n")

    entries = []
    for name in sorted(os.listdir(rel_dir)):
        if name in ("SHA256SUMS", "SHA256SUMS.sig"):
            continue
        p = os.path.join(rel_dir, name)
        if os.path.isfile(p):
            entries.append(f"{sha256_file(p)}  {name}\n")
    sums_path = os.path.join(rel_dir, "SHA256SUMS")
    with open(sums_path, "w", encoding="utf-8") as f:
        f.writelines(entries)

    run_cmd(["ssh-keygen", "-Y", "sign", "-f", ssh_key, "-n", "qpk-release", sums_path])


def make_signed_bare_repo(
    work_dir: str,
    name: str,
    ssh_key: str,
    tags: list[str],
) -> tuple[str, str]:
    """Create a minimal bare git repo with one commit and SSH-signed annotated tags."""
    bare = os.path.join(work_dir, f"bare-{name}.git")
    src = os.path.join(work_dir, f"seed-{name}")
    os.makedirs(src, exist_ok=True)
    run_cmd(["git", "init", "--bare", "-b", "main", bare])
    run_cmd(["git", "init", "-q", "-b", "main", src])
    run_cmd(["git", "config", "user.name", "Local Smoke"], cwd=src)
    run_cmd(["git", "config", "user.email", "smoke@example.invalid"], cwd=src)
    run_cmd(["git", "config", "gpg.format", "ssh"], cwd=src)
    run_cmd(["git", "config", "user.signingkey", ssh_key], cwd=src)
    with open(os.path.join(src, "README.md"), "w", encoding="utf-8") as f:
        f.write(f"local release smoke seed for {name}\n")
    run_cmd(["git", "add", "README.md"], cwd=src)
    run_cmd(["git", "commit", "-q", "--no-gpg-sign", "-m", "seed"], cwd=src)
    commit_sha = run_cmd(["git", "rev-parse", "HEAD"], cwd=src).stdout.strip()
    run_cmd(["git", "remote", "add", "origin", bare], cwd=src)
    run_cmd(["git", "push", "--no-verify", "-q", "origin", "main"], cwd=src)
    for tag in tags:
        run_cmd(["git", "tag", "-s", "-m", tag, tag], cwd=src)
        run_cmd(["git", "push", "--no-verify", "-q", "origin", tag], cwd=src)
    return bare, commit_sha


# The page size that qpk and install-qpk.sh ask for. A full page makes them ask for the next one.
RELEASES_PER_PAGE = 100


def ask_github(url: str) -> tuple[int, bytes]:
    """Status and body of GitHub's own answer. No answer counts as 502. Uses the same token as qpk, if one is set."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    got = subprocess.run(
        ["curl", "-sSL", "--max-time", "300", "-w", "\n%{http_code}", "-K", "-", url],
        input=f'header = "Authorization: Bearer {token}"\n'.encode() if token else b"",
        capture_output=True,
    )
    body, _, code = got.stdout.rpartition(b"\n")
    return (int(code) if got.returncode == 0 else 502), body


def start_local_release_server(
    release_root: str,
    repo_releases: dict[str, list[dict]],
    bare_repos: dict[str, str],
    public: dict[str, list[dict]] | None = None,
):
    """Serve staged local-release directories + signed tag metadata over 127.0.0.1 HTTP.

    `public` maps a repository to GitHub's own list of its releases. With it, the server lists those after the
    staged ones, and asks GitHub for everything that it does not have. Without it, nothing leaves this machine.
    """
    # GitHub allows 60 API requests an hour without a token, so the same question goes there only once.
    answers: dict[str, tuple[int, bytes]] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _not_staged(self, url: str):
            if public is None:
                self._send_json(404, {"message": "Not Found"})
                return
            code, body = answers.get(url) or ask_github(url)
            if code == 200 and url.startswith("https://api.github.com/"):
                answers[url] = code, body
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            base_url = f"http://127.0.0.1:{self.server.server_port}"
            api_url = f"https://api.github.com{self.path}"

            m = re.match(r"^/repos/([^/]+/[^/]+)/releases$", path)
            if m:
                slug = m.group(1)
                rels = repo_releases.get(slug)
                listed = (public or {}).get(slug)
                if rels is None and listed is None:
                    self._not_staged(api_url)
                    return
                out = []
                for rel in rels or []:
                    tag = rel["tag"]
                    rel_dir = rel["dir"]
                    assets = []
                    for aname in sorted(os.listdir(rel_dir)):
                        fpath = os.path.join(rel_dir, aname)
                        if os.path.isfile(fpath):
                            assets.append({
                                "name": aname,
                                "browser_download_url": (
                                    f"{base_url}/download/{slug}/"
                                    f"{urllib.parse.quote(tag)}/{urllib.parse.quote(aname)}"
                                ),
                            })
                    out.append({
                        "tag_name": tag,
                        "draft": False,
                        "prerelease": False,
                        "target_commitish": rel["commit"],
                        "assets": assets,
                    })
                page = int(urllib.parse.parse_qs(parsed.query).get("page", ["1"])[0])
                self._send_json(200, (out + (listed or []))[(page - 1) * RELEASES_PER_PAGE : page * RELEASES_PER_PAGE])
                return

            mt = re.match(r"^/repos/([^/]+/[^/]+)/git/tags/([0-9a-f]{40})$", path)
            if mt:
                slug, tag_sha = mt.group(1), mt.group(2)
                bare = bare_repos.get(slug)
                if not bare:
                    self._not_staged(api_url)
                    return
                cat = subprocess.run(
                    ["git", "--git-dir", bare, "cat-file", "tag", tag_sha],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                )
                if cat.returncode != 0:
                    self._not_staged(api_url)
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
                tail = path[len("/download/"):]
                parts4 = tail.split("/", 3)
                candidates = []
                if len(parts4) == 4:
                    owner, repo_name, tag_q, aname_q = parts4
                    slug = f"{owner}/{repo_name}"
                    tag = urllib.parse.unquote(tag_q)
                    aname = urllib.parse.unquote(aname_q)
                    candidates = [(rel, aname) for rel in repo_releases.get(slug, []) if rel["tag"] == tag]
                else:
                    parts2 = tail.split("/", 1)
                    if len(parts2) == 2:
                        tag = urllib.parse.unquote(parts2[0])
                        aname = urllib.parse.unquote(parts2[1])
                        for rels in repo_releases.values():
                            for rel in rels:
                                if rel["tag"] == tag:
                                    candidates.append((rel, aname))
                for rel, aname in candidates:
                    fpath = os.path.join(rel["dir"], aname)
                    if os.path.isfile(fpath):
                        with open(fpath, "rb") as f:
                            data = f.read()
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                # qpk loads a locked release from /download/<tag>/<file>, without the name of the repository.
                tag, _, aname = tail.partition("/")
                for slug, listed in (public or {}).items():
                    if any(rel["tag_name"] == urllib.parse.unquote(tag) for rel in listed):
                        self._not_staged(f"https://github.com/{slug}/releases/download/{tag}/{aname}")
                        return
                self.send_error(404)
                return

            self._not_staged(api_url)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def build_smoke_qwen4_prebuilt(
    repo_root: str,
    work_dir: str,
    gpu_family: str,
    macos_min: str,
    out_dir: str,
) -> tuple[str, dict, str]:
    """Build a standalone Mach-O arm64 `libqwen4.dylib` implementing copy-out ABI v2.

    Compiles against the real `packages/quickengine/include/quickengine.h` using
    `/usr/bin/cc`, verifies ad-hoc signing + `@rpath/libqwen4.dylib`, and packs
    both a prebuilt archive (`qwen4-0.1.0-darwin-arm64-metal-<gpu>.tar.gz`) and a
    matching source archive (`qwen4-0.1.0-source.tar.gz`).
    """
    inc_dir = os.path.join(repo_root, "packages/quickengine/include")
    c_src = os.path.join(work_dir, "qwen4_smoke_engine.c")
    with open(c_src, "w", encoding="utf-8") as f:
        f.write(
            '#include "quickengine.h"\n'
            "#include <string.h>\n"
            "\n"
            "static bool sm_probe(QsStr d, QsStr c, QsVerdict* o) {\n"
            "    (void)d; (void)c;\n"
            "    if (o) { memset(o, 0, sizeof(*o)); o->code = QS_VERDICT_OK; }\n"
            "    return true;\n"
            "}\n"
            "static QsVerdict sm_load_bytes(const QsOpen* o, uint64_t* b) {\n"
            "    (void)o; if (b) *b = 0;\n"
            "    QsVerdict v; memset(&v, 0, sizeof(v)); v.code = QS_VERDICT_OK; return v;\n"
            "}\n"
            "static void* sm_open(const QsOpen* o, QsInfo* i, QsVerdict* v) {\n"
            "    (void)o; (void)i;\n"
            "    if (v) {\n"
            "        memset(v, 0, sizeof(*v));\n"
            "        v->code = QS_VERDICT_UNSUPPORTED;\n"
            '        memcpy(v->why, "smoke engine requires weights", 29);\n'
            "    }\n"
            "    return NULL;\n"
            "}\n"
            "static void sm_close(void* e) { (void)e; }\n"
            "static QsVerdict sm_submit(void* e, uint64_t id, const QsRequest* r, QsSink s) {\n"
            "    (void)e; (void)id; (void)r; (void)s;\n"
            "    QsVerdict v; memset(&v, 0, sizeof(v)); v.code = QS_VERDICT_UNSUPPORTED; return v;\n"
            "}\n"
            "static void sm_cancel(void* e, uint64_t id) { (void)e; (void)id; }\n"
            "static bool sm_step(void* e, uint64_t u) { (void)e; (void)u; return false; }\n"
            "static void sm_status(void* e, QsStatus* o) { (void)e; if (o) memset(o, 0, sizeof(*o)); }\n"
            "static void sm_memory(void* e, QsMemory* o) { (void)e; if (o) memset(o, 0, sizeof(*o)); }\n"
            "static size_t sm_report(void* e, uint8_t w, uint8_t* b, size_t c) {\n"
            "    (void)e; (void)w; (void)b; (void)c; return 0;\n"
            "}\n"
            "static uint64_t sm_trim(void* e, uint64_t w) { (void)e; (void)w; return 0; }\n"
            "\n"
            "int qs_engine_plugin_init_v2(QsEngine* out_table, uint32_t cap, uint32_t* out_written) {\n"
            "    if (!out_table || !out_written || cap < sizeof(QsEngine)) return QS_ENGINE_ERR_INVALID_ARG;\n"
            "    memset(out_table, 0, sizeof(*out_table));\n"
            "    out_table->size = (uint32_t)sizeof(QsEngine);\n"
            "    out_table->version = QS_ENGINE_ABI_VERSION;\n"
            "    out_table->probe = sm_probe;\n"
            "    out_table->load_bytes = sm_load_bytes;\n"
            "    out_table->open = sm_open;\n"
            "    out_table->close = sm_close;\n"
            "    out_table->submit = sm_submit;\n"
            "    out_table->cancel = sm_cancel;\n"
            "    out_table->step = sm_step;\n"
            "    out_table->status = sm_status;\n"
            "    out_table->memory = sm_memory;\n"
            "    out_table->report_json = sm_report;\n"
            "    out_table->trim = sm_trim;\n"
            "    *out_written = (uint32_t)sizeof(QsEngine);\n"
            "    return QS_ENGINE_OK;\n"
            "}\n"
            "\n"
            "size_t qs_engine_options_schema_v1(uint8_t* out_buf, size_t cap) {\n"
            '    static const char kSchema[] = "{\\"schema\\":1,\\"options\\":[{\\"name\\":\\"qwen4_route\\",\\"type\\":\\"string\\",\\"default\\":\\"hint8\\",\\"help\\":\\"Ready-built qwen4 local release smoke option\\"}]}";\n'
            "    const size_t n = sizeof(kSchema) - 1;\n"
            "    if (out_buf && cap >= n) memcpy(out_buf, kSchema, n);\n"
            "    return n;\n"
            "}\n"
        )

    pkg_root = os.path.join(work_dir, "qwen4-prebuilt-root")
    os.makedirs(os.path.join(pkg_root, "zig-out/lib"), exist_ok=True)
    os.makedirs(os.path.join(pkg_root, "recipes/metal"), exist_ok=True)
    dylib_path = os.path.join(pkg_root, "zig-out/lib/libqwen4.dylib")
    run_cmd([
        "/usr/bin/cc",
        "-O2",
        "-shared",
        "-target",
        f"arm64-apple-macos{macos_min}",
        "-install_name",
        "@rpath/libqwen4.dylib",
        f"-I{inc_dir}",
        "-o",
        dylib_path,
        c_src,
    ])
    run_cmd(["codesign", "--force", "--sign", "-", dylib_path])
    os.chmod(dylib_path, 0o755)

    manifest_text = (
        "package:\n"
        "  name: qwen4\n"
        "  version: 0.1.0\n"
        "  kind: model\n"
        "  license: Apache-2.0\n"
        '  description: "Qwen4 ready-built engine smoke fixture"\n'
        "\n"
        "entrypoints:\n"
        "  metal:\n"
        "    library: zig-out/lib/libqwen4{ext}\n"
        "    symbol: qs_engine_plugin_init_v2\n"
        "    build: zig build -Doptimize=ReleaseFast\n"
    )
    recipe_text = (
        "recipe:\n"
        "  schema: 2\n"
        '  description: "Qwen4 base Apple Silicon Metal serving recipe"\n'
        "\n"
        "target:\n"
        "  vendor: apple\n"
        "  os: macos\n"
        "  arch: arm64\n"
        "\n"
        "serve:\n"
        "  context: 16384\n"
        "  max_concurrent: 1\n"
    )
    with open(os.path.join(pkg_root, "quickpack.yaml"), "w", encoding="utf-8") as f:
        f.write(manifest_text)
    with open(os.path.join(pkg_root, "recipes/metal/default.yaml"), "w", encoding="utf-8") as f:
        f.write(recipe_text)
    shutil.copyfile(os.path.join(repo_root, "LICENSE"), os.path.join(pkg_root, "LICENSE"))
    with open(os.path.join(pkg_root, "NOTICE"), "w", encoding="utf-8") as f:
        f.write("Quicksilver Qwen4 Smoke Fixture\n")

    fam_suffix = f"-{gpu_family}" if gpu_family else ""
    pb_name = f"qwen4-0.1.0-darwin-arm64-metal{fam_suffix}.tar.gz"
    pb_path = os.path.join(out_dir, pb_name)
    pack_deterministic_tar_gz(pkg_root, pb_path)

    src_root = os.path.join(work_dir, "qwen4-source-root")
    os.makedirs(os.path.join(src_root, "recipes/metal"), exist_ok=True)
    with open(os.path.join(src_root, "quickpack.yaml"), "w", encoding="utf-8") as f:
        f.write(manifest_text)
    with open(os.path.join(src_root, "recipes/metal/default.yaml"), "w", encoding="utf-8") as f:
        f.write(recipe_text)
    shutil.copyfile(os.path.join(repo_root, "LICENSE"), os.path.join(src_root, "LICENSE"))
    with open(os.path.join(src_root, "NOTICE"), "w", encoding="utf-8") as f:
        f.write("Quicksilver Qwen4 Smoke Fixture\n")
    src_name = "qwen4-0.1.0-source.tar.gz"
    src_path = os.path.join(out_dir, src_name)
    pack_deterministic_tar_gz(src_root, src_path)

    pb_meta = {
        "name": pb_name,
        "sha256": sha256_file(pb_path),
        "kind": "prebuilt",
        "os": "macos",
        "arch": "arm64",
        "min_os": macos_min,
        "backend": "metal",
        "abi": {
            "engine_abi": 2,
            "model_abi": 3,
        },
        "binaries": [
            {
                "path": "zig-out/lib/libqwen4.dylib",
                "sha256": sha256_file(dylib_path),
            }
        ],
    }
    if gpu_family:
        pb_meta["gpu_families"] = [gpu_family]

    return pb_path, pb_meta, src_path


def make_minimal_source_archive(repo_root: str, work_dir: str, subdir: str, out_path: str) -> None:
    """Create a deterministic minimal source archive for lockfile source-tree hashing."""
    stage = os.path.join(work_dir, "src-" + subdir.replace("/", "_"))
    dst = os.path.join(stage, subdir)
    os.makedirs(dst, exist_ok=True)
    shutil.copyfile(os.path.join(repo_root, "LICENSE"), os.path.join(stage, "LICENSE"))
    shutil.copyfile(
        os.path.join(repo_root, subdir, "quickpack.yaml"),
        os.path.join(dst, "quickpack.yaml"),
    )
    pack_deterministic_tar_gz(stage, out_path)


def compile_quickmetal_dlopen_smoke(work_dir: str, macos_min: str) -> str:
    """Compile a libSystem-only C smoke binary that dlopens quickmetal & calls qs_backend_plugin_init_v3."""
    c_path = os.path.join(work_dir, "qm_dlopen_smoke.c")
    bin_path = os.path.join(work_dir, "qm_dlopen_smoke")
    with open(c_path, "w", encoding="utf-8") as f:
        f.write(
            "#include <dlfcn.h>\n"
            "#include <stdint.h>\n"
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "typedef int (*init_v3_fn)(void*, uint32_t, uint32_t*, uint32_t*);\n"
            "int main(int argc, char** argv) {\n"
            "    if (argc != 3) return 2;\n"
            "    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);\n"
            "    if (!h) { fprintf(stderr, \"dlopen failed: %s\\n\", dlerror()); return 1; }\n"
            "    init_v3_fn fn = (init_v3_fn)dlsym(h, \"qs_backend_plugin_init_v3\");\n"
            "    if (!fn) { fprintf(stderr, \"missing init_v3: %s\\n\", dlerror()); dlclose(h); return 1; }\n"
            "    uint8_t buf[4096]; memset(buf, 0, sizeof(buf));\n"
            "    uint32_t written = 0, abi = 0;\n"
            "    int rc = fn(buf, (uint32_t)sizeof(buf), &written, &abi);\n"
            "    if (rc != 0 || abi != (uint32_t)strtoul(argv[2], NULL, 10) || written < 104u) {\n"
            "        fprintf(stderr, \"init_v3 bad rc=%d abi=%u written=%u\\n\", rc, abi, written);\n"
            "        dlclose(h); return 1;\n"
            "    }\n"
            "    if (buf[4] != 0u) { fprintf(stderr, \"expected Metal kind=0 got %u\\n\", buf[4]); dlclose(h); return 1; }\n"
            "    printf(\"quickmetal init_v3 PASS (abi=%u kind=%u bytes=%u)\\n\", abi, (unsigned)buf[4], written);\n"
            "    dlclose(h); return 0;\n"
            "}\n"
        )
    run_cmd([
        "/usr/bin/cc",
        "-O2",
        "-target",
        f"arm64-apple-macos{macos_min}",
        "-o",
        bin_path,
        c_path,
    ])
    return bin_path


def main() -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        print(
            f"test-qpk-prebuilt-local-smoke: SKIP (requires Darwin-arm64 for quickmetal + Metal qwen4; got {platform.system()}-{platform.machine()})"
        )
        return

    parser = argparse.ArgumentParser()
    parser.add_argument("--qpk", default="", help="Path to normal release qpk binary")
    parser.add_argument("--quickdevice", default="", help="Path to quickdevice binary")
    parser.add_argument(
        "--prebuilt-dir",
        default="",
        help="Optional dir holding prebuilt qpk-*.tar.gz, qsrv-*.tar.gz (+ .meta.json), quickmetal-*.tar.gz (+ .meta.json)",
    )
    parser.add_argument(
        "--qwen4-archive",
        default="",
        help="Optional real qwen4 prebuilt .tar.gz (with sibling .meta.json and source archive)",
    )
    args = parser.parse_args()

    # The user's git config (hooks, signing program) must not reach the test's repositories.
    os.environ["GIT_CONFIG_GLOBAL"] = "/dev/null"
    os.environ["GIT_CONFIG_NOSYSTEM"] = "1"

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    zig = os.environ.get("ZIG", "zig")
    macos_min = "15.0"

    qpk_ver = parse_yaml_version(os.path.join(repo_root, "packages/quickpack/quickpack.yaml"))
    qd_ver = parse_yaml_version(os.path.join(repo_root, "packages/quickdevice/quickpack.yaml"))
    qsrv_ver = parse_yaml_version(os.path.join(repo_root, "packages/quickserve/quickpack.yaml"))
    qm_ver = parse_yaml_version(os.path.join(repo_root, "packages/backends/quickmetal/quickpack.yaml"))
    head_sha = run_cmd(["git", "rev-parse", "HEAD"], cwd=repo_root).stdout.strip()

    work = os.path.realpath(tempfile.mkdtemp(prefix="qpk-prebuilt-local-smoke."))
    srv = None
    try:
        # 0. Ensure normal qpk, [test-key] qpk, quickdevice, and packaged archives exist.
        qpk_normal = os.path.abspath(args.qpk) if args.qpk else os.path.join(repo_root, "zig-out/bin/qpk")
        qd_bin = os.path.abspath(args.quickdevice) if args.quickdevice else os.path.join(repo_root, "zig-out/bin/quickdevice")
        if not (os.access(qpk_normal, os.X_OK) and os.access(qd_bin, os.X_OK)):
            run_cmd([zig, "build", "qpk", "quickdevice", "-Dprecompile-metal=false"], cwd=repo_root)

        r_norm_v = run_cmd([qpk_normal, "--version"])
        normal_ver_out = (r_norm_v.stdout + r_norm_v.stderr).strip()
        assert normal_ver_out.startswith(f"qpk {qpk_ver} "), f"unexpected normal qpk --version: {normal_ver_out}"
        assert "[test-key]" not in normal_ver_out, f"expected normal qpk without [test-key], got: {normal_ver_out}"

        # One key signs the releases and the tags. It is only in the temp dir.
        ssh_key = os.path.join(work, "ephemeral_ed25519")
        run_cmd(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", ssh_key])
        test_key_fp = run_cmd(["ssh-keygen", "-lf", f"{ssh_key}.pub"]).stdout.split()[1]
        tk_prefix = os.path.join(work, "test-key-prefix")
        run_cmd(
            [
                zig,
                "build",
                "qpk",
                "-Dprecompile-metal=false",
                f"-Dtest-release-key={public_key(ssh_key)}",
                "--prefix",
                tk_prefix,
            ],
            cwd=repo_root,
        )
        qpk_test_key = os.path.join(tk_prefix, "bin/qpk")
        r_tk_v = run_cmd([qpk_test_key, "--version"])
        tk_ver_out = (r_tk_v.stdout + r_tk_v.stderr).strip()
        assert "[test-key]" in tk_ver_out, f"expected [test-key] stamp in qpk --version, got: {tk_ver_out}"

        # Probe host GPU family via quickdevice so qwen4 prebuilt metadata matches this Apple Silicon box.
        probe_raw = run_cmd([qd_bin, "probe", "--no-overlay", "--json"]).stdout
        probe = json.loads(probe_raw)
        gpu_family = str(probe.get("gpu_family") or "").strip().lower()
        assert gpu_family.startswith("apple"), f"expected Apple GPU family from quickdevice probe, got: {probe}"

        pkg_stage = os.path.join(work, "packaged")
        os.makedirs(pkg_stage, exist_ok=True)
        qpk_arc_name = f"qpk-{qpk_ver}-darwin-arm64.tar.gz"
        qsrv_arc_name = f"qsrv-{qsrv_ver}-darwin-arm64.tar.gz"
        qm_arc_name = f"quickmetal-{qm_ver}-darwin-arm64-metal.tar.gz"

        if args.prebuilt_dir:
            pb_in = os.path.abspath(args.prebuilt_dir)
            for fn in [
                qpk_arc_name,
                qsrv_arc_name,
                f"{qsrv_arc_name}.meta.json",
                qm_arc_name,
                f"{qm_arc_name}.meta.json",
            ]:
                src_p = os.path.join(pb_in, fn)
                assert os.path.isfile(src_p), f"missing --prebuilt-dir asset: {src_p}"
                shutil.copyfile(src_p, os.path.join(pkg_stage, fn))
        else:
            # Use the repo's own packaging scripts!
            # 1) qpk + quickdevice archive
            qpk_bin_stage = os.path.join(work, "qpk-bin-stage")
            os.makedirs(qpk_bin_stage, exist_ok=True)
            shutil.copyfile(qpk_normal, os.path.join(qpk_bin_stage, "qpk"))
            shutil.copyfile(qd_bin, os.path.join(qpk_bin_stage, "quickdevice"))
            os.chmod(os.path.join(qpk_bin_stage, "qpk"), 0o755)
            os.chmod(os.path.join(qpk_bin_stage, "quickdevice"), 0o755)
            pack_deterministic_tar_gz(qpk_bin_stage, os.path.join(pkg_stage, qpk_arc_name))
            # 2) qsrv ready-built archive + .meta.json (scripts/package-qsrv.sh)
            run_cmd(
                [
                    "bash",
                    os.path.join(repo_root, "scripts/package-qsrv.sh"),
                    "--out-dir",
                    pkg_stage,
                    "--qpk",
                    qpk_normal,
                    "darwin-arm64",
                ],
                cwd=repo_root,
            )
            # 3) quickmetal ready-built archive + .meta.json (scripts/package-quickmetal.sh)
            run_cmd(
                [
                    "bash",
                    os.path.join(repo_root, "scripts/package-quickmetal.sh"),
                    "--out-dir",
                    pkg_stage,
                    "darwin-arm64-metal",
                ],
                cwd=repo_root,
            )

        # 1. The repositories with their signed tags.
        bare_qs, qs_commit = make_signed_bare_repo(
            work, "quicksilver", ssh_key, [f"qsrv-v{qsrv_ver}", f"quickmetal-v{qm_ver}"]
        )
        bare_q4, q4_commit = make_signed_bare_repo(work, "qwen4", ssh_key, ["qwen4-v0.1.0"])

        # 2. Populate ONE local release folder (`<work>/local-releases/`).
        rel_root = os.path.join(work, "local-releases")

        # 2a. qpk release folder (for install-qpk.sh --release-dir)
        qpk_rel_dir = os.path.join(rel_root, f"qpk-v{qpk_ver}")
        os.makedirs(qpk_rel_dir, exist_ok=True)
        shutil.copyfile(os.path.join(pkg_stage, qpk_arc_name), os.path.join(qpk_rel_dir, qpk_arc_name))
        qpk_src_name = f"quickpack-{qpk_ver}-source.tar.gz"
        make_minimal_source_archive(repo_root, work, "packages/quickpack", os.path.join(qpk_rel_dir, qpk_src_name))
        shutil.copyfile(os.path.join(repo_root, "scripts/install-qpk.sh"), os.path.join(qpk_rel_dir, "install-qpk.sh"))
        with open(os.path.join(repo_root, "scripts/install-qpk.sh"), "r", encoding="utf-8") as f:
            inst_orig_text = f.read()
        m_zig = re.search(r"""zig_version\s*=\s*['"]([^'"]+)['"]""", inst_orig_text)
        assert m_zig is not None, "could not find zig_version in scripts/install-qpk.sh"
        with open(os.path.join(qpk_rel_dir, "provenance.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "repository": "quicksilver-ai/quicksilver",
                    "tag": f"qpk-v{qpk_ver}",
                    "commit": head_sha,
                    "zig": m_zig.group(1),
                    "quickdevice": qd_ver,
                },
                f,
                indent=2,
            )
            f.write("\n")
        sign_release_dir(
            qpk_rel_dir,
            ssh_key,
            {
                "schema": 1,
                "package": "quickpack",
                "version": qpk_ver,
                "tag": f"qpk-v{qpk_ver}",
                "commit": head_sha,
                "source_archive": qpk_src_name,
                "assets": [
                    {
                        "name": qpk_src_name,
                        "sha256": sha256_file(os.path.join(qpk_rel_dir, qpk_src_name)),
                        "kind": "source",
                    },
                    {
                        "name": qpk_arc_name,
                        "sha256": sha256_file(os.path.join(qpk_rel_dir, qpk_arc_name)),
                        "kind": "prebuilt",
                        "os": "macos",
                        "arch": "arm64",
                        "min_os": macos_min,
                    },
                ],
            },
        )

        # 2b. qsrv release folder (`quicksilver-ai/quicksilver` tag `qsrv-v<ver>`)
        def receipt_to_release_asset(receipt: dict) -> dict:
            # Strip build-receipt-only keys (`schema`, `toolchain`) just like `qpk publish`.
            asset = {k: v for k, v in receipt.items() if k not in ("schema", "toolchain")}
            asset["kind"] = "prebuilt"
            return asset

        qsrv_rel_dir = os.path.join(rel_root, "quicksilver-ai/quicksilver", f"qsrv-v{qsrv_ver}")
        os.makedirs(qsrv_rel_dir, exist_ok=True)
        shutil.copyfile(os.path.join(pkg_stage, qsrv_arc_name), os.path.join(qsrv_rel_dir, qsrv_arc_name))
        qsrv_src_name = f"quickserve-{qsrv_ver}-source.tar.gz"
        make_minimal_source_archive(repo_root, work, "packages/quickserve", os.path.join(qsrv_rel_dir, qsrv_src_name))
        with open(os.path.join(pkg_stage, f"{qsrv_arc_name}.meta.json"), "r", encoding="utf-8") as f:
            qsrv_meta = receipt_to_release_asset(json.load(f))
        sign_release_dir(
            qsrv_rel_dir,
            ssh_key,
            {
                "schema": 1,
                "package": "quickserve",
                "version": qsrv_ver,
                "tag": f"qsrv-v{qsrv_ver}",
                "commit": qs_commit,
                "source_archive": qsrv_src_name,
                "assets": [
                    {
                        "name": qsrv_src_name,
                        "sha256": sha256_file(os.path.join(qsrv_rel_dir, qsrv_src_name)),
                        "kind": "source",
                    },
                    qsrv_meta,
                ],
            },
        )

        # 2c. quickmetal release folder (`quicksilver-ai/quicksilver` tag `quickmetal-v<ver>`)
        qm_rel_dir = os.path.join(rel_root, "quicksilver-ai/quicksilver", f"quickmetal-v{qm_ver}")
        os.makedirs(qm_rel_dir, exist_ok=True)
        shutil.copyfile(os.path.join(pkg_stage, qm_arc_name), os.path.join(qm_rel_dir, qm_arc_name))
        qm_src_name = f"quickmetal-{qm_ver}-source.tar.gz"
        make_minimal_source_archive(repo_root, work, "packages/backends/quickmetal", os.path.join(qm_rel_dir, qm_src_name))
        with open(os.path.join(pkg_stage, f"{qm_arc_name}.meta.json"), "r", encoding="utf-8") as f:
            qm_meta = receipt_to_release_asset(json.load(f))
        sign_release_dir(
            qm_rel_dir,
            ssh_key,
            {
                "schema": 1,
                "package": "quickmetal",
                "version": qm_ver,
                "tag": f"quickmetal-v{qm_ver}",
                "commit": qs_commit,
                "source_archive": qm_src_name,
                "assets": [
                    {
                        "name": qm_src_name,
                        "sha256": sha256_file(os.path.join(qm_rel_dir, qm_src_name)),
                        "kind": "source",
                    },
                    qm_meta,
                ],
            },
        )

        # 2d. qwen4 release folder (`quicksilver-ai/qwen4` tag `qwen4-v0.1.0`)
        qwen4_rel_dir = os.path.join(rel_root, "quicksilver-ai/qwen4", "qwen4-v0.1.0")
        os.makedirs(qwen4_rel_dir, exist_ok=True)
        if args.qwen4_archive:
            q4_pb_in = os.path.abspath(args.qwen4_archive)
            q4_pb_name = os.path.basename(q4_pb_in)
            shutil.copyfile(q4_pb_in, os.path.join(qwen4_rel_dir, q4_pb_name))
            with open(f"{q4_pb_in}.meta.json", "r", encoding="utf-8") as f:
                q4_meta = receipt_to_release_asset(json.load(f))
            q4_src_name = "qwen4-0.1.0-source.tar.gz"
            q4_src_in = os.path.join(os.path.dirname(q4_pb_in), q4_src_name)
            shutil.copyfile(q4_src_in, os.path.join(qwen4_rel_dir, q4_src_name))
        else:
            q4_pb_path, q4_meta, q4_src_path = build_smoke_qwen4_prebuilt(
                repo_root, work, gpu_family, macos_min, qwen4_rel_dir
            )
            q4_src_name = os.path.basename(q4_src_path)
        sign_release_dir(
            qwen4_rel_dir,
            ssh_key,
            {
                "schema": 1,
                "package": "qwen4",
                "version": "0.1.0",
                "tag": "qwen4-v0.1.0",
                "commit": q4_commit,
                "source_archive": q4_src_name,
                "assets": [
                    {
                        "name": q4_src_name,
                        "sha256": sha256_file(os.path.join(qwen4_rel_dir, q4_src_name)),
                        "kind": "source",
                    },
                    q4_meta,
                ],
            },
        )

        # Start read-only loopback HTTP stand-in serving the local release folder.
        repo_releases = {
            "quicksilver-ai/quicksilver": [
                {"tag": f"qsrv-v{qsrv_ver}", "dir": qsrv_rel_dir, "commit": qs_commit},
                {"tag": f"quickmetal-v{qm_ver}", "dir": qm_rel_dir, "commit": qs_commit},
            ],
            "quicksilver-ai/qwen4": [
                {"tag": "qwen4-v0.1.0", "dir": qwen4_rel_dir, "commit": q4_commit},
            ],
        }
        bare_repos = {
            "quicksilver-ai/quicksilver": bare_qs,
            "quicksilver-ai/qwen4": bare_q4,
        }
        srv = start_local_release_server(rel_root, repo_releases, bare_repos)
        api_url = f"http://127.0.0.1:{srv.server_port}"

        git_rewrite_env = {
            "GIT_CONFIG_COUNT": "2",
            "GIT_CONFIG_KEY_0": f"url.file://{bare_qs}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://github.com/quicksilver-ai/quicksilver.git",
            "GIT_CONFIG_KEY_1": f"url.file://{bare_q4}.insteadOf",
            "GIT_CONFIG_VALUE_1": "https://github.com/quicksilver-ai/qwen4.git",
        }

        # Create trap shims for zig and compiler/Xcode tools so ANY invocation fails loudly!
        trap_bin = os.path.join(work, "trap-bin")
        os.makedirs(trap_bin, exist_ok=True)
        zig_trap_log = os.path.join(work, "zig-trap.hit")
        for tool_name in ("zig", "clang", "cc", "xcodebuild", "xcrun", "metal"):
            trap_path = os.path.join(trap_bin, tool_name)
            with open(trap_path, "w", encoding="utf-8") as f:
                f.write(
                    "#!/bin/sh\n"
                    f'echo "{tool_name.upper()}_INVOKED: $*" > "{zig_trap_log}"\n'
                    f'echo "FAIL: {tool_name} must never be invoked during ready-built install or startup" >&2\n'
                    "exit 99\n"
                )
            os.chmod(trap_path, 0o755)

        # A call of /usr/bin/xcrun by its full path passes the trap, so it must not find a Metal compiler.
        assert os.path.isdir(COMMAND_LINE_TOOLS), f"needs the Command Line Tools at {COMMAND_LINE_TOOLS}"
        for dev_dir in (COMMAND_LINE_TOOLS, "/nonexistent"):
            r_metal = run_cmd(
                ["/usr/bin/xcrun", "--find", "metal"],
                env={"PATH": "/usr/bin:/bin", "HOME": work, "DEVELOPER_DIR": dev_dir},
                check=False,
            )
            assert r_metal.returncode != 0, f"xcrun finds a Metal compiler with DEVELOPER_DIR={dev_dir}: {r_metal.stdout}"

        consumer_yaml = (
            "package:\n"
            "  name: smoke-consumer\n"
            "  version: 0.1.0\n"
            "  license: Apache-2.0\n"
            "libs:\n"
            "  quickserve:\n"
            "    source: github\n"
            "    repo: quicksilver-ai/quicksilver\n"
            "    subdir: packages/quickserve\n"
            f'    version: "^{qsrv_ver}"\n'
            "backends:\n"
            "  quickmetal:\n"
            "    source: github\n"
            "    repo: quicksilver-ai/quicksilver\n"
            "    subdir: packages/backends/quickmetal\n"
            f'    version: "^{qm_ver}"\n'
            "models:\n"
            "  qwen4:\n"
            "    source: github\n"
            "    repo: quicksilver-ai/qwen4\n"
            '    version: "^0.1.0"\n'
        )

        # ── PASS 1: Normal builds MUST refuse the ephemeral test key ───────────
        # 1a. Unmodified install-qpk.sh refuses the ephemeral-signed local release folder.
        neg_home = os.path.join(work, "neg-home")
        os.makedirs(neg_home, exist_ok=True)
        neg_inst_env = {
            "PATH": f"{trap_bin}:/usr/bin:/bin",
            "HOME": neg_home,
            "DEVELOPER_DIR": COMMAND_LINE_TOOLS,
        }
        r_unmod = run_cmd(
            ["bash", os.path.join(repo_root, "scripts/install-qpk.sh"), "--release-dir", qpk_rel_dir],
            env=neg_inst_env,
            check=False,
        )
        assert r_unmod.returncode != 0 and "SHA256SUMS is not signed by a key of quicksilver-ai" in r_unmod.stderr, (
            f"unmodified install-qpk.sh must refuse the test key: rc={r_unmod.returncode}\nSTDERR:\n{r_unmod.stderr}"
        )

        # 1b. A normal qpk build refuses the test key.
        neg_consumer = os.path.join(work, "neg-consumer")
        os.makedirs(neg_consumer, exist_ok=True)
        with open(os.path.join(neg_consumer, "quickpack.yaml"), "w", encoding="utf-8") as f:
            f.write(consumer_yaml)
        neg_env = {
            **neg_inst_env,
            "QUICKPACK_HOME": os.path.join(work, "neg-qpk-home"),
            "QPK_GITHUB_API_URL": api_url,
            **git_rewrite_env,
        }

        def normal_qpk_refuses(command):
            r_neg = run_cmd([qpk_normal, command, "--local", "--endpoint", "metal"], cwd=neg_consumer, env=neg_env, check=False)
            assert r_neg.returncode != 0 and f"signed with unrecognized key {test_key_fp}" in r_neg.stderr, (
                f"normal qpk must refuse the test key on {command}: rc={r_neg.returncode}\nSTDERR:\n{r_neg.stderr}"
            )
            assert not os.path.exists(os.path.join(neg_consumer, ".quickpack/models/qwen4"))

        normal_qpk_refuses("lock")
        assert not os.path.exists(zig_trap_log), "zig trap hit during negative test!"
        print("PASS 1: unmodified install-qpk.sh and a normal qpk build refuse the test key")

        # ── PASS 2: Install & start qpk + quickdevice from local release folder WITHOUT Zig ──
        clean_home = os.path.join(work, "clean-home")
        os.makedirs(clean_home, exist_ok=True)
        stamped_inst = os.path.join(work, "install-qpk-rehearsal.sh")
        with open(os.path.join(repo_root, "scripts/install-qpk.sh"), "r", encoding="utf-8") as f:
            inst_src = f.read()
        stamped_src, n_sub = re.subn(r"(?m)^ssh-ed25519 \S+$", public_key(ssh_key), inst_src)
        assert n_sub in (1, 2), "failed to put the test key into scripts/install-qpk.sh"
        with open(stamped_inst, "w", encoding="utf-8") as f:
            f.write(stamped_src)
        os.chmod(stamped_inst, 0o755)

        inst_env = {
            "PATH": f"{trap_bin}:/usr/bin:/bin",
            "HOME": clean_home,
            "DEVELOPER_DIR": COMMAND_LINE_TOOLS,
        }
        run_cmd(["bash", stamped_inst, "--release-dir", qpk_rel_dir], env=inst_env)

        installed_qpk = os.path.join(clean_home, ".local/bin/qpk")
        installed_qd = os.path.join(clean_home, ".local/bin/quickdevice")
        assert os.access(installed_qpk, os.X_OK), f"missing installed qpk: {installed_qpk}"
        assert os.access(installed_qd, os.X_OK), f"missing installed quickdevice: {installed_qd}"

        no_zig_env = {
            "PATH": f"{os.path.join(clean_home, '.local/bin')}:{trap_bin}:/usr/bin:/bin",
            "HOME": clean_home,
            "QUICKPACK_HOME": os.path.join(work, "clean-qpk-home"),
            "DEVELOPER_DIR": "/nonexistent",
        }
        r_qpk_v = run_cmd([installed_qpk, "--version"], env=no_zig_env)
        qpk_v_out = (r_qpk_v.stdout + r_qpk_v.stderr).strip()
        assert qpk_v_out.startswith(f"qpk {qpk_ver} "), qpk_v_out
        assert "[test-key]" not in qpk_v_out, qpk_v_out
        run_cmd([installed_qd, "--version"], env=no_zig_env)
        assert not os.path.exists(zig_trap_log), "zig trap hit during qpk install!"
        print(f"PASS 2: installed and started qpk ({qpk_ver}) + quickdevice from local release folder without Zig")

        # ── PASS 3: Install ready-built qsrv, quickmetal, and qwen4 WITHOUT Zig via [test-key] qpk ──
        consumer = os.path.join(work, "consumer")
        os.makedirs(consumer, exist_ok=True)
        with open(os.path.join(consumer, "quickpack.yaml"), "w", encoding="utf-8") as f:
            f.write(consumer_yaml)

        tk_install_env = {
            "PATH": f"{os.path.join(clean_home, '.local/bin')}:{trap_bin}:/usr/bin:/bin",
            "HOME": clean_home,
            "QUICKPACK_HOME": os.path.join(work, "clean-qpk-home"),
            "DEVELOPER_DIR": COMMAND_LINE_TOOLS,
            "QPK_GITHUB_API_URL": api_url,
            **git_rewrite_env,
        }

        t_start = time.monotonic()
        r_lock = run_cmd(
            [qpk_test_key, "lock", "--local", "--endpoint", "metal"],
            cwd=consumer,
            env=tk_install_env,
        )
        lock_s = time.monotonic() - t_start
        assert not os.path.exists(zig_trap_log), f"zig was invoked during prebuilt lock:\n{r_lock.stderr}"

        # The normal qpk refuses the test key on a locked `install` too (direct download path).
        shutil.copyfile(os.path.join(consumer, "quickpack.lock"), os.path.join(neg_consumer, "quickpack.lock"))
        normal_qpk_refuses("install")

        t_start = time.monotonic()
        r_inst = run_cmd(
            [qpk_test_key, "install", "--local", "--endpoint", "metal"],
            cwd=consumer,
            env=tk_install_env,
        )
        install_s = time.monotonic() - t_start
        assert not os.path.exists(zig_trap_log), f"zig was invoked during prebuilt install:\n{r_inst.stderr}"
        combined_sel = r_lock.stderr + "\n" + r_inst.stderr
        for pkg in ("quickserve", "quickmetal", "qwen4"):
            assert f"qpk: {pkg}: ready-built for " in combined_sel, f"{pkg} was not taken ready-built:\n{combined_sel}"

        receipt_path = os.path.join(consumer, ".quickpack/.qpk-receipt")
        with open(receipt_path, "r", encoding="utf-8") as f:
            receipt_text = f.read()
        assert receipt_text.count("build_mode: prebuilt") >= 3, f"expected 3 prebuilt receipts:\n{receipt_text}"
        assert qsrv_arc_name in receipt_text, receipt_text
        assert qm_arc_name in receipt_text, receipt_text
        assert q4_meta["name"] in receipt_text, receipt_text
        # A ready-built package needs none of the packages that its source needs: each has `source_only: true`.
        installed = []
        for kind in ("backends", "kernels", "libs", "models"):
            folder = os.path.join(consumer, ".quickpack", kind)
            installed += [f"{kind}/{name}" for name in sorted(os.listdir(folder))] if os.path.isdir(folder) else []
        wanted = ["backends/quickmetal", "libs/quickserve", "models/qwen4"]
        assert installed == wanted, f"installed {installed}, expected only {wanted}"

        run_cmd([qpk_test_key, "verify", "--endpoint", "metal"], cwd=consumer, env=tk_install_env)
        assert not os.path.exists(zig_trap_log), "zig was invoked during qpk verify!"

        print(
            f"PASS 3: [test-key] qpk installed ready-built qsrv ({qsrv_ver}), quickmetal ({qm_ver}), "
            f"and qwen4 (0.1.0, {gpu_family}) from local release folder without Zig (qpk lock, then qpk install) + passed qpk verify"
        )
        sizes = [
            ("qsrv", os.path.join(qsrv_rel_dir, qsrv_arc_name)),
            ("quickmetal", os.path.join(qm_rel_dir, qm_arc_name)),
            ("qwen4", os.path.join(qwen4_rel_dir, q4_meta["name"])),
        ]
        size_text = ", ".join(f"{n} {os.path.getsize(p) / 1e6:.1f} MB" for n, p in sizes)
        print(f"TIME: qpk lock {lock_s:.1f} s, qpk install {install_s:.1f} s, from a local server; archives: {size_text}")

        # ── PASS 4: Start installed quickmetal WITHOUT Zig or Xcode ────────────
        installed_qm = os.path.join(consumer, ".quickpack/backends/quickmetal/zig-out/lib/libquickmetal.dylib")
        assert os.path.isfile(installed_qm), f"missing installed quickmetal dylib: {installed_qm}"
        qm_smoke_bin = compile_quickmetal_dlopen_smoke(work, macos_min)
        r_qm = run_cmd([qm_smoke_bin, installed_qm, "8"], env=no_zig_env)
        assert "quickmetal init_v3 PASS" in r_qm.stdout, r_qm.stdout
        print(f"PASS 4: started installed quickmetal without Zig/Xcode ({r_qm.stdout.strip()})")

        # ── PASS 5: Start installed qsrv + installed qwen4 WITHOUT Zig or Xcode ─
        installed_qsrv = os.path.join(consumer, ".quickpack/libs/quickserve/zig-out/bin/qsrv")
        installed_qwen4 = os.path.join(consumer, ".quickpack/models/qwen4/zig-out/lib/libqwen4.dylib")
        assert os.access(installed_qsrv, os.X_OK), f"missing installed qsrv: {installed_qsrv}"
        assert os.path.isfile(installed_qwen4), f"missing installed qwen4 dylib: {installed_qwen4}"

        r_qsrv_v = run_cmd([installed_qsrv, "--version"], env=no_zig_env)
        qsrv_v_out = (r_qsrv_v.stdout + r_qsrv_v.stderr).strip()
        assert qsrv_v_out.startswith(f"qsrv {qsrv_ver} ("), qsrv_v_out

        r_q4_help = run_cmd(
            [installed_qsrv, "recipe", "help", "--engine", "qwen4"],
            cwd=consumer,
            env=no_zig_env,
        )
        q4_help_out = r_q4_help.stdout + "\n" + r_q4_help.stderr
        assert "load_failed" not in q4_help_out and "not_built" not in q4_help_out, (
            f"qsrv failed to load installed qwen4 engine:\n{q4_help_out}"
        )
        if not args.qwen4_archive:
            assert "qwen4_route" in q4_help_out, (
                f"expected qwen4_route option from installed libqwen4.dylib:\n{q4_help_out}"
            )
        assert not os.path.exists(zig_trap_log), "zig trap hit during startup checks!"
        print(
            f"PASS 5: started installed qsrv ({qsrv_v_out}) and loaded installed qwen4 "
            f"engine (qs_engine_plugin_init_v2 + qs_engine_options_schema_v1) without Zig/Xcode"
        )

        # ── PASS 6: Zero leaked keys in repository root ────────────────────────
        for leaked in ("release.pub", "ephemeral_ed25519", "ephemeral_ed25519.pub"):
            assert not os.path.exists(os.path.join(repo_root, leaked)), f"leaked {leaked} in repo root"
        print("PASS 6: no test key file in the repository root")
        print("test-qpk-prebuilt-local-smoke: ALL CHECKS PASSED")
    finally:
        if srv is not None:
            srv.shutdown()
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
