#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""The release files that test-release-new-user.py installed, with the real models, as a user starts them.

Run it after that test, on the same Mac and with the same --work. It needs an M5 Mac with memory for the models,
because the recipes of other Macs have no draft model, a free port 8080, and the model folders. Run nothing else on
the GPU meanwhile.
  packs    compares each file of the models with Hugging Face, at the revisions of the `hf download` commands in the
           README of qwen4. A small file that differs or is missing is downloaded; a large one is an error.
  default  qsrv --model <HINT8-E4-P4> and nothing else: drafter=dflash2, and as many requests at a time
           as `qsrv recipe show` says
  readme   the command of the qwen4 README, in the project folder. Here /v1/completions must also give the log
           probability of each prompt token, with and without streaming
  sixteen  --max-concurrent 16: the engine must take all 16
  oq4e     --variant oq4e: no draft model, and the chat template of the engine package
  updated  the user who came from the versions before: the same as default

Each start checks /health and /v1/models, and that Ctrl-C ends the server with status 0. The answers come from
`qsrv bench` with one of its standard prompts. Its speeds are not a result of this test.
It writes only into <work>/serve and removes nothing. The models there are copies that share their disk space.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

spec = importlib.util.spec_from_file_location("new_user", Path(__file__).resolve().parent / "test-release-new-user.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
record, say = t.record, t.say

E4P4, NGRAM, DFLASH2, OQ4E = "Qwen4-35B-A3B-HINT8-E4-P4", "Qwen4-35B-A3B-NGRAM-HINT4", "Qwen4-35B-A3B-Dflash2", "Qwen4-35B-A3B-oQ4e-mtp"
SMALL = 64 << 20
BENCH_LIMIT = 1800    # seconds for three runs, each on a fresh server


def curl(url, *more):
    return subprocess.run(["curl", "-fsSL", "--max-time", "300", *more, url], stdin=subprocess.DEVNULL, capture_output=True)


def digest(path, lfs):
    """SHA-256 of a large file, git's own hash of a small one: what Hugging Face lists."""
    hashed = hashlib.sha256() if lfs else hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            hashed.update(block)
    return hashed.hexdigest()


def published_revisions(ref):
    """Name of each model -> (repository, revision), from the README that the user reads."""
    readme = curl(f"https://raw.githubusercontent.com/{t.Q4}/{ref}/README.md").stdout.decode()
    found = {repo.split("/")[1]: (repo, revision) for repo, revision in re.findall(r"(?m)^hf download (\S+) --revision ([0-9a-f]{40})\b", readme)}
    missing = [name for name in (E4P4, NGRAM, DFLASH2, OQ4E) if name not in found]
    t.need(f"packs: the README of qwen4 {ref} has the download commands", not missing, f"missing {missing}" if missing else "")
    return found


def copy_model(target, places, repo, revision):
    """The published files of one repository, from a folder of this Mac."""
    name = repo.split("/")[1]
    listed = curl(f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true")
    files = [f for f in json.loads(listed.stdout or b"[]") if f["type"] == "file"]
    t.need(f"packs: the list of {repo}", files, listed.stderr.decode()[:200])
    here = next((place / name for place in places if (place / name).is_dir()), None)
    t.need(f"packs: this Mac has {name}", here, f"looked in {[str(place) for place in places]}")
    target.mkdir(parents=True, exist_ok=True)    # the draft model is inside the folder of a pack
    fetched, wrong = [], []
    for f in files:
        source, copy, lfs = here / f["path"], target / f["path"], f.get("lfs")
        want = lfs["oid"] if lfs else f["oid"]
        copy.parent.mkdir(parents=True, exist_ok=True)
        if source.is_file() and source.stat().st_size == f["size"] and digest(source, lfs) == want:
            subprocess.run(["cp", "-c", str(source.resolve()), str(copy)], check=True)
        elif f["size"] <= SMALL:
            got = curl(f"https://huggingface.co/{repo}/resolve/{revision}/{f['path']}", "-o", str(copy))
            (fetched if got.returncode == 0 and digest(copy, lfs) == want else wrong).append(f["path"])
        else:
            wrong.append(f["path"])
    t.need(f"packs: {name} is the published one", not wrong, f"{len(files)} files, downloaded: {fetched}, not available: {wrong}")


def prompt_logprobs(name, address, start_text):
    """`echo` with `logprobs` gives the log probability of each prompt token. The prompt is one sentence many times, longer than one
    prefill chunk, because the engine puts the values together from the chunks."""
    chunk = re.search(r"engine_says=qwen4 .*\bchunk=(\d+)", start_text)
    if not record(f"{name}: the engine names its prefill chunk", chunk):
        return
    chunk = int(chunk.group(1))
    request = {"model": "qwen4", "prompt":"The quick brown fox jumps over the lazy dog. " * (chunk // 8), "max_tokens": 1, "temperature": 0, "echo": True, "logprobs": 2}
    got = {}
    for way, stream in (("plain", False), ("stream", True)):
        r = curl(f"http://{address}/v1/completions", "-H", "Content-Type: application/json", "-d", json.dumps({**request, "stream": stream}))
        text = r.stdout.decode()
        bodies = [line[6:] for line in text.splitlines() if line.startswith("data: {")] if stream else [text]
        try:
            answers = [json.loads(body) for body in bodies]
            parts = [choice["logprobs"] for answer in answers for choice in answer["choices"] if choice["logprobs"]]
            tokens, numbers, tops = ([value for part in parts for value in part[key]] for key in ("tokens", "token_logprobs", "top_logprobs"))
        except (ValueError, KeyError) as error:
            record(f"{name}: prompt log probabilities, {way}", False, f"curl exit {r.returncode}, {len(text)} bytes, {error!r}: {r.stderr.decode()[:200]}")
            return
        if not stream:
            size = answers[0]["usage"]["prompt_tokens"]
            record(f"{name}: the prompt is longer than one prefill chunk", size > chunk, f"{size} tokens, chunk {chunk}")
        one_each = len(tokens) == len(numbers) == len(tops) == size + 1
        if not record(f"{name}: one entry for each prompt token and the answer, {way}", one_each, f"{len(tokens)}, {len(numbers)}, {len(tops)} for {size} + 1"):
            return
        good = [number is not None and bool(top) and all(math.isfinite(value) and value <= 0 for value in (number, *top.values())) for number, top in zip(numbers[1:], tops[1:])]
        if not record(f"{name}: null for the first token and a log probability for each other one, {way}", numbers[0] is None and tops[0] is None and all(good), f"{good.count(False)} without"):
            return
        got[way] = numbers[:size], tops[:size]
    record(f"{name}: the same log probabilities with and without streaming", got["plain"] == got["stream"])
    # In a sentence that repeats, the model expects nearly each token. Values that belong to a neighbour would not show that.
    numbers, tops = (values[size // 2:] for values in got["plain"])
    first = sum(number == max(top.values()) for number, top in zip(numbers, tops))
    record(f"{name}: each log probability belongs to its own token", first > 0.8 * len(numbers), f"{first} of the last {len(numbers)} tokens are the first choice")


class Serve:
    def __init__(self, work, places):
        self.work, self.out = work, work / "serve"
        self.tested = json.loads((work / "tested.json").read_text())
        (self.out / "logs").mkdir(parents=True)
        self.places = places

    def user(self, name):
        home = self.work / name / "home"
        return t.user_env(home, f"{home}/.local/bin:{t.SYSTEM_PATH}")

    def start(self, name, options, cwd, env, want, forbid=(), check=None):
        """One start of qsrv, as the user types it. `want` and `forbid` are patterns for the start messages, which it returns.
        `check` gets the name, the address and the start messages while the server runs."""
        log = self.out / "logs" / f"{name}-start.log"
        say(f"$ qsrv {shlex.join(options)}")
        with log.open("w") as out:
            server = subprocess.Popen(["/bin/zsh", "-c", f"exec qsrv {shlex.join(options)}"], cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
            try:
                address, end = None, time.monotonic() + 300
                while time.monotonic() < end and server.poll() is None and not address:
                    address = re.search(r"(?m)^qsrv: start listening=(\S+)$", log.read_text(errors="replace"))
                    time.sleep(0.5)
                text = log.read_text(errors="replace")
                if not record(f"{name}: the server starts", address, "" if address else text[-1500:]):
                    return text
                health, models = (curl(f"http://{address.group(1)}{path}").stdout.decode() for path in ("/health", "/v1/models"))
                record(f"{name}: /health and /v1/models answer", '"ok"' in health and '"id"' in models, models[:200])
                if check:
                    check(name, address.group(1), text)
                server.send_signal(signal.SIGINT)
                try:
                    rc = server.wait(60)
                except subprocess.TimeoutExpired:
                    rc = "none after 60 s"
                record(f"{name}: Ctrl-C ends it", rc == 0, f"exit {rc}")
            finally:
                if server.poll() is None:
                    server.kill()
                    server.wait()
        for pattern in want:
            record(f"{name}: a start message has '{pattern}'", re.search(pattern, text, re.M))
        for pattern in forbid:
            hit = re.search(rf"(?m)^.*{pattern}.*$", text)
            record(f"{name}: no start message has '{pattern}'", not hit, hit.group(0)[:300] if hit else "")
        return text

    def recipe_concurrency(self, name, options, cwd, env):
        """The pattern of the start message for the `max_concurrent` that the installed recipes give this Mac."""
        words = ["recipe", "show", "--json", *options]
        say(f"$ qsrv {shlex.join(words)}")
        shown = subprocess.run([f"{env['HOME']}/.local/bin/qsrv", *words], cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        try:
            value = next(setting["value"] for setting in json.loads(shown.stdout)["values"] if setting["key"] == "max_concurrent")
        except (ValueError, KeyError, StopIteration):
            value = None
        t.need(f"{name}: qsrv recipe show has max_concurrent", shown.returncode == 0 and value, value or f"exit {shown.returncode}: {shown.stderr[-500:]}")
        # 0 leaves the number to the engine.
        return r"max_concurrent=[1-9]\d* " if value == "0" else f"max_concurrent={value} "

    def answer(self, name, options, cwd, env, drafter):
        """`qsrv bench` with one prompt. A run counts only if the answer is complete."""
        result, log = self.out / f"{name}-bench.json", self.out / "logs" / f"{name}-bench.log"
        words = ["bench", *options, "--prompts", str(self.prompts), "--json", str(result), "--runs", str(self.out / f"{name}-runs"), "--drafter", drafter]
        say(f"$ qsrv {shlex.join(words)}")
        with log.open("w") as out:
            bench = subprocess.Popen([f"{env['HOME']}/.local/bin/qsrv", *words], cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = bench.wait(BENCH_LIMIT)
            except subprocess.TimeoutExpired:
                rc = f"none after {BENCH_LIMIT} s"
            finally:
                # The group, because the server of a run is a child of qsrv bench.
                if bench.poll() is None:
                    os.killpg(bench.pid, signal.SIGKILL)
                    bench.wait()
        text = log.read_text(errors="replace")
        runs = [[cell.strip() for cell in line.strip("| ").split("|")] for line in text.partition("\nRuns:\n")[2].partition("\n\n")[0].splitlines()[2:]]
        valid, texts = [run for run in runs if len(run) > 2 and run[2] == "yes"], {run[-1] for run in runs}
        if not record(f"{name}: it answers, with drafter {drafter}", rc == 0 and result.is_file() and len(runs) == len(valid) >= 2, f"exit {rc}, {len(valid)} of {len(runs)} runs valid"):
            say("\n".join("      | " + line[:300] for line in text.splitlines()[-30:]))
        record(f"{name}: the same text each time", len(texts) == 1, f"{len(texts)} texts")

    def run(self):
        models = self.out / "models"
        pack, oq4e_pack = models / E4P4, models / OQ4E
        published = published_revisions(self.tested["qwen4_ref"])
        with ThreadPoolExecutor(4) as pool:    # only reads files; no server runs yet
            copies = [pool.submit(copy_model, target, self.places, *published[target.name]) for target in (pack, models / NGRAM, pack / DFLASH2, oq4e_pack)]
        for one in copies:
            one.result()
        self.prompts = self.out / "prompts"
        self.prompts.mkdir()
        shutil.copyfile(t.ROOT / "packages/quickserve/src/bench_prompts/p01.json", self.prompts / "p01.json")
        (self.prompts / "order.txt").write_text("p01.json\n")
        (self.prompts / "SHA256SUMS").write_text(f"{digest(self.prompts / 'p01.json', True)}  p01.json\n")
        empty, project = self.out / "empty", self.work / "new/qwen4-serve"
        empty.mkdir()
        new, updated = self.user("new"), self.user("update")
        default, any_port = ["--model", str(pack)], ["--port", "0"]
        dflash2 = [r"engine_says=qwen4 route=hint8 .*drafter=dflash2 \("]

        concurrency = self.recipe_concurrency("default", default, empty, new)
        self.start("default", default, empty, new, [*dflash2, concurrency, r"listening=127\.0\.0\.1:8080$", "using your packages in "])
        self.answer("default", default, empty, new, "dflash2")
        self.start("readme", ["--variant", "hint8", *default, "--served-model-name", "qwen4", *any_port], project, new, dflash2, ["using your packages in "], prompt_logprobs)
        sixteen = [*default, "--max-concurrent", "16"]
        self.start("sixteen", [*sixteen, *any_port], empty, new, [*dflash2, r"max_concurrent=16 "], [r"fitted to \d+ by memory"])
        self.answer("sixteen", sixteen, empty, new, "dflash2")
        oq4e = ["--variant", "oq4e", "--model", str(oq4e_pack)]
        text = self.start("oq4e", [*oq4e, *any_port], empty, new, [r"engine_says=qwen4 route=oq4e ", r"chat template: chat_template\.jinja of the engine package"], [r'draft_model(?!="")', "drafter=dflash2"])
        self.answer("oq4e", oq4e, empty, new, "mtp" if re.search(r"drafter=mtp\b", text) else "none")
        self.start("updated", [*default, *any_port], empty, updated, dflash2)
        self.answer("updated", default, empty, updated, "dflash2")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True, help="the folder of test-release-new-user.py")
    parser.add_argument("--models", type=Path, action="append", required=True, help="a folder that holds model folders with the names of their repositories; repeatable")
    args = parser.parse_args()
    work, places = args.work.resolve(), [place.resolve() for place in args.models]
    if not (work / "tested.json").is_file():
        parser.error(f"no {work}/tested.json: run scripts/test-release-new-user.py first")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 8080)) == 0:
            parser.error("port 8080 is in use; a start without options needs it")
    serve = Serve(work, places)
    say(f"tested versions: {serve.tested['versions']}")
    t.guarded("serve", serve.run)
    return t.finish("test-release-serve")


if __name__ == "__main__":
    sys.exit(main())
