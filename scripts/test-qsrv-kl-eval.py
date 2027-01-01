#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""`qsrv kl-eval` with the real qsrv, its tokenizer and two small engine libraries (#2144).

With the engine in C below:
- Two equal sides give a KL divergence of exactly 0.
- A changed logit is found at its row, and a NaN is refused without numbers.
- SIGTERM to kl-eval alone also ends its server and removes the folder with the logits.

With packages/quickserve/test/table_engine.zig, a model on quickengine's own runtime that reads its weights from the
model folder:
- Equal weights in two folders give a KL divergence of exactly 0.
- One changed weight gives the KL divergence that this script computes, in the rows that use it and in no other row.

With --packs, one run with a real engine and two different packs of one model, for `zig build qsrv-kl-eval-packs-test`:
- The report has all rows, the vocabulary of both packs, and a finite KL divergence above 0.
- No server and no folder with logits is left.
KL_TEST_ENGINE names the engine library, KL_TEST_REF_PACK and KL_TEST_PACK name the folders of the packs.

Usage: scripts/test-qsrv-kl-eval.py <path-to-qsrv> <path-to-table-engine>
       scripts/test-qsrv-kl-eval.py <path-to-qsrv> --packs
"""

import glob
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOKENS = 12
TOP_K = 4
PROMPT = "abcacbbca" * 3

DEVICE = """device_id: apple-m4
name: Apple M4
vendor: apple
os: macos
arch: arm64
gpu_family: apple9
endpoints: [metal, cpu]
"""

TOKENIZER = {
    "version": "1.0",
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
    "post_processor": None,
    "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
    "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2}, "merges": []},
}

# Writes the logits of the whole prompt, then answers with token 0. The options "bump" and "nan" change row 2. With
# "hang" a request ends only when it is cancelled, and the file KL_TEST_STATE gets the process id and the dump's path.
ENGINE = r"""
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "quickengine.h"
enum { VOCAB = 16 };
static char g_options[4096], g_dump[4096];
static QsSink g_sink;
static QsVerdict ok(void) { QsVerdict v; memset(&v, 0, sizeof(v)); return v; }
static bool probe(QsStr dir, QsStr config, QsVerdict* out) { (void)dir; (void)config; *out = ok(); return true; }
static QsVerdict load_bytes(const QsOpen* o, uint64_t* bytes) { (void)o; *bytes = 64; return ok(); }
static void* open_engine(const QsOpen* o, QsInfo* info, QsVerdict* out) {
  static const char key[] = "\"prompt_logits_dump\":\"";
  memcpy(g_options, o->options_json.ptr, o->options_json.len);
  const char* at = strstr(g_options, key);
  if (at) sscanf(at + sizeof(key) - 1, "%4095[^\"]", g_dump);
  memset(info, 0, sizeof(*info));
  info->size = sizeof(QsInfo);
  info->vocab_size = VOCAB;
  info->caps = QS_CAP_LOGPROBS | QS_CAP_PROMPT_LOGPROBS;
  info->threading = QS_THREADING_OWN_THREAD;
  info->context_window = 64;
  info->max_concurrent = 1;
  memcpy(info->name, "kl-test", 8);
  memcpy(info->version, "0.1", 4);
  *out = ok();
  return g_options;
}
static void close_engine(void* e) { (void)e; }
static void send_event(uint64_t id, uint8_t kind, uint8_t reason, uint32_t prompt_tokens) {
  QsEvent* ev = calloc(1, sizeof(QsEvent));
  ev->size = sizeof(QsEvent);
  ev->kind = kind;
  ev->reason = reason;
  ev->prompt_tokens = prompt_tokens;
  if (kind == QS_EVENT_TOKENS) ev->tokens_len = ev->logprobs_len = ev->logprobs[0].top_len = 1;
  ev->stats.size = sizeof(QsStats);
  g_sink.event(g_sink.ctx, id, ev);
  free(ev);
}
static QsVerdict submit(void* e, uint64_t id, const QsRequest* r, QsSink sink) {
  (void)e;
  g_sink = sink;
  if (strstr(g_options, "\"hang\"")) {
    char part[4096];
    const char* state = getenv("KL_TEST_STATE");
    snprintf(part, sizeof(part), "%s.part", state);
    FILE* f = fopen(part, "w");
    fprintf(f, "%d\n%s\n", (int)getpid(), g_dump);
    fclose(f);
    rename(part, state);
    return ok();
  }
  uint32_t shape[2] = {(uint32_t)r->prompt.len - 1, VOCAB};
  FILE* f = fopen(g_dump, "ab");
  fwrite("MSLGT001", 1, 8, f);
  fwrite(shape, 4, 2, f);
  for (uint32_t row = 0; row < shape[0]; row++) {
    float logits[VOCAB];
    for (uint32_t t = 0; t < VOCAB; t++) logits[t] = (float)((row * 7 + t * 3 + r->prompt.ptr[row]) % 5);
    if (row == 2 && strstr(g_options, "\"bump\"")) logits[5] += 1;
    if (row == 2 && strstr(g_options, "\"nan\"")) logits[5] = NAN;
    fwrite(logits, 4, VOCAB, f);
  }
  fclose(f);
  send_event(id, QS_EVENT_PREFILLED, 0, (uint32_t)r->prompt.len);
  send_event(id, QS_EVENT_TOKENS, 0, (uint32_t)r->prompt.len);
  send_event(id, QS_EVENT_FINISHED, QS_REASON_LENGTH, (uint32_t)r->prompt.len);
  return ok();
}
static void cancel(void* e, uint64_t id) { (void)e; send_event(id, QS_EVENT_FINISHED, QS_REASON_CANCELLED, 0); }
static void status(void* e, QsStatus* out) { (void)e; memset(out, 0, sizeof(*out)); out->size = sizeof(*out); }
static void memory(void* e, QsMemory* out) { (void)e; memset(out, 0, sizeof(*out)); out->size = sizeof(*out); }
int qs_engine_plugin_init_v2(QsEngine* out, uint32_t cap, uint32_t* written) {
  if (!out || !written || cap < sizeof(QsEngine)) return -1;
  memset(out, 0, sizeof(*out));
  out->size = sizeof(QsEngine);
  out->version = QS_ENGINE_ABI_VERSION;
  out->probe = probe;
  out->load_bytes = load_bytes;
  out->open = open_engine;
  out->close = close_engine;
  out->submit = submit;
  out->cancel = cancel;
  out->status = status;
  out->memory = memory;
  *written = sizeof(QsEngine);
  return 0;
}
"""


def start(qsrv, work, *flags, engine="engine.so", model="model", ref_model="model"):
    env = {k: v for k, v in os.environ.items() if k not in ("QPK_DEVICE", "QSRV_RECIPE", "QSRV_MEMORY_BUDGET_MB")}
    env.update(QUICKDEVICE_FILE=os.path.join(work, "device.yaml"), QUICKSILVER_ENDPOINT="metal", KL_TEST_STATE=os.path.join(work, "state"))
    return subprocess.Popen(
        [qsrv, "kl-eval", "--engine", os.path.join(work, engine), "--model", os.path.join(work, model),
         "--ref-model", os.path.join(work, ref_model), "--prompt-file", os.path.join(work, "prompt.txt"),
         "--tokens", str(TOKENS), "--top-k", str(TOP_K), "--json", *flags],
        cwd=os.path.join(work, "empty"), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def finish(process, code):
    out, err = process.communicate(timeout=60)
    assert process.returncode == code, f"expected exit code {code}, got {process.returncode}:\n{out}\n{err}"
    return out, err


def case_equal(qsrv, work):
    report = json.loads(finish(start(qsrv, work), 0)[0])
    assert report["mean_kl"] == 0 and report["peak_kl"] == 0 and report["top1_match_rate"] == 1, report
    assert report["tokens_compared"] == TOKENS - 1 and report["prompt_tokens"] == TOKENS, report
    assert report["vocab_size"] == 16 and report["full_vocabulary_kld"] is False, report


def case_changed_logit(qsrv, work):
    report = json.loads(finish(start(qsrv, work, "--engine-options", '{"bump":1}'), 0)[0])
    # Row 2 of the engine: the prompt "abc..." has token 2 there. Token 5 is outside the top 4, so only the tail changes.
    weights = [math.exp((2 * 7 + t * 3 + 2) % 5) for t in range(16)]
    total, tail = sum(weights), sum(sorted(weights)[:-4])
    more = math.exp(2) - weights[5]
    want = math.log((total + more) / total) - tail / total * math.log((tail + more) / tail)
    assert report["worst"][0]["row"] == 2 and abs(report["peak_kl"] - want) < 1e-12, (want, report)
    assert abs(report["mean_kl"] * (TOKENS - 1) - report["peak_kl"]) < 1e-12, report


def case_nan(qsrv, work):
    out, err = finish(start(qsrv, work, "--engine-options", '{"nan":1}'), 1)
    assert out == "" and "no result: the candidate's logit of token 5 in row 2 is nan" in err, (out, err)


def case_signal(qsrv, work):
    state = os.path.join(work, "state")
    process = start(qsrv, work, "--ref-engine-options", '{"hang":1}')
    server_pid = None
    try:
        end = time.monotonic() + 30
        while not os.path.exists(state):
            assert process.poll() is None and time.monotonic() < end, "the request did not reach the engine"
            time.sleep(0.05)
        with open(state, encoding="utf-8") as f:
            server_pid, dump = f.read().split()
        assert os.path.isdir(os.path.dirname(dump)), dump
        process.send_signal(signal.SIGTERM)
        out, err = finish(process, 1)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
            if server_pid:
                os.kill(int(server_pid), signal.SIGKILL)
    assert out == "" and "interrupted" in err, (out, err)
    assert not os.path.exists(os.path.dirname(dump)), f"{dump} is still there"
    try:
        os.kill(int(server_pid), 0)
    except ProcessLookupError:
        return
    raise AssertionError("the server still runs")


def table():
    """The weights of table_engine.zig: 16 scores for each input token, all different within a row."""
    return [[((5 * t + token) % 16) / 4 for t in range(16)] for token in range(16)]


def write_model(work, name, weights):
    os.mkdir(os.path.join(work, name))
    with open(os.path.join(work, name, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(TOKENIZER, f)
    with open(os.path.join(work, name, "weights.bin"), "wb") as f:
        f.write(b"".join(struct.pack("<16f", *row) for row in weights))


def expected_kl(ref, cand):
    """The KL divergence over the reference's top tokens and one cell for all others."""
    top = sorted(range(16), key=lambda t: -ref[t])[:TOP_K]
    cells = [[t] for t in top] + [[t for t in range(16) if t not in top]]
    p, q = ([sum(math.exp(side[t]) for t in cell) / sum(map(math.exp, side)) for cell in cells] for side in (ref, cand))
    return sum(a * math.log(a / b) for a, b in zip(p, q))


def case_runtime_equal_weights(qsrv, work):
    write_model(work, "reference", table())
    write_model(work, "copy", table())
    report = json.loads(finish(start(qsrv, work, engine="table.so", model="copy", ref_model="reference"), 0)[0])
    assert report["mean_kl"] == 0 and report["peak_kl"] == 0 and report["top1_match_rate"] == 1, report
    assert report["tokens_compared"] == TOKENS - 1 and report["vocab_size"] == 16, report


def case_runtime_changed_weight(qsrv, work):
    weights = table()
    best = weights[1].index(max(weights[1]))
    weights[1][best] -= 2
    write_model(work, "changed", weights)
    report = json.loads(finish(start(qsrv, work, engine="table.so", model="changed", ref_model="reference"), 0)[0])
    want = expected_kl(table()[1], weights[1])
    rows = [i for i, c in enumerate(PROMPT[: TOKENS - 1]) if c == "b"]  # "b" is token 1
    found = {w["row"]: w["kl"] for w in report["worst"] if w["kl"] != 0}
    assert want > 0.1 and sorted(found) == rows and all(abs(kl - want) < 1e-12 for kl in found.values()), (want, rows, report)
    assert abs(report["mean_kl"] - want * len(rows) / (TOKENS - 1)) < 1e-12, (want, report)
    assert abs(report["top1_match_rate"] - (1 - len(rows) / (TOKENS - 1))) < 1e-12, report


PACK_VARS = ("KL_TEST_ENGINE", "KL_TEST_REF_PACK", "KL_TEST_PACK")


def check_pack_report(report, tokens, packs):
    """What a run with two different packs of one model must report."""
    assert report["tokens_compared"] == tokens - 1 and report["prompt_tokens"] == tokens, report
    for pack in packs:
        with open(os.path.join(pack, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
        want = config.get("vocab_size") or config["text_config"]["vocab_size"]
        assert report["vocab_size"] == want, f"the report has {report['vocab_size']} tokens in the vocabulary, {pack} has {want}"
    for key in ("mean_kl", "peak_kl"):
        assert math.isfinite(report[key]) and report[key] > 0, f"{key} is {report[key]}, not a finite number above 0"


def leftovers():
    """The folders with logits, and the servers that write into one."""
    listed = subprocess.run(["ps", "-axww", "-o", "pid=,args="], check=True, capture_output=True, text=True).stdout
    return set(glob.glob("/tmp/qsrv-kl-eval-*")) | {line for line in listed.splitlines() if "/tmp/qsrv-kl-eval-" in line}


def run_packs(qsrv):
    missing = [name for name in PACK_VARS if not os.environ.get(name)]
    if missing:
        sys.exit(f"FAIL: {', '.join(missing)} not set. This test needs a real engine and two different packs of one model:\n"
                 "  KL_TEST_ENGINE=<library> KL_TEST_REF_PACK=<folder> KL_TEST_PACK=<folder> zig build qsrv-kl-eval-packs-test")
    engine, ref_pack, pack = (os.path.abspath(os.environ[name]) for name in PACK_VARS)
    before = leftovers()
    env = {k: v for k, v in os.environ.items() if k not in ("QPK_DEVICE", "QSRV_RECIPE", "QSRV_MEMORY_BUDGET_MB")}
    with tempfile.TemporaryDirectory(prefix="test-qsrv-kl-eval.") as empty:
        done = subprocess.run([qsrv, "kl-eval", "--engine", engine, "--model", pack, "--ref-model", ref_pack, "--json"],
                              cwd=empty, env=env, capture_output=True, text=True)
    left = leftovers() - before
    assert done.returncode == 0, f"exit code {done.returncode}:\n{done.stdout}\n{done.stderr}"
    check_pack_report(json.loads(done.stdout), 256, (ref_pack, pack))
    assert not left, f"left behind: {sorted(left)}"
    print("PASS run_packs", flush=True)


def case_packs(qsrv, work):
    """The checks of --packs with the small engine: they accept a changed weight and refuse everything else."""
    packs = [os.path.join(work, name) for name in ("reference", "changed")]
    for pack, config in zip(packs, ({"vocab_size": 16}, {"text_config": {"vocab_size": 16}})):
        with open(os.path.join(pack, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f)
    report = json.loads(finish(start(qsrv, work, engine="table.so", model="changed", ref_model="reference"), 0)[0])
    check_pack_report(report, TOKENS, packs)
    for wrong in ({"mean_kl": 0}, {"peak_kl": math.nan}, {"peak_kl": math.inf}, {"vocab_size": 17}, {"tokens_compared": TOKENS}, {"prompt_tokens": 1}):
        try:
            check_pack_report({**report, **wrong}, TOKENS, packs)
        except AssertionError:
            continue
        raise RuntimeError(f"a report with {wrong} was accepted")

    folder = tempfile.mkdtemp(prefix="qsrv-kl-eval-", dir="/tmp")
    server = subprocess.Popen([sys.executable, "-c", "input()", os.path.join(folder, "dump.bin")], stdin=subprocess.PIPE)
    try:
        found = leftovers()
        assert folder in found and any(line.split()[0] == str(server.pid) for line in found), found
    finally:
        server.communicate(b"\n")
        os.rmdir(folder)

    for name in PACK_VARS:
        env = {**os.environ, **dict.fromkeys(PACK_VARS, work), name: ""}
        done = subprocess.run([sys.executable, __file__, qsrv, "--packs"], env=env, capture_output=True, text=True)
        assert done.returncode == 1 and f"FAIL: {name} not set" in done.stderr, done


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    qsrv = os.path.abspath(sys.argv[1])
    if sys.argv[2] == "--packs":
        return run_packs(qsrv)
    work = os.path.realpath(tempfile.mkdtemp(prefix="test-qsrv-kl-eval."))
    try:
        for name in ("empty", "model"):
            os.mkdir(os.path.join(work, name))
        for name, text in {
            "device.yaml": DEVICE,
            "model/tokenizer.json": json.dumps(TOKENIZER),
            "prompt.txt": PROMPT,
            "engine.c": ENGINE,
        }.items():
            with open(os.path.join(work, name), "w", encoding="utf-8") as f:
                f.write(text)
        subprocess.run(
            [os.environ.get("CC", "cc"), "-shared", "-fPIC", "-I", os.path.join(ROOT, "packages/quickengine/include"),
             "-o", os.path.join(work, "engine.so"), os.path.join(work, "engine.c")],
            check=True,
        )
        os.symlink(os.path.abspath(sys.argv[2]), os.path.join(work, "table.so"))
        for case in (case_equal, case_changed_logit, case_nan, case_signal, case_runtime_equal_weights, case_runtime_changed_weight,
                     case_packs):
            case(qsrv, work)
            print(f"PASS {case.__name__}", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
