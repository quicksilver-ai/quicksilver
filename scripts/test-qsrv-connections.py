#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""The life of a client connection against the real qsrv and its default limits (#1969).

- A client that sends its whole body first gets every refusal.
- Clients that never read lose their slots after the write limit of 60 s.
- A stop ends the process with an error 15 s after the first signal when the engine never finishes a request.
- Without a free file for the pipe of its stop signals, qsrv ends with a named error before it serves (#2090).

The cases run at the same time, so the test takes a little longer than the write limit.
Usage: scripts/test-qsrv-connections.py <path-to-qsrv>
"""

import concurrent.futures
import http.client
import json
import os
import platform
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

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

# Accepts every request and never finishes one. Its stderr line tells the test that a request has arrived.
# With CONN_TEST_FREE_FDS=<n>, open takes every free file but n and keeps them.
ENGINE = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "quickengine.h"
static uint8_t g_engine = 1;
static int g_held[4096];
static QsVerdict ok(void) { QsVerdict v; memset(&v, 0, sizeof(v)); return v; }
static bool probe(QsStr dir, QsStr config, QsVerdict* out) { (void)dir; (void)config; *out = ok(); return true; }
static QsVerdict load_bytes(const QsOpen* o, uint64_t* bytes) { (void)o; *bytes = 64; return ok(); }
static void hold_files(void) {
  const char* free_text = getenv("CONN_TEST_FREE_FDS");
  if (!free_text) return;
  int held = 0;
  while (held < 4096) {
    int fd = dup(2);
    if (fd < 0) break;
    g_held[held++] = fd;
  }
  for (int left = atoi(free_text); left > 0 && held > 0; left--) close(g_held[--held]);
}
static void* open_engine(const QsOpen* o, QsInfo* info, QsVerdict* out) {
  (void)o;
  hold_files();
  memset(info, 0, sizeof(*info));
  info->size = sizeof(QsInfo);
  info->vocab_size = 16;
  info->threading = QS_THREADING_OWN_THREAD;
  info->context_window = 64;
  info->max_concurrent = 4;
  memcpy(info->name, "hang", 5);
  memcpy(info->version, "0.1", 4);
  *out = ok();
  return &g_engine;
}
static void close_engine(void* e) { (void)e; }
static QsVerdict submit(void* e, uint64_t id, const QsRequest* r, QsSink sink) {
  (void)e; (void)id; (void)r; (void)sink;
  (void)!write(2, "engine: submitted\n", 18);
  return ok();
}
static void cancel(void* e, uint64_t id) { (void)e; (void)id; }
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


def start_qsrv(qsrv, work, log_path, *flags, prefix=(), extra_env=None):
    env = {k: v for k, v in os.environ.items() if k not in ("QPK_DEVICE", "QSRV_RECIPE", "QSRV_MEMORY_BUDGET_MB")}
    env.update(QUICKDEVICE_FILE=os.path.join(work, "device.yaml"), QUICKSILVER_ENDPOINT="metal", **(extra_env or {}))
    argv = [qsrv, "--engine", os.path.join(work, "engine.so"), "--model", os.path.join(work, "model")]
    with open(log_path, "wb") as log:
        return subprocess.Popen(
            [*prefix, *argv, "--host", "127.0.0.1", "--port", "0", *flags],
            cwd=os.path.join(work, "empty"), env=env, stdout=log, stderr=log,
        )


class Server:
    def __init__(self, qsrv, work, name, *flags):
        self.log_path = os.path.join(work, name + ".log")
        self.process = start_qsrv(qsrv, work, self.log_path, *flags)
        self.port = int(self.wait_log(r"listening=127\.0\.0\.1:(\d+)").group(1))

    def log(self):
        with open(self.log_path, encoding="utf-8", errors="replace") as f:
            return f.read()

    def wait_log(self, pattern, limit=20):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            found = re.search(pattern, self.log())
            if found:
                return found
            if self.process.poll() is not None:
                break
            time.sleep(0.05)
        raise AssertionError(f"{pattern!r} is not in the log of qsrv:\n{self.log()}")

    def health(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", "/health")
            return conn.getresponse().status
        except OSError:
            return None
        finally:
            conn.close()

    def kill(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()


def case_refusals(qsrv, work):
    server = Server(qsrv, work, "refusals", "--api-key", "key")
    try:
        good = {"Authorization": "Bearer key"}
        two_mb, five_mb = b"x" * (2 << 20), b"x" * (5 << 20)
        for status, method, path, headers, body in [
            (401, "POST", "/v1/completions", {}, two_mb),
            (404, "POST", "/v1/nothing", good, two_mb),
            (405, "POST", "/v1/models", good, two_mb),
            (501, "POST", "/v1/chat/completions", good, two_mb),
            (413, "POST", "/v1/completions", good, five_mb),
        ]:
            for _ in range(5):
                conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
                try:
                    conn.request(method, path, body=body, headers=headers)
                    answer = conn.getresponse()
                    assert answer.status == status, f"expected {status}, got {answer.status}"
                    assert "error" in json.loads(answer.read())
                except OSError as e:
                    raise AssertionError(f"the client lost the {status}: {e!r}") from e
                finally:
                    conn.close()
    finally:
        server.kill()


def case_clients_that_never_read(qsrv, work):
    slots = 4
    server = Server(qsrv, work, "never-read", "--max-connections", str(slots))
    clients = []
    try:
        request = b"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n" * 1000
        for _ in range(slots):
            client = socket.create_connection(("127.0.0.1", server.port), timeout=10)
            clients.append(client)
        for client in clients:
            client.setblocking(False)
            # The server is blocked in its write when it takes no more requests. Whole requests do not matter here.
            while select.select([], [client], [], 1)[1]:
                client.send(request)
        assert server.health() != 200, "the slots are not in use, so the test shows nothing"
        end = time.monotonic() + 90
        while server.health() != 200:
            assert time.monotonic() < end, "/health does not answer 90 s after the clients stopped to read"
            time.sleep(1)
    finally:
        for client in clients:
            client.close()
        server.kill()


def case_stop_with_a_hung_engine(qsrv, work):
    server = Server(qsrv, work, "hung-engine")
    try:
        body = b'{"model":"hang","prompt":"a","max_tokens":4}'
        head = f"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(body)}\r\n\r\n".encode()
        with socket.create_connection(("127.0.0.1", server.port), timeout=10) as client:
            client.sendall(head + body)
            server.wait_log("engine: submitted")
            start = time.monotonic()
            server.process.send_signal(signal.SIGTERM)
            try:
                code = server.process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                raise AssertionError("qsrv still runs 40 s after the first signal") from None
        took = time.monotonic() - start
        assert code == 1, f"expected exit code 1, got {code}"
        assert took >= 10, f"qsrv ended after {took:.1f} s, before the time that running requests have"
        assert "qsrv: stop took longer than 15 s" in server.log(), server.log()
    finally:
        server.kill()


def case_no_file_for_the_stop_signals(qsrv, work):
    # The engine leaves `free` files; the listener and the wake pipe of the server take 3 of them, the stop pipe 2 more.
    # A hard limit of 64 keeps qsrv from raising its own limit above the files that the engine holds.
    for free in range(9):
        log_path = os.path.join(work, f"free-fds-{free}.log")
        process = start_qsrv(qsrv, work, log_path, prefix=("/bin/sh", "-c", 'ulimit -n 64 && exec "$@"', "sh"),
                             extra_env={"CONN_TEST_FREE_FDS": str(free)})
        try:
            end = time.monotonic() + 20
            while process.poll() is None and time.monotonic() < end:
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    if "listening=" in f.read():
                        break
                time.sleep(0.05)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
        with open(log_path, encoding="utf-8", errors="replace") as f:
            log = f.read()
        if "qsrv: cannot set up the stop signals" in log:
            assert process.returncode == 1, f"expected exit code 1, got {process.returncode}:\n{log}"
            assert "listening=" not in log, log
            return
        assert "listening=" not in log, f"qsrv listens with {free} free files but never named the stop signals:\n{log}"
    raise AssertionError("qsrv did not reach the stop signals with up to 8 free files")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    qsrv = os.path.abspath(sys.argv[1])
    work = os.path.realpath(tempfile.mkdtemp(prefix="test-qsrv-connections."))
    try:
        for name in ("empty", "model"):
            os.mkdir(os.path.join(work, name))
        with open(os.path.join(work, "device.yaml"), "w", encoding="utf-8") as f:
            f.write(DEVICE)
        with open(os.path.join(work, "model", "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump(TOKENIZER, f)
        with open(os.path.join(work, "engine.c"), "w", encoding="utf-8") as f:
            f.write(ENGINE)
        subprocess.run(
            [os.environ.get("CC", "cc"), "-shared", "-fPIC", "-I", os.path.join(ROOT, "packages/quickengine/include"),
             "-o", os.path.join(work, "engine.so"), os.path.join(work, "engine.c")],
            check=True,
        )
        cases = [case_refusals, case_clients_that_never_read, case_stop_with_a_hung_engine, case_no_file_for_the_stop_signals]
        failed = False
        with concurrent.futures.ThreadPoolExecutor(len(cases)) as pool:
            for case, result in [(c, pool.submit(c, qsrv, work)) for c in cases]:
                error = result.exception()
                failed = failed or error is not None
                print(f"{'FAIL' if error else 'PASS'} {case.__name__}" + (f": {error!r}" if error else ""), flush=True)
        if failed:
            sys.exit(f"test-qsrv-connections.py: failed on {platform.platform()}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
