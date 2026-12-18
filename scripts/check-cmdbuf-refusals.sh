#!/usr/bin/env bash
# Command buffer lifecycle refusals belong to src/encoder.zig only (owners audit area 4, #392,
# slice B). A backend must not return an EncoderBeginFailed / CommandBufferCommitFailed /
# CommandBufferExecutionFailed refusal for a caller's illegal move: src/encoder.zig refuses it
# before any backend call. Real backend failures may still map to these codes; those lines are
# listed in the allowlist below, matched on code and on the exact backend call that failed.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -I - <<'PY'
import glob, re, sys

REFUSALS = ("EncoderBeginFailed", "CommandBufferCommitFailed", "CommandBufferExecutionFailed")
# (file, enclosing fn, backend call substring on the same line)
ALLOW = {
    # Metal: real driver/C failures.
    ("src/backend/metal.zig", "blitCopy", "qs_cmdbuf_blit_copy"),
    ("src/backend/metal.zig", "blitFill", "qs_cmdbuf_blit_fill"),
    ("src/backend/metal.zig", "cmdBegin", "qs_cmdbuf_begin"),
    ("src/backend/metal.zig", "cmdBeginCompute", "qs_cmdbuf_begin_compute"),
    ("src/backend/metal.zig", "cmdBeginComputeConcurrent", "qs_cmdbuf_begin_compute_concurrent"),
    ("src/backend/metal.zig", "encReplayBatch", "qs_encoder_replay_batch"),
    ("src/backend/metal.zig", "cmdCommitAsync", "qs_cmdbuf_commit"),
    ("src/backend/metal.zig", "cmdWait", "qs_cmdbuf_wait"),
    ("src/backend/metal.zig", "cmdCommitAndWait", "qs_cmdbuf_commit_and_wait"),
    # CUDA: real driver failures.
    ("src/backend/cuda.zig", "sync", "cuStreamSynchronize"),
    ("src/backend/cuda.zig", "copyH2D", "cuMemcpyHtoDAsync_v2"),
    ("src/backend/cuda.zig", "copyD2H", "cuMemcpyDtoHAsync_v2"),
    ("src/backend/cuda.zig", "commit", "cuLaunchKernel"),
    # C ABI adapter (dynamic plugin vtables): real plugin failures returned through the C table.
    ("src/backend/registry.zig", "cmdBegin", "cmd_begin"),
    ("src/backend/registry.zig", "cmdBeginCompute", "cmd_begin_compute"),
    ("src/backend/registry.zig", "cmdCommitAsync", "cmd_commit_async"),
    ("src/backend/registry.zig", "cmdWait", "cmd_wait"),
    ("src/backend/registry.zig", "cmdCommitAndWait", "cmd_commit_and_wait"),
    ("src/backend/registry.zig", "copyH2D", "copy_h2d"),
    ("src/backend/registry.zig", "copyD2H", "copy_d2h"),
}

fn_re = re.compile(r"^\s*(?:pub\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
code_re = re.compile(r"\b(?:error|Error)\.(" + "|".join(REFUSALS) + r")\b")
# Backend call sites that map a driver return to a refusal code; the allowlist names the exact
# backend call on the same line, so a new refusal branch cannot slip through.
status = 0
hits = 0
for path in sorted(glob.glob("src/backend/*.zig")):
    lines = open(path, encoding="utf-8").read().splitlines()
    cur_fn = ""
    fn_start = 0
    for i, line in enumerate(lines, 1):
        m = fn_re.match(line)
        if m:
            cur_fn = m.group(1)
            fn_start = i
        cm = code_re.search(line)
        if not cm:
            continue
        code = cm.group(1)
        # Statement context: the lines from the start of this function up to the refusal line,
        # so a multi-line switch or `if` that maps a driver result is matched as one statement.
        ctx = "\n".join(lines[max(fn_start - 1, i - 20) : i])
        ok = any(path == f and cur_fn == fn and call in ctx for (f, fn, call) in ALLOW)
        if not ok:
            print(f"FAIL: {path}:{i} ({cur_fn}): lifecycle refusal error.{code} outside the allowlist", file=sys.stderr)
            print(f"      {line.strip()}", file=sys.stderr)
            status = 1
        hits += 1

if status != 0:
    sys.exit(1)
print(f"cmdbuf refusals: {hits} allowlisted backend failure site(s); illegal moves are refused only by src/encoder.zig")
PY
