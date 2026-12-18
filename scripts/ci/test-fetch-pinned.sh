#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
FETCH="$ROOT/scripts/ci/fetch-pinned.sh"
CHECKER="$ROOT/scripts/check-workflow-pipefail.rb"
HOST_KEY="$(uname -s)-$(uname -m)"
unset RUNNER_TOOL_CACHE

TMP="$(mktemp -d "${TMPDIR:-/tmp}/ci-fetch-pinned.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

openssl req -x509 -newkey rsa:2048 -keyout "$TMP/key.pem" -out "$TMP/cert.pem" \
  -days 1 -nodes -subj "/CN=127.0.0.1" -addext "subjectAltName=IP:127.0.0.1" >/dev/null 2>&1

PAYLOAD="$TMP/payload.bin"
python3 - "$PAYLOAD" <<'PY'
import sys
with open(sys.argv[1], "wb") as fh:
    fh.write(b"quicksilver-pinned-archive-payload\n" * 200)
PY

if command -v sha256sum >/dev/null 2>&1; then
  GOOD_SHA="$(sha256sum "$PAYLOAD" | awk '{print $1}')"
else
  GOOD_SHA="$(shasum -a 256 "$PAYLOAD" | awk '{print $1}')"
fi
BAD_SHA="0000000000000000000000000000000000000000000000000000000000000000"

PORT_FILE="$TMP/port"
COUNT_FILE="$TMP/counts.json"
python3 - "$TMP/cert.pem" "$TMP/key.pem" "$PAYLOAD" "$PORT_FILE" "$COUNT_FILE" <<'PY' &
import json, socket, ssl, sys
from pathlib import Path

cert_path, key_path, payload_path, port_file, count_file = sys.argv[1:6]
payload = Path(payload_path).read_bytes()
counts = {"/flaky": 0, "/corrupt-once": 0, "/err404-quad": 0, "/good.bin": 0}

ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 0))
srv.listen(8)
srv.settimeout(45.0)
Path(port_file).write_text(str(srv.getsockname()[1]))

try:
    for _ in range(64):
        try:
            raw_conn, _ = srv.accept()
        except socket.timeout:
            break
        try:
            with ctx.wrap_socket(raw_conn, server_side=True) as conn:
                req = b""
                while b"\r\n\r\n" not in req and len(req) < 8192:
                    chunk = conn.recv(1024)
                    if not chunk:
                        break
                    req += chunk
                first = req.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
                path = first.split(" ")[1] if len(first.split(" ")) >= 2 else "/"
                if path == "/quit":
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                    break
                if path == "/flaky":
                    counts["/flaky"] += 1
                    Path(count_file).write_text(json.dumps(counts))
                    hdr = f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    if counts["/flaky"] == 1:
                        conn.sendall(hdr + payload[:32])
                    else:
                        conn.sendall(hdr + payload)
                elif path == "/corrupt-once":
                    counts["/corrupt-once"] += 1
                    Path(count_file).write_text(json.dumps(counts))
                    body = b"corrupted-mirror-body\n" if counts["/corrupt-once"] == 1 else payload
                    hdr = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    conn.sendall(hdr + body)
                elif path == "/err404-quad":
                    counts["/err404-quad"] += 1
                    Path(count_file).write_text(json.dumps(counts))
                    if counts["/err404-quad"] <= 4:
                        conn.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    else:
                        hdr = f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode("ascii")
                        conn.sendall(hdr + payload)
                elif path == "/good.bin":
                    counts["/good.bin"] += 1
                    Path(count_file).write_text(json.dumps(counts))
                    hdr = f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode("ascii")
                    conn.sendall(hdr + payload)
                else:
                    conn.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        except (OSError, ssl.SSLError) as exc:
            sys.stderr.write(f"mock-https: {exc}\n")
finally:
    srv.close()
PY
SRV_PID=$!
trap 'kill "$SRV_PID" 2>/dev/null || true; rm -rf "$TMP"' EXIT

for _ in $(seq 1 50); do
  [ -s "$PORT_FILE" ] && break
  sleep 0.1
done
PORT="$(cat "$PORT_FILE")"

TEST_PINS="$TMP/pins.tsv"
cat > "$TEST_PINS" <<TSV
name	host	url	sha256
flaky	${HOST_KEY}	https://127.0.0.1:${PORT}/flaky	${GOOD_SHA}
corrupt	${HOST_KEY}	https://127.0.0.1:${PORT}/corrupt-once	${GOOD_SHA}
err404	${HOST_KEY}	https://127.0.0.1:${PORT}/err404-quad	${GOOD_SHA}
good	${HOST_KEY}	https://127.0.0.1:${PORT}/good.bin	${GOOD_SHA}
badsha	${HOST_KEY}	https://127.0.0.1:${PORT}/good.bin	${BAD_SHA}
otherhost	OtherOS-unknown	https://127.0.0.1:${PORT}/good.bin	${GOOD_SHA}
TSV

OUT_DIR="$TMP/out"
mkdir -p "$OUT_DIR"

if CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
   bash "$FETCH" flaky "$OUT_DIR/recovered.bin" >"$TMP/t1.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/recovered.bin" \
   && python3 -c "import json; d=json.load(open('$COUNT_FILE')); assert d['/flaky'] == 2, d" \
   && [ "$(ls -A "$OUT_DIR" | wc -l | tr -d ' ')" = "1" ]; then
  pass "F01 truncated transfer retries and recovers with exact SHA256"
else
  cat "$TMP/t1.log" >&2 || true
  fail "F01 truncated transfer retries and recovers with exact SHA256" "counts=$(cat "$COUNT_FILE" 2>/dev/null || echo none)"
fi

CORRUPT_DIR="$TMP/corrupt-out"
mkdir -p "$CORRUPT_DIR"
if CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
   bash "$FETCH" corrupt "$CORRUPT_DIR/recovered.bin" >"$TMP/t1b.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$CORRUPT_DIR/recovered.bin" \
   && python3 -c "import json; d=json.load(open('$COUNT_FILE')); assert d['/corrupt-once'] == 2, d" \
   && [ "$(ls -A "$CORRUPT_DIR" | wc -l | tr -d ' ')" = "1" ]; then
  pass "F01b HTTP 200 wrong body retries and recovers with exact SHA256"
else
  cat "$TMP/t1b.log" >&2 || true
  fail "F01b HTTP 200 wrong body retries and recovers with exact SHA256" "counts=$(cat "$COUNT_FILE" 2>/dev/null || echo none)"
fi

ERR404_DIR="$TMP/err404-out"
mkdir -p "$ERR404_DIR"
if CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
   bash "$FETCH" err404 "$ERR404_DIR/recovered.bin" >"$TMP/t1c.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$ERR404_DIR/recovered.bin" \
   && python3 -c "import json; d=json.load(open('$COUNT_FILE')); assert d['/err404-quad'] == 5, d" \
   && [ "$(ls -A "$ERR404_DIR" | wc -l | tr -d ' ')" = "1" ]; then
  pass "F01c four HTTP 404s then 200 OK recovers via --retry-all-errors"
else
  cat "$TMP/t1c.log" >&2 || true
  fail "F01c four HTTP 404s then 200 OK recovers via --retry-all-errors" "counts=$(cat "$COUNT_FILE" 2>/dev/null || echo none)"
fi

DEF_DIR="$TMP/default-out"
mkdir -p "$DEF_DIR"
printed_sha="$(FETCH_PINNED_PINS_FILE="$TEST_PINS" bash "$FETCH" --sha256 good)"
if [ "$printed_sha" = "$GOOD_SHA" ] \
   && (cd "$DEF_DIR" && CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" bash "$FETCH" good >"$TMP/t1d.log" 2>&1) \
   && cmp -s "$PAYLOAD" "$DEF_DIR/good.bin"; then
  pass "F01d --sha256 prints digest and default output basename works"
else
  fail "F01d --sha256 prints digest and default output basename works" "sha=$printed_sha"
fi

BAD_DIR="$TMP/bad-out"
mkdir -p "$BAD_DIR"
rc=0
CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
  bash "$FETCH" badsha "$BAD_DIR/archive.bin" >"$TMP/t2.log" 2>&1 || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$BAD_DIR/archive.bin" ] && [ -z "$(ls -A "$BAD_DIR")" ] && grep -Fq "SHA256 mismatch" "$TMP/t2.log"; then
  pass "F02 wrong SHA256 fails closed and leaves no output or temp file"
else
  fail "F02 wrong SHA256 fails closed and leaves no output or temp file" "rc=$rc files=$(ls -A "$BAD_DIR") log=$(cat "$TMP/t2.log")"
fi

expect_fetch_refused() {
  local label="$1" pins="$2" needle="$3"
  shift 3
  local r=0 out=""
  out="$(FETCH_PINNED_PINS_FILE="$pins" bash "$FETCH" "$@" 2>&1)" || r=$?
  if [ "$r" -ne 0 ] && printf '%s' "$out" | grep -Fq "$needle"; then
    pass "$label"
  else
    fail "$label" "rc=$r out=$out"
  fi
}

expect_fetch_refused "F03a missing pin name refused" "$TEST_PINS" "usage:"
expect_fetch_refused "F03b unknown pin name refused" "$TEST_PINS" "no pin entry" nonexistent "$BAD_DIR/x.bin"
expect_fetch_refused "F03c host mismatch pin refused" "$TEST_PINS" "no pin entry" otherhost "$BAD_DIR/x.bin"
expect_fetch_refused "F03d trailing newline in pin name refused" "$TEST_PINS" "invalid pin name" $'good\n' "$BAD_DIR/nl.bin"

PINS_HTTP="$TMP/pins-http.tsv"
printf 'name\thost\turl\tsha256\ngood\t%s\thttp://127.0.0.1:%s/good.bin\t%s\n' "$HOST_KEY" "$PORT" "$GOOD_SHA" > "$PINS_HTTP"
expect_fetch_refused "F03e http URL in pins.tsv refused" "$PINS_HTTP" "https://" good "$BAD_DIR/x.bin"

PINS_UPPER="$TMP/pins-upper.tsv"
printf 'name\thost\turl\tsha256\ngood\t%s\thttps://127.0.0.1:%s/good.bin\t%s\n' "$HOST_KEY" "$PORT" "$(printf '%s' "$GOOD_SHA" | tr 'a-f' 'A-F')" > "$PINS_UPPER"
expect_fetch_refused "F03f uppercase SHA256 in pins.tsv refused" "$PINS_UPPER" "64 lowercase hex" good "$BAD_DIR/x.bin"

PINS_DUP="$TMP/pins-dup.tsv"
printf 'name\thost\turl\tsha256\ngood\t%s\thttps://127.0.0.1:%s/good.bin\t%s\ngood\t%s\thttps://127.0.0.1:%s/good.bin\t%s\n' \
  "$HOST_KEY" "$PORT" "$GOOD_SHA" "$HOST_KEY" "$PORT" "$GOOD_SHA" > "$PINS_DUP"
expect_fetch_refused "F03g duplicate (name, host) row in pins.tsv refused" "$PINS_DUP" "duplicate (name, host)" good "$BAD_DIR/x.bin"

ln -s "$TMP/target" "$BAD_DIR/link.bin"
expect_fetch_refused "F03h symlink output path refused" "$TEST_PINS" "invalid output path" good "$BAD_DIR/link.bin"

mkfifo "$BAD_DIR/fifo.bin"
expect_fetch_refused "F03i FIFO non-regular output path refused" "$TEST_PINS" "invalid output path" good "$BAD_DIR/fifo.bin"

PINS_DOUBLE_CR="$TMP/pins-double-cr.tsv"
printf 'name\thost\turl\tsha256\ngood\t%s\thttps://127.0.0.1:%s/good.bin\t%s\r\r\n' "$HOST_KEY" "$PORT" "$GOOD_SHA" > "$PINS_DOUBLE_CR"
expect_fetch_refused "F03k double-CR (\\r\\r\\n) pins row refused by fetch-pinned.sh" "$PINS_DOUBLE_CR" "64 lowercase hex" --list

PINS_EMPTY="$TMP/pins-empty.tsv"
printf 'name\thost\turl\tsha256\n' > "$PINS_EMPTY"
expect_fetch_refused "F03l header-only pins.tsv refused by fetch-pinned.sh --list" "$PINS_EMPTY" "missing header or rows" --list

list_out="$(FETCH_PINNED_PINS_FILE="$TEST_PINS" bash "$FETCH" --list)"
if printf '%s\n' "$list_out" | grep -Fqx "$(printf 'good\t%s' "$HOST_KEY")" \
   && printf '%s\n' "$list_out" | grep -Fqx "$(printf 'otherhost\tOtherOS-unknown')"; then
  pass "F03m fetch-pinned.sh --list prints validated name<TAB>host rows"
else
  fail "F03m fetch-pinned.sh --list prints validated name<TAB>host rows" "out=$list_out"
fi

# Note: bash's EXIT trap already runs on SIGTERM; the explicit TERM/INT/HUP traps
# preserve standard 128+sig exit codes and immediately kill the child curl process.
test_signal_cleanup() {
  local label="$1" sig="$2" expected_rc="$3"
  local sdir="$TMP/sig-${sig}-out"
  local sbin="$TMP/sig-${sig}-bin"
  local pid_file="$TMP/sig-${sig}-curl.pid"
  mkdir -p "$sdir" "$sbin"
  printf 'PRE-EXISTING-CONTENT\n' > "$sdir/existing.bin"
  cat > "$sbin/curl" <<SH
#!/bin/sh
printf '%s\n' "\$\$" > "$pid_file"
out=""
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "\$out" ] && printf 'partial-unverified' > "\$out"
exec sleep 30
SH
  chmod 755 "$sbin/curl"
  PATH="$sbin:$PATH" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
    python3 -c 'import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); signal.signal(signal.SIGHUP, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' \
    bash "$FETCH" good "$sdir/existing.bin" >"$TMP/tsig-${sig}.log" 2>&1 &
  local fetch_pid=$!
  for _ in $(seq 1 60); do
    [ -s "$pid_file" ] && [ -n "$(find "$sdir" -maxdepth 1 -name '.existing.bin.*')" ] && break
    sleep 0.05
  done
  local stub_pid=""
  [ -s "$pid_file" ] && stub_pid="$(cat "$pid_file")"
  local t0 t1 elapsed
  t0="$(python3 -c 'import time; print(int(time.monotonic()))')"
  kill "-$sig" "$fetch_pid" 2>/dev/null || true
  local sig_rc=0
  wait "$fetch_pid" || sig_rc=$?
  t1="$(python3 -c 'import time; print(int(time.monotonic()))')"
  elapsed=$((t1 - t0))
  local stub_alive=0
  if [ -n "$stub_pid" ] && kill -0 "$stub_pid" 2>/dev/null; then
    stub_alive=1
    kill -KILL "$stub_pid" 2>/dev/null || true
  fi
  local leftover
  leftover="$(find "$sdir" -maxdepth 1 -name '.*' | wc -l | tr -d ' ')"
  if [ "$sig_rc" -eq "$expected_rc" ] && [ -n "$stub_pid" ] && [ "$stub_alive" -eq 0 ] \
     && [ "$elapsed" -lt 5 ] && [ "$leftover" = "0" ] \
     && [ "$(cat "$sdir/existing.bin")" = "PRE-EXISTING-CONTENT" ]; then
    pass "$label"
  else
    fail "$label" "rc=$sig_rc expected=$expected_rc stub_pid=${stub_pid:-none} stub_alive=$stub_alive elapsed=${elapsed}s leftover=$leftover"
  fi
}

test_signal_cleanup "F03j1 SIGTERM mid-download kills child curl in <5s, removes temp, keeps OUT" TERM 143
test_signal_cleanup "F03j2 SIGINT mid-download kills child curl in <5s, removes temp, keeps OUT" INT 130
test_signal_cleanup "F03j3 SIGHUP mid-download kills child curl in <5s, removes temp, keeps OUT" HUP 129

CACHE_HIT_ROOT="$TMP/cache-hit"
mkdir -p "$CACHE_HIT_ROOT/qs-pinned/$GOOD_SHA"
cp "$PAYLOAD" "$CACHE_HIT_ROOT/qs-pinned/$GOOD_SHA/good.bin"
NO_CURL_BIN="$TMP/no-curl-bin"
NO_CURL_SENTINEL="$TMP/no-curl-called"
mkdir -p "$NO_CURL_BIN"
cat > "$NO_CURL_BIN/curl" <<SH
#!/bin/sh
touch "$NO_CURL_SENTINEL"
echo "curl must not be called on cache hit" >&2
exit 99
SH
chmod 755 "$NO_CURL_BIN/curl"
if RUNNER_TOOL_CACHE="$CACHE_HIT_ROOT" PATH="$NO_CURL_BIN:$PATH" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
   bash "$FETCH" good "$OUT_DIR/cache-hit.bin" >"$TMP/t6a.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/cache-hit.bin" \
   && [ ! -e "$NO_CURL_SENTINEL" ]; then
  pass "F06a verified cache hit serves OUT with zero curl calls"
else
  fail "F06a verified cache hit serves OUT with zero curl calls" "log=$(cat "$TMP/t6a.log" 2>/dev/null)"
fi

CACHE_MH_ROOT="$TMP/cache-miss-hit"
before_good="$(python3 -c "import json; print(json.load(open('$COUNT_FILE'))['/good.bin'])")"
if RUNNER_TOOL_CACHE="$CACHE_MH_ROOT" CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
   bash "$FETCH" good "$OUT_DIR/miss-1.bin" >"$TMP/t6b1.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/miss-1.bin" \
   && cmp -s "$PAYLOAD" "$CACHE_MH_ROOT/qs-pinned/$GOOD_SHA/good.bin" \
   && python3 -c "import json; assert json.load(open('$COUNT_FILE'))['/good.bin'] == $before_good + 1" \
   && RUNNER_TOOL_CACHE="$CACHE_MH_ROOT" PATH="$NO_CURL_BIN:$PATH" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
      bash "$FETCH" good "$OUT_DIR/hit-2.bin" >"$TMP/t6b2.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/hit-2.bin" \
   && [ ! -e "$NO_CURL_SENTINEL" ] \
   && python3 -c "import json; assert json.load(open('$COUNT_FILE'))['/good.bin'] == $before_good + 1"; then
  pass "F06b cache miss populates verified cache and next run hits with no network"
else
  fail "F06b cache miss populates verified cache and next run hits with no network" \
       "log1=$(cat "$TMP/t6b1.log" 2>/dev/null) log2=$(cat "$TMP/t6b2.log" 2>/dev/null)"
fi

CACHE_CORRUPT_ROOT="$TMP/cache-corrupt"
mkdir -p "$CACHE_CORRUPT_ROOT/qs-pinned/$GOOD_SHA"
printf 'corrupt-cached-bytes\n' > "$CACHE_CORRUPT_ROOT/qs-pinned/$GOOD_SHA/good.bin"
before_corrupt="$(python3 -c "import json; print(json.load(open('$COUNT_FILE'))['/good.bin'])")"
if RUNNER_TOOL_CACHE="$CACHE_CORRUPT_ROOT" CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
   bash "$FETCH" good "$OUT_DIR/repaired.bin" >"$TMP/t6c1.log" 2>&1 \
   && grep -Fq "corrupt cache entry" "$TMP/t6c1.log" \
   && cmp -s "$PAYLOAD" "$OUT_DIR/repaired.bin" \
   && cmp -s "$PAYLOAD" "$CACHE_CORRUPT_ROOT/qs-pinned/$GOOD_SHA/good.bin" \
   && python3 -c "import json; assert json.load(open('$COUNT_FILE'))['/good.bin'] == $before_corrupt + 1" \
   && RUNNER_TOOL_CACHE="$CACHE_CORRUPT_ROOT" PATH="$NO_CURL_BIN:$PATH" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
      bash "$FETCH" good "$OUT_DIR/repaired-hit.bin" >"$TMP/t6c2.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/repaired-hit.bin" \
   && [ ! -e "$NO_CURL_SENTINEL" ]; then
  pass "F06c corrupt cache entry is deleted, never used, re-downloaded, and replaced"
else
  fail "F06c corrupt cache entry is deleted, never used, re-downloaded, and replaced" \
       "log1=$(cat "$TMP/t6c1.log" 2>/dev/null) log2=$(cat "$TMP/t6c2.log" 2>/dev/null)"
fi

PARTIAL_CURL_BIN="$TMP/partial-curl-bin"
mkdir -p "$PARTIAL_CURL_BIN"
cat > "$PARTIAL_CURL_BIN/curl" <<'SH'
#!/bin/sh
out=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "$out" ] && printf 'truncated-partial-payload' > "$out"
exit 18
SH
chmod 755 "$PARTIAL_CURL_BIN/curl"
CACHE_PARTIAL_ROOT="$TMP/cache-partial"
rc_part=0
RUNNER_TOOL_CACHE="$CACHE_PARTIAL_ROOT" PATH="$PARTIAL_CURL_BIN:$PATH" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
  bash "$FETCH" good "$OUT_DIR/partial-fail.bin" >"$TMP/t6d1.log" 2>&1 || rc_part=$?
leftover_part="$(find "$CACHE_PARTIAL_ROOT" -type f 2>/dev/null | wc -l | tr -d ' ')"
if [ "$rc_part" -ne 0 ] && [ ! -e "$OUT_DIR/partial-fail.bin" ] \
   && [ ! -e "$CACHE_PARTIAL_ROOT/qs-pinned/$GOOD_SHA/good.bin" ] && [ "$leftover_part" = "0" ]; then
  pass "F06d1 partial download (curl exit 18) never lands in cache or leaves temp files"
else
  fail "F06d1 partial download (curl exit 18) never lands in cache or leaves temp files" \
       "rc=$rc_part leftover=$leftover_part log=$(cat "$TMP/t6d1.log" 2>/dev/null)"
fi

CACHE_BADSHA_ROOT="$TMP/cache-badsha"
rc_bsha=0
RUNNER_TOOL_CACHE="$CACHE_BADSHA_ROOT" CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
  bash "$FETCH" badsha "$OUT_DIR/badsha-cache.bin" >"$TMP/t6d2.log" 2>&1 || rc_bsha=$?
leftover_bsha="$(find "$CACHE_BADSHA_ROOT" -type f 2>/dev/null | wc -l | tr -d ' ')"
if [ "$rc_bsha" -ne 0 ] && [ ! -e "$OUT_DIR/badsha-cache.bin" ] \
   && [ ! -e "$CACHE_BADSHA_ROOT/qs-pinned/$BAD_SHA/good.bin" ] && [ "$leftover_bsha" = "0" ]; then
  pass "F06d2 SHA256 mismatch never lands in cache or leaves temp files"
else
  fail "F06d2 SHA256 mismatch never lands in cache or leaves temp files" \
       "rc=$rc_bsha leftover=$leftover_bsha log=$(cat "$TMP/t6d2.log" 2>/dev/null)"
fi

CACHE_SYM_ROOT="$TMP/cache-sym"
mkdir -p "$CACHE_SYM_ROOT/qs-pinned/$GOOD_SHA"
printf 'OUTSIDE-KEEP' > "$TMP/cache-outside.txt"
ln -s "$TMP/cache-outside.txt" "$CACHE_SYM_ROOT/qs-pinned/$GOOD_SHA/good.bin"
if RUNNER_TOOL_CACHE="$CACHE_SYM_ROOT" CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
   bash "$FETCH" good "$OUT_DIR/sym-cache.bin" >"$TMP/t6e.log" 2>&1 \
   && [ ! -L "$CACHE_SYM_ROOT/qs-pinned/$GOOD_SHA/good.bin" ] \
   && cmp -s "$PAYLOAD" "$CACHE_SYM_ROOT/qs-pinned/$GOOD_SHA/good.bin" \
   && cmp -s "$PAYLOAD" "$OUT_DIR/sym-cache.bin" \
   && [ "$(cat "$TMP/cache-outside.txt")" = "OUTSIDE-KEEP" ]; then
  pass "F06e symlink cache entry is removed without touching target and replaced"
else
  fail "F06e symlink cache entry is removed without touching target and replaced" "log=$(cat "$TMP/t6e.log" 2>/dev/null)"
fi

CWD_UNSET="$TMP/cwd-unset"
mkdir -p "$CWD_UNSET"
if (cd "$CWD_UNSET" && env -u RUNNER_TOOL_CACHE CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
      bash "$FETCH" good "$OUT_DIR/unset-cache.bin" >"$TMP/t6f1.log" 2>&1) \
   && cmp -s "$PAYLOAD" "$OUT_DIR/unset-cache.bin" \
   && [ -z "$(ls -A "$CWD_UNSET")" ]; then
  pass "F06f1 unset RUNNER_TOOL_CACHE disables cache without writing under cwd"
else
  fail "F06f1 unset RUNNER_TOOL_CACHE disables cache without writing under cwd" "cwd=$(ls -A "$CWD_UNSET") log=$(cat "$TMP/t6f1.log" 2>/dev/null)"
fi

CWD_EMPTY="$TMP/cwd-empty"
mkdir -p "$CWD_EMPTY"
if (cd "$CWD_EMPTY" && RUNNER_TOOL_CACHE="" CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
      bash "$FETCH" good "$OUT_DIR/empty-cache.bin" >"$TMP/t6f2.log" 2>&1) \
   && cmp -s "$PAYLOAD" "$OUT_DIR/empty-cache.bin" \
   && [ -z "$(ls -A "$CWD_EMPTY")" ]; then
  pass "F06f2 empty RUNNER_TOOL_CACHE disables cache without writing under cwd"
else
  fail "F06f2 empty RUNNER_TOOL_CACHE disables cache without writing under cwd" "cwd=$(ls -A "$CWD_EMPTY") log=$(cat "$TMP/t6f2.log" 2>/dev/null)"
fi

CWD_REL="$TMP/cwd-rel"
mkdir -p "$CWD_REL"
if (cd "$CWD_REL" && RUNNER_TOOL_CACHE="rel/cache" CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
      bash "$FETCH" good "$OUT_DIR/rel-cache-1.bin" >"$TMP/t6f3a.log" 2>&1) \
   && grep -Fq "ignoring invalid RUNNER_TOOL_CACHE" "$TMP/t6f3a.log" \
   && cmp -s "$PAYLOAD" "$OUT_DIR/rel-cache-1.bin" \
   && (cd "$CWD_REL" && RUNNER_TOOL_CACHE="." CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
      bash "$FETCH" good "$OUT_DIR/rel-cache-2.bin" >"$TMP/t6f3b.log" 2>&1) \
   && grep -Fq "ignoring invalid RUNNER_TOOL_CACHE" "$TMP/t6f3b.log" \
   && cmp -s "$PAYLOAD" "$OUT_DIR/rel-cache-2.bin" \
   && [ -z "$(ls -A "$CWD_REL")" ]; then
  pass "F06f3 relative RUNNER_TOOL_CACHE (rel/cache and .) ignored with message and zero cwd writes"
else
  fail "F06f3 relative RUNNER_TOOL_CACHE ignored" "cwd=$(ls -A "$CWD_REL") log1=$(cat "$TMP/t6f3a.log" 2>/dev/null) log2=$(cat "$TMP/t6f3b.log" 2>/dev/null)"
fi

CWD_ROOT="$TMP/cwd-root"
mkdir -p "$CWD_ROOT"
if (cd "$CWD_ROOT" && RUNNER_TOOL_CACHE="/" CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
      bash "$FETCH" good "$OUT_DIR/root-cache-1.bin" >"$TMP/t6f4a.log" 2>&1) \
   && grep -Fq "ignoring invalid RUNNER_TOOL_CACHE" "$TMP/t6f4a.log" \
   && cmp -s "$PAYLOAD" "$OUT_DIR/root-cache-1.bin" \
   && (cd "$CWD_ROOT" && RUNNER_TOOL_CACHE="///" CURL_CA_BUNDLE="$TMP/cert.pem" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
      bash "$FETCH" good "$OUT_DIR/root-cache-2.bin" >"$TMP/t6f4b.log" 2>&1) \
   && grep -Fq "ignoring invalid RUNNER_TOOL_CACHE" "$TMP/t6f4b.log" \
   && cmp -s "$PAYLOAD" "$OUT_DIR/root-cache-2.bin" \
   && [ -z "$(ls -A "$CWD_ROOT")" ]; then
  pass "F06f4 root RUNNER_TOOL_CACHE (/ and ///) ignored with message and zero cwd writes"
else
  fail "F06f4 root RUNNER_TOOL_CACHE ignored" "cwd=$(ls -A "$CWD_ROOT") log1=$(cat "$TMP/t6f4a.log" 2>/dev/null) log2=$(cat "$TMP/t6f4b.log" 2>/dev/null)"
fi

curl -fsS --cacert "$TMP/cert.pem" "https://127.0.0.1:${PORT}/quit" >/dev/null 2>&1 || true
wait "$SRV_PID" 2>/dev/null || true

wf_case() {
  local name="$1" body="$2" runner="${3:-ubuntu-24.04}"
  local dir="$TMP/wf-$name"
  mkdir -p "$dir/workflows"
  cat > "$dir/workflows/w.yml" <<YAML
name: Case
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ${runner}
    steps:
      - name: Download
        run: |
${body}
YAML
  printf '%s' "$dir"
}

check_wf_fail() {
  local label="$1" dir="$2" needle="$3"
  local pins="${4:-}"
  local r=0 out=""
  if [ -n "$pins" ]; then
    out="$(ruby "$CHECKER" "$dir" "$pins" 2>&1)" || r=$?
  else
    out="$(ruby "$CHECKER" "$dir" 2>&1)" || r=$?
  fi
  if [ "$r" -ne 0 ] && printf '%s' "$out" | grep -Fq "$needle"; then
    pass "$label"
  else
    fail "$label" "rc=$r expected '$needle' got: $out"
  fi
}

check_wf_pass() {
  local label="$1" dir="$2"
  local out=""
  if out="$(ruby "$CHECKER" "$dir" 2>&1)"; then
    pass "$label"
  else
    fail "$label" "$out"
  fi
}

d_good_linux="$(wf_case fetch-ok-linux '          bash scripts/ci/fetch-pinned.sh zig zig.tar.xz
          SHA=$(bash scripts/ci/fetch-pinned.sh --sha256 zig)' ubuntu-24.04)"
check_wf_pass "F04a fetch-pinned.sh with Linux pin on ubuntu-24.04 passes" "$d_good_linux"

d_good_macos="$(wf_case fetch-ok-macos '          bash scripts/ci/fetch-pinned.sh zig zig.tar.xz
          bash scripts/ci/fetch-pinned.sh lean
          SHA=$(bash scripts/ci/fetch-pinned.sh --sha256 lean)' macos-15)"
check_wf_pass "F04b fetch-pinned.sh with macOS pins on macos-15 passes" "$d_good_macos"

d_host_mismatch="$(wf_case fetch-host-mismatch '          bash scripts/ci/fetch-pinned.sh lean lean.zip' ubuntu-24.04)"
check_wf_fail "F04c Darwin-only pin on ubuntu-24.04 refused by workflow checker" "$d_host_mismatch" 'has no pins.tsv entry for host "Linux-x86_64"'

d_url="$(wf_case fetch-inline-url "          bash scripts/ci/fetch-pinned.sh \"https://example.com/a.tar.xz\" \"$GOOD_SHA\" a.tar.xz")"
check_wf_fail "F04d fetch-pinned.sh inline URL refused" "$d_url" "not an inline URL"

d_sha="$(wf_case fetch-inline-sha "          bash scripts/ci/fetch-pinned.sh zig \"$GOOD_SHA\"")"
check_wf_fail "F04e fetch-pinned.sh inline SHA256 refused" "$d_sha" "not an inline SHA256"

d_unk="$(wf_case fetch-unknown '          bash scripts/ci/fetch-pinned.sh nonexistent a.tar.xz')"
check_wf_fail "F04f fetch-pinned.sh unknown pin name refused" "$d_unk" "is not in scripts/ci/pins.tsv"

d_var="$(wf_case fetch-var-name '          bash scripts/ci/fetch-pinned.sh "$TOOL" a.tar.xz')"
check_wf_fail "F04g fetch-pinned.sh variable pin name refused" "$d_var" "must be a literal pin"

d_envmap="$TMP/wf-override-env"
mkdir -p "$d_envmap/workflows"
cat > "$d_envmap/workflows/w.yml" <<'YAML'
name: EnvOverride
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  build:
    runs-on: ubuntu-24.04
    steps:
      - name: Download
        env:
          FETCH_PINNED_PINS_FILE: /tmp/evil.tsv
        run: bash scripts/ci/fetch-pinned.sh zig
YAML
check_wf_fail "F04h FETCH_PINNED_PINS_FILE override in env refused" "$d_envmap" "overriding fetch-pinned.sh env var is forbidden"

check_wf_fail "F04i1 malformed http pins.tsv refused by workflow checker via single reader" "$d_good_linux" "URL must start with https://" "$PINS_HTTP"
check_wf_fail "F04i2 double-CR pins.tsv refused by workflow checker via single reader" "$d_good_linux" "64 lowercase hex" "$PINS_DOUBLE_CR"
check_wf_fail "F04i3 header-only pins.tsv refused by workflow checker via single reader" "$d_good_linux" "missing header or rows" "$PINS_EMPTY"

d_unreadable="$TMP/wf-unreadable"
mkdir -p "$d_unreadable/workflows"
printf 'name: Locked\n' > "$d_unreadable/workflows/w.yml"
chmod 000 "$d_unreadable/workflows/w.yml"
unreadable_rc=0
unreadable_out="$(ruby "$CHECKER" "$d_unreadable" 2>&1)" || unreadable_rc=$?
chmod 644 "$d_unreadable/workflows/w.yml"
if [ "$unreadable_rc" -ne 0 ] && printf '%s' "$unreadable_out" | grep -Fq "FAIL:" && ! printf '%s' "$unreadable_out" | grep -Fq "from "; then
  pass "F04j unreadable workflow prints FAIL without Ruby traceback"
else
  fail "F04j unreadable workflow prints FAIL without Ruby traceback" "rc=$unreadable_rc out=$unreadable_out"
fi

GATE_RUN="$ROOT/packages/quickproof/gate/run.sh"
PINS_LLVM_SHA="$(FETCH_PINNED_HOST=Darwin-arm64 bash "$FETCH" --sha256 llvm16)"
GATE_LLVM_SHA="$(bash "$GATE_RUN" --pin llvm_sha256)"
if [ -n "$PINS_LLVM_SHA" ] && [ "$PINS_LLVM_SHA" = "$GATE_LLVM_SHA" ]; then
  pass "F04k1 pins.tsv llvm16 matches packages/quickproof/gate/run.sh --pin llvm_sha256"
else
  fail "F04k1 pins.tsv llvm16 vs gate/run.sh --pin llvm_sha256" "pins=$PINS_LLVM_SHA gate=$GATE_LLVM_SHA"
fi

GATE_DRIFT_DIR="$TMP/gate-drift"
mkdir -p "$GATE_DRIFT_DIR"
cp "$GATE_RUN" "$GATE_DRIFT_DIR/run.sh"
sed "s/${GATE_LLVM_SHA}/${BAD_SHA}/" "$ROOT/packages/quickproof/gate/llvmlean.pin" > "$GATE_DRIFT_DIR/llvmlean.pin"
drift_gate_sha="$(bash "$GATE_DRIFT_DIR/run.sh" --pin llvm_sha256)"
if [ "$drift_gate_sha" = "$BAD_SHA" ] && [ "$drift_gate_sha" != "$PINS_LLVM_SHA" ]; then
  pass "F04k2 gate/run.sh --pin llvm_sha256 detects llvmlean.pin drift vs pins.tsv"
else
  fail "F04k2 gate/run.sh --pin drift detection" "got=$drift_gate_sha pins=$PINS_LLVM_SHA"
fi

BAD_PINS_LLVM="$TMP/bad-pins-llvm.tsv"
sed "s/${PINS_LLVM_SHA}/${BAD_SHA}/" "$ROOT/scripts/ci/pins.tsv" > "$BAD_PINS_LLVM"
drift_pins_sha="$(FETCH_PINNED_HOST=Darwin-arm64 FETCH_PINNED_PINS_FILE="$BAD_PINS_LLVM" bash "$FETCH" --sha256 llvm16)"
if [ "$drift_pins_sha" = "$BAD_SHA" ] && [ "$drift_pins_sha" != "$GATE_LLVM_SHA" ]; then
  pass "F04k3 fetch-pinned.sh --sha256 llvm16 detects pins.tsv drift vs llvmlean.pin"
else
  fail "F04k3 pins.tsv drift detection" "got=$drift_pins_sha gate=$GATE_LLVM_SHA"
fi

GATE_BAD_DIR="$TMP/gate-malformed"
mkdir -p "$GATE_BAD_DIR"
cp "$GATE_RUN" "$GATE_BAD_DIR/run.sh"
printf 'llvm_sha256 NOTHEX\n' > "$GATE_BAD_DIR/llvmlean.pin"
rc_k4=0
out_k4="$(bash "$GATE_BAD_DIR/run.sh" --pin llvm_sha256 2>&1)" || rc_k4=$?
if [ "$rc_k4" -ne 0 ] && printf '%s' "$out_k4" | grep -Fq "malformed llvm_sha256"; then
  pass "F04k4 gate/run.sh --pin llvm_sha256 fails closed on malformed sha256"
else
  fail "F04k4 gate/run.sh --pin malformed sha256" "rc=$rc_k4 out=$out_k4"
fi

rc_m1=0
out_m1="$(CI=true env -u GATE_LLVM_TARBALL GATE_COMMIT_SHA=0000000000000000000000000000000000000000 \
  GATE_RUN_ID=1 GATE_WORKFLOW_IDENTITY=ci bash "$GATE_RUN" "$TMP/gate-no-tarball.json" 2>&1)" || rc_m1=$?
if [ "$rc_m1" -ne 0 ] && [ ! -e "$TMP/gate-no-tarball.json" ] && printf '%s' "$out_m1" | grep -Fq "GATE_LLVM_TARBALL is required in CI"; then
  pass "F04m1 gate/run.sh refuses to run in CI without GATE_LLVM_TARBALL"
else
  fail "F04m1 gate/run.sh CI without GATE_LLVM_TARBALL" "rc=$rc_m1 out=$out_m1"
fi

rc_m2=0
out_m2="$(CI=true GATE_LLVM_TARBALL="$TMP/no-such-llvm.tar.xz" GATE_COMMIT_SHA=0000000000000000000000000000000000000000 \
  GATE_RUN_ID=1 GATE_WORKFLOW_IDENTITY=ci bash "$GATE_RUN" "$TMP/gate-missing-tarball.json" 2>&1)" || rc_m2=$?
if [ "$rc_m2" -ne 0 ] && [ ! -e "$TMP/gate-missing-tarball.json" ] && printf '%s' "$out_m2" | grep -Fq "does not exist"; then
  pass "F04m2 gate/run.sh refuses nonexistent GATE_LLVM_TARBALL"
else
  fail "F04m2 gate/run.sh nonexistent GATE_LLVM_TARBALL" "rc=$rc_m2 out=$out_m2"
fi

if grep -Eq 'GATE_LLVM_TARBALL=.*bash packages/quickproof/gate/run\.sh' "$ROOT/.github/workflows/ci.yml" \
   && grep -Eq 'bash scripts/ci/fetch-pinned\.sh llvm16 ' "$ROOT/.github/workflows/ci.yml"; then
  pass "F04m3 ci.yml fetches llvm16 via fetch-pinned.sh and passes GATE_LLVM_TARBALL to gate/run.sh"
else
  fail "F04m3 ci.yml GATE_LLVM_TARBALL wiring" "missing fetch-pinned.sh llvm16 or GATE_LLVM_TARBALL in ci.yml"
fi

d_llvm_macos="$(wf_case fetch-llvm-macos '          bash scripts/ci/fetch-pinned.sh llvm16 llvm.tar.xz' macos-15)"
check_wf_pass "F04l1 llvm16 pin passes on macos-15" "$d_llvm_macos"
d_llvm_linux="$(wf_case fetch-llvm-linux '          bash scripts/ci/fetch-pinned.sh llvm16 llvm.tar.xz' ubuntu-24.04)"
check_wf_fail "F04l2 Darwin-only llvm16 pin refused on ubuntu-24.04" "$d_llvm_linux" 'has no pins.tsv entry for host "Linux-x86_64"'

echo "CI fetch-pinned checks: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
