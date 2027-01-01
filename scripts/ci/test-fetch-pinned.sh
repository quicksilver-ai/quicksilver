#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"
FETCH="$ROOT/scripts/ci/fetch-pinned.sh"
METAL_PKG="$ROOT/packages/quickgroup-common"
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
qs_run_python_block python3 - "$PAYLOAD" <<'PY'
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
import json, os, socket, ssl, sys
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
tmp_port = port_file + ".tmp"
Path(tmp_port).write_text(f"{srv.getsockname()[1]}\n")
os.replace(tmp_port, port_file)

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

PORT=""
for _ in $(seq 1 50); do
  if [ -s "$PORT_FILE" ]; then
    cand="$(tr -d '[:space:]' < "$PORT_FILE")"
    if [[ "$cand" =~ ^[1-9][0-9]*$ ]]; then
      PORT="$cand"
      break
    fi
  fi
  sleep 0.1
done
test -n "$PORT"

# Copies fetch-pinned.sh, the Metal check and both tables to a new folder with the layout of the repository.
# Prints the scripts/ci folder of the copy.
make_pins_fixture() {
  local fdir="$TMP/pins-fx-$1"
  mkdir -p "$fdir/scripts/ci" "$fdir/packages/quickgroup-common"
  cp "$FETCH" "$ROOT/scripts/ci/pins.tsv" "$fdir/scripts/ci/"
  cp "$METAL_PKG/metal_toolchain.sh" "$METAL_PKG/metal_toolchain.tsv" "$fdir/packages/quickgroup-common/"
  printf '%s' "$fdir/scripts/ci"
}

# The Metal table of a folder that make_pins_fixture printed.
metal_table() {
  printf '%s' "$1/../../packages/quickgroup-common/metal_toolchain.tsv"
}

TEST_CI_DIR="$(make_pins_fixture test-ci)"
TEST_FETCH="$TEST_CI_DIR/fetch-pinned.sh"
TEST_PINS="$TEST_CI_DIR/pins.tsv"
cat > "$TEST_PINS" <<TSV
name	host	kind	source	pin
flaky	${HOST_KEY}	archive	https://127.0.0.1:${PORT}/flaky	${GOOD_SHA}
corrupt	${HOST_KEY}	archive	https://127.0.0.1:${PORT}/corrupt-once	${GOOD_SHA}
err404	${HOST_KEY}	archive	https://127.0.0.1:${PORT}/err404-quad	${GOOD_SHA}
good	${HOST_KEY}	archive	https://127.0.0.1:${PORT}/good.bin	${GOOD_SHA}
badsha	${HOST_KEY}	archive	https://127.0.0.1:${PORT}/good.bin	${BAD_SHA}
otherhost	OtherOS-unknown	archive	https://127.0.0.1:${PORT}/good.bin	${GOOD_SHA}
TSV

OUT_DIR="$TMP/out"
mkdir -p "$OUT_DIR"

if CURL_CA_BUNDLE="$TMP/cert.pem" \
   bash "$TEST_FETCH" flaky "$OUT_DIR/recovered.bin" >"$TMP/t1.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/recovered.bin" \
   && python3 -c "import json; d=json.load(open('$COUNT_FILE')); assert d['/flaky'] == 3, d" \
   && [ "$(find "$OUT_DIR" -mindepth 1 -maxdepth 1 | wc -l | tr -d ' ')" = "1" ]; then
  pass "F01 truncated transfer retries and recovers with exact SHA256"
else
  cat "$TMP/t1.log" >&2 || true
  fail "F01 truncated transfer retries and recovers with exact SHA256" "counts=$(cat "$COUNT_FILE" 2>/dev/null || echo none)"
fi

CORRUPT_DIR="$TMP/corrupt-out"
mkdir -p "$CORRUPT_DIR"
if CURL_CA_BUNDLE="$TMP/cert.pem" \
   bash "$TEST_FETCH" corrupt "$CORRUPT_DIR/recovered.bin" >"$TMP/t1b.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$CORRUPT_DIR/recovered.bin" \
   && python3 -c "import json; d=json.load(open('$COUNT_FILE')); assert d['/corrupt-once'] == 2, d" \
   && [ "$(find "$CORRUPT_DIR" -mindepth 1 -maxdepth 1 | wc -l | tr -d ' ')" = "1" ]; then
  pass "F01b HTTP 200 wrong body retries and recovers with exact SHA256"
else
  cat "$TMP/t1b.log" >&2 || true
  fail "F01b HTTP 200 wrong body retries and recovers with exact SHA256" "counts=$(cat "$COUNT_FILE" 2>/dev/null || echo none)"
fi

ERR404_DIR="$TMP/err404-out"
mkdir -p "$ERR404_DIR"
rc404=0
CURL_CA_BUNDLE="$TMP/cert.pem" \
  bash "$TEST_FETCH" err404 "$ERR404_DIR/recovered.bin" >"$TMP/t1c.log" 2>&1 || rc404=$?
if [ "$rc404" -ne 0 ] \
   && [ ! -e "$ERR404_DIR/recovered.bin" ] \
   && grep -Fq "download failed" "$TMP/t1c.log" \
   && grep -Fq "HTTP 404" "$TMP/t1c.log" \
   && ! grep -Fq "SHA256 mismatch" "$TMP/t1c.log" \
   && python3 -c "import json; d=json.load(open('$COUNT_FILE')); assert d['/err404-quad'] == 3, d"; then
  pass "F01c persistent HTTP 404 fails cleanly with download failed (no --retry, no SHA256 mismatch)"
else
  cat "$TMP/t1c.log" >&2 || true
  fail "F01c persistent HTTP 404 fails cleanly with download failed (no --retry, no SHA256 mismatch)" "rc=$rc404 counts=$(cat "$COUNT_FILE" 2>/dev/null || echo none)"
fi

DEF_DIR="$TMP/default-out"
mkdir -p "$DEF_DIR"
printed_sha="$(bash "$TEST_FETCH" --sha256 good)"
if [ "$printed_sha" = "$GOOD_SHA" ] \
   && (cd "$DEF_DIR" && CURL_CA_BUNDLE="$TMP/cert.pem" bash "$TEST_FETCH" good >"$TMP/t1d.log" 2>&1) \
   && cmp -s "$PAYLOAD" "$DEF_DIR/good.bin"; then
  pass "F01d --sha256 prints digest and default output basename works"
else
  fail "F01d --sha256 prints digest and default output basename works" "sha=$printed_sha"
fi

BAD_DIR="$TMP/bad-out"
mkdir -p "$BAD_DIR"
rc=0
CURL_CA_BUNDLE="$TMP/cert.pem" \
  bash "$TEST_FETCH" badsha "$BAD_DIR/archive.bin" >"$TMP/t2.log" 2>&1 || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$BAD_DIR/archive.bin" ] && [ -z "$(ls -A "$BAD_DIR")" ] && grep -Fq "SHA256 mismatch" "$TMP/t2.log"; then
  pass "F02 wrong SHA256 fails closed and leaves no output or temp file"
else
  fail "F02 wrong SHA256 fails closed and leaves no output or temp file" "rc=$rc files=$(ls -A "$BAD_DIR") log=$(cat "$TMP/t2.log")"
fi

expect_fetch_refused() {
  local label="$1" fetch_script="$2" needle="$3"
  shift 3
  local r=0 out=""
  out="$(bash "$fetch_script" "$@" 2>&1)" || r=$?
  if [ "$r" -ne 0 ] && grep -Fq -- "$needle" <<< "$out"; then
    pass "$label"
  else
    fail "$label" "rc=$r out=$out"
  fi
}

expect_fetch_refused "F03a missing pin name refused" "$TEST_FETCH" "usage:"
expect_fetch_refused "F03b unknown pin name refused" "$TEST_FETCH" "no pin entry" nonexistent "$BAD_DIR/x.bin"
expect_fetch_refused "F03c host mismatch pin refused" "$TEST_FETCH" "no pin entry" otherhost "$BAD_DIR/x.bin"
expect_fetch_refused "F03d trailing newline in pin name refused" "$TEST_FETCH" "invalid pin name" $'good\n' "$BAD_DIR/nl.bin"

FX_HTTP="$(make_pins_fixture http)"
PINS_HTTP="$FX_HTTP/pins.tsv"
printf 'name\thost\tkind\tsource\tpin\ngood\t%s\tarchive\thttp://127.0.0.1:%s/good.bin\t%s\n' "$HOST_KEY" "$PORT" "$GOOD_SHA" > "$PINS_HTTP"
expect_fetch_refused "F03e http URL in pins.tsv refused" "$FX_HTTP/fetch-pinned.sh" "https://" good "$BAD_DIR/x.bin"

FX_UPPER="$(make_pins_fixture upper)"
PINS_UPPER="$FX_UPPER/pins.tsv"
printf 'name\thost\tkind\tsource\tpin\ngood\t%s\tarchive\thttps://127.0.0.1:%s/good.bin\t%s\n' "$HOST_KEY" "$PORT" "$(printf '%s' "$GOOD_SHA" | tr 'a-f' 'A-F')" > "$PINS_UPPER"
expect_fetch_refused "F03f uppercase SHA256 in pins.tsv refused" "$FX_UPPER/fetch-pinned.sh" "64 lowercase hex" good "$BAD_DIR/x.bin"

FX_DUP="$(make_pins_fixture dup)"
PINS_DUP="$FX_DUP/pins.tsv"
printf 'name\thost\tkind\tsource\tpin\ngood\t%s\tarchive\thttps://127.0.0.1:%s/good.bin\t%s\ngood\t%s\tarchive\thttps://127.0.0.1:%s/good.bin\t%s\n' \
  "$HOST_KEY" "$PORT" "$GOOD_SHA" "$HOST_KEY" "$PORT" "$GOOD_SHA" > "$PINS_DUP"
expect_fetch_refused "F03g duplicate (name, host) row in pins.tsv refused" "$FX_DUP/fetch-pinned.sh" "duplicate (name, host)" good "$BAD_DIR/x.bin"

FX_DUP2="$(make_pins_fixture dup-two-files)"
printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\tDarwin-arm64\tarchive\thttps://127.0.0.1:%s/good.bin\t%s\n' "$PORT" "$GOOD_SHA" > "$FX_DUP2/pins.tsv"
expect_fetch_refused "F03g2 (name, host) row in both pins.tsv and metal_toolchain.tsv refused" "$FX_DUP2/fetch-pinned.sh" "duplicate (name, host)" --list

ln -s "$TMP/target" "$BAD_DIR/link.bin"
expect_fetch_refused "F03h symlink output path refused" "$TEST_FETCH" "invalid output path" good "$BAD_DIR/link.bin"

mkfifo "$BAD_DIR/fifo.bin"
expect_fetch_refused "F03i FIFO non-regular output path refused" "$TEST_FETCH" "invalid output path" good "$BAD_DIR/fifo.bin"

FX_DOUBLE_CR="$(make_pins_fixture double-cr)"
PINS_DOUBLE_CR="$FX_DOUBLE_CR/pins.tsv"
printf 'name\thost\tkind\tsource\tpin\ngood\t%s\tarchive\thttps://127.0.0.1:%s/good.bin\t%s\r\r\n' "$HOST_KEY" "$PORT" "$GOOD_SHA" > "$PINS_DOUBLE_CR"
expect_fetch_refused "F03k double-CR (\\r\\r\\n) pins row refused by fetch-pinned.sh" "$FX_DOUBLE_CR/fetch-pinned.sh" "64 lowercase hex" --list

FX_EMPTY="$(make_pins_fixture empty)"
PINS_EMPTY="$FX_EMPTY/pins.tsv"
printf 'name\thost\tkind\tsource\tpin\n' > "$PINS_EMPTY"
expect_fetch_refused "F03l header-only pins.tsv refused by fetch-pinned.sh --list" "$FX_EMPTY/fetch-pinned.sh" "missing header or rows" --list

list_out="$(bash "$TEST_FETCH" --list)"
if grep -Fqx "$(printf 'good\t%s\tarchive' "$HOST_KEY")" <<< "$list_out" \
   && grep -Fqx "$(printf 'otherhost\tOtherOS-unknown\tarchive')" <<< "$list_out"; then
  pass "F03m fetch-pinned.sh --list prints validated name<TAB>host<TAB>kind rows"
else
  fail "F03m fetch-pinned.sh --list prints validated name<TAB>host<TAB>kind rows" "out=$list_out"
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
  PATH="$sbin:$PATH" \
    python3 -c 'import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); signal.signal(signal.SIGHUP, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' \
    bash "$TEST_FETCH" good "$sdir/existing.bin" >"$TMP/tsig-${sig}.log" 2>&1 &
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
if RUNNER_TOOL_CACHE="$CACHE_HIT_ROOT" PATH="$NO_CURL_BIN:$PATH" \
   bash "$TEST_FETCH" good "$OUT_DIR/cache-hit.bin" >"$TMP/t6a.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/cache-hit.bin" \
   && [ ! -e "$NO_CURL_SENTINEL" ]; then
  pass "F06a verified cache hit serves OUT with zero curl calls"
else
  fail "F06a verified cache hit serves OUT with zero curl calls" "log=$(cat "$TMP/t6a.log" 2>/dev/null)"
fi

CACHE_MH_ROOT="$TMP/cache-miss-hit"
before_good="$(python3 -c "import json; print(json.load(open('$COUNT_FILE'))['/good.bin'])")"
if RUNNER_TOOL_CACHE="$CACHE_MH_ROOT" CURL_CA_BUNDLE="$TMP/cert.pem" \
   bash "$TEST_FETCH" good "$OUT_DIR/miss-1.bin" >"$TMP/t6b1.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/miss-1.bin" \
   && cmp -s "$PAYLOAD" "$CACHE_MH_ROOT/qs-pinned/$GOOD_SHA/good.bin" \
   && python3 -c "import json; assert json.load(open('$COUNT_FILE'))['/good.bin'] == $before_good + 1" \
   && RUNNER_TOOL_CACHE="$CACHE_MH_ROOT" PATH="$NO_CURL_BIN:$PATH" \
      bash "$TEST_FETCH" good "$OUT_DIR/hit-2.bin" >"$TMP/t6b2.log" 2>&1 \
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
rc_corrupt=0
RUNNER_TOOL_CACHE="$CACHE_CORRUPT_ROOT" CURL_CA_BUNDLE="$TMP/cert.pem" \
  bash "$TEST_FETCH" good "$OUT_DIR/corrupt-refused.bin" >"$TMP/t6c1.log" 2>&1 || rc_corrupt=$?
if [ "$rc_corrupt" -ne 0 ] \
   && grep -Fq "corrupt cache entry" "$TMP/t6c1.log" \
   && grep -Fq "refusing to use cached file" "$TMP/t6c1.log" \
   && grep -Fq "Recovery: remove" "$TMP/t6c1.log" \
   && grep -Fq "gh cache delete qs-pinned-good-${GOOD_SHA}" "$TMP/t6c1.log" \
   && [ ! -e "$OUT_DIR/corrupt-refused.bin" ] \
   && python3 -c "import json; assert json.load(open('$COUNT_FILE'))['/good.bin'] == $before_corrupt"; then
  pass "F06c corrupt cache entry fails closed with recovery hint without downloading or writing OUT"
else
  fail "F06c corrupt cache entry fails closed with recovery hint without downloading or writing OUT" \
       "rc=$rc_corrupt log=$(cat "$TMP/t6c1.log" 2>/dev/null)"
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
RUNNER_TOOL_CACHE="$CACHE_PARTIAL_ROOT" PATH="$PARTIAL_CURL_BIN:$PATH" \
  bash "$TEST_FETCH" good "$OUT_DIR/partial-fail.bin" >"$TMP/t6d1.log" 2>&1 || rc_part=$?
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
RUNNER_TOOL_CACHE="$CACHE_BADSHA_ROOT" CURL_CA_BUNDLE="$TMP/cert.pem" \
  bash "$TEST_FETCH" badsha "$OUT_DIR/badsha-cache.bin" >"$TMP/t6d2.log" 2>&1 || rc_bsha=$?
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
rc_sym=0
RUNNER_TOOL_CACHE="$CACHE_SYM_ROOT" PATH="$NO_CURL_BIN:$PATH" \
  bash "$TEST_FETCH" good "$OUT_DIR/sym-cache.bin" >"$TMP/t6e.log" 2>&1 || rc_sym=$?

CACHE_SYM_GOOD_ROOT="$TMP/cache-sym-good"
mkdir -p "$CACHE_SYM_GOOD_ROOT/qs-pinned/$GOOD_SHA"
cp "$PAYLOAD" "$TMP/cache-outside-good.bin"
ln -s "$TMP/cache-outside-good.bin" "$CACHE_SYM_GOOD_ROOT/qs-pinned/$GOOD_SHA/good.bin"
rc_sym_good=0
RUNNER_TOOL_CACHE="$CACHE_SYM_GOOD_ROOT" PATH="$NO_CURL_BIN:$PATH" \
  bash "$TEST_FETCH" good "$OUT_DIR/sym-good-cache.bin" >"$TMP/t6e-good.log" 2>&1 || rc_sym_good=$?

if [ "$rc_sym" -ne 0 ] \
   && grep -Fq "symlink, directory, or non-regular file" "$TMP/t6e.log" \
   && [ ! -e "$OUT_DIR/sym-cache.bin" ] \
   && [ "$(cat "$TMP/cache-outside.txt")" = "OUTSIDE-KEEP" ] \
   && [ "$rc_sym_good" -ne 0 ] \
   && grep -Fq "symlink, directory, or non-regular file" "$TMP/t6e-good.log" \
   && [ ! -e "$OUT_DIR/sym-good-cache.bin" ] \
   && cmp -s "$PAYLOAD" "$TMP/cache-outside-good.bin" \
   && [ ! -e "$NO_CURL_SENTINEL" ]; then
  pass "F06e symlink cache entry (wrong-hash and correct-hash) fails closed with symlink message without touching target or downloading"
else
  fail "F06e symlink cache entry fails closed without touching target or downloading" \
       "rc=$rc_sym rc_good=$rc_sym_good log=$(cat "$TMP/t6e.log" 2>/dev/null) log_good=$(cat "$TMP/t6e-good.log" 2>/dev/null)"
fi

# F06g: --cache-dir and fail-closed refusal of a corrupted cached stock MLX wheel (mlx-metal).
rc_cd_unset=0
env -u RUNNER_TOOL_CACHE bash "$TEST_FETCH" --cache-dir good >"$TMP/t6g-unset.log" 2>&1 || rc_cd_unset=$?
rc_cd_rel=0
RUNNER_TOOL_CACHE="rel/path" bash "$TEST_FETCH" --cache-dir good >"$TMP/t6g-rel.log" 2>&1 || rc_cd_rel=$?
rc_cd_root=0
RUNNER_TOOL_CACHE="/" bash "$TEST_FETCH" --cache-dir good >"$TMP/t6g-root.log" 2>&1 || rc_cd_root=$?
cd_good="$(RUNNER_TOOL_CACHE="$TMP/cd-root///" bash "$TEST_FETCH" --cache-dir good)"
cd_other="$(RUNNER_TOOL_CACHE="$TMP/cd-root///" bash "$TEST_FETCH" --cache-dir badsha)"
if [ "$rc_cd_unset" -ne 0 ] && [ "$rc_cd_rel" -ne 0 ] && [ "$rc_cd_root" -ne 0 ] \
   && [ "$cd_good" = "$TMP/cd-root/qs-pinned/$GOOD_SHA" ] \
   && [ "$cd_other" = "$TMP/cd-root/qs-pinned/$BAD_SHA" ] \
   && [ "$cd_good" != "$cd_other" ]; then
  pass "F06g1 --cache-dir returns canonical qs-pinned/<sha256>, changes with pin, and refuses unset/relative/root RUNNER_TOOL_CACHE"
else
  fail "F06g1 --cache-dir validation" "unset=$rc_cd_unset rel=$rc_cd_rel root=$rc_cd_root got=$cd_good other=$cd_other"
fi

# F06g3: cache hit against an unreachable URL serves verified cached wheel with zero network traffic.
FX_UNREACH="$(make_pins_fixture unreach)"
printf 'name\thost\tkind\tsource\tpin\nmlx-metal\t%s\tarchive\thttps://127.0.0.1:1/mlx_metal-0.33.0-py3-none-macosx_26_0_arm64.whl\t%s\n' \
  "$HOST_KEY" "$GOOD_SHA" > "$FX_UNREACH/pins.tsv"
UNREACH_CACHE="$TMP/unreach-cache"
unreach_cd="$(RUNNER_TOOL_CACHE="$UNREACH_CACHE" bash "$FX_UNREACH/fetch-pinned.sh" --cache-dir mlx-metal)"
mkdir -p "$unreach_cd"
cp "$PAYLOAD" "$unreach_cd/mlx_metal-0.33.0-py3-none-macosx_26_0_arm64.whl"
if RUNNER_TOOL_CACHE="$UNREACH_CACHE" bash "$FX_UNREACH/fetch-pinned.sh" mlx-metal "$OUT_DIR/unreach-hit.whl" >"$TMP/t6g3.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/unreach-hit.whl"; then
  pass "F06g3 cache hit serves verified wheel with unreachable URL (zero network request)"
else
  fail "F06g3 cache hit with unreachable URL" "log=$(cat "$TMP/t6g3.log" 2>/dev/null)"
fi

# F06h: --offline no-network mode and --host target-host archive lookup.
OFFLINE_MISS_CACHE="$TMP/offline-miss-cache"
rc_om=0
RUNNER_TOOL_CACHE="$OFFLINE_MISS_CACHE" PATH="$NO_CURL_BIN:$PATH" \
  bash "$TEST_FETCH" --offline good "$OUT_DIR/offline-miss.bin" >"$TMP/t6h1.log" 2>&1 || rc_om=$?
if [ "$rc_om" -ne 0 ] \
   && grep -Fq "offline cache miss" "$TMP/t6h1.log" \
   && [ ! -e "$OUT_DIR/offline-miss.bin" ] \
   && [ ! -e "$OFFLINE_MISS_CACHE" ] \
   && [ ! -e "$NO_CURL_SENTINEL" ]; then
  pass "F06h1 --offline on cache miss fails closed without curl, output, or creating cache dir"
else
  fail "F06h1 --offline on cache miss" "rc=$rc_om log=$(cat "$TMP/t6h1.log" 2>/dev/null)"
fi

OFFLINE_CORRUPT_CACHE="$TMP/offline-corrupt-cache"
mkdir -p "$OFFLINE_CORRUPT_CACHE/qs-pinned/$GOOD_SHA"
printf 'corrupt-offline-bytes\n' > "$OFFLINE_CORRUPT_CACHE/qs-pinned/$GOOD_SHA/good.bin"
rc_oc=0
RUNNER_TOOL_CACHE="$OFFLINE_CORRUPT_CACHE" PATH="$NO_CURL_BIN:$PATH" \
  bash "$TEST_FETCH" --offline good "$OUT_DIR/offline-corrupt.bin" >"$TMP/t6h2a.log" 2>&1 || rc_oc=$?
OFFLINE_SYM_CACHE="$TMP/offline-sym-cache"
mkdir -p "$OFFLINE_SYM_CACHE/qs-pinned/$GOOD_SHA"
ln -s "$PAYLOAD" "$OFFLINE_SYM_CACHE/qs-pinned/$GOOD_SHA/good.bin"
rc_os=0
RUNNER_TOOL_CACHE="$OFFLINE_SYM_CACHE" PATH="$NO_CURL_BIN:$PATH" \
  bash "$TEST_FETCH" --offline good "$OUT_DIR/offline-sym.bin" >"$TMP/t6h2b.log" 2>&1 || rc_os=$?
if [ "$rc_oc" -ne 0 ] \
   && grep -Fq "corrupt cache entry" "$TMP/t6h2a.log" \
   && grep -Fq "gh cache delete qs-pinned-good-${GOOD_SHA}" "$TMP/t6h2a.log" \
   && [ ! -e "$OUT_DIR/offline-corrupt.bin" ] \
   && [ "$rc_os" -ne 0 ] \
   && grep -Fq "symlink, directory, or non-regular file" "$TMP/t6h2b.log" \
   && [ ! -e "$OUT_DIR/offline-sym.bin" ] \
   && [ ! -e "$NO_CURL_SENTINEL" ]; then
  pass "F06h2 --offline on corrupt or symlink cache entry fails closed with recovery hint and zero curl"
else
  fail "F06h2 --offline on corrupt cache entry" "rc_oc=$rc_oc rc_os=$rc_os log1=$(cat "$TMP/t6h2a.log" 2>/dev/null) log2=$(cat "$TMP/t6h2b.log" 2>/dev/null)"
fi

if RUNNER_TOOL_CACHE="$UNREACH_CACHE" PATH="$NO_CURL_BIN:$PATH" \
   bash "$FX_UNREACH/fetch-pinned.sh" --offline mlx-metal "$OUT_DIR/offline-hit.whl" >"$TMP/t6h3.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/offline-hit.whl" \
   && [ ! -e "$NO_CURL_SENTINEL" ]; then
  pass "F06h3 --offline on verified cached entry passes with unreachable URL and zero curl"
else
  fail "F06h3 --offline on verified cached entry" "log=$(cat "$TMP/t6h3.log" 2>/dev/null)"
fi

rc_ou=0
env -u RUNNER_TOOL_CACHE PATH="$NO_CURL_BIN:$PATH" \
  bash "$TEST_FETCH" --offline good "$OUT_DIR/offline-unset.bin" >"$TMP/t6h4.log" 2>&1 || rc_ou=$?
if [ "$rc_ou" -ne 0 ] \
   && grep -Fq "RUNNER_TOOL_CACHE" "$TMP/t6h4.log" \
   && [ ! -e "$OUT_DIR/offline-unset.bin" ] \
   && [ ! -e "$NO_CURL_SENTINEL" ]; then
  pass "F06h4 --offline with unset RUNNER_TOOL_CACHE fails closed without curl"
else
  fail "F06h4 --offline with unset RUNNER_TOOL_CACHE" "rc=$rc_ou log=$(cat "$TMP/t6h4.log" 2>/dev/null)"
fi

HOST_CACHE="$TMP/host-override-cache"
h_sha="$(bash "$TEST_FETCH" --host OtherOS-unknown --sha256 otherhost 2>/dev/null || true)"
h_cd="$(RUNNER_TOOL_CACHE="$HOST_CACHE" bash "$TEST_FETCH" --host OtherOS-unknown --cache-dir otherhost 2>/dev/null || true)"
if [ "$h_sha" = "$GOOD_SHA" ] \
   && [ "$h_cd" = "$HOST_CACHE/qs-pinned/$GOOD_SHA" ] \
   && RUNNER_TOOL_CACHE="$HOST_CACHE" CURL_CA_BUNDLE="$TMP/cert.pem" \
      bash "$TEST_FETCH" --host OtherOS-unknown otherhost "$OUT_DIR/otherhost.bin" >"$TMP/t6h5a.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/otherhost.bin" \
   && RUNNER_TOOL_CACHE="$HOST_CACHE" PATH="$NO_CURL_BIN:$PATH" \
      bash "$TEST_FETCH" --host OtherOS-unknown --offline otherhost "$OUT_DIR/otherhost-off.bin" >"$TMP/t6h5b.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/otherhost-off.bin" \
   && [ ! -e "$NO_CURL_SENTINEL" ]; then
  pass "F06h5 --host resolves cross-host archive pin for --sha256, --cache-dir, fetch, and --offline"
else
  fail "F06h5 --host cross-host archive pin" "sha=$h_sha cd=$h_cd log1=$(cat "$TMP/t6h5a.log" 2>/dev/null) log2=$(cat "$TMP/t6h5b.log" 2>/dev/null)"
fi

expect_fetch_refused "F06h6 --host any refused" "$TEST_FETCH" "invalid --host" --host any --sha256 good
expect_fetch_refused "F06h7 --host combined with --verify refused" "$FETCH" "only supported for archive" --host Darwin-arm64 --verify metal-toolchain
expect_fetch_refused "F06h8 --offline combined with --sha256 refused" "$TEST_FETCH" "cannot be combined" --offline --sha256 good

# F06i: scripts/abi/oracle.sh must pass --offline to fetch-pinned.sh when CI is set, and normal fetch locally.
ORACLE_FX="$TMP/oracle-fx"
mkdir -p "$ORACLE_FX/scripts/abi" "$ORACLE_FX/scripts/ci" "$ORACLE_FX/headers"
cp "$ROOT/scripts/abi/oracle.sh" "$ORACLE_FX/scripts/abi/oracle.sh"
cp "$ROOT/scripts/abi/oracle-profiles.tsv" "$ORACLE_FX/scripts/abi/oracle-profiles.tsv"
cp -R "$ROOT/scripts/abi/mlx-c-patches" "$ORACLE_FX/scripts/abi/mlx-c-patches"
cp "$ROOT/scripts/check-mlx-abi.sh" "$ORACLE_FX/scripts/check-mlx-abi.sh"
ORACLE_LOG="$TMP/oracle-fetch.log"
cat > "$ORACLE_FX/scripts/ci/fetch-pinned.sh" <<SH
#!/usr/bin/env bash
printf '%s\n' "\$*" >> "$ORACLE_LOG"
if [ "\$1" = "--sha256" ]; then
  printf '%s\n' "$GOOD_SHA"
  exit 0
fi
exit 42
SH
ORACLE_GIT_BIN="$TMP/oracle-git-bin"
mkdir -p "$ORACLE_GIT_BIN"
cat > "$ORACLE_GIT_BIN/git" <<'SH'
#!/bin/sh
if [ "$3" = "rev-parse" ] && [ "$4" = "HEAD" ]; then
  echo "3a6834635226a4c3d72135ade8a5cbc8fd2cfd76"
  exit 0
fi
if [ "$3" = "status" ] && [ "$4" = "--porcelain" ]; then
  exit 0
fi
exit 1
SH
chmod 755 "$ORACLE_FX/scripts/ci/fetch-pinned.sh" "$ORACLE_GIT_BIN/git"
: > "$ORACLE_LOG"
rc_oci=0
CI=true PATH="$ORACLE_GIT_BIN:$PATH" bash "$ORACLE_FX/scripts/abi/oracle.sh" "$ORACLE_FX/headers" "$TMP/oracle-stage-ci" >"$TMP/t6i-ci.log" 2>&1 || rc_oci=$?
ci_fetch_line="$(tail -n 1 "$ORACLE_LOG")"
: > "$ORACLE_LOG"
rc_oloc=0
env -u CI PATH="$ORACLE_GIT_BIN:$PATH" bash "$ORACLE_FX/scripts/abi/oracle.sh" "$ORACLE_FX/headers" "$TMP/oracle-stage-loc" >"$TMP/t6i-loc.log" 2>&1 || rc_oloc=$?
loc_fetch_line="$(tail -n 1 "$ORACLE_LOG")"
if [ "$rc_oci" -eq 42 ] && [[ "$ci_fetch_line" == "--offline mlx-metal "* ]] \
   && [ "$rc_oloc" -eq 42 ] && [[ "$loc_fetch_line" == "mlx-metal "* ]]; then
  pass "F06i oracle.sh uses fetch-pinned.sh --offline in CI and normal fetch locally"
else
  fail "F06i oracle.sh offline mode in CI" "rc_ci=$rc_oci ci_line=$ci_fetch_line rc_loc=$rc_oloc loc_line=$loc_fetch_line"
fi

if [ "$HOST_KEY" = "Darwin-arm64" ]; then
  mlx_sha="$(bash "$FETCH" --sha256 mlx-metal)"
  MLX_CACHE_ROOT="$TMP/mlx-wheel-cache"
  mlx_cache_dir="$(RUNNER_TOOL_CACHE="$MLX_CACHE_ROOT" bash "$FETCH" --cache-dir mlx-metal)"
  mlx_whl_name="mlx_metal-0.33.0-py3-none-macosx_26_0_arm64.whl"
  mkdir -p "$mlx_cache_dir"
  printf 'corrupted-mlx-wheel-bytes\n' > "$mlx_cache_dir/$mlx_whl_name"
  rc_mlx_bad=0
  RUNNER_TOOL_CACHE="$MLX_CACHE_ROOT" PATH="$NO_CURL_BIN:$PATH" \
    bash "$FETCH" mlx-metal "$OUT_DIR/corrupt-mlx.whl" >"$TMP/t6g-mlx.log" 2>&1 || rc_mlx_bad=$?
  rc_cd_metal=0
  RUNNER_TOOL_CACHE="$MLX_CACHE_ROOT" bash "$FETCH" --cache-dir metal-toolchain >"$TMP/t6g-mt.log" 2>&1 || rc_cd_metal=$?
  if [ "$mlx_cache_dir" = "$MLX_CACHE_ROOT/qs-pinned/$mlx_sha" ] \
     && [ "$rc_mlx_bad" -ne 0 ] \
     && grep -Fq "corrupt cache entry for mlx-metal" "$TMP/t6g-mlx.log" \
     && grep -Fq "$mlx_sha" "$TMP/t6g-mlx.log" \
     && [ ! -e "$OUT_DIR/corrupt-mlx.whl" ] \
     && [ ! -e "$NO_CURL_SENTINEL" ] \
     && [ "$rc_cd_metal" -ne 0 ]; then
    pass "F06g2 corrupted cached mlx-metal wheel fails closed without network and --cache-dir rejects toolchain pins"
  else
    fail "F06g2 corrupted cached mlx-metal wheel" "dir=$mlx_cache_dir rc_bad=$rc_mlx_bad rc_mt=$rc_cd_metal log=$(cat "$TMP/t6g-mlx.log" 2>/dev/null)"
  fi
fi

CWD_UNSET="$TMP/cwd-unset"
mkdir -p "$CWD_UNSET"
if (cd "$CWD_UNSET" && env -u RUNNER_TOOL_CACHE CURL_CA_BUNDLE="$TMP/cert.pem" \
      bash "$TEST_FETCH" good "$OUT_DIR/unset-cache.bin" >"$TMP/t6f1.log" 2>&1) \
   && cmp -s "$PAYLOAD" "$OUT_DIR/unset-cache.bin" \
   && [ -z "$(ls -A "$CWD_UNSET")" ]; then
  pass "F06f1 unset RUNNER_TOOL_CACHE disables cache without writing under cwd"
else
  fail "F06f1 unset RUNNER_TOOL_CACHE disables cache without writing under cwd" "cwd=$(ls -A "$CWD_UNSET") log=$(cat "$TMP/t6f1.log" 2>/dev/null)"
fi

CWD_EMPTY="$TMP/cwd-empty"
mkdir -p "$CWD_EMPTY"
if (cd "$CWD_EMPTY" && RUNNER_TOOL_CACHE="" CURL_CA_BUNDLE="$TMP/cert.pem" \
      bash "$TEST_FETCH" good "$OUT_DIR/empty-cache.bin" >"$TMP/t6f2.log" 2>&1) \
   && cmp -s "$PAYLOAD" "$OUT_DIR/empty-cache.bin" \
   && [ -z "$(ls -A "$CWD_EMPTY")" ]; then
  pass "F06f2 empty RUNNER_TOOL_CACHE disables cache without writing under cwd"
else
  fail "F06f2 empty RUNNER_TOOL_CACHE disables cache without writing under cwd" "cwd=$(ls -A "$CWD_EMPTY") log=$(cat "$TMP/t6f2.log" 2>/dev/null)"
fi

CWD_REL="$TMP/cwd-rel"
mkdir -p "$CWD_REL"
if (cd "$CWD_REL" && RUNNER_TOOL_CACHE="rel/cache" CURL_CA_BUNDLE="$TMP/cert.pem" \
      bash "$TEST_FETCH" good "$OUT_DIR/rel-cache-1.bin" >"$TMP/t6f3a.log" 2>&1) \
   && grep -Fq "ignoring invalid RUNNER_TOOL_CACHE" "$TMP/t6f3a.log" \
   && cmp -s "$PAYLOAD" "$OUT_DIR/rel-cache-1.bin" \
   && (cd "$CWD_REL" && RUNNER_TOOL_CACHE="." CURL_CA_BUNDLE="$TMP/cert.pem" \
      bash "$TEST_FETCH" good "$OUT_DIR/rel-cache-2.bin" >"$TMP/t6f3b.log" 2>&1) \
   && grep -Fq "ignoring invalid RUNNER_TOOL_CACHE" "$TMP/t6f3b.log" \
   && cmp -s "$PAYLOAD" "$OUT_DIR/rel-cache-2.bin" \
   && [ -z "$(ls -A "$CWD_REL")" ]; then
  pass "F06f3 relative RUNNER_TOOL_CACHE (rel/cache and .) ignored with message and zero cwd writes"
else
  fail "F06f3 relative RUNNER_TOOL_CACHE ignored" "cwd=$(ls -A "$CWD_REL") log1=$(cat "$TMP/t6f3a.log" 2>/dev/null) log2=$(cat "$TMP/t6f3b.log" 2>/dev/null)"
fi

CWD_ROOT="$TMP/cwd-root"
mkdir -p "$CWD_ROOT"
if (cd "$CWD_ROOT" && RUNNER_TOOL_CACHE="/" CURL_CA_BUNDLE="$TMP/cert.pem" \
      bash "$TEST_FETCH" good "$OUT_DIR/root-cache-1.bin" >"$TMP/t6f4a.log" 2>&1) \
   && grep -Fq "ignoring invalid RUNNER_TOOL_CACHE" "$TMP/t6f4a.log" \
   && cmp -s "$PAYLOAD" "$OUT_DIR/root-cache-1.bin" \
   && (cd "$CWD_ROOT" && RUNNER_TOOL_CACHE="///" CURL_CA_BUNDLE="$TMP/cert.pem" \
      bash "$TEST_FETCH" good "$OUT_DIR/root-cache-2.bin" >"$TMP/t6f4b.log" 2>&1) \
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
"on": push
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
  if [ "$r" -ne 0 ] && grep -Fq -- "$needle" <<< "$out"; then
    pass "$label"
  else
    fail "$label" "rc=$r expected '$needle' got: $out"
  fi
}

check_wf_pass() {
  local label="$1" dir="$2"
  local pins="${3:-}"
  local r=0 out=""
  if [ -n "$pins" ]; then
    out="$(ruby "$CHECKER" "$dir" "$pins" 2>&1)" || r=$?
  else
    out="$(ruby "$CHECKER" "$dir" 2>&1)" || r=$?
  fi
  if [ "$r" -eq 0 ]; then
    pass "$label"
  else
    fail "$label" "$out"
  fi
}

# shellcheck disable=SC2016
d_good_linux="$(wf_case fetch-ok-linux '          bash scripts/ci/fetch-pinned.sh zig zig.tar.xz
          SHA=$(bash scripts/ci/fetch-pinned.sh --sha256 zig)' ubuntu-24.04)"
check_wf_pass "F04a fetch-pinned.sh with Linux pin on ubuntu-24.04 passes" "$d_good_linux"

# shellcheck disable=SC2016
d_good_macos="$(wf_case fetch-ok-macos '          bash scripts/ci/fetch-pinned.sh zig zig.tar.xz
          SHA=$(bash scripts/ci/fetch-pinned.sh --sha256 zig)
          CACHE_DIR=$(bash scripts/ci/fetch-pinned.sh --cache-dir mlx-metal)' macos-15)"
check_wf_pass "F04b fetch-pinned.sh with macOS pin and --cache-dir on macos-15 passes" "$d_good_macos"

d_bad_cd="$(wf_case fetch-bad-cache-dir '          bash scripts/ci/fetch-pinned.sh --cache-dir metal-toolchain' macos-15)"
check_wf_fail "F04b2 fetch-pinned.sh --cache-dir on xcode-metal-toolchain refused" "$d_bad_cd" 'expected "archive"'

FX_DARWIN_ONLY="$(make_pins_fixture darwin-only-archive)"
printf 'name\thost\tkind\tsource\tpin\ndarwin-tool\tDarwin-arm64\tarchive\thttps://example.com/darwin-tool.tar.xz\t%s\n' "$GOOD_SHA" > "$FX_DARWIN_ONLY/pins.tsv"
d_host_mismatch="$(wf_case fetch-host-mismatch '          bash scripts/ci/fetch-pinned.sh darwin-tool tool.tar.xz' ubuntu-24.04)"
check_wf_fail "F04c Darwin-only pin on ubuntu-24.04 refused by workflow checker" "$d_host_mismatch" 'has no pins.tsv entry for host "Linux-x86_64"' "$FX_DARWIN_ONLY/pins.tsv"

d_url="$(wf_case fetch-inline-url "          bash scripts/ci/fetch-pinned.sh \"https://example.com/a.tar.xz\" \"$GOOD_SHA\" a.tar.xz")"
check_wf_fail "F04d fetch-pinned.sh inline URL refused" "$d_url" "not an inline URL"

d_sha="$(wf_case fetch-inline-sha "          bash scripts/ci/fetch-pinned.sh zig \"$GOOD_SHA\"")"
check_wf_fail "F04e fetch-pinned.sh inline SHA256 refused" "$d_sha" "not an inline SHA256"

d_unk="$(wf_case fetch-unknown '          bash scripts/ci/fetch-pinned.sh nonexistent a.tar.xz')"
check_wf_fail "F04f fetch-pinned.sh unknown pin name refused" "$d_unk" "is not in scripts/ci/pins.tsv"

# shellcheck disable=SC2016
d_var="$(wf_case fetch-var-name '          bash scripts/ci/fetch-pinned.sh "$TOOL" a.tar.xz')"
check_wf_fail "F04g fetch-pinned.sh variable pin name refused" "$d_var" "must be a literal pin"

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
if [ "$unreadable_rc" -ne 0 ] && grep -Fq "FAIL:" <<< "$unreadable_out" && ! grep -Fq "from " <<< "$unreadable_out"; then
  pass "F04j unreadable workflow prints FAIL without Ruby traceback"
else
  fail "F04j unreadable workflow prints FAIL without Ruby traceback" "rc=$unreadable_rc out=$unreadable_out"
fi

d_darwin_macos="$(wf_case fetch-darwin-macos '          bash scripts/ci/fetch-pinned.sh darwin-tool tool.tar.xz' macos-15)"
check_wf_pass "F04l1 Darwin-only archive pin passes on macos-15" "$d_darwin_macos" "$FX_DARWIN_ONLY/pins.tsv"
d_darwin_linux="$(wf_case fetch-darwin-linux '          bash scripts/ci/fetch-pinned.sh darwin-tool tool.tar.xz' ubuntu-24.04)"
check_wf_fail "F04l2 Darwin-only archive pin refused on ubuntu-24.04" "$d_darwin_linux" 'has no pins.tsv entry for host "Linux-x86_64"' "$FX_DARWIN_ONLY/pins.tsv"

# F04n: workflow checker argument validation for --host and --offline.
# shellcheck disable=SC2016
d_seed_ok="$(wf_case seed-mlx-ok '          SHA=$(bash scripts/ci/fetch-pinned.sh --host Darwin-arm64 --sha256 mlx-metal)
          CACHE_DIR=$(bash scripts/ci/fetch-pinned.sh --host Darwin-arm64 --cache-dir mlx-metal)
          bash scripts/ci/fetch-pinned.sh --host Darwin-arm64 mlx-metal "$RUNNER_TEMP/mlx_metal.whl"' ubuntu-24.04)"
check_wf_pass "F04n1 --host Darwin-arm64 mlx-metal calls pass on ubuntu-24.04" "$d_seed_ok"

# shellcheck disable=SC2016
d_mac_off="$(wf_case macos-mlx-offline '          bash scripts/ci/fetch-pinned.sh --offline mlx-metal "$RUNNER_TEMP/mlx_metal.whl"' macos-15)"
check_wf_pass "F04n2 --offline mlx-metal verify passes on macos-15" "$d_mac_off"

d_bad_host_ver="$(wf_case bad-host-verify '          bash scripts/ci/fetch-pinned.sh --host Darwin-arm64 --verify metal-toolchain' ubuntu-24.04)"
check_wf_fail "F04n3 --host with --verify refused by workflow checker" "$d_bad_host_ver" 'only supported for archive'

d_bad_off_sha="$(wf_case bad-offline-sha '          bash scripts/ci/fetch-pinned.sh --offline --sha256 mlx-metal' macos-15)"
check_wf_fail "F04n4 --offline with --sha256 refused by workflow checker" "$d_bad_off_sha" 'cannot be combined'

# --- Metal toolchain pin tests (xcode-metal-toolchain) ---
FX_BAD_KIND="$(make_pins_fixture bad-kind)"
printf 'name\thost\tkind\tsource\tpin\nfoo\t%s\tunknown-kind\t/Applications/Xcode_26.3.app/Contents/Developer\t32023.921\n' "$HOST_KEY" > "$FX_BAD_KIND/pins.tsv"
expect_fetch_refused "F07a1 unknown pin kind refused by fetch-pinned.sh" "$FX_BAD_KIND/fetch-pinned.sh" "unknown pin kind" --list
check_wf_fail "F07a2 unknown pin kind refused by workflow checker" "$d_good_linux" "unknown pin kind" "$FX_BAD_KIND/pins.tsv"

FX_BAD_MSRC="$(make_pins_fixture bad-metal-src)"
printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t/Applications/Xcode_26.3.app/Contents/Developer#MetalToolchain\t32023.921@27.2\n' "$HOST_KEY" > "$(metal_table "$FX_BAD_MSRC")"
expect_fetch_refused "F07b1 sub-format # in xcode-metal-toolchain source refused" "$FX_BAD_MSRC/fetch-pinned.sh" "plain absolute search dir" --list

FX_BAD_MAPP="$(make_pins_fixture bad-metal-app-path)"
printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t/Applications/Xcode_27.2.app/Contents/Developer\t32023.921@27.2\n' "$HOST_KEY" > "$(metal_table "$FX_BAD_MAPP")"
expect_fetch_refused "F07b2 fixed .app bundle path in xcode-metal-toolchain source refused" "$FX_BAD_MAPP/fetch-pinned.sh" "plain absolute search dir" --list

FX_BAD_MPIN1="$(make_pins_fixture bad-metal-pin-wild)"
printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t/Applications\t32023.9xx@27.2\n' "$HOST_KEY" > "$(metal_table "$FX_BAD_MPIN1")"
expect_fetch_refused "F07c1 prefix/wildcard in xcode-metal-toolchain pin refused" "$FX_BAD_MPIN1/fetch-pinned.sh" "exact N.M@S.T pairs" --list

# Each table takes only its own kinds, so a row has one place.
FX_METAL_IN_PINS="$(make_pins_fixture metal-row-in-pins)"
printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t/Applications\t32023.921@27.2\n' "$HOST_KEY" > "$FX_METAL_IN_PINS/pins.tsv"
expect_fetch_refused "F07c2a Metal row in pins.tsv refused by fetch-pinned.sh" "$FX_METAL_IN_PINS/fetch-pinned.sh" "unknown pin kind 'xcode-metal-toolchain'" --list
check_wf_fail "F07c2b Metal row in pins.tsv refused by workflow checker" "$d_good_linux" "unknown pin kind 'xcode-metal-toolchain'" "$FX_METAL_IN_PINS/pins.tsv"
FX_CI_IN_METAL="$(make_pins_fixture ci-row-in-metal)"
printf 'name\thost\tkind\tsource\tpin\ngood\t%s\tarchive\thttps://127.0.0.1:%s/good.bin\t%s\n' "$HOST_KEY" "$PORT" "$GOOD_SHA" > "$(metal_table "$FX_CI_IN_METAL")"
expect_fetch_refused "F07c2c archive row in metal_toolchain.tsv refused" "$FX_CI_IN_METAL/fetch-pinned.sh" "unknown pin kind 'archive'" --list

FX_BAD_MPIN2="$(make_pins_fixture bad-metal-pin-dup)"
printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t/Applications\t32023.921@27.2,32023.921@27.2\n' "$HOST_KEY" > "$(metal_table "$FX_BAD_MPIN2")"
expect_fetch_refused "F07c3 duplicate pair in xcode-metal-toolchain pin refused" "$FX_BAD_MPIN2/fetch-pinned.sh" "exact N.M@S.T pairs" --list

FX_BAD_MPIN3="$(make_pins_fixture bad-metal-pin-nosdk)"
printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t/Applications\t32023.921\n' "$HOST_KEY" > "$(metal_table "$FX_BAD_MPIN3")"
expect_fetch_refused "F07c4 bare version without @SDK in xcode-metal-toolchain pin refused" "$FX_BAD_MPIN3/fetch-pinned.sh" "exact N.M@S.T pairs" --list

FX_BAD_RLABEL="$(make_pins_fixture bad-runner-label)"
printf 'name\thost\tkind\tsource\tpin\nxcode-27\tDarwin-arm64\trunner-label\tother-label\t50562768517:xcode-27-arm64/20261216.0451.1\n' > "$FX_BAD_RLABEL/pins.tsv"
expect_fetch_refused "P3b runner-label row with name != source refused by fetch-pinned.sh --list" "$FX_BAD_RLABEL/fetch-pinned.sh" "runner-label source must equal name" --list
if [ "$HOST_KEY" = "Darwin-arm64" ]; then
  expect_fetch_refused "P3c bare runner-label pin refused outside --list" "$FETCH" "only queryable via --list" xcode-27
fi

METAL_MOCK="$TMP/metal-mock"
mkdir -p "$METAL_MOCK"
cat > "$METAL_MOCK/xcrun" <<SH
#!/bin/sh
if [ "\$1" = "-sdk" ] && [ "\$2" = "macosx" ]; then
  if [ "\$3" = "--show-sdk-version" ]; then
    printf '%s\n' "\${MOCK_SDK_VER:-27.2}"
    exit 0
  fi
  if [ "\$3" = "--find" ] || [ "\$3" = "-f" ]; then
    if [ -n "\${MOCK_ABSENT:-}" ]; then exit 1; fi
    if [ "\$4" = "metal" ]; then printf '%s\n' "\${MOCK_METAL_DIR:-$METAL_MOCK}/metal"; exit 0; fi
  fi
fi
exit 1
SH
cat > "$METAL_MOCK/metal" <<'SH'
#!/bin/sh
if [ "$1" = "--version" ]; then
  v="${MOCK_METAL_VER:-32023.921}"
  echo "Apple metal version ${v} (metalfe-${v}.6)"
  if [ "${MOCK_INSTALLED_DIR:-}" != "__NONE__" ]; then
    echo "InstalledDir: ${MOCK_INSTALLED_DIR:-/mock/Metal.xctoolchain/usr/metal/current/bin}"
  fi
  exit 0
fi
exit 0
SH
cat > "$METAL_MOCK/metallib" <<'SH'
#!/bin/sh
if [ "$1" = "--version" ]; then
  if [ -n "${MOCK_METALLIB_VER:-}" ]; then
    echo "AIR-LLD ${MOCK_METALLIB_VER%.*} (metalfe-${MOCK_METALLIB_VER}) (compatible with legacy metallib linker)"
  else
    v="${MOCK_METAL_VER:-32023.921}"
    echo "AIR-LLD ${v} (metalfe-${v}.6) (compatible with legacy metallib linker)"
  fi
  exit 0
fi
exit 0
SH
for sib in metal-readobj metal-nm metal-objcopy; do
  cat > "$METAL_MOCK/$sib" <<EOF
#!/bin/sh
if [ "\$1" = "--version" ]; then
  override=""
  case "$sib" in
    metal-readobj) override="\${MOCK_READOBJ_VER:-}" ;;
    metal-nm) override="\${MOCK_NM_VER:-}" ;;
    metal-objcopy) override="\${MOCK_OBJCOPY_VER:-}" ;;
  esac
  if [ -n "\$override" ]; then
    echo "Apple LLVM version \$override"
  else
    echo "Apple LLVM version \${MOCK_METAL_VER:-32023.921}.6"
  fi
  exit 0
fi
exit 0
EOF
  chmod 755 "$METAL_MOCK/$sib"
done
chmod 755 "$METAL_MOCK/xcrun" "$METAL_MOCK/metal" "$METAL_MOCK/metallib"

if [ "$HOST_KEY" = "Darwin-arm64" ]; then
  active_dev_dir="${DEVELOPER_DIR:-$(xcode-select -p 2>/dev/null || true)}"
  v_out="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" bash "$FETCH" --verify metal-toolchain 2>"$TMP/t7d.err")"
  if [ "$v_out" = "$(printf '%s\t%s\t32023.921\t32023.921.6\t/mock/Metal.xctoolchain/usr/metal/current/bin\t%s' "$METAL_MOCK/metal" "$METAL_MOCK/metallib" "$active_dev_dir")" ]; then
    pass "F07d --verify metal-toolchain accepts admitted 32023.921 and prints 6-field TSV incl. developer_dir"
  else
    fail "F07d --verify metal-toolchain accepts admitted 32023.921" "out=$v_out err=$(cat "$TMP/t7d.err" 2>/dev/null)"
  fi

  rc7o=0
  out7o="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" MOCK_METALLIB_VER="32023.922.6" bash "$FETCH" --verify-only metal-toolchain 2>&1)" || rc7o=$?
  if [ "$rc7o" -eq 1 ] && grep -Fq "sibling metallib version" <<< "$out7o"; then
    pass "F07o --verify-only refuses metallib at mismatched version (K7, rc=1)"
  else
    fail "F07o metallib version mismatch must be refused" "rc=$rc7o out=$out7o"
  fi

  rc7e=0
  out7e="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" MOCK_METAL_VER="32023.1" bash "$FETCH" --verify metal-toolchain 2>&1)" || rc7e=$?
  if [ "$rc7e" -eq 1 ] && grep -Fq "not in admitted metal_toolchain.tsv list" <<< "$out7e"; then
    pass "F07e --verify metal-toolchain refuses unadmitted version 32023.1 (rc=1)"
  else
    fail "F07e --verify metal-toolchain refuses unadmitted version" "rc=$rc7e out=$out7e"
  fi

  rc7f1=0
  out7f1="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" MOCK_METAL_VER="32023.921" MOCK_NM_VER="32023.922.4" bash "$FETCH" --verify metal-toolchain 2>&1)" || rc7f1=$?
  rc7f2=0
  out7f2="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" MOCK_METAL_VER="32023.921" MOCK_OBJCOPY_VER="32023.921.9" bash "$FETCH" --verify metal-toolchain 2>&1)" || rc7f2=$?
  if [ "$rc7f1" -eq 1 ] && grep -Fq "does not match metal version" <<< "$out7f1" \
     && [ "$rc7f2" -eq 1 ] && grep -Fq "differs from earlier sibling version" <<< "$out7f2"; then
    pass "F07f --verify metal-toolchain refuses mixed major and patch sibling versions"
  else
    fail "F07f --verify metal-toolchain refuses mixed sibling versions" "rc1=$rc7f1 out1=$out7f1 rc2=$rc7f2 out2=$out7f2"
  fi

  METAL_MISS="$TMP/metal-miss"
  mkdir -p "$METAL_MISS"
  cp "$METAL_MOCK/metal" "$METAL_MOCK/metallib" "$METAL_MOCK/metal-readobj" "$METAL_MOCK/metal-nm" "$METAL_MISS/"
  rc7g=0
  out7g="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" MOCK_METAL_DIR="$METAL_MISS" bash "$FETCH" --verify metal-toolchain 2>&1)" || rc7g=$?
  if [ "$rc7g" -eq 1 ] && grep -Fq "missing required sibling metal-objcopy" <<< "$out7g"; then
    pass "F07g --verify metal-toolchain refuses missing sibling metal-objcopy (rc=1)"
  else
    fail "F07g --verify metal-toolchain refuses missing sibling" "rc=$rc7g out=$out7g"
  fi

  rc7h=0
  out7h="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" MOCK_ABSENT=1 bash "$FETCH" --verify metal-toolchain 2>&1)" || rc7h=$?
  if [ "$rc7h" -eq 3 ]; then
    pass "F07h --verify metal-toolchain returns exit 3 when metal is absent"
  else
    fail "F07h --verify metal-toolchain returns exit 3 when absent" "rc=$rc7h out=$out7h"
  fi

  NO_XCRUN_BIN="$TMP/no-xcrun-bin"
  mkdir -p "$NO_XCRUN_BIN"
  ln -s "$(command -v uname)" "$NO_XCRUN_BIN/uname"
  ln -s "$(command -v dirname)" "$NO_XCRUN_BIN/dirname"
  rc7h2=0
  out7h2="$(env -u CI -u DEVELOPER_DIR PATH="$NO_XCRUN_BIN" /bin/bash "$FETCH" --verify metal-toolchain 2>&1)" || rc7h2=$?
  if [ "$rc7h2" -eq 3 ] && grep -Fq "xcrun not found on PATH" <<< "$out7h2"; then
    pass "F07h2 --verify metal-toolchain returns exit 3 when xcrun is not on PATH"
  else
    fail "F07h2 --verify metal-toolchain returns exit 3 when xcrun missing" "rc=$rc7h2 out=$out7h2"
  fi

  XB_SENTINEL="$TMP/xcodebuild-called"
  make_fake_xcode() {
    local apps_dir="$1" app_name="$2" mver="$3" sver="$4"
    local dev_dir="${apps_dir}/${app_name}/Contents/Developer"
    local tdir="${dev_dir}/mock-tools"
    mkdir -p "$tdir"
    local tdir_real
    tdir_real="$(cd "$tdir" && pwd -P)"
    printf '%s\n' "$mver" > "${dev_dir}/mock_metal_ver"
    printf '%s\n' "$sver" > "${dev_dir}/mock_sdk_ver"
    cat > "${tdir}/metal" <<SH
#!/bin/sh
if [ "\$1" = "--version" ]; then
  echo "Apple metal version ${mver} (metalfe-${mver}.6)"
  echo "InstalledDir: ${tdir_real}"
  exit 0
fi
exit 0
SH
    cat > "${tdir}/metallib" <<SH
#!/bin/sh
if [ "\$1" = "--version" ]; then
  echo "AIR-LLD ${mver} (metalfe-${mver}.6) (compatible with legacy metallib linker)"
  exit 0
fi
exit 0
SH
    for sib in metal-readobj metal-nm metal-objcopy; do
      cat > "${tdir}/${sib}" <<SH
#!/bin/sh
if [ "\$1" = "--version" ]; then
  echo "Apple LLVM version ${mver}.6"
  exit 0
fi
exit 0
SH
      chmod 755 "${tdir}/${sib}"
    done
    chmod 755 "${tdir}/metal" "${tdir}/metallib"
  }

  DISC_BIN="$TMP/disc-bin"
  mkdir -p "$DISC_BIN"
  cat > "$DISC_BIN/xcrun" <<SH
#!/bin/sh
dev="\${DEVELOPER_DIR:-}"
if [ -z "\$dev" ] || [ ! -d "\$dev" ]; then exit 1; fi
if [ "\$1" = "-sdk" ] && [ "\$2" = "macosx" ]; then
  if [ "\$3" = "--show-sdk-version" ]; then
    [ -f "\$dev/mock_sdk_ver" ] || exit 1
    cat "\$dev/mock_sdk_ver"
    exit 0
  fi
  if [ "\$3" = "--find" ] || [ "\$3" = "-f" ]; then
    if [ "\$4" = "metal" ] && [ -x "\$dev/mock-tools/metal" ]; then
      printf '%s\n' "\$dev/mock-tools/metal"
      exit 0
    fi
  fi
fi
exit 1
SH
  cat > "$DISC_BIN/xcodebuild" <<SH
#!/bin/sh
touch "$XB_SENTINEL"
exit 1
SH
  chmod 755 "$DISC_BIN/xcrun" "$DISC_BIN/xcodebuild"

  P1_APPS="$TMP/p1-apps"
  mkdir -p "$P1_APPS"
  make_fake_xcode "$P1_APPS" "Xcode_16.app" "32023.864" "27.2"
  make_fake_xcode "$P1_APPS" "Xcode_X.app" "32023.921" "27.2"
  P1_X_REAL="$(cd "$P1_APPS/Xcode_X.app/Contents/Developer" && pwd -P)"
  FX_P1="$(make_pins_fixture p1-disc)"
  printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t%s\t32023.921@27.2,32023.922@27.2\n' \
    "$HOST_KEY" "$P1_APPS" > "$(metal_table "$FX_P1")"
  P1_GH_ENV="$TMP/p1-gh-env"
  : > "$P1_GH_ENV"
  rm -f "$XB_SENTINEL"
  p1_rc=0
  p1_out="$(env -u DEVELOPER_DIR CI=true GITHUB_ENV="$P1_GH_ENV" PATH="$DISC_BIN:/usr/bin:/bin" bash "$FX_P1/fetch-pinned.sh" --verify metal-toolchain 2>"$TMP/p1.err")" || p1_rc=$?
  p1_exp="$(printf '%s/mock-tools/metal\t%s/mock-tools/metallib\t32023.921\t32023.921.6\t%s/mock-tools\t%s' "$P1_X_REAL" "$P1_X_REAL" "$P1_X_REAL" "$P1_X_REAL")"
  if [ "$p1_rc" -eq 0 ] && [ "$p1_out" = "$p1_exp" ] && grep -Fqx "DEVELOPER_DIR=$P1_X_REAL" "$P1_GH_ENV" && [ ! -e "$XB_SENTINEL" ]; then
    pass "P1 discovery selects Xcode_X.app matching admitted (32023.921, 27.2) pair and exports DEVELOPER_DIR under CI=true"
  else
    fail "P1 discovery picks admitted pair" "rc=$p1_rc out=$p1_out exp=$p1_exp env=$(cat "$P1_GH_ENV") err=$(cat "$TMP/p1.err" 2>/dev/null)"
  fi

  P1B_GH_ENV="$TMP/p1b-gh-env"
  : > "$P1B_GH_ENV"
  rm -f "$XB_SENTINEL"
  p1b_rc=0
  p1b_out="$(env -u DEVELOPER_DIR CI=1 GITHUB_ENV="$P1B_GH_ENV" PATH="$DISC_BIN:/usr/bin:/bin" bash "$FX_P1/fetch-pinned.sh" --verify metal-toolchain 2>"$TMP/p1b.err")" || p1b_rc=$?
  if [ "$p1b_rc" -eq 0 ] && [ "$p1b_out" = "$p1_exp" ] && grep -Fqx "DEVELOPER_DIR=$P1_X_REAL" "$P1B_GH_ENV" && [ ! -e "$XB_SENTINEL" ]; then
    pass "P1b discovery selects admitted pair and exports DEVELOPER_DIR under CI=1"
  else
    fail "P1b discovery under CI=1" "rc=$p1b_rc out=$p1b_out exp=$p1_exp env=$(cat "$P1B_GH_ENV") err=$(cat "$TMP/p1b.err" 2>/dev/null)"
  fi

  P2_APPS="$TMP/p2-apps"
  mkdir -p "$P2_APPS"
  make_fake_xcode "$P2_APPS" "Xcode_BadComp.app" "32023.864" "27.2"
  make_fake_xcode "$P2_APPS" "Xcode_BadSdk.app" "32023.921" "26.0"
  FX_P2="$(make_pins_fixture p2-disc)"
  printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t%s\t32023.921@27.2,32023.922@27.2\n' \
    "$HOST_KEY" "$P2_APPS" > "$(metal_table "$FX_P2")"
  P2_GH_ENV="$TMP/p2-gh-env"
  : > "$P2_GH_ENV"
  rm -f "$XB_SENTINEL"
  p2_rc=0
  p2_out="$(env -u DEVELOPER_DIR CI=true GITHUB_ENV="$P2_GH_ENV" PATH="$DISC_BIN:/usr/bin:/bin" bash "$FX_P2/fetch-pinned.sh" --verify metal-toolchain 2>&1)" || p2_rc=$?
  if [ "$p2_rc" -eq 1 ] && grep -Fq "32023.864@27.2" <<< "$p2_out" && grep -Fq "32023.921@26.0" <<< "$p2_out" && [ ! -e "$XB_SENTINEL" ] && [ ! -s "$P2_GH_ENV" ]; then
    pass "P2 discovery refuses unadmitted compiler and unadmitted SDK, leaving GITHUB_ENV empty and without calling xcodebuild"
  else
    fail "P2 discovery refuses unadmitted pairs and lists all found" "rc=$p2_rc sentinel=$(test -e "$XB_SENTINEL" && echo yes || echo no) env=$(cat "$P2_GH_ENV") out=$p2_out"
  fi

  P2B_APPS="$TMP/p2b-apps"
  mkdir -p "$P2B_APPS/Xcode_AbsentBadSdk.app/Contents/Developer"
  printf '26.0\n' > "$P2B_APPS/Xcode_AbsentBadSdk.app/Contents/Developer/mock_sdk_ver"
  FX_P2B="$(make_pins_fixture p2b-disc)"
  printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t%s\t32023.921@27.2,32023.922@27.2\n' \
    "$HOST_KEY" "$P2B_APPS" > "$(metal_table "$FX_P2B")"
  P2B_GH_ENV="$TMP/p2b-gh-env"
  : > "$P2B_GH_ENV"
  rm -f "$XB_SENTINEL"
  p2b_rc=0
  p2b_out="$(env -u DEVELOPER_DIR CI=true GITHUB_ENV="$P2B_GH_ENV" PATH="$DISC_BIN:/usr/bin:/bin" bash "$FX_P2B/fetch-pinned.sh" --verify metal-toolchain 2>&1)" || p2b_rc=$?
  if [ "$p2b_rc" -eq 1 ] && grep -Fq "absent@26.0" <<< "$p2b_out" && [ ! -e "$XB_SENTINEL" ] && [ ! -s "$P2B_GH_ENV" ]; then
    pass "P2b absent Metal toolchain on unadmitted SDK 26.0 is refused without calling xcodebuild or writing GITHUB_ENV"
  else
    fail "P2b absent toolchain on unadmitted SDK must not download" "rc=$p2b_rc sentinel=$(test -e "$XB_SENTINEL" && echo yes || echo no) env=$(cat "$P2B_GH_ENV") out=$p2b_out"
  fi

  P2C_APPS="$TMP/p2c-apps"
  mkdir -p "$P2C_APPS"
  make_fake_xcode "$P2C_APPS" "Xcode_BrokenSib.app" "32023.921" "27.2"
  rm -f "$P2C_APPS/Xcode_BrokenSib.app/Contents/Developer/mock-tools/metal-objcopy"
  FX_P2C="$(make_pins_fixture p2c-disc)"
  printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t%s\t32023.921@27.2,32023.922@27.2\n' \
    "$HOST_KEY" "$P2C_APPS" > "$(metal_table "$FX_P2C")"
  P2C_GH_ENV="$TMP/p2c-gh-env"
  : > "$P2C_GH_ENV"
  p2c_rc=0
  p2c_out="$(DEVELOPER_DIR="$P2_APPS/Xcode_BadSdk.app/Contents/Developer" CI=true GITHUB_ENV="$P2C_GH_ENV" PATH="$DISC_BIN:/usr/bin:/bin" bash "$FX_P2C/fetch-pinned.sh" --verify metal-toolchain 2>&1)" || p2c_rc=$?
  if [ "$p2c_rc" -eq 1 ] && grep -Fq "missing required sibling metal-objcopy" <<< "$p2c_out" \
     && grep -Fq "exported DEVELOPER_DIR" <<< "$p2c_out" && grep -Fq "32023.921@26.0" <<< "$p2c_out" && [ ! -s "$P2C_GH_ENV" ]; then
    pass "P2c refusal preserves sibling failure reason, lists rejected exported DEVELOPER_DIR, and leaves GITHUB_ENV empty"
  else
    fail "P2c refusal diagnostics" "rc=$p2c_rc env=$(cat "$P2C_GH_ENV") out=$p2c_out"
  fi

  P3_APPS="$TMP/p3-apps"
  mkdir -p "$P3_APPS"
  make_fake_xcode "$P3_APPS" "Xcode-beta.app" "32023.921" "27.2"
  make_fake_xcode "$P3_APPS" "Xcode_27.2.app" "32023.922" "27.2"
  ln -s "$P3_APPS/Xcode_27.2.app" "$P3_APPS/Xcode-a.app"
  P3_WIN_REAL="$(cd "$P3_APPS/Xcode-beta.app/Contents/Developer" && pwd -P)"
  FX_P3="$(make_pins_fixture p3-disc)"
  printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t%s\t32023.921@27.2,32023.922@27.2\n' \
    "$HOST_KEY" "$P3_APPS" > "$(metal_table "$FX_P3")"
  P3_GH_ENV="$TMP/p3-gh-env"
  P3_VO_GH_ENV="$TMP/p3-vo-gh-env"
  : > "$P3_GH_ENV"
  : > "$P3_VO_GH_ENV"
  p3_v_out="$(env -u DEVELOPER_DIR LC_ALL=en_US.UTF-8 CI=true GITHUB_ENV="$P3_GH_ENV" PATH="$DISC_BIN:/usr/bin:/bin" bash "$FX_P3/fetch-pinned.sh" --verify metal-toolchain 2>"$TMP/p3v.err")" || true
  p3_vo_out="$(env -u DEVELOPER_DIR LC_ALL=en_US.UTF-8 CI=true GITHUB_ENV="$P3_VO_GH_ENV" PATH="$DISC_BIN:/usr/bin:/bin" bash "$FX_P3/fetch-pinned.sh" --verify-only metal-toolchain 2>"$TMP/p3vo.err")" || true
  p3_v_f6="$(printf '%s' "$p3_v_out" | awk -F'\t' '{print $6}')"
  p3_vo_f6="$(printf '%s' "$p3_vo_out" | awk -F'\t' '{print $6}')"
  if [ "$p3_v_f6" = "$P3_WIN_REAL" ] && [ "$p3_vo_f6" = "$p3_v_f6" ] && [ "$p3_vo_out" = "$p3_v_out" ] \
     && grep -Fqx "DEVELOPER_DIR=$P3_WIN_REAL" "$P3_GH_ENV" && [ ! -s "$P3_VO_GH_ENV" ]; then
    pass "P3 discovery deduplicates symlinks, sorts bytewise under LC_ALL=C, and --verify-only matches --verify without writing GITHUB_ENV"
  else
    fail "P3 discovery order and --verify-only parity" "v_f6=$p3_v_f6 vo_f6=$p3_vo_f6 want=$P3_WIN_REAL vo_env=$(cat "$P3_VO_GH_ENV") v_err=$(cat "$TMP/p3v.err" 2>/dev/null) vo_err=$(cat "$TMP/p3vo.err" 2>/dev/null)"
  fi

  # P3d (S3c): CI=true --verify-only keeps admitted DEVELOPER_DIR (Xcode_27.2.app) without writing GITHUB_ENV,
  # and falls back to discovery when DEVELOPER_DIR has unadmitted compiler OR unadmitted SDK.
  P3_ALT_REAL="$(cd "$P3_APPS/Xcode_27.2.app/Contents/Developer" && pwd -P)"
  P3D_VO_GH_ENV="$TMP/p3d-vo-gh-env"
  : > "$P3D_VO_GH_ENV"
  p3d_keep_out="$(DEVELOPER_DIR="$P3_ALT_REAL" CI=true GITHUB_ENV="$P3D_VO_GH_ENV" PATH="$DISC_BIN:/usr/bin:/bin" bash "$FX_P3/fetch-pinned.sh" --verify-only metal-toolchain 2>"$TMP/p3dk.err")" || true
  p3d_keep_f6="$(printf '%s' "$p3d_keep_out" | awk -F'\t' '{print $6}')"
  p3d_bad_comp="$P2_APPS/Xcode_BadComp.app/Contents/Developer"
  p3d_fall_out="$(DEVELOPER_DIR="$p3d_bad_comp" CI=true GITHUB_ENV="$P3D_VO_GH_ENV" PATH="$DISC_BIN:/usr/bin:/bin" bash "$FX_P3/fetch-pinned.sh" --verify-only metal-toolchain 2>"$TMP/p3df.err")" || true
  p3d_fall_f6="$(printf '%s' "$p3d_fall_out" | awk -F'\t' '{print $6}')"
  p3d_bad_sdk="$P2_APPS/Xcode_BadSdk.app/Contents/Developer"
  p3d_sdk_out="$(DEVELOPER_DIR="$p3d_bad_sdk" CI=true GITHUB_ENV="$P3D_VO_GH_ENV" PATH="$DISC_BIN:/usr/bin:/bin" bash "$FX_P3/fetch-pinned.sh" --verify-only metal-toolchain 2>"$TMP/p3ds.err")" || true
  p3d_sdk_f6="$(printf '%s' "$p3d_sdk_out" | awk -F'\t' '{print $6}')"
  if [ "$p3d_keep_f6" = "$P3_ALT_REAL" ] && [ ! -s "$P3D_VO_GH_ENV" ] && [ "$p3d_fall_f6" = "$P3_WIN_REAL" ] && [ "$p3d_sdk_f6" = "$P3_WIN_REAL" ] \
     && grep -Fq "ignoring exported DEVELOPER_DIR" "$TMP/p3ds.err"; then
    pass "P3d CI=true --verify-only keeps admitted DEVELOPER_DIR without writing GITHUB_ENV and discovers when compiler or SDK is unadmitted"
  else
    fail "P3d CI=true --verify-only DEVELOPER_DIR reuse" "keep=$p3d_keep_f6 (want $P3_ALT_REAL) vo_env=$(cat "$P3D_VO_GH_ENV") fall=$p3d_fall_f6 sdk=$p3d_sdk_f6 (want $P3_WIN_REAL) err=$(cat "$TMP/p3ds.err" 2>/dev/null)"
  fi

  # Present discovered Xcode with absent toolchain (rc 3) downloads MetalToolchain (stderr only), exports DEVELOPER_DIR to GITHUB_ENV, and prints 6-field TSV.
  DL_APPS="$TMP/dl-apps"
  FAKE_XCODE_DEV="$DL_APPS/Xcode_27.2.app/Contents/Developer"
  mkdir -p "$FAKE_XCODE_DEV"
  FAKE_XCODE_DEV_REAL="$(cd "$FAKE_XCODE_DEV" && pwd -P)"
  FX_PRESENT_XCODE="$(make_pins_fixture present-xcode)"
  printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\t%s\txcode-metal-toolchain\t%s\t32023.921@27.2,32023.922@27.2\n' \
    "$HOST_KEY" "$DL_APPS" > "$(metal_table "$FX_PRESENT_XCODE")"
  DL_BIN="$TMP/metal-dl-bin"
  DL_STATE="$TMP/metal-dl-installed"
  GH_ENV_FILE="$TMP/github-env"
  : > "$GH_ENV_FILE"
  mkdir -p "$DL_BIN"
  cp "$METAL_MOCK/metal" "$METAL_MOCK/metallib" "$METAL_MOCK/metal-readobj" "$METAL_MOCK/metal-nm" "$METAL_MOCK/metal-objcopy" "$DL_BIN/"
  cat > "$DL_BIN/xcrun" <<SH
#!/bin/sh
if [ "\$1" = "-sdk" ] && [ "\$2" = "macosx" ]; then
  if [ "\$3" = "--show-sdk-version" ] && [ "\${DEVELOPER_DIR:-}" = "$FAKE_XCODE_DEV_REAL" ]; then
    printf '27.2\n'
    exit 0
  fi
  if { [ "\$3" = "--find" ] || [ "\$3" = "-f" ]; } && [ "\$4" = "metal" ]; then
    if [ "\${DEVELOPER_DIR:-}" = "$FAKE_XCODE_DEV_REAL" ] && [ -f "$DL_STATE" ]; then
      printf '%s\n' "$DL_BIN/metal"
      exit 0
    fi
    exit 1
  fi
fi
exit 1
SH
  cat > "$DL_BIN/xcodebuild" <<SH
#!/bin/sh
if [ "\${DEVELOPER_DIR:-}" = "$FAKE_XCODE_DEV_REAL" ] && [ "\$1" = "-downloadComponent" ] && [ "\$2" = "MetalToolchain" ]; then
  echo "Downloading MetalToolchain progress noise"
  touch "$DL_STATE"
  exit 0
fi
exit 1
SH
  chmod 755 "$DL_BIN/xcrun" "$DL_BIN/xcodebuild"
  out7j="$(env -u DEVELOPER_DIR CI=true GITHUB_ENV="$GH_ENV_FILE" PATH="$DL_BIN:/usr/bin:/bin" bash "$FX_PRESENT_XCODE/fetch-pinned.sh" --verify metal-toolchain 2>"$TMP/t7j.err")" || true
  expected7j="$(printf '%s\t%s\t32023.921\t32023.921.6\t/mock/Metal.xctoolchain/usr/metal/current/bin\t%s' "$DL_BIN/metal" "$DL_BIN/metallib" "$FAKE_XCODE_DEV_REAL")"
  if [ -f "$DL_STATE" ] && grep -Fqx "DEVELOPER_DIR=$FAKE_XCODE_DEV_REAL" "$GH_ENV_FILE" \
     && [ "$out7j" = "$expected7j" ]; then
    pass "F07j CI=true --verify downloads MetalToolchain on rc=3 (stdout clean), exports DEVELOPER_DIR, and prints 6-field TSV"
  else
    fail "F07j CI=true --verify installs and verifies" "out=$out7j expected=$expected7j env=$(cat "$GH_ENV_FILE") err=$(cat "$TMP/t7j.err" 2>/dev/null)"
  fi

  # CI=true --verify-only must NEVER download MetalToolchain or mutate GITHUB_ENV when toolchain is absent (rc=3).
  rm -f "$DL_STATE"
  GH_ENV_VO="$TMP/github-env-vo"
  : > "$GH_ENV_VO"
  rc7j2=0
  out7j2="$(env -u DEVELOPER_DIR CI=true GITHUB_ENV="$GH_ENV_VO" PATH="$DL_BIN:/usr/bin:/bin" bash "$FX_PRESENT_XCODE/fetch-pinned.sh" --verify-only metal-toolchain 2>"$TMP/t7j2.err")" || rc7j2=$?
  if [ "$rc7j2" -eq 3 ] && [ ! -f "$DL_STATE" ] && [ ! -s "$GH_ENV_VO" ] && [ -z "$out7j2" ]; then
    pass "F07j2 CI=true --verify-only fails closed (rc=3) without downloading or mutating GITHUB_ENV"
  else
    fail "F07j2 CI=true --verify-only must not download or mutate GITHUB_ENV" "rc=$rc7j2 dl=$( [ -f "$DL_STATE" ] && echo yes || echo no ) env=$(cat "$GH_ENV_VO") out=$out7j2 err=$(cat "$TMP/t7j2.err" 2>/dev/null)"
  fi

  # Host with no xcode-metal-toolchain row must return exit 3 (absent), not exit 2.
  FX_OTHER_HOST="$(make_pins_fixture other-metal-host)"
  printf 'name\thost\tkind\tsource\tpin\nmetal-toolchain\tOtherOS-other\txcode-metal-toolchain\t/Applications\t32023.921@27.2,32023.922@27.2\n' \
    > "$(metal_table "$FX_OTHER_HOST")"
  rc7l=0
  out7l="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" bash "$FX_OTHER_HOST/fetch-pinned.sh" --verify metal-toolchain 2>&1)" || rc7l=$?
  if [ "$rc7l" -eq 3 ]; then
    pass "F07l --verify metal-toolchain on host without Metal row returns exit 3 (absent)"
  else
    fail "F07l host without Metal row must return rc=3" "rc=$rc7l out=$out7l"
  fi
  rc7l2=0
  out7l2="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" bash "$FX_OTHER_HOST/fetch-pinned.sh" --verify-only metal-toolchain 2>&1)" || rc7l2=$?
  if [ "$rc7l2" -eq 3 ]; then
    pass "F07l2 --verify-only metal-toolchain on host without Metal row returns exit 3 (absent)"
  else
    fail "F07l2 --verify-only host without Metal row must return rc=3" "rc=$rc7l2 out=$out7l2"
  fi

  # F07q: the two files of the package work in a folder without the repository, and give the same result as fetch-pinned.sh.
  METAL_ALONE="$TMP/metal-alone"
  mkdir -p "$METAL_ALONE"
  cp "$METAL_PKG/metal_toolchain.sh" "$METAL_PKG/metal_toolchain.tsv" "$METAL_ALONE/"
  alone_failed=""
  while IFS='|' read -r a_rc a_env a_mode a_name; do
    a_got=0
    env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" "$a_env" bash "$METAL_ALONE/metal_toolchain.sh" "$a_mode" "$a_name" >"$TMP/t7q.out" 2>"$TMP/t7q.err" || a_got=$?
    f_got=0
    env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" "$a_env" bash "$FETCH" "$a_mode" "$a_name" >"$TMP/t7q-f.out" 2>"$TMP/t7q-f.err" || f_got=$?
    if [ "$a_got" -ne "$a_rc" ] || [ "$f_got" -ne "$a_rc" ] \
       || ! cmp -s "$TMP/t7q.out" "$TMP/t7q-f.out" || ! cmp -s "$TMP/t7q.err" "$TMP/t7q-f.err"; then
      alone_failed="${alone_failed}${a_mode} ${a_name} ${a_env} (rc=${a_got}, fetch rc=${f_got}, want ${a_rc}: $(cat "$TMP/t7q.err")) "
    fi
  done <<'EOF'
0|MOCK_METAL_VER=32023.921|--verify|metal-toolchain
0|MOCK_METAL_VER=32023.922|--verify-only|metal-toolchain
1|MOCK_METAL_VER=32023.1|--verify-only|metal-toolchain
3|MOCK_ABSENT=1|--verify-only|metal-toolchain
0|MOCK_METAL_VER=32023.921|--probe-rejects|metal-probe-rejects-32023.922
2|MOCK_METAL_VER=32023.921|--probe-rejects|metal-toolchain
2|MOCK_METAL_VER=32023.921|--verify|metal-probe-rejects-32023.921
2|MOCK_METAL_VER=32023.921|--verify|Bad_Name
EOF
  if [ -z "$alone_failed" ]; then
    pass "F07q1 metal_toolchain.sh alone gives the same output and exit codes as fetch-pinned.sh"
  else
    fail "F07q1 metal_toolchain.sh alone" "$alone_failed"
  fi
  expect_fetch_refused "F07q2 metal_toolchain.sh has no download mode" "$METAL_ALONE/metal_toolchain.sh" "usage:" metal-toolchain
  expect_fetch_refused "F07q3 metal_toolchain.sh has no rows of pins.tsv" "$METAL_ALONE/metal_toolchain.sh" "no pin entry" --verify zig

  # Tool path containing a tab or newline must be refused (rc 1) before printing tab-separated fields.
  TAB_MOCK="$TMP/metal-tab-mock"
  TAB_SUB="$(printf '%s/dir\tbad' "$TAB_MOCK")"
  mkdir -p "$TAB_MOCK" "$TAB_SUB"
  cp "$METAL_MOCK/metal" "$METAL_MOCK/metallib" "$METAL_MOCK/metal-readobj" "$METAL_MOCK/metal-nm" "$METAL_MOCK/metal-objcopy" "$TAB_SUB/"
  cat > "$TAB_MOCK/xcrun" <<SH
#!/bin/sh
if [ "\$1" = "-sdk" ] && [ "\$2" = "macosx" ] && { [ "\$3" = "--find" ] || [ "\$3" = "-f" ]; } && [ "\$4" = "metal" ]; then
  printf '%s/metal\n' "$TAB_SUB"
  exit 0
fi
exit 1
SH
  chmod 755 "$TAB_MOCK/xcrun"
  rc7m1=0
  out7m1="$(env -u CI PATH="$TAB_MOCK:/usr/bin:/bin" bash "$FETCH" --verify metal-toolchain 2>&1)" || rc7m1=$?
  if [ "$rc7m1" -eq 1 ] && grep -Fq "tab or newline" <<< "$out7m1"; then
    pass "F07m1 --verify metal-toolchain refuses tool path containing a tab (rc=1)"
  else
    fail "F07m1 tool path containing tab must be refused" "rc=$rc7m1 out=$out7m1"
  fi

  NL_MOCK="$TMP/metal-nl-mock"
  mkdir -p "$NL_MOCK"
  cat > "$NL_MOCK/xcrun" <<'SH'
#!/bin/sh
if [ "$1" = "-sdk" ] && [ "$2" = "macosx" ] && { [ "$3" = "--find" ] || [ "$3" = "-f" ]; } && [ "$4" = "metal" ]; then
  printf '/mock/line1\n/mock/line2/metal\n'
  exit 0
fi
exit 1
SH
  chmod 755 "$NL_MOCK/xcrun"
  rc7m2=0
  out7m2="$(env -u CI PATH="$NL_MOCK:/usr/bin:/bin" bash "$FETCH" --verify metal-toolchain 2>&1)" || rc7m2=$?
  if [ "$rc7m2" -eq 1 ] && grep -Fq "tab or newline" <<< "$out7m2"; then
    pass "F07m2 --verify metal-toolchain refuses tool path containing a newline (rc=1)"
  else
    fail "F07m2 tool path containing newline must be refused" "rc=$rc7m2 out=$out7m2"
  fi

  rc7m3=0
  out7m3="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" MOCK_INSTALLED_DIR="__NONE__" bash "$FETCH" --verify metal-toolchain 2>&1)" || rc7m3=$?
  if [ "$rc7m3" -eq 1 ] && grep -Fq "cannot resolve absolute InstalledDir" <<< "$out7m3"; then
    pass "F07m3 --verify metal-toolchain refuses empty/missing InstalledDir (rc=1)"
  else
    fail "F07m3 missing InstalledDir must be refused" "rc=$rc7m3 out=$out7m3"
  fi

  rc7m4=0
  out7m4="$(env -u CI PATH="$METAL_MOCK:/usr/bin:/bin" MOCK_INSTALLED_DIR="relative/metal/bin" bash "$FETCH" --verify metal-toolchain 2>&1)" || rc7m4=$?
  if [ "$rc7m4" -eq 1 ] && grep -Fq "cannot resolve absolute InstalledDir" <<< "$out7m4"; then
    pass "F07m4 --verify metal-toolchain refuses relative InstalledDir (rc=1)"
  else
    fail "F07m4 relative InstalledDir must be refused" "rc=$rc7m4 out=$out7m4"
  fi

  # check-kernel-groups-aot.sh --metal must take its tools from fetch-pinned.sh --verify via
  # single-owner `qs-kg-validate parse-verify`, never xcrun --find or ad-hoc bash TSV parsing.
  KG_VAL_BIN="${ROOT}/zig-out/bin/qs-kg-validate"
  KG_VAL_BUILD_ERR=""
  if [ ! -x "$KG_VAL_BIN" ]; then
    KG_VAL_PREFIX="$TMP/kg-val-prefix"
    if (cd "$ROOT" && zig build qs-kg-validate --prefix "$KG_VAL_PREFIX" >"$TMP/kg-val-build.out" 2>"$TMP/kg-val-build.err"); then
      KG_VAL_BIN="${KG_VAL_PREFIX}/bin/qs-kg-validate"
    else
      KG_VAL_BUILD_ERR="$(cat "$TMP/kg-val-build.err" 2>/dev/null || true)"
    fi
  fi
  KG_FIX="$TMP/kg-aot-verify-owner"
  mkdir -p "$KG_FIX/scripts/ci" "$KG_FIX/packages/quickgroup-common/include"
  cp "$ROOT/scripts/check-kernel-groups-aot.sh" "$KG_FIX/scripts/check-kernel-groups-aot.sh"
  cp "$ROOT/scripts/ci/test-lib.sh" "$KG_FIX/scripts/ci/test-lib.sh"
  for aux in "$ROOT"/packages/quickgroup-common/include/*; do
    [ -f "$aux" ] || continue
    [ "$(basename "$aux")" = "qs_kernel.h" ] && continue
    cp "$aux" "$KG_FIX/packages/quickgroup-common/include/"
  done
  KG_FLAT_HDR="$TMP/kg-flat-qs_kernel.h"
  printf '// mock flattened qs_kernel.h for F07n\n' > "$KG_FLAT_HDR"
  cp "$ROOT/packages/quickgroup-common/math-mode-args.tsv" "$KG_FIX/packages/quickgroup-common/math-mode-args.tsv"
  KG_VTOOLS="$TMP/kg-verify-tools"
  KG_DEV="$TMP/kg-verify-dev"
  KG_SDK="$TMP/kg-verify-sdk/MacOSX.sdk"
  KG_POISON="$TMP/kg-poison-xcrun"
  KG_V_USED="$TMP/kg-verify-used"
  KG_V_ARGV="$TMP/kg-verify-argv.log"
  KG_X_USED="$TMP/kg-xcrun-used"
  mkdir -p "$KG_VTOOLS" "$KG_DEV/usr/bin" "$KG_SDK" "$KG_POISON"
  cat > "$KG_DEV/usr/bin/xcrun" <<SH
#!/bin/sh
if [ "\$1" = "-sdk" ] && [ "\$2" = "macosx" ] && [ "\$3" = "--show-sdk-path" ]; then
  printf '%s\n' "$KG_SDK"
  exit 0
fi
exit 1
SH
  chmod 755 "$KG_DEV/usr/bin/xcrun"
  cat > "$KG_VTOOLS/metal" <<SH
#!/bin/sh
touch "$KG_V_USED"
printf '%s\n' "\$*" >> "$KG_V_ARGV"
out=""
kind="ok"
for arg in "\$@"; do
  case "\$arg" in
    *bad_native_bf16_scalar*) kind="bad_nbf16_scalar" ;;
    *bad_native_bf16_vec*) kind="bad_nbf16_vec" ;;
    *bad_native_bf16_fma*) kind="bad_nbf16_fma" ;;
    *bad_bf16*) echo "invalid operands to binary expression" >&2; exit 1 ;;
    *bad_fp*) echo "QS_FAST_MATH is forbidden when QS_REQUIRE_PRECISE is set" >&2; exit 1 ;;
  esac
done
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ -n "\$out" ]; then
  case "\$kind" in
    bad_nbf16_scalar) printf 'define void @bad_native_bf16_scalar() {\n  %%r = fadd bfloat %%a, %%b\n  ret void\n}\n' > "\$out" ;;
    bad_nbf16_vec) printf 'define void @bad_native_bf16_vec() {\n  %%r = fmul <4 x bfloat> %%a, %%b\n  ret void\n}\n' > "\$out" ;;
    bad_nbf16_fma) printf 'define void @bad_native_bf16_fma() {\n  %%r = tail call bfloat @llvm.fmuladd.bf16(bfloat %%a, bfloat %%b, bfloat %%c)\n  ret void\n}\n' > "\$out" ;;
    *) printf 'mock-air' > "\$out" ;;
  esac
fi
exit 0
SH
  cat > "$KG_VTOOLS/metallib" <<SH
#!/bin/sh
out=""
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "\$out" ] && printf 'mock-metallib' > "\$out"
exit 0
SH
  cat > "$KG_FIX/scripts/ci/fetch-pinned.sh" <<SH
#!/usr/bin/env bash
if [ "\$1" = "--verify" ] && [ "\$2" = "metal-toolchain" ]; then
  if [ -n "\${MOCK_VERIFY_RAW:-}" ]; then
    printf '%b' "\$MOCK_VERIFY_RAW"
    exit 0
  fi
  printf '%s\t%s\t32023.921\t32023.921.6\t%s\t%s\n' "$KG_VTOOLS/metal" "$KG_VTOOLS/metallib" "$KG_VTOOLS" "$KG_DEV"
  exit 0
fi
exit 2
SH
  cat > "$KG_POISON/xcrun" <<SH
#!/bin/sh
touch "$KG_X_USED"
echo "xcrun must not be called by check-kernel-groups-aot.sh" >&2
exit 99
SH
  chmod 755 "$KG_VTOOLS/metal" "$KG_VTOOLS/metallib" "$KG_FIX/scripts/ci/fetch-pinned.sh" "$KG_POISON/xcrun"
  rc7n=0
  out7n="$(PATH="$KG_POISON:/usr/bin:/bin" /bin/bash "$ROOT/scripts/ci/run-test" "$KG_FIX/scripts/check-kernel-groups-aot.sh" --metal --validator "$KG_VAL_BIN" --qs-kernel-h "$KG_FLAT_HDR" 2>&1)" || rc7n=$?
  if [ "$rc7n" -eq 0 ] && [ -f "$KG_V_USED" ] && [ ! -e "$KG_X_USED" ] && grep -Fq -- "-isysroot $KG_SDK" "$KG_V_ARGV"; then
    pass "F07n check-kernel-groups-aot.sh --metal uses tools from fetch-pinned.sh --verify via qs-kg-validate, passes -isysroot, and never calls PATH xcrun"
  else
    fail "F07n check-kernel-groups-aot.sh --metal must use --verify tools with -isysroot" \
         "rc=$rc7n v_used=$(test -f "$KG_V_USED" && echo yes || echo no) x_used=$(test -e "$KG_X_USED" && echo yes || echo no) build_err=$KG_VAL_BUILD_ERR out=$out7n"
  fi

  # F07n2: shell gate enforces every single-owner record rule via qs-kg-validate parse-verify,
  # matching the exact expected parse-verify error name on stderr so missing-binary failures cannot pass.
  kg_bad_failed=""
  while IFS='|' read -r b_label b_err b_raw; do
    [ -n "$b_label" ] || continue
    rm -f "$KG_V_USED"
    rc_bad=0
    out_bad="$(MOCK_VERIFY_RAW="$b_raw" PATH="$KG_POISON:/usr/bin:/bin" \
      /bin/bash "$ROOT/scripts/ci/run-test" "$KG_FIX/scripts/check-kernel-groups-aot.sh" --metal --validator "$KG_VAL_BIN" --qs-kernel-h "$KG_FLAT_HDR" 2>&1)" || rc_bad=$?
    if [ "$rc_bad" -eq 0 ] || [ -e "$KG_V_USED" ] || ! grep -Fq "mode=parse-verify error=${b_err}" <<< "$out_bad"; then
      kg_bad_failed="${kg_bad_failed}${b_label}(rc=${rc_bad},want=${b_err}) "
    fi
  done <<EOF
empty_installed_dir|EmptyField|${KG_VTOOLS}/metal\t${KG_VTOOLS}/metallib\t32023.922\t32023.922.4\t\t/dev/mock\n
relative_installed_dir|RelativePath|${KG_VTOOLS}/metal\t${KG_VTOOLS}/metallib\t32023.922\t32023.922.4\trel/dir\t/dev/mock\n
five_fields|WrongFieldCount|${KG_VTOOLS}/metal\t${KG_VTOOLS}/metallib\t32023.922\t32023.922.4\t${KG_VTOOLS}\n
seven_fields|WrongFieldCount|${KG_VTOOLS}/metal\t${KG_VTOOLS}/metallib\t32023.922\t32023.922.4\t${KG_VTOOLS}\t/dev/mock\textra\n
multiline|MultiLineOutput|${KG_VTOOLS}/metal\t${KG_VTOOLS}/metallib\t32023.922\t32023.922.4\t${KG_VTOOLS}\t/dev/mock\nsecond\n
relative_metal_bin|RelativePath|rel/metal\t${KG_VTOOLS}/metallib\t32023.922\t32023.922.4\t${KG_VTOOLS}\t/dev/mock\n
empty_developer_dir|EmptyField|${KG_VTOOLS}/metal\t${KG_VTOOLS}/metallib\t32023.922\t32023.922.4\t${KG_VTOOLS}\t\n
EOF
  if [ -z "$kg_bad_failed" ]; then
    pass "F07n2 check-kernel-groups-aot.sh --metal refuses empty/relative installed_dir, wrong field counts, multi-line, and relative paths with exact parse-verify errors"
  else
    fail "F07n2 check-kernel-groups-aot.sh --metal must refuse malformed verify records" "failed: $kg_bad_failed"
  fi

  # F07p1/F07p2: --probe-rejects serves validated metal-probe-rejects pin and refuses wrong kinds.
  rc7p1=0
  out7p1="$("$FETCH" --probe-rejects metal-probe-rejects-32023.921 2>&1)" || rc7p1=$?
  if [ "$rc7p1" -eq 0 ] && [ "$out7p1" = "1:unknown_flag,1:unsupported_std,1:min_os_required" ]; then
    pass "F07p1 --probe-rejects returns validated probe-rejects list for admitted version"
  else
    fail "F07p1 --probe-rejects valid pin" "rc=$rc7p1 out=$out7p1"
  fi

  rc7p2=0
  out7p2="$("$FETCH" --probe-rejects metal-toolchain 2>&1)" || rc7p2=$?
  if [ "$rc7p2" -eq 2 ] && grep -Fq "only supported for metal-probe-rejects" <<<"$out7p2"; then
    pass "F07p2 --probe-rejects refuses non-metal-probe-rejects pin (rc=2)"
  else
    fail "F07p2 --probe-rejects wrong kind" "rc=$rc7p2 out=$out7p2"
  fi
fi

d_metal_ok="$(wf_case fetch-metal-ok '          bash scripts/ci/fetch-pinned.sh --verify metal-toolchain' macos-15)"
check_wf_pass "F07k1 metal-toolchain --verify passes on macos-15" "$d_metal_ok"

d_metal_linux="$(wf_case fetch-metal-linux '          bash scripts/ci/fetch-pinned.sh --verify metal-toolchain' ubuntu-24.04)"
check_wf_fail "F07k2 metal-toolchain --verify on ubuntu-24.04 refused" "$d_metal_linux" 'has no pins.tsv entry for host "Linux-x86_64"'

d_metal_sha="$(wf_case fetch-metal-sha '          bash scripts/ci/fetch-pinned.sh --sha256 metal-toolchain' macos-15)"
check_wf_fail "F07k3 --sha256 on xcode-metal-toolchain pin refused" "$d_metal_sha" 'expected "archive"'

d_zig_ver="$(wf_case fetch-zig-verify '          bash scripts/ci/fetch-pinned.sh --verify zig' macos-15)"
check_wf_fail "F07k4 --verify on archive pin refused" "$d_zig_ver" 'expected "xcode-metal-toolchain"'

d_metal_bare="$(wf_case fetch-metal-bare '          bash scripts/ci/fetch-pinned.sh metal-toolchain' macos-15)"
check_wf_fail "F07k5 bare metal-toolchain without --verify refused by workflow checker" "$d_metal_bare" 'expected "archive"'
expect_fetch_refused "F07k6 bare metal-toolchain without --verify refused by fetch-pinned.sh" "$FETCH" "requires --verify" metal-toolchain

rc7k7a=0
out7k7a="$(bash "$FETCH" --verify zig 2>&1)" || rc7k7a=$?
rc7k7b=0
out7k7b="$(bash "$FETCH" --verify-only zig 2>&1)" || rc7k7b=$?
if [ "$rc7k7a" -eq 2 ] && grep -Fq "only supported for" <<< "$out7k7a" \
   && [ "$rc7k7b" -eq 2 ] && grep -Fq "only supported for" <<< "$out7k7b"; then
  pass "F07k7 --verify and --verify-only on archive pin refused by fetch-pinned.sh with rc=2"
else
  fail "F07k7 --verify/--verify-only on archive pin must exit 2" "rc_a=$rc7k7a out_a=$out7k7a rc_b=$rc7k7b out_b=$out7k7b"
fi

# ── #719: Linux AOT LLVM toolchain property contract (pins.tsv + fetch-pinned.sh) ──
# F08a: real pins.tsv declares llvm-aot-toolchain for Linux-x86_64.
out8a="$(bash "$FETCH" --list 2>&1)" || true
if grep -Fqx "$(printf 'llvm-aot-toolchain\tLinux-x86_64\tllvm-aot-toolchain')" <<< "$out8a"; then
  pass "F08a pins.tsv declares llvm-aot-toolchain for Linux-x86_64"
else
  fail "F08a pins.tsv must declare llvm-aot-toolchain for Linux-x86_64" "out=$out8a"
fi

# F08b: pins.tsv validation for llvm-aot-toolchain (source path, pin syntax, duplicate targets).
FX_LLVM_BADSRC="$(make_pins_fixture llvm-badsrc)"
printf 'name\thost\tkind\tsource\tpin\nllvm-aot-toolchain\t%s\tllvm-aot-toolchain\trelative/llvm/bin\t19:sm_86,gfx1201\n' \
  "$HOST_KEY" > "$FX_LLVM_BADSRC/pins.tsv"
expect_fetch_refused "F08b1 relative source in llvm-aot-toolchain refused" "$FX_LLVM_BADSRC/fetch-pinned.sh" "plain absolute bin dir" --list

FX_LLVM_BADPIN1="$(make_pins_fixture llvm-badpin1)"
printf 'name\thost\tkind\tsource\tpin\nllvm-aot-toolchain\t%s\tllvm-aot-toolchain\t/usr/lib/llvm-19/bin\t19.1.1\n' \
  "$HOST_KEY" > "$FX_LLVM_BADPIN1/pins.tsv"
expect_fetch_refused "F08b2 exact version string without target list in llvm-aot-toolchain refused" "$FX_LLVM_BADPIN1/fetch-pinned.sh" "MAJOR:target" --list

FX_LLVM_BADPIN2="$(make_pins_fixture llvm-badpin2)"
printf 'name\thost\tkind\tsource\tpin\nllvm-aot-toolchain\t%s\tllvm-aot-toolchain\t/usr/lib/llvm-19/bin\t19:sm_86,sm_86\n' \
  "$HOST_KEY" > "$FX_LLVM_BADPIN2/pins.tsv"
expect_fetch_refused "F08b3 duplicate target in llvm-aot-toolchain pin refused" "$FX_LLVM_BADPIN2/fetch-pinned.sh" "MAJOR:target" --list

FX_LLVM_BADPIN3="$(make_pins_fixture llvm-badpin3)"
printf 'name\thost\tkind\tsource\tpin\nllvm-aot-toolchain\t%s\tllvm-aot-toolchain\t/usr/lib/llvm-19/bin\t019:sm_86\n' \
  "$HOST_KEY" > "$FX_LLVM_BADPIN3/pins.tsv"
expect_fetch_refused "F08b4 leading-zero major in llvm-aot-toolchain pin refused" "$FX_LLVM_BADPIN3/fetch-pinned.sh" "MAJOR:target" --list

# Mock LLVM bin dir supporting behaviour probes on any host OS (macOS or Linux).
LLVM_MOCK="$TMP/llvm-mock-bin"
mkdir -p "$LLVM_MOCK"
cat > "$LLVM_MOCK/clang++" <<'SH'
#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "Ubuntu clang version ${MOCK_CLANG_VER:-19.1.7} (1ubuntu1~24.04.9)"
  exit 0
fi
mode=""; arch=""; out=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -x) mode="$2"; shift 2 ;;
    --cuda-gpu-arch=*) arch="${1#--cuda-gpu-arch=}"; shift ;;
    --offload-arch=*) arch="${1#--offload-arch=}"; shift ;;
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ -n "${MOCK_FAIL_ARCH:-}" ] && [ "$arch" = "$MOCK_FAIL_ARCH" ]; then
  echo "error: unsupported GPU target $arch" >&2
  exit 1
fi
if [ "$mode" = "cuda" ]; then
  if [ "${MOCK_EMPTY_PTX:-0}" = "1" ]; then
    : > "$out"
  else
    printf '.visible .entry qs_probe() { ret; }\n' > "$out"
  fi
  exit 0
fi
if [ "$mode" = "hip" ]; then
  if [ -n "${MOCK_EMPTY_HIP_IR_ARCH:-}" ] && [ "$arch" = "$MOCK_EMPTY_HIP_IR_ARCH" ]; then
    : > "$out"
  else
    printf '; ModuleID = "probe"\ndefine amdgpu_kernel void @qs_probe() { ret void }\n' > "$out"
  fi
  exit 0
fi
exit 1
SH
cat > "$LLVM_MOCK/clang" <<'SH'
#!/bin/sh
arch=""; out=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -mcpu=*) arch="${1#-mcpu=}"; shift ;;
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ -n "${MOCK_FAIL_ASM_ARCH:-}" ] && [ "$arch" = "$MOCK_FAIL_ASM_ARCH" ]; then
  echo "error: unknown AMDGPU mcpu $arch" >&2
  exit 1
fi
printf 'MOCK_AMDGPU_OBJ' > "$out"
exit 0
SH
cat > "$LLVM_MOCK/ld.lld" <<'SH'
#!/bin/sh
if [ "${MOCK_FAIL_LLD:-0}" = "1" ]; then
  echo "ld.lld: error: simulated link failure" >&2
  exit 1
fi
out=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
printf 'MOCK_HSACO' > "$out"
exit 0
SH
cat > "$LLVM_MOCK/llvm-readobj" <<'SH'
#!/bin/sh
if [ "${MOCK_FAIL_READOBJ:-0}" = "1" ]; then
  echo "llvm-readobj: error: simulated inspect failure" >&2
  exit 1
fi
echo "Format: elf64-amdgpu"
exit 0
SH
chmod 755 "$LLVM_MOCK/clang++" "$LLVM_MOCK/clang" "$LLVM_MOCK/ld.lld" "$LLVM_MOCK/llvm-readobj"

FX_LLVM_OK="$(make_pins_fixture llvm-ok)"
printf 'name\thost\tkind\tsource\tpin\nllvm-aot-toolchain\t%s\tllvm-aot-toolchain\t%s\t19:sm_86,gfx1151,gfx1201,gfx942\n' \
  "$HOST_KEY" "$LLVM_MOCK" > "$FX_LLVM_OK/pins.tsv"

# F08c1: --verify accepts any Clang 19.x patch version passing all target probes and exports GITHUB_PATH + CLANG_BIN.
LLVM_GH_PATH="$TMP/llvm-gh-path"
LLVM_GH_ENV="$TMP/llvm-gh-env"
: > "$LLVM_GH_PATH"
: > "$LLVM_GH_ENV"
rc8c1=0
out8c1="$(GITHUB_PATH="$LLVM_GH_PATH" GITHUB_ENV="$LLVM_GH_ENV" MOCK_CLANG_VER="19.1.7" \
  bash "$FX_LLVM_OK/fetch-pinned.sh" --verify llvm-aot-toolchain 2>"$TMP/f08c1.err")" || rc8c1=$?
exp8c1="$(printf '%s/clang++\t%s/clang\t%s/ld.lld\t%s/llvm-readobj\tUbuntu clang version 19.1.7 (1ubuntu1~24.04.9)' \
  "$LLVM_MOCK" "$LLVM_MOCK" "$LLVM_MOCK" "$LLVM_MOCK")"
if [ "$rc8c1" -eq 0 ] && [ "$out8c1" = "$exp8c1" ] \
   && grep -Fqx "$LLVM_MOCK" "$LLVM_GH_PATH" \
   && grep -Fqx "CLANG_BIN=${LLVM_MOCK}/clang++" "$LLVM_GH_ENV"; then
  pass "F08c1 --verify llvm-aot-toolchain accepts patch 19.1.7, prints 5-field TSV, and exports GITHUB_PATH + CLANG_BIN"
else
  fail "F08c1 --verify llvm-aot-toolchain pass" "rc=$rc8c1 out=$out8c1 path=$(cat "$LLVM_GH_PATH") env=$(cat "$LLVM_GH_ENV") err=$(cat "$TMP/f08c1.err" 2>/dev/null)"
fi

# F08c2: --verify-only prints same TSV without mutating GITHUB_PATH or GITHUB_ENV.
LLVM_VO_PATH="$TMP/llvm-vo-path"
LLVM_VO_ENV="$TMP/llvm-vo-env"
: > "$LLVM_VO_PATH"
: > "$LLVM_VO_ENV"
rc8c2=0
out8c2="$(GITHUB_PATH="$LLVM_VO_PATH" GITHUB_ENV="$LLVM_VO_ENV" MOCK_CLANG_VER="19.1.7" \
  bash "$FX_LLVM_OK/fetch-pinned.sh" --verify-only llvm-aot-toolchain 2>"$TMP/f08c2.err")" || rc8c2=$?
if [ "$rc8c2" -eq 0 ] && [ "$out8c2" = "$exp8c1" ] && [ ! -s "$LLVM_VO_PATH" ] && [ ! -s "$LLVM_VO_ENV" ]; then
  pass "F08c2 --verify-only llvm-aot-toolchain matches --verify without mutating GITHUB_PATH/GITHUB_ENV"
else
  fail "F08c2 --verify-only llvm-aot-toolchain" "rc=$rc8c2 out=$out8c2 path=$(cat "$LLVM_VO_PATH") env=$(cat "$LLVM_VO_ENV") err=$(cat "$TMP/f08c2.err" 2>/dev/null)"
fi

# F08d: wrong major version (18.1.8) refused with rc=1 and empty GITHUB_PATH/GITHUB_ENV.
: > "$LLVM_GH_PATH"
: > "$LLVM_GH_ENV"
rc8d=0
out8d="$(GITHUB_PATH="$LLVM_GH_PATH" GITHUB_ENV="$LLVM_GH_ENV" MOCK_CLANG_VER="18.1.8" \
  bash "$FX_LLVM_OK/fetch-pinned.sh" --verify llvm-aot-toolchain 2>&1)" || rc8d=$?
if [ "$rc8d" -eq 1 ] && grep -Fq "major version" <<< "$out8d" && [ ! -s "$LLVM_GH_PATH" ] && [ ! -s "$LLVM_GH_ENV" ]; then
  pass "F08d --verify llvm-aot-toolchain refuses wrong major version 18.1.8 (rc=1, no env export)"
else
  fail "F08d wrong major version must fail" "rc=$rc8d out=$out8d path=$(cat "$LLVM_GH_PATH") env=$(cat "$LLVM_GH_ENV")"
fi

# F08e: failing CUDA/HIP/AMDGPU-asm/lld/readobj target probes fail closed (rc=1, no env export).
: > "$LLVM_GH_PATH"
: > "$LLVM_GH_ENV"
rc8e1=0
out8e1="$(GITHUB_PATH="$LLVM_GH_PATH" GITHUB_ENV="$LLVM_GH_ENV" MOCK_FAIL_ARCH="gfx1201" \
  bash "$FX_LLVM_OK/fetch-pinned.sh" --verify llvm-aot-toolchain 2>&1)" || rc8e1=$?
rc8e2=0
out8e2="$(GITHUB_PATH="$LLVM_GH_PATH" GITHUB_ENV="$LLVM_GH_ENV" MOCK_EMPTY_PTX=1 \
  bash "$FX_LLVM_OK/fetch-pinned.sh" --verify llvm-aot-toolchain 2>&1)" || rc8e2=$?
rc8e3=0
out8e3="$(GITHUB_PATH="$LLVM_GH_PATH" GITHUB_ENV="$LLVM_GH_ENV" MOCK_FAIL_LLD=1 \
  bash "$FX_LLVM_OK/fetch-pinned.sh" --verify llvm-aot-toolchain 2>&1)" || rc8e3=$?
if [ "$rc8e1" -eq 1 ] && grep -Fq "gfx1201" <<< "$out8e1" \
   && [ "$rc8e2" -eq 1 ] && grep -Fq "sm_86" <<< "$out8e2" \
   && [ "$rc8e3" -eq 1 ] && grep -Fq "ld.lld" <<< "$out8e3" \
   && [ ! -s "$LLVM_GH_PATH" ] && [ ! -s "$LLVM_GH_ENV" ]; then
  pass "F08e1 --verify llvm-aot-toolchain fails closed on HIP/PTX/ld.lld probe failures (rc=1, no env export)"
else
  fail "F08e1 failing probes must exit 1 without exporting" "rc1=$rc8e1 out1=$out8e1 rc2=$rc8e2 out2=$out8e2 rc3=$rc8e3 out3=$out8e3"
fi

: > "$LLVM_GH_PATH"
: > "$LLVM_GH_ENV"
rc8e4=0
out8e4="$(GITHUB_PATH="$LLVM_GH_PATH" GITHUB_ENV="$LLVM_GH_ENV" MOCK_EMPTY_HIP_IR_ARCH="gfx1201" \
  bash "$FX_LLVM_OK/fetch-pinned.sh" --verify llvm-aot-toolchain 2>&1)" || rc8e4=$?
if [ "$rc8e4" -eq 1 ] && grep -Fq "HIP IR probe produced empty output" <<< "$out8e4" \
   && [ ! -s "$LLVM_GH_PATH" ] && [ ! -s "$LLVM_GH_ENV" ]; then
  pass "F08e2 --verify llvm-aot-toolchain fails closed on empty HIP LLVM IR (rc=1, no env export)"
else
  fail "F08e2 empty HIP LLVM IR must exit 1 without exporting" "rc=$rc8e4 out=$out8e4 path=$(cat "$LLVM_GH_PATH") env=$(cat "$LLVM_GH_ENV")"
fi

: > "$LLVM_GH_PATH"
: > "$LLVM_GH_ENV"
rc8e5=0
out8e5="$(GITHUB_PATH="$LLVM_GH_PATH" GITHUB_ENV="$LLVM_GH_ENV" MOCK_FAIL_ASM_ARCH="gfx942" \
  bash "$FX_LLVM_OK/fetch-pinned.sh" --verify llvm-aot-toolchain 2>&1)" || rc8e5=$?
if [ "$rc8e5" -eq 1 ] && grep -Fq "AMDGPU assemble" <<< "$out8e5" \
   && [ ! -s "$LLVM_GH_PATH" ] && [ ! -s "$LLVM_GH_ENV" ]; then
  pass "F08e3 --verify llvm-aot-toolchain fails closed on AMDGPU assemble failure (rc=1, no env export)"
else
  fail "F08e3 AMDGPU assemble failure must exit 1 without exporting" "rc=$rc8e5 out=$out8e5 path=$(cat "$LLVM_GH_PATH") env=$(cat "$LLVM_GH_ENV")"
fi

: > "$LLVM_GH_PATH"
: > "$LLVM_GH_ENV"
rc8e6=0
out8e6="$(GITHUB_PATH="$LLVM_GH_PATH" GITHUB_ENV="$LLVM_GH_ENV" MOCK_FAIL_READOBJ=1 \
  bash "$FX_LLVM_OK/fetch-pinned.sh" --verify llvm-aot-toolchain 2>&1)" || rc8e6=$?
if [ "$rc8e6" -eq 1 ] && grep -Fq "llvm-readobj probe failed" <<< "$out8e6" \
   && [ ! -s "$LLVM_GH_PATH" ] && [ ! -s "$LLVM_GH_ENV" ]; then
  pass "F08e4 --verify llvm-aot-toolchain fails closed on llvm-readobj failure (rc=1, no env export)"
else
  fail "F08e4 llvm-readobj failure must exit 1 without exporting" "rc=$rc8e6 out=$out8e6 path=$(cat "$LLVM_GH_PATH") env=$(cat "$LLVM_GH_ENV")"
fi

# F08f: missing required tool (ld.lld) returns exit 3 (absent).
LLVM_MISS="$TMP/llvm-miss-bin"
mkdir -p "$LLVM_MISS"
cp "$LLVM_MOCK/clang++" "$LLVM_MOCK/clang" "$LLVM_MOCK/llvm-readobj" "$LLVM_MISS/"
FX_LLVM_MISS="$(make_pins_fixture llvm-miss)"
printf 'name\thost\tkind\tsource\tpin\nllvm-aot-toolchain\t%s\tllvm-aot-toolchain\t%s\t19:sm_86,gfx1201\n' \
  "$HOST_KEY" "$LLVM_MISS" > "$FX_LLVM_MISS/pins.tsv"
rc8f=0
out8f="$(bash "$FX_LLVM_MISS/fetch-pinned.sh" --verify llvm-aot-toolchain 2>&1)" || rc8f=$?
if [ "$rc8f" -eq 3 ] && grep -Fq "ld.lld" <<< "$out8f"; then
  pass "F08f --verify llvm-aot-toolchain returns exit 3 when required tool ld.lld is absent"
else
  fail "F08f missing tool must exit 3" "rc=$rc8f out=$out8f"
fi

# F08g: workflow checker admits --verify llvm-aot-toolchain on ubuntu-24.04, refuses on macos-15,
# refuses exact apt version pins (pkg=ver), and accepts the live repo's kernel-groups-aot.yml.
d_llvm_ok="$(wf_case fetch-llvm-ok '          bash scripts/ci/fetch-pinned.sh --verify llvm-aot-toolchain' ubuntu-24.04)"
check_wf_pass "F08g1 llvm-aot-toolchain --verify passes on ubuntu-24.04" "$d_llvm_ok"

d_llvm_mac="$(wf_case fetch-llvm-mac '          bash scripts/ci/fetch-pinned.sh --verify llvm-aot-toolchain' macos-15)"
check_wf_fail "F08g2 llvm-aot-toolchain --verify on macos-15 refused" "$d_llvm_mac" 'has no pins.tsv entry for host "Darwin-arm64"'

d_apt_pin="$(wf_case apt-exact-pin '          sudo apt-get install -y --no-install-recommends "clang-19=1:19.1.1-1ubuntu1~24.04.2"' ubuntu-24.04)"
check_wf_fail "F08g3 exact apt package version pin refused by workflow checker" "$d_apt_pin" 'exact apt version pin'

d_apt_var="$(wf_case apt-var-pin "          sudo apt-get install -y --no-install-recommends \"clang-19=\${CLANG_PKG_VER}\"" ubuntu-24.04)"
check_wf_fail "F08g4 variable apt package version pin refused by workflow checker" "$d_apt_var" 'exact apt version pin'

d_apt_multiline="$(wf_case apt-multiline-pin "$(printf '          sudo apt-get install -y --no-install-recommends \\\n            "clang-19=1:19.1.1-1ubuntu1~24.04.2"')" ubuntu-24.04)"
check_wf_fail "F08g4b multi-line backslash-continued apt version pin refused by workflow checker" "$d_apt_multiline" 'exact apt version pin'

rc8g5=0
out8g5="$(ruby "$CHECKER" "$ROOT/.github" 2>&1)" || rc8g5=$?
rc8g5_paths=0
ruby -ryaml -e '
  doc = YAML.safe_load(File.read(ARGV[0]))
  on = doc["on"] || doc[true] || {}
  %w[pull_request push].each do |ev|
    paths = (on[ev] || {})["paths"] || []
    %w[scripts/ci/pins.tsv scripts/ci/fetch-pinned.sh].each do |req|
      unless paths.include?(req)
        warn "#{ev}.paths missing #{req}"
        exit 1
      end
    end
  end
' "$ROOT/.github/workflows/kernel-groups-aot.yml" || rc8g5_paths=$?
if [ "$rc8g5" -eq 0 ] && [ "$rc8g5_paths" -eq 0 ] \
   && ! grep -Fq "1:19.1.1-1ubuntu1~24.04.2" "$ROOT/.github/workflows/kernel-groups-aot.yml" \
   && grep -Fq "fetch-pinned.sh --verify llvm-aot-toolchain" "$ROOT/.github/workflows/kernel-groups-aot.yml"; then
  pass "F08g5 kernel-groups-aot.yml uses fetch-pinned.sh --verify llvm-aot-toolchain, triggers on pins.tsv + fetch-pinned.sh, and has no exact apt version pin"
else
  fail "F08g5 kernel-groups-aot.yml contract" "rc=$rc8g5 paths_rc=$rc8g5_paths out=$out8g5"
fi

# ── F09: multi-source mirrors, -C - resume on partial transfer, early slow abort ──
# F09a: live pins.tsv declares >=2 https:// sources for every zig host row.
f09a_ok=1
for zhost in Darwin-arm64 Linux-x86_64 Linux-aarch64; do
  zsrc="$(awk -F'\t' -v h="$zhost" '$1=="zig" && $2==h && $3=="archive" {print $4; exit}' "$ROOT/scripts/ci/pins.tsv")"
  case "$zsrc" in
    https://*,https://*) ;;
    *) f09a_ok=0 ;;
  esac
done
if [ "$f09a_ok" -eq 1 ]; then
  pass "F09a pins.tsv provides primary + mirror https:// sources for every zig host"
else
  fail "F09a pins.tsv must provide >=2 https:// sources for every zig host"
fi

# F09b: malformed mirror lists in pins.tsv (http mirror, empty slot, duplicate URL) are refused.
FX_MIRROR_HTTP="$(make_pins_fixture mirror-http)"
printf 'name\thost\tkind\tsource\tpin\ngood\t%s\tarchive\thttps://127.0.0.1:%s/a.bin,http://127.0.0.1:%s/b.bin\t%s\n' \
  "$HOST_KEY" "$PORT" "$PORT" "$GOOD_SHA" > "$FX_MIRROR_HTTP/pins.tsv"
expect_fetch_refused "F09b1 http:// mirror URL in comma list refused" "$FX_MIRROR_HTTP/fetch-pinned.sh" "https://" good "$BAD_DIR/m1.bin"

FX_MIRROR_EMPTY="$(make_pins_fixture mirror-empty)"
printf 'name\thost\tkind\tsource\tpin\ngood\t%s\tarchive\thttps://127.0.0.1:%s/a.bin,\t%s\n' \
  "$HOST_KEY" "$PORT" "$GOOD_SHA" > "$FX_MIRROR_EMPTY/pins.tsv"
expect_fetch_refused "F09b2 trailing comma in archive source refused" "$FX_MIRROR_EMPTY/fetch-pinned.sh" "https://" good "$BAD_DIR/m2.bin"

FX_MIRROR_DUP="$(make_pins_fixture mirror-dup)"
printf 'name\thost\tkind\tsource\tpin\ngood\t%s\tarchive\thttps://127.0.0.1:%s/a.bin,https://127.0.0.1:%s/a.bin\t%s\n' \
  "$HOST_KEY" "$PORT" "$PORT" "$GOOD_SHA" > "$FX_MIRROR_DUP/pins.tsv"
expect_fetch_refused "F09b3 duplicate mirror URL in archive source refused" "$FX_MIRROR_DUP/fetch-pinned.sh" "unique" good "$BAD_DIR/m3.bin"

# F09c: partial transfer on primary URL fails (e.g. curl rc=28 slow-transfer abort) and
# resumes with -C - from mirror 2, verifying exact SHA-256 and passing --speed-limit/--speed-time.
RESUME_BIN="$TMP/resume-curl-bin"
RESUME_LOG="$TMP/resume-curl.log"
mkdir -p "$RESUME_BIN"
RESUME_PAYLOAD="first-half-payload-bytes::second-half-payload-bytes"
RESUME_HALF1="first-half-payload-bytes::"
RESUME_HALF2="second-half-payload-bytes"
RESUME_SHA="$(printf '%s' "$RESUME_PAYLOAD" | shasum -a 256 | awk '{print $1}')"
cat > "$RESUME_BIN/curl" <<SH
#!/bin/sh
out=""
resume=0
speed_lim=""
speed_time=""
url=""
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    -C) resume=1; shift 2 ;;
    --speed-limit) speed_lim="\$2"; shift 2 ;;
    --speed-time) speed_time="\$2"; shift 2 ;;
    --) shift; url="\$1"; break ;;
    *) url="\$1"; shift ;;
  esac
done
printf 'url=%s resume=%s speed_limit=%s speed_time=%s\n' "\$url" "\$resume" "\$speed_lim" "\$speed_time" >> "$RESUME_LOG"
case "\$url" in
  */primary.bin)
    printf '%s' '$RESUME_HALF1' > "\$out"
    printf '200'
    exit 28
    ;;
  */mirror2.bin)
    if [ "\$resume" -ne 1 ]; then
      echo "expected -C - on mirror resume" >&2
      exit 99
    fi
    printf '%s' '$RESUME_HALF2' >> "\$out"
    printf '206'
    exit 0
    ;;
esac
exit 22
SH
chmod 755 "$RESUME_BIN/curl"
FX_RESUME="$(make_pins_fixture resume-mirror)"
printf 'name\thost\tkind\tsource\tpin\nres\t%s\tarchive\thttps://primary.example/primary.bin,https://mirror.example/mirror2.bin\t%s\n' \
  "$HOST_KEY" "$RESUME_SHA" > "$FX_RESUME/pins.tsv"
rc9c=0
PATH="$RESUME_BIN:$PATH" bash "$FX_RESUME/fetch-pinned.sh" res "$OUT_DIR/resumed.bin" >"$TMP/t9c.log" 2>&1 || rc9c=$?
if [ "$rc9c" -eq 0 ] \
   && [ "$(cat "$OUT_DIR/resumed.bin" 2>/dev/null)" = "$RESUME_PAYLOAD" ] \
   && grep -Fq "url=https://primary.example/primary.bin resume=0 speed_limit=131072 speed_time=20" "$RESUME_LOG" \
   && grep -Fq "url=https://mirror.example/mirror2.bin resume=1 speed_limit=131072 speed_time=20" "$RESUME_LOG"; then
  pass "F09c slow/partial primary fails over to mirror with -C - resume and verifies SHA256"
else
  fail "F09c resume + mirror failover failed" "rc=$rc9c log=$(cat "$TMP/t9c.log" 2>/dev/null) curl=$(cat "$RESUME_LOG" 2>/dev/null)"
fi

# F09d: SHA256 mismatch on primary truncates poisoned partial bytes before falling over to mirror 2 (no -C -).
CORRUPT_BIN="$TMP/corrupt-mirror-curl-bin"
CORRUPT_LOG="$TMP/corrupt-mirror-curl.log"
mkdir -p "$CORRUPT_BIN"
cat > "$CORRUPT_BIN/curl" <<SH
#!/bin/sh
out=""
resume=0
url=""
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    -C) resume=1; shift 2 ;;
    --) shift; url="\$1"; break ;;
    *) url="\$1"; shift ;;
  esac
done
printf 'url=%s resume=%s\n' "\$url" "\$resume" >> "$CORRUPT_LOG"
case "\$url" in
  */primary.bin)
    printf 'poisoned-wrong-bytes' > "\$out"
    printf '200'
    exit 0
    ;;
  */mirror2.bin)
    if [ "\$resume" -ne 0 ]; then
      echo "must NOT pass -C - after SHA256 mismatch" >&2
      exit 98
    fi
    printf '%s' '$RESUME_PAYLOAD' > "\$out"
    printf '200'
    exit 0
    ;;
esac
exit 22
SH
chmod 755 "$CORRUPT_BIN/curl"
rc9d=0
PATH="$CORRUPT_BIN:$PATH" bash "$FX_RESUME/fetch-pinned.sh" res "$OUT_DIR/corrupt-failover.bin" >"$TMP/t9d.log" 2>&1 || rc9d=$?
if [ "$rc9d" -eq 0 ] \
   && [ "$(cat "$OUT_DIR/corrupt-failover.bin" 2>/dev/null)" = "$RESUME_PAYLOAD" ] \
   && grep -Fq "url=https://mirror.example/mirror2.bin resume=0" "$CORRUPT_LOG"; then
  pass "F09d SHA256 mismatch on primary wipes partial bytes and downloads clean copy from mirror 2"
else
  fail "F09d corrupt primary failover failed" "rc=$rc9d log=$(cat "$TMP/t9d.log" 2>/dev/null) curl=$(cat "$CORRUPT_LOG" 2>/dev/null)"
fi

echo "CI fetch-pinned checks: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
