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

TERM_DIR="$TMP/sigterm-out"
TERM_BIN="$TMP/sigterm-bin"
mkdir -p "$TERM_DIR" "$TERM_BIN"
printf 'PRE-EXISTING-CONTENT\n' > "$TERM_DIR/existing.bin"
cat > "$TERM_BIN/curl" <<'SH'
#!/bin/sh
out=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "$out" ] && printf 'partial-unverified' > "$out"
sleep 30
SH
chmod 755 "$TERM_BIN/curl"
PATH="$TERM_BIN:$PATH" FETCH_PINNED_PINS_FILE="$TEST_PINS" \
  bash "$FETCH" good "$TERM_DIR/existing.bin" >"$TMP/t3j.log" 2>&1 &
term_pid=$!
for _ in $(seq 1 40); do
  [ -n "$(find "$TERM_DIR" -maxdepth 1 -name '.existing.bin.*')" ] && break
  sleep 0.05
done
kill -TERM "$term_pid" 2>/dev/null || true
term_rc=0
wait "$term_pid" || term_rc=$?
leftover="$(find "$TERM_DIR" -maxdepth 1 -name '.*' | wc -l | tr -d ' ')"
if [ "$term_rc" -eq 143 ] && [ "$leftover" = "0" ] \
   && [ "$(cat "$TERM_DIR/existing.bin")" = "PRE-EXISTING-CONTENT" ]; then
  pass "F03j SIGTERM mid-download removes temp file and keeps existing OUT intact"
else
  fail "F03j SIGTERM mid-download removes temp file and keeps existing OUT intact" \
       "rc=$term_rc leftover=$leftover files=$(ls -A "$TERM_DIR")"
fi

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

curl -fsS --cacert "$TMP/cert.pem" "https://127.0.0.1:${PORT}/quit" >/dev/null 2>&1 || true
wait "$SRV_PID" 2>/dev/null || true

wf_case() {
  local name="$1" body="$2"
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
    runs-on: ubuntu-24.04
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

d_curl="$(wf_case raw-curl '          curl -fsSL https://example.com/a.tar.xz -o a.tar.xz')"
check_wf_fail "F04a raw curl in workflow refused" "$d_curl" "direct curl is forbidden"

d_bashcurl="$(wf_case bash-c-curl '          bash -c "curl -fsSL https://example.com/a.tar.xz -o a.tar.xz"')"
check_wf_fail "F04a2 bash -c curl in workflow refused" "$d_bashcurl" "direct curl is forbidden"

d_wget="$(wf_case raw-wget '          wget https://example.com/a.tar.xz -O a.tar.xz')"
check_wf_fail "F04b raw wget in workflow refused" "$d_wget" "direct wget is forbidden"

d_good="$(wf_case fetch-ok '          bash scripts/ci/fetch-pinned.sh zig zig.tar.xz
          bash scripts/ci/fetch-pinned.sh lean
          SHA=$(bash scripts/ci/fetch-pinned.sh --sha256 zig)')"
check_wf_pass "F04c fetch-pinned.sh with pins.tsv names passes" "$d_good"

d_url="$(wf_case fetch-inline-url "          bash scripts/ci/fetch-pinned.sh \"https://example.com/a.tar.xz\" \"$GOOD_SHA\" a.tar.xz")"
check_wf_fail "F04d fetch-pinned.sh inline URL refused" "$d_url" "not an inline URL"

d_sha="$(wf_case fetch-inline-sha "          bash scripts/ci/fetch-pinned.sh zig \"$GOOD_SHA\"")"
check_wf_fail "F04e fetch-pinned.sh inline SHA256 refused" "$d_sha" "not an inline SHA256"

d_unk="$(wf_case fetch-unknown '          bash scripts/ci/fetch-pinned.sh nonexistent a.tar.xz')"
check_wf_fail "F04f fetch-pinned.sh unknown pin name refused" "$d_unk" "is not in scripts/ci/pins.tsv"

d_var="$(wf_case fetch-var-name '          bash scripts/ci/fetch-pinned.sh "$TOOL" a.tar.xz')"
check_wf_fail "F04g fetch-pinned.sh variable pin name refused" "$d_var" "must be a literal pin"

d_envrun="$(wf_case fetch-override-run '          FETCH_PINNED_PINS_FILE=/tmp/evil.tsv bash scripts/ci/fetch-pinned.sh zig')"
check_wf_fail "F04h1 FETCH_PINNED_PINS_FILE override in run refused" "$d_envrun" "overriding fetch-pinned.sh"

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
check_wf_fail "F04h2 FETCH_PINNED_PINS_FILE override in env refused" "$d_envmap" "overriding fetch-pinned.sh env var is forbidden"

check_wf_fail "F04i malformed pins.tsv refused by workflow checker" "$d_good" "URL must start with https://" "$PINS_HTTP"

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

d_pipbad="$(wf_case pip-nohash '          python3 -m pip install nvidia-cuda-nvrtc-cu12==12.6.85')"
check_wf_fail "F04k pip install without --require-hashes refused" "$d_pipbad" "pip install/download must pass --require-hashes"

d_pipdl="$(wf_case pip-dl-nohash '          python3 -m pip download nvidia-cuda-nvrtc-cu12==12.6.85')"
check_wf_fail "F04l pip download without --require-hashes refused" "$d_pipdl" "pip install/download must pass --require-hashes"

d_pipok="$(wf_case pip-ok '          python3 -m pip install --only-binary=:all: --require-hashes --no-deps -r scripts/ci/nvrtc-12.6.85.requirements.txt')"
check_wf_pass "F04m pip install with --require-hashes passes" "$d_pipok"

d_p1="$(wf_case probe-which-curl '          "$(which curl)" -fsSL https://example.com/a.tar.xz -o a.tar.xz')"
check_wf_fail "F05a \$(which curl) refused" "$d_p1" "direct curl is forbidden"

d_p2="$(wf_case probe-var-curl '          DL=curl
          "$DL" -fsSL https://example.com/a.tar.xz -o a.tar.xz')"
check_wf_fail "F05b DL=curl variable indirection refused" "$d_p2" "direct curl is forbidden"

d_p3="$(wf_case probe-xargs-curl '          echo https://example.com/a.tar.xz | xargs curl -fsSL -o a.tar.xz')"
check_wf_fail "F05c xargs curl refused" "$d_p3" "direct curl is forbidden"

d_p4="$(wf_case probe-brace-curl '          { curl -fsSL https://example.com/a.tar.xz -o a.tar.xz; }')"
check_wf_fail "F05d brace-grouped curl refused" "$d_p4" "direct curl is forbidden"

d_p5="$(wf_case probe-timeout-curl '          timeout 300 curl -fsSL https://example.com/a.tar.xz -o a.tar.xz')"
check_wf_fail "F05e timeout curl refused" "$d_p5" "direct curl is forbidden"

d_p6="$(wf_case probe-env-i-curl '          env -i curl -fsSL https://example.com/a.tar.xz -o a.tar.xz')"
check_wf_fail "F05f env -i curl refused" "$d_p6" "direct curl is forbidden"

d_p7="$(wf_case probe-bg-curl '          true & curl -fsSL https://example.com/a.tar.xz -o a.tar.xz')"
check_wf_fail "F05g backgrounded curl refused" "$d_p7" "direct curl is forbidden"

d_p8="$(wf_case probe-urllib '          python3 -c '\''import urllib.request; urllib.request.urlretrieve("https://example.com/a.tar.xz", "a.tar.xz")'\''')"
check_wf_fail "F05h python urllib/urlretrieve refused" "$d_p8" "Python urllib download is forbidden"

d_p9="$(wf_case probe-gh-dl '          gh release download v4.32.2 --repo leanprover/lean4 --pattern "*.zip"')"
check_wf_fail "F05i gh release download refused" "$d_p9" "gh release download is forbidden"

d_p10="$(wf_case probe-uv-pip '          uv pip install nvidia-cuda-nvrtc-cu12==12.6.85')"
check_wf_fail "F05j uv pip install refused" "$d_p10" "uv pip is forbidden"

d_p11="$(wf_case probe-mpip '          python3 -mpip install nvidia-cuda-nvrtc-cu12==12.6.85')"
check_wf_fail "F05k python3 -mpip refused" "$d_p11" "compact -mpip is forbidden"

d_p12="$(wf_case probe-nethttp '          ruby -e '\''require "net/http"; Net::HTTP.get(URI("https://example.com/a"))'\''')"
check_wf_fail "F05l Ruby Net::HTTP refused" "$d_p12" "Ruby Net::HTTP download is forbidden"

d_p13="$(wf_case probe-aria2c '          aria2c https://example.com/a.tar.xz')"
check_wf_fail "F05m aria2c refused" "$d_p13" "direct aria2c is forbidden"

d_db1="$TMP/wf-darkbloom-spoof"
mkdir -p "$d_db1/workflows"
cat > "$d_db1/workflows/darkbloom-route.yml" <<'YAML'
name: Spoof
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  other:
    runs-on: ubuntu-24.04
    steps:
      - name: Download
        run: curl -fsSL https://example.com/a.tar.xz -o a.tar.xz
YAML
check_wf_fail "F05n spoofed darkbloom-route.yml wrong step refused" "$d_db1" "direct curl is forbidden"

d_db2="$TMP/wf-darkbloom-dash-o"
mkdir -p "$d_db2/workflows"
cat > "$d_db2/workflows/darkbloom-route.yml" <<'YAML'
name: SpoofExact
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  select:
    runs-on: ubuntu-24.04
    steps:
      - name: Choose a Darkbloom or fallback runner for each lane
        run: curl -fsSL https://example.com/a.tar.xz -o a.tar.xz
YAML
check_wf_fail "F05o darkbloom exact step with -o refused" "$d_db2" "curl archive output flag"

d_db3="$TMP/wf-darkbloom-bad-out"
mkdir -p "$d_db3/workflows"
cat > "$d_db3/workflows/darkbloom-route.yml" <<'YAML'
name: SpoofOutput
on: push
defaults:
  run:
    shell: bash -eo pipefail {0}
jobs:
  select:
    runs-on: ubuntu-24.04
    steps:
      - name: Choose a Darkbloom or fallback runner for each lane
        run: curl -fsSL https://example.com/a.tar.xz --output a.tar.xz
YAML
check_wf_fail "F05p darkbloom exact step with non-allowlisted --output refused" "$d_db3" "curl --output target"

echo "CI fetch-pinned checks: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
