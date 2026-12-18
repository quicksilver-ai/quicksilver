#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
FETCH="$ROOT/scripts/ci/fetch-pinned.sh"
CHECKER="$ROOT/scripts/check-workflow-pipefail.rb"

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
counts = {"/flaky": 0, "/corrupt-once": 0, "/good": 0}

ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 0))
srv.listen(8)
srv.settimeout(30.0)
Path(port_file).write_text(str(srv.getsockname()[1]))

try:
    for _ in range(16):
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
                elif path == "/good":
                    counts["/good"] += 1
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

OUT_DIR="$TMP/out"
mkdir -p "$OUT_DIR"

# 1. Truncated transfer (exit 18) followed by good transfer recovers via retry.
if CURL_CA_BUNDLE="$TMP/cert.pem" bash "$FETCH" "https://127.0.0.1:${PORT}/flaky" "$GOOD_SHA" "$OUT_DIR/recovered.bin" >"$TMP/t1.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$OUT_DIR/recovered.bin" \
   && python3 -c "import json; d=json.load(open('$COUNT_FILE')); assert d['/flaky'] == 2, d" \
   && [ "$(ls -A "$OUT_DIR" | wc -l | tr -d ' ')" = "1" ]; then
  pass "F01 truncated transfer retries and recovers with exact SHA256"
else
  cat "$TMP/t1.log" >&2 || true
  fail "F01 truncated transfer retries and recovers with exact SHA256" "counts=$(cat "$COUNT_FILE" 2>/dev/null || echo none)"
fi

# 1b. HTTP 200 with corrupted body once, then valid body, recovers via outer verify-and-retry loop.
CORRUPT_DIR="$TMP/corrupt-out"
mkdir -p "$CORRUPT_DIR"
if CURL_CA_BUNDLE="$TMP/cert.pem" bash "$FETCH" "https://127.0.0.1:${PORT}/corrupt-once" "$GOOD_SHA" "$CORRUPT_DIR/recovered.bin" >"$TMP/t1b.log" 2>&1 \
   && cmp -s "$PAYLOAD" "$CORRUPT_DIR/recovered.bin" \
   && python3 -c "import json; d=json.load(open('$COUNT_FILE')); assert d['/corrupt-once'] == 2, d" \
   && [ "$(ls -A "$CORRUPT_DIR" | wc -l | tr -d ' ')" = "1" ]; then
  pass "F01b HTTP 200 wrong body retries and recovers with exact SHA256"
else
  cat "$TMP/t1b.log" >&2 || true
  fail "F01b HTTP 200 wrong body retries and recovers with exact SHA256" "counts=$(cat "$COUNT_FILE" 2>/dev/null || echo none)"
fi

# 2. Wrong SHA256 fails closed and leaves no OUT or temp files.
BAD_DIR="$TMP/bad-out"
mkdir -p "$BAD_DIR"
rc=0
CURL_CA_BUNDLE="$TMP/cert.pem" bash "$FETCH" "https://127.0.0.1:${PORT}/good" "$BAD_SHA" "$BAD_DIR/archive.bin" >"$TMP/t2.log" 2>&1 || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$BAD_DIR/archive.bin" ] && [ -z "$(ls -A "$BAD_DIR")" ] && grep -Fq "SHA256 mismatch" "$TMP/t2.log"; then
  pass "F02 wrong SHA256 fails closed and leaves no output or temp file"
else
  fail "F02 wrong SHA256 fails closed and leaves no output or temp file" "rc=$rc files=$(ls -A "$BAD_DIR") log=$(cat "$TMP/t2.log")"
fi

# 3. Malformed inputs refused before network fetch.
expect_fetch_refused() {
  local label="$1" needle="$2"
  shift 2
  local r=0 out=""
  out="$(bash "$FETCH" "$@" 2>&1)" || r=$?
  if [ "$r" -ne 0 ] && printf '%s' "$out" | grep -Fq "$needle"; then
    pass "$label"
  else
    fail "$label" "rc=$r out=$out"
  fi
}

expect_fetch_refused "F03a missing SHA256 arg refused" "usage:" "https://127.0.0.1:${PORT}/good" "$BAD_DIR/x.bin"
expect_fetch_refused "F03b empty SHA256 refused" "64 lowercase hex" "https://127.0.0.1:${PORT}/good" "" "$BAD_DIR/x.bin"
expect_fetch_refused "F03c uppercase SHA256 refused" "64 lowercase hex" "https://127.0.0.1:${PORT}/good" "$(printf '%s' "$GOOD_SHA" | tr 'a-f' 'A-F')" "$BAD_DIR/x.bin"
expect_fetch_refused "F03d http URL refused" "https://" "http://127.0.0.1:${PORT}/good" "$GOOD_SHA" "$BAD_DIR/x.bin"

ln -s "$TMP/target" "$BAD_DIR/link.bin"
expect_fetch_refused "F03e symlink output path refused" "invalid output path" "https://127.0.0.1:${PORT}/good" "$GOOD_SHA" "$BAD_DIR/link.bin"
expect_fetch_refused "F03f trailing newline in SHA256 refused" "64 lowercase hex" "https://127.0.0.1:${PORT}/good" "${GOOD_SHA}"$'\n' "$BAD_DIR/nl.bin"

curl -fsS --cacert "$TMP/cert.pem" "https://127.0.0.1:${PORT}/quit" >/dev/null 2>&1 || true
wait "$SRV_PID" 2>/dev/null || true

# 4. Workflow enforcement fixtures in scripts/check-workflow-pipefail.rb.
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
  local r=0 out=""
  out="$(ruby "$CHECKER" "$dir" 2>&1)" || r=$?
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

d_good="$(wf_case fetch-ok "          bash scripts/ci/fetch-pinned.sh \"https://example.com/a.tar.xz\" \"$GOOD_SHA\" a.tar.xz")"
check_wf_pass "F04c fetch-pinned.sh with valid SHA256 passes" "$d_good"

d_nosha="$(wf_case fetch-nosha '          bash scripts/ci/fetch-pinned.sh "https://example.com/a.tar.xz" a.tar.xz')"
check_wf_fail "F04d fetch-pinned.sh missing SHA256 refused" "$d_nosha" "fetch-pinned.sh requires URL SHA256 OUT"

d_emptysha="$(wf_case fetch-emptysha '          bash scripts/ci/fetch-pinned.sh "https://example.com/a.tar.xz" "" a.tar.xz')"
check_wf_fail "F04e fetch-pinned.sh empty SHA256 refused" "$d_emptysha" "fetch-pinned.sh requires URL SHA256 OUT"

d_badsha="$(wf_case fetch-badsha '          bash scripts/ci/fetch-pinned.sh "https://example.com/a.tar.xz" "notasha" a.tar.xz')"
check_wf_fail "F04f fetch-pinned.sh malformed literal SHA256 refused" "$d_badsha" "SHA256 must be 64 lowercase hex"

d_pipbad="$(wf_case pip-nohash '          python3 -m pip install nvidia-cuda-nvrtc-cu12==12.6.85')"
check_wf_fail "F04g pip install without --require-hashes refused" "$d_pipbad" "pip install must pass --require-hashes"

d_pipok="$(wf_case pip-ok '          python3 -m pip install --only-binary=:all: --require-hashes --no-deps -r scripts/ci/nvrtc-12.6.85.requirements.txt')"
check_wf_pass "F04h pip install with --require-hashes passes" "$d_pipok"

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
