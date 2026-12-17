#!/usr/bin/env bash
# Fail-closed static guard (#304): device detection and capability queries must
# live inside packages/quickdevice. Flags: --root DIR, --allowlist FILE,
# --strict-allowlist (fail on stale entries), --report (print hits, exit 0).
# Allowlist TSV columns: section, audit_id, file, rule[,rule], pattern, rationale.
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python3 - "$script_dir" "$@" <<'PY'
import os
import re
import sys

SCRIPT_DIR = sys.argv[1]
ARGS = sys.argv[2:]

OPEN_IDS = {"D02", "D12", "D26", "D35", "D36", "D60", "D61"}
TEMP_IDS = {"D40", "D41", "D42", "D43", "D44", "D45", "D46", "D47", "D48"}
TEMP_FILE = "src/mlx_compat/mlx.zig"

SOURCE_EXTS = {".zig", ".m", ".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".metal", ".py"}
SKIP_BASENAMES = re.compile(
    r"^(?:tests?\.zig|gpu_tests\.zig|.*_tests?\.zig|smoke\.py|test_.*\.py|.*_test\.py)$"
)

# (rule, regex, description)
RULES = [
    ("metal-capability",
     r"\b(?:supportsFamily|maxBufferLength|recommendedMaxWorkingSetSize|maxThreadgroupMemoryLength"
     r"|maxThreadsPerThreadgroup|maxRecommendedWorkingSet|hasUnifiedMemory)\b",
     "Metal device capability query/property"),
    ("metal-device-handle",
     r"\bMTLCreateSystemDefaultDevice\b",
     "MACOS device handle creation (OPEN handle only)"),
    ("metal-pipeline-limits",
     r"\b(?:maxTotalThreadsPerThreadgroup|threadExecutionWidth)\b",
     "compiled Metal pipeline attributes"),
    ("quickdevice-metal-probe",
     r"\b(?:qd_metal_probe|qs_device_arch_name)\b",
     "Metal probe entry point that belongs to quickdevice"),
    ("metal-arch-string",
     r"\bdeviceArchName\b|applegpu(?:_g\w*|\b)",
     "ad-hoc MLX architecture-string derivation"),
    ("cuda-driver-query",
     r"\b(?:cuDeviceGetAttribute|cuDeviceTotalMem(?:_v2)?|cuDeviceGetName|cuDriverGetVersion|cuDeviceComputeCapability)\b(?!\s*:)",
     "CUDA driver capability/device query"),
    ("cuda-kernel-query",
     r"\bcuFuncGetAttribute\b(?!\s*:)",
     "compiled CUDA kernel attribute query"),
    ("hip-driver-query",
     r"\b(?:hipGetDeviceProperties|hipDeviceGetAttribute|hipDeviceGetName|hipDriverGetVersion|hipRuntimeGetVersion|hipMemGetInfo)\b(?!\s*:)",
     "HIP driver capability/device query"),
    ("rdna-isa-probe",
     r"\bisSupportedRdna4Isa\b",
     "RDNA ISA acceptance probe"),
    ("linux-hardware-probe",
     r"/sys/class/kfd|/sys/class/drm|/proc/driver/nvidia|/proc/cpuinfo|/proc/meminfo",
     "Linux host hardware probe path"),
    ("sysctl-probe",
     r"\bsysctlbyname\b",
     "macOS sysctl hardware probe"),
    ("chip-name-rtx3090",
     r"\"NVIDIA GeForce RTX 3090\"",
     "exact GPU marketing-name gate"),
    ("chip-sku-heuristic",
     r"\b(?:indexOf|lastIndexOf|strstr|contains)\s*\([^)\n]*\"(?:Ultra|Max|Pro|M[1-5])\"|\b(?:eqlIgnoreCase|eql|startsWith|endsWith)\s*\([^)\n]*\"(?:Ultra|Max|Pro|M[1-5])\"",
     "chip-name substring SKU heuristic"),
    ("default-host-endpoint",
     r"\bdefaultHostEndpoint\b|\"metal\"\s+else\s+\"cpu\"",
     "macOS-vs-cpu hardcoded host endpoint"),
    ("backend-kind-check",
     r"\.info\.backend\s*(?:==|!=)\s*\.(?:metal|cuda)\b",
     "opened backend kind check (D60 OPEN sites)"),
    ("nax-capability-gate",
     r"\bsupportsNax\b",
     "NAX capability gate read outside quickdevice"),
    ("device-info-capability-field",
     r"\.info\.(?:has_unified_memory|max_buffer_bytes|recommended_working_set_bytes"
     r"|shared_mem_per_block_bytes|max_threads_per_block|warp_size|api_version|matrix_accel)\b",
     "runtime DeviceInfo capability field read"),
    ("pipeline-launch-limit",
     r"\b\w*pso\.max_tg_threads\b",
     "per-pipeline launch limit (D61 OPEN sites)"),
    ("device-init-vtable",
     r"\bvt\.deviceInitDefault\(&info\)",
     "device handle open (D35 OPEN site)"),
    ("compiled-kernel-limits",
     r"\bck\.(?:max_threads_per_block|warp_size)\b",
     "compiled kernel launch limits (D36 OPEN sites)"),
]
RULES = [(name, re.compile(pattern), desc) for name, pattern, desc in RULES]
RULE_NAMES = {name for name, _, _ in RULES}


def die(msg):
    print(f"check-device-queries: {msg}", file=sys.stderr)
    sys.exit(1)


def parse_args(argv):
    root = os.path.dirname(SCRIPT_DIR)
    allowlist = os.path.join(SCRIPT_DIR, "device-query-allowlist.tsv")
    strict = False
    report = False
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--root":
            i += 1
            if i >= len(argv):
                die("--root needs a directory")
            root = argv[i]
        elif arg == "--allowlist":
            i += 1
            if i >= len(argv):
                die("--allowlist needs a file")
            allowlist = argv[i]
        elif arg == "--strict-allowlist":
            strict = True
        elif arg == "--report":
            report = True
        else:
            die(f"unknown argument: {arg}")
        i += 1
    return os.path.abspath(root), os.path.abspath(allowlist), strict, report


def strip_comments_c(text):
    """Replace // and /* */ comments with spaces, preserving lines/columns and strings."""
    out = []
    i = 0
    n = len(text)
    state = "code"
    quote = ""
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line"
                out.append("  ")
                i += 2
                continue
            if ch == "/" and nxt == "*":
                state = "block"
                out.append("  ")
                i += 2
                continue
            if ch in ('"', "'"):
                quote = ch
                state = "string"
                out.append(ch)
                i += 1
                continue
            out.append(ch)
            i += 1
            continue
        if state == "line":
            if ch == "\n":
                state = "code"
                out.append(ch)
            else:
                out.append(" ")
            i += 1
            continue
        if state == "block":
            if ch == "*" and nxt == "/":
                state = "code"
                out.append("  ")
                i += 2
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue
        out.append(ch)
        if ch == "\\" and i + 1 < n:
            out.append(text[i + 1])
            i += 2
            continue
        if ch == quote:
            state = "code"
        if ch == "\n":
            state = "code"
        i += 1
    return "".join(out)


def strip_comments_zig(text):
    """Strip Zig // comments and mask test blocks so test fixtures do not count as code."""
    out = list(text)
    n = len(text)
    i = 0
    test_depth = 0

    def blank(a, b):
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    def skip_string(pos):
        q = text[pos]
        k = pos + 1
        while k < n:
            if text[k] == "\\":
                k += 2
                continue
            if text[k] == q:
                return k + 1
            k += 1
        return n

    def skip_multiline(pos):
        end = text.find("\n", pos)
        return n if end == -1 else end + 1

    while i < n:
        if test_depth > 0:
            ch = text[i]
            if ch == "/" and i + 1 < n and text[i + 1] == "/":
                end = text.find("\n", i)
                if end == -1:
                    end = n
                blank(i, end)
                i = end
                continue
            if ch == "\\" and i + 1 < n and text[i + 1] == "\\":
                end = skip_multiline(i)
                blank(i, end)
                i = end
                continue
            if ch in ('"', "'"):
                end = skip_string(i)
                blank(i, end)
                i = end
                continue
            if ch == "{":
                test_depth += 1
            elif ch == "}":
                test_depth -= 1
                if test_depth == 0:
                    blank(i, i + 1)
                    i += 1
                    continue
            blank(i, i + 1)
            i += 1
            continue
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i)
            if end == -1:
                end = n
            blank(i, end)
            i = end
            continue
        if ch == "\\" and i + 1 < n and text[i + 1] == "\\":
            i = skip_multiline(i)
            continue
        if ch in ('"', "'"):
            end = skip_string(i)
            i = end
            continue
        if (ch == "t" and text.startswith("test", i)
                and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] in "_."))
                and i + 4 < n and text[i + 4] in " \t\"{\r\n"):
            k = i + 4
            while k < n and text[k] in " \t\r\n":
                k += 1
            if k < n and (text[k] == '"' or text.startswith("\\\\", k)):
                k = skip_string(k) if text[k] == '"' else skip_multiline(k)
            while k < n and text[k] in " \t\r\n":
                k += 1
            if k < n and text[k] == "{":
                test_depth = 1
                blank(i, k + 1)
                i = k + 1
                continue
        i += 1
    return "".join(out)


def strip_comments_py(text):
    """Strip # comments outside single/double and triple-quoted strings."""
    out = []
    i = 0
    n = len(text)
    quote = None
    triple = False
    while i < n:
        ch = text[i]
        if quote:
            if triple and text.startswith(quote * 3, i):
                out.append(quote * 3)
                i += 3
                quote = None
                triple = False
                continue
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if not triple and ch == quote:
                quote = None
            i += 1
            continue
        if ch == "#":
            j = text.find("\n", i)
            if j == -1:
                out.append(" " * (n - i))
                break
            out.append(" " * (j - i))
            out.append("\n")
            i = j + 1
            continue
        if ch in ('"', "'"):
            if text.startswith(ch * 3, i):
                quote = ch
                triple = True
                out.append(ch * 3)
                i += 3
                continue
            quote = ch
            triple = False
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def strip_comments(path, text):
    ext = os.path.splitext(path)[1]
    if ext == ".zig":
        return strip_comments_zig(text)
    if ext == ".py":
        return strip_comments_py(text)
    return strip_comments_c(text)


def load_allowlist(path):
    if not os.path.isfile(path):
        die(f"missing allowlist: {path}")
    entries = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 6:
                die(f"{path}:{lineno}: expected 6 TSV columns, got {len(cols)}")
            section, audit_id, file_rel, rule_col, pattern, rationale = cols
            if section not in ("OPEN", "TEMP_HOLD_Q2B"):
                die(f"{path}:{lineno}: unknown section {section!r}")
            if section == "OPEN" and audit_id not in OPEN_IDS:
                die(f"{path}:{lineno}: OPEN allowlist accepts only the 7 audited sites; got {audit_id!r}")
            if section == "TEMP_HOLD_Q2B":
                if audit_id not in TEMP_IDS:
                    die(f"{path}:{lineno}: TEMP_HOLD_Q2B accepts only D40-D48; got {audit_id!r}")
                if file_rel != TEMP_FILE:
                    die(f"{path}:{lineno}: TEMP_HOLD_Q2B accepts only {TEMP_FILE}; got {file_rel!r}")
            rules = [rule.strip() for rule in rule_col.split(",")]
            if not rules or any(rule not in RULE_NAMES for rule in rules):
                die(f"{path}:{lineno}: unknown rule in {rule_col!r}")
            if not file_rel or not pattern or not rationale.strip():
                die(f"{path}:{lineno}: empty file, pattern or rationale")
            try:
                rx = re.compile(pattern)
            except re.error as exc:
                die(f"{path}:{lineno}: bad pattern: {exc}")
            key = (section, audit_id, file_rel, rule_col, pattern)
            if key in seen:
                die(f"{path}:{lineno}: duplicate allowlist entry {key}")
            seen.add(key)
            entries.append({
                "lineno": lineno,
                "section": section,
                "id": audit_id,
                "file": file_rel,
                "rules": set(rules),
                "pattern": pattern,
                "rx": rx,
                "rationale": rationale,
                "matched": 0,
            })
    return entries


def iter_source_files(root):
    targets = [os.path.join(root, "src"), os.path.join(root, "packages")]
    for target in targets:
        if not os.path.isdir(target):
            die(f"missing scan target directory: {target}")
    files = []
    for target in targets:
        for dirpath, dirnames, filenames in os.walk(target):
            rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
            parts = rel_dir.split("/")
            if "quickdevice" in parts or "fixtures" in parts or "test-fixtures" in parts:
                dirnames[:] = []
                continue
            dirnames.sort()
            for name in sorted(filenames):
                ext = os.path.splitext(name)[1]
                if ext not in SOURCE_EXTS:
                    continue
                if SKIP_BASENAMES.match(name):
                    continue
                rel = os.path.join(rel_dir, name).replace(os.sep, "/")
                files.append((rel, os.path.join(dirpath, name)))
    return files


def scan(root, entries):
    by_file = {}
    for entry in entries:
        by_file.setdefault(entry["file"], []).append(entry)
    hits = []
    for rel, path in iter_source_files(root):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as exc:
            die(f"cannot read {rel}: {exc}")
        stripped = strip_comments(path, text)
        raw_lines = text.splitlines()
        code_lines = stripped.splitlines()
        for idx, code_line in enumerate(code_lines, 1):
            matched_rules = [(name, desc) for name, rx, desc in RULES if rx.search(code_line)]
            if not matched_rules:
                continue
            file_entries = by_file.get(rel, [])
            for rule_name, desc in matched_rules:
                matching = [
                    e for e in file_entries
                    if rule_name in e["rules"] and e["rx"].search(code_line)
                ]
                for e in matching:
                    e["matched"] += 1
                hit = {
                    "file": rel,
                    "line": idx,
                    "rule": rule_name,
                    "desc": desc,
                    "text": (raw_lines[idx - 1] if idx - 1 < len(raw_lines) else "").strip(),
                    "matches": matching,
                }
                if matching:
                    hit["allowed"] = matching[0]
                hits.append(hit)
    hits.sort(key=lambda h: (h["file"], h["line"], h["rule"]))
    return hits


def main():
    root, allowlist_path, strict, report = parse_args(ARGS)
    entries = load_allowlist(allowlist_path)
    hits = scan(root, entries)
    unlisted = [h for h in hits if "allowed" not in h]
    stale = [e for e in entries if e["matched"] == 0]

    if report:
        for h in hits:
            if "allowed" in h:
                allow = "+".join(f"{e['section']}:{e['id']}" for e in h["matches"])
            else:
                allow = "UNLISTED"
            print(f"HIT {h['file']}:{h['line']} rule={h['rule']} allowlist={allow} | {h['text']}")
        allowed_count = len(hits) - len(unlisted)
        print(f"SUMMARY hits={len(hits)} allowed={allowed_count} unlisted={len(unlisted)} stale={len(stale)}")
        for e in stale:
            print(f"STALE {e['section']}:{e['id']} {e['file']} pattern={e['pattern']} (allowlist line {e['lineno']})")
        return 0

    fail = False
    for h in unlisted:
        print(f"ERROR forbidden device query [{h['rule']}: {h['desc']}] at {h['file']}:{h['line']}: {h['text']}",
              file=sys.stderr)
        fail = True
    for e in stale:
        msg = f"STALE allowlist entry {e['section']}:{e['id']} {e['file']} pattern={e['pattern']} (allowlist line {e['lineno']})"
        if strict:
            print(f"ERROR {msg}", file=sys.stderr)
            fail = True
        else:
            print(f"WARNING {msg}", file=sys.stderr)
    if fail:
        print("check-device-queries: FAILED: device detection/capability queries must live in packages/quickdevice",
              file=sys.stderr)
        return 1
    print(f"check-device-queries: OK ({len(hits)} allowlisted hits, 0 unlisted)")
    return 0


sys.exit(main())
PY
