#!/usr/bin/env bash
set -euo pipefail
# Static registry lifecycle audit (#263/#264).

python3 - <<'PY'
import re
import sys
from pathlib import Path

root = Path.cwd()
reg_path = root / "src" / "ext" / "plugin_registry.zig"
backend_reg_path = root / "src" / "backend" / "registry.zig"

text = reg_path.read_text(encoding="utf-8")

# Split before the first top-level `test "` block so unit tests are excluded.
test_match = re.search(r'(?m)^test\s+"', text)
prod_text = text[: test_match.start()] if test_match else text


def strip_comments(src: str) -> str:
    out_lines = []
    for line in src.splitlines():
        in_str = False
        esc = False
        cut = len(line)
        i = 0
        while i < len(line):
            ch = line[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                    cut = i
                    break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


code = strip_comments(prod_text)

errors: list[str] = []

forbidden_patterns = [
    (r"\bdlclose\b", "dlclose is forbidden in plugin_registry.zig"),
    (r"\bunregisterOp\b", "unregisterOp must remain deleted"),
    (r"\bunloadAll\b", "unloadAll must remain deleted"),
    (r"\bQS_OP_FLAG_ALLOW_OVERRIDE\b", "QS_OP_FLAG_ALLOW_OVERRIDE must remain deleted"),
    (r"\bwaitForActiveInvocations\b", "waitForActiveInvocations must remain deleted"),
    (r"\btls_loading_handle\b", "tls_loading_handle must remain deleted"),
    (r"\btls_invoke_regs\b", "tls_invoke_regs must remain deleted"),
    (r"\bcatch\s*\{\s*\}", "empty `catch {}` is forbidden in plugin_registry.zig"),
    (r"\bcatch\s+continue\b", "`catch continue` is forbidden in plugin_registry.zig"),
]

for pat, msg in forbidden_patterns:
    for m in re.finditer(pat, code):
        lineno = code[: m.start()].count("\n") + 1
        errors.append(f"{reg_path}:{lineno}: {msg}")

# Parse function scopes inside `src/ext/plugin_registry.zig` (brace-tracked).
fn_header_re = re.compile(r"(?m)^\s*(?:pub\s+)?fn\s+([A-Za-z0-9_]+)\s*\(")
fn_bodies: dict[str, tuple[int, str]] = {}

for m in fn_header_re.finditer(code):
    fn_name = m.group(1)
    # Find opening brace of function body after parameter/return signature.
    brace_pos = code.find("{", m.end())
    if brace_pos == -1:
        continue
    depth = 0
    end_pos = brace_pos
    for idx in range(brace_pos, len(code)):
        ch = code[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_pos = idx + 1
                break
    start_line = code[: m.start()].count("\n") + 1
    fn_bodies[fn_name] = (start_line, code[brace_pos:end_pos])

if "shutdown" not in fn_bodies:
    errors.append(f"{reg_path}: missing `fn shutdown`")
if "deinit" not in fn_bodies:
    errors.append(f"{reg_path}: missing `fn deinit`")
if "destroy" in fn_bodies:
    errors.append(f"{reg_path}: `fn destroy` must be named `deinit`")
if "rollbackFailedLoadLocked" not in fn_bodies:
    errors.append(f"{reg_path}: missing `fn rollbackFailedLoadLocked`")
else:
    rb_line, rb_body = fn_bodies["rollbackFailedLoadLocked"]
    if "phase_state.load(.acquire) == .building" not in rb_body:
        errors.append(
            f"{reg_path}:{rb_line}: rollbackFailedLoadLocked must assert phase == .building"
        )

# Verify teardown / deallocation of registry-owned structures is strictly confined
# to `shutdown()` (contents) and `deinit()` (struct).
only_in_shutdown = [
    (r"\bself\.ops\.deinit\s*\(", "self.ops.deinit"),
    (r"\bself\.plugins\.deinit\s*\(", "self.plugins.deinit"),
    (r"\bself\.allocator\.free\s*\(\s*p\.(?:path|name|version|vendor|endpoint|entry_symbol)\s*\)", "LoadedPlugin field free"),
]

only_in_deinit = [
    (r"\bself\.allocator\.destroy\s*\(\s*self\s*\)", "self.allocator.destroy(self)"),
]

only_in_rollback = [
    (r"\bself\.ops\.(?:orderedRemoveAt|fetchRemove|swapRemove|remove)\s*\(", "self.ops removal"),
]

name_z_free_re = re.compile(r"\bself\.allocator\.free\s*\(\s*(?:ent\.)?name_z\s*\)")

for fn_name, (start_line, body) in fn_bodies.items():
    for pat, label in only_in_shutdown:
        if fn_name != "shutdown" and re.search(pat, body):
            errors.append(
                f"{reg_path}:{start_line}: `{label}` is only allowed inside `shutdown`, found in `{fn_name}`"
            )
    for pat, label in only_in_deinit:
        if fn_name != "deinit" and re.search(pat, body):
            errors.append(
                f"{reg_path}:{start_line}: `{label}` is only allowed inside `deinit`, found in `{fn_name}`"
            )
    for pat, label in only_in_rollback:
        if fn_name != "rollbackFailedLoadLocked" and re.search(pat, body):
            errors.append(
                f"{reg_path}:{start_line}: `{label}` is only allowed inside `rollbackFailedLoadLocked`, found in `{fn_name}`"
            )
    if name_z_free_re.search(body) and fn_name not in {
        "shutdown",
        "rollbackFailedLoadLocked",
        "registerOpWithOwnerLocked",
    }:
        errors.append(
            f"{reg_path}:{start_line}: freeing op `name_z` is only allowed in `shutdown` / build rollback / OOM errdefer, found in `{fn_name}`"
        )

if re.search(r"\bpub\s+fn\s+(?:enterReader|leaveReader|enterFrozenReader)\b", code):
    errors.append(f"{reg_path}: enterReader/leaveReader/enterFrozenReader must remain private")

backend_code = strip_comments(backend_reg_path.read_text(encoding="utf-8"))
backend_fns: dict[str, tuple[int, str]] = {}
for m in fn_header_re.finditer(backend_code):
    fn_name = m.group(1)
    brace_pos = backend_code.find("{", m.end())
    if brace_pos == -1:
        continue
    depth = 0
    end_pos = brace_pos
    for idx in range(brace_pos, len(backend_code)):
        ch = backend_code[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_pos = idx + 1
                break
    backend_fns[fn_name] = (backend_code[: m.start()].count("\n") + 1, backend_code[brace_pos:end_pos])

if "loadBackendPlugin" not in backend_fns:
    errors.append(f"{backend_reg_path}: missing `fn loadBackendPlugin`")
else:
    lb_line, lb_body = backend_fns["loadBackendPlugin"]
    if "Error.AlreadyLoaded" not in lb_body:
        errors.append(f"{backend_reg_path}:{lb_line}: loadBackendPlugin missing write-once `Error.AlreadyLoaded` guard on g_c_vtables")

if errors:
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    sys.exit(1)

print("OK: registry lifecycle static invariants passed (shutdown+deinit-only free, zero dlclose, zero catch-swallow, write-once backend slots).")
PY
