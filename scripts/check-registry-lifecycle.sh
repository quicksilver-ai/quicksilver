#!/usr/bin/env bash
set -euo pipefail
# Static registry lifecycle audit (#263/#264, Rev 4 + Option B).
cd "$(dirname "$0")/.."
# shellcheck source=scripts/ci/test-lib.sh
source "$PWD/scripts/ci/test-lib.sh"

python3 - <<'PY'
import re
import sys
from pathlib import Path

root = Path.cwd()
reg_path = root / "src" / "ext" / "plugin_registry.zig"
backend_reg_path = root / "src" / "backend" / "registry.zig"
c_abi_path = root / "src" / "mlx_compat" / "c_abi.zig"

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


def extract_fns(src: str) -> dict[str, tuple[int, str]]:
    fn_header_re = re.compile(r"(?m)^\s*(?:pub\s+)?(?:export\s+)?fn\s+([A-Za-z0-9_]+)\s*\(")
    out: dict[str, tuple[int, str]] = {}
    for m in fn_header_re.finditer(src):
        fn_name = m.group(1)
        brace_pos = src.find("{", m.end())
        if brace_pos == -1:
            continue
        depth = 0
        end_pos = brace_pos
        for idx in range(brace_pos, len(src)):
            ch = src[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_pos = idx + 1
                    break
        start_line = src[: m.start()].count("\n") + 1
        out[fn_name] = (start_line, src[brace_pos:end_pos])
    return out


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
    (r"\btls_load\b", "tls_load must remain deleted (Option B)"),
    (r"\bLoadContext\b", "LoadContext must remain deleted (Option B)"),
    (r"\bLoadedPlugin\b", "LoadedPlugin must remain deleted (Option B)"),
    (r"\bQsHostApi\b", "QsHostApi must remain deleted (Option B)"),
    (r"\bQsPluginInfo\b", "QsPluginInfo must remain deleted (Option B)"),
    (r"\bqs_plugin_init\b", "qs_plugin_init must remain deleted (Option B)"),
    (r"\bloadPlugin\b", "loadPlugin must remain deleted (Option B)"),
    (r"\bcatch\s*\{\s*\}", "empty `catch {}` is forbidden in plugin_registry.zig"),
    (r"\bcatch\s+continue\b", "`catch continue` is forbidden in plugin_registry.zig"),
]

for pat, msg in forbidden_patterns:
    for m in re.finditer(pat, code):
        lineno = code[: m.start()].count("\n") + 1
        errors.append(f"{reg_path}:{lineno}: {msg}")

fn_bodies = extract_fns(code)

if "shutdown" not in fn_bodies:
    errors.append(f"{reg_path}: missing `fn shutdown`")
if "deinit" not in fn_bodies:
    errors.append(f"{reg_path}: missing `fn deinit`")
if "destroy" in fn_bodies:
    errors.append(f"{reg_path}: `fn destroy` must be named `deinit`")

# Verify teardown / deallocation of registry-owned structures is strictly confined
# to `shutdown()` (contents) and `deinit()` (struct).
only_in_shutdown = [
    (r"\bself\.ops\.deinit\s*\(", "self.ops.deinit"),
]

only_in_deinit = [
    (r"\bself\.allocator\.destroy\s*\(\s*self\s*\)", "self.allocator.destroy(self)"),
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
    if name_z_free_re.search(body) and fn_name not in {"shutdown", "registerOp"}:
        errors.append(
            f"{reg_path}:{start_line}: freeing op `name_z` is only allowed in `shutdown` / OOM errdefer, found in `{fn_name}`"
        )

if re.search(r"\bpub\s+fn\s+(?:enterReader|leaveReader|enterFrozenReader|isClosed)\b", code):
    errors.append(f"{reg_path}: enterReader/leaveReader/enterFrozenReader/isClosed must remain private")

# Verify `qs_ext_shutdown` closes the registry BEFORE calling `mlx.shutdown()` (owners-audit).
c_abi_code = strip_comments(c_abi_path.read_text(encoding="utf-8"))
c_abi_fns = extract_fns(c_abi_code)
if "qs_ext_shutdown" not in c_abi_fns or "implShutdown" not in c_abi_fns:
    errors.append(f"{c_abi_path}: missing `qs_ext_shutdown` / `implShutdown`")
else:
    qsh_line, qsh_body = c_abi_fns["qs_ext_shutdown"]
    if "implShutdown" not in qsh_body:
        errors.append(f"{c_abi_path}:{qsh_line}: qs_ext_shutdown must delegate to implShutdown")
    sh_line, sh_body = c_abi_fns["implShutdown"]
    reg_pos = sh_body.find("shutdownGlobalRegistry")
    mlx_positions = [m.start() for m in re.finditer(r"\bmlx\.shutdown\b", sh_body)]
    if reg_pos == -1 or len(mlx_positions) != 1 or reg_pos > mlx_positions[0]:
        errors.append(
            f"{c_abi_path}:{sh_line}: implShutdown must call shutdownGlobalRegistry() BEFORE a single mlx.shutdown()"
        )
    else:
        # Also verify mlx.shutdown() is NOT inside shutdownGlobalRegistry()'s catch/error block (kills s2).
        catch_idx = sh_body.find("catch", reg_pos)
        if catch_idx != -1 and catch_idx < mlx_positions[0]:
            brace_open = sh_body.find("{", catch_idx)
            if brace_open != -1:
                depth = 0
                brace_close = -1
                for idx in range(brace_open, len(sh_body)):
                    if sh_body[idx] == "{":
                        depth += 1
                    elif sh_body[idx] == "}":
                        depth -= 1
                        if depth == 0:
                            brace_close = idx
                            break
                if brace_close != -1 and mlx_positions[0] < brace_close:
                    errors.append(
                        f"{c_abi_path}:{sh_line}: implShutdown must not call mlx.shutdown() inside the shutdownGlobalRegistry() catch branch"
                    )

backend_code = strip_comments(backend_reg_path.read_text(encoding="utf-8"))
backend_fns = extract_fns(backend_code)

if "loadBackendPlugin" not in backend_fns:
    errors.append(f"{backend_reg_path}: missing `fn loadBackendPlugin`")
else:
    lb_line, lb_body = backend_fns["loadBackendPlugin"]
    if "Error.AlreadyLoaded" not in lb_body:
        errors.append(
            f"{backend_reg_path}:{lb_line}: loadBackendPlugin missing write-once `Error.AlreadyLoaded` guard on g_c_vtables"
        )

if errors:
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    sys.exit(1)

print("OK: registry lifecycle static invariants passed (shutdown+deinit-only free, Option B zero dynamic plugin loading, registry-before-mlx shutdown, zero dlclose, zero catch-swallow, write-once backend slots).")
PY
