#!/usr/bin/env bash
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
#
# Single-owner shell helpers for Quicksilver ready-built package scripts
# (`scripts/package-qpk.sh`, `scripts/package-quickmetal.sh`, `scripts/package-qsrv.sh`).
#
# Core binary header, Mach-O minos, and `.sha256` sidecar helpers use only POSIX shell +
# `od` + `awk` + `shasum`/`sha256sum` (no `python3` or `file`) so minimal-PATH tests
# (such as `scripts/test-package-qpk.sh`) run without extra host tools.

# Returns 0 if `path` contains a `..` path component (matches `binary_inspect.zig` `hasDotDotSegment`).
qs_pkg_has_dotdot_segment() {
  local p="$1"
  case "$p" in
    ".."|"../"*|*"/.."|*"/../"*) return 0 ;;
    *) return 1 ;;
  esac
}

# Verifies Mach-O / ELF binary header bytes against an expected target kind:
#   darwin-arm64          Mach-O 64-bit arm64 (any filetype)
#   darwin-arm64-execute  Mach-O 64-bit arm64 MH_EXECUTE (filetype 2)
#   darwin-arm64-dylib    Mach-O 64-bit arm64 MH_DYLIB (filetype 6)
#   linux-arm64           ELF 64-bit LSB aarch64
#   linux-x86_64          ELF 64-bit LSB x86_64
qs_pkg_verify_binary_header() {
  local caller="$1" bin="$2" target="$3" raw=""
  raw="$(od -An -tx1 -N 20 -- "$bin")"
  raw="${raw//$'\n'/ }"
  local -a b=()
  read -r -a b <<< "$raw"
  if [[ "${#b[@]}" -lt 20 ]]; then
    echo "${caller}: ${bin} is too small for a ${target} executable (${#b[@]} bytes)" >&2
    return 1
  fi
  case "$target" in
    darwin-arm64)
      if [[ "${b[0]}${b[1]}${b[2]}${b[3]}" == "cffaedfe" ]] && [[ "${b[4]}${b[5]}${b[6]}${b[7]}" == "0c000001" ]]; then
        echo "${bin}: Mach-O 64-bit arm64"
        return 0
      fi
      ;;
    darwin-arm64-execute)
      if [[ "${b[0]}${b[1]}${b[2]}${b[3]}" == "cffaedfe" ]] &&
         [[ "${b[4]}${b[5]}${b[6]}${b[7]}" == "0c000001" ]] &&
         [[ "${b[12]}${b[13]}${b[14]}${b[15]}" == "02000000" ]]; then
        echo "${bin}: Mach-O 64-bit arm64 MH_EXECUTE"
        return 0
      fi
      ;;
    darwin-arm64-dylib)
      if [[ "${b[0]}${b[1]}${b[2]}${b[3]}" == "cffaedfe" ]] &&
         [[ "${b[4]}${b[5]}${b[6]}${b[7]}" == "0c000001" ]] &&
         [[ "${b[12]}${b[13]}${b[14]}${b[15]}" == "06000000" ]]; then
        echo "${bin}: Mach-O 64-bit arm64 MH_DYLIB"
        return 0
      fi
      ;;
    linux-arm64)
      if [[ "${b[0]}${b[1]}${b[2]}${b[3]}${b[4]}${b[5]}" == "7f454c460201" ]] && [[ "${b[18]}${b[19]}" == "b700" ]]; then
        echo "${bin}: ELF 64-bit LSB aarch64"
        return 0
      fi
      ;;
    linux-x86_64)
      if [[ "${b[0]}${b[1]}${b[2]}${b[3]}${b[4]}${b[5]}" == "7f454c460201" ]] && [[ "${b[18]}${b[19]}" == "3e00" ]]; then
        echo "${bin}: ELF 64-bit LSB x86_64"
        return 0
      fi
      ;;
    *)
      echo "${caller}: unknown binary header target '${target}'" >&2
      return 1
      ;;
  esac
  echo "${caller}: ${bin} header does not match expected ${target} executable (bytes: ${b[*]})" >&2
  return 1
}

# Verifies Mach-O `LC_BUILD_VERSION` `minos` against `expected_minos` using `op` (`eq` or `le`).
# Optionally accepts pre-captured `otool -l` output in `$6` to avoid running `otool -l` twice.
qs_pkg_verify_macho_minos() {
  local caller="$1" label="$2" bin="$3" op="$4" expected="$5" otool_out="${6:-}"
  if [[ -z "$otool_out" ]]; then
    otool_out="$(otool -l "$bin")"
  fi
  local minos=""
  minos="$(awk '/cmd LC_BUILD_VERSION/,/ntools/ { if ($1 == "minos") { print $2; exit } }' <<< "$otool_out")"
  case "$op" in
    eq)
      if [[ "$minos" != "$expected" ]]; then
        echo "${caller}: ${label} minos is '${minos:-missing}', expected '${expected}'" >&2
        return 1
      fi
      echo "${label}: minos ${minos}"
      ;;
    le)
      if [[ -z "$minos" ]] || [[ ! "$minos" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]]; then
        echo "${caller}: ${label} minos is '${minos:-missing}', expected <= '${expected}'" >&2
        return 1
      fi
      if ! awk -v got="$minos" -v want="$expected" '
        BEGIN {
          ng = split(got, g, ".")
          nw = split(want, w, ".")
          for (i = 1; i <= 3; i++) {
            gv = (i <= ng) ? g[i] + 0 : 0
            wv = (i <= nw) ? w[i] + 0 : 0
            if (gv < wv) exit 0
            if (gv > wv) exit 1
          }
          exit 0
        }
      '; then
        echo "${caller}: ${label} LC_BUILD_VERSION minos is '${minos}', exceeds min_os '${expected}'" >&2
        return 1
      fi
      echo "${label}: minos ${minos} (<= ${expected})"
      ;;
    *)
      echo "${caller}: invalid minos comparison op '${op}' (expected eq or le)" >&2
      return 1
      ;;
  esac
}

# Internal single-owner Mach-O hygiene checks shared by dylib and executable packagers:
# - `otool -L` dependencies (excluding optional `self_id`) have no `..` segment and start
#   with `/usr/lib/` or `/System/Library/Frameworks/`
# - `LC_BUILD_VERSION` `minos` satisfies `minos_op` (`eq` or `le`) against `expected_minos`
# - `LC_RPATH` entries are restricted to `@loader_path`, `@loader_path/*`,
#   `@executable_path`, or `@executable_path/*` (matching `isAllowedMachoRpath`)
# - `LC_CODE_SIGNATURE` load command is present and `codesign --verify --strict` passes (D1)
_qs_pkg_verify_macho_common_hygiene() {
  local caller="$1" label="$2" bin="$3" self_id="$4" minos_op="$5" expected_minos="$6" allow_adhoc_sign="$7"

  local bad_deps=0 dep_line="" dep=""
  while IFS= read -r dep_line; do
    dep="${dep_line%% (*}"
    dep="$(awk '{$1=$1; print}' <<< "$dep")"
    [[ -z "$dep" ]] && continue
    if [[ -n "$self_id" && "$dep" == "$self_id" ]]; then
      continue
    fi
    if qs_pkg_has_dotdot_segment "$dep"; then
      echo "${caller}: forbidden non-system dylib dependency: ${dep}" >&2
      bad_deps=1
      continue
    fi
    case "$dep" in
      /usr/lib/*|/System/Library/Frameworks/*) ;;
      *)
        echo "${caller}: forbidden non-system dylib dependency: ${dep}" >&2
        bad_deps=1
        ;;
    esac
  done < <(otool -L "$bin" | tail -n +2)
  [[ "$bad_deps" -eq 0 ]] || return 1
  echo "${label}: otool -L clean (system libs/frameworks only)"

  local otool_l_out=""
  otool_l_out="$(otool -l "$bin")"
  qs_pkg_verify_macho_minos "$caller" "$label" "$bin" "$minos_op" "$expected_minos" "$otool_l_out"

  local bad_rpaths=0 rpath_val=""
  while IFS= read -r rpath_val; do
    [[ -z "$rpath_val" ]] && continue
    case "$rpath_val" in
      @loader_path|@loader_path/*|@executable_path|@executable_path/*) ;;
      *)
        echo "${caller}: forbidden LC_RPATH entry: ${rpath_val}" >&2
        bad_rpaths=1
        ;;
    esac
  done < <(awk '/cmd LC_RPATH/,/path / { if ($1 == "path") print $2 }' <<< "$otool_l_out")
  [[ "$bad_rpaths" -eq 0 ]] || return 1

  if [[ "$allow_adhoc_sign" == "1" ]] && ! grep -Fq "cmd LC_CODE_SIGNATURE" <<< "$otool_l_out"; then
    codesign --force --sign - "$bin"
    otool_l_out="$(otool -l "$bin")"
  fi
  if ! grep -Fq "cmd LC_CODE_SIGNATURE" <<< "$otool_l_out"; then
    echo "${caller}: missing LC_CODE_SIGNATURE load command" >&2
    return 1
  fi
  codesign --verify --strict "$bin"
  echo "${label}: LC_CODE_SIGNATURE verified (ad-hoc D1)"
}

# Verifies Mach-O dylib hygiene matching `#1735` `packages/quickpack/src/binary_inspect.zig`:
# - `LC_ID_DYLIB` equals `expected_id` (and has no `..` segment)
# - `otool -L`, `LC_BUILD_VERSION` `minos`, `LC_RPATH`, and `LC_CODE_SIGNATURE`
qs_pkg_verify_macho_dylib_hygiene() {
  local caller="$1" label="$2" bin="$3" expected_id="$4" minos_op="$5" expected_minos="$6"

  local actual_id=""
  actual_id="$(otool -D "$bin" | sed -n '2p' | awk '{print $1}')"
  if [[ "$actual_id" != "$expected_id" ]] || qs_pkg_has_dotdot_segment "$actual_id"; then
    echo "${caller}: LC_ID_DYLIB is '${actual_id:-missing}', expected '${expected_id}'" >&2
    return 1
  fi
  echo "${label}: LC_ID_DYLIB ${actual_id}"

  _qs_pkg_verify_macho_common_hygiene "$caller" "$label" "$bin" "$expected_id" "$minos_op" "$expected_minos" 0
}

# Verifies Mach-O executable hygiene matching `#1735` `packages/quickpack/src/binary_inspect.zig`:
# - `otool -L`, `LC_BUILD_VERSION` `minos`, `LC_RPATH`, and `LC_CODE_SIGNATURE` (ad-hoc D1)
qs_pkg_verify_macho_exec_hygiene() {
  local caller="$1" label="$2" bin="$3" minos_op="$4" expected_minos="$5"
  _qs_pkg_verify_macho_common_hygiene "$caller" "$label" "$bin" "" "$minos_op" "$expected_minos" 1
}

# Writes `<archive_name>.sha256` inside `<dir>` using `sha256sum` or `shasum -a 256`.
qs_pkg_write_sha256_sidecar() {
  local dir="$1" archive="$2"
  (
    cd "$dir"
    if command -v sha256sum >/dev/null 2>&1; then
      sha256sum "$archive" > "${archive}.sha256"
    else
      shasum -a 256 "$archive" > "${archive}.sha256"
    fi
  )
}

# Packs a deterministic flat-root `.tar.gz` (uid=0, gid=0, mtime=0, sorted paths, no symlinks).
qs_pkg_pack_deterministic_tar_gz() {
  local caller="$1" pkg_root="$2" out_path="$3"
  python3 - "$caller" "$pkg_root" "$out_path" <<'PY'
import gzip, os, stat, sys, tarfile

caller, pkg_root, out_path = sys.argv[1], sys.argv[2], sys.argv[3]

entries = []
for dirpath, dirnames, filenames in os.walk(pkg_root):
    dirnames.sort()
    filenames.sort()
    for fname in filenames:
        full = os.path.join(dirpath, fname)
        st = os.lstat(full)
        if not stat.S_ISREG(st.st_mode):
            print(f"{caller}: refusing non-regular staged file: {full}", file=sys.stderr)
            sys.exit(1)
        rel = os.path.relpath(full, pkg_root).replace(os.sep, "/")
        entries.append((rel, full, st))

entries.sort(key=lambda x: x[0])

with open(out_path, "wb") as raw_f:
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
        with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            for rel, full, st in entries:
                ti = tarfile.TarInfo(name=rel)
                ti.size = st.st_size
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                ti.mode = 0o755 if (st.st_mode & 0o111) else 0o644
                with open(full, "rb") as src:
                    tf.addfile(ti, src)
PY
}

# Verifies that `<extracted>` contains EXACTLY the expected regular files (zero missing,
# zero extra files, zero symlinks/special files) and every file matches `<pkg_root>` byte-for-byte.
qs_pkg_verify_extracted_exact() {
  local caller="$1" pkg_root="$2" extracted="$3"
  shift 3
  python3 - "$caller" "$pkg_root" "$extracted" "$@" <<'PY'
import filecmp, os, stat, sys

caller, pkg_root, extracted = sys.argv[1], sys.argv[2], sys.argv[3]
expected = sorted(sys.argv[4:])
found = []

for dirpath, dirnames, filenames in os.walk(extracted):
    dirnames.sort()
    filenames.sort()
    for dname in dirnames:
        dfull = os.path.join(dirpath, dname)
        if os.path.islink(dfull):
            print(f"{caller}: refusing symlink directory in extracted archive: {dfull}", file=sys.stderr)
            sys.exit(1)
    for fname in filenames:
        full = os.path.join(dirpath, fname)
        st = os.lstat(full)
        if not stat.S_ISREG(st.st_mode):
            print(f"{caller}: refusing non-regular entry in extracted archive: {full}", file=sys.stderr)
            sys.exit(1)
        rel = os.path.relpath(full, extracted).replace(os.sep, "/")
        found.append(rel)

found.sort()
if found != expected:
    print(f"{caller}: extracted file list mismatch: got {found}, expected {expected}", file=sys.stderr)
    sys.exit(1)

for rel in expected:
    if not filecmp.cmp(os.path.join(pkg_root, rel), os.path.join(extracted, rel), shallow=False):
        print(f"{caller}: extracted file differs from staged copy: {rel}", file=sys.stderr)
        sys.exit(1)
PY
}

# Verifies that every dependency declared in a ready-built package's `quickpack.yaml`
# is either marked `source_only: true` (build-time only; skipped on ready-built install)
# or resolvable by an end user (#1784 PR B):
#   - Refuses `source_only: true` outside `libs:` / `kernels:`
#   - Refuses non-`source_only` `source: path` dependencies
#   - Refuses non-`source_only` `github:quicksilver-ai/quicksilver` monorepo `subdir:` deps
#     whose target manifest does not declare `publish: true`
#   - Refuses non-`source_only` `github`/`git` dependencies missing both `version:` and `rev:`
qs_pkg_verify_prebuilt_manifest_deps() {
  local caller="$1" manifest_path="$2" repo_root="${3:-.}"
  python3 - "$caller" "$manifest_path" "$repo_root" <<'PY'
import os, re, sys

caller, manifest_path, repo_root = sys.argv[1], sys.argv[2], sys.argv[3]
dep_sections = {"libs", "kernels", "backends", "models", "weights", "dependencies"}

with open(manifest_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

deps = []  # (section, name, fields_dict)
cur_sec = None
cur_dep = None
cur_fields = {}

def flush():
    global cur_dep, cur_fields
    if cur_sec is not None and cur_dep is not None:
        deps.append((cur_sec, cur_dep, cur_fields))
    cur_dep = None
    cur_fields = {}

for raw in lines:
    stripped = raw.split("#", 1)[0].rstrip("\r\n")
    if not stripped.strip():
        continue
    indent = len(stripped) - len(stripped.lstrip(" "))
    content = stripped.strip()
    if indent == 0:
        flush()
        if content.endswith(":"):
            sec = content[:-1].strip()
            cur_sec = sec if sec in dep_sections else None
        else:
            cur_sec = None
    elif cur_sec is not None and indent == 2 and content.endswith(":"):
        flush()
        cur_dep = content[:-1].strip().strip('"').strip("'")
        cur_fields = {}
    elif cur_sec is not None and cur_dep is not None and indent == 4 and ":" in content:
        k, v = content.split(":", 1)
        cur_fields[k.strip()] = v.strip().strip('"').strip("'")
flush()

def target_declares_publish_true(subdir: str) -> bool:
    target_manifest = os.path.join(repo_root, subdir, "quickpack.yaml")
    if not os.path.isfile(target_manifest):
        return False
    in_pkg = False
    with open(target_manifest, "r", encoding="utf-8") as tf:
        for r in tf:
            s = r.split("#", 1)[0].rstrip("\r\n")
            if not s.strip():
                continue
            ind = len(s) - len(s.lstrip(" "))
            c = s.strip()
            if ind == 0:
                in_pkg = (c == "package:")
            elif in_pkg and ind == 2 and c.startswith("publish:"):
                val = c.split(":", 1)[1].strip().lower()
                return val == "true"
    return False

errors = []
for sec, name, fields in deps:
    so_raw = fields.get("source_only", "false").lower()
    is_source_only = (so_raw == "true")
    if is_source_only:
        if sec not in ("libs", "kernels"):
            errors.append(f"{sec}.{name}: source_only: true is only valid under libs: or kernels:")
        continue

    src = fields.get("source", "")
    if src == "path" or src.startswith("path:"):
        errors.append(f"{sec}.{name}: local path dependency in ready-built manifest must be marked source_only: true or published")
        continue
    if src in ("github", "git") or src.startswith(("github:", "git+")):
        has_pin = bool(fields.get("version") or fields.get("rev") or ("@" in src))
        if not has_pin:
            errors.append(f"{sec}.{name}: unpinned {src} dependency in ready-built manifest is not user-resolvable")
        repo = fields.get("repo", "")
        subdir = fields.get("subdir", "")
        if src.startswith("github:"):
            rest = src[len("github:"):].split("@", 1)[0]
            if "//" in rest:
                repo, subdir = rest.split("//", 1)
            else:
                repo = rest
        if repo == "quicksilver-ai/quicksilver" and subdir:
            if not target_declares_publish_true(subdir):
                errors.append(
                    f"{sec}.{name}: monorepo subdir '{subdir}' does not declare publish: true; "
                    f"mark source_only: true if build-time only or publish it independently"
                )

if errors:
    for e in errors:
        print(f"{caller}: {manifest_path}: {e}", file=sys.stderr)
    sys.exit(1)
PY
}
