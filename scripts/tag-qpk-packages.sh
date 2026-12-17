#!/usr/bin/env bash
# Discover, validate and tag every Quickpack package manifest.
#
#   scripts/tag-qpk-packages.sh --check [--root <dir>]
#   scripts/tag-qpk-packages.sh [--dry-run] [--root <dir>] [--repo <git_dir>]
#   scripts/tag-qpk-packages.sh --apply [--root <dir>] [--repo <git_dir>]
#
# The qpk publish --dry-run security and license check always runs before tags are
# planned or created. `--skip-publish-check` is refused with `--apply`; in dry-run
# it prints that the result is unverified and exits non-zero unless the explicit
# test-only `--allow-skip-publish-check-for-tests` flag is also set.
#
# Tags are `<name>@<version>` for every package, including the root package.
# The script never pushes tags; it prints the exact `git push origin <tags...>`
# command for manual review.
set -euo pipefail
default_root=$(cd "$(dirname "$0")/.." && pwd)
exec python3 -I - "$default_root" "$@" <<'PY'
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

DEP_SECTIONS = ("backends", "weights", "kernels", "models", "libs", "assets", "dependencies")
SIBLING_REPO = "quicksilver-ai/quicksilver"
MANIFEST_NAME = "quickpack.yaml"
NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
IDENT_RE = re.compile(r"^[0-9A-Za-z-]+$")


class ManifestParseError(Exception):
    pass


def strip_comment(line):
    quote = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote:
            if quote == '"' and ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i]
        i += 1
    return line


def parse_scalar(raw):
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return json.loads(s)
        except ValueError:
            return s[1:-1]
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    return s


def split_key(txt):
    quote = None
    for i, ch in enumerate(txt):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
        elif ch == ":":
            key = txt[:i].strip()
            val = txt[i + 1:].strip()
            if len(key) >= 2 and key[0] == key[-1] and key[0] in ('"', "'"):
                key = key[1:-1]
            return key, val
    return None, None


def tokenize(text):
    lines = []
    for raw in text.splitlines():
        cleaned = strip_comment(raw)
        if not cleaned.strip():
            continue
        stripped = cleaned.lstrip(" ")
        indent = len(cleaned) - len(stripped)
        if "\t" in cleaned[:indent]:
            raise ManifestParseError("tab indentation is not supported")
        lines.append((indent, stripped.strip()))
    return lines


def parse_node(lines, i, indent):
    if i >= len(lines):
        return None, i
    if lines[i][1] == "-" or lines[i][1].startswith("- "):
        items = []
        while i < len(lines) and lines[i][0] == indent and (
            lines[i][1] == "-" or lines[i][1].startswith("- ")
        ):
            content = lines[i][1][1:].strip()
            i += 1
            if content:
                items.append(parse_scalar(content))
            while i < len(lines) and lines[i][0] > indent:
                i += 1
        return items, i
    mapping = {}
    while i < len(lines):
        ind, txt = lines[i]
        if ind < indent:
            break
        if ind > indent:
            i += 1
            continue
        if txt == "-" or txt.startswith("- "):
            break
        key, val = split_key(txt)
        if key is None:
            raise ManifestParseError("cannot parse YAML line: " + txt)
        i += 1
        if val == "":
            if i < len(lines) and lines[i][0] > indent:
                child, i = parse_node(lines, i, lines[i][0])
                mapping[key] = child
            else:
                mapping[key] = None
        elif val in ("|", "|-", "|+", ">", ">-", ">+"):
            block = []
            while i < len(lines) and lines[i][0] > indent:
                block.append(lines[i][1])
                i += 1
            mapping[key] = "\n".join(block)
        else:
            mapping[key] = parse_scalar(val)
    return mapping, i


def parse_manifest_text(text):
    lines = tokenize(text)
    if not lines:
        return {}
    doc, _ = parse_node(lines, 0, lines[0][0])
    if not isinstance(doc, dict):
        raise ManifestParseError("manifest root is not a mapping")
    return doc


def parse_semver(raw):
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if s[0] in ("v", "V"):
        s = s[1:]
    if not s:
        return None
    build = ""
    if "+" in s:
        s, build = s.split("+", 1)
        if not build:
            return None
        for seg in build.split("."):
            if not seg or not IDENT_RE.match(seg):
                return None
    pre = ""
    if "-" in s:
        s, pre = s.split("-", 1)
        if not pre:
            return None
        for seg in pre.split("."):
            if not seg or not IDENT_RE.match(seg):
                return None
            if seg.isdigit() and len(seg) > 1 and seg[0] == "0":
                return None
    parts = s.split(".")
    if len(parts) != 3:
        return None
    nums = []
    for part in parts:
        if not part or not part.isdigit():
            return None
        if len(part) > 1 and part[0] == "0":
            return None
        num = int(part)
        if num > 2**64 - 1:
            return None
        nums.append(num)
    canonical = "%d.%d.%d" % (nums[0], nums[1], nums[2])
    if pre:
        canonical += "-" + pre
    if build:
        canonical += "+" + build
    return canonical


def valid_name(name):
    if not isinstance(name, str):
        return False
    if not NAME_RE.match(name):
        return False
    if name.startswith("-") or name in (".", "..") or ".." in name:
        return False
    return True


def looks_like_local(spec):
    return (
        spec.startswith("path:")
        or spec.startswith("file:///")
        or (spec.startswith("file:") and not spec.startswith("file://"))
        or spec.startswith("./")
        or spec.startswith("../")
        or spec.startswith("/")
    )


URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def repo_base(repo):
    if not isinstance(repo, str):
        return ""
    r = repo.strip()
    lower = r.lower()
    if URL_SCHEME_RE.match(r):
        # scheme://[userinfo@]host[:port]/path
        rest = r.split("://", 1)[1]
        slash = rest.find("/")
        if slash < 0:
            return ""
        host_port = rest[:slash]
        if "@" in host_port:
            host_port = host_port.rsplit("@", 1)[1]
        host = host_port.split(":", 1)[0].lower()
        if host != "github.com":
            return ""
        r = rest[slash + 1:]
    elif lower.startswith("git@github.com:"):
        r = r[len("git@github.com:"):]
    elif lower.startswith("github.com/"):
        r = r[len("github.com/"):]
    if "//" in r:
        r = r.split("//", 1)[0]
    if r.endswith(".git"):
        r = r[:-4]
    return r.strip("/").lower()


def is_sibling_repo(repo):
    return repo_base(repo) == SIBLING_REPO


def is_floating_ref(ref):
    r = ref.strip()
    if r in ("main", "master", "HEAD"):
        return True
    if r.startswith("refs/heads/"):
        return True
    return False


def check_shorthand(spec):
    errors = []
    s = spec.strip()
    if not s:
        return ["empty dependency specification"]
    if looks_like_local(s):
        return ["local path dependency is not allowed in a released package"]
    if s.startswith("backend:"):
        rest = s[len("backend:"):]
        if "@" in rest:
            bname, ref = rest.rsplit("@", 1)
        else:
            bname, ref = rest, None
        if ref is None:
            if bname.strip() != "metal":
                errors.append("backend shorthand '%s' defaults to a floating sibling rev" % s)
        elif is_floating_ref(ref):
            errors.append("sibling dependency uses floating ref '%s'" % ref.strip())
        return errors
    if s.startswith("github:"):
        rest = s[len("github:"):]
        if "@" in rest:
            before, ref = rest.rsplit("@", 1)
        else:
            before, ref = rest, None
        ref_eff = ref if ref is not None else "main"
        if is_sibling_repo(before) and is_floating_ref(ref_eff):
            errors.append("sibling dependency uses floating ref '%s'" % ref_eff.strip())
        return errors
    if s.startswith("git+") or s.startswith("git:"):
        rest = s[4:]
        if "://" in rest:
            si = rest.index("://")
            slash = rest.find("/", si + 3)
            path_start = slash if slash >= 0 else len(rest)
        elif rest.startswith("git@"):
            colon = rest.find(":", 4)
            path_start = colon if colon >= 0 else len(rest)
        else:
            slash = rest.find("/")
            path_start = slash if slash >= 0 else None
        at = -1
        if path_start is not None and path_start < len(rest):
            local_at = rest.find("@", path_start)
            # Match the last '@' after the path start, as the manifest parser does.
            while local_at >= 0:
                at = local_at
                local_at = rest.find("@", local_at + 1)
        before_ref = rest[:at] if at >= 0 else rest
        base = before_ref
        if path_start is not None:
            ds = base.find("//", path_start)
            if ds >= 0:
                base = base[:ds]
        if is_sibling_repo(base):
            ref = rest[at + 1:] if at >= 0 else "HEAD"
            if is_floating_ref(ref):
                errors.append("sibling dependency uses floating ref '%s'" % ref.strip())
        return errors
    if s.startswith("hf://"):
        return errors
    errors.append("unrecognized dependency shorthand '%s'" % s)
    return errors


def check_manifest(rel, text):
    errors = []
    try:
        doc = parse_manifest_text(text)
    except ManifestParseError as exc:
        return None, ["%s: %s" % (rel, exc)]
    pkg = doc.get("package")
    if not isinstance(pkg, dict):
        return None, ["%s: missing 'package' mapping" % rel]
    name = pkg.get("name")
    if not valid_name(name):
        errors.append("%s: invalid package.name '%s'" % (rel, name))
    raw_ver = pkg.get("version")
    ver = parse_semver(raw_ver)
    if ver is None:
        errors.append("%s: invalid SemVer package.version '%s'" % (rel, raw_ver))
    lic = pkg.get("license")
    if not isinstance(lic, str) or lic.strip() != "Apache-2.0":
        errors.append("%s: package.license must be Apache-2.0 (found '%s')" % (rel, lic))
    for section in DEP_SECTIONS:
        if section not in doc or doc[section] is None:
            continue
        deps = doc[section]
        if not isinstance(deps, dict):
            errors.append("%s: '%s:' must be a mapping" % (rel, section))
            continue
        for dep_name, spec in deps.items():
            loc = "%s: %s.%s" % (rel, section, dep_name)
            if not valid_name(dep_name):
                errors.append("%s: invalid dependency name" % loc)
                continue
            if isinstance(spec, str):
                for msg in check_shorthand(spec):
                    errors.append("%s: %s" % (loc, msg))
                continue
            if not isinstance(spec, dict):
                errors.append("%s: invalid dependency specification" % loc)
                continue
            source = spec.get("source")
            if source is not None:
                if not isinstance(source, str):
                    errors.append("%s: source must be a string" % loc)
                    continue
                s = source.strip()
                sl = s.lower()
                if sl in ("path", "local"):
                    errors.append("%s: source: path is not allowed in a released package" % loc)
                    continue
                if looks_like_local(s):
                    errors.append("%s: local path source '%s' is not allowed in a released package" % (loc, s))
                    continue
                if s.startswith(("github:", "backend:", "git+", "git:", "hf://")):
                    for msg in check_shorthand(s):
                        errors.append("%s: %s" % (loc, msg))
                    continue
                if sl not in ("github", "gh", "git", "url", "https", "http", "hf", "huggingface"):
                    errors.append("%s: unrecognized dependency source '%s'" % (loc, s))
                    continue
            elif "path" in spec:
                errors.append("%s: path dependency is not allowed in a released package" % loc)
                continue
            repo = spec.get("repo")
            sibling = is_sibling_repo(repo)
            url = spec.get("url")
            if isinstance(url, str) and is_sibling_repo(url):
                sibling = True
            rev = spec.get("rev")
            if sibling:
                if rev is not None:
                    if not isinstance(rev, str):
                        errors.append("%s: rev must be a string" % loc)
                    elif is_floating_ref(rev):
                        errors.append("%s: sibling dependency uses floating rev '%s'" % (loc, rev.strip()))
                elif spec.get("version") is None and spec.get("tag") is None:
                    errors.append("%s: sibling dependency must declare version or tag (implicit rev is floating)" % loc)
    info = None
    if valid_name(name) and ver is not None:
        info = {"rel": rel, "name": name, "version": ver, "tag": "%s@%s" % (name, ver)}
    return info, errors


def discover(root):
    entries = []
    errors = []
    root_manifest = root / MANIFEST_NAME
    if not root_manifest.is_file():
        errors.append(".: missing %s" % MANIFEST_NAME)
    else:
        entries.append((".", root_manifest))
    packages_dir = root / "packages"
    if packages_dir.is_dir():
        for p in sorted(packages_dir.iterdir(), key=lambda x: x.name):
            if p.name == "backends" or not p.is_dir():
                continue
            rel = "packages/%s" % p.name
            m = p / MANIFEST_NAME
            if not m.is_file():
                errors.append("%s: missing %s" % (rel, MANIFEST_NAME))
            else:
                entries.append((rel, m))
        backends_dir = packages_dir / "backends"
        if backends_dir.is_dir():
            for p in sorted(backends_dir.iterdir(), key=lambda x: x.name):
                if not p.is_dir():
                    continue
                rel = "packages/backends/%s" % p.name
                m = p / MANIFEST_NAME
                if not m.is_file():
                    errors.append("%s: missing %s" % (rel, MANIFEST_NAME))
                else:
                    entries.append((rel, m))
    return entries, errors


def run_git(repo, args, isolate):
    cmd = ["git", "-C", str(repo)]
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    if isolate:
        cmd += [
            "-c", "commit.gpgsign=false",
            "-c", "tag.gpgsign=false",
            "-c", "user.name=quickpack-release",
            "-c", "user.email=quickpack-release@example.invalid",
        ]
        for key in list(env):
            if key.startswith(("GIT_CONFIG_", "GIT_AUTHOR_", "GIT_COMMITTER_")):
                env.pop(key, None)
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_CONFIG_GLOBAL"] = "/dev/null"
        env["GIT_AUTHOR_NAME"] = env["GIT_COMMITTER_NAME"] = "quickpack-release"
        env["GIT_AUTHOR_EMAIL"] = env["GIT_COMMITTER_EMAIL"] = "quickpack-release@example.invalid"
    cmd += args
    return subprocess.run(cmd, env=env, text=True, capture_output=True)


def resolve_qpk(root):
    env_qpk = os.environ.get("QPK")
    if env_qpk:
        return env_qpk
    candidate = root / "zig-out" / "bin" / "qpk"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return shutil.which("qpk")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--skip-publish-check", action="store_true")
    parser.add_argument("--allow-skip-publish-check-for-tests", action="store_true")
    args = parser.parse_args(sys.argv[2:])
    default_root = Path(sys.argv[1]).resolve()
    if args.check and (args.apply or args.dry_run):
        parser.error("--check cannot be combined with --apply or --dry-run")
    if args.apply and args.dry_run:
        parser.error("--apply and --dry-run are mutually exclusive")
    if args.allow_skip_publish_check_for_tests and not args.skip_publish_check:
        parser.error("--allow-skip-publish-check-for-tests requires --skip-publish-check")
    if args.skip_publish_check and args.apply:
        print("error: --skip-publish-check is refused with --apply: the publish security and license check must pass before tagging", file=sys.stderr)
        return 1
    if args.skip_publish_check and args.check:
        parser.error("--skip-publish-check cannot be combined with --check")
    root = (args.root if args.root is not None else default_root).resolve()
    if not root.is_dir():
        print("error: root directory not found: %s" % root, file=sys.stderr)
        return 1

    entries, errors = discover(root)
    packages = []
    seen_names = {}
    seen_tags = {}
    for rel, manifest_path in entries:
        try:
            text = manifest_path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append("%s: cannot read %s: %s" % (rel, MANIFEST_NAME, exc))
            continue
        info, perrors = check_manifest(rel, text)
        errors.extend(perrors)
        if info is None:
            continue
        if info["name"] in seen_names:
            errors.append("%s: duplicate package name '%s' (also in %s)" % (rel, info["name"], seen_names[info["name"]]))
        else:
            seen_names[info["name"]] = rel
        if info["tag"] in seen_tags:
            errors.append("%s: duplicate tag '%s' (also in %s)" % (rel, info["tag"], seen_tags[info["tag"]]))
        else:
            seen_tags[info["tag"]] = rel
        packages.append(info)

    if errors:
        for err in errors:
            print("error: %s" % err, file=sys.stderr)
        return 1

    if args.check:
        for p in packages:
            print("ok %s (%s)" % (p["tag"], p["rel"]))
        print("tag-qpk-packages: %d package manifest(s) valid" % len(packages))
        return 0

    apply = args.apply
    if args.skip_publish_check:
        print("warning: publish check skipped; result is unverified", file=sys.stderr)
    if not args.skip_publish_check:
        qpk = resolve_qpk(root)
        if not qpk:
            print("error: qpk executable not found (set QPK or build zig-out/bin/qpk)", file=sys.stderr)
            return 1
        for p in packages:
            try:
                res = subprocess.run(
                    [qpk, "publish", p["rel"], "--dry-run"],
                    cwd=str(root),
                    text=True,
                    capture_output=True,
                )
            except OSError as exc:
                print("error: cannot run qpk publish --dry-run for %s: %s" % (p["tag"], exc), file=sys.stderr)
                return 1
            if res.returncode != 0:
                print("error: qpk publish --dry-run failed for %s" % p["tag"], file=sys.stderr)
                if res.stdout:
                    sys.stderr.write(res.stdout)
                if res.stderr:
                    sys.stderr.write(res.stderr)
                return 1
            print("publish-check %s: ok" % p["tag"])

    repo = (args.repo if args.repo is not None else root).resolve()
    if not repo.is_dir():
        print("error: repository directory not found: %s" % repo, file=sys.stderr)
        return 1
    isolate = os.path.realpath(repo) != os.path.realpath(root)

    head_res = run_git(repo, ["rev-parse", "--verify", "HEAD^{commit}"], isolate)
    if head_res.returncode != 0:
        detail = (head_res.stderr or head_res.stdout).strip()
        print("error: cannot resolve HEAD in %s%s" % (repo, (": " + detail) if detail else ""), file=sys.stderr)
        return 1
    head = head_res.stdout.strip()

    states = []
    conflict = False
    for p in packages:
        tag = p["tag"]
        peeled = run_git(repo, ["rev-parse", "--verify", "--quiet", "refs/tags/%s^{commit}" % tag], isolate)
        if peeled.returncode == 0:
            sha = peeled.stdout.strip()
            if sha == head:
                states.append((p, "skip", sha))
            else:
                conflict = True
                print("error: tag %s already exists at %s, not HEAD %s" % (tag, sha, head), file=sys.stderr)
        else:
            exists = run_git(repo, ["show-ref", "--verify", "--quiet", "refs/tags/%s" % tag], isolate)
            if exists.returncode == 0:
                conflict = True
                print("error: tag %s already exists but does not point to a commit" % tag, file=sys.stderr)
            else:
                states.append((p, "create", None))
    if conflict:
        return 1

    to_push = []
    if not apply:
        for p, state, _sha in states:
            if state == "skip":
                print("skip %s (already points at HEAD)" % p["tag"])
            else:
                print("would create %s -> %s" % (p["tag"], head))
                to_push.append(p["tag"])
    else:
        created = []
        for p, state, _sha in states:
            tag = p["tag"]
            if state == "skip":
                print("skip %s (already points at HEAD)" % tag)
                continue
            res = run_git(repo, ["tag", "-a", tag, "-m", "Release %s" % tag, head], isolate)
            ok = res.returncode == 0
            if ok:
                check = run_git(repo, ["rev-parse", "--verify", "--quiet", "refs/tags/%s^{commit}" % tag], isolate)
                ok = check.returncode == 0 and check.stdout.strip() == head
            if not ok:
                detail = (res.stderr or res.stdout).strip()
                print("error: failed to create annotated tag %s%s" % (tag, (": " + detail) if detail else ""), file=sys.stderr)
                for done_tag in reversed(created):
                    run_git(repo, ["tag", "-d", done_tag], isolate)
                return 1
            created.append(tag)
            to_push.append(tag)
            print("created annotated tag %s -> %s" % (tag, head))
    if to_push:
        print("git push origin " + " ".join(shlex.quote(t) for t in to_push))
    else:
        print("all %d package tag(s) already point at HEAD; nothing to push" % len(packages))
    if args.skip_publish_check and not args.allow_skip_publish_check_for_tests:
        print("error: publish check was skipped; dry-run result is unverified (pass --allow-skip-publish-check-for-tests only in tests)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY
