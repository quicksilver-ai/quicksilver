#!/usr/bin/env bash
# Usage: QPK_RELEASE_KEY=/trusted/publisher.pem scripts/install-qpk.sh --version 0.6.0 [--from-source]
#        scripts/install-qpk.sh --recover
# The installer pins the publisher public key SPKI SHA-256 in-repo.
# --release-dir DIR uses an offline copy of the same signed release.
# QPK_RELEASE_KEY_SHA256 overrides the pinned fingerprint only with --release-dir.
set -euo pipefail
exec python3 -I - "$@" <<'PY'
import argparse, errno, fcntl, hashlib, json, os, platform, re, secrets, shutil, subprocess, tarfile, tempfile
from pathlib import Path

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument('--version')
parser.add_argument('--release-dir', type=Path)
parser.add_argument('--from-source', action='store_true')
parser.add_argument('--recover', action='store_true')
args = parser.parse_args()
if args.recover:
    if args.version or args.from_source or args.release_dir:
        parser.error('--recover cannot be combined with install options')
else:
    if not args.version:
        parser.error('--version is required unless --recover is passed')
    if not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', args.version):
        parser.error('expected --version X.Y.Z')
version = args.version
target = platform.system().lower() + '-' + {'aarch64':'arm64'}.get(platform.machine(), platform.machine())
if target not in ('darwin-arm64', 'linux-arm64', 'linux-x86_64'):
    parser.error('unsupported platform ' + target)
dest = Path(os.getenv('QPK_INSTALL_DIR') or Path.home()/'.local/bin').resolve()
repo = 'quicksilver-ai/quicksilver'
tools = ('qpk', 'quickdevice')
zig_version = '0.17.1'
valid_faults = ('between_tool_renames', 'before_current_swap', 'after_current_swap')
fault_point = os.getenv('QPK_INSTALL_FAULT')
if fault_point is not None:
    if fault_point not in valid_faults:
        parser.error('invalid QPK_INSTALL_FAULT: ' + fault_point)
    if not args.release_dir:
        parser.error('QPK_INSTALL_FAULT is only permitted with --release-dir')

# SHA-256 of the publisher public key SubjectPublicKeyInfo (DER):
#   openssl pkey -pubin -in release.pem -outform DER | shasum -a 256
pinned_key_sha256 = '7b1855a75b5fce05ee98f6effcc7746973a9a70f287806249dbd0a70ec69d97f'
if not args.recover:
    key = Path(os.getenv('QPK_RELEASE_KEY') or Path.home()/'.config/qpk/release.pem')
    if not key.is_file():
        parser.error('set QPK_RELEASE_KEY to an independently trusted publisher public PEM')
    tag = 'qpk-v' + version
    key_pin_override = os.getenv('QPK_RELEASE_KEY_SHA256')
    if key_pin_override is not None:
        if not re.fullmatch(r'[0-9a-f]{64}', key_pin_override):
            parser.error('QPK_RELEASE_KEY_SHA256 must be a 64-character lowercase SHA-256 hex digest')
        if key_pin_override != pinned_key_sha256 and not args.release_dir:
            parser.error('QPK_RELEASE_KEY_SHA256 override is only permitted with --release-dir')
        expected_key_sha256 = key_pin_override
    else:
        expected_key_sha256 = pinned_key_sha256

def verify_publisher_key(key_path):
    resolved = str(key_path.resolve())
    try:
        der = subprocess.check_output(
            ['openssl', 'pkey', '-pubin', '-in', resolved, '-outform', 'DER'],
            stderr=subprocess.PIPE,
        )
        pem = subprocess.check_output(
            ['openssl', 'pkey', '-pubin', '-in', resolved, '-outform', 'PEM'],
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        raise SystemExit('invalid publisher public key ' + str(key_path)) from exc
    actual = hashlib.sha256(der).hexdigest()
    if actual != expected_key_sha256:
        raise SystemExit(
            f'publisher key fingerprint mismatch: got {actual}, expected {expected_key_sha256}'
        )
    return hashlib.sha256(pem).hexdigest()

def fetch(name):
    path = stage/name
    if args.release_dir:
        shutil.copyfile(args.release_dir/name, path)
    else:
        url = f'https://github.com/{repo}/releases/download/{tag}/{name}'
        subprocess.run(['curl','-q','-fsSL','--proto','=https','--retry','2','-o',path,url], check=True)
    return path

def verified(name):
    path = fetch(name)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    if hashes.get(name) != digest.hexdigest():
        raise SystemExit('missing or incorrect checksum for ' + name)
    return path

def unpack(archive, root):
    root.mkdir()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            path = root/member.name
            if Path(member.name).is_absolute() or '..' in Path(member.name).parts:
                raise SystemExit('unsafe archive path')
            if not args.from_source and member.name not in tools:
                raise SystemExit('unexpected binary archive member')
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, path.open('xb') as out:
                    shutil.copyfileobj(src, out)
                path.chmod(0o755 if member.mode & 0o111 else 0o644)
            else:
                raise SystemExit('unsupported archive entry ' + member.name)

def require_native(path):
    # Reject foreign binaries even on hosts with transparent emulation.
    if path.is_symlink() or not path.is_file():
        raise SystemExit('missing regular executable ' + path.name)
    with path.open('rb') as stream:
        header = stream.read(20)
    if target == 'darwin-arm64':
        valid = header[:8] == bytes.fromhex('cffaedfe 0c000001')
    else:
        machine = 183 if target == 'linux-arm64' else 62
        valid = (header[:6] == bytes.fromhex('7f454c46 0201') and
                 header[18:20] == machine.to_bytes(2, 'little'))
    if not valid:
        raise SystemExit('wrong architecture for ' + path.name + ', expected ' + target)

gens_dir_name = '.qpk-generations'
gens_dir = dest/gens_dir_name
current_link = gens_dir/'current'
journal_path = gens_dir/'journal.json'

def tool_link_target(tool):
    return os.path.join(gens_dir_name, 'current', tool)

def sync_fd(fd):
    if platform.system() == 'Darwin' and hasattr(fcntl, 'F_FULLFSYNC'):
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
        except OSError as exc:
            unsupported = tuple(
                getattr(errno, name)
                for name in ('EINVAL', 'ENOTSUP', 'EOPNOTSUPP', 'ENOTTY')
                if hasattr(errno, name)
            )
            if exc.errno not in unsupported:
                raise
    os.fsync(fd)

def fsync_path(path, is_dir=False):
    flags = os.O_RDONLY
    if is_dir and hasattr(os, 'O_DIRECTORY'):
        flags |= os.O_DIRECTORY
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return
    try:
        sync_fd(fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.EROFS, errno.EOPNOTSUPP, errno.EBADF):
            raise
    finally:
        os.close(fd)

def write_json_atomic(path, payload):
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp')
    try:
        with open(tmp, 'w', encoding='utf-8') as out:
            json.dump(payload, out, sort_keys=True)
            out.write('\n')
            out.flush()
            sync_fd(out.fileno())
        os.replace(tmp, path)
        fsync_path(path.parent, is_dir=True)
    except BaseException:
        if os.path.lexists(tmp):
            os.unlink(tmp)
        raise

def copy_file_durable(src, dst):
    tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp')
    try:
        with open(src, 'rb') as fin, open(tmp, 'wb') as fout:
            shutil.copyfileobj(fin, fout)
            fout.flush()
            sync_fd(fout.fileno())
        os.chmod(tmp, os.stat(src).st_mode & 0o777)
        os.replace(tmp, dst)
    except BaseException:
        if os.path.lexists(tmp):
            os.unlink(tmp)
        raise

def replace_symlink(link_target, link_path):
    tmp = link_path.with_name(f'.{link_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp')
    try:
        os.symlink(link_target, tmp)
        os.replace(tmp, link_path)
    except BaseException:
        if os.path.lexists(tmp):
            os.unlink(tmp)
        raise

def valid_generation_name(name):
    return isinstance(name, str) and bool(re.fullmatch(r'(gen|backup)-[0-9a-zA-Z_-]+', name))

def generation_complete(name):
    if not valid_generation_name(name):
        return False
    gdir = gens_dir/name
    if not gdir.is_dir() or gdir.is_symlink():
        return False
    return all((gdir/t).is_file() and not (gdir/t).is_symlink() for t in tools)

def read_current_target():
    if current_link.is_symlink():
        return os.readlink(current_link)
    return None

def prune_generations(keep_names):
    if not gens_dir.is_dir():
        return
    for child in gens_dir.iterdir():
        if child.name in keep_names:
            continue
        if child.name.startswith(('gen-', 'backup-')) and child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        elif child.name.endswith('.tmp'):
            try:
                os.unlink(child)
            except OSError:
                pass
    fsync_path(gens_dir, is_dir=True)

def restore_entry(tool, entry, backup_dir):
    path = dest/tool
    kind = entry.get('kind')
    if kind == 'missing':
        if os.path.lexists(path):
            os.unlink(path)
    elif kind == 'symlink':
        link_target = entry.get('target')
        if not isinstance(link_target, str) or not link_target:
            raise SystemExit('corrupt install journal symlink target for ' + tool)
        replace_symlink(link_target, path)
    elif kind == 'file':
        if backup_dir is None:
            raise SystemExit('corrupt install journal backup for ' + tool)
        src = backup_dir/tool
        if not src.is_file():
            raise SystemExit('missing journal backup file for ' + tool)
        copy_file_durable(src, path)
    else:
        raise SystemExit('corrupt install journal entry for ' + tool)

def recover_journal():
    if not journal_path.is_file():
        cur = read_current_target()
        keep = {'current'}
        if cur:
            keep.add(cur)
        prune_generations(keep)
        return
    journal = json.loads(journal_path.read_text(encoding='utf-8'))
    target_gen = journal.get('target_gen')
    prev_current = journal.get('prev_current')
    backup_name = journal.get('backup_dir')
    prev_entries = journal.get('prev_entries') or {}
    cur = read_current_target()
    # Linearization point: if gens/current already points to target_gen and target_gen
    # holds a complete pair, roll forward; otherwise roll back to the previous pair.
    if cur == target_gen and generation_complete(target_gen):
        for tool in reversed(tools):
            path = dest/tool
            expected = tool_link_target(tool)
            if not (path.is_symlink() and os.readlink(path) == expected):
                replace_symlink(expected, path)
        fsync_path(dest, is_dir=True)
        os.unlink(journal_path)
        fsync_path(gens_dir, is_dir=True)
        prune_generations({'current', target_gen})
        return
    backup_dir = gens_dir/backup_name if valid_generation_name(backup_name) else None
    keep = {'current'}
    if prev_current and valid_generation_name(prev_current) and (gens_dir/prev_current).is_dir():
        replace_symlink(prev_current, current_link)
        fsync_path(gens_dir, is_dir=True)
        for tool in tools:
            if tool in prev_entries:
                restore_entry(tool, prev_entries[tool], backup_dir)
        keep.add(prev_current)
    else:
        for tool in tools:
            if tool in prev_entries:
                restore_entry(tool, prev_entries[tool], backup_dir)
        if os.path.lexists(current_link):
            os.unlink(current_link)
    fsync_path(dest, is_dir=True)
    fsync_path(gens_dir, is_dir=True)
    os.unlink(journal_path)
    fsync_path(gens_dir, is_dir=True)
    prune_generations(keep)

def maybe_fault(point):
    if fault_point == point:
        os._exit(99)

def activate():
    # Serialize writers under .qpk-install.lock, recover any interrupted journal,
    # and switch (qpk, quickdevice) atomically through .qpk-generations/current.
    with (dest/'.qpk-install.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        recover_journal()
        for tool in tools:
            path = dest/tool
            if os.path.lexists(path) and not path.is_symlink() and not path.is_file():
                raise SystemExit('invalid destination ' + str(path))
        gens_dir.mkdir(mode=0o755, exist_ok=True)
        gen_id = f'{os.getpid()}-{secrets.token_hex(8)}'
        gen_name = 'gen-' + gen_id
        gen_dir = gens_dir/gen_name
        gen_dir.mkdir(mode=0o755)
        for tool in tools:
            copy_file_durable(binaries/tool, gen_dir/tool)
        fsync_path(gen_dir, is_dir=True)
        fsync_path(gens_dir, is_dir=True)

        prev_current = read_current_target()
        prev_entries = {}
        already_managed = (
            prev_current is not None
            and generation_complete(prev_current)
            and all((dest/t).is_symlink() and os.readlink(dest/t) == tool_link_target(t) for t in tools)
        )
        backup_name = None
        has_any_existing = any(os.path.lexists(dest/t) for t in tools)
        if not already_managed and has_any_existing:
            backup_name = 'backup-' + gen_id
            backup_dir = gens_dir/backup_name
            backup_dir.mkdir(mode=0o755)
            for tool in tools:
                path = dest/tool
                if path.is_symlink():
                    raw_target = os.readlink(path)
                    prev_entries[tool] = {'kind': 'symlink', 'target': raw_target}
                    if path.is_file():
                        copy_file_durable(path.resolve(), backup_dir/tool)
                    else:
                        os.symlink(raw_target, backup_dir/tool)
                elif path.exists():
                    prev_entries[tool] = {'kind': 'file', 'backup': tool}
                    copy_file_durable(path, backup_dir/tool)
                else:
                    prev_entries[tool] = {'kind': 'missing'}
            fsync_path(backup_dir, is_dir=True)
        else:
            for tool in tools:
                path = dest/tool
                if path.is_symlink():
                    prev_entries[tool] = {'kind': 'symlink', 'target': os.readlink(path)}
                elif path.exists():
                    prev_entries[tool] = {'kind': 'file', 'backup': tool}
                else:
                    prev_entries[tool] = {'kind': 'missing'}

        journal = {
            'schema': 1,
            'state': 'switching' if already_managed else 'migrating',
            'target_gen': gen_name,
            'prev_current': prev_current,
            'backup_dir': backup_name,
            'prev_entries': prev_entries,
        }
        write_json_atomic(journal_path, journal)
        try:
            if not already_managed:
                if backup_name is not None:
                    # Point current at the preserved old pair before wiring tool symlinks so
                    # readers never observe a mixed pair even if killed between tool renames.
                    replace_symlink(backup_name, current_link)
                    fsync_path(gens_dir, is_dir=True)
                for idx, tool in enumerate(reversed(tools)):
                    replace_symlink(tool_link_target(tool), dest/tool)
                    fsync_path(dest, is_dir=True)
                    if idx == 0:
                        maybe_fault('between_tool_renames')
                journal['state'] = 'switching'
                write_json_atomic(journal_path, journal)
            maybe_fault('before_current_swap')
            replace_symlink(gen_name, current_link)
            fsync_path(gens_dir, is_dir=True)
            maybe_fault('after_current_swap')
            os.unlink(journal_path)
            fsync_path(gens_dir, is_dir=True)
            prune_generations({'current', gen_name})
        except BaseException:
            recover_journal()
            raise

if args.recover:
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/'.qpk-install.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        recover_journal()
    print(f'Recovered Quickpack installation state in {dest}')
    raise SystemExit(0)

canonical_pem_sha256 = verify_publisher_key(key)
dest.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix='.qpk-', dir=dest) as tmp:
    stage = Path(tmp)
    sums = fetch('SHA256SUMS')
    subprocess.run(['openssl','dgst','-sha256','-verify',key,'-signature',
                    fetch('SHA256SUMS.sig'),sums], check=True)
    hashes = {}
    for line in sums.read_text().splitlines():
        digest, name = line.split('  ')
        if name in hashes or not re.fullmatch('[0-9a-f]{64}', digest):
            raise SystemExit('invalid checksum manifest')
        hashes[name] = digest
    if 'release.pem' in hashes and hashes['release.pem'] != canonical_pem_sha256:
        raise SystemExit('signed release.pem digest disagrees with trusted publisher key')
    proof = json.loads(verified('provenance.json').read_text())
    if (proof['repository'], proof['tag'], proof['zig']) != (repo, tag, zig_version):
        raise SystemExit('release provenance mismatch')
    flavor = 'source' if args.from_source else target
    archive = verified(f'qpk-{version}-{flavor}.tar.gz')
    if args.from_source:
        commit = proof.get('commit')
        if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-fA-F]{40}|[0-9a-fA-F]{64}', commit):
            raise SystemExit('source install requires valid 40- or 64-hex provenance commit')
        zig = shutil.which(os.getenv('ZIG', 'zig'))
        if not zig or subprocess.check_output([zig,'version'], text=True).strip() != zig_version:
            raise SystemExit('source install requires Zig ' + zig_version)
        source = stage/'source'
        unpack(archive, source)
        top_entries = sorted(source.iterdir())
        if (source/'packages'/'quickpack'/'build.zig').is_file():
            build_root = source/'packages'/'quickpack'
        elif (len(top_entries) == 1 and top_entries[0].is_dir() and
              (top_entries[0]/'packages'/'quickpack'/'build.zig').is_file()):
            build_root = top_entries[0]/'packages'/'quickpack'
        else:
            raise SystemExit(
                'no packages/quickpack/build.zig in the source archive; '
                'to install 0.6.0 from source, use that release\'s own signed install-qpk.sh'
            )
        prefix = stage/'prefix'
        build_env = os.environ.copy()
        build_env['ZIG_GLOBAL_CACHE_DIR'] = str(stage/'zig-global-cache')
        subprocess.run(
            [
                os.path.abspath(zig),
                'build',
                '-Doptimize=ReleaseFast',
                f'-Dhost-rev={commit}',
                '--prefix', str(prefix),
                '--cache-dir', str(stage/'zig-cache'),
            ],
            cwd=build_root,
            env=build_env,
            check=True,
        )
        prefix_entries = sorted(
            p.relative_to(prefix).as_posix()
            for p in prefix.rglob('*')
            if p.is_symlink() or not p.is_dir()
        )
        prefix_dirs = sorted(
            p.relative_to(prefix).as_posix()
            for p in prefix.rglob('*')
            if p.is_dir() and not p.is_symlink()
        )
        expected_entries = sorted(f'bin/{t}' for t in tools)
        if prefix_entries != expected_entries or prefix_dirs != ['bin']:
            raise SystemExit(
                'unexpected source-build prefix contents: '
                + ', '.join(prefix_entries + prefix_dirs)
            )
        binaries = prefix/'bin'
    else:
        binaries = stage/'bin'
        unpack(archive, binaries)
    for tool in tools:
        require_native(binaries/tool)
    for tool in tools:
        result = subprocess.check_output([binaries/tool,'--version'], stderr=subprocess.STDOUT, text=True)
        expected = version if tool == 'qpk' else proof['quickdevice']
        if result.split()[:2] != [tool, expected]:
            raise SystemExit('wrong version for ' + tool)
    profile = subprocess.check_output([binaries/'quickdevice','probe','--no-overlay','--no-metal','--json'])
    data = json.loads(profile)
    host_os, arch = target.split('-')
    if (not isinstance(data, dict) or data.get('schema_version') != 1 or
            data.get('os') != {'darwin':'macos', 'linux':'linux'}[host_os] or
            data.get('arch') != arch or data.get('provenance', {}).get('arch') != 'host'):
        raise SystemExit('invalid device profile')
    activate()
print(f'Installed qpk {version} and quickdevice in {dest}')
PY
