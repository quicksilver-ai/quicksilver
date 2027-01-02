#!/bin/sh
# Usage: curl -fsSL https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh | sh
#        scripts/install-qpk.sh [--version X.Y.Z] [--from-source] [--no-modify-path]
#        scripts/install-qpk.sh --recover
# The installer has the public keys that sign the releases built in (the lines of
# packages/quickpack/release-keys.pub). Nothing at run time can add another one.
# --release-dir DIR uses an offline copy of the same signed release.
set -eu
if ! command -v python3 >/dev/null 2>&1 || { [ "$(uname -s)" = "Darwin" ] && [ "$(command -v python3)" = "/usr/bin/python3" ] && ! xcode-select -p >/dev/null 2>&1; }; then
  printf 'install-qpk.sh: python3 is required. On macOS run: xcode-select --install (or install Python 3) and re-run.\n' >&2
  exit 1
fi
exec python3 -I - "$@" <<'PY'
import argparse, contextlib, errno, fcntl, hashlib, json, os, platform, re, secrets, shutil, signal, stat, subprocess, sys, tarfile, tempfile, time
from pathlib import Path

class Stopped(KeyboardInterrupt):
    # As Python's own Ctrl-C, it is no Exception, so only the cleanup handles it.
    def __init__(self, number):
        super().__init__()
        self.number = number

def stop(number, frame):
    raise Stopped(number)

running = None  # The last program that run_tool started.

def pause(number, frame):
    # Ctrl-Z reaches only the group of the installer: the program stops with it, and goes on with it.
    def pass_on(to_program):
        if running and running.returncode is None:
            with contextlib.suppress(OSError):
                os.killpg(running.pid, to_program)
    pass_on(signal.SIGSTOP)
    signal.signal(number, signal.SIG_DFL)
    os.kill(os.getpid(), number)
    signal.signal(number, pause)
    pass_on(signal.SIGCONT)

handlers = {
    number: handler
    for number, handler in ((signal.SIGTERM, stop), (signal.SIGHUP, stop), (signal.SIGINT, stop),
                            (signal.SIGQUIT, stop), (signal.SIGTSTP, pause))
    # Ignored by the caller, for example nohup: that stays so.
    if signal.getsignal(number) != signal.SIG_IGN
}
for number, handler in handlers.items():
    signal.signal(number, handler)

def end_in_one_line(kind, exc, trace):
    # Python calls this for every exception that nothing else handles, except SystemExit.
    if issubclass(kind, Stopped):
        status, text = 128 + exc.number, 'stopped'
    else:
        status, text = 1, f'unexpected error: {kind.__name__}: ' + ' '.join(str(exc).split())
    print(f'install-qpk.sh: {text}', file=sys.stderr, flush=True)
    os._exit(status)
sys.excepthook = end_in_one_line

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument('--version')
parser.add_argument('--release-dir', type=Path)
parser.add_argument('--from-source', action='store_true')
parser.add_argument('--no-modify-path', action='store_true')
parser.add_argument('--recover', action='store_true')
args = parser.parse_args()
if args.recover:
    if args.version or args.from_source or args.release_dir or args.no_modify_path:
        parser.error('--recover cannot be combined with install options')
elif args.version and not re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', args.version):
    parser.error('expected --version X.Y.Z')
target = platform.system().lower() + '-' + {'aarch64':'arm64'}.get(platform.machine(), platform.machine())
if target not in ('darwin-arm64', 'linux-arm64', 'linux-x86_64'):
    parser.error('unsupported platform ' + target)
def parse_abs_env_dir(raw_value):
    if not raw_value or not os.path.isabs(raw_value):
        return None
    return Path(raw_value)

raw_install_dir = os.getenv('QPK_INSTALL_DIR')
raw_home = os.getenv('HOME')
if raw_install_dir:
    raw_dest = parse_abs_env_dir(raw_install_dir)
    if raw_dest is None:
        parser.error(f"QPK_INSTALL_DIR must be an absolute path (got '{raw_install_dir}')")
else:
    home_dir = parse_abs_env_dir(raw_home)
    if home_dir is None:
        parser.error(
            f"HOME must be an absolute path when QPK_INSTALL_DIR is unset (got '{raw_home or ''}')"
        )
    raw_dest = home_dir / '.local/bin'
try:
    dest = raw_dest.resolve()
except OSError as exc:
    if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
        raise SystemExit(
            f'install-qpk.sh: cannot write to {raw_dest} ({exc.strerror or exc}); '
            'set QPK_INSTALL_DIR to a folder that you can write to'
        ) from None
    raise SystemExit(f'install-qpk.sh: cannot use install folder {raw_dest}: {exc.strerror or exc}') from None
repo = 'quicksilver-ai/quicksilver'
releases_page = f'https://github.com/{repo}/releases'
tools = ('qpk', 'quickdevice')
zig_version = '0.17.1'
env_no_modify_path = os.getenv('QPK_NO_MODIFY_PATH', '').strip().lower() not in ('', '0', 'false', 'no')
modify_path = not (args.no_modify_path or env_no_modify_path)
valid_faults = ('between_tool_renames', 'before_current_swap', 'after_current_swap', 'cleanup_error')
fault_point = os.getenv('QPK_INSTALL_FAULT')
if fault_point is not None:
    if fault_point not in valid_faults:
        parser.error('invalid QPK_INSTALL_FAULT: ' + fault_point)
    if not args.release_dir:
        parser.error('QPK_INSTALL_FAULT is only permitted with --release-dir')

# The lines of packages/quickpack/release-keys.pub. scripts/release-lib.sh refuses a difference.
release_keys = '''
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u
'''.split('\n')

releases_json_dir_env = os.getenv('QPK_RELEASES_JSON_DIR')
if releases_json_dir_env is not None and not args.release_dir:
    parser.error('QPK_RELEASES_JSON_DIR is only permitted with --release-dir')

def own_group():
    # In the new process, before it becomes the program.
    os.setpgrp()
    for number in handlers:
        # Drops a signal that came before setpgrp: the installer has it too, and passes it on.
        signal.signal(number, signal.SIG_IGN)
        signal.signal(number, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, handlers)

def run_tool(problem, cmd, check=True, **options):
    # Every program that the installer starts goes through here: a failure ends in one line that
    # starts with `problem`, never in a traceback. A stopped installer leaves none of them running:
    # each has a process group of its own, which ends with it (packages/quickpack/src/program.zig).
    global running
    name = Path(cmd[0]).name
    try:
        # Until `running` names the new program, a signal could not be passed on to it, so it waits.
        signal.pthread_sigmask(signal.SIG_BLOCK, handlers)
        try:
            with subprocess.Popen(cmd, preexec_fn=own_group, **options) as running:
                try:
                    signal.pthread_sigmask(signal.SIG_UNBLOCK, handlers)
                    out, err = running.communicate()
                except BaseException:
                    # It can have ended at the same moment; the stop goes on in any case.
                    with contextlib.suppress(OSError):
                        os.killpg(running.pid, signal.SIGKILL)
                    raise
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, handlers)
        res = subprocess.CompletedProcess(cmd, running.returncode, out, err)
    except FileNotFoundError:
        if os.path.exists(cmd[0]):
            # The file is there, so what is missing is the program loader that it names (musl without glibc).
            raise SystemExit(f'install-qpk.sh: {problem}: {name} cannot start: the program loader that it needs is missing') from None
        raise SystemExit(f'install-qpk.sh: {problem}: {name} was not found') from None
    except OSError as exc:
        raise SystemExit(f'install-qpk.sh: {problem}: cannot start {name} ({exc.strerror or exc})') from None
    if check and res.returncode != 0:
        how = f'exited with {res.returncode}' if res.returncode > 0 else f'was stopped by signal {-res.returncode}'
        # Its last line usually says why, for example that the loader did not find a library.
        for output in (err, out):
            if isinstance(output, str):
                output = output.encode()
            said = [line for line in map(one_line, (output or b'').splitlines()) if line]
            if said:
                how += ': ' + said[-1]
                break
        raise SystemExit(f'install-qpk.sh: {problem}: {name} {how}')
    return res

def check_ssh_keygen():
    install = ('ssh-keygen of OpenSSH 8.2 or newer checks the signature of the release. Install it: '
               'apt install openssh-client, apk add openssh-keygen, dnf install openssh, brew install openssh')
    if shutil.which('ssh-keygen') is None:
        raise SystemExit(f'install-qpk.sh: ssh-keygen was not found. {install}')
    # It has no option that prints its version. One that is too old does not know -Y.
    probe = run_tool('cannot check ssh-keygen', ['ssh-keygen', '-Y', 'verify'], check=False,
                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if re.search(rb'(unknown|illegal|invalid|unrecognized) option', probe.stdout):
        raise SystemExit(f'install-qpk.sh: this ssh-keygen is too old. {install}')

def select_latest_qpk_version(pages):
    best = None
    for releases in pages:
        if not isinstance(releases, list):
            raise SystemExit('unexpected GitHub releases response')
        for rel in releases:
            if not isinstance(rel, dict) or rel.get('draft') or rel.get('prerelease'):
                continue
            raw_tag = rel.get('tag_name')
            m = re.fullmatch(r'qpk-v([0-9]+)\.([0-9]+)\.([0-9]+)', raw_tag) if isinstance(raw_tag, str) else None
            if not m:
                continue
            key_tuple = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if best is None or key_tuple > best[0]:
                best = (key_tuple, f'{m.group(1)}.{m.group(2)}.{m.group(3)}')
    if best is None:
        raise SystemExit(f'no published qpk-v* release found in {repo}')
    return best[1]

# The flags of qpk itself: CURL_FLAGS and CURL_HEADER_FLAGS in packages/quickpack/src/tools.zig, which say
# what they are for. scripts/check-installer-curl-flags.py refuses a difference.
curl_flags = ['-q', '-fsS', '-g', '-L', '--connect-timeout', '30', '--speed-limit', '1024', '--speed-time', '60']
curl_header_flags = ['-i', '--suppress-connect-headers']

def one_line(output):
    return ' '.join(re.sub(rb'[^ -~]', b' ', output).decode('ascii').split())

def curl_download(url, out_path, label, headers=(), include_headers=False, http_advice={}):
    # http_advice: what to do about an HTTP status, for example {'404': '...'}.
    # Do NOT pass `--retry` to curl: curl 8.14.1 (macOS 27.3) swallows non-retryable
    # transfer errors (18 truncated body, 22 HTTP 404/4xx, 33, 63) and exits 0.
    cmd = ['curl', *curl_flags, '--proto', '=https', '-w', '%{http_code}']
    if include_headers:
        cmd.extend(curl_header_flags)
    for h in headers:
        cmd.extend(['-H', h])
    cmd.extend(['-o', str(out_path), url])
    transient_curl_rcs = (6, 7, 28, 35, 52, 56)
    network_curl_rcs = (*transient_curl_rcs, 5, 60)  # 5: the proxy has no address, 60: the certificate is not valid
    transient_http_codes = ('429', '500', '502', '503', '504')
    last_err = ''
    for attempt in range(3):
        if out_path.exists():
            out_path.unlink()
        res = run_tool(f'cannot download {label}', cmd, check=False,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        http_code = one_line(res.stdout)
        if res.returncode == 0 and http_code == '200':
            return
        if out_path.exists():
            out_path.unlink()
        # After a redirect to a host that curl cannot reach, the status is still that of the redirect.
        if re.fullmatch(r'[45][0-9]{2}', http_code):
            last_err = f'failed to download {label}: HTTP {http_code} ({url})'
            if http_code in http_advice:
                last_err += '; ' + http_advice[http_code]
            retryable = http_code in transient_http_codes
        elif res.returncode != 0:
            # More lines can follow the reason, for example about certificates.
            reason = re.search(rb'^curl: \([0-9]+\) (.+)', res.stderr, re.M)
            said = f': {one_line(reason[1])}' if reason else ''
            last_err = f'failed to download {label}: curl exited {res.returncode}{said} ({url})'
            if res.returncode in network_curl_rcs:
                last_err += '; check the network, the proxy and the clock of this computer, then run the installer again'
            retryable = res.returncode in transient_curl_rcs
        else:
            last_err = f'failed to download {label}: unexpected HTTP status {http_code or "000"} ({url})'
            retryable = False
        if retryable and attempt < 2:
            time.sleep(1)
            continue
        raise SystemExit(last_err)
    raise SystemExit(last_err)

def parse_link_next(headers_text):
    for line in headers_text.splitlines():
        if ':' not in line:
            continue
        name, val = line.split(':', 1)
        if name.strip().lower() != 'link':
            continue
        for part in val.split(','):
            m = re.search(r'<([^>]+)>[^,]*;\s*rel="?next"?', part)
            if m:
                return m.group(1)
    return None

def parse_http_headers_and_body(raw):
    cur = raw
    headers_text = ''
    for _ in range(16):
        if not cur.startswith('HTTP/'):
            break
        sep = '\r\n\r\n' if '\r\n\r\n' in cur else ('\n\n' if '\n\n' in cur else None)
        if sep is None:
            raise SystemExit('unexpected GitHub releases response')
        hdrs, rest = cur.split(sep, 1)
        headers_text = hdrs
        first_line = hdrs.splitlines()[0]
        parts = first_line.split()
        code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        cur = rest
        if code < 300 or code >= 400:
            if code not in (100, 102):
                break
    return headers_text, cur

def resolve_latest_version():
    max_pages = 50
    if releases_json_dir_env is None and args.release_dir:
        prov_path = args.release_dir/'provenance.json'
        if not prov_path.is_file():
            raise SystemExit('missing provenance.json in release dir; pass --version X.Y.Z')
        try:
            prov = json.loads(prov_path.read_text(encoding='utf-8'))
        except Exception as exc:
            raise SystemExit('invalid provenance.json in release dir') from exc
        raw_tag = prov.get('tag')
        m = re.fullmatch(r'qpk-v([0-9]+\.[0-9]+\.[0-9]+)', raw_tag) if isinstance(raw_tag, str) else None
        if not m:
            raise SystemExit('invalid release tag in provenance.json')
        return m.group(1)

    with tempfile.TemporaryDirectory(prefix='qpk-releases-') as tmp_dir:
        tmp_root = Path(tmp_dir)
        if releases_json_dir_env is not None:
            fixture_dir = Path(releases_json_dir_env)
            def fetch_page(page_num, url):
                http_path = fixture_dir / f'page-{page_num}.http'
                if http_path.is_file():
                    return http_path.read_text(encoding='utf-8')
                loop_http = fixture_dir / 'loop.http'
                if loop_http.is_file():
                    return loop_http.read_text(encoding='utf-8')
                json_path = fixture_dir / f'page-{page_num}.json'
                if json_path.is_file():
                    return 'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n' + json_path.read_text(encoding='utf-8')
                return None
        else:
            def fetch_page(page_num, url):
                page_file = tmp_root / f'page-{page_num}.http'
                limited = ('GitHub limits how often one network address may ask for this list. Try again later, or run '
                           f'the installer with --version X.Y.Z, which does not need it: {releases_page} lists the '
                           'versions (after a pipe: sh -s -- --version X.Y.Z)')
                curl_download(
                    url,
                    page_file,
                    f'GitHub releases page {page_num}',
                    headers=('Accept: application/vnd.github+json', 'User-Agent: qpk-installer'),
                    include_headers=True,
                    http_advice={'403': limited, '429': limited},
                )
                return page_file.read_text(encoding='utf-8')

        pages = []
        api_url = f'https://api.github.com/repos/{repo}/releases?per_page=100&page=1'
        for page_num in range(1, max_pages + 1):
            raw = fetch_page(page_num, api_url)
            if raw is None:
                break
            headers_text, body = parse_http_headers_and_body(raw)
            releases = json.loads(body)
            if not isinstance(releases, list):
                raise SystemExit('unexpected GitHub releases response')
            if releases:
                pages.append(releases)
            next_url = parse_link_next(headers_text)
            if next_url:
                if not next_url.startswith('https://api.github.com/'):
                    raise SystemExit('unexpected GitHub pagination Link target')
                if page_num >= max_pages:
                    raise SystemExit(f'GitHub releases pagination exceeded cap ({max_pages} pages)')
                api_url = next_url
            elif len(releases) >= 100:
                if page_num >= max_pages:
                    raise SystemExit(f'GitHub releases pagination exceeded cap ({max_pages} pages)')
                api_url = f'https://api.github.com/repos/{repo}/releases?per_page=100&page={page_num + 1}'
            else:
                break
    return select_latest_qpk_version(pages)

version = None
tag = None
if not args.recover:
    check_ssh_keygen()
    version = args.version or resolve_latest_version()
    tag = 'qpk-v' + version

def check_signature(sums, signature):
    # The same check as packages/quickpack/src/trust.zig: one publisher, and only for the purpose qpk-release.
    if b'-----BEGIN SSH SIGNATURE-----' not in signature.read_bytes():
        raise SystemExit(
            f'install-qpk.sh: {tag} has no SSH signature. The releases before 0.7.0 have the old OpenSSL '
            'signature (release.pem), which this installer does not accept: install a newer version'
        )
    signers = stage/'allowed_signers'
    signers.write_text(''.join(f'quicksilver-ai {line}\n' for line in release_keys if line))
    with sums.open('rb') as signed:
        res = run_tool('cannot check the signature of SHA256SUMS',
                       ['ssh-keygen', '-Y', 'verify', '-f', signers, '-I', 'quicksilver-ai', '-n', 'qpk-release', '-s', signature],
                       check=False, stdin=signed, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        # ssh-keygen also fails for other reasons, for example in a container whose user has no name.
        raise SystemExit('install-qpk.sh: SHA256SUMS is not signed by a key of quicksilver-ai '
                         f'(ssh-keygen: {one_line(res.stdout)})')

def fetch(name):
    path = stage/name
    if args.release_dir:
        shutil.copyfile(args.release_dir/name, path)
    else:
        unknown = {}
        if args.version and name == 'SHA256SUMS':  # Every release has this file.
            unknown['404'] = f'there is no qpk release {version}; {releases_page} lists the versions'
        curl_download(f'{releases_page}/download/{tag}/{name}', path, name, http_advice=unknown)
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

def macos_build(path):
    # (platform, major, minor) of a thin 64-bit Mach-O file; None if it has none. With more than one,
    # the one that counts is macOS (1) before another platform, then the higher version: qs_macho.zig.
    with path.open('rb') as stream:
        header = stream.read(32)
        if len(header) < 32:
            return None
        commands = stream.read(int.from_bytes(header[20:24], 'little'))
    word = lambda at: int.from_bytes(commands[at:at+4], 'little')
    found = []
    at = 0
    while at + 16 <= len(commands):
        if word(at) == 0x32:  # LC_BUILD_VERSION
            found.append((word(at+8), word(at+12)))
        elif word(at) == 0x24:  # LC_VERSION_MIN_MACOSX
            found.append((1, word(at+8)))
        if word(at+4) < 8:
            break
        at += word(at+4)
    if not found:
        return None
    built_for, minos = max(found, key=lambda one: (one[0] == 1, one[1]))
    return built_for, minos >> 16, (minos >> 8) & 0xff

def require_macos(path):
    build = macos_build(path)
    if build is None or build[0] != 1:
        what = 'no platform' if build is None else f'platform {build[0]}'
        raise SystemExit(f'install-qpk.sh: {path.name} is not built for macOS (its header names {what}, macOS is 1)')
    needed = build[1:]
    # sw_vers, because Python can report a compatibility version such as 10.16.
    current = run_tool('cannot read the macOS version', ['sw_vers', '-productVersion'],
                       stdout=subprocess.PIPE, text=True).stdout.strip()
    m = re.match(r'([0-9]+)(?:\.([0-9]+))?', current)
    if m and (int(m.group(1)), int(m.group(2) or 0)) < needed:
        raise SystemExit(
            f'install-qpk.sh: {path.name} {version} needs macOS {needed[0]}.{needed[1]} or newer '
            f'(this machine runs {current})'
        )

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
        if exc.errno not in (errno.EINVAL, errno.EROFS, errno.EOPNOTSUPP, errno.ENOTSUP, errno.EBADF):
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
        if point == 'cleanup_error':
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        os._exit(99)

def dest_write_error(exc):
    reason = exc.strerror or str(exc)
    return SystemExit(
        f'install-qpk.sh: cannot write to {dest} ({reason}); '
        'set QPK_INSTALL_DIR to a folder that you can write to'
    )

def prepare_dest_dir():
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise dest_write_error(exc) from None
        raise SystemExit(
            f'install-qpk.sh: cannot use install folder {dest}: {exc.strerror or exc}'
        ) from None

def open_install_lock():
    try:
        return (dest/'.qpk-install.lock').open('a')
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise dest_write_error(exc) from None
        raise SystemExit(
            f'install-qpk.sh: cannot lock install folder {dest}: {exc.strerror or exc}'
        ) from None

late_notes = []
stage_prefix = '.qpk-staging-'
stage_lock_name = '.in-use'

def remove_leftovers():
    # What an installer that did not end by itself left in the install folder. Only with the install
    # lock held: a staging folder is made and locked under it, so one without a lock has no owner.
    for path in sorted(dest.iterdir()):
        try:
            if path.name.startswith(stage_prefix) and path.is_dir() and not path.is_symlink():
                with contextlib.ExitStack() as held:
                    try:
                        fd = os.open(path/stage_lock_name, os.O_RDWR | os.O_NOFOLLOW)
                    except FileNotFoundError:
                        pass
                    else:
                        held.callback(os.close, fd)
                        try:
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue  # its installer is still running
                    shutil.rmtree(path)
            elif path.is_symlink() and re.fullmatch(r'\.(qpk|quickdevice)\.[0-9]+\.[0-9a-f]{8}\.tmp', path.name):
                path.unlink()
            else:
                continue
        except OSError as exc:
            print(f'qpk: note: could not remove {path}, left by an earlier install ({exc.strerror or exc})',
                  file=sys.stderr, flush=True)
        else:
            print(f'qpk: removed {path}, left by an earlier install that was stopped', file=sys.stderr, flush=True)

@contextlib.contextmanager
def stage_dir():
    try:
        with open_install_lock() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            remove_leftovers()
            tmp = tempfile.TemporaryDirectory(prefix=stage_prefix, dir=dest)
            # Held until this process ends, however it ends.
            in_use = open(Path(tmp.name)/stage_lock_name, 'w')
            fcntl.flock(in_use, fcntl.LOCK_EX)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise dest_write_error(exc) from None
        raise SystemExit(
            f'install-qpk.sh: cannot stage installation in {dest}: {exc.strerror or exc}'
        ) from None
    installed = False
    try:
        yield tmp.name
        installed = True
    finally:
        in_use.close()
        try:
            tmp.cleanup()
        except OSError as exc:
            note = (
                f'qpk: note: could not remove the temporary folder ({exc.strerror or exc}); '
                f'to repair, run: rm -rf {sh_single_quote(tmp.name)}'
            )
            if installed:
                late_notes.append(note)
            else:
                # An install that stops here does not reach the end, where late_notes are shown.
                print(note, file=sys.stderr, flush=True)

def activate():
    # Serialize writers under .qpk-install.lock, recover any interrupted journal,
    # and switch (qpk, quickdevice) atomically through .qpk-generations/current.
    with open_install_lock() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        recover_journal()
        for tool in tools:
            path = dest/tool
            if os.path.lexists(path) and not path.is_symlink() and not path.is_file():
                raise SystemExit('invalid destination ' + str(path))
        try:
            gens_dir.mkdir(mode=0o755, exist_ok=True)
            gen_id = f'{os.getpid()}-{secrets.token_hex(8)}'
            gen_name = 'gen-' + gen_id
            gen_dir = gens_dir/gen_name
            gen_dir.mkdir(mode=0o755)
            for tool in tools:
                copy_file_durable(binaries/tool, gen_dir/tool)
            fsync_path(gen_dir, is_dir=True)
            fsync_path(gens_dir, is_dir=True)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
                raise dest_write_error(exc) from None
            raise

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
        except BaseException:
            recover_journal()
            raise
        # The new version is live: nothing from here on may fail the run (#1809).
        try:
            fsync_path(gens_dir, is_dir=True)
            maybe_fault('after_current_swap')
            maybe_fault('cleanup_error')
            os.unlink(journal_path)
            fsync_path(gens_dir, is_dir=True)
            prune_generations({'current', gen_name})
        except OSError as exc:
            late_notes.append(
                f'qpk: note: installed, but the cleanup in {gens_dir} failed ({exc.strerror or exc}); '
                'to repair, run install-qpk.sh --recover with the same QPK_INSTALL_DIR'
            )

def write_owned_env_file(path, text, mode=0o644):
    # Returns 'updated', 'unchanged', 'nonregular', or a skip_status().
    if os.path.islink(path):
        return 'nonregular'
    if os.path.lexists(path):
        if not path.is_file():
            return 'nonregular'
        try:
            if path.read_text(encoding='utf-8') == text:
                return 'unchanged'
        except (OSError, UnicodeDecodeError):
            pass
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp')
    try:
        with open(tmp, 'w', encoding='utf-8') as out:
            out.write(text)
            out.flush()
            sync_fd(out.fileno())
        os.chmod(tmp, mode)
        if os.path.islink(path):
            os.unlink(tmp)
            return 'nonregular'
        os.replace(tmp, path)
        fsync_path(path.parent, is_dir=True)
        return 'updated'
    except OSError as exc:
        if os.path.lexists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return skip_status(exc)
    except BaseException:
        if os.path.lexists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise

def sh_single_quote(value):
    return "'" + value.replace("'", "'\\''") + "'"

def fish_single_quote(value):
    return "'" + value.replace('\\', '\\\\').replace("'", "\\'") + "'"

def sh_double_quote_inner(value):
    return (
        value.replace('\\', '\\\\')
        .replace('"', '\\"')
        .replace('$', '\\$')
        .replace('`', '\\`')
    )

def is_default_install_dir():
    home = parse_abs_env_dir(os.getenv('HOME'))
    if home is None:
        return False
    try:
        return dest == (home/'.local/bin').resolve()
    except OSError:
        return False

def manual_path_commands():
    dest_str = str(dest)
    sh_q = sh_single_quote(dest_str)
    fish_q = fish_single_quote(dest_str)
    return (
        f'export PATH={sh_q}${{PATH:+:$PATH}}',
        f'set -gx PATH {fish_q} $PATH',
    )

def write_env_files():
    dest_str = str(dest)
    sh_q = sh_single_quote(dest_str)
    fish_q = fish_single_quote(dest_str)
    posix_manual_cmd, fish_manual_cmd = manual_path_commands()
    posix_env = (
        '#!/bin/sh\n'
        '# Add Quickpack bin directory to PATH if not already present.\n'
        'case ":${PATH:-}:" in\n'
        f'    *:{sh_q}:*)\n'
        '        ;;\n'
        '    *)\n'
        f'        export PATH={sh_q}${{PATH:+:$PATH}}\n'
        '        ;;\n'
        'esac\n'
    )
    fish_env = (
        '# Add Quickpack bin directory to PATH if not already present.\n'
        f'if not contains -- {fish_q} $PATH\n'
        f'    set -gx PATH {fish_q} $PATH\n'
        'end\n'
    )
    # Note texts here and in configure_shell_path match bin_links.zig word for word.
    notes = []
    oks = []
    for path, text, manual_cmd in (
        (dest/'qpk-env', posix_env, posix_manual_cmd),
        (dest/'qpk-env.fish', fish_env, fish_manual_cmd),
    ):
        status = write_owned_env_file(path, text, 0o644)
        oks.append(status in ('updated', 'unchanged'))
        if status == 'nonregular':
            notes.append(f'qpk: note: refused to overwrite non-regular file {path}; add manually: {manual_cmd}')
        elif status in ('readonly', 'no_space'):
            reason = 'read-only' if status == 'readonly' else 'no space left on device'
            notes.append(f'qpk: note: skipped writing {path} ({reason}); add manually: {manual_cmd}')
    return oks[0], oks[1], notes

def dest_in_path():
    raw_path = os.environ.get('PATH', '')
    for entry in raw_path.split(os.pathsep):
        if not entry:
            continue
        try:
            if Path(entry).expanduser().resolve() == dest:
                return True
        except (OSError, RuntimeError):
            if os.path.normpath(entry) == str(dest):
                return True
    return False

def shell_source_commands():
    if is_default_install_dir():
        posix_cmd = '. "$HOME/.local/bin/qpk-env"'
        fish_cmd = 'source "$HOME/.local/bin/qpk-env.fish"'
    else:
        posix_cmd = f'. "{sh_double_quote_inner(str(dest / "qpk-env"))}"'
        fish_cmd = f'source {fish_single_quote(str(dest / "qpk-env.fish"))}'
    return posix_cmd, fish_cmd

def skip_status(exc):
    return 'no_space' if exc.errno in (errno.ENOSPC, errno.EDQUOT) else 'readonly'

def ensure_line_in_rc(rc_path, line):
    if parse_abs_env_dir(str(rc_path)) is None:
        return 'readonly', rc_path
    target = rc_path
    caller_uid = os.geteuid()
    if os.path.islink(rc_path):
        try:
            target = rc_path.resolve(strict=True)
            st = os.stat(target)
        except (OSError, RuntimeError):
            return 'readonly', rc_path
        if not stat.S_ISREG(st.st_mode) or st.st_uid != caller_uid:
            return 'readonly', rc_path
    if os.path.lexists(target):
        try:
            st = os.stat(target)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != caller_uid:
                return 'readonly', rc_path
            existing = target.read_bytes()
        except OSError:
            return 'readonly', rc_path
        # Bytes, like bin_links.zig: a start file need not be UTF-8.
        line_bytes = os.fsencode(line)
        if any(existing_line.strip(b' \t\r') == line_bytes for existing_line in existing.split(b'\n')):
            return 'unchanged', target
        if not os.access(target, os.W_OK):
            return 'readonly', rc_path
        prefix = b'' if (not existing or existing.endswith(b'\n')) else b'\n'
        try:
            with open(target, 'ab') as out:
                out.write(prefix + line_bytes + b'\n')
                out.flush()
                sync_fd(out.fileno())
            return 'updated', target
        except OSError as exc:
            return skip_status(exc), rc_path
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return skip_status(exc), rc_path
    if not os.access(target.parent, os.W_OK):
        return 'readonly', rc_path
    try:
        with open(target, 'w', encoding='utf-8') as out:
            out.write(line + '\n')
            out.flush()
            sync_fd(out.fileno())
        fsync_path(target.parent, is_dir=True)
        return 'updated', target
    except OSError as exc:
        return skip_status(exc), rc_path

def configure_shell_path(posix_env_ok=True, fish_env_ok=True):
    posix_cmd, fish_cmd = shell_source_commands()
    posix_manual_cmd, fish_manual_cmd = manual_path_commands()
    shell_name = Path(os.getenv('SHELL', '')).name
    active_is_fish = (shell_name == 'fish')
    active_env_ok = fish_env_ok if active_is_fish else posix_env_ok
    if active_is_fish:
        active_cmd = fish_cmd if fish_env_ok else fish_manual_cmd
    else:
        active_cmd = posix_cmd if posix_env_ok else posix_manual_cmd
    already_in_path = dest_in_path()
    updated = []
    notes = []
    if not active_env_ok or not modify_path or already_in_path:
        return already_in_path, active_cmd, updated, notes
    raw_home = os.getenv('HOME')
    home = parse_abs_env_dir(raw_home)
    if home is None:
        notes.append(
            f"qpk: note: skipped shell profile update because HOME is not an absolute path ('{raw_home or ''}'); add manually: {active_cmd}"
        )
        return already_in_path, active_cmd, updated, notes
    if shell_name == 'zsh':
        raw_zdotdir = os.getenv('ZDOTDIR')
        if raw_zdotdir:
            zdotdir = parse_abs_env_dir(raw_zdotdir)
            if zdotdir is None:
                notes.append(
                    f"qpk: note: skipped shell profile update because ZDOTDIR is not an absolute path ('{raw_zdotdir}'); add manually: {posix_cmd}"
                )
                targets = []
            else:
                targets = [(zdotdir/'.zshenv', posix_cmd)]
        else:
            targets = [(home/'.zshenv', posix_cmd)]
    elif shell_name == 'bash':
        targets = [(home/'.profile', posix_cmd)]
        for name in ('.bash_profile', '.bash_login', '.bashrc'):
            candidate = home/name
            if os.path.lexists(candidate):
                targets.append((candidate, posix_cmd))
    elif active_is_fish:
        raw_xdg = os.getenv('XDG_CONFIG_HOME')
        if raw_xdg:
            xdg_cfg = parse_abs_env_dir(raw_xdg)
            if xdg_cfg is None:
                notes.append(
                    f"qpk: note: skipped shell profile update because XDG_CONFIG_HOME is not an absolute path ('{raw_xdg}'); add manually: {fish_cmd}"
                )
                targets = []
            else:
                targets = [(xdg_cfg/'fish'/'conf.d'/'qpk.fish', fish_cmd)]
        else:
            targets = [(home/'.config'/'fish'/'conf.d'/'qpk.fish', fish_cmd)]
    else:
        targets = [(home/'.profile', posix_cmd)]
    for rc_path, cmd in targets:
        status, actual_path = ensure_line_in_rc(rc_path, cmd)
        if status == 'updated':
            updated.append(actual_path)
        elif status == 'readonly':
            notes.append(f'qpk: note: skipped read-only shell profile {rc_path}; add manually: {cmd}')
        elif status == 'no_space':
            notes.append(f'qpk: note: skipped shell profile {rc_path} (no space left on device); add manually: {cmd}')
    return already_in_path, active_cmd, updated, notes

def check_homebrew_conflict():
    if os.getenv('QPK_INSTALL_DIR'):
        return
    existing = shutil.which('qpk')
    if not existing:
        return
    existing_path = Path(existing)
    try:
        resolved = existing_path.resolve()
    except OSError:
        resolved = existing_path
    if resolved.parent == dest or existing_path.parent == dest:
        return
    parts = resolved.parts
    is_brew = (
        ('Cellar' in parts and 'qpk' in parts)
        or (len(parts) >= 3 and parts[1:3] == ('opt', 'homebrew'))
        or ('homebrew' in [p.lower() for p in parts])
    )
    if is_brew:
        raise SystemExit(
            f'qpk is already installed via Homebrew at {existing_path} (resolves to {resolved}). '
            'Keep one installation: run `brew upgrade quicksilver-ai/tap/qpk` to update it, '
            'or `brew uninstall qpk` before running this script '
            '(or set QPK_INSTALL_DIR to install separately).'
        )

if args.recover:
    prepare_dest_dir()
    with open_install_lock() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        recover_journal()
        remove_leftovers()
    print(f'Recovered Quickpack installation state in {dest}')
    raise SystemExit(0)

check_homebrew_conflict()
prepare_dest_dir()
with stage_dir() as tmp:
    stage = Path(tmp)
    sums = fetch('SHA256SUMS')
    check_signature(sums, fetch('SHA256SUMS.sig'))
    hashes = {}
    for line in sums.read_text().splitlines():
        digest, name = line.split('  ')
        if name in hashes or not re.fullmatch('[0-9a-f]{64}', digest):
            raise SystemExit('invalid checksum manifest')
        hashes[name] = digest
    proof = json.loads(verified('provenance.json').read_text())
    if (proof['repository'], proof['tag'], proof['zig']) != (repo, tag, zig_version):
        raise SystemExit('release provenance mismatch')
    name = f'qpk-{version}-{target}.tar.gz'
    if args.from_source:
        # The signed list names the archive that also has the packages which qpk needs. Up to 0.7.7 it is the
        # source archive: quickpack-<version>-... from 0.7.0 on, qpk-<version>-... before.
        bootstrap = f'quickpack-{version}-bootstrap.tar.gz'
        sources = [bootstrap] if bootstrap in hashes else [
            n for n in (f'quickpack-{version}-source.tar.gz', f'qpk-{version}-source.tar.gz') if n in hashes]
        if len(sources) != 1:
            raise SystemExit(f'expected one source archive in the release, found {len(sources)}')
        name = sources[0]
    archive = verified(name)
    if args.from_source:
        commit = proof.get('commit')
        if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-fA-F]{40}|[0-9a-fA-F]{64}', commit):
            raise SystemExit('source install requires valid 40- or 64-hex provenance commit')
        zig = shutil.which(os.getenv('ZIG', 'zig'))
        needs_zig = 'source install requires Zig ' + zig_version
        if not zig or run_tool(needs_zig, [zig,'version'], stdout=subprocess.PIPE, text=True).stdout.strip() != zig_version:
            raise SystemExit(needs_zig)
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
        run_tool(
            'the build from source failed',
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
        if target == 'darwin-arm64':
            require_macos(binaries/tool)
    does_not_run = 'does not run on this machine'
    if target.startswith('linux-') and not args.from_source:
        does_not_run += ' (the Linux archives need glibc)'
    for tool in tools:
        result = run_tool(f'the new {tool} {does_not_run}', [binaries/tool,'--version'],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
        expected = version if tool == 'qpk' else proof['quickdevice']
        if result.split()[:2] != [tool, expected]:
            raise SystemExit('wrong version for ' + tool)
        if tool == 'qpk' and '[test-key]' in result:
            raise SystemExit('refusing test-key qpk build')
    profile = run_tool('the new quickdevice cannot read this machine',
                       [binaries/'quickdevice','probe','--no-overlay','--no-metal','--json'],
                       stdout=subprocess.PIPE).stdout
    data = json.loads(profile)
    host_os, arch = target.split('-')
    if (not isinstance(data, dict) or data.get('schema_version') != 1 or
            data.get('os') != {'darwin':'macos', 'linux':'linux'}[host_os] or
            data.get('arch') != arch or data.get('provenance', {}).get('arch') != 'host'):
        raise SystemExit('invalid device profile')
    activate()
lines = [f'Installed qpk {version} and quickdevice in {dest}']
try:
    posix_env_ok, fish_env_ok, env_notes = write_env_files()
    already_in_path, active_cmd, updated_files, profile_notes = configure_shell_path(posix_env_ok, fish_env_ok)
except Exception as exc:
    posix_manual_cmd, fish_manual_cmd = manual_path_commands()
    shell_name = Path(os.getenv('SHELL', '')).name
    already_in_path = False
    active_cmd = fish_manual_cmd if shell_name == 'fish' else posix_manual_cmd
    updated_files = []
    env_notes = []
    profile_notes = [f'qpk: note: skipped shell PATH setup ({exc}); add manually: {active_cmd}']
lines += [f'qpk: updated shell profile: {path}' for path in updated_files]
lines += late_notes + env_notes + profile_notes
if not already_in_path:
    if updated_files:
        lines += [
            'Note: new shells have qpk on PATH automatically. To use qpk in this shell now, run:',
            f'  {active_cmd}',
        ]
    else:
        lines += ['To use qpk in this shell, run:', f'  {active_cmd}']
lines += ["Note: run 'qpk --help' for available commands and usage."]
try:
    sys.stdout.reconfigure(errors='backslashreplace')
    print('\n'.join(lines), flush=True)
except Exception:
    # The reader is gone. Drop the text, or Python exits with 120 when it flushes again.
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
PY
