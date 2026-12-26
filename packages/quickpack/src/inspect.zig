//! Single owner of `qpk inspect` — binary export & C header binding inspection.
//!
//! Reads Mach-O 64-bit (including Universal/Fat) and ELF 64-bit shared libraries directly
//! via read-only `fsopen.mapReadOnly` (zero `dlopen`, zero external `nm` subprocess, safe on
//! untrusted or cross-platform artifacts), pairs exported symbols with signatures and doc
//! comments parsed from C headers (`package.header` / `--header` + local `#include "..."`),
//! and emits deterministic, pipe-safe JSON (`quickpack.inspect.v1`) or Markdown on stdout.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");

pub const INSPECT_FORMAT_ID = "quickpack.inspect.v1";
pub const OPTIONS_SCHEMA_SYMBOL = "qs_engine_options_schema_v1";

pub const MAX_HEADER_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_HEADER_FILES: usize = 32;
pub const MAX_INCLUDE_DEPTH: usize = 8;
pub const MAX_BINARY_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_EXPORT_NAME_BYTES: usize = 4 * 1024;
pub const MAX_EXPORT_COUNT: usize = 65_536;
pub const MAX_TOTAL_EXPORT_NAME_BYTES: usize = 8 * 1024 * 1024;

pub const InspectError = error{
    InvalidBinary,
    UnsupportedBinary,
    InvalidHeaderPath,
    TooManyHeaders,
    IncludeDepthExceeded,
    InspectTargetMissing,
    PathEscape,
    IoFailed,
    OutOfMemory,
};

pub const OutputFormat = enum {
    json,
    md,

    pub fn fromString(s: []const u8) ?OutputFormat {
        if (std.mem.eql(u8, s, "json")) return .json;
        if (std.mem.eql(u8, s, "md") or std.mem.eql(u8, s, "markdown")) return .md;
        return null;
    }
};

pub const BinaryFormat = enum {
    none,
    macho64,
    elf64,

    pub fn asString(self: BinaryFormat) []const u8 {
        return switch (self) {
            .none => "none",
            .macho64 => "macho64",
            .elf64 => "elf64",
        };
    }
};

pub const SymbolKind = enum {
    function,
    data,
    other,

    pub fn asString(self: SymbolKind) []const u8 {
        return switch (self) {
            .function => "function",
            .data => "data",
            .other => "other",
        };
    }
};

pub const SymbolRole = enum {
    entrypoint,
    shutdown,
    exported,
    header_only,

    pub fn asString(self: SymbolRole) []const u8 {
        return switch (self) {
            .entrypoint => "entrypoint",
            .shutdown => "shutdown",
            .exported => "exported",
            .header_only => "header_only",
        };
    }
};

pub const DocSource = enum {
    header,
    builtin_contract,
    none,

    pub fn asString(self: DocSource) []const u8 {
        return switch (self) {
            .header => "header",
            .builtin_contract => "builtin_contract",
            .none => "none",
        };
    }
};

pub const BinaryExport = struct {
    name: []u8,
    kind: SymbolKind,

    pub fn deinit(self: *BinaryExport, a: Allocator) void {
        a.free(self.name);
    }
};

pub const BinaryInfo = struct {
    format: BinaryFormat = .none,
    arch: []const u8 = "unknown",
    exports: std.ArrayListUnmanaged(BinaryExport) = .empty,

    pub fn deinit(self: *BinaryInfo, a: Allocator) void {
        for (self.exports.items) |*e| e.deinit(a);
        self.exports.deinit(a);
    }
};

pub const HeaderDecl = struct {
    name: []u8,
    kind: SymbolKind,
    signature: []u8,
    return_type: []u8,
    params: ?[]u8 = null,
    header: []u8,
    line: usize,
    doc: ?[]u8 = null,

    pub fn deinit(self: *HeaderDecl, a: Allocator) void {
        a.free(self.name);
        a.free(self.signature);
        a.free(self.return_type);
        if (self.params) |p| a.free(p);
        a.free(self.header);
        if (self.doc) |d| a.free(d);
    }
};

pub const HeaderParseResult = struct {
    headers: std.ArrayListUnmanaged([]u8) = .empty,
    decls: std.ArrayListUnmanaged(HeaderDecl) = .empty,

    pub fn deinit(self: *HeaderParseResult, a: Allocator) void {
        for (self.headers.items) |h| a.free(h);
        self.headers.deinit(a);
        for (self.decls.items) |*d| d.deinit(a);
        self.decls.deinit(a);
    }
};

pub const InspectedSymbol = struct {
    name: []u8,
    kind: SymbolKind,
    role: SymbolRole,
    in_binary: bool,
    documented: bool,
    doc_source: DocSource,
    signature: ?[]u8 = null,
    return_type: ?[]u8 = null,
    params: ?[]u8 = null,
    header: ?[]u8 = null,
    line: ?usize = null,
    doc: ?[]u8 = null,

    pub fn deinit(self: *InspectedSymbol, a: Allocator) void {
        a.free(self.name);
        if (self.signature) |s| a.free(s);
        if (self.return_type) |s| a.free(s);
        if (self.params) |s| a.free(s);
        if (self.header) |s| a.free(s);
        if (self.doc) |s| a.free(s);
    }
};

pub const PackageMeta = struct {
    name: ?[]const u8 = null,
    version: ?[]const u8 = null,
    kind: ?[]const u8 = null,
    header: ?[]const u8 = null,
};

pub const Report = struct {
    target: []u8,
    endpoint: ?[]u8 = null,
    package_name: ?[]u8 = null,
    package_version: ?[]u8 = null,
    package_kind: ?[]u8 = null,
    package_header: ?[]u8 = null,
    binary_path: ?[]u8 = null,
    binary_present: bool = false,
    binary_format: BinaryFormat = .none,
    binary_arch: []const u8 = "unknown",
    entrypoint_symbol: ?[]u8 = null,
    shutdown_symbol: ?[]u8 = null,
    options_schema_symbol: ?[]u8 = null,
    headers: std.ArrayListUnmanaged([]u8) = .empty,
    symbols: std.ArrayListUnmanaged(InspectedSymbol) = .empty,
    header_only: std.ArrayListUnmanaged(InspectedSymbol) = .empty,

    pub fn deinit(self: *Report, a: Allocator) void {
        a.free(self.target);
        if (self.endpoint) |s| a.free(s);
        if (self.package_name) |s| a.free(s);
        if (self.package_version) |s| a.free(s);
        if (self.package_kind) |s| a.free(s);
        if (self.package_header) |s| a.free(s);
        if (self.binary_path) |s| a.free(s);
        if (self.entrypoint_symbol) |s| a.free(s);
        if (self.shutdown_symbol) |s| a.free(s);
        if (self.options_schema_symbol) |s| a.free(s);
        for (self.headers.items) |h| a.free(h);
        self.headers.deinit(a);
        for (self.symbols.items) |*s| s.deinit(a);
        self.symbols.deinit(a);
        for (self.header_only.items) |*s| s.deinit(a);
        self.header_only.deinit(a);
    }
};

pub const BuildReportOptions = struct {
    target: []const u8,
    endpoint: ?[]const u8 = null,
    package: PackageMeta = .{},
    binary_path: ?[]const u8 = null,
    binary_present: bool = false,
    binary_info: ?*const BinaryInfo = null,
    entrypoint_symbol: ?[]const u8 = null,
    shutdown_symbol: ?[]const u8 = null,
    header_parse: ?*const HeaderParseResult = null,
};

// ── Well-Known Quicksilver Cross-Package ABI Contracts ──────────────────────

const BuiltinContract = struct {
    name: []const u8,
    kind: SymbolKind,
    signature: []const u8,
    return_type: []const u8,
    params: ?[]const u8,
    doc: []const u8,
};

const BUILTIN_CONTRACTS = [_]BuiltinContract{
    .{
        .name = "qs_engine_plugin_init_v2",
        .kind = .function,
        .signature = "int qs_engine_plugin_init_v2(QsEngine* out_table, uint32_t cap, uint32_t* out_written)",
        .return_type = "int",
        .params = "QsEngine* out_table, uint32_t cap, uint32_t* out_written",
        .doc = "Quicksilver copy-out model engine entrypoint (packages/quickengine/include/quickengine.h, QS_ENGINE_ABI_VERSION = 2). Copies QsEngine into the host buffer and returns 0 on success.",
    },
    .{
        .name = OPTIONS_SCHEMA_SYMBOL,
        .kind = .function,
        .signature = "size_t qs_engine_options_schema_v1(uint8_t* out_buf, size_t cap)",
        .return_type = "size_t",
        .params = "uint8_t* out_buf, size_t cap",
        .doc = "Optional copy-out engine option schema symbol (packages/quickengine/include/quickengine.h, QS_MAX_OPTIONS_SCHEMA_BYTES = 65536). Returns the UTF-8 JSON byte length and copies it into out_buf without NUL when cap is sufficient; loads no model or GPU resources. Consumed by `qsrv recipe help` and pre-load validation.",
    },
    .{
        .name = "qs_engine_register_model",
        .kind = .function,
        .signature = "int qs_engine_register_model(const QsModelVtable* vtable)",
        .return_type = "int",
        .params = "const QsModelVtable* vtable",
        .doc = "Registers a copy-out QsModelVtable (ABI v3) backend with quickengine (packages/quickengine/include/quickengine.h, QS_MODEL_ABI_VERSION = 3). Returns 0 on success.",
    },
    .{
        .name = "qs_engine_v1",
        .kind = .data,
        .signature = "extern const MlxServeEngine qs_engine_v1",
        .return_type = "const MlxServeEngine",
        .params = null,
        .doc = "Removed legacy Quicksilver engine ABI v1 symbol (refused by qsrv; export qs_engine_plugin_init_v2 instead).",
    },
    .{
        .name = "mlx_serve_engine_v1",
        .kind = .data,
        .signature = "extern const MlxServeEngine mlx_serve_engine_v1",
        .return_type = "const MlxServeEngine",
        .params = null,
        .doc = "External mlx-serve ABI v1 engine vtable symbol (loaded by qsrv through the single-owner copy-out compatibility reader).",
    },
    .{
        .name = "qs_backend_plugin_init_v3",
        .kind = .function,
        .signature = "int qs_backend_plugin_init_v3(QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi_version)",
        .return_type = "int",
        .params = "QsBackendVTable* out_vt, uint32_t out_cap, uint32_t* out_written, uint32_t* out_abi_version",
        .doc = "Quicksilver dynamic GPU backend plugin entrypoint (include/quicksilver_backend.h, QS_BACKEND_ABI_VERSION = 8). Copies the backend VTable into the host-owned buffer and returns 0 on success.",
    },
    .{
        .name = "qs_ext_init_backend",
        .kind = .function,
        .signature = "int qs_ext_init_backend(int backend_kind)",
        .return_type = "int",
        .params = "int backend_kind",
        .doc = "Select active Quicksilver GPU backend before the first op (include/quicksilver_ext.h; QS_BACKEND_METAL=0, CUDA=1, HIP=2, RDNA4_HSA=3). Returns 0 on success, -1 on failure.",
    },
    .{
        .name = "qs_ext_shutdown",
        .kind = .function,
        .signature = "int qs_ext_shutdown(void)",
        .return_type = "int",
        .params = "void",
        .doc = "Close the Quicksilver global extension registry, quiesce active runtime streams, run plugin deinit callbacks, and destroy the runtime (include/quicksilver_ext.h). Returns 0 on success.",
    },
};

fn findBuiltinContract(name: []const u8) ?BuiltinContract {
    for (BUILTIN_CONTRACTS) |c| {
        if (std.mem.eql(u8, c.name, name)) return c;
    }
    return null;
}

// ── Binary Export Parsers (Pure Zig Mach-O 64 + Fat + ELF 64) ───────────────

const MH_MAGIC_64: u32 = 0xFEEDFACF;
const FAT_MAGIC_BE: u32 = 0xCAFEBABE;
const FAT_MAGIC_64_BE: u32 = 0xCAFEBABF;

const CPU_TYPE_X86_64: u32 = 0x01000007;
const CPU_TYPE_ARM64: u32 = 0x0100000C;

const LC_SYMTAB: u32 = 0x02;
const LC_SEGMENT_64: u32 = 0x19;

const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x80000000;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x00000400;

const N_STAB: u8 = 0xE0;
const N_PEXT: u8 = 0x10;
const N_TYPE: u8 = 0x0E;
const N_EXT: u8 = 0x01;
const N_SECT: u8 = 0x0E;

const ELF_MAGIC = "\x7fELF";
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_DYNSYM: u32 = 11;
const SHN_UNDEF: u16 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STT_SECTION: u8 = 3;
const STT_FILE: u8 = 4;
const STV_DEFAULT: u8 = 0;
const STV_PROTECTED: u8 = 3;

fn readU16Le(bytes: []const u8, off: usize) InspectError!u16 {
    const end = std.math.add(usize, off, 2) catch return error.InvalidBinary;
    if (end > bytes.len) return error.InvalidBinary;
    return std.mem.readInt(u16, bytes[off..end][0..2], .little);
}

fn readU32Le(bytes: []const u8, off: usize) InspectError!u32 {
    const end = std.math.add(usize, off, 4) catch return error.InvalidBinary;
    if (end > bytes.len) return error.InvalidBinary;
    return std.mem.readInt(u32, bytes[off..end][0..4], .little);
}

fn readU64Le(bytes: []const u8, off: usize) InspectError!u64 {
    const end = std.math.add(usize, off, 8) catch return error.InvalidBinary;
    if (end > bytes.len) return error.InvalidBinary;
    return std.mem.readInt(u64, bytes[off..end][0..8], .little);
}

fn readU32Be(bytes: []const u8, off: usize) InspectError!u32 {
    const end = std.math.add(usize, off, 4) catch return error.InvalidBinary;
    if (end > bytes.len) return error.InvalidBinary;
    return std.mem.readInt(u32, bytes[off..end][0..4], .big);
}

fn readU64Be(bytes: []const u8, off: usize) InspectError!u64 {
    const end = std.math.add(usize, off, 8) catch return error.InvalidBinary;
    if (end > bytes.len) return error.InvalidBinary;
    return std.mem.readInt(u64, bytes[off..end][0..8], .big);
}

fn machoArchName(cputype: u32) []const u8 {
    return switch (cputype) {
        CPU_TYPE_ARM64 => "arm64",
        CPU_TYPE_X86_64 => "x86_64",
        else => "unknown",
    };
}

fn elfArchName(machine: u16) []const u8 {
    return switch (machine) {
        EM_AARCH64 => "arm64",
        EM_X86_64 => "x86_64",
        else => "unknown",
    };
}

fn isSyntheticMachOSymbol(name: []const u8) bool {
    return std.mem.eql(u8, name, "_mh_dylib_header") or
        std.mem.eql(u8, name, "_mh_execute_header") or
        std.mem.eql(u8, name, "_mh_bundle_header") or
        std.mem.eql(u8, name, "_mh_dylinker_header") or
        std.mem.startsWith(u8, name, "radr://");
}

fn isSyntheticElfSymbol(name: []const u8) bool {
    return std.mem.eql(u8, name, "_init") or
        std.mem.eql(u8, name, "_fini") or
        std.mem.eql(u8, name, "_edata") or
        std.mem.eql(u8, name, "_end") or
        std.mem.eql(u8, name, "__bss_start") or
        std.mem.eql(u8, name, "__gmon_start__");
}

fn sortAndDedupeExports(a: Allocator, list: *std.ArrayListUnmanaged(BinaryExport)) void {
    std.mem.sort(BinaryExport, list.items, {}, struct {
        fn less(_: void, lhs: BinaryExport, rhs: BinaryExport) bool {
            return std.mem.lessThan(u8, lhs.name, rhs.name);
        }
    }.less);
    if (list.items.len <= 1) return;
    var write_idx: usize = 1;
    var read_idx: usize = 1;
    while (read_idx < list.items.len) : (read_idx += 1) {
        if (std.mem.eql(u8, list.items[write_idx - 1].name, list.items[read_idx].name)) {
            list.items[read_idx].deinit(a);
        } else {
            list.items[write_idx] = list.items[read_idx];
            write_idx += 1;
        }
    }
    list.items.len = write_idx;
}

fn readCStringAt(strtab: []const u8, off: usize) ?[]const u8 {
    if (off >= strtab.len) return null;
    const rest = strtab[off..];
    const nul = std.mem.indexOfScalar(u8, rest, 0) orelse return null;
    return rest[0..nul];
}

fn parseMachO64(a: Allocator, bytes: []const u8) InspectError!BinaryInfo {
    if (bytes.len < 32) return error.InvalidBinary;
    const magic = try readU32Le(bytes, 0);
    if (magic != MH_MAGIC_64) return error.InvalidBinary;
    const cputype = try readU32Le(bytes, 4);
    const ncmds = try readU32Le(bytes, 16);
    const sizeofcmds = try readU32Le(bytes, 20);
    const cmds_end = std.math.add(usize, 32, sizeofcmds) catch return error.InvalidBinary;
    if (cmds_end > bytes.len) return error.InvalidBinary;

    var section_kinds: std.ArrayListUnmanaged(SymbolKind) = .empty;
    defer section_kinds.deinit(a);

    var symoff: u32 = 0;
    var nsyms: u32 = 0;
    var stroff: u32 = 0;
    var strsize: u32 = 0;
    var has_symtab = false;

    var off: usize = 32;
    var cmd_i: u32 = 0;
    while (cmd_i < ncmds) : (cmd_i += 1) {
        if (off + 8 > cmds_end) return error.InvalidBinary;
        const cmd = try readU32Le(bytes, off);
        const cmdsize = try readU32Le(bytes, off + 4);
        if (cmdsize < 8) return error.InvalidBinary;
        const next_off = std.math.add(usize, off, cmdsize) catch return error.InvalidBinary;
        if (next_off > cmds_end) return error.InvalidBinary;

        if (cmd == LC_SEGMENT_64) {
            if (cmdsize < 72) return error.InvalidBinary;
            const nsects = try readU32Le(bytes, off + 64);
            const sects_bytes = std.math.mul(usize, nsects, 80) catch return error.InvalidBinary;
            const sects_end = std.math.add(usize, off + 72, sects_bytes) catch return error.InvalidBinary;
            if (sects_end > next_off) return error.InvalidBinary;
            var si: u32 = 0;
            while (si < nsects) : (si += 1) {
                const s_off = off + 72 + @as(usize, si) * 80;
                const sectname_raw = bytes[s_off .. s_off + 16];
                const sectname = std.mem.sliceTo(sectname_raw, 0);
                const s_flags = try readU32Le(bytes, s_off + 64);
                const is_code = (s_flags & (S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS)) != 0 or
                    std.mem.eql(u8, sectname, "__text");
                try section_kinds.append(a, if (is_code) .function else .data);
            }
        } else if (cmd == LC_SYMTAB) {
            if (cmdsize < 24) return error.InvalidBinary;
            symoff = try readU32Le(bytes, off + 8);
            nsyms = try readU32Le(bytes, off + 12);
            stroff = try readU32Le(bytes, off + 16);
            strsize = try readU32Le(bytes, off + 20);
            has_symtab = true;
        }
        off = next_off;
    }

    var info: BinaryInfo = .{
        .format = .macho64,
        .arch = machoArchName(cputype),
    };
    errdefer info.deinit(a);

    if (!has_symtab or nsyms == 0) return info;

    const sym_bytes = std.math.mul(usize, nsyms, 16) catch return error.InvalidBinary;
    const sym_end = std.math.add(usize, symoff, sym_bytes) catch return error.InvalidBinary;
    const str_end = std.math.add(usize, stroff, strsize) catch return error.InvalidBinary;
    if (sym_end > bytes.len or str_end > bytes.len) return error.InvalidBinary;
    const strtab = bytes[stroff..str_end];

    var total_name_bytes: usize = 0;
    var sym_i: u32 = 0;
    while (sym_i < nsyms) : (sym_i += 1) {
        const e_off = @as(usize, symoff) + @as(usize, sym_i) * 16;
        const n_strx = try readU32Le(bytes, e_off);
        const n_type = bytes[e_off + 4];
        const n_sect = bytes[e_off + 5];

        if ((n_type & (N_STAB | N_PEXT)) != 0) continue;
        if ((n_type & N_EXT) == 0) continue;
        if ((n_type & N_TYPE) != N_SECT) continue;

        const raw_name = readCStringAt(strtab, n_strx) orelse continue;
        if (raw_name.len == 0) continue;
        const clean_name = if (raw_name[0] == '_') raw_name[1..] else raw_name;
        if (clean_name.len == 0 or isSyntheticMachOSymbol(clean_name)) continue;

        if (clean_name.len > MAX_EXPORT_NAME_BYTES) return error.InvalidBinary;
        if (info.exports.items.len >= MAX_EXPORT_COUNT) return error.InvalidBinary;
        total_name_bytes = std.math.add(usize, total_name_bytes, clean_name.len) catch return error.InvalidBinary;
        if (total_name_bytes > MAX_TOTAL_EXPORT_NAME_BYTES) return error.InvalidBinary;

        const kind: SymbolKind = if (n_sect >= 1 and n_sect <= section_kinds.items.len)
            section_kinds.items[n_sect - 1]
        else
            .other;

        const dup = try a.dupe(u8, clean_name);
        errdefer a.free(dup);
        try info.exports.append(a, .{ .name = dup, .kind = kind });
    }

    sortAndDedupeExports(a, &info.exports);
    return info;
}

fn parseMachOFat(a: Allocator, bytes: []const u8, is_64: bool) InspectError!BinaryInfo {
    if (bytes.len < 8) return error.InvalidBinary;
    const nfat = try readU32Be(bytes, 4);
    if (nfat == 0 or nfat > 64) return error.InvalidBinary;

    const preferred_cpu: u32 = switch (builtin.cpu.arch) {
        .aarch64 => CPU_TYPE_ARM64,
        .x86_64 => CPU_TYPE_X86_64,
        else => 0,
    };

    const entry_size: usize = if (is_64) 32 else 20;
    const table_bytes = std.math.mul(usize, nfat, entry_size) catch return error.InvalidBinary;
    const table_end = std.math.add(usize, 8, table_bytes) catch return error.InvalidBinary;
    if (table_end > bytes.len) {
        return error.InvalidBinary;
    }

    var fallback_slice: ?[]const u8 = null;
    var i: u32 = 0;
    while (i < nfat) : (i += 1) {
        const off = 8 + @as(usize, i) * entry_size;
        const cputype = try readU32Be(bytes, off);
        const slice_off_u64: u64 = if (is_64) try readU64Be(bytes, off + 8) else try readU32Be(bytes, off + 8);
        const slice_len_u64: u64 = if (is_64) try readU64Be(bytes, off + 16) else try readU32Be(bytes, off + 12);
        const slice_off: usize = std.math.cast(usize, slice_off_u64) orelse return error.InvalidBinary;
        const slice_len: usize = std.math.cast(usize, slice_len_u64) orelse return error.InvalidBinary;
        const slice_end = std.math.add(usize, slice_off, slice_len) catch return error.InvalidBinary;
        if (slice_end > bytes.len or slice_len < 32) return error.InvalidBinary;

        const slice = bytes[slice_off..slice_end];
        if ((try readU32Le(slice, 0)) != MH_MAGIC_64) continue;
        if (cputype == preferred_cpu) return parseMachO64(a, slice);
        if (fallback_slice == null) fallback_slice = slice;
    }

    if (fallback_slice) |sl| return parseMachO64(a, sl);
    return error.UnsupportedBinary;
}

fn parseElf64(a: Allocator, bytes: []const u8) InspectError!BinaryInfo {
    if (bytes.len < 64) return error.InvalidBinary;
    if (bytes[4] != ELFCLASS64 or bytes[5] != ELFDATA2LSB) return error.UnsupportedBinary;

    const e_machine = try readU16Le(bytes, 18);
    const e_shoff_u64 = try readU64Le(bytes, 40);
    const e_shentsize = try readU16Le(bytes, 58);
    const e_shnum = try readU16Le(bytes, 60);

    var info: BinaryInfo = .{
        .format = .elf64,
        .arch = elfArchName(e_machine),
    };
    errdefer info.deinit(a);

    if (e_shoff_u64 == 0) return info;
    if (e_shnum == 0) return error.UnsupportedBinary;
    if (e_shentsize < 64) return error.InvalidBinary;

    const shoff: usize = std.math.cast(usize, e_shoff_u64) orelse return error.InvalidBinary;
    const sh_total = std.math.mul(usize, e_shnum, e_shentsize) catch return error.InvalidBinary;
    const sh_end = std.math.add(usize, shoff, sh_total) catch return error.InvalidBinary;
    if (sh_end > bytes.len) return error.InvalidBinary;

    var dynsym_idx: ?usize = null;
    var symtab_idx: ?usize = null;
    var si: usize = 0;
    while (si < e_shnum) : (si += 1) {
        const s_off = shoff + si * e_shentsize;
        const sh_type = try readU32Le(bytes, s_off + 4);
        if (sh_type == SHT_DYNSYM) dynsym_idx = si;
        if (sh_type == SHT_SYMTAB) symtab_idx = si;
    }

    const chosen_idx = dynsym_idx orelse symtab_idx orelse return info;
    const sym_sec_off = shoff + chosen_idx * e_shentsize;
    const sym_off_u64 = try readU64Le(bytes, sym_sec_off + 24);
    const sym_size_u64 = try readU64Le(bytes, sym_sec_off + 32);
    const sym_link = try readU32Le(bytes, sym_sec_off + 40);
    const sym_entsize_u64 = try readU64Le(bytes, sym_sec_off + 56);

    if (sym_link >= e_shnum) return error.InvalidBinary;
    const entsize: usize = if (sym_entsize_u64 == 0) 24 else (std.math.cast(usize, sym_entsize_u64) orelse return error.InvalidBinary);
    if (entsize < 24) return error.InvalidBinary;

    const str_sec_off = shoff + @as(usize, sym_link) * e_shentsize;
    if ((try readU32Le(bytes, str_sec_off + 4)) != SHT_STRTAB) return error.InvalidBinary;
    const str_off: usize = std.math.cast(usize, try readU64Le(bytes, str_sec_off + 24)) orelse return error.InvalidBinary;
    const str_size: usize = std.math.cast(usize, try readU64Le(bytes, str_sec_off + 32)) orelse return error.InvalidBinary;
    const str_end = std.math.add(usize, str_off, str_size) catch return error.InvalidBinary;
    if (str_end > bytes.len) return error.InvalidBinary;
    const strtab = bytes[str_off..str_end];

    const sym_off: usize = std.math.cast(usize, sym_off_u64) orelse return error.InvalidBinary;
    const sym_size: usize = std.math.cast(usize, sym_size_u64) orelse return error.InvalidBinary;
    const sym_end = std.math.add(usize, sym_off, sym_size) catch return error.InvalidBinary;
    if (sym_end > bytes.len) return error.InvalidBinary;

    const count = sym_size / entsize;
    var total_name_bytes: usize = 0;
    var i: usize = 0;
    while (i < count) : (i += 1) {
        const e_off = sym_off + i * entsize;
        const st_name = try readU32Le(bytes, e_off);
        const st_info = bytes[e_off + 4];
        const st_other = bytes[e_off + 5];
        const st_shndx = try readU16Le(bytes, e_off + 6);

        if (st_name == 0 or st_shndx == SHN_UNDEF) continue;
        const bind = st_info >> 4;
        const sym_type = st_info & 0x0F;
        const vis = st_other & 0x03;

        if (bind != STB_GLOBAL and bind != STB_WEAK) continue;
        if (vis != STV_DEFAULT and vis != STV_PROTECTED) continue;
        if (sym_type == STT_SECTION or sym_type == STT_FILE) continue;

        const name = readCStringAt(strtab, st_name) orelse continue;
        if (name.len == 0 or isSyntheticElfSymbol(name)) continue;

        if (name.len > MAX_EXPORT_NAME_BYTES) return error.InvalidBinary;
        if (info.exports.items.len >= MAX_EXPORT_COUNT) return error.InvalidBinary;
        total_name_bytes = std.math.add(usize, total_name_bytes, name.len) catch return error.InvalidBinary;
        if (total_name_bytes > MAX_TOTAL_EXPORT_NAME_BYTES) return error.InvalidBinary;

        const kind: SymbolKind = switch (sym_type) {
            STT_FUNC => .function,
            STT_OBJECT => .data,
            else => .other,
        };

        const dup = try a.dupe(u8, name);
        errdefer a.free(dup);
        try info.exports.append(a, .{ .name = dup, .kind = kind });
    }

    sortAndDedupeExports(a, &info.exports);
    return info;
}

/// Parses exported public symbols from an in-memory Mach-O 64-bit, Mach-O Universal/Fat,
/// or ELF 64-bit binary buffer.
pub fn parseBinaryExports(a: Allocator, bytes: []const u8) InspectError!BinaryInfo {
    if (bytes.len < 4) return error.InvalidBinary;
    if (std.mem.eql(u8, bytes[0..4], ELF_MAGIC)) {
        return parseElf64(a, bytes);
    }
    const magic_le = try readU32Le(bytes, 0);
    if (magic_le == MH_MAGIC_64) {
        return parseMachO64(a, bytes);
    }
    const magic_be = try readU32Be(bytes, 0);
    if (magic_be == FAT_MAGIC_BE) {
        return parseMachOFat(a, bytes, false);
    }
    if (magic_be == FAT_MAGIC_64_BE) {
        return parseMachOFat(a, bytes, true);
    }
    return error.UnsupportedBinary;
}

fn mapFsOpenInspectErr(err: fsopen.Error) InspectError {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        fsopen.Error.NotRegular => error.InvalidBinary,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape => error.PathEscape,
        else => error.IoFailed,
    };
}

/// Returns true when a CLI `target` string refers to a binary file path rather than a
/// Quickpack dependency name.
pub fn looksLikeBinaryPath(a: Allocator, target: []const u8) InspectError!bool {
    if (std.mem.indexOfScalar(u8, target, '/') != null) return true;
    if (std.mem.endsWith(u8, target, ".dylib") or
        std.mem.endsWith(u8, target, ".so") or
        std.mem.endsWith(u8, target, ".dll") or
        std.mem.endsWith(u8, target, ".a"))
    {
        return true;
    }
    const st = fsopen.statAnyOptional(a, fsopen.CWD, target, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| return mapFsOpenInspectErr(err);
    if (st) |s| return s.kind == .file;
    return false;
}

/// Memory-maps a user-typed binary path read-only via `fsopen` and parses its exported symbols.
pub fn inspectBinaryTyped(a: Allocator, anchor_fd: fsopen.Fd, path: []const u8) InspectError!BinaryInfo {
    const st = fsopen.statAnyOptional(a, anchor_fd, path, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| return mapFsOpenInspectErr(err);
    if (st == null) return error.InspectTargetMissing;
    var mapped = fsopen.mapReadOnly(a, anchor_fd, path, .{
        .source = .typed,
        .max_bytes = MAX_BINARY_BYTES,
    }) catch |err| return mapFsOpenInspectErr(err);
    defer mapped.close();
    return parseBinaryExports(a, mapped.data);
}

/// Memory-maps a project-relative binary path read-only via `fsopen` and parses its exported symbols.
pub fn inspectBinaryProject(a: Allocator, anchor_fd: fsopen.Fd, path: []const u8) InspectError!BinaryInfo {
    const st = fsopen.statAnyOptional(a, anchor_fd, path, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| return mapFsOpenInspectErr(err);
    if (st == null) return error.InspectTargetMissing;
    var mapped = fsopen.mapReadOnly(a, anchor_fd, path, .{
        .source = .project,
        .max_bytes = MAX_BINARY_BYTES,
    }) catch |err| return mapFsOpenInspectErr(err);
    defer mapped.close();
    return parseBinaryExports(a, mapped.data);
}

// ── C Header Signature & Doc Comment Parser ─────────────────────────────────

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn isIdentChar(c: u8) bool {
    return isIdentStart(c) or (c >= '0' and c <= '9');
}

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

fn trimSpaces(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

fn isDecorativeBannerLine(line: []const u8) bool {
    const t = trimSpaces(line);
    if (t.len == 0) return false;
    var has_alnum = false;
    for (t) |ch| {
        if ((ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or (ch >= '0' and ch <= '9')) {
            has_alnum = true;
            break;
        }
    }
    if (!has_alnum) return true;
    // Skip section dividers like `── Exported C11 Functions ──`.
    if (std.mem.indexOf(u8, t, "\xe2\x94\x80\xe2\x94\x80") != null) return true;
    return false;
}

fn appendDocLine(a: Allocator, doc_lines: *std.ArrayListUnmanaged([]u8), raw: []const u8) Allocator.Error!void {
    const trimmed_end = std.mem.trimEnd(u8, raw, " \t\r");
    if (isDecorativeBannerLine(trimmed_end)) return;
    if (trimmed_end.len == 0) {
        if (doc_lines.items.len == 0) return;
        if (doc_lines.items[doc_lines.items.len - 1].len == 0) return;
    }
    const dup = try a.dupe(u8, trimmed_end);
    errdefer a.free(dup);
    try doc_lines.append(a, dup);
}

fn clearDocLines(a: Allocator, doc_lines: *std.ArrayListUnmanaged([]u8)) void {
    for (doc_lines.items) |l| a.free(l);
    doc_lines.clearRetainingCapacity();
}

fn takeDocString(a: Allocator, doc_lines: *std.ArrayListUnmanaged([]u8)) Allocator.Error!?[]u8 {
    defer clearDocLines(a, doc_lines);
    var end = doc_lines.items.len;
    while (end > 0 and doc_lines.items[end - 1].len == 0) : (end -= 1) {}
    if (end == 0) return null;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    for (doc_lines.items[0..end], 0..) |line, idx| {
        if (idx > 0) try out.append(a, '\n');
        try out.appendSlice(a, line);
    }
    return try out.toOwnedSlice(a);
}

fn collapseWhitespace(a: Allocator, raw: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    var in_space = true;
    for (raw) |c| {
        if (isSpace(c)) {
            if (!in_space) {
                try out.append(a, ' ');
                in_space = true;
            }
        } else {
            try out.append(a, c);
            in_space = false;
        }
    }
    while (out.items.len > 0 and out.items[out.items.len - 1] == ' ') {
        out.items.len -= 1;
    }
    return try out.toOwnedSlice(a);
}

fn stripExternPrefix(s: []const u8) []const u8 {
    const t = trimSpaces(s);
    if (std.mem.startsWith(u8, t, "extern ") or std.mem.startsWith(u8, t, "extern\t")) {
        return trimSpaces(t["extern".len..]);
    }
    return t;
}

fn isIgnoredDeclPrefix(s: []const u8) bool {
    const prefixes = [_][]const u8{
        "typedef ",
        "typedef\t",
        "static ",
        "static\t",
        "_Static_assert",
        "static_assert",
        "QS_STATIC_ASSERT",
        "struct ",
        "enum ",
        "union ",
    };
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, s, p)) {
            // Allow `struct Foo* fn(...)` or `enum Bar fn(...)` if it has `(`.
            if ((std.mem.eql(u8, p, "struct ") or std.mem.eql(u8, p, "enum ") or std.mem.eql(u8, p, "union ")) and
                std.mem.indexOfScalar(u8, s, '(') != null)
            {
                return false;
            }
            return true;
        }
    }
    return false;
}

fn isExternCLinkagePrefix(raw: []const u8) bool {
    const t = trimSpaces(raw);
    if (!std.mem.startsWith(u8, t, "extern")) return false;
    const after = trimSpaces(t["extern".len..]);
    return std.mem.eql(u8, after, "\"C\"");
}

fn parseLocalIncludeTarget(directive_line: []const u8) ?[]const u8 {
    const t = trimSpaces(directive_line);
    if (t.len == 0 or t[0] != '#') return null;
    const after_hash = trimSpaces(t[1..]);
    if (!std.mem.startsWith(u8, after_hash, "include")) return null;
    const after_inc = trimSpaces(after_hash["include".len..]);
    if (after_inc.len < 3 or after_inc[0] != '"') return null;
    const end_q = std.mem.indexOfScalarPos(u8, after_inc, 1, '"') orelse return null;
    const target = after_inc[1..end_q];
    if (target.len == 0) return null;
    return target;
}

fn joinRelHeaderPath(a: Allocator, current_header: []const u8, include_rel: []const u8) Allocator.Error!?[]u8 {
    if (include_rel.len == 0 or include_rel[0] == '/' or std.mem.indexOfScalar(u8, include_rel, '\\') != null) {
        return null;
    }
    var parts: std.ArrayListUnmanaged([]const u8) = .empty;
    defer parts.deinit(a);

    if (std.mem.lastIndexOfScalar(u8, current_header, '/')) |slash| {
        var dir_it = std.mem.splitScalar(u8, current_header[0..slash], '/');
        while (dir_it.next()) |seg| {
            if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
            try parts.append(a, seg);
        }
    }

    var inc_it = std.mem.splitScalar(u8, include_rel, '/');
    while (inc_it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (parts.items.len == 0) return null;
            parts.items.len -= 1;
            continue;
        }
        try parts.append(a, seg);
    }

    if (parts.items.len == 0) return null;
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);
    for (parts.items, 0..) |seg, idx| {
        if (idx > 0) try out.append(a, '/');
        try out.appendSlice(a, seg);
    }
    return try out.toOwnedSlice(a);
}

fn findMatchingParen(s: []const u8, open_idx: usize) ?usize {
    var depth: usize = 0;
    var i: usize = open_idx;
    while (i < s.len) : (i += 1) {
        if (s[i] == '(') {
            depth += 1;
        } else if (s[i] == ')') {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

fn parseDeclInto(
    a: Allocator,
    result: *HeaderParseResult,
    decl_raw: []const u8,
    header_path: []const u8,
    line: usize,
    doc_opt: ?[]u8,
) Allocator.Error!void {
    var doc_owned = doc_opt;
    defer if (doc_owned) |d| a.free(d);

    const collapsed = try collapseWhitespace(a, decl_raw);
    defer a.free(collapsed);
    if (collapsed.len == 0 or isIgnoredDeclPrefix(collapsed)) return;

    if (std.mem.indexOfScalar(u8, collapsed, '(')) |open_paren| {
        const close_paren = findMatchingParen(collapsed, open_paren) orelse return;
        const before_paren = trimSpaces(collapsed[0..open_paren]);
        if (before_paren.len == 0) return;

        // Extract function identifier right before `(`.
        var name_start = before_paren.len;
        while (name_start > 0 and isIdentChar(before_paren[name_start - 1])) : (name_start -= 1) {}
        const name = before_paren[name_start..];
        if (name.len == 0 or !isIdentStart(name[0])) return;

        const ret_raw = stripExternPrefix(before_paren[0..name_start]);
        if (ret_raw.len == 0) return;
        const params_raw = trimSpaces(collapsed[open_paren + 1 .. close_paren]);

        // Avoid duplicate symbol entries (prefer one with doc if first lacked one).
        for (result.decls.items) |*existing| {
            if (std.mem.eql(u8, existing.name, name)) {
                if (existing.doc == null and doc_owned != null) {
                    existing.doc = doc_owned;
                    doc_owned = null;
                }
                return;
            }
        }

        const name_dup = try a.dupe(u8, name);
        errdefer a.free(name_dup);
        const ret_dup = try a.dupe(u8, ret_raw);
        errdefer a.free(ret_dup);
        const params_dup = try a.dupe(u8, params_raw);
        errdefer a.free(params_dup);
        const sig_dup = try std.fmt.allocPrint(a, "{s} {s}({s})", .{ ret_raw, name, params_raw });
        errdefer a.free(sig_dup);
        const hdr_dup = try a.dupe(u8, header_path);
        errdefer a.free(hdr_dup);

        try result.decls.append(a, .{
            .name = name_dup,
            .kind = .function,
            .signature = sig_dup,
            .return_type = ret_dup,
            .params = params_dup,
            .header = hdr_dup,
            .line = line,
            .doc = doc_owned,
        });
        doc_owned = null;
        return;
    }

    // Exported data declaration: `extern [const] <type> <name>;`
    if (std.mem.startsWith(u8, collapsed, "extern ") or std.mem.startsWith(u8, collapsed, "extern\t")) {
        const body = trimSpaces(collapsed["extern".len..]);
        if (body.len == 0) return;
        // Strip optional trailing `[...]` array dimension for name extraction.
        const before_bracket = if (std.mem.indexOfScalar(u8, body, '[')) |bi| trimSpaces(body[0..bi]) else body;
        var name_start = before_bracket.len;
        while (name_start > 0 and isIdentChar(before_bracket[name_start - 1])) : (name_start -= 1) {}
        const name = before_bracket[name_start..];
        if (name.len == 0 or !isIdentStart(name[0])) return;
        const type_raw = trimSpaces(before_bracket[0..name_start]);
        if (type_raw.len == 0) return;

        for (result.decls.items) |*existing| {
            if (std.mem.eql(u8, existing.name, name)) {
                if (existing.doc == null and doc_owned != null) {
                    existing.doc = doc_owned;
                    doc_owned = null;
                }
                return;
            }
        }

        const name_dup = try a.dupe(u8, name);
        errdefer a.free(name_dup);
        const ret_dup = try a.dupe(u8, type_raw);
        errdefer a.free(ret_dup);
        const sig_dup = try std.fmt.allocPrint(a, "extern {s} {s}", .{ type_raw, name });
        errdefer a.free(sig_dup);
        const hdr_dup = try a.dupe(u8, header_path);
        errdefer a.free(hdr_dup);

        try result.decls.append(a, .{
            .name = name_dup,
            .kind = .data,
            .signature = sig_dup,
            .return_type = ret_dup,
            .params = null,
            .header = hdr_dup,
            .line = line,
            .doc = doc_owned,
        });
        doc_owned = null;
    }
}

const IncludeResolver = struct {
    anchor_fd: fsopen.Fd,
    depth: usize,
};

fn readOptionalInclude(a: Allocator, res: IncludeResolver, path: []const u8) InspectError!?[]u8 {
    return fsopen.readOptional(a, res.anchor_fd, path, .{
        .source = .project,
        .max_bytes = MAX_HEADER_BYTES,
    }) catch |err| return mapFsOpenInspectErr(err);
}

fn hasVisitedHeader(result: *const HeaderParseResult, path: []const u8) bool {
    for (result.headers.items) |seen| {
        if (std.mem.eql(u8, seen, path)) return true;
    }
    return false;
}

fn parseHeaderSourceInternal(
    a: Allocator,
    result: *HeaderParseResult,
    header_path: []const u8,
    text: []const u8,
    resolver: ?IncludeResolver,
) InspectError!void {
    // Deduplicate already-visited headers.
    for (result.headers.items) |seen| {
        if (std.mem.eql(u8, seen, header_path)) return;
    }
    if (result.headers.items.len >= MAX_HEADER_FILES) return error.TooManyHeaders;
    {
        const dup = try a.dupe(u8, header_path);
        errdefer a.free(dup);
        try result.headers.append(a, dup);
    }

    var doc_lines: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        clearDocLines(a, &doc_lines);
        doc_lines.deinit(a);
    }

    var decl_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer decl_buf.deinit(a);

    var decl_start_line: usize = 1;
    var decl_doc: ?[]u8 = null;
    defer if (decl_doc) |d| a.free(d);

    var brace_depth: usize = 0;
    var extern_c_depth: usize = 0;
    var skip_until_semi = false;
    var line: usize = 1;
    var at_line_start = true;

    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];

        if (c == '\n') {
            line += 1;
            if (at_line_start and brace_depth == 0 and decl_buf.items.len == 0) {
                clearDocLines(a, &doc_lines);
            }
            at_line_start = true;
            if (brace_depth == 0 and decl_buf.items.len > 0) {
                try decl_buf.append(a, ' ');
            }
            i += 1;
            continue;
        }

        if (c == ' ' or c == '\t' or c == '\r') {
            if (brace_depth == 0 and decl_buf.items.len > 0) {
                try decl_buf.append(a, ' ');
            }
            i += 1;
            continue;
        }

        // Line comment `// ...`
        if (c == '/' and i + 1 < text.len and text[i + 1] == '/') {
            const start = i + 2;
            var end = start;
            while (end < text.len and text[end] != '\n') : (end += 1) {}
            if (brace_depth == 0 and decl_buf.items.len == 0 and !skip_until_semi) {
                var body = text[start..end];
                if (body.len > 0 and body[0] == '/') body = body[1..];
                if (body.len > 0 and body[0] == ' ') body = body[1..];
                try appendDocLine(a, &doc_lines, body);
            }
            i = end;
            at_line_start = false;
            continue;
        }

        // Block comment `/* ... */`
        if (c == '/' and i + 1 < text.len and text[i + 1] == '*') {
            const start = i + 2;
            const end_rel = std.mem.indexOf(u8, text[start..], "*/") orelse (text.len - start);
            const body = text[start .. start + end_rel];
            for (body) |bc| {
                if (bc == '\n') line += 1;
            }
            if (brace_depth == 0 and decl_buf.items.len == 0 and !skip_until_semi) {
                var line_it = std.mem.splitScalar(u8, body, '\n');
                while (line_it.next()) |raw_ln| {
                    var ln = trimSpaces(raw_ln);
                    if (ln.len > 0 and ln[0] == '*') {
                        ln = ln[1..];
                        if (ln.len > 0 and ln[0] == ' ') ln = ln[1..];
                    }
                    try appendDocLine(a, &doc_lines, ln);
                }
            }
            i = start + end_rel + (if (start + end_rel + 2 <= text.len) @as(usize, 2) else 0);
            at_line_start = false;
            continue;
        }

        // Preprocessor directive at start of line (`#...`)
        if (c == '#' and at_line_start) {
            const start = i;
            var end = i;
            while (end < text.len) {
                if (text[end] == '\n') {
                    // Check line continuation `\`
                    if (end > start and text[end - 1] == '\\') {
                        line += 1;
                        end += 1;
                        continue;
                    }
                    break;
                }
                end += 1;
            }
            const directive = text[start..end];
            if (brace_depth == 0 and decl_buf.items.len == 0) {
                if (resolver) |res| {
                    if (parseLocalIncludeTarget(directive)) |inc_rel| {
                        if (res.depth >= MAX_INCLUDE_DEPTH) return error.IncludeDepthExceeded;
                        if (try joinRelHeaderPath(a, header_path, inc_rel)) |cp| {
                            defer a.free(cp);
                            if (!hasVisitedHeader(result, cp)) {
                                const child_text_opt = try readOptionalInclude(a, res, cp);
                                if (child_text_opt) |child_text| {
                                    defer a.free(child_text);
                                    try parseHeaderSourceInternal(a, result, cp, child_text, .{
                                        .anchor_fd = res.anchor_fd,
                                        .depth = res.depth + 1,
                                    });
                                }
                            }
                        }
                    }
                }
                clearDocLines(a, &doc_lines);
            }
            i = end;
            at_line_start = false;
            continue;
        }

        // String / char literals
        if (c == '"' or c == '\'') {
            const quote = c;
            const start = i;
            i += 1;
            while (i < text.len) : (i += 1) {
                if (text[i] == '\\' and i + 1 < text.len) {
                    if (text[i + 1] == '\n') line += 1;
                    i += 1;
                    continue;
                }
                if (text[i] == '\n') line += 1;
                if (text[i] == quote) {
                    i += 1;
                    break;
                }
            }
            if (brace_depth == 0 and !skip_until_semi) {
                if (decl_buf.items.len == 0) {
                    decl_start_line = line;
                    decl_doc = try takeDocString(a, &doc_lines);
                }
                try decl_buf.appendSlice(a, text[start..i]);
            }
            at_line_start = false;
            continue;
        }

        at_line_start = false;

        if (c == '{') {
            if (brace_depth == 0 and !skip_until_semi and isExternCLinkagePrefix(decl_buf.items)) {
                extern_c_depth += 1;
                decl_buf.clearRetainingCapacity();
                if (decl_doc) |d| {
                    a.free(d);
                    decl_doc = null;
                }
                clearDocLines(a, &doc_lines);
                i += 1;
                continue;
            }
            brace_depth += 1;
            if (brace_depth == 1) {
                // Struct/enum/union/function body: if `typedef` / `struct` / `enum` / `union`,
                // wait for the trailing `;` after the closing `}`.
                const trimmed = trimSpaces(decl_buf.items);
                skip_until_semi = std.mem.startsWith(u8, trimmed, "typedef") or
                    std.mem.startsWith(u8, trimmed, "struct") or
                    std.mem.startsWith(u8, trimmed, "enum") or
                    std.mem.startsWith(u8, trimmed, "union");
                decl_buf.clearRetainingCapacity();
                if (decl_doc) |d| {
                    a.free(d);
                    decl_doc = null;
                }
                clearDocLines(a, &doc_lines);
            }
            i += 1;
            continue;
        }

        if (c == '}') {
            if (brace_depth > 0) {
                brace_depth -= 1;
            } else if (extern_c_depth > 0) {
                extern_c_depth -= 1;
                clearDocLines(a, &doc_lines);
            }
            i += 1;
            continue;
        }

        if (brace_depth > 0) {
            i += 1;
            continue;
        }

        if (c == ';') {
            if (skip_until_semi) {
                skip_until_semi = false;
                clearDocLines(a, &doc_lines);
            } else if (decl_buf.items.len > 0) {
                const taken_doc = decl_doc;
                decl_doc = null;
                try parseDeclInto(a, result, decl_buf.items, header_path, decl_start_line, taken_doc);
                decl_buf.clearRetainingCapacity();
            }
            i += 1;
            continue;
        }

        if (!skip_until_semi) {
            if (decl_buf.items.len == 0) {
                decl_start_line = line;
                decl_doc = try takeDocString(a, &doc_lines);
            }
            try decl_buf.append(a, c);
        }
        i += 1;
    }
}

/// Parses C ABI declarations and doc comments from an in-memory header string (no `#include` I/O).
pub fn parseHeaderSource(a: Allocator, header_path: []const u8, text: []const u8) InspectError!HeaderParseResult {
    var result: HeaderParseResult = .{};
    errdefer result.deinit(a);
    try parseHeaderSourceInternal(a, &result, header_path, text, null);
    return result;
}

/// Parses a user-typed C header file on disk and follows local `#include "..."` directives
/// strictly beneath the root header's parent directory using `.project` policy (no symlinks,
/// no absolute paths, and `..` cannot escape the root header's directory).
pub fn parseHeaderTyped(
    a: Allocator,
    anchor_fd: fsopen.Fd,
    header_path: []const u8,
) InspectError!HeaderParseResult {
    const text = (fsopen.readOptional(a, anchor_fd, header_path, .{
        .source = .typed,
        .max_bytes = MAX_HEADER_BYTES,
    }) catch |err| return mapFsOpenInspectErr(err)) orelse return error.InspectTargetMissing;
    defer a.free(text);

    const root_dir_path = std.fs.path.dirname(header_path) orelse ".";
    const root_base = std.fs.path.basename(header_path);
    if (root_base.len == 0) return error.InvalidHeaderPath;

    var root_dir = fsopen.openDir(a, anchor_fd, root_dir_path, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| return mapFsOpenInspectErr(err);
    defer root_dir.close();

    var result: HeaderParseResult = .{};
    errdefer result.deinit(a);
    try parseHeaderSourceInternal(a, &result, root_base, text, .{
        .anchor_fd = root_dir.fd,
        .depth = 0,
    });
    return result;
}

/// Parses a project-relative C header file on disk and follows local `#include "..."` directives.
pub fn parseHeaderProject(
    a: Allocator,
    anchor_fd: fsopen.Fd,
    header_path: []const u8,
) InspectError!HeaderParseResult {
    const text = (fsopen.readOptional(a, anchor_fd, header_path, .{
        .source = .project,
        .max_bytes = MAX_HEADER_BYTES,
    }) catch |err| return mapFsOpenInspectErr(err)) orelse return error.InspectTargetMissing;
    defer a.free(text);

    var result: HeaderParseResult = .{};
    errdefer result.deinit(a);
    try parseHeaderSourceInternal(a, &result, header_path, text, .{
        .anchor_fd = anchor_fd,
        .depth = 0,
    });
    return result;
}

// ── Report Assembly (Join Binary Exports + Header Docs + Builtin Contracts) ─

fn classifyRole(name: []const u8, entrypoint_sym: ?[]const u8, shutdown_sym: ?[]const u8) SymbolRole {
    if (entrypoint_sym) |ep| {
        if (std.mem.eql(u8, name, ep)) return .entrypoint;
    }
    if (shutdown_sym) |sh| {
        if (std.mem.eql(u8, name, sh)) return .shutdown;
    }
    return .exported;
}

fn findHeaderDecl(hp: ?*const HeaderParseResult, name: []const u8) ?*const HeaderDecl {
    const h = hp orelse return null;
    for (h.decls.items) |*d| {
        if (std.mem.eql(u8, d.name, name)) return d;
    }
    return null;
}

fn binaryHasSymbol(bi: ?*const BinaryInfo, name: []const u8) bool {
    const b = bi orelse return false;
    for (b.exports.items) |e| {
        if (std.mem.eql(u8, e.name, name)) return true;
    }
    return false;
}

fn buildFromHeaderDecl(
    a: Allocator,
    d: *const HeaderDecl,
    role: SymbolRole,
    in_binary: bool,
) Allocator.Error!InspectedSymbol {
    var out: InspectedSymbol = .{
        .name = try a.dupe(u8, d.name),
        .kind = d.kind,
        .role = role,
        .in_binary = in_binary,
        .documented = true,
        .doc_source = .header,
        .line = d.line,
    };
    errdefer out.deinit(a);
    out.signature = try a.dupe(u8, d.signature);
    out.return_type = try a.dupe(u8, d.return_type);
    if (d.params) |p| out.params = try a.dupe(u8, p);
    out.header = try a.dupe(u8, d.header);
    if (d.doc) |doc| {
        out.doc = try a.dupe(u8, doc);
    } else if (findBuiltinContract(d.name)) |bc| {
        out.doc = try a.dupe(u8, bc.doc);
    }
    return out;
}

/// Joins binary export metadata, parsed C header declarations, and Quicksilver well-known
/// entrypoint contracts into a deterministic `Report`.
pub fn buildReport(a: Allocator, opts: BuildReportOptions) Allocator.Error!Report {
    var r: Report = .{
        .target = try a.dupe(u8, opts.target),
        .binary_present = opts.binary_present,
        .binary_format = if (opts.binary_info) |bi| bi.format else .none,
        .binary_arch = if (opts.binary_info) |bi| bi.arch else "unknown",
    };
    errdefer r.deinit(a);

    if (opts.endpoint) |s| r.endpoint = try a.dupe(u8, s);
    if (opts.package.name) |s| r.package_name = try a.dupe(u8, s);
    if (opts.package.version) |s| r.package_version = try a.dupe(u8, s);
    if (opts.package.kind) |s| r.package_kind = try a.dupe(u8, s);
    if (opts.package.header) |s| r.package_header = try a.dupe(u8, s);
    if (opts.binary_path) |s| r.binary_path = try a.dupe(u8, s);
    if (opts.entrypoint_symbol) |s| r.entrypoint_symbol = try a.dupe(u8, s);
    if (opts.shutdown_symbol) |s| r.shutdown_symbol = try a.dupe(u8, s);

    if (opts.header_parse) |hp| {
        for (hp.headers.items) |h| {
            const dup = try a.dupe(u8, h);
            errdefer a.free(dup);
            try r.headers.append(a, dup);
        }
    }

    if (opts.binary_present and opts.binary_info != null) {
        const bi = opts.binary_info.?;
        for (bi.exports.items) |exp| {
            const role = classifyRole(exp.name, opts.entrypoint_symbol, opts.shutdown_symbol);
            if (findHeaderDecl(opts.header_parse, exp.name)) |decl| {
                var sym = try buildFromHeaderDecl(a, decl, role, true);
                errdefer sym.deinit(a);
                if (exp.kind != .other) sym.kind = exp.kind;
                try r.symbols.append(a, sym);
            } else if (findBuiltinContract(exp.name)) |bc| {
                var sym: InspectedSymbol = .{
                    .name = try a.dupe(u8, exp.name),
                    .kind = if (exp.kind != .other) exp.kind else bc.kind,
                    .role = role,
                    .in_binary = true,
                    .documented = true,
                    .doc_source = .builtin_contract,
                };
                errdefer sym.deinit(a);
                sym.signature = try a.dupe(u8, bc.signature);
                sym.return_type = try a.dupe(u8, bc.return_type);
                if (bc.params) |p| sym.params = try a.dupe(u8, p);
                sym.doc = try a.dupe(u8, bc.doc);
                try r.symbols.append(a, sym);
            } else {
                var sym: InspectedSymbol = .{
                    .name = try a.dupe(u8, exp.name),
                    .kind = exp.kind,
                    .role = role,
                    .in_binary = true,
                    .documented = false,
                    .doc_source = .none,
                };
                errdefer sym.deinit(a);
                try r.symbols.append(a, sym);
            }
        }

        if (opts.header_parse) |hp| {
            for (hp.decls.items) |*decl| {
                if (binaryHasSymbol(bi, decl.name)) continue;
                var ho = try buildFromHeaderDecl(a, decl, .header_only, false);
                errdefer ho.deinit(a);
                try r.header_only.append(a, ho);
            }
        }
    } else if (opts.header_parse) |hp| {
        // Header-only mode (before build): populate `symbols` from header declarations.
        for (hp.decls.items) |*decl| {
            const role = classifyRole(decl.name, opts.entrypoint_symbol, opts.shutdown_symbol);
            var sym = try buildFromHeaderDecl(a, decl, role, false);
            errdefer sym.deinit(a);
            try r.symbols.append(a, sym);
        }
    }

    // Surface `qs_engine_options_schema_v1` at the top level when exported (or declared in header-only mode)
    // so callers and agents can tell at a glance that `qsrv recipe help` / pre-load validation is supported (#1656).
    for (r.symbols.items) |sym| {
        if (std.mem.eql(u8, sym.name, OPTIONS_SCHEMA_SYMBOL)) {
            r.options_schema_symbol = try a.dupe(u8, OPTIONS_SCHEMA_SYMBOL);
            break;
        }
    }

    // Sort symbols deterministically: entrypoint -> shutdown -> alphabetical.
    const sortFn = struct {
        fn rank(role: SymbolRole) u8 {
            return switch (role) {
                .entrypoint => 0,
                .shutdown => 1,
                .exported => 2,
                .header_only => 3,
            };
        }
        fn less(_: void, lhs: InspectedSymbol, rhs: InspectedSymbol) bool {
            const lr = rank(lhs.role);
            const rr = rank(rhs.role);
            if (lr != rr) return lr < rr;
            return std.mem.lessThan(u8, lhs.name, rhs.name);
        }
    }.less;
    std.mem.sort(InspectedSymbol, r.symbols.items, {}, sortFn);
    std.mem.sort(InspectedSymbol, r.header_only.items, {}, sortFn);

    return r;
}

// ── Deterministic Formatters (JSON & Markdown) ──────────────────────────────

fn writeJsonString(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c < 0x80) {
            switch (c) {
                '"' => try w.writeAll("\\\""),
                '\\' => try w.writeAll("\\\\"),
                '\n' => try w.writeAll("\\n"),
                '\r' => try w.writeAll("\\r"),
                '\t' => try w.writeAll("\\t"),
                0x00...0x08, 0x0b, 0x0c, 0x0e...0x1f => try w.print("\\u{x:0>4}", .{c}),
                else => try w.writeByte(c),
            }
            i += 1;
            continue;
        }
        const seq_len: usize = if (c < 0xC2)
            0
        else if (c < 0xE0)
            2
        else if (c < 0xF0)
            3
        else if (c < 0xF5)
            4
        else
            0;
        if (seq_len > 0 and i + seq_len <= s.len and std.unicode.utf8ValidateSlice(s[i .. i + seq_len])) {
            try w.writeAll(s[i .. i + seq_len]);
            i += seq_len;
        } else {
            try w.writeAll("\\ufffd");
            i += 1;
        }
    }
    try w.writeByte('"');
}

fn writeJsonOptString(w: anytype, opt: ?[]const u8) !void {
    if (opt) |s| {
        try writeJsonString(w, s);
    } else {
        try w.writeAll("null");
    }
}

fn writeJsonSymbol(w: anytype, sym: *const InspectedSymbol, indent: []const u8) !void {
    try w.print("{s}{{\n", .{indent});
    try w.print("{s}  \"name\": ", .{indent});
    try writeJsonString(w, sym.name);
    try w.print(",\n{s}  \"kind\": \"{s}\",\n", .{ indent, sym.kind.asString() });
    try w.print("{s}  \"role\": \"{s}\",\n", .{ indent, sym.role.asString() });
    try w.print("{s}  \"in_binary\": {s},\n", .{ indent, if (sym.in_binary) "true" else "false" });
    try w.print("{s}  \"documented\": {s},\n", .{ indent, if (sym.documented) "true" else "false" });
    try w.print("{s}  \"doc_source\": \"{s}\",\n", .{ indent, sym.doc_source.asString() });
    try w.print("{s}  \"signature\": ", .{indent});
    try writeJsonOptString(w, sym.signature);
    try w.print(",\n{s}  \"return_type\": ", .{indent});
    try writeJsonOptString(w, sym.return_type);
    try w.print(",\n{s}  \"params\": ", .{indent});
    try writeJsonOptString(w, sym.params);
    try w.print(",\n{s}  \"header\": ", .{indent});
    try writeJsonOptString(w, sym.header);
    try w.print(",\n{s}  \"line\": ", .{indent});
    if (sym.line) |ln| {
        try w.print("{d}", .{ln});
    } else {
        try w.writeAll("null");
    }
    try w.print(",\n{s}  \"doc\": ", .{indent});
    try writeJsonOptString(w, sym.doc);
    try w.print("\n{s}}}", .{indent});
}

/// Serializes `Report` as deterministic pretty-printed JSON (`quickpack.inspect.v1`).
pub fn formatJsonAlloc(a: Allocator, r: *const Report) error{ OutOfMemory, WriteFailed }![]u8 {
    var aw: std.Io.Writer.Allocating = .init(a);
    errdefer aw.deinit();
    const w = &aw.writer;

    var documented_count: usize = 0;
    var undocumented_count: usize = 0;
    for (r.symbols.items) |sym| {
        if (sym.documented) {
            documented_count += 1;
        } else {
            undocumented_count += 1;
        }
    }

    try w.writeAll("{\n");
    try w.writeAll("  \"schema\": \"" ++ INSPECT_FORMAT_ID ++ "\",\n");
    try w.writeAll("  \"target\": ");
    try writeJsonString(w, r.target);
    try w.writeAll(",\n  \"endpoint\": ");
    try writeJsonOptString(w, r.endpoint);
    try w.writeAll(",\n  \"package\": {\n    \"name\": ");
    try writeJsonOptString(w, r.package_name);
    try w.writeAll(",\n    \"version\": ");
    try writeJsonOptString(w, r.package_version);
    try w.writeAll(",\n    \"kind\": ");
    try writeJsonOptString(w, r.package_kind);
    try w.writeAll(",\n    \"header\": ");
    try writeJsonOptString(w, r.package_header);
    try w.writeAll("\n  },\n  \"binary\": {\n    \"path\": ");
    try writeJsonOptString(w, r.binary_path);
    try w.print(",\n    \"present\": {s},\n", .{if (r.binary_present) "true" else "false"});
    try w.print("    \"format\": \"{s}\",\n", .{r.binary_format.asString()});
    try w.writeAll("    \"arch\": ");
    try writeJsonString(w, r.binary_arch);
    try w.writeAll("\n  },\n  \"entrypoint\": {\n    \"symbol\": ");
    try writeJsonOptString(w, r.entrypoint_symbol);
    try w.writeAll(",\n    \"shutdown_symbol\": ");
    try writeJsonOptString(w, r.shutdown_symbol);
    try w.writeAll(",\n    \"options_schema_symbol\": ");
    try writeJsonOptString(w, r.options_schema_symbol);
    try w.writeAll("\n  },\n  \"headers\": [");
    for (r.headers.items, 0..) |h, idx| {
        if (idx > 0) try w.writeAll(", ");
        try writeJsonString(w, h);
    }
    try w.writeAll("],\n  \"summary\": {\n");
    try w.print("    \"symbol_count\": {d},\n", .{r.symbols.items.len});
    try w.print("    \"documented_count\": {d},\n", .{documented_count});
    try w.print("    \"undocumented_count\": {d},\n", .{undocumented_count});
    try w.print("    \"header_only_count\": {d}\n", .{r.header_only.items.len});
    try w.writeAll("  },\n  \"symbols\": [");
    if (r.symbols.items.len > 0) try w.writeByte('\n');
    for (r.symbols.items, 0..) |*sym, idx| {
        if (idx > 0) try w.writeAll(",\n");
        try writeJsonSymbol(w, sym, "    ");
    }
    if (r.symbols.items.len > 0) try w.writeAll("\n  ");
    try w.writeAll("],\n  \"header_only\": [");
    if (r.header_only.items.len > 0) try w.writeByte('\n');
    for (r.header_only.items, 0..) |*sym, idx| {
        if (idx > 0) try w.writeAll(",\n");
        try writeJsonSymbol(w, sym, "    ");
    }
    if (r.header_only.items.len > 0) try w.writeAll("\n  ");
    try w.writeAll("]\n}\n");

    return aw.toOwnedSlice();
}

fn writeMdCodeSpan(w: anytype, s: []const u8, escape_pipe: bool) !void {
    var max_run: usize = 0;
    var cur_run: usize = 0;
    for (s) |c| {
        if (c == '`') {
            cur_run += 1;
            if (cur_run > max_run) max_run = cur_run;
        } else {
            cur_run = 0;
        }
    }
    const ticks = max_run + 1;
    for (0..ticks) |_| try w.writeByte('`');
    const pad = s.len > 0 and (s[0] == '`' or s[s.len - 1] == '`');
    if (pad) try w.writeByte(' ');
    for (s) |c| {
        switch (c) {
            '|' => if (escape_pipe) try w.writeAll("\\|") else try w.writeByte('|'),
            '\n', '\r' => try w.writeByte(' '),
            else => try w.writeByte(c),
        }
    }
    if (pad) try w.writeByte(' ');
    for (0..ticks) |_| try w.writeByte('`');
}

fn writeMdCodeFence(w: anytype, lang: []const u8, body: []const u8) !void {
    var max_run: usize = 2;
    var cur_run: usize = 0;
    for (body) |c| {
        if (c == '`') {
            cur_run += 1;
            if (cur_run > max_run) max_run = cur_run;
        } else {
            cur_run = 0;
        }
    }
    const ticks = max_run + 1;
    for (0..ticks) |_| try w.writeByte('`');
    try w.writeAll(lang);
    try w.writeByte('\n');
    try w.writeAll(body);
    try w.writeAll(";\n");
    for (0..ticks) |_| try w.writeByte('`');
    try w.writeAll("\n\n");
}

/// Serializes `Report` as deterministic Markdown API documentation suitable for piping to `.md`.
pub fn formatMarkdownAlloc(a: Allocator, r: *const Report) error{ OutOfMemory, WriteFailed }![]u8 {
    var aw: std.Io.Writer.Allocating = .init(a);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.writeAll("# ABI Bindings: ");
    try writeMdCodeSpan(w, r.target, false);
    try w.writeAll("\n\n");
    if (r.package_name) |pn| {
        try w.writeAll("- **Package**: ");
        try writeMdCodeSpan(w, pn, false);
        if (r.package_version) |pv| {
            try w.writeAll(" (");
            try writeMdCodeSpan(w, pv, false);
            try w.writeByte(')');
        }
        if (r.package_kind) |pk| try w.print(" [{s}]", .{pk});
        try w.writeByte('\n');
    }
    if (r.endpoint) |ep| {
        try w.writeAll("- **Endpoint**: ");
        try writeMdCodeSpan(w, ep, false);
        try w.writeByte('\n');
    }
    if (r.binary_path) |bp| {
        try w.writeAll("- **Binary**: ");
        try writeMdCodeSpan(w, bp, false);
        try w.print(" (present={s}, format=`{s}`, arch=`{s}`)\n", .{
            if (r.binary_present) "true" else "false",
            r.binary_format.asString(),
            r.binary_arch,
        });
    }
    if (r.entrypoint_symbol) |ep| {
        try w.writeAll("- **Entrypoint Symbol**: ");
        try writeMdCodeSpan(w, ep, false);
        try w.writeByte('\n');
    }
    if (r.shutdown_symbol) |sh| {
        try w.writeAll("- **Shutdown Symbol**: ");
        try writeMdCodeSpan(w, sh, false);
        try w.writeByte('\n');
    }
    if (r.options_schema_symbol) |os| {
        try w.writeAll("- **Options Schema Symbol**: ");
        try writeMdCodeSpan(w, os, false);
        try w.writeAll(" (run `qsrv recipe help` to inspect declared engine options)\n");
    }
    if (r.headers.items.len > 0) {
        try w.writeAll("- **Headers**: ");
        for (r.headers.items, 0..) |h, idx| {
            if (idx > 0) try w.writeAll(", ");
            try writeMdCodeSpan(w, h, false);
        }
        try w.writeByte('\n');
    }

    try w.writeAll("\n## Exported Binding Points\n\n");
    if (r.symbols.items.len == 0) {
        try w.writeAll("_No exported binding symbols found._\n");
    } else {
        try w.writeAll("| Symbol | Role | Kind | Source | Signature |\n");
        try w.writeAll("| --- | --- | --- | --- | --- |\n");
        for (r.symbols.items) |sym| {
            try w.writeAll("| ");
            try writeMdCodeSpan(w, sym.name, true);
            try w.print(" | {s} | {s} | ", .{ sym.role.asString(), sym.kind.asString() });
            if (sym.header) |h| {
                if (sym.line) |ln| {
                    try w.writeByte('`');
                    for (h) |hc| {
                        switch (hc) {
                            '|' => try w.writeAll("\\|"),
                            '`', '\n', '\r' => try w.writeByte(' '),
                            else => try w.writeByte(hc),
                        }
                    }
                    try w.print(":{d}`", .{ln});
                } else {
                    try writeMdCodeSpan(w, h, true);
                }
            } else {
                try w.writeAll(sym.doc_source.asString());
            }
            try w.writeAll(" | ");
            if (sym.signature) |sig| {
                try writeMdCodeSpan(w, sig, true);
            } else {
                try w.writeAll("—");
            }
            try w.writeAll(" |\n");
        }

        try w.writeAll("\n## Symbol Reference\n\n");
        for (r.symbols.items) |sym| {
            try w.writeAll("### ");
            try writeMdCodeSpan(w, sym.name, false);
            try w.writeAll("\n\n");
            if (sym.signature) |sig| {
                try writeMdCodeFence(w, "c", sig);
            }
            if (sym.doc) |doc| {
                try w.print("{s}\n\n", .{doc});
            } else if (!sym.documented) {
                try w.writeAll("_Undocumented binary export (no matching declaration in parsed headers)._\n\n");
            }
        }
    }

    if (r.header_only.items.len > 0) {
        try w.writeAll("## Header-Only Declarations (Not Exported in Binary)\n\n");
        for (r.header_only.items) |sym| {
            try w.writeAll("- ");
            try writeMdCodeSpan(w, sym.name, false);
            if (sym.header) |h| {
                if (sym.line) |ln| {
                    try w.writeAll(" (");
                    try writeMdCodeSpan(w, h, false);
                    try w.print(":{d})", .{ln});
                }
            }
            if (sym.signature) |sig| {
                try w.writeAll(": ");
                try writeMdCodeSpan(w, sig, false);
            }
            try w.writeByte('\n');
        }
    }

    return aw.toOwnedSlice();
}

// ── Unit & Error-Path Tests ─────────────────────────────────────────────────

const TestFixtures = struct {
    const MACHO_STRTAB = "\x00_qs_demo_init\x00_qs_engine_v1\x00_internal_static\x00__mh_dylib_header\x00_qs_undoc\x00";
    const MACHO_LEN = 368 + MACHO_STRTAB.len;
    const FAT_LEN = 64 + MACHO_LEN;
    const ELF_STRTAB = "\x00qs_elf_fn\x00qs_engine_v1\x00_fini\x00hidden_fn\x00";
    const ELF_LEN = 352 + ELF_STRTAB.len;

    fn writeIntLe(buf: []u8, off: usize, comptime T: type, v: T) void {
        std.mem.writeInt(T, buf[off..][0..@sizeOf(T)], v, .little);
    }

    fn writeIntBe(buf: []u8, off: usize, comptime T: type, v: T) void {
        std.mem.writeInt(T, buf[off..][0..@sizeOf(T)], v, .big);
    }

    fn syntheticMachO64() [MACHO_LEN]u8 {
        var buf: [MACHO_LEN]u8 = @splat(0);

        writeIntLe(&buf, 0, u32, MH_MAGIC_64);
        writeIntLe(&buf, 4, u32, CPU_TYPE_ARM64);
        writeIntLe(&buf, 16, u32, 2);
        writeIntLe(&buf, 20, u32, 256);

        writeIntLe(&buf, 32, u32, LC_SEGMENT_64);
        writeIntLe(&buf, 36, u32, 232);
        writeIntLe(&buf, 32 + 64, u32, 2);

        @memcpy(buf[104 .. 104 + 6], "__text");
        writeIntLe(&buf, 104 + 64, u32, S_ATTR_PURE_INSTRUCTIONS);

        @memcpy(buf[184 .. 184 + 7], "__const");
        writeIntLe(&buf, 184 + 64, u32, 0);

        writeIntLe(&buf, 264, u32, LC_SYMTAB);
        writeIntLe(&buf, 268, u32, 24);
        writeIntLe(&buf, 272, u32, 288);
        writeIntLe(&buf, 276, u32, 5);
        writeIntLe(&buf, 280, u32, 368);
        writeIntLe(&buf, 284, u32, @intCast(MACHO_STRTAB.len));

        writeIntLe(&buf, 288, u32, 1);
        buf[288 + 4] = N_EXT | N_SECT;
        buf[288 + 5] = 1;

        writeIntLe(&buf, 304, u32, 15);
        buf[304 + 4] = N_EXT | N_SECT;
        buf[304 + 5] = 2;

        writeIntLe(&buf, 320, u32, 29);
        buf[320 + 4] = N_EXT | N_PEXT | N_SECT;
        buf[320 + 5] = 1;

        writeIntLe(&buf, 336, u32, 46);
        buf[336 + 4] = N_EXT | N_SECT;
        buf[336 + 5] = 2;

        writeIntLe(&buf, 352, u32, 64);
        buf[352 + 4] = N_EXT | N_SECT;
        buf[352 + 5] = 1;

        @memcpy(buf[368..], MACHO_STRTAB);
        return buf;
    }

    fn syntheticFatMachO() [FAT_LEN]u8 {
        const inner = syntheticMachO64();
        var buf: [FAT_LEN]u8 = @splat(0);
        writeIntBe(&buf, 0, u32, FAT_MAGIC_BE);
        writeIntBe(&buf, 4, u32, 1);
        writeIntBe(&buf, 8, u32, CPU_TYPE_ARM64);
        writeIntBe(&buf, 16, u32, 64);
        writeIntBe(&buf, 20, u32, @intCast(inner.len));
        @memcpy(buf[64..], &inner);
        return buf;
    }

    fn syntheticElf64() [ELF_LEN]u8 {
        var buf: [ELF_LEN]u8 = @splat(0);

        @memcpy(buf[0..4], ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = ELFDATA2LSB;
        writeIntLe(&buf, 18, u16, EM_X86_64);
        writeIntLe(&buf, 40, u64, 64);
        writeIntLe(&buf, 58, u16, 64);
        writeIntLe(&buf, 60, u16, 3);

        writeIntLe(&buf, 128 + 4, u32, SHT_DYNSYM);
        writeIntLe(&buf, 128 + 24, u64, 256);
        writeIntLe(&buf, 128 + 32, u64, 96);
        writeIntLe(&buf, 128 + 40, u32, 2);
        writeIntLe(&buf, 128 + 56, u64, 24);

        writeIntLe(&buf, 192 + 4, u32, SHT_STRTAB);
        writeIntLe(&buf, 192 + 24, u64, 352);
        writeIntLe(&buf, 192 + 32, u64, @intCast(ELF_STRTAB.len));

        writeIntLe(&buf, 256, u32, 1);
        buf[256 + 4] = (STB_GLOBAL << 4) | STT_FUNC;
        buf[256 + 5] = STV_DEFAULT;
        writeIntLe(&buf, 256 + 6, u16, 1);

        writeIntLe(&buf, 280, u32, 11);
        buf[280 + 4] = (STB_GLOBAL << 4) | STT_OBJECT;
        buf[280 + 5] = STV_DEFAULT;
        writeIntLe(&buf, 280 + 6, u16, 2);

        writeIntLe(&buf, 304, u32, 24);
        buf[304 + 4] = (STB_GLOBAL << 4) | STT_FUNC;
        buf[304 + 5] = STV_DEFAULT;
        writeIntLe(&buf, 304 + 6, u16, 1);

        writeIntLe(&buf, 328, u32, 30);
        buf[328 + 4] = (STB_GLOBAL << 4) | STT_FUNC;
        buf[328 + 5] = 2;
        writeIntLe(&buf, 328 + 6, u16, 1);

        @memcpy(buf[352..], ELF_STRTAB);
        return buf;
    }
};

test "inspect: Mach-O 64, Universal Fat, and ELF 64 binary export parsing" {
    const a = std.testing.allocator;

    const macho_bytes = TestFixtures.syntheticMachO64();
    var mi = try parseBinaryExports(a, &macho_bytes);
    defer mi.deinit(a);
    try std.testing.expectEqual(BinaryFormat.macho64, mi.format);
    try std.testing.expectEqualStrings("arm64", mi.arch);
    try std.testing.expectEqual(@as(usize, 3), mi.exports.items.len);
    try std.testing.expectEqualStrings("qs_demo_init", mi.exports.items[0].name);
    try std.testing.expectEqual(SymbolKind.function, mi.exports.items[0].kind);
    try std.testing.expectEqualStrings("qs_engine_v1", mi.exports.items[1].name);
    try std.testing.expectEqual(SymbolKind.data, mi.exports.items[1].kind);
    try std.testing.expectEqualStrings("qs_undoc", mi.exports.items[2].name);

    const fat_bytes = TestFixtures.syntheticFatMachO();
    var fi = try parseBinaryExports(a, &fat_bytes);
    defer fi.deinit(a);
    try std.testing.expectEqual(BinaryFormat.macho64, fi.format);
    try std.testing.expectEqual(@as(usize, 3), fi.exports.items.len);

    const elf_bytes = TestFixtures.syntheticElf64();
    var ei = try parseBinaryExports(a, &elf_bytes);
    defer ei.deinit(a);
    try std.testing.expectEqual(BinaryFormat.elf64, ei.format);
    try std.testing.expectEqualStrings("x86_64", ei.arch);
    try std.testing.expectEqual(@as(usize, 2), ei.exports.items.len);
    try std.testing.expectEqualStrings("qs_elf_fn", ei.exports.items[0].name);
    try std.testing.expectEqual(SymbolKind.function, ei.exports.items[0].kind);
    try std.testing.expectEqualStrings("qs_engine_v1", ei.exports.items[1].name);
    try std.testing.expectEqual(SymbolKind.data, ei.exports.items[1].kind);
}

test "inspect: C header parser, builtin contracts, JSON parseability, and Markdown output" {
    const a = std.testing.allocator;
    const header_src =
        \\// File banner comment (separated by blank line — must NOT attach to first decl)
        \\
        \\#ifndef DEMO_H
        \\#define DEMO_H
        \\#ifdef __cplusplus
        \\extern "C" {
        \\#endif
        \\
        \\typedef struct DemoHandle DemoHandle;
        \\typedef struct DemoOpts {
        \\    int flags;
        \\} DemoOpts;
        \\
        \\/* Initialize demo runtime.
        \\ * Returns 0 on success.
        \\ */
        \\int qs_demo_init(
        \\    const DemoOpts* opts,
        \\    int (*cb)(void*)
        \\);
        \\
        \\// Header-only function not exported by binary.
        \\void qs_header_only_fn(void);
        \\
        \\#ifdef __cplusplus
        \\}
        \\#endif
        \\#endif
    ;

    var hp = try parseHeaderSource(a, "include/demo.h", header_src);
    defer hp.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), hp.decls.items.len);
    try std.testing.expectEqualStrings("qs_demo_init", hp.decls.items[0].name);
    try std.testing.expectEqualStrings("int qs_demo_init(const DemoOpts* opts, int (*cb)(void*))", hp.decls.items[0].signature);
    try std.testing.expect(std.mem.indexOf(u8, hp.decls.items[0].doc.?, "Initialize demo runtime.") != null);
    try std.testing.expect(std.mem.indexOf(u8, hp.decls.items[0].doc.?, "File banner") == null);

    const macho_bytes = TestFixtures.syntheticMachO64();
    var bi = try parseBinaryExports(a, &macho_bytes);
    defer bi.deinit(a);

    var report = try buildReport(a, .{
        .target = "demo",
        .endpoint = "metal",
        .package = .{ .name = "demo", .version = "0.1.0", .kind = "lib", .header = "include/demo.h" },
        .binary_path = "zig-out/lib/libdemo.dylib",
        .binary_present = true,
        .binary_info = &bi,
        .entrypoint_symbol = "qs_demo_init",
        .header_parse = &hp,
    });
    defer report.deinit(a);

    try std.testing.expectEqual(@as(usize, 3), report.symbols.items.len);
    try std.testing.expectEqualStrings("qs_demo_init", report.symbols.items[0].name);
    try std.testing.expectEqual(SymbolRole.entrypoint, report.symbols.items[0].role);
    try std.testing.expectEqual(DocSource.header, report.symbols.items[0].doc_source);

    try std.testing.expectEqualStrings("qs_engine_v1", report.symbols.items[1].name);
    try std.testing.expectEqual(DocSource.builtin_contract, report.symbols.items[1].doc_source);
    try std.testing.expect(report.symbols.items[1].documented);

    try std.testing.expectEqualStrings("qs_undoc", report.symbols.items[2].name);
    try std.testing.expect(!report.symbols.items[2].documented);

    try std.testing.expectEqual(@as(usize, 1), report.header_only.items.len);
    try std.testing.expectEqualStrings("qs_header_only_fn", report.header_only.items[0].name);

    const json_text = try formatJsonAlloc(a, &report);
    defer a.free(json_text);
    var parsed_json = try std.json.parseFromSlice(std.json.Value, a, json_text, .{});
    defer parsed_json.deinit();
    const root_obj = parsed_json.value.object;
    try std.testing.expectEqualStrings(INSPECT_FORMAT_ID, root_obj.get("schema").?.string);
    try std.testing.expectEqual(@as(i64, 3), root_obj.get("summary").?.object.get("symbol_count").?.integer);
    try std.testing.expectEqual(@as(i64, 2), root_obj.get("summary").?.object.get("documented_count").?.integer);
    try std.testing.expectEqual(@as(i64, 1), root_obj.get("summary").?.object.get("undocumented_count").?.integer);
    try std.testing.expectEqual(@as(i64, 1), root_obj.get("summary").?.object.get("header_only_count").?.integer);

    const md_text = try formatMarkdownAlloc(a, &report);
    defer a.free(md_text);
    try std.testing.expect(std.mem.indexOf(u8, md_text, "# ABI Bindings: `demo`") != null);
    try std.testing.expect(std.mem.indexOf(u8, md_text, "### `qs_demo_init`") != null);
    try std.testing.expect(std.mem.indexOf(u8, md_text, "qs_header_only_fn") != null);
}

test "error-path: parseMachO64, parseMachOFat, parseElf64, parseBinaryExports" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidBinary, parseBinaryExports(a, "ab"));
    try std.testing.expectError(error.UnsupportedBinary, parseBinaryExports(a, "NOT_A_BINARY_FORMAT"));
    try std.testing.expectError(error.InvalidBinary, parseMachO64(a, "short"));
    try std.testing.expectError(error.InvalidBinary, parseMachOFat(a, "\xca\xfe\xba\xbe\x00\x00\x00\x00", false));
    try std.testing.expectError(error.InvalidBinary, parseElf64(a, "\x7fELFshort"));

    const macho_bytes = TestFixtures.syntheticMachO64();
    const fat_bytes = TestFixtures.syntheticFatMachO();
    const elf_bytes = TestFixtures.syntheticElf64();

    const runs_m = try qsgate.run(struct {
        fn body(alloc: Allocator, bytes: []const u8) !void {
            var info1 = try parseMachO64(alloc, bytes);
            info1.deinit(alloc);
            var info2 = try parseBinaryExports(alloc, bytes);
            info2.deinit(alloc);
        }
    }.body, .{&macho_bytes});
    try std.testing.expect(runs_m >= 1);

    const runs_f = try qsgate.run(struct {
        fn body(alloc: Allocator, bytes: []const u8) !void {
            var info = try parseMachOFat(alloc, bytes, false);
            info.deinit(alloc);
        }
    }.body, .{&fat_bytes});
    try std.testing.expect(runs_f >= 1);

    const runs_e = try qsgate.run(struct {
        fn body(alloc: Allocator, bytes: []const u8) !void {
            var info = try parseElf64(alloc, bytes);
            info.deinit(alloc);
        }
    }.body, .{&elf_bytes});
    try std.testing.expect(runs_e >= 1);
}

test "error-path: inspectBinaryTyped, inspectBinaryProject, parseHeaderTyped, parseHeaderProject, readOptionalInclude, looksLikeBinaryPath" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();
    const dir_fd = root_dir.fd;

    try std.testing.expectError(error.InspectTargetMissing, inspectBinaryTyped(a, dir_fd, "missing.dylib"));
    try std.testing.expectError(error.InspectTargetMissing, inspectBinaryProject(a, dir_fd, "missing.dylib"));
    try std.testing.expectError(error.InspectTargetMissing, parseHeaderTyped(a, dir_fd, "missing.h"));
    try std.testing.expectError(error.InspectTargetMissing, parseHeaderProject(a, dir_fd, "missing.h"));

    const macho_bytes = TestFixtures.syntheticMachO64();
    try tmp.dir.createDirPath(io, "include");
    try tmp.dir.writeFile(io, .{ .sub_path = "libdemo.dylib", .data = &macho_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "include/child.h", .data = "// Child fn.\nvoid qs_child_fn(void);\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "include/root.h", .data = "#include \"child.h\"\n// Root fn.\nint qs_demo_init(void);\n" });

    var hp = try parseHeaderProject(a, dir_fd, "include/root.h");
    defer hp.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), hp.headers.items.len);
    try std.testing.expectEqual(@as(usize, 2), hp.decls.items.len);

    var hp_typed = try parseHeaderTyped(a, dir_fd, "include/root.h");
    defer hp_typed.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), hp_typed.decls.items.len);

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, fd: fsopen.Fd) !void {
            var bi_p = try inspectBinaryProject(alloc, fd, "libdemo.dylib");
            bi_p.deinit(alloc);
            var bi_t = try inspectBinaryTyped(alloc, fd, "libdemo.dylib");
            bi_t.deinit(alloc);
            var h_p = try parseHeaderProject(alloc, fd, "include/root.h");
            h_p.deinit(alloc);
            var h_t = try parseHeaderTyped(alloc, fd, "include/root.h");
            h_t.deinit(alloc);
            if (try readOptionalInclude(alloc, .{ .anchor_fd = fd, .depth = 0 }, "include/child.h")) |txt| {
                alloc.free(txt);
            }
            _ = try looksLikeBinaryPath(alloc, "not_a_binary_name");
        }
    }.body, .{dir_fd});
    try std.testing.expect(runs >= 1);
}

test "error-path: appendDocLine, takeDocString, collapseWhitespace, joinRelHeaderPath, parseDeclInto, parseHeaderSourceInternal, parseHeaderSource, buildFromHeaderDecl, buildReport, formatJsonAlloc, formatMarkdownAlloc" {
    const sample_hdr =
        \\// Doc line 1
        \\// Doc line 2
        \\int qs_demo_init(int x);
        \\extern const int qs_global_v1;
    ;
    const macho_bytes = TestFixtures.syntheticMachO64();

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, hdr: []const u8, bin: []const u8) !void {
            var doc_lines: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                clearDocLines(alloc, &doc_lines);
                doc_lines.deinit(alloc);
            }
            try appendDocLine(alloc, &doc_lines, "sample doc");
            if (try takeDocString(alloc, &doc_lines)) |ds| alloc.free(ds);

            const col = try collapseWhitespace(alloc, "  int   foo( void )  ");
            alloc.free(col);

            const joined = try joinRelHeaderPath(alloc, "include/a.h", "sub/b.h");
            if (joined) |j| alloc.free(j);

            var manual_hp: HeaderParseResult = .{};
            defer manual_hp.deinit(alloc);
            try parseDeclInto(alloc, &manual_hp, "int qs_extra(void)", "include/a.h", 1, null);
            try parseHeaderSourceInternal(alloc, &manual_hp, "include/a.h", hdr, null);

            var hp = try parseHeaderSource(alloc, "include/a.h", hdr);
            defer hp.deinit(alloc);

            var one_sym = try buildFromHeaderDecl(alloc, &hp.decls.items[0], .entrypoint, true);
            one_sym.deinit(alloc);

            var bi = try parseBinaryExports(alloc, bin);
            defer bi.deinit(alloc);
            try bi.exports.append(alloc, .{ .name = try alloc.dupe(u8, OPTIONS_SCHEMA_SYMBOL), .kind = .function });
            var rep = try buildReport(alloc, .{
                .target = "demo",
                .endpoint = "metal",
                .package = .{ .name = "demo", .version = "0.1.0", .kind = "lib", .header = "include/a.h" },
                .binary_path = "zig-out/lib/libdemo.dylib",
                .binary_present = true,
                .binary_info = &bi,
                .entrypoint_symbol = "qs_demo_init",
                .header_parse = &hp,
            });
            defer rep.deinit(alloc);
            const js = try formatJsonAlloc(alloc, &rep);
            alloc.free(js);
            const md = try formatMarkdownAlloc(alloc, &rep);
            alloc.free(md);
        }
    }.body, .{ sample_hdr, &macho_bytes });
    try std.testing.expect(runs >= 1);
}

test "inspect: crafted oversized/overlapping Mach-O and ELF symbol tables hit name/total caps (InvalidBinary)" {
    const a = std.testing.allocator;

    // 1. Mach-O 64 crafted overlapping-suffix string table (3000 symbols x ~3000B avg = ~9 MiB > 8 MiB cap,
    //    and single name > 4 KiB cap).
    {
        const nsyms: u32 = 3000;
        const str_len: usize = 5000;
        const sym_off: usize = 56;
        const str_off: usize = sym_off + @as(usize, nsyms) * 16;
        var buf = try a.alloc(u8, str_off + str_len);
        defer a.free(buf);
        @memset(buf, 0);

        // Mach-O 64 header: magic, cputype, cpusubtype, filetype, ncmds=1, sizeofcmds=24
        TestFixtures.writeIntLe(buf, 0, u32, MH_MAGIC_64);
        TestFixtures.writeIntLe(buf, 4, u32, CPU_TYPE_ARM64);
        TestFixtures.writeIntLe(buf, 16, u32, 1);
        TestFixtures.writeIntLe(buf, 20, u32, 24);
        // LC_SYMTAB at offset 32
        TestFixtures.writeIntLe(buf, 32, u32, LC_SYMTAB);
        TestFixtures.writeIntLe(buf, 36, u32, 24);
        TestFixtures.writeIntLe(buf, 40, u32, @intCast(sym_off));
        TestFixtures.writeIntLe(buf, 44, u32, nsyms);
        TestFixtures.writeIntLe(buf, 48, u32, @intCast(str_off));
        TestFixtures.writeIntLe(buf, 52, u32, @intCast(str_len));

        @memset(buf[str_off + 1 .. str_off + str_len - 1], 'a');
        buf[str_off] = 0;
        buf[str_off + str_len - 1] = 0;

        for (0..nsyms) |i| {
            const e = sym_off + i * 16;
            TestFixtures.writeIntLe(buf, e, u32, @intCast(i + 1));
            buf[e + 4] = N_EXT | N_SECT;
            buf[e + 5] = 1;
        }

        try std.testing.expectError(error.InvalidBinary, parseBinaryExports(a, buf));
    }

    // 2. ELF 64 crafted overlapping-suffix string table hitting name/total caps.
    {
        const nsyms: usize = 3000;
        const str_len: usize = 5000;
        const sh_off: usize = 64;
        const sym_off: usize = sh_off + 3 * 64;
        const sym_size: usize = nsyms * 24;
        const str_off: usize = sym_off + sym_size;
        var buf = try a.alloc(u8, str_off + str_len);
        defer a.free(buf);
        @memset(buf, 0);

        @memcpy(buf[0..4], ELF_MAGIC);
        buf[4] = ELFCLASS64;
        buf[5] = ELFDATA2LSB;
        TestFixtures.writeIntLe(buf, 18, u16, EM_X86_64);
        TestFixtures.writeIntLe(buf, 40, u64, sh_off);
        TestFixtures.writeIntLe(buf, 58, u16, 64);
        TestFixtures.writeIntLe(buf, 60, u16, 3);

        // Section 1: SHT_DYNSYM
        TestFixtures.writeIntLe(buf, sh_off + 64 + 4, u32, SHT_DYNSYM);
        TestFixtures.writeIntLe(buf, sh_off + 64 + 24, u64, sym_off);
        TestFixtures.writeIntLe(buf, sh_off + 64 + 32, u64, sym_size);
        TestFixtures.writeIntLe(buf, sh_off + 64 + 40, u32, 2);
        TestFixtures.writeIntLe(buf, sh_off + 64 + 56, u64, 24);
        // Section 2: SHT_STRTAB
        TestFixtures.writeIntLe(buf, sh_off + 128 + 4, u32, SHT_STRTAB);
        TestFixtures.writeIntLe(buf, sh_off + 128 + 24, u64, str_off);
        TestFixtures.writeIntLe(buf, sh_off + 128 + 32, u64, str_len);

        @memset(buf[str_off + 1 .. str_off + str_len - 1], 'b');
        buf[str_off] = 0;
        buf[str_off + str_len - 1] = 0;

        for (0..nsyms) |i| {
            const e = sym_off + i * 24;
            TestFixtures.writeIntLe(buf, e, u32, @intCast(i + 1));
            buf[e + 4] = (STB_GLOBAL << 4) | STT_FUNC;
            buf[e + 5] = STV_DEFAULT;
            TestFixtures.writeIntLe(buf, e + 6, u16, 1);
        }

        try std.testing.expectError(error.InvalidBinary, parseBinaryExports(a, buf));
    }
}

test "inspect: parseHeaderTyped pins includes to root header dir (blocks symlink, .. escape, handles abs root)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.createDirPath(io, "deep/pkg");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/secret.h", .data = "int leaked_secret_fn(void);\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "deep/pkg/sibling.h", .data = "int sibling_ok_fn(void);\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "deep/pkg/sym_root.h",
        .data = "#include \"evil_link.h\"\nint root_ok_fn(void);\n",
    });
    try tmp.dir.symLink(io, "../../outside/secret.h", "deep/pkg/evil_link.h", .{});
    try tmp.dir.writeFile(io, .{
        .sub_path = "deep/pkg/dotdot_root.h",
        .data = "#include \"../../outside/secret.h\"\nint root_ok_fn(void);\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "deep/pkg/abs_root.h",
        .data = "#include \"sibling.h\"\nint abs_ok_fn(void);\n",
    });

    // 1. Symlinked include under --header must fail closed with PathEscape (never leak secret).
    const sym_abs = try std.fmt.allocPrint(a, "{s}/deep/pkg/sym_root.h", .{root_abs});
    defer a.free(sym_abs);
    try std.testing.expectError(error.PathEscape, parseHeaderTyped(a, fsopen.CWD, sym_abs));

    // 2. `../../outside/secret.h` escape under --header must never leak secret.
    const dd_rel = try std.fmt.allocPrint(a, "{s}/deep/pkg/dotdot_root.h", .{root_abs});
    defer a.free(dd_rel);
    var dd_res = try parseHeaderTyped(a, fsopen.CWD, dd_rel);
    defer dd_res.deinit(a);
    for (dd_res.decls.items) |d| {
        try std.testing.expect(!std.mem.eql(u8, d.name, "leaked_secret_fn"));
    }

    // 3. Relative `--header deep/pkg/dotdot_root.h` anchored on tmp.dir must ALSO not climb out of deep/pkg!
    var tmp_dir = try fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 });
    defer tmp_dir.close();
    var dd_rel2 = try parseHeaderTyped(a, tmp_dir.fd, "deep/pkg/dotdot_root.h");
    defer dd_rel2.deinit(a);
    for (dd_rel2.decls.items) |d| {
        try std.testing.expect(!std.mem.eql(u8, d.name, "leaked_secret_fn"));
    }

    // 4. Absolute `--header <abs>/deep/pkg/abs_root.h` must still resolve local sibling `#include "sibling.h"`.
    const abs_hdr = try std.fmt.allocPrint(a, "{s}/deep/pkg/abs_root.h", .{root_abs});
    defer a.free(abs_hdr);
    var abs_res = try parseHeaderTyped(a, fsopen.CWD, abs_hdr);
    defer abs_res.deinit(a);
    var saw_sibling = false;
    for (abs_res.decls.items) |d| {
        if (std.mem.eql(u8, d.name, "sibling_ok_fn")) saw_sibling = true;
    }
    try std.testing.expect(saw_sibling);
}

test "inspect (#1656): surfaces qs_engine_options_schema_v1 builtin contract in JSON and Markdown" {
    const a = std.testing.allocator;

    var bi: BinaryInfo = .{
        .format = .macho64,
        .arch = "arm64",
    };
    defer bi.deinit(a);
    try bi.exports.append(a, .{ .name = try a.dupe(u8, "qs_engine_plugin_init_v2"), .kind = .function });
    try bi.exports.append(a, .{ .name = try a.dupe(u8, OPTIONS_SCHEMA_SYMBOL), .kind = .function });

    var rep = try buildReport(a, .{
        .target = "qwen4",
        .endpoint = "metal",
        .package = .{ .name = "qwen4", .version = "0.1.0", .kind = "model" },
        .binary_path = "zig-out/lib/libqwen4.dylib",
        .binary_present = true,
        .binary_info = &bi,
        .entrypoint_symbol = "qs_engine_plugin_init_v2",
    });
    defer rep.deinit(a);

    try std.testing.expect(rep.options_schema_symbol != null);
    try std.testing.expectEqualStrings(OPTIONS_SCHEMA_SYMBOL, rep.options_schema_symbol.?);

    var found_schema: ?*const InspectedSymbol = null;
    for (rep.symbols.items) |*sym| {
        if (std.mem.eql(u8, sym.name, OPTIONS_SCHEMA_SYMBOL)) {
            found_schema = sym;
            break;
        }
    }
    const schema_sym = found_schema orelse return error.TestUnexpectedResult;
    try std.testing.expect(schema_sym.in_binary);
    try std.testing.expect(schema_sym.documented);
    try std.testing.expectEqual(DocSource.builtin_contract, schema_sym.doc_source);
    try std.testing.expectEqual(SymbolKind.function, schema_sym.kind);
    try std.testing.expectEqualStrings("size_t qs_engine_options_schema_v1(uint8_t* out_buf, size_t cap)", schema_sym.signature.?);
    try std.testing.expectEqualStrings("size_t", schema_sym.return_type.?);
    try std.testing.expectEqualStrings("uint8_t* out_buf, size_t cap", schema_sym.params.?);

    const js = try formatJsonAlloc(a, &rep);
    defer a.free(js);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, js, .{});
    defer parsed.deinit();
    const ep_obj = parsed.value.object.get("entrypoint").?.object;
    try std.testing.expectEqualStrings(OPTIONS_SCHEMA_SYMBOL, ep_obj.get("options_schema_symbol").?.string);

    const md = try formatMarkdownAlloc(a, &rep);
    defer a.free(md);
    try std.testing.expect(std.mem.indexOf(u8, md, "- **Options Schema Symbol**: `qs_engine_options_schema_v1`") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "size_t qs_engine_options_schema_v1(uint8_t* out_buf, size_t cap)") != null);

    // Absent case: binary without qs_engine_options_schema_v1 emits JSON null and no Markdown line.
    var bi_plain: BinaryInfo = .{ .format = .elf64, .arch = "x86_64" };
    defer bi_plain.deinit(a);
    try bi_plain.exports.append(a, .{ .name = try a.dupe(u8, "qs_engine_plugin_init_v2"), .kind = .function });
    var rep_plain = try buildReport(a, .{
        .target = "plain-engine",
        .binary_present = true,
        .binary_info = &bi_plain,
        .entrypoint_symbol = "qs_engine_plugin_init_v2",
    });
    defer rep_plain.deinit(a);
    try std.testing.expect(rep_plain.options_schema_symbol == null);
    const js_plain = try formatJsonAlloc(a, &rep_plain);
    defer a.free(js_plain);
    var parsed_plain = try std.json.parseFromSlice(std.json.Value, a, js_plain, .{});
    defer parsed_plain.deinit();
    try std.testing.expect(parsed_plain.value.object.get("entrypoint").?.object.get("options_schema_symbol").? == .null);
    const md_plain = try formatMarkdownAlloc(a, &rep_plain);
    defer a.free(md_plain);
    try std.testing.expect(std.mem.indexOf(u8, md_plain, "Options Schema Symbol") == null);
}
