// SPDX-License-Identifier: Apache-2.0
//! Single-owner Zig-to-MSL / portable C++14 / C kernel launch ABI emitter (`#519` ruling D1).
//!
//! Zig is the sole source of truth for kernel parameter `extern struct`s, `enum(u32)`
//! constants, and threadgroup widths. Supported field types are restricted to the
//! naturally aligned portable scalar set (`u32`, `i32`, `f32`, `u64`, `i64`, exhaustive
//! `enum(u32)`, and non-empty fixed arrays `[N]` of those). Any unsupported type or any
//! implicit internal/trailing padding is a compile error, guaranteeing identical field
//! offsets and struct sizes across Zig, MSL, and portable C++14/CUDA/HIP by construction.

const std = @import("std");

pub const Lang = enum {
    msl,
    portable,
    c,
};

/// Tag carried by declared kernel launch parameter `extern struct`s so `Encoder.setValue`
/// can enforce `#519` comptime refusal against undeclared ad-hoc structs.
pub const ParamsTag = enum {
    generated,
    stock_mlx,
};

pub const ValidationError = error{
    NotExternStruct,
    EmptyStruct,
    UnsupportedFieldType,
    EmptyArrayField,
    ImplicitPadding,
    ImplicitTrailingPadding,
    NotU32Enum,
    NonExhaustiveEnum,
    EmptyEnum,
    InvalidIdentifier,
    DuplicateConstantName,
};

fn isAsciiIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn isAsciiIdentContinue(c: u8) bool {
    return isAsciiIdentStart(c) or (c >= '0' and c <= '9');
}

fn isValidIdent(s: []const u8) bool {
    if (s.len == 0 or !isAsciiIdentStart(s[0])) return false;
    for (s[1..]) |c| {
        if (!isAsciiIdentContinue(c)) return false;
    }
    return true;
}

fn isValidUpperIdent(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (!((c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_')) return false;
    }
    return true;
}

fn unqualifiedName(comptime T: type) []const u8 {
    const full = @typeName(T);
    return if (std.mem.lastIndexOfScalar(u8, full, '.')) |dot|
        full[dot + 1 ..]
    else
        full;
}

fn isSupportedScalar(comptime T: type) bool {
    if (T == u32 or T == i32 or T == f32 or T == u64 or T == i64) return true;
    return switch (@typeInfo(T)) {
        .@"enum" => |e| e.tag_type == u32 and e.mode == .exhaustive,
        else => false,
    };
}

fn scalarTypeName(comptime T: type, comptime lang: Lang) []const u8 {
    if (T == u32) return switch (lang) {
        .msl => "uint",
        .portable => "qs_u32",
        .c => "unsigned int",
    };
    if (T == i32) return switch (lang) {
        .msl, .c => "int",
        .portable => "qs_i32",
    };
    if (T == f32) return "float";
    if (T == u64) return switch (lang) {
        .msl => "ulong",
        .portable => "qs_u64",
        .c => "unsigned long long",
    };
    if (T == i64) return switch (lang) {
        .msl => "long",
        .portable => "qs_i64",
        .c => "long long",
    };
    return switch (@typeInfo(T)) {
        .@"enum" => |e| if (e.tag_type == u32 and e.mode == .exhaustive) switch (lang) {
            .msl => "uint",
            .portable => "qs_u32",
            .c => "unsigned int",
        } else @compileError("kernel_abi: unsupported enum field type " ++ @typeName(T)),
        else => @compileError("kernel_abi: unsupported scalar field type " ++ @typeName(T)),
    };
}

/// Validate a Zig params `extern struct` against the `#519` launch ABI contract.
/// Used both at comptime by `emitStructNamed` (converting any error into `@compileError`)
/// and directly in unit tests to verify every negative rejection case.
pub fn validateStructNamed(comptime T: type, comptime emit_name: []const u8) ValidationError!void {
    const ti = @typeInfo(T);
    if (ti != .@"struct" or ti.@"struct".layout != .@"extern") return error.NotExternStruct;
    const s = ti.@"struct";
    if (s.field_names.len == 0) return error.EmptyStruct;
    if (!isValidIdent(emit_name)) return error.InvalidIdentifier;

    comptime var expected_offset: usize = 0;
    inline for (s.field_names, s.field_types, s.field_attrs) |fname, FType, fattr| {
        if (!isValidIdent(fname)) return error.InvalidIdentifier;
        if (fattr.@"align" != null) return error.ImplicitPadding;
        switch (@typeInfo(FType)) {
            .array => |arr| {
                if (arr.len == 0) return error.EmptyArrayField;
                if (!isSupportedScalar(arr.child)) return error.UnsupportedFieldType;
            },
            else => {
                if (!isSupportedScalar(FType)) return error.UnsupportedFieldType;
            },
        }
        if ((expected_offset % @alignOf(FType)) != 0) return error.ImplicitPadding;
        expected_offset += @sizeOf(FType);
    }
    // Every field is naturally aligned with zero gaps and `@sizeOf(T) == sum(@sizeOf(FType))`,
    // proving zero internal and zero trailing padding without computed `@offsetOf`.
    if (@sizeOf(T) != expected_offset) return error.ImplicitTrailingPadding;
}

pub fn validateStruct(comptime T: type) ValidationError!void {
    return validateStructNamed(T, unqualifiedName(T));
}

fn toUpperAscii(comptime s: []const u8) []const u8 {
    return comptime blk: {
        var buf: [s.len]u8 = undefined;
        for (s, 0..) |c, i| {
            buf[i] = if (c >= 'a' and c <= 'z') c - ('a' - 'A') else c;
        }
        const final = buf;
        break :blk &final;
    };
}

/// Validate a Zig `enum(u32)` and its constant family prefix against the `#519` contract.
pub fn validateEnum(comptime family: []const u8, comptime E: type) ValidationError!void {
    if (!isValidUpperIdent(family)) return error.InvalidIdentifier;
    const ti = @typeInfo(E);
    if (ti != .@"enum") return error.NotU32Enum;
    const e = ti.@"enum";
    if (e.tag_type != u32) return error.NotU32Enum;
    if (e.mode != .exhaustive) return error.NonExhaustiveEnum;
    if (e.field_names.len == 0) return error.EmptyEnum;
    inline for (e.field_names, 0..) |fname, i| {
        if (!isValidIdent(fname)) return error.InvalidIdentifier;
        const up = comptime toUpperAscii(fname);
        inline for (e.field_names[0..i]) |prev_name| {
            if (comptime std.mem.eql(u8, up, toUpperAscii(prev_name))) {
                return error.DuplicateConstantName;
            }
        }
    }
}

/// Validate a constant identifier against the `#519` contract.
pub fn validateConst(comptime name: []const u8) ValidationError!void {
    if (!isValidIdent(name)) return error.InvalidIdentifier;
}

/// Emit `struct <emit_name> { ... }; static_assert(sizeof(<emit_name>) == <N>, "");`
/// in MSL, portable C++14 (`qs_kernel.h`), or C/CUDA.
pub fn emitStructNamed(comptime T: type, comptime emit_name: []const u8, comptime lang: Lang) []const u8 {
    return comptime blk: {
        @setEvalBranchQuota(100_000);
        validateStructNamed(T, emit_name) catch |err| @compileError(
            "kernel_abi: invalid params struct " ++ @typeName(T) ++ " (" ++ emit_name ++ "): " ++ @errorName(err),
        );
        const s = @typeInfo(T).@"struct";
        var out: []const u8 = "struct " ++ emit_name ++ " {\n";
        for (s.field_names, s.field_types) |fname, FType| {
            switch (@typeInfo(FType)) {
                .array => |arr| {
                    const elem_ty = scalarTypeName(arr.child, lang);
                    out = out ++ std.fmt.comptimePrint("    {s} {s}[{d}];\n", .{ elem_ty, fname, arr.len });
                },
                else => {
                    const ty = scalarTypeName(FType, lang);
                    out = out ++ "    " ++ ty ++ " " ++ fname ++ ";\n";
                },
            }
        }
        const assert_macro = switch (lang) {
            .portable => "QS_STATIC_ASSERT",
            .msl, .c => "static_assert",
        };
        out = out ++ std.fmt.comptimePrint("}};\n{s}(sizeof({s}) == {d}, \"\");\n", .{ assert_macro, emit_name, @sizeOf(T) });
        break :blk out;
    };
}

pub fn emitStruct(comptime T: type, comptime lang: Lang) []const u8 {
    return emitStructNamed(T, unqualifiedName(T), lang);
}

pub fn mslStruct(comptime T: type) []const u8 {
    return emitStruct(T, .msl);
}

pub fn mslStructNamed(comptime T: type, comptime emit_name: []const u8) []const u8 {
    return emitStructNamed(T, emit_name, .msl);
}

pub fn portableStruct(comptime T: type) []const u8 {
    return emitStruct(T, .portable);
}

pub fn portableStructNamed(comptime T: type, comptime emit_name: []const u8) []const u8 {
    return emitStructNamed(T, emit_name, .portable);
}

pub fn cStruct(comptime T: type) []const u8 {
    return emitStruct(T, .c);
}

pub fn cStructNamed(comptime T: type, comptime emit_name: []const u8) []const u8 {
    return emitStructNamed(T, emit_name, .c);
}

/// Emit named `u32` constants for every field of an exhaustive `enum(u32)`.
pub fn emitEnum(comptime family: []const u8, comptime E: type, comptime lang: Lang) []const u8 {
    return comptime blk: {
        @setEvalBranchQuota(100_000);
        validateEnum(family, E) catch |err| @compileError(
            "kernel_abi: invalid enum " ++ @typeName(E) ++ " (family '" ++ family ++ "'): " ++ @errorName(err),
        );
        const prefix = switch (lang) {
            .msl => "__attribute__((unused)) constant constexpr uint ",
            .portable => "QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 ",
            .c => "__attribute__((unused)) static constexpr unsigned int ",
        };
        const e = @typeInfo(E).@"enum";
        var out: []const u8 = "";
        for (e.field_names, e.field_values) |fname, fval| {
            const up = toUpperAscii(fname);
            out = out ++ std.fmt.comptimePrint("{s}QS_{s}_{s} = {d}u;\n", .{ prefix, family, up, fval });
        }
        break :blk out;
    };
}

pub fn mslEnum(comptime family: []const u8, comptime E: type) []const u8 {
    return emitEnum(family, E, .msl);
}

pub fn portableEnum(comptime family: []const u8, comptime E: type) []const u8 {
    return emitEnum(family, E, .portable);
}

pub fn cEnum(comptime family: []const u8, comptime E: type) []const u8 {
    return emitEnum(family, E, .c);
}

/// Emit one named `uint` constant (e.g., a threadgroup width).
pub fn emitConst(comptime name: []const u8, comptime value: u32, comptime lang: Lang) []const u8 {
    return comptime blk: {
        validateConst(name) catch |err| @compileError(
            "kernel_abi: invalid constant name '" ++ name ++ "': " ++ @errorName(err),
        );
        const prefix = switch (lang) {
            .msl => "__attribute__((unused)) constant constexpr uint ",
            .portable => "QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 ",
            .c => "__attribute__((unused)) static constexpr unsigned int ",
        };
        break :blk std.fmt.comptimePrint("{s}{s} = {d}u;\n", .{ prefix, name, value });
    };
}

pub fn mslConst(comptime name: []const u8, comptime value: u32) []const u8 {
    return emitConst(name, value, .msl);
}

pub fn portableConst(comptime name: []const u8, comptime value: u32) []const u8 {
    return emitConst(name, value, .portable);
}

pub fn cConst(comptime name: []const u8, comptime value: u32) []const u8 {
    return emitConst(name, value, .c);
}

/// Returns true iff `T` is legal for `Encoder.setValue`:
/// - any non-struct value (scalars, arrays `[N]T`, enums),
/// - any `extern struct` carrying `pub const qs_kernel_abi: ParamsTag`, OR
/// - any KGDAG `HostParamsType` / `HorizontalHostParamsType` generated by `quickgroup_fusion`.
pub fn isAllowedSetValueType(comptime T: type) bool {
    const ti = @typeInfo(T);
    if (ti != .@"struct") return true;
    if (ti.@"struct".layout != .@"extern") return false;
    if (@hasDecl(T, "qs_kernel_abi")) {
        const tag = @field(T, "qs_kernel_abi");
        if (@TypeOf(tag) == ParamsTag) return true;
    }
    const tn = @typeName(T);
    if (std.mem.indexOf(u8, tn, "params.HostParamsType") != null or
        std.mem.indexOf(u8, tn, "params.HorizontalHostParamsType") != null)
    {
        return true;
    }
    return false;
}

test "kernel_abi: mslStruct, portableStruct, cStruct, enum, and const emission" {
    const SampleCode = enum(u32) {
        f32 = 0,
        bf16 = 1,
        f16 = 2,
    };
    const SampleParams = extern struct {
        pub const qs_kernel_abi: ParamsTag = .generated;
        a: u32,
        b: i32,
        c: f32,
        code: SampleCode,
        stride: u64,
        off: i64,
        vec: [4]u32,
    };

    const StockMlxSample = extern struct {
        pub const qs_kernel_abi: ParamsTag = .stock_mlx;
        a: i32,
    };
    try std.testing.expect(isAllowedSetValueType(SampleParams));
    try std.testing.expect(isAllowedSetValueType(StockMlxSample));
    try std.testing.expect(isAllowedSetValueType(u32));
    try std.testing.expect(isAllowedSetValueType([4]i64));
    try std.testing.expect(!isAllowedSetValueType(extern struct { x: u32 }));
    try std.testing.expect(!isAllowedSetValueType(struct { x: u32 }));

    try std.testing.expectEqualStrings(
        \\struct SampleParams {
        \\    uint a;
        \\    int b;
        \\    float c;
        \\    uint code;
        \\    ulong stride;
        \\    long off;
        \\    uint vec[4];
        \\};
        \\static_assert(sizeof(SampleParams) == 48, "");
        \\
    , mslStruct(SampleParams));

    try std.testing.expectEqualStrings(
        \\struct QsSampleParams {
        \\    qs_u32 a;
        \\    qs_i32 b;
        \\    float c;
        \\    qs_u32 code;
        \\    qs_u64 stride;
        \\    qs_i64 off;
        \\    qs_u32 vec[4];
        \\};
        \\QS_STATIC_ASSERT(sizeof(QsSampleParams) == 48, "");
        \\
    , portableStructNamed(SampleParams, "QsSampleParams"));

    try std.testing.expectEqualStrings(
        \\struct SampleParams {
        \\    unsigned int a;
        \\    int b;
        \\    float c;
        \\    unsigned int code;
        \\    unsigned long long stride;
        \\    long long off;
        \\    unsigned int vec[4];
        \\};
        \\static_assert(sizeof(SampleParams) == 48, "");
        \\
    , cStruct(SampleParams));

    try std.testing.expectEqualStrings(
        \\__attribute__((unused)) constant constexpr uint QS_SAMPLE_F32 = 0u;
        \\__attribute__((unused)) constant constexpr uint QS_SAMPLE_BF16 = 1u;
        \\__attribute__((unused)) constant constexpr uint QS_SAMPLE_F16 = 2u;
        \\
    , mslEnum("SAMPLE", SampleCode));

    try std.testing.expectEqualStrings(
        \\QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_SAMPLE_F32 = 0u;
        \\QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_SAMPLE_BF16 = 1u;
        \\QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_SAMPLE_F16 = 2u;
        \\
    , portableEnum("SAMPLE", SampleCode));

    try std.testing.expectEqualStrings(
        \\__attribute__((unused)) static constexpr unsigned int QS_SAMPLE_F32 = 0u;
        \\__attribute__((unused)) static constexpr unsigned int QS_SAMPLE_BF16 = 1u;
        \\__attribute__((unused)) static constexpr unsigned int QS_SAMPLE_F16 = 2u;
        \\
    , cEnum("SAMPLE", SampleCode));

    try std.testing.expectEqualStrings(
        "__attribute__((unused)) constant constexpr uint QS_TG_WIDTH = 256u;\n",
        mslConst("QS_TG_WIDTH", 256),
    );
    try std.testing.expectEqualStrings(
        "QS_UNUSED QS_STATIC_CONSTEXPR qs_u32 QS_TG_WIDTH = 256u;\n",
        portableConst("QS_TG_WIDTH", 256),
    );
    try std.testing.expectEqualStrings(
        "__attribute__((unused)) static constexpr unsigned int QS_TG_WIDTH = 256u;\n",
        cConst("QS_TG_WIDTH", 256),
    );
}

test "kernel_abi: rejects non-extern, empty, unsupported field types, and implicit padding" {
    const AutoStruct = struct { a: u32 };
    const EmptyExtern = extern struct {};
    const BoolField = extern struct { a: u32, flag: bool };
    const F16Field = extern struct { a: f16, b: f16 };
    const U8Field = extern struct { a: u8, b: u8, c: u8, d: u8 };
    const EmptyArr = extern struct { a: [0]u32 };
    const InternalPad = extern struct { a: u32, b: u64 };
    const ExplicitAlignPad = extern struct { a: u32, b: u32 align(16) };
    const TrailingPad = extern struct { a: u64, b: u32 };
    const BadEnumU8 = enum(u8) { x = 0 };
    const OpenEnum = enum(u32) { x = 0, _ };
    const DupCaseEnum = enum(u32) { foo = 0, FOO = 1 };
    const StructWithBadEnum = extern struct { e: BadEnumU8 };

    try std.testing.expectError(error.NotExternStruct, validateStruct(AutoStruct));
    try std.testing.expectError(error.EmptyStruct, validateStruct(EmptyExtern));
    try std.testing.expectError(error.UnsupportedFieldType, validateStruct(BoolField));
    try std.testing.expectError(error.UnsupportedFieldType, validateStruct(F16Field));
    try std.testing.expectError(error.UnsupportedFieldType, validateStruct(U8Field));
    try std.testing.expectError(error.EmptyArrayField, validateStruct(EmptyArr));
    try std.testing.expectError(error.ImplicitPadding, validateStruct(InternalPad));
    try std.testing.expectError(error.ImplicitPadding, validateStruct(ExplicitAlignPad));
    try std.testing.expectError(error.ImplicitTrailingPadding, validateStruct(TrailingPad));
    try std.testing.expectError(error.UnsupportedFieldType, validateStruct(StructWithBadEnum));

    try std.testing.expectError(error.NotU32Enum, validateEnum("TEST", BadEnumU8));
    try std.testing.expectError(error.NonExhaustiveEnum, validateEnum("TEST", OpenEnum));
    try std.testing.expectError(error.DuplicateConstantName, validateEnum("TEST", DupCaseEnum));
    try std.testing.expectError(error.InvalidIdentifier, validateEnum("lower", enum(u32) { a = 0 }));
    try std.testing.expectError(error.InvalidIdentifier, validateConst("123bad"));
}
