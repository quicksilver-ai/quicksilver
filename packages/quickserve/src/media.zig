// SPDX-License-Identifier: Apache-2.0

//! Single-owner multimodal image decoder, validator, and prompt placeholder expander
//! for `quickserve` (#2415).
//!
//! Security & ABI invariants:
//! - Accepts ONLY `data:image/png;base64,...`, `data:image/jpeg;base64,...`, and
//!   `data:image/jpg;base64,...` URIs; refuses `http://`, `https://`, `file://`, and
//!   unsupported MIME types (SSRF defense).
//! - Validates encoded payload size (`<= MAX_ENCODED_IMAGE_BYTES`) and image header
//!   dimensions (`1..MAX_IMAGE_DIM`, `width * height <= MAX_IMAGE_PIXELS`) BEFORE
//!   allocating pixel buffers.
//! - PNG decoding inflates strictly one scanline at a time with CRC-32 and zlib
//!   Adler-32 / exact-EOF verification (prevents decompression bombs).
//! - RGBA/Gray+Alpha PNGs drop alpha directly to match Pillow `Image.open(...).convert("RGB")`.
//! - Computes cryptographic `SHA-256(width_le32 || height_le32 || rgb_bytes)` for
//!   `Media.hash` (never Wyhash).

const std = @import("std");
const qe = @import("quickengine");

const Allocator = std.mem.Allocator;

pub const MAX_IMAGES_PER_REQUEST: usize = 8;
/// Per-image decoded binary cap (applies when `--max-body-bytes` is raised above `http_server.DEFAULT_MAX_BODY_BYTES`).
pub const MAX_ENCODED_IMAGE_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_IMAGE_DIM: u32 = 4096;
pub const MAX_IMAGE_PIXELS: u64 = 16_777_216;
/// Maximum total decoded pixels across all images in one request (48 MiB RGB888).
pub const MAX_REQUEST_PIXELS: u64 = MAX_IMAGE_PIXELS;
/// Process-wide concurrent budget for decoded RGB888 bytes held during decode + engine submit.
pub const DEFAULT_GLOBAL_MEDIA_BUDGET_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_EXPANDED_PROMPT_TOKENS: usize = 1_048_576;

pub const IMAGE_PLACEHOLDER_CANDIDATES = [_][]const u8{
    "<|image_pad|>",
    "<image_soft_token>",
    "<|image|>",
    "<image>",
    "[IMG]",
};

pub const MediaError = error{
    UnsupportedImageUri,
    UnsupportedImageFormat,
    ImageTooLarge,
    InvalidImageData,
    MediaBudgetExhausted,
    OutOfMemory,
};

pub const MediaMemoryBudget = struct {
    limit: usize,
    used: std.atomic.Value(usize) = .init(0),

    pub fn init(limit: usize) MediaMemoryBudget {
        return .{ .limit = limit };
    }

    pub fn tryReserve(self: *MediaMemoryBudget, bytes: usize) bool {
        if (bytes == 0) return true;
        var cur = self.used.load(.acquire);
        while (true) {
            const next = std.math.add(usize, cur, bytes) catch return false;
            if (next > self.limit) return false;
            if (self.used.cmpxchgWeak(cur, next, .acq_rel, .acquire)) |actual| {
                cur = actual;
            } else {
                return true;
            }
        }
    }

    pub fn release(self: *MediaMemoryBudget, bytes: usize) void {
        if (bytes == 0) return;
        _ = self.used.fetchSub(bytes, .release);
    }

    pub fn currentUsed(self: *const MediaMemoryBudget) usize {
        return self.used.load(.acquire);
    }
};

pub var global_budget: MediaMemoryBudget = MediaMemoryBudget.init(DEFAULT_GLOBAL_MEDIA_BUDGET_BYTES);

pub const DecodeOptions = struct {
    budget: ?*MediaMemoryBudget = null,
    max_remaining_pixels: u64 = MAX_REQUEST_PIXELS,
};

pub const ExpandError = error{
    MissingImagePlaceholder,
    PlaceholderCountMismatch,
    InvalidMediaRows,
    PromptTooLong,
    OutOfMemory,
};

pub const Diagnostic = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,

    pub fn set(self: *Diagnostic, msg: []const u8) void {
        const n = @min(msg.len, self.buf.len);
        @memcpy(self.buf[0..n], msg[0..n]);
        self.len = n;
    }

    pub fn setFmt(self: *Diagnostic, comptime fmt: []const u8, args: anytype) void {
        const slice = std.fmt.bufPrint(&self.buf, fmt, args) catch |err| switch (err) {
            error.NoSpaceLeft => self.buf[0..],
        };
        self.len = slice.len;
    }

    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buf[0..self.len];
    }
};

fn setDiag(diag: ?*Diagnostic, msg: []const u8) void {
    if (diag) |d| d.set(msg);
}

fn setDiagFmt(diag: ?*Diagnostic, comptime fmt: []const u8, args: anytype) void {
    if (diag) |d| d.setFmt(fmt, args);
}

pub const DecodedImage = struct {
    width: u32,
    height: u32,
    /// Contiguous row-major 8-bit RGB888 pixels (`width * height * 3` bytes, no stride padding).
    rgb: []u8,
    /// Full cryptographic SHA-256 over `width_le32 || height_le32 || rgb`.
    sha256: [32]u8,
    /// First 8 little-endian bytes of `sha256` for `quickengine.Media.hash`.
    hash64: u64,
    /// Optional budget reservation released automatically on `deinit`.
    budget: ?*MediaMemoryBudget = null,
    reserved_bytes: usize = 0,

    pub fn deinit(self: *DecodedImage, allocator: Allocator) void {
        allocator.free(self.rgb);
        if (self.budget) |b| b.release(self.reserved_bytes);
        self.* = undefined;
    }
};

pub fn computeImageSha256(width: u32, height: u32, rgb: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var hdr: [8]u8 = undefined;
    std.mem.writeInt(u32, hdr[0..4], width, .little);
    std.mem.writeInt(u32, hdr[4..8], height, .little);
    h.update(&hdr);
    h.update(rgb);
    return h.finalResult();
}

pub fn sha256ToU64(digest: [32]u8) u64 {
    return std.mem.readInt(u64, digest[0..8], .little);
}

const ExpectedFormat = enum { png, jpeg };

fn asciiEqlIgnoreCase(a: []const u8, b: []const u8) bool {
    return std.ascii.eqlIgnoreCase(a, b);
}

fn validateAndReservePixels(
    width: u32,
    height: u32,
    opts: DecodeOptions,
    diag: ?*Diagnostic,
) MediaError!usize {
    if (width == 0 or height == 0) {
        setDiag(diag, "image dimensions must be >= 1x1");
        return error.InvalidImageData;
    }
    if (width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM) {
        setDiagFmt(diag, "image dimensions {d}x{d} exceed maximum {d}x{d}", .{ width, height, MAX_IMAGE_DIM, MAX_IMAGE_DIM });
        return error.ImageTooLarge;
    }
    const pixels: u64 = @as(u64, width) * @as(u64, height);
    if (pixels > MAX_IMAGE_PIXELS) {
        setDiagFmt(diag, "image pixel count {d} exceeds maximum {d}", .{ pixels, MAX_IMAGE_PIXELS });
        return error.ImageTooLarge;
    }
    if (pixels > opts.max_remaining_pixels) {
        setDiagFmt(diag, "total request image pixels exceed maximum {d}", .{MAX_REQUEST_PIXELS});
        return error.ImageTooLarge;
    }
    const rgb_bytes: usize = @intCast(pixels * 3);
    if (opts.budget) |b| {
        if (!b.tryReserve(rgb_bytes)) {
            setDiag(diag, "decoded media memory budget exhausted; retry shortly");
            return error.MediaBudgetExhausted;
        }
    }
    return rgb_bytes;
}

/// Decode a `data:image/<png|jpeg>;base64,...` URI into contiguous RGB888 pixels.
pub fn decodeDataUriImageAlloc(
    allocator: Allocator,
    uri: []const u8,
    diag: ?*Diagnostic,
) MediaError!DecodedImage {
    return decodeDataUriImageWithOptionsAlloc(allocator, uri, .{}, diag);
}

/// Decode a `data:image/<png|jpeg>;base64,...` URI with per-request pixel and global memory bounds.
pub fn decodeDataUriImageWithOptionsAlloc(
    allocator: Allocator,
    uri: []const u8,
    opts: DecodeOptions,
    diag: ?*Diagnostic,
) MediaError!DecodedImage {
    if (uri.len < 5 or !asciiEqlIgnoreCase(uri[0..5], "data:")) {
        setDiag(diag, "only base64 data:image/png or data:image/jpeg URIs are supported; remote URLs are refused");
        return error.UnsupportedImageUri;
    }
    const rest = uri[5..];
    const comma_idx = std.mem.indexOfScalar(u8, rest, ',') orelse {
        setDiag(diag, "malformed data URI: missing ',' separator");
        return error.InvalidImageData;
    };
    const meta = rest[0..comma_idx];
    const payload = rest[comma_idx + 1 ..];

    var semi_it = std.mem.splitScalar(u8, meta, ';');
    const mime = std.mem.trim(u8, semi_it.next() orelse "", " \t");
    const expected_fmt: ExpectedFormat = if (asciiEqlIgnoreCase(mime, "image/png"))
        .png
    else if (asciiEqlIgnoreCase(mime, "image/jpeg") or asciiEqlIgnoreCase(mime, "image/jpg"))
        .jpeg
    else {
        setDiagFmt(diag, "unsupported image MIME type '{s}' (supported: image/png, image/jpeg)", .{mime});
        return error.UnsupportedImageFormat;
    };

    var is_base64 = false;
    while (semi_it.next()) |param| {
        if (asciiEqlIgnoreCase(std.mem.trim(u8, param, " \t"), "base64")) {
            is_base64 = true;
        }
    }
    if (!is_base64) {
        setDiag(diag, "image data URI must specify ';base64,' encoding");
        return error.UnsupportedImageFormat;
    }

    // Count non-whitespace base64 characters and enforce MAX_ENCODED_IMAGE_BYTES before allocating.
    var b64_len: usize = 0;
    var has_ws = false;
    for (payload) |c| {
        switch (c) {
            ' ', '\t', '\r', '\n' => has_ws = true,
            else => b64_len += 1,
        }
    }
    if (b64_len == 0 or (b64_len % 4) != 0) {
        setDiag(diag, "invalid base64 image payload length");
        return error.InvalidImageData;
    }
    const max_possible_decoded = (b64_len / 4) * 3;
    if (max_possible_decoded > MAX_ENCODED_IMAGE_BYTES + 2) {
        setDiagFmt(diag, "base64 image payload exceeds {d} byte limit", .{MAX_ENCODED_IMAGE_BYTES});
        return error.ImageTooLarge;
    }

    var stripped_owned: ?[]u8 = null;
    defer if (stripped_owned) |s| allocator.free(s);
    const clean_b64: []const u8 = if (has_ws) blk: {
        const buf = try allocator.alloc(u8, b64_len);
        stripped_owned = buf;
        var out_i: usize = 0;
        for (payload) |c| {
            switch (c) {
                ' ', '\t', '\r', '\n' => {},
                else => {
                    buf[out_i] = c;
                    out_i += 1;
                },
            }
        }
        break :blk buf;
    } else payload;

    const decoded_len = std.base64.standard.Decoder.calcSizeForSlice(clean_b64) catch {
        setDiag(diag, "invalid base64 encoding in image data URI");
        return error.InvalidImageData;
    };
    if (decoded_len == 0) {
        setDiag(diag, "empty image payload");
        return error.InvalidImageData;
    }
    if (decoded_len > MAX_ENCODED_IMAGE_BYTES) {
        setDiagFmt(diag, "decoded image payload ({d} bytes) exceeds {d} byte limit", .{ decoded_len, MAX_ENCODED_IMAGE_BYTES });
        return error.ImageTooLarge;
    }

    const encoded = try allocator.alloc(u8, decoded_len);
    defer allocator.free(encoded);
    std.base64.standard.Decoder.decode(encoded, clean_b64) catch {
        setDiag(diag, "invalid base64 encoding in image data URI");
        return error.InvalidImageData;
    };

    return switch (expected_fmt) {
        .png => decodePngWithOptionsAlloc(allocator, encoded, opts, diag),
        .jpeg => decodeJpegWithOptionsAlloc(allocator, encoded, opts, diag),
    };
}

// ── Pure-Zig PNG Decoder ────────────────────────────────────────────────────

const PNG_SIG = [_]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };

fn paethPredictor(a: u8, b: u8, c: u8) u8 {
    const ia: i32 = a;
    const ib: i32 = b;
    const ic: i32 = c;
    const p = ia + ib - ic;
    const pa: u32 = @abs(p - ia);
    const pb: u32 = @abs(p - ib);
    const pc: u32 = @abs(p - ic);
    if (pa <= pb and pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

fn unfilterPngRow(filter_type: u8, curr: []u8, prev: []const u8, bpp: usize) bool {
    switch (filter_type) {
        0 => return true,
        1 => {
            for (bpp..curr.len) |i| {
                curr[i] +%= curr[i - bpp];
            }
            return true;
        },
        2 => {
            for (0..curr.len) |i| {
                curr[i] +%= prev[i];
            }
            return true;
        },
        3 => {
            for (0..curr.len) |i| {
                const left: u16 = if (i >= bpp) curr[i - bpp] else 0;
                const up: u16 = prev[i];
                curr[i] +%= @intCast((left + up) >> 1);
            }
            return true;
        },
        4 => {
            for (0..curr.len) |i| {
                const left: u8 = if (i >= bpp) curr[i - bpp] else 0;
                const up: u8 = prev[i];
                const up_left: u8 = if (i >= bpp) prev[i - bpp] else 0;
                curr[i] +%= paethPredictor(left, up, up_left);
            }
            return true;
        },
        else => return false,
    }
}

fn pngRowToRgb(
    row: []const u8,
    rgb_row: []u8,
    width: u32,
    bit_depth: u8,
    color_type: u8,
    palette: ?[]const u8,
) bool {
    const w: usize = width;
    switch (color_type) {
        0 => { // Grayscale (1, 2, 4, 8; 16-bit refused at IHDR to avoid Pillow I;16 mismatch)
            switch (bit_depth) {
                8 => {
                    for (0..w) |x| {
                        const v = row[x];
                        rgb_row[x * 3] = v;
                        rgb_row[x * 3 + 1] = v;
                        rgb_row[x * 3 + 2] = v;
                    }
                },
                1, 2, 4 => {
                    const max_v: u16 = (@as(u16, 1) << @intCast(bit_depth)) - 1;
                    const pixels_per_byte: usize = @as(usize, 8) / bit_depth;
                    for (0..w) |x| {
                        const byte_idx = x / pixels_per_byte;
                        const sub = x % pixels_per_byte;
                        const shift: u3 = @intCast(8 - (sub + 1) * bit_depth);
                        const sample: u16 = (row[byte_idx] >> shift) & @as(u8, @intCast(max_v));
                        const v: u8 = @intCast((sample * 255) / max_v);
                        rgb_row[x * 3] = v;
                        rgb_row[x * 3 + 1] = v;
                        rgb_row[x * 3 + 2] = v;
                    }
                },
                else => return false,
            }
            return true;
        },
        2 => { // RGB (8, 16)
            if (bit_depth == 8) {
                @memcpy(rgb_row[0 .. w * 3], row[0 .. w * 3]);
            } else if (bit_depth == 16) {
                for (0..w) |x| {
                    rgb_row[x * 3] = row[x * 6];
                    rgb_row[x * 3 + 1] = row[x * 6 + 2];
                    rgb_row[x * 3 + 2] = row[x * 6 + 4];
                }
            } else return false;
            return true;
        },
        3 => { // Indexed PLTE (1, 2, 4, 8)
            const pal = palette orelse return false;
            const entries = pal.len / 3;
            const mask: u8 = @intCast((@as(u16, 1) << @intCast(bit_depth)) - 1);
            const pixels_per_byte: usize = @as(usize, 8) / bit_depth;
            for (0..w) |x| {
                const idx: usize = if (bit_depth == 8)
                    row[x]
                else blk: {
                    const byte_idx = x / pixels_per_byte;
                    const sub = x % pixels_per_byte;
                    const shift: u3 = @intCast(8 - (sub + 1) * bit_depth);
                    break :blk (row[byte_idx] >> shift) & mask;
                };
                if (idx >= entries) return false;
                rgb_row[x * 3] = pal[idx * 3];
                rgb_row[x * 3 + 1] = pal[idx * 3 + 1];
                rgb_row[x * 3 + 2] = pal[idx * 3 + 2];
            }
            return true;
        },
        4 => { // Grayscale + Alpha (8; 16-bit refused at IHDR) — drop alpha to match Pillow convert("RGB")
            if (bit_depth == 8) {
                for (0..w) |x| {
                    const v = row[x * 2];
                    rgb_row[x * 3] = v;
                    rgb_row[x * 3 + 1] = v;
                    rgb_row[x * 3 + 2] = v;
                }
            } else return false;
            return true;
        },
        6 => { // RGBA (8, 16) — drop alpha to match Pillow convert("RGB")
            if (bit_depth == 8) {
                for (0..w) |x| {
                    rgb_row[x * 3] = row[x * 4];
                    rgb_row[x * 3 + 1] = row[x * 4 + 1];
                    rgb_row[x * 3 + 2] = row[x * 4 + 2];
                }
            } else if (bit_depth == 16) {
                for (0..w) |x| {
                    rgb_row[x * 3] = row[x * 8];
                    rgb_row[x * 3 + 1] = row[x * 8 + 2];
                    rgb_row[x * 3 + 2] = row[x * 8 + 4];
                }
            } else return false;
            return true;
        },
        else => return false,
    }
}

pub fn decodePngAlloc(
    allocator: Allocator,
    bytes: []const u8,
    diag: ?*Diagnostic,
) MediaError!DecodedImage {
    return decodePngWithOptionsAlloc(allocator, bytes, .{}, diag);
}

pub fn decodePngWithOptionsAlloc(
    allocator: Allocator,
    bytes: []const u8,
    opts: DecodeOptions,
    diag: ?*Diagnostic,
) MediaError!DecodedImage {
    if (bytes.len < PNG_SIG.len or !std.mem.eql(u8, bytes[0..PNG_SIG.len], &PNG_SIG)) {
        setDiag(diag, "invalid PNG signature");
        return error.InvalidImageData;
    }

    var pos: usize = PNG_SIG.len;
    var seen_ihdr = false;
    var seen_iend = false;
    var width: u32 = 0;
    var height: u32 = 0;
    var bit_depth: u8 = 0;
    var color_type: u8 = 0;
    var palette: ?[]const u8 = null;

    var idat_buf: std.ArrayList(u8) = .empty;
    defer idat_buf.deinit(allocator);

    while (pos < bytes.len) {
        if (bytes.len - pos < 12) {
            setDiag(diag, "truncated PNG chunk header");
            return error.InvalidImageData;
        }
        const chunk_len: usize = std.mem.readInt(u32, bytes[pos..][0..4], .big);
        const chunk_type = bytes[pos + 4 ..][0..4];
        if (chunk_len > bytes.len - pos - 12) {
            setDiag(diag, "truncated PNG chunk payload");
            return error.InvalidImageData;
        }
        const chunk_data = bytes[pos + 8 .. pos + 8 + chunk_len];
        const stored_crc = std.mem.readInt(u32, bytes[pos + 8 + chunk_len ..][0..4], .big);
        pos += 12 + chunk_len;

        var crc = std.hash.Crc32.init();
        crc.update(chunk_type);
        crc.update(chunk_data);
        if (crc.final() != stored_crc) {
            setDiag(diag, "corrupt PNG chunk CRC");
            return error.InvalidImageData;
        }

        if (!seen_ihdr) {
            if (!std.mem.eql(u8, chunk_type, "IHDR") or chunk_len != 13) {
                setDiag(diag, "PNG must begin with a valid 13-byte IHDR chunk");
                return error.InvalidImageData;
            }
            width = std.mem.readInt(u32, chunk_data[0..4], .big);
            height = std.mem.readInt(u32, chunk_data[4..8], .big);
            bit_depth = chunk_data[8];
            color_type = chunk_data[9];
            const compression = chunk_data[10];
            const filter_method = chunk_data[11];
            const interlace = chunk_data[12];

            // Validate dimensions and limits before scanning or allocating IDAT/RGB buffers.
            if (width == 0 or height == 0) {
                setDiag(diag, "image dimensions must be >= 1x1");
                return error.InvalidImageData;
            }
            if (width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM) {
                setDiagFmt(diag, "image dimensions {d}x{d} exceed maximum {d}x{d}", .{ width, height, MAX_IMAGE_DIM, MAX_IMAGE_DIM });
                return error.ImageTooLarge;
            }
            const pixels: u64 = @as(u64, width) * @as(u64, height);
            if (pixels > MAX_IMAGE_PIXELS or pixels > opts.max_remaining_pixels) {
                setDiagFmt(diag, "image pixel count {d} exceeds maximum", .{pixels});
                return error.ImageTooLarge;
            }
            if (compression != 0 or filter_method != 0) {
                setDiag(diag, "unsupported PNG compression or filter method");
                return error.InvalidImageData;
            }
            if (interlace != 0) {
                setDiag(diag, "interlaced PNG images are not supported");
                return error.UnsupportedImageFormat;
            }
            if ((color_type == 0 or color_type == 4) and bit_depth == 16) {
                setDiag(diag, "16-bit grayscale PNG is not supported; convert to 8-bit PNG");
                return error.UnsupportedImageFormat;
            }
            const valid_combo = switch (color_type) {
                0 => bit_depth == 1 or bit_depth == 2 or bit_depth == 4 or bit_depth == 8,
                2, 6 => bit_depth == 8 or bit_depth == 16,
                3 => bit_depth == 1 or bit_depth == 2 or bit_depth == 4 or bit_depth == 8,
                4 => bit_depth == 8,
                else => false,
            };
            if (!valid_combo) {
                setDiag(diag, "invalid PNG color_type / bit_depth combination");
                return error.InvalidImageData;
            }
            seen_ihdr = true;
            continue;
        }

        if (std.mem.eql(u8, chunk_type, "PLTE")) {
            if (chunk_len == 0 or (chunk_len % 3) != 0 or chunk_len > 768) {
                setDiag(diag, "invalid PNG PLTE chunk length");
                return error.InvalidImageData;
            }
            palette = chunk_data;
        } else if (std.mem.eql(u8, chunk_type, "IDAT")) {
            if (idat_buf.items.len + chunk_len > MAX_ENCODED_IMAGE_BYTES) {
                setDiag(diag, "PNG IDAT payload exceeds size limit");
                return error.ImageTooLarge;
            }
            try idat_buf.appendSlice(allocator, chunk_data);
        } else if (std.mem.eql(u8, chunk_type, "IEND")) {
            if (chunk_len != 0) {
                setDiag(diag, "PNG IEND chunk must be empty");
                return error.InvalidImageData;
            }
            seen_iend = true;
            break;
        }
    }

    if (!seen_ihdr or !seen_iend or idat_buf.items.len == 0) {
        setDiag(diag, "incomplete PNG stream (missing IHDR, IDAT, or IEND)");
        return error.InvalidImageData;
    }
    if (color_type == 3 and palette == null) {
        setDiag(diag, "indexed PNG missing required PLTE chunk");
        return error.InvalidImageData;
    }

    const rgb_len = try validateAndReservePixels(width, height, opts, diag);
    errdefer if (opts.budget) |b| b.release(rgb_len);

    const channels: usize = switch (color_type) {
        0, 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        else => unreachable,
    };
    const bits_per_pixel: usize = channels * bit_depth;
    const row_bytes: usize = (@as(usize, width) * bits_per_pixel + 7) / 8;
    const filter_bpp: usize = @max(@as(usize, 1), bits_per_pixel / 8);

    const window_buf = try allocator.alloc(u8, std.compress.flate.max_window_len);
    defer allocator.free(window_buf);
    var prev_row = try allocator.alloc(u8, row_bytes);
    defer allocator.free(prev_row);
    @memset(prev_row, 0);
    var curr_row = try allocator.alloc(u8, row_bytes);
    defer allocator.free(curr_row);

    const rgb = try allocator.alloc(u8, rgb_len);
    errdefer allocator.free(rgb);

    var in_reader = std.Io.Reader.fixed(idat_buf.items);
    var decomp = std.compress.flate.Decompress.init(&in_reader, .zlib, window_buf);

    const row_rgb_stride: usize = @as(usize, width) * 3;
    for (0..height) |y| {
        const filter_type = decomp.reader.takeByte() catch {
            setDiag(diag, "corrupt or truncated PNG zlib stream");
            return error.InvalidImageData;
        };
        decomp.reader.readSliceAll(curr_row) catch {
            setDiag(diag, "corrupt or truncated PNG scanline data");
            return error.InvalidImageData;
        };
        if (!unfilterPngRow(filter_type, curr_row, prev_row, filter_bpp)) {
            setDiag(diag, "invalid PNG scanline filter type");
            return error.InvalidImageData;
        }
        const dst_row = rgb[y * row_rgb_stride .. (y + 1) * row_rgb_stride];
        if (!pngRowToRgb(curr_row, dst_row, width, bit_depth, color_type, palette)) {
            setDiag(diag, "invalid PNG pixel data or palette index");
            return error.InvalidImageData;
        }
        std.mem.swap([]u8, &prev_row, &curr_row);
    }

    // Verify exact EOF + zlib Adler-32 trailer (catches decompression bombs & checksum mismatches).
    if (decomp.reader.takeByte()) |_| {
        setDiag(diag, "PNG zlib stream contains unexpected trailing uncompressed bytes");
        return error.InvalidImageData;
    } else |err| switch (err) {
        error.EndOfStream => {},
        error.ReadFailed => {
            setDiag(diag, "PNG zlib checksum or trailer verification failed");
            return error.InvalidImageData;
        },
    }

    const digest = computeImageSha256(width, height, rgb);
    return .{
        .width = width,
        .height = height,
        .rgb = rgb,
        .sha256 = digest,
        .hash64 = sha256ToU64(digest),
        .budget = opts.budget,
        .reserved_bytes = if (opts.budget != null) rgb_len else 0,
    };
}

// ── Pure-Zig Baseline / Extended Sequential JPEG Decoder ────────────────────

const JPEG_ZIGZAG = [64]u8{
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

const HuffTable = struct {
    valid: bool = false,
    min_code: [17]i32 = @splat(0),
    max_code: [17]i32 = @splat(-1),
    val_ptr: [17]u16 = @splat(0),
    vals: [256]u8 = @splat(0),
    num_vals: u16 = 0,

    fn build(bits: *const [16]u8, values: []const u8) ?HuffTable {
        var tbl: HuffTable = .{};
        if (values.len > 256) return null;
        if (values.len > 0) @memcpy(tbl.vals[0..values.len], values);
        tbl.num_vals = @intCast(values.len);

        var code: i32 = 0;
        var val_idx: u16 = 0;
        for (1..17) |len| {
            const count = bits[len - 1];
            if (count > 0) {
                tbl.val_ptr[len] = val_idx;
                tbl.min_code[len] = code;
                code += count;
                tbl.max_code[len] = code - 1;
                val_idx += count;
                if (code > (@as(i32, 1) << @intCast(len))) return null;
            } else {
                tbl.max_code[len] = -1;
            }
            code <<= 1;
        }
        if (val_idx != values.len) return null;
        tbl.valid = true;
        return tbl;
    }
};

const JpegBitReader = struct {
    data: []const u8,
    pos: usize,
    bit_buf: u32 = 0,
    bit_count: u6 = 0,

    fn readBit(self: *JpegBitReader) ?u1 {
        if (self.bit_count == 0) {
            if (self.pos >= self.data.len) return null;
            const b = self.data[self.pos];
            self.pos += 1;
            if (b == 0xFF) {
                if (self.pos >= self.data.len) return null;
                const next = self.data[self.pos];
                if (next == 0x00) {
                    self.pos += 1;
                } else {
                    // Hit unexpected marker inside entropy stream.
                    return null;
                }
            }
            self.bit_buf = b;
            self.bit_count = 8;
        }
        self.bit_count -= 1;
        return @intCast((self.bit_buf >> @intCast(self.bit_count)) & 1);
    }

    fn readBits(self: *JpegBitReader, n: u5) ?u16 {
        var acc: u16 = 0;
        for (0..n) |_| {
            const bit = self.readBit() orelse return null;
            acc = (acc << 1) | bit;
        }
        return acc;
    }

    fn decodeHuff(self: *JpegBitReader, tbl: *const HuffTable) ?u8 {
        var code: i32 = 0;
        for (1..17) |len| {
            const bit = self.readBit() orelse return null;
            code = (code << 1) | bit;
            if (code <= tbl.max_code[len]) {
                const idx: usize = @intCast(@as(i32, tbl.val_ptr[len]) + (code - tbl.min_code[len]));
                if (idx >= tbl.num_vals) return null;
                return tbl.vals[idx];
            }
        }
        return null;
    }

    fn consumeRestartMarker(self: *JpegBitReader, expected_rst: u3) bool {
        self.bit_buf = 0;
        self.bit_count = 0;
        while (self.pos < self.data.len and self.data[self.pos] == 0xFF) {
            self.pos += 1;
            if (self.pos < self.data.len and self.data[self.pos] != 0xFF) {
                const m = self.data[self.pos];
                self.pos += 1;
                return m == @as(u8, 0xD0) + expected_rst;
            }
        }
        return false;
    }
};

fn jpegExtend(v: u16, nbits: u5) i32 {
    if (nbits == 0) return 0;
    const half: u16 = @as(u16, 1) << @intCast(nbits - 1);
    if (v < half) {
        return @as(i32, v) - (@as(i32, 1) << @intCast(nbits)) + 1;
    }
    return @as(i32, v);
}

const IDCT_COS = blk: {
    @setEvalBranchQuota(10_000);
    var m: [8][8]f32 = undefined;
    for (0..8) |u| {
        const cu: f64 = if (u == 0) 1.0 / @sqrt(2.0) else 1.0;
        for (0..8) |x| {
            const angle = (@as(f64, @floatFromInt(2 * x + 1)) * @as(f64, @floatFromInt(u)) * std.math.pi) / 16.0;
            m[u][x] = @floatCast(0.5 * cu * @cos(angle));
        }
    }
    break :blk m;
};

fn idct8x8(coeffs: *const [64]i32, out: *[64]u8) void {
    var tmp: [64]f32 = undefined;
    // 1D IDCT on rows
    for (0..8) |y| {
        const row_off = y * 8;
        for (0..8) |x| {
            var sum: f32 = 0.0;
            for (0..8) |u| {
                sum += @as(f32, @floatFromInt(coeffs[row_off + u])) * IDCT_COS[u][x];
            }
            tmp[row_off + x] = sum;
        }
    }
    // 1D IDCT on columns + level shift (+128) + clamp
    for (0..8) |x| {
        for (0..8) |y| {
            var sum: f32 = 0.0;
            for (0..8) |v| {
                sum += tmp[v * 8 + x] * IDCT_COS[v][y];
            }
            const shifted = @round(sum + 128.0);
            const clamped = std.math.clamp(shifted, 0.0, 255.0);
            out[y * 8 + x] = @intFromFloat(clamped);
        }
    }
}

fn clampByte(v: f32) u8 {
    return @intFromFloat(std.math.clamp(@round(v), 0.0, 255.0));
}

const JpegComponent = struct {
    id: u8 = 0,
    h_samp: u8 = 1,
    v_samp: u8 = 1,
    q_id: u8 = 0,
    dc_id: u8 = 0,
    ac_id: u8 = 0,
    dc_pred: i32 = 0,
};

fn decodeJpegBlock(
    br: *JpegBitReader,
    dc_tbl: *const HuffTable,
    ac_tbl: *const HuffTable,
    qtable: *const [64]u16,
    dc_pred: *i32,
    out_pixels: *[64]u8,
) bool {
    var block: [64]i32 = @splat(0);

    // DC coefficient (overflow-safe: bound |dc_pred| <= 32768 and check i64 product).
    const dc_len = br.decodeHuff(dc_tbl) orelse return false;
    if (dc_len > 11) return false;
    const dc_diff: i32 = if (dc_len > 0) blk: {
        const raw = br.readBits(@intCast(dc_len)) orelse return false;
        break :blk jpegExtend(raw, @intCast(dc_len));
    } else 0;
    const next_dc: i64 = @as(i64, dc_pred.*) + @as(i64, dc_diff);
    if (next_dc < -32768 or next_dc > 32768) return false;
    dc_pred.* = @intCast(next_dc);
    const dc_prod: i64 = next_dc * @as(i64, qtable[0]);
    if (dc_prod < std.math.minInt(i32) or dc_prod > std.math.maxInt(i32)) return false;
    block[0] = @intCast(dc_prod);

    // AC coefficients
    var k: usize = 1;
    while (k < 64) {
        const rs = br.decodeHuff(ac_tbl) orelse return false;
        if (rs == 0x00) break; // EOB
        if (rs == 0xF0) { // ZRL (16 zeros)
            k += 16;
            if (k > 64) return false;
            continue;
        }
        const run: usize = rs >> 4;
        const size: u5 = @intCast(rs & 0x0F);
        if (size == 0 or size > 10) return false;
        k += run;
        if (k >= 64) return false;
        const raw = br.readBits(size) orelse return false;
        const val = jpegExtend(raw, size);
        const ac_prod: i64 = @as(i64, val) * @as(i64, qtable[k]);
        if (ac_prod < std.math.minInt(i32) or ac_prod > std.math.maxInt(i32)) return false;
        block[JPEG_ZIGZAG[k]] = @intCast(ac_prod);
        k += 1;
    }

    idct8x8(&block, out_pixels);
    return true;
}

pub fn decodeJpegAlloc(
    allocator: Allocator,
    bytes: []const u8,
    diag: ?*Diagnostic,
) MediaError!DecodedImage {
    return decodeJpegWithOptionsAlloc(allocator, bytes, .{}, diag);
}

pub fn decodeJpegWithOptionsAlloc(
    allocator: Allocator,
    bytes: []const u8,
    opts: DecodeOptions,
    diag: ?*Diagnostic,
) MediaError!DecodedImage {
    if (bytes.len < 4 or bytes[0] != 0xFF or bytes[1] != 0xD8) {
        setDiag(diag, "invalid JPEG SOI marker");
        return error.InvalidImageData;
    }

    var quant_tables: [4][64]u16 = @splat(@splat(0));
    var quant_valid: [4]bool = @splat(false);
    var dc_huff: [4]HuffTable = @splat(.{});
    var ac_huff: [4]HuffTable = @splat(.{});
    var restart_interval: u16 = 0;
    var adobe_transform: ?u8 = null;

    var seen_sof = false;
    var width: u32 = 0;
    var height: u32 = 0;
    var num_comp: usize = 0;
    var comps: [3]JpegComponent = @splat(.{});
    var max_h: u8 = 1;
    var max_v: u8 = 1;

    var pos: usize = 2;
    while (pos < bytes.len) {
        // Find next marker (skip 0xFF padding).
        if (bytes[pos] != 0xFF) {
            setDiag(diag, "corrupt JPEG marker stream");
            return error.InvalidImageData;
        }
        while (pos < bytes.len and bytes[pos] == 0xFF) : (pos += 1) {}
        if (pos >= bytes.len) {
            setDiag(diag, "truncated JPEG marker");
            return error.InvalidImageData;
        }
        const marker = bytes[pos];
        pos += 1;

        if (marker == 0xD9) {
            setDiag(diag, "JPEG ended before SOS scan data");
            return error.InvalidImageData;
        }
        if (marker == 0x01 or (marker >= 0xD0 and marker <= 0xD7)) {
            continue;
        }
        if (bytes.len - pos < 2) {
            setDiag(diag, "truncated JPEG segment length");
            return error.InvalidImageData;
        }
        const seg_len: usize = std.mem.readInt(u16, bytes[pos..][0..2], .big);
        if (seg_len < 2 or seg_len > bytes.len - pos) {
            setDiag(diag, "invalid JPEG segment length");
            return error.InvalidImageData;
        }
        const seg = bytes[pos + 2 .. pos + seg_len];
        pos += seg_len;

        switch (marker) {
            0xDB => { // DQT
                var i: usize = 0;
                while (i < seg.len) {
                    const pq_tq = seg[i];
                    i += 1;
                    const pq = pq_tq >> 4;
                    const tq = pq_tq & 0x0F;
                    if (tq >= 4 or (pq != 0 and pq != 1)) {
                        setDiag(diag, "invalid JPEG DQT header");
                        return error.InvalidImageData;
                    }
                    const need: usize = if (pq == 0) 64 else 128;
                    if (seg.len - i < need) {
                        setDiag(diag, "truncated JPEG DQT table");
                        return error.InvalidImageData;
                    }
                    for (0..64) |k| {
                        const qv: u16 = if (pq == 0)
                            seg[i + k]
                        else
                            std.mem.readInt(u16, seg[i + k * 2 ..][0..2], .big);
                        if (qv == 0) {
                            setDiag(diag, "zero quantization step in JPEG DQT");
                            return error.InvalidImageData;
                        }
                        quant_tables[tq][k] = qv;
                    }
                    quant_valid[tq] = true;
                    i += need;
                }
            },
            0xC4 => { // DHT
                var i: usize = 0;
                while (i < seg.len) {
                    if (seg.len - i < 17) {
                        setDiag(diag, "truncated JPEG DHT header");
                        return error.InvalidImageData;
                    }
                    const tc_th = seg[i];
                    const tc = tc_th >> 4;
                    const th = tc_th & 0x0F;
                    if (tc > 1 or th >= 4) {
                        setDiag(diag, "invalid JPEG DHT class or id");
                        return error.InvalidImageData;
                    }
                    const bits_ptr: *const [16]u8 = seg[i + 1 ..][0..16];
                    var total: usize = 0;
                    for (bits_ptr) |b| total += b;
                    if (total > 256 or seg.len - i < 17 + total) {
                        setDiag(diag, "truncated or oversized JPEG DHT values");
                        return error.InvalidImageData;
                    }
                    const vals = seg[i + 17 .. i + 17 + total];
                    const built = HuffTable.build(bits_ptr, vals) orelse {
                        setDiag(diag, "invalid JPEG Huffman code lengths");
                        return error.InvalidImageData;
                    };
                    if (tc == 0) dc_huff[th] = built else ac_huff[th] = built;
                    i += 17 + total;
                }
            },
            0xDD => { // DRI
                if (seg.len != 2) {
                    setDiag(diag, "invalid JPEG DRI segment length");
                    return error.InvalidImageData;
                }
                restart_interval = std.mem.readInt(u16, seg[0..2], .big);
            },
            0xEE => { // APP14 Adobe
                if (seg.len >= 12 and std.mem.eql(u8, seg[0..5], "Adobe")) {
                    adobe_transform = seg[11];
                }
            },
            0xC0, 0xC1 => { // SOF0 baseline, SOF1 extended sequential
                if (seen_sof or seg.len < 6) {
                    setDiag(diag, "duplicate or truncated JPEG SOF header");
                    return error.InvalidImageData;
                }
                if (seg[0] != 8) {
                    setDiag(diag, "only 8-bit JPEG precision is supported");
                    return error.UnsupportedImageFormat;
                }
                height = std.mem.readInt(u16, seg[1..3], .big);
                width = std.mem.readInt(u16, seg[3..5], .big);
                if (width == 0 or height == 0) {
                    setDiag(diag, "image dimensions must be >= 1x1");
                    return error.InvalidImageData;
                }
                if (width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM) {
                    setDiagFmt(diag, "image dimensions {d}x{d} exceed maximum {d}x{d}", .{ width, height, MAX_IMAGE_DIM, MAX_IMAGE_DIM });
                    return error.ImageTooLarge;
                }
                const pixels: u64 = @as(u64, width) * @as(u64, height);
                if (pixels > MAX_IMAGE_PIXELS or pixels > opts.max_remaining_pixels) {
                    setDiagFmt(diag, "image pixel count {d} exceeds maximum", .{pixels});
                    return error.ImageTooLarge;
                }
                num_comp = seg[5];
                if ((num_comp != 1 and num_comp != 3) or seg.len != 6 + num_comp * 3) {
                    setDiag(diag, "only 1-channel grayscale or 3-channel RGB/YCbCr JPEG is supported");
                    return error.UnsupportedImageFormat;
                }
                max_h = 1;
                max_v = 1;
                for (0..num_comp) |ci| {
                    const base = 6 + ci * 3;
                    const cid = seg[base];
                    const hv = seg[base + 1];
                    const h = hv >> 4;
                    const v = hv & 0x0F;
                    const qid = seg[base + 2];
                    if (h == 0 or h > 2 or v == 0 or v > 2 or qid >= 4) {
                        setDiag(diag, "unsupported JPEG component sampling factors or quant id");
                        return error.UnsupportedImageFormat;
                    }
                    for (0..ci) |prev_ci| {
                        if (comps[prev_ci].id == cid) {
                            setDiag(diag, "duplicate JPEG component id");
                            return error.InvalidImageData;
                        }
                    }
                    // ITU-T T.81 Annex A.2.2: a single-component scan is non-interleaved;
                    // each MCU is strictly one 8x8 block in raster order regardless of SOF H/V.
                    const eff_h: u8 = if (num_comp == 1) 1 else h;
                    const eff_v: u8 = if (num_comp == 1) 1 else v;
                    comps[ci] = .{ .id = cid, .h_samp = eff_h, .v_samp = eff_v, .q_id = qid };
                    if (eff_h > max_h) max_h = eff_h;
                    if (eff_v > max_v) max_v = eff_v;
                }
                seen_sof = true;
            },
            0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF => {
                setDiag(diag, "progressive, lossless, or arithmetic-coded JPEG is not supported; use baseline JPEG or PNG");
                return error.UnsupportedImageFormat;
            },
            0xDA => { // SOS
                if (!seen_sof or seg.len < 4) {
                    setDiag(diag, "JPEG SOS appeared before SOF");
                    return error.InvalidImageData;
                }
                const ns: usize = seg[0];
                if (ns != num_comp or seg.len != 1 + ns * 2 + 3) {
                    setDiag(diag, "non-interleaved JPEG scans are not supported");
                    return error.UnsupportedImageFormat;
                }
                var comp_order: [3]usize = undefined;
                var comp_seen: [3]bool = @splat(false);
                for (0..ns) |si| {
                    const cs = seg[1 + si * 2];
                    const td_ta = seg[2 + si * 2];
                    const td = td_ta >> 4;
                    const ta = td_ta & 0x0F;
                    if (td >= 4 or ta >= 4) {
                        setDiag(diag, "invalid JPEG SOS Huffman table selector");
                        return error.InvalidImageData;
                    }
                    var found: ?usize = null;
                    for (0..num_comp) |ci| {
                        if (comps[ci].id == cs) {
                            found = ci;
                            break;
                        }
                    }
                    const ci = found orelse {
                        setDiag(diag, "JPEG SOS references unknown component id");
                        return error.InvalidImageData;
                    };
                    if (comp_seen[ci]) {
                        setDiag(diag, "duplicate JPEG component selector in SOS");
                        return error.InvalidImageData;
                    }
                    comp_seen[ci] = true;
                    comps[ci].dc_id = td;
                    comps[ci].ac_id = ta;
                    comp_order[si] = ci;
                }
                const ss = seg[1 + ns * 2];
                const se = seg[2 + ns * 2];
                const ah_al = seg[3 + ns * 2];
                if (ss != 0 or se != 63 or ah_al != 0) {
                    setDiag(diag, "progressive JPEG spectral selection is not supported");
                    return error.UnsupportedImageFormat;
                }
                for (0..num_comp) |ci| {
                    if (!quant_valid[comps[ci].q_id] or
                        !dc_huff[comps[ci].dc_id].valid or
                        !ac_huff[comps[ci].ac_id].valid)
                    {
                        setDiag(diag, "JPEG missing required quantization or Huffman table");
                        return error.InvalidImageData;
                    }
                }

                const rgb_len = try validateAndReservePixels(width, height, opts, diag);
                errdefer if (opts.budget) |b| b.release(rgb_len);

                const rgb = try allocator.alloc(u8, rgb_len);
                errdefer allocator.free(rgb);

                const mcu_w: usize = @as(usize, max_h) * 8;
                const mcu_h: usize = @as(usize, max_v) * 8;
                const mcu_cols: usize = (@as(usize, width) + mcu_w - 1) / mcu_w;
                const mcu_rows: usize = (@as(usize, height) + mcu_h - 1) / mcu_h;

                const is_rgb = (num_comp == 3) and ((adobe_transform != null and adobe_transform.? == 0) or
                    (comps[0].id == 'R' and comps[1].id == 'G' and comps[2].id == 'B'));

                var br: JpegBitReader = .{ .data = bytes, .pos = pos };
                var mcu_idx: usize = 0;
                var rst_expected: u3 = 0;

                // Per-MCU decoded blocks: up to 3 components x 4 blocks (2x2 max sampling) x 64 pixels.
                var mcu_blocks: [3][4][64]u8 = @splat(@splat(@splat(0)));

                for (0..mcu_rows) |my| {
                    for (0..mcu_cols) |mx| {
                        if (restart_interval > 0 and mcu_idx > 0 and (mcu_idx % restart_interval) == 0) {
                            if (!br.consumeRestartMarker(rst_expected)) {
                                setDiag(diag, "missing or out-of-order JPEG restart marker");
                                return error.InvalidImageData;
                            }
                            rst_expected +%= 1;
                            for (0..num_comp) |ci| comps[ci].dc_pred = 0;
                        }

                        for (0..ns) |si| {
                            const ci = comp_order[si];
                            const c = &comps[ci];
                            const nblocks: usize = @as(usize, c.h_samp) * @as(usize, c.v_samp);
                            for (0..nblocks) |bi| {
                                if (!decodeJpegBlock(
                                    &br,
                                    &dc_huff[c.dc_id],
                                    &ac_huff[c.ac_id],
                                    &quant_tables[c.q_id],
                                    &c.dc_pred,
                                    &mcu_blocks[ci][bi],
                                )) {
                                    setDiag(diag, "corrupt JPEG entropy-coded block");
                                    return error.InvalidImageData;
                                }
                            }
                        }

                        const base_y = my * mcu_h;
                        const base_x = mx * mcu_w;
                        const end_y = @min(base_y + mcu_h, @as(usize, height));
                        const end_x = @min(base_x + mcu_w, @as(usize, width));
                        for (base_y..end_y) |py| {
                            const dy = py - base_y;
                            const row_off = py * @as(usize, width) * 3;
                            for (base_x..end_x) |px| {
                                const dx = px - base_x;
                                if (num_comp == 1) {
                                    const bx = dx / 8;
                                    const by = dy / 8;
                                    const bi = by * comps[0].h_samp + bx;
                                    const v = mcu_blocks[0][bi][(dy % 8) * 8 + (dx % 8)];
                                    rgb[row_off + px * 3] = v;
                                    rgb[row_off + px * 3 + 1] = v;
                                    rgb[row_off + px * 3 + 2] = v;
                                } else {
                                    var samples: [3]u8 = undefined;
                                    for (0..3) |ci| {
                                        const c = comps[ci];
                                        const sx = (dx * c.h_samp) / max_h;
                                        const sy = (dy * c.v_samp) / max_v;
                                        const bi = (sy / 8) * c.h_samp + (sx / 8);
                                        samples[ci] = mcu_blocks[ci][bi][(sy % 8) * 8 + (sx % 8)];
                                    }
                                    if (is_rgb) {
                                        rgb[row_off + px * 3] = samples[0];
                                        rgb[row_off + px * 3 + 1] = samples[1];
                                        rgb[row_off + px * 3 + 2] = samples[2];
                                    } else {
                                        const y_f: f32 = @floatFromInt(samples[0]);
                                        const cb_f: f32 = @as(f32, @floatFromInt(samples[1])) - 128.0;
                                        const cr_f: f32 = @as(f32, @floatFromInt(samples[2])) - 128.0;
                                        rgb[row_off + px * 3] = clampByte(y_f + 1.402 * cr_f);
                                        rgb[row_off + px * 3 + 1] = clampByte(y_f - 0.344136 * cb_f - 0.714136 * cr_f);
                                        rgb[row_off + px * 3 + 2] = clampByte(y_f + 1.772 * cb_f);
                                    }
                                }
                            }
                        }
                        mcu_idx += 1;
                    }
                }

                const digest = computeImageSha256(width, height, rgb);
                return .{
                    .width = width,
                    .height = height,
                    .rgb = rgb,
                    .sha256 = digest,
                    .hash64 = sha256ToU64(digest),
                    .budget = opts.budget,
                    .reserved_bytes = if (opts.budget != null) rgb_len else 0,
                };
            },
            else => {
                // Skip APPn, COM, and benign metadata markers.
            },
        }
    }

    setDiag(diag, "JPEG stream missing SOS scan");
    return error.InvalidImageData;
}

// ── Prompt Placeholder Resolution & Expansion ───────────────────────────────

pub fn findImagePlaceholderToken(
    prompt_tokens: []const u32,
    expected_count: usize,
    ctx: *const anyopaque,
    token_to_id: *const fn (ctx: *const anyopaque, text: []const u8) ?u32,
) ExpandError!u32 {
    var saw_any_mismatch = false;
    for (IMAGE_PLACEHOLDER_CANDIDATES) |cand| {
        const id = token_to_id(ctx, cand) orelse continue;
        var count: usize = 0;
        for (prompt_tokens) |t| {
            if (t == id) count += 1;
        }
        if (count == expected_count) return id;
        if (count > 0) saw_any_mismatch = true;
    }
    return if (saw_any_mismatch) error.PlaceholderCountMismatch else error.MissingImagePlaceholder;
}

/// Expand each image placeholder token in `prompt_tokens` into `media_rows(media[i])`
/// consecutive copies of `placeholder_id` and fill `media[i].at` with the starting index
/// of each image's expanded token run.
pub fn expandImagePlaceholdersAlloc(
    allocator: Allocator,
    prompt_tokens: []const u32,
    placeholder_id: u32,
    media_items: []qe.Media,
    ctx: *const anyopaque,
    media_rows_fn: *const fn (ctx: *const anyopaque, m: *const qe.Media) u32,
) ExpandError![]u32 {
    const row_counts = try allocator.alloc(u32, media_items.len);
    defer allocator.free(row_counts);

    var extra_tokens: usize = 0;
    for (media_items, 0..) |*m, i| {
        m.at = 0;
        const rows = media_rows_fn(ctx, m);
        if (rows == 0) return error.InvalidMediaRows;
        row_counts[i] = rows;
        const add: usize = rows - 1;
        const next_extra = std.math.add(usize, extra_tokens, add) catch return error.PromptTooLong;
        extra_tokens = next_extra;
    }

    const total_len = std.math.add(usize, prompt_tokens.len, extra_tokens) catch return error.PromptTooLong;
    if (total_len > MAX_EXPANDED_PROMPT_TOKENS) return error.PromptTooLong;

    const expanded = try allocator.alloc(u32, total_len);
    errdefer allocator.free(expanded);

    var write_pos: usize = 0;
    var img_idx: usize = 0;
    for (prompt_tokens) |tok| {
        if (tok == placeholder_id) {
            if (img_idx >= media_items.len) return error.PlaceholderCountMismatch;
            media_items[img_idx].at = std.math.cast(u32, write_pos) orelse return error.PromptTooLong;
            const rows: usize = row_counts[img_idx];
            @memset(expanded[write_pos .. write_pos + rows], placeholder_id);
            write_pos += rows;
            img_idx += 1;
        } else {
            expanded[write_pos] = tok;
            write_pos += 1;
        }
    }
    if (img_idx != media_items.len or write_pos != total_len) {
        return error.PlaceholderCountMismatch;
    }
    return expanded;
}

// ── Error-Path (EP-1) & Unit Tests ──────────────────────────────────────────

// Valid 1x1 red PNG (RGB, 8-bit, filter None, valid CRC + Adler-32):
// base64 of 69-byte 1x1 #FF0000 PNG.
const TEST_1X1_RED_PNG_URI =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

// Valid 1x1 JPEG (baseline SOF0, 8-bit, 1-comp gray or 3-comp YCbCr):
// standard minimal 1x1 white baseline JPEG.
const TEST_1X1_WHITE_JPEG_URI =
    "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAEBAREA/8QAFAABAAAAAAAAAAAAAAAAAAAACf/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AVN//2Q==";

test "error-path: decodeDataUriImageAlloc, decodePngAlloc, decodeJpegAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            var d: Diagnostic = .{};
            var budget = MediaMemoryBudget.init(1024);
            var png_img = try decodeDataUriImageWithOptionsAlloc(a, TEST_1X1_RED_PNG_URI, .{ .budget = &budget }, &d);
            defer png_img.deinit(a);
            try std.testing.expectEqual(@as(u32, 1), png_img.width);
            try std.testing.expectEqual(@as(u32, 1), png_img.height);
            try std.testing.expectEqualSlices(u8, &.{ 255, 0, 0 }, png_img.rgb);
            try std.testing.expectEqual(@as(usize, 3), budget.currentUsed());

            var jpeg_img = try decodeDataUriImageWithOptionsAlloc(a, TEST_1X1_WHITE_JPEG_URI, .{ .budget = &budget }, &d);
            defer jpeg_img.deinit(a);
            try std.testing.expectEqual(@as(u32, 1), jpeg_img.width);
            try std.testing.expectEqual(@as(u32, 1), jpeg_img.height);
            try std.testing.expectEqual(@as(usize, 3), jpeg_img.rgb.len);
            try std.testing.expectEqual(@as(usize, 6), budget.currentUsed());

            // Cover convenience wrappers for EP-1 as well.
            var png2 = try decodeDataUriImageAlloc(a, TEST_1X1_RED_PNG_URI, &d);
            defer png2.deinit(a);
            const png_raw = try std.base64.standard.Decoder.calcSizeForSlice(TEST_1X1_RED_PNG_URI["data:image/png;base64,".len..]);
            const png_bytes = try a.alloc(u8, png_raw);
            defer a.free(png_bytes);
            try std.base64.standard.Decoder.decode(png_bytes, TEST_1X1_RED_PNG_URI["data:image/png;base64,".len..]);
            var png3 = try decodePngAlloc(a, png_bytes, &d);
            defer png3.deinit(a);

            const jpg_raw = try std.base64.standard.Decoder.calcSizeForSlice(TEST_1X1_WHITE_JPEG_URI["data:image/jpeg;base64,".len..]);
            const jpg_bytes = try a.alloc(u8, jpg_raw);
            defer a.free(jpg_bytes);
            try std.base64.standard.Decoder.decode(jpg_bytes, TEST_1X1_WHITE_JPEG_URI["data:image/jpeg;base64,".len..]);
            var jpg3 = try decodeJpegAlloc(a, jpg_bytes, &d);
            defer jpg3.deinit(a);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: expandImagePlaceholdersAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn rowsFn(_: *const anyopaque, m: *const qe.Media) u32 {
            return m.width * 2;
        }
        fn body(a: Allocator) !void {
            const prompt = [_]u32{ 10, 248056, 20, 248056, 30 };
            var media = [_]qe.Media{
                .{ .kind = .image, .at = 0, .width = 2, .height = 1, .data = .{}, .hash = 1 },
                .{ .kind = .image, .at = 0, .width = 3, .height = 1, .data = .{}, .hash = 2 },
            };
            var dummy: u8 = 0;
            const expanded = try expandImagePlaceholdersAlloc(a, &prompt, 248056, &media, &dummy, rowsFn);
            defer a.free(expanded);
            try std.testing.expectEqualSlices(u32, &.{ 10, 248056, 248056, 248056, 248056, 20, 248056, 248056, 248056, 248056, 248056, 248056, 30 }, expanded);
            try std.testing.expectEqual(@as(u32, 1), media[0].at);
            try std.testing.expectEqual(@as(u32, 6), media[1].at);
        }
    }.body, .{});
    try std.testing.expect(runs >= 1);
}

test "media: PNG color types, filters, 16-bit, grayscale, CRC, bombs, and SHA-256" {
    const gpa = std.testing.allocator;
    var d: Diagnostic = .{};

    // 1. 2x1 RGBA drops alpha directly (Pillow Image.convert("RGB") semantics).
    {
        var img = try decodeDataUriImageAlloc(
            gpa,
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGPgEpFj0DCyaQAAA8cBU87jtEUAAAAASUVORK5CYII=",
            &d,
        );
        defer img.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 2), img.width);
        try std.testing.expectEqual(@as(u32, 1), img.height);
        try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30, 40, 50, 60 }, img.rgb);
    }

    // 2. 2x1 Indexed PLTE.
    {
        var img = try decodeDataUriImageAlloc(
            gpa,
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAMAAADD/I+4AAAABlBMVEULFiEsN0IBDNx5AAAAC0lEQVR4nGNgZAAAAAUAAtFmM3gAAAAASUVORK5CYII=",
            &d,
        );
        defer img.deinit(gpa);
        try std.testing.expectEqualSlices(u8, &.{ 44, 55, 66, 11, 22, 33 }, img.rgb);
    }

    // 3. 2x4 RGB with Sub, Up, Average, and Paeth filters.
    {
        var img = try decodeDataUriImageAlloc(
            gpa,
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAAECAIAAAArjXluAAAAGklEQVR4nGPkEpEDAiZWMGDmFRIXEhJigfAAFZwBSdV7oKcAAAAASUVORK5CYII=",
            &d,
        );
        defer img.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 2), img.width);
        try std.testing.expectEqual(@as(u32, 4), img.height);
        try std.testing.expectEqualSlices(u8, &.{
            10, 20, 30, 40, 50, 60,
            15, 25, 35, 45, 55, 65,
            20, 30, 40, 50, 60, 70,
            25, 35, 45, 55, 65, 75,
        }, img.rgb);
    }

    // 4. 1x1 16-bit RGB -> high byte per channel.
    {
        var img = try decodeDataUriImageAlloc(
            gpa,
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAIAAADA54+dAAAAD0lEQVR4nGNYLXTW5H0YAApnAwQPM5ReAAAAAElFTkSuQmCC",
            &d,
        );
        defer img.deinit(gpa);
        try std.testing.expectEqualSlices(u8, &.{ 0xAB, 0xCD, 0xEF }, img.rgb);
    }

    // 5. 2x1 4-bit grayscale -> [0, 255].
    {
        var img = try decodeDataUriImageAlloc(
            gpa,
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAABBAAAAAAUuc1XAAAACklEQVR4nGPgBwAAEQAQqWxD4AAAAABJRU5ErkJggg==",
            &d,
        );
        defer img.deinit(gpa);
        try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 255, 255, 255 }, img.rgb);
    }

    // 6. Decompression bomb (trailing uncompressed byte) fails closed.
    try std.testing.expectError(
        error.InvalidImageData,
        decodeDataUriImageAlloc(
            gpa,
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGNgZGJmAAAAFQAHLKogTgAAAABJRU5ErkJggg==",
            &d,
        ),
    );

    // 7. Header bomb (5000x1 > MAX_IMAGE_DIM=4096) fails closed BEFORE pixel allocation.
    try std.testing.expectError(
        error.ImageTooLarge,
        decodeDataUriImageAlloc(
            gpa,
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAE4gAAAABCAIAAAC9c9PfAAAACUlEQVR4nGMAAAABAAFe/335AAAAAElFTkSuQmCC",
            &d,
        ),
    );

    // 8. SHA-256 hash distinguishes pixels and dimensions deterministically.
    const h_a = computeImageSha256(1, 1, &.{ 255, 0, 0 });
    const h_b = computeImageSha256(1, 1, &.{ 0, 255, 0 });
    const h_c = computeImageSha256(2, 1, &.{ 255, 0, 0 });
    try std.testing.expect(!std.mem.eql(u8, &h_a, &h_b));
    try std.testing.expect(!std.mem.eql(u8, &h_a, &h_c));
    try std.testing.expectEqual(sha256ToU64(h_a), sha256ToU64(computeImageSha256(1, 1, &.{ 255, 0, 0 })));
}

test "media: JPEG 4:2:0 YCbCr decode, header bomb, and SSRF URI refusal" {
    const gpa = std.testing.allocator;
    var d: Diagnostic = .{};

    // 1. Real 16x16 baseline 4:2:0 YCbCr color JPEG of ~(20, 80, 220).
    const jpg_420_uri =
        "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAASABIAAD/4QBMRXhpZgAATU0AKgAAAAgAAYdpAAQAAAABAAAAGgAAAAAAA6ABAAMAAAABAAEAAKACAAQAAAABAAAAEKADAAQAAAABAAAAEAAAAAD/7QA4UGhvdG9zaG9wIDMuMAA4QklNBAQAAAAAAAA4QklNBCUAAAAAABDUHYzZjwCyBOmACZjs+EJ+/8AAEQgAEAAQAwEiAAIRAQMRAf/EAB8AAAEFAQEBAQEBAAAAAAAAAAABAgMEBQYHCAkKC//EALUQAAIBAwMCBAMFBQQEAAABfQECAwAEEQUSITFBBhNRYQcicRQygZGhCCNCscEVUtHwJDNicoIJChYXGBkaJSYnKCkqNDU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6g4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2drh4uPk5ebn6Onq8fLz9PX29/j5+v/EAB8BAAMBAQEBAQEBAQEAAAAAAAABAgMEBQYHCAkKC//EALURAAIBAgQEAwQHBQQEAAECdwABAgMRBAUhMQYSQVEHYXETIjKBCBRCkaGxwQkjM1LwFWJy0QoWJDThJfEXGBkaJicoKSo1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdoaWpzdHV2d3h5eoKDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uLj5OXm5+jp6vLz9PX29/j5+v/bAEMAAQEBAQEBAgEBAgICAgICAwICAgIDBAMDAwMDBAUEBAQEBAQFBQUFBQUFBQYGBgYGBgcHBwcHCAgICAgICAgICP/bAEMBAQEBAgICAwICAwgFBQUICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICP/dAAQAAf/aAAwDAQACEQMRAD8A/G+iiiv+oA/y3P/Z";
    {
        var img = try decodeDataUriImageAlloc(gpa, jpg_420_uri, &d);
        defer img.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 16), img.width);
        try std.testing.expectEqual(@as(u32, 16), img.height);
        try std.testing.expectEqual(@as(usize, 16 * 16 * 3), img.rgb.len);
        // Check center pixel is close to (20, 80, 220) within JPEG quantization tolerance.
        const off = (8 * 16 + 8) * 3;
        try std.testing.expect(@abs(@as(i32, img.rgb[off]) - 20) <= 6);
        try std.testing.expect(@abs(@as(i32, img.rgb[off + 1]) - 80) <= 6);
        try std.testing.expect(@abs(@as(i32, img.rgb[off + 2]) - 220) <= 6);
    }

    // 2. JPEG 5000x1 header bomb fails closed BEFORE allocation.
    try std.testing.expectError(
        error.ImageTooLarge,
        decodeDataUriImageAlloc(gpa, "data:image/jpeg;base64,/9j/wAALCAABE4gBAREA/9k=", &d),
    );

    // 3. Remote & local file URIs refused (SSRF defense).
    try std.testing.expectError(error.UnsupportedImageUri, decodeDataUriImageAlloc(gpa, "https://example.invalid/a.png", &d));
    try std.testing.expectError(error.UnsupportedImageUri, decodeDataUriImageAlloc(gpa, "http://127.0.0.1/a.png", &d));
    try std.testing.expectError(error.UnsupportedImageUri, decodeDataUriImageAlloc(gpa, "file:///etc/passwd", &d));
    try std.testing.expectError(error.UnsupportedImageFormat, decodeDataUriImageAlloc(gpa, "data:image/svg+xml;base64,PHN2Zz4=", &d));
    try std.testing.expectError(error.UnsupportedImageFormat, decodeDataUriImageAlloc(gpa, "data:image/png,raw", &d));
}

test "media: B1-B4 security fixes, S2 16-bit gray refusal, and negative format rows" {
    const gpa = std.testing.allocator;
    var d: Diagnostic = .{};

    // B1: 16-bit DQT (q[0]=65535) + repeated +2047 DC diffs fails closed (no i32 overflow panic/UB).
    try std.testing.expectError(
        error.InvalidImageData,
        decodeDataUriImageAlloc(
            gpa,
            "data:image/jpeg;base64,/9j/2wCDEP///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////8AACwgACACgAQERAP/EACYAAQAAAAAAAAAAAAAAAAAAAAsQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8Af/P/AJ/8/wDn/wA/+f8Az/5/8/8An/z/AOf/AD/5/wDP/n/z/wCf/P8A7//Z",
            &d,
        ),
    );

    // B2: duplicate SOS component selectors (1, 1, 2) refused (no uninitialized stack pixels).
    try std.testing.expectError(
        error.InvalidImageData,
        decodeDataUriImageAlloc(
            gpa,
            "data:image/jpeg;base64,/9j/2wBDAAEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/wAARCAAIAAgDAREAAhEAAxEA/8QAJgABAAAAAAAAAAAAAAAAAAAAABABAAAAAAAAAAAAAAAAAAAAAP/aAAwDAQABAAIAAD8AAAD/2Q==",
            &d,
        ),
    );

    // B3: 32x16 1-component grayscale JPEG with SOF sampling 2x2 decodes as raster 8x8 MCUs (T.81 A.2.2).
    {
        var img = try decodeDataUriImageAlloc(
            gpa,
            "data:image/jpeg;base64,/9j/2wBDAFABAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/wAALCAAQACABASIA/8QAJwABAQAAAAAAAAAAAAAAAAAAAAEQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AKqqqq//Z",
            &d,
        );
        defer img.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 32), img.width);
        try std.testing.expectEqual(@as(u32, 16), img.height);
        const expected = [2][4]u8{
            .{ 128, 138, 148, 158 },
            .{ 168, 178, 188, 198 },
        };
        for (0..2) |by| {
            for (0..4) |bx| {
                const off = ((by * 8) * 32 + (bx * 8)) * 3;
                try std.testing.expectEqual(expected[by][bx], img.rgb[off]);
                try std.testing.expectEqual(expected[by][bx], img.rgb[off + 1]);
                try std.testing.expectEqual(expected[by][bx], img.rgb[off + 2]);
            }
        }
    }

    // DRI / RST0 restart marker resets DC predictor between MCUs (138, 138 rather than 138, 148).
    {
        var img = try decodeDataUriImageAlloc(
            gpa,
            "data:image/jpeg;base64,/9j/2wBDAFABAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/3QAEAAH/wAALCAAIABABAREA/8QAJwABAQAAAAAAAAAAAAAAAAAAAAEQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8Ar//Qr//Z",
            &d,
        );
        defer img.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 16), img.width);
        try std.testing.expectEqual(@as(u32, 8), img.height);
        try std.testing.expectEqual(@as(u8, 138), img.rgb[0]);
        try std.testing.expectEqual(@as(u8, 138), img.rgb[8 * 3]);
    }

    // 4:2:2 YCbCr JPEG (16x8, Y 2x1, Cb/Cr 1x1) -> left 123, right 133.
    {
        var img = try decodeDataUriImageAlloc(
            gpa,
            "data:image/jpeg;base64,/9j/2wBDACgBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/wAARCAAIABADASEAAhEAAxEA/8QAKAABAQEAAAAAAAAAAAAAAAAAAAECEAEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIAAwAAPwCNA//Z",
            &d,
        );
        defer img.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 16), img.width);
        try std.testing.expectEqual(@as(u32, 8), img.height);
        try std.testing.expectEqual(@as(u8, 123), img.rgb[0]);
        try std.testing.expectEqual(@as(u8, 133), img.rgb[8 * 3]);
    }

    // B4: MediaMemoryBudget exhaustion + release on deinit and on decode error + per-request pixel cap.
    {
        var tight = MediaMemoryBudget.init(3);
        var img1 = try decodeDataUriImageWithOptionsAlloc(gpa, TEST_1X1_RED_PNG_URI, .{ .budget = &tight }, &d);
        try std.testing.expectEqual(@as(usize, 3), tight.currentUsed());
        try std.testing.expectError(
            error.MediaBudgetExhausted,
            decodeDataUriImageWithOptionsAlloc(gpa, TEST_1X1_RED_PNG_URI, .{ .budget = &tight }, &d),
        );
        img1.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), tight.currentUsed());

        // Per-request remaining pixel cap enforced before allocation.
        try std.testing.expectError(
            error.ImageTooLarge,
            decodeDataUriImageWithOptionsAlloc(gpa, TEST_1X1_RED_PNG_URI, .{ .budget = &tight, .max_remaining_pixels = 0 }, &d),
        );
        try std.testing.expectEqual(@as(usize, 0), tight.currentUsed());
    }

    // S2: 16-bit grayscale PNG refused cleanly.
    try std.testing.expectError(
        error.UnsupportedImageFormat,
        decodeDataUriImageAlloc(gpa, "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABEAAAAABq7kcWAAAAC0lEQVR4nGNoYAAAAQMAgT5MxZMAAAAASUVORK5CYII=", &d),
    );

    // Additional negative format rows: interlaced PNG, bad palette index, truncated PNG,
    // SOF2 progressive JPEG, CMYK JPEG, truncated JPEG.
    try std.testing.expectError(
        error.UnsupportedImageFormat,
        decodeDataUriImageAlloc(gpa, "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAAHncGNIAAAADElEQVR4nGNgZGIGAAAOAAfXb+R4AAAAAElFTkSuQmCC", &d),
    );
    try std.testing.expectError(
        error.InvalidImageData,
        decodeDataUriImageAlloc(gpa, "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAMAAAAoyzS7AAAABlBMVEUBAgMEBQaVU29IAAAACklEQVR4nGNgBQAABwAGgM1iigAAAABJRU5ErkJggg==", &d),
    );
    try std.testing.expectError(
        error.InvalidImageData,
        decodeDataUriImageAlloc(gpa, "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgZGIGAAAOAAfXb+R4AAA=", &d),
    );
    try std.testing.expectError(
        error.UnsupportedImageFormat,
        decodeDataUriImageAlloc(gpa, "data:image/jpeg;base64,/9j/wgALCAAIAAgBAREA/9k=", &d),
    );
    try std.testing.expectError(
        error.UnsupportedImageFormat,
        decodeDataUriImageAlloc(gpa, "data:image/jpeg;base64,/9j/wAAUCAAIAAgEAREAAhEAAxEABBEA/9k=", &d),
    );
    try std.testing.expectError(
        error.InvalidImageData,
        decodeDataUriImageAlloc(gpa, "data:image/jpeg;base64,/9j/2wBDAFABAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/wAALCAAQACABASIA/8QAJwABAQAAAAAAAAAAAAAAAAAAAAEQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AKqo=", &d),
    );
}
