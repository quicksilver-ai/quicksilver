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
const request_memory = @import("request_memory.zig");

const Allocator = std.mem.Allocator;

pub const MAX_IMAGES_PER_REQUEST: usize = 8;
/// Per-image decoded binary cap (applies when `--max-body-bytes` is raised above `http_server.DEFAULT_MAX_BODY_BYTES`).
pub const MAX_ENCODED_IMAGE_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_IMAGE_DIM: u32 = 4096;
pub const MAX_IMAGE_PIXELS: u64 = 16_777_216;
/// Maximum total decoded pixels across all images in one request (48 MiB RGB888).
pub const MAX_REQUEST_PIXELS: u64 = MAX_IMAGE_PIXELS;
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
    OutOfMemory,
};

pub const DecodeOptions = struct {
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

    pub fn deinit(self: *DecodedImage, allocator: Allocator) void {
        allocator.free(self.rgb);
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

fn validatePixelBounds(
    width: u32,
    height: u32,
    opts: DecodeOptions,
    diag: ?*Diagnostic,
) MediaError!usize {
    @setRuntimeSafety(true);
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
    return @intCast(pixels * 3);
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
    @setRuntimeSafety(true);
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
    if (b64_len == 0 or (b64_len % 4) == 1) {
        setDiag(diag, "invalid base64 image payload length");
        return error.InvalidImageData;
    }
    const rem_bytes: usize = switch (b64_len % 4) {
        2 => 1,
        3 => 2,
        else => 0,
    };
    const max_possible_decoded = (b64_len / 4) * 3 + rem_bytes;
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

    const use_no_pad = (clean_b64.len % 4) != 0;
    const decoded_len = (if (use_no_pad)
        std.base64.standard_no_pad.Decoder.calcSizeForSlice(clean_b64)
    else
        std.base64.standard.Decoder.calcSizeForSlice(clean_b64)) catch {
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
    (if (use_no_pad)
        std.base64.standard_no_pad.Decoder.decode(encoded, clean_b64)
    else
        std.base64.standard.Decoder.decode(encoded, clean_b64)) catch {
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
    @setRuntimeSafety(true);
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
    @setRuntimeSafety(true);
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
    @setRuntimeSafety(true);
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
    @setRuntimeSafety(true);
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

    const rgb_len = try validatePixelBounds(width, height, opts, diag);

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

    // 64 KiB ring buffer required by std.compress.flate.Decompress (2x RFC 1951 32 KiB LZ77 window).
    const PNG_INFLATE_WINDOW_LEN: usize = 65536;
    const window_buf = try allocator.alloc(u8, PNG_INFLATE_WINDOW_LEN);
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
        @setRuntimeSafety(true);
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
        @setRuntimeSafety(true);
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
        @setRuntimeSafety(true);
        var acc: u16 = 0;
        for (0..n) |_| {
            const bit = self.readBit() orelse return null;
            acc = (acc << 1) | bit;
        }
        return acc;
    }

    fn decodeHuff(self: *JpegBitReader, tbl: *const HuffTable) ?u8 {
        @setRuntimeSafety(true);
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
        @setRuntimeSafety(true);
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
    @setRuntimeSafety(true);
    if (nbits == 0) return 0;
    const half: u16 = @as(u16, 1) << @intCast(nbits - 1);
    if (v < half) {
        return @as(i32, v) - (@as(i32, 1) << @intCast(nbits)) + 1;
    }
    return @as(i32, v);
}

inline fn descaleI64(x: i64, comptime n: u6) i64 {
    @setRuntimeSafety(true);
    return (x + (@as(i64, 1) << (n - 1))) >> n;
}

inline fn clampByteI64(v: i64) u8 {
    @setRuntimeSafety(true);
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return @intCast(v);
}

/// Exact IJG / libjpeg-turbo ISLOW integer 8x8 IDCT (`jidctint.c`, 13-bit fixed point),
/// evaluated in `i64` intermediates so even adversarial 16-bit DQT inputs cannot overflow.
fn idct8x8(coeffs: *const [64]i32, out: *[64]u8) void {
    @setRuntimeSafety(true);
    const FIX_0_298631336: i64 = 2446;
    const FIX_0_390180644: i64 = 3196;
    const FIX_0_541196100: i64 = 4433;
    const FIX_0_765366865: i64 = 6270;
    const FIX_0_899976223: i64 = 7373;
    const FIX_1_175875602: i64 = 9633;
    const FIX_1_501321110: i64 = 12299;
    const FIX_1_847759065: i64 = 15137;
    const FIX_1_961570560: i64 = 16069;
    const FIX_2_053119869: i64 = 16819;
    const FIX_2_562915447: i64 = 20995;
    const FIX_3_072711026: i64 = 25172;

    var ws: [64]i64 = undefined;

    // Pass 1: process columns -> workspace (scaled by PASS1_BITS = 2).
    for (0..8) |col| {
        const c0: i64 = coeffs[0 * 8 + col];
        const c1: i64 = coeffs[1 * 8 + col];
        const c2: i64 = coeffs[2 * 8 + col];
        const c3: i64 = coeffs[3 * 8 + col];
        const c4: i64 = coeffs[4 * 8 + col];
        const c5: i64 = coeffs[5 * 8 + col];
        const c6: i64 = coeffs[6 * 8 + col];
        const c7: i64 = coeffs[7 * 8 + col];

        if (c1 == 0 and c2 == 0 and c3 == 0 and c4 == 0 and c5 == 0 and c6 == 0 and c7 == 0) {
            const dcval = c0 << 2;
            for (0..8) |row| ws[row * 8 + col] = dcval;
            continue;
        }

        const z1_e = (c2 + c6) * FIX_0_541196100;
        const tmp2_e = z1_e + c6 * (-FIX_1_847759065);
        const tmp3_e = z1_e + c2 * FIX_0_765366865;
        const tmp0_e = (c0 + c4) << 13;
        const tmp1_e = (c0 - c4) << 13;
        const tmp10 = tmp0_e + tmp3_e;
        const tmp13 = tmp0_e - tmp3_e;
        const tmp11 = tmp1_e + tmp2_e;
        const tmp12 = tmp1_e - tmp2_e;

        var tmp0 = c7;
        var tmp1 = c5;
        var tmp2 = c3;
        var tmp3 = c1;
        var z1 = tmp0 + tmp3;
        var z2 = tmp1 + tmp2;
        var z3 = tmp0 + tmp2;
        var z4 = tmp1 + tmp3;
        const z5 = (z3 + z4) * FIX_1_175875602;
        tmp0 *= FIX_0_298631336;
        tmp1 *= FIX_2_053119869;
        tmp2 *= FIX_3_072711026;
        tmp3 *= FIX_1_501321110;
        z1 *= -FIX_0_899976223;
        z2 *= -FIX_2_562915447;
        z3 *= -FIX_1_961570560;
        z4 *= -FIX_0_390180644;
        z3 += z5;
        z4 += z5;
        tmp0 += z1 + z3;
        tmp1 += z2 + z4;
        tmp2 += z2 + z3;
        tmp3 += z1 + z4;

        ws[0 * 8 + col] = descaleI64(tmp10 + tmp3, 11);
        ws[7 * 8 + col] = descaleI64(tmp10 - tmp3, 11);
        ws[1 * 8 + col] = descaleI64(tmp11 + tmp2, 11);
        ws[6 * 8 + col] = descaleI64(tmp11 - tmp2, 11);
        ws[2 * 8 + col] = descaleI64(tmp12 + tmp1, 11);
        ws[5 * 8 + col] = descaleI64(tmp12 - tmp1, 11);
        ws[3 * 8 + col] = descaleI64(tmp13 + tmp0, 11);
        ws[4 * 8 + col] = descaleI64(tmp13 - tmp0, 11);
    }

    // Pass 2: process rows -> clamped 8-bit samples (+128 level shift).
    for (0..8) |row| {
        const off = row * 8;
        const w0 = ws[off + 0];
        const w1 = ws[off + 1];
        const w2 = ws[off + 2];
        const w3 = ws[off + 3];
        const w4 = ws[off + 4];
        const w5 = ws[off + 5];
        const w6 = ws[off + 6];
        const w7 = ws[off + 7];

        if (w1 == 0 and w2 == 0 and w3 == 0 and w4 == 0 and w5 == 0 and w6 == 0 and w7 == 0) {
            const dcval = clampByteI64(descaleI64(w0, 5) + 128);
            @memset(out[off .. off + 8], dcval);
            continue;
        }

        const z1_e = (w2 + w6) * FIX_0_541196100;
        const tmp2_e = z1_e + w6 * (-FIX_1_847759065);
        const tmp3_e = z1_e + w2 * FIX_0_765366865;
        const tmp0_e = (w0 + w4) << 13;
        const tmp1_e = (w0 - w4) << 13;
        const tmp10 = tmp0_e + tmp3_e;
        const tmp13 = tmp0_e - tmp3_e;
        const tmp11 = tmp1_e + tmp2_e;
        const tmp12 = tmp1_e - tmp2_e;

        var tmp0 = w7;
        var tmp1 = w5;
        var tmp2 = w3;
        var tmp3 = w1;
        var z1 = tmp0 + tmp3;
        var z2 = tmp1 + tmp2;
        var z3 = tmp0 + tmp2;
        var z4 = tmp1 + tmp3;
        const z5 = (z3 + z4) * FIX_1_175875602;
        tmp0 *= FIX_0_298631336;
        tmp1 *= FIX_2_053119869;
        tmp2 *= FIX_3_072711026;
        tmp3 *= FIX_1_501321110;
        z1 *= -FIX_0_899976223;
        z2 *= -FIX_2_562915447;
        z3 *= -FIX_1_961570560;
        z4 *= -FIX_0_390180644;
        z3 += z5;
        z4 += z5;
        tmp0 += z1 + z3;
        tmp1 += z2 + z4;
        tmp2 += z2 + z3;
        tmp3 += z1 + z4;

        out[off + 0] = clampByteI64(descaleI64(tmp10 + tmp3, 18) + 128);
        out[off + 7] = clampByteI64(descaleI64(tmp10 - tmp3, 18) + 128);
        out[off + 1] = clampByteI64(descaleI64(tmp11 + tmp2, 18) + 128);
        out[off + 6] = clampByteI64(descaleI64(tmp11 - tmp2, 18) + 128);
        out[off + 2] = clampByteI64(descaleI64(tmp12 + tmp1, 18) + 128);
        out[off + 5] = clampByteI64(descaleI64(tmp12 - tmp1, 18) + 128);
        out[off + 3] = clampByteI64(descaleI64(tmp13 + tmp0, 18) + 128);
        out[off + 4] = clampByteI64(descaleI64(tmp13 - tmp0, 18) + 128);
    }
}

/// Exact libjpeg-turbo 16-bit fixed-point YCbCr -> RGB conversion (`jdcolor.c`).
inline fn ycbcrToRgb(y_u8: u8, cb_u8: u8, cr_u8: u8, dst: *[3]u8) void {
    @setRuntimeSafety(true);
    const y: i64 = y_u8;
    const cb: i64 = @as(i64, cb_u8) - 128;
    const cr: i64 = @as(i64, cr_u8) - 128;
    dst[0] = clampByteI64(y + ((91881 * cr + 32768) >> 16));
    dst[1] = clampByteI64(y + ((-22554 * cb - 46802 * cr + 32768) >> 16));
    dst[2] = clampByteI64(y + ((116130 * cb + 32768) >> 16));
}

/// Exact libjpeg-turbo fancy triangle chroma upsampling (`jdsample.c`) for one output scanline.
fn upsampleComponentLine(
    c: JpegComponent,
    max_h: u8,
    max_v: u8,
    width: usize,
    height: usize,
    my: usize,
    dy: usize,
    stride: usize,
    curr_plane: []const u8,
    above_line: ?[]const u8,
    below_line: ?[]const u8,
    out_line: []u8,
) void {
    @setRuntimeSafety(true);
    const comp_h: usize = @as(usize, c.v_samp) * 8;
    const valid_cw: usize = (width * c.h_samp + max_h - 1) / max_h;
    const valid_ch: usize = (height * c.v_samp + max_v - 1) / max_v;

    if (c.h_samp == max_h and c.v_samp == max_v) {
        const src = curr_plane[dy * stride .. dy * stride + width];
        @memcpy(out_line[0..width], src);
        return;
    }

    if (c.h_samp * 2 == max_h and c.v_samp == max_v) {
        // h2v1_fancy_upsample (4:2:2)
        const src = curr_plane[dy * stride .. dy * stride + valid_cw];
        for (0..valid_cw) |x| {
            const cur: u32 = src[x];
            const v0: u8 = if (x == 0)
                src[0]
            else
                @intCast((3 * cur + @as(u32, src[x - 1]) + 1) >> 2);
            const v1: u8 = if (x + 1 >= valid_cw)
                src[x]
            else
                @intCast((3 * cur + @as(u32, src[x + 1]) + 2) >> 2);
            if (2 * x < width) out_line[2 * x] = v0;
            if (2 * x + 1 < width) out_line[2 * x + 1] = v1;
        }
        return;
    }

    const local_cy = dy / 2;
    const global_cy = my * comp_h + local_cy;
    const half = dy & 1;
    const curr_l = curr_plane[local_cy * stride .. local_cy * stride + valid_cw];
    const neigh_l: []const u8 = if (half == 0) blk: {
        if (local_cy > 0) break :blk curr_plane[(local_cy - 1) * stride .. (local_cy - 1) * stride + valid_cw];
        if (above_line) |ab| break :blk ab[0..valid_cw];
        break :blk curr_l;
    } else blk: {
        if (global_cy + 1 >= valid_ch) break :blk curr_l;
        if (local_cy + 1 < comp_h) break :blk curr_plane[(local_cy + 1) * stride .. (local_cy + 1) * stride + valid_cw];
        if (below_line) |bl| break :blk bl[0..valid_cw];
        break :blk curr_l;
    };

    if (c.h_samp == max_h and c.v_samp * 2 == max_v) {
        // h1v2 fancy upsample (4:4:0)
        const bias: u32 = if (half == 0) 1 else 2;
        for (0..width) |x| {
            out_line[x] = @intCast((3 * @as(u32, curr_l[x]) + @as(u32, neigh_l[x]) + bias) >> 2);
        }
        return;
    }

    // h2v2_fancy_upsample (4:2:0)
    for (0..valid_cw) |x| {
        const cs_cur: u32 = 3 * @as(u32, curr_l[x]) + @as(u32, neigh_l[x]);
        const v0: u8 = if (x == 0)
            @intCast((4 * cs_cur + 8) >> 4)
        else blk: {
            const cs_prev: u32 = 3 * @as(u32, curr_l[x - 1]) + @as(u32, neigh_l[x - 1]);
            break :blk @intCast((3 * cs_cur + cs_prev + 8) >> 4);
        };
        const v1: u8 = if (x + 1 >= valid_cw)
            @intCast((4 * cs_cur + 7) >> 4)
        else blk: {
            const cs_next: u32 = 3 * @as(u32, curr_l[x + 1]) + @as(u32, neigh_l[x + 1]);
            break :blk @intCast((3 * cs_cur + cs_next + 7) >> 4);
        };
        if (2 * x < width) out_line[2 * x] = v0;
        if (2 * x + 1 < width) out_line[2 * x + 1] = v1;
    }
}

fn emitJpegMcuRow(
    my: usize,
    width: usize,
    height: usize,
    num_comp: usize,
    comps: *const [3]JpegComponent,
    max_h: u8,
    max_v: u8,
    is_rgb: bool,
    strides: *const [3]usize,
    curr_planes: *const [3][]u8,
    above_lines: *const [3]?[]const u8,
    below_lines: *const [3]?[]const u8,
    up_lines: *[3][]u8,
    rgb: []u8,
) void {
    @setRuntimeSafety(true);
    const mcu_h: usize = @as(usize, max_v) * 8;
    const base_y = my * mcu_h;
    const end_y = @min(base_y + mcu_h, height);

    for (base_y..end_y) |py| {
        const dy = py - base_y;
        const row_off = py * width * 3;
        if (num_comp == 1) {
            const src = curr_planes[0][dy * strides[0] .. dy * strides[0] + width];
            for (0..width) |px| {
                const v = src[px];
                rgb[row_off + px * 3] = v;
                rgb[row_off + px * 3 + 1] = v;
                rgb[row_off + px * 3 + 2] = v;
            }
            continue;
        }
        for (0..3) |ci| {
            upsampleComponentLine(
                comps[ci],
                max_h,
                max_v,
                width,
                height,
                my,
                dy,
                strides[ci],
                curr_planes[ci],
                above_lines[ci],
                below_lines[ci],
                up_lines[ci],
            );
        }
        if (is_rgb) {
            for (0..width) |px| {
                rgb[row_off + px * 3] = up_lines[0][px];
                rgb[row_off + px * 3 + 1] = up_lines[1][px];
                rgb[row_off + px * 3 + 2] = up_lines[2][px];
            }
        } else {
            for (0..width) |px| {
                ycbcrToRgb(up_lines[0][px], up_lines[1][px], up_lines[2][px], rgb[row_off + px * 3 ..][0..3]);
            }
        }
    }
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
    @setRuntimeSafety(true);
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
    @setRuntimeSafety(true);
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

                const rgb_len = try validatePixelBounds(width, height, opts, diag);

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

                // Two-MCU-row sliding window (< 0.4 MiB even at 4096x4096) so cross-MCU-seam
                // fancy triangle chroma upsampling (`h2v2`/`h2v1`/`h1v2`) matches libjpeg-turbo
                // byte-for-byte without allocating full-image chroma planes.
                var strides: [3]usize = @splat(0);
                var row_heights: [3]usize = @splat(0);
                var row_a: [3][]u8 = .{ &.{}, &.{}, &.{} };
                var row_b: [3][]u8 = .{ &.{}, &.{}, &.{} };
                var prev_last: [3][]u8 = .{ &.{}, &.{}, &.{} };
                var up_lines: [3][]u8 = .{ &.{}, &.{}, &.{} };
                defer {
                    for (0..3) |ci| {
                        if (row_a[ci].len > 0) allocator.free(row_a[ci]);
                        if (row_b[ci].len > 0) allocator.free(row_b[ci]);
                        if (prev_last[ci].len > 0) allocator.free(prev_last[ci]);
                        if (up_lines[ci].len > 0) allocator.free(up_lines[ci]);
                    }
                }
                for (0..num_comp) |ci| {
                    strides[ci] = mcu_cols * @as(usize, comps[ci].h_samp) * 8;
                    row_heights[ci] = @as(usize, comps[ci].v_samp) * 8;
                    row_a[ci] = try allocator.alloc(u8, strides[ci] * row_heights[ci]);
                    if (mcu_rows > 1) {
                        row_b[ci] = try allocator.alloc(u8, strides[ci] * row_heights[ci]);
                        prev_last[ci] = try allocator.alloc(u8, strides[ci]);
                    }
                    if (num_comp == 3) {
                        up_lines[ci] = try allocator.alloc(u8, @as(usize, width));
                    }
                }

                var curr_planes: [3][]u8 = row_a;
                var next_planes: [3][]u8 = row_b;
                var block_px: [64]u8 = @splat(0);

                for (0..mcu_rows) |my| {
                    const target_planes = if (my == 0) &curr_planes else &next_planes;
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
                            const st = strides[ci];
                            for (0..c.v_samp) |by| {
                                for (0..c.h_samp) |bx| {
                                    if (!decodeJpegBlock(
                                        &br,
                                        &dc_huff[c.dc_id],
                                        &ac_huff[c.ac_id],
                                        &quant_tables[c.q_id],
                                        &c.dc_pred,
                                        &block_px,
                                    )) {
                                        setDiag(diag, "corrupt JPEG entropy-coded block");
                                        return error.InvalidImageData;
                                    }
                                    const ox = (mx * c.h_samp + bx) * 8;
                                    const oy = by * 8;
                                    for (0..8) |r| {
                                        const dst_off = (oy + r) * st + ox;
                                        @memcpy(target_planes[ci][dst_off .. dst_off + 8], block_px[r * 8 .. r * 8 + 8]);
                                    }
                                }
                            }
                        }
                        mcu_idx += 1;
                    }

                    if (my > 0) {
                        var above_opt: [3]?[]const u8 = .{ null, null, null };
                        var below_opt: [3]?[]const u8 = .{ null, null, null };
                        for (0..num_comp) |ci| {
                            if (my > 1) above_opt[ci] = prev_last[ci];
                            below_opt[ci] = next_planes[ci][0..strides[ci]];
                        }
                        emitJpegMcuRow(
                            my - 1,
                            width,
                            height,
                            num_comp,
                            &comps,
                            max_h,
                            max_v,
                            is_rgb,
                            &strides,
                            &curr_planes,
                            &above_opt,
                            &below_opt,
                            &up_lines,
                            rgb,
                        );
                        for (0..num_comp) |ci| {
                            const last_off = (row_heights[ci] - 1) * strides[ci];
                            @memcpy(prev_last[ci], curr_planes[ci][last_off .. last_off + strides[ci]]);
                        }
                        std.mem.swap([3][]u8, &curr_planes, &next_planes);
                    }
                }

                // Emit final MCU row (my = mcu_rows - 1).
                {
                    var above_opt: [3]?[]const u8 = .{ null, null, null };
                    const below_opt: [3]?[]const u8 = .{ null, null, null };
                    if (mcu_rows > 1) {
                        for (0..num_comp) |ci| above_opt[ci] = prev_last[ci];
                    }
                    emitJpegMcuRow(
                        mcu_rows - 1,
                        width,
                        height,
                        num_comp,
                        &comps,
                        max_h,
                        max_v,
                        is_rgb,
                        &strides,
                        &curr_planes,
                        &above_opt,
                        &below_opt,
                        &up_lines,
                        rgb,
                    );
                }

                const digest = computeImageSha256(width, height, rgb);
                return .{
                    .width = width,
                    .height = height,
                    .rgb = rgb,
                    .sha256 = digest,
                    .hash64 = sha256ToU64(digest),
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
            var budget = request_memory.RequestMemoryBudget.initBytes(256 * 1024, 512 * 1024, 256 * 1024);
            var ra = request_memory.RequestAllocator.init(a, &budget);
            const wa = ra.allocator();
            var png_img = try decodeDataUriImageWithOptionsAlloc(wa, TEST_1X1_RED_PNG_URI, .{}, &d);
            defer png_img.deinit(wa);
            try std.testing.expectEqual(@as(u32, 1), png_img.width);
            try std.testing.expectEqual(@as(u32, 1), png_img.height);
            try std.testing.expectEqualSlices(u8, &.{ 255, 0, 0 }, png_img.rgb);
            try std.testing.expectEqual(@as(usize, 3), budget.currentTotalUsed());

            var jpeg_img = try decodeDataUriImageWithOptionsAlloc(wa, TEST_1X1_WHITE_JPEG_URI, .{}, &d);
            defer jpeg_img.deinit(wa);
            try std.testing.expectEqual(@as(u32, 1), jpeg_img.width);
            try std.testing.expectEqual(@as(u32, 1), jpeg_img.height);
            try std.testing.expectEqual(@as(usize, 3), jpeg_img.rgb.len);
            try std.testing.expectEqual(@as(usize, 6), budget.currentTotalUsed());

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

    // RequestMemoryBudget enforcement through RequestAllocator + per-request pixel cap.
    {
        var budget = request_memory.RequestMemoryBudget.initBytes(128 * 1024, 128 * 1024, 64 * 1024);
        var ra = request_memory.RequestAllocator.init(gpa, &budget);
        var img1 = try decodeDataUriImageWithOptionsAlloc(ra.allocator(), TEST_1X1_RED_PNG_URI, .{}, &d);
        try std.testing.expectEqual(@as(usize, 3), budget.currentTotalUsed());
        img1.deinit(ra.allocator());
        try std.testing.expectEqual(@as(usize, 0), budget.currentTotalUsed());

        var tight_budget = request_memory.RequestMemoryBudget.initBytes(32, 32, 16);
        var tight_ra = request_memory.RequestAllocator.init(gpa, &tight_budget);
        try std.testing.expectError(
            error.OutOfMemory,
            decodeDataUriImageWithOptionsAlloc(tight_ra.allocator(), TEST_1X1_RED_PNG_URI, .{}, &d),
        );
        try std.testing.expectEqual(@as(?request_memory.LimitHit, .per_request), tight_ra.limitHit());
        try std.testing.expectEqual(@as(usize, 0), tight_budget.currentTotalUsed());

        // Per-request remaining pixel cap enforced before allocation.
        try std.testing.expectError(
            error.ImageTooLarge,
            decodeDataUriImageWithOptionsAlloc(ra.allocator(), TEST_1X1_RED_PNG_URI, .{ .max_remaining_pixels = 0 }, &d),
        );
        try std.testing.expectEqual(@as(usize, 0), budget.currentTotalUsed());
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

// Reproducible Pillow 13.0.0 (libjpeg-turbo) 17x17 sharp-edge parity fixtures.
// Exact Python generator (reproduces every byte of all 10 constants below):
//   import io, base64
//   from PIL import Image, features
//   assert features.check_feature("libjpeg_turbo")
//   im, rgba = Image.new("RGB", (17, 17)), Image.new("RGBA", (17, 17))
//   for y in range(17):
//       for x in range(17):
//           if x < 6 and y < 7: r, g, b = 230, 30, 40
//           elif x >= 11 and y < 9: r, g, b = 25, 200, 50
//           elif (x + y) % 5 == 0: r, g, b = 30, 70, 240
//           else: r, g, b = (x * 15) & 255, (y * 17) & 255, (x * 7 + y * 13) & 255
//           im.putpixel((x, y), (r, g, b))
//           rgba.putpixel((x, y), (r, g, b, (x * 13 + y * 7) & 255))
//   # Cases: (rgba, "PNG", {}), (im, "JPEG", {"quality": 90, "subsampling": 0|1|2}),
//   #        (im.convert("L"), "JPEG", {"quality": 90})
//   # For each: buf = io.BytesIO(); img.save(buf, format=fmt, **kw); raw = buf.getvalue()
//   #           rgb = Image.open(io.BytesIO(raw)).convert("RGB").tobytes()
const PILLOW_PNG_17X17_B64 =
    "iVBORw0KGgoAAAANSUhEUgAAABEAAAARCAYAAAA7bUf6AAAB1ElEQVR4nJ2TQUjbYBiGv9Vsr2yLoVMQBIOwMdzBDRn0IC1IhZbRntZL7MDLcokXdzCjtjDYDq1QdhoYBoVeVIpQmDCFgvSgDqTCZM7LxmAS0IsoBARhQxmpbZpPbcEdXvj/l5eH/A/kxr7cT0QkXsyk6RElghMjtCj+fRe8tLPjISJcGa/oxAgtIrH58uodEYSWEALmH8xB+6XV7v8BWerMI3444QCvDVnvzCNyprsAzSFNnfilFPMy7Xl9fQi5xVqvkOibbf6cntGnkAjV0FYG8mCmcbfFbqnQBhdA1Eps/c3lt5CC72vjc8BSeQzx4CdX1wIiFVOg2AcGWC8qiMSWWXfzTRkzsR/Ol9oJFO+JglxMwVI/QnKNv+eew6+uMMB07gky6m/WBXJ3sa16IJh6ngHMbBQD+iobG9lHSOh7rItmb2FNbxftc8MJAVYyBDm9wcbzyfvQ0gese5EkfE53OPcGRBuGZHzlYrVexA2LdePaH8wZXfZZrPfnYpUhUGGHi1W6ESmcsG5KOcZMoYd1j5VvEGRlCFbpJxcb9sJfOuViw0fIlPrqXdVFILyJ7dIIBLOyC8nlxfTdwUClDeS93RDrO0Ki8pD9R1HfF6xVnlW7f7INgo3D1CBdAAAAAElFTkSuQmCC";
const PILLOW_PNG_17X17_RGB_B64 =
    "5h4o5h4o5h4o5h4o5h4o5h4oWgAqaQAxeAA4hwA/HkbwGcgyGcgyGcgyGcgyGcgyGcgy5h4o5h4o5h4o5h4o5h4o5h4oWhE3aRE+eBFFHkbwlhFTGcgyGcgyGcgyGcgyGcgyGcgy5h4o5h4o5h4o5h4o5h4o5h4oWiJEaSJLHkbwhyJZliJgGcgyGcgyGcgyGcgyGcgyGcgy5h4o5h4o5h4o5h4o5h4o5h4oWjNRHkbweDNfhzNmljNtGcgyGcgyGcgyGcgyGcgyGcgy5h4o5h4o5h4o5h4o5h4o5h4oHkbwaURleERsh0RzlkR6GcgyGcgyGcgyGcgyGcgyGcgy5h4o5h4o5h4o5h4o5h4o5h4oWlVraVVyeFV5h1WAHkbwGcgyGcgyGcgyGcgyGcgyGcgy5h4o5h4o5h4o5h4o5h4o5h4oWmZ4aWZ/eGaGHkbwlmaUGcgyGcgyGcgyGcgyGcgyGcgyAHdbD3diHndpHkbwPHd3S3d+WneFaXeMHkbwh3ealnehGcgyGcgyGcgyGcgyGcgyGcgyAIhoD4hvHkbwLYh9PIiES4iLWoiSHkbweIigh4inloiuGcgyGcgyGcgyGcgyGcgyGcgyAJl1HkbwHpmDLZmKPJmRS5mYHkbwaZmmeJmth5m0lpm7HkbwtJnJw5nQ0pnX4ZneHkbwHkbwD6qJHqqQLaqXPKqeHkbwWqqsaaqzeKq6h6rBHkbwparPtKrWw6rd0qrkHkbw8KryALuPD7uWHrudLbukHkbwS7uyWru5abvAeLvHHkbwlrvVpbvctLvjw7vqHkbw4bv48Lv/AMycD8yjHsyqHkbwPMy4S8y/WszGaczNHkbwh8zblszipczptMzwHkbw0sz+4cwF8MwMAN2pD92wHkbwLd2+PN3FS93MWt3THkbweN3hh93olt3vpd32Hkbww90E0t0L4d0S8N0ZAO62HkbwHu7ELe7LPO7SS+7ZHkbwae7neO7uh+71lu78HkbwtO4Kw+4R0u4Y4e4fHkbwHkbwD//KHv/RLf/YPP/fHkbwWv/taf/0eP/7h/8CHkbwpf8QtP8Xw/8e0v8lHkbw8P8zABDQDxDXHhDeLRDlHkbwSxDzWhD6aRABeBAIHkbwlhAWpRAdtBAkwxArHkbw4RA58BBA";

const PILLOW_JPG_444_17X17_B64 =
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAARABEDAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDxHUtFHiWwlsFXzVlKEheeAwP9K+fyPA1aeNpVsXSmqV5aqNrtR2Tasnqk3ry3T5Xon/VXFnFuT1skr/2bjqNSp7tlGpGT+ON3aMruyu7K2263XpHww0QaD4baBEKxPMZIzjCspVRlfbg89+vOcnk8QFVjmlOFayappcqvaC5p+55NbvVu7fO+fmP86fEzE0sXm9GrTu70o3k95vnn736LRJJJRSgonXV+ZH5GWfDPwwt5LOCbyJbjTZpBHbxxqGm1aUgkBBwDHhSc8KVUsSsSkv8A2VCFWNXpGrFeajQin83z3fnKMn9qvL3Po8ozuSl7OppJfEukF2fn0a1abs7zbS9NsvAMVobyC5ktTexR+Zqt+drWmjQqpby1Mg2mXad2XHAPmSAL5ULfmfE/EfDmUKgqmGWLrVG4UaUYxlVqyUnD32ruEPaJ07RvLmUoU4ynGrOP7dlU8LmsvaYqlCWiXNOMZWitdOZNdW+3V3Vk5P8AhXvw+/6Ffxn/AOAmvf8Axuvk/wDXTF/9CjL/APwryz/I+v8A7C4S/wCgX/ynVPzP8P8A/Iu330H/AKA9f6E8U/8AIgzD/rxW/wDSGacNf7/h/R/+lQOt8Pf6+H/rlF/6AtfxpD/kcf8Acp/7on9D5V/yJ4f9hcP/AFPR21fBH9On/9k=";
const PILLOW_JPG_444_17X17_RGB_B64 =
    "4yAe5CIq4yIR5Ro34SEw6B4UWQYicQA+dQM3gwBMJ0bvFcovIcYsHcAzEtFGHsYpGsgz6hY83yEr4hwp5hoz6xs92CchZghEURw4fApGJVPvhQ5ODM8pGMsxH8dAHMg4FcwaGsgz4SUc7Bwq8hUk7hwb5CQf6honXx1BdSFDH0ruhRVFnSloHr42GccwH8cyG8hIE8c/Gsgz7B4q6SAW4B8g0iQ74SQq5hsuVjNRG0b3cDdiiDVpjDJmK8ZGD8s5GswgFsUqKsY3Gsgz5hwy4x8j3yEh8Rcn4CYa5xo7GkjmeENxf0NpiEdylD+CF8wfFsNFI8o0E8srHMIyGsgz6B4q6x0y6yEX7Bgv4yAo4CAvVVJnaFdpf059jVeLJUbtEsQuHs0wIMhBGLs6Gcs3Gsgz4h4f5SAq5x8p5Bwe5B416SYsYmBuYGp2Y2qYJUnolWSRCMchIcgwHscmDNEsH8c+GsgzBnJiBnxZHHFuHVL6OHBnUXF8ZXSJX32VHkXriHqRoHSnG8w9FsY9GMkxGco+IcQpGsgzAIFvDYxxH0bpKIp7RYmKSYuXXIOIGUj6d4qZj4W6mYWoF80rFMY0JMcuGck2EMwvG8c1Cpp5IEvlEZiKOJmOMJWNSpmUJEjnaZ+hb5WojZTClZnGFE7dv5bczZHXy5zk6ZnOHEbyDk3oAKOLIrGfMKWSP6ymID3zU7KqaKe2eLeukai2JTrrpLDas6nbtqzhzbLTIDz48arsDL2TG7qcK7SaMrqUEkb0Ub67Tb64cbe/dq3WKEbclMbPlrXRuL/pybfnJ0jr47f/77z/AsufCs2lG8WqIUj7RNSwP8ezacnIa8rGHUn0h8ztgdDXpsvottP1ITzvzsLy3tgK8csOANyzC9mpHFH/LtfAQNi/OOjTWdnaKkf6eeTshM7ZkPH6s9H/GEPdzeAUwecA3toZ8tsZDOqxGU7oD++7H+3HU/DbSOrfGETrXvDdhODfhfH7m+X+GEz3ru0AvugY1/EW5+kuHUbsF0T3E/3CJf/bM/zYSPfYFEjzYv/saP71c///jPwAEE/qrPkJtP4rwP8b3fwiGkTm7v81ABDSDxHVIA7gLBHpHUbuTg/2VxH9axAAdxALHEfrmw4XoBMbtQ4gwxAtGkbv4xE47xA/";

const PILLOW_JPG_422_17X17_B64 =
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAARABEDASEAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDxHUtFHiWwlsFXzVlKEheeAwP9K9I+GGiDQfDbQIhWJ5jJGcYVlKqMr7cHnv15zk/M4rD1cPw5WVSDi3Uje6aumk4pdbPVu+nurW+/v+POd4HNMIo4GvGtDlptOElKKfPO7bTaulZLraT6M66ivy0/hgs+GfhhbyWcE3kS3GmzSCO3jjUNNq0pBICDgGPCk54UqpYlYlJf02y8AxWhvILmS1N7FH5mq352taaNCqlvLUyDaZdp3ZccA+ZIAvlQt/UnEGYYDKcvnXzOkqijtTsm5S5ox5YRd38bhSTjdJKTP1rhHH08eo4fERjJdVJJxTW907q0XdLo2tyT/hXvw+/6Ffxn/wCAmvf/ABuivy3/AF0xf/Qoy/8A8K8s/wAj9m/sLhL/AKBf/KdU/M/w/wD8i7ffQf8AoD11vh7/AF8P/XKL/wBAWv6k8UP+Rjgf8dP85n6PwH/Crf8AXup/6TTO2or+XD+4T//Z";
const PILLOW_JPG_422_17X17_RGB_B64 =
    "5R0o6SAq6Bwl6B0j6B8n0iMycwAWagAnggA5YQxHMFl5L6iVIb1aFsMzIM4xHMcpGskw3iIj3yIm3h8k4h8l6yAk0iY2cAgtTxdUOiN1UU+OLz09XpxbLMA4Fs8pHMorG8YsG8gx7hZF7Bk65B4f5CEd5iErzCY8dRYuXihaYTmaQix+UlRRYpdTL7lAGMk7F8tGFcZAGMg56CUT4yMW3SEf3SMo5CItvCtMWSxvTkCNajdvdEJbV1U+aqFdM7ZCHcY3FMQxHM03GMkz5B4v5hwq6hsh7Bsh6h0swSlQaDOFX0aigj2AgktrVmdUTqRdI74/F9A3E8svFMcuGMkx5x4w6x0y7Bsx7Bkq5yAdwy8td0RVYlhzcFd1amqGHmF0LaWMIsRXGsw4FMEqH8kzG8cz2yId3iQn3SI33Rwx5yEiyTU1elZgV2mRV2q5M1OMTo9vP6VCLcMwHccoH8UzIMc7G8c1AHhcDXRxI2WVMlqVQ2WBU3CCV3qOXnqpN0efbH7Ia5SQV6ZkLrlEG8Y5GMs7E8k4GMg1AIZYEIl6CGOPNHi3SoGoU4KuVHvILlCYcIupdZqSaKd6RqxWI705GssyGcoyGccyG8czJn6+CmaVJYuZM5qWNJONRpimHlqWaZTZcZC8g5fMiJf2QEKnq57jvZnW1Jndy5//MkDUAGKsHIq7KaupLKSlSJ/UFFWXaKLHbaS4eLS+erDMJkuSnK39sqnevKjlwa3/VDOc5q38AcORDcKXILqYNbOyAGOTWLHpWbbHZLrRaK7zI1SjornvpavbuLz5t7r/PUukw8L/4sD/A8qhGsG5PqndC2WjTsjVRMK+Xc3Oa8XfG1ubkcL/lsLloMzxpdP/KU2Bx9Ky1Mtk58sqAOOhC9a4AHmfTr7wSdHPU9rWY876CmqafeLuedTZoOj/qtrwN1FGws+KydY+2dwb7N4bQL//AHegKN/LKum+SffSVuLjAGCcgtL/fN3/iev/jeT/HmRwrd1TyOQV3esi1ON6Lk6ZAGm3Pdr/Kf/dLP/fUub/AGuqaPz/a//Xhf+oe+t9IGszqOGQt/k9vP9AuPagMWEV4v5cAg7UDhHaHg7gKBTlPjP7OSHPXh+iTQlwQhdzbzR2hhQtphAZsRAiqxhEjiJ4niWC1hhW";

const PILLOW_JPG_420_17X17_B64 =
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAARABEDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDxHUtFHiWwlsFXzVlKEheeAwP9K9I+GGiDQfDbQIhWJ5jJGcYVlKqMr7cHnv15zk9v4Z+GFvJZwTeRLcabNII7eONQ02rSkEgIOAY8KTnhSqliViUl/TbLwDFaG8guZLU3sUfmarfna1po0KqW8tTINpl2ndlxwD5kgC+VC15rkmGwGS1aFbEKnHmUnKXlyq1ldt3tZJNptRs5u0fl+JeOanipRVGUY0XaKsrte65Prs9bPtbVqzR5TRXrX/Cvfh9/0K/jP/wE17/43RX5b/Z+Vf8AQVV/8JMR/wDIn5//AMQ2xf8A0GUf/An/AJH5n+H/APkXb76D/wBAeut8Pf6+H/rlF/6AtFFf2b4of8jHA/46f5zP6n4D/hVv+vdT/wBJpnbUUUV/Lh/cJ//Z";
const PILLOW_JPG_420_17X17_RGB_B64 =
    "1CYn3iUr6Bov6hoq5CIiyCktagAgUwQ9WQtXRBhXQVJsS6B2Kb86EskfGc88E8g7GMg52iMl3yIp6Bkr6hoq6CIjyiswagovWBRPXBZfbUR+LDxMUJ9wLb4/Gs0rF8s4FMc4GMg35SEl6B8n6xgn7Rso7CAjxyo1ZhlDVCtnbzh8UCxaTFZVVpljMrdEH8c2G8s6Fck2GMkz7B8m6xwm7Bgn7Rso7B8mxik8aidaWj19Zjh4ZUdtRlpPXKZpMrdEHsY1FMUvG841Gsgx7Rsm7Bon7Bkq6hoq6h4qxCpGcjJvY0iPckWAbFR0RW1kRKdnJ7w+Hs4uF8kpFccpG8gx0Ckw0So00Cc6ziU60SY4szFNcUB3YVKVcFKSbmaLK2FTO6ZiKsRCHcwvFMEnH8kyG8czkEM9k0RHlT9YljlWpDtMmEdYbFl3XWSYY2WwPFCDUox2PaJSLb9DHcQ2IsI8I8U8HcY1T1FMVVRZWlFsX0xoc1Ngd2FtaHGQYXiqOEmPaIS2YZmOUKhsNrJSL7lKNLlOLrdNJb1QI212MXaFH1x4QXmQUoSFWYWQVn6yMk+Rd4S4fJCza5ytVJqQTJ1yTqdnTKdiQ6drN6mFF4ydAHCAIY2aNZekN5CYSZWsHlyPaZbPd463g5q8faTLKld0jbe2jrqtj8S0jsnFIF1wAHODEZabLaudM6KcTKDEEVqHXanDZae/fa3RhqjWLUuBnbHkqq/XrbLaqr7zOEeCx735E7K1HrSzK7GqOrC0AWOGWrPbWrXHZ7rMcK/YJ1aKnLv0nq3mu7zyvrzrSk120Mfk7MbTCMWvGMG+MbHYAG6aSMvVQcPFW8vhZ8XrFl+Sjcb9lcDzpsj2tdL6OU1UzNSb08to4MhOEdDBG8rNAHyjPsbsQNXTTdzWWdXxBm2Whdv+hMvrqOL/qtrwK1ZMstOcwdRh09dE4dxEL83oAICSJN7ZLePXVO3rWd/rAGuNb+H8f+Ldl+3inefwJ2VQqtlzud9UyOpizOl1SVwLAGK3Us3/TuT/UeX/adz/BGGck+L/meD/qvDyl8/GNlhawM+y39py6eFk4OaOUFAc9d7OABy9ACK/ACa8CCzAJkXbIzG4QDCbLxlsKyVjV0JrZCQ1gSIekSQNkSwgejRQiDZksixP";

const PILLOW_JPG_GRAY_17X17_B64 =
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/wAALCAARABEBAREA/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oACAEBAAA/APEdS0UeJbCWwVfNWUoSF54DA/0r0j4YaINB8NtAiFYnmMkZxhWUqoyvtwee/XnOT11WfDPwwt5LOCbyJbjTZpBHbxxqGm1aUgkBBwDHhSc8KVUsSsSkv6bZeAYrQ3kFzJam9ij8zVb87WtNGhVS3lqZBtMu07suOAfMkAXyoWk/4V78Pv8AoV/Gf/gJr3/xuvzP8P8A/Iu330H/AKA9db4e/wBfD/1yi/8AQFrtq//Z";
const PILLOW_JPG_GRAY_17X17_RGB_B64 =
    "WlpaXV1dWlpaWlpaXFxcWVlZIiIiIiIiKysrLCwsUFBQgoKCg4ODf39/iIiIgoKCg4ODWlpaW1tbWVlZWlpaXV1dW1tbKysrLy8vMzMzV1dXOTk5goKChISEhYWFhISEgYGBg4ODXFxcXFxcWVlZW1tbXV1dWlpaNTU1Pj4+UFBQPDw8U1NTf39/goKChISEhoaGgoKCg4ODXV1dW1tbWVlZW1tbXV1dWlpaQUFBTU1NTU1NVFRUU1NTiYmJgoKCg4ODf39/h4eHg4ODW1tbWlpaWlpaWlpaXFxcW1tbTExMWFhYWVlZX19fYGBggoKCgYGBh4eHgoKCgICAg4ODXFxcXV1dXFxcWlpaW1tbW1tbVVVVXl5eYmJibW1tT09Pfn5+h4eHhoaGfHx8hYWFg4ODWVlZXFxcXFxcWFhYXFxcYWFhYmJiaGhobW1tUFBQeHh4e3t7hYWFgoKCg4ODhYWFg4ODUFBQVVVVV1dXVVVVXl5eaWlpcnJyd3d3TExMgYGBh4eHh4eHgoKCg4ODhYWFgoKCg4ODWFhYY2NjTU1Na2trdXV1eXl5eHh4Tk5OhoaGjo6Oj4+PhISEgICAhYWFhISEgoKCg4ODa2trUFBQbm5ue3t7dnZ2gYGBT09Pj4+PjIyMl5eXnZ2dTU1Nqqqqq6ursrKyt7e3TU1NTExMb29vhISEgICAi4uLSUlJlZWVlpaWo6Ojo6OjSEhIsbGxsrKytbW1vr6+SUlJx8fHg4ODh4eHiIiIjY2NSkpKnZ2dnJyco6OjoaGhTk5OuLi4r6+vwsLCwsLCUVFRzc3N09PTioqKjo6Oj4+PUVFRpaWlnJycrKysra2tT09Pu7u7ubm5w8PDzs7OSEhIy8vLwsLCwcHBlZWVlpaWVVVVoqKiqKiosbGxs7OzU1NTxcXFubm51dXVzs7OSEhIw8PDwcHBxcXFzMzMoaGhUFBQpqamq6urv7+/uLi4SkpKwsLCxMTE0tLS0tLSUFBQv7+/xMTE0NDQ09PTTU1NS0tLsLCwu7u7vLy8v7+/TExM0dHR0NDQ29vbvb29Tk5Ox8fH0NDQ1dXV2traSkpK4+PjISEhJycnKysrMjIyTU1NPDw8QUFBKSkpLi4uTU1NOTk5Pj4+QkJCSUlJTExMVFRUWFhY";

test "media: Pillow 13.0.0 (libjpeg-turbo) 17x17 bit-exact parity (PNG RGBA, JPEG 4:4:4, 4:2:2, 4:2:0, gray)" {
    const gpa = std.testing.allocator;
    const Case = struct {
        prefix: []const u8,
        enc_b64: []const u8,
        rgb_b64: []const u8,
    };
    const cases = [_]Case{
        .{ .prefix = "data:image/png;base64,", .enc_b64 = PILLOW_PNG_17X17_B64, .rgb_b64 = PILLOW_PNG_17X17_RGB_B64 },
        .{ .prefix = "data:image/jpeg;base64,", .enc_b64 = PILLOW_JPG_444_17X17_B64, .rgb_b64 = PILLOW_JPG_444_17X17_RGB_B64 },
        .{ .prefix = "data:image/jpeg;base64,", .enc_b64 = PILLOW_JPG_422_17X17_B64, .rgb_b64 = PILLOW_JPG_422_17X17_RGB_B64 },
        .{ .prefix = "data:image/jpeg;base64,", .enc_b64 = PILLOW_JPG_420_17X17_B64, .rgb_b64 = PILLOW_JPG_420_17X17_RGB_B64 },
        .{ .prefix = "data:image/jpeg;base64,", .enc_b64 = PILLOW_JPG_GRAY_17X17_B64, .rgb_b64 = PILLOW_JPG_GRAY_17X17_RGB_B64 },
    };

    var budget = request_memory.RequestMemoryBudget.initBytes(1024 * 1024, 1024 * 1024, 512 * 1024);
    var ra = request_memory.RequestAllocator.init(gpa, &budget);
    for (cases) |c| {
        const uri = try std.mem.concat(gpa, u8, &.{ c.prefix, c.enc_b64 });
        defer gpa.free(uri);
        const exp_len = try std.base64.standard.Decoder.calcSizeForSlice(c.rgb_b64);
        const expected_rgb = try gpa.alloc(u8, exp_len);
        defer gpa.free(expected_rgb);
        try std.base64.standard.Decoder.decode(expected_rgb, c.rgb_b64);

        var d: Diagnostic = .{};
        var img = try decodeDataUriImageWithOptionsAlloc(ra.allocator(), uri, .{}, &d);
        defer img.deinit(ra.allocator());
        try std.testing.expectEqual(@as(u32, 17), img.width);
        try std.testing.expectEqual(@as(u32, 17), img.height);
        try std.testing.expectEqualSlices(u8, expected_rgb, img.rgb);
    }
    try std.testing.expectEqual(@as(usize, 0), budget.currentTotalUsed());
}

test "media: broken-file truncation and fixed-seed PRNG mutation resilience (budget returns to 0)" {
    const gpa = std.testing.allocator;
    const Fixture = struct {
        is_png: bool,
        b64: []const u8,
    };
    const fixtures = [_]Fixture{
        .{ .is_png = true, .b64 = PILLOW_PNG_17X17_B64 },
        .{ .is_png = true, .b64 = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAMAAADD/I+4AAAABlBMVEULFiEsN0IBDNx5AAAAC0lEQVR4nGNgZAAAAAUAAtFmM3gAAAAASUVORK5CYII=" },
        .{ .is_png = false, .b64 = PILLOW_JPG_444_17X17_B64 },
        .{ .is_png = false, .b64 = PILLOW_JPG_422_17X17_B64 },
        .{ .is_png = false, .b64 = PILLOW_JPG_420_17X17_B64 },
        .{ .is_png = false, .b64 = PILLOW_JPG_GRAY_17X17_B64 },
    };

    var budget = request_memory.RequestMemoryBudget.initBytes(4 * 1024 * 1024, 4 * 1024 * 1024, 2 * 1024 * 1024);
    var ra = request_memory.RequestAllocator.init(gpa, &budget);
    var prng = std.Random.DefaultPrng.init(0x5EED_2424);
    const rng = prng.random();

    for (fixtures) |fx| {
        const raw_len = try std.base64.standard.Decoder.calcSizeForSlice(fx.b64);
        const raw = try gpa.alloc(u8, raw_len);
        defer gpa.free(raw);
        try std.base64.standard.Decoder.decode(raw, fx.b64);

        // 1. Cut at every length up to 64, then strided cuts across the rest of the file.
        var cut: usize = 0;
        while (cut < raw.len) {
            var d: Diagnostic = .{};
            const res = if (fx.is_png)
                decodePngWithOptionsAlloc(ra.allocator(), raw[0..cut], .{}, &d)
            else
                decodeJpegWithOptionsAlloc(ra.allocator(), raw[0..cut], .{}, &d);
            if (res) |*img_val| {
                var img = img_val.*;
                try std.testing.expectEqual(@as(usize, img.width) * @as(usize, img.height) * 3, img.rgb.len);
                img.deinit(ra.allocator());
            } else |err| switch (err) {
                error.OutOfMemory => return err,
                error.UnsupportedImageUri,
                error.UnsupportedImageFormat,
                error.ImageTooLarge,
                error.InvalidImageData,
                => {},
            }
            try std.testing.expectEqual(@as(usize, 0), budget.currentTotalUsed());
            cut += if (cut < 64) 1 else @max(@as(usize, 1), raw.len / 32);
        }

        // 2. Fixed-seed deterministic byte mutations (single/multi-byte flips and 0xFF marker injections).
        const mutated = try gpa.alloc(u8, raw.len);
        defer gpa.free(mutated);
        for (0..96) |_| {
            @memcpy(mutated, raw);
            const flips = 1 + rng.uintLessThan(usize, 4);
            for (0..flips) |_| {
                const idx = rng.uintLessThan(usize, mutated.len);
                const mode = rng.uintLessThan(u8, 3);
                mutated[idx] = switch (mode) {
                    0 => mutated[idx] ^ (@as(u8, 1) << rng.int(u3)),
                    1 => 0xFF,
                    else => rng.int(u8),
                };
            }
            var d: Diagnostic = .{};
            const res = if (fx.is_png)
                decodePngWithOptionsAlloc(ra.allocator(), mutated, .{}, &d)
            else
                decodeJpegWithOptionsAlloc(ra.allocator(), mutated, .{}, &d);
            if (res) |*img_val| {
                var img = img_val.*;
                try std.testing.expect(img.width >= 1 and img.width <= MAX_IMAGE_DIM);
                try std.testing.expect(img.height >= 1 and img.height <= MAX_IMAGE_DIM);
                try std.testing.expectEqual(@as(usize, img.width) * @as(usize, img.height) * 3, img.rgb.len);
                img.deinit(ra.allocator());
            } else |err| switch (err) {
                error.OutOfMemory => return err,
                error.UnsupportedImageUri,
                error.UnsupportedImageFormat,
                error.ImageTooLarge,
                error.InvalidImageData,
                => {},
            }
            try std.testing.expectEqual(@as(usize, 0), budget.currentTotalUsed());
        }
    }
}

test "media: unpadded base64 data URIs decode identically and malformed lengths are refused" {
    const gpa = std.testing.allocator;

    // 1. Padded with '=' (len % 4 == 3 once '=' is stripped).
    const png_padded = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAMAAADD/I+4AAAABlBMVEULFiEsN0IBDNx5AAAAC0lEQVR4nGNgZAAAAAUAAtFmM3gAAAAASUVORK5CYII=";
    try std.testing.expect(std.mem.endsWith(u8, png_padded, "="));
    const png_unpadded = std.mem.trimEnd(u8, png_padded, "=");
    try std.testing.expectEqual(@as(usize, 3), png_unpadded.len % 4);

    const uri_padded = "data:image/png;base64," ++ png_padded;
    const uri_unpadded = try std.fmt.allocPrint(gpa, "data:image/png;base64,{s}", .{png_unpadded});
    defer gpa.free(uri_unpadded);

    var diag1: Diagnostic = .{};
    var img_padded = try decodeDataUriImageAlloc(gpa, uri_padded, &diag1);
    defer img_padded.deinit(gpa);
    var diag2: Diagnostic = .{};
    var img_unpadded = try decodeDataUriImageAlloc(gpa, uri_unpadded, &diag2);
    defer img_unpadded.deinit(gpa);

    try std.testing.expectEqual(img_padded.width, img_unpadded.width);
    try std.testing.expectEqual(img_padded.height, img_unpadded.height);
    try std.testing.expectEqual(img_padded.hash64, img_unpadded.hash64);
    try std.testing.expectEqualSlices(u8, img_padded.rgb, img_unpadded.rgb);

    // 2. Unpadded JPEG fixtures and explicit len % 4 == 2 coverage (bytes % 3 == 1).
    const all_b64 = [_]struct { mime: []const u8, b64: []const u8 }{
        .{ .mime = "image/jpeg", .b64 = PILLOW_JPG_444_17X17_B64 },
        .{ .mime = "image/jpeg", .b64 = PILLOW_JPG_422_17X17_B64 },
        .{ .mime = "image/jpeg", .b64 = PILLOW_JPG_420_17X17_B64 },
        .{ .mime = "image/jpeg", .b64 = PILLOW_JPG_GRAY_17X17_B64 },
    };
    var saw_mod2 = false;
    for (all_b64) |fx| {
        const unpad = std.mem.trimEnd(u8, fx.b64, "=");
        if (unpad.len % 4 == 2) saw_mod2 = true;
        const u_pad = try std.fmt.allocPrint(gpa, "data:{s};base64,{s}", .{ fx.mime, fx.b64 });
        defer gpa.free(u_pad);
        const u_unpad = try std.fmt.allocPrint(gpa, "data:{s};base64,{s}", .{ fx.mime, unpad });
        defer gpa.free(u_unpad);

        var dp: Diagnostic = .{};
        var ip = try decodeDataUriImageAlloc(gpa, u_pad, &dp);
        defer ip.deinit(gpa);
        var du: Diagnostic = .{};
        var iu = try decodeDataUriImageAlloc(gpa, u_unpad, &du);
        defer iu.deinit(gpa);
        try std.testing.expectEqual(ip.hash64, iu.hash64);
        try std.testing.expectEqualSlices(u8, ip.rgb, iu.rgb);
    }
    if (!saw_mod2) {
        // Insert a valid COM marker after SOI so total byte length % 3 == 1 (unpadded base64 len % 4 == 2).
        const jpg_raw_len = try std.base64.standard.Decoder.calcSizeForSlice(PILLOW_JPG_GRAY_17X17_B64);
        const jpg_raw = try gpa.alloc(u8, jpg_raw_len);
        defer gpa.free(jpg_raw);
        try std.base64.standard.Decoder.decode(jpg_raw, PILLOW_JPG_GRAY_17X17_B64);
        // Add COM marker(s) so total_len % 3 == 1 (base64 ends in "==" -> unpadded len % 4 == 2).
        const extra_data: usize = switch ((jpg_raw.len + 4) % 3) {
            1 => 0,
            0 => 1,
            2 => 2,
            else => unreachable,
        };
        const com_len: usize = 4 + extra_data;
        const mod_jpg = try gpa.alloc(u8, jpg_raw.len + com_len);
        defer gpa.free(mod_jpg);
        @memcpy(mod_jpg[0..2], jpg_raw[0..2]); // SOI
        mod_jpg[2] = 0xFF;
        mod_jpg[3] = 0xFE; // COM
        const seg_len: u16 = @intCast(2 + extra_data);
        mod_jpg[4] = @intCast(seg_len >> 8);
        mod_jpg[5] = @intCast(seg_len & 0xFF);
        @memset(mod_jpg[6 .. 6 + extra_data], 'x');
        @memcpy(mod_jpg[2 + com_len ..], jpg_raw[2..]);
        try std.testing.expectEqual(@as(usize, 1), mod_jpg.len % 3);

        const b64_enc = try gpa.alloc(u8, std.base64.standard_no_pad.Encoder.calcSize(mod_jpg.len));
        defer gpa.free(b64_enc);
        _ = std.base64.standard_no_pad.Encoder.encode(b64_enc, mod_jpg);
        try std.testing.expectEqual(@as(usize, 2), b64_enc.len % 4);

        const u_mod2 = try std.fmt.allocPrint(gpa, "data:image/jpeg;base64,{s}", .{b64_enc});
        defer gpa.free(u_mod2);
        var d2: Diagnostic = .{};
        var img_mod2 = try decodeDataUriImageAlloc(gpa, u_mod2, &d2);
        defer img_mod2.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 17), img_mod2.width);
        try std.testing.expectEqual(@as(u32, 17), img_mod2.height);
    }

    // 3. Invalid base64 length (len % 4 == 1) and partial '=' padding on unpadded length must fail.
    var bad_diag: Diagnostic = .{};
    try std.testing.expectError(error.InvalidImageData, decodeDataUriImageAlloc(gpa, "data:image/png;base64,A", &bad_diag));
    const partial_pad = try std.fmt.allocPrint(gpa, "data:image/png;base64,{s}=", .{png_unpadded[0 .. png_unpadded.len - 1]});
    defer gpa.free(partial_pad);
    try std.testing.expectError(error.InvalidImageData, decodeDataUriImageAlloc(gpa, partial_pad, &bad_diag));
}

test "media: PNG zlib stream truncated before Adler-32 trailer is refused" {
    const gpa = std.testing.allocator;
    const b64 = TEST_1X1_RED_PNG_URI["data:image/png;base64,".len..];
    const raw_len = try std.base64.standard.Decoder.calcSizeForSlice(b64);
    const raw = try gpa.alloc(u8, raw_len);
    defer gpa.free(raw);
    try std.base64.standard.Decoder.decode(raw, b64);

    // Strip 1, 2, 3, and 4 bytes from the end of the IDAT zlib payload (inside/before the 4-byte
    // Adler-32 trailer) while keeping valid PNG chunk framing and recomputed chunk CRCs.
    for ([_]usize{ 1, 2, 3, 4 }) |drop| {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        try out.appendSlice(gpa, raw[0..8]);
        var pos: usize = 8;
        var saw_idat = false;
        while (pos + 12 <= raw.len) {
            const chunk_len = std.mem.readInt(u32, raw[pos..][0..4], .big);
            const chunk_type = raw[pos + 4 ..][0..4];
            const chunk_data = raw[pos + 8 ..][0..chunk_len];
            if (std.mem.eql(u8, chunk_type, "IDAT")) {
                saw_idat = true;
                try std.testing.expect(chunk_data.len > drop);
                const trunc = chunk_data[0 .. chunk_data.len - drop];
                var len_be: [4]u8 = undefined;
                std.mem.writeInt(u32, &len_be, @intCast(trunc.len), .big);
                try out.appendSlice(gpa, &len_be);
                try out.appendSlice(gpa, chunk_type);
                try out.appendSlice(gpa, trunc);
                var crc = std.hash.Crc32.init();
                crc.update(chunk_type);
                crc.update(trunc);
                var crc_be: [4]u8 = undefined;
                std.mem.writeInt(u32, &crc_be, crc.final(), .big);
                try out.appendSlice(gpa, &crc_be);
            } else {
                try out.appendSlice(gpa, raw[pos .. pos + 12 + chunk_len]);
            }
            pos += 12 + chunk_len;
        }
        try std.testing.expect(saw_idat);

        var budget = request_memory.RequestMemoryBudget.initBytes(256 * 1024, 512 * 1024, 256 * 1024);
        var ra = request_memory.RequestAllocator.init(gpa, &budget);
        var d: Diagnostic = .{};
        try std.testing.expectError(error.InvalidImageData, decodePngWithOptionsAlloc(ra.allocator(), out.items, .{}, &d));
        try std.testing.expectEqual(@as(usize, 0), budget.currentTotalUsed());
    }
}
