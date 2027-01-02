// SPDX-License-Identifier: Apache-2.0
//! What a public SSH key and its fingerprint look like. No file, no process and no trust: `trust.zig` decides
//! which key may sign, and `manifest.zig` only reads keys.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const Error = error{ OutOfMemory, InvalidSshKey };

test "error-path: validateSshPubKeyWireBlob, computeSshKeyFingerprintAlloc" {
    const blob = "AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f";
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator) !void {
            try validateSshPubKeyWireBlob(a, "ssh-ed25519", blob);
            const fp = try computeSshKeyFingerprintAlloc(a, "ssh-ed25519", blob);
            defer a.free(fp);
            try std.testing.expect(isValidSshSha256Fingerprint(fp));
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
    try std.testing.expectError(error.InvalidSshKey, validateSshPubKeyWireBlob(std.testing.allocator, "ssh-rsa", blob));
    try std.testing.expectError(error.InvalidSshKey, validateSshPubKeyWireBlob(std.testing.allocator, "ssh-ed25519", blob[0 .. blob.len - 4]));
}

pub fn isValidSshSha256Fingerprint(fp: []const u8) bool {
    if (!std.mem.startsWith(u8, fp, "SHA256:")) return false;
    const body = fp["SHA256:".len..];
    if (body.len < 32 or body.len > 64) return false;
    for (body) |c| {
        const ok = (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or c == '+' or c == '/' or c == '=';
        if (!ok) return false;
    }
    return true;
}

pub fn isSupportedSshKeyType(kt: []const u8) bool {
    return std.mem.eql(u8, kt, "ssh-ed25519") or
        std.mem.eql(u8, kt, "ssh-rsa") or
        std.mem.eql(u8, kt, "ecdsa-sha2-nistp256") or
        std.mem.eql(u8, kt, "ecdsa-sha2-nistp384") or
        std.mem.eql(u8, kt, "ecdsa-sha2-nistp521") or
        std.mem.eql(u8, kt, "sk-ssh-ed25519@openssh.com") or
        std.mem.eql(u8, kt, "sk-ecdsa-sha2-nistp256@openssh.com");
}

pub fn isBase64Blob(s: []const u8) bool {
    if (s.len < 16 or s.len > 16384) return false;
    for (s) |c| {
        const ok = (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or c == '+' or c == '/' or c == '=';
        if (!ok) return false;
    }
    return true;
}

fn readSshWireString(buf: []const u8, pos: *usize) ?[]const u8 {
    if (buf.len - pos.* < 4) return null;
    const len: usize = std.mem.readInt(u32, buf[pos.*..][0..4], .big);
    pos.* += 4;
    if (buf.len - pos.* < len) return null;
    const out = buf[pos.* .. pos.* + len];
    pos.* += len;
    return out;
}

const B64_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn b64Val(c: u8) ?u6 {
    return switch (c) {
        'A'...'Z' => @intCast(c - 'A'),
        'a'...'z' => @intCast(c - 'a' + 26),
        '0'...'9' => @intCast(c - '0' + 52),
        '+' => 62,
        '/' => 63,
        else => null,
    };
}

/// Strict RFC 4648 standard Base64 decoder (checks multiple-of-4 length, canonical zero
/// padding bits, and bounds without invoking `std.base64`).
fn base64DecodeStandardAlloc(a: Allocator, src: []const u8) Error![]u8 {
    if (src.len < 4 or src.len % 4 != 0) return error.InvalidSshKey;
    const pad: usize = if (src[src.len - 1] == '=')
        (if (src[src.len - 2] == '=') @as(usize, 2) else @as(usize, 1))
    else
        0;
    const out_len = (src.len / 4) * 3 - pad;
    if (out_len < 12 or out_len > 16384) return error.InvalidSshKey;
    const out = try a.alloc(u8, out_len);
    errdefer a.free(out);

    var si: usize = 0;
    var di: usize = 0;
    while (si < src.len) : (si += 4) {
        const is_last = (si + 4 == src.len);
        const c0 = src[si];
        const c1 = src[si + 1];
        const c2 = src[si + 2];
        const c3 = src[si + 3];
        const v0: u32 = b64Val(c0) orelse return error.InvalidSshKey;
        const v1: u32 = b64Val(c1) orelse return error.InvalidSshKey;
        if (is_last and pad == 2) {
            if (c2 != '=' or c3 != '=') return error.InvalidSshKey;
            if ((v1 & 0x0f) != 0) return error.InvalidSshKey;
            out[di] = @intCast((v0 << 2) | (v1 >> 4));
            di += 1;
        } else if (is_last and pad == 1) {
            const v2: u32 = b64Val(c2) orelse return error.InvalidSshKey;
            if (c3 != '=') return error.InvalidSshKey;
            if ((v2 & 0x03) != 0) return error.InvalidSshKey;
            out[di] = @intCast((v0 << 2) | (v1 >> 4));
            out[di + 1] = @intCast(((v1 & 0x0f) << 4) | (v2 >> 2));
            di += 2;
        } else {
            const v2: u32 = b64Val(c2) orelse return error.InvalidSshKey;
            const v3: u32 = b64Val(c3) orelse return error.InvalidSshKey;
            out[di] = @intCast((v0 << 2) | (v1 >> 4));
            out[di + 1] = @intCast(((v1 & 0x0f) << 4) | (v2 >> 2));
            out[di + 2] = @intCast(((v2 & 0x03) << 6) | v3);
            di += 3;
        }
    }
    return out;
}

fn base64EncodeStandardNoPad32(digest: *const [32]u8) [43]u8 {
    var out: [43]u8 = undefined;
    var si: usize = 0;
    var di: usize = 0;
    while (si < 30) : (si += 3) {
        const b0: u32 = digest[si];
        const b1: u32 = digest[si + 1];
        const b2: u32 = digest[si + 2];
        out[di] = B64_ALPHA[(b0 >> 2) & 0x3f];
        out[di + 1] = B64_ALPHA[((b0 & 0x03) << 4) | (b1 >> 4)];
        out[di + 2] = B64_ALPHA[((b1 & 0x0f) << 2) | (b2 >> 6)];
        out[di + 3] = B64_ALPHA[b2 & 0x3f];
        di += 4;
    }
    const r0: u32 = digest[30];
    const r1: u32 = digest[31];
    out[40] = B64_ALPHA[(r0 >> 2) & 0x3f];
    out[41] = B64_ALPHA[((r0 & 0x03) << 4) | (r1 >> 4)];
    out[42] = B64_ALPHA[(r1 & 0x0f) << 2];
    return out;
}

/// Base64-decodes an OpenSSH public-key blob and validates its RFC 4253 / PROTOCOL.u2f
/// wire structure against `key_type` (rejecting invalid base64, mismatched wire type,
/// truncated fields, wrong Ed25519 key length, and trailing garbage).
fn decodeAndValidateSshPubKeyWireAlloc(
    a: Allocator,
    key_type: []const u8,
    key_blob_b64: []const u8,
) Error![]u8 {
    if (!isSupportedSshKeyType(key_type) or !isBase64Blob(key_blob_b64)) {
        return error.InvalidSshKey;
    }
    const decoded = try base64DecodeStandardAlloc(a, key_blob_b64);
    errdefer a.free(decoded);

    var pos: usize = 0;
    const wire_type = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
    if (!std.mem.eql(u8, wire_type, key_type)) return error.InvalidSshKey;

    if (std.mem.eql(u8, key_type, "ssh-ed25519")) {
        const pk = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
        if (pk.len != 32) return error.InvalidSshKey;
    } else if (std.mem.eql(u8, key_type, "ssh-rsa")) {
        const e = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
        const n = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
        if (e.len == 0 or n.len == 0) return error.InvalidSshKey;
    } else if (std.mem.startsWith(u8, key_type, "ecdsa-sha2-")) {
        const want_curve = key_type["ecdsa-sha2-".len..];
        const curve = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
        const q = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
        if (!std.mem.eql(u8, curve, want_curve) or q.len == 0) return error.InvalidSshKey;
    } else if (std.mem.eql(u8, key_type, "sk-ssh-ed25519@openssh.com")) {
        const pk = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
        const app = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
        if (pk.len != 32 or app.len == 0) return error.InvalidSshKey;
    } else if (std.mem.eql(u8, key_type, "sk-ecdsa-sha2-nistp256@openssh.com")) {
        const curve = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
        const q = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
        const app = readSshWireString(decoded, &pos) orelse return error.InvalidSshKey;
        if (!std.mem.eql(u8, curve, "nistp256") or q.len == 0 or app.len == 0) return error.InvalidSshKey;
    } else {
        return error.InvalidSshKey;
    }

    if (pos != decoded.len) return error.InvalidSshKey;
    return decoded;
}

/// Validates that `key_blob_b64` decodes as a well-formed OpenSSH public key of `key_type`.
pub fn validateSshPubKeyWireBlob(
    a: Allocator,
    key_type: []const u8,
    key_blob_b64: []const u8,
) Error!void {
    const decoded = try decodeAndValidateSshPubKeyWireAlloc(a, key_type, key_blob_b64);
    a.free(decoded);
}

/// Computes the OpenSSH `SHA256:<unpadded-base64>` fingerprint of a validated public-key blob
/// (identical to `ssh-keygen -lf` without spawning a subprocess).
pub fn computeSshKeyFingerprintAlloc(
    a: Allocator,
    key_type: []const u8,
    key_blob_b64: []const u8,
) Error![]u8 {
    const decoded = try decodeAndValidateSshPubKeyWireAlloc(a, key_type, key_blob_b64);
    defer a.free(decoded);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(decoded, &digest, .{});
    const b64 = base64EncodeStandardNoPad32(&digest);
    const out = try a.alloc(u8, "SHA256:".len + b64.len);
    @memcpy(out[0.."SHA256:".len], "SHA256:");
    @memcpy(out["SHA256:".len..], &b64);
    return out;
}
