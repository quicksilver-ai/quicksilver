// SPDX-License-Identifier: Apache-2.0

//! Compiled-in SHA-256 allowlist for chat templates (D4) and `{% generation %}`
//! refusal pre-scan (D5).
//!
//! Single source of truth checked by `Template.open*` and verified 1-to-1 against
//! `golden_manifest.json` by `quicktok-golden-test`.

const std = @import("std");

pub const AllowlistedTemplate = struct {
    id: []const u8,
    revision: []const u8,
    license: []const u8,
    sha256_hex: *const [64]u8,
};

/// Pinned Apache-2.0 allowlist (D4). Every entry is verified byte-for-byte against
/// HuggingFace `transformers.apply_chat_template` with 100% reachable branch coverage.
pub const ALLOWLIST = [_]AllowlistedTemplate{
    .{
        .id = "Qwen/Qwen3-0.6B",
        .revision = "c1899de289a04d12100db370d81485cdf75e47ca",
        .license = "Apache-2.0",
        .sha256_hex = "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
    },
    .{
        .id = "Qwen/Qwen3.5-0.8B",
        .revision = "2fc06364715b967f1860aea9cf38778875588b17",
        .license = "Apache-2.0",
        .sha256_hex = "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    },
    .{
        .id = "HuggingFaceTB/SmolLM2-135M-Instruct",
        .revision = "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        .license = "Apache-2.0",
        .sha256_hex = "872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788",
    },
    .{
        .id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        .revision = "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
        .license = "Apache-2.0",
        .sha256_hex = "66291cf0045c2425a3a667cf3cbb7af2b11f09e025c02f97245323ab79119362",
    },
};

pub fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

pub fn isHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

pub fn isAllowlistedHex(hex: *const [64]u8) bool {
    for (ALLOWLIST) |entry| {
        if (std.mem.eql(u8, entry.sha256_hex, hex)) return true;
    }
    return false;
}

pub fn isAllowlisted(template_bytes: []const u8, sha_out: ?*[64]u8) bool {
    const hex = sha256Hex(template_bytes);
    if (sha_out) |dst| dst.* = hex;
    return isAllowlistedHex(&hex);
}

/// Reject Jinja `{% generation %}` / `{%- generation %}` tags (D5).
pub fn hasGenerationBlock(tpl: []const u8) bool {
    var i: usize = 0;
    while (i + 2 < tpl.len) : (i += 1) {
        if (tpl[i] == '{' and tpl[i + 1] == '%') {
            var j = i + 2;
            if (j < tpl.len and (tpl[j] == '-' or tpl[j] == '+')) j += 1;
            while (j < tpl.len and std.ascii.isWhitespace(tpl[j])) : (j += 1) {}
            const rest = tpl[j..];
            if (std.mem.startsWith(u8, rest, "generation")) {
                const after: u8 = if (rest.len > "generation".len) rest["generation".len] else ' ';
                if (std.ascii.isWhitespace(after) or after == '%' or after == '-' or after == '+') {
                    return true;
                }
            }
        }
    }
    return false;
}
