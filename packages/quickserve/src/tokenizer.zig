//! Single-owner tokenizer bridge for `quickserve` (QS-2, #782).
//!
//! Delegates directly to the opened `EngineHost` when `host.ownsTokenizer()`
//! (`info.caps.owns_tokenizer` + `tokenize` + `token_bytes`) is declared, and fails
//! closed with `error.TokenizerUnavailable` when the engine does not own a tokenizer.

const std = @import("std");
const engine_host = @import("engine_host.zig");

const Allocator = std.mem.Allocator;

pub const TokenizerError = error{
    TokenizerUnavailable,
};

pub const Tokenizer = struct {
    engine: *const engine_host.EngineHost,

    /// Resolve the single active tokenizer from `host`.
    /// Fails closed with `error.TokenizerUnavailable` if `host.ownsTokenizer()` is false.
    pub fn init(host: *const engine_host.EngineHost) TokenizerError!Tokenizer {
        if (!host.ownsTokenizer()) {
            return error.TokenizerUnavailable;
        }
        return .{ .engine = host };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.* = undefined;
    }

    pub fn encodeAlloc(
        self: *const Tokenizer,
        allocator: Allocator,
        text: []const u8,
        specials: bool,
    ) ![]u32 {
        return self.engine.tokenizeAlloc(allocator, text, specials);
    }

    pub fn tokenBytes(self: *const Tokenizer, token_id: u32) ?[]const u8 {
        return self.engine.tokenBytes(token_id);
    }
};
