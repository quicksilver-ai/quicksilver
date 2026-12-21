// SPDX-License-Identifier: Apache-2.0

//! Compiled-in SHA-256 allowlist for chat templates (D4).
//!
//! Only templates whose raw UTF-8 SHA-256 digest appears here are accepted by `qt_tpl_open`.
//! Each entry is verified byte-for-byte against pinned HuggingFace `transformers.apply_chat_template`
//! with 100% reachable branch coverage by `scripts/quicktok/gen_golden.py` and replayed through
//! the Zig wrapper by `zig build quicktok-golden-test`.

use sha2::{Digest, Sha256};

#[allow(dead_code)]
pub struct AllowlistedTemplate {
    pub id: &'static str,
    pub revision: &'static str,
    pub license: &'static str,
    pub sha256_hex: &'static str,
}

/// Initial Apache-2.0 allowlist (PR 2/3). Gated repos wait for CI secret + approval (#783).
pub const ALLOWLIST: &[AllowlistedTemplate] = &[
    AllowlistedTemplate {
        id: "Qwen/Qwen3-0.6B",
        revision: "c1899de289a04d12100db370d81485cdf75e47ca",
        license: "Apache-2.0",
        sha256_hex: "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
    },
    AllowlistedTemplate {
        id: "Qwen/Qwen3.5-0.8B",
        revision: "2fc06364715b967f1860aea9cf38778875588b17",
        license: "Apache-2.0",
        sha256_hex: "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    },
    AllowlistedTemplate {
        id: "HuggingFaceTB/SmolLM2-135M-Instruct",
        revision: "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        license: "Apache-2.0",
        sha256_hex: "872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788",
    },
    AllowlistedTemplate {
        id: "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        revision: "fe8a4ea1ffedaf415f4da2f062534de366a451e6",
        license: "Apache-2.0",
        sha256_hex: "66291cf0045c2425a3a667cf3cbb7af2b11f09e025c02f97245323ab79119362",
    },
];

pub fn sha256_hex(bytes: &[u8]) -> [u8; 64] {
    let digest = Sha256::digest(bytes);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (i, &b) in digest.iter().enumerate() {
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    out
}

pub fn is_valid_sha256_hex(bytes: &[u8]) -> bool {
    bytes.len() == 64 && bytes.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn is_allowlisted(hex: &[u8; 64]) -> bool {
    ALLOWLIST.iter().any(|entry| entry.sha256_hex.as_bytes() == hex)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn allowlist_entries_are_nonempty_valid_and_unique() {
        assert!(!ALLOWLIST.is_empty(), "ALLOWLIST must not be empty");
        let mut seen = HashSet::new();
        for entry in ALLOWLIST {
            assert!(
                is_valid_sha256_hex(entry.sha256_hex.as_bytes()),
                "invalid sha256_hex for {}: {:?}",
                entry.id,
                entry.sha256_hex
            );
            assert!(
                seen.insert(entry.sha256_hex),
                "duplicate sha256_hex in ALLOWLIST: {}",
                entry.sha256_hex
            );
        }
    }
}
