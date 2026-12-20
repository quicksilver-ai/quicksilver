// SPDX-License-Identifier: Apache-2.0

//! Build script deriving `QT_TOKENIZERS_VERSION` and verifying the resolved `onig`
//! regex backend directly from `Cargo.lock` so `qt_info()` always reports the actual
//! built crate rather than a hand-written constant.

use std::fs;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let lock_path = manifest_dir.join("Cargo.lock");
    println!("cargo:rerun-if-changed={}", lock_path.display());

    let lock = fs::read_to_string(&lock_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", lock_path.display()));

    let mut tok_version: Option<String> = None;
    let mut tok_has_onig_dep = false;
    let mut onig_present = false;

    for block in lock.split("[[package]]").skip(1) {
        let mut name: Option<&str> = None;
        let mut version: Option<&str> = None;
        let mut in_deps = false;
        let mut has_onig = false;

        for raw_line in block.lines() {
            let line = raw_line.trim();
            if line.starts_with("name = \"") && line.ends_with('"') {
                name = Some(&line["name = \"".len()..line.len() - 1]);
            } else if line.starts_with("version = \"") && line.ends_with('"') {
                version = Some(&line["version = \"".len()..line.len() - 1]);
            } else if line == "dependencies = [" {
                in_deps = true;
            } else if in_deps {
                if line == "]" {
                    in_deps = false;
                } else if line.starts_with("\"onig\"") || line.starts_with("\"onig ") {
                    has_onig = true;
                }
            }
        }

        match name {
            Some("tokenizers") => {
                if tok_version.is_some() {
                    panic!("Cargo.lock contains multiple `tokenizers` packages; expected exactly one");
                }
                tok_version = version.map(str::to_string);
                tok_has_onig_dep = has_onig;
            }
            Some("onig") => {
                onig_present = true;
            }
            _ => {}
        }
    }

    let ver = tok_version.expect("Cargo.lock is missing the `tokenizers` package");
    assert!(
        tok_has_onig_dep && onig_present,
        "Cargo.lock `tokenizers` package must depend on `onig` regex backend"
    );

    println!("cargo:rustc-env=QT_TOKENIZERS_VERSION={ver}");
    println!("cargo:rustc-env=QT_REGEX_BACKEND=onig");
}
