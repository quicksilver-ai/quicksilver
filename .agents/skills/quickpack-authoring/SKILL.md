---
name: quickpack-authoring
description: >-
  Author, adapt, patch, inspect, and publish `qpk` (Quickpack) packages across
  macOS and Linux: `quickpack.yaml` schemas (`lib`, `model`, `backend`,
  `kernel`, `weight`, `asset`, `bin:`), `{ext}` entrypoints, `optional: true`
  weights, upstream `adapter:` overlays, safe `.patch` files, `qpk inspect`,
  license/notice/citation gates, and signed `qpk publish --check|--apply`.
---

# Quickpack (`qpk`) Package Authoring & Publishing Guide

Use this skill when creating or maintaining a `quickpack.yaml` package, vendoring an upstream repository with `adapter:`, applying dependency patches, inspecting C ABI bindings, or publishing releases with `qpk publish`.

---

## 1. Canonical Package Layout

```text
my-package/
├── quickpack.yaml          # Package metadata, entrypoints, deps, weights, scripts, bin
├── quickpack.lock          # Committed lockfile (`qpk lock` after every manifest change)
├── build.zig               # Build system (Zig, Cargo, CMake, or Make)
├── include/my_pkg.h        # Public C11 header (when exporting native C symbols)
├── src/                    # Implementation
├── recipes/<backend>/      # Optional schema-2 qsrv serving recipes (model packages)
├── chat_template.jinja     # Optional fallback chat template (model packages)
└── LICENSE                 # SPDX-recognizable license file
```

---

## 2. Manifest Rules (`quickpack.yaml`)

- **Strict YAML 1.2 subset (`qsyaml`)**: no tabs, no duplicate keys.
- **Required `package:` fields**: `name`, `version` (SemVer), `kind` (`lib`, `backend`, `kernel`, `model`, `weight`, or `asset`), `license` (an SPDX ID or expression; in `quicksilver-ai` repositories it names `Apache-2.0` and, joined with `AND`, the license of every file from somebody else: `MIT`, `BSD-3-Clause` or `PSF-2.0`. `qpk publish` compares it with the files and wants the text of each of these licenses, with its copyright line, in the package's `NOTICE`), and `header` (relative path to public C header whenever exporting native symbols).
- **Non-standalone internal packages**: set `package.standalone: false` if a package only builds inside its monorepo (`qpk` refuses standalone install and points callers to `source_only: true`).
- **Cross-platform `entrypoints:`**:
  - Always use `{ext}` in `library:` (`zig-out/lib/libfoo{ext}` -> `.dylib` on macOS, `.so` on Linux).
  - Declare explicit `symbol` (and `shutdown_symbol` when applicable) and `build` per endpoint (`default`, `metal`, `cuda`, etc.):
    - Model engines: `symbol: qs_engine_plugin_init_v2`
    - GPU backends: `symbol: qs_backend_plugin_init_v3`
- **CLI binaries (`bin:`)**: map command name -> relative path to an executable regular file. User-global installs (`qpk i` outside a project or with `-g`) link these into `~/.local/bin` (or `$QPK_INSTALL_DIR`). Never use reserved names (`qpk-env`, `qpk-env.fish`, `env`, `env.fish`).
- **Optional large weights (`weights:`)**:
  - Mark `optional: true`, declare `size:` and per-file SHA-256 `files:` maps, and add `endpoints: [...]` when backend-specific.
  - Users fetch on demand with `qpk i --weight <name>` and remove with `qpk uninstall --weight <name>`.
- **Always commit `quickpack.lock`**: run `qpk lock` after every `quickpack.yaml` change (including version bumps). `qpk publish --check` checks the lock.

---

## 3. Adapting & Patching Upstream Dependencies

- **Upstream adapters (`adapter:` / `qpk adapt`)**:
  - Run `qpk adapt <dir> [--write]` to synthesize a manifest for a non-Quicksilver repo (Cargo, CMake, Make, Zig, or raw C ABI).
  - Commit adapter overlay YAML files and shims inside your package (never rely on files in the consumer's project).
  - The `env:` of an adapter that a package declares cannot override toolchain/loader/cache variables (`PATH`, `HOME`, `DEVELOPER_DIR`, `GIT_*`, `ZIG_*`). The adapters of your own project can set `PATH` and `DEVELOPER_DIR`; no adapter can set `GIT_CONFIG_*`, and qpk sets `HOME`, `TMPDIR` and the Zig cache folders of every build itself.
  - Use `endpoints: [cuda]` / `endpoints: [metal]` to skip platform-specific dependencies cleanly on non-matching hosts.
- **Safe dependency patches (`patches:`)**:
  - Use pure-Zig unified `.patch` diffs or `{ replace: target/file, path: patches/file }` overlays committed inside your package.
  - Every patch and post-patch tree is scanned by `qpk scan` and pinned in `quickpack.lock`; path traversal (`..`, leading `/`, `.git/`, symlinks) is refused fail-closed.

---

## 4. ABI Inspection, License Gates & Publishing

```sh
# 1. Inspect exported C symbols & header docs without dlopen or nm
qpk inspect > bindings.json
qpk inspect --format md > BINDINGS.md

# 2. Paranoid security scan, lock hash check, and SPDX license policy
qpk scan .quickpack
qpk verify
qpk licenses
qpk notices --write
qpk citations --write

# 3. Check that the last commit can be published. Uploads nothing and makes no tag.
qpk publish --check

# 4. Make only the local version tags; prints the `git push` command
qpk publish --apply --tag-only
```

`qpk publish --apply` without `--tag-only` publishes: it makes the signed tag and the GitHub release, and uploads the files with `gh`. Run it only when you mean to release ([QUICKPACK-AUTHORING.md](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-AUTHORING.md#publish)). With qpk 0.7.1 or newer, `--register` also lists the repository on qsrv.ai after the release ([steps](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-AUTHORING.md#list-your-packages-on-qsrvai)).

- **Security scan**: `qpk publish` refuses files that a package may not have (symlinks, undeclared native binaries, pickle weights, spoofed weights). Suspicious words in a file are only warnings, so `security.waive:` in `quickpack.yaml` has no effect; do not add it.
- **Signing & publisher trust**: configure publisher signing with `qpk key generate <name>`, `qpk key select <name>` and `qpk config set publish.sign true`, and verify third-party publisher fingerprints out-of-band before `qpk trust add`.
- **Keys of dependencies**: a GitHub dependency of another publisher with a `version:` needs `publisher_key: ssh-ed25519 AAAA...` in its entry and `schema: 2` at the top of the file, or `qpk publish` stops. `qpk add` writes both if the user trusts the publisher. Never copy the key from the release alone ([rules](https://github.com/quicksilver-ai/quicksilver/blob/main/docs/QUICKPACK-AUTHORING.md#name-the-keys-of-your-dependencies)).

Related: `qpk-simple`, `quickpack`, `quickengine-authoring`, `quickbackend-authoring`, `quicksilver-dev`.
