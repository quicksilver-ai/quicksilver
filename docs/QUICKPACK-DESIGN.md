# Quickpack package manager design

**Proposal against qpk 0.6.0.** Quickpack turns project intent into a verified installation for one endpoint. Quickdevice supplies capability facts. The runtime owns execution. A failed update must leave the previous installation usable, and a reviewer must be able to reconstruct why each dependency, patch and entrypoint was selected.

## Plan before mutation

Route install, update and recipe application through one planner in [main.zig](../packages/quickpack/src/main.zig). Read `quickpack.yaml`, the existing lock, endpoint, device profile and ordered recipes once. Keep overrides in memory. Have `resolve` explain the same plan without installing or running code.

Validate the Quickdevice profile schema. Unknown capabilities cannot satisfy required predicates. Apply matching project recipes in declaration order, then explicit recipes in CLI order. Later scalar overrides win. Append patches in order and reject conflicting replacements. Report each winning value and its origin. Preserve [manifest.zig](../packages/quickpack/src/manifest.zig) lookup within each entrypoint map, trying the exact endpoint, successively shorter hyphen prefixes and finally `default`. Reject incompatible OS, architecture, runtime ABI or device requirements even on fallback.

Normalize backend, GitHub, Git, Hugging Face, HTTPS and local path specs with their selected subdirectories. `backend:metal` normalizes to a GitHub spec of this repository with a fixed file subset, a build command and a default revision taken from the `qpk` build. The [QuickMetal README](../packages/backends/quickmetal/README.md#install-with-qpk) describes that spec. Resolve direct and transitive requirements together. Reuse satisfying pins on install. On named update, unlock only requested packages and necessary dependencies, reporting collateral changes. Select the highest compatible SemVer with deterministic tie breaking. Reject cycles and incompatible constraints with the dependency chains that introduced them.

## Lock and materialize

Extend `LockEntry` with separate source and prepared-tree digests. Preserve existing parent edges, commits, versions, patch hashes and install paths. Write a single-target version 2 lock: one `quickpack.lock` is bound to one endpoint, device, build mode and ordered recipe set by its `resolution` fingerprint (`qpk-resolution-v2`). A different target or changed inputs require a fresh resolution instead of a second grouped lock. Hash canonical manifest inputs, adapter contents, ordered recipes, relevant capability values and chosen entrypoints. Sort unordered maps and dependency lists. Exclude timestamps, credentials and host-specific absolute paths.

Proposed `--frozen` requires a complete matching plan and forbids lock writes or fresh resolution. Proposed `--offline` forbids network access including subprocess downloads. Builds are not run under an operating-system network sandbox: an approved build runs as the calling user with that user's operating system permissions, in a scrubbed environment containing `PATH`, declared adapter and recipe variables, and a disposable `HOME` and `TMPDIR`. Report missing objects by digest. Read legacy locks for inspection and reuse verified pins during explicit migration. Refuse unknown major formats and never silently regenerate a frozen lock.

In [fetcher.zig](../packages/quickpack/src/fetcher.zig), stage downloads privately. Pin immutable revisions, require trusted SHA-256 values for direct assets and snapshot local paths. Bound extraction size and reject escaping paths, unsafe links and duplicate normalized names. Before scanning or hashing, `admitTree` strips any git metadata entries matching `manifest.isGitMetadataSegment` (case-insensitive `.git` with trailing dots/spaces and `git~<digits>` as defence in depth for NTFS; non-ASCII HFS+ ignorable-codepoint aliases such as `.g\u200cit` are not matched because they are not aliases on APFS) through no-follow `fsopen` handles, and `verifyGeneration` refuses any slot containing one. Scan before adaptation, apply overlays and verified patches to a private copy, then rescan. Block scanner errors and HIGH findings. `qpk scan` is a heuristic text and pattern scanner, not a completeness guarantee: exit 0 is not a security verdict (row R28 in #239), and obfuscated payloads can evade its rules. Apply license policy to native and adapted dependencies alike. Setting `licenses.check: false` disables policy blocking while retaining SPDX detection, recorded license decisions and `THIRD_PARTY_NOTICES.md` attribution.

The current installer enables builds unless passed `--no-build`. Change this default for unapproved dependencies. Require local approval bound to prepared digest, command, environment and toolchain. A recipe cannot grant permission. Run approved builds with isolated writable output and no inherited secrets. Record output hashes in a machine-local receipt. Mark skipped required builds incomplete so `run` cannot load them.

## Activate and recover

Store verified packages as real sibling directories under `.quickpack/<kind>/<name>`, the flat project store described in [QUICKPACK-SUPPORT.md](QUICKPACK-SUPPORT.md). The earlier `.quickpack/objects/<sha256>` object store is superseded and not used. Assemble a generation containing its lock snapshot, receipt, notices and package paths. One `Generation` owner in [activation.zig](../packages/quickpack/src/activation.zig) manages crash recovery, publication and manifest updates: persist a journal naming the staged generation, atomically swap the live store, atomically commit the project lockfile, clear the journal, and write `quickpack.yaml` by temp file and rename only after a committed publish. Flush files and parent directories at each boundary.

Run one `qpk` command at a time per project and store; running two at once is unsupported and undetected. Every command runs crash recovery before reading project state: if a journal remains, finish activation only when the new lock and generation verify, otherwise restore the prior snapshot and pointer. Garbage collection excludes the active rollback chain, pinned slots, and slots with unknown or incomplete metadata.

## Distribution and verification

Publish `qpk-v*` archives for Darwin arm64 and Linux x86_64 and arm64 with signed SHA256SUMS. The installer verifies the signature against a pinned release key and checks the archive before extraction. Replace the binary atomically in `QPK_INSTALL_DIR` or `~/.local/bin`. Require explicit `--from-source` for source builds. Keep runtime version selection independent of CLI upgrades.

Extend [tests.zig](../packages/quickpack/src/tests.zig) with these acceptance cases.

- Reorder declarations and relocate the workspace. Expect identical locks and offline frozen installs from a populated store.
- Change a patch, adapter, capability or ABI. Expect a specific mismatch before execution. Have `verify` detect missing, extra and modified installed files without repair.
- Interrupt each activation boundary in single-process runs and verify recovery before the next read, slot retention, rollback and collection. Observe only complete generations.
- Exercise pinned ROCm/plasm and ddalcu/mlx-serve adapters with recorded RDNA4 and Apple profiles. Check recipe selection, NAX eligibility, notices and resolved symbols. Reject a tampered release without replacing the installed CLI.
