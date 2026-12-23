# Project-local dependency graphs

**Status:** user guide for quicksilver-ai/quicksilver main, checked against ad28b44c on 2026-12-21 (the partial-install batch sentence against c0412d31 on 2026-12-22). "We" is the Quicksilver maintainers. We checked the `request_sha256` sentences against 275fca6e on 2026-12-22. We checked the license policy digest sentence against da63d42b on 2026-12-22. We checked the `qpk tree` version sentence and the lock section sentence against e1df9175 on 2026-12-22.

Quickpack installs a project's dependencies into a flat store under `.quickpack/`, with one folder per package kind. Requesters that agree on a version share one package directory. A second version gets a sibling directory with a suffixed name. This page explains how qpk shares and names these directories, how to inspect the graph, and how partial installs behave.

## Lock, then install

Run `qpk lock` to resolve pinned revisions and SemVer ranges into `quickpack.lock`. Then run `qpk install` to install from the lock. `qpk add` and `qpk update` also resolve, but `qpk install` never does (`allow_resolution` in [main.zig](../packages/quickpack/src/main.zig)).

Without a lock entry, `qpk install` binds only self-pinned sources: local paths, URLs with a SHA-256, and full commit SHAs. An unlocked branch, tag or range fails with `UnboundEdge` (`bindEdge` in [fetcher.zig](../packages/quickpack/src/fetcher.zig)). [Support and layout](QUICKPACK-SUPPORT.md#why-keep-a-flat-project-store) says which files go into source control.

## Inspect the graph

A slot is one package directory in the store, `.quickpack/<kind>/<name>`. ([QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md#terms) uses "slot" for a rollback directory instead.)

- `qpk tree` prints one line for each requester of each locked slot. A shared slot appears once per requester, with the same local path. The version on each line is for display only. qpk reads it from a Git tag or the package manifest, because a lock entry has no version field.
- The `[local snapshot]` label marks a local path source. The installed copy holds the contents of that folder at install time.
- `qpk why shared` traces all requesters back to the project. Each node expands once, including cycles.
- `qpk path shared --from a` prints the slot that package a uses. With one slot, `qpk path shared` is enough. When a itself has several slots, pass its slot name from the tree, such as `a__qpk_<digest>`.

These commands read only the lock section of the current target, the `(backend, os, arch)` triple. `QUICKSILVER_ENDPOINT` and `QPK_DEVICE` can select another target. If the lock has no section for the target, they stop with `NoSectionForBackend` and tell you to run `qpk lock` (`graph.zig`).

## Shared and suffixed slots

For example, a and b request shared 1.x, and c requests shared 2.x. Then a and b can share `.quickpack/libs/shared`. The other version takes a sibling slot named `shared__qpk_<24-hex>`.

The base inputs of a dependency are all its install inputs except the selector (`version` or `rev`) and `endpoints`. Each lock entry stores their digest as `base_identity_sha256`. The slot key hashes the base inputs and the bound commit (`slotKeyDigest` in [manifest.zig](../packages/quickpack/src/manifest.zig)). Two requests share a slot only when their slot keys match.

The suffix is the first 12 bytes of the slot key in hex, so it identifies the slot, not the request. Only the `__qpk_` marker is reserved. qpk refuses a dependency name that contains it. Each lock entry records the SHA-256 of its slot, and the commit for Git and Hugging Face sources.

A slot that a project root requests owns the plain name. Otherwise the lock's holder keeps it: the slot that has the plain name in the current lock (`GraphResolver.slot` in [fetcher.zig](../packages/quickpack/src/fetcher.zig)). Any other version takes a suffixed name. An unfiltered `qpk update` ignores the old holder, so the first slot that the graph walk reaches takes the plain name.

## How qpk picks a version

qpk reuses a locked commit while it still satisfies the request. To pick a fresh Git tag, qpk requires the current range. Among those tags, it prefers the release that satisfies the most pending requests from manifests that it has already read. The highest SemVer wins a tie.

So a sibling with a narrower range can share an older compatible tag. Requirements that qpk finds later can still add slots. The resolver does not minimize the whole graph.

A single local path source that holds only 1.x cannot supply 2.x. Provide separate versioned sources, or use versioned Git tags. Backend and kernel dependencies are singletons: each name gets one slot, so all requesters must agree on one version. A separate library directory does not let a native loader mix incompatible ABIs in one process.

The graph walk keeps its own stack, so graph depth has no fixed limit. A lock file can be at most 4 MiB (`lock_max_bytes` in [manifest.zig](../packages/quickpack/src/manifest.zig)).

## Partial installs and updates

Run `qpk install ../math ../codec` to add both local sources in one [generation](QUICKPACK-DESIGN.md#terms). A missing source stops the batch. [QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md#fetch-scan-and-build) says which commands apply the license policy. A Git branch, tag or range inside these sources must already be in the lock. Otherwise the install fails with `UnboundEdge`. Use `qpk add ../codec --name codec_v2` for a second source with the same inferred name.

A named install keeps the slots that untouched project roots reach. Reinstalling a parent reuses compatible shared children, even when only a suffixed slot remains. Each root edge in the lock stores `request_sha256`, the digest of that root's request in the manifest. The digest also covers the project's license policy (`Manifest.requestViewForDep` in [manifest.zig](../packages/quickpack/src/manifest.zig)). A policy change therefore makes the `request_sha256` of every root edge differ from the manifest.

An unfiltered `qpk install` on a partial lock completes it. It writes the section's `resolution` fingerprint only when the `request_sha256` of every root edge matches the manifest. Frozen and offline installs check that fingerprint ([the lock](QUICKPACK-DESIGN.md#the-lock)). After a manifest change, run `qpk lock` or `qpk update`.

For Git sources, `qpk install` reuses the locked commit while the base inputs and the selector match. A changed range keeps the locked tag if that tag still satisfies it. A changed `rev:` fails with `UnboundEdge`. Run `qpk lock` to resolve it. Run `qpk update` to follow a moved branch or tag.

`qpk install` refuses a version 1, 2 or 3 lock. [The lock](QUICKPACK-DESIGN.md#the-lock) says how to migrate one.
