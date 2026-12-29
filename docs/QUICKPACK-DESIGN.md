# Quickpack package manager design

**Status:** proposal page for quicksilver-ai/quicksilver main, checked against ad28b44c on 2026-12-21. "We" is the Quicksilver maintainers. We checked the Verification section against cc360cf3. We checked declared-device target selection, the recipe pointer and the adapter digest against fd33ab65. We checked the recovery-test bullet against b1cdfb51. We checked the license policy and `qpk scan` sentences against c0412d31 on 2026-12-22. We checked the backend shorthand sentences and the license policy and its rules against b272be84 on 2026-12-22. We checked the `qpk-paths-gen` pointer, the Activate paragraph and the generation, live store, stage and slot terms against 84df38f4 on 2026-12-22. We checked the shorthand links, the `waive` rule and the Slot row against 275fca6e on 2026-12-22. We checked the license policy ownership sentence and the rules lead-in against da63d42b on 2026-12-22. The maintainers set the vendored package term on 2026-12-22. We checked the build prompt sentence against f3ce14e3 on 2026-12-22. We checked the source list, the lock-read and `install_path` sentences, the shared store paragraph, the build approval paragraphs and the slot and manifest-write sentences against 7e2be216 on 2026-12-23. We checked the runtime version directory sentence against bfe67641 on 2026-12-23. We checked the partial download and `-g` license sentences against merge batch 5 (fc2ebcc05) on 2026-12-24. This page describes qpk 0.6.0 (`packages/quickpack/build.zig.zon`) and proposes changes to it.

## Summary

Quickpack (`qpk`) installs the dependencies of a project for one endpoint and records the result in a lock. An endpoint is the backend name that the device resolves to, such as `metal`. Quickdevice supplies the device profile, and the runtime runs the installed code. The design has two goals. A failed update must leave the previous installation usable. A reviewer must be able to tell why qpk selected each dependency, patch and entrypoint.

qpk 0.6.0 already ships most of the design. It ships a lock with one section per `(backend, os, arch)` triple, frozen and offline installs, build approval, journaled activation and crash recovery. This page proposes four main changes:

- one planner for install, update and resolve, so that `qpk resolve` prints the plan that an install would apply;
- a report of collateral changes on a named update;
- a record of build outputs, and an "incomplete" state for a skipped required build;
- a ruling on dependency cycles, which qpk accepts today.

Each section below says first what ships, then what we propose. The [Terms](#terms) table defines the words that this page uses for the lock, generations and slots.

## Plan before changing files

**Ships.** `qpk install`, `add`, `lock`, `update` and `approve` share one function, `runInstallWithGen` in [main.zig](../packages/quickpack/src/main.zig). It reads `quickpack.yaml` and the lock from disk once, through the `Generation` owner. `qpk resolve` (`cmdResolve`) has its own path. It prints the entrypoint that it selects for the endpoint and installs nothing.

qpk does not apply serving recipes. It reads them only to list target candidates when a declared device's profile does not give both its OS and its architecture (`buildTargetChoicePlan` in [target_context.zig](../packages/quickpack/src/target_context.zig)). A declared device is one named with `--device` or `QPK_DEVICE` (`classify` in [declaration.zig](../packages/quickpack/src/declaration.zig)). [ARCHITECTURE.md](ARCHITECTURE.md#4-the-quick-package-ecosystem) says where serving recipes live and which tools select and apply them.

Entrypoint lookup tries the exact endpoint first. It then tries shorter hyphen prefixes, and finally `default` (`resolveEntrypointFromMap` in [manifest.zig](../packages/quickpack/src/manifest.zig)). qpk installs every dependency for the backend. It refuses `target:` on a dependency with `DependencyTargetUnsupported` (`parseDepFromMap`). Device-specific choices go in a serving recipe instead. qpk parses the entrypoint keys `target` and `arch` and then ignores them.

**Proposed.** Route install, update and resolve through one planner. `qpk resolve` would then print the full dependency plan without installing or running code. Enforce or remove the entrypoint `target` and `arch` keys.

## Resolve the graph

**Ships.** qpk accepts backend shorthand, GitHub, Git, Hugging Face, HTTPS and local path sources. All of them except the backend shorthand accept an optional subdirectory. A backend shorthand, such as `backend:metal`, becomes a GitHub source of this repository (`parseShorthandSpec` in [manifest.zig](../packages/quickpack/src/manifest.zig)). That source has a fixed file subset, a build command and a default revision. `scripts/qpk-paths.tsv` lists the file subset of each backend. `zig build qpk-paths-gen` generates it. The [backend status](ARCHITECTURE.md#backend-status) table lists each shorthand and whether qpk accepts it. For the Metal shorthand, the [QuickMetal README](../packages/backends/quickmetal/README.md#install-with-qpk) describes the source and its default revision. The full command is `zig build qpk-paths-gen -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast`.

qpk resolves direct and transitive requirements together. A plain install reuses the commits recorded in the lock (`bindEdge` in [fetcher.zig](../packages/quickpack/src/fetcher.zig)). A named update unlocks the named packages and keeps the edges of untouched roots (`detachRoots`). When two requirements on one package conflict, qpk prints each requester with its range and stops with `DependencyVersionConflict`. [QUICKPACK-GRAPH.md](QUICKPACK-GRAPH.md) owns the rules for tag selection and shared package directories.

**Proposed.** On a named update, report every package that changes besides the named ones. Today qpk prints a line for each package it walks and the total at the end.

**Needs a ruling.** The first version of this proposal rejected dependency cycles. qpk 0.6.0 installs a cycle without error, and `scripts/test-qpk-graph.sh` tests a long one. `qpk list` marks a repeated package with `cycle`. Either keep cycles as supported, or reject them and print the chain that formed each one.

## The lock

**Ships.** The lock is the file `quickpack.lock`, version 5 (`LOCK_MAX_VERSION`). It has one section per target, the `(backend, os, arch)` triple. The section key is `<backend>/<os>/<arch>` (`formatSectionKeyAlloc`). `--endpoint` or `QUICKSILVER_ENDPOINT` sets the backend. `--device` or `QPK_DEVICE` names a device profile that sets the target. Without them, qpk probes the host ([target_context.zig](../packages/quickpack/src/target_context.zig)). An install rewrites only the section of the current target and keeps the other sections unchanged.

A declared device never takes the host OS or architecture. If its profile does not give both, qpk lists candidates. They come from the lock sections, the recipes and the known platforms of the backend (`platformsForBackend` in [backend_catalog.zig](../packages/quickdevice/src/backend_catalog.zig)). When stdin and stderr are terminals, qpk asks you to pick one. It uses the pick for this command only. Otherwise it prints the candidates and `quickdevice declare` commands, and exits with status 2 (`UnknownTargetTriple`). If there are no candidates, qpk does not prompt, even on a terminal. It prints a message that tells you to declare `os:` and `arch:` in a profile file. Then it exits with status 2 (`resolveUnknownTripleWithIo`).

`qpk run` puts the target OS and architecture of a declared device in `QPK_TARGET_OS` and `QPK_TARGET_ARCH` for its child processes (`exportTo` in [declaration.zig](../packages/quickpack/src/declaration.zig)). A nested `qpk` call that takes its device from `QPK_DEVICE` then uses the same target without a prompt ([ENVIRONMENT.md](ENVIRONMENT.md)).

qpk refuses a lock with an unknown newer version. `qpk lock` migrates a version 1, 2, 3 or 4 lock ([lock_reader.zig](../packages/quickpack/src/lock_reader.zig)). Strict commands (`verify`, `install --frozen`, `install --offline`, `run`, `approve`, `scan`, `publish`, `patch edit`, `rollback`) refuse version 4 locks with a migration hint, read-only inspection commands (`resolve`, `tree`, `why`, `path`, `list`, `licenses`, `notices`) accept version 4 locks without rewriting, and mutating commands (`lock`, `install`, `add`, `update`, `remove`) rewrite v4 to v5 and print a one-line notice. An earlier qpk wrote version 4 sections per device. Commands that write the lock drop every section of such a lock and print the triples that they dropped. Commands that only read the lock refuse it and tell you to run `qpk lock`.

Each lock entry (`LockEntry`) records the source, the resolved location, the commit, each patch with its SHA-256, `source_sha256`, `prepared_sha256`, and the incoming edges. Lock v5 omits machine-local post-build output hashes (`sha256:`) so two machines with different build toolchains or timestamps produce byte-identical locks. Built package outputs are verified against the generation-local `.quickpack/.qpk-receipt` file ([receipt.zig](../packages/quickpack/src/receipt.zig)), which records `(build_key, prepared_sha256, built_tree_sha256, build_inputs_sha256)` and travels atomically with the generation. `build_inputs_sha256` covers the build command and the adapter's variables, but not `PATH`. If the command changes, `qpk verify` refuses the old output and `qpk install` builds again. Its install path is always the relative `.quickpack/<kind>/<name>` (`lockInstallPath` in [store.zig](../packages/quickpack/src/store.zig)); no `$QUICKPACK_HOME/store/...` path is ever written to `quickpack.lock`, `quickpack.yaml`, `qpk path`, or `qpk run` environment variables. Each section records an explicit `build_mode` (`build` or `no-build`, read through the single owner `LockSection.buildMode` in [manifest.zig](../packages/quickpack/src/manifest.zig)) and a resolution fingerprint, `qpk-resolution-v5`. Only a full `install`, `lock`, `update`, or v1-v4 lock migration sets or changes `build_mode`. Filtered operations (`install <name>`, `add`, `remove`, `update <name>`, `lock <name>`) preserve the section's `build_mode`. If a filtered install must run a build inside a `no-build` section, it escalates to a full install for that section in `build` mode and prints a one-line notice. Every verifier (`verify`, `install --frozen`, `install --offline`, `run`, `quickpack_lookup`) checks the fingerprint against `section.buildMode()` rather than guessing. The fingerprint covers the serialized manifest, the section key, the build mode, one adapter digest and the packages of the section (`LockSection.fingerprint`). The adapter digest covers the contents of each file that a dependency names with a scalar `adapter:` path (`prepareInputsInDir`). An inline `adapter:` map can also name paths (`AdapterOverlay` in [adapter.zig](../packages/quickpack/src/adapter.zig)). For example, `shim:` names a file in the project. `header:` and `library:` name files and `include:` names a directory, all in the fetched package. The fingerprint covers these path strings through the serialized manifest, but not the contents at those paths. The fingerprint does not cover the device profile, only the triple in the section key.

`qpk install --frozen` and `qpk install --offline` both check the fingerprint against the manifest first (`checkFingerprint` in [resolution.zig](../packages/quickpack/src/resolution.zig)). If the project store holds every locked package, they verify the store and stop. Otherwise `--offline` materializes verified entries from the per-user shared store (`$QUICKPACK_HOME/store/`, unless `--local` is passed) with zero network requests or build runs and fails with `StoreMiss` on any miss. `--frozen` fetches the missing packages. It fails with `FrozenResolutionMismatch` if the result changes the fingerprint or the section key. An offline miss names the package digest and its chain from the project root (`scripts/test-qpk-graph.sh`).

**Proposed.** The lock must not hold timestamps, credentials or absolute host paths. This rule is a target. Only the lock's `install_path` key (written from `lockInstallPath` in store.zig) has a fixed relative form today.

## Fetch, scan and build

**Ships.** [fetcher.zig](../packages/quickpack/src/fetcher.zig) stages each download in a private directory. It pins immutable revisions, requires a publisher SHA-256 for direct URLs and copies local paths. Extraction has size limits ([QUICKPACK-SUPPORT.md](QUICKPACK-SUPPORT.md#add-local-and-url-dependencies)). It rejects escaping paths, unsafe links and duplicate normalized names.

`admitTree` removes every entry that `manifest.isGitMetadataSegment` matches, such as `.git` or `.GIT.`, through handles that do not follow links. `qpk verify` and `verifyGeneration` refuse a package that still holds one.

The scanner runs on the fetched tree, again after patches, after adapter files and after a build. A scanner error or a HIGH finding blocks the package. The text rules read every file to its end, except native binaries and weights with a valid header. A NUL byte alone never blocks. In a file that holds a NUL and has no script mark (script or source ending, `#!`, executable bit, Git hook), a HIGH pattern is a warning: the install prints it with path and rule, and goes on. `qpk scan` is a heuristic text and pattern scanner. It exits 2 on a HIGH finding. Exit 0 is not a security verdict, because obfuscated code can evade its rules. A root-only `security.waive` entry (`path`, `sha256`, `reason`) in `quickpack.yaml` waives matching text-heuristic findings on that exact file during `qpk publish` and is ignored in dependencies. It never waives symlinks, special files, unexpected native binaries, hidden bidirectional Unicode marks, unsafe or spoofed weights, or unreadable files. The patcher applies a patch exactly as strict `git apply -p1` would, or refuses and changes nothing ([QUICKPACK-PATCHES.md](QUICKPACK-PATCHES.md)).

This paragraph and the rules below own the license policy, the commands that apply it and the blocking rules. The license policy is the root `licenses:` block of `quickpack.yaml`, or its alias `license_policy:` ([manifest.zig](../packages/quickpack/src/manifest.zig)). An SPDX identifier is the standard short name of a license, such as `MIT`. The block holds keys such as the `allow` and `deny` lists of SPDX identifiers, and `check`, which defaults to `true` (`LicensePolicy` in [license.zig](../packages/quickpack/src/license.zig)). `qpk licenses` and `qpk publish` apply the policy to the project tree and to each locked package. With `-g`, `qpk licenses` checks only the locked packages, because the global project has no tree of its own. `qpk publish` always checks the project tree ([publish_gate.zig](../packages/quickpack/src/publish_gate.zig)). They fail when the policy blocks one (`publishLicenseGate` in [publish_gate.zig](../packages/quickpack/src/publish_gate.zig)). A [vendored package](#terms), one that `qpk` installs through an [adapter](QUICKPACK-ADAPTERS.md), is checked like any other locked package. `qpk notices` does not apply the policy, and it lists every package in the target's lock section. It still parses the manifest, so an invalid `licenses:` block stops it with `InvalidLicensePolicy`. `licenses.check: false` stops the blocking but keeps SPDX detection and `THIRD_PARTY_NOTICES.md`.

With `check: true`, the policy applies these rules (`finalizeReport` in [license.zig](../packages/quickpack/src/license.zig)):

- A refusal is anything qpk cannot check, such as a symlink, a directory past the depth limit or a manifest that does not parse. A refusal always blocks.
- A `waive` entry names one file by package, path and SHA-256, with a `reason`. Findings on that file skip the rules below. qpk ignores a `waive` entry in a dependency's manifest.
- A `deny` match blocks, even under `allow: ["*"]`. When `deny` is not empty, an SPDX expression that qpk cannot parse counts as a match.
- `allow: ["*"]` permits every other license, and a tree with no license.
- With no `allow` list, the policy blocks copyleft, proprietary, non-commercial and unrecognized licenses, and a tree with no license.
- With an `allow` list, the policy blocks a license that is not in it, and a tree with no license.
- In both cases, `allow_copyleft: true` permits copyleft licenses. `allow_unknown: true` permits unrecognized licenses and a tree with no license.

`qpk scan`, `qpk licenses`, `qpk notices` and `qpk publish` act only on the lock section of the current target (`selectTargetLockSection` in [main.zig](../packages/quickpack/src/main.zig)). `qpk scan` trusts store binaries and checks digests only for packages in that section. It applies no license policy. Each command names the other sections, which it does not check. If the lock has no section for the target, each command stops with `NoSectionForBackend`.

`qpk install` runs declared dependency builds by default (`--no-build` skips them; `--allow-builds` remains accepted as a backwards-compatible flag). In [user scope](#user-installs-and-commands), `qpk add` and `qpk update -g <pkg>` do so too. In a project, `qpk add` and `qpk update` run no build. They take the finished build of a package from the shared store if its build inputs are the same and its permit still exists. A package without such a build is "not built": the command names it, `qpk verify` and `qpk run` refuse it with `NotBuilt`, and `qpk install` builds it. `qpk lock` writes `quickpack.lock` under the exclusive project lock and never publishes `.quickpack/` or changes user command links. Every build requires a machine-local permit under the qpk home directory in `approvals/`, named by a `qpk-build-v4` digest of the build inputs (`digest` in [approval.zig](../packages/quickpack/src/approval.zig)) without the project directory path, so approving a pinned version once carries across projects on the machine and revokes on any input change.

When a permit is absent and both stdin and stderr are a terminal (TTY), `qpk install`, `qpk add`, and `qpk update` show the package details and the build command and prompt once `[y/N]`. Without a TTY they fail closed with `BuildApprovalRequired` and print the pasteable `qpk approve` command (`qpk approve [-g] --update <pkg> && qpk update [-g] <pkg>` for updates; `qpk approve [-g] <spec> && qpk install [-g] <spec>` for new specs). `qpk approve <name|spec>` and `qpk approve --update <name>` grant permits ahead of time for headless CI without running builds or modifying `quickpack.yaml`.

In user scope (detected from `-g`, `$QUICKPACK_HOME/global`, or `.qpk-bin-links.tsv`), every generation swap (`install`, `add`, `update`, `remove`, `rollback`) flows through one publish-and-reconcile owner (`publishGeneration` in [fetcher.zig](../packages/quickpack/src/fetcher.zig) and `reconcileGlobalBins` in [bin_links.zig](../packages/quickpack/src/bin_links.zig)): all root `bin:` targets are validated before swap, `.qpk-bins-dirty` guards crashes between swap and link reconciliation (repaired by `qpk recover` or the next write command), transitive `bin:` entries are never linked, and `qpk clean` removes only ledger-owned symlinks. If linking or the `PATH` setup fails after the swap, for example because the command folder cannot be written, the command still succeeds and prints a note with the repair command. `--no-build` never downgrades an existing `build_mode: build` lock section to `no-build` and refuses in user scope if a root `bin:` target would be missing.

A build runs in an isolated disposable scratch directory as the calling user, in its own process group, without an operating-system sandbox. qpk kills the group before post-build scanning. It then copies the admitted files into a fresh directory that the build process and any detached child never saw. It scans, hashes and publishes from there. The post-build scan catches leftovers and mistakes; it is not a sandbox, because the user approved the command and it runs with the user's permissions. Its environment holds `PATH`, a few allowlisted variables, the declared adapter variables, and a disposable `HOME` and `TMPDIR` ([tools.zig](../packages/quickpack/src/tools.zig)). [QUICKPACK-SUPPORT.md](QUICKPACK-SUPPORT.md#upgrade-and-recover) gives the approval procedure.

A build starts at the root of the package. A shell command in exactly the form `cd '<folder>' && <command>` starts in that folder instead, and qpk runs only `<command>`. qpk writes this form for a package in a subfolder of its repository, and treats it the same when an author writes it. The folder must be a relative path inside the package without `..`, and no part of it can be a link; if not, the build stops with an error. A leading `./` and a trailing `/` make no difference. The approval and the lock keep the whole text.

**Proposed.**

- Mark a required build that was skipped as incomplete, so that `qpk run` cannot load it. Today `qpk run` checks only the section fingerprint and that each locked package is present ([runner.zig](../packages/quickpack/src/runner.zig)).

## Activate and recover

**Ships.** qpk maintains a per-user read-only content-addressed store under `$QUICKPACK_HOME/store/` (`0700` owner-only, default `$HOME/.quickpack/store/`, [global_store.zig](../packages/quickpack/src/global_store.zig)) with `src/<prepared_sha256>/` and `built/<build_key>/` (`build_key` is the exact `qpk-build-v4` digest), coordinated by a single `flock(2)` on `store/.lock` (`LOCK_SH` during installs/clones, `LOCK_EX` during `qpk store gc`). Every store lookup verifies the entry marker and full tree digest before materializing into `.quickpack/<kind>/<name>` via handle-based copy-on-write (CoW) clone (`clonefileat` on macOS APFS, `ioctl(FICLONE)` on Linux Btrfs/XFS, or handle-based copy fallback on filesystems without reflinks such as Linux ext4; never hard links or symlinks out of the project). These flags and commands change how an install uses the store:

- `--local` opts out of the shared store for an install. On `add` and `install` it also turns off the user install described in [User installs and commands](#user-installs-and-commands).
- `--rebuild` forces a fresh build and updates the project receipt. When the store is in use and no other install holds its lock, it also refreshes the shared store entry.
- `-g`/`--global` operates on the user-global project under `$QUICKPACK_HOME/global/`.
- `qpk store gc [--dry-run] [--all]` keeps only the store entries that the project in the current folder and the user packages use. It removes all other entries, also those that only other projects use. `--all` removes every entry. `qpk store path` prints the store path.

qpk ends only after the program that it started has ended, and it passes every stop on (Ctrl-C, `kill`, a closed terminal, Ctrl-Z). [program.zig](../packages/quickpack/src/program.zig) does this for every program, and `qsrv` uses it too. There are two kinds:

- Scripts, signing and a push run for the user. They may use the terminal, and after a stop signal they have all the time they want. A server that a script leaves running on purpose (`server &`) is left alone.
- Builds, downloads, unpacking and git reads work for qpk. They always have their own process group and cannot ask questions. After a stop signal they have 2 seconds.

When qpk runs in front of a terminal, a `kill` to its process number reaches the script, but perhaps not what the script started. Ctrl-C reaches both, and without a terminal every signal reaches both. After `kill -9`, the program goes on without qpk.

An install builds the new [generation](#terms) in a new [stage](#terms) and writes `.quickpack/.qpk-receipt` when at least one package was built. It then swaps the stage with the [live store](#terms) and leaves the earlier store in a [slot](#terms). The install writes no `THIRD_PARTY_NOTICES.md`, and it removes an old copy from the stage (`installTransactional` in [fetcher.zig](../packages/quickpack/src/fetcher.zig)). Earlier generations stay in slots under `.qpk-history/` for rollback until `qpk gc` removes them. An interrupted Hugging Face download stays in `.qpk-history/.partial/`, outside the slots. Downloads follow these rules ([fetcher.zig](../packages/quickpack/src/fetcher.zig)):

- qpk tries each download up to 3 times in one run. It retries only network errors, cut transfers, HTTP 429 and HTTP 5xx.
- A `git` transfer over HTTP that stays below 16 KB per second for 60 seconds starts again once, on a new connection. The second try goes on down to 1 KB per second. When `git` gets no data at all for 120 seconds, qpk ends it and tries once more. If the second try fails for one of these reasons too, the command fails and names the repository.
- qpk accepts only HTTP 200, or 206 on a resume, even when curl exits 0.
- A new download keeps its partial file only when the server answered 200 or 206 before the transfer failed. The error then says `partial kept; rerun to resume`.
- The next install skips the files it already verified and resumes kept partial files (`curl -C -`). A file without a SHA-256 pin is never resumed.

A successful install moves the download into the stage and deletes older partial downloads of the same repository. `qpk gc` deletes all partial downloads ([fetcher.zig](../packages/quickpack/src/fetcher.zig), [history.zig](../packages/quickpack/src/history.zig)).

One `Generation` owner in [activation.zig](../packages/quickpack/src/activation.zig) manages crash recovery, publication and manifest writes. A publish runs in this order:

1. Write a journal that names the stage.
2. Swap the stage into the live store.
3. Commit the project lock.
4. Clear the journal.

qpk flushes files and parent directories at each step. It writes `quickpack.yaml` through a temporary file and a rename, and never after a publish that did not commit.

[QUICKPACK-SUPPORT.md](QUICKPACK-SUPPORT.md#upgrade-and-recover) owns the one-command rule, the rule for when crash recovery runs and the slots that `qpk gc` keeps. If a journal remains, recovery keeps the new generation only when it verifies. Otherwise recovery restores the earlier generation that the journal names.

**Proposed.** No change.

## User installs and commands

This section owns the rules for user installs, short names, package commands, shell start files and the Zig check. Other pages link here.

### When qpk installs for your user

**Ships.** The user-global project is the folder `$QUICKPACK_HOME/global/` (default `~/.quickpack/global/`), with its own `quickpack.yaml`. A user install is an install into the user-global project. It happens with `-g`, or without `-g` when the current directory has no `quickpack.yaml` (`enterGlobalProjectIfRequested` in [main.zig](../packages/quickpack/src/main.zig)). qpk looks only in the current directory, not in its parents. If you run qpk in a subfolder of a project, qpk installs for your user, not into the project. Run qpk from the project root, or pass `--local` to `add` or `install` to make it fail instead. qpk makes a user install without `-g` for these commands:

- `qpk add`.
- `qpk install <name or spec>`, but not with `--frozen`, `--offline` or `--weight`.
- `qpk remove <name>` and `qpk uninstall <name>`, but not with `--weight`.

With `--frozen`, `--offline` or `--weight`, qpk needs a project. Outside one, `install --frozen` and `install --offline` fail with `LockfileNotFound`, and `install --weight <weight>` fails with `ManifestNotFound`. `install <package>` with any of these three flags fails with `InvalidArgs`. `--local` on `add` or `install` also turns off the user install, so outside a project these commands fail with `ManifestNotFound`. `remove` and `uninstall` have no `--local` flag. Inside a project, `add`, `install` and `remove` change the project. Pass `-g` to change the user-global project instead.

qpk creates the user-global manifest for `add`, and for `install` when an argument is a spec or a short name. Some names are not a spec, a short name or a dependency in the user-global manifest. For such a name, `install` lists the short names and fails with `UnknownDependency`. Without `-g`, a user install prints `qpk: no project here: installed for your user`. `add --no-install` prints `qpk: no project here: added for your user`, and `remove` and `uninstall` print `qpk: no project here: removed for your user`.

### Short names

**Ships.** A short name replaces the full spec of a first-party package ([short_names.zig](../packages/quickpack/src/short_names.zig)). `qsrv`, `qslv` and `quickserve` stand for `packages/quickserve`, and `quickdevice` stands for `packages/quickdevice`. qpk expands a short name to `github:quicksilver-ai/quicksilver//<subdir>@<reference>`:

- For `qsrv`, `qslv` and `quickserve`, the reference is a version range, `^0.1.0`. qpk takes the newest signed release in that range, and from it the archive for your computer. Before the first release, qpk stops and names the page for a build from source. When a newer release exists outside the range, qpk prints one line about it; a newer qpk installs that release.
- For `quickdevice`, which has no release of its own, the reference is the commit that the running `qpk` was built from, or `main` when qpk was built outside a Git checkout. `qpk --version` prints this commit.

To get quickserve from one commit, write the full spec with that commit.

One rule holds for every command that takes a package argument ([package_arg.zig](../packages/quickpack/src/package_arg.zig)). A dependency in the manifest wins: first one with exactly that name, then the one that the short name stands for. So with a declared `quickserve`, `qsrv` means that dependency, unless another one is named `qsrv`. Only `add`, `install` and `approve` expand a short name that the manifest does not declare.

`qpk add qsrv` keeps a declared `quickserve`: it prints how the package is declared and how to replace it, and then installs it. With a flag that would change the entry, such as `--version`, it fails. With `--name`, it adds a new entry.

`add`, `install` and `approve` read the kind of a new `github:`, `git+` or `path:` package from its `package.kind`. A package without one is a kernel, or a lib for `path:`. `add --kind` sets another kind. `add --no-install` does not download a `github:` or `git+` package, so it says that the kind is not known.

### Package commands (`bin:`)

**Ships.** A package can declare commands in the root `bin:` map of its `quickpack.yaml` ([QUICKPACK-AUTHORING.md](QUICKPACK-AUTHORING.md#commands-bin)). Of the first-party packages, only quickserve declares `bin:` today, for the command `qsrv` and its second name `qslv`.

`qpk install`, `qpk add -g` (without `--no-install`), `qpk update -g`, `qpk rollback -g`, `qpk remove`, `qpk uninstall`, and `qpk clean -g` reconcile commands in the user-global project. `qpk install <name>` and `qpk add <spec>` act there outside a project, and link the commands of every direct dependency of the user-global manifest. A bare `qpk install` needs `-g`. User-scope `qpk add` and `qpk update -g <pkg>` run approved builds (unfiltered `qpk update -g` runs no builds, so a target that only a build makes may be missing, and the check then stops with `BinTargetNotFound`). `qpk install -g` with no names links the commands of every direct dependency of the user-global manifest. It does not link the commands of a dependency's own dependencies. A project install, project `qpk add`, `qpk add --no-install`, `qpk lock`, `qpk approve`, `--no-build`, and `--weight` do not add new command links (a full-walk `--weight` or `remove` preserves existing built commands). Run `qpk install` after `qpk add --no-install` to get the commands.

The command folder is `$HOME/.local/bin`. To use another folder, set `QPK_INSTALL_DIR` to an absolute path ([home_env.zig](../packages/quickpack/src/home_env.zig)). Each command is a symlink into `$QUICKPACK_HOME/global/.quickpack/`. The ledger `$QUICKPACK_HOME/global/.qpk-bin-links.tsv` records which package owns each command. qpk checks every command in the stage, before it publishes the install. If it refuses one, `.quickpack/`, `quickpack.lock`, `quickpack.yaml` and the links stay unchanged. It stops with `ForeignCommandExists` if another package in the same install declares the same command name, or if the command folder already has an entry with that name, and the entry is one of these:

- a command of another package;
- a file or folder that is not a symlink;
- a symlink that points outside `$QUICKPACK_HOME/global/.quickpack/`;
- a symlink into that folder that the ledger does not record for this package.

`qpk remove` and `qpk uninstall` delete only the links that the ledger records for the package ([bin_links.zig](../packages/quickpack/src/bin_links.zig)).

### PATH and shell start files

**Ships.** A user install can add a `PATH` line to a shell start file. qpk calls this file a "shell profile" in its output. The qpk installer script, `scripts/install-qpk.sh`, adds the same line. After an install links at least one command, qpk writes its own `qpk-env` and `qpk-env.fish` files into the command folder (replacing them whenever their content differs, never touching any existing `env` or `env.fish` owned by other tools). Each file adds the command folder only when `PATH` does not already contain it. When the command folder is not on `PATH`, qpk adds one line to each start file that the table lists for the shell that `$SHELL` names. It matches the line verbatim (so a hand-edited line is not recognized and a second line is added, which is harmless because `qpk-env` checks `PATH`), and it never removes it. To undo the edit, delete the line from the file. Symlinked start files (for example from a dotfile manager) are resolved once and updated when the target is a regular file owned and writable by the user, and qpk prints the real path that was changed; all other paths keep the no-symlink rule.

| Shell | File | Line |
|---|---|---|
| zsh | `${ZDOTDIR:-$HOME}/.zshenv` | `. "$HOME/.local/bin/qpk-env"` |
| bash | `~/.profile`, and `~/.bash_profile`, `~/.bash_login` and `~/.bashrc` when they exist | `. "$HOME/.local/bin/qpk-env"` |
| fish | `${XDG_CONFIG_HOME:-~/.config}/fish/conf.d/qpk.fish` | `source "$HOME/.local/bin/qpk-env.fish"` |
| other | `~/.profile` | `. "$HOME/.local/bin/qpk-env"` |

With a custom `QPK_INSTALL_DIR`, the line names that folder. qpk creates a missing `$ZDOTDIR` or `fish/conf.d` folder. In these cases qpk prints a note with the line to add and continues without failing the install:

- `qpk-env` or `qpk-env.fish` is a symlink or other non-regular file, or cannot be written.
- It cannot write the start file (or symlink target) or its folder, for example on a read-only or full file system, or the start file is a dangling symlink or directory.
- `HOME`, `ZDOTDIR`, or `XDG_CONFIG_HOME` is not an absolute path.

To stop the start-file edits, pass `--no-modify-path` to `install`, or set `QPK_NO_MODIFY_PATH` to any non-empty value except `0`, `false` or `no`. qpk ignores letter case in this check. qpk then still writes `qpk-env` and `qpk-env.fish` and prints the command that puts the folder on `PATH` in the current shell. `update` has no `--no-modify-path` flag, so only the variable stops its edits.

### Zig check

**Ships.** qpk needs exactly Zig 0.17.1, the `minimum_zig_version` of `packages/quickpack/build.zig.zon` ([zig_preflight.zig](../packages/quickpack/src/zig_preflight.zig)). A newer Zig also fails. qpk runs the check before any download in these cases:

- `qpk install`, when it will run builds (not `--no-build` or `--weight`). It checks the named packages, or every dependency for the endpoint when you name none.
- `qpk add` with a short name, a `backend:` spec or a Zig `--build`, so that the next `qpk install` can build the package. `--no-install` skips the check.

For `qpk install`, these packages need Zig:

- a package that you name by short name;
- a `backend:` spec;
- a `github:quicksilver-ai/quicksilver` dependency whose subdir is `packages/quickserve` or `packages/quickdevice`;
- a dependency whose `build:` in your `quickpack.yaml` runs `zig`: anywhere in the command, `zig` or a path that ends in `/zig` stands before a Zig command such as `build` or `cc`.

qpk does not check a third-party package that declares its Zig build only in its own `quickpack.yaml`. That build fails later if Zig is missing. qpk uses the first `zig` it finds, on `PATH` first and then in the command folder. A wrong version on `PATH` fails, even if the command folder has Zig 0.17.1. If qpk finds no `zig`, it stops with `ZigToolchainMissing`. If it finds another version, it stops with `ZigVersionMismatch`. In both cases it prints how to install Zig. When qpk finds Zig only in the command folder, it puts that folder first on the build `PATH`.

**Proposed.** No change.

## Distribution

**Ships.** `qpk --version` prints the version and the commit that `qpk` was built from, or `main` when qpk was built outside a Git checkout (`cmdVersion` in [main.zig](../packages/quickpack/src/main.zig)). The [release workflow](../.github/workflows/release-qpk.yml) publishes `qpk-v*` archives with a signed `SHA256SUMS`. `scripts/install-qpk.sh` verifies the signature and each archive digest before extraction. It installs `qpk` and `quickdevice` as a pair, and switches both at once through `.qpk-generations/current`. [QUICKPACK-SUPPORT.md](QUICKPACK-SUPPORT.md#support-matrix) owns the targets, the key checks and the installer options.

### Ready-built packages (`#1641`)

**Ships.** When a pinned GitHub Release includes `kind: "prebuilt"` archives in `release.json` alongside its deterministic source archive, `qpk` selects a ready-built archive automatically if it matches the host machine, and builds from source only when none matches or when `--from-source` is passed ([release_fetch.zig](../packages/quickpack/src/release_fetch.zig), [binary_inspect.zig](../packages/quickpack/src/binary_inspect.zig), [publish_release.zig](../packages/quickpack/src/publish_release.zig)).

- **Machine matching (fail-closed):** Each `prebuilt` entry declares `os`, `arch`, `binaries` (exact relative paths + SHA-256), required `min_os` on macOS (refused on Linux; numeric version comparison), required `abi` by package kind (`backend_abi` for `kind: backend`, `engine_abi` + `model_abi` for `kind: model`, omitted for other kinds), and optional `backend`, `gpu_families`, `min_metal` (`"3.2"` or hardware-attested `"4.0"`), and `required_features` (attested features require live `quickdevice` probe provenance, never forged by overlays). Any unknown constraint key renders the asset non-matching (source fallback). If two or more prebuilt assets match the host, `qpk` refuses both by name (`AmbiguousPrebuiltAsset`).
- **ABI comparison limit:** `qpk` compares prebuilt `abi` fields against the host ABI constants compiled into `qpk` (`HOST_BACKEND_ABI`, `HOST_ENGINE_ABI`, `HOST_MODEL_ABI`). If `qpk` and a separately installed `qsrv` or runtime are on different major ABI versions, `qpk` still matches against its own compiled-in ABI (while `qsrv` enforces its own ABI at `dlopen`); upgrade `qpk` to match or pass `--from-source`.
- **One-line choice & zero-Zig path:** `qpk` prints one line stating which archive it took and why (for example `qpk: qwen4: ready-built for darwin-arm64 metal apple10` or `qpk: qwen4: no ready-built package for this machine: building from source, needs Zig 0.17.1`). When the only thing that does not match is `min_os`, the line names both versions, for example `ready-built package needs macOS 27.2 or newer (this machine runs macOS 26.1): building from source, needs Zig 0.17.1`, for an install and for a lock replay. Ready-built installs run no build script, skip the Zig toolchain check and `--allow-builds`, and record `build_mode: prebuilt` (with `prebuilt_asset` and `prebuilt_sha256`) in `.quickpack/.qpk-receipt`.
- **Source archive layout:** `release.json` says where the package sits in the source archive. `"source_layout": "package_root"` means the archive root. `"source_layout": "closure"` with `"source_subdir": "<rel>"` means a repository tree with the package at `<rel>`; the dependency must set the same `subdir`, and the install keeps the sibling folders. The manifest found there must name the `package` in `release.json`. For a release without `source_layout`, `qpk` accepts the archive only if exactly one of the root and `subdir` holds that package.
- **Platform-independent lockfile (D3):** `quickpack.lock` locks only platform-independent source identity (`tag`, `commit`, source tree `sha256` / `prepared_sha256`, source archive `archive_sha256`, and `archive_kind: prebuilt` without one machine's prebuilt filename, or `archive_kind: source` + `archive_name` when `--from-source` is locked or when `patches:` / `adapter:` apply). `archive_kind` is derived purely from lock policy (`--from-source` and manifest patches/adapter), never from whether the locking machine matched a prebuilt, so locks written on different machines are byte-identical. `source_sha256`, `prepared_sha256` and `adapter` are computed from the source archive also when the machine takes a ready-built one (`LockIdentity` in [fetcher.zig](../packages/quickpack/src/fetcher.zig), enforced by the `zigcheck` rules LI-1 and LI-2). For this, the `quickpack.yaml` in a ready-built archive must equal the package's `quickpack.yaml` in the source archive; `qpk publish` and `qpk lock` refuse a release where it differs. During `qpk install --frozen`, each machine independently selects its matching ready-built archive from the verified `release.json` (or falls back to the pinned source archive when no ready-built archive matches that machine), while recording machine-local `build_mode: prebuilt`, `prebuilt_asset`, `prebuilt_sha256`, and `built_tree_sha256` in `.quickpack/.qpk-receipt`.
- **Signature policy (D2 & Git-style SSH third-party signing, `#1550`):** Official `quicksilver-ai/*` releases ALWAYS require a valid `SHA256SUMS.sig` verified against the compiled-in publisher key SPKI SHA-256 embedded from `packages/quickpack/release-key.sha256` (checked against `scripts/install-qpk.sh` and `docs/QUICKPACK-SUPPORT.md`). In all release/normal builds of `qpk` and in `scripts/install-qpk.sh`, `QPK_RELEASE_KEY_SHA256` is hard-refused regardless of API URL or flags (and release builds of `qpk` likewise refuse `QPK_RELEASE_KEY` and ignore `allowed_signers` for `quicksilver-ai/*`); ephemeral test keys are accepted only in dedicated `-Dallow-test-release-key=true` test builds (which stamp `[test-key]` in `qpk --version` and are refused by `package-qpk.sh`, `prepare-qpk-release.sh`, and `install-qpk.sh`). Third-party publishers sign releases with standard OpenSSH keys (`ssh-keygen -Y sign -n qpk-release`, configured via `qpk config set publish.signing_key` / `publish.sign`, attaching `release.pub` and `SHA256SUMS.sig` automatically; [config.zig](../packages/quickpack/src/config.zig), [trust.zig](../packages/quickpack/src/trust.zig)). Consumers trust third-party publishers in `${XDG_CONFIG_HOME:-~/.config}/qpk/allowed_signers` (managed via `qpk trust add|list|remove`; strict 3-field `<owner> <keytype> <base64>` lines only, with no wildcards or OpenSSH options, verified through a per-owner temporary file). On an interactive terminal, the first verified signed release from an unknown publisher displays the `SHA256:...` fingerprint and asks whether to trust it (answering `N` builds from source and nothing is lost); without a terminal, `qpk` never prompts and falls back to the pinned source archive (scripts may pass repeatable `--trust-publisher <owner>=SHA256:...` or pre-register with `qpk trust add`). For a known publisher (official `quicksilver-ai/*`, `${XDG_CONFIG_HOME:-~/.config}/qpk/allowed_signers`, or `--trust-publisher`), `SHA256SUMS.sig` is verified before using **any** archive from the release (ready-built or source, including `--from-source` and `patches:`); a missing, invalid, or different-key signature always fails closed (`InvalidReleaseSignature`), printing both fingerprints and safe key-rotation commands (`qpk trust add <publisher> <key>` to keep earlier keys for older releases, or `qpk trust remove <publisher> --fingerprint <SHA256:...>` to revoke a compromised key). A public key stored in the same repository or release does not prove who the publisher is; always compare the fingerprint against an independent source.
- **Four pre-activation gates & macOS signing (D1):** Before activation through `Generation.publish`, every ready-built archive passes (1) tag/commit, `SHA256SUMS.sig`, and archive SHA-256 verification, (2) single-owner hardened archive validation and private-staging extraction (`fetcher.extractVerifiedTarballToDir`: entry/byte limits, no absolute paths, `..`, symlinks, hardlinks, setuid/setgid/sticky bits, special files, duplicate members, or `.git`), (3) manifest-bound binary allowlist (`bin:` + `entrypoints.<backend>.library` when `backend` is present, `bin:` only otherwise), archive `package.kind`-driven `abi` verification, recomputed per-binary SHA-256, `fsopen`-backed Mach-O/Fat/ELF inspection across every fat slice (OS/arch, role, macOS `LC_BUILD_VERSION minos <= min(host_os, min_os)`, `LC_CODE_SIGNATURE` on macOS `arm64`, system-only dynamic library paths), and full `qpk scan` with `NativeTrust` restricted strictly to that allowlist, and (4) atomic transactional publish. Under D1, macOS binaries use the linker's ad-hoc code signature (no Apple Developer ID); `qpk`, `install-qpk.sh`, and Homebrew do not set `com.apple.quarantine`, whereas manual browser downloads on macOS will be quarantined by Gatekeeper unless quarantine is cleared or built with `--from-source`.
- **Publishing (`qpk publish --asset` & `--check`):** Pass repeatable `--asset <archive.tar.gz>[=<meta.json>]` (or place `<archive>.meta.json` beside the tarball). Both `qpk publish --check` and `--apply` validate exact filename vs `.meta.json` (`<prefix>-<version>-<os_label>-<arch>[-<backend>][-<gpu_family>...].tar.gz`), extract via `fetcher.extractVerifiedTarballToDir`, verify archive `quickpack.yaml` matches `name`, `version`, and `package.kind`, run the same Gate 3 binary/Mach-O/ELF/`qpk scan` checks, enforce required `abi` by package kind and `min_os` on macOS, refuse overlapping prebuilt assets (omitted `backend` or `gpu_families` acts as a wildcard), and fail closed on any unallowlisted extra asset without a receipt (the `bin/qpk` / root `qpk` auxiliary rule applies only to `qpk-*.tar.gz` assets of the `quickpack` / `qpk` package).

**Proposed.** Keep Quicksilver library versions independent of CLI upgrades via standard `libs:` declarations in `quickpack.yaml`.

## Verification

**Ships.** [QUICKPACK-VERIFICATION.md](QUICKPACK-VERIFICATION.md) lists the commands that run the tests. These tests cover the claims on this page:

- [resolution_test.sh](../packages/quickpack/src/resolution_test.sh) reorders the declarations and expects byte-identical locks. It then moves the workspace, runs `qpk install --frozen --offline` from the copied store and expects the same lock and a passing `qpk verify`.
- The same script removes a locked patch file. qpk then refuses the frozen offline install and names the patch digest and its chain.
- The `checkLock` unit test in [lookup.zig](../packages/quickpack/src/lookup.zig) edits an adapter file and expects `ResolutionDrift`.
- Unit tests in [tests.zig](../packages/quickpack/src/tests.zig) and [lookup.zig](../packages/quickpack/src/lookup.zig) lock sections for two triples. A third triple then fails in qpk with `NoSectionForBackend` and in `quickpack_lookup` with `LockSectionMissing`.
- [test-qpk-recovery.sh](../scripts/test-qpk-recovery.sh) takes the qpk binary to test as its first argument. CI runs it with a fault-injection build ([QUICKPACK-VERIFICATION.md](QUICKPACK-VERIFICATION.md#ci)). The test interrupts each activation step and injects a full disk. It then checks recovery, slot retention, rollback and `qpk gc --dry-run`.
- `scripts/test-qpk-installer.sh` rejects a release with a bad signature or an untrusted publisher, and keeps the installed tools.
- [test-qpk-patches.sh](../scripts/test-qpk-patches.sh) overwrites a locked patch file. `qpk verify` and `qpk install --frozen --offline` then fail with a patch mismatch before any code runs.
- `qpk verify` detects a changed package tree by its digest and repairs nothing.

**Proposed.** Add a check for a device profile whose runtime application binary interface (ABI) changes. The lock fingerprint does not cover the device profile, so this check belongs to the runtime or the serving recipe, not the lock.

## Terms

| Term | Meaning |
| --- | --- |
| Endpoint | The backend name that the device resolves to, such as `metal`. |
| Lock | The file `quickpack.lock`. The code also says lockfile. |
| Section | The part of the lock for one target, keyed by the `(backend, os, arch)` triple. |
| Generation | One complete store: the package directories and a copy of the lock (`.qpk-lock`). |
| Live store | The project's `.quickpack/` directory, which holds the current generation. An install creates it empty if it is missing, before it stages anything. |
| Stage | The `store/` directory inside a `.qpk-history/<id>/` directory. A publish swaps the stage with the live store. An install builds a new stage. `qpk rollback` uses a slot's `store/` as the stage. |
| Slot | One `.qpk-history/<id>/` directory. After a publish, the `<id>/` directory that held the stage is a slot. It holds the store that the publish replaced. After `qpk rollback`, that is the generation rolled back from. `.quickpack/.qpk-previous` names the slot of the generation before the installed one. Without that file, `qpk rollback` stops with `NoPreviousInstallation`: after a first install, after `qpk clean`, or if the replaced store was damaged and had no earlier generation. [history.zig](../packages/quickpack/src/history.zig) is the only code that writes this file and removes slots. (The code also calls a package directory in the store a slot; this page does not.) |
| Permit | The machine-local file that approves one build. |
| Vendored package | A package that `qpk` installs through the [adapter](QUICKPACK-ADAPTERS.md#terms) layer instead of as a native quickpack. This is a repository with no `quickpack.yaml`, or one whose lock entry records a non-native adapter kind; then the synthesized manifest replaces its `quickpack.yaml` (`prefersAdapted` in `packages/quickpack/src/dep_manifest.zig`). Call such a package "vendored", never "adapted". The adapter keeps its name: the `qpk` adapter layer, the overlay files under `adapters/`, and the `adapter:` field in `quickpack.yaml` and `quickpack.lock`. The `qpk adapt` command and the `.quickpack-adapted.yaml` file also keep their names for now. |
