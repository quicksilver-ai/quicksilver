# Quickpack support and layout

[Roadmap](QUICKPACK-EPIC.md) · [Dependency graph](QUICKPACK-GRAPH.md) · [Patching](QUICKPACK-PATCHES.md) · [Adapters](QUICKPACK-ADAPTERS.md) · [Profiles](../packages/quickdevice/README.md) · [Verification](QUICKPACK-VERIFICATION.md)

**Status:** support guide for quicksilver-ai/quicksilver main, checked against 539f9af4 (the recovery-test pointer against fd33ab65) on 2026-12-21. "We" is the Quicksilver maintainers. We checked the `qpk gc` retention rule and the slot pin paragraph against 58fa2642, and the direct-file license line against 275fca6e, on 2026-12-22. We checked the build approval steps and the permit location against e0e1752c on 2026-12-22. We checked the `.qpk-history/` and `qpk gc` sentences against merge batch 5 (fc2ebcc05) on 2026-12-24.

This page tells you which platforms the Quickpack release supports and how to check the publisher key before you install it. It then gives the procedures to upgrade and recover a project, add local and URL dependencies, and reproduce the acceptance test. Quickpack (`qpk`) is the package manager. Quickdevice is the device-probe tool that ships with it ([profiles](../packages/quickdevice/README.md)). [QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md) explains the design. Its [Terms](QUICKPACK-DESIGN.md#terms) table defines lock, section, generation, slot and permit.

## Why keep a flat project store?

| Reference | How dependencies are located | Consequence for native packages |
| --- | --- | --- |
| [npm default](https://docs.npmjs.com/cli/v11/commands/npm-install/#install-strategy) | Hoist shared versions and nest duplicates when required | Physical depth can grow with conflicting versions |
| [pnpm isolated layout](https://pnpm.io/symlinked-node-modules-structure) | Share content through hard links and express the graph with symbolic links | Bounded physical depth with link handling required for copying and archiving |
| [Yarn Plug’n’Play](https://yarnpkg.com/features/pnp) | A loader maps each requester to its dependencies | Explicit selection, but native compilers need a filesystem path |
| [Yarn node-modules mode](https://yarnpkg.com/features/linkers) | Conventional directory tree with hoisting | Broad compatibility with tools expecting that tree |
| Quickpack | Real sibling directories under each project-local package kind. Lock records parent edges. | No loader or dependency symlink forest. Use `qpk path` for a specific requester's files. |

- Flatness applies to package roots. qpk keeps the upstream layout inside each package.
- Keep `quickpack.yaml` and `quickpack.lock` in source control. Ignore `.quickpack/` and `.qpk-history/`. `.qpk-history/` holds the rollback slots and partial Hugging Face downloads.
- qpk materializes each package as a real directory under the project's `.quickpack/<kind>/<name>`, cloned via copy-on-write (CoW) from the per-user shared store unless `--local` is passed. Project paths do not depend on the store layout.
- A directory layout alone does not isolate untrusted build scripts.

## Support matrix

This page covers qpk 0.7.5 and Quickdevice 0.1.4, the versions of the release `qpk-v0.7.5`. The release workflow builds both with Zig 0.17.1 (`scripts/ci/pins.tsv`).

[Release run 53190956512](https://github.com/quicksilver-ai/quicksilver/actions/runs/53190956512) prepared the release [qpk-v0.7.5](https://github.com/quicksilver-ai/quicksilver/releases/tag/qpk-v0.7.5) at commit `eab9489528b6d7aecb1763e1c7169eb27fd3c2e0`. Each host passed binary and source installation, version checks, device probe, frozen and offline replay, and project rollback. A receipt is the `receipt.json` file that `scripts/test-qpk-acceptance.sh` writes on each host. The `qualify` job matched all three archives to their native receipts. The release holds the archives that this run tested. Before you trust a release, check its key as [Publisher key verification](#publisher-key-verification) describes.

| Target | Acceptance artifact ID | Release archive SHA-256 |
| --- | --- | --- |
| darwin-arm64 | 18425815092 | `7ce89a4c712cc09792c30d4c11d9db43fbba4a7b715aa2416efe22d9fc2890fc` |
| linux-x86_64 | 18424640319 | `5a3c672bf46e448f4291a28dd357bd03b4703164b2526ff8af8ef5ea20e337e6` |
| linux-arm64 | 18424008056 | `8b5bcb303c17f282db75f86642012897337f3066d9e0bd1f4eed51ba7ec925a1` |

The release workflow, [release-qpk.yml](../.github/workflows/release-qpk.yml), prepares the releases of two packages: `qpk`, with the tag `qpk-v<version>`, and `qsrv`, with the tag `qsrv-v<version>`. It has no signing key and publishes nothing. A maintainer signs and publishes the prepared files on their own computer. These rules apply:

- First raise the version in a pull request. Then merge the last code.
- To prepare a release, run `scripts/release-qpk-run.py`. It starts the workflow on `main` with the input `dry_run` and waits for the result. It starts a new run only when GitHub had no Mac for a job, and never while a run of the same commit is under way. You can also start the workflow by hand; `dry_run` is on by default. A pushed tag starts nothing.
- The job `stage` builds the programs once on each host and tests the packed files there. The files that get published are compared with the digests of that build. A release needs two Mac jobs: `stage` and `quickstart`.
- The job `source` runs the Quickpack and Quickdevice unit and recovery tests, the project suites, a build of each package in a project of another repository, and the check of each package's source, with a `qpk` built from the same commit. Its Mac part can be left out, because the maintainers' own Macs run these suites before a merge. `scripts/release-mac-proof.py` accepts that result only if the merge commit has the same git tree as the tested commit, and that commit has a successful status `quicksilver/mac-tests` from the maintainer for all Mac steps. Otherwise the workflow runs the suites itself. With that result, the check of the sources, `scripts/test-qpk-own-archives.sh`, runs only on the two Linux hosts. The tests of the packed files and the release dry run always run on GitHub's Mac.
- The last job, `qualify`, fails if any other job did not pass. It names each suite that was left out, with both commits, both trees and the status.
- Every run builds and tests both packages, so an error in one also stops a release of the other. `scripts/prepare-qpk-release.sh` alone decides which package a tag means and which files its release holds.
- A release needs passing receipts from the same run, attempt and commit (`scripts/verify-qpk-receipts.py`). Rerun all jobs together when you repeat qualification. In a release of `qpk`, `provenance.json` holds these receipts. In a release of `qsrv`, it holds the digests of the `qsrv` archives.
- `scripts/ci/pins.tsv` pins the Zig distribution hashes. If you set the repository variables `QPK_ZIG_MAC_ARM64_SHA256`, `QPK_ZIG_LINUX_X64_SHA256` and `QPK_ZIG_LINUX_ARM64_SHA256`, each must match its pin.
- The `rehearse-publish` job runs once for each package and assembles its release files. It rehearses `qpk publish` against a local stand-in for GitHub (`scripts/rehearse-qpk-release.py`). For `qpk` it also runs `install-qpk.sh` on the result. `scripts/test-qsrv-install.py` tests `qpk install qsrv` on each host.
- The same job then uploads the files as the artifact `prepared-quickpack` or `prepared-quickserve`. They count only if the whole run is green. They expire under the repository retention settings.
- Before you publish, download both artifacts into one folder with `gh run download <run> -p 'prepared-*' -D <folder>`. Then run `scripts/test-release-new-user.py --run <run> --run-files <folder> --work <new folder>` on an Apple silicon Mac. It installs the files as a new user and as a user of today's versions, and with Homebrew. If you release `qwen4` or `omlx` at the same time, name their commits too (`--help`). Then run `scripts/test-release-serve.py` with the same `--work` on an M5 Mac that has the models. `scripts/publish-qpk-release.sh` names the first test, but does not check that it ran.
- `scripts/publish-qpk-release.sh` takes the files of such a run, and signs and publishes them with `qpk publish --apply`. First it checks the run, its commit, the digests that GitHub recorded and the signing key. It packs nothing, so a release holds the files that the run tested. It shows the files, and `--dry-run` stops there. Then it checks the private key and Zig, and asks for the tag name before it signs. `--yes` does not ask. Without a terminal, publishing needs `--yes`.
- `qpk publish` writes `release.pub`, `release.json` and `SHA256SUMS`, and signs `SHA256SUMS` with the release key. The release holds `SHA256SUMS`, `SHA256SUMS.sig` and every file that `SHA256SUMS` lists: each native archive, the source archive, `provenance.json`, `release.pub`, `release.json` and, for `qpk`, `install-qpk.sh` and the bootstrap archive. `qpk publish` packs the source archive of every package in the same form: only its own folder. The bootstrap archive (`quickpack-<version>-bootstrap.tar.gz`, from `scripts/qpk-source-archive.sh`) also holds the packages that `qpk` needs, so that `install-qpk.sh --from-source` can build it on a computer without `qpk`.
- The private release key is not in a GitHub secret. `qpk publish` refuses a private key file that other users of the computer can read.

### Install `qpk`

The [quickpack README](../packages/quickpack/README.md#install) shows how to install the released `qpk` and `quickdevice`. To check the publisher key before you run the installer script, see the next section.

### Publisher key verification

From 0.7.0 on, this OpenSSH key signs the `SHA256SUMS` of every `qpk` and `qsrv` release:

```text
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u
```

`packages/quickpack/release-keys.pub` holds it. `qpk` and `qsrv` build that file in, and `scripts/install-qpk.sh` has a copy. Nothing at run time can add a key for `quicksilver-ai`: not `release.pub` from the release, not `allowed_signers`, and not `--trust-publisher`. The variables `QPK_RELEASE_KEY` and `QPK_RELEASE_KEY_SHA256` of older versions do nothing.

`qpk install qsrv` and `install-qpk.sh` check the signature and the digests themselves. To check a downloaded release by hand, run this in the folder with its files. It needs `ssh-keygen` from OpenSSH 8.2 or later:

```sh
echo 'quicksilver-ai ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u' > signers
ssh-keygen -Y verify -f signers -I quicksilver-ai -n qpk-release -s SHA256SUMS.sig < SHA256SUMS
# Expected: Good "qpk-release" signature for quicksilver-ai with ED25519 key ...
shasum -a 256 --ignore-missing -c SHA256SUMS
```

A `qpk` release also has the installer. After this check, run it with `sh install-qpk.sh --version <version>`. A `qsrv` release has no installer script. Its archives are `qsrv-<version>-darwin-arm64.tar.gz`, `qsrv-<version>-linux-arm64.tar.gz`, `qsrv-<version>-linux-x86_64.tar.gz` and `quickserve-<version>-source.tar.gz`.

The release `qpk` 0.6.0 has an older OpenSSL signature (`release.pem`). `qpk` 0.7.0 and the installer on `main` do not accept it. To move from 0.6.0 to a newer version, run the [installer from `main`](../packages/quickpack/README.md#install) again. A saved copy of the 0.6.0 installer refuses the newer releases.

When the key changes, a version that the old key signed brings both keys, and the releases after it can use the new one. A `qpk` that is not updated in between refuses releases with only the new key; run the installer again then. If the key is stolen, a new version removes it. A `qpk` that is not updated goes on trusting the stolen key, because nothing can recall it.

`scripts/install-qpk.sh` works as follows:

- It verifies `SHA256SUMS.sig` with `ssh-keygen` against its built-in key, and the digest of each file that it uses, before it unpacks anything. It refuses a `[test-key]` build of `qpk`.
- `QPK_INSTALL_DIR` replaces the default install directory, `~/.local/bin`. It must be an absolute path. `qpk` links package commands into the same folder.
- It adds a line that sources `<install directory>/qpk-env` to a shell start file, as `qpk` does for a user install ([PATH and shell start files](QUICKPACK-DESIGN.md#path-and-shell-start-files)). `--no-modify-path` stops this. So does `QPK_NO_MODIFY_PATH` set to any non-empty value except `0`, `false` or `no`.
- `--version X.Y.Z` installs that release instead of the newest one.
- `--release-dir DIR` reads the release files from `DIR`, an offline copy of the same signed release, instead of downloading them. The checks stay the same.
- `--from-source` builds from `packages/quickpack` inside the unpacked bootstrap archive. Up to release 0.7.7, the source archive has that form. It needs the Zig version that the installer names (`zig_version`).
- `--recover` completes or undoes an install that stopped, removes its leftovers, and installs nothing. It takes no other option.
- It needs Python 3 and `ssh-keygen` from OpenSSH 8.2 or later, plus curl for remote downloads. macOS has `ssh-keygen`. A small Linux container often does not: install `openssh-client` (apt), `openssh-keygen` (apk) or `openssh` (dnf).
- On a Mac, the ready-built `qpk` and `quickdevice` need Apple silicon and macOS 15.0 or newer. The installer reads this minimum from the programs, and on an older macOS it stops and names both versions. It also refuses a program that is built for another Apple platform, or that names no platform.
- When Ctrl-C, Ctrl-\, SIGTERM or SIGHUP stops it, it ends the program that it runs, for example curl or a build, and removes its own staging folder, `.qpk-staging-*` in the install directory. After an end without cleanup, for example SIGKILL, the next install or `--recover` removes the folder. Neither removes the folder of an installer that still runs. Ctrl-Z also stops that program until the installer goes on.
- A download that gets no connection within 30 seconds, or less than 1 KB per second for 60 seconds, is stopped. The installer tries three times.

For third-party packages, `qpk` verifies ready-built releases with OpenSSH `ssh-keygen -Y` signatures (`release.pub` + `SHA256SUMS.sig`, namespace `qpk-release`) against `${XDG_CONFIG_HOME:-~/.config}/qpk/allowed_signers` (managed with `qpk trust add|list|remove`, or per-invocation repeatable `--trust-publisher <owner>=SHA256:...`). A public key stored in the same repository or release does not prove who the publisher is — compare the `SHA256:...` fingerprint against an independent source before trusting it. On machines without `ssh-keygen` (OpenSSH >= 8.2), unknown third-party releases build from source while trusted publishers fail closed (install `openssh-client` or run `qpk trust remove <publisher>`). From a trusted publisher, and from `quicksilver-ai`, `qpk` takes files only from a signed release or a named full commit. If it stops with `UnsignedPublisherSource`, put the `rev:` line from the message into `quickpack.yaml`, or ask the publisher for a signed release.

To install 0.6.0, or to build it from source, use the `install-qpk.sh` of the `qpk-v0.6.0` release. That release does not sign its installer, so compare it with `scripts/install-qpk.sh` at the tag `qpk-v0.6.0` before you run it.

## Upgrade and recover

1. Back up or commit `quickpack.yaml` and `quickpack.lock`. Run `qpk lock` (or `qpk install`) to migrate a version 4 lockfile to version 5 (`qpk lock` also migrates older v1/v2/v3 locks; [lock rules](QUICKPACK-DESIGN.md#the-lock)). Until migrated, `qpk verify`, `qpk install --frozen`, `qpk install --offline`, `qpk run`, `qpk approve`, `qpk scan`, `qpk publish`, and `qpk patch edit` refuse version 4 lockfiles with `LegacyLockfile` and a migration hint. Review the change with `git diff quickpack.yaml quickpack.lock`. `qpk install <name>` can leave a partial lock, so run an unfiltered `qpk install` before you commit the lock.
2. Run `qpk update` for an intentional refresh (in a project, `qpk add`, `qpk lock`, and `qpk update` never run builds; `qpk add` and `qpk update` keep the finished builds of unchanged packages from the shared store and name each package that is not built). `qpk install` runs dependency builds by default (`--no-build` opts out; `--allow-builds` remains supported) and reuses cached prepared sources and approved build outputs from the per-user shared store (`$QUICKPACK_HOME/store/`, default `~/.quickpack/store/`, `0700` owner-only) via handle-based copy-on-write (CoW) clones (`clonefile` on macOS APFS, `ficlone` on Linux Btrfs/XFS, or streaming copy fallback on filesystems without reflinks such as Linux ext4; when at least one package is materialized from the store, qpk prints once per install which mode was used). Pass `--local` to bypass the shared store, `--rebuild` to force a fresh build and update the project receipt (refreshing the shared store entry on a best-effort basis when the store is in use and not busy), or `-g`/`--global` to manage packages in `$QUICKPACK_HOME/global/`. Run these commands in the folder that holds `quickpack.yaml`. In any other folder, `add`, `install <name>`, `remove` and `uninstall` make a user install ([User installs and commands](QUICKPACK-DESIGN.md#user-installs-and-commands)). To approve a build:
   - On an interactive terminal, run `qpk install`. For every package whose exact build inputs have no permit yet, `qpk install` displays the package, the target, the terminal-escaped build command and each variable that the adapter sets for the build. It also displays the first 16 hex characters of the source digest and of the permit digest, and up to five places with suspicious words in files that can run. Then it prompts once `[y/N]` for all of them, before the first build. Answering `y` or `yes` saves a user-global permit for each and runs the builds; anything else (or non-TTY) saves no permit, runs no build and fails closed with `BuildApprovalRequired`.
   - In headless CI (non-TTY), review the build script and source first, run `qpk approve` with the same `--endpoint` or `--device` as the install, then run `qpk install` (or `qpk install --allow-builds`). `qpk approve` covers every build of the project, `qpk approve <name>` only the build of that package. It stages the inputs, prints each command and its adapter variables, writes the permits, runs no build and activates nothing.

   These approval rules apply:
   - Each direct or transitive package that has a build needs its own permit. A package without a build command needs none.
   - A permit is a machine-local file in `approvals/` under the qpk home directory (`$QUICKPACK_HOME`, or `$HOME/.quickpack` when it is not set or is empty). qpk never takes a permit from a downloaded lock, manifest or package (`packages/quickpack/src/approval.zig`).
   - A `qpk-build-v5` permit covers the package name, the build command, the patches, the source, the prepared files, the target (`section_key` and endpoint), `PATH`, the declared adapter variables, the Xcode, the Zig compiler and the git settings of the environment (`digestCommand` in `approval.zig`). It is user-global across projects on the same machine, so approving a pinned version once carries across projects; any change to the build inputs requires fresh approval.
   - After an update of Xcode or Zig, or a change of `GIT_CONFIG_*` or `GIT_ALLOW_PROTOCOL`, `qpk install` asks again and builds again. Until then the installed files stay valid, and `qpk verify` prints a note that names the change. A new password in a git setting changes nothing: qpk never stores or prints it.
   - A build runs with the operating-system permissions of the calling user in its own process group (torn down before post-build scanning). [QUICKPACK-DESIGN.md](QUICKPACK-DESIGN.md#fetch-scan-and-build) says where qpk stores permits and describes the build environment.
3. Run `qpk tree` and `qpk verify`. `qpk install --frozen` reproduces a complete lock and fails if the result changes it. `qpk install --offline` uses only the project store (`.quickpack/`) and the per-user shared store (`$QUICKPACK_HOME/store/`, unless `--local` is passed) and makes no network request. A miss in both fails with `StoreMiss`.
4. If an upgrade fails, run `qpk verify` and `qpk tree` before you change anything. `qpk rollback` restores the previous complete install and its lock without network access. An install passes over an older version that is damaged, or that an older qpk wrote in a form that is no longer checked, for example with a version 4 lock; it names the version and the reason. If the version changes later, `qpk rollback` stops with `PreviousDamaged` and names the slot. If a package of that install is not built, it says so; run `qpk install` to build it. Then restore the matching manifest and patch files from version control and run `qpk verify` again. If a shared-store entry fails integrity verification, `qpk install` names the package, gets or builds it again and replaces the entry. With `--offline` it stops with `StoreCorrupted` and changes nothing: run `qpk install` without `--offline`. `qpk store gc` also removes corrupted entries, and every entry that neither the project in the current folder nor your user packages use. Entries that only your other projects use go too: those projects keep their own copies in `.quickpack/`, but their next clean install gets the packages again. `qpk store gc --all` wipes the cache.
5. Run one `qpk` command at a time per project directory. Shared-store access under `$QUICKPACK_HOME/store/` is synchronized with `flock(2)` (`LOCK_SH` during installs/clones, `LOCK_EX` during `qpk store gc`), so concurrent installs across different projects are safe. Every command that opens the project generation runs crash recovery first (`openGeneration` in `packages/quickpack/src/fetcher.zig`). `qpk scan` runs the same recovery through a read-only view. A failed or interrupted `add`, `remove` or `install <spec>` does not change `quickpack.yaml`. One exception: if the install succeeds and linking a command or editing a shell start file then fails, `quickpack.yaml` and the lock keep the new package.

A program that runs while qpk replaces its package keeps what it has loaded, and takes the files that it opens later from the new version. So restart it after an update. After `install`, `add`, `update`, `remove`, `rollback` and `clean`, qpk names the programs of your user that still run from a package that changed or went, with their process number. It only says so: it never stops a program, and the exit code stays the same. It finds a program by its program file, its libraries, the folders that it has open, and a path on its command line (`packages/quickpack/src/running.zig`). It cannot find every program, so no such message does not mean that nothing runs. A program that works in the folder of a package is named only at the first update after it started. Each update moves the whole installed folder, so the program then runs the older version of every package until you restart it. `qpk gc` keeps an older version that it finds in use, and names the program. If it cannot check all programs, it says so and keeps all older versions.

Run `qpk gc --dry-run` to see what `qpk gc` would remove. `qpk gc` removes every partial Hugging Face download under `.qpk-history/.partial/hf-*`. It also removes what a killed command left in `.qpk-history/.tmp-*`, `.qpk-history/.trash-*` and `.qpk-history/kept-*`; so does every other command that changes the project. A `kept-*` folder that holds the folder of qpk itself (`store`, `global` or `approvals`) stays, and qpk names it. It keeps the active rollback chain, pinned slots and slots with unknown or incomplete metadata. It keeps and names each slot that is too old for `qpk rollback`; delete it yourself if you do not need it. It also keeps the rollback chain behind each kept slot. If a slot does not say which version comes before it, `qpk gc` names it and keeps all slots that hold a generation. If nothing is installed, for example after `qpk clean`, it keeps all slots that hold a generation; the first `qpk gc` after the next install removes them (`packages/quickpack/src/history.zig`).

To pin a slot, create a `.pin` entry directly inside the slot directory, at `.qpk-history/<id>/.pin`. A `.pin` at `<id>/store/.pin` does not protect the slot. When `qpk gc` removes such a slot, or `qpk gc --dry-run` would remove it, the command prints a notice. The notice names the slot and `<id>/.pin`. The pin stays outside `<id>/store/`, so it does not change the tree digest in `<id>/digest` that rollback verifies. `qpk rollback` swaps `<id>/store/` with `.quickpack`. The `.pin` stays with the slot, so it then protects the generation that the slot holds.

Patches use strict `git apply -p1` rules. The [patching guide](QUICKPACK-PATCHES.md#unified-diff-format) owns those rules and the command that regenerates a refused patch.

## Add local and URL dependencies

```sh
qpk add ../math
qpk add "/opt/project with spaces/codec" --name codec
qpk add file:///opt/my%20libs/audio --name audio
qpk add path:../monorepo//packages/core --name core
qpk add ../assets/terms.txt --kind asset
qpk add "https://example.org/archive.tar.gz//project/pkg#sha256=$SHA256" --name pkg
qpk add "https://example.org/LICENSE#sha256=$LICENSE_SHA256" --name terms
```

- A direct URL must use HTTPS (`classifyCurlUrl` in `packages/quickpack/src/tools.zig`). qpk also accepts plain HTTP to `127.0.0.1`, for local test fixtures.
- Each direct URL needs a 64-digit SHA-256 from the publisher (`requireContentPin` in `fetcher.zig`). Give it in the `#sha256=` fragment, with `qpk add --sha256`, or as `sha256:` in `quickpack.yaml`.
- For an archive, the SHA-256 is the digest of the downloaded archive file, and qpk checks it before extraction. A pin of the extracted tree fails this check. Replace it with the publisher's archive digest.
- `qpk licenses` and `qpk publish` check a direct file like any other locked package. With no `licenses:` block, they block a direct file, such as the `LICENSE` file above (`--name terms`), unless qpk detects a permissive license in it. An SPDX line that names `MIT` is one example ([license rules](QUICKPACK-DESIGN.md#fetch-scan-and-build)).
- The archive form (`archive//subdir`) extracts only the named subdirectory.
- qpk validates every archive member before extraction. More than 1,000,000 members or more than 16 GiB of uncompressed bytes fails with `ArchiveTooLarge` (`max_archive_entries` and `max_archive_uncompressed_bytes` in `fetcher.zig`).
- For that check, qpk keeps the list of the archive's members in memory: once with the names, once with the details. If both together are larger than 512 MiB, qpk stops and fails with `ArchiveTooLarge` (`MAX_ARCHIVE_LISTING_BYTES` in `tools.zig`). `limits:` does not change this limit.
- These failures come after the download staging directory exists, but before qpk creates any extraction staging directory.
- When a source needs other bounds, set `limits: {entries: N, bytes: N}` on the dependency in `quickpack.yaml`. qpk validates the values and records them in `quickpack.lock`.
- An archive, a commit or a Hugging Face repository must not hold two names that differ only in upper and lower case, such as `Data` and `data`. qpk refuses it with `PathEscape` on every machine and names both, because the default disk of a Mac treats them as one (`one_tree.zig`). For letters outside `a` to `z`, qpk refuses such a pair only on a machine whose disk treats the two as one. Of a commit, only these count: the files that the package takes, and names that differ from the selected paths only in upper and lower case.
- Files named `._*` in a tar archive, which a Mac writes for extra file data, are installed as files on every machine. qpk 0.6.0 and older left them out on a Mac. If `qpk install` then reports another digest for such a package, run `qpk update` once.
- qpk copies local directories, so edits to the installed copy do not change the source.
- After `qpk install <name>`, complete the lock as step 1 of [Upgrade and recover](#upgrade-and-recover) says before a frozen replay.

### Packages from a private server

This section needs a qpk newer than 0.7.3.

qpk refuses an address with a login, such as `https://user:password@host/` or `https://token@host/`, with `AddressHoldsLogin` ([address.zig](../packages/quickpack/src/address.zig)). This applies to `quickpack.yaml`, adapter files, the command line, `QPK_REGISTRY_URL` and `QPK_GITHUB_API_URL`. For SSH, a user name without a password is allowed, as in `git+ssh://git@host/repo.git`. Use one of these ways to log in:

- **Git:** use SSH, or a credential helper of Git. qpk gives Git your Git settings, and Git never asks for a password.
- **Direct download (`https://`):** write the login into `~/.config/qpk/logins`, or `$XDG_CONFIG_HOME/qpk/logins` if that variable is an absolute path ([logins.zig](../packages/quickpack/src/logins.zig)). Each line is a host, a user and a password:

  ```text
  # Lines that start with # do not count.
  files.example.org me my-password
  files.example.org:8443 me another-password
  ```

  Only you may read this file, so run `chmod 600 ~/.config/qpk/logins`. qpk sends a login only to exactly that host and port, and only over HTTPS. After a redirect, another host or port does not get it. A curl older than 7.83.0 without the fix for CVE-2022-27776 can send it to another port of the same host. The first line for a host counts.

Do not write a token into the query of an address, such as `?token=...`. qpk cannot tell it from a normal query, and the address goes into `quickpack.lock`.

If `quickpack.lock` has an address with a login, `qpk install --frozen` and `qpk verify` stop and name the package. Write the address in `quickpack.yaml` without the login, then run `qpk lock` and `qpk install`. Make a new password or token if others could see the old one.

## Reproduce acceptance

After you build both tools, run `scripts/ci/run-test scripts/test-qpk-acceptance.sh`. To test an unpacked pair, set `QPK` and `QUICKDEVICE` to their absolute paths. The script uses a temporary home and project and prints the evidence directory. Its `receipt.json` records these items:

- the digest and version of each executable, and the archive digest when `QPK_ARCHIVE` is set;
- the digest of the device profile;
- each step's command, its expected result (accept or reject) and its exit code;
- snapshots of the installed package's file digests and the manifest, lock, patch and notices digests, including the snapshot after rollback.

The CI rehearsal uploads one receipt per platform. The installer test, `scripts/test-qpk-installer.sh`, signs its staged release with throwaway keys and never publishes a release.

To test crash and full-disk handling, run `scripts/ci/run-test scripts/check-qpk-recovery.sh`. [QUICKPACK-VERIFICATION.md](QUICKPACK-VERIFICATION.md#ci) says what it builds and runs.

The rehearsal and these acceptance tests do not certify arbitrary upstream builds. They do not cover native AMD or NVIDIA hardware. They do not test isolation between incompatible native libraries in one process.

## Signed MLX Python wheels (`mlx-v*-qs.*`)

Prebuilt Apple Silicon wheels for Quicksilver's drop-in `mlx` Python package (`mlx-0.33.0+quicksilver.<N>-cp3{11,12,13}-cp3{11,12,13}-macosx_27_0_arm64.whl`) are built and published by `.github/workflows/release-mlx-wheel.yml` in two stages:

1. **Hosted build (`workflow_dispatch`, `build_run_id` empty):** `scripts/package-mlx-wheel.sh` builds Zig-stripped `libquicksilver.dylib` (`aarch64-macos.27.0`) and all three wheels on the hosted macOS builder, verifies Mach-O headers, `otool -L`, `minos 27.0`, ad-hoc signatures, and PEP 427 archive/RECORD integrity without importing them, and marks the output `not verified, needs a receipt`.
2. **GPU verification & signed publish (`mlx-v<ver>-qs.<N>`):** Bare-metal macOS 27.0+ Apple Silicon GPU hardware downloads those exact wheels and runs `scripts/verify-mlx-wheel-omlx-suite.sh` (clean empty-HOME install and `bindings/mlx/tests/smoke_test.py selfcheck` on `cp311`, `cp312`, and `cp313`, full oMLX compatibility suite on `cp312`, plus full MLX Python parity suite and oMLX model-loading tests on `cp311`/`cp313`). That produces `omlx-suite-receipt.json` bound to the commit, `build_run_id`, and all three wheel SHA-256s. Embedding that receipt in the signed annotated `mlx-v<ver>-qs.<N>` tag triggers `publish`, which downloads the exact wheels from `build_run_id` and refuses to sign or publish unless `scripts/prepare-mlx-wheel-release.sh` verifies every wheel and receipt field fail-closed.

The wheels keep an OpenSSL key of their own. The secret `QPK_SIGNING_KEY_PEM` and the variable `QPK_RELEASE_PUBLIC_PEM` of the GitHub environment `qpk-release` hold it. The deployment tag policy of that environment must allow `mlx-v*-qs.*`.

Verify a downloaded wheel release against the pinned key in `scripts/mlx-wheel-release-key.sha256`:

```sh
openssl pkey -pubin -in release.pem -outform DER | shasum -a 256
# Expected: 7b1855a75b5fce05ee98f6effcc7746973a9a70f287806249dbd0a70ec69d97f
openssl dgst -sha256 -verify release.pem -signature SHA256SUMS.sig SHA256SUMS
shasum -a 256 -c SHA256SUMS
```
