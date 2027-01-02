// SPDX-License-Identifier: Apache-2.0
//! Row family `qpk` (QPK-1, QPK-4, QPK-TARGET-1, QPK-LOCK-1, QPK-LOCK-2, QPK-LOCK-3, QPK-LOCK-4, QPK-STORE-1, QPK-STORE-2, QPK-STORE-3, QPK-STORE-4, QPK-STORE-5, QPK-REUSE-1, QPK-ARGV-1, QPK-BUILD-ENV-1, QPK-CMD-1, QPK-MANIFEST-1, QPK-MANIFEST-2, QPK-MANIFEST-3, QPK-MANIFEST-4, QPK-PKG-MANIFEST-1, QPK-PKG-MANIFEST-2) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

/// The commands with `-g`. A test compares them with the table of the parser.
const GLOBAL_COMMANDS = [_][]const u8{
    "add",       "approve",  "build",   "citations", "clean",
    "gc",        "inspect",  "install", "licenses",  "list",
    "lock",      "notices",  "path",    "recover",   "remove",
    "resolve",   "rollback", "run",     "scan",      "tree",
    "uninstall", "update",   "verify",  "why",
};

/// Any command after a backtick or `&&`, and those with `-g` after a word, a line break or a tab too.
const COMMAND_TEXTS = blk: {
    var texts: []const []const u8 = &.{ "`qpk ", "&& qpk " };
    for (GLOBAL_COMMANDS) |name| {
        for (.{ " ", "\n", "\t" }) |before| texts = texts ++ .{before ++ "qpk " ++ name};
    }
    break :blk texts[0..texts.len].*;
};

/// The calls that write a file without `fsopen.replaceVerifiedFile`, for `QPK-READBACK-1`.
const READBACK_NAMES = [_]root.NameMatcher{
    .{ .exact = "replaceFile" },
    .{ .exact = "replaceFileTracked" },
    .{ .exact = "replaceFileChunks" },
    .{ .exact = "createNewFile" },
    .{ .exact = "writeFileDurable" },
    .{ .exact = "writeLockOnly" },
    .{ .exact = "appendChunks" },
    .{ .exact = "writePidLine" },
};

fn unchecked(comptime file: []const u8, comptime decl: []const u8, comptime name: []const u8, comptime count: u32, comptime reason: []const u8) root.Allow {
    return .{
        .site = .{ .path = "packages/quickpack/src/" ++ file, .decl = decl },
        .name = name,
        .count = count,
        .reason = reason,
        .remover = "a reader in qpk that can refuse this text: then `replaceVerifiedFile`",
    };
}

const READBACK_LOCKS = [_]root.Allow{
    unchecked("fetcher.zig", "installTransactional", "writeLockOnly", 1, "`Lockfile.fileTextAlloc` has read the text back"),
    unchecked("fetcher.zig", "unsealAfterRollback", "writeLockOnly", 1, "`Lockfile.fileTextAlloc` has read the text back"),
    unchecked("fetcher.zig", "installTransactional", "writeFileDurable", 1, "the receipt, which is read from the staged store before it is published"),
    unchecked("fetcher.zig", "publishStage", "writeFileDurable", 2, "the lock, which its callers have read or `Lockfile.fileTextAlloc` has read back; the old lock, byte for byte"),
    unchecked("fetcher.zig", "rollback", "writeFileDurable", 1, "the present lock, byte for byte"),
    unchecked("project_lock.zig", "acquireWrite", "writePidLine", 1, "a process number, which only a message shows"),
    unchecked("history.zig", "displaced", "writeFileDurable", 1, "a digest in hex"),
    unchecked("history.zig", "passOn", "writeFileDurable", 1, "only whether the file is there counts"),
    unchecked("history.zig", "writePointer", "writeFileDurable", 1, "the name of a folder that qpk made, or that `validId` has accepted"),
    unchecked("history.zig", "drop", "writeFileDurable", 1, "the name of a folder that `validId` has accepted"),
    unchecked("history.zig", "movePointerFirst", "writeFileDurable", 1, "the name of a folder that `validId` has accepted"),
};

const READBACK_TEXTS = [_]root.Allow{
    unchecked("adapter.zig", "writeStandaloneManifest", "createNewFile", 1, "`Manifest.fileTextAlloc` has read the text back"),
    unchecked("project_init.zig", "writeProjectFile", "replaceFile", 1, "fixed texts with a checked name; `Manifest.fileTextAlloc` has read the manifest back"),
    unchecked("project_init.zig", "writeProjectFile", "createNewFile", 1, "fixed texts with a checked name; `Manifest.fileTextAlloc` has read the manifest back"),
    unchecked("project_init.zig", "commitGitignore", "createNewFile", 1, "a fixed text"),
    unchecked("project_init.zig", "commitGitignore", "replaceFile", 2, "`prepareGitignore` has checked the size, which is all that its reader can refuse"),
    unchecked("global_store.zig", "ensureGlobalProjectDir", "createNewFile", 1, "a fixed text"),
    unchecked("global_store.zig", "GlobalStore.publish", "replaceFile", 2, "digests in hex; a marker that differs only makes qpk get the package again"),
    unchecked("global_store.zig", "GlobalStore.refreshBuilt", "replaceFile", 1, "digests in hex; a marker that differs only makes qpk build the package again"),
    unchecked("approval.zig", "check", "replaceFile", 1, "the file is read and compared right after"),
    unchecked("bin_links.zig", "markBinsDirty", "replaceFile", 1, "only whether the file is there counts"),
    unchecked("bin_links.zig", "ensureOptionalEnvFileImpl", "replaceFile", 1, "for the shell; qpk only compares the bytes"),
    unchecked("bin_links.zig", "ensureLineInRcFileImpl", "replaceFile", 2, "a start file of the user; `refuseControlBytes` keeps the line of qpk in one line"),
    unchecked("fetcher.zig", "writeNoticesFile", "replaceFile", 2, "Markdown, which qpk only compares; `LargestShare.checkTotal` has checked the size"),
    unchecked("publish_release.zig", "publishPackageRelease", "replaceFile", 1, "release.pub: a key line from `ssh-keygen`, and the signature is checked with it"),
    unchecked("release_sums_cli.zig", "main", "replaceFile", 1, "not shipped: names of Python wheels may have a `+`, and qpk does not read these releases"),
    unchecked("trust.zig", "tryParseAndFingerprintSshPubKeyAlloc", "replaceFile", 1, "a temporary file for `ssh-keygen` in the same call"),
    unchecked("trust.zig", "signAndSelfVerifySumsSsh", "replaceFile", 2, "`ssh-keygen` checks both in the same call"),
    unchecked("trust.zig", "verifyWithSingleOwnerAllowedSigners", "replaceFile", 2, "temporary files for `ssh-keygen` in the same call"),
    unchecked("trust.zig", "checkNovalidateFingerprintAlloc", "replaceFile", 1, "a temporary file for `ssh-keygen` in the same call"),
};

const READBACK_COPIES = [_]root.Allow{
    unchecked("fetcher.zig", "installDepWithOptions", "replaceFile", 1, "a copy of the shim in the project"),
    unchecked("license.zig", "preserveMonorepoAttribution", "replaceFile", 1, "a copy of a licence file of the package"),
    unchecked("main.zig", "cmdSkillInstall", "replaceFile", 2, "skills for other programs; qpk never reads them"),
    unchecked("patch_command.zig", "capture", "replaceFile", 1, "a copy of a file of the package, with the size limit of `patchsrc`"),
    unchecked("patcher.zig", "writePlan", "replaceFile", 1, "a file of the package, which has no format of qpk"),
    unchecked("patcher.zig", "applyPatchBytes", "replaceFile", 1, "a file of the package, which has no format of qpk"),
};

const READBACK_TEST_HELPERS = [_]root.Allow{
    unchecked("binary_inspect.zig", "TestBuilders.writeAndInspect", "replaceFile", 1, "only tests call it"),
    unchecked("global_store.zig", "damageBuiltForTest", "replaceFile", 1, "only tests call it"),
};

pub const rows = [_]Row{
    .{
        .id = "QPK-1",
        .added_by = "qpk-tag-verify",
        .scope = &.{"packages/quickpack/"},
        .include_tests = false,
        .rule = .{
            .untrusted_git_subcommands = .{
                .tool_rows = &.{ "git_untrusted_meta", "git_untrusted_fetch" },
                .allowed_subcommands = &.{
                    "clone",
                    "init",
                    "fetch",
                    "checkout",
                    "sparse-checkout",
                    "update-ref",
                    "ls-tree",
                    "rev-list",
                },
                .verify_owners = &.{
                    .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "verifyCheckout" },
                },
                .verify_subcommands = &.{"rev-parse"},
                .listing_owners = &.{
                    .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "GitListingCache" },
                },
                .listing_subcommands = &.{"ls-remote"},
                .clone_owners = &.{
                    .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "fetchCheckout" },
                },
                .clone_target_ident = "stage_dir",
                .excluded_sites = &.{
                    .{ .path = "packages/quickpack/src/tools.zig" },
                },
            },
        },
    },
    .{
        .id = "QPK-4",
        .added_by = "lockreader-class",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickpack/src/lock_reader.zig" },
            .{ .path = "packages/quickpack/src/manifest.zig", .decl = "Lockfile.decodeForReader" },
            .{ .path = "packages/quickpack/src/manifest.zig", .decl = "Lockfile.decodeForReaderPolicy" },
            // It reads its own new text back before the text becomes `quickpack.lock` (#2362).
            .{ .path = "packages/quickpack/src/manifest.zig", .decl = "Lockfile.fileTextAlloc" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "decodeForReader" },
                    .{ .exact = "decodeForReaderPolicy" },
                },
            },
        },
    },
    // #2061: which of the two manifests in a package folder counts is decided in dep_manifest.zig,
    // from the lock entry. Every other file gets the manifest from there.
    .{
        .id = "QPK-PKG-MANIFEST-1",
        .added_by = "installed-manifest-reader-2061",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/dep_manifest.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "readByAdapterKind" },
                    .{ .exact = "prefersAdapted" },
                },
            },
        },
    },
    // #2061: the reader for folders that are not installed packages. A file that also handles
    // installed packages belongs here only if it reads the project itself or a source.
    .{
        .id = "QPK-PKG-MANIFEST-2",
        .added_by = "installed-manifest-reader-2061",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/dep_manifest.zig" },
            .{ .path = "packages/quickpack/src/adapter.zig" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "loadReleaseCandidateManifest" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installDepWithOptions" },
            .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdResolve" },
            .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdInspect" },
            .{ .path = "packages/quickpack/src/short_names_scan.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "sourceManifest" },
                    .{ .exact = "sourceManifestAt" },
                },
            },
        },
    },
    // #953 R5: target triple calculation and host-probe entry points are confined to
    // `target_context.zig`, `target_triple.zig`, `lookup.zig:tripleFor` (re-export for
    // `quickserve`), and `recipe.zig`.
    .{
        .id = "QPK-TARGET-1",
        .added_by = "lock-section-select-953",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/target_context.zig" },
            .{ .path = "packages/quickpack/src/target_triple.zig" },
            .{ .path = "packages/quickpack/src/lookup.zig", .decl = "tripleFor" },
            .{ .path = "packages/quickpack/src/recipe.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "resolveDeclarationWithEnvAlloc" },
                    .{ .exact = "detectHostProbeAlloc" },
                    .{ .exact = "detectHostProbeWithIoAlloc" },
                    .{ .exact = "detectHostProbeForManifestAlloc" },
                    .{ .exact = "detectHostProbeWithManifestAlloc" },
                    .{ .exact = "profileOsName" },
                    .{ .exact = "profileArchName" },
                    .{ .exact = "hostOsName" },
                    .{ .exact = "hostArchName" },
                    .{ .exact = "effectiveTriple" },
                    .{ .exact = "tripleFor" },
                },
            },
        },
    },
    // #953 R6: lock parsing/serialization and section selection receive only `(backend, os, arch)`
    // triples — never a `DeviceProfile`, `OwnedHostProbe`, `TargetContext`, `MatchProfile`,
    // profile field, or device predicate call.
    .{
        .id = "QPK-LOCK-1",
        .added_by = "lock-section-select-953",
        .scope = &.{
            "packages/quickpack/src/manifest.zig",
            "packages/quickpack/src/lock_reader.zig",
            "packages/quickpack/src/patch_command.zig",
            "packages/quickpack/src/fetcher.zig",
            "packages/quickpack/src/resolution.zig",
            "packages/quickpack/src/graph.zig",
            "packages/quickpack/src/lookup.zig",
        },
        .owners = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "DeviceProfile" },
                    .{ .exact = "MatchProfile" },
                    .{ .exact = "matchesDevice" },
                    .{ .exact = "device_profile" },
                    .{ .exact = "OwnedHostProbe" },
                    .{ .exact = "HostProbe" },
                    .{ .exact = "TargetContext" },
                    .{ .exact = "resolveTargetContext" },
                    .{ .exact = "probe" },
                    .{ .exact = "fromDeviceProfile" },
                    .{ .exact = "accepts" },
                    .{ .exact = "acceptsWithEndpoint" },
                    .{ .exact = "isAttestedFeature" },
                    .{ .exact = "profileOsName" },
                    .{ .exact = "profileArchName" },
                    .{ .exact = "gpu_family" },
                    .{ .exact = "chip" },
                    .{ .exact = "features" },
                    .{ .exact = "tags" },
                    .{ .exact = "device_id" },
                    .{ .exact = "vendor" },
                    .{ .exact = "memory_gib" },
                    .{ .exact = "attested_features" },
                    .{ .exact = "matched_targets" },
                },
            },
        },
    },
    // #953 R6: lock, selection, and host-triple files must not import `quickdevice` or `recipe.zig`.
    .{
        .id = "QPK-LOCK-2",
        .added_by = "lock-section-select-953",
        .scope = &.{
            "packages/quickpack/src/manifest.zig",
            "packages/quickpack/src/lock_reader.zig",
            "packages/quickpack/src/patch_command.zig",
            "packages/quickpack/src/fetcher.zig",
            "packages/quickpack/src/resolution.zig",
            "packages/quickpack/src/graph.zig",
            "packages/quickpack/src/lookup.zig",
            "packages/quickpack/src/target_triple.zig",
        },
        .owners = &.{},
        .include_tests = false,
        .rule = .{
            .strings_only_in_owners = &.{
                "quickdevice",
                "recipe.zig",
            },
        },
    },
    // #953 R6: even `recipe.zig` (which bridges host probes for the status line and `QPK_DEVICE_ID`)
    // may never evaluate dependency target predicates or compute lock-section triples.
    .{
        .id = "QPK-LOCK-3",
        .added_by = "lock-section-select-953",
        .scope = &.{"packages/quickpack/src/recipe.zig"},
        .owners = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "MatchProfile" },
                    .{ .exact = "matchesDevice" },
                    .{ .exact = "fromDeviceProfile" },
                    .{ .exact = "accepts" },
                    .{ .exact = "acceptsWithEndpoint" },
                    .{ .exact = "isAttestedFeature" },
                    .{ .exact = "profileOsName" },
                    .{ .exact = "profileArchName" },
                    .{ .exact = "attested_features" },
                    .{ .exact = "matched_targets" },
                },
            },
        },
    },
    // #2077: a `resolution` says that qpk confirms the entries of a lock section. Only the end of an install
    // computes one, because it knows whether the entries that it keeps are proven.
    .{
        .id = "QPK-LOCK-4",
        .added_by = "lock-seal-owner-2077",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/manifest.zig" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installTransactional" },
            // The digest of one request, over no entries.
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "requestDigest" },
            .{ .path = "packages/quickpack/src/lookup.zig", .decl = "testMakeSection" },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "fingerprintOrder" }} } },
    },
    // #976 / #1086: live store directory access and classification are owned by `store.zig`
    // (`store.Store.open*`) and `manifest.zig` (`STORE_DIR`). Any new caller touching `STORE_DIR`
    // must either go through `store.Store` or declare a justified writer/display allow entry.
    .{
        .id = "QPK-STORE-1",
        .added_by = "store-read-owner-976",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/store.zig" },
            .{ .path = "packages/quickpack/src/manifest.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "InstallOptions" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "default store_root option value for install",
                .remover = "none: install option default",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installTransactional" },
                .name = "STORE_DIR",
                .count = 2,
                .reason = "writer transaction target for live dir ensure and runtime copy",
                .remover = "none: transaction publish writer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "recoverProject" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "passes store root name to installedSection",
                .remover = "none: passes store root to owner helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/history.zig", .decl = "live" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "the owner of .qpk-previous names the installed store",
                .remover = "none: history owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "makeUniqueStagingDir" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "staging directory path under .quickpack/.staging",
                .remover = "none: writer staging path",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "pkg_journal_cfg" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "Generation JournalConfig live_rel target name",
                .remover = "none: Generation journal config",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "extractArchiveSubdir" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "staging directory path for archive extraction",
                .remover = "none: writer staging path",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "normalizedStoreRoot" },
                .name = "STORE_DIR",
                .count = 4,
                .reason = "formats canonical store root path string",
                .remover = "none: path formatter",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdClean" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "reports removed .quickpack store directory after Generation.clearProject",
                .remover = "none: store clean display",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdInit" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "reports the new .quickpack after qpk init",
                .remover = "none: store init display",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/project_init.zig", .decl = "STORE_DIRS" },
                .name = "STORE_DIR",
                .count = 3,
                .reason = "names the initial .quickpack subdirectories that qpk init creates",
                .remover = "none: store init writer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdScan" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "computes absolute store root path to classify scan target",
                .remover = "none: scan target classification",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdVerify" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "passes store root name to fetcher.verifySection",
                .remover = "none: verify display and owner helper call",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "hasStoreDirSegment" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "checks path segment equality against STORE_DIR name",
                .remover = "none: string path segment predicate",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "runInstallWithGen" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "passes live store root name to runtimeLibrariesForSectionCmd",
                .remover = "none: passes store root to owner helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "verifyStoreTrusted" },
                .name = "STORE_DIR",
                .count = 1,
                .reason = "passes store root name to fetcher.verifySection",
                .remover = "none: passes store root to owner helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runScriptImpl" },
                .name = "STORE_DIR",
                .count = 3,
                .reason = "sets QUICKPACK_ROOT env var and formats user diagnostic hint",
                .remover = "none: runner env and display",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "STORE_DIR" },
                },
            },
        },
    },
    // #976 / #1086: literal ".quickpack" store path forms (`.quickpack`, `.quickpack/...`,
    // `./.quickpack`, `.../.quickpack`) are confined to `manifest.zig` (`STORE_DIR`) and
    // `store.zig`, with explicit allow entries for `~/.quickpack` home path and test helpers.
    .{
        .id = "QPK-STORE-2",
        .added_by = "store-read-owner-976",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/store.zig" },
            .{ .path = "packages/quickpack/src/manifest.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "walkPackagesQuickpackManifests" },
                .name = ".quickpack",
                .count = 1,
                .reason = "test helper skips .quickpack dirs while walking workspace manifests",
                .remover = "none: test helper directory skip",
            },
        },
        .include_tests = false,
        .rule = .{
            .strings_match_only_in_owners = .{
                .exact = &.{".quickpack"},
                .prefixes = &.{ ".quickpack/", "./.quickpack" },
                .suffixes = &.{ "/.quickpack", "/.quickpack/" },
            },
        },
    },
    // #976 / #1086: ScanView must never cache or expose a second live-store decision (`LiveState`/`live_state`).
    .{
        .id = "QPK-STORE-3",
        .added_by = "store-read-owner-976",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "LiveState" },
                    .{ .exact = "live_state" },
                },
            },
        },
    },
    // #2036: only `StorePlace` takes the store of a project out of its place, because it looks for a qpk home
    // before and after. The two folder helpers are its own. `goBack` moves a store without the flush of #2314, so
    // only `trade` and `look` may call it.
    .{
        .id = "QPK-STORE-4",
        .added_by = "qpk-home-guard-2036",
        .scope = &.{"packages/quickpack/src/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/activation.zig", .decl = "swapStoreFolders" },
            .{ .path = "packages/quickpack/src/activation.zig", .decl = "moveStoreFolder" },
            .{ .path = "packages/quickpack/src/activation.zig", .decl = "StorePlace" },
            .{ .path = "packages/quickpack/src/activation.zig", .decl = "StorePlace.trade" },
            .{ .path = "packages/quickpack/src/activation.zig", .decl = "StorePlace.look" },
            .{ .path = "packages/quickpack/src/activation.zig", .decl = "StorePlace.goBack" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "commitStagedInstall" },
                .name = "exchangeZ",
                .count = 1,
                .reason = "swaps the folder of one package inside the store, never the store",
                .remover = "none: package folder publish",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "exchangeZ" },
                    .{ .exact = "swapStoreFolders" },
                    .{ .exact = "moveStoreFolder" },
                    .{ .exact = "goBack" },
                },
            },
        },
    },
    // A plain rename could take the store out of its place too (#2036), or make a tree reachable before it is on
    // the disk (#2314): only `flushAndMoveTreeAt` flushes it first. The checker cannot tell a file from a tree,
    // so each function that renames is listed, with the reason why its rename needs no flush of a tree.
    .{
        .id = "QPK-STORE-5",
        .added_by = "qpk-home-guard-2036",
        .scope = &.{"packages/quickpack/src/"},
        .owners = &.{},
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "StorePlace.flushAndMoveStage" },
                .name = "flushAndMoveTreeAt",
                .count = 1,
                .reason = "the store of a project gets its place, and `StorePlace.trade` looks for a qpk home",
                .remover = "none: the owner of the project store",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "GlobalStore.publish" },
                .name = "flushAndMoveTreeAt",
                .count = 1,
                .reason = "a new entry of the shared store",
                .remover = "none: the owner of the shared store",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "GlobalStore.refreshBuilt" },
                .name = "flushAndMoveTreeAt",
                .count = 1,
                .reason = "a build of the shared store that is made again",
                .remover = "none: the owner of the shared store",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "moveFileDurable" },
                .name = "renameAtZ",
                .count = 1,
                .reason = "a file of the journal or a lock file, flushed when it is written; it refuses a folder",
                .remover = "none: journal and lock files",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "replaceSymlinkDurable" },
                .name = "renameAtZ",
                .count = 1,
                .reason = "one link; the flush of its folder writes it",
                .remover = "none: link publish",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "moveStoreFolder" },
                .name = "renameAtZ",
                .count = 1,
                .reason = "a store that leaves its place, or a home that goes back into it at once (`StorePlace.goBack`)",
                .remover = "none: QPK-STORE-4 lists its callers",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "moveIntoHistory" },
                .name = "moveAsideAt",
                .count = 1,
                .reason = "a store or slot that is removed",
                .remover = "none: removal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "putBackIfHome" },
                .name = "renameExclusiveAtZ",
                .count = 1,
                .reason = "a qpk home that goes back at once; another qpk can be writing in it",
                .remover = "none: home guard of `qpk clean`",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "Generation.finishTemp" },
                .name = "renameAtZ",
                .count = 1,
                .reason = "a stage gets its name in the history; the publish flushes it before the swap",
                .remover = "none: slot name",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "renameRelAt" },
                .name = "renameAtZ",
                .count = 1,
                .reason = "a downloaded file outside the store; the next run checks its SHA-256",
                .remover = "none: partial downloads",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "movePartialTreeToInstall" },
                .name = "renameAtZ",
                .count = 1,
                .reason = "a download moves into the stage; the publish flushes the stage",
                .remover = "none: move inside the stage",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "replaceDirFromStaging" },
                .name = "renameAtZ",
                .count = 1,
                .reason = "a package moves inside the stage; the publish flushes the stage",
                .remover = "none: move inside the stage",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "commitStagedInstall" },
                .name = "renameAtZ",
                .count = 1,
                .reason = "a package moves inside the stage or a temporary folder; the publish flushes the stage",
                .remover = "none: move inside the stage",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/bin_links.zig", .decl = "syncPackageBins" },
                .name = "renameAtZ",
                .count = 1,
                .reason = "one command link; the flush of its folder writes it",
                .remover = "none: link publish",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/bin_links.zig", .decl = "reconcileGlobalBins" },
                .name = "renameAtZ",
                .count = 1,
                .reason = "one command link; the flush of its folder writes it",
                .remover = "none: link publish",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publisher_keys.zig", .decl = "generate" },
                .name = "renameExclusiveAtZ",
                .count = 1,
                .reason = "one key file, flushed right before",
                .remover = "none: key file publish",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "renameAtZ" },
                    .{ .exact = "renameExclusiveAtZ" },
                    .{ .exact = "moveAsideAt" },
                    .{ .exact = "flushAndMoveTreeAt" },
                },
            },
        },
    },
    // #1550: `mayServe` alone decides whether files that are already there serve a dependency.
    // The fetch sets their origin; the resolver's cache is read only beside that question.
    .{
        .id = "QPK-REUSE-1",
        .added_by = "known-publisher-1550",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/global_store.zig" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "SlotFacts" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "InstallOptions" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "ResolvedNode" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "CachedSlot" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "mayServe" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installDepWithOptions" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "runPackageBuild" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "GraphResolver" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "GraphResolver.deinit" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "GraphResolver.visitDep" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "facts" },
                    .{ .exact = "verified_release" },
                    .{ .exact = "staged_cache" },
                    .{ .exact = "cloneOrDropDamaged" },
                },
            },
        },
    },
    .{
        .id = "QPK-ARGV-1",
        .added_by = "qpk-argv",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/main.zig", .decl = "run" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickpack/src/patch_probe.zig", .decl = "main" },
                .name = "minimal",
                .count = 1,
                .reason = "non-shipped differential-test probe entry point reads its single CLI path arg",
                .remover = "none: standalone non-shipped test probe binary",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patch_probe.zig", .decl = "main" },
                .name = "toSlice",
                .count = 1,
                .reason = "non-shipped differential-test probe entry point reads its single CLI path arg",
                .remover = "none: standalone non-shipped test probe binary",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/release_sums_cli.zig", .decl = "main" },
                .name = "minimal",
                .count = 1,
                .reason = "non-shipped single-owner SHA256SUMS/sig helper entry point reads its CLI flags",
                .remover = "none: standalone non-shipped release helper binary",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/release_sums_cli.zig", .decl = "main" },
                .name = "toSlice",
                .count = 1,
                .reason = "non-shipped single-owner SHA256SUMS/sig helper entry point reads its CLI flags",
                .remover = "none: standalone non-shipped release helper binary",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/own_license_check.zig", .decl = "main" },
                .name = "minimal",
                .count = 1,
                .reason = "non-shipped tool of scripts/check-license.sh reads the folders that the script names",
                .remover = "none: standalone non-shipped check binary",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/own_license_check.zig", .decl = "main" },
                .name = "toSlice",
                .count = 1,
                .reason = "non-shipped tool of scripts/check-license.sh reads the folders that the script names",
                .remover = "none: standalone non-shipped check binary",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/git_meta_tests.zig", .decl = "buildTestArchive" },
                .name = "argv",
                .count = 1,
                .reason = "test-only fixture helper constructs child-process argv for tar/zip archive creation",
                .remover = "none: test-only helper in *_tests.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "EnvPolicy" },
                .name = "minimal",
                .count = 1,
                .reason = "EnvPolicy.minimal enum tag (child-process env policy, not std.process.Init.minimal)",
                .remover = "none: unrelated enum tag in tools.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "SPEC_TABLE" },
                .name = "minimal",
                .count = 6,
                .reason = "EnvPolicy.minimal enum value in child-process tool table",
                .remover = "none: unrelated enum tag in tools.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "buildChildEnv" },
                .name = "minimal",
                .count = 1,
                .reason = "EnvPolicy.minimal switch prong in child-process env builder",
                .remover = "none: unrelated enum tag in tools.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "spawnAndRun" },
                .name = "argv",
                .count = 3,
                .reason = "child-process spawn argv parameter in single subprocess owner tools.zig (TL-1)",
                .remover = "none: subprocess spawner owned by TL-1",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "openBatch" },
                .name = "argv",
                .count = 8,
                .reason = "child-process spawn argv builder in single subprocess owner tools.zig (TL-1)",
                .remover = "none: subprocess spawner owned by TL-1",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "run" },
                .name = "argv",
                .count = 36,
                .reason = "child-process spawn argv builder in single subprocess owner tools.zig (TL-1)",
                .remover = "none: subprocess spawner owned by TL-1",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "argsAlloc" },
                    .{ .exact = "argsWithAllocator" },
                    .{ .exact = "argsFree" },
                    .{ .exact = "ArgIterator" },
                    .{ .exact = "iterateAllocator" },
                    .{ .exact = "toSlice" },
                    .{ .exact = "argv" },
                    .{ .exact = "minimal" },
                    .{ .exact = "Minimal" },
                },
            },
        },
    },
    // #2054: a command changes `quickpack.yaml` only through `manifest_edit.editAlloc`, which keeps the
    // other lines and reads its text back. A whole new text is only for a file that does not exist yet.
    .{
        .id = "QPK-MANIFEST-1",
        .added_by = "manifest-reads-back-2054",
        .scope = &.{ "packages/quickpack/src/main.zig", "packages/quickpack/src/project_init.zig" },
        .include_tests = false,
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickpack/src/project_init.zig", .decl = "renderInitManifestAlloc" },
                .name = "fileTextAlloc",
                .reason = "writes a new file",
                .remover = "none: there is no text to keep",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdAdapt" },
                .name = "fileTextAlloc",
                .reason = "writes a new file",
                .remover = "none: there is no text to keep",
            },
        },
        .rule = .{ .names_only_in_owners = .{ .names = &.{ .{ .exact = "serialize" }, .{ .exact = "fileTextAlloc" } } } },
    },
    // #2054: only `manifest_edit.write` puts a new text into a project's `quickpack.yaml`.
    .{
        .id = "QPK-MANIFEST-2",
        .added_by = "manifest-edit-2054",
        .scope = &.{"packages/quickpack/"},
        .include_tests = false,
        .owners = &.{
            .{ .path = "packages/quickpack/src/activation.zig" },
            .{ .path = "packages/quickpack/src/manifest_edit.zig" },
        },
        .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "writeManifestTracked" }} } },
    },
    // #2054: nobody replaces `quickpack.yaml` past `manifest_edit.write`. `createNewFile` is free: it
    // never touches a file that exists. `qpk init --force` is the exception: see QPK-MANIFEST-4.
    .{
        .id = "QPK-MANIFEST-3",
        .added_by = "manifest-edit-2054",
        .scope = &.{"packages/quickpack/"},
        .include_tests = false,
        .rule = .{ .no_call_with_arg = .{
            .callees = &.{
                .{ .name = "replaceFile", .arg_index = 2 },
                .{ .name = "replaceVerifiedFile", .arg_index = 2 },
                .{ .name = "replaceFileTracked", .arg_index = 2 },
                .{ .name = "replaceFileChunks", .arg_index = 2 },
                .{ .name = "appendChunks", .arg_index = 2 },
            },
            .arg_names = &.{ "MANIFEST_FILE", "quickpack.yaml" },
        } },
    },
    // #2145: `Plan.writeProject` can replace `quickpack.yaml`, and QPK-MANIFEST-3 does not see it, because the path is
    // a variable. Only `qpk init` calls it, where the person asks for new files with `--force`.
    .{
        .id = "QPK-MANIFEST-4",
        .added_by = "init-template-2145",
        .scope = &.{"packages/quickpack/"},
        .include_tests = false,
        .owners = &.{
            .{ .path = "packages/quickpack/src/project_init.zig", .decl = "Plan" },
            .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdInit" },
        },
        .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "writeProject" }} } },
    },
    // #2472: these rows give a non-zero exit to the caller, and tools.zig prints nothing. A run that must succeed
    // goes through `tools.runRequired` or `tools.runProbe`, which print what failed and what the program said.
    // Each other call is a probe whose exit code is an answer, listed with that answer.
    .{
        .id = "QPK-TOOL-1",
        .added_by = "tool-failure-2472",
        .scope = &.{"packages/quickpack/src/"},
        .owners = &.{.{ .path = "packages/quickpack/src/tools.zig" }},
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickpack/src/config.zig", .decl = "localConfigPathOptionalAlloc" },
                .name = "run",
                .reason = "outside a git repository there is no local configuration",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "hasLocalGitConfig" },
                .name = "run",
                .reason = "git config --get exits 1 when the key is not set, and the tag then names quickpack-release",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "runPublishRefTransaction" },
                .name = "run",
                .reason = "prints git's words with the package whose tag git names",
                .remover = "none: the owner of the ref transaction",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "rollbackCreatedTags" },
                .name = "run",
                .reason = "takes tags back after a failure that is already printed",
                .remover = "none: a cleanup",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_release.zig", .decl = "releasedCommitsAlloc" },
                .name = "run",
                .reason = "a fetch that may fail: the comparison after it names the commit that is not here",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_release.zig", .decl = "resolveRemoteRepoSlugAlloc" },
                .name = "run",
                .count = 2,
                .reason = "a remote without an address on GitHub has no owner/repo",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_release.zig", .decl = "deleteRemoteTag" },
                .name = "run",
                .reason = "a tag that cannot be deleted is a warning: the failure before it is the one that ends the command",
                .remover = "none: a cleanup",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_release.zig", .decl = "verifyLocalSignedAnnotatedTagAlloc" },
                .name = "run",
                .reason = "a tag that git cannot show as a tag object is refused as not annotated",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_release.zig", .decl = "publishPackageRelease" },
                .name = "run",
                .reason = "gh says 'release not found' when there is none; any other failure prints gh's words",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/resolution.zig", .decl = "LastCommit.read" },
                .name = "run",
                .reason = "a file that the last commit does not hold is not committed",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runShellCommand" },
                .name = "run",
                .reason = "the exit code of the script is the exit code of qpk",
                .remover = "none: qpk run and qpk build",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runBuildCommand" },
                .name = "run",
                .reason = "the exit code of the command is the exit code of qpk",
                .remover = "none: qpk run and qpk build",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/trust.zig", .decl = "tryParseAndFingerprintSshPubKeyAlloc" },
                .name = "run",
                .reason = "ssh-keygen refuses text that is not a public key, and the caller names the key",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/trust.zig", .decl = "deriveSshPublicKeyFromSigningKeyAlloc" },
                .name = "run",
                .reason = "a key that ssh-keygen cannot read is taken from the .pub file next to it",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/trust.zig", .decl = "verifyWithSingleOwnerAllowedSigners" },
                .name = "run",
                .reason = "the exit code is the answer of the signature check",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/trust.zig", .decl = "checkNovalidateFingerprintAlloc" },
                .name = "run",
                .reason = "a signature that ssh-keygen cannot read has no key, and the caller refuses it",
                .remover = "none: a probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/zig_preflight.zig", .decl = "xcodeDirAlloc" },
                .name = "run",
                .reason = "xcode-select fails when no Xcode is chosen",
                .remover = "none: a probe",
            },
        },
        .include_tests = false,
        .rule = .{ .no_call_with_arg = .{
            .callees = &.{.{ .name = "run", .arg_index = 2 }},
            .arg_names = &.{
                "github_api",
                "registry_api",
                "git_publish",
                "git_publish_remote",
                "gh_release",
                "tar_create",
                "openssl_sign",
                "ssh_keygen_sign",
                "ssh_keygen_verify",
                "xcode_select",
                "runner_script",
                "runner_argv",
            },
        } },
    },
    // #2362: a file that qpk or quickdevice reads again passes its own reader before it replaces the old
    // one (`fsopen.replaceVerifiedFile`). Each other writer has a row that says why it needs no such check.
    .{
        .id = "QPK-READBACK-1",
        .added_by = "read-back-2362",
        .scope = &.{ "packages/quickpack/src/", "packages/quickdevice/src/" },
        .include_tests = false,
        .owners = &.{
            // It writes what its callers give it. They have rows here, or `QPK-MANIFEST-2`.
            .{ .path = "packages/quickpack/src/activation.zig" },
        },
        .allow = &(READBACK_LOCKS ++ READBACK_TEXTS ++ READBACK_COPIES ++ READBACK_TEST_HELPERS),
        .rule = .{ .names_only_in_owners = .{ .names = &READBACK_NAMES } },
    },
    // The build key covers `BuildShell`, so a build gets the user's environment only from there. One read
    // more in `buildEnv` would be a value that changes a build without a new approval. The scope is one
    // file, because only `tools.zig` makes the environment of a program.
    .{
        .id = "QPK-BUILD-ENV-1",
        .added_by = "build-key-v5",
        .scope = &.{"packages/quickpack/src/tools.zig"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/tools.zig", .decl = "Args" },
            .{ .path = "packages/quickpack/src/tools.zig", .decl = "buildChildEnv" },
            .{ .path = "packages/quickpack/src/tools.zig", .decl = "isToolAvailable" },
            .{ .path = "packages/quickpack/src/tools.zig", .decl = "run" },
        },
        .allow = &.{.{
            .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "buildEnv" },
            .name = "env_lookup",
            .reason = "hands the user's environment to BuildShell.read, which the build key covers",
            .remover = "none: the one read",
        }},
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "env_lookup" }} } },
    },
    // #2090: a message names a qpk command only through `command_text`, which knows if it needs `-g`.
    // Mentions count too. The help text of the commands themselves is in `cli_args.zig`.
    .{
        .id = "QPK-CMD-2",
        .added_by = "command-text-2090",
        .scope = &.{ "packages/quickpack/src/", "packages/quickserve/src/" },
        .owners = &.{
            .{ .path = "packages/quickpack/src/cli_args.zig" },
        },
        .include_tests = false,
        .rule = .{ .strings_match_only_in_owners = .{
            .contains = &COMMAND_TEXTS,
        } },
    },
    // #2090: only `run` in `main.zig` says the scope of the process. `QPK-CMD-3` is in `import_closure.zig`.
    .{
        .id = "QPK-CMD-4",
        .added_by = "command-text-2090",
        .scope = &.{ "packages/quickpack/src/", "packages/quickserve/src/" },
        .owners = &.{
            .{ .path = "packages/quickpack/src/process_scope.zig" },
            .{ .path = "packages/quickpack/src/main.zig", .decl = "run" },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "setProcessScope" }} } },
    },
    // #2090: a printed command takes the carried options of the running one from `command_text`, and a site
    // changes them only through its overrides (`with`, `withDevice`, `forScope`, `ofBackend`). So the names of
    // the carried options that decide a target or an archive stay in the parser, the printer and the readers
    // of the command line, and the prose that stood for them is gone. It checks each string literal, not only
    // those in the arguments of `text`/`here`: the owners below read the command line, and their own
    // printed commands are not checked. The help text of `project_init.zig` names `[--endpoint <...>]` inside a
    // longer string, which `exact` does not match. Four named exceptions print `qpk install` or `qpk lock` for
    // another section without its target, because a section has no option for its system and processor: the
    // rows PreviousDamaged/PreviousTooOld and InvalidHistory of `command_error.zig`, and the rollback lines of
    // `fetcher.zig` (`unsealAfterRollback` and the line about other sections); each names the section itself.
    .{
        .id = "QPK-CMD-5",
        .added_by = "command-text-2090",
        .scope = &.{ "packages/quickpack/src/", "packages/quickserve/src/" },
        .owners = &.{
            .{ .path = "packages/quickpack/src/cli_args.zig" },
            .{ .path = "packages/quickpack/src/command_text.zig" },
            .{ .path = "packages/quickpack/src/process_scope.zig", .decl = "invocationOf" },
            .{ .path = "packages/quickpack/src/declaration.zig", .decl = "classify" },
            .{ .path = "packages/quickpack/src/main.zig" },
            .{ .path = "packages/quickserve/src/recipes.zig", .decl = "buildQpkInstallWeightArgv" },
        },
        .include_tests = false,
        .rule = .{ .strings_match_only_in_owners = .{
            .exact = &.{ "--endpoint", "--device", "--from-source", "--trust-publisher", "--local" },
            .contains = &.{ "with the same target", "same qpk add", "same `qpk add", "for that target", "with the same key" },
        } },
    },
    // #2041: the raw text of a command stays in `manifest.zig`. Everybody else prints the view with `{f}`.
    .{
        .id = "QPK-CMD-1",
        .added_by = "command-display-2041",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{
            .{ .path = "packages/quickpack/src/manifest.zig" },
            // `exec` is the executable bit of a test file here.
            .{ .path = "packages/quickpack/src/patcher_cases.zig" },
            .{ .path = "packages/quickpack/src/patcher_table_test.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runBuildCommand" },
                .name = "shell",
                .reason = "hands the command to the shell",
                .remover = "none: runs the command",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runBuildCommand" },
                .name = "exec",
                .reason = "hands the arguments to the program",
                .remover = "none: runs the command",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "runPackageBuild" },
                .name = "shell",
                .reason = "hands the command to the shell",
                .remover = "none: runs the command",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "runPackageBuild" },
                .name = "exec",
                .reason = "hands the arguments to the program",
                .remover = "none: runs the command",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "wrapBuildCommandForSubdirAlloc" },
                .name = "shell",
                .count = 3,
                .reason = "makes the command of a closure from the one of the package",
                .remover = "none: writes a manifest",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "wrapBuildCommandForSubdirAlloc" },
                .name = "exec",
                .reason = "makes the command of a closure from the one of the package",
                .remover = "none: writes a manifest",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "synthesizeFromMonorepoClosure" },
                .name = "script_text",
                .count = 3,
                .reason = "makes the scripts of a closure from those of the package",
                .remover = "none: writes a manifest",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "AdapterOverlay.serializeInto" },
                .name = "writeYamlField",
                .reason = "writes the `build:` of an extra dependency",
                .remover = "none: writes a manifest",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/approval.zig", .decl = "digest" },
                .name = "shell",
                .reason = "makes the view that the permit digest reads",
                .remover = "none: digest input",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdAdd" },
                .name = "shell",
                .reason = "makes the view of --build for the Zig check",
                .remover = "none: makes a view",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/project_init.zig", .decl = "renderInitManifestAlloc" },
                .name = "script_text",
                .reason = "writes the first script of a new manifest",
                .remover = "none: writes a manifest",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdResolve" },
                .name = "writeYamlField",
                .reason = "`qpk resolve` prints YAML for programs",
                .remover = "none: output for programs",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "CliEnv.homeEnv" },
                .name = "shell",
                .count = 2,
                .reason = "the login shell of the user, not a command",
                .remover = "none: another meaning",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/home_env.zig", .decl = "HomeEnv" },
                .name = "shell",
                .reason = "the login shell of the user, not a command",
                .remover = "none: another meaning",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/bin_links.zig", .decl = "ensureBinDirOnPath" },
                .name = "shell",
                .reason = "the login shell of the user, not a command",
                .remover = "none: another meaning",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "shell" },
                    .{ .exact = "exec" },
                    .{ .exact = "script_text" },
                    .{ .exact = "legacyShell" },
                    .{ .exact = "writeYamlField" },
                    .{ .exact = "writeYamlInline" },
                },
            },
        },
    },
};

test "QPK-BUILD-ENV-1: a build reads the user's environment once" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const NO_ALLOW = @import("../tests.zig").NO_ALLOW;
    const a = std.testing.allocator;
    const row = for (zc.table.rows) |r| {
        if (std.mem.eql(u8, r.id, "QPK-BUILD-ENV-1")) break r;
    } else return error.MissingRow;
    const only = [_]zc.Row{row};
    for ([_][]const u8{
        "fn buildEnv(args: anytype) void { read(args.env_lookup); }\n",
        "fn buildEnv(args: anytype) void { read(args.env_lookup); put(args.env_lookup.get(\"CC\")); }\n",
        "fn helper(args: anytype) void { put(args.env_lookup.get(\"CC\")); }\n",
    }, [_]usize{ 0, 1, 1 }) |src, want| {
        var st = try zc.rules.RunState.init(a, &only, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickpack/src/tools.zig", src, &only, NO_ALLOW, &st, &rep);
        try std.testing.expectEqual(want, rep.findings.items.len);
    }
}

test "QPK-REUSE-1: only mayServe compares the origin of reused files" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const NO_ALLOW = @import("../tests.zig").NO_ALLOW;
    const a = std.testing.allocator;
    const row = for (zc.table.rows) |r| {
        if (std.mem.eql(u8, r.id, "QPK-REUSE-1")) break r;
    } else return error.MissingRow;
    const only = [_]zc.Row{row};
    for ([_][]const u8{
        "fn mayServe(facts: anytype) bool { return facts.verified_release; }\n",
        "fn other(x: anytype) bool { return x.verified_release; }\n",
        "fn other(node: anytype) bool { return node.facts.internal; }\n",
        "fn other(self: anytype) usize { return self.staged_cache.count(); }\n",
        "fn other(gs: anytype) void { gs.cloneOrDropDamaged(.src); }\n",
    }, [_]usize{ 0, 1, 1, 1, 1 }) |src, want| {
        var st = try zc.rules.RunState.init(a, &only, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickpack/src/fetcher.zig", src, &only, NO_ALLOW, &st, &rep);
        try std.testing.expectEqual(want, rep.findings.items.len);
    }
}

test "QPK-1: untrusted-git subcommand allowlist enforces single commit reader, listing owner, and staging clone" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
    const a = std.testing.allocator;
    var qpk_row: ?zc.Row = null;
    for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "QPK-1")) qpk_row = row;
    }
    const qpk = qpk_row orelse return error.MissingQpkRow;
    const qpk_rows = [_]zc.Row{qpk};

    const runWithFetcher = struct {
        fn check(alloc: std.mem.Allocator, fetcher_src: []const u8, extra_path: ?[]const u8, extra_src: ?[]const u8, row_slice: []const zc.Row) !zc.Report {
            var st = try zc.rules.RunState.init(alloc, row_slice, NO_ALLOW);
            defer st.deinit(alloc);
            var rep: zc.Report = .{};
            errdefer rep.deinit(alloc);
            try zc.rules.checkBytes(alloc, "packages/quickpack/src/tools.zig", "pub const Tool = enum { git_untrusted_meta, git_untrusted_fetch };\n", row_slice, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(alloc, "packages/quickpack/src/fetcher.zig", fetcher_src, row_slice, NO_ALLOW, &st, &rep);
            if (extra_path) |ep| {
                try zc.rules.checkBytes(alloc, ep, extra_src.?, row_slice, NO_ALLOW, &st, &rep);
            }
            try st.finalize(alloc, row_slice, NO_ALLOW, &rep);
            return rep;
        }
    }.check;

    // 1. Clean baseline: verifyCheckout uses rev-parse, GitListingCache uses ls-remote,
    //    fetchCheckout clones into stage_dir, stageSelection uses dynamic checkout with --literal-pathspecs,
    //    main.zig uses .git_publish rev-parse (different tool row), runtime.zig excluded per D3.
    const clean_fetcher =
        \\pub const GitListingCache = struct {
        \\    pub fn fetchListing(t: anytype, url: []const u8) void {
        \\        t.run(.git_untrusted_meta, .{ .git_args = &.{ "ls-remote", "--", url } });
        \\    }
        \\};
        \\fn verifyCheckout(t: anytype) void {
        \\    t.run(.git_untrusted_meta, .{ .git_args = &.{ "rev-parse", "HEAD^{commit}" } });
        \\}
        \\fn fetchCheckout(t: anytype, url: []const u8, stage_dir: []const u8) void {
        \\    t.runVoid(.git_untrusted_fetch, .{ .git_args = &.{ "clone", "--depth", "1", "--", url, stage_dir } });
        \\    t.runVoid(.git_untrusted_fetch, .{ .git_args = &.{ "fetch", "--depth", "1", "origin" } });
        \\    t.runVoid(.git_untrusted_meta, .{ .git_args = &.{ "update-ref", "--no-deref", "HEAD", "FETCH_HEAD^{commit}" } });
        \\    t.runVoid(.git_untrusted_meta, .{ .git_args = &.{ "ls-tree", "-z", "--name-only", "HEAD" } });
        \\}
        \\fn stageSelection(t: anytype, alloc: anytype) !void {
        \\    var args: @TypeOf(alloc) = .empty;
        \\    defer args.deinit(alloc);
        \\    try args.appendSlice(alloc, &.{ "--literal-pathspecs", "checkout", "HEAD", "--" });
        \\    try args.append(alloc, "a.txt");
        \\    t.runVoid(.git_untrusted_fetch, .{ .git_args = args.items });
        \\}
        \\
    ;
    const clean_main =
        \\fn runPublishGit(t: anytype) void {
        \\    t.run(.git_publish, .{ .git_args = &.{ "rev-parse", "HEAD" } });
        \\}
        \\
    ;
    {
        var r = try runWithFetcher(a, clean_fetcher, "packages/quickpack/src/main.zig", clean_main, &qpk_rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. Mutant: route reads commit with its own rev-parse outside verifyCheckout -> QPK-1.
    {
        const bad = clean_fetcher ++
            \\fn rogueRoute(t: anytype) void {
            \\    t.run(.git_untrusted_meta, .{ .git_args = &.{ "rev-parse", "FETCH_HEAD^{commit}" } });
            \\}
            \\
        ;
        var r = try runWithFetcher(a, bad, null, null, &qpk_rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
        try std.testing.expectEqualStrings("rogueRoute", r.findings.items[0].decl);
    }

    // 3. Mutant: route reads commit with `log --format=%H` or `show-ref` -> QPK-1.
    for ([_][]const u8{
        "fn rogueLog(t: anytype) void { t.run(.git_untrusted_meta, .{ .git_args = &.{ \"log\", \"--format=%H\" } }); }\n",
        "fn rogueShowRef(t: anytype) void { t.run(.git_untrusted_meta, .{ .git_args = &.{ \"show-ref\", \"HEAD\" } }); }\n",
    }) |snippet| {
        const bad = try std.fmt.allocPrint(a, "{s}{s}", .{ clean_fetcher, snippet });
        defer a.free(bad);
        var r = try runWithFetcher(a, bad, null, null, &qpk_rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
    }

    // 4. Mutant: ls-remote outside GitListingCache -> QPK-1.
    {
        const bad = clean_fetcher ++
            \\fn rogueList(t: anytype, url: []const u8) void {
            \\    t.run(.git_untrusted_meta, .{ .git_args = &.{ "ls-remote", "--", url } });
            \\}
            \\
        ;
        var r = try runWithFetcher(a, bad, null, null, &qpk_rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
    }

    // 5. Mutant: full route clones into install_rel instead of stage_dir -> QPK-1.
    {
        const bad_clone_dst =
            \\pub const GitListingCache = struct {};
            \\fn verifyCheckout() void {}
            \\fn fetchCheckout(t: anytype, url: []const u8, install_rel: []const u8) void {
            \\    t.runVoid(.git_untrusted_fetch, .{ .git_args = &.{ "clone", "--depth", "1", "--", url, install_rel } });
            \\}
            \\
        ;
        var r = try runWithFetcher(a, bad_clone_dst, null, null, &qpk_rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
    }

    // 6. Mutant: clone outside fetchCheckout -> QPK-1.
    {
        const bad = clean_fetcher ++
            \\fn rogueClone(t: anytype, url: []const u8, stage_dir: []const u8) void {
            \\    t.runVoid(.git_untrusted_fetch, .{ .git_args = &.{ "clone", "--", url, stage_dir } });
            \\}
            \\
        ;
        var r = try runWithFetcher(a, bad, null, null, &qpk_rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
    }

    // 7. Fail-closed: aliased tool row, non-enum-literal spellings (field access, @field), or computed subcommand -> QPK-1.
    for ([_][]const u8{
        "fn aliasRow() void { const r = .git_untrusted_meta; _ = r; }\n",
        "fn dynSub(t: anytype, sub: []const u8) void { t.run(.git_untrusted_meta, .{ .git_args = &.{ sub, \"HEAD\" } }); }\n",
        "fn fieldAccessRow(t: anytype) void { t.run(t.Purpose.git_untrusted_meta, .{ .git_args = &.{ \"rev-parse\", \"HEAD\" } }); }\n",
        "fn fieldAccessEscaped(t: anytype) void { t.run(t.Purpose.@\"git_untrusted_fetch\", .{ .git_args = &.{ \"fetch\", \"origin\" } }); }\n",
        "fn atFieldRow(t: anytype) void { t.run(@field(t.Purpose, \"git_untrusted_meta\"), .{ .git_args = &.{ \"rev-parse\", \"HEAD\" } }); }\n",
        "fn atFieldFetchRow(t: anytype) void { t.runVoid(@field(t.Purpose, \"git_untrusted_fetch\"), .{ .git_args = &.{ \"fetch\", \"origin\" } }); }\n",
    }) |snippet| {
        const bad = try std.fmt.allocPrint(a, "{s}{s}", .{ clean_fetcher, snippet });
        defer a.free(bad);
        var r = try runWithFetcher(a, bad, null, null, &qpk_rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
    }

    // 8. Missing owner declaration (e.g. verifyCheckout renamed) -> ZC-SCOPE.
    {
        const missing_owner =
            \\pub const GitListingCache = struct {};
            \\fn fetchCheckout() void {}
            \\
        ;
        var r = try runWithFetcher(a, missing_owner, null, null, &qpk_rows);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-SCOPE"));
    }
}

test "QPK-4: Lockfile.decodeForReader is restricted to lock_reader.zig and its manifest.zig definition" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const expectCleanParse = th.expectCleanParse;
    const a = std.testing.allocator;
    var qpk4_row: ?zc.Row = null;
    for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "QPK-4")) {
            qpk4_row = row;
            break;
        }
    }
    const row = qpk4_row orelse return error.MissingQpk4Row;
    const single = [_]zc.Row{row};

    const clean_reader =
        \\pub fn parseBytes(a: anytype, bytes: []const u8) !void {
        \\    _ = try manifest.Lockfile.decodeForReader(a, bytes);
        \\}
        \\
    ;
    const clean_manifest =
        \\pub const Lockfile = struct {
        \\    pub fn decodeForReader(a: anytype, bytes: []const u8) !void {
        \\        return decodeForReaderPolicy(a, bytes, false);
        \\    }
        \\    pub fn decodeForReaderPolicy(a: anytype, bytes: []const u8, rewrite: bool) !void {
        \\        _ = a;
        \\        _ = bytes;
        \\        _ = rewrite;
        \\    }
        \\    pub fn fileTextAlloc(a: anytype, bytes: []const u8) !void {
        \\        return decodeForReaderPolicy(a, bytes, false);
        \\    }
        \\};
        \\
    ;

    const runWithOwners = struct {
        fn check(
            alloc: std.mem.Allocator,
            manifest_src: []const u8,
            extra_path: ?[]const u8,
            extra_src: ?[]const u8,
            row_slice: []const zc.Row,
        ) !zc.Report {
            var st = try zc.rules.RunState.init(alloc, row_slice, NO_ALLOW);
            defer st.deinit(alloc);
            var rep: zc.Report = .{};
            errdefer rep.deinit(alloc);
            try zc.rules.checkBytes(alloc, "packages/quickpack/src/lock_reader.zig", clean_reader, row_slice, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(alloc, "packages/quickpack/src/manifest.zig", manifest_src, row_slice, NO_ALLOW, &st, &rep);
            if (extra_path) |ep| {
                try zc.rules.checkBytes(alloc, ep, extra_src.?, row_slice, NO_ALLOW, &st, &rep);
            }
            try st.finalize(alloc, row_slice, NO_ALLOW, &rep);
            return rep;
        }
    }.check;

    // 1. Green baseline: owner lock_reader.zig, Lockfile.decodeForReader definition in manifest.zig, and test blocks pass.
    {
        try expectCleanParse(a, clean_reader);
        try expectCleanParse(a, clean_manifest);
        const good_test =
            \\test "unit tests may call decodeForReader directly" {
            \\    _ = try manifest.Lockfile.decodeForReader(a, bytes);
            \\}
            \\
        ;
        try expectCleanParse(a, good_test);
        var r = try runWithOwners(a, clean_manifest, "packages/quickpack/src/tests.zig", good_test, &single);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. Red: caller in another quickpack source file is refused.
    {
        const bad_caller =
            \\pub fn bypass(a: anytype, bytes: []const u8) !void {
            \\    _ = try manifest.Lockfile.decodeForReader(a, bytes);
            \\}
            \\
        ;
        try expectCleanParse(a, bad_caller);
        var r = try runWithOwners(a, clean_manifest, "packages/quickpack/src/graph.zig", bad_caller, &single);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QPK-4", 2, 31, "bypass");
    }

    // 3. Red: caller in another decl inside manifest.zig (outside Lockfile.decodeForReader) is refused.
    {
        const bad_manifest_decl =
            \\pub const Lockfile = struct {
            \\    pub fn decodeForReader(a: anytype, bytes: []const u8) !void {
            \\        return decodeForReaderPolicy(a, bytes, false);
            \\    }
            \\    pub fn decodeForReaderPolicy(a: anytype, bytes: []const u8, rewrite: bool) !void {
            \\        _ = a;
            \\        _ = bytes;
            \\        _ = rewrite;
            \\    }
            \\    pub fn sneaky(a: anytype, bytes: []const u8) !void {
            \\        _ = try Lockfile.decodeForReader(a, bytes);
            \\    }
            \\    pub fn fileTextAlloc() void {}
            \\};
            \\
        ;
        try expectCleanParse(a, bad_manifest_decl);
        var r = try runWithOwners(a, bad_manifest_decl, null, null, &single);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QPK-4", 11, 26, "Lockfile.sneaky");
    }

    // 4. Red: caller under packages/quicksilver-core/ is also refused.
    {
        const bad_src =
            \\pub fn bypassCore(a: anytype, bytes: []const u8) !void {
            \\    _ = try Lockfile.decodeForReader(a, bytes);
            \\}
            \\
        ;
        try expectCleanParse(a, bad_src);
        var r = try runWithOwners(a, clean_manifest, "packages/quicksilver-core/core_lock_probe.zig", bad_src, &single);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QPK-4", 2, 22, "bypassCore");
    }

    // 5. Mutation bite check: without QPK-4, planted caller passes; with QPK-4, it fails.
    {
        const planted = "pub fn mutant(a: anytype, b: []const u8) !void { _ = try manifest.Lockfile.decodeForReader(a, b); }\n";
        const no_rows: []const zc.Row = &.{};
        var r_off = try runWithOwners(a, clean_manifest, "packages/quickpack/src/graph.zig", planted, no_rows);
        defer r_off.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_off.findings.items.len);

        var r_on = try runWithOwners(a, clean_manifest, "packages/quickpack/src/graph.zig", planted, &single);
        defer r_on.deinit(a);
        try expectSingleFinding(&r_on, "QPK-4", 1, 76, "mutant");
    }
}

test "QPK-PKG-MANIFEST-1/2: another file cannot choose which manifest of a package counts" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const path = "packages/quickpack/src/bin_links.zig";
    for ([_][2][]const u8{
        .{ "QPK-PKG-MANIFEST-1", "fn f(a: anytype, d: anytype) !void { _ = try dep_manifest.readByAdapterKind(a, d, null); }\n" },
        .{ "QPK-PKG-MANIFEST-1", "fn f(k: ?[]const u8) bool { return dep_manifest.prefersAdapted(k); }\n" },
        .{ "QPK-PKG-MANIFEST-2", "fn f(a: anytype, p: []const u8) !void { _ = try dep_manifest.sourceManifestAt(a, p); }\n" },
        .{ "QPK-PKG-MANIFEST-2", "fn f(a: anytype, d: anytype) !void { _ = try dep_manifest.sourceManifest(a, d); }\n" },
    }) |planted| {
        var row = th.findLiveRow(planted[0]) orelse return error.MissingRow;
        for (row.owners) |owner| try std.testing.expect(!std.mem.eql(u8, owner.path, path));
        // Owners that this test does not read count as stale.
        row.owners = &.{};
        const single = [_]zc.Row{row};
        try th.expectCleanParse(a, planted[1]);
        var r = try zc.checkSource(a, path, planted[1], &single, th.NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings(planted[0], r.findings.items[0].row_id);

        const good = "fn f(a: anytype, d: anytype, e: anytype) !void { _ = try dep_manifest.installedManifest(a, d, e); }\n";
        try th.expectCleanParse(a, good);
        var ok = try zc.checkSource(a, path, good, &single, th.NO_ALLOW);
        defer ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), ok.findings.items.len);
    }
}

test "QPK-STORE-4/5: only StorePlace takes the store out of its place, and each rename is listed" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const history = "packages/quickpack/src/history.zig";
    const activation = "packages/quickpack/src/activation.zig";
    const global_store = "packages/quickpack/src/global_store.zig";
    for ([_][3][]const u8{
        .{ "QPK-STORE-4", activation, "fn f(place: anytype) !void { try place.goBack(); }\n" },
        .{ "QPK-STORE-5", global_store, "fn f(fs: anytype, d: anytype, x: anytype, y: anytype) !void { _ = try fs.renameExclusiveAtZ(d, x, d, y); }\n" },
        .{ "QPK-STORE-5", history, "fn f(fs: anytype, a: anytype, d: anytype, x: anytype, y: anytype) !void { _ = try fs.flushAndMoveTreeAt(a, d, x, d, y, .exchange); }\n" },
        .{ "QPK-STORE-4", history, "fn f(fs: anytype, x: anytype, y: anytype) !void { try fs.exchangeZ(x, y); }\n" },
        .{ "QPK-STORE-4", activation, "fn f(a: anytype, x: anytype, y: anytype) !void { try swapStoreFolders(a, x, y); }\n" },
        .{ "QPK-STORE-4", activation, "fn f(a: anytype, x: anytype, y: anytype) !void { try moveStoreFolder(a, x, y); }\n" },
        .{ "QPK-STORE-5", activation, "fn f(fs: anytype, d: anytype, x: anytype, y: anytype) !void { try fs.renameAtZ(d, x, d, y); }\n" },
        .{ "QPK-STORE-5", activation, "fn f(fs: anytype, d: anytype, x: anytype, y: anytype) !void { _ = try fs.renameExclusiveAtZ(d, x, d, y); }\n" },
        .{ "QPK-STORE-5", activation, "fn f(fs: anytype, a: anytype, d: anytype, x: anytype) !void { _ = try fs.moveAsideAt(a, d, x, d, \"x-\"); }\n" },
    }) |planted| {
        var row = th.findLiveRow(planted[0]) orelse return error.MissingRow;
        // Entries for files that this test does not read count as stale.
        row.owners = &.{};
        row.allow = &.{};
        const single = [_]zc.Row{row};
        try th.expectCleanParse(a, planted[2]);
        var r = try zc.checkSource(a, planted[1], planted[2], &single, th.NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings(planted[0], r.findings.items[0].row_id);
    }
}

test "QPK-CMD-1: the raw text of a command is refused outside its owner" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    var row = th.findLiveRow("QPK-CMD-1") orelse return error.MissingRow;
    // Entries for files that this test does not read count as stale.
    row.owners = &.{};
    row.allow = &.{};
    const single = [_]zc.Row{row};
    const path = "packages/quickpack/src/graph.zig";
    for ([_][]const u8{
        "fn f(p: anytype, c: anytype) void { p(\"{s}\", .{c.shell}); }\n",
        "fn f(p: anytype, c: anytype) void { switch (c) { .exec => |args| p(\"{s}\", .{args[0]}), else => {} } }\n",
        "fn f(p: anytype, s: anytype) void { p(\"{s}\", .{s.script_text}); }\n",
        "fn f(p: anytype, b: anytype) void { p(\"{s}\", .{b.legacyShell().?}); }\n",
        "fn f(w: anytype, b: anytype) !void { try b.writeYamlField(w, \"\", \"build\"); }\n",
        "fn f(w: anytype, c: anytype) !void { try c.writeYamlInline(w); }\n",
    }) |planted| {
        try th.expectCleanParse(a, planted);
        var r = try zc.checkSource(a, path, planted, &single, th.NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-CMD-1", r.findings.items[0].row_id);
    }
    const good = "fn f(p: anytype, s: anytype) void { p(\"{f}\", .{s.command()}); }\n";
    try th.expectCleanParse(a, good);
    var ok = try zc.checkSource(a, path, good, &single, th.NO_ALLOW);
    defer ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), ok.findings.items.len);
}

test "QPK-CMD-2/4: a message gets its qpk command from command_text, and only main sets the scope" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const fetcher = "packages/quickpack/src/fetcher.zig";
    const recipes = "packages/quickserve/src/recipes.zig";
    for ([_]struct { []const u8, []const u8, []const u8, usize }{
        .{ "QPK-CMD-2", fetcher, "fn f(p: anytype) void { p(\"x; run `qpk install`\\n\", .{}); }\n", 1 },
        .{ "QPK-CMD-2", recipes, "fn f(p: anytype) void { p(\"x; run `qpk install{s}`\\n\", .{\" -g\"}); }\n", 1 },
        .{ "QPK-CMD-2", fetcher, "fn f(p: anytype) void { p(\"run `rm a && qpk lock`\", .{}); }\n", 1 },
        .{ "QPK-CMD-2", fetcher, "fn f(p: anytype) void { p(\"Edit it and run qpk install {s}\\n\", .{\"x\"}); }\n", 1 },
        .{ "QPK-CMD-2", fetcher, "fn f(p: anytype) void { p(\"to repair, run: qpk recover -g\\n\", .{}); }\n", 1 },
        .{ "QPK-CMD-2", fetcher, "fn f(p: anytype) void { p(\"run a full qpk install\\n\", .{}); }\n", 1 },
        .{ "QPK-CMD-2", fetcher, "fn f(p: anytype) void { p(\"Several versions. Use qpk path {s}\\n\", .{\"x\"}); }\n", 1 },
        .{ "QPK-CMD-2", fetcher, "const t =\n    \\\\one\n    \\\\two `qpk add x`\n;\n", 1 },
        .{ "QPK-CMD-2", fetcher, "fn f(p: anytype) void { p(\"to repair, run:\\nqpk recover\\n\", .{}); }\n", 1 },
        .{ "QPK-CMD-2", fetcher, "fn f(p: anytype) void { p(\"to repair, run:\\n\\tqpk recover\\n\", .{}); }\n", 1 },
        .{ "QPK-CMD-2", fetcher, "const t =\n    \\\\to repair, run:\n    \\\\qpk recover\n;\n", 1 },
        // The name of the running command in front of a message, and a test.
        .{ "QPK-CMD-2", fetcher, "fn f(p: anytype) void { p(\"qpk lock: no section; run {f}\\n\", .{process_scope.here(&.{.{ .id = .lock }})}); }\n", 0 },
        .{ "QPK-CMD-2", fetcher, "test \"t\" { try eql(\"run `qpk lock`\", x); }\n", 0 },
        .{ "QPK-CMD-4", fetcher, "fn f() !void { try process_scope.setProcessScope(.user); }\n", 1 },
        .{ "QPK-CMD-4", fetcher, "fn f() void { _ = process_scope.here(&.{}); }\n", 0 },
    }) |case| {
        errdefer std.debug.print("{s}: {s}\n", .{ case[0], case[2] });
        var row = th.findLiveRow(case[0]) orelse return error.MissingRow;
        // Owners that this test does not read count as stale.
        row.owners = &.{};
        const single = [_]zc.Row{row};
        try th.expectCleanParse(a, case[2]);
        var r = try zc.checkSource(a, case[1], case[2], &single, th.NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(case[3], r.findings.items.len);
    }
}

test "QPK-CMD-5: a carried option or the prose for it is refused outside the owners" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const fetcher = "packages/quickpack/src/fetcher.zig";
    const recipes = "packages/quickserve/src/recipes.zig";
    for ([_]struct { []const u8, []const u8, usize }{
        .{ fetcher, "fn f() void { _ = process_scope.here(&.{.{ .id = .lock, .args = &.{\"--from-source\"} }}); }\n", 1 },
        .{ fetcher, "fn f(x: []const u8) void { _ = process_scope.here(&.{.{ .id = .lock, .args = &.{ \"--endpoint\", x } }}); }\n", 1 },
        .{ recipes, "const flag = \"--device\";\nfn f() void { _ = qpl.commandText(.user, &.{.{ .id = .install, .args = &.{flag} }}); }\n", 1 },
        .{ fetcher, "fn f(p: anytype) void { p(\"run `qpk approve` with the same target\\n\", .{}); }\n", 1 },
        .{ fetcher, "fn f(p: anytype) void { p(\"run the same `qpk add` again\\n\", .{}); }\n", 1 },
        .{ fetcher, "fn f() void { _ = process_scope.invocation().with(.from_source).textOf(&.{.{ .id = .lock }}); }\n", 0 },
        .{ fetcher, "test \"t\" { try eql(\"--endpoint\", x); }\n", 0 },
    }) |case| {
        errdefer std.debug.print("{s}\n", .{case[1]});
        var row = th.findLiveRow("QPK-CMD-5") orelse return error.MissingRow;
        row.owners = &.{};
        const single = [_]zc.Row{row};
        try th.expectCleanParse(a, case[1]);
        var r = try zc.checkSource(a, case[0], case[1], &single, th.NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(case[2], r.findings.items.len);
    }
}

test "QPK-CMD-2: the commands with -g are those of the parser" {
    const std = @import("std");
    const cli_args = @import("qpk_cli_args");
    const a = std.testing.allocator;
    var want: std.ArrayList([]const u8) = .empty;
    defer want.deinit(a);
    for (&cli_args.COMMANDS) |*spec| {
        if (spec.takesGlobal()) try want.append(a, spec.name);
        // A subcommand with `-g` needs its two words in the list.
        for (spec.sub) |*sub| try std.testing.expect(!sub.takesGlobal());
    }
    std.mem.sort([]const u8, want.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    try std.testing.expectEqualDeep(want.items, @as([]const []const u8, &GLOBAL_COMMANDS));
}

test "QPK-MANIFEST-1: a command does not write a whole new text over a manifest" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const row = th.findLiveRow("QPK-MANIFEST-1") orelse return error.MissingRow;
    const single = [_]zc.Row{row};
    for ([_]struct { []const u8, usize }{
        .{ "fn f(g: anytype, m: anytype) !void { try g.writeManifest(try m.serialize()); }\n", 1 },
        .{ "fn f(g: anytype, m: anytype) !void { try g.writeManifest(try m.fileTextAlloc()); }\n", 1 },
        .{ "fn f(g: anytype, m: anytype) !void { try g.writeManifest(try manifest_edit.proposeAlloc(g, m)); }\n", 0 },
    }) |case| {
        try th.expectCleanParse(a, case[0]);
        var r = try zc.checkSource(a, "packages/quickpack/src/main.zig", case[0], &single, th.NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(case[1], th.countFindings(&r, row.id));
    }
}

test "QPK-MANIFEST-2: only manifest_edit writes a new text into quickpack.yaml" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const row = th.findLiveRow("QPK-MANIFEST-2") orelse return error.MissingRow;
    const single = [_]zc.Row{row};
    const source = "fn f(g: anytype, text: []const u8, renamed: *bool) !void { try g.writeManifestTracked(text, renamed); }\n";
    try th.expectCleanParse(a, source);
    for ([_]struct { []const u8, usize }{
        .{ "packages/quickpack/src/main.zig", 1 },
        .{ "packages/quickpack/src/patch_command.zig", 1 },
        .{ "packages/quickpack/src/manifest_edit.zig", 0 },
    }) |case| {
        var r = try zc.checkSource(a, case[0], source, &single, th.NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(case[1], th.countFindings(&r, row.id));
    }
}

test "QPK-MANIFEST-3: a direct replace of quickpack.yaml is refused in every file" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const row = th.findLiveRow("QPK-MANIFEST-3") orelse return error.MissingRow;
    const single = [_]zc.Row{row};
    for ([_]struct { []const u8, usize }{
        .{ "fn f(a: anytype, fd: i32, text: []const u8) !void { try fsopen.replaceFile(a, fd, manifest.MANIFEST_FILE, text, .{}); }\n", 1 },
        .{ "fn f(a: anytype, fd: i32, text: []const u8) !void { try fsopen.replaceFileTracked(a, fd, \"quickpack.yaml\", text, .{}, r); }\n", 1 },
        .{ "fn f(a: anytype, fd: i32, text: []const u8) !void { try fsopen.replaceFile(a, fd, manifest.LOCK_FILE, text, .{}); }\n", 0 },
        .{ "fn f(a: anytype, fd: i32, text: []const u8) !void { _ = try fsopen.createNewFile(a, fd, manifest.MANIFEST_FILE, text); }\n", 0 },
    }) |case| {
        try th.expectCleanParse(a, case[0]);
        for ([_][]const u8{ "patch_command.zig", "manifest_edit.zig", "main.zig" }) |file| {
            const path = try std.fmt.allocPrint(a, "packages/quickpack/src/{s}", .{file});
            defer a.free(path);
            var r = try zc.checkSource(a, path, case[0], &single, th.NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(case[1], th.countFindings(&r, row.id));
        }
    }
}

test "QPK-MANIFEST-4: only qpk init writes whole project files" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const row = th.findLiveRow("QPK-MANIFEST-4") orelse return error.MissingRow;
    const single = [_]zc.Row{row};
    const other = "fn cmdAdd(a: anytype, fd: i32, f: anytype) !void { _ = try f.writeProject(a, fd); }\n";
    const init = "fn cmdInit(a: anytype, fd: i32, f: anytype) !void { _ = try f.writeProject(a, fd); }\n";
    for ([_]struct { []const u8, []const u8, usize }{
        .{ "packages/quickpack/src/main.zig", other, 1 },
        .{ "packages/quickpack/src/patch_command.zig", init, 1 },
        .{ "packages/quickpack/src/main.zig", init, 0 },
    }) |case| {
        try th.expectCleanParse(a, case[1]);
        var r = try zc.checkSource(a, case[0], case[1], &single, th.NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(case[2], th.countFindings(&r, row.id));
    }
}

test "QPK-TOOL-1 (#2472): a run that gives its exit code to the caller is a listed probe or goes through the owner" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const row = th.findLiveRow("QPK-TOOL-1") orelse return error.MissingRow;
    const single = [_]zc.Row{row};
    const outside = "packages/quickserve/src/main.zig";
    const quickpack = "packages/quickpack/src/main.zig";
    for ([_]struct { []const u8, []const u8, usize }{
        .{ quickpack, "fn f(a: anytype) !void { var r = try tools.run(a, io, .git_publish, .{}); r.deinit(a); }\n", 1 },
        .{ quickpack, "fn f(a: anytype) !void { if (!tools.exitedZero(try tools.run(a, io, .gh_release, .{}))) return error.CommandFailed; }\n", 1 },
        .{ quickpack, "fn f(a: anytype) !void { _ = try tools.run(a, io, .runner_argv, .{}); }\n", 1 },
        .{ quickpack, "fn f(a: anytype) !void { var r = try tools.runRequired(a, io, .git_publish, .{}, \"x\", .{}); r.deinit(a); }\n", 0 },
        .{ quickpack, "fn f(a: anytype) !void { _ = try tools.runProbe(a, io, .git_publish_remote, .{}, \"x\", .{}); }\n", 0 },
        .{ quickpack, "fn f(a: anytype) !void { var r = try tools.run(a, io, .copy_fs, .{}); r.deinit(a); }\n", 0 },
        .{ quickpack, "fn hasLocalGitConfig(a: anytype) bool { _ = tools.run(a, io, .git_publish, .{}) catch return false; return true; }\n", 0 },
        .{ quickpack, "fn hasLocalGitConfig(a: anytype) bool { _ = tools.run(a, io, .git_publish, .{}) catch return false; _ = tools.run(a, io, .git_publish, .{}) catch return false; return true; }\n", 1 },
        .{ quickpack, "test \"t\" { var r = try tools.run(a, io, .git_publish, .{}); r.deinit(a); }\n", 0 },
        .{ "packages/quickpack/src/tools.zig", "fn f(a: anytype) !void { var r = try run(a, io, .git_publish, .{}); r.deinit(a); }\n", 0 },
        .{ outside, "fn f(a: anytype) !void { var r = try tools.run(a, io, .git_publish, .{}); r.deinit(a); }\n", 0 },
    }) |case| {
        try th.expectCleanParse(a, case[1]);
        var r = try zc.checkSource(a, case[0], case[1], &single, th.NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(case[2], th.countFindings(&r, row.id));
    }
}

test "live row QPK-READBACK-1 (#2362): a new writer needs a check or a row with its reason" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const row = [_]zc.Row{th.findLiveRow("QPK-READBACK-1") orelse return error.MissingRow};
    for ([_]struct { path: []const u8, decl: []const u8, call: []const u8, findings: usize }{
        .{ .path = "packages/quickpack/src/config.zig", .decl = "writeConfig", .call = "replaceFile", .findings = 1 },
        .{ .path = "packages/quickdevice/src/resolve.zig", .decl = "saveBackendChoice", .call = "replaceFile", .findings = 1 },
        .{ .path = "packages/quickpack/src/receipt.zig", .decl = "write", .call = "createNewFile", .findings = 1 },
        .{ .path = "packages/quickpack/src/receipt.zig", .decl = "write", .call = "writeFileDurable", .findings = 1 },
        .{ .path = "packages/quickpack/src/receipt.zig", .decl = "write", .call = "appendChunks", .findings = 1 },
        .{ .path = "packages/quickpack/src/config.zig", .decl = "writeConfig", .call = "replaceVerifiedFile", .findings = 0 },
        .{ .path = "packages/quickpack/src/approval.zig", .decl = "check", .call = "replaceFile", .findings = 0 },
        .{ .path = "packages/quickserve/src/bench.zig", .decl = "write", .call = "replaceFile", .findings = 0 },
    }) |case| {
        errdefer std.debug.print("{s} {s} {s}\n", .{ case.path, case.decl, case.call });
        const planted = try std.fmt.allocPrint(a, "pub fn {s}(a: anytype) !void {{ try fsopen.{s}(a); }}\n", .{ case.decl, case.call });
        defer a.free(planted);
        try th.expectCleanParse(a, planted);
        var r = try zc.checkSource(a, case.path, planted, &row, th.NO_ALLOW);
        defer r.deinit(a);
        // Without the other writers in the planted file, the check also reports their rows as stale.
        var found: usize = 0;
        for (r.findings.items) |f| found += @intFromBool(std.mem.eql(u8, f.row_id, "QPK-READBACK-1"));
        try std.testing.expectEqual(case.findings, found);
    }
}

test "live row QPK-LOCK-4 (#2077): only the end of an install computes a resolution" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const row = [_]zc.Row{th.findLiveRow("QPK-LOCK-4") orelse return error.MissingRow};
    const Case = struct { path: []const u8, decl: []const u8, findings: usize };
    for ([_]Case{
        .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installTransactional", .findings = 0 },
        .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "rollback", .findings = 1 },
        .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdRemove", .findings = 1 },
        .{ .path = "packages/quickpack/src/resolution.zig", .decl = "fitsProject", .findings = 1 },
    }) |case| {
        const planted = try std.fmt.allocPrint(a, "pub fn {s}(s: anytype) !void {{ s.resolution = try s.fingerprintOrder(); }}\n", .{case.decl});
        defer a.free(planted);
        try th.expectCleanParse(a, planted);
        var r = try zc.checkSource(a, case.path, planted, &row, th.NO_ALLOW);
        defer r.deinit(a);
        // Without the other owners in the planted file, the check also reports them as stale.
        var found: usize = 0;
        for (r.findings.items) |f| found += @intFromBool(std.mem.eql(u8, f.row_id, "QPK-LOCK-4"));
        try std.testing.expectEqual(case.findings, found);
    }
}

test "live rows QPK-LOCK-1/2/3, QPK-TARGET-1 (#953 R5/R6): ban device-profile & target-predicate routes in lock/selection files" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const qpk_lock_1 = findLiveRow("QPK-LOCK-1") orelse return error.MissingRow;
    const qpk_lock_2 = findLiveRow("QPK-LOCK-2") orelse return error.MissingRow;
    const qpk_lock_3 = findLiveRow("QPK-LOCK-3") orelse return error.MissingRow;
    const qpk_target_1 = findLiveRow("QPK-TARGET-1") orelse return error.MissingRow;
    const lock1_scope = [_][]const u8{
        "packages/quickpack/src/manifest.zig",
        "packages/quickpack/src/lock_reader.zig",
        "packages/quickpack/src/patch_command.zig",
        "packages/quickpack/src/fetcher.zig",
        "packages/quickpack/src/resolution.zig",
        "packages/quickpack/src/graph.zig",
        "packages/quickpack/src/lookup.zig",
    };

    // R6 negative-run matrix: every single QPK-LOCK-1 banned name must fire alone (findings.len == 1).
    const lock1_names = [_][]const u8{
        "DeviceProfile",
        "MatchProfile",
        "matchesDevice",
        "device_profile",
        "OwnedHostProbe",
        "HostProbe",
        "TargetContext",
        "resolveTargetContext",
        "probe",
        "fromDeviceProfile",
        "accepts",
        "acceptsWithEndpoint",
        "isAttestedFeature",
        "profileOsName",
        "profileArchName",
        "gpu_family",
        "chip",
        "features",
        "tags",
        "device_id",
        "vendor",
        "memory_gib",
        "attested_features",
        "matched_targets",
    };
    {
        const single = [_]zc.Row{qpk_lock_1};
        for (lock1_names) |name| {
            const planted = try std.fmt.allocPrint(a, "pub fn f(x: anytype) usize {{ return @intFromPtr(&x.{s}); }}\n", .{name});
            defer a.free(planted);
            try expectCleanParse(a, planted);
            var r = try zc.checkSource(a, "packages/quickpack/src/resolution.zig", planted, &single, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("QPK-LOCK-1", r.findings.items[0].row_id);
            try std.testing.expectEqualStrings("packages/quickpack/src/resolution.zig", r.findings.items[0].path);
        }
        // Every single file in QPK-LOCK-1 scope must fire on a single banned token.
        for (lock1_scope) |scope_path| {
            const planted = "pub fn f(x: anytype) usize { return x.features.len; }\n";
            try expectCleanParse(a, planted);
            var r = try zc.checkSource(a, scope_path, planted, &single, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("QPK-LOCK-1", r.findings.items[0].row_id);
            try std.testing.expectEqualStrings(scope_path, r.findings.items[0].path);
        }
        // Explicit route shapes (parameter, struct field, type alias, anytype field access, direct call):
        // each carries exactly ONE banned token and asserts findings.len == 1.
        const route_cases = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickpack/src/resolution.zig", .src = "pub fn pick(p: *const DeviceProfile) void { _ = p; }\n" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .src = "pub const Opts = struct { device_profile: usize = 0 };\n" },
            .{ .path = "packages/quickpack/src/lookup.zig", .src = "const DP = ext.DeviceProfile;\npub fn f(x: DP) void { _ = x; }\n" },
            .{ .path = "packages/quickpack/src/graph.zig", .src = "pub fn f(p: anytype) bool { return p.features.len > 0; }\n" },
            .{ .path = "packages/quickpack/src/patch_command.zig", .src = "pub fn f(t: anytype, p: anytype) bool { return devmatch.accepts(t, p); }\n" },
            .{ .path = "packages/quickpack/src/lock_reader.zig", .src = "pub fn f(p: *const OwnedHostProbe) void { _ = p; }\n" },
            .{ .path = "packages/quickpack/src/manifest.zig", .src = "pub fn f(x: anytype) []const u8 { return x.chip; }\n" },
        };
        for (route_cases) |tc| {
            try expectCleanParse(a, tc.src);
            var r = try zc.checkSource(a, tc.path, tc.src, &single, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("QPK-LOCK-1", r.findings.items[0].row_id);
            try std.testing.expectEqualStrings(tc.path, r.findings.items[0].path);
        }
    }

    // R6 negative-run matrix: QPK-LOCK-2 fires on BOTH forbidden import strings across EVERY scope file.
    {
        const single = [_]zc.Row{qpk_lock_2};
        const lock2_scope = [_][]const u8{
            "packages/quickpack/src/manifest.zig",
            "packages/quickpack/src/lock_reader.zig",
            "packages/quickpack/src/patch_command.zig",
            "packages/quickpack/src/fetcher.zig",
            "packages/quickpack/src/resolution.zig",
            "packages/quickpack/src/graph.zig",
            "packages/quickpack/src/lookup.zig",
            "packages/quickpack/src/target_triple.zig",
        };
        const lock2_strings = [_][]const u8{ "quickdevice", "recipe.zig" };
        for (lock2_scope) |scope_path| {
            for (lock2_strings) |imp| {
                const planted = try std.fmt.allocPrint(a, "const mod = @import(\"{s}\");\npub const x = mod;\n", .{imp});
                defer a.free(planted);
                try expectCleanParse(a, planted);
                var r = try zc.checkSource(a, scope_path, planted, &single, NO_ALLOW);
                defer r.deinit(a);
                try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
                try std.testing.expectEqualStrings("QPK-LOCK-2", r.findings.items[0].row_id);
                try std.testing.expectEqualStrings(scope_path, r.findings.items[0].path);
            }
        }
    }

    // R6 negative-run matrix: every single QPK-LOCK-3 banned name fires alone in recipe.zig.
    {
        const single = [_]zc.Row{qpk_lock_3};
        const lock3_names = [_][]const u8{
            "MatchProfile",
            "matchesDevice",
            "fromDeviceProfile",
            "accepts",
            "acceptsWithEndpoint",
            "isAttestedFeature",
            "profileOsName",
            "profileArchName",
            "attested_features",
            "matched_targets",
        };
        for (lock3_names) |name| {
            const planted = try std.fmt.allocPrint(a, "pub fn f(x: anytype) usize {{ return @intFromPtr(&x.{s}); }}\n", .{name});
            defer a.free(planted);
            try expectCleanParse(a, planted);
            var r = try zc.checkSource(a, "packages/quickpack/src/recipe.zig", planted, &single, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("QPK-LOCK-3", r.findings.items[0].row_id);
            try std.testing.expectEqualStrings("packages/quickpack/src/recipe.zig", r.findings.items[0].path);
        }
    }

    // R6: clean triple-only selection code produces zero findings across all lock/selection files + recipe.zig.
    const lock_rows = [_]zc.Row{ qpk_lock_1, qpk_lock_2, qpk_lock_3 };
    const clean_src =
        \\pub fn select(lf: anytype, backend: []const u8, os: []const u8, arch: []const u8) ?usize {
        \\    return lf.sectionFor(.{ .backend = backend, .os = os, .arch = arch });
        \\}
        \\
    ;
    try expectCleanParse(a, clean_src);
    {
        var rep_ok: zc.Report = .{};
        defer rep_ok.deinit(a);
        var st_ok = try zc.rules.RunState.init(a, &lock_rows, NO_ALLOW);
        defer st_ok.deinit(a);
        for ([_][]const u8{
            "packages/quickpack/src/manifest.zig",
            "packages/quickpack/src/lock_reader.zig",
            "packages/quickpack/src/patch_command.zig",
            "packages/quickpack/src/fetcher.zig",
            "packages/quickpack/src/resolution.zig",
            "packages/quickpack/src/graph.zig",
            "packages/quickpack/src/lookup.zig",
            "packages/quickpack/src/target_triple.zig",
            "packages/quickpack/src/recipe.zig",
        }) |p| {
            try zc.rules.checkBytes(a, p, clean_src, &lock_rows, NO_ALLOW, &st_ok, &rep_ok);
        }
        try st_ok.finalize(a, &lock_rows, NO_ALLOW, &rep_ok);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
    }

    // R5 negative-run matrix: every QPK-TARGET-1 banned name fires alone outside owners and passes inside owners.
    {
        const target_rows = [_]zc.Row{qpk_target_1};
        const target_names = [_][]const u8{
            "resolveDeclarationWithEnvAlloc",
            "detectHostProbeAlloc",
            "detectHostProbeWithIoAlloc",
            "detectHostProbeForManifestAlloc",
            "detectHostProbeWithManifestAlloc",
            "profileOsName",
            "profileArchName",
            "hostOsName",
            "hostArchName",
            "effectiveTriple",
            "tripleFor",
        };
        const whole_file_owners = [_][]const u8{
            "packages/quickpack/src/target_context.zig",
            "packages/quickpack/src/target_triple.zig",
            "packages/quickpack/src/recipe.zig",
        };
        // 3 whole-file owners + 1 narrow decl owner (`lookup.zig:tripleFor`).
        try std.testing.expectEqual(@as(usize, 4), qpk_target_1.owners.len);
        const lookup_owner_src = "pub const tripleFor = target_triple.tripleFor;\n";
        try expectCleanParse(a, lookup_owner_src);
        for (target_names) |name| {
            const planted = try std.fmt.allocPrint(a, "pub fn f(x: anytype) usize {{ return @intFromPtr(&x.{s}); }}\n", .{name});
            defer a.free(planted);
            try expectCleanParse(a, planted);

            var rep: zc.Report = .{};
            defer rep.deinit(a);
            var st = try zc.rules.RunState.init(a, &target_rows, NO_ALLOW);
            defer st.deinit(a);
            for (whole_file_owners) |owner_path| {
                try zc.rules.checkBytes(a, owner_path, planted, &target_rows, NO_ALLOW, &st, &rep);
            }
            try zc.rules.checkBytes(a, "packages/quickpack/src/lookup.zig", lookup_owner_src, &target_rows, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "packages/quickpack/src/main.zig", planted, &target_rows, NO_ALLOW, &st, &rep);
            try st.finalize(a, &target_rows, NO_ALLOW, &rep);
            try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
            try std.testing.expectEqualStrings("QPK-TARGET-1", rep.findings.items[0].row_id);
            try std.testing.expectEqualStrings("packages/quickpack/src/main.zig", rep.findings.items[0].path);
        }
        // Calling `tripleFor` from a non-owner decl inside `lookup.zig` also fires QPK-TARGET-1.
        {
            const bad_lookup = "pub const tripleFor = target_triple.tripleFor;\npub fn other(x: anytype) usize { return @intFromPtr(&x.tripleFor); }\n";
            try expectCleanParse(a, bad_lookup);
            var rep: zc.Report = .{};
            defer rep.deinit(a);
            var st = try zc.rules.RunState.init(a, &target_rows, NO_ALLOW);
            defer st.deinit(a);
            for (whole_file_owners) |owner_path| {
                try zc.rules.checkBytes(a, owner_path, "pub fn ok() void {}\n", &target_rows, NO_ALLOW, &st, &rep);
            }
            try zc.rules.checkBytes(a, "packages/quickpack/src/lookup.zig", bad_lookup, &target_rows, NO_ALLOW, &st, &rep);
            try st.finalize(a, &target_rows, NO_ALLOW, &rep);
            try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
            try std.testing.expectEqualStrings("QPK-TARGET-1", rep.findings.items[0].row_id);
            try std.testing.expectEqualStrings("packages/quickpack/src/lookup.zig", rep.findings.items[0].path);
        }
    }
}
