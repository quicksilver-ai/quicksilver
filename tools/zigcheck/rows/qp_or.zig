// SPDX-License-Identifier: Apache-2.0
//! Row family `qp_or` (QP-OR-1, QP-OR-1S, QP-OR-2) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "QP-OR-1",
        .added_by = "qpk-optional-read",
        .scope = &.{"packages/quickpack/"},
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "Generation.publishImpl" },
                .name = "FileNotFound",
                .count = 1,
                .reason = "deleting optional stale draft file treats already-absent FileNotFound as done",
                .remover = "none: idempotent cleanup delete",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "StoreError" },
                .name = "FileNotFound",
                .count = 1,
                .reason = "names what deleteFileDurable can return, so that command_error.zig sees it",
                .remover = "none: declaration of an error set",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "mapDirOpenErr" },
                .name = "NotDir",
                .count = 1,
                .reason = "maps fsopen.Error.NotDir to PathEscape for generation directory validation",
                .remover = "none: activation error mapper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "recoverTransaction" },
                .name = "NotFound",
                .count = 1,
                .reason = "missing history dir on recovery entry means no transaction to recover",
                .remover = "none: recovery entry owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "AdapterOverlay.loadTypedOverlayFile" },
                .name = "NotFound",
                .count = 2,
                .reason = "maps patchsrc.Error.NotFound to fsopen.Error.NotFound when loading typed adapter overlay",
                .remover = "none: adapter overlay loader error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "AdapterOverlay.validateOverlayFieldDir" },
                .name = "NotDir",
                .count = 1,
                .reason = "maps fsopen.Error.NotDir to NotRegular when validating adapter overlay directory field",
                .remover = "none: adapter overlay field validator",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "AdapterOverlay.validateOverlayFieldDir" },
                .name = "NotFound",
                .count = 1,
                .reason = "allows optional overlay directory field to be absent on NotFound while refusing other errors",
                .remover = "optional-read follow-up: migrate to fsopen.statOptional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "AdapterOverlay.validateOverlayFieldFile" },
                .name = "NotDir",
                .count = 1,
                .reason = "maps fsopen.Error.NotDir to NotRegular when validating adapter overlay file field",
                .remover = "none: adapter overlay field validator",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "AdapterOverlay.validateOverlayFieldFile" },
                .name = "NotFound",
                .count = 1,
                .reason = "allows optional overlay file field to be absent on NotFound while refusing other errors",
                .remover = "optional-read follow-up: migrate to fsopen.statOptional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/dep_manifest.zig", .decl = "readByAdapterKind" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "dep_manifest optional loader continues/returns null only on store.OpenError.NotInstalled",
                .remover = "none: SAFE optional dep manifest owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "hashMapErr" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "maps store.OpenError.NotInstalled to FetchError.IoFailed during tree hashing",
                .remover = "none: fetcher hash error mapper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "hashMapFsErr" },
                .name = "NotDir",
                .count = 1,
                .reason = "maps fsopen.Error.NotDir to FetchError.PathEscape during tree hashing",
                .remover = "none: fetcher hash error mapper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installDepWithOptions" },
                .name = "NotFound",
                .count = 1,
                .reason = "maps patchsrc.Error.NotFound on declared adapter patch to FetchError.InvalidAdapter",
                .remover = "none: fetcher adapter error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installTransactional" },
                .name = "NotDir",
                .count = 2,
                .reason = "maps fsopen.Error.NotDir on store/history dir open to PathEscape",
                .remover = "none: transactional install error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "rollback" },
                .name = "NoPreviousInstallation",
                .count = 1,
                .reason = "emits domain NoPreviousInstallation when no slot is named",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "verifySection" },
                .name = "NotInstalled",
                .count = 2,
                .reason = "returns NotInstalled when a locked package is absent from the store",
                .remover = "none: generation verification error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "syncProjectAttributionFiles" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "returns NotInstalled when non-empty locked dependencies lack an installed store during attribution sync",
                .remover = "none: attribution sync store preflight",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/graph.zig", .decl = "run" },
                .name = "NotInstalled",
                .count = 2,
                .reason = "returns NotInstalled when locked package or store is missing for qpk path",
                .remover = "none: graph command store lookup",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "generateCitations" },
                .name = "PackageNotInstalled",
                .count = 1,
                .reason = "emits domain PackageNotInstalled when one or more locked packages are missing during citation generation",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "generateNotices" },
                .name = "PackageNotInstalled",
                .count = 1,
                .reason = "emits domain PackageNotInstalled when one or more locked packages are missing during notice generation",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "openNoticeDir" },
                .name = "PackageNotInstalled",
                .count = 1,
                .reason = "emits domain PackageNotInstalled when package dir is absent",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lock_reader.zig", .decl = "Error" },
                .name = "LockfileNotFound",
                .count = 1,
                .reason = "declares lock_reader.Error.LockfileNotFound error-set member",
                .remover = "none: domain absent error definition",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lock_reader.zig", .decl = "handleParentOpenError" },
                .name = "LockfileNotFound",
                .count = 1,
                .reason = "emits domain LockfileNotFound when lockfile parent dir is absent and policy refuses missing lock",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lock_reader.zig", .decl = "handleParentOpenError" },
                .name = "NotFound",
                .count = 1,
                .reason = "maps fsopen.Error.NotFound on lockfile parent dir open to empty lockfile or LockfileNotFound",
                .remover = "none: single lock reader parent-dir error mapper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lock_reader.zig", .decl = "read" },
                .name = "LockfileNotFound",
                .count = 1,
                .reason = "emits domain LockfileNotFound when readOptional returns null and policy refuses missing lock",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lock_reader.zig", .decl = "readFromGenerationWithBytes" },
                .name = "LockfileNotFound",
                .count = 1,
                .reason = "emits domain LockfileNotFound when gen.lock() returns null and policy refuses missing lock",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "LookupError" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "declares LookupError.NotInstalled error-set member",
                .remover = "none: lookup error set declaration",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "checkLock" },
                .name = "NotFound",
                .count = 1,
                .reason = "maps missing patch/manifest (NotFound) during lock check to ResolutionDrift",
                .remover = "none: lookup lock check error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "errorHintFor" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "formats CLI hint for error.NotInstalled",
                .remover = "none: CLI error hint formatter",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "mapStoreOpenErr" },
                .name = "NotInstalled",
                .count = 2,
                .reason = "maps store.OpenError.NotInstalled to LookupError.NotInstalled",
                .remover = "none: lookup store error mapper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "openProjectDir" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "maps store.OpenError.NotInstalled to caller-supplied missing_err",
                .remover = "none: lookup directory open helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "readLockfileV5" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "maps store.OpenError.NotInstalled on quickpack.lock to LookupError.LockfileMissing",
                .remover = "none: lookup lockfile error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "readOptionalProjectManifest" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "returns null only on store.OpenError.NotInstalled when reading optional project manifest",
                .remover = "none: SAFE optional project manifest helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "resolveEntrypoint" },
                .name = "NotInstalled",
                .count = 4,
                .reason = "probes backend/plugin store slots on NotInstalled and returns NotInstalled when none found",
                .remover = "none: lookup entrypoint resolution",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "resolvePackage" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "maps Opened.missing on package lookup to LookupError.NotInstalled",
                .remover = "none: lookup package resolution",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdCitations" },
                .name = "NotInstalled",
                .count = 2,
                .reason = "reports uninstalled store or package and returns error.NotInstalled in qpk citations",
                .remover = "none: citations error reporting",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdNotices" },
                .name = "NotInstalled",
                .count = 2,
                .reason = "reports uninstalled store or package and returns error.NotInstalled in qpk notices",
                .remover = "none: notices error reporting",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdPublish" },
                .name = "ManifestNotFound",
                .count = 2,
                .reason = "emits domain ManifestNotFound when the repository or the --folder has no quickpack.yaml",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdRemove" },
                .name = "NotFound",
                .count = 1,
                .reason = "emits error.NotFound when named dependency is absent from manifest",
                .remover = "none: dependency lookup error",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdResolve" },
                .name = "ManifestNotFound",
                .count = 1,
                .reason = "formats user-facing message on ManifestNotFound before returning error",
                .remover = "none: CLI error message formatting",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "parseManifestFromGen" },
                .name = "ManifestNotFound",
                .count = 1,
                .reason = "emits domain ManifestNotFound when parseOptionalManifest returns null",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "validatePublishPackage" },
                .name = "ManifestNotFound",
                .count = 2,
                .reason = "emits domain ManifestNotFound when publish package manifest is absent",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "validatePublishPackage" },
                .name = "NotFound",
                .count = 2,
                .reason = "maps fsopen.Error.NotFound on publish package manifest open to ManifestNotFound",
                .remover = "optional-read follow-up: migrate to fsopen.readOptional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/manifest.zig", .decl = "LockSection.generateNoticesEmpty" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "returns error.NotInstalled when non-empty lock section has no installed store",
                .remover = "none: notices preflight check",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/manifest.zig", .decl = "LockSection.prepareInputsInDir" },
                .name = "NotFound",
                .count = 2,
                .reason = "maps patchsrc.Error.NotFound to fsopen.Error.NotFound when preparing lock inputs",
                .remover = "none: lock input error mapper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/manifest.zig", .decl = "Lockfile.generateNoticesEmpty" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "returns error.NotInstalled when non-empty lockfile has no installed store",
                .remover = "none: notices preflight check",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/manifest_edit.zig", .decl = "textOf" },
                .name = "ManifestNotFound",
                .count = 1,
                .reason = "emits domain ManifestNotFound when there is no quickpack.yaml to change",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patch_command.zig", .decl = "capture" },
                .name = "NotDir",
                .count = 2,
                .reason = "maps fsopen.Error.NotDir on patch target/output path to InvalidPath",
                .remover = "none: patch capture error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "mapFsTargetErr" },
                .name = "NotDir",
                .count = 1,
                .reason = "maps fsopen.Error.NotDir in patch target validation to PathEscape",
                .remover = "none: patcher error mapper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "planSections" },
                .name = "NotFound",
                .count = 1,
                .reason = "allows new-file patch sections when target file is NotFound",
                .remover = "optional-read follow-up: migrate to fsopen.readOptional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "unlinkRelNoFollow" },
                .name = "NotFound",
                .count = 1,
                .reason = "idempotent patch unlink returns when allow_not_found is set and path is NotFound",
                .remover = "none: idempotent unlink helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "validateTargetContainedInDir" },
                .name = "NotFound",
                .count = 1,
                .reason = "allows not-yet-created target leaf on NotFound after validating parent containment",
                .remover = "none: patch target containment check",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patchsrc.zig", .decl = "Error" },
                .name = "NotFound",
                .count = 1,
                .reason = "declares patchsrc.Error.NotFound error-set member",
                .remover = "none: patchsrc error set declaration",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patchsrc.zig", .decl = "mapFsErr" },
                .name = "NotDir",
                .count = 1,
                .reason = "maps fsopen.Error.NotDir to patchsrc.Error.NotRegular",
                .remover = "none: patchsrc error mapper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patchsrc.zig", .decl = "mapFsErr" },
                .name = "NotFound",
                .count = 2,
                .reason = "maps fsopen.Error.NotFound to patchsrc.Error.NotFound",
                .remover = "none: patchsrc error mapper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/project_init.zig", .decl = "Plan.printProblem" },
                .name = "NotDir",
                .count = 1,
                .reason = "chooses the message of qpk init; the caller returns the error",
                .remover = "none: qpk init error display",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_gate.zig", .decl = "publishLicenseGate" },
                .name = "NotInstalled",
                .count = 3,
                .reason = "returns error.NotInstalled in publish mode or tracks missing_count in report mode when locked deps are uninstalled",
                .remover = "none: publish/report license gate owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/recipe.zig", .decl = "loadDeviceProfileFile" },
                .name = "DeviceProfileNotFound",
                .count = 1,
                .reason = "emits domain DeviceProfileNotFound when device profile file is NotFound",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/recipe.zig", .decl = "loadDeviceProfileFile" },
                .name = "NotDir",
                .count = 1,
                .reason = "re-propagates fsopen.Error.NotDir on device profile open without collapsing to absent",
                .remover = "none: fsopen error re-propagation",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/recipe.zig", .decl = "loadDeviceProfileFile" },
                .name = "NotFound",
                .count = 1,
                .reason = "maps fsopen.Error.NotFound on device profile open to DeviceProfileNotFound",
                .remover = "optional-read follow-up: migrate to fsopen.readOptional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/recipe.zig", .decl = "resolveDeclarationWithEnvAlloc" },
                .name = "DeviceProfileNotFound",
                .count = 1,
                .reason = "emits domain DeviceProfileNotFound when device profile file cannot be loaded without Io",
                .remover = "none: domain absent error producer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/runner.zig", .decl = "runScriptImpl" },
                .name = "NotInstalled",
                .count = 2,
                .reason = "returns error.NotInstalled when locked dep is missing in qpk run",
                .remover = "none: script runner dependency check",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "nextOf" },
                .name = "NotFound",
                .count = 1,
                .reason = "an entry of /proc that went away since the folder was read: its process or open file ended",
                .remover = "none: absence is normal in /proc",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "scanFileInDir" },
                .name = "NotDir",
                .count = 1,
                .reason = "maps fsopen.Error.NotDir on explicit scan target to TargetNotFound",
                .remover = "none: scanner target error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/resolution.zig", .decl = "fitsProject" },
                .name = "NotFound",
                .count = 1,
                .reason = "a recipe file that is gone on disk is an edit since the last commit, which is checked next",
                .remover = "none: absence is an answer of the proof",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "scanFileInDir" },
                .name = "NotFound",
                .count = 1,
                .reason = "maps fsopen.Error.NotFound on explicit scan target to TargetNotFound",
                .remover = "none: scanner target error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "scanPathWithTrust" },
                .name = "NotDir",
                .count = 3,
                .reason = "maps fsopen.Error.NotDir on explicit scan target path to TargetNotFound",
                .remover = "none: scanner target error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "scanPathWithTrust" },
                .name = "NotFound",
                .count = 3,
                .reason = "maps fsopen.Error.NotFound on explicit scan target path to TargetNotFound",
                .remover = "none: scanner target error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "OpenError" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "declares store.OpenError.NotInstalled error-set member",
                .remover = "none: store error set declaration",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "mapFsErr" },
                .name = "NotDir",
                .count = 1,
                .reason = "maps fsopen.Error.NotDir to store.OpenError.PathEscape",
                .remover = "none: store.mapFsErr owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "mapFsErr" },
                .name = "NotFound",
                .count = 1,
                .reason = "maps fsopen.Error.NotFound to store.OpenError.NotInstalled",
                .remover = "none: store.mapFsErr owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "mapFsErr" },
                .name = "NotInstalled",
                .count = 1,
                .reason = "maps fsopen.Error.NotFound to store.OpenError.NotInstalled",
                .remover = "none: store.mapFsErr owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "mapFsOutcome" },
                .name = "NotDir",
                .count = 1,
                .reason = "maps fsopen.Error.NotDir to Opened.wrong_type in single store open owner",
                .remover = "none: store.mapFsOutcome owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "mapFsOutcome" },
                .name = "NotFound",
                .count = 1,
                .reason = "maps fsopen.Error.NotFound to Opened.missing in single store open owner",
                .remover = "none: store.mapFsOutcome owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "startError" },
                .name = "FileNotFound",
                .count = 1,
                .reason = "maps subprocess spawn FileNotFound to tools.Error.ToolNotFound",
                .remover = "none: subprocess spawn error mapping",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "startError" },
                .name = "NotDir",
                .count = 1,
                .reason = "maps subprocess spawn NotDir to tools.Error.ToolNotFound",
                .remover = "none: subprocess spawn error mapping",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "FileNotFound" },
                    .{ .exact = "NotFound" },
                    .{ .exact = "NotDir" },
                    .{ .exact = "NotInstalled" },
                    .{ .exact = "ManifestNotFound" },
                    .{ .exact = "LockfileNotFound" },
                    .{ .exact = "RecipeNotFound" },
                    .{ .exact = "DeviceProfileNotFound" },
                    .{ .exact = "VersionNotInstalled" },
                    .{ .exact = "NoPreviousInstallation" },
                    .{ .exact = "PackageNotInstalled" },
                    .{ .exact = "MissingActiveGeneration" },
                },
            },
        },
    },
    .{
        .id = "QP-OR-1S",
        .added_by = "qpk-optional-read",
        .scope = &.{"packages/quickpack/"},
        // Its table gives each error name a message. It decides nothing.
        .owners = &.{.{ .path = "packages/quickpack/src/command_error.zig" }},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .strings_only_in_owners = &.{
                "FileNotFound",
                "NotFound",
                "NotDir",
                "NotInstalled",
                "ManifestNotFound",
                "LockfileNotFound",
                "RecipeNotFound",
                "DeviceProfileNotFound",
                "VersionNotInstalled",
                "NoPreviousInstallation",
                "PackageNotInstalled",
                "MissingActiveGeneration",
            },
        },
    },
    .{
        .id = "QP-OR-2",
        .added_by = "qpk-optional-read",
        .scope = &.{"packages/quickpack/"},
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "Generation.publishImpl" },
                .name = "catch",
                .count = 27,
                .reason = "publishImpl returns structured PublishResult carrying outcome and err instead of raw error union",
                .remover = "none: PublishResult state-machine return convention",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "Generation.publishImpl" },
                .name = "else_err",
                .count = 1,
                .reason = "publishImpl returns structured PublishResult carrying outcome and err on dir open failure",
                .remover = "none: PublishResult state-machine return convention",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "StorePlace.trade" },
                .name = "catch",
                .count = 6,
                .reason = "each error is returned in the Result, which says where the two folders are now",
                .remover = "none: Result of the store owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "StorePlace.trade" },
                .name = "switch_arm",
                .count = 3,
                .reason = "each error of the second look is returned in the Result, which says where the two folders are now",
                .remover = "none: Result of the store owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "StorePlace.remove" },
                .name = "switch_arm",
                .count = 1,
                .reason = "if the rename finds no space, the store is deleted where it is",
                .remover = "none: removal on a full volume",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "Generation.setPin" },
                .name = "catch",
                .count = 5,
                .reason = "setPin returns structured PublishResult carrying outcome and err instead of raw error union",
                .remover = "none: PublishResult state-machine return convention",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "checkFilePresence" },
                .name = "catch",
                .count = 1,
                .reason = "maps any statOptional error to Presence.unknown so recovery fails closed with RecoveryRequired",
                .remover = "none: recovery fail-closed unknown sentinel",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "commitExternal" },
                .name = "else_err",
                .count = 1,
                .reason = "best-effort directory stat for PublishFailed diagnostic before returning the original PublishFailed error",
                .remover = "none: diagnostic classification before error return",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "dirInodeState" },
                .name = "catch",
                .count = 1,
                .reason = "maps any statOptional error to DirInodeState.unknown so recovery fails closed with RecoveryRequired",
                .remover = "none: recovery fail-closed unknown sentinel",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "openCommon" },
                .name = "else_err",
                .count = 2,
                .reason = "records fsopen refusal error into FileRead.refused for typed caller inspection",
                .remover = "none: Generation/ScanView three-way result owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/project_lock.zig", .decl = "readScoped" },
                .name = "else_err",
                .count = 1,
                .reason = "single owner of unlocked mid-read lock-appeared retry: discards torn unlocked read error and retries once under LOCK_SH",
                .remover = "none: project_lock readScoped retry owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "recoverTransaction" },
                .name = "catch",
                .count = 3,
                .reason = "recovery checks verify_fn and best-effort prior/marker reads, failing closed to RecoveryRequired on mismatch",
                .remover = "none: crash recovery verification owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "recoverTransaction" },
                .name = "switch_arm",
                .count = 1,
                .reason = "missing history dir (NotFound) on recovery entry means no pending transaction to recover",
                .remover = "none: crash recovery entry owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "removeEntryRecursiveNoFollow" },
                .name = "switch_arm",
                .count = 1,
                .reason = "recovers from AccessDenied on mode-000 trashed directory via no-follow chmod u+rwx before reopening",
                .remover = "none: recursive no-follow trash chmod",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "replaceSymlinkDurable" },
                .name = "catch",
                .count = 10,
                .reason = "replaceSymlinkDurable returns structured PublishResult carrying outcome and err and best-effort unlinks staged temp",
                .remover = "none: PublishResult state-machine return convention",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "setCurrent" },
                .name = "catch",
                .count = 3,
                .reason = "setCurrent returns structured PublishResult carrying outcome and err instead of raw error union",
                .remover = "none: PublishResult state-machine return convention",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "Generation.discardTemp" },
                .name = "catch",
                .count = 2,
                .reason = "cleanup in a defer after a failure or a lookup: what cannot be removed keeps a leftover name, and the next command sweeps it",
                .remover = "none: best-effort cleanup",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "sweepTrash" },
                .name = "catch",
                .count = 3,
                .reason = "records first error while sweeping remaining .trash-* entries and returns first_err at the end",
                .remover = "none: multi-entry trash sweep",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "sweepTrashBestEffort" },
                .name = "catch",
                .count = 1,
                .reason = "best-effort sweep of leftovers when a command takes the lock, in discardTemp, setPin and clearProject; the next command tries again",
                .remover = "none: best-effort trash sweep",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "symlinkOutcomeFromFs" },
                .name = "catch",
                .count = 1,
                .reason = "symlinkOutcomeFromFs maps readLinkAt outcome into structured PublishResult",
                .remover = "none: PublishResult state-machine return convention",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "putBackIfHome" },
                .name = "else_err",
                .count = 1,
                .reason = "the error of the move back goes into the message; the refusal of the home is returned",
                .remover = "none: the folder stays in the history, where nothing deletes it",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/activation.zig", .decl = "intoTrash" },
                .name = "switch_arm",
                .count = 1,
                .reason = "if the rename finds no space, the directory is deleted where it is",
                .remover = "none: removal on a full volume",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "AdapterOverlay.validateOverlayFieldDir" },
                .name = "switch_arm",
                .count = 1,
                .reason = "allows optional overlay directory field to be absent on NotFound while refusing other errors",
                .remover = "optional-read follow-up: migrate to fsopen.statOptional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "AdapterOverlay.validateOverlayFieldFile" },
                .name = "switch_arm",
                .count = 1,
                .reason = "allows optional overlay file field to be absent on NotFound while refusing other errors",
                .remover = "optional-read follow-up: migrate to fsopen.statOptional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "detectAndSynthesize" },
                .name = "else_err",
                .count = 1,
                .reason = "ignores optional build-system probe parse error when synthesizing adapter metadata",
                .remover = "optional-read follow-up: audit adapter metadata probes",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "dirHasWeightFile" },
                .name = "catch",
                .count = 2,
                .reason = "heuristic weight-file directory probe returns false on iterate failure",
                .remover = "optional-read follow-up: audit adapter heuristic probes",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "parseCmakeProject" },
                .name = "else_err",
                .count = 1,
                .reason = "ignores non-SemVer CMake VERSION string when extracting optional metadata",
                .remover = "none: heuristic metadata parser",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/adapter.zig", .decl = "parseZigZon" },
                .name = "else_err",
                .count = 1,
                .reason = "ignores non-SemVer build.zig.zon version string when extracting optional metadata",
                .remover = "none: heuristic metadata parser",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/approval.zig", .decl = "isPermit" },
                .name = "switch_arm",
                .count = 1,
                .reason = "treats oversized corrupt permit (fsopen.Error.TooLarge) as invalid so grant atomically replaces it",
                .remover = "none: P16 atomic permit replacement",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/bin_links.zig", .decl = "ensureLineInExistingRcFileImpl" },
                .name = "catch",
                .count = 1,
                .reason = "HOME cannot be opened: a start file that a lookup by name reports as missing is unchanged, every other case keeps the error (#1809)",
                .remover = "none: optional start file lookup",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/bin_links.zig", .decl = "openRecordedDir" },
                .name = "catch",
                .count = 1,
                .reason = "an old command folder that cannot be opened is a note, and its records stay for a later command (#2029)",
                .remover = "none: the folder can come back",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/bin_links.zig", .decl = "unlinkInOtherDirs" },
                .name = "catch",
                .count = 1,
                .reason = "a link in an old command folder that cannot be removed is a note, and its record stays for a later command (#2029)",
                .remover = "none: the folder can change",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/bin_links.zig", .decl = "linkAfterCommit" },
                .name = "switch_arm",
                .count = 1,
                .reason = "single boundary after a committed generation: link and PATH errors become a note with the repair command, OutOfMemory propagates (#1809)",
                .remover = "none: post-commit owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/bin_links.zig", .decl = "unwrapOptionalRc" },
                .name = "switch_arm",
                .count = 2,
                .reason = "single optional PATH/rc owner mapping ReadOnlyRc (EROFS/EACCES) and NoSpaceRc (ENOSPC/EDQUOT) to non-fatal notes while propagating all other errors (#1628)",
                .remover = "none: best-effort shell rc update owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "afterCommit" },
                .name = "switch_arm",
                .count = 1,
                .reason = "single boundary for a step after a committed change (#1628 point 2, #1809): the error becomes a note with the repair command, OutOfMemory propagates",
                .remover = "none: post-commit owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/cli_args.zig", .decl = "formatCmdPrefix" },
                .name = "catch",
                .count = 2,
                .reason = "falls back to literal 'qpk' if usage-prefix stack buffer overflows",
                .remover = "none: diagnostic string formatting fallback",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/cli_args.zig", .decl = "printGlobalUsage" },
                .name = "catch",
                .count = 1,
                .reason = "returns early from void usage printer if formatting allocates/fails",
                .remover = "none: void CLI help printer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/cli_args.zig", .decl = "printUsage" },
                .name = "catch",
                .count = 1,
                .reason = "returns early from void usage printer if formatting allocates/fails",
                .remover = "none: void CLI help printer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/dep_manifest.zig", .decl = "readByAdapterKind" },
                .name = "switch_arm",
                .count = 1,
                .reason = "continues/returns null only on store.OpenError.NotInstalled; all other errors propagate",
                .remover = "none: SAFE optional dep manifest owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "GraphResolver.isKeptEdge" },
                .name = "catch",
                .count = 1,
                .reason = "returns false from cache lookup predicate on key format failure",
                .remover = "none: resolver predicate helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "GraphResolver.readNonGitDeclaredVersionAlloc" },
                .name = "catch",
                .count = 4,
                .reason = "best-effort version read from installed non-git package returns null when unavailable",
                .remover = "optional-read follow-up: audit resolver installed-version probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "GraphResolver.readNonGitDeclaredVersionAlloc" },
                .name = "else_err",
                .count = 1,
                .reason = "ignores non-SemVer version string in best-effort declared-version probe",
                .remover = "none: best-effort version probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "GraphResolver.visitDep" },
                .name = "else_err",
                .count = 1,
                .reason = "falls back to raw lock sha256 string for diagnostic display when digest header does not parse",
                .remover = "none: diagnostic display formatting",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "bindEdge" },
                .name = "catch",
                .count = 1,
                .reason = "drops candidate matching record if locked pin validation fails so resolver fetches fresh",
                .remover = "none: resolver cache reuse filter",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "bindEdge" },
                .name = "else_err",
                .count = 1,
                .reason = "ignores non-SemVer version parse when filtering candidate matching record",
                .remover = "none: resolver cache reuse filter",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "fetchRef" },
                .name = "else_err",
                .count = 2,
                .reason = "asks for the history when the server refuses a commit id; every other error is returned",
                .remover = "none: git fetch fallback strategy",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "findMatchingRecord" },
                .name = "catch",
                .count = 1,
                .reason = "skips unparseable SemVer range entry when scanning candidate records",
                .remover = "none: resolver candidate filter",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "parallelHashWorker" },
                .name = "catch",
                .count = 1,
                .reason = "std.Thread worker entry point returns void; records first hashRelFile error atomically in ctx.err_code for hashTreeFdMode to return after join",
                .remover = "none: cross-thread error transport in parallel tree hasher",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "hashTreeFdMode" },
                .name = "catch",
                .count = 4,
                .reason = "fixed-size octal mode bufPrint cannot overflow (2), plus getCpuCount/Thread.spawn fall back to single-threaded hashing (2) without dropping hash errors",
                .remover = "none: infallible bufPrint and serial fallback on thread spawn failure",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installDepWithOptions" },
                .name = "else_err",
                .count = 1,
                .reason = "ignores non-SemVer version string when recording optional package version",
                .remover = "none: optional version metadata extraction",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "isBoundedVersionRange" },
                .name = "catch",
                .count = 1,
                .reason = "predicate returns false when version range fails to parse",
                .remover = "none: validation predicate",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "parseDecimal" },
                .name = "catch",
                .count = 2,
                .reason = "returns null on integer overflow while parsing decimal count",
                .remover = "none: checked integer parser",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "pathMode" },
                .name = "catch",
                .count = 1,
                .reason = "helper returns null when statNoFollow fails on optional path mode inspection",
                .remover = "optional-read follow-up: migrate to fsopen.statOptional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "pruneEmptyDir" },
                .name = "catch",
                .count = 1,
                .reason = "best-effort empty directory cleanup returns early on allocation failure",
                .remover = "none: best-effort cleanup helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "releaseInputError" },
                .name = "switch_arm",
                .count = 2,
                .reason = "maps pin validation errors to human-readable release-check error messages",
                .remover = "none: error-to-message mapper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "removeEntryAt" },
                .name = "switch_arm",
                .count = 1,
                .reason = "retries opening read-only subdirectory after chmod during recursive tree removal",
                .remover = "none: chmod retry during cleanup",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "hasPermit" },
                .name = "switch_arm",
                .count = 1,
                .reason = "without a usable permit the finished build is not reused; the package is then reported as not built",
                .remover = "none: predicate for a build permit",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "installedSection" },
                .name = "switch_arm",
                .count = 1,
                .reason = "probes the lock sections and skips those that do not describe the files; no match is error.HashMismatch",
                .remover = "none: multi-section verification probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "recoverProject" },
                .name = "switch_arm",
                .count = 1,
                .reason = "skips the note about unbuilt packages if quickpack.lock is newer than the installed files; qpk verify reports that",
                .remover = "none: note after recovery",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "reportOtherSections" },
                .name = "switch_arm",
                .count = 1,
                .reason = "an unreadable old lock has no sections to name after a rollback",
                .remover = "none: note after rollback",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "requireListedPackage" },
                .name = "switch_arm",
                .count = 1,
                .reason = "a manifest that this qpk cannot read is not the package it looks for; without another match the list is refused",
                .remover = "none: search that ends in a refusal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "storeHasExtraPackages" },
                .name = "catch",
                .count = 2,
                .reason = "treats unreadable kind-dir iteration as not-a-match so write paths run clean full walk",
                .remover = "none: write-path clean-walk fallback",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "statKindNoFollow" },
                .name = "catch",
                .count = 1,
                .reason = "helper returns null when statNoFollow fails on path kind inspection",
                .remover = "optional-read follow-up: migrate to fsopen.statOptional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "verifyCheckout" },
                .name = "else_err",
                .count = 1,
                .reason = "ignores optional annotated-tag peel failure before commit-object verification",
                .remover = "none: git tag peel probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "verifyLockedDigest" },
                .name = "switch_arm",
                .count = 2,
                .reason = "maps hashTreeFd errors into typed DigestOutcome (.wrong_type / .unreadable) in single digest owner",
                .remover = "none: single digest outcome owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/history.zig", .decl = "displaced" },
                .name = "switch_arm",
                .count = 1,
                .reason = "an install replaces a store that is damaged or too old, and names the reason; the pointer then goes to an older slot",
                .remover = "none: repair by a new install",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/history.zig", .decl = "firstFit" },
                .name = "switch_arm",
                .count = 3,
                .reason = "a broken pointer or a slot that is no folder ends the chain; a slot that is damaged or too old is named and passed over",
                .remover = "none: search for the slot of a rollback",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/history.zig", .decl = "inspect" },
                .name = "switch_arm",
                .count = 3,
                .reason = "gc names a slot with a broken pointer or an old form and keeps it, and a damaged slot is removed if nothing leads to it",
                .remover = "none: state of a slot for gc",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/history.zig", .decl = "pinsFit" },
                .name = "catch",
                .count = 1,
                .reason = "predicate for pins in the present form; reading the lock refuses a pin with a bad form before",
                .remover = "none: predicate",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/history.zig", .decl = "collect" },
                .name = "else_err",
                .count = 1,
                .reason = "hands the error of the link repair to fetcher.afterCommit, which returns or prints it",
                .remover = "none: step after a finished removal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/history.zig", .decl = "drop" },
                .name = "switch_arm",
                .count = 1,
                .reason = "a pointer that does not fit on a full volume is written after the removal",
                .remover = "none: removal on a full volume",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdClean" },
                .name = "switch_arm",
                .count = 1,
                .reason = "a marker that does not fit on a full volume is written after the removal",
                .remover = "none: removal on a full volume",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/history.zig", .decl = "sweepTrashNonFatal" },
                .name = "catch",
                .count = 1,
                .reason = "gc reports trash sweep errors as non-fatal warnings before slot inspection",
                .remover = "none: non-fatal gc trash sweep",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/history.zig", .decl = "collectLocked" },
                .name = "catch",
                .count = 1,
                .reason = "gc --dry-run names a folder that it cannot open and does not count it as a leftover",
                .remover = "none: a dry run reports and goes on",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/git_meta_tests.zig", .decl = "LoopbackHttp.serve" },
                .name = "catch",
                .count = 4,
                .reason = "test-only loopback HTTP server breaks/continues on socket shutdown or response write errors",
                .remover = "none: test helper in *_tests.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/graph.zig", .decl = "run" },
                .name = "catch",
                .count = 2,
                .reason = "best-effort optional manifest and store open for graph display",
                .remover = "optional-read follow-up: audit graph command optional opens",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "collectCargoTomlLicense" },
                .name = "switch_arm",
                .count = 1,
                .reason = "records fail-closed refusal on Cargo.toml license-file read error and returns .refused",
                .remover = "none: fail-closed license refusal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "collectPackageJsonLicense" },
                .name = "switch_arm",
                .count = 1,
                .reason = "records fail-closed refusal on package.json parse error and returns .refused",
                .remover = "none: fail-closed license refusal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "collectPyprojectTomlLicense" },
                .name = "switch_arm",
                .count = 1,
                .reason = "records fail-closed refusal on pyproject.toml license-file read error and returns .refused",
                .remover = "none: fail-closed license refusal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "collectQuickpackManifestLicense" },
                .name = "catch",
                .count = 3,
                .reason = "records fail-closed refusal on malformed manifest YAML and returns .refused",
                .remover = "none: fail-closed license refusal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "collectQuickpackManifestLicense" },
                .name = "else_err",
                .count = 3,
                .reason = "records ignored dependency waiver diagnostic on malformed dependency waive section",
                .remover = "none: W1 dependency waiver audit",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "collectQuickpackManifestLicense" },
                .name = "switch_arm",
                .count = 1,
                .reason = "records fail-closed refusal on manifest parse error and returns .refused",
                .remover = "none: fail-closed license refusal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "coverRegularFile" },
                .name = "catch",
                .count = 1,
                .reason = "records fail-closed refusal on unreadable file open and returns .refused",
                .remover = "none: fail-closed license refusal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "coverRegularFileWithReader" },
                .name = "switch_arm",
                .count = 3,
                .reason = "records fail-closed refusal on stream read/size-limit error and returns .refused",
                .remover = "none: fail-closed license refusal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "fingerprintReferencedLicenseFile" },
                .name = "catch",
                .count = 2,
                .reason = "records fail-closed refusal on unreadable referenced license file and returns .refused",
                .remover = "none: fail-closed license refusal",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/license.zig", .decl = "generateNotices" },
                .name = "else_err",
                .count = 1,
                .reason = "falls back to raw sha256 string when formatting non-tree digest in notices table",
                .remover = "none: notices display formatting",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "GlobalStore.openOrDropDamaged" },
                .name = "catch",
                .count = 1,
                .reason = "#1877: only StoreCorrupted becomes a miss, after the damaged entry is named and moved away; --offline and all other errors propagate",
                .remover = "none: single owner of damaged store entries",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "GlobalStore.srcOrigin" },
                .name = "catch",
                .count = 1,
                .reason = "#2287: a record that cannot be read confirms nothing, so the package is downloaded again; OutOfMemory propagates",
                .remover = "none: a record only saves a download",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "GlobalStore.hasOrigin" },
                .name = "catch",
                .count = 1,
                .reason = "#2287: a record that cannot be read confirms nothing, so the package is downloaded again; OutOfMemory propagates",
                .remover = "none: a record only saves a download",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "GlobalStore.openOptionalOnStorageBlock" },
                .name = "catch",
                .count = 1,
                .reason = "#1628: storageBlockOf names a read-only or full disk as .blocked; every other error propagates",
                .remover = "none: edge of the optional store",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "GlobalStore.tryPublishSrc" },
                .name = "catch",
                .count = 1,
                .reason = "#1628: storageBlockOf names a read-only or full disk as .blocked; every other error propagates",
                .remover = "none: edge of the optional store",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "GlobalStore.tryPublishBuilt" },
                .name = "catch",
                .count = 1,
                .reason = "#1628: storageBlockOf names a read-only or full disk as .blocked; every other error propagates",
                .remover = "none: edge of the optional store",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "GlobalStore.tryRefreshBuiltOnRebuild" },
                .name = "catch",
                .count = 1,
                .reason = "#1628: a read-only or full disk is a note after the committed install; every other error propagates",
                .remover = "none: edge of the optional store",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/global_store.zig", .decl = "TempFolder.open" },
                .name = "switch_arm",
                .count = 1,
                .reason = "the store only helps to clean up a temporary folder: without it the folder is in the temporary folder of the system; OutOfMemory propagates",
                .remover = "none: edge of the optional store",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lock_reader.zig", .decl = "mapReadError" },
                .name = "catch",
                .count = 1,
                .reason = "best-effort directory stat check to distinguish LockfileIsDirectory from LockfileUnreadable",
                .remover = "none: error-classification refinement",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "openProjectDir" },
                .name = "switch_arm",
                .count = 1,
                .reason = "returns caller-supplied LookupError parameter missing_err on store NotInstalled",
                .remover = "none: error-parameter return in lookup helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/lookup.zig", .decl = "readOptionalProjectManifest" },
                .name = "switch_arm",
                .count = 1,
                .reason = "returns null only on store.OpenError.NotInstalled; all other errors propagate",
                .remover = "none: SAFE optional project manifest helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "buildScanTrust" },
                .name = "catch",
                .count = 1,
                .reason = "#692: store trust verification failure revokes native binary trust so scanner runs",
                .remover = "none: scan trust revokes store binaries into HIGH findings (#692)",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdKeyList" },
                .name = "catch",
                .count = 1,
                .reason = "lists the keys after one that cannot be used, and returns first_err at the end",
                .remover = "none: aggregate key listing loop",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdList" },
                .name = "catch",
                .count = 1,
                .reason = "best-effort display-version lookup for qpk list output",
                .remover = "optional-read follow-up: audit CLI listing helpers",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdPublish" },
                .name = "catch",
                .count = 3,
                .reason = "continues per-package loop during publish so one package failure does not block sibling packages",
                .remover = "none: publish per-package loop",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdScan" },
                .name = "catch",
                .count = 1,
                .reason = "records per-target scan error and sets had_error so cmdScan exits non-zero after scanning all targets",
                .remover = "none: aggregate scan reporting loop",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "hasLocalGitConfig" },
                .name = "catch",
                .count = 1,
                .reason = "predicate returns false when git config --local --get exits non-zero",
                .remover = "none: git config probe predicate",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "main" },
                .name = "catch",
                .count = 1,
                .reason = "every error of a command becomes its message and exit code in command_error.report",
                .remover = "none: CLI top-level error reporter",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "run" },
                .name = "catch",
                .count = 2,
                .reason = "CLI top-level prints formatted env error and terminates with std.process.exit(2)",
                .remover = "none: CLI top-level non-zero exit",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "printTransitiveTree" },
                .name = "catch",
                .count = 2,
                .reason = "best-effort display formatting in void transitive dependency tree printer",
                .remover = "none: void CLI display printer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "resolveScanTarget" },
                .name = "else_err",
                .count = 1,
                .reason = "a target without a stat keeps the real path of its folder; the scanner reports the target",
                .remover = "none: scan target path normalization",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "rollbackCreatedTags" },
                .name = "catch",
                .count = 5,
                .reason = "best-effort git tag rollback in void cleanup helper on publish failure",
                .remover = "none: best-effort publish rollback",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "runPublishRefTransaction" },
                .name = "catch",
                .count = 3,
                .reason = "best-effort diagnostic message buffer formatting on publish ref-transaction failure",
                .remover = "none: diagnostic formatting fallback",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/manifest.zig", .decl = "LockEntry.displayVersionAlloc" },
                .name = "switch_arm",
                .count = 1,
                .reason = "best-effort display version lookup returns null on non-OOM manifest errors",
                .remover = "none: CLI display-only version helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/manifest.zig", .decl = "Manifest.readBackProblemAlloc" },
                .name = "catch",
                .count = 1,
                .reason = "a text that qpk cannot read is a problem, named by its error; both callers refuse it; OutOfMemory propagates",
                .remover = "none: the comparison reports, its callers refuse",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/manifest_edit.zig", .decl = "firstDifference" },
                .name = "catch",
                .count = 1,
                .reason = "an edited text that qpk cannot read is a difference, named by its error; `checked` refuses it",
                .remover = "none: the comparison reports, its caller refuses",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patch_probe.zig", .decl = "main" },
                .name = "catch",
                .count = 5,
                .reason = "non-shipped differential-test probe formats and emits IOERR/REFUSE/OK TSV rows per case",
                .remover = "none: non-shipped differential-test probe",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "Diagnostic.set" },
                .name = "catch",
                .count = 1,
                .reason = "falls back to truncated static diagnostic message if stack buffer overflows",
                .remover = "none: diagnostic formatting fallback",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "parseRangePair" },
                .name = "catch",
                .count = 3,
                .reason = "returns null on invalid integer while parsing diff hunk range header",
                .remover = "none: parser returning optional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "planSections" },
                .name = "switch_arm",
                .count = 1,
                .reason = "allows new-file patch sections when target file is NotFound",
                .remover = "optional-read follow-up: migrate to fsopen.readOptional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "removeEmptyParentsAt" },
                .name = "catch",
                .count = 2,
                .reason = "best-effort empty parent directory cleanup returns early on open/alloc failure",
                .remover = "none: best-effort cleanup helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "unlinkRelNoFollow" },
                .name = "catch",
                .count = 1,
                .reason = "idempotent patch unlink returns when allow_not_found is set and path is NotFound",
                .remover = "none: idempotent unlink helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher.zig", .decl = "validateTargetContainedInDir" },
                .name = "switch_arm",
                .count = 1,
                .reason = "allows not-yet-created target leaf on NotFound after validating parent containment",
                .remover = "none: patch target containment check",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/release_fetch.zig", .decl = "KnownPublishers.init" },
                .name = "switch_arm",
                .count = 1,
                .reason = "keeps the read error in the set; KnownPublishers.contains reports it and refuses, so a command that never asks still works",
                .remover = "none: the error is returned at the first question",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "collectTree" },
                .name = "catch",
                .count = 1,
                .reason = "test-only fixture walker skips unreadable subdir when collecting expected tree",
                .remover = "none: test helper in *_test.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patcher_table_test.zig", .decl = "dirHasAnyEntry" },
                .name = "catch",
                .count = 1,
                .reason = "test-only fixture helper returns false when package dir does not exist",
                .remover = "none: test helper in *_test.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/dep_manifest.zig", .decl = "inlineAdapterFile" },
                .name = "switch_arm",
                .count = 1,
                .reason = "records the error in DepSpec.unusable_file; checkDeclaredByPackage refuses the dependency if it is installed",
                .remover = "none: an unusable file is an error of one dependency, not of its package",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/dep_manifest.zig", .decl = "readOwn" },
                .name = "switch_arm",
                .count = 1,
                .reason = "records the error in DepSpec.unusable_file; checkDeclaredByPackage refuses the dependency if it is installed",
                .remover = "none: an unusable file is an error of one dependency, not of its package",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/patchsrc.zig", .decl = "verifyLockedPatch" },
                .name = "switch_arm",
                .count = 2,
                .reason = "maps patch verification errors to structured PatchVerifyStatus enum (.invalid_path/.mismatch)",
                .remover = "none: structured verification status enum",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/publish_gate.zig", .decl = "publishLicenseGate" },
                .name = "switch_arm",
                .count = 3,
                .reason = "tracks missing/stale store in report mode (exits 2) and records fail-closed mismatch on unreadable THIRD_PARTY_NOTICES.md or CITATIONS.md",
                .remover = "none: publish/report license gate owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/recipe.zig", .decl = "loadDeviceProfileFile" },
                .name = "else_err",
                .count = 1,
                .reason = "ignores optional endpoint field parse failure when not required by caller",
                .remover = "none: optional endpoint normalization",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/recipe.zig", .decl = "resolveDeclarationWithEnvAlloc" },
                .name = "else_err",
                .count = 3,
                .reason = "best-effort diagnostic/hint formatting and optional profile normalization before returning",
                .remover = "none: CLI diagnostic and optional profile formatting",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/recipe.zig", .decl = "resolveDeviceInteractiveAlloc" },
                .name = "catch",
                .count = 8,
                .reason = "best-effort interactive prompt warning/flush and returning resolved device after backend prompt",
                .remover = "none: interactive CLI prompt helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/recipe.zig", .decl = "resolveDeviceInteractiveAlloc" },
                .name = "else_err",
                .count = 1,
                .reason = "falls through to return original resolveDevice error when interactive prompt fails",
                .remover = "none: interactive CLI prompt fallback",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/resolution.zig", .decl = "loadReader" },
                .name = "catch",
                .count = 1,
                .reason = "delegates parent-dir open error to lock_reader.handleParentOpenError which returns empty Lockfile only on NotFound with .empty policy",
                .remover = "none: single lock reader parent-dir delegation",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/resolution.zig", .decl = "proveSection" },
                .name = "switch_arm",
                .count = 2,
                .reason = "without a commit the answer is Proof.none; the other arm returns the error, narrowed by a capture",
                .remover = "none: absence is an answer of the proof",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/resolution.zig", .decl = "fitsProject" },
                .name = "switch_arm",
                .count = 2,
                .reason = "a recipe file that is gone on disk does not fit; the other arm returns the error, narrowed by a capture",
                .remover = "none: absence is an answer of the proof",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/resolution.zig", .decl = "isInstalled" },
                .name = "switch_arm",
                .count = 1,
                .reason = "an installed lock that cannot be read proves nothing",
                .remover = "none: absence is an answer of the proof",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "confirmCommit" },
                .name = "catch",
                .count = 1,
                .reason = "without the network the answer is not_compared, and the lock stays incomplete",
                .remover = "none: absence is an answer of the comparison",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/fetcher.zig", .decl = "keptEntriesProven" },
                .name = "switch_arm",
                .count = 1,
                .reason = "a quickpack.yaml that cannot be parsed proves nothing",
                .remover = "none: absence is an answer of the proof",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/history.zig", .decl = "otherPrograms" },
                .name = "catch",
                .count = 1,
                .reason = "the answer is null; keepUsed then keeps every older version and prints why (#2386)",
                .remover = "none: absence is the answer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/replaced.zig", .decl = "findUsers" },
                .name = "catch",
                .count = 2,
                .reason = "the answer is complete = false, which Users.print tells the user; the update does not depend on it (#2386)",
                .remover = "none: the error is part of the answer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "nextOf" },
                .name = "switch_arm",
                .count = 1,
                .reason = "goes on after an entry of /proc that went away; the other arm returns the error",
                .remover = "none: absence is normal in /proc",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "procPath" },
                .name = "catch",
                .count = 1,
                .reason = "the buffer holds every process number and the short names that this file uses",
                .remover = "none: cannot fail",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "ProcessInfo.of" },
                .name = "catch",
                .count = 1,
                .reason = "a process that ended, or that the system does not show, is null",
                .remover = "none: absence is the answer",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "scan" },
                .name = "catch",
                .count = 2,
                .reason = "a process that ended, or that the system does not show, has no sign; a lack of memory is returned",
                .remover = "none: documented limit of the search",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/running.zig", .decl = "seeOpenFolders" },
                .name = "catch",
                .count = 2,
                .reason = "an open file that was closed since the folder was read has no sign",
                .remover = "none: absence is normal in /proc",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "checkFile" },
                .name = "catch",
                .count = 1,
                .reason = "records HIGH finding on unreadable file and continues scanning before non-zero exit",
                .remover = "none: scanner aggregate findings loop (#692)",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "readChunk" },
                .name = "catch",
                .count = 1,
                .reason = "returns ReadChunkResult with failed=true so scanner emits HIGH finding and exits non-zero",
                .remover = "none: scanner structured read-error result",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "scanDirFdRec" },
                .name = "catch",
                .count = 3,
                .reason = "records HIGH finding on unreadable dir/entry and continues scanning before non-zero exit",
                .remover = "none: scanner aggregate findings loop (#692)",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "scanFileInDir" },
                .name = "catch",
                .count = 1,
                .reason = "records HIGH finding on unreadable file and continues scanning before non-zero exit",
                .remover = "none: scanner aggregate findings loop (#692)",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/scanner.zig", .decl = "scanPathWithTrust" },
                .name = "switch_arm",
                .count = 1,
                .reason = "records HIGH finding on refused top-level scan path and returns report for non-zero exit",
                .remover = "none: scanner aggregate findings report (#692)",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/semver.zig", .decl = "isShorthandVersionRange" },
                .name = "catch",
                .count = 2,
                .reason = "predicate returns false when input is not a valid SemVer range or version",
                .remover = "none: syntax classification predicate",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/semver.zig", .decl = "parseTagVersion" },
                .name = "else_err",
                .count = 2,
                .reason = "ignores non-SemVer tag candidates while extracting version from git tag",
                .remover = "none: tag version parser",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/semver.zig", .decl = "parseUintNoLeadingZero" },
                .name = "catch",
                .count = 1,
                .reason = "returns null on invalid unsigned integer while parsing SemVer component",
                .remover = "none: parser returning optional",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "Store.open" },
                .name = "catch",
                .count = 2,
                .reason = "maps fsopen errors to typed Opened(Store) via mapFsOutcome in single store open owner",
                .remover = "none: single store open owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "Store.openChildDir" },
                .name = "catch",
                .count = 1,
                .reason = "maps fsopen errors to typed Opened(Dir) via mapFsOutcome in single store open owner",
                .remover = "none: single store open owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "Store.openPackage" },
                .name = "catch",
                .count = 1,
                .reason = "maps fsopen errors to typed Opened(Dir) via mapFsOutcome in single store open owner",
                .remover = "none: single store open owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "Store.openRoot" },
                .name = "catch",
                .count = 2,
                .reason = "maps fsopen errors to typed Opened(Store) via mapFsOutcome in single store open owner",
                .remover = "none: single store open owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "Store.probeDirBeneath" },
                .name = "catch",
                .count = 1,
                .reason = "maps fsopen errors to typed Opened(Dir) via mapFsOutcome in single store open owner",
                .remover = "none: single store open owner",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/store.zig", .decl = "fstatMeta" },
                .name = "catch",
                .count = 1,
                .reason = "best-effort fd stat metadata helper returns null on fstat failure",
                .remover = "none: optional stat metadata helper",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tests.zig", .decl = "repoRootPrefix" },
                .name = "else_err",
                .count = 2,
                .reason = "test-only repo-root discovery helper probes ancestor dirs",
                .remover = "none: test helper in tests.zig",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "appendParentGitConfig" },
                .name = "catch",
                .count = 3,
                .reason = "skips malformed GIT_CONFIG_COUNT or oversized key/value index when forwarding parent git config",
                .remover = "none: best-effort parent git config forwarding",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "run" },
                .name = "catch",
                .count = 1,
                .reason = "saturates max_entries + 16 to maxInt(usize) on integer overflow",
                .remover = "none: saturating arithmetic guard",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "run" },
                .name = "else_err",
                .count = 1,
                .reason = "tries a git command that got no data once more, and returns the error of the second try",
                .remover = "none: second try",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "StderrTail.flatten" },
                .name = "catch",
                .count = 1,
                .reason = "text without its logins is never longer than the text, and the buffer holds the whole text",
                .remover = "none: the write cannot fail",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tools.zig", .decl = "Stall.packBytes" },
                .name = "catch",
                .count = 1,
                .reason = "git can remove a file while qpk reads the sizes; that is no sign of life, and never an error of the fetch",
                .remover = "none: a reading of a folder that another program changes",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/program.zig", .decl = "Program.poll" },
                .name = "catch",
                .count = 1,
                .reason = "a failed std.posix.poll (only without kernel memory: the arguments are fixed) reports nothing ready; every caller polls again in its loop, without a pause",
                .remover = "none: poll retry loop",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/tree_walk.zig", .decl = "walkDir" },
                .name = "catch",
                .count = 3,
                .reason = "Invariant 1: yields .unreadable entry with error to visitor instead of dropping unreadable entries",
                .remover = "none: tree_walk fail-closed unreadable yield",
            },
        },
        .include_tests = false,
        .rule = .{
            .no_error_dropping_handlers = .{
                .cleanup_callees = &.{
                    "deleteFile",
                    "deleteFileDurable",
                    "deleteTree",
                    "close",
                    "closedir",
                },
            },
        },
    },
    .{
        // `dep.unusable_file = .{ .path = try a.dupe(...) }` freed a path that was never written when memory ran
        // out. Tests with a failing allocator passed on arm64 and crashed on x86_64.
        .id = "QP-LIT-1",
        .added_by = "#2011",
        .scope = &.{ "packages/quickpack/", "packages/quickserve/", "packages/quickdevice/" },
        .rule = .no_try_in_assigned_literal,
    },
};

test "QP-LIT-1: refuses a try inside a literal that is assigned to a field" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const a = std.testing.allocator;
    const single = [_]zc.Row{th.findLiveRow("QP-LIT-1") orelse return error.MissingQpLit1Row};
    const path = "packages/quickpack/src/fixture.zig";
    for ([_][]const u8{
        "fn f(d: anytype, a: anytype) !void { d.x = .{ .p = try a.dupe() }; }\n",
        "fn f(d: anytype, a: anytype) !void { d.x = .{\n    .n = 1,\n    .p = try a.dupe(),\n}; }\n",
        "fn f(d: anytype, a: anytype) !void { d.x = .{ .y = .{ .p = try a.dupe() } }; }\n",
        "fn f(d: anytype, a: anytype) !void { d.x = T{ .p = try a.dupe() }; }\n",
        "fn f(d: anytype, a: anytype) !void { d.* = .{ .p = try a.dupe() }; }\n",
        "fn f(d: anytype, a: anytype) !void { d.x = .{ .p = a.dupe() catch return error.OutOfMemory }; }\n",
    }) |bad| {
        try th.expectCleanParse(a, bad);
        var r = try zc.checkSource(a, path, bad, &single, th.NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QP-LIT-1", r.findings.items[0].row_id);
        try std.testing.expectEqualStrings("f", r.findings.items[0].decl);
    }
    const good =
        \\fn f(d: anytype, a: anytype) !void {
        \\    const p = try a.dupe();
        \\    d.x = .{ .p = p };
        \\    d.y = try .init(a);
        \\    d.z = try a.dupe();
        \\    const own: T = .{ .p = try a.dupe() };
        \\    try d.list.append(a, .{ .p = own.p });
        \\}
        \\
    ;
    try th.expectCleanParse(a, good);
    var r = try zc.checkSource(a, path, good, &single, th.NO_ALLOW);
    defer r.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
}

test "QP-OR-1: catches every errno-level and domain absent marker in packages/quickpack/src/ and passes fsopen optional reads" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    var qpor1 = findLiveRow("QP-OR-1") orelse return error.MissingQpOr1Row;
    try std.testing.expectEqual(@as(usize, 1), qpor1.scope.len);
    try std.testing.expectEqualStrings("packages/quickpack/", qpor1.scope[0]);
    try std.testing.expect(!qpor1.include_tests);
    qpor1.allow = &.{};
    const single = [_]zc.Row{qpor1};

    const markers = [_][]const u8{
        "FileNotFound",
        "NotFound",
        "NotDir",
        "NotInstalled",
        "ManifestNotFound",
        "LockfileNotFound",
        "RecipeNotFound",
        "DeviceProfileNotFound",
        "VersionNotInstalled",
        "NoPreviousInstallation",
        "PackageNotInstalled",
        "MissingActiveGeneration",
    };

    // Every single required absent marker triggers QP-OR-1 at exact line:col + decl.
    for (markers) |marker| {
        const src = try std.fmt.allocPrint(
            a,
            "pub fn probe(e: anyerror) bool {{\n    return e == error.{s};\n}}\n",
            .{marker},
        );
        defer a.free(src);
        try expectCleanParse(a, src);
        var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", src, &single, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QP-OR-1", 2, 23, "probe");
    }

    // Quoted identifier and literal @field bypasses are caught.
    {
        const quoted = "pub fn probe(e: anyerror) bool {\n    return e == error.@\"NotFound\";\n}\n";
        try expectCleanParse(a, quoted);
        var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", quoted, &single, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QP-OR-1", 2, 23, "probe");
    }
    {
        const at_field = "pub fn probe(E: type) anyerror {\n    return @field(E, \"FileNotFound\");\n}\n";
        try expectCleanParse(a, at_field);
        var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", at_field, &single, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QP-OR-1", 2, 22, "probe");
    }

    // String-literal error-name comparison bypasses (e.g. `@errorName(err)` vs `"NotFound"`) are caught by QP-OR-1S.
    {
        var qpor1s = findLiveRow("QP-OR-1S") orelse return error.MissingQpOr1SRow;
        // An owner that this test does not read counts as stale.
        qpor1s.owners = &.{};
        try std.testing.expectEqual(@as(usize, 1), qpor1s.scope.len);
        try std.testing.expectEqualStrings("packages/quickpack/", qpor1s.scope[0]);
        try std.testing.expect(!qpor1s.include_tests);
        try std.testing.expectEqual(@as(usize, 0), qpor1s.allow.len);
        const s_single = [_]zc.Row{qpor1s};

        const exact_bypass =
            "const std = @import(\"std\");\n" ++
            "pub fn probeD(err: anyerror) bool {\n" ++
            "    return std.mem.eql(u8, @errorName(err), \"NotFound\");\n" ++
            "}\n";
        try expectCleanParse(a, exact_bypass);
        var r_exact = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", exact_bypass, &s_single, NO_ALLOW);
        defer r_exact.deinit(a);
        try expectSingleFinding(&r_exact, "QP-OR-1S", 3, 45, "probeD");

        for (markers) |marker| {
            const src = try std.fmt.allocPrint(
                a,
                "const std = @import(\"std\");\npub fn probeS(err: anyerror) bool {{\n    return std.mem.eql(u8, @errorName(err), \"{s}\");\n}}\n",
                .{marker},
            );
            defer a.free(src);
            try expectCleanParse(a, src);
            var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", src, &s_single, NO_ALLOW);
            defer r.deinit(a);
            try expectSingleFinding(&r, "QP-OR-1S", 3, 45, "probeS");
        }

        // Test blocks are skipped (`include_tests = false`), and unrelated strings pass.
        const s_green =
            "const std = @import(\"std\");\n" ++
            "pub fn ok(err: anyerror) bool {\n" ++
            "    return std.mem.eql(u8, @errorName(err), \"OtherError\");\n" ++
            "}\n" ++
            "test \"string ok in test\" {\n" ++
            "    _ = \"NotFound\";\n" ++
            "}\n";
        try expectCleanParse(a, s_green);
        var r_g = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", s_green, &s_single, NO_ALLOW);
        defer r_g.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_g.findings.items.len);
    }

    // Green fixture: legitimate fsopen.readOptional / statOptional callers produce 0 findings.
    {
        const green =
            \\const fsopen = @import("fsopen");
            \\pub fn loadManifest(a: anytype, fd: anytype) !?[]u8 {
            \\    if (try fsopen.statOptional(a, fd, "quickpack.yaml", .{ .source = .project, .max_bytes = 0 }, .file) == null) {
            \\        return null;
            \\    }
            \\    return try fsopen.readOptional(a, fd, "quickpack.yaml", .{ .source = .project, .max_bytes = 4096 });
            \\}
            \\test "test block skipped" {
            \\    const e = error.FileNotFound;
            \\    _ = e;
            \\}
            \\
        ;
        try expectCleanParse(a, green);
        var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", green, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // Violation AFTER a test block is still caught.
    {
        const after_test =
            \\test "ok in test" {
            \\    _ = error.NotFound;
            \\}
            \\pub fn leaked() anyerror {
            \\    return error.ManifestNotFound;
            \\}
            \\
        ;
        try expectCleanParse(a, after_test);
        var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", after_test, &single, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QP-OR-1", 5, 18, "leaked");
    }

    // Mutation bite check: with QP-OR-1 disabled (empty rows), planted violation is missed;
    // with QP-OR-1 active, it is killed.
    {
        const planted = "pub fn mutant() anyerror { return error.LockfileNotFound; }\n";
        const no_rows: []const zc.Row = &.{};
        var r_off = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", planted, no_rows, NO_ALLOW);
        defer r_off.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_off.findings.items.len);

        var r_on = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", planted, &single, NO_ALLOW);
        defer r_on.deinit(a);
        try expectSingleFinding(&r_on, "QP-OR-1", 1, 41, "mutant");
    }
}

test "QP-OR-2: catches every error-dropping handler form at exact line:col and accepts error-returning handlers and cleanup catch {}" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    var qpor2 = findLiveRow("QP-OR-2") orelse return error.MissingQpOr2Row;
    try std.testing.expectEqual(@as(usize, 1), qpor2.scope.len);
    try std.testing.expectEqualStrings("packages/quickpack/", qpor2.scope[0]);
    try std.testing.expect(!qpor2.include_tests);
    switch (qpor2.rule) {
        .no_error_dropping_handlers => |spec| {
            try std.testing.expectEqual(@as(usize, 5), spec.cleanup_callees.len);
            try std.testing.expectEqualStrings("deleteFile", spec.cleanup_callees[0]);
            try std.testing.expectEqualStrings("deleteFileDurable", spec.cleanup_callees[1]);
            try std.testing.expectEqualStrings("deleteTree", spec.cleanup_callees[2]);
            try std.testing.expectEqualStrings("close", spec.cleanup_callees[3]);
            try std.testing.expectEqualStrings("closedir", spec.cleanup_callees[4]);
        },
        else => return error.UnexpectedRuleKind,
    }
    qpor2.allow = &.{};
    const single = [_]zc.Row{qpor2};

    const RedCase = struct {
        src: []const u8,
        line: u32,
        col: u32,
        decl: []const u8,
        want_count: usize = 1,
    };

    const red_cases = [_]RedCase{
        // Value defaults: null, false, numeric literal, enum literal
        .{
            .src = "pub fn f(g: anytype) ?u8 {\n    return g() catch null;\n}\n",
            .line = 2,
            .col = 16,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) bool {\n    return g() catch false;\n}\n",
            .line = 2,
            .col = 16,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) u32 {\n    const x = g() catch 0;\n    return x;\n}\n",
            .line = 2,
            .col = 19,
            .decl = "f",
        },
        // Empty block `{}` and `|_| {}`
        .{
            .src = "pub fn f(g: anytype) void {\n    g() catch {};\n}\n",
            .line = 2,
            .col = 9,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) void {\n    g() catch |_| {};\n}\n",
            .line = 2,
            .col = 9,
            .decl = "f",
        },
        // `catch return;` (explicitly required by design §8)
        .{
            .src = "pub fn f(g: anytype) void {\n    _ = g() catch return;\n}\n",
            .line = 2,
            .col = 19,
            .decl = "f",
        },
        // `catch return null;` and `catch return false;`
        .{
            .src = "pub fn f(g: anytype) ?u8 {\n    const x = g() catch return null;\n    return x;\n}\n",
            .line = 2,
            .col = 25,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) bool {\n    const x = g() catch return false;\n    return x;\n}\n",
            .line = 2,
            .col = 25,
            .decl = "f",
        },
        // `catch continue` and `catch break`
        .{
            .src = "pub fn f(g: anytype) void {\n    while (true) {\n        _ = g() catch continue;\n    }\n}\n",
            .line = 3,
            .col = 23,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) void {\n    while (true) {\n        _ = g() catch break;\n    }\n}\n",
            .line = 3,
            .col = 23,
            .decl = "f",
        },
        // `catch |e| switch (e) { else => {} }` (explicitly required by design §8)
        .{
            .src = "pub fn f(g: anytype) void {\n    g() catch |e| switch (e) {\n        else => {},\n    };\n}\n",
            .line = 3,
            .col = 17,
            .decl = "f",
        },
        // Multiple dropping switch arms each emit a finding (count = 2)
        .{
            .src = "pub fn f(g: anytype) !?u8 {\n    return g() catch |e| switch (e) {\n        error.A => null,\n        error.B => return null,\n        else => return e,\n    };\n}\n",
            .line = 3,
            .col = 20,
            .decl = "f",
            .want_count = 2,
        },
        // Early non-error `return null;` inside a block that otherwise ends with `return e;`
        .{
            .src = "pub fn f(g: anytype) !?u8 {\n    return g() catch |e| {\n        if (e == error.A) return null;\n        return e;\n    };\n}\n",
            .line = 3,
            .col = 27,
            .decl = "f",
        },
        // Early `return;` inside a block
        .{
            .src = "pub fn f(g: anytype) !void {\n    g() catch |e| {\n        if (e == error.A) return;\n        return e;\n    };\n}\n",
            .line = 3,
            .col = 27,
            .decl = "f",
        },
        // Early `continue` and `break` inside a block
        .{
            .src = "pub fn f(g: anytype) !void {\n    while (true) {\n        g() catch |e| {\n            if (e == error.A) continue;\n            return e;\n        };\n    }\n}\n",
            .line = 4,
            .col = 31,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) !void {\n    while (true) {\n        g() catch |e| {\n            if (e == error.A) break;\n            return e;\n        };\n    }\n}\n",
            .line = 4,
            .col = 31,
            .decl = "f",
        },
        // `if` without `else` falling through inside `catch`
        .{
            .src = "pub fn f(g: anytype) !void {\n    g() catch |e| if (e != error.A) return e;\n}\n",
            .line = 2,
            .col = 9,
            .decl = "f",
        },
        // Labeled handler block breaking with value
        .{
            .src = "pub fn f(g: anytype) ?u8 {\n    const x = g() catch |e| blk: {\n        _ = e;\n        break :blk null;\n    };\n    return x;\n}\n",
            .line = 4,
            .col = 9,
            .decl = "f",
        },
        // `if (f()) |v| ... else |_| {}` (explicitly required by design §8)
        .{
            .src = "pub fn f(g: anytype) void {\n    if (g()) |v| {\n        _ = v;\n    } else |_| {}\n}\n",
            .line = 4,
            .col = 7,
            .decl = "f",
        },
        // `if (f()) |v| ... else |e| switch (e) { error.A => {}, else => return e }`
        .{
            .src = "pub fn f(g: anytype) !void {\n    if (g()) |v| {\n        _ = v;\n    } else |e| switch (e) {\n        error.A => {},\n        else => return e,\n    }\n}\n",
            .line = 5,
            .col = 20,
            .decl = "f",
        },
        // `while (it.next()) |v| ... else |_| {}`
        .{
            .src = "pub fn f(it: anytype) void {\n    while (it.next()) |v| {\n        _ = v;\n    } else |_| {}\n}\n",
            .line = 4,
            .col = 7,
            .decl = "f",
        },
        // Non-error-returning helper called inside `catch |e| return sneaky(e)` fails closed
        .{
            .src = "fn sneaky(e: anyerror) ?u8 { _ = e; return null; }\npub fn f(g: anytype) ?u8 {\n    return g() catch |e| return sneaky(e);\n}\n",
            .line = 3,
            .col = 26,
            .decl = "f",
        },
        // Cleanup exemption non-bypass: wrong rhs (`catch return;`), captured `catch |_| {}`, non-empty block, unlisted callee
        .{
            .src = "pub fn f(d: anytype) void {\n    d.deleteFile(\"x\") catch return;\n}\n",
            .line = 2,
            .col = 29,
            .decl = "f",
        },
        .{
            .src = "pub fn f(d: anytype) void {\n    d.deleteFile(\"x\") catch |_| {};\n}\n",
            .line = 2,
            .col = 23,
            .decl = "f",
        },
        .{
            .src = "pub fn f(d: anytype, log: anytype) void {\n    d.deleteFile(\"x\") catch {\n        log();\n    };\n}\n",
            .line = 2,
            .col = 23,
            .decl = "f",
        },
        .{
            .src = "pub fn f(d: anytype) void {\n    d.myCustomDelete(\"x\") catch {};\n}\n",
            .line = 2,
            .col = 27,
            .decl = "f",
        },
        // Nested dropping catch inside an error-returning outer catch is still caught (exact count = 1)
        .{
            .src = "pub fn f(g: anytype, h: anytype) !void {\n    g() catch |e| {\n        h() catch {};\n        return e;\n    };\n}\n",
            .line = 3,
            .col = 13,
            .decl = "f",
        },
    };

    for (red_cases) |c| {
        try expectCleanParse(a, c.src);
        var r = try zc.checkSource(a, "packages/quickpack/src/qpor2_fixture.zig", c.src, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(c.want_count, r.findings.items.len);
        const f = r.findings.items[0];
        try std.testing.expectEqualStrings("QP-OR-2", f.row_id);
        try std.testing.expectEqual(c.line, f.line);
        try std.testing.expectEqual(c.col, f.col);
        try std.testing.expectEqualStrings(c.decl, f.decl);
    }

    // Green fixtures: error-returning handlers, non-error if/while, inner loop control flow,
    // non-tail switches, cleanup `catch {}` calls, and `test` blocks all pass with 0 findings.
    const green =
        \\const fsopen = @import("fsopen");
        \\const OpenError = error{ PathEscape, IoFailed };
        \\fn mapFsErr(e: anyerror) OpenError {
        \\    _ = e;
        \\    return OpenError.IoFailed;
        \\}
        \\pub fn good(g: anytype, d: anytype, f: anytype, opt: ?u8, xs: []const u8, mode: enum { a, b }) !u8 {
        \\    defer d.deleteFile("tmp") catch {};
        \\    defer deleteFileDurable("tmp") catch {};
        \\    errdefer d.deleteTree("stage") catch {};
        \\    defer f.close() catch {};
        \\    defer closedir(d) catch {};
        \\    d.deleteFile("inline") catch {};
        \\
        \\    // Optional and boolean `if`/`while` are not error handlers.
        \\    if (opt) |v| {
        \\        _ = v;
        \\    } else {}
        \\    if (xs.len > 0) {} else {}
        \\    while (opt) |_| {
        \\        break;
        \\    } else {}
        \\
        \\    // Error-returning catch forms.
        \\    _ = g() catch |e| return e;
        \\    _ = g() catch return error.IoFailed;
        \\    _ = g() catch return OpenError.PathEscape;
        \\    _ = g() catch return fsopen.Error.PathEscape;
        \\    _ = g() catch |e| return mapFsErr(e);
        \\    _ = g() catch |e| {
        \\        if (e == error.OutOfMemory) return error.OutOfMemory;
        \\        return OpenError.IoFailed;
        \\    };
        \\    _ = g() catch |e| switch (e) {
        \\        error.A => return error.B,
        \\        else => return e,
        \\    };
        \\    // Inner loop `continue`/`break` and non-tail value `switch` before `return e`.
        \\    _ = g() catch |e| {
        \\        const tag = switch (mode) {
        \\            .a => 1,
        \\            .b => 2,
        \\        };
        \\        _ = tag;
        \\        for (xs) |x| {
        \\            if (x == 0) continue;
        \\            if (x == 1) break;
        \\        }
        \\        return e;
        \\    };
        \\
        \\    // Error-union `if`/`while` returning errors.
        \\    if (g()) |v| {
        \\        _ = v;
        \\    } else |e| return e;
        \\    if (g()) |v| {
        \\        _ = v;
        \\    } else |e| return switch (e) {
        \\        error.A => error.B,
        \\        else => e,
        \\    };
        \\    while (g()) |v| {
        \\        if (v == 0) break;
        \\    } else |e| return e;
        \\
        \\    // Direct return-operand catch returning errors.
        \\    if (xs.len == 1) return g() catch error.IoFailed;
        \\    if (xs.len == 2) return g() catch OpenError.IoFailed;
        \\    if (xs.len == 3) return g() catch |e| switch (e) {
        \\        error.A => error.B,
        \\        else => e,
        \\    };
        \\    return g() catch |e| blk: {
        \\        _ = e;
        \\        break :blk error.IoFailed;
        \\    };
        \\}
        \\test "test block skipped" {
        \\    const h = struct {
        \\        fn run() !void {}
        \\    }.run;
        \\    h() catch {};
        \\}
        \\
    ;
    try expectCleanParse(a, green);
    {
        var r = try zc.checkSource(a, "packages/quickpack/src/qpor2_fixture.zig", green, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // Mutation bite check: with QP-OR-2 disabled, planted violation passes; with QP-OR-2 enabled, it fails.
    {
        const planted = "pub fn mutant(g: anytype) ?u8 { return g() catch null; }\n";
        const no_rows: []const zc.Row = &.{};
        var r_off = try zc.checkSource(a, "packages/quickpack/src/qpor2_fixture.zig", planted, no_rows, NO_ALLOW);
        defer r_off.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_off.findings.items.len);

        var r_on = try zc.checkSource(a, "packages/quickpack/src/qpor2_fixture.zig", planted, &single, NO_ALLOW);
        defer r_on.deinit(a);
        try expectSingleFinding(&r_on, "QP-OR-2", 1, 44, "mutant");
    }

    // Allocation-failure leak check over `no_error_dropping_handlers`.
    {
        const Scenario = struct {
            fn run(alloc: std.mem.Allocator, rows_arg: []const zc.Row, src_arg: []const u8) !void {
                var rep = try zc.checkSource(alloc, "packages/quickpack/src/qpor2_oom.zig", src_arg, rows_arg, NO_ALLOW);
                defer rep.deinit(alloc);
            }
        };
        const oom_src =
            \\const Err = error{ A, B };
            \\fn mapE(e: anyerror) Err { _ = e; return Err.A; }
            \\pub fn f(g: anytype) !void {
            \\    g() catch |e| switch (e) {
            \\        error.A => {},
            \\        else => return mapE(e),
            \\    };
            \\    if (g()) |_| {} else |_| {}
            \\}
            \\
        ;
        try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ &single, oom_src });
    }
}
