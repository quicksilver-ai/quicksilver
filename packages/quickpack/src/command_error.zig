// SPDX-License-Identifier: Apache-2.0
//! Single owner of what `qpk` says when a command fails. `main` gives it every error, so none reaches
//! the user as a bare name. A name without a row does not compile: `report` checks the error set of
//! `main`. A line at the place of the failure still gives the details, such as the package or the file.
//! No row can say that its error was printed there already, because the same name also comes from
//! places that print nothing.

const std = @import("std");
const cli_args = @import("cli_args.zig");
const command_text = @import("command_text.zig");
const process_scope = @import("process_scope.zig");

const Row = struct {
    names: []const []const u8,
    what: []const u8,
    /// Commands that help. They repeat the scope and the carried options of the failed command (#2090).
    next: []const command_text.Command = &.{},
    /// `next` takes the source of the packages, not their ready-built archives.
    from_source: bool = false,
    /// For an error with one certain answer: these words, then `next`, whatever the lines above say.
    lead: []const u8 = "",
    tip: []const u8 = "",
    exit_code: u8 = 1,
};

const rows = [_]Row{
    // The command line.
    .{
        .names = &.{"InvalidArgs"},
        .what = "the command cannot be used in this way",
        .next = &.{.{ .id = .help }},
    },
    .{
        .names = &.{"InvalidSpec"},
        .what = "this is not an address of a package that qpk knows",
        .tip = "write for example `github:<owner>/<repo>@<version>` or `path:<folder>`",
    },
    .{
        .names = &.{ "InvalidLoginFile", "LoginFileReadableByOthers" },
        .what = "the file with the logins for downloads cannot be used",
        .tip = "each line of ~/.config/qpk/logins is `<host> <user> <password>`, and only you may read the file (`chmod 600`)",
    },
    .{
        .names = &.{"AddressHoldsLogin"},
        .what = "an address holds a login: a user name, a password or a token",
        .tip = "write the address without it; for git, use ssh or a credential helper of git; for a direct download, " ++
            "use ~/.config/qpk/logins. If others could see the address, make a new password or token",
    },
    .{
        .names = &.{"InvalidName"},
        .what = "a name is not allowed",
        .tip = "use letters, digits, `-`, `_` and `.`",
    },
    .{
        .names = &.{ "UnknownDependency", "NotFound", "FileNotFound" },
        .what = "a package or a file was not found",
        .next = &.{.{ .id = .list }},
        .tip = "it shows the installed packages; check the name or the path",
    },
    .{
        .names = &.{"AmbiguousDependency"},
        .what = "more than one installed package has this name",
        .next = &.{.{ .id = .path, .args = &.{ "<name>", "--from", "<parent>" } }},
    },
    .{
        .names = &.{"UnknownTemplate"},
        .what = "there is no such template",
        .next = &.{.{ .id = .help }},
    },
    .{
        .names = &.{"AlreadyExists"},
        .what = "something with this name is there already",
        .tip = "choose another name, or move the old one away",
    },
    .{
        .names = &.{"ScopeAlreadySet"},
        .what = "qpk cannot work on a project and on your own packages at once; this is an error in qpk",
        .tip = "please report it",
    },

    // Files and the system.
    .{
        .names = &.{
            "AntivirusInterference",  "Canceled",      "DeviceBusy",      "EndOfStream",     "FileBusy",
            "FileLocksUnsupported",   "FileSystem",    "InputOutput",     "Io",              "IoFailed",
            "LinkQuotaExceeded",      "LockViolation", "NetworkNotFound", "NoDevice",        "NotOpenForWriting",
            "PathAlreadyExists",      "PipeBusy",      "ReadFailed",      "Streaming",       "SystemFdQuotaExceeded",
            "ProcessFdQuotaExceeded", "Unexpected",    "WouldBlock",      "SystemResources",
        },
        .what = "a file or a folder could not be read or written",
        .tip = "check the disk and the permissions, then run the command again",
    },
    .{
        .names = &.{ "BrokenPipe", "WriteFailed" },
        .what = "the output could not be written",
        .tip = "check the program or the file that takes it",
    },
    .{
        // A change builds the new files first, so that a failure changes nothing.
        .names = &.{ "DiskQuota", "NoSpace", "NoSpaceLeft" },
        .what = "no space left on the disk, and every change, also a removal, needs some first",
        .lead = "to free space, run: ",
        .next = &.{ .{ .id = .gc }, .{ .id = .store_gc } },
    },
    .{
        .names = &.{ "AccessDenied", "PermissionDenied" },
        .what = "you may not read or write a file that qpk needs",
        .tip = "check who owns the folder and its permissions",
    },
    .{
        .names = &.{ "ReadOnlyFileSystem", "ReadOnlyFs", "ReadOnlyStore" },
        .what = "the folder is on a disk that cannot be written",
        .tip = "use another folder, or make the disk writable",
    },
    .{
        .names = &.{"OutOfMemory"},
        .what = "there is not enough memory",
        .tip = "close other programs, then run the command again",
    },
    .{
        .names = &.{ "InvalidPath", "IsDir", "IsSymlink", "NotDir", "NotRegular", "PathEscape", "SymLinkLoop" },
        .what = "a path does not lead to a plain file or folder in the right place; qpk refuses links, and paths that leave their folder",
        .tip = "put the real file or folder there",
    },
    .{
        .names = &.{"GitMetadataPath"},
        .what = "a path leads into the `.git` data of a repository, which qpk never uses as a package",
        .tip = "choose another folder",
    },
    .{
        .names = &.{ "BadPathName", "NameTooLong", "PathTooLong" },
        .what = "a path is too long, or has characters that this system does not allow",
        .tip = "use a shorter path",
    },
    .{
        .names = &.{ "ArchiveTooLarge", "FileSizeLimit", "FileTooBig", "LockTooLarge", "OutputTooLarge", "StreamTooLong", "TooLarge" },
        .what = "a file, an archive or an answer is larger than qpk or this system allows",
        .tip = "for an archive that you trust, set `limits:` for its package in quickpack.yaml",
    },
    .{
        .names = &.{"Changed"},
        .what = "a file changed while qpk read it",
        .tip = "run the command again when nothing else writes there",
    },
    .{
        .names = &.{ "HomeNotSet", "InvalidHome" },
        .what = "qpk cannot tell where its own folder is",
        .tip = "set HOME, or QUICKPACK_HOME, to an absolute path",
    },

    // quickpack.yaml and other text files.
    .{
        .names = &.{"ManifestNotFound"},
        .what = "there is no quickpack.yaml here",
        .tip = "go to the main folder of your project, or start a new one there",
    },
    .{
        .names = &.{
            "DuplicateKey",       "EmptyDocument",      "ForbiddenCharacter",    "IntegerOverflow",
            "InvalidEscape",      "InvalidIndentation", "InvalidManifest",       "InvalidUtf8",
            "InvalidValue",       "InvalidYaml",        "MaxBytesExceeded",      "MaxDepthExceeded",
            "MissingKey",         "MultipleDocuments",  "TabForbidden",          "TabInIndentation",
            "TypeMismatch",       "UnexpectedNull",     "UnknownKey",            "UnknownRootKey",
            "UnterminatedString", "EmptyValue",         "UnrepresentableScalar",
        },
        .what = "quickpack.yaml, or another file that qpk reads, is not valid",
        .tip = "correct the file, then run the command again",
    },
    .{
        .names = &.{
            "ConflictingRevision", "DependencyTargetUnsupported", "DuplicateEndpoint",
            "InvalidAdapter",      "InvalidEndpoint",             "InvalidEntrypoint",
            "InvalidKind",         "InvalidLicensePolicy",        "InvalidLimits",
            "InvalidPatch",        "InvalidSha256",               "InvalidSource",
            "InvalidSubdir",       "InvalidVersion",              "InvalidRange",
            "MissingSourceField",  "ReservedEnvKey",              "ReservedOutputKey",
        },
        .what = "a value is missing or not allowed, in quickpack.yaml or in the command",
        .tip = "correct it; docs/QUICKPACK-AUTHORING.md has the rules for quickpack.yaml",
    },
    .{
        .names = &.{"UnsupportedBackendRdna"},
        .what = "this version of qpk does not support this AMD backend",
        .tip = "take another backend",
    },
    .{
        .names = &.{"InvalidTransitiveManifest"},
        .what = "a package that another package needs has a quickpack.yaml that is not valid",
        .tip = "use another version of the package that needs it, or tell its author",
    },
    .{
        .names = &.{ "ManifestChangedMeanwhile", "ManifestNotEditable", "ManifestNotReadBack" },
        .what = "qpk could not change quickpack.yaml safely, so it did not",
        .tip = "make the change in the file by hand, then run the command again",
    },

    // quickpack.lock.
    .{
        .names = &.{"LockfileNotFound"},
        .what = "there is no quickpack.lock",
        .next = &.{.{ .id = .lock }},
    },
    .{
        .names = &.{ "LegacyDigest", "LegacyLockfile", "LockFromEarlierQpk" },
        .what = "an older qpk wrote quickpack.lock",
        .next = &.{ .{ .id = .lock }, .{ .id = .install } },
    },
    .{
        .names = &.{ "InvalidLockfile", "LockfileIsDirectory", "LockfileMalformed", "LockfileUnreadable", "UnpinnedLockEntry" },
        .what = "quickpack.lock cannot be used",
        .tip = "take it back from version control, or move it away and lock again",
    },
    .{
        // The lock on the disk is good, and to lock again gives the same one.
        .names = &.{"LockNotReadBack"},
        .what = "qpk made a quickpack.lock that it cannot read itself, so it did not write it",
        .tip = "report it as an error in qpk; if a package is named above, another version of it may work until then",
    },
    .{
        .names = &.{"UnsupportedDigestAlgorithm"},
        .what = "a digest has a form that this qpk does not know",
        .tip = "a newer qpk may have written it; update qpk",
    },
    .{
        .names = &.{ "ResolutionDrift", "UnboundEdge" },
        .what = "quickpack.yaml and quickpack.lock do not agree",
        .next = &.{ .{ .id = .lock }, .{ .id = .install } },
    },
    .{
        .names = &.{"LockedCommitMismatch"},
        .what = "quickpack.lock names a commit that its package does not have under that tag or with those files",
        .tip = "somebody changed the lock by hand, or a merge mixed two locks",
    },
    .{
        .names = &.{"NoSectionForBackend"},
        .what = "quickpack.lock does not cover this kind of computer",
        .next = &.{ .{ .id = .lock }, .{ .id = .install } },
    },
    .{
        .names = &.{"LockFlagConflict"},
        .what = "the options of this command do not agree with quickpack.lock",
        .tip = "leave them out, or lock again with them",
    },

    // The installed files.
    .{
        .names = &.{"NotInstalled"},
        .what = "the package is not installed",
        .next = &.{.{ .id = .install }},
    },
    .{
        .names = &.{"InstallDependencyFirst"},
        .what = "the package must be installed first",
        .next = &.{.{ .id = .install }},
    },
    .{
        .names = &.{"HashMismatch"},
        .what = "files are not the ones that were expected: they changed, are damaged, or some are missing",
        .next = &.{ .{ .id = .clean }, .{ .id = .install, .args = &.{"--frozen"} } },
        .tip = "for a download or a patch file, correct the file or its SHA-256 instead",
    },
    .{
        .names = &.{ "InvalidReceipt", "ModifiedInstallation" },
        .what = "the installed files are not as qpk left them",
        .next = &.{ .{ .id = .clean }, .{ .id = .install } },
    },
    .{
        .names = &.{"StoreCorrupted"},
        .what = "the shared store of qpk has a damaged package",
        .next = &.{.{ .id = .install }},
        .tip = "it gets the package again",
    },
    .{
        .names = &.{"StoreMiss"},
        .what = "a package is not on this computer, and `--offline` does not load it",
        .next = &.{.{ .id = .install }},
    },
    .{
        .names = &.{"NoPreviousInstallation"},
        .what = "there is no earlier installation to go back to",
    },
    .{
        .names = &.{ "PreviousDamaged", "PreviousTooOld" },
        .what = "the earlier installation cannot be used any more",
        .next = &.{.{ .id = .install }},
        .tip = "but first put the earlier quickpack.yaml and quickpack.lock back, for example with git",
    },
    .{
        .names = &.{"RecoveryRequired"},
        .what = "an earlier command was interrupted",
        .next = &.{.{ .id = .recover }},
    },
    .{
        .names = &.{ "InvalidJournal", "InvalidSlot", "PublishFailed", "PublishNotCommitted", "StagingFailed", "SwapFailed", "SyncFailed" },
        .what = "the change of the installed files did not finish",
        .next = &.{.{ .id = .recover }},
        .tip = "then run the command again",
    },
    .{
        .names = &.{"QpkHomeInProject"},
        .what = "the folder holds the own files of qpk, so qpk does not replace or remove it",
        .tip = "go to the folder of your project",
    },
    .{
        .names = &.{ "BinTargetNotExecutable", "BinTargetNotFound", "BinTargetNotRegular", "InvalidBinEntry" },
        .what = "a package names a command in `bin:` that it does not have, or that cannot run",
        .tip = "use another version of the package, or tell its author",
    },
    .{
        .names = &.{"ForeignCommandExists"},
        .what = "a command with this name is there already, and does not belong to qpk",
        .tip = "remove or rename it",
    },

    // Finding and fetching packages.
    .{
        .names = &.{"DependencyVersionConflict"},
        .what = "packages do not agree on the version of a package that they share, and all must agree on one",
        .tip = "change or remove one of those that ask for it; one more pin in quickpack.yaml does not overrule the others",
    },
    .{
        .names = &.{"SubdirNotFound"},
        .what = "the source of a package does not have the folder or the file that is asked for",
        .tip = "check its spelling, with upper and lower case, and that this version has it",
    },
    .{
        .names = &.{"DuplicateDependency"},
        .what = "two packages want the same name",
        .tip = "rename or remove one of them",
    },
    .{
        .names = &.{"RegistryNameTaken"},
        .what = "the registry gives this name to another package",
        .tip = "give the full address of the package that you want",
    },
    .{
        .names = &.{"VersionResolutionFailed"},
        .what = "no version of the package fits",
        .tip = "check the version that you ask for, and the tags of the repository",
    },
    .{
        .names = &.{"RefMoved"},
        .what = "a tag or a branch does not name the locked commit any more",
        .next = &.{.{ .id = .update, .args = &.{"<name>"} }},
        .tip = "but only if you trust the change",
    },
    .{
        .names = &.{ "RevNotCommit", "ShortCommitSha", "UnpinnedDependency" },
        .what = "a package is not fixed to one exact commit or digest",
        .tip = "give the full commit, or the SHA-256 of the file, in quickpack.yaml",
    },
    .{
        .names = &.{ "CommandFailed", "Exited", "Signaled" },
        .what = "a program that qpk started did not succeed",
        .tip = "correct what it reports, then run the command again",
    },
    .{
        .names = &.{"ToolNotFound"},
        .what = "a program that qpk needs is not installed, or not in PATH",
        .tip = "install it, for example git, curl or tar",
    },
    .{
        .names = &.{ "Stalled", "TimedOut" },
        .what = "a program or the network did not answer in time",
        .tip = "check the network, then run the command again",
    },
    .{
        .names = &.{"WantsTerminal"},
        .what = "a program asked for a password or another answer, which qpk does not allow",
        .tip = "sign in first, for example with an SSH key or a token",
    },
    .{
        .names = &.{"InsecureUrl"},
        .what = "qpk does not load from an address without encryption",
        .tip = "use an `https://` address",
    },
    .{
        .names = &.{"InvalidSecret"},
        .what = "a token in the environment has characters that a token cannot have",
        .tip = "set GH_TOKEN, GITHUB_TOKEN or HF_TOKEN again",
    },
    .{
        .names = &.{"UnsupportedArchive"},
        .what = "the archive has a form that qpk cannot unpack",
        .tip = "use .tar.gz, .tar.xz, .tar.bz2, .tar or .zip",
    },
    .{
        .names = &.{ "AmbiguousPrebuiltAsset", "UnsupportedBackendLibrary" },
        .what = "the ready-built files of the package cannot be used",
        .next = &.{.{ .id = .lock }},
        .from_source = true,
        .tip = "it takes the source instead",
    },

    // Trust, scans and builds.
    .{
        .names = &.{"SecurityScanFailed"},
        .what = "a package was refused, because it has files that it must not have",
        .tip = "read them before you install or publish it",
    },
    .{
        .names = &.{"NotStandalonePackage"},
        .what = "the package needs files outside its own folder, so it cannot be installed alone",
        .tip = "use another version, or tell its author",
    },
    .{
        .names = &.{"BuildApprovalRequired"},
        .what = "a package wants to run a build command that you have not approved",
        .next = &.{.{ .id = .approve }},
        .tip = "but read the commands first",
    },
    .{
        .names = &.{"InvalidReleaseSignature"},
        .what = "the signature of a release could not be checked, or is wrong",
        .next = &.{.{ .id = .trust_list }},
        .tip = "it shows the publishers that you trust; if it fails, correct the file that it names",
    },
    .{
        .names = &.{"UnsignedPublisherSource"},
        .what = "the publisher signs its releases, but this version has no signed release",
        .tip = "take a version that has one",
    },
    .{
        .names = &.{ "ZigToolchainMissing", "ZigVersionMismatch" },
        .what = "the package needs another Zig to build than the one in PATH",
        .tip = "install the version that a line above names",
    },
    .{
        .names = &.{"XcodeMissing"},
        .what = "a package must be built, but its Xcode is not there",
        .tip = "install Xcode or the Command Line Tools, or set DEVELOPER_DIR",
    },
    .{
        .names = &.{ "InvalidPatchFormat", "InvalidPatchPath", "PatchContextMismatch", "PatchFailed", "PatchSecurityScanFailed", "PatchTargetEscape", "UnknownPatch" },
        .what = "a patch cannot be used on this version of the package",
        .next = &.{.{ .id = .patch_list, .args = &.{"<name>"} }},
        .tip = "it shows the patches; correct or remove the one that fails",
    },

    // The target and its recipes.
    .{
        .names = &.{"UnknownTargetTriple"},
        .what = "the system or the processor of the device is not known",
        .tip = "declare them with `quickdevice declare`",
        .exit_code = 2,
    },
    .{
        .names = &.{ "BackendChoiceNeeded", "NoUsableBackend", "UnsupportedEndpoint", "UnsupportedTargetOs" },
        .what = "no single backend fits this computer and this package",
        .tip = "choose one with `--endpoint <backend>`",
    },
    .{
        .names = &.{ "DeviceProfileNotFound", "UnknownDeviceId" },
        .what = "there is no profile for this device",
        .tip = "check the name after `--device` or in QPK_DEVICE",
    },
    .{
        .names = &.{
            "InconsistentProfile",     "InvalidDeviceProfile",             "OverlayCapacityElevation",
            "OverlayPageSizeMismatch", "ProjectOverlayNotCompleteProfile", "UntrustedOverlayElevation",
        },
        .what = "a device profile is not valid, or claims more than the device has",
        .tip = "correct or remove the profile file",
    },
    .{
        .names = &.{
            "AmbiguousOffChain",      "ChildViolatesParent",  "DuplicateConstraint",     "DuplicateEntry",
            "EmptyEntryName",         "EmptyTarget",          "ExtendsRequiresPath",     "FallbackCycle",
            "FolderEndpointMismatch", "InvalidCount",         "InvalidEnumValue",        "InvalidVariantExtends",
            "MissingFallback",        "MissingRecipeSchema",  "MissingRecipeSection",    "MissingTarget",
            "MissingTargetSection",   "RangeNotAllowed",      "UnexpectedRecipeName",    "UnknownPredicateKey",
            "UnknownRecipeKey",       "UnsupportedPredicate", "UnsupportedRecipeSchema", "WildcardNotAllowed",
        },
        .what = "a recipe is not valid",
        .tip = "correct the file in `recipes/`",
    },

    // Keys, publishers and the registry.
    .{
        .names = &.{ "InvalidSshKey", "KeyFileReadableByOthers" },
        .what = "the key cannot be used",
        .tip = "it must be an OpenSSH key that only you can read (`chmod 600 <file>`)",
    },
    .{
        .names = &.{ "SshKeygenFailed", "SshKeygenNotFound" },
        .what = "`ssh-keygen` is not installed, or did not succeed",
        .tip = "install OpenSSH 8.2 or newer",
    },
    .{
        .names = &.{"InvalidAllowedSigners"},
        .what = "the file with the publishers that you trust is not valid",
        .tip = "correct it, or remove it and add the publishers again",
    },
    .{
        .names = &.{"AllowedSignersFull"},
        .what = "the file with the publishers that you trust has no room for another key",
        .next = &.{.{ .id = .trust_list }},
        .tip = "then remove a publisher that you do not need",
    },
    .{
        .names = &.{"InvalidRevokedKeys"},
        .what = "the file with the keys that you revoked is not valid",
        .tip = "correct the line that is named above",
    },
    .{
        .names = &.{"RevokedKeysFull"},
        .what = "the file with the keys that you revoked has no room for another key",
        .tip = "remove notes that you do not need from `revoked_keys`, beside `allowed_signers`",
    },
    .{
        .names = &.{ "RevokedKey", "KeyNotAllowed" },
        .what = "a release is signed with a key that is not allowed here",
        .next = &.{.{ .id = .trust_list }},
    },
    .{
        .names = &.{ "InvalidPublisherName", "InvalidTrustOverride", "OfficialPublisherReserved", "TrustedKeyNotFound" },
        .what = "this publisher or key cannot be used here",
        .next = &.{.{ .id = .trust_list }},
    },
    .{
        .names = &.{ "InvalidKeyName", "KeyExists", "KeyNotFound" },
        .what = "there is no key with this name, or the name cannot be used",
        .next = &.{.{ .id = .key_list }},
    },
    .{
        .names = &.{"InvalidRegistryUrl"},
        .what = "the address of the registry is not valid",
        .tip = "correct or unset QPK_REGISTRY_URL",
    },
    .{
        .names = &.{ "MalformedResponse", "RegistryRedirect", "RegistryUnreachable" },
        .what = "the registry gave no answer that qpk can use",
        .tip = "check the network, then run the command again",
    },
    .{
        .names = &.{"RegistryRefused"},
        .what = "the registry refused the change",
        .tip = "correct what it reports",
    },
    .{
        .names = &.{"UnexpectedChallenge"},
        .what = "the registry asked for a signature on another text than this change, so qpk did not sign",
        .tip = "check the clock of this computer, then run the command again",
    },
    .{
        .names = &.{ "InvalidOrgName", "InvalidRepoName", "MemberNotFound", "OrgNotFound" },
        .what = "the registry does not have this organization, repository or member, or the name is not allowed",
        .next = &.{.{ .id = .registry_orgs }},
    },
    .{
        .names = &.{ "InvalidConfigFile", "InvalidConfigValue", "UnknownConfigKey" },
        .what = "a setting of qpk is not valid",
        .next = &.{.{ .id = .config_list }},
        .tip = "if that fails too, correct the config file",
    },

    // The lock, and what was installed from it.
    .{
        .names = &.{"LockRequired"},
        .what = "qpk does not have the lock of the project; this is an error in qpk",
        .tip = "please report it",
    },
    .{
        .names = &.{ "EmptyLockfile", "FrozenResolutionMismatch", "IncompleteLockfile", "IncompleteResolution", "MissingLock", "PatchDrift" },
        .what = "quickpack.lock does not cover all that quickpack.yaml asks for",
        .next = &.{ .{ .id = .lock }, .{ .id = .install } },
    },
    .{
        .names = &.{"UnconfirmedLockEntries"},
        .what = "quickpack.lock has entries that nothing confirms, and this command does not compare them",
        .next = &.{.{ .id = .install }},
    },
    .{
        .names = &.{ "PackageNotInstalled", "StoreMismatch" },
        .what = "the installed packages are not those of quickpack.lock",
        .next = &.{.{ .id = .install }},
    },
    .{
        .names = &.{"NotBuilt"},
        .what = "a package is not built, or was built with another command",
        .next = &.{.{ .id = .install }},
    },
    .{
        .names = &.{"PinnedFilesOfAnotherVersion"},
        .what = "quickpack.yaml has checksums that belong to another version",
        .tip = "change the version and the checksums there by hand",
    },
    .{
        .names = &.{"InvalidHistory"},
        .what = "the record of earlier installations is damaged",
        .next = &.{.{ .id = .install }},
        .tip = "it repairs the record",
    },
    .{
        .names = &.{"RuntimeLibraryConflict"},
        .what = "two packages have a library with the same file name",
        .tip = "remove one of them",
    },
    .{
        .names = &.{"NotAProject"},
        .what = "this folder is not a project",
        .tip = "go to the folder that has quickpack.yaml",
    },
    .{
        .names = &.{"MissingHome"},
        .what = "HOME is not set, so qpk does not know where to put the skills",
        .tip = "set HOME, or add `--local`",
    },
    .{
        .names = &.{ "ConflictingSelection", "UnknownSkill" },
        .what = "this choice of skills is not possible",
        .next = &.{.{ .id = .skill_list }},
    },

    // Builds and scripts.
    .{
        .names = &.{"InvalidPermit"},
        .what = "the record that you approved a build is damaged",
        .next = &.{.{ .id = .approve }},
    },
    .{
        .names = &.{"NoMatchingBuild"},
        .what = "no package has a build command that needs this approval",
        .tip = "check the name, `--endpoint` and `--device`",
    },
    .{
        .names = &.{"NoBuildDefined"},
        .what = "the project has no build command",
        .tip = "set `build:` in quickpack.yaml, under `scripts:` or under `entrypoints:` for one backend, or add a build.zig",
    },
    .{
        .names = &.{"ScriptNotFound"},
        .what = "quickpack.yaml has no script with this name",
        .tip = "check `scripts:` there",
    },

    // Reading a library or a header.
    .{
        .names = &.{ "IncludeDepthExceeded", "InspectTargetMissing", "InvalidHeaderPath", "TooManyHeaders" },
        .what = "there is no library or header that qpk can read there",
        .tip = "check the path, or build the package first",
    },
    .{
        .names = &.{
            "DisallowedDynamicLibPath", "DisallowedRpath",   "InvalidBinary",   "InvalidBinaryHeader", "MinOsExceeded",
            "MissingCodeSignature",     "UnsupportedBinary", "WrongBinaryRole", "WrongOsOrArch",
        },
        .what = "a library or a program is damaged, or not made for the system that it is declared for",
        .tip = "build it again for that system",
    },

    // Licenses and releases.
    .{
        .names = &.{"LicenseCheckFailed"},
        .what = "the license of a package is missing or not allowed",
        .next = &.{.{ .id = .licenses }},
    },
    .{
        .names = &.{"UnreadableRootLicense"},
        .what = "a license file or the file that names the license cannot be read",
        .tip = "it must be a plain file that you can read",
    },
    .{
        .names = &.{"LicenseAccountingMismatch"},
        .what = "qpk did not check every file for its license; this is an error in qpk",
        .tip = "please report it",
    },
    .{
        .names = &.{"NotInGitRepo"},
        .what = "this folder is not in a git repository",
        .tip = "go to the top folder of the repository",
    },
    .{
        .names = &.{"NotPublishable"},
        .what = "there is no package here that can be published",
        .tip = "it needs a quickpack.yaml with a name, a version and a license",
    },
    .{
        .names = &.{"NotStandalone"},
        .what = "the package needs files outside its own folder, so nobody could install it alone",
        .tip = "move them into the folder, or declare the package that has them",
    },
    .{
        .names = &.{"DependencyNotReady"},
        .what = "the package needs another one of its repository that nobody could install as it is",
        .tip = "correct its version, the range or `publish:`, or publish that one first",
    },
    .{
        .names = &.{"PublisherKeyMissing"},
        .what = "the package needs one of another publisher, and does not say which key signs it",
        .tip = "add `publisher_key:` to the entry of that dependency",
    },
    .{
        .names = &.{"ConfirmationRequired"},
        .what = "the command needs your answer, and there is no terminal",
        .tip = "add `--yes`",
    },
    .{
        .names = &.{"DirtyWorktree"},
        .what = "the repository has changes that are not committed",
        .tip = "commit them, or take them back",
    },
    .{
        .names = &.{"NotOnDefaultBranch"},
        .what = "the commit is not the newest one of the default branch",
        .tip = "switch to that branch, then pull or push",
    },
    .{
        .names = &.{"RemoteQueryFailed"},
        .what = "git could not read the remote",
        .tip = "check the network, the name of the remote and your access to it, then run the command again",
    },
    .{
        .names = &.{"GhNotAvailable"},
        .what = "`gh` or `git` is not installed, or does not start",
        .tip = "install both, and sign in with `gh auth login`",
    },
    .{
        .names = &.{ "ReleaseAlreadyPublished", "ReleaseAssetMismatch", "ReleaseTagMismatch" },
        .what = "the repository has another release for this version",
        .tip = "raise the version in quickpack.yaml, or remove the unfinished release",
    },
    .{
        // Only `qpk publish` returns these two.
        .names = &.{"TagMoved"},
        .what = "the tag of this version is there already, at another commit than the one to publish",
        .tip = "raise the version in quickpack.yaml; move the tag only if nobody has used it yet",
    },
    .{
        .names = &.{"UnsignedTag"},
        .what = "the tag of this version has no signature, or GitHub does not accept it",
        .tip = "let git sign tags with a key that your GitHub account has as a signing key, remove the old tag " ++
            "(`git tag -d <tag>`, and `git push <remote> :refs/tags/<tag>` if it is there too), then publish again",
    },
    .{
        .names = &.{ "InvalidAsset", "InvalidChecksums" },
        .what = "a file of the release, or its SHA256SUMS, is not valid",
        .tip = "make the files again",
    },
    .{
        .names = &.{ "ArchiveDigestMismatch", "InvalidReleaseMetadata", "ReleasePageLimitExceeded" },
        .what = "a release is incomplete, or its files are not the expected ones",
        .tip = "use another version, or tell its author",
    },
    .{
        .names = &.{"InvalidVisibleDevice"},
        .what = "a GPU visibility variable selects a device that cannot be resolved on this machine",
        .tip = "unset the variable or use an index the message lists",
    },
};

fn findRow(name: []const u8) ?*const Row {
    for (&rows) |*row| {
        for (row.names) |known| if (std.mem.eql(u8, known, name)) return row;
    }
    return null;
}

/// The names of `Set` that have no row.
fn missingNames(comptime Set: type) []const u8 {
    comptime {
        @setEvalBranchQuota(10_000_000);
        const names = @typeInfo(Set).error_set.error_names orelse
            return " anyerror (a function hides its names; give it an error set)";
        var missing: []const u8 = "";
        for (names) |name| {
            if (findRow(name) == null) missing = missing ++ " " ++ name;
        }
        return missing;
    }
}

fn write(w: *std.Io.Writer, command: ?cli_args.CommandId, name: []const u8, row: *const Row) std.Io.Writer.Error!void {
    // The name of the failed command, without its options.
    if (command) |id| {
        const scope = process_scope.get() orelse .project;
        try w.print("{f}: ", .{command_text.text(scope, &.{.{ .id = id }}).bare()});
    } else try w.writeAll("qpk: ");
    try w.writeAll(row.what);
    const invocation = process_scope.invocation();
    const next = (if (row.from_source) invocation.with(.from_source) else invocation).textOf(row.next);
    if (row.lead.len > 0) {
        try w.print("; {s}{f}", .{ row.lead, next.bare() });
    } else if (row.next.len > 0 or row.tip.len > 0) {
        // The place of the failure knows more, so its advice comes first.
        try w.writeAll("\n  If no line above says what to do: ");
        if (row.next.len > 0) try w.print("run {f}", .{next});
        if (row.next.len > 0 and row.tip.len > 0) try w.writeAll("; ");
        try w.writeAll(row.tip);
    }
    try w.print("\nerror: {s}\n", .{name});
}

const Message = struct {
    command: ?cli_args.CommandId,
    name: []const u8,
    row: *const Row,

    pub fn format(self: Message, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try write(w, self.command, self.name, self.row);
    }
};

/// Says why the command failed and what helps, and returns the exit code. `command` is null while it is
/// not known. The last line stays `error: <Name>`, for people who search for the name.
pub fn report(command: ?cli_args.CommandId, err: anytype) u8 {
    const missing = comptime missingNames(@TypeOf(err));
    if (missing.len > 0) @compileError("command_error.zig has no row for:" ++ missing);
    const name = @errorName(err);
    const row = findRow(name).?;
    std.debug.print("{f}", .{Message{ .command = command, .name = name, .row = row }});
    return row.exit_code;
}

test "command_error: a name without a row is found, and so is a hidden error set" {
    try std.testing.expectEqualStrings(" BrandNew", comptime missingNames(error{ InvalidArgs, BrandNew }));
    try std.testing.expect((comptime missingNames(anyerror)).len > 0);
    try std.testing.expectEqualStrings("", comptime missingNames(@import("fetcher.zig").FetchError));
}

test "command_error: each name has one row, and each row says what helps" {
    for (&rows, 0..) |*row, i| {
        try std.testing.expect(row.what.len > 0);
        for (row.names, 0..) |name, k| {
            errdefer std.debug.print("{s}\n", .{name});
            // After a first installation there is nothing that helps.
            const helps = row.next.len > 0 or row.tip.len > 0;
            try std.testing.expect(helps or std.mem.eql(u8, name, "NoPreviousInstallation"));
            for (row.names[k + 1 ..]) |other| try std.testing.expect(!std.mem.eql(u8, name, other));
            for (rows[i + 1 ..]) |*later| {
                for (later.names) |other| try std.testing.expect(!std.mem.eql(u8, name, other));
            }
        }
    }
}

test "command_error: the message names the command, the reason and the error" {
    try std.testing.expectFmt(
        "qpk rollback: there is no earlier installation to go back to\nerror: NoPreviousInstallation\n",
        "{f}",
        .{Message{ .command = .rollback, .name = "NoPreviousInstallation", .row = findRow("NoPreviousInstallation").? }},
    );
    try std.testing.expectFmt(
        "qpk: the command cannot be used in this way\n  If no line above says what to do: run `qpk help`\nerror: InvalidArgs\n",
        "{f}",
        .{Message{ .command = null, .name = "InvalidArgs", .row = findRow("InvalidArgs").? }},
    );
    // The advice does not touch the good lock on the disk, and does not ask to lock again (#2362).
    try std.testing.expectFmt(
        "qpk lock: qpk made a quickpack.lock that it cannot read itself, so it did not write it\n" ++
            "  If no line above says what to do: report it as an error in qpk; if a package is named above, another version of it may work until then\n" ++
            "error: LockNotReadBack\n",
        "{f}",
        .{Message{ .command = .lock, .name = "LockNotReadBack", .row = findRow("LockNotReadBack").? }},
    );
    try std.testing.expectEqual(@as(u8, 2), findRow("UnknownTargetTriple").?.exit_code);
}
