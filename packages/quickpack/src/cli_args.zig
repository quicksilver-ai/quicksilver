//! Single owner of `qpk` command-line parsing, subcommand specs, and generated usage.
//!
//! Every `qpk` subcommand is declared once in `COMMANDS`. `main()` parses raw argv through
//! `parseCommand()` before dispatching to any handler. Handlers receive only `*const Parsed`
//! and never inspect raw argv directly.

const std = @import("std");

pub const ParseError = error{
    InvalidArgs,
    OutOfMemory,
};

pub const ValueKind = enum {
    /// Boolean switch; takes no value (`--flag=x` is refused).
    none,
    /// Requires a value as `--flag value` or `--flag=value`.
    /// A value starting with `-` must use `--flag=-value`.
    required,
    /// Bare `--flag` means enabled with default value (`null`).
    /// An explicit value is accepted ONLY as `--flag=value` (D5); space form is refused with a hint.
    optional_eq_only,
};

pub const Flag = struct {
    name: []const u8,
    short: ?[]const u8 = null,
    value: ValueKind = .none,
    value_hint: []const u8 = "",
    repeatable: bool = false,
    /// A `qpk` command that a message prints repeats this option of the running command, if it takes the
    /// option with `carry` too (#2090). False for an option that a printed command changes on purpose.
    carry: bool = false,
};

pub const Positionals = struct {
    names: []const []const u8 = &.{},
    min: usize = 0,
    /// `null` means unbounded.
    max: ?usize = 0,
};

pub const Passthrough = enum {
    /// `--` is refused.
    none,
    /// `qpk run [qpk flags] <script> [args]` and shorthand `qpk <script> [args]`.
    /// After `<script>`, tokens pass through to the script, except qpk run-flag names
    /// before `--` are refused with a hint (Invariant 5 / D2).
    after_script,
    /// `--` ends flag parsing; remaining tokens become positionals (e.g. `qpk scan -- -path`).
    double_dash_positionals,
    /// `--` ends flag parsing; remaining tokens go to `parsed.passthrough` (e.g. `qpk build -- -Dfoo`).
    after_double_dash,
};

pub const CommandId = enum {
    help,
    version,
    tree,
    why,
    path,
    patch_group,
    patch_edit,
    patch_add,
    patch_list,
    patch_remove,
    init,
    add,
    remove,
    uninstall,
    approve,
    lock,
    install,
    build,
    update,
    adapt,
    resolve,
    inspect,
    verify,
    scan,
    licenses,
    notices,
    citations,
    publish,
    skill_group,
    skill_list,
    skill_print,
    skill_install,
    list,
    run,
    rollback,
    recover,
    gc,
    clean,
    store_group,
    store_gc,
    store_path,
    config_group,
    config_get,
    config_set,
    config_unset,
    config_list,
    trust_group,
    trust_add,
    trust_list,
    trust_remove,
    trust_revoke,
    key_group,
    key_generate,
    key_select,
    key_list,
    key_show,
    key_export,
    registry_group,
    registry_orgs,
    registry_show,
    registry_history,
    registry_register,
    registry_add,
    registry_remove,
    registry_invite,
    registry_revoke,
    registry_promote,
    registry_demote,
    registry_transfer,
    registry_rotate,
    registry_alias,
    registry_describe,
    registry_delete,
    script_shorthand,
};

pub const Spec = struct {
    id: CommandId,
    name: []const u8,
    aliases: []const []const u8 = &.{},
    flags: []const Flag = &.{},
    conflicts: []const [2][]const u8 = &.{},
    positionals: Positionals = .{},
    passthrough: Passthrough = .none,
    summary: []const u8,
    extra_help: []const u8 = "",
    sub: []const Spec = &.{},
    /// When `sub` is non-empty and 0 tokens follow, dispatch to this child spec by name.
    default_sub: ?[]const u8 = null,
    /// When `sub` is non-empty and `tokens[0]` does not match a child, parse against this spec.
    sub_is_optional: bool = false,
    /// Whether to include this spec in the global usage listing.
    show_in_global_help: bool = true,

    /// `qpk config set` and `qpk skill install` have a `--global` too. It is another one, without `-g`.
    pub fn takesGlobal(self: *const Spec) bool {
        for (self.flags) |flag| {
            const short = flag.short orelse continue;
            if (std.mem.eql(u8, flag.name, "--global") and std.mem.eql(u8, short, "-g")) return true;
        }
        return false;
    }
};

/// Shared `--endpoint` / `--device` flags declared once and reused across commands.
/// The target: one unit, so a command that takes one of them takes both.
pub const TARGET_FLAGS = [_]Flag{
    .{ .name = "--endpoint", .value = .required, .value_hint = "<ep>", .carry = true },
    .{ .name = "--device", .value = .required, .value_hint = "<dev>", .carry = true },
};

pub const GLOBAL_FLAGS = [_]Flag{
    .{ .name = "--global", .short = "-g", .value = .none },
};

const TARGET_AND_GLOBAL_FLAGS = TARGET_FLAGS ++ GLOBAL_FLAGS;

const FROM_SOURCE_FLAG: Flag = .{ .name = "--from-source", .value = .none, .carry = true };
const TRUST_PUBLISHER_FLAG: Flag = .{ .name = "--trust-publisher", .value = .required, .value_hint = "<owner=SHA256:...>", .repeatable = true, .carry = true };
const LOCAL_FLAG: Flag = .{ .name = "--local", .value = .none, .carry = true };
const NO_MODIFY_PATH_FLAG: Flag = .{ .name = "--no-modify-path", .value = .none, .carry = true };

/// The words of `qpk add` that make its entry, and so its build. `qpk approve <spec>` takes them too, so that
/// it approves the build that this `qpk add` asks for (#2090).
const ENTRY_FLAGS = [_]Flag{
    .{ .name = "--name", .value = .required, .value_hint = "<n>", .carry = true },
    .{ .name = "--kind", .value = .required, .value_hint = "<k>", .carry = true },
    .{ .name = "--subdir", .value = .required, .value_hint = "<p>", .carry = true },
    .{ .name = "--version", .value = .required, .value_hint = "<range>", .carry = true },
    .{ .name = "--sha256", .value = .required, .value_hint = "<hex>", .carry = true },
    .{ .name = "--build", .value = .required, .value_hint = "<cmd>", .carry = true },
};

const INSTALL_FLAGS = TARGET_FLAGS ++ GLOBAL_FLAGS ++ [_]Flag{
    .{ .name = "--weight", .value = .required, .value_hint = "<name>" },
    .{ .name = "--frozen", .value = .none },
    .{ .name = "--offline", .value = .none },
    .{ .name = "--allow-builds", .value = .none },
    .{ .name = "--no-build", .value = .none },
    NO_MODIFY_PATH_FLAG,
    FROM_SOURCE_FLAG,
    TRUST_PUBLISHER_FLAG,
    LOCAL_FLAG,
    .{ .name = "--rebuild", .value = .none },
};

const REMOVE_FLAGS = TARGET_AND_GLOBAL_FLAGS ++ [_]Flag{
    .{ .name = "--weight", .value = .required, .value_hint = "<name>" },
    .{ .name = "--keep-cache", .value = .none },
    TRUST_PUBLISHER_FLAG,
};

const LOCK_FLAGS = TARGET_FLAGS ++ GLOBAL_FLAGS ++ [_]Flag{
    FROM_SOURCE_FLAG,
    TRUST_PUBLISHER_FLAG,
    LOCAL_FLAG,
};

const APPROVE_FLAGS = TARGET_AND_GLOBAL_FLAGS ++ [_]Flag{
    .{ .name = "--update", .value = .none },
    TRUST_PUBLISHER_FLAG,
    FROM_SOURCE_FLAG,
    LOCAL_FLAG,
} ++ ENTRY_FLAGS;

const UPDATE_FLAGS = TARGET_FLAGS ++ GLOBAL_FLAGS ++ [_]Flag{
    .{ .name = "--no-build", .value = .none },
    NO_MODIFY_PATH_FLAG,
    FROM_SOURCE_FLAG,
    TRUST_PUBLISHER_FLAG,
    LOCAL_FLAG,
};

const CONFIG_SCOPE_FLAGS = [_]Flag{
    .{ .name = "--global", .value = .none },
    .{ .name = "--local", .value = .none },
};

const CONFIG_SUBS = [_]Spec{
    .{
        .id = .config_get,
        .name = "get",
        .positionals = .{ .names = &.{"<key>"}, .min = 1, .max = 1 },
        .summary = "Print the effective value of a config key (publish.signing_key, publish.sign)",
    },
    .{
        .id = .config_set,
        .name = "set",
        .flags = &CONFIG_SCOPE_FLAGS,
        .conflicts = &.{.{ "--local", "--global" }},
        .positionals = .{ .names = &.{ "<key>", "<value>" }, .min = 2, .max = 2 },
        .summary = "Set a user-global (default) or repo-local (--local) config key",
    },
    .{
        .id = .config_unset,
        .name = "unset",
        .flags = &CONFIG_SCOPE_FLAGS,
        .conflicts = &.{.{ "--local", "--global" }},
        .positionals = .{ .names = &.{"<key>"}, .min = 1, .max = 1 },
        .summary = "Remove a user-global (default) or repo-local (--local) config key",
    },
    .{
        .id = .config_list,
        .name = "list",
        .summary = "List effective publisher configuration values and their scope",
    },
};

const TRUST_SUBS = [_]Spec{
    .{
        .id = .trust_add,
        .name = "add",
        .positionals = .{ .names = &.{ "<publisher>", "<key>" }, .min = 2, .max = 2 },
        .summary = "Trust a third-party publisher SSH public key (file path or ssh-... line)",
    },
    .{
        .id = .trust_list,
        .name = "list",
        .summary = "List trusted third-party publishers and key fingerprints in allowed_signers",
    },
    .{
        .id = .trust_remove,
        .name = "remove",
        .flags = &.{
            .{ .name = "--fingerprint", .value = .required, .value_hint = "<SHA256:...>" },
        },
        .positionals = .{ .names = &.{"<publisher>"}, .min = 1, .max = 1 },
        .summary = "Remove a trusted third-party publisher (all keys or one --fingerprint)",
    },
    .{
        .id = .trust_revoke,
        .name = "revoke",
        .positionals = .{ .names = &.{"<SHA256:...>"}, .min = 1, .max = 1 },
        .summary = "Refuse every release signed with this key, whoever trusts or names it",
    },
};

const KEY_SUBS = [_]Spec{
    .{
        .id = .key_generate,
        .name = "generate",
        .positionals = .{ .names = &.{"<name>"}, .min = 1, .max = 1 },
        .summary = "Make an Ed25519 signing key in ${XDG_CONFIG_HOME:-~/.config}/qpk/keys (never replaces a key)",
    },
    .{
        .id = .key_select,
        .name = "select",
        .flags = &CONFIG_SCOPE_FLAGS,
        .conflicts = &.{.{ "--local", "--global" }},
        .positionals = .{ .names = &.{"<name|path>"}, .min = 1, .max = 1 },
        .summary = "Sign releases with this key: sets publish.signing_key for you (default) or for this repository (--local)",
    },
    .{
        .id = .key_list,
        .name = "list",
        .summary = "List your signing keys with their fingerprints, and which one is selected",
    },
    .{
        .id = .key_show,
        .name = "show",
        .positionals = .{ .names = &.{"[name|path]"}, .min = 0, .max = 1 },
        .summary = "Print the file, type and fingerprint of a key (default: the selected key)",
    },
    .{
        .id = .key_export,
        .name = "export",
        .positionals = .{ .names = &.{"[name|path]"}, .min = 0, .max = 1 },
        .summary = "Print the public key as one line without a comment (default: the selected key)",
    },
};

const JSON_FLAGS = [_]Flag{
    .{ .name = "--json", .value = .none },
};

const REGISTRY_KEY_FLAGS = [_]Flag{
    .{ .name = "--key", .value = .required, .value_hint = "<name|path>" },
};

const REGISTRY_MEMBER: []const []const u8 = &.{ "<org>", "<fingerprint|alias>" };

const REGISTRY_SUBS = [_]Spec{
    .{
        .id = .registry_orgs,
        .name = "orgs",
        .flags = &JSON_FLAGS,
        .summary = "List the organizations with their number of repositories and members",
    },
    .{
        .id = .registry_show,
        .name = "show",
        .flags = &JSON_FLAGS,
        .positionals = .{ .names = &.{"<org>"}, .min = 1, .max = 1 },
        .summary = "Print the repositories of an organization, and its members with their key fingerprints",
    },
    .{
        .id = .registry_history,
        .name = "history",
        .flags = &JSON_FLAGS,
        .positionals = .{ .names = &.{"<org>"}, .min = 1, .max = 1 },
        .summary = "Print the last changes of an organization, the newest first",
    },
    .{
        .id = .registry_register,
        .name = "register",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = &.{"<org>"}, .min = 1, .max = 1 },
        .summary = "Register your GitHub organization; its public repository .github must hold the public key as qsrv.pub",
    },
    .{
        .id = .registry_add,
        .name = "add",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = &.{"<org>/<repo>"}, .min = 1, .max = 1 },
        .summary = "List a public GitHub repository of your organization",
    },
    .{
        .id = .registry_remove,
        .name = "remove",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = &.{"<org>/<repo>"}, .min = 1, .max = 1 },
        .summary = "Take a repository off the list; the repository and its releases stay on GitHub",
    },
    .{
        .id = .registry_invite,
        .name = "invite",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = &.{ "<org>", "<key name|path>" }, .min = 2, .max = 2 },
        .summary = "Make the owner of this public key a member, who can add repositories",
    },
    .{
        .id = .registry_revoke,
        .name = "revoke",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = REGISTRY_MEMBER, .min = 2, .max = 2 },
        .summary = "Remove a member from the organization on the registry; access on GitHub does not change",
    },
    .{
        .id = .registry_promote,
        .name = "promote",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = REGISTRY_MEMBER, .min = 2, .max = 2 },
        .summary = "Make a member an admin, who can invite and revoke members and remove repositories",
    },
    .{
        .id = .registry_demote,
        .name = "demote",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = REGISTRY_MEMBER, .min = 2, .max = 2 },
        .summary = "Make an admin a member",
    },
    .{
        .id = .registry_transfer,
        .name = "transfer",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = REGISTRY_MEMBER, .min = 2, .max = 2 },
        .summary = "Make another member the owner; you become an admin",
    },
    .{
        .id = .registry_rotate,
        .name = "rotate",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = &.{ "<org>", "<new key name|path>" }, .min = 2, .max = 2 },
        .summary = "Replace your key, signed with the old one; an owner puts the new key into qsrv.pub first",
    },
    .{
        .id = .registry_alias,
        .name = "alias",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = &.{ "<org>", "<alias>" }, .min = 2, .max = 2 },
        .summary = "Set your public name in an organization; '' removes it",
    },
    .{
        .id = .registry_describe,
        .name = "describe",
        .flags = &REGISTRY_KEY_FLAGS,
        .positionals = .{ .names = &.{ "<org>", "<text>" }, .min = 2, .max = 2 },
        .summary = "Set the public description of an organization; '' removes it",
    },
    .{
        .id = .registry_delete,
        .name = "delete",
        .flags = &(REGISTRY_KEY_FLAGS ++ [_]Flag{
            .{ .name = "--yes", .value = .none },
        }),
        .positionals = .{ .names = &.{"<org>"}, .min = 1, .max = 1 },
        .summary = "Remove your organization from the registry forever: nobody can register the name again",
    },
};

const STORE_SUBS = [_]Spec{
    .{
        .id = .store_gc,
        .name = "gc",
        .flags = &.{
            .{ .name = "--dry-run", .value = .none },
            .{ .name = "--all", .value = .none },
        },
        .summary = "Remove leftovers, damaged entries, and all entries that neither this project nor your user packages use",
    },
    .{
        .id = .store_path,
        .name = "path",
        .summary = "Print the per-user shared store path ($QUICKPACK_HOME/store)",
    },
};

const ADD_SPECS_HELP =
    \\    Specs (support monorepo `//<subdir>` and npm SemVer `@^0.2.0`, `@~1.2.3`, `@1.2.x`, `@*`):
    \\      backend:<metal|cuda>[@ref|^range]      Quicksilver GPU backend plugin (quickmetal, quickcuda)
    \\      hf://org/model[//subdir][@rev]         Hugging Face repo (weights)
    \\      github:owner/repo[//subdir][@ref|^range]
    \\      git:https://host/repo.git[//subdir][@ref|^range]
    \\      git+https://host/repo.git[//subdir][@ref|^range]
    \\      https://host/file.tar.gz[//subdir][#sha256=...]
    \\      ../local-pkg | /absolute/path | file:///path | path:../local-pkg[//subdir]
;

const PATCH_SUBS = [_]Spec{
    .{
        .id = .patch_edit,
        .name = "edit",
        .positionals = .{ .names = &.{ "<dep>", "<file>" }, .min = 2, .max = 2 },
        .summary = "Copy installed file into patches/<dep>/ for editing",
    },
    .{
        .id = .patch_add,
        .name = "add",
        .positionals = .{ .names = &.{ "<dep>", "<diff>" }, .min = 2, .max = 2 },
        .summary = "Register a project-relative unified diff",
    },
    .{
        .id = .patch_list,
        .name = "list",
        .positionals = .{ .names = &.{"<dep>"}, .min = 1, .max = 1 },
        .summary = "Show patches in application order",
    },
    .{
        .id = .patch_remove,
        .name = "remove",
        .positionals = .{ .names = &.{ "<dep>", "<path>" }, .min = 2, .max = 2 },
        .summary = "Unregister patch, keep file. Reinstall to apply changes",
    },
};

const SKILL_SUBS = [_]Spec{
    .{
        .id = .skill_list,
        .name = "list",
        .summary = "List all bundled Quicksilver, `qpk`, `qsrv`, kernel, and perf agent skills",
    },
    .{
        .id = .skill_print,
        .name = "print",
        .positionals = .{ .names = &.{"[name]"}, .min = 0, .max = 1 },
        .summary = "Print a bundled agent skill (defaults to `quickpack`)",
    },
    .{
        .id = .skill_install,
        .name = "install",
        .flags = &.{
            .{ .name = "--global", .value = .none },
            .{ .name = "--local", .value = .none },
            .{ .name = "--all", .value = .none },
            .{ .name = "--dev", .value = .none },
        },
        .conflicts = &.{
            .{ "--local", "--global" },
            .{ "--all", "--dev" },
        },
        .positionals = .{ .names = &.{"[name...]"}, .min = 0, .max = null },
        .summary = "Install bundled agent skill(s) (default: `quickpack`; use `--dev`, `--all`, or names)",
    },
};

/// Shorthand spec used when `qpk <script> [args...]` matches a `scripts:` entry.
pub const SHORTHAND_SPEC: Spec = .{
    .id = .script_shorthand,
    .name = "<script>",
    .passthrough = .after_script,
    .positionals = .{ .names = &.{"<script>"}, .min = 1, .max = 1 },
    .summary = "Shorthand for `qpk run <script>`",
    .show_in_global_help = false,
};

/// Single authoritative table of every `qpk` subcommand.
pub const COMMANDS = [_]Spec{
    .{
        .id = .help,
        .name = "help",
        .aliases = &.{ "--help", "-h" },
        .summary = "Show this usage information",
        .show_in_global_help = false,
    },
    .{
        .id = .version,
        .name = "--version",
        .aliases = &.{"-V"},
        .summary = "Print qpk version",
        .show_in_global_help = false,
    },
    .{
        .id = .tree,
        .name = "tree",
        .flags = &GLOBAL_FLAGS,
        .summary = "Show locked dependency edges and local paths",
    },
    .{
        .id = .why,
        .name = "why",
        .flags = &GLOBAL_FLAGS,
        .positionals = .{ .names = &.{"<name>"}, .min = 1, .max = 1 },
        .summary = "Show all parents back to the project",
    },
    .{
        .id = .path,
        .name = "path",
        .flags = &(GLOBAL_FLAGS ++ [_]Flag{
            .{ .name = "--from", .value = .required, .value_hint = "<parent>" },
        }),
        .positionals = .{ .names = &.{"<name>"}, .min = 1, .max = 1 },
        .summary = "Print the selected local installation path",
    },
    .{
        .id = .patch_group,
        .name = "patch",
        .summary = "Manage dependency patches (edit|add|list|remove)",
        .sub = &PATCH_SUBS,
    },
    .{
        .id = .init,
        .name = "init",
        .flags = &.{
            .{ .name = "--force", .short = "-f", .value = .none },
            .{ .name = "--template", .value = .required, .value_hint = "<name>" },
            .{ .name = "--list-templates", .value = .none },
        },
        .positionals = .{ .names = &.{"[name]"}, .min = 0, .max = 1 },
        .summary = "Create quickpack.yaml, .gitignore, and .quickpack/ (--template adds a starter package; --force overwrites the files it creates)",
    },
    .{
        .id = .add,
        .name = "add",
        .flags = &(TARGET_AND_GLOBAL_FLAGS ++ ENTRY_FLAGS ++ [_]Flag{
            .{ .name = "--no-install", .value = .none },
            NO_MODIFY_PATH_FLAG,
            FROM_SOURCE_FLAG,
            TRUST_PUBLISHER_FLAG,
            LOCAL_FLAG,
        }),
        .conflicts = &.{.{ "--local", "--global" }},
        .positionals = .{ .names = &.{"<spec>"}, .min = 1, .max = 1 },
        .summary = "Add backend/weight/kernel/model/lib/asset & install",
        .extra_help = ADD_SPECS_HELP,
    },
    .{
        .id = .remove,
        .name = "remove",
        .aliases = &.{"rm"},
        .flags = &REMOVE_FLAGS,
        .positionals = .{ .names = &.{"[name]"}, .min = 0, .max = 1 },
        .summary = "Remove dependency from quickpack.yaml (or --weight <name> to uninstall a weight pack)",
    },
    .{
        .id = .uninstall,
        .name = "uninstall",
        .flags = &REMOVE_FLAGS,
        .positionals = .{ .names = &.{"[name]"}, .min = 0, .max = 1 },
        .summary = "Uninstall a package (`qpk uninstall <name>`) or weight pack (`--weight <name>`)",
    },
    .{
        .id = .approve,
        .name = "approve",
        .flags = &APPROVE_FLAGS,
        .conflicts = &.{.{ "--local", "--global" }},
        .positionals = .{ .names = &.{"[name|spec...]"}, .min = 0, .max = null },
        .summary = "Grant a local permit for these exact build inputs (without a name: every build of the project)",
    },
    .{
        .id = .lock,
        .name = "lock",
        .flags = &LOCK_FLAGS,
        .conflicts = &.{.{ "--local", "--global" }},
        .positionals = .{ .names = &.{"[name...]"}, .min = 0, .max = null },
        .summary = "Resolve manifest refs & SemVer ranges into immutable pins in quickpack.lock",
    },
    .{
        .id = .install,
        .name = "install",
        .aliases = &.{"i"},
        .flags = &INSTALL_FLAGS,
        .conflicts = &.{
            .{ "--allow-builds", "--no-build" },
            .{ "--local", "--global" },
            .{ "--no-build", "--rebuild" },
            .{ "--weight", "--frozen" },
        },
        .positionals = .{ .names = &.{"[name|spec...]"}, .min = 0, .max = null },
        .summary = "Install dependencies into .quickpack/ & write quickpack.lock",
    },
    .{
        .id = .update,
        .name = "update",
        .flags = &UPDATE_FLAGS,
        .conflicts = &.{.{ "--local", "--global" }},
        .positionals = .{ .names = &.{"[name...]"}, .min = 0, .max = null },
        .summary = "Re-resolve highest satisfying SemVer tags for dependencies",
    },
    .{
        .id = .adapt,
        .name = "adapt",
        .flags = &.{
            ENTRY_FLAGS[0],
            ENTRY_FLAGS[1],
            .{ .name = "--overlay", .value = .required, .value_hint = "<file>" },
            .{ .name = "--write", .value = .none },
        },
        .positionals = .{ .names = &.{"[dir]"}, .min = 0, .max = 1 },
        .summary = "Inspect a non-Quicksilver repo & print/write its synthesized quickpack.yaml",
    },
    .{
        .id = .resolve,
        .name = "resolve",
        .flags = &TARGET_AND_GLOBAL_FLAGS,
        .positionals = .{ .names = &.{"[dep]"}, .min = 0, .max = 1 },
        .summary = "Resolve per-endpoint module entrypoint (library, symbol, build)",
    },
    .{
        .id = .inspect,
        .name = "inspect",
        .flags = &(TARGET_AND_GLOBAL_FLAGS ++ [_]Flag{
            .{ .name = "--format", .value = .required, .value_hint = "<json|md>" },
            .{ .name = "--json", .value = .none },
            .{ .name = "--header", .value = .required, .value_hint = "<path>" },
        }),
        .conflicts = &.{.{ "--format", "--json" }},
        .positionals = .{ .names = &.{"[target]"}, .min = 0, .max = 1 },
        .summary = "Inspect dylib/so binding points & C header docs (JSON/Markdown, pipe-safe)",
    },
    .{
        .id = .verify,
        .name = "verify",
        .flags = &TARGET_AND_GLOBAL_FLAGS,
        .summary = "Verify every installed file & locked patch in .quickpack/ against quickpack.lock",
    },
    .{
        .id = .scan,
        .name = "scan",
        .flags = &TARGET_AND_GLOBAL_FLAGS,
        .positionals = .{ .names = &.{"[path...]"}, .min = 0, .max = null },
        .passthrough = .double_dash_positionals,
        .summary = "Paranoid static supply-chain security + license scan (default: .quickpack)",
    },
    .{
        .id = .licenses,
        .name = "licenses",
        .flags = &(TARGET_AND_GLOBAL_FLAGS ++ [_]Flag{
            .{ .name = "--write-notices", .value = .optional_eq_only, .value_hint = "path" },
        }),
        .summary = "Audit SPDX licenses & attribution across installed packages for the target section",
    },
    .{
        .id = .notices,
        .name = "notices",
        .flags = &(TARGET_AND_GLOBAL_FLAGS ++ [_]Flag{
            .{ .name = "--write", .value = .optional_eq_only, .value_hint = "path" },
        }),
        .summary = "Generate deterministic THIRD_PARTY_NOTICES.md attribution bundle for the target section",
    },
    .{
        .id = .citations,
        .name = "citations",
        .flags = &(TARGET_AND_GLOBAL_FLAGS ++ [_]Flag{
            .{ .name = "--write", .value = .optional_eq_only, .value_hint = "path" },
        }),
        .summary = "Generate deterministic CITATIONS.md citation bundle for the target section",
    },
    .{
        .id = .publish,
        .name = "publish",
        .flags = &(TARGET_FLAGS ++ [_]Flag{
            .{ .name = "--check", .value = .none },
            .{ .name = "--apply", .value = .none },
            .{ .name = "--tag-only", .value = .none, .carry = true },
            .{ .name = "--yes", .value = .none },
            .{ .name = "--asset", .value = .required, .value_hint = "<path>", .repeatable = true, .carry = true },
            .{ .name = "--source-archive", .value = .required, .value_hint = "<tar.gz>", .carry = true },
            .{ .name = "--sign-key", .value = .required, .value_hint = "<path>", .carry = true },
            .{ .name = "--no-sign", .value = .none, .carry = true },
            .{ .name = "--register", .value = .none, .carry = true },
            .{ .name = "--package", .value = .required, .value_hint = "<name>", .carry = true },
            .{ .name = "--folder", .value = .required, .value_hint = "<path>", .carry = true },
            .{ .name = "--remote", .value = .required, .value_hint = "<remote>", .carry = true },
        }),
        .conflicts = &.{
            .{ "--package", "--folder" },
            .{ "--check", "--apply" },
            .{ "--sign-key", "--no-sign" },
            .{ "--register", "--no-sign" },
            .{ "--register", "--tag-only" },
        },
        .summary = "Validate and publish pinned GitHub releases (or local tags with --tag-only)",
    },
    .{
        .id = .config_group,
        .name = "config",
        .summary = "Manage publisher signing settings (publish.signing_key, publish.sign)",
        .sub = &CONFIG_SUBS,
    },
    .{
        .id = .trust_group,
        .name = "trust",
        .summary = "Manage trusted third-party publisher SSH keys (${XDG_CONFIG_HOME:-~/.config}/qpk/allowed_signers)",
        .sub = &TRUST_SUBS,
    },
    .{
        .id = .key_group,
        .name = "key",
        .summary = "Make, select and show your own keys for signed releases",
        .sub = &KEY_SUBS,
    },
    .{
        .id = .registry_group,
        .name = "registry",
        .summary = "Show or change organizations on the package registry (qsrv.ai); a listing never makes a package trusted",
        .sub = &REGISTRY_SUBS,
    },
    .{
        .id = .skill_group,
        .name = "skill",
        .summary = "List, print, or install bundled Quicksilver & `qpk` agent skills",
        .sub = &SKILL_SUBS,
        .default_sub = "print",
    },
    .{
        .id = .list,
        .name = "list",
        .aliases = &.{ "ls", "status" },
        .flags = &TARGET_AND_GLOBAL_FLAGS,
        .summary = "List configured entrypoints, dependencies, and scripts",
    },
    .{
        .id = .build,
        .name = "build",
        .flags = &TARGET_AND_GLOBAL_FLAGS,
        .passthrough = .after_double_dash,
        .summary = "Build the project using entrypoints.<ep>.build, scripts.build, or build.zig",
    },
    .{
        .id = .run,
        .name = "run",
        .flags = &TARGET_AND_GLOBAL_FLAGS,
        .positionals = .{ .names = &.{"<script>"}, .min = 1, .max = 1 },
        .passthrough = .after_script,
        .summary = "Run a `scripts:` entry with .quickpack and endpoint env injected",
    },
    .{
        .id = .store_group,
        .name = "store",
        .summary = "Manage the per-user shared content-addressed package store",
        .sub = &STORE_SUBS,
    },
    .{
        .id = .rollback,
        .name = "rollback",
        .flags = &GLOBAL_FLAGS,
        .summary = "Restore the previous project installation offline",
    },
    .{
        .id = .recover,
        .name = "recover",
        .flags = &GLOBAL_FLAGS,
        .summary = "Recover an interrupted project transaction",
    },
    .{
        .id = .gc,
        .name = "gc",
        .flags = &(GLOBAL_FLAGS ++ [_]Flag{
            .{ .name = "--dry-run", .value = .none },
        }),
        .summary = "Collect unreachable unpinned history",
    },
    .{
        .id = .clean,
        .name = "clean",
        .flags = &GLOBAL_FLAGS,
        .summary = "Remove .quickpack/ local store",
    },
};

pub const FlagEntry = struct {
    name: []const u8,
    value: ?[]const u8,
};

pub const Parsed = struct {
    spec: *const Spec,
    parent: ?*const Spec = null,
    help: bool = false,
    flags: std.ArrayListUnmanaged(FlagEntry) = .empty,
    positionals: std.ArrayListUnmanaged([]const u8) = .empty,
    passthrough: std.ArrayListUnmanaged([]const u8) = .empty,

    pub fn deinit(self: *Parsed, allocator: std.mem.Allocator) void {
        self.flags.deinit(allocator);
        self.positionals.deinit(allocator);
        self.passthrough.deinit(allocator);
    }

    pub fn has(self: *const Parsed, flag_name: []const u8) bool {
        for (self.flags.items) |f| {
            if (std.mem.eql(u8, f.name, flag_name)) return true;
        }
        return false;
    }

    pub fn get(self: *const Parsed, flag_name: []const u8) ?[]const u8 {
        for (self.flags.items) |f| {
            if (std.mem.eql(u8, f.name, flag_name)) return f.value;
        }
        return null;
    }

    pub fn getAllAlloc(self: *const Parsed, allocator: std.mem.Allocator, flag_name: []const u8) ![]const []const u8 {
        var out: std.ArrayListUnmanaged([]const u8) = .empty;
        errdefer out.deinit(allocator);
        for (self.flags.items) |f| {
            if (std.mem.eql(u8, f.name, flag_name)) {
                if (f.value) |v| try out.append(allocator, v);
            }
        }
        return out.toOwnedSlice(allocator);
    }

    pub fn positional(self: *const Parsed, idx: usize) ?[]const u8 {
        if (idx >= self.positionals.items.len) return null;
        return self.positionals.items[idx];
    }
};

pub const DiagKind = enum {
    none,
    unknown_flag,
    removed_recipe_flag,
    missing_value,
    empty_value,
    unexpected_value,
    repeated_flag,
    conflicting_flags,
    too_few_positionals,
    too_many_positionals,
    unexpected_double_dash,
    misplaced_run_flag,
    missing_subcommand,
    unknown_subcommand,
};

pub const Diagnostic = struct {
    kind: DiagKind = .none,
    spec: ?*const Spec = null,
    parent: ?*const Spec = null,
    token: []const u8 = "",
    other_token: []const u8 = "",
    optional_eq_hint_flag: ?[]const u8 = null,
};

fn setDiag(diag_opt: ?*Diagnostic, value: Diagnostic) void {
    if (diag_opt) |d| d.* = value;
}

fn specMatchesName(spec: *const Spec, token: []const u8) bool {
    if (std.mem.eql(u8, spec.name, token)) return true;
    for (spec.aliases) |a| {
        if (std.mem.eql(u8, a, token)) return true;
    }
    return false;
}

pub fn lookupCommand(token: []const u8) ?*const Spec {
    for (&COMMANDS) |*spec| {
        if (specMatchesName(spec, token)) return spec;
    }
    return null;
}

fn lookupSub(parent: *const Spec, token: []const u8) ?*const Spec {
    for (parent.sub) |*child| {
        if (specMatchesName(child, token)) return child;
    }
    return null;
}

fn lookupFlagIndex(spec: *const Spec, name: []const u8) ?usize {
    for (spec.flags, 0..) |f, i| {
        if (std.mem.eql(u8, f.name, name)) return i;
        if (f.short) |sh| {
            if (std.mem.eql(u8, sh, name)) return i;
        }
    }
    return null;
}

fn isHelpToken(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "--help") or std.mem.eql(u8, tok, "-h");
}

pub fn isRemovedRecipeCommand(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "recipe");
}

pub fn printRemovedRecipeCommandError() void {
    std.debug.print(
        "qpk: 'qpk recipe' was removed; recipes now belong to qsrv (use `qsrv recipe show` or `qsrv --recipe <name>`)\n",
        .{},
    );
}

pub fn isRemovedRuntimeCommand(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "runtime");
}

pub fn printRemovedRuntimeCommandError() void {
    std.debug.print(
        "qpk: 'qpk runtime' was removed in qpk 0.7.0; declare Quicksilver as a regular `libs:` dependency in quickpack.yaml instead\n",
        .{},
    );
}

/// Returns true when `tok` matches one of qpk's run flags (`--endpoint`, `--device`)
/// either verbatim or in `--flag=...` form.
pub fn isRunFlagToken(tok: []const u8) bool {
    const eq_idx = std.mem.indexOfScalar(u8, tok, '=');
    const head = if (eq_idx) |idx| tok[0..idx] else tok;
    for (&TARGET_FLAGS) |f| {
        if (std.mem.eql(u8, head, f.name)) return true;
    }
    return false;
}

fn hasHelpBeforePassthrough(spec: *const Spec, tokens: []const []const u8) bool {
    var i: usize = 0;
    while (i < tokens.len) : (i += 1) {
        const tok = tokens[i];
        if (std.mem.eql(u8, tok, "--")) break;
        if (isHelpToken(tok)) return true;
        if (tok.len > 1 and tok[0] == '-') {
            if (std.mem.indexOfScalar(u8, tok, '=') == null) {
                if (lookupFlagIndex(spec, tok)) |fi| {
                    if (spec.flags[fi].value == .required and i + 1 < tokens.len) {
                        const next = tokens[i + 1];
                        if (next.len == 0 or next[0] != '-') {
                            i += 1;
                        }
                    }
                }
            }
        } else if (spec.passthrough == .after_script) {
            break;
        }
    }
    return false;
}

/// Resolves any nested subcommand from `top_spec` and parses `tokens`.
pub fn parseDispatch(
    allocator: std.mem.Allocator,
    top_spec: *const Spec,
    tokens: []const []const u8,
    diag_opt: ?*Diagnostic,
) ParseError!Parsed {
    if (top_spec.sub.len > 0) {
        if (tokens.len == 0) {
            if (top_spec.default_sub) |def_name| {
                const sub_spec = lookupSub(top_spec, def_name).?;
                return parseWithParent(allocator, sub_spec, top_spec, &.{}, diag_opt);
            }
            if (top_spec.sub_is_optional) {
                return parseWithParent(allocator, top_spec, null, &.{}, diag_opt);
            }
            setDiag(diag_opt, .{ .kind = .missing_subcommand, .spec = top_spec });
            return error.InvalidArgs;
        }
        if (isHelpToken(tokens[0])) {
            return .{ .spec = top_spec, .help = true };
        }
        if (lookupSub(top_spec, tokens[0])) |sub_spec| {
            return parseWithParent(allocator, sub_spec, top_spec, tokens[1..], diag_opt);
        }
        if (top_spec.sub_is_optional) {
            return parseWithParent(allocator, top_spec, null, tokens, diag_opt);
        }
        setDiag(diag_opt, .{ .kind = .unknown_subcommand, .spec = top_spec, .token = tokens[0] });
        return error.InvalidArgs;
    }
    return parseWithParent(allocator, top_spec, null, tokens, diag_opt);
}

/// Parses `tokens` directly against a leaf `spec`.
pub fn parse(
    allocator: std.mem.Allocator,
    spec: *const Spec,
    tokens: []const []const u8,
    diag_opt: ?*Diagnostic,
) ParseError!Parsed {
    return parseWithParent(allocator, spec, null, tokens, diag_opt);
}

fn parseWithParent(
    allocator: std.mem.Allocator,
    spec: *const Spec,
    parent: ?*const Spec,
    tokens: []const []const u8,
    diag_opt: ?*Diagnostic,
) ParseError!Parsed {
    // Top-level `help` takes no extra arguments (D4 / G03).
    if (spec.id != .help and hasHelpBeforePassthrough(spec, tokens)) {
        return .{ .spec = spec, .parent = parent, .help = true };
    }

    var parsed: Parsed = .{ .spec = spec, .parent = parent };
    errdefer parsed.deinit(allocator);

    var seen_buf: [32]bool = @splat(false);
    std.debug.assert(spec.flags.len <= seen_buf.len);

    var after_script = false;
    var after_double_dash = false;
    var prev_optional_eq_flag: ?[]const u8 = null;

    var i: usize = 0;
    while (i < tokens.len) : (i += 1) {
        const tok = tokens[i];

        if (after_double_dash) {
            switch (spec.passthrough) {
                .after_script, .after_double_dash => try parsed.passthrough.append(allocator, tok),
                .double_dash_positionals => {
                    if (spec.positionals.max) |max_pos| {
                        if (parsed.positionals.items.len >= max_pos) {
                            setDiag(diag_opt, .{ .kind = .too_many_positionals, .spec = spec, .parent = parent, .token = tok });
                            return error.InvalidArgs;
                        }
                    }
                    try parsed.positionals.append(allocator, tok);
                },
                .none => unreachable,
            }
            continue;
        }

        if (after_script) {
            if (std.mem.eql(u8, tok, "--")) {
                after_double_dash = true;
                continue;
            }
            if (isRunFlagToken(tok)) {
                setDiag(diag_opt, .{ .kind = .misplaced_run_flag, .spec = spec, .parent = parent, .token = tok });
                return error.InvalidArgs;
            }
            try parsed.passthrough.append(allocator, tok);
            continue;
        }

        if (std.mem.eql(u8, tok, "--")) {
            prev_optional_eq_flag = null;
            switch (spec.passthrough) {
                .none => {
                    setDiag(diag_opt, .{ .kind = .unexpected_double_dash, .spec = spec, .parent = parent, .token = tok });
                    return error.InvalidArgs;
                },
                .after_script => {
                    // `--` before the script name leaves no script positional (Ru14).
                    setDiag(diag_opt, .{ .kind = .too_few_positionals, .spec = spec, .parent = parent, .token = "<script>" });
                    return error.InvalidArgs;
                },
                .double_dash_positionals, .after_double_dash => {
                    after_double_dash = true;
                    continue;
                },
            }
        }

        if (tok.len > 1 and tok[0] == '-') {
            prev_optional_eq_flag = null;
            const eq_idx = std.mem.indexOfScalar(u8, tok, '=');
            const flag_name = if (eq_idx) |idx| tok[0..idx] else tok;
            const eq_val: ?[]const u8 = if (eq_idx) |idx| tok[idx + 1 ..] else null;

            const fi = lookupFlagIndex(spec, flag_name) orelse {
                if (std.mem.eql(u8, flag_name, "--recipe")) {
                    setDiag(diag_opt, .{ .kind = .removed_recipe_flag, .spec = spec, .parent = parent, .token = tok });
                    return error.InvalidArgs;
                }
                setDiag(diag_opt, .{ .kind = .unknown_flag, .spec = spec, .parent = parent, .token = tok });
                return error.InvalidArgs;
            };
            const flag = spec.flags[fi];
            if (seen_buf[fi] and !flag.repeatable) {
                setDiag(diag_opt, .{ .kind = .repeated_flag, .spec = spec, .parent = parent, .token = flag.name });
                return error.InvalidArgs;
            }

            switch (flag.value) {
                .none => {
                    if (eq_val != null) {
                        setDiag(diag_opt, .{ .kind = .unexpected_value, .spec = spec, .parent = parent, .token = flag.name });
                        return error.InvalidArgs;
                    }
                    try parsed.flags.append(allocator, .{ .name = flag.name, .value = null });
                },
                .required => {
                    if (eq_val) |val| {
                        if (val.len == 0) {
                            setDiag(diag_opt, .{ .kind = .empty_value, .spec = spec, .parent = parent, .token = flag.name });
                            return error.InvalidArgs;
                        }
                        try parsed.flags.append(allocator, .{ .name = flag.name, .value = val });
                    } else {
                        if (i + 1 >= tokens.len or (tokens[i + 1].len > 0 and tokens[i + 1][0] == '-')) {
                            setDiag(diag_opt, .{ .kind = .missing_value, .spec = spec, .parent = parent, .token = flag.name });
                            return error.InvalidArgs;
                        }
                        i += 1;
                        try parsed.flags.append(allocator, .{ .name = flag.name, .value = tokens[i] });
                    }
                },
                .optional_eq_only => {
                    if (eq_val) |val| {
                        if (val.len == 0) {
                            setDiag(diag_opt, .{ .kind = .empty_value, .spec = spec, .parent = parent, .token = flag.name });
                            return error.InvalidArgs;
                        }
                        try parsed.flags.append(allocator, .{ .name = flag.name, .value = val });
                    } else {
                        try parsed.flags.append(allocator, .{ .name = flag.name, .value = null });
                        prev_optional_eq_flag = flag.name;
                    }
                },
            }
            seen_buf[fi] = true;
            continue;
        }

        // Positional token.
        if (spec.passthrough == .after_script) {
            try parsed.positionals.append(allocator, tok);
            after_script = true;
            prev_optional_eq_flag = null;
            continue;
        }

        if (spec.positionals.max) |max_pos| {
            if (parsed.positionals.items.len >= max_pos) {
                setDiag(diag_opt, .{
                    .kind = .too_many_positionals,
                    .spec = spec,
                    .parent = parent,
                    .token = tok,
                    .optional_eq_hint_flag = prev_optional_eq_flag,
                });
                return error.InvalidArgs;
            }
        }
        try parsed.positionals.append(allocator, tok);
        prev_optional_eq_flag = null;
    }

    for (spec.conflicts) |pair| {
        const idx_a = lookupFlagIndex(spec, pair[0]);
        const idx_b = lookupFlagIndex(spec, pair[1]);
        if (idx_a != null and idx_b != null and seen_buf[idx_a.?] and seen_buf[idx_b.?]) {
            setDiag(diag_opt, .{
                .kind = .conflicting_flags,
                .spec = spec,
                .parent = parent,
                .token = pair[0],
                .other_token = pair[1],
            });
            return error.InvalidArgs;
        }
    }

    if (parsed.positionals.items.len < spec.positionals.min) {
        const expected = if (parsed.positionals.items.len < spec.positionals.names.len)
            spec.positionals.names[parsed.positionals.items.len]
        else
            "<arg>";
        setDiag(diag_opt, .{ .kind = .too_few_positionals, .spec = spec, .parent = parent, .token = expected });
        return error.InvalidArgs;
    }

    return parsed;
}

/// Parses shorthand `qpk <script> [args...]` under Invariant 5 (D2 / B1).
pub fn parseScriptShorthand(
    allocator: std.mem.Allocator,
    script_name: []const u8,
    rest: []const []const u8,
    diag_opt: ?*Diagnostic,
) ParseError!Parsed {
    var parsed: Parsed = .{ .spec = &SHORTHAND_SPEC };
    errdefer parsed.deinit(allocator);
    try parsed.positionals.append(allocator, script_name);

    var after_double_dash = false;
    for (rest) |tok| {
        if (after_double_dash) {
            try parsed.passthrough.append(allocator, tok);
            continue;
        }
        if (std.mem.eql(u8, tok, "--")) {
            after_double_dash = true;
            continue;
        }
        if (isRunFlagToken(tok)) {
            setDiag(diag_opt, .{ .kind = .misplaced_run_flag, .spec = &SHORTHAND_SPEC, .token = tok });
            return error.InvalidArgs;
        }
        try parsed.passthrough.append(allocator, tok);
    }
    return parsed;
}

fn writeFlagSynopsis(w: anytype, f: Flag) !void {
    try w.writeAll(" [");
    try w.writeAll(f.name);
    if (f.short) |sh| {
        try w.writeAll("|");
        try w.writeAll(sh);
    }
    switch (f.value) {
        .none => {},
        .required => {
            try w.writeByte(' ');
            try w.writeAll(if (f.value_hint.len > 0) f.value_hint else "<val>");
            if (f.repeatable) try w.writeAll("...");
        },
        .optional_eq_only => {
            try w.writeAll("[=");
            try w.writeAll(if (f.value_hint.len > 0) f.value_hint else "val");
            try w.writeByte(']');
        },
    }
    try w.writeByte(']');
}

fn writeSpecLine(w: anytype, parent: ?*const Spec, spec: *const Spec) !void {
    try w.writeAll("  qpk ");
    if (parent) |p| {
        try w.writeAll(p.name);
        try w.writeByte(' ');
    }
    try w.writeAll(spec.name);
    for (spec.aliases) |a| {
        try w.writeAll(" | ");
        try w.writeAll(a);
    }
    if (spec.passthrough == .after_script) {
        for (spec.flags) |f| try writeFlagSynopsis(w, f);
        if (spec.id != .script_shorthand) {
            for (spec.positionals.names) |pn| {
                try w.writeByte(' ');
                try w.writeAll(pn);
            }
        }
        try w.writeAll(" [-- args...]");
    } else {
        for (spec.positionals.names) |pn| {
            try w.writeByte(' ');
            try w.writeAll(pn);
        }
        for (spec.flags) |f| try writeFlagSynopsis(w, f);
        if (spec.passthrough == .after_double_dash) {
            try w.writeAll(" [-- args...]");
        }
    }
    try w.writeAll("\n    ");
    try w.writeAll(spec.summary);
    try w.writeByte('\n');
    if (spec.extra_help.len > 0) {
        try w.writeAll(spec.extra_help);
        try w.writeByte('\n');
    }
}

pub fn formatCommandUsageAlloc(allocator: std.mem.Allocator, parent: ?*const Spec, spec: *const Spec) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("Usage:\n");
    if (spec.sub.len > 0 and !spec.sub_is_optional) {
        for (spec.sub) |*child| {
            try writeSpecLine(w, spec, child);
        }
    } else {
        try writeSpecLine(w, parent, spec);
        for (spec.sub) |*child| {
            try writeSpecLine(w, spec, child);
        }
    }
    try w.writeAll("Note: a value that starts with `-` must use `--flag=-value`\n");
    return aw.toOwnedSlice();
}

pub fn formatGlobalUsageAlloc(allocator: std.mem.Allocator) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("qpk (Quickpack) — Package manager & script runner for Quicksilver\n\nUsage:\n");
    for (&COMMANDS) |*spec| {
        if (!spec.show_in_global_help) continue;
        if (spec.sub.len > 0 and !spec.sub_is_optional) {
            for (spec.sub) |*child| {
                try writeSpecLine(w, spec, child);
            }
        } else {
            try writeSpecLine(w, null, spec);
            for (spec.sub) |*child| {
                try writeSpecLine(w, spec, child);
            }
        }
    }
    try writeSpecLine(w, null, &SHORTHAND_SPEC);
    try w.writeAll("\nNote: a value that starts with `-` must use `--flag=-value`\n");
    return aw.toOwnedSlice();
}

pub fn printUsage(allocator: std.mem.Allocator, parent: ?*const Spec, spec: *const Spec) void {
    const txt = formatCommandUsageAlloc(allocator, parent, spec) catch return;
    defer allocator.free(txt);
    std.debug.print("{s}", .{txt});
}

pub fn printGlobalUsage(allocator: std.mem.Allocator) void {
    const txt = formatGlobalUsageAlloc(allocator) catch return;
    defer allocator.free(txt);
    std.debug.print("{s}", .{txt});
}

fn formatCmdPrefix(buf: []u8, diag: Diagnostic) []const u8 {
    if (diag.parent) |p| {
        if (diag.spec) |s| {
            return std.fmt.bufPrint(buf, "qpk {s} {s}", .{ p.name, s.name }) catch "qpk";
        }
    }
    if (diag.spec) |s| {
        if (s.id == .script_shorthand) return "qpk";
        return std.fmt.bufPrint(buf, "qpk {s}", .{s.name}) catch "qpk";
    }
    return "qpk";
}

pub fn printDiagnostic(allocator: std.mem.Allocator, diag: Diagnostic) void {
    var pbuf: [128]u8 = undefined;
    const prefix = formatCmdPrefix(&pbuf, diag);
    switch (diag.kind) {
        .none => {},
        .unknown_flag => std.debug.print("{s}: unknown option '{s}'\n", .{ prefix, diag.token }),
        .removed_recipe_flag => std.debug.print("{s}: '--recipe' was removed from qpk; recipes now belong to qsrv (use `qsrv --recipe <name>` or `qsrv recipe show`)\n", .{prefix}),
        .missing_value => std.debug.print("{s}: option '{s}' requires a value (a value starting with '-' must use {s}=-value)\n", .{ prefix, diag.token, diag.token }),
        .empty_value => std.debug.print("{s}: option '{s}=' requires a non-empty value\n", .{ prefix, diag.token }),
        .unexpected_value => std.debug.print("{s}: option '{s}' does not take a value\n", .{ prefix, diag.token }),
        .repeated_flag => std.debug.print("{s}: option '{s}' may not be repeated\n", .{ prefix, diag.token }),
        .conflicting_flags => std.debug.print("{s}: options '{s}' and '{s}' cannot be used together\n", .{ prefix, diag.token, diag.other_token }),
        .too_few_positionals => std.debug.print("{s}: missing required argument {s}\n", .{ prefix, diag.token }),
        .too_many_positionals => {
            if (diag.optional_eq_hint_flag) |opt_flag| {
                std.debug.print("{s}: unexpected extra argument '{s}' (use {s}={s})\n", .{ prefix, diag.token, opt_flag, diag.token });
            } else {
                std.debug.print("{s}: unexpected extra argument '{s}'\n", .{ prefix, diag.token });
            }
        },
        .unexpected_double_dash => std.debug.print("{s}: unexpected '--' (command takes no pass-through arguments)\n", .{prefix}),
        .misplaced_run_flag => std.debug.print("{s}: '{s}' is a qpk flag; put qpk flags before the script name, or put `--` before arguments meant for the script\n", .{ prefix, diag.token }),
        .missing_subcommand => std.debug.print("{s}: missing subcommand\n", .{prefix}),
        .unknown_subcommand => std.debug.print("{s}: unknown subcommand '{s}'\n", .{ prefix, diag.token }),
    }
    if (diag.spec) |s| {
        printUsage(allocator, diag.parent, s);
    }
}

// ============================================================================
// Table-driven parser guard tests (design.md Proof 1)
// ============================================================================

fn testLeafSpec(allocator: std.mem.Allocator, spec: *const Spec) !void {
    // 1. Unknown flag `--bogus` is refused on every spec.
    {
        var diag: Diagnostic = .{};
        try std.testing.expectError(error.InvalidArgs, parse(allocator, spec, &.{"--bogus"}, &diag));
        try std.testing.expectEqual(DiagKind.unknown_flag, diag.kind);
    }

    // 2. `--help` gives `help = true` on every spec (except `help` itself which has 0 args).
    if (spec.id != .help) {
        var p = try parse(allocator, spec, &.{"--help"}, null);
        defer p.deinit(allocator);
        try std.testing.expect(p.help);

        var p_short = try parse(allocator, spec, &.{"-h"}, null);
        defer p_short.deinit(allocator);
        try std.testing.expect(p_short.help);
    }

    // Build minimum required positionals so flag/repeat tests isolate the flag rule.
    var min_pos: std.ArrayListUnmanaged([]const u8) = .empty;
    defer min_pos.deinit(allocator);
    for (0..spec.positionals.min) |_| {
        try min_pos.append(allocator, "arg");
    }

    // 3. Every value flag: missing value at end, followed by `--x`, and `--flag=-x` accepted.
    for (spec.flags) |f| {
        if (f.value == .required) {
            // Missing at end.
            {
                var toks: std.ArrayListUnmanaged([]const u8) = .empty;
                defer toks.deinit(allocator);
                if (spec.passthrough != .after_script) try toks.appendSlice(allocator, min_pos.items);
                try toks.append(allocator, f.name);
                var diag: Diagnostic = .{};
                try std.testing.expectError(error.InvalidArgs, parse(allocator, spec, toks.items, &diag));
                try std.testing.expectEqual(DiagKind.missing_value, diag.kind);
            }
            // Followed by `--x`.
            {
                var toks: std.ArrayListUnmanaged([]const u8) = .empty;
                defer toks.deinit(allocator);
                try toks.appendSlice(allocator, &.{ f.name, "--x" });
                try toks.appendSlice(allocator, min_pos.items);
                var diag: Diagnostic = .{};
                try std.testing.expectError(error.InvalidArgs, parse(allocator, spec, toks.items, &diag));
                try std.testing.expectEqual(DiagKind.missing_value, diag.kind);
            }
            // `--flag=-x` accepted with value `-x`.
            {
                var toks: std.ArrayListUnmanaged([]const u8) = .empty;
                defer toks.deinit(allocator);
                const eq_tok = try std.fmt.allocPrint(allocator, "{s}=-x", .{f.name});
                defer allocator.free(eq_tok);
                try toks.append(allocator, eq_tok);
                try toks.appendSlice(allocator, min_pos.items);
                var p = try parse(allocator, spec, toks.items, null);
                defer p.deinit(allocator);
                try std.testing.expectEqualStrings("-x", p.get(f.name).?);
            }
            // `--flag -x` refused as missing value.
            {
                var toks: std.ArrayListUnmanaged([]const u8) = .empty;
                defer toks.deinit(allocator);
                try toks.appendSlice(allocator, &.{ f.name, "-x" });
                try toks.appendSlice(allocator, min_pos.items);
                var diag: Diagnostic = .{};
                try std.testing.expectError(error.InvalidArgs, parse(allocator, spec, toks.items, &diag));
                try std.testing.expectEqual(DiagKind.missing_value, diag.kind);
            }
        }

        // 4. Every non-repeatable flag twice is refused.
        if (!f.repeatable) {
            var toks: std.ArrayListUnmanaged([]const u8) = .empty;
            defer toks.deinit(allocator);
            switch (f.value) {
                .none => try toks.appendSlice(allocator, &.{ f.name, f.name }),
                .required => try toks.appendSlice(allocator, &.{ f.name, "a", f.name, "b" }),
                .optional_eq_only => {
                    const a = try std.fmt.allocPrint(allocator, "{s}=a", .{f.name});
                    defer allocator.free(a);
                    const b = try std.fmt.allocPrint(allocator, "{s}=b", .{f.name});
                    defer allocator.free(b);
                    try toks.appendSlice(allocator, &.{ a, b });
                    try toks.appendSlice(allocator, min_pos.items);
                    var diag: Diagnostic = .{};
                    try std.testing.expectError(error.InvalidArgs, parse(allocator, spec, toks.items, &diag));
                    try std.testing.expectEqual(DiagKind.repeated_flag, diag.kind);
                    continue;
                },
            }
            try toks.appendSlice(allocator, min_pos.items);
            var diag: Diagnostic = .{};
            try std.testing.expectError(error.InvalidArgs, parse(allocator, spec, toks.items, &diag));
            try std.testing.expectEqual(DiagKind.repeated_flag, diag.kind);
        }

        // 5. `optional_eq_only` accepts bare form (`null`) and `=val` form (`"val"`), refuses space form if max==0.
        if (f.value == .optional_eq_only) {
            {
                var p = try parse(allocator, spec, &.{f.name}, null);
                defer p.deinit(allocator);
                try std.testing.expect(p.has(f.name));
                try std.testing.expect(p.get(f.name) == null);
            }
            {
                const eq_tok = try std.fmt.allocPrint(allocator, "{s}=out.md", .{f.name});
                defer allocator.free(eq_tok);
                var p = try parse(allocator, spec, &.{eq_tok}, null);
                defer p.deinit(allocator);
                try std.testing.expect(p.has(f.name));
                try std.testing.expectEqualStrings("out.md", p.get(f.name).?);
            }
            if (spec.positionals.max != null and spec.positionals.max.? == 0) {
                var diag: Diagnostic = .{};
                try std.testing.expectError(error.InvalidArgs, parse(allocator, spec, &.{ f.name, "out.md" }, &diag));
                try std.testing.expectEqual(DiagKind.too_many_positionals, diag.kind);
                try std.testing.expectEqualStrings(f.name, diag.optional_eq_hint_flag.?);
            }
        }
    }

    // 6. Conflicting flag pairs are refused.
    for (spec.conflicts) |pair| {
        var toks: std.ArrayListUnmanaged([]const u8) = .empty;
        defer toks.deinit(allocator);
        for (pair) |flag_name| {
            try toks.append(allocator, flag_name);
            for (spec.flags) |f| {
                if (std.mem.eql(u8, f.name, flag_name) and f.value == .required) {
                    try toks.append(allocator, "val");
                    break;
                }
            }
        }
        try toks.appendSlice(allocator, min_pos.items);
        var diag: Diagnostic = .{};
        try std.testing.expectError(error.InvalidArgs, parse(allocator, spec, toks.items, &diag));
        try std.testing.expectEqual(DiagKind.conflicting_flags, diag.kind);
    }

    // 7. max + 1 positionals is refused when max is bounded and not `after_script`.
    if (spec.passthrough != .after_script) {
        if (spec.positionals.max) |max_pos| {
            var toks: std.ArrayListUnmanaged([]const u8) = .empty;
            defer toks.deinit(allocator);
            for (0..max_pos + 1) |_| {
                try toks.append(allocator, "pos");
            }
            var diag: Diagnostic = .{};
            try std.testing.expectError(error.InvalidArgs, parse(allocator, spec, toks.items, &diag));
            try std.testing.expectEqual(DiagKind.too_many_positionals, diag.kind);
        }
    }

    // 8. `--` is refused where passthrough is `.none`.
    if (spec.passthrough == .none) {
        var diag: Diagnostic = .{};
        try std.testing.expectError(error.InvalidArgs, parse(allocator, spec, &.{"--"}, &diag));
        try std.testing.expectEqual(DiagKind.unexpected_double_dash, diag.kind);
    }
}

test "cli_args: table-driven guard over every spec in COMMANDS (including nested)" {
    const alloc = std.testing.allocator;
    for (&COMMANDS) |*spec| {
        if (spec.sub.len > 0) {
            for (spec.sub) |*child| {
                try testLeafSpec(alloc, child);
            }
            if (spec.sub_is_optional) {
                try testLeafSpec(alloc, spec);
            }
        } else {
            try testLeafSpec(alloc, spec);
        }
    }
}

/// `--global` and `--local` of `qpk config set`: the scope of a setting, another option than `-g`.
fn settingScope(spec: *const Spec, flag: Flag) bool {
    return !spec.takesGlobal() and (std.mem.eql(u8, flag.name, "--global") or std.mem.eql(u8, flag.name, "--local"));
}

test "cli_args: each copy of an option carries as the others do, and a command takes the whole target (#2090)" {
    const a = std.testing.allocator;
    var specs: std.ArrayList(*const Spec) = .empty;
    defer specs.deinit(a);
    for (&COMMANDS) |*spec| {
        try specs.append(a, spec);
        for (spec.sub) |*sub| try specs.append(a, sub);
    }
    var carried: usize = 0;
    for (specs.items) |spec| {
        errdefer std.debug.print("qpk {s}\n", .{spec.name});
        var target: usize = 0;
        for (spec.flags) |flag| {
            if (std.mem.eql(u8, flag.name, "--endpoint") or std.mem.eql(u8, flag.name, "--device")) target += 1;
            if (flag.carry) carried += 1;
            if (settingScope(spec, flag)) continue;
            for (specs.items) |other| {
                for (other.flags) |same| {
                    if (!std.mem.eql(u8, same.name, flag.name) or settingScope(other, same)) continue;
                    errdefer std.debug.print("{s} of qpk {s}\n", .{ flag.name, other.name });
                    try std.testing.expectEqual(flag.carry, same.carry);
                }
            }
        }
        try std.testing.expect(target == 0 or target == 2);
    }
    try std.testing.expect(carried > 40);
}

test "cli_args: D2 pass-through rule on run and script shorthand" {
    const alloc = std.testing.allocator;
    const run_spec = lookupCommand("run").?;

    // Valid: qpk flags before script, arbitrary flags (including `--recipe` for qsrv) after script, qpk flag after `--`.
    {
        var p = try parse(alloc, run_spec, &.{ "--endpoint", "cuda", "serve", "--port", "8080", "--recipe", "m5-ultra-512", "--", "--device", "0" }, null);
        defer p.deinit(alloc);
        try std.testing.expectEqualStrings("cuda", p.get("--endpoint").?);
        try std.testing.expectEqualStrings("serve", p.positional(0).?);
        try std.testing.expectEqual(@as(usize, 6), p.passthrough.items.len);
        try std.testing.expectEqualStrings("--port", p.passthrough.items[0]);
        try std.testing.expectEqualStrings("8080", p.passthrough.items[1]);
        try std.testing.expectEqualStrings("--recipe", p.passthrough.items[2]);
        try std.testing.expectEqualStrings("m5-ultra-512", p.passthrough.items[3]);
        try std.testing.expectEqualStrings("--device", p.passthrough.items[4]);
        try std.testing.expectEqualStrings("0", p.passthrough.items[5]);
    }

    // Refused: removed `--recipe` before script (and on install) points to qsrv.
    {
        var diag: Diagnostic = .{};
        try std.testing.expectError(error.InvalidArgs, parse(alloc, run_spec, &.{ "--recipe", "r.yaml", "serve" }, &diag));
        try std.testing.expectEqual(DiagKind.removed_recipe_flag, diag.kind);

        const inst_spec = lookupCommand("install").?;
        var idiag: Diagnostic = .{};
        try std.testing.expectError(error.InvalidArgs, parse(alloc, inst_spec, &.{ "--recipe", "x" }, &idiag));
        try std.testing.expectEqual(DiagKind.removed_recipe_flag, idiag.kind);
    }

    // Refused: qpk run flag after script without `--`.
    for ([_][]const u8{ "--endpoint", "--device", "--endpoint=cuda", "--device=0" }) |bad_tok| {
        var diag: Diagnostic = .{};
        try std.testing.expectError(error.InvalidArgs, parse(alloc, run_spec, &.{ "serve", bad_tok }, &diag));
        try std.testing.expectEqual(DiagKind.misplaced_run_flag, diag.kind);

        var sdiag: Diagnostic = .{};
        try std.testing.expectError(error.InvalidArgs, parseScriptShorthand(alloc, "serve", &.{bad_tok}, &sdiag));
        try std.testing.expectEqual(DiagKind.misplaced_run_flag, sdiag.kind);
    }

    // Shorthand with `--` forwards qpk flag names to script verbatim.
    {
        var p = try parseScriptShorthand(alloc, "serve", &.{ "--", "--device", "0" }, null);
        defer p.deinit(alloc);
        try std.testing.expectEqualStrings("serve", p.positional(0).?);
        try std.testing.expectEqual(@as(usize, 2), p.passthrough.items.len);
        try std.testing.expectEqualStrings("--device", p.passthrough.items[0]);
        try std.testing.expectEqualStrings("0", p.passthrough.items[1]);
    }

    // `--help` after script goes to script; `--help` before script triggers help.
    {
        var p1 = try parse(alloc, run_spec, &.{ "serve", "--help" }, null);
        defer p1.deinit(alloc);
        try std.testing.expect(!p1.help);
        try std.testing.expectEqual(@as(usize, 1), p1.passthrough.items.len);
        try std.testing.expectEqualStrings("--help", p1.passthrough.items[0]);

        var p2 = try parse(alloc, run_spec, &.{ "--endpoint", "cpu", "--help" }, null);
        defer p2.deinit(alloc);
        try std.testing.expect(p2.help);
    }
}

test "cli_args: scan -- allows paths starting with dash" {
    const alloc = std.testing.allocator;
    const scan_spec = lookupCommand("scan").?;
    var p = try parse(alloc, scan_spec, &.{ "--", "-weird", "--help" }, null);
    defer p.deinit(alloc);
    try std.testing.expect(!p.help);
    try std.testing.expectEqual(@as(usize, 2), p.positionals.items.len);
    try std.testing.expectEqualStrings("-weird", p.positionals.items[0]);
    try std.testing.expectEqualStrings("--help", p.positionals.items[1]);
}

test "cli_args: skill subcommands parse list, print, and install options" {
    const alloc = std.testing.allocator;
    const skill_spec = lookupCommand("skill").?;

    // `qpk skill list`
    {
        var p = try parseDispatch(alloc, skill_spec, &.{"list"}, null);
        defer p.deinit(alloc);
        try std.testing.expectEqual(CommandId.skill_list, p.spec.id);
    }

    // `qpk skill` / `qpk skill print` / `qpk skill print qpk-simple`
    {
        var p0 = try parseDispatch(alloc, skill_spec, &.{}, null);
        defer p0.deinit(alloc);
        try std.testing.expectEqual(CommandId.skill_print, p0.spec.id);
        try std.testing.expect(p0.positional(0) == null);

        var p1 = try parseDispatch(alloc, skill_spec, &.{ "print", "qpk-simple" }, null);
        defer p1.deinit(alloc);
        try std.testing.expectEqual(CommandId.skill_print, p1.spec.id);
        try std.testing.expectEqualStrings("qpk-simple", p1.positional(0).?);
    }

    // `qpk skill install` variants & conflicts
    {
        var p_dev = try parseDispatch(alloc, skill_spec, &.{ "install", "--dev", "--local" }, null);
        defer p_dev.deinit(alloc);
        try std.testing.expectEqual(CommandId.skill_install, p_dev.spec.id);
        try std.testing.expect(p_dev.has("--dev"));
        try std.testing.expect(p_dev.has("--local"));

        var p_names = try parseDispatch(alloc, skill_spec, &.{ "install", "qpk-simple", "quickserve" }, null);
        defer p_names.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 2), p_names.positionals.items.len);

        try std.testing.expectError(error.InvalidArgs, parseDispatch(alloc, skill_spec, &.{ "install", "--all", "--dev" }, null));
        try std.testing.expectError(error.InvalidArgs, parseDispatch(alloc, skill_spec, &.{ "install", "--local", "--global" }, null));
    }
}

test "cli_args: generated global usage contains every command and --flag=-value note" {
    const alloc = std.testing.allocator;
    const txt = try formatGlobalUsageAlloc(alloc);
    defer alloc.free(txt);
    try std.testing.expect(std.mem.indexOf(u8, txt, "--flag=-value") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "qpk clean") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "qpk scan") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "qpk licenses") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "  qpk <script> [-- args...]") != null);
    try std.testing.expect(std.mem.indexOf(u8, txt, "qpk <script> <script>") == null);
}
