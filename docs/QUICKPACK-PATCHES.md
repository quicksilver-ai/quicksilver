# Patch a dependency

**Status:** patching guide for quicksilver-ai/quicksilver main, checked against 783fb3ec on 2026-12-23. "We" is the Quicksilver maintainers.

qpk can change files in an installed dependency in two ways. A replacement supplies a whole file. A unified diff changes lines and fails when the original lines change. qpk records the SHA-256 of each patch file in `quickpack.lock`. This page gives the commands and the diff rules that qpk enforces (`packages/quickpack/src/patcher.zig`).

## Replace a file

For a small change to one file, start from a verified install. Run these commands from the project directory. Use your dependency name and the file path relative to the package.

```sh
qpk install demo
qpk patch edit demo src/value.txt
# Edit patches/demo/src/value.txt in your editor.
qpk patch list demo
qpk install demo
qpk verify
```

`qpk patch edit` copies the file from the installed package to `patches/<name>/<path>`. It refuses if the installed package no longer matches the lock. A repeated edit command keeps your edits and does not copy the file again.

A patch does not change the version: `qpk install demo` keeps the commit in `quickpack.lock`, even if there is a newer version. Only `qpk update demo` moves it. It then prints the old and the new version and names each file that you replace, so that you can compare it.

Commit the file in `patches/`, `quickpack.yaml` and `quickpack.lock` together. To change the replacement later, edit the same file and reinstall. A replacement supplies the entire file and can hide upstream changes. Compare it with the new upstream version when you upgrade.

## Apply a unified diff

For a change that must fail when the original lines change, write a unified diff and register it with `qpk patch add demo fixes.patch`. Then reinstall and verify as above. Patches apply in manifest order. If the context changes upstream, regenerate the diff against the new source and reinstall.

The patch file must be a regular file inside the project, at most 16 MiB (`MAX_PATCH_BYTES` in `patchsrc.zig`). Before qpk applies a patch or replacement file, it scans the file and refuses one that a package may not have, such as a native program. Suspicious words in it do not stop the install ([scan rules](QUICKPACK-DESIGN.md#fetch-scan-and-build)).

## Packages that come with their repository folders

Some releases carry a package together with folders beside it ([source archive layout](QUICKPACK-DESIGN.md)). The installed package then has the folders of the repository, for example `.quickpack/libs/demo/packages/demo/src/value.txt`. The path in a patch starts at the root of the repository: `packages/demo/src/value.txt`, not `src/value.txt`. So a patch can also change the folders beside the package. An `adapter:` of your own is different: it works on the package folder.

## Unified diff format

qpk accepts strict `git apply -p1` input. Generate patches with this command:

```sh
git -c diff.noprefix=false -c diff.mnemonicPrefix=false diff > fixes.patch
```

A file section starts with a `diff --git a/... b/...` header or a `--- a/...` and `+++ b/...` pair. Paths must use the `a/` and `b/` prefixes. `/dev/null` marks a create or a delete.

The patcher reads lines byte for byte. A line includes its `\n`, and qpk keeps any `\r`. These rules apply:

- Every context line and deleted line must match the file exactly.
- A hunk (one `@@ ... @@` block and its lines) applies at its `old_start`. qpk does no offset search and no fuzzy matching.
- The `new_start` of each hunk must agree with its `old_start` and the line changes of the earlier hunks.
- A hunk without trailing context must end at the end of the file.
- A delete removes the file and then any parent folders that are empty.
- A modify keeps the file's mode. A new file gets the default mode, 0666 masked by your umask.

After a patch, the package tree is the one that `git apply -p1` makes: the same file bytes, folders and executable bits.

### Refused input

qpk refuses the inputs below, although `git apply` can apply some of them. qpk prints each refusal with a rule id (for example `R7`), the patch line number and the reason (`patcher.zig`). Some messages also say how to fix the patch. The size and regular-file checks in [Apply a unified diff](#apply-a-unified-diff) run first and print no rule id.

- Prefixes other than `a/` and `b/`, from `diff.noprefix=true`, `diff.mnemonicPrefix=true` or `diff -ruN orig new`. Regenerate with the command above.
- C-quoted paths (`"..."`). Regenerate with `git -c core.quotePath=false diff`.
- Paths with leading whitespace or trailing spaces. In a `---` or `+++` line, a tab after the path starts the timestamp, so qpk accepts it.
- Renames, copies, mode changes and binary patches. qpk also refuses a new file whose mode is not `100644`, and it refuses to delete a file whose mode is not `100644` or `100755`. Regenerate a rename or copy without `-M` or `-C`. Use a file replacement for a binary change, and remove or split out a mode change.
- A hunk without trailing context that does not end at the end of the file, for example a `-U0` hunk in the middle of a file. Regenerate with `-U3`.
- A hunk-like line right after a complete hunk, a blank line between hunks followed by another `@@`, or a patch body line without a final newline.

### Text outside a file section

qpk ignores text outside a file section. That text includes mail headers, the commit message, diffstats and the `-- ` signature of `git format-patch`. So `git format-patch` output and concatenated mails apply.

## Remove a patch

To undo a registration, run `qpk patch remove demo patches/demo/src/value.txt` or `qpk patch remove demo fixes.patch`, and reinstall. The patch file stays on disk. The patch commands write `quickpack.yaml` through the normal YAML serializer, which can reformat it. Read the diff before you commit.

## Failure before and during writes

qpk plans every file in memory before it writes. A patch that fails parsing, path containment, hunk matching or a size limit changes nothing. A filesystem error (`R9`, such as a read-only directory or a full disk) can occur while qpk writes a validated plan. Then the files that qpk wrote earlier in that plan stay written.
