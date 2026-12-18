# Patch a dependency

For a small change to one file, start from a verified install. Run these commands from the project directory, substituting the dependency name and its relative file path.

```sh
qpk install demo
qpk patch edit demo src/value.txt
# Edit patches/demo/src/value.txt in your editor.
qpk patch list demo
qpk install demo
qpk verify
```

Commit the file in `patches/`, `quickpack.yaml` and `quickpack.lock` together. Repeating the edit command preserves your edits. To refresh the replacement, edit that same file and reinstall. A replacement supplies the entire file and can mask changes upstream. Review it against the new version when upgrading.

For changes that must fail when the original lines change, generate a unified diff with `git diff` and run `qpk patch add demo fixes.patch`. Reinstall and verify as above. Patches apply in manifest order. If context changes, regenerate the diff against the new source and reinstall.

## Unified diff format

qpk applies strict `git apply -p1` input. Generate patches with:

```sh
git -c diff.noprefix=false -c diff.mnemonicPrefix=false diff > fixes.patch
```

A file section has `diff --git a/... b/...` headers or a `--- a/...` / `+++ b/...` pair. Paths must use the `a/` and `b/` prefixes; `/dev/null` marks a create or delete. The patcher runs one strict walker over byte-preserving lines (a line includes its `\n`, and `\r` is kept): every context and deleted line must match the file exactly, hunks apply at `old_start` with no offset search or fuzz, and a hunk without trailing context must end at end of file. After a patch, the package tree matches the one `git apply -p1` makes: file bytes, folders, and modes. Deletes remove empty parent folders; a modify keeps the file's mode; a new file gets the default mode.

The following inputs are refused with a rule id (`R1`-`R9`), the patch line number and an actionable message. These are documented differences where qpk refuses although `git apply` may apply them:

- prefixes other than `a/` and `b/` (`diff.noprefix=true`, `diff.mnemonicPrefix=true`, `diff -ruN orig new`), C-quoted paths (`"..."`; regenerate with `git -c core.quotePath=false diff`), and paths with trailing whitespace — regenerate with the command above;
- renames, copies, mode changes and binary patches — regenerate without `-M`, `-C` or `--binary`, or split the change;
- `-U0` hunks without context that are not anchored at the start and end of the file — regenerate with `-U3`;
- hunk-like lines right after a complete hunk, a blank line between hunks followed by another `@@`, or a patch body line without a final newline.

Text outside a file section (mail headers, the commit message, diffstats and the `-- ` signature of `git format-patch`) is ignored, so `git format-patch` output and concatenated mails apply. A patch that fails parsing, path containment, or hunk matching changes nothing: qpk plans every file in memory before writing. If a filesystem I/O error (`R9`, such as a read-only directory or full disk) occurs partway through writing an already-validated plan, earlier files in that plan may remain written, matching `git apply`.

Use `qpk patch remove demo patches/demo/src/value.txt` or `qpk patch remove demo fixes.patch` and reinstall to undo a registration. The patch file stays on disk. Commands modify the project manifest through the normal YAML serializer, which may reformat it. Inspect the diff before committing.
