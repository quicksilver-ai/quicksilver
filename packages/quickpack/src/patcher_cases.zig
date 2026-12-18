//! Static expected outcomes for the 63 patcher-class probe cases.
//! Generated from the probe table; do not edit by hand.

pub const FileSpec = struct { path: []const u8, exec: bool, bytes: []const u8 };

pub const Case = struct {
    id: []const u8,
    desc: []const u8,
    before: []const FileSpec,
    patch: []const u8,
    /// null = must refuse; non-null = expected resulting files (empty list = empty tree).
    after: ?[]const FileSpec,
};

pub const cases = [_]Case{
    .{
        .id = "C01",
        .desc = "D15: create patch over an existing file",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "keep\n" },
        },
        .patch = "--- /dev/null\n+++ b/src/v.txt\n@@ -0,0 +1 @@\n+new\n",
        .after = null,
    },
    .{
        .id = "C02",
        .desc = "zero-hunk create over an existing file",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "keep\n" },
        },
        .patch = "--- /dev/null\n+++ b/src/v.txt\n",
        .after = null,
    },
    .{
        .id = "C03",
        .desc = "git empty-file create (no ---/+++) mixed with a modify",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "diff --git a/src/e.txt b/src/e.txt\nnew file mode 100644\nindex 0000000..e69de29\ndiff --git a/src/v.txt b/src/v.txt\nindex 7898192..6178079 100644\n--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-a\n+b\n",
        .after = &.{
            .{ .path = "src/e.txt", .exec = false, .bytes = "" },
            .{ .path = "src/v.txt", .exec = false, .bytes = "b\n" },
        },
    },
    .{
        .id = "C04",
        .desc = "create with new-side marker (control: 'x' no NL)",
        .before = &.{},
        .patch = "--- /dev/null\n+++ b/src/n.txt\n@@ -0,0 +1 @@\n+x\n\\ No newline at end of file\n",
        .after = &.{
            .{ .path = "src/n.txt", .exec = false, .bytes = "x" },
        },
    },
    .{
        .id = "C05",
        .desc = "create an executable (new file mode 100755)",
        .before = &.{},
        .patch = "diff --git a/src/run.sh b/src/run.sh\nnew file mode 100755\nindex 0000000..1a2b3c4\n--- /dev/null\n+++ b/src/run.sh\n@@ -0,0 +1 @@\n+echo hi\n",
        .after = null,
    },
    .{
        .id = "D01",
        .desc = "#335: delete with non-matching '-' line",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "keep me\n" },
        },
        .patch = "--- a/src/v.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-this line does not match\n",
        .after = null,
    },
    .{
        .id = "D02",
        .desc = "#335b: zero-hunk delete of non-empty file",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "keep me\n" },
        },
        .patch = "--- a/src/v.txt\n+++ /dev/null\n",
        .after = null,
    },
    .{
        .id = "D03",
        .desc = "D1: delete no-NL file without marker",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "alpha" },
        },
        .patch = "--- a/src/v.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-alpha\n",
        .after = null,
    },
    .{
        .id = "D04",
        .desc = "D3: delete NL-terminated file with an old-side marker",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "alpha\n" },
        },
        .patch = "--- a/src/v.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-alpha\n\\ No newline at end of file\n",
        .after = null,
    },
    .{
        .id = "D05",
        .desc = "partial delete: deletes only line 1 of 2",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "one\ntwo\n" },
        },
        .patch = "--- a/src/v.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-one\n",
        .after = null,
    },
    .{
        .id = "D06",
        .desc = "correct full delete (control)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "one\ntwo\n" },
        },
        .patch = "--- a/src/v.txt\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-one\n-two\n",
        .after = &.{},
    },
    .{
        .id = "D07",
        .desc = "git empty-file delete (no ---/+++) mixed with a modify of another file",
        .before = &.{
            .{ .path = "src/e.txt", .exec = false, .bytes = "" },
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "diff --git a/src/e.txt b/src/e.txt\ndeleted file mode 100644\nindex e69de29..0000000\ndiff --git a/src/v.txt b/src/v.txt\nindex 7898192..6178079 100644\n--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-a\n+b\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "b\n" },
        },
    },
    .{
        .id = "D08",
        .desc = "CRLF delete with LF patch lines (file 'a\\r\\nb\\r\\n')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\r\nb\r\n" },
        },
        .patch = "--- a/src/v.txt\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-a\n-b\n",
        .after = null,
    },
    .{
        .id = "D09",
        .desc = "delete the only file in src/deep: are empty parent folders removed?",
        .before = &.{
            .{ .path = "src/deep/f", .exec = false, .bytes = "a\n" },
        },
        .patch = "--- a/src/deep/f\n+++ /dev/null\n@@ -1 +0,0 @@\n-a\n",
        .after = &.{},
    },
    .{
        .id = "F01",
        .desc = "git format-patch output: mail header, message, diffstat, signature",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "From 1111111111111111111111111111111111111111 Mon Sep 17 00:00:00 2001\nFrom: Dev <dev@example.com>\nDate: Wed, 17 Dec 2026 10:00:00 -0800\nSubject: [PATCH] change v\n\nBody text.\n---\n src/v.txt | 2 +-\n 1 file changed, 1 insertion(+), 1 deletion(-)\n\ndiff --git a/src/v.txt b/src/v.txt\nindex 7898192..6178079 100644\n--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-a\n+b\n-- \n2.54.0\n\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "b\n" },
        },
    },
    .{
        .id = "F02",
        .desc = "traditional multi-file patch: modify then create (tests.zig:2703 form)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "1\n2\n3\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,3 +1,3 @@\n 1\n-2\n+two\n 3\n--- /dev/null\n+++ b/src/n.txt\n@@ -0,0 +1 @@\n+new\n",
        .after = &.{
            .{ .path = "src/n.txt", .exec = false, .bytes = "new\n" },
            .{ .path = "src/v.txt", .exec = false, .bytes = "1\ntwo\n3\n" },
        },
    },
    .{
        .id = "F03",
        .desc = "diff -ruN orig new (prefixes orig/ and new/)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "diff -ruN orig/src/v.txt new/src/v.txt\n--- orig/src/v.txt\t2026-12-17 10:00:00.000000000 -0800\n+++ new/src/v.txt\t2026-12-17 10:00:01.000000000 -0800\n@@ -1 +1 @@\n-a\n+b\n",
        .after = null,
    },
    .{
        .id = "F04",
        .desc = "git diff with diff.mnemonicPrefix (i/ w/)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "diff --git i/src/v.txt w/src/v.txt\nindex 7898192..6178079 100644\n--- i/src/v.txt\n+++ w/src/v.txt\n@@ -1 +1 @@\n-a\n+b\n",
        .after = null,
    },
    .{
        .id = "F05",
        .desc = "two concatenated git format-patch mails, each with a '-- ' signature",
        .before = &.{
            .{ .path = "src/f.txt", .exec = false, .bytes = "a\n" },
            .{ .path = "src/g.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "From 1111111111111111111111111111111111111111 Mon Sep 17 00:00:00 2001\nFrom: Dev <dev@example.com>\nSubject: [PATCH 1/2] change f\n\n---\n src/f.txt | 2 +-\n\ndiff --git a/src/f.txt b/src/f.txt\nindex 7898192..6178079 100644\n--- a/src/f.txt\n+++ b/src/f.txt\n@@ -1 +1 @@\n-a\n+b\n-- \n2.54.0\n\nFrom 2222222222222222222222222222222222222222 Mon Sep 17 00:00:00 2001\nFrom: Dev <dev@example.com>\nSubject: [PATCH 2/2] change g\n\n---\n src/g.txt | 2 +-\n\ndiff --git a/src/g.txt b/src/g.txt\nindex 7898192..6178079 100644\n--- a/src/g.txt\n+++ b/src/g.txt\n@@ -1 +1 @@\n-a\n+b\n-- \n2.54.0\n\n",
        .after = &.{
            .{ .path = "src/f.txt", .exec = false, .bytes = "b\n" },
            .{ .path = "src/g.txt", .exec = false, .bytes = "b\n" },
        },
    },
    .{
        .id = "G01",
        .desc = "git rename with a hunk (rename from/to + ---/+++)",
        .before = &.{
            .{ .path = "src/x.txt", .exec = false, .bytes = "a\nb\n" },
        },
        .patch = "diff --git a/src/x.txt b/src/y.txt\nsimilarity index 50%\nrename from src/x.txt\nrename to src/y.txt\nindex 422c2b7..0ef8b1e 100644\n--- a/src/x.txt\n+++ b/src/y.txt\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n",
        .after = null,
    },
    .{
        .id = "G02",
        .desc = "git pure rename (no hunks) mixed with a modify",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
            .{ .path = "src/x.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "diff --git a/src/x.txt b/src/y.txt\nsimilarity index 100%\nrename from src/x.txt\nrename to src/y.txt\ndiff --git a/src/v.txt b/src/v.txt\nindex 7898192..6178079 100644\n--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-a\n+b\n",
        .after = null,
    },
    .{
        .id = "G03",
        .desc = "non-git diff with different old/new names ('--- a/src/x.txt' '+++ b/src/y.txt')",
        .before = &.{
            .{ .path = "src/x.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "--- a/src/x.txt\n+++ b/src/y.txt\n@@ -1 +1 @@\n-a\n+b\n",
        .after = null,
    },
    .{
        .id = "G04",
        .desc = "git mode change 644->755 with a hunk",
        .before = &.{
            .{ .path = "src/s.sh", .exec = false, .bytes = "a\n" },
        },
        .patch = "diff --git a/src/s.sh b/src/s.sh\nold mode 100644\nnew mode 100755\nindex 7898192..6178079\n--- a/src/s.sh\n+++ b/src/s.sh\n@@ -1 +1 @@\n-a\n+b\n",
        .after = null,
    },
    .{
        .id = "G05",
        .desc = "'Binary files differ' line mixed with a text modify",
        .before = &.{
            .{ .path = "src/b.bin", .exec = false, .bytes = "X\x00Y" },
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "diff --git a/src/b.bin b/src/b.bin\nindex 1111111..2222222 100644\nBinary files a/src/b.bin and b/src/b.bin differ\ndiff --git a/src/v.txt b/src/v.txt\nindex 7898192..6178079 100644\n--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-a\n+b\n",
        .after = null,
    },
    .{
        .id = "G06",
        .desc = "GIT binary patch (literal) mixed with a text modify",
        .before = &.{
            .{ .path = "src/b.bin", .exec = false, .bytes = "X\x00Y" },
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "diff --git a/src/b.bin b/src/b.bin\nindex 756dd217baa0e97eed8171ccc232b038c100e6c8..a90143b602c761f4276e6b2e9be60df047181751 100644\nGIT binary patch\nliteral 5\nMcma!Gh++r_00SZc3IG5A\n\nliteral 3\nKcma!Ghy(xuWB{@N\n\ndiff --git a/src/v.txt b/src/v.txt\nindex 78981922613b2afb6025042ff6bd878ac1994e85..61780798228d17af2d34fce4cfbdf35556832472 100644\n--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-a\n+b\n",
        .after = null,
    },
    .{
        .id = "G07",
        .desc = "copy (git copy from/to with a hunk)",
        .before = &.{
            .{ .path = "src/x.txt", .exec = false, .bytes = "a\nb\n" },
        },
        .patch = "diff --git a/src/x.txt b/src/y.txt\nsimilarity index 50%\ncopy from src/x.txt\ncopy to src/y.txt\n--- a/src/x.txt\n+++ b/src/y.txt\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n",
        .after = null,
    },
    .{
        .id = "H01",
        .desc = "header count too small: '@@ -1 +1 @@' then '-a' '+b' '+c' (extra '+c')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-a\n+b\n+c\n",
        .after = null,
    },
    .{
        .id = "H02",
        .desc = "zero trailing context mid-file (' a' '-b' '+X', file a..d): git match_end rule",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\nc\nd\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n a\n-b\n+X\n",
        .after = null,
    },
    .{
        .id = "H03",
        .desc = "-U0 insertion mid-file ('@@ -2,0 +3 @@' '+new')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\nc\nd\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -2,0 +3 @@\n+new\n",
        .after = null,
    },
    .{
        .id = "H04",
        .desc = "offset: hunk says line 1, content is at line 2",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "z\na\nb\nc\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,3 +1,3 @@\n a\n-b\n+X\n c\n",
        .after = null,
    },
    .{
        .id = "H05",
        .desc = "same file twice in one diff (two sections)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n-a\n+x\n b\n--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n x\n-b\n+y\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "x\ny\n" },
        },
    },
    .{
        .id = "H06",
        .desc = "no a/ b/ prefix ('--- src/v.txt')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
            .{ .path = "v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "--- src/v.txt\n+++ src/v.txt\n@@ -1 +1 @@\n-a\n+b\n",
        .after = null,
    },
    .{
        .id = "H07",
        .desc = "out-of-order hunks",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "1\n2\n3\n4\n5\n6\n7\n8\n9\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -8,2 +8,2 @@\n 8\n-9\n+nine\n@@ -1,2 +1,2 @@\n-1\n+one\n 2\n",
        .after = null,
    },
    .{
        .id = "H08",
        .desc = "multi-file diff, second file fails: is the first file left patched?",
        .before = &.{
            .{ .path = "src/a.txt", .exec = false, .bytes = "a\n" },
            .{ .path = "src/v.txt", .exec = false, .bytes = "v\n" },
        },
        .patch = "--- a/src/a.txt\n+++ b/src/a.txt\n@@ -1 +1 @@\n-a\n+A\n--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-nope\n+V\n",
        .after = null,
    },
    .{
        .id = "H09",
        .desc = "truncated patch: hunk wants one more context line, patch file ends (file 'x\\n\\n')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "x\n\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n-x\n+X\n",
        .after = null,
    },
    .{
        .id = "H10",
        .desc = "blank (empty) context line instead of ' '",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n\nb\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,3 +1,3 @@\n-a\n+A\n\n b\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "A\n\nb\n" },
        },
    },
    .{
        .id = "H11",
        .desc = "modify that empties the file (control)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +0,0 @@\n-a\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "" },
        },
    },
    .{
        .id = "H12",
        .desc = "garbage line between hunks, then a second hunk",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "1\n2\n3\n4\n5\n6\n7\n8\n9\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n-1\n+one\n 2\nthis is garbage\n@@ -8,2 +8,2 @@\n 8\n-9\n+nine\n",
        .after = null,
    },
    .{
        .id = "H13",
        .desc = "header count too small: '@@ -1,2 +1,2 @@' body has 3 old lines (third '-c' dropped)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\nc\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n-a\n+x\n b\n-c\n",
        .after = null,
    },
    .{
        .id = "H14",
        .desc = "new_start disagrees with old_start on repeated content (git places the hunk by new_start)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "k\nx\nk\nx\nk\nx\nk\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -3,3 +5,3 @@\n k\n-x\n+y\n k\n",
        .after = null,
    },
    .{
        .id = "H15",
        .desc = "patch file's last body line has no newline ('+beta' at end of input)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "alpha\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-alpha\n+beta",
        .after = null,
    },
    .{
        .id = "H16",
        .desc = "extra blank line after the last hunk (control)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-a\n+b\n\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "b\n" },
        },
    },
    .{
        .id = "H17",
        .desc = "blank line between two hunks of one file, then '@@' (git: fragment without header)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "1\n2\n3\n4\n5\n6\n7\n8\n9\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n-1\n+one\n 2\n\n@@ -8,2 +8,2 @@\n 8\n-9\n+nine\n",
        .after = null,
    },
    .{
        .id = "M01",
        .desc = "modify an executable file: is mode 755 kept?",
        .before = &.{
            .{ .path = "src/s.sh", .exec = true, .bytes = "a\n" },
        },
        .patch = "--- a/src/s.sh\n+++ b/src/s.sh\n@@ -1 +1 @@\n-a\n+b\n",
        .after = &.{
            .{ .path = "src/s.sh", .exec = true, .bytes = "b\n" },
        },
    },
    .{
        .id = "N01",
        .desc = "#334: no-NL file, '-alpha' M '+beta' (adds final NL)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "alpha" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-alpha\n\\ No newline at end of file\n+beta\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "beta\n" },
        },
    },
    .{
        .id = "N02",
        .desc = "#334b: 'one\\ntwo', ' one' '-two' M (drop unterminated last line)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "one\ntwo" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1 @@\n one\n-two\n\\ No newline at end of file\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "one\n" },
        },
    },
    .{
        .id = "N03",
        .desc = "strip NL: 'alpha\\n', '-alpha' '+beta' M",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "alpha\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-alpha\n+beta\n\\ No newline at end of file\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "beta" },
        },
    },
    .{
        .id = "N04",
        .desc = "A: no-NL file, '-alpha' '+beta' with no marker (hunk claims old line ends in NL)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "alpha" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-alpha\n+beta\n",
        .after = null,
    },
    .{
        .id = "N05",
        .desc = "A-ctx: 'a\\nb' (no NL), '-a' '+x' ' b' with no marker on the EOF context line",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n-a\n+x\n b\n",
        .after = null,
    },
    .{
        .id = "N06",
        .desc = "B: marker in mid-hunk after '+' ('-a' '+x' M ' b')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n-a\n+x\n\\ No newline at end of file\n b\n",
        .after = null,
    },
    .{
        .id = "N07",
        .desc = "C: marker after context line that is not EOF ('-a' '+x' ' b' M, file 'a\\nb\\nc\\n')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\nc\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n-a\n+x\n b\n\\ No newline at end of file\n",
        .after = null,
    },
    .{
        .id = "N08",
        .desc = "D: old-side marker on '-b' that is not EOF (file 'a\\nb\\nc')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\nc" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1 @@\n a\n-b\n\\ No newline at end of file\n",
        .after = null,
    },
    .{
        .id = "N09",
        .desc = "J: marker before any hunk line",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n\\ No newline at end of file\n-a\n+b\n",
        .after = null,
    },
    .{
        .id = "N10",
        .desc = "E: correct ctx marker at EOF ('-a' '+x' ' b' M, file 'a\\nb')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n-a\n+x\n b\n\\ No newline at end of file\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "x\nb" },
        },
    },
    .{
        .id = "N11",
        .desc = "ctx marker contradicts file (file 'a\\nb\\n' HAS final NL, ctx ' b' M at EOF)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n-a\n+x\n b\n\\ No newline at end of file\n",
        .after = null,
    },
    .{
        .id = "N12",
        .desc = "old-side marker contradicts file (file 'alpha\\n', '-alpha' M '+beta')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "alpha\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-alpha\n\\ No newline at end of file\n+beta\n",
        .after = null,
    },
    .{
        .id = "N13",
        .desc = "non-English marker after the last '+' line (GNU diff in de_DE)",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "alpha\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-alpha\n+beta\n\\ Kein Zeilenumbruch am Dateiende.\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "beta" },
        },
    },
    .{
        .id = "N14",
        .desc = "new-side marker in a NON-final hunk (hunk 1 of 2), file 1..9 with NL",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "1\n2\n3\n4\n5\n6\n7\n8\n9\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-1\n+one\n\\ No newline at end of file\n@@ -9 +9 @@\n-9\n+nine\n",
        .after = null,
    },
    .{
        .id = "N15",
        .desc = "new-side '+' marker on a hunk that does not reach EOF and has no trailing context",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\nc\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1 +1 @@\n-a\n+x\n\\ No newline at end of file\n",
        .after = null,
    },
    .{
        .id = "R01",
        .desc = "CRLF file, CRLF patch (' a\\r' '-b\\r' '+c\\r')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\r\nb\r\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n a\r\n-b\r\n+c\r\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\r\nc\r\n" },
        },
    },
    .{
        .id = "R02",
        .desc = "CRLF file, LF patch (' a' '-b' '+c')",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\r\nb\r\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n",
        .after = null,
    },
    .{
        .id = "R03",
        .desc = "untouched CR line elsewhere in an LF file (line 2 'b\\r'), hunk edits line 3 only",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\r\nc\n" },
        },
        .patch = "--- a/src/v.txt\n+++ b/src/v.txt\n@@ -3 +3 @@\n-c\n+z\n",
        .after = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\r\nz\n" },
        },
    },
    .{
        .id = "R04",
        .desc = "LF file, CRLF patch",
        .before = &.{
            .{ .path = "src/v.txt", .exec = false, .bytes = "a\nb\n" },
        },
        .patch = "--- a/src/v.txt\r\n+++ b/src/v.txt\r\n@@ -1,2 +1,2 @@\r\n a\r\n-b\r\n+c\r\n",
        .after = null,
    },
};
