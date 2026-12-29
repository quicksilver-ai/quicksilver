# Quicksilver YAML Subset (`packages/qsyaml`)

**Status:** reference page for quicksilver-ai/quicksilver main, checked against f10e2ef7 on 2026-12-21.

`packages/qsyaml` is the single YAML parser for all Quicksilver product code and repository tooling. It parses a strict, documented subset of YAML 1.1/1.2 with zero C dependencies (`std`-only) and refuses everything outside the subset. Every accepted input produces identical parse events and scalar values under the `libyaml` C library and Ruby's Psych parser of every admitted CI runner. The CI oracle checks this.

Scripts in other languages parse YAML through the `qsyaml-to-json` command (`packages/qsyaml/src/json_cli.zig`, built by `zig build qsyaml-to-json`). It reads one document from stdin and writes JSON with the same typing rules. For example, `scripts/check-workflow-pipefail.rb` parses each workflow file this way and has no YAML parser of its own. The exception is the parser's own test oracle (`packages/qsyaml/oracle.rb`), which uses Ruby's Psych on purpose to compare results.

The table below is kept byte-identical to the module doc comment in `packages/qsyaml/src/qsyaml.zig` (enforced by `qsyaml-doc-parity-test`).

## Normative Subset Table

| Topic | Accept | Refuse |
|---|---|---|
| Bytes | Valid UTF-8. A UTF-8 BOM (`EF BB BF`) only at byte 0. LF (`\n`), or CRLF (`\r\n`); line numbers count LF. | Invalid UTF-8, NUL (`\x00`), other C0 controls, DEL (`\x7F`), C1 controls (including NEL `U+0085`), `U+2028`, `U+2029` (raw or escaped). A lone CR (`\r`). A BOM after byte 0. |
| Tabs | Only inside single- or double-quoted scalars. | A tab anywhere else: indentation, after `key:`, before `#`, inside comments, plain scalars, or block scalars. |
| Documents | One document. Leading comments or blank lines, then an optional `---` alone on its line (with optional trailing comment). | `...`, a second `---`, non-comment content after `---`, `%` directives. |
| Empty input | None. | Empty, blank-only, comment-only, or `---`-only input. |
| Block maps | `key: value`, or `key:` followed by a deeper block. All sibling keys of one map sit at the same column. | A sibling at another column. A line deeper than a scalar entry. |
| Block lists | `- item` deeper than its key, or at the key's column (indentless). `- - x`. `- k: v`. | An item at another column than its siblings. |
| Keys | Single-line plain or quoted scalars; plain keys follow the string scalar rule. | Empty keys, flow collection keys, `?` explicit keys, `<<` merge keys. Duplicate keys after unquoting, in block and flow maps. |
| Empty value | `key:` with no deeper block produces `Null`. | Typed getters decide where `Null` is permitted. |
| Flow | `[a, b]` and `{k: v}` on one line, nested. Quoted flow keys allow `"k":v`; plain flow keys require space/`,`/`}` after `:`. | Any line break inside, empty items (`[a,,b]`, `[,a]`), trailing commas (`[a,]`, `{a: 1,}`), implicit maps in sequences (`[k: v]`), colons inside plain flow scalars, and anything other than a `#` comment after the close. |
| Double quotes | `\" \\ \/ \b \f \n \r \t \uXXXX`. | Any other escape (`\0`, `\x`, `\a`, `\v`, `\e`, `\N`, `\_`, `\L`, `\P`, `\U`, etc.), `\u0000`, surrogates `D800–DFFF` (including pairs), forbidden control/separator escapes, line breaks, missing or escaped closing quote, non-comment text after closing quote. |
| Single quotes | `''` literal single-quote escape. | Line breaks, missing closing quote, non-comment text after closing quote. |
| Plain scalars | One line, ended by ` #` or end of line, trailing spaces trimmed. | First character from `` - ? : , [ ] { } # & * ! \| > ' " % @ ` `` (`-` followed by non-space is allowed). `: ` inside or trailing `:` in a plain scalar. Multi-line plain scalars. |
| Block scalars | `\|` and `>` with optional chomping indicator (`-`, `+`), always decoded as string scalars. | Explicit indentation digits (`\|2`), non-comment trailing text on header line, tabs anywhere in the block scalar, or non-string decode. |
| Other YAML | None. | Anchors (`&`), aliases (`*`), tags (`!`). |
| Limits | Nesting depth up to `Limits.max_depth` (default 32; block and flow levels counted together). Input size up to `Limits.max_bytes` (default 4 MiB). | Anything over either limit. |

Errors report 1-based line number (counting LF) and 1-based byte column (counted after an optional leading BOM), plus the key name for schema errors.

## Scalar Typing Rules

`qsyaml.parse` returns untyped `Scalar{text, style, line, col}` nodes alongside `Map`, `List`, and `Null`. Typed decoders enforce:

- **Null:** `Null` node (empty value) or a plain scalar `null` or `~`. Each getter states whether the key may be absent and whether `Null` is allowed:
  - `get*`: key required, refuses `Null`.
  - `getOptional*`: key may be absent, refuses `Null`.
  - `getNullable*`: key required, allows `Null`.
  - `getOptionalNullable*`: key may be absent, allows `Null`. Only the string getter has this form (`getOptionalNullableString`).
- **Integer:** plain ASCII digits only (no sign, no leading zero except `0`, no `_`), range-checked to the target integer type.
- **Boolean:** plain `true` or `false` only (lowercase).
- **String:** any quoted (`single`/`double`) or block (`literal`/`folded`) scalar, or any plain scalar that `isTypedPlainScalar` in `qsyaml.zig` does not type as a non-string. That function follows YAML 1.1, the YAML 1.2 core schema and Psych's scalar scanner. String fields and plain map keys refuse the plain values it types, so these values must be quoted. Examples:
  - `yes`/`no`/`on`/`off`/`y`/`n`/`true`/`false`/`null`/`~` in any case;
  - integers with a sign, a leading `0`, `_`, commas (`1,000`), `0x`, `0o` or `0b`, and sexagesimal values such as `1:30`;
  - floats such as `1.5`, `1e3`, `.5`, `.inf` and `.nan`;
  - ISO timestamps (`YYYY-MM-DD...`);
  - Psych symbols such as `:foo` or `:1`;
  - `<<` and `=`.
- **Quoting (`writeScalar`):** quotes every key and value that the rules above would type as non-string or refuse in plain form. `writeFlowScalar` does the same for an item inside `[...]` or `{...}`, where the parser refuses more.
