# quicktok

quicktok turns text into the token numbers that a language model reads, and turns numbers back into text. It also turns a chat into the exact prompt text that a model expects.

It reads the files that come with a Hugging Face model: `tokenizer.json` or `tiktoken.model`, the chat template, and the settings files beside them.

## When to use it

Use it in a Zig program that works with a model directly. If you use [`qsrv`](../quickserve/README.md), it already does this for you.

It supports only BPE tokenizers, and only the variants that its tests cover, for example those of the Qwen models. It has no C interface.

## Install with qpk

Add `quicktok` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The example below uses a copy of this repository instead.

## Example

1. quicktok uses tokenizer code from another project. Download it once. Run these commands in the Quicksilver repository. The second one needs a network connection.

   ```sh
   zig build qpk -Doptimize=ReleaseSafe -Dprecompile-metal=false
   ./scripts/quicktok/fetch-adapter.sh
   ```

2. In an empty folder, make `build.zig.zon` and `build.zig` as the [package overview](../README.md#use-a-package-that-has-no-buildzigzon) shows. The module name is `quicktok`. quicktok has its own `build.zig.zon`, but in a copy of the repository only the build of the whole repository finds the downloaded code.
3. Make a folder `model` there with a tokenizer and a chat template. The [quickengine example](../quickengine/README.md#example) makes both files: `model/tokenizer.json` and `model/chat_template.jinja`.
4. Save this program as `main.zig` and run `zig build run`.

```zig
const std = @import("std");
const quicktok = @import("quicktok");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const folder = "model"; // has tokenizer.json and chat_template.jinja

    var tokenizer = try quicktok.Tokenizer.openModelDir(init.io, gpa, folder);
    defer tokenizer.deinit();
    var template = try quicktok.Template.openModelDir(gpa, folder, null); // null: the default template
    defer template.deinit();

    // An OpenAI chat request becomes the prompt spans that preserve template vs client origins.
    const request = try quicktok.normalizeChatRequestAlloc(gpa,
        \\{"messages":[{"role":"user","content":"Hello world"}]}
    );
    defer gpa.free(request);
    var prompt = try template.renderSpansAlloc(gpa, request, null); // null: the template sees the current time
    defer prompt.deinit(gpa);

    // The template already emits the special tokens; encodeSpansAlloc recognizes them only where
    // their byte origin allows so untrusted request text cannot inject control token IDs.
    const tokens = try tokenizer.encodeSpansAlloc(gpa, &prompt, .{ .add_special_tokens = false, .encode_special_tokens = false });
    defer gpa.free(tokens);
    const text = try tokenizer.decodeAlloc(gpa, tokens, true); // true: leave out special tokens
    defer gpa.free(text);
    std.debug.print("{any}\n{s}\n", .{ tokens, text });
}
```

It prints:

```text
{ 21, 7, 13, 6, 14, 5, 11 }
Hello world
```

## Main types and functions

All of them are in [src/root.zig](src/root.zig).

| Name | What it does |
| --- | --- |
| `Tokenizer` | Opens `tokenizer.json`. `encodeSpansAlloc` encodes chat prompts with origin isolation, `encodeAlloc` encodes raw text, `decodeAlloc` makes text. |
| `EncodeOptions` | Two switches that you must always set. They have no default. |
| `Tokenizer.newDecodeStream` | Decodes one token at a time. It waits until a character is complete. Text that it returned never changes. For broken byte tokens the text can therefore differ from `decodeAlloc`. |
| `Template` | Opens a chat template and fills it in with `renderSpansAlloc` (or `renderAlloc` for text inspection only). |
| `RenderedSpans` | Rendered chat prompt text plus per-byte `Origin` runs (`.template`, `.assistant`, `.input`). |
| `normalizeChatRequestAlloc` | Turns the body of an OpenAI chat request into the input for a template. |
| `lastErrorAlloc` | Returns more detail about an error inside a tokenizer or a template, for this thread. |

### Chat origin isolation (`renderSpansAlloc` + `encodeSpansAlloc`)

Chat callers must pair `Template.renderSpansAlloc` with `Tokenizer.encodeSpansAlloc` (never flat `renderAlloc` + `encodeAlloc`). Client input (`user`, `system`, `developer`, `tool` results, `tools` definitions, and `chat_template_kwargs`) carries `.input` origin: every `special: true` token and every non-whitespace `special: false` added token stays literal text, because models such as DeepSeek-V3 mark turn boundaries (`<｜User｜>`, `<｜Assistant｜>`) and tool delimiters with `special: false`. Pass tool results in `role: "tool"` messages so the template itself writes `<tool_response>` markers with `.template` origin. Prior `role: "assistant"` messages carry `.assistant` origin: `special: true` tokens stay blocked, while `special: false` added tokens (such as `<think>` and `<tool_call>`) keep their token IDs so multi-turn history matches generated output and hits the prefix cache.

The two switches of `EncodeOptions`:

| Switch | `true` | `false` |
| --- | --- | --- |
| `add_special_tokens` | Adds the start and end tokens that the tokenizer defines. | Adds nothing. Use it for a filled-in chat template. |
| `encode_special_tokens` | Reads `special: true` tokens as normal characters (for raw text via `encodeAlloc`; refused by `encodeSpansAlloc`). | Recognizes special tokens (origin-gated in `encodeSpansAlloc`). |

## Errors and limits

| Error | Cause and what to do |
| --- | --- |
| `mlx_serve_text adapter not fetched`, or your own build stops because the module `quicktok` does not exist | The tokenizer code is missing. Do step 1 of the example. |
| `UnsupportedFeature` | The tokenizer or the chat request uses something that quicktok does not support. `lastErrorAlloc` names it. |
| `UnsupportedContentPart` | The chat contains an image or something else that is not text. |
| `TemplateNotFound` | The folder has no chat template, or not the one that you named. Open a template file with `Template.openFileForModelDir`. |

quicktok refuses a `tokenizer.json` of more than 64 MiB and a template of more than 1 MiB. It ignores the settings for truncation and padding in `tokenizer.json`.

### tiktoken.model

Without a `tokenizer.json`, `Tokenizer.openModelDir` reads `tiktoken.model` (at most 32 MiB). `tokenizer_config.json` must have the split regex (`pretokenize_regex`, one of those that quicktok supports) and the special tokens (`added_tokens_decoder`). quicktok refuses a folder without them, because a guess gives wrong token IDs without an error. The text is not normalized, as in tiktoken.

quicktok knows only the special tokens that `added_tokens_decoder` names. The tokenizer of Qwen4 also has the names `<|reserved_token_N|>` for the IDs after them; these come from its Python code, and quicktok treats them as plain text.

### Tool-call parsing rules and limits

`parseToolCallsFromContentAlloc` returns a tool call only when its name and arguments were read to completion (`whole` or `repaired`, or `open` for an unclosed parameter-list format when the model ended generation naturally rather than via `max_tokens` or a client `stop` string). Cut or unreadable calls — including arguments nested deeper than 128 container levels — are never handed out as tool calls; their text stays in `content` in source order with the true `finish_reason`.

- **Difference from upstream `mlx-serve`:** `mlx-serve` salvages cut tool calls as `name` with `{}` (or completed parameters before the cut) so clients can nudge the model. `quicktok` intentionally returns cut and unreadable calls as plain text instead, so tools with optional parameters cannot execute with invented arguments.
- **Known limit for unquoted parameter-list formats:** Qwen XML (`<parameter=k>v</parameter>`), DSML, Muse ATEM (`<atem:parameter>`), bare `<invoke>`, and MiniCPM5 (`<param>`) do not quote parameter values. A closing tag inside a value belongs to the value if no other parameter and no end of the call follows it. A value that contains a complete example call with all its closing tags cannot be told apart from the real end (MiniCPM5 CDATA payloads are an exception and preserve literal closing tags). Formats with quoted strings (Hermes JSON, Mistral, Inkling, Harmony, `<ctrl3>`, Gemma 4, Pythonic) scan closing markers outside quoted strings.

### GGUF metadata loading

When `model_dir` has no `tokenizer.json` and no `tiktoken.model`, or no chat template file, `Tokenizer.openModelDir` and `Template.openModelDir` fall back to reading `tokenizer.ggml.*` and `tokenizer.chat_template` (plus `tokenizer.chat_template.<variant>`) directly from the directory's `.gguf` file via `quickformats.GgufFile` (metadata-only parse capped at 64 MiB / 65,536 KV entries / 1,048,576 vocab tokens; synthesized JSON capped at 64 MiB). Direct single-file entrypoints (`openGgufBytes`, `openGgufFile`) are also provided. `mmproj` files and hidden dotfiles are skipped; multi-shard sets (`<stem>-00001-of-0000N.gguf`) pick shard 1 and fail with its name if it is missing, while multiple unrelated `.gguf` files fail closed.

If the directory holds both kinds of files, one rule decides for each fact:
- **Tokenizer:** `tokenizer.json`, else `tiktoken.model`, else the GGUF.
- **Chat templates:** if there is any Hugging Face template, all of them come from there, named ones such as `tool_use` too. Else all come from the GGUF.
- **Special tokens for the template:** `tokenizer_config.json` and `special_tokens_map.json`. If they give none, or if the template came from the GGUF, the GGUF fills in the missing ones.

A GGUF that none of these needs is not opened, so a broken one does no harm. If it would only fill in special tokens beside a `tokenizer.json` and cannot be read, `Template.notice` says which tokens the template will miss.

Supported GGUF tokenizer pipelines (unknown `tokenizer.ggml.model` or `tokenizer.ggml.pre`, including `"default"` on `"gpt2"`, fail closed with `UnsupportedFeature`):
- `gpt2` with `pre` in `{"qwen2", "qwen35", "smollm", "gpt-2"}` (uses `tokenizer.ggml.normalizer.nfc` when present, defaulting to NFC for `qwen2`/`qwen35`).
- `llama` (SentencePiece BPE, using explicit `tokenizer.ggml.merges` or score-ranked merges derived from `tokenizer.ggml.scores`).

**Known differences when loading from a GGUF file instead of `tokenizer.json`:**

When both `tokenizer.json` and a `.gguf` file exist in `model_dir`, `tokenizer.json` always wins. If you need exact Hugging Face `tokenizer.json` behavior for the tokens below, place `tokenizer.json` next to the `.gguf` model file.

| Tokens | Why they differ in GGUF | What a user notices |
| --- | --- | --- |
| Qwen3 / Qwen3.5 6 fill-in-the-middle tokens (`<\|fim_prefix\|>`, `<\|fim_middle\|>`, `<\|fim_suffix\|>`, `<\|fim_pad\|>`, `<\|repo_name\|>`, `<\|file_sep\|>`) | `convert_hf_to_gguf.py` marks `<\|...\|>` added tokens as GGUF `CONTROL` (type 3), whereas Hugging Face `tokenizer.json` marks them `special: false`. | Decoded text with `skip_special_tokens = true` omits them; typed text containing their names stays plain text (and `encodeSpansAlloc` blocks them in `.assistant` spans). Model tags `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` remain `USER_DEFINED` (type 4) and match `tokenizer.json`. |
| Qwen3.5 7 audio/TTS tokens (`<\|audio_start\|>`, `<\|audio_end\|>`, `<tts_pad>`, `<tts_text_bos>`, `<tts_text_eod>`, `<tts_text_bos_single>`, `<\|audio_pad\|>`) | `convert_hf_to_gguf.py` imports them from `tokenizer_config.json` as GGUF `CONTROL` (type 3), whereas `tokenizer.json` omits them from `added_tokens`. | Treated as `CONTROL` (`special: true`): omitted when `skip_special_tokens = true`, and typed text with those names stays plain text. |
| ByteLevel models duplicating specials in `model.vocab` (e.g. SmolLM2) | GGUF `CONTROL`/`USER_DEFINED` entries are emitted in `added_tokens` rather than base `model.vocab`. | `vocabSize(false)` excludes added tokens on the GGUF route; `vocabSize(true)` and all encoded/decoded token IDs match `tokenizer.json`. |

## Test and dependents

Download the tokenizer code first. Then run `zig build quicktok-test -Dprecompile-metal=false` in the repository root.

quicktok needs [fsopen](../fsopen/README.md), [qsgate](../qsgate/README.md), [quickformats](../quickformats/README.md), [qsyaml](../qsyaml/README.md), and the downloaded code. [quickserve](../quickserve/README.md) uses it.
