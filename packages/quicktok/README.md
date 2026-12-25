# quicktok

quicktok turns text into the token numbers that a language model reads, and turns numbers back into text. It also turns a chat into the exact prompt text that a model expects.

It reads the files that come with a Hugging Face model: `tokenizer.json`, the chat template, and the settings files beside them.

## When to use it

Use it in a Zig program that works with a model directly. If you use [`qsrv`](../quickserve/README.md), it already does this for you.

It supports only BPE tokenizers, and only the variants that its tests cover, for example those of the Qwen models. It has no C interface.

## Example

1. quicktok uses tokenizer code from another project. Download it once. Run these commands in the Quicksilver repository. The second one needs a network connection.

   ```sh
   zig build qpk -Doptimize=ReleaseSafe -Dprecompile-metal=false
   ./scripts/quicktok/fetch-adapter.sh
   ```

2. In an empty folder, make `build.zig.zon` and `build.zig` as the [package overview](../README.md#use-a-package-that-has-no-buildzigzon) shows. The module name is `quicktok`.
3. Make a folder `model` there with a tokenizer and a chat template. The [quickengine example](../quickengine/README.md#example) has both files: `model/tokenizer.json` and `model/chat_template.jinja`.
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

    // An OpenAI chat request becomes the text that the model expects.
    const request = try quicktok.normalizeChatRequestAlloc(gpa,
        \\{"messages":[{"role":"user","content":"Hello world"}]}
    );
    defer gpa.free(request);
    const prompt = try template.renderAlloc(gpa, request, null); // null: the template sees the current time
    defer gpa.free(prompt);

    // The template already contains the special tokens, so do not add them again.
    const tokens = try tokenizer.encodeAlloc(gpa, prompt, .{ .add_special_tokens = false, .encode_special_tokens = false });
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
| `Tokenizer` | Opens `tokenizer.json`. `encodeAlloc` makes tokens, `decodeAlloc` makes text. |
| `EncodeOptions` | Two switches that you must always set. They have no default. |
| `Tokenizer.newDecodeStream` | Decodes one token at a time. It waits until a character is complete. |
| `Template` | Opens a chat template and fills it in with `renderAlloc`. |
| `normalizeChatRequestAlloc` | Turns the body of an OpenAI chat request into the input for a template. |
| `lastErrorAlloc` | Returns more detail about an error inside a tokenizer or a template, for this thread. |

The two switches of `EncodeOptions`:

| Switch | `true` | `false` |
| --- | --- | --- |
| `add_special_tokens` | Adds the start and end tokens that the tokenizer defines. | Adds nothing. Use it for a filled-in chat template. |
| `encode_special_tokens` | Reads a special token such as `<\|end\|>` as normal characters. Use it for text from a user. | Reads it as the special token. |

`encode_special_tokens = true` protects only the tokens that `tokenizer.json` marks as special. Some models have other added tokens, for example `<think>`. quicktok still recognizes those in the text of a user.

## Errors and limits

| Error | Cause and what to do |
| --- | --- |
| `mlx_serve_text adapter not fetched`, or your own build stops because the module `quicktok` does not exist | The tokenizer code is missing. Do step 1 of the example. |
| `UnsupportedFeature` | The tokenizer or the chat request uses something that quicktok does not support. `lastErrorAlloc` names it. |
| `UnsupportedContentPart` | The chat contains an image or something else that is not text. |
| `TemplateNotFound` | The folder has no chat template, or not the one that you named. Open a template file with `Template.openFileForModelDir`. |

quicktok refuses a `tokenizer.json` of more than 64 MiB and a template of more than 1 MiB. It ignores the settings for truncation and padding in `tokenizer.json`.

## Test and dependents

Download the tokenizer code first. Then run `zig build quicktok-test -Dprecompile-metal=false` in the repository root.

quicktok needs [fsopen](../fsopen/README.md) and the downloaded code. [quickserve](../quickserve/README.md) uses it.
