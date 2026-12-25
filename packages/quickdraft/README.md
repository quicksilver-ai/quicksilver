# quickdraft

quickdraft helps a language model produce several tokens in one step. It guesses the next tokens, and after the model has checked them, it tells you which guesses to keep.

This method is called speculative decoding. A guess that turns out right saves a model step. A wrong guess never changes the text that the model produces with the same rule for picking tokens.

## When to use it

Use it when you write your own decode loop and one model step can check several tokens at once.

It does not run the model. You run the model on the guessed tokens and pass the results in. If a guess is rejected, you also remove its entries from the model's cache.

## Example

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md#use-a-package-from-your-project) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.quickdraft = .{ .path = "../quicksilver/packages/quickdraft" },

// build.zig
const quickdraft = b.dependency("quickdraft", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("quickdraft", quickdraft.module("quickdraft"));
```

`NgramDrafter` guesses from repetition: if the last tokens appeared before, it proposes what followed them.

```zig
const std = @import("std");
const quickdraft = @import("quickdraft");

pub fn main(init: std.process.Init) !void {
    var ngram = try quickdraft.NgramDrafter.init(init.gpa, 2, 4, 10);
    defer ngram.deinit();

    // The text so far. Its last two tokens, 5 6, appeared before, followed by 7 8 9.
    const text = [_]i32{ 5, 6, 7, 8, 9, 5, 6 };
    try ngram.ingestTokens(&text);

    var draft: quickdraft.TreeDraft = undefined;
    const match = try ngram.draftTree(6, &text, 3, &draft);
    std.debug.print("drafted {d} tokens\n", .{match.len});

    // Run the model once on 6 7 8 9. Suppose it predicts these next tokens.
    const predicted = [_]i32{ 7, 8, 1, 2 };
    const result = try quickdraft.verifyGreedy(&draft, &predicted);
    std.debug.print("accepted {d} of them, new tokens {any}\n", .{ result.draftAcceptedCount(), result.emittedTokens() });
}
```

It prints:

```text
drafted 3 tokens
accepted 2 of them, new tokens { 7, 8, 1 }
```

The guesses 7 and 8 were right. The model wanted 1 instead of 9, so 1 is the third new token. One model step produced three tokens.

### From C

Build the library in `packages/quickdraft`:

```sh
zig build --prefix ~/quickdraft
```

```c
// main.c
#include <stdio.h>
#include "quickdraft.h"

int main(void) {
    if (qd_check_abi(QD_ABI_VERSION) != QD_OK) { fprintf(stderr, "%s\n", qd_last_error()); return 1; }

    // The drafter guessed 7 8 9 after token 6. The model predicts 7, 8 and then 1.
    int32_t drafted[] = {7, 8, 9};
    int32_t predicted[] = {7, 8, 1, 2};
    QdTree *tree = qd_tree_create();
    QdVerifyResult result;
    if (!tree || qd_tree_from_linear(tree, 6, drafted, 3) != QD_OK ||
        qd_verify_greedy(tree, predicted, 4, NULL, 0, 16, &result) != QD_OK) {
        fprintf(stderr, "%s\n", qd_last_error());
        return 1;
    }
    for (uint32_t i = 0; i < result.emitted_len; i++) printf("%d ", result.emitted_tokens[i]);
    printf("\n");
    qd_tree_destroy(tree);
    return 0;
}
```

```sh
$ zig cc main.c -I ~/quickdraft/include ~/quickdraft/lib/libquickdraft.a -o demo && ./demo
7 8 1
```

[include/quickdraft.h](include/quickdraft.h) describes every C function.

## Main types and functions

| Name | What it does |
| --- | --- |
| [`TreeDraft`](src/tree.zig) | The guesses. They form a line or a tree with several candidates per position. It also makes the attention mask for the model. |
| [`NgramDrafter`](src/drafters.zig) | Guesses from repeated text. It needs no second model. |
| [`DFlash2Controller`, `MtpController`](src/drafters.zig) | Turn the output of a separate draft model into a `TreeDraft`. |
| [`verifyGreedy`](src/verify.zig) | Keeps the guesses that equal the model's choice. |
| [`verifyStochasticFullVocab`](src/verify.zig) | The same for random sampling. It keeps the probabilities of the model unchanged. |
| [`SpecPlanner`](src/planner.zig) | Decides how many tokens to guess, from past hits and step times. |
| [`BatchDraftPool`](src/drafters.zig) | Keeps the state of up to 64 requests that share one model step. |

## How it works

```mermaid
flowchart LR
    draft[Guess tokens] --> run[Run your model once on all guesses]
    run --> verify[Verify]
    verify -->|tokens to keep| out[Output]
    verify -->|rows to keep| cache[Trim the cache]
    cache --> draft
```

The first node of a draft is the last token that is already certain. Verification starts there and follows the guesses as long as the model agrees. It always adds one token from the model itself. So a step gives at least one token, unless you set the limit for new tokens to 0.

## Errors and limits

| Error | Cause |
| --- | --- |
| `InvalidShape` | You passed fewer predictions than the draft has nodes. Pass one per node, including the first. |
| `InvalidProposal` | The probabilities of the draft model are missing, do not add up to 1, or are 0 for a guessed token. |
| `ScratchTooSmall` | The vocabulary has more than 4,096 tokens. Pass a buffer with one `f32` per token. |
| `InvalidConfig` | A setting is out of range. `NgramDrafter` matches 1 to 16 tokens. |
| `StaleSlot` | The request has left the pool. |

A draft holds at most 512 nodes, and a pool at most 64 requests.

## Test and dependents

Run `zig build quickdraft-test -Dprecompile-metal=false` in the repository root.

quickdraft needs [qslifecycle](../qslifecycle/README.md), and [quickdevice](../quickdevice/README.md) for the error handling of the C interface. No other package in this repository uses it yet.
