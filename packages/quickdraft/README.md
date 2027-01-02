# quickdraft

quickdraft helps a language model produce several tokens in one step. It guesses the next tokens, and after the model has checked them, it tells you which guesses to keep.

This method is called speculative decoding. A right guess saves a model step. A wrong guess costs a little time. If the model always picks the most likely token, the text is the same as without guesses. With random sampling, the text can differ, but every token keeps the probability that the model gave it.

## When to use it

Use it when you write your own decode loop and one model step can check several tokens at once.

It does not run the model. You run the model on the guessed tokens and pass the results in. If a guess is rejected, you also remove its entries from the model's cache.

## Install with qpk

Add `quickdraft` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs. The example below uses a copy of this repository instead.

## Example

A *draft* is a set of guessed tokens. Each entry is a *node*. The first node is the last token that is already certain, so three guesses make four nodes.

Add the package to `build.zig.zon`, then import its module in `build.zig`. The [package overview](../README.md#use-a-package-from-your-project) shows both files in full.

```zig
// build.zig.zon, in .dependencies
.quickdraft = .{ .path = "../quicksilver/packages/quickdraft" },

// build.zig
const quickdraft = b.dependency("quickdraft", .{ .target = target, .optimize = optimize });
exe.root_module.addImport("quickdraft", quickdraft.module("quickdraft"));
```

`SuffixIndex` guesses from repetition: if the last four tokens appeared before, it guesses what followed them.

```zig
const std = @import("std");
const quickdraft = @import("quickdraft");

pub fn main(init: std.process.Init) !void {
    var index = quickdraft.SuffixIndex.init(init.gpa);
    defer index.deinit();

    // The text so far is 3 4 5 6 7 8 9 3 4 5 6. Add all of it except the last token, 6.
    try index.extend(&.{ 3, 4, 5, 6, 7, 8, 9, 3, 4, 5 });

    // Start after 6 and guess at most 3 tokens. At least 4 tokens must have appeared before.
    // They did: 3 4 5 6 was followed by 7 8 9.
    var draft: quickdraft.TreeDraft = undefined;
    const match = try index.copyAheadTree(6, 3, 4, &draft);
    std.debug.print("guessed {d} tokens\n", .{if (match) |m| m.draft.len else 0});

    // Run the model once on 6 7 8 9. Suppose it predicts these next tokens.
    const predicted = [_]i32{ 7, 8, 1, 2 };
    const result = try quickdraft.verifyGreedy(&draft, &predicted);
    std.debug.print("accepted {d} of them, new tokens {any}\n", .{ result.draftAcceptedCount(), result.emittedTokens() });
}
```

It prints:

```text
guessed 3 tokens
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
    // NULL, 0: no end-of-text tokens. 16: at most 16 new tokens.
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

[include/quickdraft.h](include/quickdraft.h) declares every C function.

## Main types and functions

| Name | What it does |
| --- | --- |
| [`TreeDraft`](src/tree.zig) | A draft. It is a line, or a tree with several guesses for one position. It also makes the attention mask for the model. |
| [`SuffixIndex`](src/lookup.zig) | Guesses from repeated text. It needs no second model. |
| [`DFlash2Controller`](src/drafters.zig) | Makes a draft from the output of a separate draft model. |
| [`MtpController`](src/drafters.zig) | Makes a draft from extra outputs of the same model. |
| [`verifyGreedy`](src/verify.zig) | Keeps the guesses that equal the model's choice. |
| [`verifyGreedyWithOptions`](src/verify.zig) | The same, but it also stops at the end of the text and at a token limit. |
| [`verifyStochasticFullVocab`](src/verify.zig) | Checks guesses for random sampling. |
| [`verifyTreeStochasticLazy`](src/verify.zig) | The same, but it asks for the probabilities of a node only when it needs them. Its modes `.typical` and `.tokenv3` can accept other guesses, and then the tokens do not keep the probabilities of the model. |
| [`RoundSession`](src/session.zig) | Runs the bookkeeping of one request. It plans each step, counts the tokens, and stops at the end of the text or at a limit. |
| [`SpecPlanner`](src/planner.zig) | Decides how many tokens to guess, from past hits and step times. |
| [`RoundController`](src/rounds.zig) | Picks a normal step, a copy of earlier text or a draft from the model, whichever gives the most tokens per millisecond. |
| [`BatchDraftPool`](src/drafters.zig) | Keeps the state of the requests that share a model step. If they do not all fit into one, pack them in several groups, each with its own list. |

## How it works

```mermaid
flowchart LR
    draft[Guess tokens] --> run[Run your model once on all guesses]
    run --> verify[Verify]
    verify -->|tokens to keep| out[Output]
    verify -->|rows to keep| cache[Trim the cache]
    cache --> draft
```

Verification starts at the first node and follows the guesses as long as the model agrees. It then adds one token from the model itself, unless an accepted guess ends the text. So a step gives at least one token, unless you set the token limit to 0.

If a draft is a tree, the accepted rows in the cache may not be next to each other. In that case `kv_compact_needed` is true, and you must move the rows in `acceptedNodes()` together.

## Errors and limits

| Error | Cause | What to do |
| --- | --- | --- |
| `InvalidShape` | You passed fewer predictions than the draft has nodes. | Pass one per node, including the first. |
| `InvalidProposal` | The probabilities of the draft model are missing, negative or not a number. Or they do not add up to 1, or are 0 for a guessed token. Or you passed probabilities with `.point_mass`. | Pass the probabilities that the guesses came from, with `.q_rows`. |
| `ScratchTooSmall` | The vocabulary has more than 4,096 tokens and no buffer, or the buffer is too small. | Pass a buffer with one `f32` per token. |
| `InvalidConfig` | A setting is out of range. | Use 1 to 512 nodes for a draft, 2 to 512 for `block_size`, and 1 to 65534 requests for a pool. |
| `StaleSlot` | The request has left the pool. | Add the request again with `registerSlot`. Use the handle that it returns, which is the new ID of the request. |
| `InvalidState` | The pool got a call in the wrong order, or a draft whose first node is not the last certain token of the request. | For each request, call `packTrees`, verify, then `commitSingleSlot`. Attach the `DFlash2Controller` or `MtpController` before you add its requests. Remove a request when its commit result has `finished` set. |
| `InvalidState` from `RoundSession` | You commit a step that `planRound` did not return, or the request has ended. | Commit each plan once, and do not change it. To drop a plan, call `clearPendingPlan`, then commit a normal step. |

A draft holds at most 512 nodes, and a pool at most 65534 requests.

## Test and dependents

Run `zig build quickdraft-test -Dprecompile-metal=false` in the repository root.

quickdraft needs [qslifecycle](../qslifecycle/README.md), and [quickdevice](../quickdevice/README.md) for the error handling of the C interface. No other package in this repository uses it yet.
