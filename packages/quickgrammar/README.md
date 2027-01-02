# quickgrammar

quickgrammar keeps the answer of a language model inside a JSON Schema. Before each token, it says which tokens the model may not choose. The answer is then valid JSON of that schema, if the model reaches the end of it.

## When to use it

Use it when you write an engine that should support `response_format` of `qsrv`. `qsrv` uses it too, to refuse a schema before the request starts.

It works on the CPU and knows no model. Your engine applies the result to its logits.

## Install with qpk

Add `quickgrammar` to your `qpk` project as the [package overview](../README.md#name-a-package-in-quickpackyaml) shows. `qpk` also installs the packages that it needs.

## Use

1. Build one `TokenTable` for each opened model, from the text of each token and the number of logits. Give `null` for special and added tokens. All requests share the table.
2. For each request, call `Schema.parse` with the text of the schema, or with `null` for any JSON object. If it returns `SchemaRefused`, the `Detail` says why.
3. Make a `Constraint` from the table, the schema, the token that ends the thinking, and the stop tokens.
4. Before each token, call `suppress`. It marks each logit that is forbidden.
5. After each token, call `advance` with the token that you took.

If `suppress` or `advance` returns an error, end the request as failed. Do not go on without the mask.

The table and the schema must live longer than the `Constraint`. The tests in [constraint.zig](src/constraint.zig) show a complete request.

## Which schemas work

| Part of the schema | Support |
| --- | --- |
| `type`, `properties`, `required`, `additionalProperties`, `items`, `enum`, `const` | Enforced |
| `minLength`, `maxLength`, `minItems`, `maxItems` | Enforced |
| `$ref` to a place in the same schema, `$defs`, `definitions` | Enforced |
| `anyOf`, `oneOf`, a list of types | Enforced if the first character of the value shows which option it is, for example a string or `null` |
| `title`, `description`, `default`, `examples`, `deprecated`, `readOnly`, `writeOnly`, `$comment`, `$schema` | Allowed, without effect |
| Everything else, for example `pattern`, `format`, `minimum`, `maximum`, `allOf` | Refused by name |

Three rules differ from what you may expect:

- An object without `additionalProperties` allows no other properties.
- An object needs `properties` or `additionalProperties`.
- Beside `$ref`, `anyOf` or `oneOf`, only `$defs`, `definitions` and the parts without effect are allowed.

A definition counts only if a `$ref` uses it.

A schema may have 64 KB of text, 64 levels and 4096 parts.

## Test and dependents

Run `zig build test` in this folder.

quickgrammar needs [qsyaml](../qsyaml/README.md), for its strict JSON reader. [quickserve](../quickserve/README.md) uses it. Most of its code comes from Sushi, under the MIT license: see [NOTICE](NOTICE).
