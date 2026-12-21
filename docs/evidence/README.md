# Quickpack Q4 Adapter Evidence

`docs/evidence/qpk-adapters.json` records the expected deterministic outputs for the Quickpack Q4 package-adapter fixtures checked in CI by `scripts/test-adapters.sh` (invoked from `scripts/test-qpk-projects.sh` in both `Quicksilver CI` and `Release Quickpack`).

## What CI validates

On every run of `scripts/ci/run-test scripts/test-adapters.sh`, CI exercises two clean workspaces with repeated `--no-build` installs for both:

1. `synthetic_metal`: local path fixture with `adapters/mlx-serve-primitives.yaml` (`raw_asset`), unselected `Makefile` suppression, and a `replace:` patch that replaces `tune.txt` with `replacement.txt`.
2. `mirrored_checkout_metal`: deterministic local Git mirror exported via the `--checkout metal` (`git archive`) path with `files: [src/mlx, src/kernels]` and `adapters/mlx-serve-primitives.yaml`.

For each fixture, CI checks that the installed inventory entry count and SHA-256, synthesized manifest (`preview.yaml` / `.quickpack-adapted.yaml`) SHA-256, `THIRD_PARTY_NOTICES.md` SHA-256, and `quickpack.lock` adapter/path/digest/patch fields match `docs/evidence/qpk-adapters.json`. Any drift fails CI.

## Regenerating the evidence record

After intentionally changing adapter synthesis, lock serialization, notice generation, or the fixture inputs, build `qpk` and regenerate `docs/evidence/qpk-adapters.json`:

```sh
zig build qpk -Doptimize=ReleaseFast
scripts/ci/run-test scripts/test-adapters.sh --write-evidence
```

Review the diff in `docs/evidence/qpk-adapters.json` before committing.

## Separate manual Metal GPU run

This page owns the manual command. It runs the pinned upstream Metal primitive on a GPU host, and CI does not run it. [QUICKPACK-ADAPTERS.md](../QUICKPACK-ADAPTERS.md#execute-an-installed-metal-primitive) explains what it checks.

```sh
RUN_METAL_GPU=1 QPK_KEEP_EVIDENCE=1 scripts/ci/run-test scripts/test-adapters.sh --checkout metal "$MLX_SERVE_DIR"
```
