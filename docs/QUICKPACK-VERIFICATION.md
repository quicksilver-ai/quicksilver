# Quickpack verification

[Quickpack epic](QUICKPACK-EPIC.md) · [Support and layout](QUICKPACK-SUPPORT.md)

**Status:** reference page for quicksilver-ai/quicksilver main, checked against cc360cf3 on 2026-12-21. We checked when the CI jobs run against f89d10e0 on 2026-12-26.

This page names the main commands that check Quickpack and Quickdevice behavior. The workflow files are the full record of what runs: [ci.yml](../.github/workflows/ci.yml) and [release-qpk.yml](../.github/workflows/release-qpk.yml). Each entry point names the suites it runs, so this page does not list them.

## CI

[ci.yml](../.github/workflows/ci.yml) runs these entry points:

- `zig build test` runs the Zig unit tests, which include `packages/quickpack/src/tests.zig` and `packages/quickdevice/src/tests.zig`.
- In `packages/quickdevice`, `zig build test cli` runs the package's own tests and builds its CLI. `test-selection.py` then checks recipe selection through that CLI. It uses paths relative to `packages/quickdevice`.
- `scripts/test-qpk-projects.sh` runs the shell and Python fixture suites against the built `qpk`.
- `scripts/test-qpk-release-dry-run.sh` runs the release steps against the built `qpk` and `quickdevice` without publishing anything. It runs in its own job, `quickpack-release-linux`, wherever the `quickpack-linux` job (patcher differential suite, below) runs, except on pull requests that are not a merge batch. Those run it only with the label `full-linux`. Into a `batch/**` branch they must also change Quickpack or a release file (`RELEASE_DRY_RUN_GLOBS` in `scripts/ci/ci-path-router.py`).
- `scripts/test-qpk-own-archives.sh` runs `qpk licenses` on every file of the repository, in the same job. Then it runs `qpk publish --check` on the real source of each package without `publish: false`. It packs the last commit and needs the network.
- `scripts/test-qpk-init-template.py` makes a project from each `qpk init` template. It builds the project once against this repository and once with the Quicksilver commit that the template pins, which needs the network. That commit must contain the previous `qpk` release, so a pull request with a new `qpk` version must move it (`TEMPLATE_QUICKSILVER_COMMIT` in `packages/quickpack/src/project_init.zig`). With a `qsrv`, it also runs `qsrv check-abi` and one request. The Quicktok workflow does this on both Linux hosts, `zig build quickserve-test` on a Mac, and a release with its own `qsrv`.
- `scripts/check-qpk-recovery.sh` builds the fault-injection binary `qpk-fault-cli`. It then runs `scripts/test-qpk-recovery.sh` with it.
- `scripts/test-package-qpk.sh --native` checks the native Quickpack package.
- `scripts/test-qpk-acceptance.sh` runs the acceptance flow and writes the receipt that [QUICKPACK-SUPPORT.md](QUICKPACK-SUPPORT.md) describes.
- The patcher differential suite, `scripts/test-qpk-patch-differential.py`, runs in the `quickpack-linux` CI job. That job runs on pushes to `main` and `ci-batch/**`, in the merge queue, on the daily schedule, on every merge batch, and on every pull request into `main` with the label `full-linux`. A pull request that changes only documentation that no other file refers to never runs it. Any other pull request runs it when its paths call for it: Quickpack and `fsopen` paths, any `quickpack.yaml`, core and CI paths such as `build.zig`, `.github/**` and `scripts/ci/**`, documentation that another file refers to, and any path that the router does not know. A draft does not run it. A push to `main` skips it when the merge commit has the same tree as the head of the one pull request it merged, that pull request contained the files of `main`, and the first attempt of one of its runs passed the whole Linux set. This skip applies only while the Mac jobs are off (repository variable `MAC_CI` is not `on`). A scheduled run skips it on a commit that an earlier scheduled run passed. `scripts/ci/ci-path-router.py` makes these decisions. It compares each generated case with strict `git apply -p1`. It drives the patcher through `zig build qpk-patch-probe`, an executable that the release does not ship.

## Release workflow

[release-qpk.yml](../.github/workflows/release-qpk.yml) runs these entry points:

- `zig build quickpack-test` and `zig build quickdevice-test`. On the Mac, these two, `scripts/check-qpk-recovery.sh` and `scripts/test-qpk-projects.sh` are left out if the same files passed them before the merge ([support page](QUICKPACK-SUPPORT.md#support-matrix)). `scripts/test-release-qpk-run.py`, which runs in CI, tests that rule. A push to `main` leaves them out on Linux too, by the rule above for a pull request that passed the whole Linux set.
- `scripts/check-qpk-recovery.sh`, `scripts/test-qpk-projects.sh`, `scripts/test-qpk-release-dry-run.sh` and `scripts/test-qpk-acceptance.sh`, as in CI.
- `scripts/test-qpk-installer.sh` rehearses the signed installer. Only the release workflow runs all of it. `scripts/test-qpk-installer-stop.py`, which `scripts/test-qpk-projects.sh` starts, checks in CI too which signatures the installer accepts.
- `scripts/test-qpk-receipts.py` changes a real native receipt to check that the release gate refuses it.
- On a manual start with `dry_run` set, which is the default, the `rehearse-publish` job runs `scripts/prepare-qpk-release.sh` and `scripts/rehearse-qpk-release.py`. It runs once for `qpk` and once for `qsrv`. The scripts assemble the release files and publish them with `qpk publish` to a local stand-in for GitHub. For `qpk`, they then run `scripts/install-qpk.sh` on that release. For `qsrv`, they check that the release has a ready-built archive for each of the three hosts, and install nothing; `scripts/test-qsrv-install.py` tests that install. The job then uploads the files of the release. Nothing is tagged, signed with the release key or published: a maintainer does that with `scripts/publish-qpk-release.sh` ([support page](QUICKPACK-SUPPORT.md#support-matrix)).
- `scripts/package-qsrv.sh` packs `qsrv` on each host. `scripts/test-qsrv-install.py` then installs it with `qpk install qsrv` from a local signed release, while every compiler on `PATH` fails. CI runs this test on both Linux hosts too, in the Quicktok workflow.
- After a green run and before publishing, a maintainer runs `scripts/test-release-new-user.py` and `scripts/test-release-serve.py` by hand ([support page](QUICKPACK-SUPPORT.md#support-matrix)). No workflow runs them: they can include unpublished files of other repositories, and the second one needs the models. The first one fails if a file is not the one that the run tested. `--replay` runs it with files that are already published, to test the script itself.
- On a manual start, the `quickstart` job runs `scripts/test-readme-quickstart.sh` on a Mac. It follows the quickstart of the main README with the commit under test, from an empty home folder. If it fails, the run is red, and nothing can be published from it.
