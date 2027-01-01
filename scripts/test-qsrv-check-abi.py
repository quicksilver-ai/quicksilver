#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""`qsrv check-abi` (#2146) through the real program: good plugins pass, and each broken one fails its own check."""

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
QSRV = ""

ENGINE_C = r"""
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "quickengine.h"

#ifndef OPTIONS
#define OPTIONS "{\"schema\":1,\"options\":[{\"name\":\"warm\",\"type\":\"boolean\",\"default\":true,\"help\":\"Warm up.\"}]}"
#endif
#ifndef INIT
#define INIT qs_engine_plugin_init_v2
#endif
#ifndef VERSION
#define VERSION QS_ENGINE_ABI_VERSION
#endif

static unsigned char data[64] = {1};
static bool probe(QsStr d, QsStr c, QsVerdict* out) { (void)d; (void)c; memset(out, 0, sizeof *out); return true; }
static QsVerdict load_bytes(const QsOpen* o, uint64_t* n) { (void)o; *n = 0; QsVerdict v; memset(&v, 0, sizeof v); return v; }
static void* open_model(const QsOpen* o, QsInfo* info, QsVerdict* out) {
  (void)info;
  memset(out, 0, sizeof *out);
  out->code = QS_VERDICT_FAILED;
  strcpy((char*)out->why, "no config.json in the model folder");
#ifdef OPEN
  OPEN
#endif
  (void)o;
  return NULL;
}
static void close_model(void* e) { (void)e; }
static QsVerdict submit(void* e, uint64_t id, const QsRequest* r, QsSink s) {
  (void)e; (void)id; (void)r; (void)s; QsVerdict v; memset(&v, 0, sizeof v); return v;
}
static void cancel(void* e, uint64_t id) { (void)e; (void)id; }
static void status(void* e, QsStatus* out) { (void)e; memset(out, 0, sizeof *out); }
static void memory(void* e, QsMemory* out) { (void)e; memset(out, 0, sizeof *out); }

int INIT(QsEngine* out, uint32_t cap, uint32_t* written) {
  *written = 0;
#ifndef ANY_CAP
  if (cap < sizeof *out) {
#ifdef WRITE_PAST_CAP
    ((unsigned char*)out)[sizeof *out - 1] = 0;
#endif
    return QS_ENGINE_ERR_INVALID_ARG;
  }
#else
  if (cap < sizeof *out) return 0;
#endif
  memset(out, 0, sizeof *out);
  out->size = sizeof *out;
  out->version = VERSION;
  out->probe = probe;
  out->load_bytes = load_bytes;
  out->open = open_model;
  out->close = close_model;
  out->submit = submit;
  out->cancel = cancel;
  out->status = status;
  out->memory = memory;
  (void)data;
#ifdef TABLE
  TABLE
#endif
  *written = sizeof *out;
  return 0;
}

#ifndef NO_OPTIONS
size_t qs_engine_options_schema_v1(uint8_t* out, size_t cap) {
  static const char list[] = OPTIONS;
  if (out && cap >= sizeof list - 1) memcpy(out, list, sizeof list - 1);
  return sizeof list - 1;
}
#endif
#ifdef MODELS
size_t qs_engine_registered_model_count(void) { return MODELS; }
#endif
#ifdef BUDGET
BUDGET
#endif
"""

V1_C = r"""
#include <stddef.h>
#include <stdint.h>
typedef struct { const char* ptr; size_t len; } Str;
typedef struct { uint8_t code; Str why; } Verdict;
static void* open_model(const void* o, void* info, Verdict* out) {
  (void)o; (void)info;
  out->code = 4; out->why.ptr = "no model"; out->why.len = 8;
  return NULL;
}
static void unused(void) {}
unsigned char data[64] = {1};
#ifndef SLOT
#define SLOT unused
#endif
typedef struct { uint32_t size, version; void* slots[20]; } Engine;
const Engine mlx_serve_engine_v1 = { sizeof(Engine), 1, { unused, unused, open_model, SLOT, unused, unused, 0, unused, unused } };
"""

RECIPE_HEAD = "recipe:\n  schema: 2\ntarget:\n  arch: arm64\n"
RECIPE = RECIPE_HEAD + "serve:\n  engine_options:\n    {}: true\n"

DEVICE = """device_id: apple-m4
name: Apple M4
vendor: apple
os: macos
arch: arm64
gpu_family: apple9
endpoints: [metal, cpu]
"""


class CheckAbi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = pathlib.Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.tmp)
        (cls.tmp / "device.yaml").write_text(DEVICE)

    def build(self, *defines, source=ENGINE_C):
        folder = pathlib.Path(tempfile.mkdtemp(dir=self.tmp))
        (folder / "engine.c").write_text(source)
        library = folder / "libengine.so"
        subprocess.run(
            ["cc", "-shared", "-fPIC", "-w", f"-I{ROOT}/packages/quickengine/include", *(f"-D{d}" for d in defines),
             str(folder / "engine.c"), "-o", str(library)],
            check=True,
        )
        return library

    def qsrv(self, *args, cwd=None, **extra_env):
        env = {k: v for k, v in os.environ.items() if k not in ("QPK_DEVICE", "QSRV_RECIPE", "QUICKPACK_HOME")}
        env.update(QUICKDEVICE_FILE=str(self.tmp / "device.yaml"), QUICKSILVER_ENDPOINT="metal", HOME=str(self.tmp), **extra_env)
        return subprocess.run([QSRV, *args], cwd=cwd or self.tmp, env=env, capture_output=True, text=True, timeout=120)

    def check(self, *args, cwd=None):
        """Runs check-abi and returns (report, {id: (status, detail)})."""
        run = self.qsrv("check-abi", "--json", *args, cwd=cwd)
        self.assertIn(run.returncode, (0, 1), run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["schema"], "qsrv.check_abi.v1")
        self.assertEqual(report["ok"], run.returncode == 0)
        return report, {c["id"]: (c["status"], c["detail"]) for c in report["checks"]}

    def assert_fails(self, library, check, detail, *args):
        _, checks = self.check("--engine", str(library), *args)
        failed = [i for i, (status, _) in checks.items() if status == "fail"]
        self.assertEqual(failed, [check], checks)
        self.assertIn(detail, checks[check][1])
        return checks

    def test_good_plugin(self):
        report, checks = self.check("--engine", str(self.build("MODELS=1")))
        self.assertTrue(report["ok"], checks)
        self.assertEqual(report["abi"], "v2")
        skipped = [i for i, (status, _) in checks.items() if status == "skip"]
        self.assertEqual(skipped, ["budget_hook", "recipes"])
        self.assertIn("no config.json", checks["open_missing_model"][1])

    def test_good_v1_plugin(self):
        report, checks = self.check("--engine", str(self.build(source=V1_C)))
        self.assertTrue(report["ok"], checks)
        self.assertEqual(report["abi"], "mlx_serve_engine_v1")
        self.assertEqual(checks["table"][0], "pass")
        self.assertEqual(checks["open_missing_model"], ("pass", "refused: no model"))
        self.assertEqual((checks["small_table"][0], checks["model_registered"][0]), ("skip", "skip"))

    def test_load(self):
        checks = self.assert_fails(self.tmp / "missing.so", "load", "does not load")
        self.assertEqual(checks["symbol"][0], "skip")
        self.assertEqual(checks["recipes"][0], "skip")

    @unittest.skipUnless(sys.platform == "darwin", "minos is a Mach-O field")
    def test_load_newer_macos(self):
        folder = pathlib.Path(tempfile.mkdtemp(dir=self.tmp))
        (folder / "a.c").write_text("int a;\n")
        library = folder / "libnew.dylib"
        subprocess.run(["cc", "-dynamiclib", "-mmacosx-version-min=99.1", str(folder / "a.c"), "-o", str(library)], check=True, capture_output=True)
        self.assert_fails(library, "load", "needs macOS 99.1")

    def test_symbol(self):
        self.assert_fails(self.build("INIT=other"), "symbol", "does not export qs_engine_plugin_init_v2")
        legacy = self.build("INIT=other", "BUDGET=const int qs_engine_v1 = 1;")
        self.assert_fails(legacy, "symbol", "legacy qs_engine_v1")
        self.assert_fails(self.build(source="int qs_engine_plugin_init_v2 = 1;"), "symbol", "not a function")

    def test_table(self):
        self.assert_fails(self.build("VERSION=99"), "table", "version 99")
        self.assert_fails(self.build("TABLE=out->close=NULL;"), "table", "'close'")
        self.assert_fails(self.build("TABLE=out->trim=(void*)data;"), "table", "'trim'")
        self.assert_fails(self.build("TABLE=out->size=8;"), "table", "size field is 8")
        self.assert_fails(self.build("TABLE=return -7;"), "table", "returned -7")
        self.assert_fails(self.build("SLOT=data", source=V1_C), "table", "mlx_serve_engine_v1")

    def test_small_table(self):
        self.assert_fails(self.build("ANY_CAP"), "small_table", "accepts a table of 0 bytes")
        self.assert_fails(self.build("WRITE_PAST_CAP"), "small_table", "past the end")

    def test_budget_hook(self):
        _, checks = self.check("--engine", str(self.build("BUDGET=uint64_t qs_ext_set_memory_budget(uint64_t n) { return n; }")))
        self.assertEqual(checks["budget_hook"][0], "pass")
        self.assert_fails(self.build("BUDGET=uint64_t qs_ext_set_memory_budget = 1;"), "budget_hook", "--memory-budget-mb")

    def test_model_registered(self):
        self.assert_fails(self.build("MODELS=0"), "model_registered", "qs_engine_register_model")

    def test_options(self):
        self.assert_fails(self.build('OPTIONS="{"'), "options", "JSON")
        _, checks = self.check("--engine", str(self.build("NO_OPTIONS")))
        self.assertEqual(checks["options"][0], "skip")

    def test_open_refusals(self):
        opens = {
            "return data;": "accepts a missing model folder",
            "memset(out, 0, sizeof *out);": "QS_VERDICT_OK",
            "out->why[0] = 0;": "no reason",
            "memset(out->why, 'x', sizeof out->why);": "without an end",
            "out->code = 77;": "unknown code",
            "strcpy((char*)out->why, \"\\xff\\xfe\");": "not UTF-8",
        }
        for body, detail in opens.items():
            with self.subTest(body):
                self.assert_fails(self.build(f"OPEN=if (!o->options_json.len) {{ {body} }}"), "open_missing_model", detail)
        self.assert_fails(self.build("OPEN=if (o->options_json.len > 2) out->why[0] = 0;"), "open_bad_options", "an unknown option with no reason")
        empty = "OPEN=if (!o->options_json.len && access((char*)o->model_dir.ptr, F_OK) == 0) out->why[0] = 0;"
        self.assert_fails(self.build(empty), "open_missing_model", "an empty model folder")

    def test_plugin_ends_the_process(self):
        for body, detail in {
            "raise(SIGKILL);": "signal 9",
            "exit(0);": "exit code 0",
            "for (;;) pause();": "did not return within 1 s",
            "signal(SIGALRM, SIG_IGN); signal(SIGTERM, SIG_IGN); for (;;) pause();": "did not return within 1 s",
        }.items():
            with self.subTest(body):
                checks = self.assert_fails(self.build(f"OPEN={body}"), "open_missing_model", detail, "--timeout-s", "1")
                self.assertEqual(checks["options"][0], "pass")
                self.assertEqual(checks["recipes"][0], "skip")

    def test_plugin_output_does_not_reach_the_report(self):
        report, _ = self.check("--engine", str(self.build("OPEN=puts(\"{}\"); fflush(stdout);")))
        self.assertTrue(report["ok"])

    def package(self, files):
        folder = pathlib.Path(tempfile.mkdtemp(dir=self.tmp))
        (folder / "lib").mkdir()
        shutil.copy(self.build(), folder / "lib/libengine.so")
        (folder / "quickpack.yaml").write_text(
            "package:\n  name: demo\n  version: 0.1.0\n  kind: model\nentrypoints:\n  metal:\n"
            "    library: lib/libengine.so\n    symbol: qs_engine_plugin_init_v2\n"
        )
        for name, text in files.items():
            path = folder / "recipes" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return folder

    def test_recipes(self):
        # A recipe of another backend can have options that this library does not know.
        good = self.package({"metal/default.yaml": RECIPE.format("warm"), "cuda/default.yaml": RECIPE.format("other"), "notes.yaml": "x: 1\n"})
        report, checks = self.check(cwd=good)
        self.assertTrue(report["ok"], checks)
        self.assertEqual(checks["recipes"][0], "pass")
        self.assertIn("2 recipes read; engine options checked in 1, for metal only", checks["recipes"][1])
        self.assertIn("notes.yaml", checks["recipes"][1])

        for files, detail in (
            ({"metal/default.yaml": RECIPE.format("unknown")}, 'unknown engine option "unknown"'),
            # qsrv serve matches the endpoint without regard to case, so this recipe is for metal too.
            ({"metal/default.yaml": RECIPE.format("mixed").replace("arch:", "endpoint: Metal\n  arch:")}, 'unknown engine option "mixed"'),
            ({"cuda/default.yaml": RECIPE_HEAD + "serve:\n  port: 1\n"}, "disallowed key 'port'"),
            ({"metal/default.yaml": "recipe: [\n"}, "default.yaml"),
        ):
            with self.subTest(detail):
                _, checks = self.check(cwd=self.package(files))
                self.assertEqual([i for i, (s, _) in checks.items() if s == "fail"], ["recipes"], checks)
                self.assertIn(detail, checks["recipes"][1])

        _, checks = self.check(cwd=self.package({}))
        self.assertEqual(checks["recipes"][0], "skip")

    def test_text_report_and_usage(self):
        run = self.qsrv("check-abi", "--engine", str(self.build("VERSION=99")))
        self.assertEqual(run.returncode, 1)
        self.assertRegex(run.stdout, r"(?m)^  FAIL  table ")
        self.assertRegex(run.stdout, r"(?m)^\d+ passed, 1 failed, \d+ skipped$")
        for args in (["--engine", "builtin"], ["--engine"], ["--bogus", "1"], ["--timeout-s", "0"], ["x"], ["--json", "--json"]):
            with self.subTest(args):
                self.assertEqual(self.qsrv("check-abi", *args).returncode, 2)
        empty = pathlib.Path(tempfile.mkdtemp(dir=self.tmp))
        run = self.qsrv("check-abi", cwd=empty)
        self.assertEqual(run.returncode, 1)
        self.assertIn("no model package", run.stderr)
        # Outside a project it looks for the user's packages in QUICKPACK_HOME, so it refuses a relative one.
        run = self.qsrv("check-abi", cwd=empty, QUICKPACK_HOME="relative")
        self.assertEqual(run.returncode, 1)
        self.assertIn("QUICKPACK_HOME", run.stderr)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: test-qsrv-check-abi.py <path-to-qsrv>")
    QSRV = str(pathlib.Path(sys.argv.pop(1)).resolve())
    unittest.main()
