require 'json'
require 'tmpdir'
require 'fileutils'
require 'open3'
require 'rbconfig'
require_relative 'common'
require_relative 'collect'

ROOT = File.expand_path('../../../..', __dir__)
COLLECT = File.join(__dir__, 'collect.rb')
HEX64 = /\A[0-9a-f]{64}\z/.freeze
EXPECTED = QuickLean::Generators::GENERATOR_ORDER.freeze

$checks = 0
def check(cond, msg)
  raise "FAIL: #{msg}" unless cond
  $checks += 1
end

def run_collect(root, out, extra = [])
  args = ['ruby', COLLECT, root, out] + extra
  _log, err, status = Open3.capture3(*args)
  [status.exitstatus, err]
end

def tool_path(name)
  out, _e, st = Open3.capture3('xcrun', '-sdk', 'macosx', '--find', name)
  st.success? ? out.strip : nil
rescue StandardError
  nil
end

def build_metallib(dir, shader_path, out_name)
  metal = tool_path('metal')
  metallib = tool_path('metallib')
  return false unless metal && metallib
  air = File.join(dir, "#{out_name}.air")
  lib = File.join(dir, "#{out_name}.metallib")
  _o, _e, st = Open3.capture3(metal, '-std=metal4.1', '-I', File.dirname(shader_path), '-c', shader_path, '-o', air)
  return false unless st.success?
  _o, _e, st = Open3.capture3(metallib, air, '-o', lib)
  st.success? && File.file?(lib)
end

def build_lib(dir, name, c_source)
  src = File.join(dir, "#{name}.c")
  out = File.join(dir, name)
  File.write(src, c_source)
  _o, _e, st = Open3.capture3('cc', '-dynamiclib', '-o', out, src)
  st.success? ? out : nil
end

def write_base_fixture(copy)
  FileUtils.mkdir_p(File.join(copy, 'src/metal'))
  FileUtils.mkdir_p(File.join(copy, 'src/cuda'))
  FileUtils.mkdir_p(File.join(copy, 'src/backend'))
  FileUtils.mkdir_p(File.join(copy, 'src/ext'))
  FileUtils.mkdir_p(File.join(copy, 'src/mlx_compat'))
  FileUtils.mkdir_p(File.join(copy, 'include'))
  FileUtils.mkdir_p(File.join(copy, 'packages/backends/quickmetal/src'))
  File.write(File.join(copy, 'src/metal/a.metal'), <<~MSL)
    #include <metal_stdlib>
    using namespace metal;
    #include "inc.h"
    kernel void qs_present(const device float* a [[buffer(0)]],
                           device float* b [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
      b[gid] = a[gid] + 1.0f;
    }
    kernel void qs_missing(const device float* a [[buffer(0)]],
                           device float* b [[buffer(1)]],
                           uint gid [[thread_position_in_grid]]) {
      b[gid] = a[gid] + 2.0f;
    }
  MSL
  File.write(File.join(copy, 'src/metal/inc.h'), <<~MSL)
    #include <metal_stdlib>
    using namespace metal;
    [[kernel]] void qs_in_header(device float* x) { x[0] = 3.0f; }
    [[kernel]] void custom_entry(device float* x) { x[0] = 4.0f; }
  MSL
  File.write(File.join(copy, 'src/metal/qs_prelude.h'), <<~MSL)
    // This comment mentions kernel void qs_comment_only and [[kernel]] void qs_attr_comment.
    #define QS_PRELUDE_MARKER 1
  MSL
  File.write(File.join(copy, 'src/cuda/k.cu'), <<~CU)
    extern "C" __global__ void qs_cuda_probe(float* x) { x[0] = 1.0f; }
    extern "C" __global__ void custom_cuda(float* x) { x[0] = 2.0f; }
  CU
  File.write(File.join(copy, 'src/mlx_compat/reference.zig'), <<~ZIG)
    pub fn alpha(x: f32) f32 {
        return x + 1.0;
    }
    pub fn beta(x: f32) f32 {
        return x + 2.0;
    }
    fn privateHelper(x: f32) f32 {
        return x + 3.0;
    }
  ZIG
  File.write(File.join(copy, 'src/mlx_compat/dispatch.zig'), <<~ZIG)
    pub fn pick() []const u8 {
        return "qs_present";
    }
  ZIG
  File.write(File.join(copy, 'src/mlx_compat/c_abi.zig'), <<~ZIG)
    export fn qs_abi_version() callconv(.c) u32 { return 1; }
  ZIG
  File.write(File.join(copy, 'src/mlx_compat/exports.zig'), "pub const names = [_][]const u8{\n    \"mlx_add\",\n};\n")
  File.write(File.join(copy, 'src/backend/registry.zig'), <<~ZIG)
    pub const QS_BACKEND_ABI_VERSION: u32 = 1;
    const valid_stems = [_][]const u8{
        "libquickmetal",
        "quickmetal",
        "libquicksilver_backend_metal",
        "libquickcuda",
        "quickcuda",
        "libquicksilver_backend_cuda",
    };
    const g_dyn_vtables = [NUM_KINDS]VTable{
        makeDynamicVTable(.metal),
        makeDynamicVTable(.cuda),
    };
  ZIG
  File.write(File.join(copy, 'src/backend/backend.zig'), <<~ZIG)
    pub const BackendKind = enum(u8) {
        metal = 0,
        cuda = 1,
        pub fn endpointName(self: BackendKind) []const u8 {
            return switch (self) {
                .metal => "metal",
                .cuda => "cuda",
            };
        }
    };
    pub fn getVTable(kind: BackendKind) *const VTable {
        return switch (kind) {
            .metal => &metal.vtable,
            .cuda => &cuda.vtable,
        };
    }
  ZIG
  File.write(File.join(copy, 'src/ext/plugin_registry.zig'), <<~ZIG)
    pub const QS_PLUGIN_ABI_VERSION: u32 = 1;
    pub const DEFAULT_INIT_SYMBOL: [:0]const u8 = "qs_plugin_init";
    pub const DEFAULT_SHUTDOWN_SYMBOL: [:0]const u8 = "qs_plugin_shutdown";
    pub fn initSymbolForBackend(kind: backend.BackendKind) [:0]const u8 {
        return switch (kind) {
            .metal => "qs_plugin_init_metal",
            .cuda => "qs_plugin_init_cuda",
        };
    }
    pub fn shutdownSymbolForBackend(kind: backend.BackendKind) [:0]const u8 {
        return switch (kind) {
            .metal => "qs_plugin_shutdown_metal",
            .cuda => "qs_plugin_shutdown_cuda",
        };
    }
  ZIG
  File.write(File.join(copy, 'packages/backends/quickmetal/src/plugin.zig'), <<~ZIG)
    const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.metal.vtable, "quickmetal", "0.1.0");
    pub export fn qs_backend_plugin_init(out_vt: *?*const reg.QsBackendVTable) callconv(.c) c_int {
        out_vt.* = &c_vtable;
        return 0;
    }
  ZIG
  FileUtils.mkdir_p(File.join(copy, 'packages/backends/quickcuda/src'))
  File.write(File.join(copy, 'packages/backends/quickcuda/src/plugin.zig'), <<~ZIG)
    const c_vtable: reg.QsBackendVTable = reg.exportZigVTable(&qs.backend.cuda.vtable, "quickcuda", "0.1.0");
    pub export fn qs_backend_plugin_init(out_vt: *?*const reg.QsBackendVTable) callconv(.c) c_int {
        out_vt.* = &c_vtable;
        return 0;
    }
  ZIG
  File.write(File.join(copy, 'quickpack.yaml'), "package:\n  name: quicksilver\n")
  FileUtils.mkdir_p(File.join(copy, 'packages/quicklean'))
  File.write(File.join(copy, 'packages/quicklean/quickpack.lock'), "version: 2\nresolution: \"abc\"\n")
  File.write(File.join(copy, 'policy.tsv'), <<~TSV)
    # Policy for the fixture: unit globs -> claim kinds.
    unit_glob	claim_kind	required
    src/metal/*	kernel-source	yes
    src/cuda/*	kernel-source	yes
    qs_*	binary-symbol	yes
    mlx_*	binary-symbol	yes
    *	fallback	yes
    kernel_dispatch:*	kernel-dispatch	yes
    vtable:*	backend-registry	yes
    dyn:*	backend-registry	yes
    init_symbol:*	backend-plugin	yes
    shutdown_symbol:*	backend-plugin	yes
    endpoint:*	backend-registry	yes
    stem:*	backend-plugin	yes
    plugin:*	backend-plugin	yes
    src/backend/*	backend-registry	yes
    src/ext/*	backend-registry	yes
    packages/backends/*	backend-plugin	yes
    src/mlx_compat/*	zig-code	yes
    src/*	zig-source	yes
    packages/*	lockfile	yes
    quickpack.*	lockfile	yes
  TSV
end

have_metal = !tool_path('metal').nil? && !tool_path('metallib').nil?

Dir.mktmpdir do |tmp|
  artifacts = File.join(tmp, 'artifacts')
  FileUtils.mkdir_p(artifacts)
  ml_dir = File.join(artifacts, 'metallibs')
  FileUtils.mkdir_p(ml_dir)
  built_any = false
  if have_metal
    Dir.mktmpdir do |mltmp|
      Dir.glob(File.join(ROOT, 'src/metal/*.metal')).sort.each do |shader|
        next if File.basename(shader) =~ /_splitk|_fused|_gemm\.metal\z/
        out_name = File.basename(shader, '.metal') + '_precise'
        if build_metallib(mltmp, shader, out_name)
          FileUtils.cp(File.join(mltmp, "#{out_name}.metallib"), File.join(ml_dir, "#{out_name}.metallib"))
          built_any = true
        end
      end
    end
  end
  repo_lib = Dir.glob(File.join(ROOT, 'zig-out/lib/libquicksilver.{dylib,so}')).first
  if repo_lib.nil?
    zig = QuickLean::Generators.zig_exe
    if zig
      _zo, _ze, _zc, = QuickLean::Generators.run_capture([zig, 'build', 'lib', '-Doptimize=ReleaseFast'], chdir: ROOT)
      repo_lib = Dir.glob(File.join(ROOT, 'zig-out/lib/libquicksilver.{dylib,so}')).first
    end
  end
  have_lib = !repo_lib.nil? && File.file?(repo_lib)

  repo_args = []
  repo_args += ['--metallib-dir', ml_dir] if built_any
  repo_args += ['--lib', repo_lib] if have_lib

  check(QuickLean::Generators.brace_slice('x {a} y {b}', 2) == '{a}', 'brace_slice must return the slice from open_index')
  check(QuickLean::Generators.unit_hash("a\r\nb\r\n") == QuickLean::Generators.unit_hash("a\nb\n"), 'unit_hash normalization')

  out_a = File.join(tmp, 'a.json')
  out_b = File.join(tmp, 'b.json')
  check(built_any, 'repo-level generator test requires the Metal toolchain to build .metallib artifacts')
  check(have_lib, 'repo-level generator test requires a built libquicksilver library')
  if built_any && have_lib
    code, err = run_collect(ROOT, out_a, repo_args)
    check(code == 0, "collect.rb on repo exited #{code}: #{err} #{File.exist?(out_a) ? JSON.parse(File.read(out_a))['errors'].inspect : ''}")
    code, err = run_collect(ROOT, out_b, repo_args)
    check(code == 0, "second collect.rb run exited #{code}: #{err}")
    bytes_a = File.read(out_a)
    bytes_b = File.read(out_b)
    check(bytes_a == bytes_b, 'two runs on the same tree must be byte-identical')
    doc = JSON.parse(bytes_a)
    check(doc['schema'] == 'quicklean/generators/v2', 'schema must be quicklean/generators/v2')
    check(doc['ok'] == true, 'repo must yield ok == true')
    check(doc['empty_generators'] == [], 'no generator may be empty on the repo')
    check(doc['policy']['status'] == 'covered', 'repo policy must cover every unit')
    gens = doc['generators']
    check(gens.keys.sort == EXPECTED.sort, "generator set mismatch: #{gens.keys.sort.inspect}")
    all_ids = {}
    EXPECTED.each do |name|
      g = gens[name]
      check(g.is_a?(Hash), "#{name} must be an object")
      check(g['tool'].is_a?(Hash) && !g['tool']['name'].to_s.empty? && g['tool']['version'] == '0.1.0', "#{name} tool metadata")
      obs = g['obligations']
      check(obs.is_a?(Array), "#{name} obligations must be an array")
      check(g['count'] == obs.size, "#{name} count must equal obligations length")
      check(g['count'] > 0, "#{name} must be non-empty on the repo")
      obs.each do |ob|
        id = ob['id']
        check(id.is_a?(String) && id.start_with?("#{name}:"), "#{name}: bad id #{id.inspect}")
        check(!all_ids.key?(id), "duplicate obligation id #{id}")
        all_ids[id] = true
        check(ob['unit'].is_a?(String) && !ob['unit'].empty?, "#{id}: unit")
        check(ob['unit_hash'].is_a?(String) && HEX64.match?(ob['unit_hash']), "#{id}: unit_hash must be 64 lowercase hex")
        check(ob['claim'].is_a?(String) && !ob['claim'].empty?, "#{id}: claim")
        check(ob['tool'] == g['tool'], "#{id}: tool must match generator tool")
        check(ob['required'] == true || ob['required'] == false, "#{id}: required must be boolean")
        check(%w[unverified refuted].include?(ob['status']), "#{id}: generators may not emit #{ob['status'].inspect}")
        allowed = %w[id unit unit_hash claim tool required status reason]
        extra = ob.keys - allowed
        check(extra.empty?, "#{id}: unexpected keys #{extra.inspect}")
      end
    end
    check(gens['ast_kernels']['obligations'].any? { |o| o['unit'].start_with?('src/metal/qs_prelude.h:') } == false,
          'qs_prelude.h comment word kernel must not create an obligation')
    check(gens['ast_kernels']['obligations'].any? { |o| o['unit'] == 'src/rms_reference.zig:weighted' } == false,
          'zig pub fn units live in zig_pub_fns')
    check(gens['zig_pub_fns']['obligations'].any? { |o| o['unit'] == 'src/rms_reference.zig:weighted' },
          'zig_pub_fns must include src/rms_reference.zig:weighted')
    check(gens['ast_kernels']['obligations'].any? { |o| o['unit'].start_with?('src/cuda/rmsnorm.cu:qs_rms_norm_f32') },
          'ast_kernels must include CUDA kernels')
    check(gens['ast_kernels']['obligations'].any? { |o| o['unit'].start_with?('src/metal/qs_ops.metal:qs_') },
          'ast_kernels must include Metal kernels')
    check(gens['metallib_functions']['metallib']['status'] == 'inspected', 'repo metallib must be inspected')
    check(gens['metallib_functions']['obligations'].none? { |o| o['status'] == 'refuted' },
          'repo AST/metallib reconciliation must have no set difference')
    check(gens['metallib_functions']['obligations'].all? { |o| o['unit'] =~ /\Aqs_/ },
          'metallib_functions units must be keyed by binary symbols')
    check(gens['exports']['obligations'].any? { |o| o['unit'] == 'qs_abi_version' }, 'exports must include built symbol qs_abi_version')
    refuted_reg = gens['registry_entries']['obligations'].select { |o| o['status'] == 'refuted' }.map { |o| o['unit'] }.sort
    check(refuted_reg == ['kernel_dispatch:src/mlx_nax_gemm.zig:qs_mlx_gemm_splitk_accum_bf16_f32'],
          "repo registry must report only the real inline MSL kernel as refuted, got #{refuted_reg.inspect}")
    check(gens['registry_entries']['obligations'].any? { |o| o['unit'] == 'kernel_dispatch:src/mlx_compat/mlx.zig:qs_ln_f32' },
          'real qs_ln_ kernels must not be suppressed')
    check(gens['ast_kernels']['obligations'].any? { |o| o['unit'] == 'src/metal/qs_mlx_nax_qmm.metal:qs_mlx_qmm_splitk_accum_bf16_f32' },
          'inline named MSL kernel in qmm must be in AST')
  end

  copy = File.join(tmp, 'repo')
  write_base_fixture(copy)
  fix_ml = File.join(tmp, 'fixml')
  FileUtils.mkdir_p(fix_ml)
  have_fix_ml = have_metal && build_metallib(fix_ml, File.join(copy, 'src/metal/a.metal'), 'qs_ops_precise')
  fix_lib = build_lib(File.join(tmp), 'libquicksilver.dylib', <<~C)
    int qs_abi_version(void) { return 1; }
    int qs_probe_alpha(int a) { return a + 1; }
    int qs_probe_beta(int a) { return a + 2; }
  C
  check(!fix_lib.nil?, 'fixture test requires cc to build a shared library')
  check(have_fix_ml, 'fixture test requires the Metal toolchain to build the fixture .metallib')
  fix_lib_dir = File.join(tmp, 'libdir')
  FileUtils.mkdir_p(fix_lib_dir)
  if fix_lib
    FileUtils.mv(fix_lib, File.join(fix_lib_dir, 'libquicksilver.dylib'))
    fix_lib = File.join(fix_lib_dir, 'libquicksilver.dylib')
  end

  fix_args = []
  fix_args += ['--metallib-dir', fix_ml] if have_fix_ml
  fix_args += ['--lib', fix_lib] if fix_lib

  before = File.join(tmp, 'before.json')
  code, err = run_collect(copy, before, fix_args)
  check(code == 0, "fixture collect exited #{code}: #{err} #{File.exist?(before) ? JSON.parse(File.read(before))['errors'].inspect : ''}")
  doc_before = JSON.parse(File.read(before))
  EXPECTED.each { |n| check(doc_before['generators'][n]['count'] > 0, "fixture #{n} must be non-empty") }
  ast_units = doc_before['generators']['ast_kernels']['obligations'].map { |o| o['unit'] }
  check(ast_units.include?('src/metal/a.metal:qs_present'), 'fixture AST must include a.metal kernel')
  check(ast_units.include?('src/metal/a.metal:qs_missing'), 'fixture AST must include second a.metal kernel')
  check(ast_units.include?('src/metal/inc.h:qs_in_header'), 'fixture AST must include header kernel')
  check(ast_units.include?('src/metal/inc.h:custom_entry'),
        'fixture AST must include non-qs_ kernel in a header')
  check(ast_units.include?('src/cuda/k.cu:qs_cuda_probe'), 'fixture AST must include CUDA kernel')
  check(ast_units.include?('src/cuda/k.cu:custom_cuda'), 'fixture AST must include non-qs_ CUDA kernel')
  check(ast_units.none? { |u| u.include?('comment_only') || u.include?('attr_comment') },
        'comments in qs_prelude.h must not be kernels')
  check(ast_units.none? { |u| u.include?('qs_prelude.h') }, 'qs_prelude.h must yield no units')
  exp_units = doc_before['generators']['exports']['obligations'].map { |o| o['unit'] }
  check(exp_units.include?('qs_abi_version') && exp_units.include?('qs_probe_alpha'), 'fixture exports must come from built library')
  check(doc_before['generators']['lockfiles']['obligations'].any? { |o| o['unit'] == 'quickpack.yaml' },
        'fixture lockfiles must include quickpack.yaml')
  zigs = doc_before['generators']['zig_pub_fns']['obligations'].map { |o| o['unit'] }
  check(zigs.include?('src/mlx_compat/dispatch.zig:pick') &&
        zigs.include?('src/mlx_compat/reference.zig:alpha') &&
        zigs.include?('src/mlx_compat/reference.zig:beta'),
        "fixture zig_pub_fns must include every pub fn, got #{zigs.inspect}")
  check(zigs.none? { |u| u.include?('privateHelper') }, 'fixture zig_pub_fns must exclude private fn')
  if have_fix_ml
    ml_obs = doc_before['generators']['metallib_functions']['obligations']
    check(ml_obs.map { |o| o['unit'] }.sort == ['custom_entry', 'qs_in_header', 'qs_missing', 'qs_present'], 'fixture metallib units must be binary symbols only')
    check(ml_obs.all? { |o| o['status'] == 'unverified' }, 'matched fixture metallib symbols stay unverified')
    check(ml_obs.none? { |o| o['id'].include?('source_only') }, 'fixture header kernel is reconciled into metallib')
  end

  rel = File.join(copy, 'src/metal/a.metal')
  saved = File.read(rel)
  check(saved.include?('a[gid] + 1.0f') && saved.include?('a[gid] + 2.0f'), 'fixture metal has two kernel bodies')
  File.write(rel, saved.sub('a[gid] + 2.0f', 'a[gid] + 9.0f'))
  after = File.join(tmp, 'after-metal.json')
  code, err = run_collect(copy, after, fix_args)
  check(code == 0, "metal edit collect exited #{code}: #{err}")
  doc_after = JSON.parse(File.read(after))
  by_id_before = doc_before['generators']['ast_kernels']['obligations'].map { |o| [o['id'], o['unit_hash']] }.to_h
  by_id_after = doc_after['generators']['ast_kernels']['obligations'].map { |o| [o['id'], o['unit_hash']] }.to_h
  changed = by_id_after.keys.select { |i| by_id_after[i] != by_id_before[i] }
  check(changed == ['ast_kernels:metal:src/metal/a.metal:qs_missing'],
        "editing qs_missing must change only qs_missing hash, got #{changed.inspect}")
  File.write(rel, saved)

  rel = File.join(copy, 'src/mlx_compat/reference.zig')
  saved = File.read(rel)
  File.write(rel, saved.sub('return x + 1.0;', 'return x + 5.0;'))
  after = File.join(tmp, 'after-zig.json')
  code, err = run_collect(copy, after, fix_args)
  check(code == 0, "zig edit collect exited #{code}: #{err}")
  doc_after = JSON.parse(File.read(after))
  zb = doc_before['generators']['zig_pub_fns']['obligations'].map { |o| [o['id'], o['unit_hash']] }.to_h
  za = doc_after['generators']['zig_pub_fns']['obligations'].map { |o| [o['id'], o['unit_hash']] }.to_h
  changed = za.keys.select { |i| za[i] != zb[i] }
  check(changed == ['zig_pub_fns:src/mlx_compat/reference.zig:alpha'],
        "editing alpha must change only alpha hash, got #{changed.inspect}")
  File.write(rel, saved)

  if fix_lib
    c_src = File.join(tmp, 'libquicksilver.c')
    built_before = doc_before['generators']['exports']['obligations'].map { |o| [o['id'], o['unit_hash']] }.to_h
    File.write(c_src, "int qs_abi_version(void) { return 1; }\nint qs_probe_alpha(int a) { return a + 1; }\nint qs_probe_beta(int a) { return a + 7; }\n")
    _o, _e, st = Open3.capture3('cc', '-dynamiclib', '-o', fix_lib, c_src)
    check(st.success?, 'rebuilding fixture library')
    after = File.join(tmp, 'after-lib.json')
    code, err = run_collect(copy, after, fix_args)
    check(code == 0, "lib edit collect exited #{code}: #{err}")
    doc_after = JSON.parse(File.read(after))
    eb = built_before
    ea = doc_after['generators']['exports']['obligations'].map { |o| [o['id'], o['unit_hash']] }.to_h
    changed = ea.keys.select { |i| ea[i] != eb[i] }
    check(changed.include?('exports:qs_probe_beta'), "editing qs_probe_beta must change its export hash, got #{changed.inspect}")
    check((ea.keys - ['exports:qs_probe_beta']).all? { |i| ea[i] == eb[i] }, 'other export symbol hashes unchanged')
    File.write(c_src, "int qs_abi_version(void) { return 1; }\nint qs_probe_alpha(int a) { return a + 1; }\nint qs_probe_beta(int a) { return a + 2; }\n")
    Open3.capture3('cc', '-dynamiclib', '-o', fix_lib, c_src)
  end

  rel = File.join(copy, 'packages/backends/quickmetal/src/plugin.zig')
  saved = File.read(rel)
  File.write(rel, saved.sub('"quickmetal"', '"quickmetal2"'))
  after = File.join(tmp, 'after-reg.json')
  code, err = run_collect(copy, after, fix_args)
  check(code == 0, "registry edit collect exited #{code}: #{err}")
  doc_after = JSON.parse(File.read(after))
  rb = doc_before['generators']['registry_entries']['obligations'].map { |o| [o['id'], o['unit_hash']] }.to_h
  ra = doc_after['generators']['registry_entries']['obligations'].map { |o| [o['id'], o['unit_hash']] }.to_h
  check(ra['registry_entries:entry:packages/backends/quickmetal/src/plugin.zig:vtable'] !=
        rb['registry_entries:entry:packages/backends/quickmetal/src/plugin.zig:vtable'],
        'editing plugin package changes the vtable unit hash')
  File.write(rel, saved)

  bk = File.join(copy, 'src/backend/backend.zig')
  saved_bk = File.read(bk)
  File.write(bk, saved_bk.sub("        .cuda => &cuda.vtable,\n", ''))
  after = File.join(tmp, 'after-kind.json')
  code, _err = run_collect(copy, after, fix_args)
  doc_after = JSON.parse(File.read(after))
  refuted = doc_after['generators']['registry_entries']['obligations'].select { |o| o['status'] == 'refuted' }
  check(refuted.any? { |o| o['unit'] == 'vtable:cuda' }, 'removing cuda from getVTable must refute vtable:cuda')
  File.write(bk, saved_bk)

  ml = QuickLean::Generators::MetallibFunctions.extract(copy, metallibs: ['fake.metallib'],
                                                       inspector: ->(_) { [['qs_present', 'qs_missing', 'qs_in_header', 'custom_entry'], 'metal-objdump'] })
  check(ml['metallib']['status'] == 'inspected', 'present fake metallib must be inspected')
  check(ml['obligations'].map { |o| [o['unit'], o['status']] }.sort == [['custom_entry', 'unverified'], ['qs_in_header', 'unverified'], ['qs_missing', 'unverified'], ['qs_present', 'unverified']],
        "matched inspector symbols must be unverified: #{ml['obligations'].map { |o| [o['unit'], o['status'], o['reason']] }.inspect}")
  ml2 = QuickLean::Generators::MetallibFunctions.extract(copy, metallibs: ['fake.metallib'],
                                                        inspector: ->(_) { [['qs_present', 'qs_extra_not_in_source'], 'metal-objdump'] })
  st2 = ml2['obligations'].map { |o| [o['unit'], o['status']] }.to_h
  check(st2['qs_extra_not_in_source'] == 'refuted', 'binary-only symbol must be refuted')
  check(st2['src/metal/inc.h:qs_in_header'] == 'refuted', 'source-only header kernel missing from binary must be refuted')
  check(st2['src/metal/inc.h:custom_entry'] == 'refuted', 'source-only non-qs_ header kernel missing from binary must be refuted')
  check(st2['src/metal/a.metal:qs_missing'] == 'refuted', 'source-only kernel missing from binary must be refuted')
  check(st2['qs_present'] == 'unverified', 'matched symbol stays unverified')
  ml3 = QuickLean::Generators::MetallibFunctions.extract(copy, metallibs: [])
  check(ml3['count'] == 0, 'no metallib must report count 0')
  check(ml3['reason'].to_s.include?('no metallib'), 'no metallib must report unverified: no metallib')
  check(ml3['metallib']['status'] == 'unverified', 'no metallib status must be unverified')
  check(ml3['obligations'] == [], 'no metallib must emit no obligations')

  new_lib = build_lib(File.join(tmp), 'other.dylib', "int qs_abi_version(void) { return 1; }\nint mlx_abs(int x) { return x; }\n")
  if new_lib
    ex = QuickLean::Generators::Exports.extract(copy, library: new_lib)
    check(ex['obligations'].map { |o| o['unit'] }.sort == ['mlx_abs', 'qs_abi_version'], 'exports must only list the given library symbols')
    ex_missing = QuickLean::Generators::Exports.extract(copy, library: File.join(tmp, 'absent.dylib'))
    check(ex_missing['count'] == 0 && ex_missing['reason'].include?('no built library'), 'absent library must stay empty/unverified')
    ex_omitted = QuickLean::Generators::Exports.extract(copy)
    check(ex_omitted['count'] == 0 && ex_omitted['reason'].include?('no built library'),
          'omitted --lib must not fall back to zig-out/lib')
    check(ex_omitted['library']['status'] == 'unverified' && ex_omitted['library']['path'].nil?,
          'omitted --lib library metadata must be unverified with no path')
    if have_lib
      ex_repo_omitted = QuickLean::Generators::Exports.extract(ROOT)
      check(ex_repo_omitted['count'] == 0 && ex_repo_omitted['reason'].include?('no built library'),
            'omitted --lib must not pick zig-out/lib even when the repo library exists')
    end
  end

  linux_dis = <<~OBJ
    0000000000000000 <qs_probe_add>:
       0:\t55                   \tpush   %rbp
       1:\t48 89 e5             \tmov    %rsp,%rbp
       7:\te8 00 00 00 00       \tcall   20 <qs_probe_beta>
   0000000000000020 <qs_probe_beta>:
      20:\t8d 47 01             \tlea    0x1(%rdi),%eax
      23:\tc3                   \tret
  OBJ
  bodies = QuickLean::Generators::Exports.parse_disassembly(linux_dis)
  check(bodies.keys.sort == ['qs_probe_add', 'qs_probe_beta'], "objdump -d parser must extract symbol bodies: #{bodies.keys.inspect}")
  check(bodies['qs_probe_add'].lines.any? { |l| l.include?('push %rbp') }, 'objdump instruction text must be parsed')
  check(bodies['qs_probe_add'].lines.any? { |l| l.include?('call ADDR <qs_probe_beta>') }, 'objdump branch target must be normalized')
  check(bodies['qs_probe_beta'].include?('ret'), 'objdump second symbol body must be parsed')
  otool_dis = "qs_probe_add:\n0000000000000000\t8b 07\tmov (%rdi), %eax\n"
  otool_bodies = QuickLean::Generators::Exports.parse_disassembly(otool_dis)
  check(otool_bodies['qs_probe_add'].include?('mov (%rdi), %eax'), 'otool condition still parses')

  policy_rows, policy_errors = QuickLean::Generators::Policy.parse(copy)
  check(policy_errors.empty?, 'fixture policy must parse')
  policy_units = ['mlx_abs', 'vtable:cuda', 'dyn:metal', 'init_symbol:cuda', 'shutdown_symbol:cuda',
                  'endpoint:cuda', 'stem:libquickcuda', 'plugin:cuda']
  policy_units.each do |unit|
    check(!QuickLean::Generators::Policy.match(policy_rows, unit).empty?, "fixture policy must cover #{unit}")
  end
  root_rows, root_errors = QuickLean::Generators::Policy.parse(ROOT)
  check(root_errors.empty?, 'root policy must parse')
  ['mlx_abs', 'vtable:cuda', 'dyn:cuda', 'init_symbol:cuda', 'shutdown_symbol:cuda',
   'endpoint:cuda', 'stem:libquickcuda', 'plugin:cuda'].each do |unit|
    check(!QuickLean::Generators::Policy.match(root_rows, unit).empty?, "root policy must cover #{unit}")
  end

  check(!File.exist?(File.join(copy, 'docs/METAL-API.tsv')), 'fixture must not need docs/METAL-API.tsv')

  fallback = QuickLean::Generators.compile_zig_bin('zig_pub_fns_fallback', source_text: QuickLean::Generators::ZigPubFns::FALLBACK_TOOL)
  ziglean = QuickLean::Generators.ziglean_bin(copy, 'inspect.zig')
  if fallback && ziglean
    sample = File.join(copy, 'src/mlx_compat/reference.zig')
    o1, _e, c1, = QuickLean::Generators.run_capture([ziglean, '--abi-fns', '--prefix', '', sample])
    o2, _e, c2, = QuickLean::Generators.run_capture([fallback, sample])
    rows1 = o1.split("\n").select { |l| l.include?('"pub":true') }.map { |l| d = JSON.parse(l); [d['name'], d['start'], d['stop']] }.sort
    rows2 = o2.split("\n").select { |l| l.include?('"pub":true') }.map { |l| d = JSON.parse(l); [d['name'], d['start'], d['stop']] }.sort
    check(c1 == 0 && c2 == 0 && rows1 == rows2, 'std.zig.Ast fallback must match ziglean pub fn spans')
  end

  no_ziglean_env = { 'QUICKLEAN_DISABLE_PACKED_TOOLS' => 'ziglean', 'ZIGLEAN' => '' }
  if QuickLean::Generators.zig_exe
    script = "require 'json'; require #{File.join(__dir__, 'zig_pub_fns').inspect}; " \
             "puts JSON.generate(QuickLean::Generators::ZigPubFns.extract(#{copy.inspect}))"
    out_z, err_z, st_z = Open3.capture3(no_ziglean_env, RbConfig.ruby, '-e', script)
    doc_z = st_z.success? ? JSON.parse(out_z) : {}
    z_units = (doc_z['obligations'] || []).map { |o| o['unit'] }
    check(st_z.success?, "fallback zig_pub_fns failed without ziglean: #{err_z} #{st_z.exitstatus}")
    check(z_units.include?('src/mlx_compat/reference.zig:alpha') &&
          z_units.include?('src/mlx_compat/reference.zig:beta') &&
          !z_units.any? { |u| u.include?('privateHelper') },
          "fallback FALLBACK_TOOL must emit pub fns when ziglean is absent: #{z_units.inspect}")
    # Also exercise the full repo-level collect with ziglean disabled.
    out_nz = File.join(tmp, 'no-ziglean.json')
    env_nz = { 'QUICKLEAN_DISABLE_PACKED_TOOLS' => 'ziglean', 'ZIGLEAN' => '' }
    _lz, err_nz, st_nz = Open3.capture3(env_nz, RbConfig.ruby, COLLECT, ROOT, out_nz, *repo_args)
    doc_nz = st_nz.success? ? JSON.parse(File.read(out_nz)) : {}
    check(st_nz.success?, "collect without ziglean exited #{st_nz.exitstatus}: #{err_nz}")
    check(doc_nz.dig('generators', 'zig_pub_fns', 'count').to_i > 0,
          'collect without ziglean must still run zig_pub_fns fallback')
  end
  script_cuda = "require 'json'; require #{File.join(__dir__, 'ast_kernels').inspect}; " \
                "st, res = QuickLean::Generators::AstKernels.cuda_entries(#{copy.inspect}); " \
                "puts JSON.generate([st, st == :ok ? res.map { |e| [e[:rel], e[:name]] } : res])"
  cuda_fb_env = { 'QUICKLEAN_DISABLE_PACKED_TOOLS' => '1', 'ZIGLEAN' => '', 'METALEAN' => '', 'CLANGLEAN' => '' }
  out_c, err_c, st_c = Open3.capture3(cuda_fb_env, RbConfig.ruby, '-e', script_cuda)
  cuda_fb = st_c.success? ? JSON.parse(out_c) : nil
  check(st_c.success? && cuda_fb && cuda_fb[0] == 'ok' &&
        cuda_fb[1].include?(['src/cuda/k.cu', 'custom_cuda']),
        "clang++ -x c++ fallback must find non-qs_ CUDA kernel without clanglean: #{out_c} #{err_c}")

  no_policy = File.join(tmp, 'no-policy')
  FileUtils.cp_r(copy, no_policy)
  FileUtils.rm_f(File.join(no_policy, 'policy.tsv'))
  out_np = File.join(tmp, 'no-policy.json')
  code, _err = run_collect(no_policy, out_np, fix_args)
  check(code != 0, 'missing policy.tsv must exit non-zero')
  doc_np = JSON.parse(File.read(out_np))
  check(doc_np['ok'] == false && doc_np['policy']['status'] == 'error', 'missing policy.tsv must fail closed')

  uncovered = File.join(tmp, 'uncovered')
  FileUtils.cp_r(copy, uncovered)
  File.write(File.join(uncovered, 'policy.tsv'), "unit_glob\tclaim_kind\trequired\nsrc/metal/*\tkernel-source\tyes\n")
  out_uc = File.join(tmp, 'uncovered.json')
  code, _err = run_collect(uncovered, out_uc, fix_args)
  check(code != 0, 'uncovered units must exit non-zero')
  doc_uc = JSON.parse(File.read(out_uc))
  check(doc_uc['ok'] == false && !doc_uc['policy']['uncovered'].empty?, 'uncovered units must be reported')
  check(doc_uc['errors'].any? { |e| e.include?('not covered by policy.tsv') }, 'uncovered error message')

  out_flag = File.join(tmp, 'flag.json')
  code, _err = run_collect(copy, out_flag, fix_args + ['--require-non-empty'])
  check(code != 0, '--require-non-empty must be rejected as unknown')

  empty = File.join(tmp, 'empty')
  FileUtils.mkdir_p(empty)
  File.write(File.join(empty, 'policy.tsv'), "unit_glob\tclaim_kind\trequired\n*\tkernel-source\tyes\n")
  out_empty = File.join(tmp, 'empty.json')
  code, _err = run_collect(empty, out_empty)
  check(code != 0, 'empty repo must exit non-zero without any flag')
  doc_empty = JSON.parse(File.read(out_empty))
  check(doc_empty['ok'] == false, 'empty repo must have ok == false')
  check(doc_empty['empty_generators'].sort == EXPECTED.sort, 'empty repo must list all generators empty')
  EXPECTED.each do |n|
    check(doc_empty['generators'][n]['count'] == 0, "empty repo #{n} count must be 0")
    check(doc_empty['generators'][n]['obligations'] == [], "empty repo #{n} obligations must be []")
  end

  missing = File.join(tmp, 'does-not-exist')
  out_missing = File.join(tmp, 'missing.json')
  code, _err = run_collect(missing, out_missing)
  check(code != 0, 'missing repo root must exit non-zero')
  doc_missing = JSON.parse(File.read(out_missing))
  check(doc_missing['ok'] == false, 'missing repo must have ok == false')
  EXPECTED.each { |n| check(doc_missing['generators'][n]['count'] == 0, "missing repo #{n} count must be 0") }

  tracked = Dir.chdir(ROOT) { `git ls-files`.split("\n") }
  generated = tracked.select { |p| p.start_with?('packages/quicklean/plugins/generators/') && p =~ /\.json\z/ }
  check(generated.empty?, "committed generated JSON must not exist: #{generated.inspect}")
  check(tracked.none? { |p| p =~ /verdict-generators|verdict-ledger|generated_hashes|golden_hash/i },
        'no committed generated verdict/hash files')
  tracked.each do |rel|
    next unless rel.start_with?('packages/quicklean/plugins/generators/')
    check(rel.end_with?('.rb'), "generators dir may only hold Ruby sources, found #{rel}")
    next unless defined?(bytes_a) && bytes_a
    File.read(File.join(ROOT, rel)).scan(/[0-9a-f]{64}/).each do |hex|
      check(!bytes_a.include?(hex), "generator source #{rel} must not embed a committed generated hash #{hex}")
    end
  end
  check(tracked.include?('policy.tsv'), 'root policy.tsv must be committed')
end

puts "VL0 generator checks passed (#{$checks} checks)"
