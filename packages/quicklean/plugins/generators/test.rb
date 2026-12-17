require 'json'
require 'tmpdir'
require 'fileutils'
require 'open3'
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

def run_collect(root, out, require_non_empty: false)
  args = ['ruby', COLLECT, root, out]
  args << '--require-non-empty' if require_non_empty
  _log, err, status = Open3.capture3(*args)
  [status.exitstatus, err]
end

Dir.mktmpdir do |tmp|
  out_a = File.join(tmp, 'a.json')
  out_b = File.join(tmp, 'b.json')
  code, err = run_collect(ROOT, out_a)
  check(code == 0, "collect.rb on repo exited #{code}: #{err}")
  code, err = run_collect(ROOT, out_b)
  check(code == 0, "second collect.rb run exited #{code}: #{err}")
  bytes_a = File.read(out_a)
  bytes_b = File.read(out_b)
  check(bytes_a == bytes_b, 'two runs on the same tree must be byte-identical')

  doc = JSON.parse(bytes_a)
  check(doc['schema'] == 'quicklean/generators/v2', 'schema must be quicklean/generators/v2')
  check(doc['ok'] == true, 'repo must yield ok == true')
  check(doc['empty_generators'] == [], 'no generator may be empty on the repo')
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
      check(ob['status'] == 'unverified', "#{id}: generators may never emit #{ob['status'].inspect}")
      allowed = %w[id unit unit_hash claim tool required status reason]
      extra = ob.keys - allowed
      check(extra.empty?, "#{id}: unexpected keys #{extra.inspect}")
    end
  end

  check(EXPECTED.all? { |n| gens[n]['obligations'].all? { |o| %w[id unit unit_hash claim tool required status].all? { |k| o.key?(k) } } },
        'every obligation must carry id, unit, unit_hash, claim, tool, required, status')

  copy = File.join(tmp, 'repo')
  FileUtils.mkdir_p(File.join(copy, 'src/metal'))
  FileUtils.mkdir_p(File.join(copy, 'src/cuda'))
  FileUtils.mkdir_p(File.join(copy, 'src/backend'))
  FileUtils.mkdir_p(File.join(copy, 'src/ext'))
  FileUtils.mkdir_p(File.join(copy, 'src/mlx_compat'))
  FileUtils.mkdir_p(File.join(copy, 'include'))
  FileUtils.mkdir_p(File.join(copy, 'docs'))
  FileUtils.mkdir_p(File.join(copy, 'packages/backends/quickmetal/src'))
  File.write(File.join(copy, 'src/metal/qs_ops.metal'), <<~MSL)
    #include <metal_stdlib>
    using namespace metal;
    kernel void qs_test_add(const device float* a [[buffer(0)]],
                            device float* b [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
      b[gid] = a[gid] + 1.0f;
    }
  MSL
  File.write(File.join(copy, 'include/quicksilver.h'), "uint32_t qs_abi_version(void);\n")
  File.write(File.join(copy, 'src/mlx_compat/c_abi.zig'), "export fn qs_abi_version() callconv(.c) u32 { return 1; }\n")
  File.write(File.join(copy, 'src/mlx_compat/exports.zig'), "pub const names = [_][]const u8{\n    \"mlx_add\",\n};\n")
  File.write(File.join(copy, 'docs/METAL-API.tsv'), "symbol\taction\nmlx_add\tprotect-qwen\n")
  File.write(File.join(copy, 'src/backend/registry.zig'), <<~ZIG)
    pub const QS_BACKEND_ABI_VERSION: u32 = 1;
    const valid_stems = [_][]const u8{ "libquickmetal" };
    const g_dyn_vtables = [NUM_KINDS]VTable{ makeDynamicVTable(.metal), };
  ZIG
  File.write(File.join(copy, 'src/backend/backend.zig'), <<~ZIG)
    pub const BackendKind = enum(u8) {
        metal = 0,
        cuda = 1,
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
    pub fn initSymbolForBackend(kind: backend.BackendKind) [:0]const u8 {
        return switch (kind) {
            .metal => "qs_plugin_init_metal",
            .cuda => "qs_plugin_init_cuda",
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
  File.write(File.join(copy, 'quickpack.yaml'), "package:\n  name: quicksilver\n")
  FileUtils.mkdir_p(File.join(copy, 'packages/quicklean'))
  File.write(File.join(copy, 'packages/quicklean/quickpack.lock'), "version: 2\nresolution: \"abc\"\n")

  before = File.join(tmp, 'before.json')
  code, err = run_collect(copy, before)
  check(code == 0, "fixture collect exited #{code}: #{err}")
  doc_before = JSON.parse(File.read(before))
  EXPECTED.each { |n| check(doc_before['generators'][n]['count'] > 0, "fixture #{n} must be non-empty") }

  edits = {
    'ast_kernels' => ['src/metal/qs_ops.metal', 'a[gid] + 1.0f', 'a[gid] + 2.0f'],
    'exports' => ['include/quicksilver.h', 'qs_abi_version', 'qs_abi_version_v2'],
    'metallib_functions' => ['src/metal/qs_ops.metal', 'a[gid] + 1.0f', 'a[gid] + 3.0f'],
    'registry_entries' => ['packages/backends/quickmetal/src/plugin.zig', '"quickmetal"', '"quickmetal2"'],
    'lockfiles' => ['quickpack.yaml', 'name: quicksilver', 'name: quicksilver2']
  }
  edits.each do |gen, (rel, old, new)|
    saved = File.read(File.join(copy, rel))
    check(saved.include?(old), "#{gen} fixture missing edit target #{old.inspect}")
    File.write(File.join(copy, rel), saved.sub(old, new))
    after = File.join(tmp, "after-#{gen}.json")
    code, err = run_collect(copy, after)
    check(code == 0, "#{gen} collect exited #{code}: #{err}")
    doc_after = JSON.parse(File.read(after))
    h_before = doc_before['generators'][gen]['obligations'].map { |o| o['unit_hash'] }.sort
    h_after = doc_after['generators'][gen]['obligations'].map { |o| o['unit_hash'] }.sort
    check(h_before != h_after, "#{gen}: editing #{rel} must change a unit_hash")
    File.write(File.join(copy, rel), saved)
    restored = File.join(tmp, "restored-#{gen}.json")
    run_collect(copy, restored)
    check(File.read(restored) == File.read(before), "#{gen}: restoring #{rel} must restore identical output")
  end

  ml = QuickLean::Generators::MetallibFunctions.extract(copy, metallibs: [], inspector: ->(_) { nil })
  check(ml['metallib']['status'] == 'unverified', 'missing metallib must be unverified')
  check(ml['obligations'].all? { |o| o['status'] == 'unverified' && o.key?('reason') },
        'missing metallib obligations must stay unverified with reason')
  fake = ->(lib) { [['_qs_test_add', 'main', 'T'], 'nm'] }
  ml2 = QuickLean::Generators::MetallibFunctions.extract(copy, metallibs: ['/tmp/fake.metallib'], inspector: fake)
  check(ml2['metallib']['status'] == 'inspected', 'present metallib with symbols must be inspected')
  add_ob = ml2['obligations'].find { |o| o['unit'].end_with?('qs_test_add') }
  check(add_ob && !add_ob.key?('reason') && add_ob['status'] == 'unverified',
        'present symbol clears reason but stays unverified until proved by the ledger')
  ml3 = QuickLean::Generators::MetallibFunctions.extract(copy, metallibs: ['/tmp/fake.metallib'], inspector: ->(_) { [['_other'], 'nm'] })
  check(ml3['obligations'].all? { |o| o['status'] == 'unverified' && o['reason'].to_s.include?('not present') },
        'symbol absent from metallib must be unverified with reason')

  empty = File.join(tmp, 'empty')
  FileUtils.mkdir_p(empty)
  out_empty = File.join(tmp, 'empty.json')
  code, _err = run_collect(empty, out_empty)
  check(code == 0, 'empty repo without --require-non-empty exits 0 and records count 0')
  doc_empty = JSON.parse(File.read(out_empty))
  check(doc_empty['ok'] == false, 'empty repo must have ok == false')
  check(doc_empty['empty_generators'].sort == EXPECTED.sort, 'empty repo must list all generators empty')
  EXPECTED.each do |n|
    check(doc_empty['generators'][n]['count'] == 0, "empty repo #{n} count must be 0")
    check(doc_empty['generators'][n]['obligations'] == [], "empty repo #{n} obligations must be []")
  end
  out_req = File.join(tmp, 'empty-req.json')
  code, _err = run_collect(empty, out_req, require_non_empty: true)
  check(code != 0, 'empty repo with --require-non-empty must exit non-zero')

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
    File.read(File.join(ROOT, rel)).scan(/[0-9a-f]{64}/).each do |hex|
      check(!bytes_a.include?(hex), "generator source #{rel} must not embed a committed generated hash #{hex}")
    end
  end
end

puts "VL0 generator checks passed (#{$checks} checks)"
