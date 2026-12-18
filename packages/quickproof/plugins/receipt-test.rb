require "tmpdir"
require "fileutils"
require "open3"
require_relative 'receipt'
require_relative 'gate-surface'
require_relative 'post-verdict-status'
Dir.mktmpdir do |dir|
  bytes = File.binread(File.join(__dir__,'example/pipeline.json'))
  spec = JSON.parse(bytes)
  proof = File.join(dir,'Example.lean')
  File.write(proof,'example : True := by trivial')
  digest = QuickProof::Receipt.digest(proof)
  receipt = QuickProof::Receipt.new(bytes)
  gen, ver = spec['plugins'].map { |step| receipt.start(step).merge!('status'=>'passed','exit'=>0) }
  gen['artifacts']['Example.lean'] = digest
  ver['inputs']['Example.lean'] = digest
  original = receipt.snapshot('final',true)
  verify = lambda { |json,manifest=bytes| QuickProof::Receipt.verify!(json,manifest,dir) }
  reject = lambda do |json,manifest=bytes|
    begin
      verify.call(json,manifest)
    rescue ArgumentError
      next
    end
    abort 'invalid receipt accepted'
  end
  verify.call(original)
  reject.call(original,bytes+"\n")
  reject.call(receipt.snapshot('final',false))
  reject.call(receipt.snapshot('verification',true))
  reject.call(original.sub('receipt/v1','receipt/v2'))
  reject.call(original.sub('"exit":0','"exit":1'))
  reject.call(original.sub(digest,'bad'))
  File.write(proof,'changed')
  reject.call(original)
  File.unlink(proof)
  reject.call(original)
  puts 'Receipt checks passed'
end

def expect_v2_error(label)
  begin
    yield
  rescue ArgumentError
    return
  end
  abort "expected ArgumentError for #{label}"
end

def make_v2_ob(id, unit, status: 'unverified')
  {
    'id' => id,
    'unit' => unit,
    'unit_hash' => Digest::SHA256.hexdigest("ast:#{unit}"),
    'claim' => "claim:#{id}",
    'tool' => {'name' => 'vl0-test-tool', 'version' => '0.1.0'},
    'status' => status
  }
end

repo_policy = QuickProof::Policy.load
abort 'repo policy missing rows' if repo_policy.rows.empty?
abort 'repo policy must cover qs_*' unless repo_policy.resolve!('qs_rms_norm_f32').required
abort 'repo policy must derive code category' unless repo_policy.resolve!('qs_rms_norm_f32').category == 'code'
abort 'repo policy must prefer src/metal/* over src/*' unless repo_policy.resolve!('src/metal/a.metal:k').claim_kind == 'kernel-source'
expect_v2_error('repo-policy-uncovered') { repo_policy.resolve!('unclassified_unit') }
expect_v2_error('policy-missing-file') { QuickProof::Policy.load('/nonexistent/policy.tsv') }
expect_v2_error('policy-empty') { QuickProof::Policy.parse("# only comment\n") }
expect_v2_error('policy-header-only') { QuickProof::Policy.parse("unit_glob\tclaim_kind\trequired\n") }
expect_v2_error('policy-typo-header') { QuickProof::Policy.parse("unit_glob\tclaim\trequired\nqs_*\tbinary\tyes\n") }
expect_v2_error('policy-bad-cols') { QuickProof::Policy.parse("unit_glob\tclaim_kind\trequired\nqs_*\tbinary\n") }
expect_v2_error('policy-bad-required') { QuickProof::Policy.parse("unit_glob\tclaim_kind\trequired\nqs_*\tbinary\ttrue\n") }
expect_v2_error('policy-dup-glob') { QuickProof::Policy.parse("unit_glob\tclaim_kind\trequired\nqs_*\ta\tyes\nqs_*\tb\tno\n") }
expect_v2_error('policy-ambiguous') do
  amb = QuickProof::Policy.parse("unit_glob\tclaim_kind\trequired\na*\tk1\tyes\n*b\tk2\tno\n")
  amb.resolve!('ab')
end
expect_v2_error('policy-newline-unit') { repo_policy.resolve!("qs_a\nqs_b") }

test_policy = QuickProof::Policy.parse(<<~TSV)
  unit_glob\tclaim_kind\trequired
  req/*\tcode-claim\tyes
  opt/*\toptional-claim\tno
  dev_req/*\tdevice-claim\tyes
  dev_opt/*\tdevice-claim\tno
  model/*\tmodel-claim\tyes
TSV

abort 'policy device category' unless test_policy.resolve!('dev_req/a').category == 'device'
abort 'policy model category' unless test_policy.resolve!('model/a').category == 'model'
abort 'policy code category' unless test_policy.resolve!('req/a').category == 'code'

opt_only_policy = QuickProof::Policy.parse(<<~TSV)
  unit_glob\tclaim_kind\trequired
  opt/*\toptional-claim\tno
TSV

tool_meta = {'name' => 'vl0-gen', 'version' => '0.1.0'}

expect_v2_error('missing-policy') { QuickProof::ReceiptV2.new(policy: nil) }
expect_v2_error('generator-sets-required-false') do
  l = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
  l.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'req/rms').merge('required' => false)])
end
expect_v2_error('generator-sets-required-true') do
  l = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
  l.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'req/rms').merge('required' => true)])
end
expect_v2_error('generator-sets-category') do
  l = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
  l.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'req/rms').merge('category' => 'code')])
end
expect_v2_error('uncovered-unit') do
  l = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
  l.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'uncovered/rms')])
end

empty_ledger = QuickProof::ReceiptV2.new(policy: test_policy)
empty_doc = empty_ledger.fold
abort 'empty ledger passed' if empty_doc['passed'] || empty_doc['verdict'] != 'unverified'
abort 'missing generators not reported' unless empty_doc['missing_generators'] == QuickProof::ReceiptV2::REQUIRED_GENERATORS

one_missing = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: %w[ast_kernels exports])
one_missing.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'req/rms')])
k1_m = one_missing.obligations['k1']
one_missing.record_result('k1', status: 'proved', tool: k1_m['tool'], unit_hash: k1_m['unit_hash'])
doc_missing = one_missing.fold
abort 'ledger with missing expected generator passed' if doc_missing['passed'] || doc_missing['verdict'] != 'unverified'
abort 'missing generator not recorded' unless doc_missing['missing_generators'] == ['exports']

one_empty = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: %w[ast_kernels exports])
one_empty.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'req/rms')])
one_empty.register_generator('exports', tool: tool_meta, obligations: [])
k1 = one_empty.obligations['k1']
one_empty.record_result('k1', status: 'proved', tool: k1['tool'], unit_hash: k1['unit_hash'])
doc_empty = one_empty.fold
abort 'ledger with empty generator passed' if doc_empty['passed'] || doc_empty['verdict'] != 'unverified'
abort 'empty generator not recorded' unless doc_empty['empty_generators'] == ['exports']

partial_proved = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
partial_proved.register_generator('ast_kernels', tool: tool_meta, obligations: [
  make_v2_ob('k1', 'req/rms'),
  make_v2_ob('k2', 'req/rope')
])
k1_p = partial_proved.obligations['k1']
partial_proved.record_result('k1', status: 'proved', tool: k1_p['tool'], unit_hash: k1_p['unit_hash'])
doc_partial = partial_proved.fold
abort 'partially unverified required obligations passed' if doc_partial['passed'] || doc_partial['verdict'] != 'unverified'

abort 'ReceiptV2 must not expose verify_ledger!' if QuickProof::ReceiptV2.respond_to?(:verify_ledger!)
expect_v2_error('generator-proved') do
  l = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
  l.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'req/rms', status: 'proved')])
end
expect_v2_error('bad-hash') do
  l = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
  l.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'req/rms').merge('unit_hash' => 'not-sha256')])
end
expect_v2_error('duplicate-id') do
  l = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
  l.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'req/a'), make_v2_ob('k1', 'req/b')])
end

crash_ledger = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
crash_ledger.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'req/rms')])
ob_c = crash_ledger.obligations['k1']
crash_ledger.record_tool_crash('k1', reason: 'extractor exited 139')
crash_doc = crash_ledger.fold
abort 'tool crash passed' if crash_doc['passed'] || crash_doc['verdict'] != 'unverified'
abort 'tool crash reason missing' unless ob_c['reason'] == 'extractor exited 139'
expect_v2_error('crash-to-proved') { crash_ledger.record_result('k1', status: 'proved', tool: ob_c['tool'], unit_hash: ob_c['unit_hash']) }
expect_v2_error('crash-to-refuted') { crash_ledger.record_result('k1', status: 'refuted', tool: ob_c['tool'], unit_hash: ob_c['unit_hash']) }
expect_v2_error('crash-duplicate') { crash_ledger.record_tool_crash('k1', reason: 'second crash') }

mismatch_ledger = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
mismatch_ledger.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('k1', 'req/rms')])
ob_m = mismatch_ledger.obligations['k1']
expect_v2_error('non-terminal-record-result') { mismatch_ledger.record_result('k1', status: 'unverified', tool: ob_m['tool'], unit_hash: ob_m['unit_hash']) }
expect_v2_error('hash-mismatch') { mismatch_ledger.record_result('k1', status: 'proved', tool: ob_m['tool'], unit_hash: '0' * 64) }
expect_v2_error('tool-mismatch') { mismatch_ledger.record_result('k1', status: 'proved', tool: {'name' => 'other', 'version' => '9.9.9'}, unit_hash: ob_m['unit_hash']) }

term_ledger = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
term_ledger.register_generator('ast_kernels', tool: tool_meta, obligations: [
  make_v2_ob('k_proved', 'req/rms'),
  make_v2_ob('k_refuted', 'req/rope')
])
ob_p = term_ledger.obligations['k_proved']
ob_r = term_ledger.obligations['k_refuted']
term_ledger.record_result('k_proved', status: 'proved', tool: ob_p['tool'], unit_hash: ob_p['unit_hash'])
term_ledger.record_result('k_refuted', status: 'refuted', tool: ob_r['tool'], unit_hash: ob_r['unit_hash'], reason: 'set diff')
ref_doc = term_ledger.fold
abort 'refuted ledger passed' if ref_doc['passed'] || ref_doc['verdict'] != 'refuted'
expect_v2_error('proved-to-refuted') { term_ledger.record_result('k_proved', status: 'refuted', tool: ob_p['tool'], unit_hash: ob_p['unit_hash']) }
expect_v2_error('proved-to-proved') { term_ledger.record_result('k_proved', status: 'proved', tool: ob_p['tool'], unit_hash: ob_p['unit_hash']) }
expect_v2_error('proved-to-crash') { term_ledger.record_tool_crash('k_proved', reason: 'late crash') }
expect_v2_error('refuted-to-proved') { term_ledger.record_result('k_refuted', status: 'proved', tool: ob_r['tool'], unit_hash: ob_r['unit_hash']) }
expect_v2_error('refuted-to-unverified') { term_ledger.record_result('k_refuted', status: 'unverified', tool: ob_r['tool'], unit_hash: ob_r['unit_hash']) }
expect_v2_error('refuted-to-crash') { term_ledger.record_tool_crash('k_refuted', reason: 'late crash') }

gen_refuted = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
gen_refuted.register_generator('ast_kernels', tool: tool_meta, obligations: [
  make_v2_ob('k_gen_ref', 'opt/orphan_kernel', status: 'refuted')
])
ob_gr = gen_refuted.obligations['k_gen_ref']
expect_v2_error('gen-refuted-to-proved') { gen_refuted.record_result('k_gen_ref', status: 'proved', tool: ob_gr['tool'], unit_hash: ob_gr['unit_hash']) }
expect_v2_error('gen-refuted-to-crash') { gen_refuted.record_tool_crash('k_gen_ref', reason: 'late crash') }
gen_ref_doc = gen_refuted.fold
abort 'generator-refuted ledger passed' if gen_ref_doc['passed'] || gen_ref_doc['verdict'] != 'refuted'

opt_only = QuickProof::ReceiptV2.new(policy: opt_only_policy, expected_generators: QuickProof::ReceiptV2::REQUIRED_GENERATORS)
QuickProof::ReceiptV2::REQUIRED_GENERATORS.each do |g|
  opt_only.register_generator(g, tool: tool_meta, obligations: [make_v2_ob("#{g}:opt", "opt/#{g}")])
end
opt_doc = opt_only.fold
abort 'optional-only unverified ledger passed' if opt_doc['passed'] || opt_doc['verdict'] != 'unverified'
abort 'optional-only missing generators_without_required' unless opt_doc['generators_without_required'] == QuickProof::ReceiptV2::REQUIRED_GENERATORS
abort 'optional-only status must fail' unless QuickProof::ReceiptV2.commit_status_payload(opt_doc, report_only: true)['state'] == 'failure'

one_gen_only = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: QuickProof::ReceiptV2::REQUIRED_GENERATORS)
QuickProof::ReceiptV2::REQUIRED_GENERATORS.each do |g|
  unit = g == 'ast_kernels' ? "req/#{g}" : "opt/#{g}"
  one_gen_only.register_generator(g, tool: tool_meta, obligations: [make_v2_ob("#{g}:u", unit)])
end
ob_one = one_gen_only.obligations['ast_kernels:u']
one_gen_only.record_result('ast_kernels:u', status: 'proved', tool: ob_one['tool'], unit_hash: ob_one['unit_hash'])
one_gen_doc = one_gen_only.fold
abort 'partial-generator required coverage passed' if one_gen_doc['passed'] || one_gen_doc['verdict'] != 'unverified'
abort 'partial-generator mismatch' unless one_gen_doc['generators_without_required'] == (QuickProof::ReceiptV2::REQUIRED_GENERATORS - ['ast_kernels'])

model_only = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
model_only.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('m1', 'model/thm')])
ob_mod = model_only.obligations['m1']
abort 'model policy must derive category=model' unless ob_mod['category'] == 'model'
model_only.record_result('m1', status: 'proved', tool: ob_mod['tool'], unit_hash: ob_mod['unit_hash'])
mod_doc = model_only.fold
abort 'model-only ledger passed as code verdict' if mod_doc['passed'] || mod_doc['verdict'] != 'unverified'
abort 'model theorem counted in required_proved' unless mod_doc['summary']['required_proved'] == 0

dev_ledger = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
dev_ledger.register_generator('ast_kernels', tool: tool_meta, obligations: [
  make_v2_ob('code1', 'req/rms'),
  make_v2_ob('dev_req', 'dev_req/gpu_rms')
])
ob_code = dev_ledger.obligations['code1']
ob_dev = dev_ledger.obligations['dev_req']
abort 'device policy must derive category=device' unless ob_dev['category'] == 'device'
dev_ledger.record_result('code1', status: 'proved', tool: ob_code['tool'], unit_hash: ob_code['unit_hash'])
expect_v2_error('device-proved') { dev_ledger.record_result('dev_req', status: 'proved', tool: ob_dev['tool'], unit_hash: ob_dev['unit_hash']) }
dev_doc = dev_ledger.fold
abort 'required device obligation allowed pass' if dev_doc['passed'] || dev_doc['verdict'] != 'unverified'
abort 'device count missing' unless dev_doc['summary']['device_obligations_unverified'] == 1

full = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: QuickProof::ReceiptV2::REQUIRED_GENERATORS)
QuickProof::ReceiptV2::REQUIRED_GENERATORS.each do |g|
  full.register_generator(g, tool: tool_meta, obligations: [
    make_v2_ob("#{g}:req", "req/#{g}"),
    make_v2_ob("#{g}:opt", "opt/#{g}"),
    make_v2_ob("#{g}:dev", "dev_opt/#{g}")
  ])
end
unproved_doc = full.fold
unproved_lines = QuickProof::ReceiptV2.report_lines(unproved_doc)
abort "unexpected report lines: #{unproved_lines.inspect}" unless unproved_lines[0] == 'code obligations proved: 0 of 10' &&
  unproved_lines[1] == 'model theorems: not generated (not code)' &&
  unproved_lines[2] == 'device: unverified, no GPU runner' &&
  unproved_lines[3] == 'verdict: unverified (passed=false)'
unproved_status = QuickProof::ReceiptV2.commit_status_payload(unproved_doc, report_only: true)
abort "unverified status must not be success: #{unproved_status.inspect}" unless unproved_status['context'] == 'verdict' &&
  unproved_status['state'] == 'failure' &&
  unproved_status['description'].include?('not required yet') &&
  unproved_status['description'].length <= 140

QuickProof::ReceiptV2::REQUIRED_GENERATORS.each do |g|
  ob = full.obligations["#{g}:req"]
  full.record_result(ob['id'], status: 'proved', tool: ob['tool'], unit_hash: ob['unit_hash'])
end
proved_doc = full.fold
abort 'complete proved ledger failed' unless proved_doc['passed'] && proved_doc['verdict'] == 'proved'
abort 'device obligations counted toward required_proved' unless proved_doc['summary']['required_proved'] == 5 &&
  proved_doc['summary']['device_obligations_unverified'] == 5
proved_lines = QuickProof::ReceiptV2.report_lines(proved_doc)
abort "unexpected proved report lines: #{proved_lines.inspect}" unless proved_lines[0] == 'code obligations proved: 5 of 10' &&
  proved_lines[3] == 'verdict: proved (passed=true)'
proved_status = QuickProof::ReceiptV2.commit_status_payload(proved_doc, report_only: true)
abort "proved status mismatch: #{proved_status.inspect}" unless proved_status['context'] == 'verdict' &&
  proved_status['state'] == 'success'

reused_ledger = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: QuickProof::ReceiptV2::REQUIRED_GENERATORS)
QuickProof::ReceiptV2::REQUIRED_GENERATORS.each do |g|
  reused_ledger.register_generator(g, tool: tool_meta, obligations: [
    make_v2_ob("#{g}:req", "req/#{g}"),
    make_v2_ob("#{g}:opt", "opt/#{g}"),
    make_v2_ob("#{g}:dev", "dev_opt/#{g}")
  ])
end
reused_count = reused_ledger.reuse_from_base(proved_doc)
abort "expected 5 reused obligations, got #{reused_count}" unless reused_count == 5
abort 'reused ledger did not pass' unless reused_ledger.fold['passed'] && reused_ledger.obligations['ast_kernels:req']['reused_from_base'] == true

drift_cases = [
  ['unit_hash', ->(ob) { ob['unit_hash'] = 'f' * 64 }],
  ['tool_version', ->(ob) { ob['tool'] = {'name' => 'vl0-test-tool', 'version' => '0.2.0'} }],
  ['claim', ->(ob) { ob['claim'] = 'claim:changed' }],
  ['status_refuted', ->(ob) { ob['status'] = 'refuted' }]
]
drift_cases.each do |label, mut|
  l = QuickProof::ReceiptV2.new(policy: test_policy, expected_generators: ['ast_kernels'])
  ob = make_v2_ob('ast_kernels:req', 'req/ast_kernels')
  mut.call(ob)
  l.register_generator('ast_kernels', tool: tool_meta, obligations: [ob])
  cnt = l.reuse_from_base(proved_doc)
  abort "reuse_from_base must reject drift #{label}" unless cnt == 0 && !l.fold['passed']
end
alt_kind_policy = QuickProof::Policy.parse("unit_glob\tclaim_kind\trequired\nreq/*\talt-code-claim\tyes\n")
l_kind = QuickProof::ReceiptV2.new(policy: alt_kind_policy, expected_generators: ['ast_kernels'])
l_kind.register_generator('ast_kernels', tool: tool_meta, obligations: [make_v2_ob('ast_kernels:req', 'req/ast_kernels')])
abort 'reuse_from_base must reject policy_claim_kind drift' unless l_kind.reuse_from_base(proved_doc) == 0 && !l_kind.fold['passed']
expect_v2_error('reuse-bad-schema') { reused_ledger.reuse_from_base({'schema' => 'wrong', 'obligations' => []}) }

expect_v2_error('generators-absent-ok') do
  QuickProof::ReceiptV2.from_generators_json(
    JSON.generate({'schema' => QuickProof::ReceiptV2::GENERATORS_SCHEMA, 'generators' => {}}),
    policy: test_policy
  )
end
expect_v2_error('generators-ok-false') do
  QuickProof::ReceiptV2.from_generators_json(
    JSON.generate({'schema' => QuickProof::ReceiptV2::GENERATORS_SCHEMA, 'ok' => false, 'errors' => ['failed metallib'], 'generators' => {}}),
    policy: test_policy
  )
end
expect_v2_error('generators-non-empty-errors') do
  QuickProof::ReceiptV2.from_generators_json(
    JSON.generate({'schema' => QuickProof::ReceiptV2::GENERATORS_SCHEMA, 'ok' => true, 'errors' => ['partial failure'], 'generators' => {}}),
    policy: test_policy
  )
end

%w[
  .github/workflows/verdict.yml
  packages/quickproof/check.sh
  packages/quickproof/extract.sh
  packages/quickproof/pipeline.json
  packages/quickproof/plugins/gate-surface.rb
  packages/quickproof/plugins/policy.rb
  packages/quickproof/plugins/post-verdict-status.rb
  packages/quickproof/plugins/receipt.rb
  packages/quickproof/plugins/receipt_v2.rb
  packages/quickproof/plugins/verify-receipt.rb
  packages/quickproof/plugins/receipt-test.rb
  packages/quickproof/plugins/run.rb
  packages/quickproof/plugins/test.rb
  packages/quickproof/plugins/generators/collect.rb
  packages/quickproof/gate/llvmlean.pin
  packages/quickproof/gate/ProofGate.lean
  packages/quickproof/quickpack.yaml
  packages/quickproof/quickpack.lock
  packages/quickproof/quicksilver/Audit.lean
  packages/quickproof/quicksilver/verify.sh
  packages/quickproof/quicksilver/verify_mlx_pin.py
  packages/quickproof/quicksilver/abi/generate-coverage.sh
  packages/quickproof/quicksilver/abi/merge-coverage.py
  packages/quickproof/quicksilver/homology/check.sh
  packages/quickproof/quicksilver/homology/generate.py
  packages/quickproof/quicksilver/targets/homology-map.tsv
  packages/quickproof/targets/metal.json
  policy.tsv
  docs/MLX-COVERAGE.tsv
  scripts/abi/check-model.py
  scripts/check-kernel-groups-aot.sh
  scripts/check-workflow-pipefail.rb
  scripts/ci/fetch-pinned.sh
  scripts/ci/pins.tsv
  scripts/precompile_metallibs.sh
  scripts/read_depfile.zig
  scripts/test-vl-d-c-gates.sh
].each do |p|
  abort "expected gate surface: #{p}" unless QuickProof::ReceiptV2.gate_surface_path?(p)
end
%w[
  src/metal/qs_ops.metal
  docs/METAL-EPIC.md
  docs/LEAN-VERIFICATION.md
  packages/quickproof/quicksilver/QuicksilverProofs/MathOrder.lean
  packages/quickproof/gateway/x.lean
  scripts/ci_other.sh
].each do |p|
  abort "unexpected gate surface: #{p}" if QuickProof::ReceiptV2.gate_surface_path?(p)
end

gs_gate_only = QuickProof::GateSurface.check(
  ['policy.tsv', '.github/workflows/verdict.yml'],
  base_policy_text: "unit_glob\tclaim_kind\trequired\nqs_*\tbinary-symbol\tyes\nsrc/*\tzig-code\tyes\n",
  head_policy_text: "unit_glob\tclaim_kind\trequired\nqs_*\tbinary-symbol\tno\nmlx_*\tbinary-symbol\tyes\n"
)
abort 'gate-only PR failed' unless gs_gate_only['ok'] && gs_gate_only['classification'] == 'gate-only'
gs_report = QuickProof::GateSurface.format_report(gs_gate_only).join("\n")
abort "missing demotion in policy diff: #{gs_report}" unless gs_report.include?('[DEMOTED: yes -> no]') &&
  gs_report.include?('[DEMOTED: removed required row]') &&
  gs_report.include?('+ mlx_*')

gs_mixed = QuickProof::GateSurface.check(['policy.tsv', 'src/metal/qs_ops.metal'])
abort 'mixed gate-surface PR passed' if gs_mixed['ok'] || !gs_mixed['mixed']

gs_deleted_pol = QuickProof::GateSurface.check(['policy.tsv'], base_policy_text: "unit_glob\tclaim_kind\trequired\nqs_*\tbin\tyes\n", head_policy_text: nil)
abort 'deleted policy.tsv passed' if gs_deleted_pol['ok']

gen_payload = {
  'schema' => QuickProof::ReceiptV2::GENERATORS_SCHEMA,
  'ok' => true,
  'generators' => QuickProof::ReceiptV2::REQUIRED_GENERATORS.each_with_object({}) do |g, h|
    h[g] = {'tool' => tool_meta, 'count' => 1, 'obligations' => [make_v2_ob("#{g}:u1", "qs_#{g}_u1")]}
  end
}
Dir.mktmpdir do |dir|
  gen_file = File.join(dir, 'gens.json')
  ledger_file = File.join(dir, 'ledger.json')
  status_file = File.join(dir, 'status.json')
  File.write(gen_file, JSON.generate(gen_payload))
  cli = File.join(__dir__, 'verify-receipt.rb')
  gs_cli = File.join(__dir__, 'gate-surface.rb')

  out, err, st = Open3.capture3('ruby', cli, '--v2-fold', gen_file, '--policy', QuickProof::Policy.default_path, '--out', ledger_file, '--status-json', status_file, '--report')
  abort "v2-fold failed: #{err}" unless st.success? && File.file?(ledger_file) && File.file?(status_file)
  abort "v2-fold report mismatch: #{out}" unless out.include?('code obligations proved: 0 of 5') &&
    out.include?('model theorems: not generated (not code)') &&
    out.include?('device: unverified, no GPU runner')
  status_doc = JSON.parse(File.read(status_file))
  abort "status json must fail on unverified: #{status_doc.inspect}" unless status_doc['context'] == 'verdict' && status_doc['state'] == 'failure'

  _, _, strict_st = Open3.capture3('ruby', cli, '--v2-fold', gen_file, '--strict')
  abort 'strict fold accepted unverified generators' if strict_st.success?

  bad_ok_file = File.join(dir, 'gens_ok_false.json')
  File.write(bad_ok_file, JSON.generate(gen_payload.merge('ok' => false, 'errors' => ['collect failed'])))
  _, bad_ok_err, bad_ok_st = Open3.capture3('ruby', cli, '--v2-fold', bad_ok_file, '--policy', QuickProof::Policy.default_path)
  abort 'CLI folded generators payload with ok=false' if bad_ok_st.success?
  abort "missing ok=false error: #{bad_ok_err}" unless bad_ok_err.include?('ok=true')

  no_ok_file = File.join(dir, 'gens_no_ok.json')
  no_ok_payload = gen_payload.reject { |k, _| k == 'ok' }
  File.write(no_ok_file, JSON.generate(no_ok_payload))
  _, no_ok_err, no_ok_st = Open3.capture3('ruby', cli, '--v2-fold', no_ok_file, '--policy', QuickProof::Policy.default_path)
  abort 'CLI folded generators payload with absent ok' if no_ok_st.success?
  abort "missing absent-ok error: #{no_ok_err}" unless no_ok_err.include?('ok=true')

  fail_status_file = File.join(dir, 'fail_status.json')
  _, ferr, fst = Open3.capture3('ruby', cli, '--failure-status', 'fold crashed: bad JSON', '--status-json', fail_status_file)
  abort "--failure-status failed: #{ferr}" unless fst.success?
  fdoc = JSON.parse(File.read(fail_status_file))
  abort "bad failure status: #{fdoc.inspect}" unless fdoc['context'] == 'verdict' && fdoc['state'] == 'failure' && fdoc['description'].include?('fold crashed')

  base_policy_file = File.join(dir, 'test_policy.tsv')
  File.write(base_policy_file, "unit_glob\tclaim_kind\trequired\nreq/*\tcode-claim\tyes\nopt/*\toptional-claim\tno\ndev_opt/*\tdevice-claim\tno\n")
  base_ledger_file = File.join(dir, 'base_ledger.json')
  File.write(base_ledger_file, JSON.generate(proved_doc))
  reuse_gen_file = File.join(dir, 'reuse_gens.json')
  File.write(reuse_gen_file, JSON.generate({
    'schema' => QuickProof::ReceiptV2::GENERATORS_SCHEMA,
    'ok' => true,
    'generators' => QuickProof::ReceiptV2::REQUIRED_GENERATORS.each_with_object({}) do |g, h|
      h[g] = {'tool' => tool_meta, 'obligations' => [make_v2_ob("#{g}:req", "req/#{g}"), make_v2_ob("#{g}:opt", "opt/#{g}"), make_v2_ob("#{g}:dev", "dev_opt/#{g}")]}
    end
  }))
  r_out, r_err, r_st = Open3.capture3('ruby', cli, '--v2-fold', reuse_gen_file, '--policy', base_policy_file, '--base-ledger', base_ledger_file, '--report', '--strict')
  abort "CLI base-ledger reuse failed: #{r_err} #{r_out}" unless r_st.success? && r_out.include?('verdict: proved (passed=true)')

  v1_manifest = File.join(__dir__, 'example/pipeline.json')
  v1_dir = File.join(dir, 'v1_arts')
  Dir.mkdir(v1_dir)
  v1_proof = File.join(v1_dir, 'Example.lean')
  File.write(v1_proof, 'example : True := by trivial')
  v1_bytes = File.binread(v1_manifest)
  v1_spec = JSON.parse(v1_bytes)
  v1_rcpt = QuickProof::Receipt.new(v1_bytes)
  v1_d = QuickProof::Receipt.digest(v1_proof)
  g_step, v_step = v1_spec['plugins'].map { |s| v1_rcpt.start(s).merge!('status' => 'passed', 'exit' => 0) }
  g_step['artifacts']['Example.lean'] = v1_d
  v_step['inputs']['Example.lean'] = v1_d
  v1_rcpt_file = File.join(dir, 'forged_v1_receipt.json')
  File.write(v1_rcpt_file, v1_rcpt.snapshot('final', true))
  _, v1_err, v1_st = Open3.capture3('ruby', cli, v1_rcpt_file, v1_manifest, v1_dir)
  abort 'L19 regression: verify-receipt.rb still accepted standalone v1 receipt.json' if v1_st.success?
  abort "L19 error message missing: #{v1_err}" unless v1_err.include?('L19')

  gen_req_file = File.join(dir, 'gens_with_required.json')
  bad_req_payload = {
    'schema' => QuickProof::ReceiptV2::GENERATORS_SCHEMA,
    'ok' => true,
    'generators' => {'ast_kernels' => {'tool' => tool_meta, 'obligations' => [make_v2_ob('k1', 'qs_a').merge('required' => false)]}}
  }
  File.write(gen_req_file, JSON.generate(bad_req_payload))
  _, bad_req_err, bad_req_st = Open3.capture3('ruby', cli, '--v2-fold', gen_req_file)
  abort 'CLI accepted generator-supplied required flag' if bad_req_st.success?
  abort "missing policy ownership message: #{bad_req_err}" unless bad_req_err.include?('policy.tsv')

  gen_cat_file = File.join(dir, 'gens_with_category.json')
  bad_cat_payload = {
    'schema' => QuickProof::ReceiptV2::GENERATORS_SCHEMA,
    'ok' => true,
    'generators' => {'ast_kernels' => {'tool' => tool_meta, 'obligations' => [make_v2_ob('k1', 'qs_a').merge('category' => 'code')]}}
  }
  File.write(gen_cat_file, JSON.generate(bad_cat_payload))
  _, bad_cat_err, bad_cat_st = Open3.capture3('ruby', cli, '--v2-fold', gen_cat_file)
  abort 'CLI accepted generator-supplied category' if bad_cat_st.success?
  abort "missing category policy message: #{bad_cat_err}" unless bad_cat_err.include?('category')

  uncov_file = File.join(dir, 'gens_uncovered.json')
  uncov_payload = {
    'schema' => QuickProof::ReceiptV2::GENERATORS_SCHEMA,
    'ok' => true,
    'generators' => {'ast_kernels' => {'tool' => tool_meta, 'obligations' => [make_v2_ob('k1', 'uncovered_unit')]}}
  }
  File.write(uncov_file, JSON.generate(uncov_payload))
  _, uncov_err, uncov_st = Open3.capture3('ruby', cli, '--v2-fold', uncov_file)
  abort 'CLI accepted uncovered unit' if uncov_st.success?
  abort "missing uncovered error: #{uncov_err}" unless uncov_err.include?('uncovered unit')

  opt_policy_file = File.join(dir, 'opt_policy.tsv')
  File.write(opt_policy_file, "unit_glob\tclaim_kind\trequired\nopt/*\toptional\tno\n")
  opt_gen_payload = {
    'schema' => QuickProof::ReceiptV2::GENERATORS_SCHEMA,
    'ok' => true,
    'generators' => QuickProof::ReceiptV2::REQUIRED_GENERATORS.each_with_object({}) do |g, h|
      h[g] = {'tool' => tool_meta, 'count' => 1, 'obligations' => [make_v2_ob("#{g}:opt", "opt/#{g}")]}
    end
  }
  opt_gen_file = File.join(dir, 'opt_gens.json')
  opt_status_file = File.join(dir, 'opt_status.json')
  File.write(opt_gen_file, JSON.generate(opt_gen_payload))
  opt_out, _, opt_strict_st = Open3.capture3('ruby', cli, '--v2-fold', opt_gen_file, '--policy', opt_policy_file, '--status-json', opt_status_file, '--report', '--strict')
  abort 'strict fold accepted optional-only policy' if opt_strict_st.success?
  abort "optional-only report mismatch: #{opt_out}" unless opt_out.include?('verdict: unverified (passed=false)')
  opt_status_doc = JSON.parse(File.read(opt_status_file))
  abort "optional-only status must fail: #{opt_status_doc.inspect}" unless opt_status_doc['context'] == 'verdict' && opt_status_doc['state'] == 'failure'

  _, _, missing_pol_st = Open3.capture3('ruby', cli, '--v2-fold', gen_file, '--policy', File.join(dir, 'nope.tsv'))
  abort 'CLI accepted missing policy file' if missing_pol_st.success?

  _, _, bad_env_pol_st = Open3.capture3({'QUICKPROOF_POLICY' => File.join(dir, 'nope.tsv')}, 'ruby', cli, '--v2-fold', gen_file)
  abort 'CLI fell back silently on missing QUICKPROOF_POLICY' if bad_env_pol_st.success?

  _, _, old_verify_st = Open3.capture3('ruby', cli, '--v2-verify', ledger_file)
  abort '--v2-verify must not exist (never read ledger back)' if old_verify_st.success?

  _, _, old_model_flag_st = Open3.capture3('ruby', cli, '--v2-fold', gen_file, '--model-theorems', '7')
  abort '--model-theorems CLI flag must not exist' if old_model_flag_st.success?

  mixed_files = File.join(dir, 'mixed_files.json')
  File.write(mixed_files, JSON.generate(['policy.tsv', 'src/metal/qs_ops.metal']))
  _, _, gs_mix_st = Open3.capture3('ruby', gs_cli, '--files-json', mixed_files)
  abort 'gate-surface.rb CLI accepted mixed PR' if gs_mix_st.success?

  repo_dir = File.join(dir, 'gs_repo')
  Dir.mkdir(repo_dir)
  git_env = {'GIT_AUTHOR_NAME' => 'QuickProofTest', 'GIT_AUTHOR_EMAIL' => 'quickproof-test',
             'GIT_COMMITTER_NAME' => 'QuickProofTest', 'GIT_COMMITTER_EMAIL' => 'quickproof-test',
             'GIT_CONFIG_NOSYSTEM' => '1', 'GIT_CONFIG_GLOBAL' => '/dev/null'}
  run_git = lambda do |*args|
    o, e, s = Open3.capture3(git_env, 'git', '-C', repo_dir, *args)
    abort "git #{args.join(' ')} failed: #{e}" unless s.success?
    o.strip
  end
  run_git.call('init', '-q', '-b', 'main')
  File.write(File.join(repo_dir, 'policy.tsv'), "unit_glob\tclaim_kind\trequired\nqs_*\tbinary-symbol\tyes\n")
  Dir.mkdir(File.join(repo_dir, 'src'))
  File.write(File.join(repo_dir, 'src/a.zig'), "pub fn a() void {}\n")
  FileUtils.mkdir_p(File.join(repo_dir, 'packages/quickproof/quicksilver'))
  File.write(File.join(repo_dir, 'packages/quickproof/quicksilver/Audit.lean'), "def audit := 0\n")
  run_git.call('add', '.')
  run_git.call('commit', '-q', '-m', 'base')
  base_sha = run_git.call('rev-parse', 'HEAD')

  run_git.call('checkout', '-q', '-b', 'gate-pr')
  File.write(File.join(repo_dir, 'policy.tsv'), "unit_glob\tclaim_kind\trequired\nqs_*\tbinary-symbol\tno\n")
  run_git.call('commit', '-q', '-am', 'demote')
  gate_sha = run_git.call('rev-parse', 'HEAD')
  gs_ok_out, gs_ok_err, gs_ok_st = Open3.capture3('ruby', gs_cli, '--base', base_sha, '--head', gate_sha, '--repo', repo_dir)
  abort "gate-surface git gate-only failed: #{gs_ok_err}" unless gs_ok_st.success? && gs_ok_out.include?('[DEMOTED: yes -> no]')

  File.write(File.join(repo_dir, 'src/a.zig'), "pub fn a() u32 { return 1; }\n")
  run_git.call('commit', '-q', '-am', 'mix')
  mix_sha = run_git.call('rev-parse', 'HEAD')
  _, _, gs_bad_st = Open3.capture3('ruby', gs_cli, '--base', base_sha, '--head', mix_sha, '--repo', repo_dir)
  abort 'gate-surface git mixed PR passed' if gs_bad_st.success?

  run_git.call('checkout', '-q', '-b', 'rename-out', base_sha)
  run_git.call('mv', 'packages/quickproof/quicksilver/Audit.lean', 'src/Audit_moved.lean')
  File.write(File.join(repo_dir, 'src/a.zig'), "pub fn a() u32 { return 2; }\n")
  run_git.call('commit', '-q', '-am', 'rename gate file out')
  rename_sha = run_git.call('rev-parse', 'HEAD')
  ren_out, _, ren_st = Open3.capture3('ruby', gs_cli, '--base', base_sha, '--head', rename_sha, '--repo', repo_dir)
  abort "gate-surface missed renamed-out gate file: #{ren_out}" if ren_st.success? || !ren_out.include?('packages/quickproof/quicksilver/Audit.lean')

  run_git.call('checkout', '-q', '-b', 'non-ascii-wf', base_sha)
  FileUtils.mkdir_p(File.join(repo_dir, '.github/workflows'))
  File.write(File.join(repo_dir, ".github/workflows/r\u00e9lease.yml"), "name: x\n")
  File.write(File.join(repo_dir, 'src/a.zig'), "pub fn a() u32 { return 3; }\n")
  run_git.call('add', '.')
  run_git.call('commit', '-q', '-m', 'add non-ascii workflow plus code')
  utf8_sha = run_git.call('rev-parse', 'HEAD')
  utf8_out, _, utf8_st = Open3.capture3('ruby', gs_cli, '--base', base_sha, '--head', utf8_sha, '--repo', repo_dir)
  abort "gate-surface missed non-ASCII workflow path: #{utf8_out}" if utf8_st.success? || !utf8_out.include?(".github/workflows/r\u00e9lease.yml")

  mktree = lambda do |entries|
    payload = entries.map { |mode, type, oid, name| "#{mode} #{type} #{oid}\t".b + name.b + "\0".b }.join
    o, e, s = Open3.capture3(git_env, 'git', '-C', repo_dir, 'mktree', '-z', stdin_data: payload)
    abort "git mktree -z failed: #{e}" unless s.success?
    o.strip
  end
  hash_blob = lambda do |content|
    o, e, s = Open3.capture3(git_env, 'git', '-C', repo_dir, 'hash-object', '-w', '--stdin', stdin_data: content)
    abort "git hash-object failed: #{e}" unless s.success?
    o.strip
  end
  commit_tree = lambda do |tree_oid, parent_oid, msg|
    o, e, s = Open3.capture3(git_env, 'git', '-C', repo_dir, 'commit-tree', tree_oid, '-p', parent_oid, '-m', msg)
    abort "git commit-tree failed: #{e}" unless s.success?
    o.strip
  end

  pol_blob = run_git.call('rev-parse', "#{base_sha}:policy.tsv")
  pkg_tree = run_git.call('rev-parse', "#{base_sha}:packages")
  a_blob = hash_blob.call("pub fn a() u32 { return 4; }\n")
  wf_blob = hash_blob.call("name: bad\n")

  bad_wf_tree = mktree.call([['100644', 'blob', wf_blob, "\xFFevil.yml".b]])
  gh_tree = mktree.call([['040000', 'tree', bad_wf_tree, 'workflows']])
  src_tree_mix = mktree.call([['100644', 'blob', a_blob, 'a.zig']])
  mix_raw_tree = mktree.call([
    ['040000', 'tree', gh_tree, '.github'],
    ['040000', 'tree', pkg_tree, 'packages'],
    ['100644', 'blob', pol_blob, 'policy.tsv'],
    ['040000', 'tree', src_tree_mix, 'src']
  ])
  mix_raw_sha = commit_tree.call(mix_raw_tree, base_sha, 'raw 0xff workflow plus code')
  mix_raw_json = File.join(dir, 'mix_raw_gs.json')
  raw_mix_out, raw_mix_err, raw_mix_st = Open3.capture3({'LC_ALL' => 'C'}, 'ruby', gs_cli, '--base', base_sha, '--head', mix_raw_sha, '--repo', repo_dir, '--json-out', mix_raw_json)
  abort "raw 0xff mixed PR unexpectedly succeeded" if raw_mix_st.success?
  abort "raw 0xff mixed PR aborted without JSON (#{raw_mix_err})" unless File.exist?(mix_raw_json)
  mix_raw_doc = JSON.parse(File.read(mix_raw_json))
  unless mix_raw_doc['ok'] == false && mix_raw_doc['classification'] == 'mixed' && mix_raw_doc['mixed'] == true &&
         mix_raw_doc['gate_files'] == ['.github/workflows/\\xFFevil.yml'] && mix_raw_doc['non_gate_files'] == ['src/a.zig'] &&
         mix_raw_doc['errors'].any? { |e| e.include?('PR mixes gate-surface files') } &&
         mix_raw_doc['errors'].any? { |e| e.include?('non-UTF-8 path in diff') }
    abort "raw 0xff mixed PR JSON mismatch: #{mix_raw_doc.inspect} (out=#{raw_mix_out})"
  end

  src_tree_bad = mktree.call([
    ['100644', 'blob', run_git.call('rev-parse', "#{base_sha}:src/a.zig"), 'a.zig'],
    ['100644', 'blob', a_blob, "\xFFbad.zig".b]
  ])
  code_raw_tree = mktree.call([
    ['040000', 'tree', pkg_tree, 'packages'],
    ['100644', 'blob', pol_blob, 'policy.tsv'],
    ['040000', 'tree', src_tree_bad, 'src']
  ])
  code_raw_sha = commit_tree.call(code_raw_tree, base_sha, 'raw 0xff non-gate file')
  code_raw_json = File.join(dir, 'code_raw_gs.json')
  _, code_raw_err, code_raw_st = Open3.capture3({'LC_ALL' => 'C'}, 'ruby', gs_cli, '--base', base_sha, '--head', code_raw_sha, '--repo', repo_dir, '--json-out', code_raw_json)
  abort "raw 0xff code PR unexpectedly succeeded" if code_raw_st.success?
  abort "raw 0xff code PR aborted without JSON (#{code_raw_err})" unless File.exist?(code_raw_json)
  code_raw_doc = JSON.parse(File.read(code_raw_json))
  unless code_raw_doc['ok'] == false && code_raw_doc['classification'] == 'non-gate-only' &&
         code_raw_doc['non_gate_files'] == ['src/\\xFFbad.zig'] &&
         code_raw_doc['errors'].any? { |e| e.include?('non-UTF-8 path in diff') }
    abort "raw 0xff code PR JSON mismatch: #{code_raw_doc.inspect}"
  end

  pvs_cli = File.join(__dir__, 'post-verdict-status.rb')
  status_store = File.join(dir, 'status_store.json')
  green_status_file = File.join(dir, 'green_status.json')
  File.write(green_status_file, JSON.generate({'context' => 'verdict', 'state' => 'success', 'description' => 'proved (5/5 code proved)'}))

  mix_gs_json = File.join(dir, 'mix_gs.json')
  nonce1 = 'nonce-job-1'
  _, _, mix_gs_st = Open3.capture3('ruby', gs_cli, '--base', base_sha, '--head', mix_sha, '--repo', repo_dir, '--job-nonce', nonce1, '--json-out', mix_gs_json)
  abort 'expected mixed PR gate-surface to exit 1' if mix_gs_st.success?

  _, p1_err, p1_st = Open3.capture3('ruby', pvs_cli, '--event', 'pull_request_target', '--target-sha', mix_sha,
                                    '--status-json', green_status_file, '--gate-surface-json', mix_gs_json,
                                    '--job-nonce', nonce1, '--dry-run-store', status_store)
  abort "PR post-verdict-status failed: #{p1_err}" unless p1_st.success?
  stored = JSON.parse(File.read(status_store))
  abort "mixed PR must force verdict=failure: #{stored.inspect}" unless stored.dig(mix_sha, 'verdict', 'state') == 'failure'
  pr_verdict_before = stored.dig(mix_sha, 'verdict').dup

  [
    ['workflow_dispatch', ''],
    ['workflow_run', 'pull_request'],
    ['workflow_run', 'workflow_dispatch'],
    ['workflow_run', 'push'],
    ['push', '']
  ].each do |ev, wf_ev|
    _, np_err, np_st = Open3.capture3('ruby', pvs_cli, '--event', ev, '--workflow-run-event', wf_ev,
                                      '--target-sha', mix_sha, '--status-json', green_status_file,
                                      '--dry-run-store', status_store)
    abort "non-PR trigger #{ev}/#{wf_ev} failed: #{np_err}" unless np_st.success?
    after = JSON.parse(File.read(status_store))
    abort "non-PR trigger #{ev}/#{wf_ev} altered PR verdict status!" unless after.dig(mix_sha, 'verdict') == pr_verdict_before
    abort "non-PR trigger #{ev}/#{wf_ev} did not use verdict/report" unless after.dig(mix_sha, 'verdict/report', 'state') == 'success'

    _, _, forced_st = Open3.capture3('ruby', pvs_cli, '--event', ev, '--workflow-run-event', wf_ev,
                                     '--target-sha', mix_sha, '--status-json', green_status_file,
                                     '--context', 'verdict', '--dry-run-store', status_store)
    abort "non-PR trigger #{ev}/#{wf_ev} allowed explicit verdict context" if forced_st.success?
  end

  _, _, no_gs_st = Open3.capture3('ruby', pvs_cli, '--event', 'pull_request_target', '--target-sha', mix_sha,
                                  '--status-json', green_status_file, '--job-nonce', nonce1, '--dry-run-store', status_store)
  abort 'PR post-verdict-status accepted missing gate-surface.json' if no_gs_st.success?

  _, _, bad_nonce_st = Open3.capture3('ruby', pvs_cli, '--event', 'pull_request_target', '--target-sha', mix_sha,
                                      '--status-json', green_status_file, '--gate-surface-json', mix_gs_json,
                                      '--job-nonce', 'wrong-nonce', '--dry-run-store', status_store)
  abort 'PR post-verdict-status accepted stale job_nonce' if bad_nonce_st.success?

  _, _, bad_sha_st = Open3.capture3('ruby', pvs_cli, '--event', 'pull_request_target', '--target-sha', gate_sha,
                                    '--status-json', green_status_file, '--gate-surface-json', mix_gs_json,
                                    '--job-nonce', nonce1, '--dry-run-store', status_store)
  abort 'PR post-verdict-status accepted gate-surface for wrong SHA' if bad_sha_st.success?

  ok_gs_json = File.join(dir, 'ok_gs.json')
  nonce2 = 'nonce-job-2'
  _, _, ok_gs_st = Open3.capture3('ruby', gs_cli, '--base', base_sha, '--head', gate_sha, '--repo', repo_dir, '--job-nonce', nonce2, '--json-out', ok_gs_json)
  abort 'expected gate-only PR gate-surface to exit 0' unless ok_gs_st.success?
  _, pr_ok_err, pr_ok_st = Open3.capture3('ruby', pvs_cli, '--event', 'pull_request_target',
                                          '--target-sha', gate_sha, '--status-json', green_status_file,
                                          '--gate-surface-json', ok_gs_json, '--job-nonce', nonce2, '--dry-run-store', status_store)
  abort "pull_request_target with same-job gate-surface failed: #{pr_ok_err}" unless pr_ok_st.success?
  after_ok = JSON.parse(File.read(status_store))
  abort 'pull_request_target did not write verdict=success' unless after_ok.dig(gate_sha, 'verdict', 'state') == 'success'

  wf_dir = File.expand_path('../../../.github/workflows', __dir__)
  if File.directory?(wf_dir)
    Dir.glob(File.join(wf_dir, '*.yml')).sort.each do |wf|
      next if File.basename(wf) == 'verdict.yml'
      body = File.read(wf)
      abort "non-verdict workflow #{File.basename(wf)} writes commit statuses" if body.include?('statuses/') || body =~ /statuses:\s*write/
    end
  end
end
puts 'Receipt v2 ledger checks passed'
