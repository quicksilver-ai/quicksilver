require 'json'
require 'digest'
require_relative 'policy'

module QuickProof
  # Verdict ledger (receipt v2): every claim passes only when proved from the
  # hashed artifact by its declared tool. policy.tsv is the sole owner of
  # `required` and `category` — generators must not set them, and any uncovered
  # unit is an error.
  class ReceiptV2
    API = 'quickproof/v2'.freeze
    SCHEMA = 'quickproof/receipt/v2'.freeze
    GENERATORS_SCHEMA = 'quickproof/generators/v2'.freeze
    STATES = %w[unverified proved refuted].freeze
    TERMINAL_STATES = %w[proved refuted].freeze
    CATEGORIES = %w[code model device].freeze
    HEX64 = /\A[0-9a-f]{64}\z/.freeze
    REQUIRED_GENERATORS = %w[
      ast_kernels
      exports
      lockfiles
      metallib_functions
      registry_entries
    ].freeze

    # Canonical gate-surface paths (#238/#240). A PR touching any gate-surface
    # path must change nothing outside this surface.
    GATE_SURFACE_FILES = %w[
      docs/MLX-COVERAGE.tsv
      packages/quickproof/check.sh
      packages/quickproof/extract.sh
      packages/quickproof/pipeline.json
      packages/quickproof/plugins/gate-surface.rb
      packages/quickproof/plugins/policy.rb
      packages/quickproof/plugins/post-verdict-status.rb
      packages/quickproof/plugins/receipt.rb
      packages/quickproof/plugins/receipt_v2.rb
      packages/quickproof/plugins/receipt-test.rb
      packages/quickproof/plugins/run.rb
      packages/quickproof/plugins/test.rb
      packages/quickproof/plugins/verify-receipt.rb
      packages/quickproof/quickpack.lock
      packages/quickproof/quickpack.yaml
      packages/quickproof/quicksilver/Audit.lean
      packages/quickproof/quicksilver/abi/generate-coverage.sh
      packages/quickproof/quicksilver/abi/merge-coverage.py
      packages/quickproof/quicksilver/targets/homology-map.tsv
      packages/quickproof/quicksilver/verify.sh
      packages/quickproof/quicksilver/verify_mlx_pin.py
      policy.tsv
      scripts/abi/check-model.py
      scripts/check-kernel-groups-aot.sh
      scripts/check-workflow-pipefail.rb
      scripts/precompile_metallibs.sh
      scripts/read_depfile.zig
      scripts/test-vl-d-c-gates.sh
    ].freeze

    # packages/quickproof/gate/ holds the proof gate and its pins (gate/README.md):
    # a bump of the pinned llvmlean commit or LLVM release is a gate-surface change.
    GATE_SURFACE_PREFIXES = %w[
      .github/workflows/
      packages/quickproof/gate/
      packages/quickproof/plugins/generators/
      packages/quickproof/quicksilver/homology/
      scripts/ci/
    ].freeze

    GATE_SURFACE_FILES_B = GATE_SURFACE_FILES.map(&:b).freeze
    GATE_SURFACE_PREFIXES_B = GATE_SURFACE_PREFIXES.map(&:b).freeze

    attr_reader :generators, :obligations, :expected_generators, :model_theorems, :policy

    def self.gate_surface_path?(rel_path)
      return false unless rel_path.is_a?(String) && !rel_path.empty?
      norm = rel_path.b.sub(%r{\A\./}n, ''.b)
      return true if GATE_SURFACE_FILES_B.include?(norm)
      return true if GATE_SURFACE_PREFIXES_B.any? { |p| norm.start_with?(p) }
      return true if norm.match?(%r{\A(.*/)?targets/[^/]+\.json\z}n)
      return true if norm.match?(%r{\A(.*/)?policy\.tsv\z}n)
      return true if norm.match?(%r{\A(.*/)?homology-map\.tsv\z}n)
      false
    end

    def initialize(policy:, expected_generators: REQUIRED_GENERATORS, model_theorems: nil)
      raise ArgumentError, 'policy must be a QuickProof::Policy' unless policy.is_a?(QuickProof::Policy)
      unless expected_generators.is_a?(Array) && !expected_generators.empty? &&
             expected_generators.all? { |g| g.is_a?(String) && !g.empty? }
        raise ArgumentError, 'expected_generators must be a non-empty list of names'
      end
      unless model_theorems.nil? || (model_theorems.is_a?(Integer) && model_theorems >= 0)
        raise ArgumentError, 'model_theorems must be nil or a non-negative integer'
      end
      @policy = policy
      @expected_generators = expected_generators.uniq.sort.freeze
      @model_theorems = model_theorems
      @generators = {}
      @obligations = {}
      @settled = {}
    end

    def self.validate_tool!(tool)
      unless tool.is_a?(Hash) &&
             tool['name'].is_a?(String) && !tool['name'].empty? &&
             tool['version'].is_a?(String) && !tool['version'].empty?
        raise ArgumentError, 'tool must have non-empty string name and version'
      end
      {'name' => tool['name'], 'version' => tool['version']}
    end

    def self.validate_obligation!(ob, allow_proved: true)
      raise ArgumentError, 'obligation must be an object' unless ob.is_a?(Hash)
      id = ob['id']
      unit = ob['unit']
      unit_hash = ob['unit_hash']
      claim = ob['claim']
      status = ob['status']
      reason = ob['reason']
      raise ArgumentError, 'obligation id must be a non-empty string' unless id.is_a?(String) && !id.empty?
      if ob.key?('required')
        raise ArgumentError, "obligation #{id}: generators must not set required (owned solely by #{Policy::FILE_NAME})"
      end
      if ob.key?('category')
        raise ArgumentError, "obligation #{id}: generators must not set category (owned solely by #{Policy::FILE_NAME})"
      end
      unless unit.is_a?(String) && !unit.empty? && !unit.include?("\n") && !unit.include?("\r")
        raise ArgumentError, "obligation #{id}: unit must be a non-empty single-line string"
      end
      raise ArgumentError, "obligation #{id}: unit_hash must be 64 lowercase hex chars" unless unit_hash.is_a?(String) && HEX64.match?(unit_hash)
      raise ArgumentError, "obligation #{id}: claim must be a non-empty string" unless claim.is_a?(String) && !claim.empty?
      raise ArgumentError, "obligation #{id}: invalid status #{status.inspect}" unless STATES.include?(status)
      raise ArgumentError, "obligation #{id}: generators may not emit proved obligations" if !allow_proved && status == 'proved'
      raise ArgumentError, "obligation #{id}: reason must be a string" if !reason.nil? && !reason.is_a?(String)
      tool = validate_tool!(ob['tool'])
      entry = {
        'id' => id,
        'unit' => unit,
        'unit_hash' => unit_hash,
        'claim' => claim,
        'tool' => tool,
        'status' => status
      }
      entry['reason'] = reason unless reason.nil?
      entry
    end

    def register_generator(name, tool:, obligations:)
      raise ArgumentError, 'generator name must be a non-empty string' unless name.is_a?(String) && !name.empty?
      raise ArgumentError, "duplicate generator #{name}" if @generators.key?(name)
      raise ArgumentError, "generator #{name}: obligations must be an array" unless obligations.is_a?(Array)
      valid_tool = self.class.validate_tool!(tool)
      validated = obligations.map { |ob| self.class.validate_obligation!(ob, allow_proved: false) }
      validated.each do |entry|
        raise ArgumentError, "duplicate obligation id #{entry['id']}" if @obligations.key?(entry['id'])
        policy_row = @policy.resolve!(entry['unit'])
        @obligations[entry['id']] = entry.merge(
          'generator' => name,
          'required' => policy_row.required,
          'policy_claim_kind' => policy_row.claim_kind,
          'category' => policy_row.category
        )
        @settled[entry['id']] = entry['status'] if TERMINAL_STATES.include?(entry['status'])
      end
      @generators[name] = {'tool' => valid_tool, 'count' => validated.size}
    end

    # Record a terminal result (`proved` or `refuted`) for an unsettled obligation.
    # `proved` and `refuted` are terminal; any conflicting entry (including after a crash) raises.
    def record_result(id, status:, tool:, unit_hash:, reason: nil)
      ob = @obligations[id]
      raise ArgumentError, "unknown obligation #{id}" unless ob
      raise ArgumentError, "record_result requires terminal status (proved or refuted), got #{status.inspect}" unless TERMINAL_STATES.include?(status)
      if @settled.key?(id)
        raise ArgumentError, "conflicting result for obligation #{id} (already #{@settled[id]})"
      end
      if ob['category'] == 'device' && status == 'proved'
        raise ArgumentError, "device obligation #{id} is withdrawn and cannot be proved"
      end
      valid_tool = self.class.validate_tool!(tool)
      unless unit_hash.is_a?(String) && HEX64.match?(unit_hash) && ob['unit_hash'] == unit_hash
        raise ArgumentError, "unit_hash mismatch for obligation #{id}"
      end
      unless ob['tool'] == valid_tool
        raise ArgumentError, "tool mismatch for obligation #{id}"
      end
      ob['status'] = status
      @settled[id] = status
      if reason.nil?
        ob.delete('reason')
      else
        raise ArgumentError, 'reason must be a string' unless reason.is_a?(String)
        ob['reason'] = reason
      end
      ob
    end

    # A tool crash stays `unverified` and settles the obligation for this run so
    # a later conflicting entry cannot mark it `proved` or overwrite a terminal state.
    def record_tool_crash(id, reason: 'tool crashed')
      ob = @obligations[id]
      raise ArgumentError, "unknown obligation #{id}" unless ob
      raise ArgumentError, 'reason must be a non-empty string' unless reason.is_a?(String) && !reason.empty?
      if @settled.key?(id)
        raise ArgumentError, "conflicting tool crash for obligation #{id} (already #{@settled[id]})"
      end
      ob['status'] = 'unverified'
      ob['reason'] = reason
      @settled[id] = 'crashed'
      ob
    end

    # Reuse a `proved` code obligation from a trusted base-branch ledger only when
    # unit, unit_hash, tool, claim, and policy_claim_kind are identical and the
    # obligation is unsettled. Never reuses device/model or overwrites refuted/crashed.
    def reuse_from_base(base_doc)
      unless base_doc.is_a?(Hash) && base_doc['schema'] == SCHEMA && base_doc['obligations'].is_a?(Array)
        raise ArgumentError, 'base ledger must be a valid quickproof/receipt/v2 object'
      end
      base_by_id = {}
      base_doc['obligations'].each do |entry|
        raise ArgumentError, 'base ledger obligation must be an object' unless entry.is_a?(Hash)
        id = entry['id']
        raise ArgumentError, 'base ledger obligation missing id' unless id.is_a?(String) && !id.empty?
        raise ArgumentError, "duplicate obligation id #{id} in base ledger" if base_by_id.key?(id)
        base_by_id[id] = entry
      end

      reused = 0
      @obligations.each do |id, ob|
        next if @settled.key?(id)
        next unless ob['category'] == 'code'
        prev = base_by_id[id]
        next unless prev && prev['status'] == 'proved' && prev['category'] == 'code'
        next unless prev['unit'] == ob['unit'] &&
                    prev['unit_hash'].is_a?(String) && HEX64.match?(prev['unit_hash']) &&
                    prev['unit_hash'] == ob['unit_hash'] &&
                    prev['tool'] == ob['tool'] &&
                    prev['claim'] == ob['claim'] &&
                    prev['policy_claim_kind'] == ob['policy_claim_kind']
        ob['status'] = 'proved'
        ob['reused_from_base'] = true
        ob.delete('reason')
        @settled[id] = 'proved'
        reused += 1
      end
      reused
    end

    def self.from_generators_json(json_str, policy:, expected_generators: REQUIRED_GENERATORS, model_theorems: nil)
      data = JSON.parse(json_str)
      raise ArgumentError, 'generators payload must be an object' unless data.is_a?(Hash)
      raise ArgumentError, 'invalid generators schema' unless data['schema'] == GENERATORS_SCHEMA
      unless data['ok'] == true
        errs = data['errors'].is_a?(Array) ? data['errors'].join('; ') : data['errors'].to_s
        raise ArgumentError, "generators payload must have ok=true (got #{data['ok'].inspect})#{errs.empty? ? '' : ": #{errs}"}"
      end
      if data.key?('errors')
        unless data['errors'].is_a?(Array) && data['errors'].empty?
          errs = data['errors'].is_a?(Array) ? data['errors'].join('; ') : data['errors'].inspect
          raise ArgumentError, "generators payload reported errors: #{errs}"
        end
      end
      gens = data['generators']
      raise ArgumentError, 'generators field must be an object' unless gens.is_a?(Hash)
      ledger = new(policy: policy, expected_generators: expected_generators, model_theorems: model_theorems)
      gens.keys.sort.each do |name|
        spec = gens[name]
        raise ArgumentError, "generator #{name} must be an object" unless spec.is_a?(Hash)
        ledger.register_generator(
          name,
          tool: spec['tool'],
          obligations: spec['obligations']
        )
      end
      ledger
    end

    def fold
      sorted_gens = {}
      @generators.keys.sort.each { |k| sorted_gens[k] = @generators[k] }
      sorted_obs = @obligations.keys.sort.map { |k| @obligations[k] }

      device_obs = sorted_obs.select { |o| o['category'] == 'device' }
      if device_obs.any? { |o| o['status'] == 'proved' }
        raise ArgumentError, 'device obligations are withdrawn and must never be proved'
      end

      missing_gens = @expected_generators.reject { |g| sorted_gens.key?(g) }
      empty_gens = sorted_gens.select { |_, g| g['count'].to_i <= 0 }.keys.sort
      required_obs = sorted_obs.select { |o| o['required'] == true }
      code_obs = sorted_obs.select { |o| o['category'] == 'code' }
      required_code_obs = required_obs.select { |o| o['category'] == 'code' }
      code_proved = code_obs.count { |o| o['status'] == 'proved' }
      required_proved = required_code_obs.count { |o| o['status'] == 'proved' }
      required_unverified = required_obs.count { |o| o['status'] == 'unverified' }
      refuted_count = sorted_obs.count { |o| o['status'] == 'refuted' }
      gens_without_required = sorted_gens.keys.reject do |g|
        required_code_obs.any? { |o| o['generator'] == g }
      end

      verdict = if refuted_count > 0
                  'refuted'
                elsif missing_gens.empty? && gens_without_required.empty? && required_unverified == 0
                  'proved'
                else
                  'unverified'
                end
      passed = (verdict == 'proved')

      {
        'api' => API,
        'schema' => SCHEMA,
        'verdict' => verdict,
        'passed' => passed,
        'expected_generators' => @expected_generators,
        'missing_generators' => missing_gens,
        'empty_generators' => empty_gens,
        'generators_without_required' => gens_without_required,
        'policy' => {
          'file' => Policy::FILE_NAME,
          'rows' => @policy.summary
        },
        'summary' => {
          'code_obligations_proved' => code_proved,
          'code_obligations_total' => code_obs.size,
          'required_proved' => required_proved,
          'required_unverified' => required_unverified,
          'refuted' => refuted_count,
          'device_obligations_unverified' => device_obs.size,
          'model_theorems' => @model_theorems,
          'device' => 'unverified, no GPU runner'
        },
        'generators' => sorted_gens,
        'obligations' => sorted_obs
      }
    end

    def snapshot
      JSON.pretty_generate(fold) + "\n"
    end

    def self.report_lines(doc)
      summary = doc.fetch('summary')
      models = summary.fetch('model_theorems')
      model_line = models.nil? ? 'model theorems: not generated (not code)' : "model theorems: #{models} (not code)"
      [
        "code obligations proved: #{summary.fetch('code_obligations_proved')} of #{summary.fetch('code_obligations_total')}",
        model_line,
        "device: #{summary.fetch('device')}",
        "verdict: #{doc.fetch('verdict')} (passed=#{doc.fetch('passed')})"
      ]
    end

    # GitHub commit status payload carrying the real fold verdict (never green while unverified).
    def self.commit_status_payload(doc, report_only: true)
      summary = doc.fetch('summary')
      verdict = doc.fetch('verdict')
      proved = summary.fetch('code_obligations_proved')
      total = summary.fetch('code_obligations_total')
      state = doc.fetch('passed') ? 'success' : 'failure'
      desc = if report_only
               if state == 'success'
                 "VL-A report-only: verdict=proved (#{proved}/#{total} code proved); check not required yet"
               else
                 "VL-A report-only: verdict=#{verdict} (#{proved}/#{total} code proved); job exits 0 only because check is not required yet"
               end
             else
               "verdict=#{verdict} (#{proved}/#{total} code proved)"
             end
      {
        'context' => 'verdict',
        'state' => state,
        'description' => desc[0, 140]
      }
    end

    def self.failure_status_payload(reason:, report_only: true)
      clean = reason.to_s.gsub(/\s+/, ' ').strip
      clean = 'verdict fold failed' if clean.empty?
      prefix = report_only ? 'VL-A report-only: ' : ''
      {
        'context' => 'verdict',
        'state' => 'failure',
        'description' => "#{prefix}#{clean}"[0, 140]
      }
    end
  end
end
