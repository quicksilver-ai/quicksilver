require_relative 'common'
require_relative 'ast_kernels'

module QuickLean
  module Generators
    module RegistryEntries
      TOOL_NAME = 'vl0-registry-entries'.freeze
      BACKEND_REGISTRY = 'src/backend/registry.zig'.freeze
      BACKEND_KIND = 'src/backend/backend.zig'.freeze
      PLUGIN_REGISTRY = 'src/ext/plugin_registry.zig'.freeze
      PLUGIN_GLOB = 'packages/backends/*/src/plugin.zig'.freeze
      DISPATCH_GLOBS = [
        'src/ops.zig',
        'src/ext/llm.zig',
        'src/mlx_nax_gemm.zig',
        'src/mlx_nax_qmm.zig',
        'src/mlx_nax_sdpa.zig',
        'src/mlx_compat/*.zig',
        'src/backend/*.zig',
        'src/metal/*.zig'
      ].freeze
      NON_KERNEL_PREFIXES = %w[
        qs_plugin_ qs_backend_plugin_ qs_ext_ qs_ln_ qs_engine_
      ].freeze
      NON_KERNEL_NAMES = %w[
        qs_abi_version qs_version_string qs_engine_v1 qs_mlx_gemm_splitk_accum_bf16_f32
      ].freeze

      def self.unquote(text)
        s = text.to_s.strip
        if s.length >= 2 && s.start_with?('"') && s.end_with?('"')
          s[1...-1]
        else
          s
        end
      end

      def self.parse_decls(rows)
        decls = {}
        rows.each do |r|
          next unless %w[simple_var_decl fn_decl].include?(r[:tag])
          text = r[:text].to_s
          m = text.match(/\A(?:pub\s+)?(?:export\s+)?(const|fn)\s+([A-Za-z_]\w*)/)
          next unless m
          # Top-level declaration: starts at column 0 in the source.
          next unless text.lstrip == text
          decls[m[2]] = { kind: m[1], row: r, text: text }
        end
        decls
      end

      # Finds a method inside a container declaration (e.g. BackendKind.endpointName).
      def self.find_fn(rows, name)
        rows.each do |r|
          next unless r[:tag] == 'fn_decl'
          text = r[:text].to_s.lstrip
          next unless text =~ /\A(?:pub\s+)?fn\s+#{Regexp.escape(name)}\b/
          return { kind: 'fn', row: r, text: r[:text] }
        end
        nil
      end

      def self.children(rows, decl)
        r = decl[:row] || decl
        rows.select do |x|
          !(x[:start] == r[:start] && x[:stop] == r[:stop]) &&
            x[:start] >= r[:start] && x[:stop] <= r[:stop]
        end
      end

      def self.direct_switch_cases(rows, decl)
        cases = children(rows, decl).select { |x| x[:tag] == 'switch_case_one' || x[:tag] == 'switch_case_inline_one' || x[:tag] == 'switch_case_comma' }
        cases.reject do |c|
          cases.any? { |o| o != c && o[:start] <= c[:start] && o[:stop] >= c[:stop] && !(o[:start] == c[:start] && o[:stop] == c[:stop]) }
        end
      end

      def self.kind_to_default_endpoint(kind)
        kind == 'rdna4_hsa' ? 'rdna4' : kind
      end

      def self.scan_backend_registry(rows)
        decls = parse_decls(rows)
        out = []
        if (d = decls['QS_BACKEND_ABI_VERSION'])
          out << { key: 'abi_version', source: d[:text], group: :abi }
        end
        if (d = decls['valid_stems'])
          children(rows, d).select { |x| x[:tag] == 'string_literal' }.each do |x|
            stem = unquote(x[:text])
            next if stem.empty?
            out << { key: "stem_#{stem}", source: x[:text], group: :stems, value: stem }
          end
        end
        if (d = decls['g_dyn_vtables'])
          children(rows, d).select { |x| x[:tag] == 'enum_literal' }.each do |x|
            kind = x[:text].to_s.sub(/\A\./, '').strip
            next if kind.empty?
            out << { key: "slot_#{kind}", source: kind, group: :dyn, value: kind }
          end
        end
        out
      end

      def self.scan_backend_kind(rows)
        decls = parse_decls(rows)
        out = []
        if (d = decls['BackendKind'])
          children(rows, d).select { |x| x[:tag] == 'container_field_init' }.each do |x|
            m = x[:text].to_s.match(/\A([A-Za-z_]\w*)/)
            next unless m
            out << { key: "enum_#{m[1]}", source: x[:text], group: :enum, value: m[1] }
          end
        end
        if (d = decls['getVTable'])
          direct_switch_cases(rows, d).each do |c|
            kids = children(rows, c)
            lit = kids.find { |x| x[:tag] == 'enum_literal' }
            next unless lit
            kind = lit[:text].to_s.sub(/\A\./, '').strip
            out << { key: "vtable_#{kind}", source: c[:text], group: :vtable, value: kind }
          end
        end
        if (d = find_fn(rows, 'endpointName'))
          direct_switch_cases(rows, d).each do |c|
            kids = children(rows, c)
            lit = kids.find { |x| x[:tag] == 'enum_literal' }
            str = kids.find { |x| x[:tag] == 'string_literal' }
            next unless lit && str
            kind = lit[:text].to_s.sub(/\A\./, '').strip
            out << { key: "endpoint_#{kind}", source: c[:text], group: :endpoint, value: kind, endpoint: unquote(str[:text]) }
          end
        end
        out
      end

      def self.scan_plugin_registry(rows)
        decls = parse_decls(rows)
        out = []
        if (d = decls['QS_PLUGIN_ABI_VERSION'])
          out << { key: 'abi_version', source: d[:text], group: :abi }
        end
        if (d = decls['DEFAULT_INIT_SYMBOL'])
          str = children(rows, d).find { |x| x[:tag] == 'string_literal' }
          out << { key: 'default_init_symbol', source: d[:text], group: :default } if str
        end
        if (d = decls['DEFAULT_SHUTDOWN_SYMBOL'])
          str = children(rows, d).find { |x| x[:tag] == 'string_literal' }
          out << { key: 'default_shutdown_symbol', source: d[:text], group: :default } if str
        end
        { 'initSymbolForBackend' => 'init_symbol', 'shutdownSymbolForBackend' => 'shutdown_symbol' }.each do |fn, prefix|
          d = decls[fn]
          next unless d
          direct_switch_cases(rows, d).each do |c|
            kids = children(rows, c)
            lit = kids.find { |x| x[:tag] == 'enum_literal' }
            str = kids.find { |x| x[:tag] == 'string_literal' }
            next unless lit && str
            kind = lit[:text].to_s.sub(/\A\./, '').strip
            out << { key: "#{prefix}_#{kind}", source: c[:text], group: prefix.to_sym, value: kind, symbol: unquote(str[:text]) }
          end
        end
        out
      end

      def self.scan_backend_plugin(rel, rows)
        decls = parse_decls(rows)
        out = []
        if (d = decls['c_vtable'])
          strs = children(rows, d).select { |x| x[:tag] == 'string_literal' }.map { |x| unquote(x[:text]) }
          pkg = strs.first
          if pkg
            out << { key: 'vtable', source: d[:text], group: :plugin_vtable, rel: rel, package: pkg }
          end
        end
        rows.each do |r|
          next unless r[:tag] == 'fn_decl'
          m = r[:text].to_s.match(/\A(?:pub\s+)?export\s+fn\s+([A-Za-z_]\w*)/)
          next unless m
          out << { key: "export_#{m[1]}", source: r[:text], group: :plugin_export, rel: rel, fn_name: m[1] }
        end
        out
      end

      def self.kernel_dispatch_literals(root, rows_by_rel)
        entries = []
        rows_by_rel.keys.sort.each do |rel|
          rels = rows_by_rel[rel]
          seen = {}
          rels.each do |r|
            next unless r[:tag] == 'string_literal'
            name = unquote(r[:text])
            next if name.empty? || name !~ /\Aqs_[A-Za-z0-9_]+\z/
            next if NON_KERNEL_NAMES.include?(name)
            next if NON_KERNEL_PREFIXES.any? { |p| name.start_with?(p) }
            next if name.end_with?('_')
            seen[name] ||= []
            seen[name] << r[:text]
          end
          seen.keys.sort.each do |name|
            entries << { rel: rel, name: name, source: seen[name].sort.join("\n") }
          end
        end
        entries
      end

      def self.reconcile(root, sets, obligations, tool)
        kinds = sets[:enum] || []
        return if kinds.empty?
        other_sets = {
          vtable: sets[:vtable],
          dyn: sets[:dyn],
          init_symbol: sets[:init_symbol],
          shutdown_symbol: sets[:shutdown_symbol],
          endpoint: sets[:endpoint]
        }
        other_sets.each do |label, present|
          next if present.nil? || present.empty?
          (kinds - present).sort.each do |kind|
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:missing:#{label}:#{kind}",
              unit: "#{label}:#{kind}",
              source: "missing #{kind}",
              claim: "Backend kind #{kind} has a #{label} registry entry",
              required: true,
              tool: tool,
              status: 'refuted',
              reason: "backend kind #{kind} is missing from #{label} registry"
            )
          end
          (present - kinds).sort.each do |kind|
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:extra:#{label}:#{kind}",
              unit: "#{label}:#{kind}",
              source: "extra #{kind}",
              claim: "Registry entry #{kind} in #{label} matches a BackendKind variant",
              required: true,
              tool: tool,
              status: 'refuted',
              reason: "registry entry #{kind} in #{label} has no matching BackendKind variant"
            )
          end
        end
        if (endpoints = sets[:endpoint]) && !endpoints.empty?
          endpoint_by_kind = sets[:endpoint_by_kind] || {}
          kinds.each do |kind|
            want = kind_to_default_endpoint(kind)
            got = endpoint_by_kind[kind]
            next if got == want
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:endpoint_map:#{kind}",
              unit: "endpoint:#{kind}",
              source: "#{kind}=>#{got}",
              claim: "Backend kind #{kind} maps to endpoint #{want}",
              required: true,
              tool: tool,
              status: 'refuted',
              reason: "backend kind #{kind} endpoint is #{got.inspect}, expected #{want}"
            )
          end
        end
        if (stems = sets[:stems])
          expected = kinds.flat_map do |kind|
            ep = kind_to_default_endpoint(kind)
            ["libquick#{ep}", "quick#{ep}", "libquicksilver_backend_#{ep}"]
          end.uniq
          (expected - stems).sort.each do |stem|
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:missing:stem:#{stem}",
              unit: "stem:#{stem}",
              source: "missing #{stem}",
              claim: "Backend library stem #{stem} is registered",
              required: true,
              tool: tool,
              status: 'refuted',
              reason: "expected backend library stem #{stem} is missing"
            )
          end
          (stems - expected).sort.each do |stem|
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:extra:stem:#{stem}",
              unit: "stem:#{stem}",
              source: "extra #{stem}",
              claim: "Backend library stem #{stem} matches a BackendKind variant",
              required: true,
              tool: tool,
              status: 'refuted',
              reason: "registered backend library stem #{stem} has no matching backend kind"
            )
          end
        end
        if (plugin_endpoints = sets[:plugin_endpoints])
          expected_eps = kinds.map { |k| kind_to_default_endpoint(k) }.uniq
          (expected_eps - plugin_endpoints).sort.each do |ep|
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:missing:plugin:#{ep}",
              unit: "plugin:#{ep}",
              source: "missing plugin #{ep}",
              claim: "Backend plugin package exists for endpoint #{ep}",
              required: true,
              tool: tool,
              status: 'refuted',
              reason: "no backend plugin package found for endpoint #{ep}"
            )
          end
          (plugin_endpoints - expected_eps).sort.each do |ep|
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:extra:plugin:#{ep}",
              unit: "plugin:#{ep}",
              source: "extra plugin #{ep}",
              claim: "Backend plugin package #{ep} matches a BackendKind variant",
              required: true,
              tool: tool,
              status: 'refuted',
              reason: "backend plugin package endpoint #{ep} has no matching backend kind"
            )
          end
        end
      end

      def self.extract(root, metallib_names: nil)
        tool = QuickLean::Generators.tool(TOOL_NAME)
        obligations = []
        scans = []
        rels = [BACKEND_REGISTRY, BACKEND_KIND, PLUGIN_REGISTRY].select { |r| File.file?(File.join(root, r)) }
        plugin_rels = QuickLean::Generators.glob(root, PLUGIN_GLOB)
        dispatch_rels = DISPATCH_GLOBS.flat_map { |g| QuickLean::Generators.glob(root, g) }.uniq.sort
        all_rels = (rels + plugin_rels + dispatch_rels).uniq.sort
        ast = QuickLean::Generators.ast_rows(root, all_rels)
        if ast[:error]
          return QuickLean::Generators.empty_result(TOOL_NAME, "unverified: #{ast[:error]}")
        end
        rows_by_rel = ast[:rows]

        sets = {}
        [BACKEND_REGISTRY, BACKEND_KIND, PLUGIN_REGISTRY].each do |rel|
          rows = rows_by_rel[rel]
          next unless rows
          items = case rel
                  when BACKEND_REGISTRY then scan_backend_registry(rows)
                  when BACKEND_KIND then scan_backend_kind(rows)
                  else scan_plugin_registry(rows)
                  end
          items.each do |item|
            scans << item.merge(rel: rel)
            g = item[:group]
            next unless %i[enum vtable dyn init_symbol shutdown_symbol endpoint stems].include?(g)
            if g == :stems
              (sets[:stems] ||= []) << item[:value]
            elsif g == :endpoint
              (sets[:endpoint] ||= []) << item[:value]
              (sets[:endpoint_by_kind] ||= {})[item[:value]] = item[:endpoint]
            else
              (sets[g] ||= []) << item[:value]
            end
          end
        end
        plugin_rel_by_pkg = {}
        plugin_rels.each do |rel|
          rows = rows_by_rel[rel]
          next unless rows
          items = scan_backend_plugin(rel, rows)
          items.each do |item|
            scans << item.merge(rel: rel)
            if item[:group] == :plugin_vtable
              pkg = item[:package].to_s
              ep = pkg.start_with?('quick') ? pkg.sub(/\Aquick/, '') : pkg
              (sets[:plugin_endpoints] ||= []) << ep
              plugin_rel_by_pkg[pkg] = rel
            end
          end
        end
        sets.each_value { |v| v.uniq! if v.is_a?(Array) }

        scans.each do |item|
          rel = item[:rel]
          key = item[:key]
          unit = "#{rel}:#{key}"
          obligations << QuickLean::Generators.obligation(
            id: "registry_entries:entry:#{unit}",
            unit: unit,
            source: item[:source].to_s,
            claim: "Registry entry #{key} in #{rel} has the hashed AST declaration",
            required: true,
            tool: tool
          )
        end

        reconcile(root, sets, obligations, tool) if File.file?(File.join(root, BACKEND_KIND))

        ast_status, ast_map, _build_shaders = AstKernels.metal_kernel_map(root)
        ast_kernel_names = ast_status == :ok ? ast_map.values.map { |e| e[:name] }.uniq : nil
        dispatch = kernel_dispatch_literals(root, rows_by_rel)
        dispatch.each do |e|
          unit = "kernel_dispatch:#{e[:rel]}:#{e[:name]}"
          status = 'unverified'
          reason = nil
          if ast_status == :error
            status = 'unverified'
            reason = "unverified: AST unavailable (#{ast_map})"
          elsif ast_kernel_names && !ast_kernel_names.include?(e[:name])
            status = 'refuted'
            reason = "registered kernel #{e[:name]} in #{e[:rel]} has no matching AST kernel"
          elsif metallib_names && !metallib_names.include?(e[:name])
            status = 'refuted'
            reason = "registered kernel #{e[:name]} in #{e[:rel]} is missing from the built metallib"
          end
          obligations << QuickLean::Generators.obligation(
            id: "registry_entries:kernel_dispatch:#{e[:rel]}:#{e[:name]}",
            unit: unit,
            source: e[:source],
            claim: "Host dispatch entry #{e[:name]} in #{e[:rel]} matches an AST kernel",
            required: true,
            tool: tool,
            status: status,
            reason: reason
          )
        end

        QuickLean::Generators.result(TOOL_NAME, obligations)
      end
    end
  end
end
