require_relative 'common'
require_relative 'ast_kernels'
require 'pathname'

module QuickLean
  module Generators
    module MetallibFunctions
      TOOL_NAME = 'vl0-metallib-functions'.freeze

      # Explicit artifact list only: `metallibs:` paths, or every `*.metallib` in
      # `metallib_dir:` supplied by this build. Never scans the repo or caches.
      def self.artifact_files(metallibs: nil, metallib_dir: nil)
        return metallibs.map(&:to_s) unless metallibs.nil?
        return [] if metallib_dir.nil? || metallib_dir.to_s.empty?
        dir = metallib_dir.to_s
        return [] unless File.directory?(dir)
        Dir.glob(File.join(dir, '*.metallib')).select { |p| File.file?(p) }.sort
      end

      # Real binary parser: `metal-objdump --syms` for the entry list and
      # `metal-objdump -d` for the normalized IR of each entry. No strings/nm.
      def self.inspect_metallib(path)
        return [nil, nil] unless File.file?(path)
        objdump = QuickLean::Generators.which('xcrun')
        return [nil, nil] unless objdump
        out, _err, code, = QuickLean::Generators.run_capture(
          ['xcrun', '-sdk', 'macosx', 'metal-objdump', '--syms', path]
        )
        return [nil, nil] unless code == 0
        syms = out.split("\n").map do |line|
          m = line.match(/\bFUNCTION_LIST\s+(\S+)\s*\z/)
          m ? m[1] : nil
        end.compact.uniq
        return [nil, nil] if syms.empty?
        ir = {}
        dout, _derr, dcode, = QuickLean::Generators.run_capture(
          ['xcrun', '-sdk', 'macosx', 'metal-objdump', '-d', path]
        )
        if dcode == 0
          current = nil
          body = []
          dout.split("\n").each do |line|
            if (m = line.match(/\Adefine\s+[^@]*@([A-Za-z_]\w*)\(/))
              current = m[1]
              body = [line]
            elsif current
              body << line
              if line == '}'
                ir[current] = body.join("\n")
                current = nil
                body = []
              end
            end
          end
        end
        records = syms.map { |s| { name: s, source: (ir[s] || s) } }
        [records, 'metal-objdump']
      end

      def self.normalize_inspector_result(res)
        return nil unless res.is_a?(Array) && res.size >= 1
        raw = res[0]
        return nil unless raw.is_a?(Array)
        records = []
        raw.each do |entry|
          if entry.is_a?(Hash) && entry[:name].is_a?(String)
            records << { name: entry[:name], source: entry[:source].to_s }
            next
          end
          tokens = entry.is_a?(Array) ? entry.flatten : [entry]
          tokens.each do |tok|
            next unless tok.is_a?(String)
            tok.split(/\s+/).each do |t|
              name = t.sub(/\A_+/, '')
              next unless name =~ /\A[A-Za-z_]\w*\z/
              next if %w[main T t U u D d S s B b C c].include?(name)
              records << { name: name, source: name }
            end
          end
        end
        records.uniq { |r| r[:name] }
      end

      def self.extract(root, metallibs: nil, inspector: nil, metallib_dir: nil)
        tool = QuickLean::Generators.tool(TOOL_NAME)
        if metallib_dir && !File.directory?(metallib_dir.to_s) && !Pathname.new(metallib_dir.to_s).absolute?
          alt = File.join(root, metallib_dir.to_s)
          metallib_dir = alt if File.directory?(alt)
        end
        if metallibs
          metallibs = metallibs.map { |p| (File.file?(p) || Pathname.new(p.to_s).absolute?) ? p : File.join(root, p.to_s) }
        end
        libs = artifact_files(metallibs: metallibs, metallib_dir: metallib_dir)
        lib_names = libs.map { |p| QuickLean::Generators.relative(root, p) }.sort
        if libs.empty?
          res = QuickLean::Generators.empty_result(TOOL_NAME, 'unverified: no metallib')
          res['metallib'] = {
            'files' => [],
            'status' => 'unverified',
            'reason' => 'no metallib',
            'reconciliation' => { 'ast_kernels' => 0, 'binary_symbols' => 0, 'source_only' => 0, 'binary_only' => 0 }
          }
          return res
        end

        records = []
        tool_name = nil
        failed = []
        libs.each do |lib|
          res = inspector ? inspector.call(lib) : inspect_metallib(lib)
          recs = normalize_inspector_result(res)
          if recs.nil?
            failed << lib
            next
          end
          tool_name ||= res[1] if res.is_a?(Array) && res[1].is_a?(String)
          records.concat(recs)
        end
        if records.empty?
          reason = failed.size == libs.size ? 'unverified: no metallib' : 'unverified: metallib has no function symbols'
          res = QuickLean::Generators.empty_result(TOOL_NAME, reason)
          res['metallib'] = { 'files' => lib_names, 'status' => 'unverified', 'reason' => reason }
          return res
        end
        by_name = {}
        records.each do |r|
          by_name[r[:name]] ||= []
          by_name[r[:name]] << r
        end

        ast_status, ast, build_shaders = AstKernels.metal_kernel_map(root)
        source_entries = ast_status == :ok ? ast : nil
        source_names = source_entries ? source_entries.values.map { |e| e[:name] }.uniq : []
        binary_names = by_name.keys.sort

        obligations = []
        binary_names.each do |name|
          recs = by_name[name]
          source = recs.map { |r| r[:source] }.sort.join("\n")
          matched = source_entries && source_names.include?(name)
          if source_entries.nil?
            ob = QuickLean::Generators.obligation(
              id: "metallib_functions:binary:#{name}",
              unit: name,
              source: source,
              claim: "Built metallib entry #{name} parsed from the binary",
              required: true,
              tool: tool,
              reason: 'unverified: AST unavailable for reconciliation'
            )
            obligations << ob
          elsif matched
            obligations << QuickLean::Generators.obligation(
              id: "metallib_functions:binary:#{name}",
              unit: name,
              source: source,
              claim: "Built metallib entry #{name} matches a source kernel",
              required: true,
              tool: tool
            )
          else
            obligations << QuickLean::Generators.obligation(
              id: "metallib_functions:binary:#{name}",
              unit: name,
              source: source,
              claim: "Built metallib entry #{name} matches a source kernel",
              required: true,
              tool: tool,
              status: 'refuted',
              reason: "metallib symbol #{name} has no matching source kernel AST"
            )
          end
        end

        source_only = []
        if source_entries
          source_names.each do |name|
            next if by_name.key?(name)
            entries = source_entries.values.select { |e| e[:name] == name }
            unit = entries.map { |e| "#{e[:rel]}:#{e[:name]}" }.sort.first
            source = entries.map { |e| e[:source] }.sort.join("\n")
            source_only << unit
            obligations << QuickLean::Generators.obligation(
              id: "metallib_functions:source_only:#{name}",
              unit: unit,
              source: source,
              claim: "Source kernel #{name} is present in the built metallib",
              required: true,
              tool: tool,
              status: 'refuted',
              reason: "source kernel #{name} is missing from the built metallib"
            )
          end
        end

        result = QuickLean::Generators.result(TOOL_NAME, obligations)
        result['metallib'] = {
          'files' => lib_names,
          'status' => (ast_status == :ok ? 'inspected' : 'unverified'),
          'tool' => tool_name.to_s,
          'reason' => (ast_status == :ok ? '' : "unverified: AST unavailable (#{ast})"),
          'reconciled_shaders' => (build_shaders || []),
          'reconciliation' => {
            'ast_kernels' => source_names.size,
            'binary_symbols' => binary_names.size,
            'source_only' => source_only.size,
            'binary_only' => binary_names.count { |n| !source_names.include?(n) && source_entries }
          }
        }
        result
      end
    end
  end
end
