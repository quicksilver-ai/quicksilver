require_relative 'common'

module QuickLean
  module Generators
    module Exports
      TOOL_NAME = 'vl0-exports'.freeze

      # Real binary parser: `nm -gU` (macOS) / `nm -D` (ELF) for the external
      # symbol list, `otool -tV` / `objdump -d` for the normalized function body.
      def self.inspect_library(path)
        return [nil, nil] unless File.file?(path)
        nm = QuickLean::Generators.which('nm')
        return [nil, nil] unless nm
        out, _err, code, = QuickLean::Generators.run_capture(['nm', '-gU', path])
        if code != 0
          out, _err, code, = QuickLean::Generators.run_capture(['nm', '-D', path])
        end
        return [nil, nil] unless code == 0
        syms = out.split("\n").map do |line|
          m = line.match(/\A[0-9a-fA-F]+\s+([Tt])\s+(\S+)\s*\z/)
          m ? m[2] : nil
        end.compact.uniq
        return [nil, nil] if syms.empty?
        bodies = disassemble(path)
        records = syms.map do |sym|
          clean = sym.sub(/\A_+/, '')
          body = bodies[sym] || bodies[clean]
          if body.nil?
            suffix = ".#{clean}"
            match = bodies.find { |k, _| k.end_with?(suffix) }
            body = match[1] if match
          end
          { name: clean, raw: sym, source: body || sym }
        end
        records = records.reject { |r| r[:name].empty? || r[:name].start_with?('__mh_', '_dso_handle') }
        records = records.reject { |r| r[:name] == 'dso_handle' || r[:name] == 'mh_dylib_header' }
        [records, 'nm']
      end

      def self.disassemble(path)
        otool = QuickLean::Generators.which('otool')
        out = nil
        if otool
          o, _e, c, = QuickLean::Generators.run_capture([otool, '-tV', path])
          out = o if c == 0
        end
        if out.nil?
          objdump = QuickLean::Generators.which('objdump')
          if objdump
            o, _e, c, = QuickLean::Generators.run_capture([objdump, '-d', path])
            out = o if c == 0
          end
        end
        return {} unless out
        parse_disassembly(out)
      end

      # Parses macOS `otool -tV` (`_sym:` labels + `<hex>\t...` instruction lines)
      # and Linux `objdump -d` (`<hex> <sym>:` labels + `  <hex>:\t...` lines).
      def self.parse_disassembly(out)
        bodies = {}
        current = nil
        lines = []
        out.to_s.split("\n").each do |line|
          label = nil
          if (m = line.match(/\A\s*([0-9a-fA-F]+)\s+<([^>]+)>:\s*\z/))
            label = m[2]
          elsif (m = line.match(/\A(_?[A-Za-z_.$][\w.$]*):\s*\z/))
            label = m[1]
          end
          if label
            bodies[current] = lines.join("\n") if current
            current = label.sub(/\A_+/, '')
            lines = []
          elsif (m = line.match(/\A\s*[0-9a-fA-F]+:\t(.*)\z/))
            next unless current
            rest = m[1]
            # objdump separates encoded bytes from disassembly with a tab.
            rest = rest.split("\t", 2).last.to_s.strip if rest.include?("\t")
            rest = normalize_instruction(rest)
            lines << rest
          elsif (m = line.match(/\A[0-9a-fA-F]+\t(.*)\z/))
            next unless current
            lines << normalize_instruction(m[1])
          end
        end
        bodies[current] = lines.join("\n") if current
        bodies
      end

      def self.normalize_instruction(rest)
        rest = rest.to_s.strip.gsub(/\s+/, ' ')
        mnem = rest.split(' ', 2).first.to_s
        # Addresses of branch targets and literal pools shift when another
        # symbol changes size; normalize them so one edit changes one unit.
        if mnem =~ /\A(?:b|b\.\w+|bl|bl\w*|cbz|cbnz|tbz|tbnz|adrp|jmp|j[a-z]{1,4}|call\w*)\z/
          rest = rest.gsub(/0x[0-9a-fA-F]+/, 'ADDR').gsub(/\b[0-9a-fA-F]+\s+</, 'ADDR <')
        end
        rest
      end

      def self.normalize_inspector_result(res)
        return nil unless res.is_a?(Array) && res.size >= 1
        raw = res[0]
        return nil unless raw.is_a?(Array)
        records = []
        raw.each do |entry|
          if entry.is_a?(Hash) && entry[:name].is_a?(String)
            records << { name: entry[:name], raw: "_#{entry[:name]}", source: entry[:source].to_s }
            next
          end
          # Accept [address, 'T', '_symbol'], ['_symbol', ...], or
          # ['qs_symbol']. A string entry that is not a symbol token (e.g. a
          # tool name) is not an export.
          tokens = entry.is_a?(Array) ? entry.flatten : [entry]
          candidates = []
          tokens.each do |tok|
            next unless tok.is_a?(String)
            tok.split(/\s+/).each do |t|
              t = t.strip
              next if t.empty? || t =~ /\A[0-9a-fA-F]+\z/
              next if %w[T t U u D d S s B b C c W w].include?(t)
              next if %w[nm otool objdump metal-objdump llvm-objdump].include?(t)
              candidates << t if t =~ /\A_?[A-Za-z_]\w*\z/
            end
          end
          name = candidates.find { |c| c =~ /\A_?(?:qs_|mlx_)/ } || candidates.first
          next if name.nil?
          clean = name.sub(/\A_+/, '')
          next if clean.empty? || clean == 'dso_handle' || clean == 'mh_dylib_header'
          records << { name: clean, raw: name, source: name }
        end
        records.uniq { |r| r[:name] }
      end

      def self.extract(root, library: nil, inspector: nil, lib_path: nil, library_path: nil)
        tool = QuickLean::Generators.tool(TOOL_NAME)
        explicit = library || lib_path || library_path
        lib = explicit.nil? ? nil : explicit.to_s
        if lib.nil? || lib.empty? || (!inspector && !File.file?(lib))
          res = QuickLean::Generators.empty_result(TOOL_NAME, 'unverified: no built library')
          res['library'] = {
            'path' => lib ? QuickLean::Generators.relative(root, lib) : nil,
            'status' => 'unverified',
            'reason' => 'no built library'
          }
          return res
        end
        res = inspector ? inspector.call(lib) : inspect_library(lib)
        records = normalize_inspector_result(res)
        if records.nil? || records.empty?
          e = QuickLean::Generators.empty_result(TOOL_NAME, 'unverified: no built library')
          e['library'] = {
            'path' => QuickLean::Generators.relative(root, lib),
            'status' => 'unverified',
            'reason' => 'no exported symbols parsed from the built library'
          }
          return e
        end
        obligations = records.map do |r|
          QuickLean::Generators.obligation(
            id: "exports:#{r[:name]}",
            unit: r[:name],
            source: r[:source],
            claim: "Built library exports #{r[:name]} with the hashed symbol body",
            required: true,
            tool: tool
          )
        end
        result = QuickLean::Generators.result(TOOL_NAME, obligations)
        result['library'] = {
          'path' => QuickLean::Generators.relative(root, lib),
          'status' => 'inspected',
          'tool' => (res.is_a?(Array) && res[1].is_a?(String) ? res[1] : 'inspector'),
          'reason' => ''
        }
        result
      end
    end
  end
end
