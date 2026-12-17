require_relative 'common'

module QuickLean
  module Generators
    module AstKernels
      TOOL_NAME = 'vl0-ast-kernels'.freeze
      METAL_GLOB = 'src/metal/*.metal'.freeze
      CUDA_GLOB = 'src/cuda/*.cu'.freeze
      ZIG_GLOB = 'src/**/*.zig'.freeze

      DIRECT_RE = /^[ \t]*kernel\s+void\s+([A-Za-z_]\w*)\s*\(/.freeze
      ATTR_RE = /\[\[\s*kernel[^\]]*\]\][ \t\r\n]*(?:template\s+)?void\s+([A-Za-z_]\w*)\s*\(/m.freeze
      HOST_NAME_RE = /\b[A-Za-z_]\w*INSTANTIATE\s*\(\s*"([A-Za-z_][\w]*)"\s*,\s*([A-Za-z_]\w*)/.freeze
      CUDA_RE = /__global__\s+void\s+([A-Za-z_]\w*)\s*\(/.freeze
      ZIG_EMBED_RE = /^[ \t]*\\\\[ \t]*(?:kernel\s+void|\[\[\s*kernel[^\]]*\]\][ \t]*void|extern\s+"C"\s+__global__\s+void)\s+([A-Za-z_]\w*)\s*\(/.freeze

      def self.declaration_at(text, name_index)
        line_start = text.rindex("\n", name_index)
        line_start = line_start ? line_start + 1 : 0
        brace = text.index('{', name_index)
        return text[line_start..-1].to_s unless brace
        sig = text[name_index...brace]
        return text[line_start..-1].to_s if sig.include?(';')
        slice = QuickLean::Generators.brace_slice(text, brace)
        return text[line_start..-1].to_s unless slice
        text[line_start...line_start + slice.length]
      end

      def self.metal_entries(text)
        entries = {}
        text.scan(DIRECT_RE) do
          m = Regexp.last_match
          idx = m.begin(1)
          entries[m[1]] = declaration_at(text, idx)
        end
        text.scan(ATTR_RE) do
          m = Regexp.last_match
          next if m[1] == 'func'
          idx = m.begin(1)
          entries[m[1]] = declaration_at(text, idx)
        end
        text.scan(HOST_NAME_RE) do
          m = Regexp.last_match
          name = m[1]
          func = m[2]
          next if entries.key?(name)
          line_start = text.rindex("\n", m.begin(0))
          line_start = line_start ? line_start + 1 : 0
          line_end = text.index("\n", m.end(0)) || text.length
          macro_line = text[line_start...line_end]
          impl = template_body(text, func)
          entries[name] = impl ? "#{macro_line}\n#{impl}" : macro_line
        end
        entries
      end

      def self.template_body(text, func)
        re = /template\s*<[^>]*>[ \t\r\n]*(?:\[\[[^\]]*\]\][ \t\r\n]*)?void\s+#{Regexp.escape(func)}\s*\(/m
        m = re.match(text)
        return nil unless m
        declaration_at(text, m.begin(0) + m[0].rindex(func))
      end

      def self.zig_embedded_entries(text)
        entries = {}
        text.scan(ZIG_EMBED_RE) do
          m = Regexp.last_match
          name = m[1]
          line_start = text.rindex("\n", m.begin(0))
          line_start = line_start ? line_start + 1 : 0
          block = []
          pos = line_start
          while pos < text.length
            line_end = text.index("\n", pos) || text.length
            line = text[pos...line_end]
            break unless line =~ /^[ \t]*\\\\/
            block << line
            pos = line_end + 1
          end
          entries[name] = block.join("\n")
        end
        entries
      end

      def self.cuda_entries(text)
        entries = {}
        text.scan(CUDA_RE) do
          m = Regexp.last_match
          entries[m[1]] = declaration_at(text, m.begin(1))
        end
        entries
      end

      def self.metal_kernel_names(text)
        metal_entries(text).keys.sort
      end

      def self.extract(root)
        tool = QuickLean::Generators.tool(TOOL_NAME)
        obligations = []
        QuickLean::Generators.glob(root, METAL_GLOB).each do |rel|
          text = QuickLean::Generators.read_text(File.join(root, rel))
          metal_entries(text).each do |name, decl|
            obligations << QuickLean::Generators.obligation(
              id: "ast_kernels:metal:#{rel}:#{name}",
              unit: "#{rel}:#{name}",
              source: decl,
              claim: "Metal kernel #{name} in #{rel} has the hashed declaration",
              required: true,
              tool: tool
            )
          end
        end
        QuickLean::Generators.glob(root, CUDA_GLOB).each do |rel|
          text = QuickLean::Generators.read_text(File.join(root, rel))
          cuda_entries(text).each do |name, decl|
            obligations << QuickLean::Generators.obligation(
              id: "ast_kernels:cuda:#{rel}:#{name}",
              unit: "#{rel}:#{name}",
              source: decl,
              claim: "CUDA kernel #{name} in #{rel} has the hashed declaration",
              required: true,
              tool: tool
            )
          end
        end
        QuickLean::Generators.glob(root, ZIG_GLOB).each do |rel|
          next if rel.end_with?('_test.zig') || File.basename(rel) == 'gpu_tests.zig'
          text = QuickLean::Generators.read_text(File.join(root, rel))
          zig_embedded_entries(text).each do |name, decl|
            obligations << QuickLean::Generators.obligation(
              id: "ast_kernels:zig:#{rel}:#{name}",
              unit: "#{rel}:#{name}",
              source: decl,
              claim: "Embedded kernel #{name} in #{rel} has the hashed declaration",
              required: true,
              tool: tool
            )
          end
        end
        QuickLean::Generators.result(TOOL_NAME, obligations)
      end
    end
  end
end
