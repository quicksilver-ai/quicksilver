require_relative 'common'

module QuickLean
  module Generators
    module Exports
      TOOL_NAME = 'vl0-exports'.freeze
      HEADER_GLOBS = ['include/quicksilver.h', 'include/quicksilver_backend.h', 'include/quicksilver_ext.h'].freeze
      C_ABI = 'src/mlx_compat/c_abi.zig'.freeze
      EXPORTS_ZIG = 'src/mlx_compat/exports.zig'.freeze
      MLX_IMPL_GLOB = 'src/mlx_compat/*.zig'.freeze
      METAL_API = 'docs/METAL-API.tsv'.freeze

      HEADER_PROTO_RE = /^(?!\s*(?:typedef|#|extern|static|struct|enum|union|\/\/|\/\*))[ \t]*[A-Za-z_][\w \t\*]*?\b([A-Za-z_]\w*)\s*\([^;]*\)\s*;/m.freeze
      ZIG_EXPORT_RE = /^[ \t]*(?:pub[ \t]+)?export[ \t]+fn[ \t]+([A-Za-z_]\w*)/.freeze
      PUB_EXPORT_RE = /^[ \t]*pub[ \t]+export[ \t]+fn[ \t]+([A-Za-z_]\w*)/.freeze
      NAME_LITERAL_RE = /^[ \t]*"([A-Za-z_]\w*)"[ \t]*,?[ \t]*$/.freeze

      def self.header_prototypes(text)
        found = {}
        text.scan(HEADER_PROTO_RE) do
          m = Regexp.last_match
          name = m[1]
          next if %w[if while for switch return sizeof].include?(name)
          line_start = m.begin(0)
          line_end = text.index(';', m.end(0) - 1)
          line_end = line_end ? line_end + 1 : text.length
          found[name] = text[line_start...line_end]
        end
        found
      end

      def self.zig_exports(text)
        found = {}
        text.scan(ZIG_EXPORT_RE) do
          m = Regexp.last_match
          found[m[1]] = decl_from_line(text, m.begin(0))
        end
        found
      end

      def self.pub_exports(text)
        found = {}
        text.scan(PUB_EXPORT_RE) do
          m = Regexp.last_match
          found[m[1]] = decl_from_line(text, m.begin(0))
        end
        found
      end

      def self.decl_from_line(text, line_start)
        brace = text.index('{', line_start)
        semi = text.index(';', line_start)
        return text[line_start..semi].to_s if semi && (brace.nil? || semi < brace)
        brace ||= line_start
        slice = QuickLean::Generators.brace_slice(text, brace)
        return text[line_start].to_s unless slice
        text[line_start...line_start + slice.length]
      end

      def self.exports_zig_names(text)
        names = []
        text.scan(NAME_LITERAL_RE) do
          names << Regexp.last_match(1)
        end
        names
      end

      def self.metal_api_rows(root)
        rel = File.join(root, METAL_API)
        return [] unless File.file?(rel)
        lines = QuickLean::Generators.read_text(rel).split("\n")
        header = lines.first.to_s.sub(/\A﻿/, '')
        cols = header.split("\t")
        return [] unless cols.first == 'symbol'
        lines[1..-1].to_a.reject { |l| l.strip.empty? }.map { |l| l }
      end

      def self.extract(root)
        tool = QuickLean::Generators.tool(TOOL_NAME)
        obligations = []
        HEADER_GLOBS.each do |rel|
          path = File.join(root, rel)
          next unless File.file?(path)
          text = QuickLean::Generators.read_text(path)
          header_prototypes(text).each do |name, decl|
            obligations << QuickLean::Generators.obligation(
              id: "exports:header:#{rel}:#{name}",
              unit: "#{rel}:#{name}",
              source: decl,
              claim: "C ABI header #{rel} declares #{name}",
              required: true,
              tool: tool
            )
          end
        end
        c_abi = File.join(root, C_ABI)
        if File.file?(c_abi)
          text = QuickLean::Generators.read_text(c_abi)
          zig_exports(text).each do |name, decl|
            obligations << QuickLean::Generators.obligation(
              id: "exports:zig:#{C_ABI}:#{name}",
              unit: "#{C_ABI}:#{name}",
              source: decl,
              claim: "Zig C ABI exports #{name} in #{C_ABI}",
              required: true,
              tool: tool
            )
          end
        end
        QuickLean::Generators.glob(root, MLX_IMPL_GLOB).each do |rel|
          next if rel == C_ABI
          text = QuickLean::Generators.read_text(File.join(root, rel))
          pub_exports(text).each do |name, decl|
            obligations << QuickLean::Generators.obligation(
              id: "exports:zig:#{rel}:#{name}",
              unit: "#{rel}:#{name}",
              source: decl,
              claim: "Zig module exports #{name} in #{rel}",
              required: true,
              tool: tool
            )
          end
        end
        exports_zig = File.join(root, EXPORTS_ZIG)
        if File.file?(exports_zig)
          text = QuickLean::Generators.read_text(exports_zig)
          exports_zig_names(text).each do |name|
            obligations << QuickLean::Generators.obligation(
              id: "exports:manifest:#{EXPORTS_ZIG}:#{name}",
              unit: "#{EXPORTS_ZIG}:#{name}",
              source: "\"#{name}\",",
              claim: "MLX ABI manifest lists #{name}",
              required: true,
              tool: tool
            )
          end
        end
        metal_api_rows(root).each do |line|
          sym = line.split("\t").first.to_s
          next if sym.empty?
          obligations << QuickLean::Generators.obligation(
            id: "exports:metal_api:#{METAL_API}:#{sym}",
            unit: "#{METAL_API}:#{sym}",
            source: line,
            claim: "METAL-API inventory row for #{sym} matches the hashed row",
            required: true,
            tool: tool
          )
        end
        QuickLean::Generators.result(TOOL_NAME, obligations)
      end
    end
  end
end
