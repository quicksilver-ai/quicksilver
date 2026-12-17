require_relative 'common'
require_relative 'ast_kernels'
require 'open3'

module QuickLean
  module Generators
    module MetallibFunctions
      TOOL_NAME = 'vl0-metallib-functions'.freeze

      def self.build_zig_shaders(root)
        build = File.join(root, 'build.zig')
        return [] unless File.file?(build)
        text = QuickLean::Generators.read_text(build)
        m = text.match(/precompiled_metal_shaders\s*=\s*\[_\]\[\]const u8\s*\{(.*?)\}/m)
        return [] unless m
        m[1].scan(/"([^"]+\.metal)"/).flatten
      end

      def self.metallib_files(root)
        found = []
        Dir.glob(File.join(root, '**', '*.metallib')).sort.each do |p|
          next unless File.file?(p)
          found << p
        end
        Dir.glob(File.join(root, '.zig-cache', '**', '*.metallib')).sort.each do |p|
          found << p if File.file?(p) && !found.include?(p)
        end
        Dir.glob(File.join(root, 'zig-cache', '**', '*.metallib')).sort.each do |p|
          found << p if File.file?(p) && !found.include?(p)
        end
        found.uniq
      end

      def self.inspect_metallib(path)
        [
          ['xcrun', '-sdk', 'macosx', 'metal-nm', path, 'metal-nm'],
          ['nm', '-gU', path, 'nm'],
          ['strings', path, 'strings']
        ].each do |cmd|
          tool_name = cmd.pop
          next unless command_available?(cmd[0])
          out, _err, status = Open3.capture3(*cmd)
          next unless status.success?
          syms = extract_symbols(out, tool_name)
          next if syms.empty?
          return [syms, tool_name]
        end
        [nil, nil]
      end

      def self.extract_symbols(out, tool_name)
        if tool_name == 'strings'
          out.split("\n").map(&:strip).select { |l| l =~ /\A[A-Za-z_]\w*\z/ }.uniq
        else
          out.split("\n").flat_map { |l| l.strip.split(/\s+/).map { |t| t.sub(/\A_/, '') } }
             .select { |t| t =~ /\A[A-Za-z_]\w*\z/ }.uniq
        end
      end

      def self.command_available?(name)
        ENV.fetch('PATH', '').split(File::PATH_SEPARATOR).any? do |dir|
          File.file?(File.join(dir, name)) && File.executable?(File.join(dir, name))
        end
      end

      def self.extract(root, metallibs: nil, inspector: nil)
        tool = QuickLean::Generators.tool(TOOL_NAME)
        shaders = (build_zig_shaders(root) + QuickLean::Generators.glob(root, 'src/metal/*.metal')).uniq.sort
        libs = metallibs.nil? ? metallib_files(root) : metallibs
        reasons = []
        symbol_sets = {}
        if libs.empty?
          reasons << 'no built .metallib found; build with `zig build` on a Metal toolchain'
        else
          libs.each do |lib|
            syms, tool_name = inspector ? inspector.call(lib) : inspect_metallib(lib)
            if syms.nil?
              reasons << "no metallib inspector available for #{File.basename(lib)}"
            else
              symbol_sets[lib] = [syms, tool_name]
            end
          end
        end
        all_syms = symbol_sets.values.map { |s, _| s }.flatten.map { |s| s.sub(/\A_/, '') }.uniq
        obligations = []
        shaders.each do |rel|
          path = File.join(root, rel)
          next unless File.file?(path)
          text = QuickLean::Generators.read_text(path)
          AstKernels.metal_entries(text).each do |name, decl|
            ob = QuickLean::Generators.obligation(
              id: "metallib_functions:#{rel}:#{name}",
              unit: "#{rel}:#{name}",
              source: decl,
              claim: "Built metallib contains kernel #{name} from #{rel}",
              required: true,
              tool: tool
            )
            if !reasons.empty?
              ob['reason'] = reasons.join('; ')
            elsif !all_syms.include?(name)
              ob['reason'] = "kernel #{name} not present in built metallib"
            end
            obligations << ob
          end
        end
        result = QuickLean::Generators.result(TOOL_NAME, obligations)
        result['metallib'] = {
          'files' => libs.map { |p| p.sub(/\A#{Regexp.escape(root)}\/?/, '') }.sort,
          'status' => libs.empty? || !reasons.empty? ? 'unverified' : 'inspected',
          'reason' => reasons.join('; ')
        }
        result
      end
    end
  end
end
