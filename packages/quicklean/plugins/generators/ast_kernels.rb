require_relative 'common'
require 'open3'
require 'digest'

module QuickLean
  module Generators
    module AstKernels
      TOOL_NAME = 'vl0-ast-kernels'.freeze
      METAL_GLOB = 'src/metal/*.metal'.freeze
      METAL_HEADER_GLOB = 'src/metal/*.h'.freeze
      CUDA_GLOB = 'src/cuda/*.cu'.freeze
      METAL_STD = '4.1'.freeze

      METAL_FILTER = <<~'JQ'.freeze
        def canon:
          if type == "object" then
            {kind: (.kind // ""),
             op: (.opcode // ""),
             name: (.referencedDecl.name // .name // ""),
             ty: (.type.qualType // ""),
             value: ((.value // "") | tostring),
             cast: (.castKind // ""),
             children: [(.inner // [])[]? | select(.isImplicit != true) | canon]}
          else null end;
        def kernel_node:
          select(type == "object" and .kind == "FunctionDecl"
                 and ((.inner // []) | any(.kind == "MetalKernelAttr"))
                 and ((.mangledName // "") != ""))
          | {name: .mangledName,
             impl: (.name // ""),
             file: ((.loc.file) // ((.loc.expansionLoc.file) // ((.loc.spellingLoc.file) // null))),
             line: ((.loc.line) // ((.loc.expansionLoc.line) // ((.loc.spellingLoc.line) // 0))),
             ast: {kind: "FunctionDecl",
                   name: (.name // ""),
                   mangled: (.mangledName // ""),
                   ty: (.type.qualType // ""),
                   children: [(.inner // [])[]? | select(.isImplicit != true) | canon]}};
        def walk_kernels:
          if type == "object" then
            (if (.kind == "FunctionDecl") then kernel_node else empty end),
            ((.inner // [])[]? | walk_kernels)
          else empty end;
        walk_kernels
      JQ

      CUDA_FILTER = <<~'JQ'.freeze
        def canon:
          if type == "object" then
            {kind: (.kind // ""),
             op: (.opcode // ""),
             name: (.referencedDecl.name // .name // ""),
             ty: (.type.qualType // ""),
             value: ((.value // "") | tostring),
             cast: (.castKind // ""),
             children: [(.inner // [])[]? | select(.isImplicit != true) | canon]}
          else null end;
        def kernel_node:
          select(type == "object" and .kind == "FunctionDecl"
                 and ((.inner // []) | any(.kind == "AnnotateAttr")))
          | {name: (.name // ""),
             mangled: (.mangledName // .name // ""),
             file: ((.loc.file) // ((.loc.expansionLoc.file) // ((.loc.spellingLoc.file) // null))),
             line: ((.loc.line) // ((.loc.expansionLoc.line) // ((.loc.spellingLoc.line) // 0))),
             ast: {kind: "FunctionDecl",
                   name: (.name // ""),
                   mangled: (.mangledName // .name // ""),
                   ty: (.type.qualType // ""),
                   children: [(.inner // [])[]? | select(.isImplicit != true) | canon]}};
        def walk_kernels:
          if type == "object" then
            (if (.kind == "FunctionDecl") then kernel_node else empty end),
            ((.inner // [])[]? | walk_kernels)
          else empty end;
        walk_kernels
      JQ

      CUDA_PRELUDE = <<~'C'.freeze
        #pragma once
        #include <math.h>
        #define __global__ __attribute__((annotate("qs_kernel")))
        #define __device__
        #define __shared__ static
        #define __constant__
        struct qs_cuda_uint3 { unsigned x, y, z; };
        static const qs_cuda_uint3 blockIdx = {0,0,0}, blockDim = {1,1,1}, threadIdx = {0,0,0};
        inline float __uint_as_float(unsigned x){ union { unsigned u; float f; } v; v.u = x; return v.f; }
        inline unsigned __float_as_uint(float f){ union { unsigned u; float f; } v; v.f = f; return v.u; }
        inline float __shfl_down_sync(unsigned, float v, int){ return v; }
        inline void __syncthreads(){}
        extern "C" float rsqrtf(float);
      C

      def self.build_shader_list(root)
        build = File.join(root, 'build.zig')
        return nil unless File.file?(build)
        ast = QuickLean::Generators.ast_rows(root, ['build.zig'])
        return nil if ast[:error]
        rows = ast[:rows]['build.zig'] || []
        decl = rows.find do |r|
          r[:tag] == 'simple_var_decl' &&
            r[:text].to_s.lstrip =~ /\A(?:pub\s+)?const\s+precompiled_metal_shaders\b/
        end
        return nil unless decl
        names = rows.select do |r|
          r[:tag] == 'string_literal' && r[:start] >= decl[:start] && r[:stop] <= decl[:stop] &&
            !(r[:start] == decl[:start] && r[:stop] == decl[:stop])
        end.map { |r| r[:text].to_s.strip.sub(/\A"/, '').sub(/"\z/, '') }
        names.empty? ? nil : names
      end

      def self.parse_metalean_metal(root, dump, filter_path, input, rel_for_missing)
        if dump
          out, err, code, = QuickLean::Generators.run_capture(
            ['bash', dump, '--std', METAL_STD, '--prefix', 'qs_', '--filter', filter_path,
             '-I', File.join(root, 'src/metal'), input],
            chdir: root
          )
        else
          raw, err, code, = QuickLean::Generators.run_capture(
            ['xcrun', '-sdk', 'macosx', 'metal', "-std=metal#{METAL_STD}",
             '-I', File.join(root, 'src/metal'),
             '-fsyntax-only', '-Xclang', '-ast-dump=json',
             '-Xclang', '-ast-dump-filter', '-Xclang', 'qs_', input],
            chdir: root
          )
          if code == 0
            out, err, status = Open3.capture3('jq', '-c', '-f', filter_path, stdin_data: raw)
            code = status.exitstatus
          else
            out = ''
          end
        end
        return [:error, "metalean failed for #{rel_for_missing}: #{err.to_s.lines.first.to_s.strip}"] unless code == 0
        entries = []
        out.split("\n").each do |line|
          next if line.strip.empty?
          doc = JSON.parse(line)
          name = doc['name'].to_s
          next if name.empty?
          file = doc['file']
          rel = file ? QuickLean::Generators.relative(root, file) : rel_for_missing
          ast = doc['ast']
          source = JSON.generate(ast)
          entries << { name: name, rel: rel, line: doc['line'].to_i, source: source }
        end
        [:ok, entries]
      end

      def self.source_digest(root)
        files = QuickLean::Generators.glob(root, METAL_GLOB) + QuickLean::Generators.glob(root, METAL_HEADER_GLOB)
        files << 'build.zig' if File.file?(File.join(root, 'build.zig'))
        files.sort.uniq.map { |rel| "#{rel}:#{Digest::SHA256.file(File.join(root, rel)).hexdigest}" }.join("\n")
      end

      def self.metal_entries(root)
        key = [root, source_digest(root)]
        @metal_cache ||= {}
        return @metal_cache[key] if @metal_cache.key?(key)
        res = metal_entries_uncached(root)
        @metal_cache[key] = res
        res
      end

      def self.metal_entries_uncached(root)
        shaders = QuickLean::Generators.glob(root, METAL_GLOB)
        listed = build_shader_list(root)
        if listed
          missing = listed.reject { |rel| File.file?(File.join(root, rel)) }
          unless missing.empty?
            return [:error, "listed build shader missing: #{missing.sort.join(', ')}"]
          end
          shaders = (shaders + listed).uniq.sort
        end
        headers = QuickLean::Generators.glob(root, METAL_HEADER_GLOB)
        return [:ok, []] if shaders.empty? && headers.empty?

        return [:unavailable, 'unverified: Metal toolchain unavailable'] unless QuickLean::Generators.which('xcrun')
        return [:unavailable, 'unverified: jq unavailable'] unless QuickLean::Generators.which('jq')
        lib = QuickLean::Generators.tool_lib(root, 'metalean')
        dump = lib && File.join(lib, 'dump.sh')
        dump = nil unless dump && File.file?(dump)

        entries = []
        Dir.mktmpdir('vl0-metal-') do |tmp|
          filter_path = File.join(tmp, 'kernel_filter.jq')
          File.write(filter_path, METAL_FILTER)
          common = File.join(root, 'src/metal/qs_mlx_nax_gemm.metal')
          shaders.each do |rel|
            path = File.join(root, rel)
            status, res = parse_metalean_metal(root, dump, filter_path, path, rel)
            if status == :error && File.file?(common)
              wrapper = File.join(tmp, "wrap_#{File.basename(rel)}")
              File.write(wrapper, %(#include "#{common}"\n#include "#{path}"\n))
              status, res = parse_metalean_metal(root, dump, filter_path, wrapper, rel)
            end
            return [:error, res] if status == :error
            entries.concat(res)
          end
          headers.each do |rel|
            path = File.join(root, rel)
            wrapper = File.join(tmp, "hdr_#{File.basename(rel, '.*')}.metal")
            File.write(wrapper, %(#include <metal_stdlib>\nusing namespace metal;\n#include "#{path}"\n))
            status, res = parse_metalean_metal(root, dump, filter_path, wrapper, rel)
            return [:error, res] if status == :error
            entries.concat(res)
          end
        end
        dedup = {}
        entries.each { |e| dedup[[e[:rel], e[:name]]] ||= e }
        [:ok, dedup.values.sort_by { |e| [e[:rel], e[:name]] }]
      end

      def self.cuda_entries(root)
        files = QuickLean::Generators.glob(root, CUDA_GLOB)
        return [:ok, []] if files.empty?
        clangxx = QuickLean::Generators.which('clang++') || QuickLean::Generators.which('clang')
        return [:unavailable, 'unverified: clang++ unavailable'] unless clangxx
        return [:unavailable, 'unverified: jq unavailable'] unless QuickLean::Generators.which('jq')
        lib = QuickLean::Generators.tool_lib(root, 'clanglean')
        dump = lib && File.join(lib, 'dump.sh')
        dump = nil unless dump && File.file?(dump)

        entries = []
        Dir.mktmpdir('vl0-cuda-') do |tmp|
          prelude = File.join(tmp, 'prelude.h')
          filter_path = File.join(tmp, 'cuda_filter.jq')
          File.write(prelude, CUDA_PRELUDE)
          File.write(filter_path, CUDA_FILTER)
          files.each do |rel|
            path = File.join(root, rel)
            wrapper = File.join(tmp, "wrap_#{File.basename(rel)}.cpp")
            File.write(wrapper, %(#include "#{prelude}"\n#include "#{path}"\n))
            if dump
              out, err, code, = QuickLean::Generators.run_capture(
                ['bash', dump, '--lang', 'cpp', '--std', 'c++17', '--prefix', 'qs_',
                 '--filter', filter_path, wrapper],
                chdir: root
              )
            else
              raw, err, code, = QuickLean::Generators.run_capture(
                [clangxx, '-x', 'cuda', '--cuda-host-only', '-nocudainc', '-nocudalib',
                 '-std=c++17', '-fsyntax-only', '-Xclang', '-ast-dump=json',
                 '-Xclang', '-ast-dump-filter', '-Xclang', 'qs_', wrapper],
                chdir: root
              )
              if code == 0
                out, err, status = Open3.capture3('jq', '-c', '-f', filter_path, stdin_data: raw)
                code = status.exitstatus
              else
                out = ''
              end
            end
            return [:error, "clang AST failed for #{rel}: #{err.to_s.lines.first.to_s.strip}"] unless code == 0
            out.split("\n").each do |line|
              next if line.strip.empty?
              doc = JSON.parse(line)
              name = doc['name'].to_s
              next if name.empty?
              file = doc['file']
              unit_rel = file ? QuickLean::Generators.relative(root, file) : rel
              entries << { name: name, rel: unit_rel, line: doc['line'].to_i, source: JSON.generate(doc['ast']) }
            end
          end
        end
        [:ok, entries.sort_by { |e| [e[:rel], e[:name]] }]
      end

      def self.extract(root)
        tool = QuickLean::Generators.tool(TOOL_NAME)
        metal_status, metal = metal_entries(root)
        if metal_status == :unavailable
          return QuickLean::Generators.empty_result(TOOL_NAME, metal)
        end
        raise metal if metal_status == :error
        cuda_status, cuda = cuda_entries(root)
        if cuda_status == :unavailable
          return QuickLean::Generators.empty_result(TOOL_NAME, cuda)
        end
        raise cuda if cuda_status == :error
        obligations = []
        metal.each do |e|
          obligations << QuickLean::Generators.obligation(
            id: "ast_kernels:metal:#{e[:rel]}:#{e[:name]}",
            unit: "#{e[:rel]}:#{e[:name]}",
            source: e[:source],
            claim: "Metal kernel #{e[:name]} in #{e[:rel]} has the hashed compiler AST",
            required: true,
            tool: tool
          )
        end
        cuda.each do |e|
          obligations << QuickLean::Generators.obligation(
            id: "ast_kernels:cuda:#{e[:rel]}:#{e[:name]}",
            unit: "#{e[:rel]}:#{e[:name]}",
            source: e[:source],
            claim: "CUDA kernel #{e[:name]} in #{e[:rel]} has the hashed compiler AST",
            required: true,
            tool: tool
          )
        end
        QuickLean::Generators.result(TOOL_NAME, obligations)
      end

      # Kernel entry names from the Metal compiler AST, used for reconciliation.
      # Returns [:ok, { unit => entry }, shaders] or [:error|:unavailable, reason, nil].
      # `shaders` are the Metal shader source files the build compiles; AST
      # kernels are reconciled against the binary only for those.
      def self.metal_kernel_map(root)
        status, res = metal_entries(root)
        return [status, res, nil] unless status == :ok
        map = {}
        res.each { |e| map["#{e[:rel]}:#{e[:name]}"] = e }
        [:ok, map, build_shaders(root)]
      end

      def self.build_shaders(root)
        listed = build_shader_list(root)
        shaders = QuickLean::Generators.glob(root, METAL_GLOB)
        shaders = (shaders + listed).uniq.sort if listed
        shaders
      end
    end
  end
end
