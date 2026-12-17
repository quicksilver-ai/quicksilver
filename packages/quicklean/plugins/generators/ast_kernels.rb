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

      def self.canonical_ast_node(node)
        kids = node['inner'].is_a?(Array) ? node['inner'] : []
        {
          'kind' => node['kind'] || '',
          'op' => node['opcode'] || '',
          'name' => (node.dig('referencedDecl', 'name') || node['name'] || ''),
          'ty' => (node.dig('type', 'qualType') || ''),
          'value' => (node.key?('value') ? node['value'].to_s : ''),
          'cast' => node['castKind'] || '',
          'children' => kids.select { |c| c.is_a?(Hash) && c['isImplicit'] != true }.map { |c| canonical_ast_node(c) }
        }
      end

      def self.raw_loc_file(loc)
        return nil unless loc.is_a?(Hash)
        [loc, loc['expansionLoc'], loc['spellingLoc']].compact.each do |l|
          return l['file'] if l.is_a?(Hash) && l['file'].is_a?(String)
        end
        nil
      end

      def self.raw_loc_included_from(loc)
        return nil unless loc.is_a?(Hash)
        [loc, loc['expansionLoc'], loc['spellingLoc']].compact.each do |l|
          next unless l.is_a?(Hash) && l['includedFrom'].is_a?(Hash)
          f = l['includedFrom']['file']
          return f if f.is_a?(String)
        end
        nil
      end

      def self.raw_loc_line(loc)
        return 0 unless loc.is_a?(Hash)
        [loc, loc['expansionLoc'], loc['spellingLoc']].compact.each do |l|
          return l['line'].to_i if l.is_a?(Hash) && l['line']
        end
        0
      end

      def self.raw_rel(root, root_exp, node, rel_for_missing, include_map)
        f = raw_loc_file(node['loc'])
        if f
          abs = File.expand_path(f)
          return QuickLean::Generators.relative(root, f) if abs.start_with?(root_exp + File::SEPARATOR)
        end
        inc = raw_loc_included_from(node['loc'])
        cands = inc ? include_map[inc] : nil
        if cands && !cands.empty?
          in_root = cands.map { |p| File.expand_path(p) }.select { |p| p.start_with?(root_exp + File::SEPARATOR) }.uniq
          return QuickLean::Generators.relative(root, in_root.first) if in_root.size == 1
          default_abs = File.expand_path(File.join(root, rel_for_missing))
          return rel_for_missing if in_root.include?(default_abs)
          name = (node['name'] || node['mangledName']).to_s
          matching = in_root.select { |p| File.file?(p) && QuickLean::Generators.read_text(p).include?(name) }
          return QuickLean::Generators.relative(root, matching.first) unless matching.empty?
        end
        rel_for_missing
      end

      # Parses the full compiler AST JSON with Ruby, avoiding jq's parse-depth limit
      # on large shaders (e.g. the qmm shader AST). File attribution uses direct
      # loc.file when present and the TranslationUnit ImportDecl map for headers.
      def self.parse_raw_metal(root, input, rel_for_missing)
        raw, err, code, = QuickLean::Generators.run_capture(
          ['xcrun', '-sdk', 'macosx', 'metal', "-std=metal#{METAL_STD}",
           '-I', File.join(root, 'src/metal'),
           '-fsyntax-only', '-Xclang', '-ast-dump=json', input],
          chdir: root
        )
        return [:error, "xcrun metal failed for #{rel_for_missing}: #{err.to_s.lines.first.to_s.strip}"] unless code == 0
        parse_json_ast_entries(root, raw, rel_for_missing, 'MetalKernelAttr', mangled: true)
      end

      def self.parse_json_ast_entries(root, raw, rel_for_missing, attr_kind, mangled: false)
        doc = JSON.parse(raw, max_nesting: false)
        root_exp = File.expand_path(root)
        include_map = {}
        if doc.is_a?(Hash) && doc['inner'].is_a?(Array)
          doc['inner'].each do |c|
            next unless c.is_a?(Hash) && c['kind'] == 'ImportDecl'
            loc = c['loc']
            next unless loc.is_a?(Hash)
            f = loc['file']
            inc = loc['includedFrom'].is_a?(Hash) ? loc['includedFrom']['file'] : nil
            next unless f.is_a?(String) && inc.is_a?(String)
            (include_map[inc] ||= []) << f
          end
        end
        entries = []
        walk = lambda do |node|
          return unless node.is_a?(Hash)
          kids = node['inner'].is_a?(Array) ? node['inner'] : []
          if node['kind'] == 'FunctionDecl' && kids.any? { |c| c.is_a?(Hash) && c['kind'] == attr_kind }
            name = mangled ? node['mangledName'].to_s : node['name'].to_s
            unless name.empty?
              ast = {
                'kind' => 'FunctionDecl',
                'name' => (node['name'] || '').to_s,
                'mangled' => (node['mangledName'] || node['name'] || '').to_s,
                'ty' => (node.dig('type', 'qualType') || '').to_s,
                'children' => kids.select { |c| c.is_a?(Hash) && c['isImplicit'] != true }.map { |c| canonical_ast_node(c) }
              }
              entries << {
                name: name,
                rel: raw_rel(root, root_exp, node, rel_for_missing, include_map),
                line: raw_loc_line(node['loc']),
                source: JSON.generate(ast)
              }
            end
          end
          kids.each { |c| walk.call(c) }
        end
        walk.call(doc)
        [:ok, entries]
      rescue JSON::ParserError => e
        [:error, "AST parse failed for #{rel_for_missing}: #{e.message}"]
      end

      def self.metal_has_local_include?(path)
        return false unless File.file?(path)
        QuickLean::Generators.read_text(path).lines.any? { |l| l =~ /\A\s*#\s*include\s*"/ }
      end

      # Kernel declaration names from the compiler text AST; used to pick a
      # covering clang -ast-dump-filter prefix with no name-prefix assumption.
      def self.text_ast_kernel_names(root, input)
        raw, err, code, = QuickLean::Generators.run_capture(
          ['xcrun', '-sdk', 'macosx', 'metal', "-std=metal#{METAL_STD}",
           '-I', File.join(root, 'src/metal'),
           '-fsyntax-only', '-Xclang', '-ast-dump', input],
          chdir: root
        )
        return [:error, "xcrun metal failed for #{File.basename(input)}: #{err.to_s.lines.first.to_s.strip}"] unless code == 0
        lines = raw.lines
        expected = []
        all = []
        i = 0
        while i < lines.size
          line = lines[i]
          if line =~ /\A[|\s`\-]*FunctionDecl\b/
            depth = line.index(/[A-Za-z]/) || 0
            j = i + 1
            block = [line]
            while j < lines.size && (lines[j].index(/[A-Za-z]/) || 0) > depth
              block << lines[j]
              j += 1
            end
            if block.any? { |b| b.include?('MetalKernelAttr') }
              fn_name = line.sub(/\A[|\s`\-]*/, '').split(" '", 2).first.to_s.split(/\s+/).last
              fn_name = nil unless fn_name && fn_name =~ /\A[A-Za-z_]\w*\z/
              host = block.map { |b| b[/MetalHostNameAttr.*"([^"]+)"/, 1] }.compact.first
              is_template = block.any? { |b| b.include?('TemplateArgument') }
              all << fn_name if fn_name
              all << host if host
              if host
                expected << host
              elsif fn_name && !is_template
                expected << fn_name
              end
            end
            i = j
            next
          end
          i += 1
        end
        [:ok, { expected: expected.uniq, all: all.uniq, text_bytes: raw.bytesize }]
      end

      def self.common_prefix(strings)
        return '' if strings.empty?
        prefix = strings.first.dup
        strings.each do |s|
          prefix = prefix[0, prefix.length - 1] while !prefix.empty? && !s.start_with?(prefix)
        end
        prefix
      end

      def self.parse_metalean_metal(root, dump, filter_path, input, rel_for_missing, force_raw: false)
        return parse_raw_metal(root, input, rel_for_missing) if force_raw || dump.nil?
        meta_status, meta = text_ast_kernel_names(root, input)
        return [meta_status, meta] if meta_status == :error
        return [:ok, []] if meta[:all].empty?
        prefix = common_prefix(meta[:all])
        if prefix.empty?
          status, res = parse_raw_metal(root, input, rel_for_missing)
          return [status, res] if status == :ok
          return [:error, "metal AST failed for #{rel_for_missing}"]
        end
        out, err, code, = QuickLean::Generators.run_capture(
          ['bash', dump, '--std', METAL_STD, '--prefix', prefix, '--filter', filter_path,
           '-I', File.join(root, 'src/metal'), input],
          chdir: root
        )
        if code == 0
          entries = []
          out.split("\n").each do |line|
            next if line.strip.empty?
            doc = JSON.parse(line)
            name = doc['name'].to_s
            next if name.empty?
            file = doc['file']
            rel = file ? QuickLean::Generators.relative(root, file) : rel_for_missing
            ast = doc['ast']
            entries << { name: name, rel: rel, line: doc['line'].to_i, source: JSON.generate(ast) }
          end
          return [:ok, entries]
        end
        # jq hits its parse-depth limit on large ASTs. Parse the same
        # compiler JSON AST with Ruby instead.
        status, res = parse_raw_metal(root, input, rel_for_missing)
        return [status, res] if status == :ok
        return [:error, "metalean failed for #{rel_for_missing}: #{err.to_s.lines.first.to_s.strip}"]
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
        lib = QuickLean::Generators.tool_lib(root, 'metalean')
        dump = lib && File.join(lib, 'dump.sh')
        dump = nil unless dump && File.file?(dump)
        return [:unavailable, 'unverified: jq unavailable'] unless dump || QuickLean::Generators.which('jq')

        entries = []
        Dir.mktmpdir('vl0-metal-') do |tmp|
          filter_path = File.join(tmp, 'kernel_filter.jq')
          File.write(filter_path, METAL_FILTER)
          common = File.join(root, 'src/metal/qs_mlx_nax_gemm.metal')
          shaders.each do |rel|
            path = File.join(root, rel)
            force_raw = metal_has_local_include?(path)
            status, res = parse_metalean_metal(root, dump, filter_path, path, rel, force_raw: force_raw)
            if status == :error && File.file?(common)
              wrapper = File.join(tmp, "wrap_#{File.basename(rel)}")
              File.write(wrapper, %(#include "#{common}"\n#include "#{path}"\n))
              status, res = parse_metalean_metal(root, dump, filter_path, wrapper, rel, force_raw: metal_has_local_include?(path))
            end
            return [:error, res] if status == :error
            entries.concat(res)
          end
          headers.each do |rel|
            path = File.join(root, rel)
            wrapper = File.join(tmp, "hdr_#{File.basename(rel, '.*')}.metal")
            File.write(wrapper, %(#include <metal_stdlib>\nusing namespace metal;\n#include "#{path}"\n))
            status, res = parse_metalean_metal(root, dump, filter_path, wrapper, rel, force_raw: true)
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
        lib = QuickLean::Generators.tool_lib(root, 'clanglean')
        dump = lib && File.join(lib, 'dump.sh')
        dump = nil unless dump && File.file?(dump)
        return [:unavailable, 'unverified: jq unavailable'] unless dump || QuickLean::Generators.which('jq')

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
                ['bash', dump, '--lang', 'cpp', '--std', 'c++17',
                 '--filter', filter_path, wrapper],
                chdir: root
              )
            else
              raw, err, code, = QuickLean::Generators.run_capture(
                [clangxx, '-x', 'c++', '-std=c++17', '-fsyntax-only',
                 '-Xclang', '-ast-dump=json', wrapper],
                chdir: root
              )
              if code == 0
                out, err, status = Open3.capture3('jq', '-c', '-f', filter_path, stdin_data: raw)
                code = status.exitstatus
              else
                out = ''
              end
            end
            if code != 0 && dump
              raw, err, code, = QuickLean::Generators.run_capture(
                [clangxx, '-x', 'c++', '-std=c++17', '-fsyntax-only',
                 '-Xclang', '-ast-dump=json', wrapper],
                chdir: root
              )
              if code == 0
                docs = parse_json_ast_entries(root, raw, rel, 'AnnotateAttr', mangled: false)
                return [:error, docs[1]] if docs[0] == :error
                entries.concat(docs[1])
                next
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
