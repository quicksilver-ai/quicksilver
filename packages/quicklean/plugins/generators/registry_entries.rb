require_relative 'common'

module QuickLean
  module Generators
    module RegistryEntries
      TOOL_NAME = 'vl0-registry-entries'.freeze
      BACKEND_REGISTRY = 'src/backend/registry.zig'.freeze
      BACKEND_KIND = 'src/backend/backend.zig'.freeze
      PLUGIN_REGISTRY = 'src/ext/plugin_registry.zig'.freeze
      PLUGIN_GLOB = 'packages/backends/*/src/plugin.zig'.freeze

      def self.extract(root)
        tool = QuickLean::Generators.tool(TOOL_NAME)
        obligations = []
        registry_path = File.join(root, BACKEND_REGISTRY)
        if File.file?(registry_path)
          text = QuickLean::Generators.read_text(registry_path)
          scan_backend_registry(text).each do |key, source|
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:backend:#{key}",
              unit: "#{BACKEND_REGISTRY}:#{key}",
              source: source,
              claim: "Backend registry entry #{key} in #{BACKEND_REGISTRY}",
              required: true,
              tool: tool
            )
          end
        end
        kind_path = File.join(root, BACKEND_KIND)
        if File.file?(kind_path)
          text = QuickLean::Generators.read_text(kind_path)
          scan_backend_kind(text).each do |key, source|
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:kind:#{key}",
              unit: "#{BACKEND_KIND}:#{key}",
              source: source,
              claim: "BackendKind slot #{key} in #{BACKEND_KIND}",
              required: true,
              tool: tool
            )
          end
        end
        plugin_path = File.join(root, PLUGIN_REGISTRY)
        if File.file?(plugin_path)
          text = QuickLean::Generators.read_text(plugin_path)
          scan_plugin_registry(text).each do |key, source|
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:plugin:#{key}",
              unit: "#{PLUGIN_REGISTRY}:#{key}",
              source: source,
              claim: "Plugin registry entry #{key} in #{PLUGIN_REGISTRY}",
              required: true,
              tool: tool
            )
          end
        end
        QuickLean::Generators.glob(root, PLUGIN_GLOB).each do |rel|
          text = QuickLean::Generators.read_text(File.join(root, rel))
          scan_backend_plugin(rel, text).each do |key, source|
            obligations << QuickLean::Generators.obligation(
              id: "registry_entries:backend_plugin:#{rel}:#{key}",
              unit: "#{rel}:#{key}",
              source: source,
              claim: "Backend plugin registration #{key} in #{rel}",
              required: true,
              tool: tool
            )
          end
        end
        QuickLean::Generators.result(TOOL_NAME, obligations)
      end

      def self.scan_backend_registry(text)
        out = {}
        if (m = text.match(/const\s+g_dyn_vtables\s*=\s*\[NUM_KINDS\]VTable\s*\{(.*?)\};/m))
          m[1].scan(/makeDynamicVTable\(([^)]+)\)/) { |v| out["slot_#{v[0].strip}"] = v[0].strip }
        end
        if (m = text.match(/const\s+valid_stems\s*=\s*\[_\]\[\]const u8\s*\{(.*?)\};/m))
          m[1].scan(/"([^"]+)"/) { |v| out["lib_stem_#{v[0]}"] = "\"#{v[0]}\"" }
        end
        if (m = text.match(/pub\s+const\s+QS_BACKEND_ABI_VERSION\s*:[^=]+=\s*([^;]+);/))
          out['abi_version'] = m[0].strip
        end
        out
      end

      def self.scan_backend_kind(text)
        out = {}
        if (m = text.match(/pub\s+const\s+BackendKind\s*=\s*enum\([^)]*\)\s*\{(.*?)\n\}/m))
          body = m[1].split(/^\s*pub\s+fn\b/).first.to_s
          body.scan(/^[ \t]*([A-Za-z_]\w*)\s*=\s*\d+\s*,/) { |v| out["enum_#{v[0]}"] = v[0] }
        end
        if (m = text.match(/pub\s+fn\s+getVTable\(kind:\s*BackendKind\)[^{]*\{(.*?)\n\}/m))
          m[1].scan(/\.([A-Za-z_]\w*)\s*=>\s*&([A-Za-z_]\w*)\.vtable/) do |k, v|
            out["vtable_#{k}"] = ".#{k} => &#{$2}.vtable"
          end
        end
        out
      end

      def self.scan_plugin_registry(text)
        out = {}
        if (m = text.match(/pub\s+const\s+QS_PLUGIN_ABI_VERSION\s*:[^=]+=\s*([^;]+);/))
          out['abi_version'] = m[0].strip
        end
        if (m = text.match(/pub\s+fn\s+initSymbolForBackend\(kind:\s*backend\.BackendKind\)[^{]*\{.*?return\s+switch\s*\(kind\)\s*\{(.*?)\};\s*\}/m))
          m[1].scan(/\.(\w+)\s*=>\s*"([^"]+)"/) { |k, v| out["init_symbol_#{k}"] = ".#{k} => \"#{$2}\"" }
        end
        if (m = text.match(/pub\s+fn\s+shutdownSymbolForBackend\(kind:\s*backend\.BackendKind\)[^{]*\{.*?return\s+switch\s*\(kind\)\s*\{(.*?)\};\s*\}/m))
          m[1].scan(/\.(\w+)\s*=>\s*"([^"]+)"/) { |k, v| out["shutdown_symbol_#{k}"] = ".#{k} => \"#{$2}\"" }
        end
        if (m = text.match(/pub\s+const\s+DEFAULT_INIT_SYMBOL\s*:[^=]+=\s*"([^"]+)";/))
          out['default_init_symbol'] = m[0].strip
        end
        if (m = text.match(/pub\s+const\s+DEFAULT_SHUTDOWN_SYMBOL\s*:[^=]+=\s*"([^"]+)";/))
          out['default_shutdown_symbol'] = m[0].strip
        end
        out
      end

      def self.scan_backend_plugin(rel, text)
        out = {}
        if (m = text.match(/const\s+c_vtable\s*:\s*reg\.QsBackendVTable\s*=\s*reg\.exportZigVTable\(([^;]+);/))
          out['vtable'] = m[0].strip
          out['package'] = rel.split('/')[2]
        end
        text.scan(/pub\s+export\s+fn\s+([A-Za-z_]\w*)/) do |v|
          name = v[0]
          start = text.index(/pub\s+export\s+fn\s+#{Regexp.escape(name)}\b/)
          brace = text.index('{', start)
          slice = brace ? QuickLean::Generators.brace_slice(text, brace) : nil
          out["export_#{name}"] = slice ? text[start...start + slice.length] : name
        end
        out
      end
    end
  end
end
