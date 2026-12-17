require 'digest'
require 'fileutils'
require 'json'
require 'open3'
require 'tmpdir'

module QuickLean
  module Generators
    SCHEMA = 'quicklean/generators/v2'.freeze
    VERSION = '0.1.0'.freeze
    HEX64 = /\A[0-9a-f]{64}\z/.freeze
    GENERATOR_ROOT = File.expand_path('../../../..', __dir__).freeze
    STATUSES = %w[unverified refuted].freeze

    @binary_cache = {}

    def self.normalize(text)
      str = text.to_s.dup
      str.force_encoding(Encoding::UTF_8)
      str = str.scrub('?') unless str.valid_encoding?
      lines = str.gsub("\r\n", "\n").gsub("\r", "\n").split("\n", -1).map(&:rstrip)
      lines.shift while lines.first == ''
      lines.pop while lines.last == ''
      return '' if lines.empty?
      lines.join("\n") + "\n"
    end

    def self.unit_hash(text)
      Digest::SHA256.hexdigest(normalize(text))
    end

    def self.read_text(path)
      str = File.binread(path).dup
      str.force_encoding(Encoding::UTF_8)
      str.valid_encoding? ? str : str.scrub('?')
    end

    def self.tool(name)
      { 'name' => name, 'version' => VERSION }
    end

    def self.obligation(id:, unit:, source:, claim:, required:, tool:, reason: nil, status: 'unverified')
      raise ArgumentError, "generator internal error: bad status #{status.inspect}" unless STATUSES.include?(status)
      hash = unit_hash(source)
      raise ArgumentError, "generator internal error: bad id #{id.inspect}" unless id.is_a?(String) && !id.empty?
      raise ArgumentError, "generator internal error: bad unit for #{id}" unless unit.is_a?(String) && !unit.empty?
      raise ArgumentError, "generator internal error: bad hash for #{id}" unless HEX64.match?(hash)
      ob = {
        'id' => id,
        'unit' => unit,
        'unit_hash' => hash,
        'claim' => claim,
        'tool' => tool,
        'required' => required ? true : false,
        'status' => status
      }
      ob['reason'] = reason.to_s if reason
      ob
    end

    def self.sorted_obligations(obligations)
      seen = {}
      obligations.sort_by { |o| o['id'] }.each do |o|
        raise ArgumentError, "generator emitted duplicate obligation id #{o['id']}" if seen.key?(o['id'])
        seen[o['id']] = true
      end
      obligations.sort_by { |o| o['id'] }
    end

    def self.result(tool_name, obligations)
      sorted = sorted_obligations(obligations)
      { 'tool' => tool(tool_name), 'count' => sorted.size, 'obligations' => sorted }
    end

    def self.empty_result(tool_name, reason)
      res = result(tool_name, [])
      res['reason'] = reason.to_s
      res
    end

    def self.glob(root, pattern)
      Dir.glob(File.join(root, pattern)).select { |p| File.file?(p) }.map do |p|
        p.sub(/\A#{Regexp.escape(root)}\/?/, '')
      end.sort
    end

    def self.relative(root, path)
      return nil if path.nil?
      p = File.expand_path(path.to_s)
      base = File.expand_path(root.to_s)
      return p[(base.length + 1)..-1] if p == base
      return p[(base.length + 1)..-1] if p.start_with?(base + File::SEPARATOR)
      path.to_s
    end

    # Returns the brace-balanced slice starting at the opening brace `open_index`.
    def self.brace_slice(text, open_index)
      depth = 0
      i = open_index
      in_str = false
      in_line_comment = false
      in_block_comment = false
      quote = nil
      while i < text.length
        c = text[i]
        n = text[i + 1]
        if in_line_comment
          in_line_comment = false if c == "\n"
        elsif in_block_comment
          if c == '*' && n == '/'
            in_block_comment = false
            i += 1
          end
        elsif in_str
          if c == '\\'
            i += 1
          elsif c == quote
            in_str = false
          end
        elsif c == '/' && n == '/'
          in_line_comment = true
          i += 1
        elsif c == '/' && n == '*'
          in_block_comment = true
          i += 1
        elsif c == '"' || c == "'"
          in_str = true
          quote = c
        elsif c == '{'
          depth += 1
        elsif c == '}'
          depth -= 1
          return text[open_index..i] if depth == 0
        end
        i += 1
      end
      nil
    end

    def self.which(name)
      return nil if name.nil? || name.empty?
      return name if name.include?('/') && File.file?(name) && File.executable?(name)
      ENV.fetch('PATH', '').split(File::PATH_SEPARATOR).each do |dir|
        p = File.join(dir, name)
        return p if File.file?(p) && File.executable?(p)
      end
      nil
    end

    def self.zig_exe
      return @zig_exe if defined?(@zig_exe)
      @zig_exe = ENV['ZIG'] && File.executable?(ENV['ZIG']) ? ENV['ZIG'] : which('zig')
    end

    # `QUICKLEAN_DISABLE_PACKED_TOOLS` unset/0 uses packed tools; "1"/"all"
    # disables all; a comma-separated list disables named tools (e.g. ziglean).
    def self.packed_tool_disabled?(name)
      flag = ENV['QUICKLEAN_DISABLE_PACKED_TOOLS'].to_s.strip
      return false if flag.empty? || flag == '0'
      return true if %w[1 all true].include?(flag)
      flag.split(',').map(&:strip).include?(name)
    end

    def self.tool_lib(root, name)
      env_key = name.upcase
      candidates = []
      candidates << ENV[env_key] if ENV[env_key] && !ENV[env_key].empty? && File.directory?(ENV[env_key])
      unless packed_tool_disabled?(name)
        candidates << File.join(root, '.quickpack', 'libs', name)
        candidates << File.join(root, '.quickpack', 'vl0-deps', name)
        candidates << File.join(GENERATOR_ROOT, '.quickpack', 'libs', name)
        candidates << File.join(GENERATOR_ROOT, '.quickpack', 'vl0-deps', name)
      end
      candidates.find { |d| File.directory?(d) }
    end

    def self.run_capture(argv, chdir: nil)
      opts = {}
      opts[:chdir] = chdir if chdir
      out, err, status = Open3.capture3(*argv, **opts)
      [out, err, status.exitstatus, status]
    end

    # Compile a Zig tool once per process and reuse the binary.
    def self.compile_zig_bin(cache_key, source_path: nil, source_text: nil)
      key = [cache_key, source_path, source_text && Digest::SHA256.hexdigest(source_text)]
      return @binary_cache[key] if @binary_cache.key?(key)
      zig = zig_exe
      return @binary_cache[key] = nil unless zig
      dir = Dir.mktmpdir('vl0-zig-')
      at_exit { FileUtils.rm_rf(dir) }
      src = source_path
      if src.nil?
        src = File.join(dir, 'tool.zig')
        File.write(src, source_text.to_s)
      end
      bin = File.join(dir, 'tool')
      _out, _err, code, = run_capture([zig, 'build-exe', src, '-O', 'Debug', "-femit-bin=#{bin}"])
      @binary_cache[key] = code == 0 && File.executable?(bin) ? bin : nil
    end

    def self.ziglean_bin(root, file)
      lib = tool_lib(root, 'ziglean')
      return nil unless lib
      src = File.join(lib, file)
      return nil unless File.file?(src)
      compile_zig_bin("ziglean:#{lib}:#{file}", source_path: src)
    end

    INVENTORY_FALLBACK = <<~'ZIG'.freeze
        const std = @import("std");
        const Ast = std.zig.Ast;
        pub fn main(init: std.process.Init) !void {
            const mem = init.arena.allocator();
            const args = try init.minimal.args.toSlice(mem);
            var buffer: [65536]u8 = undefined;
            var stream = std.Io.File.stdout().writer(init.io, &buffer);
            const out = &stream.interface;
            for (args[1..]) |path| {
                const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, mem, .limited(64 * 1024 * 1024));
                const source = try std.fmt.allocPrintSentinel(mem, "{s}", .{bytes}, 0);
                const tree = try Ast.parse(mem, source, .{});
                if (tree.errors.len != 0) return error.ParseFailed;
                for (1..tree.nodes.len) |i| {
                    const n: Ast.Node.Index = @fromBackingInt(@intCast(i));
                    const start = tree.tokens.items(.start)[tree.firstToken(n)];
                    const last = tree.lastToken(n);
                    const end = tree.tokens.items(.start)[last] + tree.tokenSlice(last).len;
                    try out.print("{s}\t{d}\t{d}\t{s}\n", .{ path, start, end, @tagName(tree.nodeTag(n)) });
                }
            }
            try out.flush();
        }
    ZIG

    def self.inventory_bin(root)
      bin = ziglean_bin(root, 'inventory.zig')
      return bin if bin
      compile_zig_bin('inventory_fallback', source_text: INVENTORY_FALLBACK)
    end

    # Returns AST node rows for files under root: [{ rel:, start:, stop:, tag:, text: }]
    def self.ast_rows(root, rels)
      bin = inventory_bin(root)
      return { error: 'ziglean unavailable' } unless bin
      return { rows: {} } if rels.empty?
      out, err, code, = run_capture([bin] + rels, chdir: root)
      return { error: "ziglean inventory failed: #{err.to_s.lines.first.to_s.strip}" } unless code == 0
      by_rel = {}
      out.split("\n").each do |line|
        next if line.strip.empty?
        parts = line.split("\t", 4)
        next unless parts.size == 4
        rel = relative(root, parts[0])
        (by_rel[rel] ||= []) << { rel: rel, start: parts[1].to_i, stop: parts[2].to_i, tag: parts[3].to_s }
      end
      by_rel.each_value do |rows|
        bytes = nil
        rows.each do |r|
          bytes ||= begin
            b = File.binread(File.join(root, r[:rel])).dup
            b.force_encoding(Encoding::UTF_8)
            b.valid_encoding? ? b : b.scrub('?')
          end
          r[:text] = bytes.byteslice(r[:start], r[:stop] - r[:start]).to_s
        end
      end
      { rows: by_rel }
    end

    # Glob match where `*` and `**` both cross directory separators.
    def self.glob_match?(pattern, value)
      re = +'\A'
      pattern.to_s.each_char do |ch|
        case ch
        when '*' then re << '.*'
        when '?' then re << '.'
        else re << Regexp.escape(ch)
        end
      end
      re << '\z'
      Regexp.new(re).match?(value.to_s)
    end
  end
end
