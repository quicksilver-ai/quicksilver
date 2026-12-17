require_relative 'common'

module QuickLean
  module Generators
    module ZigPubFns
      TOOL_NAME = 'vl0-zig-pub-fns'.freeze
      SCOPE_GLOB = 'src/**/*.zig'.freeze
      EXCLUDED_BASENAMES = %w[tests.zig gpu_tests.zig].freeze

      # Fallback Zig source parser compiled with the pinned Zig 0.17.1 once when
      # ziglean is not available. Same output contract as ziglean inspect --abi-fns.
      FALLBACK_TOOL = <<~'ZIG'.freeze
        const std = @import("std");
        const Ast = std.zig.Ast;
        fn eq(a: []const u8, b: []const u8) bool {
            return std.mem.eql(u8, a, b);
        }
        fn collapseWs(a: std.mem.Allocator, raw: []const u8) ![]const u8 {
            var out: std.ArrayList(u8) = .empty;
            var in_ws = true;
            for (raw) |ch| {
                if (std.ascii.isWhitespace(ch)) {
                    if (!in_ws) { try out.append(a, ' '); in_ws = true; }
                } else { try out.append(a, ch); in_ws = false; }
            }
            while (out.items.len > 0 and out.items[out.items.len - 1] == ' ') _ = out.pop();
            return out.items;
        }
        fn writeJsonStr(w: *std.Io.Writer, s: []const u8) !void {
            try w.writeByte('"');
            for (s) |ch| switch (ch) {
                '"' => try w.writeAll("\\\""),
                '\\' => try w.writeAll("\\\\"),
                '\n' => try w.writeAll("\\n"),
                '\r' => try w.writeAll("\\r"),
                '\t' => try w.writeAll("\\t"),
                else => try w.writeByte(ch),
            };
            try w.writeByte('"');
        }
        pub fn main(init: std.process.Init) !void {
            const a = init.arena.allocator();
            const args = try init.minimal.args.toSlice(a);
            var buffer: [65536]u8 = undefined;
            var stream = std.Io.File.stdout().writer(init.io, &buffer);
            const out = &stream.interface;
            var arg_start: usize = 1;
            while (arg_start < args.len and std.mem.startsWith(u8, args[arg_start], "--")) {
                if (eq(args[arg_start], "--prefix")) {
                    arg_start += 2;
                } else {
                    arg_start += 1;
                }
            }
            for (args[arg_start..]) |path| {
                const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, path, a, .limited(128 * 1024 * 1024));
                const source = try a.dupeSentinel(u8, bytes, 0);
                const tree = try Ast.parse(a, source, .{});
                if (tree.errors.len != 0) return error.InvalidZig;
                for (1..tree.nodes.len) |i| {
                    const n: Ast.Node.Index = @fromBackingInt(@intCast(i));
                    if (tree.nodeTag(n) != .fn_decl) continue;
                    var buf: [1]Ast.Node.Index = undefined;
                    const proto = tree.fullFnProto(&buf, n) orelse continue;
                    const name_tok = proto.name_token orelse continue;
                    const name = tree.tokenSlice(name_tok);
                    const is_pub = if (proto.visib_token) |t| std.mem.eql(u8, tree.tokenSlice(t), "pub") else false;
                    if (!is_pub) continue;
                    const is_export = if (proto.extern_export_inline_token) |t| std.mem.eql(u8, tree.tokenSlice(t), "export") else false;
                    const start = tree.tokens.items(.start)[tree.firstToken(n)];
                    const stop = start + tree.getNodeSource(n).len;
                    try out.writeAll("{\"file\":");
                    try writeJsonStr(out, path);
                    try out.writeAll(",\"name\":");
                    try writeJsonStr(out, name);
                    try out.print(",\"pub\":{},\"export\":{},\"start\":{d},\"stop\":{d}}}\n", .{ is_pub, is_export, start, stop });
                }
            }
            try out.flush();
        }
      ZIG

      def self.scope_files(root)
        QuickLean::Generators.glob(root, SCOPE_GLOB).reject do |rel|
          rel.end_with?('_test.zig') || EXCLUDED_BASENAMES.include?(File.basename(rel))
        end.sort
      end

      def self.inspector(root)
        bin = QuickLean::Generators.ziglean_bin(root, 'inspect.zig')
        return [bin, '--abi-fns', '--prefix', ''] if bin
        fb = QuickLean::Generators.compile_zig_bin('zig_pub_fns_fallback', source_text: FALLBACK_TOOL)
        return [fb] if fb
        nil
      end

      # Returns [status, entries_or_reason]; entries are hashes with rel/name/start/stop/source/signature.
      def self.entries(root)
        files = scope_files(root)
        return [:ok, []] if files.empty?
        cmd = inspector(root)
        return [:unavailable, 'unverified: ziglean unavailable'] unless cmd
        out, err, code, = QuickLean::Generators.run_capture(cmd + files, chdir: root)
        return [:error, "ziglean failed: #{err.to_s.lines.first.to_s.strip}"] unless code == 0
        entries = []
        out.split("\n").each do |line|
          next if line.strip.empty?
          doc = JSON.parse(line)
          next unless doc['pub'] == true
          rel = QuickLean::Generators.relative(root, doc['file'].to_s)
          name = doc['name'].to_s
          start = doc['start'].to_i
          stop = doc['stop'].to_i
          path = File.join(root, rel)
          next unless File.file?(path)
          bytes = File.binread(path)
          span = bytes.byteslice(start, stop - start).to_s
          span.force_encoding(Encoding::UTF_8)
          span = span.scrub('?') unless span.valid_encoding?
          entries << {
            rel: rel,
            name: name,
            start: start,
            stop: stop,
            signature: doc['sig'].to_s,
            source: span
          }
        end
        entries.sort_by! { |e| [e[:rel], e[:start], e[:name]] }
        [:ok, entries]
      end

      def self.extract(root)
        tool = QuickLean::Generators.tool(TOOL_NAME)
        status, res = entries(root)
        return QuickLean::Generators.empty_result(TOOL_NAME, res) if status == :unavailable
        raise res if status == :error
        counts = Hash.new(0)
        res.each { |e| counts[[e[:rel], e[:name]]] += 1 }
        obligations = res.map do |e|
          key = [e[:rel], e[:name]]
          dupe = counts[key] > 1
          unit = dupe ? "#{e[:rel]}:#{e[:name]}@#{e[:start]}" : "#{e[:rel]}:#{e[:name]}"
          id = "zig_pub_fns:#{unit}"
          QuickLean::Generators.obligation(
            id: id,
            unit: unit,
            source: e[:source],
            claim: "Zig pub fn #{e[:name]} in #{e[:rel]} has the hashed compiler AST span",
            required: true,
            tool: tool
          )
        end
        QuickLean::Generators.result(TOOL_NAME, obligations)
      end
    end
  end
end
