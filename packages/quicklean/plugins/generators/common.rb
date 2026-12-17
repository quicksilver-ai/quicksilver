require 'digest'

module QuickLean
  module Generators
    SCHEMA = 'quicklean/generators/v2'.freeze
    VERSION = '0.1.0'.freeze
    HEX64 = /\A[0-9a-f]{64}\z/.freeze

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

    def self.obligation(id:, unit:, source:, claim:, required:, tool:, reason: nil)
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
        'status' => 'unverified'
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

    def self.glob(root, pattern)
      Dir.glob(File.join(root, pattern)).select { |p| File.file?(p) }.map do |p|
        p.sub(/\A#{Regexp.escape(root)}\/?/, '')
      end.sort
    end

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
          return text[0..i] if depth == 0
        end
        i += 1
      end
      nil
    end
  end
end
