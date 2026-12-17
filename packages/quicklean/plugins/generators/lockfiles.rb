require_relative 'common'

module QuickLean
  module Generators
    module Lockfiles
      TOOL_NAME = 'vl0-lockfiles'.freeze
      PATTERNS = [
        'quickpack.yaml',
        'quickpack.lock',
        'packages/**/quickpack.yaml',
        'packages/**/quickpack.lock'
      ].freeze

      def self.extract(root)
        tool = QuickLean::Generators.tool(TOOL_NAME)
        files = PATTERNS.flat_map { |p| QuickLean::Generators.glob(root, p) }.uniq.sort
        obligations = files.map do |rel|
          text = QuickLean::Generators.read_text(File.join(root, rel))
          QuickLean::Generators.obligation(
            id: "lockfiles:#{rel}",
            unit: rel,
            source: text,
            claim: "Quickpack manifest/lockfile #{rel} matches its hashed content",
            required: true,
            tool: tool
          )
        end
        QuickLean::Generators.result(TOOL_NAME, obligations)
      end
    end
  end
end
