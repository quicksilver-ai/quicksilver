require_relative 'common'

module QuickLean
  module Generators
    module Policy
      FILE_NAME = 'policy.tsv'.freeze
      HEADER_COLUMNS = %w[unit_glob claim_kind required].freeze

      Row = Struct.new(:line, :unit_glob, :claim_kind, :required) do
        def specificity
          [unit_glob.each_char.count { |c| c != '*' && c != '?' }, unit_glob.length]
        end
      end

      def self.path(root)
        File.join(root, FILE_NAME)
      end

      def self.parse(root)
        file = path(root)
        return [nil, ["missing #{FILE_NAME}"]] unless File.file?(file)
        lines = QuickLean::Generators.read_text(file).split("\n")
        errors = []
        rows = []
        header_seen = false
        lines.each_with_index do |raw, idx|
          line_no = idx + 1
          line = raw.sub(/\r\z/, '')
          next if line.strip.empty?
          next if line.lstrip.start_with?('#')
          cols = line.split("\t", -1)
          if !header_seen
            header_seen = true
            if cols == HEADER_COLUMNS
              next
            elsif cols.size != 3
              errors << "#{FILE_NAME}:#{line_no}: header must be #{HEADER_COLUMNS.join("\t")}"
              return [nil, errors]
            end
            # Headerless policy: fall through and parse this line as a row.
          end
          if cols.size != 3
            errors << "#{FILE_NAME}:#{line_no}: expected 3 tab-separated columns, got #{cols.size}"
            next
          end
          glob, kind, req = cols
          if glob.empty?
            errors << "#{FILE_NAME}:#{line_no}: empty unit_glob"
            next
          end
          if kind.empty? || kind =~ /\s/
            errors << "#{FILE_NAME}:#{line_no}: invalid claim_kind #{kind.inspect}"
            next
          end
          required = case req.to_s.downcase
                     when 'yes', 'true', '1', 'required' then true
                     when 'no', 'false', '0', 'optional' then false
                     else
                       errors << "#{FILE_NAME}:#{line_no}: required must be yes or no, got #{req.inspect}"
                       next
                     end
          rows << Row.new(line_no, glob, kind, required)
        end
        unless header_seen
          errors << "#{FILE_NAME}: empty policy"
          return [nil, errors]
        end
        errors.empty? ? [rows, []] : [nil, errors]
      end

      def self.match(rows, unit)
        matches = rows.select { |r| QuickLean::Generators.glob_match?(r.unit_glob, unit) }
        return [] if matches.empty?
        best = matches.map(&:specificity).max
        matches.select { |r| r.specificity == best }
      end

      # Applies policy to all obligations. Returns [errors, uncovered]
      def self.apply(rows, generators)
        errors = []
        uncovered = []
        generators.each do |gen_name, gen|
          (gen['obligations'] || []).each do |ob|
            unit = ob['unit'].to_s
            matches = match(rows, unit)
            if matches.empty?
              uncovered << { 'generator' => gen_name, 'id' => ob['id'], 'unit' => unit }
              next
            end
            kinds = matches.map(&:claim_kind).uniq
            if kinds.size > 1
              errors << "conflicting policy claim kinds for #{unit}: #{kinds.join(', ')}"
              next
            end
            kind = kinds.first
            ob['claim'] = "#{kind}: #{ob['claim']}" unless ob['claim'].to_s.start_with?("#{kind}:")
            reqs = matches.map(&:required).uniq
            if reqs.size > 1
              errors << "conflicting policy required values for #{unit}"
              next
            end
            ob['required'] = reqs.first
          end
        end
        [errors, uncovered]
      end

      def self.summary(rows)
        rows.map { |r| { 'unit_glob' => r.unit_glob, 'claim_kind' => r.claim_kind, 'required' => r.required } }
      end
    end
  end
end
