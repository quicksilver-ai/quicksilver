module QuickProof
  # Sole owner of obligation claim_kind, category, and required status (#238/#240).
  # Policy states claims only; it never carries evidence or hashes.
  class Policy
    FILE_NAME = 'policy.tsv'.freeze
    HEADER_COLUMNS = %w[unit_glob claim_kind required].freeze

    Row = Struct.new(:line, :unit_glob, :claim_kind, :required, :category, :regex) do
      def specificity
        [unit_glob.each_char.count { |c| c != '*' && c != '?' }, unit_glob.length]
      end

      def matches?(unit)
        regex.match?(unit)
      end
    end

    attr_reader :rows, :source

    def self.default_path
      env_path = ENV['QUICKPROOF_POLICY']
      return env_path if env_path && !env_path.empty?
      File.expand_path('../../../policy.tsv', __dir__)
    end

    def self.category_for_claim_kind(claim_kind)
      return 'device' if claim_kind == 'device' || claim_kind.start_with?('device-')
      return 'model' if claim_kind == 'model' || claim_kind.start_with?('model-')
      'code'
    end

    def self.compile_glob(glob)
      parts = glob.each_char.map do |ch|
        case ch
        when '*' then '.*'
        when '?' then '.'
        else Regexp.escape(ch)
        end
      end
      Regexp.new('\A' + parts.join + '\z')
    end

    def self.load(path = default_path)
      unless path.is_a?(String) && !path.empty? && File.file?(path)
        raise ArgumentError, "missing #{FILE_NAME}: #{path.inspect}"
      end
      parse(File.read(path, encoding: 'UTF-8'), source: path)
    end

    def self.parse(text, source: FILE_NAME)
      raise ArgumentError, "#{source}: policy text must be a string" unless text.is_a?(String)
      rows = []
      seen_globs = {}
      header_seen = false

      text.split("\n", -1).each_with_index do |raw, idx|
        line_no = idx + 1
        line = raw.sub(/\r\z/, '')
        next if line.strip.empty? || line.lstrip.start_with?('#')

        cols = line.split("\t", -1)
        unless header_seen
          header_seen = true
          unless cols == HEADER_COLUMNS
            raise ArgumentError, "#{source}:#{line_no}: header must be #{HEADER_COLUMNS.join("\t")}"
          end
          next
        end

        unless cols.size == 3
          raise ArgumentError, "#{source}:#{line_no}: expected 3 tab-separated columns, got #{cols.size}"
        end

        glob, kind, req = cols
        raise ArgumentError, "#{source}:#{line_no}: invalid unit_glob #{glob.inspect}" if glob.empty? || glob =~ /\s/
        raise ArgumentError, "#{source}:#{line_no}: invalid claim_kind #{kind.inspect}" if kind.empty? || kind =~ /\s/
        raise ArgumentError, "#{source}:#{line_no}: duplicate unit_glob #{glob.inspect}" if seen_globs.key?(glob)

        required = case req
                   when 'yes' then true
                   when 'no' then false
                   else
                     raise ArgumentError, "#{source}:#{line_no}: required must be yes or no, got #{req.inspect}"
                   end

        seen_globs[glob] = line_no
        cat = category_for_claim_kind(kind)
        rows << Row.new(line_no, glob, kind, required, cat, compile_glob(glob)).freeze
      end

      raise ArgumentError, "#{source}: missing header #{HEADER_COLUMNS.join("\t")}" unless header_seen
      raise ArgumentError, "#{source}: policy must contain at least one row" if rows.empty?
      new(rows, source: source)
    end

    def self.diff(base_policy, head_policy)
      base_map = base_policy ? base_policy.rows.each_with_object({}) { |r, h| h[r.unit_glob] = r } : {}
      head_map = head_policy ? head_policy.rows.each_with_object({}) { |r, h| h[r.unit_glob] = r } : {}
      all_globs = (base_map.keys | head_map.keys).sort

      added = []
      removed = []
      changed = []
      all_globs.each do |glob|
        b = base_map[glob]
        h = head_map[glob]
        if b.nil?
          added << {'unit_glob' => glob, 'claim_kind' => h.claim_kind, 'required' => h.required, 'category' => h.category}
        elsif h.nil?
          removed << {'unit_glob' => glob, 'claim_kind' => b.claim_kind, 'required' => b.required, 'category' => b.category}
        elsif b.claim_kind != h.claim_kind || b.required != h.required || b.category != h.category
          changed << {
            'unit_glob' => glob,
            'from' => {'claim_kind' => b.claim_kind, 'required' => b.required, 'category' => b.category},
            'to' => {'claim_kind' => h.claim_kind, 'required' => h.required, 'category' => h.category},
            'demoted' => (b.required && !h.required)
          }
        end
      end

      {
        'added' => added,
        'removed' => removed,
        'changed' => changed,
        'has_changes' => !(added.empty? && removed.empty? && changed.empty?)
      }
    end

    def initialize(rows, source: FILE_NAME)
      @rows = rows.freeze
      @source = source.freeze
    end

    def match(unit)
      unless unit.is_a?(String) && !unit.empty? && !unit.include?("\n") && !unit.include?("\r")
        raise ArgumentError, "invalid unit for policy lookup: #{unit.inspect}"
      end
      matches = @rows.select { |r| r.matches?(unit) }
      return [] if matches.empty?
      best = matches.map(&:specificity).max
      matches.select { |r| r.specificity == best }
    end

    def resolve!(unit)
      matches = match(unit)
      if matches.empty?
        raise ArgumentError, "uncovered unit #{unit.inspect} (no matching #{FILE_NAME} row)"
      end
      kinds = matches.map(&:claim_kind).uniq
      reqs = matches.map(&:required).uniq
      if kinds.size > 1 || reqs.size > 1
        globs = matches.map(&:unit_glob).join(', ')
        raise ArgumentError, "ambiguous policy match for unit #{unit.inspect}: #{globs}"
      end
      matches.first
    end

    def summary
      @rows.map do |r|
        {
          'unit_glob' => r.unit_glob,
          'claim_kind' => r.claim_kind,
          'required' => r.required,
          'category' => r.category
        }
      end
    end
  end
end
