#!/usr/bin/env ruby
# Fail-closed pipeline checker for VL-D C04: every run: step's effective shell is
# exactly "bash -eo pipefail {0}" and every uses: is an exact allowlist entry.
# Reads only what the runner loads: real *.yml/*.yaml files in <arg>/workflows.

require "yaml"
require "shellwords"

ALLOWED_SHELL = "bash -eo pipefail {0}".freeze
RUNNER_DEFAULT = "bash -e {0}".freeze
ALLOWED_REMOTE_USES = /\Aactions\/(?:checkout|upload-artifact|download-artifact)@[0-9a-f]{40}\z/
ALLOWED_DEFAULTS_KEYS = ["run"].freeze
ALLOWED_RUN_KEYS = ["shell", "working-directory"].freeze
LOCAL_WORKFLOW_PREFIX = "./.github/workflows/"
DARKBLOOM_ALLOWLIST_FILE = "darkbloom-route.yml".freeze
DARKBLOOM_ALLOWLIST_STEP = "jobs.select.steps[Choose a Darkbloom or fallback runner for each lane]".freeze
DARKBLOOM_ALLOWED_OUTPUTS = %w["$issued" "$body"].freeze
DEFAULT_PINS_FILE = File.expand_path("ci/pins.tsv", __dir__).freeze
PIN_NAME_RE = /\A[a-z0-9][a-z0-9._-]*\z/
SHA256_RE = /\A[0-9a-f]{64}\z/
FORBIDDEN_FETCH_ENV_VARS = %w[FETCH_PINNED_PINS_FILE FETCH_PINNED_HOST CURL_CA_BUNDLE].freeze
FORBIDDEN_DOWNLOAD_PATTERNS = [
  [/(?<![\w-])wget(?![\w-])/, "direct wget is forbidden; use scripts/ci/fetch-pinned.sh"],
  [/(?<![\w-])aria2c(?![\w-])/, "direct aria2c is forbidden; use scripts/ci/fetch-pinned.sh"],
  [/(?<![\w-])(urllib|urlretrieve)(?![\w-])/, "Python urllib download is forbidden; use scripts/ci/fetch-pinned.sh"],
  [/Net::HTTP/, "Ruby Net::HTTP download is forbidden; use scripts/ci/fetch-pinned.sh"],
  [/(?<![\w-])gh\s+release\s+download(?![\w-])/, "gh release download is forbidden; use scripts/ci/fetch-pinned.sh"],
  [/(?<![\w-])uv\s+pip(?![\w-])/, "uv pip is forbidden; use python3 -m pip install --require-hashes"],
  [/(?<![\w-])-[A-Za-z]*mpip(?![\w-])/, "compact -mpip is forbidden; use python3 -m pip install --require-hashes"],
  [/(?<![\w-])(?:FETCH_PINNED_PINS_FILE|FETCH_PINNED_HOST|CURL_CA_BUNDLE)(?![\w-])/, "overriding fetch-pinned.sh pins/host/CA env vars is forbidden in workflows"],
].freeze

def load_pins(pins_path, errs)
  names = {}
  seen_keys = {}
  begin
    st = File.stat(pins_path)
  rescue SystemCallError => e
    errs << "#{pins_path}: cannot stat pins file: #{e.message}"
    return names
  end
  unless st.file?
    errs << "#{pins_path}: pins file is not a regular file"
    return names
  end
  begin
    content = File.read(pins_path)
  rescue SystemCallError, IOError => e
    errs << "#{pins_path}: cannot read pins file: #{e.message}"
    return names
  end

  header_seen = false
  content.each_line.with_index(1) do |raw_line, line_no|
    line = raw_line.chomp.delete_suffix("\r")
    next if line.empty? || line.start_with?("#")
    unless header_seen
      if line != "name\thost\turl\tsha256"
        errs << "#{pins_path}:#{line_no}: invalid header (expected name<TAB>host<TAB>url<TAB>sha256)"
        return {}
      end
      header_seen = true
      next
    end
    cols = line.split("\t", -1)
    if cols.length != 4 || cols.any?(&:empty?)
      errs << "#{pins_path}:#{line_no}: expected 4 non-empty tab-separated columns"
      next
    end
    name, host, url, sha = cols
    unless PIN_NAME_RE.match?(name)
      errs << "#{pins_path}:#{line_no}: invalid pin name #{name.inspect}"
      next
    end
    unless url.start_with?("https://")
      errs << "#{pins_path}:#{line_no}: URL must start with https:// (got #{url.inspect})"
      next
    end
    unless SHA256_RE.match?(sha)
      errs << "#{pins_path}:#{line_no}: SHA256 must be 64 lowercase hex (got #{sha.inspect})"
      next
    end
    key = [name, host]
    if seen_keys[key]
      errs << "#{pins_path}:#{line_no}: duplicate (name, host) row #{name.inspect} #{host.inspect}"
      next
    end
    seen_keys[key] = true
    names[name] = true
  end

  errs << "#{pins_path}: missing header or rows" unless header_seen && !names.empty?
  names
end

def check_env_map(file, key_path, env_obj, errs)
  return unless env_obj.is_a?(Hash)
  env_obj.each_key do |k|
    ks = k.to_s
    if FORBIDDEN_FETCH_ENV_VARS.include?(ks)
      errs << "#{file}: #{key_path}.env.#{ks}: overriding fetch-pinned.sh env var is forbidden"
    end
  end
end

def real_dir?(path)
  File.lstat(path).directory?
rescue SystemCallError
  false
end

def entries(arg)
  errs = []
  unless real_dir?(arg)
    errs << "#{arg}: entry root is missing or not a real directory"
    return [[], errs]
  end
  wf = File.join(arg, "workflows")
  unless real_dir?(wf)
    errs << "#{wf}: workflows is missing or not a real directory"
    return [[], errs]
  end
  out = []
  Dir.children(wf).sort.each do |name|
    full = File.join(wf, name)
    begin
      st = File.lstat(full)
    rescue SystemCallError => e
      errs << "#{full}: cannot stat entry: #{e.message}"
      next
    end
    if !st.file?
      errs << "#{full}: entry is not a regular file (symlink or folder)"
    elsif !(name.end_with?(".yml") || name.end_with?(".yaml"))
      errs << "#{full}: entry name is not *.yml or *.yaml"
    else
      out << name
    end
  end
  [out, errs]
end

def expression_key_errors(file, obj, path, errs, seen = {})
  return if obj.nil? || obj.is_a?(String) || obj.is_a?(Numeric) || obj == true || obj == false
  oid = obj.object_id
  return if seen[oid]
  seen[oid] = true
  if obj.is_a?(Hash)
    obj.each do |k, v|
      key = k.to_s
      child = path.empty? ? key : "#{path}.#{key}"
      errs << "#{file}: #{child}: mapping key contains ${{" if key.include?("${{")
      expression_key_errors(file, v, child, errs, seen)
    end
  elsif obj.is_a?(Array)
    obj.each_with_index { |v, i| expression_key_errors(file, v, "#{path}[#{i}]", errs, seen) }
  end
end

def check_uses(file, key_path, value, level, names, errs)
  unless value.is_a?(String)
    errs << "#{file}: #{key_path}.uses: must be a string (got #{value.inspect})"
    return
  end
  if level == :job && value.start_with?(LOCAL_WORKFLOW_PREFIX)
    name = value.delete_prefix(LOCAL_WORKFLOW_PREFIX)
    return if names.include?(name)
  end
  return if ALLOWED_REMOTE_USES.match?(value)
  errs << "#{file}: #{key_path}.uses: not an allowlisted uses (got #{value.inspect})"
end

def check_mapping_keys(file, key_path, value, allowed, errs)
  return unless value.is_a?(Hash)
  (value.keys.map(&:to_s) - allowed).sort.each do |k|
    errs << "#{file}: #{key_path}.#{k}: unexpected key"
  end
end

# Validates a defaults block's shape and returns its run mapping
# (nil when the block or its run key is absent).
def run_mapping(file, key_path, defaults, errs)
  unless defaults.is_a?(Hash)
    errs << "#{file}: #{key_path}: must be a mapping"
    return nil
  end
  check_mapping_keys(file, key_path, defaults, ALLOWED_DEFAULTS_KEYS, errs)
  return nil unless defaults.key?("run")
  run = defaults["run"]
  unless run.is_a?(Hash)
    errs << "#{file}: #{key_path}.run: must be a mapping"
    return nil
  end
  check_mapping_keys(file, "#{key_path}.run", run, ALLOWED_RUN_KEYS, errs)
  run
end

# Resolves the shell for one token order. Each defaults token with a run
# mapping replaces the whole run dictionary; a run mapping without shell
# yields the runner default, not the other level's shell.
def resolve_shell(step, run_tokens)
  if step.key?("shell")
    shell = step["shell"]
    return [shell, "step shell"] unless shell.is_a?(String) && shell.empty?
    return [RUNNER_DEFAULT, "runner default (empty step shell)"]
  end
  value = RUNNER_DEFAULT
  source = "runner default"
  run_tokens.each do |run, path|
    next if run.nil?
    if run.key?("shell") && !(run["shell"].is_a?(String) && run["shell"].empty?)
      value = run["shell"]
      source = "#{path}.shell"
    else
      value = RUNNER_DEFAULT
      source = "runner default (#{path} has no shell)"
    end
  end
  [value, source]
end

# Effective shell for a run: step must equal ALLOWED_SHELL under both token
# orders (workflow then job, and job then workflow).
def effective_shell(step, job_run, wf_run, job_path)
  orders = [
    [[wf_run, "defaults.run"], [job_run, "#{job_path}.defaults.run"]],
    [[job_run, "#{job_path}.defaults.run"], [wf_run, "defaults.run"]],
  ]
  orders.map { |tokens| resolve_shell(step, tokens) }
end

def check_step_shell(file, key_path, step, job_run, wf_run, job_path, errs)
  results = effective_shell(step, job_run, wf_run, job_path)
  return if results.all? { |value, _| value.is_a?(String) && value == ALLOWED_SHELL }
  got = results.map { |value, source| "#{value.inspect} via #{source}" }.join(" | ")
  errs << "#{file}: #{key_path}.shell: effective shell must equal #{ALLOWED_SHELL.inspect} (got #{got})"
end

def tokenize_shell_segment(seg)
  Shellwords.shellsplit(seg)
rescue ArgumentError
  seg.scan(/"[^"]*"|'[^']*'|\S+/).map { |t| t.sub(/\A(["'])(.*)\1\z/, '\2') }
end

def strip_shell_comment(line)
  in_single = false
  in_double = false
  escaped = false
  line.each_char.with_index do |ch, idx|
    if escaped
      escaped = false
      next
    end
    if ch == "\\" && !in_single
      escaped = true
      next
    end
    if ch == "'" && !in_double
      in_single = !in_single
    elsif ch == '"' && !in_single
      in_double = !in_double
    elsif ch == "#" && !in_single && !in_double && (idx == 0 || line[idx - 1] =~ /\s/)
      return line[0...idx]
    end
  end
  line
end

def check_step_downloads(file, key_path, run_script, pin_names, errs)
  return unless run_script.is_a?(String)
  allow_darkbloom_curl =
    File.basename(file) == DARKBLOOM_ALLOWLIST_FILE && key_path == DARKBLOOM_ALLOWLIST_STEP
  joined = run_script.gsub(/\\\r?\n/, " ")
  clean_lines = []

  joined.each_line do |raw_line|
    line = strip_shell_comment(raw_line).strip
    next if line.empty?
    clean_lines << line
  end

  body = clean_lines.join("\n")

  FORBIDDEN_DOWNLOAD_PATTERNS.each do |pattern, msg|
    if body.match?(pattern)
      errs << "#{file}: #{key_path}.run: #{msg}"
    end
  end

  if body.match?(/(?<![\w-])curl(?![\w-])/)
    if !allow_darkbloom_curl
      errs << "#{file}: #{key_path}.run: direct curl is forbidden; use scripts/ci/fetch-pinned.sh"
    else
      if body.match?(/(?<![\w-])(-o|-O|--remote-name)(?![\w-])/)
        errs << "#{file}: #{key_path}.run: curl archive output flag (-o/-O/--remote-name) is forbidden"
      end
      body.scan(/--output(?:=|\s+)(\S+)/) do |match|
        unless DARKBLOOM_ALLOWED_OUTPUTS.include?(match[0])
          errs << "#{file}: #{key_path}.run: curl --output target #{match[0].inspect} is not allowlisted"
        end
      end
    end
  end

  clean_lines.each do |line|
    line.split(/(?:&&|\|\||[;|`]|\$\(|\()/).each do |raw_seg|
      seg = raw_seg.strip.sub(/\A[{}()]+\s*/, "").sub(/\s*[{}()]+\z/, "").strip
      next if seg.empty?
      tokens = tokenize_shell_segment(seg)
      next if tokens.empty?

      script_idx = tokens.index { |t| t.end_with?("scripts/ci/fetch-pinned.sh") }
      if script_idx
        fetch_args = tokens[(script_idx + 1)..] || []
        if fetch_args.empty? || fetch_args.any?(&:empty?)
          errs << "#{file}: #{key_path}.run: fetch-pinned.sh requires <name> [out] or --sha256 <name> (got #{fetch_args.inspect})"
        elsif fetch_args.any? { |a| a.include?("://") }
          errs << "#{file}: #{key_path}.run: fetch-pinned.sh must use a pin name from scripts/ci/pins.tsv, not an inline URL (got #{fetch_args.inspect})"
        elsif fetch_args.any? { |a| a.match?(/\A[0-9a-fA-F]{64}\z/) }
          errs << "#{file}: #{key_path}.run: fetch-pinned.sh must use a pin name from scripts/ci/pins.tsv, not an inline SHA256 (got #{fetch_args.inspect})"
        elsif fetch_args[0] == "--sha256"
          if fetch_args.length != 2
            errs << "#{file}: #{key_path}.run: fetch-pinned.sh --sha256 requires exactly <name> (got #{fetch_args.inspect})"
          else
            pin_arg = fetch_args[1]
            if pin_arg.include?("$") || !PIN_NAME_RE.match?(pin_arg)
              errs << "#{file}: #{key_path}.run: fetch-pinned.sh pin name must be a literal pin from scripts/ci/pins.tsv (got #{pin_arg.inspect})"
            elsif !pin_names[pin_arg]
              errs << "#{file}: #{key_path}.run: fetch-pinned.sh pin name #{pin_arg.inspect} is not in scripts/ci/pins.tsv"
            end
          end
        elsif fetch_args[0].start_with?("-")
          errs << "#{file}: #{key_path}.run: fetch-pinned.sh unknown option #{fetch_args[0].inspect}"
        elsif fetch_args.length > 2
          errs << "#{file}: #{key_path}.run: fetch-pinned.sh takes only <name> [out] (got #{fetch_args.inspect})"
        else
          pin_arg = fetch_args[0]
          if pin_arg.include?("$") || !PIN_NAME_RE.match?(pin_arg)
            errs << "#{file}: #{key_path}.run: fetch-pinned.sh pin name must be a literal pin from scripts/ci/pins.tsv (got #{pin_arg.inspect})"
          elsif !pin_names[pin_arg]
            errs << "#{file}: #{key_path}.run: fetch-pinned.sh pin name #{pin_arg.inspect} is not in scripts/ci/pins.tsv"
          end
        end
      end

      if seg.match?(/(?<![\w-])pip3?\s+(?:install|download)(?![\w-])/) && !tokens.include?("--require-hashes")
        errs << "#{file}: #{key_path}.run: pip install/download must pass --require-hashes"
      end
    end
  end
end

def check_workflow(file, doc, names, pin_names, errs)
  unless doc.is_a?(Hash)
    errs << "#{file}: root: must be a mapping"
    return
  end
  expression_key_errors(file, doc, "", errs)
  check_env_map(file, "root", doc["env"], errs) if doc.key?("env")

  wf_run = if doc.key?("defaults")
             run_mapping(file, "defaults", doc["defaults"], errs)
           end

  jobs = doc["jobs"]
  unless jobs.is_a?(Hash)
    errs << "#{file}: jobs: must be a mapping"
    return
  end
  jobs.each do |job_name, job|
    jp = "jobs.#{job_name}"
    unless job.is_a?(Hash)
      errs << "#{file}: #{jp}: must be a mapping"
      next
    end
    check_env_map(file, jp, job["env"], errs) if job.key?("env")
    job_run = job.key?("defaults") ? run_mapping(file, "#{jp}.defaults", job["defaults"], errs) : nil
    if job.key?("uses")
      check_uses(file, jp, job["uses"], :job, names, errs)
    end
    if job.key?("steps")
      steps = job["steps"]
      unless steps.is_a?(Array)
        errs << "#{file}: #{jp}.steps: must be a list"
        next
      end
      steps.each_with_index do |step, idx|
        unless step.is_a?(Hash)
          errs << "#{file}: #{jp}.steps[#{idx}]: must be a mapping"
          next
        end
        label = step["name"] || step["id"] || "index #{idx}"
        sp = "#{jp}.steps[#{label}]"
        check_env_map(file, sp, step["env"], errs) if step.key?("env")
        check_uses(file, sp, step["uses"], :step, names, errs) if step.key?("uses")
        if step.key?("run")
          check_step_shell(file, sp, step, job_run, wf_run, jp, errs)
          check_step_downloads(file, sp, step["run"], pin_names, errs)
        elsif step.key?("shell")
          errs << "#{file}: #{sp}.shell: shell on a step without run"
        end
      end
    elsif !job.key?("uses")
      errs << "#{file}: #{jp}.steps: missing steps list"
    end
  end
end

dir = ARGV[0] || ".github"
pins_path = ARGV[1] || DEFAULT_PINS_FILE
names, entry_errs = entries(dir)
if names.empty? && entry_errs.empty?
  warn "ERROR: no workflow files found under #{File.join(dir, 'workflows')}"
  exit 1
end

errors = entry_errs.dup
pin_names = load_pins(pins_path, errors)
names.each do |name|
  path = File.join(dir, "workflows", name)
  begin
    text = File.read(path)
  rescue SystemCallError, IOError => e
    errors << "#{path}: cannot read workflow: #{e.message}"
    next
  end
  begin
    stream = Psych.parse_stream(text, filename: path)
  rescue StandardError => e
    errors << "#{path}: YAML parse error: #{e.message}"
    next
  end
  if stream.children.length != 1
    errors << "#{path}: must contain exactly one YAML document (got #{stream.children.length})"
    next
  end
  begin
    doc = YAML.safe_load(text, aliases: true, filename: path)
  rescue StandardError => e
    errors << "#{path}: YAML parse error: #{e.message}"
    next
  end
  check_workflow(path, doc, names, pin_names, errors)
end

if errors.empty?
  puts "workflow-pipefail check: #{names.length} workflow(s) compliant under #{dir}"
  exit 0
else
  errors.each { |e| warn "FAIL: #{e}" }
  exit 1
end
