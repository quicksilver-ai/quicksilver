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
ALLOWED_API_CURL_WORKFLOWS = ["darkbloom-route.yml"].freeze
SHELL_LEADING_KEYWORDS = %w[if then elif else do while until ! command env exec time sudo].freeze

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

def check_step_downloads(file, key_path, run_script, errs)
  return unless run_script.is_a?(String)
  allow_api_curl = ALLOWED_API_CURL_WORKFLOWS.include?(File.basename(file))
  joined = run_script.gsub(/\\\r?\n/, " ")
  empty_vars = {}

  joined.each_line do |raw_line|
    line = strip_shell_comment(raw_line).strip
    next if line.empty?

    if line =~ /\A(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(""|''|\s*\z)/
      empty_vars[Regexp.last_match(1)] = true
    elsif line =~ /\A(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=\S+/
      empty_vars.delete(Regexp.last_match(1))
    end

    line.split(/(?:&&|\|\||[;|`]|\$\(|\()/).each do |raw_seg|
      seg = raw_seg.strip.sub(/\A\)+/, "").sub(/\)+?\z/, "").strip
      next if seg.empty?
      tokens = tokenize_shell_segment(seg)
      next if tokens.empty?

      idx = 0
      while idx < tokens.length
        tok = tokens[idx]
        if tok =~ /\A[A-Za-z_][A-Za-z0-9_]*=/ || SHELL_LEADING_KEYWORDS.include?(tok)
          idx += 1
        elsif tok == "-u" && idx > 0 && tokens[idx - 1] == "env"
          idx += 2
        else
          break
        end
      end
      next if idx >= tokens.length

      cmd = tokens[idx]
      base_cmd = File.basename(cmd)
      args = tokens[(idx + 1)..] || []

      if base_cmd == "wget"
        errs << "#{file}: #{key_path}.run: direct wget is forbidden; use scripts/ci/fetch-pinned.sh"
      elsif base_cmd == "curl" && !allow_api_curl
        errs << "#{file}: #{key_path}.run: direct curl is forbidden; use scripts/ci/fetch-pinned.sh"
      elsif %w[bash sh].include?(base_cmd) && (c_idx = args.index { |a| a =~ /\A-[A-Za-z]*c[A-Za-z]*\z/ }) && args[c_idx + 1]
        check_step_downloads(file, key_path, args[c_idx + 1], errs)
      elsif base_cmd == "eval" && !args.empty?
        check_step_downloads(file, key_path, args.join(" "), errs)
      end

      fetch_args = nil
      if cmd.end_with?("scripts/ci/fetch-pinned.sh")
        fetch_args = args
      elsif %w[bash sh].include?(base_cmd)
        script_idx = args.index { |a| a.end_with?("scripts/ci/fetch-pinned.sh") }
        fetch_args = args[(script_idx + 1)..] if script_idx
      end
      if fetch_args
        if fetch_args.length != 3 || fetch_args.any?(&:empty?)
          errs << "#{file}: #{key_path}.run: fetch-pinned.sh requires URL SHA256 OUT (got #{fetch_args.inspect})"
        else
          url_arg, sha_arg, _out_arg = fetch_args
          if !url_arg.include?("$") && !url_arg.start_with?("https://")
            errs << "#{file}: #{key_path}.run: fetch-pinned.sh URL must start with https:// (got #{url_arg.inspect})"
          end
          if !sha_arg.include?("$")
            unless sha_arg.match?(/\A[0-9a-f]{64}\z/)
              errs << "#{file}: #{key_path}.run: fetch-pinned.sh SHA256 must be 64 lowercase hex (got #{sha_arg.inspect})"
            end
          elsif sha_arg =~ /\A\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?\z/ && empty_vars[Regexp.last_match(1)]
            errs << "#{file}: #{key_path}.run: fetch-pinned.sh SHA256 variable #{sha_arg} is empty"
          end
        end
      end

      is_pip_install =
        (%w[pip pip3].include?(base_cmd) && args.include?("install")) ||
        (%w[python python3].include?(base_cmd) && args.each_cons(3).any? { |a, b, c| a == "-m" && b == "pip" && c == "install" })
      if is_pip_install && !args.include?("--require-hashes")
        errs << "#{file}: #{key_path}.run: pip install must pass --require-hashes"
      end
    end
  end
end

def check_workflow(file, doc, names, errs)
  unless doc.is_a?(Hash)
    errs << "#{file}: root: must be a mapping"
    return
  end
  expression_key_errors(file, doc, "", errs)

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
        check_uses(file, sp, step["uses"], :step, names, errs) if step.key?("uses")
        if step.key?("run")
          check_step_shell(file, sp, step, job_run, wf_run, jp, errs)
          check_step_downloads(file, sp, step["run"], errs)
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
names, entry_errs = entries(dir)
if names.empty? && entry_errs.empty?
  warn "ERROR: no workflow files found under #{File.join(dir, 'workflows')}"
  exit 1
end

errors = entry_errs.dup
names.each do |name|
  path = File.join(dir, "workflows", name)
  text = File.read(path)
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
  check_workflow(path, doc, names, errors)
end

if errors.empty?
  puts "workflow-pipefail check: #{names.length} workflow(s) compliant under #{dir}"
  exit 0
else
  errors.each { |e| warn "FAIL: #{e}" }
  exit 1
end
