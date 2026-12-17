#!/usr/bin/env ruby
# Fail-closed pipeline checker for VL-D C04: every workflow shell is exactly
# "bash -eo pipefail {0}" and every uses: is an exact allowlist entry.
# Reads only what the runner loads: real *.yml/*.yaml files in <arg>/workflows.

require "yaml"

ALLOWED_SHELL = "bash -eo pipefail {0}".freeze
ALLOWED_REMOTE_USES = /\Aactions\/(?:checkout|upload-artifact|download-artifact)@[0-9a-f]{40}\z/
ALLOWED_DEFAULTS_KEYS = ["run"].freeze
ALLOWED_RUN_KEYS = ["shell", "working-directory"].freeze
LOCAL_WORKFLOW_PREFIX = "./.github/workflows/"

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

def check_shell(file, key_path, value, errs)
  return if value.is_a?(String) && value == ALLOWED_SHELL
  errs << "#{file}: #{key_path}: must equal #{ALLOWED_SHELL.inspect} (got #{value.inspect})"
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

def check_defaults(file, key_path, defaults, require_shell, errs)
  unless defaults.is_a?(Hash)
    errs << "#{file}: #{key_path}: must be a mapping"
    return
  end
  check_mapping_keys(file, key_path, defaults, ALLOWED_DEFAULTS_KEYS, errs)
  unless defaults.key?("run")
    errs << "#{file}: #{key_path}.run.shell: must equal #{ALLOWED_SHELL.inspect} (got nil)" if require_shell
    return
  end
  run = defaults["run"]
  unless run.is_a?(Hash)
    errs << "#{file}: #{key_path}.run: must be a mapping"
    return
  end
  check_mapping_keys(file, "#{key_path}.run", run, ALLOWED_RUN_KEYS, errs)
  if run.key?("shell")
    check_shell(file, "#{key_path}.run.shell", run["shell"], errs)
  elsif require_shell
    errs << "#{file}: #{key_path}.run.shell: must equal #{ALLOWED_SHELL.inspect} (got nil)"
  end
end

def check_workflow(file, doc, names, errs)
  unless doc.is_a?(Hash)
    errs << "#{file}: root: must be a mapping"
    return
  end
  expression_key_errors(file, doc, "", errs)

  if !doc.key?("defaults")
    errs << "#{file}: defaults.run.shell: must equal #{ALLOWED_SHELL.inspect} (got nil)"
  else
    check_defaults(file, "defaults", doc["defaults"], true, errs)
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
    check_defaults(file, "#{jp}.defaults", job["defaults"], false, errs) if job.key?("defaults")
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
        check_shell(file, "#{sp}.shell", step["shell"], errs) if step.key?("shell")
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
  begin
    doc = YAML.safe_load(File.read(path), aliases: true)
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
