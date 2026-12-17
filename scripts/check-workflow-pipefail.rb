#!/usr/bin/env ruby
# Fail-closed checker for VL-D C04 / workflow-wide pipefail invariant (#248).
# Every GitHub Actions workflow must set top-level `defaults.run.shell` to bash
# with errexit + pipefail (e.g. `bash -eo pipefail {0}`), and no job or step may
# override `shell` without `-o pipefail` and `-e`.

require "yaml"

def valid_pipefail_shell?(shell)
  return false unless shell.is_a?(String)
  tokens = shell.strip.split(/\s+/)
  return false if tokens.empty?

  idx = 0
  if tokens[0] == "/usr/bin/env" || tokens[0] == "env"
    idx = 1
  end
  cmd = tokens[idx]
  return false unless cmd && (cmd == "bash" || cmd.end_with?("/bash"))
  return false unless tokens.include?("{0}")

  has_errexit = false
  has_pipefail = false
  i = idx + 1
  while i < tokens.length
    tok = tokens[i]
    if tok == "{0}" || tok == "--"
      break
    elsif tok == "-o"
      opt = tokens[i + 1]
      has_pipefail = true if opt == "pipefail"
      has_errexit = true if opt == "errexit"
      i += 2
      next
    elsif tok.start_with?("-") && !tok.start_with?("--") && tok.length > 1
      flags = tok[1..]
      has_errexit = true if flags.include?("e")
      if flags.end_with?("o")
        opt = tokens[i + 1]
        has_pipefail = true if opt == "pipefail"
        has_errexit = true if opt == "errexit"
        i += 2
        next
      end
    end
    i += 1
  end

  has_errexit && has_pipefail
end

dir = ARGV[0] || ".github/workflows"
unless File.directory?(dir)
  warn "ERROR: workflow directory not found: #{dir}"
  exit 1
end

files = Dir.glob(File.join(dir, "*.{yml,yaml}")).sort
if files.empty?
  warn "ERROR: no workflow files found in #{dir}"
  exit 1
end

errors = []

files.each do |path|
  begin
    doc = YAML.safe_load(File.read(path), aliases: true)
  rescue StandardError => e
    errors << "#{path}: YAML parse error: #{e.message}"
    next
  end

  unless doc.is_a?(Hash)
    errors << "#{path}: workflow root must be a mapping"
    next
  end

  top_shell = doc.dig("defaults", "run", "shell")
  unless valid_pipefail_shell?(top_shell)
    errors << "#{path}: missing or non-pipefail top-level defaults.run.shell (got #{top_shell.inspect}; expected e.g. 'bash -eo pipefail {0}')"
  end

  jobs = doc["jobs"]
  next unless jobs.is_a?(Hash)

  jobs.each do |job_name, job|
    next unless job.is_a?(Hash)

    if job.dig("defaults", "run")&.key?("shell")
      job_shell = job.dig("defaults", "run", "shell")
      unless valid_pipefail_shell?(job_shell)
        errors << "#{path}: jobs.#{job_name}.defaults.run.shell overrides shell without -e/-o pipefail (got #{job_shell.inspect})"
      end
    end

    steps = job["steps"]
    next unless steps.is_a?(Array)

    steps.each_with_index do |step, idx|
      next unless step.is_a?(Hash) && step.key?("shell")
      step_shell = step["shell"]
      unless valid_pipefail_shell?(step_shell)
        label = step["name"] || step["id"] || "index #{idx}"
        errors << "#{path}: jobs.#{job_name}.steps[#{label}].shell overrides shell without -e/-o pipefail (got #{step_shell.inspect})"
      end
    end
  end
end

if errors.empty?
  puts "workflow-pipefail check: #{files.length} workflow(s) compliant in #{dir}"
  exit 0
else
  errors.each { |e| warn "FAIL: #{e}" }
  exit 1
end
