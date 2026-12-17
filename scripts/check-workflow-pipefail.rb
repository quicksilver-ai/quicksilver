#!/usr/bin/env ruby
# Fail-closed checker for VL-D C04 / workflow-wide pipefail invariant (#248).
# Scans every YAML file under `.github/` (workflows and composite actions):
# - Every workflow must set top-level `defaults.run.shell` to bash with final
#   `-e` (errexit) and `-o pipefail` enabled after all flags in order.
# - No workflow job or step may override `shell` without both `-e` and `-o pipefail`.
# - Every composite action (`runs.using == "composite"`) `run:` step must specify
#   a `shell` with both `-e` and `-o pipefail` enabled.

require "pathname"
require "yaml"

def local_uses_outside_github?(uses)
  return false unless uses.is_a?(String)
  s = uses.strip
  return false unless s.start_with?("./")
  return true if s.include?("\\") || s.split("/").include?("..")
  clean = Pathname.new(s).cleanpath.to_s
  !(clean == ".github" || clean.start_with?(".github/"))
end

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

  errexit = false
  pipefail = false
  i = idx + 1
  while i < tokens.length
    tok = tokens[i]
    break if tok == "{0}" || tok == "--"

    if tok == "-o" || tok == "+o"
      enable = tok.start_with?("-")
      opt = tokens[i + 1]
      pipefail = enable if opt == "pipefail"
      errexit = enable if opt == "errexit"
      i += 2
      next
    elsif (tok.start_with?("-") || tok.start_with?("+")) && !tok.start_with?("--") && tok.length > 1
      enable = tok.start_with?("-")
      flags = tok[1..]
      j = 0
      consumed_next = false
      while j < flags.length
        ch = flags[j]
        if ch == "e"
          errexit = enable
        elsif ch == "o"
          opt = if j + 1 < flags.length
                  flags[(j + 1)..]
                else
                  consumed_next = true
                  tokens[i + 1]
                end
          pipefail = enable if opt == "pipefail"
          errexit = enable if opt == "errexit"
          break
        end
        j += 1
      end
      i += consumed_next ? 2 : 1
      next
    end
    i += 1
  end

  errexit && pipefail
end

dir = ARGV[0] || ".github"
unless File.directory?(dir)
  warn "ERROR: GitHub config directory not found: #{dir}"
  exit 1
end

files = Dir.glob(File.join(dir, "**", "*.{yml,yaml}")).sort
if files.empty?
  warn "ERROR: no YAML files found under #{dir}"
  exit 1
end

errors = []
checked_workflows = 0
checked_actions = 0

files.each do |path|
  begin
    doc = YAML.safe_load(File.read(path), aliases: true)
  rescue StandardError => e
    errors << "#{path}: YAML parse error: #{e.message}"
    next
  end

  unless doc.is_a?(Hash)
    errors << "#{path}: YAML root must be a mapping"
    next
  end

  is_workflow = path.split(File::SEPARATOR).include?("workflows") || doc.key?("jobs")
  is_composite = doc.dig("runs", "using") == "composite"

  if is_workflow
    checked_workflows += 1
    top_shell = doc.dig("defaults", "run", "shell")
    unless valid_pipefail_shell?(top_shell)
      errors << "#{path}: missing or non-pipefail top-level defaults.run.shell (got #{top_shell.inspect}; expected e.g. 'bash -eo pipefail {0}')"
    end

    jobs = doc["jobs"]
    if jobs.is_a?(Hash)
      jobs.each do |job_name, job|
        next unless job.is_a?(Hash)

        if job.dig("defaults", "run")&.key?("shell")
          job_shell = job.dig("defaults", "run", "shell")
          unless valid_pipefail_shell?(job_shell)
            errors << "#{path}: jobs.#{job_name}.defaults.run.shell overrides shell without final -e/-o pipefail (got #{job_shell.inspect})"
          end
        end

        if local_uses_outside_github?(job["uses"])
          errors << "#{path}: jobs.#{job_name}.uses references local path #{job["uses"].inspect} outside .github/"
        end

        steps = job["steps"]
        next unless steps.is_a?(Array)

        steps.each_with_index do |step, idx|
          next unless step.is_a?(Hash)
          label = step["name"] || step["id"] || "index #{idx}"
          if local_uses_outside_github?(step["uses"])
            errors << "#{path}: jobs.#{job_name}.steps[#{label}].uses references local path #{step["uses"].inspect} outside .github/"
          end
          next unless step.key?("shell")
          step_shell = step["shell"]
          unless valid_pipefail_shell?(step_shell)
            errors << "#{path}: jobs.#{job_name}.steps[#{label}].shell overrides shell without final -e/-o pipefail (got #{step_shell.inspect})"
          end
        end
      end
    end
  end

  if is_composite
    checked_actions += 1
    steps = doc.dig("runs", "steps")
    if steps.is_a?(Array)
      steps.each_with_index do |step, idx|
        next unless step.is_a?(Hash)
        label = step["name"] || step["id"] || "index #{idx}"
        if local_uses_outside_github?(step["uses"])
          errors << "#{path}: runs.steps[#{label}].uses references local path #{step["uses"].inspect} outside .github/"
        end
        next unless step.key?("run") || step.key?("shell")
        step_shell = step["shell"]
        unless valid_pipefail_shell?(step_shell)
          errors << "#{path}: runs.steps[#{label}].shell missing or lacks final -e/-o pipefail (got #{step_shell.inspect})"
        end
      end
    end
  end

  if !is_workflow && !is_composite && doc.dig("defaults", "run")&.key?("shell")
    top_shell = doc.dig("defaults", "run", "shell")
    unless valid_pipefail_shell?(top_shell)
      errors << "#{path}: defaults.run.shell lacks final -e/-o pipefail (got #{top_shell.inspect})"
    end
  end
end

if checked_workflows == 0 && checked_actions == 0
  warn "ERROR: no workflows or composite actions found under #{dir}"
  exit 1
end

if errors.empty?
  puts "workflow-pipefail check: #{checked_workflows} workflow(s), #{checked_actions} composite action(s) compliant under #{dir}"
  exit 0
else
  errors.each { |e| warn "FAIL: #{e}" }
  exit 1
end
