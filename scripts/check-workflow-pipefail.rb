#!/usr/bin/env ruby
# Fail-closed pipeline checker for VL-D C04: every run: step's effective shell is
# exactly "bash -eo pipefail {0}" and every uses: is an exact allowlist entry.
# Reads only what the runner loads: real *.yml/*.yaml files in <arg>/workflows.

require "fileutils"
require "json"
require "open3"
require "set"
require "shellwords"
require "tmpdir"

REPO_ROOT = File.expand_path("..", __dir__).freeze
DEFAULT_QSYAML_BIN = File.join(REPO_ROOT, "zig-out", "bin", "qsyaml-to-json").freeze
QSYAML_SOURCES = [
  File.join(REPO_ROOT, "packages", "qsyaml", "src", "qsyaml.zig"),
  File.join(REPO_ROOT, "packages", "qsyaml", "src", "json_cli.zig"),
  File.join(REPO_ROOT, "packages", "qsyaml", "build.zig"),
].freeze

ALLOWED_SHELL = "bash -eo pipefail {0}".freeze
RUNNER_DEFAULT = "bash -e {0}".freeze
ALLOWED_REMOTE_USES = /\Aactions\/(?:checkout|upload-artifact|download-artifact|cache)@[0-9a-f]{40}\z/
ALLOWED_DEFAULTS_KEYS = ["run"].freeze
ALLOWED_RUN_KEYS = ["shell", "working-directory"].freeze
LOCAL_WORKFLOW_PREFIX = "./.github/workflows/"
FETCH_PINNED_SCRIPT = File.expand_path("ci/fetch-pinned.sh", __dir__).freeze
DEFAULT_PINS_FILE = File.expand_path("ci/pins.tsv", __dir__).freeze
# fetch-pinned.sh finds these two by their path in the repository.
METAL_TOOLCHAIN_FILES = %w[metal_toolchain.sh metal_toolchain.tsv].map { |f| File.join(REPO_ROOT, "packages", "quickgroup-common", f) }.freeze
FORBIDDEN_FETCH_ENV_VARS = %w[CURL_CA_BUNDLE].freeze

def list_pins(pins_path, errs)
  pins = Hash.new { |h, k| h[k] = [] }
  stdout, stderr, status =
    if File.expand_path(pins_path) == DEFAULT_PINS_FILE
      Open3.capture3("bash", FETCH_PINNED_SCRIPT, "--list")
    else
      Dir.mktmpdir("check-pins.") do |td|
        ci_dir = File.join(td, "scripts", "ci")
        metal_dir = File.join(td, "packages", "quickgroup-common")
        FileUtils.mkdir_p([ci_dir, metal_dir])
        FileUtils.cp(FETCH_PINNED_SCRIPT, File.join(ci_dir, "fetch-pinned.sh"))
        FileUtils.cp(METAL_TOOLCHAIN_FILES, metal_dir)
        if File.exist?(pins_path)
          FileUtils.cp(pins_path, File.join(ci_dir, "pins.tsv"))
        end
        Open3.capture3("bash", File.join(ci_dir, "fetch-pinned.sh"), "--list")
      end
    end
  unless status.success?
    msg = stderr.strip
    msg = "fetch-pinned.sh --list failed (exit #{status.exitstatus})" if msg.empty?
    msg.each_line { |l| errs << l.chomp unless l.strip.empty? }
    return {}
  end
  stdout.each_line do |line|
    name, host, kind = line.chomp.split("\t", 3)
    next if name.nil? || host.nil? || kind.nil? || name.empty? || host.empty? || kind.empty?
    pins[name] << [host, kind]
  end
  errs << "#{pins_path}: no pin rows returned by fetch-pinned.sh --list" if pins.empty?
  pins
end

def admitted_macos_runner_labels(pins)
  pins.select { |_, rows| rows.any? { |h, k| h == "Darwin-arm64" && k == "runner-label" } }.keys.sort
end

def static_job_host(runs_on, pins)
  return nil unless runs_on.is_a?(String)
  if pins.key?(runs_on)
    hosts = pins[runs_on].select { |_, k| k == "runner-label" }.map(&:first).uniq
    return hosts[0] if hosts.length == 1
  end
  return "Linux-aarch64" if runs_on.start_with?("ubuntu-") && runs_on.end_with?("-arm")
  return "Linux-x86_64" if runs_on.start_with?("ubuntu-")
  return "Darwin-arm64" if runs_on.start_with?("macos-")
  nil
end

# Enforce fail-closed lane syntax matching darkbloom-route.yml and macOS runner-label
# admission (runner-label rows in pins.tsv are scoped to macOS runners; Linux lanes
# are syntax-checked here and not subject to macOS runner-label admission).
def check_darkbloom_route_lanes(file, key_path, job, pins, errs)
  return unless job["uses"] == "#{LOCAL_WORKFLOW_PREFIX}darkbloom-route.yml"
  with_map = job["with"]
  unless with_map.is_a?(Hash)
    errs << "#{file}: #{key_path}.with: darkbloom-route.yml caller must provide a mapping with lanes"
    return
  end
  lanes = with_map["lanes"]
  unless lanes.is_a?(String) && !lanes.strip.empty?
    errs << "#{file}: #{key_path}.with.lanes: must be a non-empty string"
    return
  end
  if lanes.include?("${{")
    errs << "#{file}: #{key_path}.with.lanes: expressions (${{ ... }}) are forbidden in darkbloom-route lanes"
    return
  end
  admitted = admitted_macos_runner_labels(pins)
  seen_lanes = {}
  lane_count = 0
  lanes.each_line.with_index(1) do |raw_line, line_no|
    line = raw_line.strip
    next if line.empty?
    parts = line.split(/[ \t]+/)
    if parts.length < 3 || parts.length > 6
      errs << "#{file}: #{key_path}.with.lanes[line #{line_no}]: expected 3 to 6 fields (got #{parts.length}: #{line.inspect})"
      next
    end
    lane, profile, fallback, count, placement, shape = parts
    unless lane.match?(/\A[a-z0-9][a-z0-9-]{0,62}\z/)
      errs << "#{file}: #{key_path}.with.lanes[line #{line_no}]: invalid lane name #{lane.inspect}"
      next
    end
    if seen_lanes[lane]
      errs << "#{file}: #{key_path}.with.lanes[#{lane}]: duplicate lane name"
      next
    end
    seen_lanes[lane] = true
    lane_count += 1
    if lane_count > 32
      errs << "#{file}: #{key_path}.with.lanes[#{lane}]: more than 32 lanes configured"
      next
    end
    unless profile == "macos_arm64" || profile == "linux_arm64"
      errs << "#{file}: #{key_path}.with.lanes[#{lane}]: unknown profile #{profile.inspect} (expected macos_arm64 or linux_arm64)"
      next
    end
    unless fallback.match?(/\A[A-Za-z0-9._-]+\z/)
      errs << "#{file}: #{key_path}.with.lanes[#{lane}]: invalid fallback label #{fallback.inspect}"
      next
    end
    if count && !count.match?(/\A([0-9]|1[0-6])\z/)
      errs << "#{file}: #{key_path}.with.lanes[#{lane}]: invalid count #{count.inspect} (expected 0 to 16)"
      next
    end
    if placement && !(placement == "balanced" || placement == "cheapest")
      errs << "#{file}: #{key_path}.with.lanes[#{lane}]: invalid placement #{placement.inspect} (expected balanced or cheapest)"
      next
    end
    if shape
      m = shape.match(/\A([1-9][0-9]{0,2})x([1-9][0-9]{0,3})\z/)
      unless m && m[1].to_i <= 256 && m[2].to_i <= 1024
        errs << "#{file}: #{key_path}.with.lanes[#{lane}]: invalid shape #{shape.inspect}"
        next
      end
    end
    if profile == "macos_arm64" && !admitted.include?(fallback)
      errs << "#{file}: #{key_path}.with.lanes[#{lane}]: fallback label #{fallback.inspect} is not an admitted macOS runner-label in scripts/ci/pins.tsv (admitted: #{admitted.join(', ')})"
    end
  end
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

CACHE_ACTION_RE = /\Aactions\/cache(?:\/(?:restore|save))?@/
ALLOWED_STATIC_CACHE_PATHS = %w[].freeze
ALLOWED_QUICKTOK_HF_RE = /\A\$\{\{\s*runner\.temp\s*\}\}\/hf-cache\z/
STEP_OUTPUT_RE = /\A\$\{\{\s*steps\.([A-Za-z0-9_-]+)\.outputs\.([A-Za-z0-9_-]+)\s*\}\}\z/
FETCH_PINNED_CACHE_DIR_CMD_RE = /\A(?:bash\s+)?(?:"\$GITHUB_WORKSPACE\/"|\$GITHUB_WORKSPACE\/)?scripts\/ci\/fetch-pinned\.sh(?:\s+--host\s+\S+)?\s+--cache-dir\s+[A-Za-z0-9_.-]+\z/
SHELL_VAR_ASSIGN_RE = /\A([A-Za-z_][A-Za-z0-9_]*)=(.*)\z/
GITHUB_OUTPUT_ECHO_RE = /\Aecho\s+"([A-Za-z0-9_-]+)=(.+)"\s+>>\s+"\$GITHUB_OUTPUT"\z/

# Collects step outputs ("<step_id>.<output_name>") proven to be assigned directly
# from `scripts/ci/fetch-pinned.sh --cache-dir <name>` without subsequent reassignment.
def collect_pinned_cache_dir_outputs(step, pinned_outputs)
  return if step["continue-on-error"]
  step_id = step["id"]
  run_str = step["run"]
  return unless step_id.is_a?(String) && !step_id.empty? && run_str.is_a?(String)
  cache_dir_vars = Set.new
  run_str.each_line do |raw_line|
    line = raw_line.strip
    next if line.empty? || line.start_with?("#")
    if (m = GITHUB_OUTPUT_ECHO_RE.match(line))
      out_name = m[1]
      rhs = m[2].strip
      key = "#{step_id}.#{out_name}"
      if (vm = /\A\$\{([A-Za-z_][A-Za-z0-9_]*)\}\z|\A\$([A-Za-z_][A-Za-z0-9_]*)\z/.match(rhs))
        var_name = vm[1] || vm[2]
        if cache_dir_vars.include?(var_name)
          pinned_outputs.add(key)
        else
          pinned_outputs.delete(key)
        end
      elsif (cm = /\A\$\((.+)\)\z/.match(rhs)) && FETCH_PINNED_CACHE_DIR_CMD_RE.match?(cm[1].strip)
        pinned_outputs.add(key)
      else
        pinned_outputs.delete(key)
      end
    elsif (am = SHELL_VAR_ASSIGN_RE.match(line))
      var_name = am[1]
      rhs = am[2].strip
      rhs = rhs[1..-2] if rhs.length >= 2 && rhs.start_with?('"') && rhs.end_with?('"')
      if (cm = /\A\$\((.+)\)\z/.match(rhs)) && FETCH_PINNED_CACHE_DIR_CMD_RE.match?(cm[1].strip)
        cache_dir_vars.add(var_name)
      else
        cache_dir_vars.delete(var_name)
      end
    end
  end
end

# Enforces the #624 / #973 rule deny-by-default: every actions/cache path entry must be
# either (a) a step output proven to come from `fetch-pinned.sh --cache-dir`, or (b) the
# explicit quicktok HF cache path. Every Zig cache path (`.zig-cache`, `o/`,
# `~/.cache/zig`, `~/.cache/zig/p`), glob, broad root, or unbacked step output is refused.
def check_cache_paths(file, key_path, step, pinned_outputs, errs)
  uses = step["uses"]
  return unless uses.is_a?(String) && CACHE_ACTION_RE.match?(uses)
  with_map = step["with"]
  path_val = with_map.is_a?(Hash) ? with_map["path"] : nil
  unless path_val.is_a?(String) && !path_val.strip.empty?
    errs << "#{file}: #{key_path}.with.path: must be a non-empty string for actions/cache"
    return
  end
  entries = path_val.lines.map(&:strip).reject(&:empty?)
  if entries.empty?
    errs << "#{file}: #{key_path}.with.path: must list at least one cache path"
    return
  end
  entries.each do |raw|
    if raw.start_with?("!") || raw.match?(/[*?\[\]]/) || raw.include?("..")
      errs << "#{file}: #{key_path}.with.path: cache path is not allowlisted (#{raw.inspect})"
      next
    end
    norm = raw.tr("\\", "/").sub(%r{/+\z}, "")
    allowed =
      if (sm = STEP_OUTPUT_RE.match(norm))
        pinned_outputs.include?("#{sm[1]}.#{sm[2]}")
      else
        ALLOWED_STATIC_CACHE_PATHS.include?(norm) ||
          ALLOWED_QUICKTOK_HF_RE.match?(norm)
      end
    unless allowed
      errs << "#{file}: #{key_path}.with.path: cache path is not allowlisted (#{raw.inspect}); only fetch-pinned --cache-dir outputs or explicitly allowlisted paths are permitted"
    end
  end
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

def check_pin_ref(file, key_path, pin_arg, job_host, pins, errs, required_kind: nil)
  if pin_arg.include?("$")
    errs << "#{file}: #{key_path}.run: fetch-pinned.sh pin name must be a literal pin from scripts/ci/pins.tsv (got #{pin_arg.inspect})"
    return
  end
  unless pins.key?(pin_arg)
    errs << "#{file}: #{key_path}.run: fetch-pinned.sh pin name #{pin_arg.inspect} is not in scripts/ci/pins.tsv"
    return
  end
  rows = pins[pin_arg]
  hosts = rows.map(&:first)
  if job_host && !(hosts.include?(job_host) || hosts.include?("any"))
    errs << "#{file}: #{key_path}.run: fetch-pinned.sh pin #{pin_arg.inspect} has no pins.tsv entry for host #{job_host.inspect} (available: #{hosts.join(', ')})"
    return
  end
  matching = if job_host
               rows.select { |h, _| h == job_host || h == "any" }
             else
               rows
             end
  if required_kind
    allowed_kinds = required_kind.is_a?(Array) ? required_kind : [required_kind]
    if matching.none? { |_, k| allowed_kinds.include?(k) }
      kinds = matching.map(&:last).uniq.join(", ")
      expected_str = allowed_kinds.map(&:inspect).join(" or ")
      errs << "#{file}: #{key_path}.run: fetch-pinned.sh pin #{pin_arg.inspect} has kind #{kinds.inspect}, expected #{expected_str}"
    end
  end
end

def check_fetch_pinned_calls(file, key_path, run_script, job_host, pins, errs)
  return unless run_script.is_a?(String)
  return unless run_script.include?("fetch-pinned.sh")

  run_script.gsub(/\\\r?\n/, " ").each_line do |raw_line|
    line = raw_line.strip
    next if line.empty? || line.start_with?("#")
    next unless line.include?("fetch-pinned.sh")

    line.split(/(?:&&|\|\||[;|`]|\$\(|\()/).each do |raw_seg|
      seg = raw_seg.strip.sub(/\A[{}()]+\s*/, "").sub(/\s*[{}()]+\z/, "").strip
      next unless seg.include?("fetch-pinned.sh")
      tokens = begin
        Shellwords.shellsplit(seg)
      rescue ArgumentError
        seg.scan(/"[^"]*"|'[^']*'|\S+/).map { |t| t.sub(/\A(["'])(.*)\1\z/, '\2') }
      end
      script_idx = tokens.index { |t| t.end_with?("scripts/ci/fetch-pinned.sh") }
      next unless script_idx

      fetch_args = tokens[(script_idx + 1)..] || []
      if fetch_args.empty? || fetch_args.any?(&:empty?)
        errs << "#{file}: #{key_path}.run: fetch-pinned.sh requires [--host <host>] [--offline] <name> [out], --sha256 <name>, --cache-dir <name>, or --verify <name> (got #{fetch_args.inspect})"
        next
      elsif fetch_args.any? { |a| a.include?("://") }
        errs << "#{file}: #{key_path}.run: fetch-pinned.sh must use a pin name from scripts/ci/pins.tsv, not an inline URL (got #{fetch_args.inspect})"
        next
      elsif fetch_args.any? { |a| a.match?(/\A[0-9a-fA-F]{64}\z/) }
        errs << "#{file}: #{key_path}.run: fetch-pinned.sh must use a pin name from scripts/ci/pins.tsv, not an inline SHA256 (got #{fetch_args.inspect})"
        next
      end

      mode = :fetch
      offline = false
      host_override = nil
      idx = 0
      parse_err = false
      while idx < fetch_args.length
        arg = fetch_args[idx]
        if arg == "--sha256" || arg == "--cache-dir" || arg == "--verify"
          if mode != :fetch
            errs << "#{file}: #{key_path}.run: fetch-pinned.sh cannot combine multiple mode flags (got #{fetch_args.inspect})"
            parse_err = true
            break
          end
          mode = arg.delete_prefix("--").to_sym
          idx += 1
        elsif arg == "--offline"
          if offline
            errs << "#{file}: #{key_path}.run: fetch-pinned.sh duplicate --offline flag (got #{fetch_args.inspect})"
            parse_err = true
            break
          end
          offline = true
          idx += 1
        elsif arg == "--host"
          if host_override
            errs << "#{file}: #{key_path}.run: fetch-pinned.sh duplicate --host flag (got #{fetch_args.inspect})"
            parse_err = true
            break
          end
          if idx + 1 >= fetch_args.length
            errs << "#{file}: #{key_path}.run: fetch-pinned.sh --host requires a host value (got #{fetch_args.inspect})"
            parse_err = true
            break
          end
          host_override = fetch_args[idx + 1]
          unless host_override.match?(/\A[A-Za-z0-9][A-Za-z0-9._-]*\z/) && host_override != "any"
            errs << "#{file}: #{key_path}.run: fetch-pinned.sh invalid --host #{host_override.inspect}"
            parse_err = true
            break
          end
          idx += 2
        elsif arg == "--"
          idx += 1
          break
        elsif arg.start_with?("-")
          errs << "#{file}: #{key_path}.run: fetch-pinned.sh unknown option #{arg.inspect}"
          parse_err = true
          break
        else
          break
        end
      end
      next if parse_err

      if host_override && mode == :verify
        errs << "#{file}: #{key_path}.run: fetch-pinned.sh --host is only supported for archive operations (got #{fetch_args.inspect})"
        next
      end
      if offline && mode != :fetch
        errs << "#{file}: #{key_path}.run: fetch-pinned.sh --offline cannot be combined with --#{mode} (got #{fetch_args.inspect})"
        next
      end

      pos = fetch_args[idx..] || []
      effective_host = host_override || job_host
      case mode
      when :sha256, :"cache-dir"
        if pos.length != 1
          errs << "#{file}: #{key_path}.run: fetch-pinned.sh --#{mode} requires exactly <name> (got #{fetch_args.inspect})"
        else
          check_pin_ref(file, key_path, pos[0], effective_host, pins, errs, required_kind: "archive")
        end
      when :verify
        if pos.length != 1
          errs << "#{file}: #{key_path}.run: fetch-pinned.sh --verify requires exactly <name> (got #{fetch_args.inspect})"
        else
          check_pin_ref(file, key_path, pos[0], effective_host, pins, errs, required_kind: ["xcode-metal-toolchain", "llvm-aot-toolchain"])
        end
      when :fetch
        if pos.empty? || pos.length > 2
          errs << "#{file}: #{key_path}.run: fetch-pinned.sh takes only <name> [out] (got #{fetch_args.inspect})"
        else
          check_pin_ref(file, key_path, pos[0], effective_host, pins, errs, required_kind: "archive")
        end
      end
    end
  end
end

def check_apt_version_pins(file, key_path, run_script, errs)
  return unless run_script.is_a?(String)
  return unless run_script.match?(/\bapt(?:-get)?\b/)

  run_script.gsub(/\\\r?\n/, " ").each_line do |raw_line|
    line = raw_line.strip
    next if line.empty? || line.start_with?("#")
    next unless line.match?(/\bapt(?:-get)?\b/)

    line.split(/(?:&&|\|\||;)/).each do |raw_seg|
      seg = raw_seg.strip
      next unless seg.match?(/\bapt(?:-get)?\b.*\binstall\b/)

      begin
        tokens = Shellwords.split(seg)
      rescue ArgumentError
        tokens = seg.split
      end
      install_idx = tokens.index("install")
      next unless install_idx

      skip_next = false
      tokens[(install_idx + 1)..].each do |tok|
        if skip_next
          skip_next = false
          next
        end
        if tok == "-o" || tok == "--option" || tok == "-t" || tok == "--target-release"
          skip_next = true
          next
        end
        next if tok.start_with?("-")
        if tok.include?("=")
          errs << "#{file}: #{key_path}.run: exact apt version pin #{tok.inspect} is forbidden; verify tool properties through scripts/ci/pins.tsv and fetch-pinned.sh --verify (#719)"
        end
      end
    end
  end
end

# Workflows that intentionally keep specific paths on push-to-main only (never PR).
# Shrink-only: every listed path must be present in on.push.paths and absent from on.pull_request.paths.
ALLOWED_PUSH_ONLY_PATHS = {
  # #941 (2026-12-20 CI ruling): quicktok.yml routes macOS runners, so root build files
  # stay on push-to-main only rather than running macOS quicktok jobs on every build.zig PR.
  "quicktok.yml" => ["build.zig", "build.zig.zon"].freeze,
}.freeze

def parse_trigger_path_list(file, key_path, raw, errs)
  unless raw.is_a?(Array) && !raw.empty?
    errs << "#{file}: #{key_path}: must be a non-empty list of path patterns"
    return nil
  end
  seen = Set.new
  raw.each_with_index do |item, idx|
    unless item.is_a?(String) && !item.strip.empty?
      errs << "#{file}: #{key_path}[#{idx}]: path pattern must be a non-empty string"
      return nil
    end
    unless seen.add?(item)
      errs << "#{file}: #{key_path}: duplicate path pattern #{item.inspect}"
      return nil
    end
  end
  seen
end

# Ensures any workflow declaring both `on.pull_request` and `on.push` keeps its path filters
# in lockstep so PR CI cannot silently skip inputs that push-to-main compiles/tests (#1178).
def check_trigger_path_parity(file, doc, errs)
  on_map = doc["on"]
  return unless on_map.is_a?(Hash)
  return unless on_map.key?("pull_request") && on_map.key?("push")

  pr_cfg = on_map["pull_request"]
  push_cfg = on_map["push"]
  pr_has_paths = pr_cfg.is_a?(Hash) && pr_cfg.key?("paths")
  push_has_paths = push_cfg.is_a?(Hash) && push_cfg.key?("paths")
  pr_has_ignore = pr_cfg.is_a?(Hash) && pr_cfg.key?("paths-ignore")
  push_has_ignore = push_cfg.is_a?(Hash) && push_cfg.key?("paths-ignore")

  if pr_has_ignore != push_has_ignore
    errs << "#{file}: on.pull_request.paths-ignore and on.push.paths-ignore must both be present or both omitted"
  elsif pr_has_ignore && push_has_ignore
    pr_ig = parse_trigger_path_list(file, "on.pull_request.paths-ignore", pr_cfg["paths-ignore"], errs)
    push_ig = parse_trigger_path_list(file, "on.push.paths-ignore", push_cfg["paths-ignore"], errs)
    if pr_ig && push_ig && pr_ig != push_ig
      errs << "#{file}: on.pull_request.paths-ignore differs from on.push.paths-ignore (pr-only=#{(pr_ig - push_ig).to_a.sort.inspect}, push-only=#{(push_ig - pr_ig).to_a.sort.inspect})"
    end
  end

  if pr_has_paths != push_has_paths
    errs << "#{file}: on.pull_request.paths and on.push.paths must both be present or both omitted"
    return
  end
  return unless pr_has_paths && push_has_paths

  pr_set = parse_trigger_path_list(file, "on.pull_request.paths", pr_cfg["paths"], errs)
  push_set = parse_trigger_path_list(file, "on.push.paths", push_cfg["paths"], errs)
  return unless pr_set && push_set

  pr_only = (pr_set - push_set).to_a.sort
  unless pr_only.empty?
    errs << "#{file}: on.pull_request.paths contains pattern(s) missing from on.push.paths: #{pr_only.inspect}"
  end

  push_only = (push_set - pr_set).to_a.sort
  allowed = (ALLOWED_PUSH_ONLY_PATHS[File.basename(file)] || []).sort
  unexpected = push_only - allowed
  unless unexpected.empty?
    errs << "#{file}: on.pull_request.paths omits pattern(s) present in on.push.paths: #{unexpected.inspect}"
  end
  stale = allowed - push_only
  unless stale.empty?
    errs << "#{file}: ALLOWED_PUSH_ONLY_PATHS entry for #{File.basename(file)} is stale (not push-only): #{stale.inspect}"
  end
end

def check_workflow(file, doc, names, pins, errs)
  unless doc.is_a?(Hash)
    errs << "#{file}: root: must be a mapping"
    return
  end
  expression_key_errors(file, doc, "", errs)
  check_env_map(file, "root", doc["env"], errs) if doc.key?("env")
  check_trigger_path_parity(file, doc, errs)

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
    job_host = static_job_host(job["runs-on"], pins)
    if job.key?("uses")
      check_uses(file, jp, job["uses"], :job, names, errs)
      check_darkbloom_route_lanes(file, jp, job, pins, errs)
    end
    if job.key?("steps")
      steps = job["steps"]
      unless steps.is_a?(Array)
        errs << "#{file}: #{jp}.steps: must be a list"
        next
      end
      pinned_cache_dir_outputs = Set.new
      steps.each_with_index do |step, idx|
        unless step.is_a?(Hash)
          errs << "#{file}: #{jp}.steps[#{idx}]: must be a mapping"
          next
        end
        label = step["name"] || step["id"] || "index #{idx}"
        sp = "#{jp}.steps[#{label}]"
        check_env_map(file, sp, step["env"], errs) if step.key?("env")
        check_uses(file, sp, step["uses"], :step, names, errs) if step.key?("uses")
        check_cache_paths(file, sp, step, pinned_cache_dir_outputs, errs) if step.key?("uses")
        if step.key?("run")
          check_step_shell(file, sp, step, job_run, wf_run, jp, errs)
          check_fetch_pinned_calls(file, sp, step["run"], job_host, pins, errs)
          check_apt_version_pins(file, sp, step["run"], errs)
          collect_pinned_cache_dir_outputs(step, pinned_cache_dir_outputs)
        elsif step.key?("shell")
          errs << "#{file}: #{sp}.shell: shell on a step without run"
        end
      end
    elsif !job.key?("uses")
      errs << "#{file}: #{jp}.steps: missing steps list"
    end
  end
end

def resolve_qsyaml_bin(explicit_bin)
  if explicit_bin
    unless File.file?(explicit_bin) && File.executable?(explicit_bin)
      warn "FAIL: qsyaml-to-json binary missing or not executable: #{explicit_bin}"
      exit 1
    end
    return explicit_bin
  end

  fresh = File.file?(DEFAULT_QSYAML_BIN) && File.executable?(DEFAULT_QSYAML_BIN)
  if fresh
    bin_mtime = File.mtime(DEFAULT_QSYAML_BIN)
    fresh = QSYAML_SOURCES.all? { |src| !File.exist?(src) || bin_mtime >= File.mtime(src) }
  end
  return DEFAULT_QSYAML_BIN if fresh

  _out, err, status = Open3.capture3("zig", "build", "qsyaml-to-json", "-Dprecompile-metal=false", chdir: REPO_ROOT)
  unless status.success? && File.file?(DEFAULT_QSYAML_BIN) && File.executable?(DEFAULT_QSYAML_BIN)
    detail = err.strip
    detail = "zig build qsyaml-to-json exited #{status.exitstatus}" if detail.empty?
    warn "FAIL: cannot build qsyaml-to-json: #{detail}"
    exit 1
  end
  DEFAULT_QSYAML_BIN
end

def load_workflow_with_qsyaml(qsyaml_bin, path, text, errs)
  stdout, stderr, status = Open3.capture3(qsyaml_bin, stdin_data: text)
  unless status.success?
    msg = stderr.strip
    msg = "qsyaml-to-json exited #{status.exitstatus}" if msg.empty?
    errs << "#{path}: #{msg}"
    return [false, nil]
  end
  [true, JSON.parse(stdout)]
rescue JSON::ParserError => e
  errs << "#{path}: invalid JSON from qsyaml-to-json: #{e.message}"
  [false, nil]
end

explicit_qsyaml_bin = nil
positional = []
i = 0
while i < ARGV.length
  arg = ARGV[i]
  if arg == "--qsyaml-bin"
    if i + 1 >= ARGV.length
      warn "FAIL: --qsyaml-bin requires a path argument"
      exit 1
    end
    explicit_qsyaml_bin = ARGV[i + 1]
    i += 2
  elsif arg.start_with?("--qsyaml-bin=")
    explicit_qsyaml_bin = arg.delete_prefix("--qsyaml-bin=")
    i += 1
  else
    positional << arg
    i += 1
  end
end

dir = positional[0] || ".github"
pins_path = positional[1] || DEFAULT_PINS_FILE
names, entry_errs = entries(dir)
if names.empty? && entry_errs.empty?
  warn "ERROR: no workflow files found under #{File.join(dir, 'workflows')}"
  exit 1
end

qsyaml_bin = resolve_qsyaml_bin(explicit_qsyaml_bin)
errors = entry_errs.dup
pins = list_pins(pins_path, errors)
names.each do |name|
  path = File.join(dir, "workflows", name)
  begin
    text = File.read(path)
  rescue SystemCallError, IOError => e
    errors << "#{path}: cannot read workflow: #{e.message}"
    next
  end
  ok, doc = load_workflow_with_qsyaml(qsyaml_bin, path, text, errors)
  next unless ok
  check_workflow(path, doc, names, pins, errors)
end

if errors.empty?
  puts "workflow-pipefail check: #{names.length} workflow(s) compliant under #{dir}"
  exit 0
else
  errors.each { |e| warn "FAIL: #{e}" }
  exit 1
end
