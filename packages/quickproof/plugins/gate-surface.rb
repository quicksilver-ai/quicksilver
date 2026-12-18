#!/usr/bin/env ruby
require 'json'
require 'open3'
require_relative 'receipt_v2'

module QuickProof
  # Enforces gate-surface PR isolation (#238/#240): a PR touching any gate-surface
  # path must change nothing outside the gate surface, and every change to the
  # policy.tsv required set against base is reported explicitly.
  module GateSurface
    def self.format_path(raw_bytes)
      utf8 = raw_bytes.dup.force_encoding(Encoding::UTF_8)
      return [utf8, true] if utf8.valid_encoding?
      escaped = raw_bytes.bytes.map do |b|
        b >= 0x20 && b <= 0x7e && b != 0x5c ? b.chr(Encoding::UTF_8) : format('\\x%02X', b)
      end.join
      [escaped, false]
    end

    def self.check(changed_files, base_policy_text: nil, head_policy_text: nil)
      unless changed_files.is_a?(Array) && changed_files.all? { |f| f.is_a?(String) && !f.empty? }
        raise ArgumentError, 'changed_files must be an array of non-empty path strings'
      end

      raw_norm = changed_files.map { |f| f.b.sub(%r{\A\./}n, ''.b) }.uniq.sort
      raw_gate, raw_non_gate = raw_norm.partition { |f| ReceiptV2.gate_surface_path?(f) }
      invalid_paths = []
      gate_files = raw_gate.map do |raw|
        disp, ok_utf8 = format_path(raw)
        invalid_paths << disp unless ok_utf8
        disp
      end
      non_gate_files = raw_non_gate.map do |raw|
        disp, ok_utf8 = format_path(raw)
        invalid_paths << disp unless ok_utf8
        disp
      end
      mixed = !gate_files.empty? && !non_gate_files.empty?
      errors = []
      if mixed
        errors << "PR mixes gate-surface files (#{gate_files.join(', ')}) with non-gate-surface files (#{non_gate_files.join(', ')})"
      end
      invalid_paths.each { |p| errors << "non-UTF-8 path in diff: #{p}" }

      policy_diff = {'added' => [], 'removed' => [], 'changed' => [], 'has_changes' => false}
      if !base_policy_text.nil? && head_policy_text.nil?
        errors << 'policy.tsv was deleted'
      elsif !base_policy_text.nil? || !head_policy_text.nil?
        begin
          base_pol = base_policy_text ? Policy.parse(base_policy_text, source: 'base:policy.tsv') : nil
          head_pol = head_policy_text ? Policy.parse(head_policy_text, source: 'head:policy.tsv') : nil
          policy_diff = Policy.diff(base_pol, head_pol)
        rescue ArgumentError => e
          errors << "policy.tsv invalid: #{e.message}"
        end
      end

      classification = if mixed
                         'mixed'
                       elsif !gate_files.empty?
                         'gate-only'
                       elsif !non_gate_files.empty?
                         'non-gate-only'
                       else
                         'empty'
                       end

      {
        'ok' => errors.empty?,
        'classification' => classification,
        'mixed' => mixed,
        'gate_files' => gate_files,
        'non_gate_files' => non_gate_files,
        'policy_diff' => policy_diff,
        'errors' => errors
      }
    end

    def self.format_report(res)
      lines = [
        "gate-surface classification: #{res.fetch('classification')} (ok=#{res.fetch('ok')})",
        "gate-surface files (#{res.fetch('gate_files').size}): #{res.fetch('gate_files').empty? ? 'none' : res.fetch('gate_files').join(', ')}",
        "non-gate-surface files (#{res.fetch('non_gate_files').size}): #{res.fetch('non_gate_files').empty? ? 'none' : res.fetch('non_gate_files').join(', ')}"
      ]
      diff = res.fetch('policy_diff')
      if diff['has_changes']
        lines << 'policy.tsv changes vs base:'
        diff['added'].each do |r|
          lines << "  + #{r['unit_glob']}\t#{r['claim_kind']}\trequired=#{r['required']} (#{r['category']})"
        end
        diff['removed'].each do |r|
          tag = r['required'] ? ' [DEMOTED: removed required row]' : ''
          lines << "  - #{r['unit_glob']}\t#{r['claim_kind']}\trequired=#{r['required']} (#{r['category']})#{tag}"
        end
        diff['changed'].each do |r|
          tag = r['demoted'] ? ' [DEMOTED: yes -> no]' : ''
          from = "#{r['from']['claim_kind']}/req=#{r['from']['required']}/#{r['from']['category']}"
          to = "#{r['to']['claim_kind']}/req=#{r['to']['required']}/#{r['to']['category']}"
          lines << "  ~ #{r['unit_glob']}: #{from} -> #{to}#{tag}"
        end
      else
        lines << 'policy.tsv changes vs base: none'
      end
      res.fetch('errors').each { |e| lines << "ERROR: #{e}" }
      lines
    end

    def self.git_blob_or_nil(repo, ref, rel_path)
      _, _, st = Open3.capture3('git', '-C', repo, 'cat-file', '-e', "#{ref}:#{rel_path}")
      return nil unless st.success?
      out, err, show_st = Open3.capture3('git', '-C', repo, 'show', "#{ref}:#{rel_path}")
      raise ArgumentError, "git show #{ref}:#{rel_path} failed: #{err.strip}" unless show_st.success?
      out
    end

    def self.check_git(repo:, base:, head:, job_nonce: nil)
      head_out, head_err, head_st = Open3.capture3('git', '-C', repo, 'rev-parse', '--verify', "#{head}^{commit}")
      raise ArgumentError, "git rev-parse #{head} failed: #{head_err.strip}" unless head_st.success?
      head_oid = head_out.strip

      mb_out, mb_err, mb_st = Open3.capture3('git', '-C', repo, 'merge-base', base, head_oid)
      raise ArgumentError, "git merge-base #{base} #{head_oid} failed: #{mb_err.strip}" unless mb_st.success?
      mb = mb_out.strip

      diff_out, diff_err, diff_st = Open3.capture3('git', '-C', repo, 'diff', '-z', '--no-renames', '--name-only', mb, head_oid)
      raise ArgumentError, "git diff #{mb}..#{head_oid} failed: #{diff_err.strip}" unless diff_st.success?
      changed = diff_out.b.split("\0".b).reject(&:empty?)

      base_pol = git_blob_or_nil(repo, mb, Policy::FILE_NAME)
      head_pol = git_blob_or_nil(repo, head_oid, Policy::FILE_NAME)
      res = check(changed, base_policy_text: base_pol, head_policy_text: head_pol)
      res['base_sha'] = mb
      res['head_sha'] = head_oid
      res['job_nonce'] = job_nonce if job_nonce && !job_nonce.empty?
      res
    end
  end
end

if $PROGRAM_NAME == __FILE__
  def gs_usage!
    abort <<~USAGE
      usage:
        gate-surface.rb --base <ref> --head <ref> [--repo <dir>] [--json-out <file>]
        gate-surface.rb --files-json <file> [--base-policy <file>] [--head-policy <file>] [--json-out <file>]
    USAGE
  end

  base = nil
  head = nil
  repo = Dir.pwd
  files_json = nil
  base_policy_path = nil
  head_policy_path = nil
  json_out = nil
  job_nonce = ENV['GATE_JOB_NONCE']

  until ARGV.empty?
    arg = ARGV.shift
    case arg
    when '--base' then base = ARGV.shift or gs_usage!
    when '--head' then head = ARGV.shift or gs_usage!
    when '--repo' then repo = ARGV.shift or gs_usage!
    when '--files-json' then files_json = ARGV.shift or gs_usage!
    when '--base-policy' then base_policy_path = ARGV.shift or gs_usage!
    when '--head-policy' then head_policy_path = ARGV.shift or gs_usage!
    when '--json-out' then json_out = ARGV.shift or gs_usage!
    when '--job-nonce' then job_nonce = ARGV.shift or gs_usage!
    else gs_usage!
    end
  end

  begin
    res = if files_json
            gs_usage! if base || head
            files = JSON.parse(File.read(files_json))
            bp = base_policy_path ? File.read(base_policy_path) : nil
            hp = head_policy_path ? File.read(head_policy_path) : nil
            QuickProof::GateSurface.check(files, base_policy_text: bp, head_policy_text: hp)
          elsif base && head
            QuickProof::GateSurface.check_git(repo: repo, base: base, head: head, job_nonce: job_nonce)
          else
            gs_usage!
          end
    File.write(json_out, JSON.pretty_generate(res) + "\n") if json_out
    puts QuickProof::GateSurface.format_report(res).join("\n")
    exit 1 unless res['ok']
  rescue StandardError => e
    abort "QuickProof gate-surface: #{e.message}"
  end
end
