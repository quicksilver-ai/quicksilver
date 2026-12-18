#!/usr/bin/env ruby
require 'json'
require 'open3'
require_relative 'receipt_v2'

module QuickProof
  # Sole owner of posting GitHub commit statuses for the verdict workflow (#240).
  # Invariant: context `verdict` is written ONLY by a pull_request run where
  # gate-surface.rb ran in the same job on the exact target SHA. Every other
  # trigger (workflow_dispatch, push, non-PR workflow_run) writes only
  # `verdict/report` and can never overwrite a PR's `verdict` status.
  module VerdictStatus
    VERDICT_CONTEXT = 'verdict'.freeze
    REPORT_CONTEXT = 'verdict/report'.freeze
    HEX40 = /\A[0-9a-f]{40}\z/.freeze

    def self.pr_trigger?(event_name:, workflow_run_event: nil)
      return true if event_name == 'pull_request_target'
      return true if event_name == 'workflow_run' && workflow_run_event == 'pull_request'
      false
    end

    def self.build_post(event_name:, workflow_run_event:, target_sha:, status_doc:,
                        gate_surface_doc: nil, expected_nonce: nil, requested_context: nil)
      raise ArgumentError, "invalid target_sha #{target_sha.inspect}" unless target_sha.is_a?(String) && HEX40.match?(target_sha)
      raise ArgumentError, 'status_doc must be an object' unless status_doc.is_a?(Hash)
      state = status_doc['state']
      desc = status_doc['description'].to_s
      raise ArgumentError, "invalid status state #{state.inspect}" unless %w[success failure error pending].include?(state)

      is_pr = pr_trigger?(event_name: event_name, workflow_run_event: workflow_run_event)

      if !is_pr
        if requested_context == VERDICT_CONTEXT
          raise ArgumentError, "refusing to post #{VERDICT_CONTEXT} context for non-PR trigger #{event_name}/#{workflow_run_event}"
        end
        return {
          'target_sha' => target_sha,
          'context' => REPORT_CONTEXT,
          'state' => state,
          'description' => desc[0, 140]
        }
      end

      unless gate_surface_doc.is_a?(Hash)
        raise ArgumentError, 'refusing to post verdict context: gate-surface check did not run in this job'
      end
      unless expected_nonce.is_a?(String) && !expected_nonce.empty? && gate_surface_doc['job_nonce'] == expected_nonce
        raise ArgumentError, 'refusing to post verdict context: gate-surface job_nonce mismatch (must run in same job)'
      end
      unless gate_surface_doc['head_sha'] == target_sha
        raise ArgumentError, "refusing to post verdict context: gate-surface head_sha #{gate_surface_doc['head_sha'].inspect} != target_sha #{target_sha}"
      end

      if gate_surface_doc['ok'] != true
        reason = Array(gate_surface_doc['errors']).first.to_s
        reason = 'mixed gate-surface PR' if reason.empty?
        forced = ReceiptV2.failure_status_payload(reason: "gate-surface violation: #{reason}", report_only: true)
        state = forced['state']
        desc = forced['description']
      end

      {
        'target_sha' => target_sha,
        'context' => VERDICT_CONTEXT,
        'state' => state,
        'description' => desc[0, 140]
      }
    end
  end
end

if $PROGRAM_NAME == __FILE__
  def pvs_usage!
    abort <<~USAGE
      usage:
        post-verdict-status.rb --event <name> [--workflow-run-event <name>] --target-sha <40hex>
          --status-json <file> [--gate-surface-json <file>] [--job-nonce <token>]
          [--context <ctx>] [--repo <owner/repo>] [--run-url <url>] [--dry-run-store <file>]
    USAGE
  end

  event_name = nil
  wf_run_event = nil
  target_sha = nil
  status_json = nil
  gate_json = nil
  job_nonce = ENV['GATE_JOB_NONCE']
  requested_context = nil
  repo = ENV['GITHUB_REPOSITORY']
  run_url = ENV['RUN_URL']
  dry_run_store = nil

  until ARGV.empty?
    arg = ARGV.shift
    case arg
    when '--event' then event_name = ARGV.shift or pvs_usage!
    when '--workflow-run-event' then wf_run_event = ARGV.shift or pvs_usage!
    when '--target-sha' then target_sha = ARGV.shift or pvs_usage!
    when '--status-json' then status_json = ARGV.shift or pvs_usage!
    when '--gate-surface-json' then gate_json = ARGV.shift or pvs_usage!
    when '--job-nonce' then job_nonce = ARGV.shift or pvs_usage!
    when '--context' then requested_context = ARGV.shift or pvs_usage!
    when '--repo' then repo = ARGV.shift or pvs_usage!
    when '--run-url' then run_url = ARGV.shift or pvs_usage!
    when '--dry-run-store' then dry_run_store = ARGV.shift or pvs_usage!
    else pvs_usage!
    end
  end

  pvs_usage! unless event_name && target_sha && status_json

  begin
    status_doc = JSON.parse(File.read(status_json))
    gate_doc = (gate_json && File.file?(gate_json)) ? JSON.parse(File.read(gate_json)) : nil
    payload = QuickProof::VerdictStatus.build_post(
      event_name: event_name,
      workflow_run_event: wf_run_event,
      target_sha: target_sha,
      status_doc: status_doc,
      gate_surface_doc: gate_doc,
      expected_nonce: job_nonce,
      requested_context: requested_context
    )

    if dry_run_store
      store = File.file?(dry_run_store) ? JSON.parse(File.read(dry_run_store)) : {}
      store[payload['target_sha']] ||= {}
      store[payload['target_sha']][payload['context']] = {
        'state' => payload['state'],
        'description' => payload['description']
      }
      File.write(dry_run_store, JSON.pretty_generate(store) + "\n")
    else
      raise ArgumentError, 'GITHUB_REPOSITORY/--repo is required' unless repo && !repo.empty?
      cmd = [
        'gh', 'api', "repos/#{repo}/statuses/#{payload['target_sha']}",
        '-f', "state=#{payload['state']}",
        '-f', "context=#{payload['context']}",
        '-f', "description=#{payload['description']}"
      ]
      cmd += ['-f', "target_url=#{run_url}"] if run_url && !run_url.empty?
      _, err, st = Open3.capture3(*cmd)
      raise "gh api statuses failed: #{err.strip}" unless st.success?
    end
    puts "Posted commit status context=#{payload['context']} state=#{payload['state']} on #{payload['target_sha']}: #{payload['description']}"
  rescue StandardError => e
    abort "QuickProof post-verdict-status: #{e.message}"
  end
end
