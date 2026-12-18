#!/usr/bin/env ruby
require_relative 'receipt'

def usage!
  abort <<~USAGE
    usage:
      verify-receipt.rb --v2-fold generators.json [--policy policy.tsv] [--base-ledger base.json] [--out ledger.json] [--status-json status.json] [--report] [--strict]
      verify-receipt.rb --failure-status <reason> --status-json status.json [--strict]
  USAGE
end

case ARGV[0]
when '--v2-fold'
  ARGV.shift
  in_path = ARGV.shift or usage!
  policy_path = QuickProof::Policy.default_path
  base_ledger_path = nil
  out_path = nil
  status_path = nil
  report = false
  strict = false
  until ARGV.empty?
    arg = ARGV.shift
    case arg
    when '--policy'
      policy_path = ARGV.shift or usage!
    when '--base-ledger'
      base_ledger_path = ARGV.shift or usage!
    when '--out'
      out_path = ARGV.shift or usage!
    when '--status-json'
      status_path = ARGV.shift or usage!
    when '--report'
      report = true
    when '--strict'
      strict = true
    else
      usage!
    end
  end
  begin
    policy = QuickProof::Policy.load(policy_path)
    ledger = QuickProof::ReceiptV2.from_generators_json(File.read(in_path), policy: policy)
    if base_ledger_path
      base_doc = JSON.parse(File.read(base_ledger_path))
      ledger.reuse_from_base(base_doc)
    end
    doc = ledger.fold
    rendered = JSON.pretty_generate(doc) + "\n"
    if out_path
      File.write(out_path, rendered)
    elsif !report
      puts rendered
    end
    if status_path
      status_doc = QuickProof::ReceiptV2.commit_status_payload(doc, report_only: !strict)
      File.write(status_path, JSON.pretty_generate(status_doc) + "\n")
    end
    puts QuickProof::ReceiptV2.report_lines(doc).join("\n") if report
    exit 1 if strict && !doc['passed']
  rescue StandardError => e
    abort "QuickProof v2: #{e.message}"
  end
when '--failure-status'
  ARGV.shift
  reason = ARGV.shift or usage!
  status_path = nil
  strict = false
  until ARGV.empty?
    arg = ARGV.shift
    case arg
    when '--status-json'
      status_path = ARGV.shift or usage!
    when '--strict'
      strict = true
    else
      usage!
    end
  end
  usage! unless status_path
  status_doc = QuickProof::ReceiptV2.failure_status_payload(reason: reason, report_only: !strict)
  File.write(status_path, JSON.pretty_generate(status_doc) + "\n")
else
  abort 'QuickProof v2: standalone v1 receipt.json verification is retired (L19); use --v2-fold from fresh generator output and policy.tsv'
end
