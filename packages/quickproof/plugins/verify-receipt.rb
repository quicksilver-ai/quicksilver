#!/usr/bin/env ruby
require_relative 'receipt'

def usage!
  abort <<~USAGE
    usage:
      verify-receipt.rb receipt.json pipeline.json artifacts
      verify-receipt.rb --v2-fold generators.json [--policy policy.tsv] [--out ledger.json] [--status-json status.json] [--report] [--strict]
  USAGE
end

if ARGV[0] == '--v2-fold'
  ARGV.shift
  in_path = ARGV.shift or usage!
  policy_path = QuickProof::Policy.default_path
  out_path = nil
  status_path = nil
  report = false
  strict = false
  until ARGV.empty?
    arg = ARGV.shift
    case arg
    when '--policy'
      policy_path = ARGV.shift or usage!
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
else
  usage! unless ARGV.size == 3
  begin
    QuickProof::Receipt.verify!(File.read(ARGV[0]), File.binread(ARGV[1]), ARGV[2])
    puts 'QuickProof receipt and artifacts match'
  rescue StandardError => e
    abort "QuickProof: #{e.message}"
  end
end
