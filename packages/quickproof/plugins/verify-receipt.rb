#!/usr/bin/env ruby
require_relative 'receipt'
abort 'usage: verify-receipt.rb receipt.json pipeline.json artifacts' unless ARGV.size == 3
begin
  QuickProof::Receipt.verify!(File.read(ARGV[0]), File.binread(ARGV[1]), ARGV[2])
  puts 'QuickProof receipt and artifacts match'
rescue StandardError => e
  abort "QuickProof: #{e.message}"
end
