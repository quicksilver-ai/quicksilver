#!/usr/bin/env ruby
require 'json'
require_relative 'common'
require_relative 'ast_kernels'
require_relative 'exports'
require_relative 'metallib_functions'
require_relative 'registry_entries'
require_relative 'lockfiles'

module QuickLean
  module Generators
    GENERATOR_ORDER = %w[ast_kernels exports metallib_functions registry_entries lockfiles].freeze

    def self.collect(root)
      generators = {}
      GENERATOR_ORDER.each do |name|
        generators[name] = run_one(name, root)
      end
      payload = {
        'schema' => SCHEMA,
        'generators' => generators
      }
      empty = generators.select { |_, g| g['count'].to_i <= 0 }.keys
      payload['empty_generators'] = empty
      payload['ok'] = empty.empty?
      [payload, empty]
    end

    def self.run_one(name, root)
      case name
      when 'ast_kernels' then AstKernels.extract(root)
      when 'exports' then Exports.extract(root)
      when 'metallib_functions' then MetallibFunctions.extract(root)
      when 'registry_entries' then RegistryEntries.extract(root)
      when 'lockfiles' then Lockfiles.extract(root)
      else raise ArgumentError, "unknown generator #{name}"
      end
    rescue StandardError => e
      tool = tool(name)
      {
        'tool' => tool,
        'count' => 0,
        'obligations' => [],
        'reason' => "generator failed: #{e.class}: #{e.message}"
      }
    end

    def self.write_json(path, payload)
      File.write(path, JSON.pretty_generate(payload) + "\n")
    end

    def self.cli(argv)
      require_non_empty = false
      args = []
      argv.each do |a|
        if a == '--require-non-empty'
          require_non_empty = true
        else
          args << a
        end
      end
      if args.empty? || args.size > 2
        warn 'usage: collect.rb <repo_root> [out.json] [--require-non-empty]'
        return 2
      end
      root = File.expand_path(args[0])
      out = args[1]
      unless File.directory?(root)
        payload = {
          'schema' => SCHEMA,
          'generators' => GENERATOR_ORDER.map { |n| [n, { 'tool' => tool(n), 'count' => 0, 'obligations' => [], 'reason' => "repo root missing: #{args[0]}" }] }.to_h,
          'empty_generators' => GENERATOR_ORDER,
          'ok' => false
        }
        if out
          write_json(out, payload)
        else
          puts JSON.pretty_generate(payload)
        end
        return 1
      end
      payload, empty = collect(root)
      if out
        write_json(out, payload)
      else
        puts JSON.pretty_generate(payload)
      end
      return 1 if require_non_empty && !empty.empty?
      0
    end
  end
end

if $PROGRAM_NAME == __FILE__
  exit QuickLean::Generators.cli(ARGV)
end
