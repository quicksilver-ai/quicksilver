#!/usr/bin/env ruby
require 'json'
require_relative 'common'
require_relative 'policy'
require_relative 'ast_kernels'
require_relative 'exports'
require_relative 'metallib_functions'
require_relative 'registry_entries'
require_relative 'lockfiles'
require_relative 'zig_pub_fns'

module QuickLean
  module Generators
    GENERATOR_ORDER = %w[ast_kernels exports metallib_functions registry_entries lockfiles zig_pub_fns].freeze

    def self.collect(root, library: nil, metallib_dir: nil, metallibs: nil)
      generators = {}
      ml = MetallibFunctions.extract(root, metallib_dir: metallib_dir, metallibs: metallibs)
      generators['ast_kernels'] = run_one('ast_kernels', root)
      generators['exports'] = run_one('exports', root, library: library)
      generators['metallib_functions'] = ml
      ml_names = ml['obligations'].map { |o| o['unit'] }.select { |u| u !~ /[:\/]/ }.uniq
      generators['registry_entries'] = run_one('registry_entries', root, metallib_names: (ml['metallib']['status'] == 'inspected' ? ml_names : nil))
      generators['lockfiles'] = run_one('lockfiles', root)
      generators['zig_pub_fns'] = run_one('zig_pub_fns', root)
      generators = GENERATOR_ORDER.map { |n| [n, generators[n]] }.to_h

      errors = []
      policy_summary = nil
      rows, perrors = Policy.parse(root)
      if rows
        apply_errors, uncovered = Policy.apply(rows, generators)
        errors.concat(apply_errors)
        unless uncovered.empty?
          errors << "#{uncovered.size} unit(s) not covered by policy.tsv: #{uncovered.first(10).map { |u| u['unit'] }.join(', ')}"
        end
        policy_summary = {
          'file' => Policy::FILE_NAME,
          'rows' => Policy.summary(rows),
          'uncovered' => uncovered,
          'status' => (apply_errors.empty? && uncovered.empty? ? 'covered' : 'error')
        }
      else
        errors.concat(perrors)
        policy_summary = { 'file' => Policy::FILE_NAME, 'rows' => [], 'uncovered' => [], 'status' => 'error' }
      end

      empty = generators.select { |_, g| g['count'].to_i <= 0 }.keys
      generators.each do |name, g|
        errors << "#{name}: empty (#{g['reason'] || 'no obligations'})" if g['count'].to_i <= 0
      end
      payload = {
        'schema' => SCHEMA,
        'generators' => generators,
        'policy' => policy_summary,
        'empty_generators' => empty,
        'errors' => errors
      }
      payload['ok'] = empty.empty? && errors.empty?
      [payload, empty]
    end

    def self.run_one(name, root, **opts)
      case name
      when 'ast_kernels' then AstKernels.extract(root)
      when 'exports' then Exports.extract(root, library: opts[:library])
      when 'metallib_functions' then MetallibFunctions.extract(root, metallib_dir: opts[:metallib_dir], metallibs: opts[:metallibs])
      when 'registry_entries' then RegistryEntries.extract(root, metallib_names: opts[:metallib_names])
      when 'lockfiles' then Lockfiles.extract(root)
      when 'zig_pub_fns' then ZigPubFns.extract(root)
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

    USAGE = 'usage: collect.rb <repo_root> [out.json] [--lib PATH] [--metallib-dir DIR] [--metallib PATH]'.freeze

    def self.cli(argv)
      library = nil
      metallib_dir = nil
      metallibs = []
      args = []
      i = 0
      while i < argv.size
        a = argv[i]
        case a
        when '--lib', '--lib-path', '--library', '--library-path'
          return 2 if i + 1 >= argv.size
          library = argv[i + 1]
          i += 2
        when '--metallib-dir', '--metallib-dir-path'
          return 2 if i + 1 >= argv.size
          metallib_dir = argv[i + 1]
          i += 2
        when '--metallibs'
          return 2 if i + 1 >= argv.size
          metallib_dir = argv[i + 1]
          i += 2
        when '--metallib'
          return 2 if i + 1 >= argv.size
          metallibs << argv[i + 1]
          i += 2
        when '--require-non-empty'
          warn "collect.rb: --require-non-empty was removed; non-empty is always required"
          return 2
        else
          if a.start_with?('--')
            warn USAGE
            return 2
          end
          args << a
          i += 1
        end
      end
      if args.empty? || args.size > 2
        warn USAGE
        return 2
      end
      root = File.expand_path(args[0])
      out = args[1]
      unless File.directory?(root)
        payload = {
          'schema' => SCHEMA,
          'generators' => GENERATOR_ORDER.map { |n| [n, { 'tool' => tool(n), 'count' => 0, 'obligations' => [], 'reason' => "repo root missing: #{args[0]}" }] }.to_h,
          'policy' => { 'file' => Policy::FILE_NAME, 'rows' => [], 'uncovered' => [], 'status' => 'error' },
          'empty_generators' => GENERATOR_ORDER,
          'errors' => ['repo root missing'],
          'ok' => false
        }
        if out
          write_json(out, payload)
        else
          puts JSON.pretty_generate(payload)
        end
        return 1
      end
      payload, _empty = collect(root, library: library, metallib_dir: metallib_dir, metallibs: (metallibs.empty? ? nil : metallibs))
      if out
        write_json(out, payload)
      else
        puts JSON.pretty_generate(payload)
      end
      payload['ok'] ? 0 : 1
    end
  end
end

if $PROGRAM_NAME == __FILE__
  exit QuickLean::Generators.cli(ARGV)
end
