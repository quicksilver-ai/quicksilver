#!/usr/bin/env ruby
# frozen_string_literal: true

# Regression tests (P4) for packages/qsyaml/oracle.rb:
# - P4a: reference drift on a known-answer case exits 2 with "reference drift" and image info
# - P4b: newer libyaml version (0.2.7) with honest Psych passes known answers and exits 0
# - P4c: missing Psych still fails closed with exit 2
# - P4d: parse-event drift on a known-answer case exits 2 with "reference drift"

require 'open3'
require 'rbconfig'
require 'tmpdir'

RUBY_BIN = RbConfig.ruby
ORACLE_RB = ARGV[0] || File.expand_path('oracle.rb', __dir__)

$pass_count = 0
$fail_count = 0

def run_with_preload(dir, hook_src, env = {})
  hook = File.join(dir, 'hook.rb')
  File.write(hook, hook_src)
  Open3.capture3(env, RUBY_BIN, '-r', hook, ORACLE_RB, stdin_data: '')
end

def check(name, cond, detail)
  if cond
    puts "PASS #{name}"
    $pass_count += 1
  else
    warn "FAIL #{name}: #{detail}"
    $fail_count += 1
  end
end

Dir.mktmpdir('qsyaml-oracle-test.') do |tmp|
  # P4a: ScalarScanner drift (even under previously-pinned 0.2.5) must exit 2 with "reference drift" + image info.
  d_a = File.join(tmp, 'p4a')
  Dir.mkdir(d_a)
  _out_a, err_a, st_a = run_with_preload(
    d_a,
    <<~'RUBY',
      require 'psych'
      Psych.send(:remove_const, :LIBYAML_VERSION) if Psych.const_defined?(:LIBYAML_VERSION)
      Psych.const_set(:LIBYAML_VERSION, '0.2.5')
      class Psych::ScalarScanner
        alias_method :orig_tokenize_p4a, :tokenize
        def tokenize(string)
          return 'drifted' if string == 'true'
          orig_tokenize_p4a(string)
        end
      end
    RUBY
    { 'ImageOS' => 'xcode-27-arm64', 'ImageVersion' => '20261216.0451.1' }
  )
  check(
    'P4a ScalarScanner drift exits 2 with reference drift and runner image info',
    st_a.exitstatus == 2 &&
      err_a.include?('reference drift') &&
      err_a.include?('booleans_and_ints') &&
      err_a.include?('xcode-27-arm64/20261216.0451.1'),
    "rc=#{st_a.exitstatus} stderr=#{err_a.inspect}"
  )

  # P4b: unpinned libyaml 0.2.7 with honest Psych must pass known answers and exit 0.
  d_b = File.join(tmp, 'p4b')
  Dir.mkdir(d_b)
  _out_b, err_b, st_b = run_with_preload(
    d_b,
    <<~'RUBY'
      require 'psych'
      Psych.send(:remove_const, :LIBYAML_VERSION) if Psych.const_defined?(:LIBYAML_VERSION)
      Psych.const_set(:LIBYAML_VERSION, '0.2.7')
    RUBY
  )
  check(
    'P4b libyaml 0.2.7 with honest Psych passes known answers (exit 0)',
    st_b.exitstatus == 0 &&
      err_b.include?('libyaml=0.2.7') &&
      !err_b.include?('unpinned'),
    "rc=#{st_b.exitstatus} stderr=#{err_b.inspect}"
  )

  # P4c: missing Psych fails closed (exit 2).
  d_c = File.join(tmp, 'p4c')
  Dir.mkdir(d_c)
  File.write(File.join(d_c, 'psych.rb'), "raise LoadError, 'simulated missing psych'\n")
  _out_c, err_c, st_c = Open3.capture3(RUBY_BIN, '-I', d_c, ORACLE_RB, stdin_data: '')
  check(
    'P4c missing Psych fails closed with exit 2',
    st_c.exitstatus == 2 && err_c.include?('Psych is required'),
    "rc=#{st_c.exitstatus} stderr=#{err_c.inspect}"
  )

  # P4d: parse-event drift (wrong block scalar content) exits 2 with "reference drift".
  d_d = File.join(tmp, 'p4d')
  Dir.mkdir(d_d)
  _out_d, err_d, st_d = run_with_preload(
    d_d,
    <<~'RUBY'
      require 'psych'
      module Psych
        class << self
          alias_method :orig_parse_stream_p4d, :parse_stream
          def parse_stream(yaml, *args)
            str = yaml.respond_to?(:read) ? yaml.read : yaml.to_s
            str = str.sub('line1', 'corrupted') if str.include?('fold:')
            orig_parse_stream_p4d(StringIO.new(str), *args)
          end
        end
      end
    RUBY
  )
  check(
    'P4d parse-event drift exits 2 with reference drift',
    st_d.exitstatus == 2 &&
      err_d.include?('reference drift') &&
      err_d.include?('block_literal_and_folded'),
    "rc=#{st_d.exitstatus} stderr=#{err_d.inspect}"
  )
end

puts "qsyaml oracle self-tests: #{$pass_count} passed, #{$fail_count} failed"
exit($fail_count == 0 ? 0 : 1)
