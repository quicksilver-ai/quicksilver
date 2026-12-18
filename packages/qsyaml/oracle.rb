#!/usr/bin/env ruby
# frozen_string_literal: true

# Single-process libyaml (Psych) event + ScalarScanner oracle for packages/qsyaml.
# Reads length-prefixed (u32 LE) YAML documents from stdin and writes length-prefixed
# (u32 LE) JSON responses to stdout. Fails closed (never skips) if Psych is missing
# or libyaml version is not in the pinned set.

require 'json'
require 'stringio'

begin
  require 'psych'
rescue LoadError => e
  $stderr.puts "qsyaml-oracle: FATAL Psych is required (never skipped): #{e.message}"
  exit 2
end

PINNED_LIBYAML_VERSIONS = %w[0.2.1 0.2.5].freeze
libyaml_ver = Psych::LIBYAML_VERSION.to_s
$stderr.puts "qsyaml-oracle: ruby=#{RUBY_VERSION} psych=#{Psych::VERSION} libyaml=#{libyaml_ver}"
unless PINNED_LIBYAML_VERSIONS.include?(libyaml_ver)
  $stderr.puts "qsyaml-oracle: FATAL unpinned Psych::LIBYAML_VERSION=#{libyaml_ver.inspect} (expected one of #{PINNED_LIBYAML_VERSIONS.inspect})"
  exit 2
end

$stdin.binmode
$stdout.binmode

SCANNER = Psych::ScalarScanner.new(Psych::ClassLoader.new)

STYLE_MAP = {
  Psych::Nodes::Scalar::PLAIN => 'plain',
  Psych::Nodes::Scalar::SINGLE_QUOTED => 'single',
  Psych::Nodes::Scalar::DOUBLE_QUOTED => 'double',
  Psych::Nodes::Scalar::LITERAL => 'literal',
  Psych::Nodes::Scalar::FOLDED => 'folded'
}.freeze

def tokenize_kind(str)
  tok = SCANNER.tokenize(str)
  case tok
  when NilClass
    ['null', nil]
  when TrueClass
    ['bool', true]
  when FalseClass
    ['bool', false]
  when Integer
    ['int', tok.to_s]
  when Float
    ['float', tok.to_s]
  when String
    ['string', tok]
  else
    ['other', tok.class.name]
  end
end

def encode_node(node)
  if node.respond_to?(:anchor) && node.anchor
    return { 'error' => "unexpected anchor #{node.anchor.inspect}" }
  end
  if node.respond_to?(:tag) && node.tag
    return { 'error' => "unexpected tag #{node.tag.inspect}" }
  end

  case node
  when Psych::Nodes::Scalar
    style = STYLE_MAP[node.style] || "unknown_#{node.style}"
    if style == 'plain' && node.value.empty?
      return { 'kind' => 'null' }
    end
    res = { 'kind' => 'scalar', 'style' => style, 'text' => node.value }
    if style == 'plain'
      tk, tv = tokenize_kind(node.value)
      res['tok_kind'] = tk
      res['tok_val'] = tv
    end
    res
  when Psych::Nodes::Sequence
    items = node.children.map { |c| encode_node(c) }
    err = items.find { |x| x.is_a?(Hash) && x.key?('error') }
    return err if err
    { 'kind' => 'list', 'items' => items }
  when Psych::Nodes::Mapping
    entries = []
    node.children.each_slice(2) do |k, v|
      ek = encode_node(k)
      return ek if ek.key?('error')
      ev = encode_node(v)
      return ev if ev.key?('error')
      entries << [ek, ev]
    end
    { 'kind' => 'map', 'entries' => entries }
  when Psych::Nodes::Alias
    { 'error' => 'unexpected alias' }
  else
    { 'error' => "unexpected node class #{node.class}" }
  end
end

def check_yaml(bytes)
  stream = Psych.parse_stream(StringIO.new(bytes))
  docs = stream.children
  if docs.length != 1
    return { 'ok' => false, 'error' => "expected 1 document, got #{docs.length}" }
  end
  doc = docs[0]
  if doc.root.nil?
    return { 'ok' => false, 'error' => 'empty document' }
  end
  encoded = encode_node(doc.root)
  if encoded.key?('error')
    return { 'ok' => false, 'error' => encoded['error'] }
  end
  { 'ok' => true, 'root' => encoded }
rescue Psych::SyntaxError, Psych::Exception, ArgumentError => e
  { 'ok' => false, 'error' => "#{e.class}: #{e.message.lines.first&.strip}" }
end

loop do
  hdr = $stdin.read(4)
  break if hdr.nil? || hdr.bytesize < 4
  len = hdr.unpack1('V')
  payload = len == 0 ? ''.b : $stdin.read(len)
  break if payload.nil? || payload.bytesize < len
  resp = check_yaml(payload)
  out = JSON.generate(resp).b
  $stdout.write([out.bytesize].pack('V'))
  $stdout.write(out)
  $stdout.flush
end
