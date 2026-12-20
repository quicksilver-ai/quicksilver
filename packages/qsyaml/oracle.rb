#!/usr/bin/env ruby
# frozen_string_literal: true

# Single-process libyaml (Psych) event + ScalarScanner oracle for packages/qsyaml.
# Reads length-prefixed (u32 LE) YAML documents from stdin and writes length-prefixed
# (u32 LE) JSON responses to stdout. Fails closed (never skips) if Psych is missing
# or any startup known-answer reference case diverges ("reference drift").

require 'json'
require 'stringio'

begin
  require 'psych'
rescue LoadError => e
  $stderr.puts "qsyaml-oracle: FATAL Psych is required (never skipped): #{e.message}"
  exit 2
end

libyaml_ver = Psych::LIBYAML_VERSION.to_s
image_os = ENV['ImageOS']
image_ver = ENV['ImageVersion']
IMAGE_INFO = if (image_os && !image_os.empty?) || (image_ver && !image_ver.empty?)
               " image=#{image_os && !image_os.empty? ? image_os : 'unknown'}/#{image_ver && !image_ver.empty? ? image_ver : 'unknown'}"
             else
               ''
             end
$stderr.puts "qsyaml-oracle: ruby=#{RUBY_VERSION} psych=#{Psych::VERSION} libyaml=#{libyaml_ver}#{IMAGE_INFO}"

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

def plain_scalar(text, tok_kind, tok_val)
  { 'kind' => 'scalar', 'style' => 'plain', 'text' => text, 'tok_kind' => tok_kind, 'tok_val' => tok_val }
end

def styled_scalar(style, text)
  { 'kind' => 'scalar', 'style' => style, 'text' => text }
end

def map_node(entries)
  { 'kind' => 'map', 'entries' => entries }
end

def list_node(items)
  { 'kind' => 'list', 'items' => items }
end

# Startup known-answer cases covering YAML-spec and ScalarScanner behaviour
# across libyaml/Psych versions. Any mismatch fails closed with exit 2 as
# "reference drift" before any qsyaml differential cases run.
KNOWN_ANSWER_CASES = [
  [
    'null_and_empty',
    "a:\nb: null\nc: ~\n",
    {
      'ok' => true,
      'root' => map_node([
        [plain_scalar('a', 'string', 'a'), { 'kind' => 'null' }],
        [plain_scalar('b', 'string', 'b'), plain_scalar('null', 'null', nil)],
        [plain_scalar('c', 'string', 'c'), plain_scalar('~', 'null', nil)]
      ])
    }
  ],
  [
    'booleans_and_ints',
    "t: true\nf: false\nz: 0\nn: 42\n",
    {
      'ok' => true,
      'root' => map_node([
        [plain_scalar('t', 'string', 't'), plain_scalar('true', 'bool', true)],
        [plain_scalar('f', 'string', 'f'), plain_scalar('false', 'bool', false)],
        [plain_scalar('z', 'string', 'z'), plain_scalar('0', 'int', '0')],
        [plain_scalar('n', 'string', 'n'), plain_scalar('42', 'int', '42')]
      ])
    }
  ],
  [
    'plain_string_and_quoted',
    "p: hello\ns: 'true'\nd: \"123\"\n",
    {
      'ok' => true,
      'root' => map_node([
        [plain_scalar('p', 'string', 'p'), plain_scalar('hello', 'string', 'hello')],
        [plain_scalar('s', 'string', 's'), styled_scalar('single', 'true')],
        [plain_scalar('d', 'string', 'd'), styled_scalar('double', '123')]
      ])
    }
  ],
  [
    'double_quote_escapes',
    "e: \"a\\nb\\tc\\\"d\\\\e\\/f\\u0041\"\n",
    {
      'ok' => true,
      'root' => map_node([
        [plain_scalar('e', 'string', 'e'), styled_scalar('double', "a\nb\tc\"d\\e/fA")]
      ])
    }
  ],
  [
    'single_quote_escape',
    "q: 'it''s ok'\n",
    {
      'ok' => true,
      'root' => map_node([
        [plain_scalar('q', 'string', 'q'), styled_scalar('single', "it's ok")]
      ])
    }
  ],
  [
    'block_literal_and_folded',
    "lit: |\n  line1\n  line2\nfold: >-\n  hello\n  world\n",
    {
      'ok' => true,
      'root' => map_node([
        [plain_scalar('lit', 'string', 'lit'), styled_scalar('literal', "line1\nline2\n")],
        [plain_scalar('fold', 'string', 'fold'), styled_scalar('folded', 'hello world')]
      ])
    }
  ],
  [
    'block_chomping_strip_and_keep',
    "s: |-\n  hi\n\nk: |+\n  hi\n\n",
    {
      'ok' => true,
      'root' => map_node([
        [plain_scalar('s', 'string', 's'), styled_scalar('literal', 'hi')],
        [plain_scalar('k', 'string', 'k'), styled_scalar('literal', "hi\n\n")]
      ])
    }
  ],
  [
    'nested_block_and_indentless_list',
    "items:\n- one\n- k: 2\n  v: false\n",
    {
      'ok' => true,
      'root' => map_node([
        [
          plain_scalar('items', 'string', 'items'),
          list_node([
            plain_scalar('one', 'string', 'one'),
            map_node([
              [plain_scalar('k', 'string', 'k'), plain_scalar('2', 'int', '2')],
              [plain_scalar('v', 'string', 'v'), plain_scalar('false', 'bool', false)]
            ])
          ])
        ]
      ])
    }
  ],
  [
    'flow_collections',
    "flow: [1, \"a: b\", {k: [true, null]}]\n",
    {
      'ok' => true,
      'root' => map_node([
        [
          plain_scalar('flow', 'string', 'flow'),
          list_node([
            plain_scalar('1', 'int', '1'),
            styled_scalar('double', 'a: b'),
            map_node([
              [
                plain_scalar('k', 'string', 'k'),
                list_node([
                  plain_scalar('true', 'bool', true),
                  plain_scalar('null', 'null', nil)
                ])
              ]
            ])
          ])
        ]
      ])
    }
  ],
  [
    'yaml11_typed_scalars',
    "y: yes\nno_v: off\nhex: 0x10\nflt: 1.5\n",
    {
      'ok' => true,
      'root' => map_node([
        [plain_scalar('y', 'string', 'y'), plain_scalar('yes', 'bool', true)],
        [plain_scalar('no_v', 'string', 'no_v'), plain_scalar('off', 'bool', false)],
        [plain_scalar('hex', 'string', 'hex'), plain_scalar('0x10', 'int', '16')],
        [plain_scalar('flt', 'string', 'flt'), plain_scalar('1.5', 'float', '1.5')]
      ])
    }
  ],
  [
    'syntax_error_refused',
    "a: [1, 2\n",
    :expect_refused
  ]
].freeze

def verify_known_answers!
  KNOWN_ANSWER_CASES.each do |name, input, expected|
    got = check_yaml(input)
    if expected == :expect_refused
      next if got['ok'] == false
      $stderr.puts "qsyaml-oracle: FATAL reference drift on known-answer case #{name.inspect} " \
                   "(ruby=#{RUBY_VERSION} psych=#{Psych::VERSION} libyaml=#{Psych::LIBYAML_VERSION}#{IMAGE_INFO}): " \
                   "expected refusal (ok=false), got #{JSON.generate(got)}"
      exit 2
    end
    next if got == expected
    $stderr.puts "qsyaml-oracle: FATAL reference drift on known-answer case #{name.inspect} " \
                 "(ruby=#{RUBY_VERSION} psych=#{Psych::VERSION} libyaml=#{Psych::LIBYAML_VERSION}#{IMAGE_INFO}):\n" \
                 "  expected: #{JSON.generate(expected)}\n" \
                 "  got:      #{JSON.generate(got)}"
    exit 2
  end
end

verify_known_answers!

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
