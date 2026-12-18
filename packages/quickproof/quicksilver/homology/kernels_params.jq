# Discover Metal kernels, templates, explicit instantiations, helper functions,
# functor structs/class templates, and ParmVarDecl parameter types from a Clang
# JSON AST dump. Only emits declarations originating in the main file at byte
# offset >= $base.
def loc_pos(p): (p.expansionLoc // p);

def in_main($a; $b):
  ($a.offset != null) and ($b.offset != null)
  and ($a.includedFrom == null) and ($b.includedFrom == null)
  and ($a.offset >= $base);

def span_start($a): ($a.offset - $base);
def span_stop($b): ($b.offset + ($b.tokLen // 0) - $base);

def qual($ns; $name):
  if $ns == "" then $name else "\($ns)::\($name)" end;

def collect_attrs:
  [.inner[]? | select((.kind // "") | test("Attr$")) |
    (loc_pos(.range.begin // {})) as $a |
    (loc_pos(.range.end // {})) as $b |
    {
      kind: .kind,
      start: (if $a.offset != null then ($a.offset - $base) else -1 end),
      stop: (if $b.offset != null then ($b.offset + ($b.tokLen // 0) - $base) else -1 end),
      strings: [.. | objects | select(.kind == "StringLiteral") | (.value // "")]
    }
  ];

def has_kernel_attr:
  any(.inner[]?; (.kind // "") | test("KernelAttr$"));

def host_name_from_attrs($attrs):
  ([$attrs[] | select(.kind | test("HostNameAttr$")) | .strings[]?] | first // "");

def has_host_name_attr($attrs):
  any($attrs[]; .kind | test("HostNameAttr$"));

def template_args:
  [.inner[]? | select(.kind == "TemplateArgument") |
    if .value != null then (.value | tostring)
    elif .type.qualType != null then .type.qualType
    else "" end
  ];

def template_type_params:
  [.inner[]? | select(.kind == "TemplateTypeParmDecl") | (.name // "") | select(. != "")];

def param_addr_space($q):
  if ($q | test("\\bdevice\\b")) then "device"
  elif ($q | test("\\bconstant\\b")) then "constant"
  elif ($q | test("\\bthreadgroup\\b")) then "threadgroup"
  elif ($q | test("\\bthread\\b")) then "thread"
  else "" end;

def collect_params:
  [.inner[]? | select(.kind == "ParmVarDecl") |
    (.type.desugaredQualType // .type.qualType // "") as $dq |
    {
      name: (.name // ""),
      qual: (.type.qualType // ""),
      desugared: $dq,
      addr_space: param_addr_space($dq),
      is_ptr: ($dq | test("\\*[[:space:]]*$")),
      is_ref: ($dq | test("&[[:space:]]*$")),
      attrs: [.inner[]? | select((.kind // "") | test("Attr$")) | .kind]
    }
  ];

def collect_fields:
  [.inner[]? | select(.kind == "FieldDecl") | {
    name: (.name // ""),
    qual: (.type.qualType // ""),
    desugared: (.type.desugaredQualType // .type.qualType // "")
  }];

def switch_cases:
  [.. | objects | select(.kind == "CaseStmt") |
    (.inner[0] // null) |
    if . == null then empty
    elif .kind == "ConstantExpr" and .value != null then (.value | tostring)
    else ([.. | objects | select(.kind == "IntegerLiteral") | (.value | tostring)] | first // empty)
    end
  ];

def has_op_member:
  any(.. | objects; .kind == "MemberExpr" and .name == "op");

def int_lit_val:
  ([.. | objects | select(.kind == "IntegerLiteral") | (.value | tostring)] | first // empty);

def is_op_eq:
  .kind == "BinaryOperator" and .opcode == "==" and
  (((.inner[0] // {}) | has_op_member) or ((.inner[1] // {}) | has_op_member));

def op_eq_cases:
  (
    [.. | objects | select(is_op_eq) |
      if ((.inner[0] // {}) | has_op_member) then ((.inner[1] // {}) | int_lit_val)
      else ((.inner[0] // {}) | int_lit_val) end
    ]
    + (if any(.. | objects;
            .kind == "IfStmt"
            and ((.inner[0] // {}) | is_op_eq)
            and (.hasElse == true)
            and ((.inner[2] // {}).kind != "IfStmt")
            and (((.inner[2] // {}) | [.. | objects | select(.kind == "CallExpr")] | length) == 0))
       then ["else"] else [] end)
  ) | unique;

def has_body:
  any(.inner[]?; .kind == "CompoundStmt");

def walk_decls($ns):
  if .isImplicit == true then empty
  elif .kind == "NamespaceDecl" then
    (if (.name // "") != "" then qual($ns; .name) else $ns end) as $next_ns |
    (.inner[]? | walk_decls($next_ns))
  elif .kind == "LinkageSpecDecl" then
    (.inner[]? | walk_decls($ns))
  elif .kind == "FunctionDecl" then
    (loc_pos(.range.begin // {})) as $a |
    (loc_pos(.range.end // {})) as $b |
    if in_main($a; $b) then
      (collect_attrs) as $attrs |
      (has_kernel_attr) as $is_k |
      (has_host_name_attr($attrs)) as $has_hn |
      if ($is_k or $has_hn or has_body) then
        {
          file: $file,
          kind: (if $is_k then "kernel" else "function" end),
          name: qual($ns; (.name // "")),
          short_name: (.name // ""),
          host_name: host_name_from_attrs($attrs),
          template_args: [],
          template_type_params: [],
          start: span_start($a),
          stop: span_stop($b),
          switch_cases: switch_cases,
          op_eq_cases: op_eq_cases,
          attrs: $attrs,
          params: collect_params
        }
      else empty end
    else empty end
  elif .kind == "FunctionTemplateDecl" then
    (loc_pos(.range.begin // {})) as $ta |
    (loc_pos(.range.end // {})) as $tb |
    (.name // "") as $tname |
    (template_type_params) as $tparams |
    ([.inner[]? | select(.kind == "FunctionDecl" and ([.inner[]?.kind] | index("TemplateArgument") | not))] | first // null) as $primary |
    ($primary != null and ($primary | has_kernel_attr)) as $tpl_is_k |
    (if in_main($ta; $tb) and ($primary != null) and ($tpl_is_k or ($primary | has_body)) then
      ($primary | collect_attrs) as $pattrs |
      {
        file: $file,
        kind: (if $tpl_is_k then "kernel_template" else "function_template" end),
        name: qual($ns; $tname),
        short_name: $tname,
        host_name: "",
        template_args: [],
        template_type_params: $tparams,
        start: span_start($ta),
        stop: span_stop($tb),
        switch_cases: ($primary | switch_cases),
        op_eq_cases: ($primary | op_eq_cases),
        attrs: $pattrs,
        params: ($primary | collect_params)
      }
    else empty end),
    (.inner[]? | select(.kind == "FunctionDecl" and .isImplicit != true and ([.inner[]?.kind] | index("TemplateArgument") != null)) |
      (loc_pos(.range.begin // {})) as $sa |
      (loc_pos(.range.end // {})) as $sb |
      (collect_attrs) as $sattrs |
      (has_kernel_attr) as $spec_is_k |
      (has_host_name_attr($sattrs)) as $spec_has_hn |
      if in_main($sa; $sb) and ($tpl_is_k or $spec_is_k or $spec_has_hn) then
        {
          file: $file,
          kind: "kernel_instantiation",
          name: qual($ns; (.name // $tname)),
          short_name: (.name // $tname),
          host_name: host_name_from_attrs($sattrs),
          template_args: template_args,
          template_type_params: [],
          start: span_start($sa),
          stop: span_stop($sb),
          template_start: (if in_main($ta; $tb) then span_start($ta) else -1 end),
          template_stop: (if in_main($ta; $tb) then span_stop($tb) else -1 end),
          switch_cases: switch_cases,
          op_eq_cases: op_eq_cases,
          attrs: $sattrs,
          params: collect_params
        }
      else empty end
    )
  elif .kind == "CXXRecordDecl" then
    (loc_pos(.range.begin // {})) as $a |
    (loc_pos(.range.end // {})) as $b |
    if in_main($a; $b) and (.completeDefinition == true) and ((.name // "") != "") then
      (collect_fields) as $fields |
      (if any(.inner[]?; (.kind == "CXXMethodDecl" or .kind == "FunctionTemplateDecl") and (.name == "operator()" or .name == "apply")) then
        {
          file: $file,
          kind: "functor_struct",
          name: qual($ns; .name),
          short_name: .name,
          host_name: "",
          template_args: [],
          template_type_params: [],
          start: span_start($a),
          stop: span_stop($b),
          switch_cases: switch_cases,
          op_eq_cases: [],
          attrs: [],
          params: [],
          fields: $fields
        }
      elif ($fields | length) > 0 then
        {
          file: $file,
          kind: "struct_decl",
          name: qual($ns; .name),
          short_name: .name,
          host_name: "",
          template_args: [],
          template_type_params: [],
          start: span_start($a),
          stop: span_stop($b),
          switch_cases: [],
          op_eq_cases: [],
          attrs: [],
          params: [],
          fields: $fields
        }
      else empty end)
    else empty end
  elif .kind == "ClassTemplateDecl" then
    (loc_pos(.range.begin // {})) as $ta |
    (loc_pos(.range.end // {})) as $tb |
    (.name // "") as $tname |
    ([.inner[]? | select(.kind == "CXXRecordDecl" and .completeDefinition == true)] | first // null) as $rec |
    if in_main($ta; $tb) and ($rec != null) and ($tname != "") then
      {
        file: $file,
        kind: "class_template",
        name: qual($ns; $tname),
        short_name: $tname,
        host_name: "",
        template_args: [],
        template_type_params: [],
        start: span_start($ta),
        stop: span_stop($tb),
        switch_cases: ($rec | switch_cases),
        op_eq_cases: [],
        attrs: [],
        params: []
      }
    else empty end
  else empty end;

if .kind == "TranslationUnitDecl" then (.inner[]? | walk_decls("")) else walk_decls("") end
