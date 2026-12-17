# Extract instantiated MLX [[kernel]] FunctionDecl template arguments and
# ParmVarDecl parameter types from a Clang JSON AST dump of a filtered MLX
# instantiation unit.
def collect_params:
  [.inner[]? | select(.kind == "ParmVarDecl") | {
    name: (.name // ""),
    qual: (.type.qualType // ""),
    desugared: (.type.desugaredQualType // .type.qualType // ""),
    attrs: [.inner[]? | select((.kind // "") | test("Attr$")) | .kind]
  }];

def template_args:
  [.inner[]? | select(.kind == "TemplateArgument") |
    if .value != null then (.value | tostring)
    elif .type.qualType != null then .type.qualType
    else "" end
  ];

def has_host_name_attr:
  any(.inner[]?; (.kind // "") | test("HostNameAttr$"));

def walk:
  if .kind == "NamespaceDecl" or .kind == "LinkageSpecDecl" then
    (.inner[]? | walk)
  elif .kind == "FunctionTemplateDecl" then
    (.name // "") as $tname |
    (.inner[]? | select(.kind == "FunctionDecl" and .isImplicit != true and has_host_name_attr) | {
      name: (.name // $tname),
      template_args: template_args,
      params: collect_params
    })
  else empty end;

if .kind == "TranslationUnitDecl" then (.inner[]? | walk) else walk end
