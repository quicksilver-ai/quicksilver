// Parity forms for compile (included via forms.inc; metadata parsed by parity.py).

// The empty handle, the only one a consumer can pass, is refused by both providers.
// FORM: compile_clear_cache_refusal seeds=0 rank=0..0 param=-
static void f_compile_clear_cache_refusal(const row *r) {
    REFUSAL(mlx_detail_compile_clear_cache((mlx_compile_cache){0}));
}

static int dependent_identity(mlx_vector_array *out, const mlx_vector_array input, void *payload) {
    ++*(unsigned *)payload;
    return mlx_depends(out,input,input);
}

// FORM: compile_closure seeds=1 rank=1..6 param=-
static void f_compile_closure(const row *r) {
    static unsigned calls;
    mlx_array x=in(r,0);
    mlx_closure identity=mlx_closure_new_func_payload(dependent_identity,&calls,NULL);
    mlx_closure compiled={0};
    OK(mlx_compile(&compiled,identity,false));
    OK(mlx_closure_free(identity));
    mlx_vector_array inputs=mlx_vector_array_new_value(x), outputs=mlx_vector_array_new();
    OK(mlx_closure_apply(&outputs,compiled,inputs));
    assert(calls && mlx_vector_array_size(outputs)==1);
    RUN(mlx_vector_array_get(&y,outputs,0));
    assert(mlx_array_nbytes(y)==mlx_array_nbytes(x));
    assert(!memcmp(mlx_array_data_float32(y),mlx_array_data_float32(x),mlx_array_nbytes(x)));
    OK(mlx_vector_array_free(inputs));
    OK(mlx_vector_array_free(outputs));
    OK(mlx_closure_free(compiled));
    release(x);
}

// Compiled closures from the oMLX path. Stock fuses each one with mx.compile; each closure here
// repeats its Python source op for op, so the two providers run the same graph.
typedef struct { mlx_array a[64]; int n; } pool;

static void keep(pool *p,mlx_array a) { assert(p->n<64); p->a[p->n++]=a; }

static void drain(pool *p) { while(p->n) release(p->a[--p->n]); }

#define ARG(name,k) mlx_array name=mlx_array_new(); OK(mlx_vector_array_get(&name,in,k)); keep(&p,name)

#define OP(name,fn,...) mlx_array name=mlx_array_new(); OK(fn(&name,__VA_ARGS__,s)); keep(&p,name)

#define YIELD(a) outs[count++]=(a)

// Stock passes an empty handle for the outputs and Quicksilver the caller's vector: replace either.
#define CLOSURE(name) static int name(mlx_vector_array *out,const mlx_vector_array in,void *payload) { \
    (void)payload; pool p={0}; mlx_array outs[2]; size_t count=0;

#define CLOSURE_END if(out->ctx) OK(mlx_vector_array_free(*out)); \
    *out=mlx_vector_array_new_data(outs,count); drain(&p); return 0; }

// A Python scalar operand: the binding makes it an array of the other operand's dtype.
static mlx_array scalar_of(mlx_dtype dt,float v) {
    uint16_t bf=bf16_bits(v);
    _Float16 half=(_Float16)v;
    assert(dt==MLX_BFLOAT16 || dt==MLX_FLOAT16 || dt==MLX_FLOAT32);
    return mlx_array_new_data(dt==MLX_BFLOAT16 ? (void*)&bf : dt==MLX_FLOAT16 ? (void*)&half : (void*)&v,NULL,0,dt);
}

#define PY_SCALAR(name,like,v) mlx_array name=scalar_of(mlx_array_dtype(like),v); keep(&p,name)

// mlx nn.silu (activations.py:140-147): x * sigmoid(x).
static mlx_array silu(pool *pp,mlx_array x) {
    pool p={0};
    OP(sg,mlx_sigmoid,x);
    mlx_array o=mlx_array_new();
    OK(mlx_multiply(&o,x,sg,s));
    keep(pp,o);
    drain(&p);
    return o;
}

// qwen4_exp hc_fused.py:1072-1078 (_act): silu(y / 4).
CLOSURE(hc_act)
    ARG(yv,0);
    PY_SCALAR(four,yv,4);
    OP(t,mlx_divide,yv,four);
    YIELD(silu(&p,t));
CLOSURE_END

// qwen4_exp hc_fused.py:1081-1096 (_tail, not shapeless): gate = sigmoid(up);
// acc = gate[..., :H] * normed[..., :H]; acc = acc + gate[..., jH:(j+1)H] * normed[..., jH:(j+1)H]
// for j = 1..3; return acc * (1.0 / 4).
CLOSURE(hc_tail)
    ARG(up,0); ARG(n,1);
    OP(g,mlx_sigmoid,up);
    int rows=mlx_array_dim(up,0),h=mlx_array_dim(up,1)/4;
    mlx_array acc={0};
    for(int j=0;j<4;j++) {
        const int start[]={0,j*h},stop[]={rows,(j+1)*h},step[]={1,1};
        OP(gj,mlx_slice,g,start,2,stop,2,step,2);
        OP(nj,mlx_slice,n,start,2,stop,2,step,2);
        OP(prod,mlx_multiply,gj,nj);
        if(j==0) { acc=prod; continue; }
        OP(sum,mlx_add,acc,prod);
        acc=sum;
    }
    PY_SCALAR(quarter,acc,.25f);
    OP(o,mlx_multiply,acc,quarter);
    YIELD(o);
CLOSURE_END

// mlx nn.softplus (activations.py:98-104): logaddexp(x, 0).
static mlx_array softplus(pool *pp,mlx_array x) {
    pool p={0};
    PY_SCALAR(zero,x,0);
    mlx_array o=mlx_array_new();
    OK(mlx_logaddexp(&o,x,zero,s));
    keep(pp,o);
    drain(&p);
    return o;
}

// mlx-vlm qwen3_5/gated_delta.py:407-409 (compute_g): exp(-exp(A_log.astype(f32)) * softplus(a + dt_bias)).
static mlx_array compute_g(pool *pp,mlx_array a_log,mlx_array a,mlx_array dt_bias) {
    pool p={0};
    OP(a32,mlx_astype,a_log,MLX_FLOAT32);
    OP(e,mlx_exp,a32);
    OP(ne,mlx_negative,e);
    OP(x,mlx_add,a,dt_bias);
    OP(prod,mlx_multiply,ne,softplus(&p,x));
    mlx_array o=mlx_array_new();
    OK(mlx_exp(&o,prod,s));
    keep(pp,o);
    drain(&p);
    return o;
}

// Arguments in the Python order: compute_g(A_log, a, dt_bias).
CLOSURE(gdn_g)
    ARG(a_log,0); ARG(a,1); ARG(dt_bias,2);
    YIELD(compute_g(&p,a_log,a,dt_bias));
CLOSURE_END

// gated_delta.py:412-414 (_compute_g_beta(A_log, a, b, dt_bias)): compute_g(...), sigmoid(b).
CLOSURE(gdn_g_beta)
    ARG(a_log,0); ARG(a,1); ARG(b,2); ARG(dt_bias,3);
    YIELD(compute_g(&p,a_log,a,dt_bias));
    OP(beta,mlx_sigmoid,b);
    YIELD(beta);
CLOSURE_END

// mlx-vlm activations.py:7-9 (swiglu(gate, x)): silu(gate) * x.
CLOSURE(swiglu)
    ARG(gate,0); ARG(x,1);
    OP(o,mlx_multiply,silu(&p,gate),x);
    YIELD(o);
CLOSURE_END

CLOSURE(silu_closure)
    ARG(x,0);
    YIELD(silu(&p,x));
CLOSURE_END

CLOSURE(softplus_closure)
    ARG(x,0);
    YIELD(softplus(&p,x));
CLOSURE_END

// mlx nn.gelu (activations.py:167): x * (1 + erf(x / sqrt(2))) / 2.
static mlx_array gelu_op(pool *pp,mlx_array x) {
    pool p={0};
    PY_SCALAR(s2,x,1.4142135623730951f);
    PY_SCALAR(one,x,1.0f);
    PY_SCALAR(two,x,2.0f);
    OP(t1,mlx_divide,x,s2);
    OP(t2,mlx_erf,t1);
    OP(t3,mlx_add,one,t2);
    OP(t4,mlx_multiply,x,t3);
    mlx_array o=mlx_array_new();
    OK(mlx_divide(&o,t4,two,s));
    keep(pp,o);
    drain(&p);
    return o;
}

// mlx nn.gelu_approx (activations.py:187-190): clip + tanh + stop_gradient.
static mlx_array gelu_approx_op(pool *pp,mlx_array x) {
    pool p={0};
    PY_SCALAR(m10,x,-10.0f);
    PY_SCALAR(p10,x,10.0f);
    PY_SCALAR(three,x,3.0f);
    PY_SCALAR(k,x,0.044715f);
    PY_SCALAR(c,x,0.7978845608028654f);
    PY_SCALAR(one,x,1.0f);
    PY_SCALAR(half,x,0.5f);
    OP(t,mlx_clip,x,m10,p10);
    OP(t3,mlx_power,t,three);
    OP(m1,mlx_multiply,k,t3);
    OP(a1,mlx_add,t,m1);
    OP(m2,mlx_multiply,c,a1);
    OP(th,mlx_tanh,m2);
    OP(u,mlx_add,one,th);
    OP(v,mlx_stop_gradient,u);
    OP(hx,mlx_multiply,half,x);
    OP(p1,mlx_multiply,hx,v);
    OP(ht,mlx_multiply,half,t);
    OP(du,mlx_subtract,u,v);
    OP(p2,mlx_multiply,ht,du);
    mlx_array o=mlx_array_new();
    OK(mlx_add(&o,p1,p2,s));
    keep(pp,o);
    drain(&p);
    return o;
}

// mlx nn.gelu_fast_approx (activations.py:210): x * sigmoid(1.702 * x).
static mlx_array gelu_fast_op(pool *pp,mlx_array x) {
    pool p={0};
    PY_SCALAR(k,x,1.702f);
    OP(m,mlx_multiply,k,x);
    OP(sg,mlx_sigmoid,m);
    mlx_array o=mlx_array_new();
    OK(mlx_multiply(&o,x,sg,s));
    keep(pp,o);
    drain(&p);
    return o;
}

CLOSURE(gelu_closure)
    ARG(x,0);
    YIELD(gelu_op(&p,x));
CLOSURE_END

CLOSURE(gelu_approx_closure)
    ARG(x,0);
    YIELD(gelu_approx_op(&p,x));
CLOSURE_END

CLOSURE(gelu_fast_closure)
    ARG(x,0);
    YIELD(gelu_fast_op(&p,x));
CLOSURE_END

// Gemma 3 / Gemma 4 geglu(gate, x): nn.gelu_approx(gate) * x.
CLOSURE(geglu_closure)
    ARG(gate,0); ARG(x,1);
    OP(o,mlx_multiply,gelu_approx_op(&p,gate),x);
    YIELD(o);
CLOSURE_END

// Additional mlx.nn compiled activations (#1351 PR 2).
CLOSURE(relu_closure)
    ARG(x,0);
    PY_SCALAR(zero,x,0.0f);
    OP(o,mlx_maximum,x,zero);
    YIELD(o);
CLOSURE_END

CLOSURE(relu2_closure)
    ARG(x,0);
    PY_SCALAR(zero,x,0.0f);
    OP(r,mlx_maximum,x,zero);
    OP(o,mlx_square,r);
    YIELD(o);
CLOSURE_END

CLOSURE(relu6_closure)
    ARG(x,0);
    PY_SCALAR(zero,x,0.0f);
    PY_SCALAR(six,x,6.0f);
    OP(r,mlx_maximum,x,zero);
    OP(o,mlx_minimum,r,six);
    YIELD(o);
CLOSURE_END

CLOSURE(log_sigmoid_closure)
    ARG(x,0);
    OP(nx,mlx_negative,x);
    OP(o,mlx_negative,softplus(&p,nx));
    YIELD(o);
CLOSURE_END

CLOSURE(softsign_closure)
    ARG(x,0);
    PY_SCALAR(one,x,1.0f);
    OP(ax,mlx_abs,x);
    OP(d,mlx_add,one,ax);
    OP(o,mlx_divide,x,d);
    YIELD(o);
CLOSURE_END

CLOSURE(mish_closure)
    ARG(x,0);
    OP(th,mlx_tanh,softplus(&p,x));
    OP(o,mlx_multiply,x,th);
    YIELD(o);
CLOSURE_END

CLOSURE(hardswish_closure)
    ARG(x,0);
    PY_SCALAR(zero,x,0.0f);
    PY_SCALAR(three,x,3.0f);
    PY_SCALAR(six,x,6.0f);
    OP(s3,mlx_add,x,three);
    OP(mx,mlx_maximum,s3,zero);
    OP(mn,mlx_minimum,mx,six);
    OP(pr,mlx_multiply,x,mn);
    OP(o,mlx_divide,pr,six);
    YIELD(o);
CLOSURE_END

CLOSURE(hard_tanh_closure)
    ARG(x,0);
    PY_SCALAR(m1,x,-1.0f);
    PY_SCALAR(p1,x,1.0f);
    OP(lo,mlx_maximum,x,m1);
    OP(o,mlx_minimum,lo,p1);
    YIELD(o);
CLOSURE_END

CLOSURE(celu1_closure)
    ARG(x,0);
    PY_SCALAR(zero,x,0.0f);
    PY_SCALAR(one,x,1.0f);
    OP(pos,mlx_maximum,x,zero);
    OP(neg,mlx_minimum,x,zero);
    OP(dv,mlx_divide,neg,one);
    OP(ex,mlx_exp,dv);
    OP(sb,mlx_subtract,ex,one);
    OP(sc,mlx_multiply,one,sb);
    OP(o,mlx_add,pos,sc);
    YIELD(o);
CLOSURE_END

// Qwen3.5 GDN gated-RMSNorm: (silu(z.astype(f32)) * y.astype(f32)).astype(T).
CLOSURE(swiglu_f32_closure)
    ARG(z,0); ARG(y,1);
    mlx_dtype dt=mlx_array_dtype(z);
    OP(z32,mlx_astype,z,MLX_FLOAT32);
    OP(y32,mlx_astype,y,MLX_FLOAT32);
    OP(pr,mlx_multiply,silu(&p,z32),y32);
    OP(o,mlx_astype,pr,dt);
    YIELD(o);
CLOSURE_END

// GPT-OSS / MiniMax SwigluOAI(gate, x, alpha, limit) (mlx_lm/models/activations.py:21-27):
//   gate = minimum(gate, limit); x = clip(x, -limit, limit);
//   return (x + 1.0) * (gate * sigmoid(alpha * gate)).
typedef struct { float alpha, limit; } swiglu_oai_cfg;

static int swiglu_oai_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    const swiglu_oai_cfg *cfg=(const swiglu_oai_cfg*)payload;
    pool p={0}; mlx_array outs[2]; size_t count=0;
    ARG(gate,0); ARG(x,1);
    PY_SCALAR(lim,gate,cfg->limit);
    PY_SCALAR(nlim,gate,-cfg->limit);
    PY_SCALAR(one,gate,1.0f);
    PY_SCALAR(alpha,gate,cfg->alpha);
    OP(g,mlx_minimum,gate,lim);
    OP(x_cl,mlx_clip,x,nlim,lim);
    OP(x_p1,mlx_add,x_cl,one);
    OP(ag,mlx_multiply,alpha,g);
    OP(sg,mlx_sigmoid,ag);
    OP(glu,mlx_multiply,g,sg);
    OP(o,mlx_multiply,x_p1,glu);
    YIELD(o);
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_data(outs,count);
    drain(&p);
    return 0;
}

// Inkling 2 Mini's compiled functions (#1512): the capped gate, a gate with casts, and the scaled steps.
CLOSURE(capped_gate)
    ARG(gate,0); ARG(row_scale,1); ARG(cap,2); ARG(up,3);
    OP(scale,mlx_astype,row_scale,MLX_BFLOAT16);
    OP(gs,mlx_multiply,gate,scale);
    OP(x,mlx_astype,gs,MLX_FLOAT32);
    OP(q,mlx_divide,x,cap);
    OP(th,mlx_tanh,q);
    OP(soft,mlx_multiply,th,cap);
    OP(sg,mlx_sigmoid,x);
    OP(gated,mlx_multiply,soft,sg);
    OP(us,mlx_multiply,up,scale);
    OP(uf,mlx_astype,us,MLX_FLOAT32);
    OP(pr,mlx_multiply,gated,uf);
    OP(o,mlx_astype,pr,MLX_BFLOAT16);
    YIELD(o);
CLOSURE_END

CLOSURE(gated_cast)
    ARG(a,0); ARG(b,1);
    OP(af,mlx_astype,a,MLX_FLOAT32);
    OP(bf,mlx_astype,b,MLX_FLOAT32);
    OP(sg,mlx_sigmoid,bf);
    OP(pr,mlx_multiply,af,sg);
    OP(o,mlx_astype,pr,MLX_BFLOAT16);
    YIELD(o);
CLOSURE_END

CLOSURE(scale_twice)
    ARG(a,0); ARG(b,1); ARG(c,2);
    OP(bc,mlx_multiply,b,c);
    OP(o,mlx_multiply,a,bc);
    YIELD(o);
CLOSURE_END

CLOSURE(scale_once)
    ARG(a,0); ARG(b,1);
    OP(o,mlx_multiply,a,b);
    YIELD(o);
CLOSURE_END

// payload: the number of blocks x = nn.gelu_approx(x @ w), and whether what goes into the last one is a result too.
typedef struct { int blocks; bool middle; } blocks_cfg;
static int gelu_blocks(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    const blocks_cfg *cfg=(const blocks_cfg*)payload;
    pool p={0}; mlx_array outs[2]; size_t count=0;
    ARG(first,0); ARG(w,1);
    mlx_array x=first,last=first;
    for(int i=0;i<cfg->blocks;i++) {
        last=x;
        mlx_array xw=mlx_array_new();
        OK(mlx_matmul(&xw,x,w,s));
        x=gelu_approx_op(&p,xw);
        release(xw);
    }
    YIELD(x);
    if(cfg->middle) YIELD(last);
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_data(outs,count);
    drain(&p);
    return 0;
}

// Bodies of shapeless functions.
CLOSURE(mean_last)
    ARG(x,0);
    OP(o,mlx_mean_axis,x,-1,false);
    YIELD(o);
CLOSURE_END

CLOSURE(var_first)
    ARG(x,0);
    OP(o,mlx_var_axis,x,0,true,0);
    YIELD(o);
CLOSURE_END

CLOSURE(std_last)
    ARG(x,0);
    OP(o,mlx_std_axis,x,-1,false,1);
    YIELD(o);
CLOSURE_END

CLOSURE(flatten_all)
    ARG(x,0);
    OP(o,mlx_flatten,x,0,-1);
    YIELD(o);
CLOSURE_END

CLOSURE(cumsum_all)
    ARG(x,0);
    OP(o,mlx_cumsum,x,false,true,(mlx_optional_dtype){0});
    YIELD(o);
CLOSURE_END

// A reshape to the shape that x has while it is traced.
CLOSURE(reshape_same)
    ARG(x,0);
    const int dims[]={mlx_array_dim(x,0),mlx_array_dim(x,1)};
    OP(o,mlx_reshape,x,dims,2);
    YIELD(o);
CLOSURE_END

CLOSURE(roll_all)
    ARG(x,0);
    const int by[]={1};
    OP(o,mlx_roll,x,by,1);
    YIELD(o);
CLOSURE_END

// Bodies for which MLX builds no primitive, or only ones that a shapeless function takes.
static mlx_array first_of(pool *pp,mlx_vector_array v) {
    mlx_array o=mlx_array_new();
    OK(mlx_vector_array_get(&o,v,0));
    OK(mlx_vector_array_free(v));
    keep(pp,o);
    return o;
}

CLOSURE(slice_whole)
    ARG(x,0);
    int n[2]={mlx_array_dim(x,0),mlx_array_dim(x,1)};
    OP(o,mlx_slice,x,(int[]){0,0},2,n,2,(int[]){1,1},2);
    YIELD(o);
CLOSURE_END

CLOSURE(view_same)
    ARG(x,0);
    OP(o,mlx_view,x,mlx_array_dtype(x));
    YIELD(o);
CLOSURE_END

CLOSURE(topk_whole)
    ARG(x,0);
    OP(o,mlx_topk_axis,x,mlx_array_dim(x,1),1);
    YIELD(o);
CLOSURE_END

CLOSURE(flip_nothing)
    ARG(x,0);
    OP(o,mlx_flip_axes,x,NULL,0);
    YIELD(o);
CLOSURE_END

CLOSURE(roll_nothing)
    ARG(x,0);
    OP(o,mlx_roll_axes,x,NULL,0,NULL,0);
    YIELD(o);
CLOSURE_END

CLOSURE(pad_nothing)
    ARG(x,0);
    mlx_array zero=scalar_of(mlx_array_dtype(x),0); keep(&p,zero);
    OP(o,mlx_pad,x,NULL,0,NULL,0,NULL,0,zero,"edge");
    YIELD(o);
CLOSURE_END

CLOSURE(diag_of_matrix)
    ARG(x,0);
    OP(o,mlx_diag,x,0);
    YIELD(o);
CLOSURE_END

CLOSURE(split_in_one)
    ARG(x,0);
    mlx_vector_array v=mlx_vector_array_new();
    OK(mlx_split(&v,x,1,0,s));
    mlx_array o=first_of(&p,v);
    YIELD(o);
CLOSURE_END

CLOSURE(unstack_one)
    ARG(x,0);
    OP(e,mlx_expand_dims,x,0);
    mlx_vector_array v=mlx_vector_array_new();
    OK(mlx_unstack_axis(&v,e,0,s));
    mlx_array o=first_of(&p,v);
    YIELD(o);
CLOSURE_END

CLOSURE(meshgrid_dense)
    ARG(x,0);
    OP(f,mlx_flatten,x,0,-1);
    mlx_vector_array both=mlx_vector_array_new_data((mlx_array[]){f,f},2),v=mlx_vector_array_new();
    OK(mlx_meshgrid(&v,both,false,"ij",s));
    OK(mlx_vector_array_free(both));
    mlx_array o=first_of(&p,v);
    YIELD(o);
CLOSURE_END

// A broadcast that is a result and is read by another operation of the function.
CLOSURE(broadcast_and_reader)
    ARG(x,0);
    int to[3]={3,mlx_array_dim(x,0),mlx_array_dim(x,1)};
    OP(b,mlx_broadcast_to,x,to,3);
    OP(o,mlx_negative,b);
    YIELD(b); YIELD(o);
CLOSURE_END

// Groups whose operations have another shape than MLX's kernel for the group.
CLOSURE(fixed_broadcast_chain)
    ARG(x,0);
    OP(b,mlx_broadcast_to,x,(int[]){3,4,7},3);
    OP(e,mlx_erf,b);
    OP(o,mlx_sinh,e);
    YIELD(o);
CLOSURE_END

CLOSURE(silu_of_broadcast)
    ARG(x,0);
    OP(b,mlx_broadcast_to,x,(int[]){3,4,7},3);
    OP(g,mlx_sigmoid,b);
    OP(o,mlx_multiply,b,g);
    YIELD(o);
CLOSURE_END

CLOSURE(two_results)
    ARG(x,0); ARG(z,1);
    OP(e,mlx_erf,x);
    OP(o,mlx_cosh,e);
    OP(sum,mlx_add,x,z);
    YIELD(o); YIELD(sum);
CLOSURE_END

// payload: an array that is no argument.
static int adds_captured(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    pool p={0}; mlx_array outs[2]; size_t count=0;
    ARG(x,0);
    OP(o,mlx_add,x,*(const mlx_array*)payload);
    YIELD(o);
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_data(outs,count);
    drain(&p);
    return 0;
}

#undef ARG

#undef OP

#undef YIELD

#undef CLOSURE

#undef CLOSURE_END

#undef PY_SCALAR

// Compile fn (shapeless as at its Python site), apply it to args and emit output `which`.
static void run_compiled_payload(const row *r,int (*fn)(mlx_vector_array*,const mlx_vector_array,void*),
                                 void *payload,bool shapeless,const mlx_array *args,int count,int which) {
    mlx_closure eager=mlx_closure_new_func_payload(fn,payload,NULL),compiled={0};
    OK(mlx_compile(&compiled,eager,shapeless));
    OK(mlx_closure_free(eager));
    mlx_vector_array inputs=mlx_vector_array_new_data(args,count),outputs=mlx_vector_array_new();
    OK(mlx_closure_apply(&outputs,compiled,inputs));
    RUN(mlx_vector_array_get(&y,outputs,which));
    OK(mlx_vector_array_free(inputs));
    OK(mlx_vector_array_free(outputs));
    OK(mlx_closure_free(compiled));
    for(int k=0;k<count;k++) release(args[k]);
}

static void run_compiled(const row *r,int (*fn)(mlx_vector_array*,const mlx_vector_array,void*),
                         bool shapeless,const mlx_array *args,int count,int which) {
    run_compiled_payload(r,fn,NULL,shapeless,args,count,which);
}

// Per-head vectors of the row's last dim (seeds[k]).
static mlx_array signed_heads(const row *r,int k) {
    return make_with(r->dt,&r->dims[r->rank-1],1,r->seeds[k],signed_value);
}

// FORM: compile_hc_act seeds=1 rank=2..2 param=-
static void f_compile_hc_act(const row *r) { run_compiled(r,hc_act,true,(mlx_array[]){signed_in(r,0)},1,0); }

// up: seeds[0], normed: seeds[1], both (rows, 4 x hidden).
// FORM: compile_hc_tail seeds=2 rank=2..2 param=-
static void f_compile_hc_tail(const row *r) {
    run_compiled(r,hc_tail,false,(mlx_array[]){signed_in(r,0),signed_in(r,1)},2,0);
}

// a: the row (seeds[0]); A_log, dt_bias: (heads) seeds[1], seeds[2]. param: 0 = A_log in r->dt, 1 = A_log in f32.
// FORM: compile_gdn_g seeds=3 rank=3..3 param=0,1
static void f_compile_gdn_g(const row *r) {
    mlx_array a_log=(r->param==1)?make_with(MLX_FLOAT32,&r->dims[r->rank-1],1,r->seeds[1],signed_value):signed_heads(r,1);
    run_compiled(r,gdn_g,true,(mlx_array[]){a_log,signed_in(r,0),signed_heads(r,2)},3,0);
}

// a, b: the row (seeds[0], seeds[1]); A_log, dt_bias: (heads) seeds[2], seeds[3].
// param: 0/1 = g/beta with A_log in r->dt; 2/3 = g/beta with A_log in f32.
// FORM: compile_gdn_g_beta seeds=4 rank=3..3 param=0..3
static void f_compile_gdn_g_beta(const row *r) {
    mlx_array a=signed_in(r,0),b=signed_in(r,1);
    mlx_array a_log=(r->param>=2)?make_with(MLX_FLOAT32,&r->dims[r->rank-1],1,r->seeds[2],signed_value):signed_heads(r,2);
    run_compiled(r,gdn_g_beta,true,(mlx_array[]){a_log,a,b,signed_heads(r,3)},4,r->param&1);
}

// gate: seeds[0], x: seeds[1].
// FORM: compile_swiglu seeds=2 rank=1..6 param=-
static void f_compile_swiglu(const row *r) {
    run_compiled(r,swiglu,true,(mlx_array[]){signed_in(r,0),signed_in(r,1)},2,0);
}

// FORM: compile_silu seeds=1 rank=1..6 param=-
static void f_compile_silu(const row *r) { run_compiled(r,silu_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_softplus seeds=1 rank=1..6 param=-
static void f_compile_softplus(const row *r) {
    run_compiled(r,softplus_closure,true,(mlx_array[]){signed_in(r,0)},1,0);
}

// FORM: compile_gelu seeds=1 rank=1..6 param=-
static void f_compile_gelu(const row *r) { run_compiled(r,gelu_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_gelu_approx seeds=1 rank=1..6 param=-
static void f_compile_gelu_approx(const row *r) { run_compiled(r,gelu_approx_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_gelu_fast seeds=1 rank=1..6 param=-
static void f_compile_gelu_fast(const row *r) { run_compiled(r,gelu_fast_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_geglu seeds=2 rank=1..6 param=-
static void f_compile_geglu(const row *r) {
    run_compiled(r,geglu_closure,true,(mlx_array[]){signed_in(r,0),signed_in(r,1)},2,0);
}

// FORM: compile_relu seeds=1 rank=1..1 param=-
static void f_compile_relu(const row *r) { run_compiled(r,relu_closure,true,(mlx_array[]){in_special(r,0)},1,0); }

// FORM: compile_relu2 seeds=1 rank=1..6 param=-
static void f_compile_relu2(const row *r) { run_compiled(r,relu2_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_relu6 seeds=1 rank=1..6 param=-
static void f_compile_relu6(const row *r) { run_compiled(r,relu6_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_log_sigmoid seeds=1 rank=1..6 param=-
static void f_compile_log_sigmoid(const row *r) { run_compiled(r,log_sigmoid_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_softsign seeds=1 rank=1..6 param=-
static void f_compile_softsign(const row *r) { run_compiled(r,softsign_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_mish seeds=1 rank=1..6 param=-
static void f_compile_mish(const row *r) { run_compiled(r,mish_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_hardswish seeds=1 rank=1..6 param=-
static void f_compile_hardswish(const row *r) { run_compiled(r,hardswish_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_hard_tanh seeds=1 rank=1..6 param=-
static void f_compile_hard_tanh(const row *r) { run_compiled(r,hard_tanh_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_celu1 seeds=1 rank=1..6 param=-
static void f_compile_celu1(const row *r) { run_compiled(r,celu1_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }

// FORM: compile_swiglu_f32 seeds=2 rank=1..6 param=-
static void f_compile_swiglu_f32(const row *r) {
    run_compiled(r,swiglu_f32_closure,true,(mlx_array[]){signed_in(r,0),signed_in(r,1)},2,0);
}

// Mixed-sign values in [-10, 10] so SwigluOAI exercises both clamped and unclamped regions.
static float swiglu_oai_value(size_t i,int seed) { return signed_value(i,seed)*5.0f; }

// param: 0 = default (1.702, 7.0), 1 = custom captured (1.5, 5.0), 2 = broadcast (..., 1) x (..., cols) with (1.702, 7.0).
// FORM: compile_swiglu_oai seeds=2 rank=1..6 param=0..2
static void f_compile_swiglu_oai(const row *r) {
    note_input(r,r->dt);
    swiglu_oai_cfg cfg=(r->param==1)?(swiglu_oai_cfg){1.5f,5.0f}:(swiglu_oai_cfg){1.702f,7.0f};
    int gdims[6];
    for(int d=0;d<r->rank;d++) gdims[d]=r->dims[d];
    if(r->param==2 && r->rank>=2) gdims[r->rank-1]=1;
    mlx_array gate=make_with(r->dt,gdims,r->rank,r->seeds[0],swiglu_oai_value);
    mlx_array x=make_with(r->dt,r->dims,r->rank,r->seeds[1],swiglu_oai_value);
    run_compiled_payload(r,swiglu_oai_closure,&cfg,true,(mlx_array[]){gate,x},2,0);
}

// Edge matrix (15x15 = 225): NaN/-NaN/payload NaN, -0.0/+0.0, +/-1, +/-limit, +/-(limit+-0.5), +/-inf.
// param: 0 = default (1.702, 7.0), 1 = custom captured (1.5, 5.0).
// FORM: compile_swiglu_oai_edges seeds=0 rank=1..1 param=0,1
static void f_compile_swiglu_oai_edges(const row *r) {
    note_input(r,r->dt);
    swiglu_oai_cfg cfg=(r->param==1)?(swiglu_oai_cfg){1.5f,5.0f}:(swiglu_oai_cfg){1.702f,7.0f};
    const float qnan=order_val_at(6),nnan=order_val_at(7),pnan=order_val_at(8),lim=cfg.limit;
    const float vals[15]={
        -INFINITY,-(lim+0.5f),-lim,-(lim-0.5f),-1.f,-0.f,0.f,1.f,
        lim-0.5f,lim,lim+0.5f,INFINITY,qnan,nnan,pnan
    };
    int n=r->dims[0];
    float *gv=malloc((size_t)n*sizeof(float)),*xv=malloc((size_t)n*sizeof(float));
    for(int i=0;i<n;i++){ gv[i]=vals[(i/15)%15]; xv[i]=vals[i%15]; }
    mlx_array gate=make_float_bits(r->dt,r->dims,1,gv,(size_t)n);
    mlx_array x=make_float_bits(r->dt,r->dims,1,xv,(size_t)n);
    free(gv); free(xv);
    run_compiled_payload(r,swiglu_oai_closure,&cfg,true,(mlx_array[]){gate,x},2,0);
}

typedef struct { mlx_array *w; int calls; } trace_cap_ctx;

static int trace_cap_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    trace_cap_ctx *c=(trace_cap_ctx*)payload;
    c->calls++;
    mlx_array x=mlx_array_new(),sum=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_add(&sum,x,*c->w,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(sum);
    release(sum); release(x);
    return 0;
}

typedef struct { const int *dims; int rank; mlx_dtype dt; int calls; } trace_rand_ctx;

static int trace_rand_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    trace_rand_ctx *c=(trace_rand_ctx*)payload;
    c->calls++;
    mlx_array x=mlx_array_new(),lo=mlx_array_new_float(0.0f),hi=mlx_array_new_float(1.0f);
    mlx_array empty_key=mlx_array_new(),u=mlx_array_new(),sum=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_random_uniform(&u,lo,hi,c->dims,c->rank,c->dt,empty_key,s));
    OK(mlx_add(&sum,x,u,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(sum);
    release(sum); release(u); release(empty_key); release(hi); release(lo); release(x);
    return 0;
}

// FORM: compile_trace_once seeds=1 rank=1..6 param=0..2
static void f_compile_trace_once(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0){
        float w10v[4]={10.0f,10.0f,10.0f,10.0f},w20v[4]={20.0f,20.0f,20.0f,20.0f};
        mlx_array w10=mlx_array_new_data(w10v,(int[]){4},1,MLX_FLOAT32);
        mlx_array w20=mlx_array_new_data(w20v,(int[]){4},1,MLX_FLOAT32);
        trace_cap_ctx ctx={&w10,0};
        mlx_closure eager=mlx_closure_new_func_payload(trace_cap_closure,&ctx,NULL),compiled={0};
        OK(mlx_compile(&compiled,eager,false));
        OK(mlx_closure_free(eager));
        mlx_vector_array ins=mlx_vector_array_new_value(x),o1=mlx_vector_array_new(),o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,compiled,ins));
        ctx.w=&w20;
        OK(mlx_closure_apply(&o2,compiled,ins));
        assert(ctx.calls==1);
        RUN(mlx_vector_array_get(&y,o2,0));
        OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1)); OK(mlx_vector_array_free(ins));
        OK(mlx_closure_free(compiled));
        release(w20); release(w10);
    }else if(r->param==1){
        trace_rand_ctx ctx={r->dims,r->rank,r->dt,0};
        mlx_closure eager=mlx_closure_new_func_payload(trace_rand_closure,&ctx,NULL),compiled={0};
        OK(mlx_compile(&compiled,eager,false));
        OK(mlx_closure_free(eager));
        mlx_vector_array ins=mlx_vector_array_new_value(x),o1=mlx_vector_array_new(),o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,compiled,ins));
        OK(mlx_closure_apply(&o2,compiled,ins));
        mlx_array a1=mlx_array_new(),a2=mlx_array_new(),eq=mlx_array_new();
        OK(mlx_vector_array_get(&a1,o1,0));
        OK(mlx_vector_array_get(&a2,o2,0));
        OK(mlx_array_equal(&eq,a1,a2,false,s));
        OK(mlx_array_eval(eq));
        int32_t res[2]={ctx.calls,(int32_t)(mlx_array_data_bool(eq)[0]?1:0)};
        emit_ints(r->id,res,2);
        release(eq); release(a2); release(a1);
        OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1)); OK(mlx_vector_array_free(ins));
        OK(mlx_closure_free(compiled));
    }else{
        float x1v[4]={1.0f,2.0f,3.0f,4.0f},w10v[4]={10.0f,10.0f,10.0f,10.0f},w20v[4]={20.0f,20.0f,20.0f,20.0f};
        mlx_array x1=mlx_array_new_data(x1v,(int[]){4},1,MLX_FLOAT32);
        mlx_array w10=mlx_array_new_data(w10v,(int[]){4},1,MLX_FLOAT32);
        mlx_array w20=mlx_array_new_data(w20v,(int[]){4},1,MLX_FLOAT32);
        mlx_vector_array ins=mlx_vector_array_new_value(x1);
        OK(mlx_disable_compile());
        trace_cap_ctx c1={&w10,0};
        mlx_closure e1=mlx_closure_new_func_payload(trace_cap_closure,&c1,NULL),comp1={0};
        OK(mlx_compile(&comp1,e1,false)); OK(mlx_closure_free(e1));
        mlx_vector_array d1=mlx_vector_array_new(),d2=mlx_vector_array_new();
        OK(mlx_closure_apply(&d1,comp1,ins));
        c1.w=&w20;
        OK(mlx_closure_apply(&d2,comp1,ins));
        mlx_array a_dis=mlx_array_new();
        OK(mlx_vector_array_get(&a_dis,d2,0));
        OK(mlx_array_eval(a_dis));
        int32_t dis_v=(int32_t)mlx_array_data_float32(a_dis)[0];
        OK(mlx_enable_compile());
        trace_cap_ctx c2={&w10,0};
        mlx_closure e2=mlx_closure_new_func_payload(trace_cap_closure,&c2,NULL),comp2={0};
        OK(mlx_compile(&comp2,e2,false)); OK(mlx_closure_free(e2));
        mlx_vector_array e_o1=mlx_vector_array_new(),e_o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&e_o1,comp2,ins));
        c2.w=&w20;
        OK(mlx_closure_apply(&e_o2,comp2,ins));
        mlx_array a_en=mlx_array_new();
        OK(mlx_vector_array_get(&a_en,e_o2,0));
        OK(mlx_array_eval(a_en));
        int32_t en_v=(int32_t)mlx_array_data_float32(a_en)[0];
        int32_t res[4]={c1.calls,dis_v,c2.calls,en_v};
        emit_ints(r->id,res,4);
        release(a_en); release(a_dis);
        OK(mlx_vector_array_free(e_o2)); OK(mlx_vector_array_free(e_o1)); OK(mlx_closure_free(comp2));
        OK(mlx_vector_array_free(d2)); OK(mlx_vector_array_free(d1)); OK(mlx_closure_free(comp1));
        OK(mlx_vector_array_free(ins));
        release(w20); release(w10); release(x1);
    }
    release(x);
}

typedef struct { int op_kind; mlx_dtype dt; } compile_1478_ctx;
static int compile_1478_closure(mlx_vector_array *res, const mlx_vector_array inp, void *payload) {
    const compile_1478_ctx *ctx=(const compile_1478_ctx*)payload;
    mlx_array a=mlx_array_new();
    int rc=mlx_vector_array_get(&a,inp,0);
    if(rc!=0){ release(a); return rc; }
    if(ctx->op_kind==3){
        mlx_array pair[2]={a,a};
        if(res->ctx) OK(mlx_vector_array_free(*res));
        *res=mlx_vector_array_new_data(pair,2);
        release(a);
        return 0;
    }
    mlx_array out=mlx_array_new();
    if(ctx->op_kind==0) rc=mlx_astype(&out,a,ctx->dt,s);
    else if(ctx->op_kind==1) rc=mlx_stop_gradient(&out,a,s);
    else rc=mlx_array_set(&out,a);
    release(a);
    if(rc!=0){ release(out); return rc; }
    if(res->ctx) OK(mlx_vector_array_free(*res));
    *res=mlx_vector_array_new_value(out);
    release(out);
    return 0;
}
// #1478: compiled same-dtype astype, stop_gradient, identity, and return-input-twice on
// sliced, transposed, broadcast, and reversed inputs. param = input_kind*4 + op_kind.
// FORM: compile_strided_1478 seeds=1 rank=4..4 param=0..15
static void f_compile_strided_1478(const row *r) {
    mlx_array x=in(r,0),v=mlx_array_new();
    int in_kind=r->param/4, op_kind=r->param%4;
    if(in_kind==0){
        int st[4]={0,0,1,0}, sp[4]={r->dims[0],r->dims[1],r->dims[2],r->dims[3]}, sr[4]={1,1,1,1};
        OK(mlx_slice(&v,x,st,4,sp,4,sr,4,s));
    }else if(in_kind==1){
        OK(mlx_swapaxes(&v,x,1,2,s));
    }else if(in_kind==2){
        int bshape[4]={2,r->dims[1],5,r->dims[3]};
        OK(mlx_broadcast_to(&v,x,bshape,4,s));
    }else{
        int d3=r->dims[3];
        int st[4]={0,0,0,d3-1}, sp[4]={r->dims[0],r->dims[1],r->dims[2],-(d3+1)}, sr[4]={1,1,1,-1};
        OK(mlx_slice(&v,x,st,4,sp,4,sr,4,s));
    }
    compile_1478_ctx ctx={op_kind,r->dt};
    mlx_closure eager=mlx_closure_new_func_payload(compile_1478_closure,&ctx,NULL),compiled={0};
    OK(mlx_compile(&compiled,eager,false));
    OK(mlx_closure_free(eager));
    mlx_vector_array ins=mlx_vector_array_new_value(v),o1=mlx_vector_array_new(),o2=mlx_vector_array_new();
    OK(mlx_closure_apply(&o1,compiled,ins));
    OK(mlx_closure_apply(&o2,compiled,ins));
    if(op_kind==3){
        mlx_array a10=mlx_array_new(),a11=mlx_array_new(),a20=mlx_array_new(),a21=mlx_array_new();
        mlx_array c1=mlx_array_new(),c2=mlx_array_new(),eq=mlx_array_new();
        OK(mlx_vector_array_get(&a10,o1,0)); OK(mlx_vector_array_get(&a11,o1,1));
        OK(mlx_vector_array_get(&a20,o2,0)); OK(mlx_vector_array_get(&a21,o2,1));
        mlx_array p1[2]={a10,a11}, p2[2]={a20,a21};
        mlx_vector_array v1=mlx_vector_array_new_data(p1,2), v2=mlx_vector_array_new_data(p2,2);
        OK(mlx_concatenate_axis(&c1,v1,0,s));
        OK(mlx_concatenate_axis(&c2,v2,0,s));
        OK(mlx_array_equal(&eq,c1,c2,false,s));
        OK(mlx_array_eval(eq));
        assert(mlx_array_data_bool(eq)[0]);
        RUN(mlx_array_set(&y,c1));
        release(eq); release(c2); release(c1);
        OK(mlx_vector_array_free(v2)); OK(mlx_vector_array_free(v1));
        release(a21); release(a20); release(a11); release(a10);
    }else{
        mlx_array a1=mlx_array_new(),a2=mlx_array_new(),eq=mlx_array_new();
        OK(mlx_vector_array_get(&a1,o1,0));
        OK(mlx_vector_array_get(&a2,o2,0));
        OK(mlx_array_equal(&eq,a1,a2,false,s));
        OK(mlx_array_eval(eq));
        assert(mlx_array_data_bool(eq)[0]);
        RUN(mlx_array_set(&y,a1));
        release(eq); release(a2); release(a1);
    }
    OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1)); OK(mlx_vector_array_free(ins));
    OK(mlx_closure_free(compiled));
    release(v); release(x);
}

// Class C (#1468): compiled closures with lazy/broadcast inputs & same-dtype astype / argpartition.
static int compile_gdn_safe_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    (void)payload;
    mlx_array alog=mlx_array_new(),a=mlx_array_new(),bias=mlx_array_new();
    OK(mlx_vector_array_get(&alog,in,0));
    OK(mlx_vector_array_get(&a,in,1));
    OK(mlx_vector_array_get(&bias,in,2));
    mlx_array alog_f=mlx_array_new(),ea=mlx_array_new(),ab=mlx_array_new(),pr=mlx_array_new();
    mlx_array sg=mlx_array_new(),lb=mlx_array_new_float(-5.0f),sc=mlx_array_new(),res=mlx_array_new();
    OK(mlx_astype(&alog_f,alog,MLX_FLOAT32,s));
    OK(mlx_exp(&ea,alog_f,s));
    OK(mlx_add(&ab,a,bias,s));
    OK(mlx_multiply(&pr,ea,ab,s));
    OK(mlx_sigmoid(&sg,pr,s));
    OK(mlx_multiply(&sc,lb,sg,s));
    OK(mlx_exp(&res,sc,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(res);
    release(res); release(sc); release(lb); release(sg); release(pr); release(ab); release(ea); release(alog_f);
    release(bias); release(a); release(alog);
    return 0;
}
static int compile_centered_rms_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    (void)payload;
    mlx_array x=mlx_array_new(),w=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_vector_array_get(&w,in,1));
    mlx_dtype dt=mlx_array_dtype(x);
    mlx_array xf=mlx_array_new(),sq=mlx_array_new(),v=mlx_array_new(),eps=mlx_array_new_float(1e-6f);
    mlx_array ve=mlx_array_new(),rs=mlx_array_new(),x1=mlx_array_new(),wf=mlx_array_new();
    mlx_array one=mlx_array_new_float(1.0f),w1=mlx_array_new(),x2=mlx_array_new(),res=mlx_array_new();
    OK(mlx_astype(&xf,x,MLX_FLOAT32,s));
    OK(mlx_square(&sq,xf,s));
    OK(mlx_mean_axis(&v,sq,-1,true,s));
    OK(mlx_add(&ve,v,eps,s));
    OK(mlx_rsqrt(&rs,ve,s));
    OK(mlx_multiply(&x1,xf,rs,s));
    OK(mlx_astype(&wf,w,MLX_FLOAT32,s));
    OK(mlx_add(&w1,one,wf,s));
    OK(mlx_multiply(&x2,x1,w1,s));
    OK(mlx_astype(&res,x2,dt,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(res);
    release(res); release(x2); release(w1); release(one); release(wf); release(x1); release(rs);
    release(ve); release(eps); release(v); release(sq); release(xf); release(w); release(x);
    return 0;
}
static int compile_bcast_swiglu_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    (void)payload;
    mlx_array g=mlx_array_new(),u=mlx_array_new();
    OK(mlx_vector_array_get(&g,in,0));
    OK(mlx_vector_array_get(&u,in,1));
    mlx_array gf=mlx_array_new(),uf=mlx_array_new(),sg=mlx_array_new(),gl=mlx_array_new(),res=mlx_array_new();
    OK(mlx_astype(&gf,g,MLX_FLOAT32,s));
    OK(mlx_astype(&uf,u,MLX_FLOAT32,s));
    OK(mlx_sigmoid(&sg,gf,s));
    OK(mlx_multiply(&gl,gf,sg,s));
    OK(mlx_multiply(&res,gl,uf,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(res);
    release(res); release(gl); release(sg); release(uf); release(gf); release(u); release(g);
    return 0;
}
static int compile_expert_argpart_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    (void)payload;
    mlx_array gates=mlx_array_new(),bias=mlx_array_new();
    OK(mlx_vector_array_get(&gates,in,0));
    OK(mlx_vector_array_get(&bias,in,1));
    mlx_array gf=mlx_array_new(),sc=mlx_array_new(),sc2=mlx_array_new(),neg=mlx_array_new(),inds=mlx_array_new();
    OK(mlx_astype(&gf,gates,MLX_FLOAT32,s));
    OK(mlx_sigmoid(&sc,gf,s));
    OK(mlx_add(&sc2,sc,bias,s));
    OK(mlx_negative(&neg,sc2,s));
    OK(mlx_argpartition_axis(&inds,neg,1,-1,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(inds);
    release(inds); release(neg); release(sc2); release(sc); release(gf); release(bias); release(gates);
    return 0;
}
// FORM: compile_lazy_1369 seeds=1 rank=1..4 param=0..3
static void f_compile_lazy_1369(const row *r) {
    int p=r->param;
    if(p==0) {
        mlx_array alog=mlx_array_new(),a=signed_in(r,0),bias=mlx_array_new();
        OK(mlx_zeros(&alog,(int[]){r->dims[r->rank-1]},1,MLX_FLOAT32,s));
        OK(mlx_zeros(&bias,(int[]){r->dims[r->rank-1]},1,MLX_FLOAT32,s));
        run_compiled(r,compile_gdn_safe_closure,true,(mlx_array[]){alog,a,bias},3,0);
    } else if(p==1) {
        mlx_array x=signed_in(r,0),w=mlx_array_new();
        OK(mlx_zeros(&w,(int[]){r->dims[r->rank-1]},1,MLX_FLOAT32,s));
        run_compiled(r,compile_centered_rms_closure,false,(mlx_array[]){x,w},2,0);
    } else if(p==2) {
        mlx_array g=signed_in(r,0),one=mlx_array_new_float(1.0f),u=mlx_array_new();
        OK(mlx_broadcast_to(&u,one,r->dims,r->rank,s));
        release(one);
        run_compiled(r,compile_bcast_swiglu_closure,false,(mlx_array[]){g,u},2,0);
    } else {
        mlx_array gates=signed_in(r,0),bias=mlx_array_new();
        OK(mlx_zeros(&bias,(int[]){r->dims[r->rank-1]},1,MLX_FLOAT32,s));
        run_compiled(r,compile_expert_argpart_closure,false,(mlx_array[]){gates,bias},2,0);
    }
}

// Class D2 (#1468): complex64 binary ops + unary negative (GPU).

// The row's dims with a last dim of 1, in float32.
static mlx_array row_factor(const row *r,int k) {
    int dims[6];
    for(int i=0;i<r->rank;i++) dims[i]=i==r->rank-1?1:r->dims[i];
    return make_with(MLX_FLOAT32,dims,r->rank,r->seeds[k],ramp_value);
}

// #1512. param: capped gate (0), gate with casts (1), two factors (2), one factor (3); 4..7 are the same, shapeless.
// FORM: compile_chains_1512 seeds=3 rank=2..4 param=0..7
static void f_compile_chains_1512(const row *r) {
    bool shapeless=r->param>=4;
    mlx_array cap=make_with(MLX_FLOAT32,(int[]){1},1,r->seeds[2],ramp_value);
    if(r->param%4==0) {
        run_compiled(r,capped_gate,shapeless,(mlx_array[]){signed_in(r,0),row_factor(r,2),cap,signed_in(r,1)},4,0);
    } else if(r->param%4==1) {
        release(cap);
        run_compiled(r,gated_cast,shapeless,(mlx_array[]){signed_in(r,0),signed_in(r,1)},2,0);
    } else if(r->param%4==2) {
        run_compiled(r,scale_twice,shapeless,(mlx_array[]){signed_in(r,0),row_factor(r,1),cap},3,0);
    } else {
        release(cap);
        run_compiled(r,scale_once,shapeless,(mlx_array[]){signed_in(r,0),row_factor(r,1)},2,0);
    }
}

// Weights that keep the values of 32 blocks in range.
static float small_value(size_t i,int seed) { return signed_value(i,seed)/4; }

// param: the number of blocks; negative: the value that goes into the last block, which is a result too.
// FORM: compile_gelu_blocks seeds=2 rank=2..2 param=1,3,8,32,-3,-8,-32
static void f_compile_gelu_blocks(const row *r) {
    blocks_cfg cfg={r->param<0?-r->param:r->param,r->param<0};
    int n=r->dims[1];
    mlx_array w=make_with(r->dt,(int[]){n,n},2,r->seeds[1],small_value);
    run_compiled_payload(r,gelu_blocks,&cfg,false,(mlx_array[]){signed_in(r,0),w},2,r->param<0);
}

// Traces a shapeless function with the row's shape and emits its result for the reversed shape.
static void run_shapeless(const row *r,int (*fn)(mlx_vector_array*,const mlx_vector_array,void*)) {
    int dims[6];
    for(int i=0;i<r->rank;i++) dims[i]=r->dims[r->rank-1-i];
    mlx_array a=signed_in(r,0),b=make_with(r->dt,dims,r->rank,r->seeds[1],signed_value);
    mlx_closure eager=mlx_closure_new_func_payload(fn,NULL,NULL),compiled={0};
    OK(mlx_compile(&compiled,eager,true));
    OK(mlx_closure_free(eager));
    mlx_vector_array first=mlx_vector_array_new_value(a),second=mlx_vector_array_new_value(b),out=mlx_vector_array_new();
    OK(mlx_closure_apply(&out,compiled,first));
    OK(mlx_closure_apply(&out,compiled,second));
    RUN(mlx_vector_array_get(&y,out,0));
    OK(mlx_vector_array_free(out)); OK(mlx_vector_array_free(second)); OK(mlx_vector_array_free(first));
    OK(mlx_closure_free(compiled));
    release(b); release(a);
}

// param: mean (0), var (1), std (2), flatten (3), cumsum without an axis (4), reshape to the traced shape (5); roll, which MLX
// refuses at the first call (6).
// FORM: compile_shapeless seeds=2 rank=2..2 param=0..6
static void f_compile_shapeless(const row *r) {
    if(r->param==0) run_shapeless(r,mean_last);
    else if(r->param==1) run_shapeless(r,var_first);
    else if(r->param==2) run_shapeless(r,std_last);
    else if(r->param==3) run_shapeless(r,flatten_all);
    else if(r->param==4) run_shapeless(r,cumsum_all);
    else if(r->param==5) run_shapeless(r,reshape_same);
    else {
        mlx_array a=signed_in(r,0);
        mlx_closure eager=mlx_closure_new_func_payload(roll_all,NULL,NULL),compiled={0};
        OK(mlx_compile(&compiled,eager,true));
        mlx_vector_array args=mlx_vector_array_new_value(a),out=mlx_vector_array_new();
        REFUSAL(mlx_closure_apply(&out,compiled,args));
        OK(mlx_vector_array_free(out)); OK(mlx_vector_array_free(args));
        OK(mlx_closure_free(compiled)); OK(mlx_closure_free(eager));
        release(a);
    }
}

// param: whole slice (0), view as the same dtype (1), topk of everything (2), flip (3) and roll (4) without axes, edge pad
// without widths (5), diag of a matrix (6), split in one part (7), unstack of one (8), dense meshgrid (9).
// FORM: compile_shapeless_accepts seeds=2 rank=2..2 param=0..9
static void f_compile_shapeless_accepts(const row *r) {
    if(r->param==0) run_shapeless(r,slice_whole);
    else if(r->param==1) run_shapeless(r,view_same);
    else if(r->param==2) run_shapeless(r,topk_whole);
    else if(r->param==3) run_shapeless(r,flip_nothing);
    else if(r->param==4) run_shapeless(r,roll_nothing);
    else if(r->param==5) run_shapeless(r,pad_nothing);
    else if(r->param==6) run_shapeless(r,diag_of_matrix);
    else if(r->param==7) run_shapeless(r,split_in_one);
    else if(r->param==8) run_shapeless(r,unstack_one);
    else run_shapeless(r,meshgrid_dense);
}

// param: the result to emit, the broadcast (0) or what reads it (1).
// FORM: compile_broadcast_result seeds=1 rank=2..2 param=0,1
static void f_compile_broadcast_result(const row *r) {
    run_compiled(r,broadcast_and_reader,false,(mlx_array[]){signed_in(r,0)},1,r->param);
}

// The result of the second call, which can come before Quicksilver has the group's kernel, or of one after it.
// param: +0 the second call, +1 a call two seconds later. broadcast_to with a shape of its own, shapeless (0, 1) and not (2, 3);
// the same in silu, not shapeless (4, 5); the result that does not read the larger argument, shapeless (6, 7).
// FORM: compile_group_shape seeds=2 rank=2..2 param=0..7
static void f_compile_group_shape(const row *r) {
    mlx_array x=signed_in(r,0),z=signed_in(r,1),small=make_with(r->dt,(int[]){1,r->dims[1]},2,r->seeds[0],signed_value);
    mlx_closure eager={0},compiled={0};
    bool shapeless=r->param<2||r->param>5;
    if(r->param<4) eager=mlx_closure_new_func_payload(fixed_broadcast_chain,NULL,NULL);
    else if(r->param<6) eager=mlx_closure_new_func_payload(silu_of_broadcast,NULL,NULL);
    else eager=mlx_closure_new_func_payload(two_results,NULL,NULL);
    OK(mlx_compile(&compiled,eager,shapeless));
    mlx_vector_array first=mlx_vector_array_new_data((mlx_array[]){x,z},r->param<6?1:2);
    mlx_vector_array then=mlx_vector_array_new_data((mlx_array[]){small,z},r->param<6?1:2),out=mlx_vector_array_new();
    OK(mlx_closure_apply(&out,compiled,first));
    if(r->param&1) sleep(2);
    OK(mlx_closure_apply(&out,compiled,then));
    RUN(mlx_vector_array_get(&y,out,0));
    OK(mlx_vector_array_free(out)); OK(mlx_vector_array_free(then)); OK(mlx_vector_array_free(first));
    OK(mlx_closure_free(compiled)); OK(mlx_closure_free(eager));
    release(small); release(z); release(x);
}

// b = a + 1 is captured. param: b is not evaluated, which MLX refuses (0); what was made from b is evaluated (1).
// FORM: compile_captured seeds=1 rank=1..2 param=0,1
static void f_compile_captured(const row *r) {
    mlx_array a=signed_in(r,0),one=scalar_of(r->dt,1),b=mlx_array_new(),c=mlx_array_new();
    OK(mlx_add(&b,a,one,s));
    OK(mlx_multiply(&c,b,b,s));
    if(r->param==1) OK(mlx_array_eval(c));
    mlx_closure eager=mlx_closure_new_func_payload(adds_captured,&b,NULL),compiled={0};
    OK(mlx_compile(&compiled,eager,false));
    mlx_vector_array args=mlx_vector_array_new_value(a),out=mlx_vector_array_new();
    if(r->param==0) REFUSAL(mlx_closure_apply(&out,compiled,args));
    else {
        OK(mlx_closure_apply(&out,compiled,args));
        RUN(mlx_vector_array_get(&y,out,0));
    }
    OK(mlx_vector_array_free(out)); OK(mlx_vector_array_free(args));
    OK(mlx_closure_free(compiled)); OK(mlx_closure_free(eager));
    release(c); release(b); release(one); release(a);
}

typedef struct { int calls; int kind; } shapeless_1484_ctx;

static int shapeless_scan_1484(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    shapeless_1484_ctx *c=(shapeless_1484_ctx*)payload;
    c->calls++;
    mlx_array x=mlx_array_new(),o1=mlx_array_new(),o2=mlx_array_new(),o3=mlx_array_new(),o4=mlx_array_new(),o5=mlx_array_new();
    mlx_array s1=mlx_array_new(),s2=mlx_array_new(),s3=mlx_array_new(),s4=mlx_array_new();
    mlx_optional_dtype no_dt={0};
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_cumsum_axis(&o1,x,1,false,true,no_dt,s));
    OK(mlx_cumprod_axis(&o2,x,1,false,true,no_dt,s));
    OK(mlx_cummax_axis(&o3,x,1,false,true,s));
    OK(mlx_cummin_axis(&o4,x,1,false,true,s));
    OK(mlx_logcumsumexp_axis(&o5,x,1,false,true,s));
    OK(mlx_add(&s1,o1,o2,s));
    OK(mlx_add(&s2,s1,o3,s));
    OK(mlx_add(&s3,s2,o4,s));
    OK(mlx_add(&s4,s3,o5,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(s4);
    release(s4); release(s3); release(s2); release(s1);
    release(o5); release(o4); release(o3); release(o2); release(o1); release(x);
    return 0;
}

static int shapeless_unflatten_1484(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    shapeless_1484_ctx *c=(shapeless_1484_ctx*)payload;
    c->calls++;
    mlx_array x=mlx_array_new(),u=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    int rc=mlx_unflatten(&u,x,-1,(int[]){2,-1},2,s);
    release(x);
    if(rc!=0){ release(u); return rc; }
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(u);
    release(u);
    return 0;
}

static int shapeless_reduce_1484(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    shapeless_1484_ctx *c=(shapeless_1484_ctx*)payload;
    c->calls++;
    mlx_array x=mlx_array_new(),r1=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    if(c->kind==0) OK(mlx_sum_axis(&r1,x,1,false,s));
    else OK(mlx_all(&r1,x,false,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(r1);
    release(r1); release(x);
    return 0;
}

static int shapeless_reshape_1484(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    shapeless_1484_ctx *c=(shapeless_1484_ctx*)payload;
    c->calls++;
    mlx_array x=mlx_array_new(),r1=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    int rc=(c->kind==0)
        ? mlx_reshape(&r1,x,(int[]){6,-1},2,s)
        : mlx_reshape(&r1,x,(int[]){2,3},2,s);
    release(x);
    if(rc!=0){ release(r1); return rc; }
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(r1);
    release(r1);
    return 0;
}

static int shapeless_mean_var_1484(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    shapeless_1484_ctx *c=(shapeless_1484_ctx*)payload;
    c->calls++;
    mlx_array x=mlx_array_new(),r1=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    if(c->kind==0) OK(mlx_mean_axis(&r1,x,-1,false,s));
    else OK(mlx_var_axis(&r1,x,-1,false,1,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(r1);
    release(r1); release(x);
    return 0;
}

static int shapeless_flatten_cumsum_1484(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    shapeless_1484_ctx *c=(shapeless_1484_ctx*)payload;
    c->calls++;
    mlx_array x=mlx_array_new(),fl=mlx_array_new(),r1=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_flatten(&fl,x,0,-1,s));
    OK(mlx_cumsum(&r1,fl,false,true,(mlx_optional_dtype){0},s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(r1);
    release(r1); release(fl); release(x);
    return 0;
}

typedef struct { mlx_array cap; } uncaptured_1484_ctx;

static int uncaptured_1484_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    uncaptured_1484_ctx *c=(uncaptured_1484_ctx*)payload;
    mlx_array x=mlx_array_new(),sum=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    int rc=mlx_add(&sum,x,c->cap,s);
    release(x);
    if(rc!=0){ release(sum); return rc; }
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(sum);
    release(sum);
    return 0;
}

static int double_const_1484_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    (void)payload;
    mlx_array x=mlx_array_new(),sq=mlx_array_new(),res=mlx_array_new();
    mlx_array c=mlx_array_new_double(1.0 + 2.220446049250313e-16);
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_multiply(&sq,x,x,cpu_s));
    OK(mlx_multiply(&res,sq,c,cpu_s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(res);
    release(res); release(sq); release(c); release(x);
    return 0;
}

// #1484 / #1506: shapeless compile for scan/unflatten/reduce/reshape/mean/var/flatten + uncaptured/detachment + f64 constant.
// FORM: compile_shapeless_1484 seeds=0 rank=1..3 param=0..10
static void f_compile_shapeless_1484(const row *r) {
    if(r->param==0) {
        shapeless_1484_ctx ctx={0,0};
        mlx_closure eager=mlx_closure_new_func_payload(shapeless_scan_1484,&ctx,NULL),comp={0};
        OK(mlx_compile(&comp,eager,true)); OK(mlx_closure_free(eager));
        mlx_array a1=make(MLX_FLOAT32,(int[]){2,3},2,11),a2=make(MLX_FLOAT32,(int[]){4,5},2,17);
        mlx_vector_array i1=mlx_vector_array_new_value(a1),i2=mlx_vector_array_new_value(a2);
        mlx_vector_array o1=mlx_vector_array_new(),o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,comp,i1));
        OK(mlx_closure_apply(&o2,comp,i2));
        assert(ctx.calls==1);
        RUN(mlx_vector_array_get(&y,o2,0));
        OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1));
        OK(mlx_vector_array_free(i2)); OK(mlx_vector_array_free(i1));
        OK(mlx_closure_free(comp)); release(a2); release(a1);
    } else if(r->param==1) {
        shapeless_1484_ctx ctx={0,0};
        mlx_closure eager=mlx_closure_new_func_payload(shapeless_unflatten_1484,&ctx,NULL),comp={0};
        OK(mlx_compile(&comp,eager,true)); OK(mlx_closure_free(eager));
        mlx_array a1=make(MLX_FLOAT32,(int[]){2,8},2,11),a2=make(MLX_FLOAT32,(int[]){3,12},2,17);
        mlx_array bad=make(MLX_FLOAT32,(int[]){2,5},2,19);
        mlx_vector_array i1=mlx_vector_array_new_value(a1),i2=mlx_vector_array_new_value(a2),ib=mlx_vector_array_new_value(bad);
        mlx_vector_array o1=mlx_vector_array_new(),o2=mlx_vector_array_new(),ob=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,comp,i1));
        OK(mlx_closure_apply(&o2,comp,i2));
        assert(ctx.calls==1);
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int bad_rc=mlx_closure_apply(&ob,comp,ib);
        mlx_set_error_handler(report_error,NULL,NULL);
        assert(bad_rc!=0);
        RUN(mlx_vector_array_get(&y,o2,0));
        OK(mlx_vector_array_free(ob)); OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1));
        OK(mlx_vector_array_free(ib)); OK(mlx_vector_array_free(i2)); OK(mlx_vector_array_free(i1));
        OK(mlx_closure_free(comp)); release(bad); release(a2); release(a1);
    } else if(r->param==2) {
        shapeless_1484_ctx ctx={0,0};
        mlx_closure eager=mlx_closure_new_func_payload(shapeless_reduce_1484,&ctx,NULL),comp={0};
        OK(mlx_compile(&comp,eager,true)); OK(mlx_closure_free(eager));
        mlx_array a1=make(MLX_FLOAT32,(int[]){2,3},2,11),a2=make(MLX_FLOAT32,(int[]){4,1},2,17);
        mlx_vector_array i1=mlx_vector_array_new_value(a1),i2=mlx_vector_array_new_value(a2);
        mlx_vector_array o1=mlx_vector_array_new(),o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,comp,i1));
        OK(mlx_closure_apply(&o2,comp,i2));
        assert(ctx.calls==1);
        RUN(mlx_vector_array_get(&y,o2,0));
        OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1));
        OK(mlx_vector_array_free(i2)); OK(mlx_vector_array_free(i1));
        OK(mlx_closure_free(comp)); release(a2); release(a1);
    } else if(r->param==3) {
        shapeless_1484_ctx ctx={0,0};
        mlx_closure eager=mlx_closure_new_func_payload(shapeless_reshape_1484,&ctx,NULL),comp={0};
        OK(mlx_compile(&comp,eager,true)); OK(mlx_closure_free(eager));
        mlx_array a1=make(MLX_FLOAT32,(int[]){2,3,4},3,11),a2=make(MLX_FLOAT32,(int[]){3,4,2},3,17);
        mlx_array bad=make(MLX_FLOAT32,(int[]){5,5},2,19);
        mlx_vector_array i1=mlx_vector_array_new_value(a1),i2=mlx_vector_array_new_value(a2),ib=mlx_vector_array_new_value(bad);
        mlx_vector_array o1=mlx_vector_array_new(),o2=mlx_vector_array_new(),ob=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,comp,i1));
        OK(mlx_closure_apply(&o2,comp,i2));
        assert(ctx.calls==1);
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int bad_rc=mlx_closure_apply(&ob,comp,ib);
        mlx_set_error_handler(report_error,NULL,NULL);
        assert(bad_rc!=0);
        RUN(mlx_vector_array_get(&y,o2,0));
        OK(mlx_vector_array_free(ob)); OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1));
        OK(mlx_vector_array_free(ib)); OK(mlx_vector_array_free(i2)); OK(mlx_vector_array_free(i1));
        OK(mlx_closure_free(comp)); release(bad); release(a2); release(a1);
    } else if(r->param==4) {
        mlx_array base=make(MLX_FLOAT32,(int[]){4},1,11),one=mlx_array_new_float(1.0f),uneval=mlx_array_new();
        OK(mlx_add(&uneval,base,one,s));
        uncaptured_1484_ctx ctx={uneval};
        mlx_closure eager=mlx_closure_new_func_payload(uncaptured_1484_closure,&ctx,NULL),comp={0};
        OK(mlx_compile(&comp,eager,false)); OK(mlx_closure_free(eager));
        mlx_vector_array ins=mlx_vector_array_new_value(base),outs=mlx_vector_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int rc=mlx_closure_apply(&outs,comp,ins);
        mlx_set_error_handler(report_error,NULL,NULL);
        int32_t res[1]={rc!=0?1:0};
        emit_ints(r->id,res,1);
        OK(mlx_vector_array_free(outs)); OK(mlx_vector_array_free(ins));
        OK(mlx_closure_free(comp)); release(uneval); release(one); release(base);
    } else if(r->param==5) {
        note_input(r,MLX_FLOAT64);
        double xv[1]={1.0};
        mlx_array x=mlx_array_new_data(xv,(int[]){1},1,MLX_FLOAT64);
        mlx_closure eager=mlx_closure_new_func_payload(double_const_1484_closure,NULL,NULL),comp={0};
        OK(mlx_compile(&comp,eager,false)); OK(mlx_closure_free(eager));
        mlx_vector_array ins=mlx_vector_array_new_value(x),outs=mlx_vector_array_new();
        OK(mlx_closure_apply(&outs,comp,ins));
        RUN(mlx_vector_array_get(&y,outs,0));
        OK(mlx_vector_array_free(outs)); OK(mlx_vector_array_free(ins));
        OK(mlx_closure_free(comp)); release(x);
    } else if(r->param==6 || r->param==7) {
        shapeless_1484_ctx ctx={0, r->param==6 ? 0 : 1};
        mlx_closure eager=mlx_closure_new_func_payload(shapeless_mean_var_1484,&ctx,NULL),comp={0};
        OK(mlx_compile(&comp,eager,true)); OK(mlx_closure_free(eager));
        mlx_array a1=make(MLX_FLOAT32,(int[]){2,4},2,11),a2=make(MLX_FLOAT32,(int[]){2,8},2,17);
        mlx_vector_array i1=mlx_vector_array_new_value(a1),i2=mlx_vector_array_new_value(a2);
        mlx_vector_array o1=mlx_vector_array_new(),o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,comp,i1));
        OK(mlx_closure_apply(&o2,comp,i2));
        assert(ctx.calls==1);
        RUN(mlx_vector_array_get(&y,o2,0));
        OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1));
        OK(mlx_vector_array_free(i2)); OK(mlx_vector_array_free(i1));
        OK(mlx_closure_free(comp)); release(a2); release(a1);
    } else if(r->param==8) {
        shapeless_1484_ctx ctx={0,0};
        mlx_closure eager=mlx_closure_new_func_payload(shapeless_flatten_cumsum_1484,&ctx,NULL),comp={0};
        OK(mlx_compile(&comp,eager,true)); OK(mlx_closure_free(eager));
        mlx_array a1=make(MLX_FLOAT32,(int[]){2,3},2,11),a2=make(MLX_FLOAT32,(int[]){4,4},2,17);
        mlx_vector_array i1=mlx_vector_array_new_value(a1),i2=mlx_vector_array_new_value(a2);
        mlx_vector_array o1=mlx_vector_array_new(),o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,comp,i1));
        OK(mlx_closure_apply(&o2,comp,i2));
        assert(ctx.calls==1);
        RUN(mlx_vector_array_get(&y,o2,0));
        OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1));
        OK(mlx_vector_array_free(i2)); OK(mlx_vector_array_free(i1));
        OK(mlx_closure_free(comp)); release(a2); release(a1);
    } else if(r->param==9) {
        shapeless_1484_ctx ctx={0,1};
        mlx_closure eager=mlx_closure_new_func_payload(shapeless_reshape_1484,&ctx,NULL),comp={0};
        OK(mlx_compile(&comp,eager,true)); OK(mlx_closure_free(eager));
        mlx_array a1=make(MLX_FLOAT32,(int[]){2,3},2,11),a2=make(MLX_FLOAT32,(int[]){3,2},2,17);
        mlx_vector_array i1=mlx_vector_array_new_value(a1),i2=mlx_vector_array_new_value(a2);
        mlx_vector_array o1=mlx_vector_array_new(),o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,comp,i1));
        OK(mlx_closure_apply(&o2,comp,i2));
        assert(ctx.calls==1);
        RUN(mlx_vector_array_get(&y,o2,0));
        OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1));
        OK(mlx_vector_array_free(i2)); OK(mlx_vector_array_free(i1));
        OK(mlx_closure_free(comp)); release(a2); release(a1);
    } else {
        mlx_array base=make(MLX_FLOAT32,(int[]){4},1,11),one=mlx_array_new_float(1.0f),two=mlx_array_new_float(2.0f);
        mlx_array mid=mlx_array_new(),leaf=mlx_array_new();
        OK(mlx_add(&mid,base,one,s));
        OK(mlx_multiply(&leaf,mid,two,s));
        OK(mlx_array_eval(leaf));
        uncaptured_1484_ctx ctx={mid};
        mlx_closure eager=mlx_closure_new_func_payload(uncaptured_1484_closure,&ctx,NULL),comp={0};
        OK(mlx_compile(&comp,eager,false)); OK(mlx_closure_free(eager));
        mlx_vector_array ins=mlx_vector_array_new_value(base),outs=mlx_vector_array_new();
        OK(mlx_closure_apply(&outs,comp,ins));
        RUN(mlx_vector_array_get(&y,outs,0));
        OK(mlx_vector_array_free(outs)); OK(mlx_vector_array_free(ins));
        OK(mlx_closure_free(comp)); release(leaf); release(mid); release(two); release(one); release(base);
    }
}

static int slice_update_zeros_1mib_1533_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    (void)payload;
    mlx_array patch=mlx_array_new(), z=mlx_array_new(), upd=mlx_array_new(), win=mlx_array_new();
    OK(mlx_vector_array_get(&patch,in,0));
    OK(mlx_zeros(&z,(int[]){1,8,512,128},4,MLX_FLOAT16,s));
    OK(mlx_slice_update(&upd,z,patch,(int[]){0,0,0,0},4,(int[]){1,8,2,128},4,(int[]){1,1,1,1},4,s));
    OK(mlx_slice(&win,upd,(int[]){0,0,0,0},4,(int[]){1,2,4,8},4,(int[]){1,1,1,1},4,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(win);
    release(win); release(upd); release(z); release(patch);
    return 0;
}

// FORM: compile_slice_update_zeros_1533 seeds=1 rank=4..4 param=-
static void f_compile_slice_update_zeros_1533(const row *r) {
    mlx_array patch=in(r,0);
    mlx_closure eager=mlx_closure_new_func_payload(slice_update_zeros_1mib_1533_closure,NULL,NULL),comp={0};
    OK(mlx_compile(&comp,eager,false)); OK(mlx_closure_free(eager));
    mlx_vector_array ins=mlx_vector_array_new_value(patch),outs=mlx_vector_array_new();
    OK(mlx_closure_apply(&outs,comp,ins));
    RUN(mlx_vector_array_get(&y,outs,0));
    OK(mlx_vector_array_free(outs)); OK(mlx_vector_array_free(ins));
    OK(mlx_closure_free(comp)); release(patch);
}
