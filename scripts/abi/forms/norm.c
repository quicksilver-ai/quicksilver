// Parity forms for norm (included via forms.inc; metadata parsed by parity.py).

// FORM: softmax_axes seeds=1 rank=2..2 param=-
X_FORM(f_softmax_axes,mlx_softmax_axes(&y,x,axis1,1,true,s))

// FORM: layer_norm seeds=1 rank=1..6 param=-
X_FORM(f_layer_norm,mlx_fast_layer_norm(&y,x,none,none,1e-5f,s))

// x: (rows, cols) seeds[0], with row 2 constant 3.3f when rows >= 3 to exercise the var+eps floor;
// weight, bias: (cols) seeds[1], seeds[2].
// FORM: layer_norm_affine seeds=3 rank=2..2 param=-
static void f_layer_norm_affine(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    size_t n=(size_t)rows*(size_t)cols;
    unsigned char *xdata=malloc(n*4);
    for(int rr=0;rr<rows;rr++) {
        for(int c=0;c<cols;c++) {
            size_t idx=(size_t)rr*(size_t)cols+(size_t)c;
            float v=(rr==2) ? 3.3f : ramp_value(idx,r->seeds[0]);
            if(r->dt==MLX_FLOAT32) ((float*)xdata)[idx]=v;
            else if(r->dt==MLX_FLOAT16) ((_Float16*)xdata)[idx]=(_Float16)v;
            else ((uint16_t*)xdata)[idx]=bf16_bits(v);
        }
    }
    mlx_array x=mlx_array_new_data(xdata,r->dims,2,r->dt);
    free(xdata);
    mlx_array w=RAMP(r->dt,r->seeds[1],cols),b=RAMP(r->dt,r->seeds[2],cols);
    RUN(mlx_fast_layer_norm(&y,x,w,b,1e-5f,s));
    release(x); release(w); release(b);
}

// Extended LayerNorm coverage (Stock MLX layer_norm.metal):
// param 0 = weight-only, 1 = bias-only, 2 = bias-only mixed dtype (f32 bias, verifies fast.cpp:337),
// 3 = strided 1D w+b (offset 1, step 2), 4 = transposed non-contiguous 2D x, 5 = mixed affine (f32 w).
static float rms_sensitive_value(size_t i, int seed);

// FORM: layer_norm_ext seeds=3 rank=2..2 param=0..5
static void f_layer_norm_ext(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    int tdims[2]={cols,rows};
    mlx_array x=none,w=none,b=none;
    if(r->param==4) {
        mlx_array x_raw=make_with(r->dt,tdims,2,r->seeds[0],rms_sensitive_value);
        x=mlx_array_new();
        OK(mlx_transpose(&x,x_raw,s));
        release(x_raw);
    } else {
        x=make_with(r->dt,r->dims,2,r->seeds[0],rms_sensitive_value);
    }
    if(r->param==0) {
        w=make_with(r->dt,&cols,1,r->seeds[1],rms_sensitive_value);
    } else if(r->param==1) {
        b=make_with(r->dt,&cols,1,r->seeds[2],rms_sensitive_value);
    } else if(r->param==2) {
        b=make_with(MLX_FLOAT32,&cols,1,r->seeds[2],rms_sensitive_value);
    } else if(r->param==3) {
        int n2=2*cols+1;
        mlx_array w_raw=make_with(r->dt,&n2,1,r->seeds[1],rms_sensitive_value);
        mlx_array b_raw=make_with(r->dt,&n2,1,r->seeds[2],rms_sensitive_value);
        w=mlx_array_new(); b=mlx_array_new();
        OK(mlx_slice(&w,w_raw,(int[]){1},1,(int[]){n2},1,(int[]){2},1,s));
        OK(mlx_slice(&b,b_raw,(int[]){1},1,(int[]){n2},1,(int[]){2},1,s));
        release(w_raw); release(b_raw);
    } else if(r->param==4) {
        w=make_with(r->dt,&cols,1,r->seeds[1],rms_sensitive_value);
        b=make_with(r->dt,&cols,1,r->seeds[2],rms_sensitive_value);
    } else if(r->param==5) {
        w=make_with(MLX_FLOAT32,&cols,1,r->seeds[1],rms_sensitive_value);
        b=make_with(r->dt,&cols,1,r->seeds[2],rms_sensitive_value);
    } else {
        exit(3);
    }
    RUN(mlx_fast_layer_norm(&y,x,w,b,1e-5f,s));
    release(x);
    if(r->param!=1 && r->param!=2) release(w);
    if(r->param!=0) release(b);
}

// FORM: cross_entropy_refusals seeds=0 rank=0..0 param=-
static void f_cross_entropy_refusals(const row *r) {
    mlx_array l=RAMP(MLX_FLOAT32,5,3,4),t=RAMP(MLX_INT32,5,3),t2=RAMP(MLX_INT32,5,4),tf=RAMP(MLX_FLOAT32,5,3),tb=RAMP(MLX_BOOL,5,3),li=RAMP(MLX_INT32,5,3,4),z=mlx_array_new_float(1);
    mlx_array e=mlx_array_new_data(&(float){0},(int[]){3,0},2,MLX_FLOAT32),out=mlx_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t v[6]={mlx_fast_cross_entropy(&out,l,t2,s)!=0,mlx_fast_cross_entropy(&out,l,tf,s)!=0,mlx_fast_cross_entropy(&out,l,tb,s)!=0,
                  mlx_fast_cross_entropy(&out,li,t,s)!=0,mlx_fast_cross_entropy(&out,z,t,s)!=0,0};
    v[5]=mlx_fast_cross_entropy(&out,e,t,s)!=0||mlx_array_eval(out)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,v,6);
    release(l); release(t); release(t2); release(tf); release(tb); release(li); release(z); release(e); release(out);
}

// fast cross_entropy. param: 0 int32 targets; 1 negative targets; 2 uint8; 3 int64; 4 transposed
// logits and targets; 5 broadcast rows; 6 a 1-D input.
// FORM: cross_entropy seeds=1 rank=0..2 param=0..6
static void f_cross_entropy(const row *r) {
    int p=r->param;
    note_input(r,r->dt);
    int nd=r->rank,cols=r->dims[nd-1],rows=nd>1 ? r->dims[0] : 1,b[2]={p==5 ? 1 : rows,cols};
    if(p==4) { b[0]=cols; b[1]=rows; }
    size_t n=(size_t)b[0]*(size_t)b[1];
    float *vals=malloc(n*sizeof(float));
    for(size_t i=0;i<n;i++) vals[i]=(float)(hashed_bits((int)i,r->seeds[0])%4001)/256.f-8.f;
    mlx_array x=make_float_bits(r->dt,nd>1 ? b : &cols,nd,vals,n),v=mlx_array_new();
    free(vals);
    if(p==4) OK(mlx_transpose(&v,x,s));
    else if(p==5) OK(mlx_broadcast_to(&v,x,r->dims,2,s));
    else OK(mlx_array_set(&v,x));
    int step=p==4 ? 2 : 1;
    int64_t *t64=calloc((size_t)(rows*step),8); int32_t *t32=calloc((size_t)(rows*step),4); uint8_t *t8=calloc((size_t)(rows*step),1);
    for(int i=0;i<rows*step;i++) { t32[i]=(i*37+3)%cols-(p==1 ? cols : 0); t64[i]=t32[i]; t8[i]=(uint8_t)(t32[i]%(cols<200 ? cols : 200)); }
    int trank=nd-1;
    mlx_array t=p==2 ? mlx_array_new_data(t8,&rows,trank,MLX_UINT8) : p==3 ? mlx_array_new_data(t64,&rows,trank,MLX_INT64) : mlx_array_new_data(t32,(int[]){rows*step},trank,MLX_INT32);
    free(t64); free(t32); free(t8);
    if(p==4) OK(mlx_slice(&t,t,(int[]){0},1,(int[]){2*rows},1,(int[]){2},1,s));
    RUN(mlx_fast_cross_entropy(&y,v,t,s));
    release(x); release(v); release(t);
}

// x: (B,H,T,D) seeds[0]; weight: (D) seeds[1].
// FORM: rms_norm seeds=2 rank=4..4 param=-
static void f_rms_norm(const row *r) {
    mlx_array x=in(r,0),w=RAMP(r->dt,r->seeds[1],r->dims[3]);
    RUN(mlx_fast_rms_norm(&y,x,w,1e-5f,s));
    release(x); release(w);
}

// Non-dyadic, mixed-sign, multi-scale host values sensitive to f32 accumulation and w*(x*inv_rms) reassociation.
static float rms_sensitive_value(size_t i,int seed) {
    float sign=((i+(size_t)seed)&1u) ? -1.f : 1.f;
    float mant=1.f+(float)(((int64_t)i*seed+13)%97)/37.f;
    float scale=(float)(1u<<(((unsigned)i*3u+(unsigned)seed)%7u))/8.f;
    return sign*mant*scale;
}

// The rms_norm_mlx forms take eps = 10^-param.
static float rms_eps(const row *r) { return r->param==6 ? 1e-6f : 1e-5f; }

// x: the row (seeds[0]); weight: (last dim) of dtype wdt (seeds[1]) when weighted, else none.
static void rms_mlx(const row *r,bool weighted,mlx_dtype wdt) {
    note_input(r,r->dt);
    mlx_array x=make_with(r->dt,r->dims,r->rank,r->seeds[0],rms_sensitive_value),w=none;
    int h=r->dims[r->rank-1];
    if(weighted) w=make_with(wdt,&h,1,r->seeds[1],rms_sensitive_value);
    RUN(mlx_fast_rms_norm(&y,x,w,rms_eps(r),s));
    release(x);
    if(weighted) release(w);
}

// FORM: rms_norm_mlx_w seeds=2 rank=2..4 param=5,6
static void f_rms_norm_mlx_w(const row *r) { rms_mlx(r,true,r->dt); }

// FORM: rms_norm_mlx_nw seeds=1 rank=2..4 param=5,6
static void f_rms_norm_mlx_nw(const row *r) { rms_mlx(r,false,r->dt); }

// FORM: rms_norm_w32 seeds=2 rank=2..4 param=5,6
static void f_rms_norm_w32(const row *r) { rms_mlx(r,true,MLX_FLOAT32); }

// Extended RMSNorm coverage (Stock MLX rms_norm.metal):
// param 0 = strided 1D w (offset 1, step 2), 1 = transposed non-contiguous 2D x,
// 2 = broadcast 1D w (w_stride=0).
// FORM: rms_norm_ext seeds=2 rank=2..2 param=0..2
static void f_rms_norm_ext(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    int tdims[2]={cols,rows};
    mlx_array x=none,w=none;
    if(r->param==1) {
        mlx_array x_raw=make_with(r->dt,tdims,2,r->seeds[0],rms_sensitive_value);
        x=mlx_array_new();
        OK(mlx_transpose(&x,x_raw,s));
        release(x_raw);
        w=make_with(r->dt,&cols,1,r->seeds[1],rms_sensitive_value);
    } else {
        x=make_with(r->dt,r->dims,2,r->seeds[0],rms_sensitive_value);
        if(r->param==0) {
            int n2=2*cols+1;
            mlx_array w_raw=make_with(r->dt,&n2,1,r->seeds[1],rms_sensitive_value);
            w=mlx_array_new();
            OK(mlx_slice(&w,w_raw,(int[]){1},1,(int[]){n2},1,(int[]){2},1,s));
            release(w_raw);
        } else if(r->param==2) {
            int one=1;
            mlx_array w_raw=make_with(r->dt,&one,1,r->seeds[1],rms_sensitive_value);
            w=mlx_array_new();
            OK(mlx_broadcast_to(&w,w_raw,&cols,1,s));
            release(w_raw);
        } else {
            exit(3);
        }
    }
    RUN(mlx_fast_rms_norm(&y,x,w,1e-5f,s));
    release(x); release(w);
}

// FORM: softmax_last seeds=1 rank=1..6 param=-
X_FORM(f_softmax_last,mlx_softmax_axis(&y,x,-1,true,s))

// +100.0-shifted logits spanning non-integer negative deltas; chunk 1 (k>=4096) shifts up by +1.5
// so looped softmax exercises online max rescaling, fast::exp vs precise::exp, and low-precision reciprocal multiply.
// param: 0 = precise=false, 1 = precise=true.
// FORM: softmax_shifted seeds=1 rank=2..4 param=0,1
static void f_softmax_shifted(const row *r) {
    note_input(r,r->dt);
    size_t outer=1,R=(size_t)r->dims[r->rank-1];
    for(int d=0;d<r->rank-1;d++) outer*=(size_t)r->dims[d];
    size_t n=outer*R;
    int seed=r->seeds[0];
    float *vals=malloc(n*sizeof(float));
    for(size_t o=0;o<outer;o++) {
        for(size_t k=0;k<R;k++) {
            float delta=(float)(((int64_t)(k+o*17)*seed+5)%73)*0.11f;
            float bump=(k>=4096) ? 1.5f : 0.f;
            vals[o*R+k]=100.f+bump-delta;
        }
    }
    mlx_array x=make_float_bits(r->dt,r->dims,r->rank,vals,n);
    free(vals);
    RUN(mlx_softmax_axis(&y,x,-1,r->param!=0,s));
    release(x);
}

// Multi-axis and empty-axis mlx_softmax_axes coverage matching Stock MLX ops.cpp:
// 0/1: 3D axes {0, 2} precise=false/true; 2/3: 2D axes {0, 1} precise=false/true;
// 4: empty axes on {1.0, +inf, -inf, NaN}; 5: 2D axes {0, 1} int32 (precise=false).
// FORM: softmax_multi seeds=1 rank=1..4 param=0..5
static void f_softmax_multi(const row *r) {
    int p=r->param;
    if(p==4) {
        note_input(r,r->dt);
        static const float edges[4]={1.f,INFINITY,-INFINITY,NAN};
        mlx_array x=make_float_bits(r->dt,r->dims,r->rank,edges,4);
        RUN(mlx_softmax_axes(&y,x,NULL,0,false,s));
        release(x);
        return;
    }
    mlx_array x=in(r,0);
    if(p==0||p==1) {
        const int axes[2]={0,2};
        RUN(mlx_softmax_axes(&y,x,axes,2,p==1,s));
    } else {
        const int axes[2]={0,1};
        RUN(mlx_softmax_axes(&y,x,axes,2,p==3,s));
    }
    release(x);
}
