// Parity forms for reduce (included via forms.inc; metadata parsed by parity.py).

// FORM: mean_axes seeds=1 rank=2..2 param=-
X_FORM(f_mean_axes,mlx_mean_axes(&y,x,axis1,1,true,s))

// FORM: any_axes seeds=2 rank=2..2 param=-
static void f_any_axes(const row *r) {
    mlx_array mask=host_mask(r);
    RUN(mlx_any_axes(&y,mask,axis1,1,true,s));
    release(mask);
}

// FORM: argmax_flat seeds=1 rank=1..6 param=0..5
static void f_argmax_flat(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_argmax(&y,x,false,s));
    else if(r->param==1) RUN(mlx_argmax(&y,x,true,s));
    else if(r->param==2){
        mlx_array sc=mlx_array_new_data((float[]){5.0f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_argmax(&y,sc,false,s));
        release(sc);
    }else if(r->param==3){
        mlx_array sc=mlx_array_new_data((float[]){5.0f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_argmax(&y,sc,true,s));
        release(sc);
    }else if(r->param==4){
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose(&xt,x,s));
        RUN(mlx_argmax(&y,xt,false,s));
        release(xt);
    }else{
        mlx_array e2=mlx_array_new_data((double[]){0},(int[]){0,3},2,r->dt);
        mlx_array e1=mlx_array_new_data((double[]){0},(int[]){0},1,r->dt);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[2];
        refused[0]=mlx_argmax(&out,e2,false,s)!=0;
        refused[1]=mlx_argmax(&out,e1,true,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,2);
        release(out); release(e1); release(e2);
    }
    release(x);
}

// Argmax coverage across all 12 dtypes, high-precision 64-bit integers (>2^53), strided transpose,
// keepdims, 1D -> 0D scalar output, and empty-array refusal.
// param: 0=last axis, 1=axis 0, 2=axis 1 keepdims, 3=transposed view axis 0,
//        4=i64/u64 high-bit precision (>2^53), 5=empty refusal.
// FORM: argmax_stock seeds=1 rank=1..4 param=0..5
static void f_argmax_stock(const row *r) {
    int p=r->param;
    if(p==4) {
        note_input(r,r->dt);
        if(r->dt==MLX_INT64) {
            int64_t vals[8]={
                ((int64_t)1<<53)+1, ((int64_t)1<<53)+4, ((int64_t)1<<53)+2, ((int64_t)1<<53)+4,
                -((int64_t)1<<53)-5, ((int64_t)1<<53)+1, -1, ((int64_t)1<<53)+1
            };
            mlx_array x=mlx_array_new_data(vals,r->dims,r->rank,MLX_INT64);
            RUN(mlx_argmax_axis(&y,x,1,false,s));
            release(x);
        } else {
            uint64_t vals[8]={
                ((uint64_t)1<<53)+1, ((uint64_t)1<<53)+2, ((uint64_t)1<<53)+5, ((uint64_t)1<<53)+5,
                ((uint64_t)1<<62)+1, ((uint64_t)1<<62)+3, ((uint64_t)1<<62)+2, ((uint64_t)1<<62)+3
            };
            mlx_array x=mlx_array_new_data(vals,r->dims,r->rank,MLX_UINT64);
            RUN(mlx_argmax_axis(&y,x,1,false,s));
            release(x);
        }
        return;
    }
    if(p==5) {
        note_input(r,r->dt);
        int32_t dummy=0;
        int dims0[2]={2,0}, dims1[2]={0,4};
        mlx_array x0=mlx_array_new_data(&dummy,dims0,2,r->dt),out0=mlx_array_new();
        mlx_array x1=mlx_array_new_data(&dummy,dims1,2,r->dt),out1=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t rc[2]={
            mlx_argmax_axis(&out0,x0,1,false,s)!=0?1:0,
            mlx_argmax_axis(&out1,x1,1,false,s)!=0?1:0,
        };
        mlx_set_error_handler(NULL,NULL,NULL);
        release(out0); release(x0); release(out1); release(x1);
        mlx_array y=mlx_array_new_data(rc,(int[]){2},1,MLX_INT32);
        emit(r->id,y); release(y);
        return;
    }
    mlx_array x=in(r,0);
    if(p==3) {
        mlx_array xt=mlx_array_new();
        if(mlx_transpose(&xt,x,s)!=0){fprintf(stderr,"%s: transpose failed\n",r->id);exit(2);}
        RUN(mlx_argmax_axis(&y,xt,0,false,s));
        release(xt);
    } else if(p==2) {
        RUN(mlx_argmax_axis(&y,x,1,true,s));
    } else if(p==1) {
        RUN(mlx_argmax_axis(&y,x,0,false,s));
    } else {
        RUN(mlx_argmax_axis(&y,x,-1,false,s));
    }
    release(x);
}

// Non-associative bf16 rows ([1024, 2, 2, 2] repeating in block 0, 2 in extra tail) for sum/mean.
// param bit 0: 0 = sum, 1 = mean; bit 1: 0 = last axis (inner==1), 1 = axis 1 (inner>1).
// FORM: reduce_mlx_bf16 seeds=0 rank=2..3 param=0..3
static void f_reduce_mlx_bf16(const row *r) {
    note_input(r,r->dt);
    int axis=(r->param&2) ? 1 : (r->rank-1);
    size_t outer=1,inner=1,R=(size_t)r->dims[axis];
    for(int d=0;d<axis;d++) outer*=(size_t)r->dims[d];
    for(int d=axis+1;d<r->rank;d++) inner*=(size_t)r->dims[d];
    size_t n=outer*R*inner;
    uint16_t *data=malloc(n*sizeof(uint16_t));
    for(size_t o=0;o<outer;o++) {
        for(size_t k=0;k<R;k++) {
            for(size_t i=0;i<inner;i++) {
                float v;
                if(R<=32) v=(k==0) ? ((o==0) ? 1024.f : 512.f) : ((o==0) ? 2.f : 1.f);
                else if(k>=4096) v=2.f;
                else if((k&3u)==0u) v=(o==0) ? 1024.f : 512.f;
                else v=(o==0) ? 2.f : 1.f;
                data[(o*R+k)*inner+i]=bf16_bits(v);
            }
        }
    }
    mlx_array x=mlx_array_new_data(data,r->dims,r->rank,r->dt);
    free(data);
    if(r->param&1) RUN(mlx_mean_axis(&y,x,axis,false,s));
    else RUN(mlx_sum_axis(&y,x,axis,false,s));
    release(x);
}

static const struct { int n; int axes[3]; bool keep; } sum_cases[]={
    {0,{0},false},{1,{1},true},{2,{0,2},false},{2,{2,0},true},{2,{1,2},false},{3,{0,1,2},true},
    {2,{-1,-3},false},{2,{0,1},true}};

// FORM: sum_axes seeds=1 rank=3..3 param=0..7
static void f_sum_axes(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    RUN(mlx_sum_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}

static const struct { int n; int axes[3]; bool keep; } median_cases[]={
    {1,{1},false},{2,{0,2},true},{3,{2,0,1},false},{1,{-1},true}};

// FORM: median_axes seeds=1 rank=3..3 param=0..3
static void f_median_axes(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    RUN(mlx_median_axes(&y,x,median_cases[r->param].axes,median_cases[r->param].n,median_cases[r->param].keep,s));
    release(x);
}

// oMLX's served call: omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/.../qwen4_exp.py:86.
// FORM: median_all seeds=1 rank=1..1 param=-
static void f_median_all(const row *r) {
    mlx_array x=make_hashed(r);
    RUN(mlx_median_axes(&y,x,(int[]){0},1,false,s));
    release(x);
}

// FORM: median_special seeds=1 rank=1..1 param=-
static void f_median_special(const row *r) {
    mlx_array x=in_special(r,0);
    RUN(mlx_median_axes(&y,x,(int[]){0},1,false,s));
    release(x);
}

static const struct { int n; int axes[3]; bool keep; } lse_cases[]={
    {1,{0},false},{1,{1},true},{2,{0,2},false},{2,{0,1},true},
    {1,{-1},false},{2,{1,2},false},{0,{0},false}};

// FORM: logsumexp_axes seeds=1 rank=3..3 param=0..6
static void f_logsumexp_axes(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    RUN(mlx_logsumexp_axes(&y,x,lse_cases[r->param].axes,lse_cases[r->param].n,lse_cases[r->param].keep,s));
    release(x);
}

// FORM: logsumexp seeds=1 rank=1..6 param=0,1
static void f_logsumexp(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    RUN(mlx_logsumexp(&y,x,r->param!=0,s));
    release(x);
}

// logsumexp over the last axis (param below 20) or over axes {0, 1} (+ 20) of a rank-3 view with the
// row's shape: one layout per branch of logsumexp.cpp's copy and output rules. + 10 emits strides.
// FORM: logsumexp_layout seeds=1 rank=3..3 param=0..7,10..17,20..27
static void f_logsumexp_layout(const row *r) {
    const int *d=r->dims;
    note_input(r,r->dt);
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    int l=r->param%10,b[3]={d[0],d[1],d[2]};
    if(l==1) { b[0]=d[1]; b[1]=d[0]; }               // rows permuted, last axis still dense
    if(l==2) b[0]=1;                                   // rows broadcast
    if(l==3) { b[0]=d[2]; b[1]=d[1]; b[2]=d[0]; }      // last axis strided
    if(l==5) b[2]=2*d[2];
    if(l==6) b[2]=d[2]+1;
    row q=*r;
    memcpy(q.dims,b,sizeof b);
    size_t n=(size_t)b[0]*(size_t)b[1]*(size_t)b[2];
    float *vals=malloc(n*sizeof(float));
    for(size_t i=0;i<n;i++) vals[i]=(float)(hashed_bits((int)i,r->seeds[0])%4001)/256.f-8.f;
    mlx_array x=fl ? make_float_bits(r->dt,b,3,vals,n) : make_hashed_int(r->dt,b,3,r->seeds[0]);
    free(vals);
    mlx_array v=mlx_array_new();
    const int one[3]={1,1,1};
    switch(l) {
        case 1: OK(mlx_transpose_axes(&v,x,(int[]){1,0,2},3,s)); break;
        case 2: OK(mlx_broadcast_to(&v,x,d,3,s)); break;
        case 3: OK(mlx_transpose(&v,x,s)); break;
        case 4: OK(reverse_last(&v,x,d,3)); break;
        case 5: OK(mlx_slice(&v,x,(int[]){0,0,0},3,b,3,(int[]){1,1,2},3,s)); break;
        case 6: OK(mlx_slice(&v,x,(int[]){0,0,1},3,b,3,one,3,s)); break;
        case 7: OK(mlx_slice(&v,x,(int[]){0,0,0},3,(int[]){d[0],d[1],1},3,one,3,s)); break; // one element per row
        default: OK(mlx_array_set(&v,x));
    }
    int rc=r->param>=20 ? mlx_logsumexp_axes(&y,v,(int[]){0,1},2,true,s) : mlx_logsumexp_axis(&y,v,-1,true,s);
    if(rc) refuse(r->id,"mlx_logsumexp");
    else if(r->param%20>=10) emit_strides(r->id,y);
    else emit(r->id,y);
    release(v); release(x);
}

// FORM: logsumexp_special seeds=0 rank=2..2 param=0,1
static void f_logsumexp_special(const row *r) {
    static const float vals[16]={
        -INFINITY,-INFINITY,-INFINITY,-INFINITY,
        INFINITY,1.0f,-2.0f,-INFINITY,
        1.0f,NAN,-2.0f,0.5f,
        INFINITY,NAN,1.0f,-INFINITY,
    };
    note_input(r,r->dt);
    unsigned char data[16*4];
    for(int i=0;i<16;i++){
        float v=vals[i];
        switch(r->dt){
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: exit(3);
        }
    }
    mlx_array x=mlx_array_new_data(data,(int[]){4,4},2,r->dt);
    if(r->param==0){
        RUN(mlx_logsumexp_axes(&y,x,(int[]){1},1,false,s));
    }else{
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose_axes(&xt,x,(int[]){1,0},2,s));
        RUN(mlx_logsumexp_axes(&y,xt,(int[]){0},1,false,s));
        release(xt);
    }
    release(x);
}

// FORM: logsumexp_refusals seeds=1 rank=3..3 param=-
static void f_logsumexp_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new();
    mlx_array empty=mlx_array_new_data((float[]){0},(int[]){0,3},2,MLX_FLOAT32);
    mlx_array sc=mlx_array_new_float(2.5f);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[6];
    refused[0]=mlx_logsumexp_axes(&out,empty,(int[]){0},1,false,s)!=0;
    refused[1]=mlx_logsumexp(&out,empty,false,s)!=0;
    refused[2]=mlx_logsumexp_axes(&out,sc,(int[]){0},1,false,s)!=0;
    refused[3]=mlx_logsumexp_axes(&out,x,(int[]){3},1,false,s)!=0;
    refused[4]=mlx_logsumexp_axes(&out,x,(int[]){-4},1,false,s)!=0;
    refused[5]=mlx_logsumexp_axes(&out,x,(int[]){1,-2},2,false,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,6);
    release(empty); release(sc); release(out); release(x);
}

// FORM: logsumexp_raw_axes seeds=1 rank=2..2 param=-
static void f_logsumexp_raw_axes(const row *r) {
    mlx_array x=make_hashed(r);
    RUN(mlx_logsumexp_axes(&y,x,(int[]){0,-1},2,false,s));
    release(x);
}

// Distinguishes Stock MLX's N_READS=4 + simd_sum block reduction from sequential accumulation on
// every Apple GPU: exp(-17.2f) < 2^-24 is absorbed by 1.0f sequentially (giving 0.0f), whereas
// lane 1 accumulates 4 * exp(-17.2f) > 2^-24 before simd_sum (giving ~1.19e-7f).
// FORM: logsumexp_order seeds=0 rank=2..2 param=-
static void f_logsumexp_order(const row *r) {
    static const float vals[8]={
        0.0f,-17.2f,-17.2f,-17.2f,
        -17.2f,-17.2f,-17.2f,-17.2f,
    };
    note_input(r,r->dt);
    mlx_array x=mlx_array_new_data(vals,(int[]){1,8},2,MLX_FLOAT32);
    RUN(mlx_logsumexp_axis(&y,x,-1,false,s));
    release(x);
}

// FORM: axes_refusals seeds=1 rank=3..3 param=-
static void f_axes_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new();
    mlx_vector_array parts=mlx_vector_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[6];
    refused[0]=mlx_sum_axes(&out,x,(int[]){1,1},2,false,s)!=0;
    refused[1]=mlx_sum_axes(&out,x,(int[]){0,-3},2,false,s)!=0;
    refused[2]=mlx_sum_axes(&out,x,(int[]){0,3},2,false,s)!=0;
    refused[3]=mlx_sum_axes(&out,x,(int[]){-4,1},2,false,s)!=0;
    refused[4]=mlx_split_sections(&parts,x,(int[]){1},1,3,s)!=0;
    refused[5]=mlx_split_sections(&parts,x,(int[]){1},1,-4,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,6);
    OK(mlx_vector_array_free(parts));
    release(out); release(x);
}

static mlx_array make_reduce_in(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    if(fl) return make_hashed(r);
    if(r->dt==MLX_INT8||r->dt==MLX_INT16||r->dt==MLX_INT32||r->dt==MLX_INT64) return signed_in(r,0);
    return in(r,0);
}

// FORM: max_axes seeds=1 rank=3..3 param=0..7
static void f_max_axes(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_max_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}

// FORM: min_axes seeds=1 rank=3..3 param=0..7
static void f_min_axes(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_min_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}

// FORM: minmax_special seeds=0 rank=2..2 param=0..2
static void f_minmax_special(const row *r) {
    static const float vals[16]={
        -0.0f, 0.0f, -1.5f, 1.5f,
        NAN, 0.0f, -INFINITY, 2.0f,
        -INFINITY, INFINITY, -0.0f, -0.0f,
        3.25f, -3.25f, 0.0f, -0.0f,
    };
    note_input(r,r->dt);
    unsigned char data[16*4];
    for(int i=0;i<16;i++){
        float v=vals[i];
        switch(r->dt){
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: exit(3);
        }
    }
    mlx_array x=mlx_array_new_data(data,(int[]){4,4},2,r->dt);
    if(r->param==0) RUN(mlx_min(&y,x,false,s));
    else if(r->param==1) RUN(mlx_max_axes(&y,x,(int[]){1},1,true,s));
    else RUN(mlx_min_axes(&y,x,(int[]){0},1,false,s));
    release(x);
}

// Deterministic mixed-zero / non-zero pattern so all() and any() return non-trivial true/false
// outcomes across slices regardless of dtype.
static mlx_array make_bool_pattern(const row *r) {
    note_input(r,r->dt);
    size_t n=1;
    for(int i=0;i<r->rank;i++) n*=(size_t)r->dims[i];
    unsigned char *data=malloc(n*8+8);
    int last=r->dims[r->rank-1];
    for(size_t i=0;i<n;i++){
        size_t row_idx=i/(size_t)last;
        size_t col_idx=i%(size_t)last;
        int pat=(int)((row_idx+(size_t)r->seeds[0])%4);
        int nz=0;
        if(pat==0) nz=1; // all true
        else if(pat==1) nz=0; // all false
        else if(pat==2) nz=(col_idx==0)?0:1; // one false at col 0
        else nz=(col_idx+1==(size_t)last)?1:0; // one true at last col
        switch(r->dt){
            case MLX_BOOL: ((bool*)data)[i]=nz!=0; break;
            case MLX_INT32: ((int32_t*)data)[i]=nz?-3:0; break;
            case MLX_FLOAT32: ((float*)data)[i]=nz?0.5f:0.0f; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(nz?-1.5f:0.0f); break;
            case MLX_UINT8: ((uint8_t*)data)[i]=nz?7:0; break;
            default: exit(3);
        }
    }
    mlx_array a=mlx_array_new_data(data,r->dims,r->rank,r->dt);
    free(data);
    return a;
}

static const struct { int axis; bool keep; } axis_bool_cases[]={
    {0,false},{1,true},{-1,false}};

// FORM: all_axis seeds=1 rank=2..3 param=0..2
static void f_all_axis(const row *r) {
    mlx_array x=make_bool_pattern(r);
    RUN(mlx_all_axis(&y,x,axis_bool_cases[r->param].axis,axis_bool_cases[r->param].keep,s));
    release(x);
}

// FORM: all_axes seeds=1 rank=3..3 param=0..7
static void f_all_axes(const row *r) {
    mlx_array x=make_bool_pattern(r);
    RUN(mlx_all_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}

// FORM: any_all seeds=1 rank=1..6 param=0,1
static void f_any_all(const row *r) {
    mlx_array x=make_bool_pattern(r);
    RUN(mlx_any(&y,x,r->param!=0,s));
    release(x);
}

// FORM: any_axis seeds=1 rank=2..3 param=0..2
static void f_any_axis(const row *r) {
    mlx_array x=make_bool_pattern(r);
    RUN(mlx_any_axis(&y,x,axis_bool_cases[r->param].axis,axis_bool_cases[r->param].keep,s));
    release(x);
}

// FORM: any_axes_3d seeds=1 rank=3..3 param=0..7
static void f_any_axes_3d(const row *r) {
    mlx_array x=make_bool_pattern(r);
    RUN(mlx_any_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}

static const struct { int ddof; bool keep; } var_all_cases[]={
    {0,false},{1,true},{100,false},{-1,false},{0,true}};

// FORM: var_all seeds=1 rank=1..6 param=0..4
static void f_var_all(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_var(&y,x,var_all_cases[r->param].keep,var_all_cases[r->param].ddof,s));
    release(x);
}

// FORM: std_all seeds=1 rank=1..6 param=0..4
static void f_std_all(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_std(&y,x,var_all_cases[r->param].keep,var_all_cases[r->param].ddof,s));
    release(x);
}

static const struct { int axis; int ddof; bool keep; } var_axis_cases[]={
    {1,0,false},{1,1,true},{0,1,false},{-1,100,false},{-1,-1,false}};

// FORM: var_axis seeds=1 rank=2..3 param=0..4
static void f_var_axis(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_var_axis(&y,x,var_axis_cases[r->param].axis,var_axis_cases[r->param].keep,var_axis_cases[r->param].ddof,s));
    release(x);
}

// FORM: std_axis seeds=1 rank=2..3 param=0..4
static void f_std_axis(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_std_axis(&y,x,var_axis_cases[r->param].axis,var_axis_cases[r->param].keep,var_axis_cases[r->param].ddof,s));
    release(x);
}

// FORM: var_axes seeds=1 rank=3..3 param=0..7
static void f_var_axes(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_var_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,r->param&1,s));
    release(x);
}

// FORM: std_axes seeds=1 rank=3..3 param=0..8
static void f_std_axes(const row *r) {
    mlx_array x=make_reduce_in(r);
    if(r->param==8) RUN(mlx_std_axes(&y,x,sum_cases[5].axes,sum_cases[5].n,sum_cases[5].keep,-1,s));
    else RUN(mlx_std_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,r->param&1,s));
    release(x);
}

// FORM: var_empty seeds=0 rank=0..0 param=0..3
static void f_var_empty(const row *r) {
    mlx_array x=mlx_array_new_data((float[]){0},(int[]){2,0,3},3,MLX_FLOAT32);
    if(r->param==0) RUN(mlx_var_axis(&y,x,1,false,0,s));
    else if(r->param==1) RUN(mlx_var_axis(&y,x,1,true,1,s));
    else if(r->param==2) RUN(mlx_std_axis(&y,x,1,false,0,s));
    else RUN(mlx_var(&y,x,false,0,s));
    release(x);
}

// FORM: all_any_empty seeds=0 rank=0..0 param=0..3
static void f_all_any_empty(const row *r) {
    mlx_array x=mlx_array_new_data((bool[]){0},(int[]){2,0,3},3,MLX_BOOL);
    if(r->param==0) RUN(mlx_all_axis(&y,x,1,false,s));
    else if(r->param==1) RUN(mlx_any_axis(&y,x,1,true,s));
    else if(r->param==2) RUN(mlx_all(&y,x,false,s));
    else RUN(mlx_any(&y,x,false,s));
    release(x);
}

static mlx_array make_prod_in(const row *r) {
    note_input(r,r->dt);
    size_t n=1;
    for(int i=0;i<r->rank;i++) n*=(size_t)r->dims[i];
    unsigned char *data=malloc(n*8+8);
    uint64_t st=(uint64_t)r->seeds[0]*0x9e3779b97f4a7c15ULL+1ULL;
    for(size_t i=0;i<n;i++){
        st^=st>>12; st^=st<<25; st^=st>>27;
        uint64_t v=st*0x2545F4914F6CDD1DULL;
        int sgn=(v&1)?-1:1;
        // Keep floats near +-1 so long reductions (up to 5000 elements) stay finite and sensitive to every lane.
        float fv=(float)sgn*(1.0f+((float)((int)((v>>8)&31)-15))*0.0005f);
        switch(r->dt){
            case MLX_BOOL: ((bool*)data)[i]=((v>>4)&7)!=0; break;
            case MLX_INT8: ((int8_t*)data)[i]=(int8_t)(sgn*(1+(int)((v>>4)&1))); break;
            case MLX_UINT8: ((uint8_t*)data)[i]=(uint8_t)(1+((v>>4)&1)); break;
            case MLX_INT16: ((int16_t*)data)[i]=(int16_t)(sgn*(1+(int)((v>>4)&3))); break;
            case MLX_UINT16: ((uint16_t*)data)[i]=(uint16_t)(1+((v>>4)&3)); break;
            case MLX_INT32: ((int32_t*)data)[i]=(int32_t)(sgn*(1+(int)((v>>4)&3))); break;
            case MLX_UINT32: ((uint32_t*)data)[i]=(uint32_t)(1+((v>>4)&3)); break;
            case MLX_INT64: ((int64_t*)data)[i]=(int64_t)(sgn*(1+(int)((v>>4)&3))); break;
            case MLX_UINT64: ((uint64_t*)data)[i]=(uint64_t)(1+((v>>4)&3)); break;
            case MLX_FLOAT32: ((float*)data)[i]=fv; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)fv; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(fv); break;
            default: exit(3);
        }
    }
    mlx_array a=mlx_array_new_data(data,r->dims,r->rank,r->dt);
    free(data);
    return a;
}

// FORM: prod_all seeds=1 rank=1..6 param=0,1
static void f_prod_all(const row *r) {
    mlx_array x=make_prod_in(r);
    RUN(mlx_prod(&y,x,r->param!=0,s));
    release(x);
}

static const struct { int axis; bool keep; } prod_axis_cases[]={
    {0,false},{1,false},{1,true},{-1,false}};

// FORM: prod_axis seeds=1 rank=2..3 param=0..3
static void f_prod_axis(const row *r) {
    mlx_array x=make_prod_in(r);
    RUN(mlx_prod_axis(&y,x,prod_axis_cases[r->param].axis,prod_axis_cases[r->param].keep,s));
    release(x);
}

// FORM: prod_axes seeds=1 rank=3..3 param=0..7
static void f_prod_axes(const row *r) {
    mlx_array x=make_prod_in(r);
    RUN(mlx_prod_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}

// FORM: prod_empty seeds=0 rank=0..0 param=dtype
static void f_prod_empty(const row *r) {
    mlx_dtype dt=(mlx_dtype)r->param;
    uint64_t z=0;
    mlx_array x=mlx_array_new_data(&z,(int[]){2,0,3},3,dt);
    RUN(mlx_prod_axis(&y,x,1,false,s));
    release(x);
}

// FORM: prod_special seeds=0 rank=2..2 param=0,1
static void f_prod_special(const row *r) {
    static const float vals[16]={
        -0.0f, 0.0f, -1.5f, 1.5f,
        NAN, 1.0f, -INFINITY, 2.0f,
        -INFINITY, INFINITY, -0.0f, 1.0f,
        2.0f, -2.0f, 0.5f, -0.5f,
    };
    note_input(r,r->dt);
    unsigned char data[16*4];
    for(int i=0;i<16;i++){
        float v=vals[i];
        switch(r->dt){
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: exit(3);
        }
    }
    mlx_array x=mlx_array_new_data(data,(int[]){4,4},2,r->dt);
    if(r->param==0) RUN(mlx_prod_axis(&y,x,1,false,s));
    else RUN(mlx_prod(&y,x,false,s));
    release(x);
}

// Exercises every Stock MLX reduction plan/strategy including transposed & strided views:
// 0: row_simple (sum axis=1, rows>=32, row_size>64)
// 1: row_looped (sum axis=1, rows<32, row_size>64)
// 2: col_longcolumn (sum axis=1, inner<32, R>=1024)
// 3: col_2pass (sum axis=1, inner>=32, R>256)
// 4: col_looped (sum axis=1, 32<=R<=256)
// 5: GeneralContiguousReduce (transpose 3D [2,0,1] then sum axis=1 -> stride 1 in non-contig view)
// 6: GeneralStridedReduce (transpose 3D [1,0,2] then sum axis=0 -> strided view with contig tail)
// 7: GeneralReduce (transpose 2D [1,0] + slice stride 2, then sum axis=0 -> contiguous copy + reduce)
// 8: row_simple max
// 9: col_2pass min
// 10: row_looped non-row sum axes={0,2}
// 11: col_looped non-col sum axes={0,1} on 4D [3,4,5,7]
// FORM: stock_red seeds=1 rank=2..4 param=0..14
static void f_stock_red(const row *r) {
    mlx_array x=make_reduce_in(r);
    if(r->param==0||r->param==1||r->param==2||r->param==3||r->param==4){
        RUN(mlx_sum_axis(&y,x,1,false,s));
    }else if(r->param==5){
        mlx_array t=mlx_array_new();
        OK(mlx_transpose_axes(&t,x,(int[]){0,2,1},3,s));
        RUN(mlx_sum_axis(&y,t,1,false,s));
        release(t);
    }else if(r->param==6){
        mlx_array t=mlx_array_new();
        OK(mlx_transpose_axes(&t,x,(int[]){1,0,2},3,s));
        RUN(mlx_sum_axis(&y,t,0,false,s));
        release(t);
    }else if(r->param==7){
        mlx_array t=mlx_array_new(), sl=mlx_array_new();
        OK(mlx_transpose_axes(&t,x,(int[]){1,0},2,s));
        OK(mlx_slice(&sl,t,(int[]){0,0},2,(int[]){r->dims[1],r->dims[0]},2,(int[]){2,2},2,s));
        RUN(mlx_sum_axis(&y,sl,0,false,s));
        release(sl); release(t);
    }else if(r->param==8){
        RUN(mlx_max_axis(&y,x,1,false,s));
    }else if(r->param==9){
        RUN(mlx_min_axis(&y,x,1,false,s));
    }else if(r->param==10){
        RUN(mlx_sum_axes(&y,x,(int[]){0,2},2,false,s));
    }else if(r->param==11){
        RUN(mlx_sum_axes(&y,x,(int[]){0,1},2,false,s));
    }else if(r->param==12||r->param==13){
        bool mixed[12]={false,true,true,false,true,false,false,false,true,true,false,true};
        mlx_array b=mlx_array_new_data(mixed,(int[]){3,4},2,MLX_BOOL);
        if(r->param==12) RUN(mlx_min_axis(&y,b,1,false,s));
        else RUN(mlx_max_axis(&y,b,1,false,s));
        release(b);
    }else{
        mlx_array h=make_hashed(r);
        RUN(mlx_sum_axis(&y,h,1,false,s));
        release(h);
    }
    release(x);
}

// FORM: reduce_new_refusals seeds=1 rank=3..3 param=-
static void f_reduce_new_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new();
    mlx_array empty=mlx_array_new_data((float[]){0},(int[]){2,0,3},3,MLX_FLOAT32);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[13];
    refused[0]=mlx_max_axes(&out,empty,(int[]){1},1,false,s)!=0;
    refused[1]=mlx_min_axes(&out,empty,(int[]){1},1,false,s)!=0;
    refused[2]=mlx_min(&out,empty,false,s)!=0;
    refused[3]=mlx_max_axes(&out,x,(int[]){1,-2},2,false,s)!=0;
    refused[4]=mlx_min_axes(&out,x,(int[]){3},1,false,s)!=0;
    refused[5]=mlx_all_axes(&out,x,(int[]){0,-3},2,false,s)!=0;
    refused[6]=mlx_all_axes(&out,x,(int[]){3},1,false,s)!=0;
    refused[7]=mlx_any_axes(&out,x,(int[]){2,-1},2,false,s)!=0;
    refused[8]=mlx_any_axes(&out,x,(int[]){-4},1,false,s)!=0;
    refused[9]=mlx_var_axes(&out,x,(int[]){1,1},2,false,0,s)!=0;
    refused[10]=mlx_var_axes(&out,x,(int[]){3},1,false,0,s)!=0;
    refused[11]=mlx_std_axes(&out,x,(int[]){0,-3},2,false,1,s)!=0;
    refused[12]=mlx_std_axes(&out,x,(int[]){-4},1,false,1,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,13);
    release(empty); release(out); release(x);
}

// FORM: median_op seeds=1 rank=1..3 param=0..6
static void f_median_op(const row *r) {
    // param: 0=median(keep=false), 1=median(keep=true), 2=median 0-d(keep=true),
    // 3=median_axis(0,false), 4=median_axis(-1,true), 5=median with NaN, 6=refusals.
    if(r->param==5){
        note_input(r,r->dt);
        const float vals[6]={1.0f, NAN, 3.0f, 4.0f, 5.0f, 6.0f};
        mlx_array x=make_float_bits(r->dt,(int[]){2,3},2,vals,6);
        RUN(mlx_median_axis(&y,x,1,false,s));
        release(x);
        return;
    }
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_median(&y,x,false,s));
    else if(r->param==1) RUN(mlx_median(&y,x,true,s));
    else if(r->param==2){
        mlx_array sc=mlx_array_new_data((float[]){4.5f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_median(&y,sc,true,s));
        release(sc);
    }else if(r->param==3) RUN(mlx_median_axis(&y,x,0,false,s));
    else if(r->param==4) RUN(mlx_median_axis(&y,x,-1,true,s));
    else{
        mlx_array empty=mlx_array_new_data((double[]){0},(int[]){0,3},2,r->dt);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[3];
        refused[0]=mlx_median(&out,empty,false,s)!=0;
        refused[1]=mlx_median_axis(&out,empty,0,false,s)!=0;
        refused[2]=mlx_median_axis(&out,x,5,false,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,3);
        release(out); release(empty);
    }
    release(x);
}
