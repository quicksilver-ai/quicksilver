// Parity forms for binary (included via forms.inc; metadata parsed by parity.py).

// FORM: mixed_add seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_add,mlx_add(&y,x,b,s))

// FORM: mixed_multiply seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_multiply,mlx_multiply(&y,x,b,s))

// FORM: mixed_floor_divide seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_floor_divide,mlx_floor_divide(&y,x,b,s))

// FORM: mixed_remainder seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_remainder,mlx_remainder(&y,x,b,s))

// FORM: mixed_power seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_power,mlx_power(&y,x,b,s))

// FORM: mixed_left_shift seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_left_shift,mlx_left_shift(&y,x,b,s))

// FORM: mixed_right_shift seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_right_shift,mlx_right_shift(&y,x,b,s))

// divmod. param%20: the layouts of (a, b), one per branch of stock's choice; + 20 emits the second
// output, + 40 the strides of the first. b has no zero: Metal does not define x / 0 for integers.
static const enum operand_layout divmod_layouts[][2]={
    {DENSE,DENSE}, {SCALAR,SCALAR}, {SCALAR,DENSE}, {DENSE,SCALAR}, {TRANSPOSED,TRANSPOSED}, {TRANSPOSED,DENSE},
    {REVERSED,REVERSED}, {STEP2,OFFSET1}, {BCAST_FIRST,BCAST_LAST}, {SCALAR,TRANSPOSED}, {BCAST_SECOND,BCAST_LAST}};

// FORM: divmod seeds=2 rank=1..6 param=0..10,20..30,40..50
static void f_divmod(const row *r) {
    note_input(r,r->dt);
    const enum operand_layout *l=divmod_layouts[r->param%20];
    mlx_array a,b;
    raw_ramp=true;
    a=make_operand(r->dt,r->dims,r->rank,r->seeds[0],l[0]);
    b=make_operand(r->dt,r->dims,r->rank,r->seeds[1],l[1]);
    raw_ramp=false;
    if(l[0]==SCALAR && l[1]==SCALAR) { OK(mlx_broadcast_to(&a,a,r->dims,r->rank,s)); OK(mlx_broadcast_to(&b,b,r->dims,r->rank,s)); }
    mlx_vector_array out=mlx_vector_array_new();
    if(mlx_divmod(&out,a,b,s)!=0) refuse(r->id,"mlx_divmod");
    else {
        OK(mlx_vector_array_get(&y,out,(r->param/20)==1));
        if(r->param>=40) emit_strides(r->id,y); else emit(r->id,y);
    }
    OK(mlx_vector_array_free(out));
    release(a); release(b);
}

// param 0: int32 with float32 operands; 1: shapes that do not broadcast; 2: a size-0 dim.
// FORM: divmod_edge seeds=0 rank=0..0 param=0..2
static void f_divmod_edge(const row *r) {
    mlx_array a=RAMP(MLX_INT32,5,3,4),b=RAMP(MLX_FLOAT32,7,4),bad=RAMP(MLX_FLOAT32,7,5),e=mlx_array_new_data(&(int){0},(int[]){0,4},2,MLX_INT32);
    mlx_vector_array out=mlx_vector_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int rc=mlx_divmod(&out,r->param==2 ? e : a,r->param==1 ? bad : b,s);
    mlx_set_error_handler(report_error,NULL,NULL);
    if(r->param==1) emit_ints(r->id,(int32_t[]){rc!=0},1);
    else { OK(rc); OK(mlx_vector_array_get(&y,out,1)); if(r->param==2) emit_meta(r->id,y); else emit(r->id,y); }
    OK(mlx_vector_array_free(out));
    release(a); release(b); release(bad); release(e);
}

// FORM: stock_binary_1362 seeds=2 rank=0..4 param=0..17
static void f_stock_binary_1362(const row *r) {
    int p=r->param;
    note_input(r,r->dt);
    if(p==0||p==1||p==2||p==3||p==4||p==5){
        mlx_array x=in(r,0), sc=make(r->dt,(int[]){1},1,r->seeds[1]);
        mlx_array sc0=mlx_array_new();
        OK(mlx_reshape(&sc0,sc,(int[]){},0,s));
        release(sc);
        if(p==0||p==4) RUN(mlx_add(&y,sc0,x,s));
        else if(p==1) RUN(mlx_add(&y,x,sc0,s));
        else if(p==2||p==5) RUN(mlx_multiply(&y,x,sc0,s));
        else {
            mlx_array p3=mlx_array_new_float(3.0f), p3c=mlx_array_new();
            OK(mlx_astype(&p3c,p3,r->dt,s));
            RUN(mlx_power(&y,x,p3c,s));
            release(p3c); release(p3);
        }
        release(sc0); release(x);
    } else if(p==6){
        mlx_array a=in(r,0), b=in(r,1);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
    } else if(p==7||p==8){
        int n1=r->dims[0]+1;
        mlx_array a_raw=make(r->dt,&n1,1,r->seeds[0]), a=mlx_array_new();
        OK(mlx_slice(&a,a_raw,(int[]){1},1,(int[]){n1},1,(int[]){1},1,s));
        release(a_raw);
        if(p==7){
            mlx_array one=mlx_array_new_float(1.0f), onec=mlx_array_new();
            OK(mlx_astype(&onec,one,r->dt,s));
            RUN(mlx_add(&y,onec,a,s));
            release(onec); release(one);
        } else {
            mlx_array b_raw=make(r->dt,&n1,1,r->seeds[1]), b=mlx_array_new();
            OK(mlx_slice(&b,b_raw,(int[]){1},1,(int[]){n1},1,(int[]){1},1,s));
            release(b_raw);
            RUN(mlx_add(&y,a,b,s));
            release(b);
        }
        release(a);
    } else if(p==9){
        int n2=r->dims[0]*2;
        mlx_array a_raw=make(r->dt,&n2,1,r->seeds[0]), b_raw=make(r->dt,&n2,1,r->seeds[1]);
        mlx_array a=mlx_array_new(), b=mlx_array_new();
        OK(mlx_slice(&a,a_raw,(int[]){0},1,(int[]){n2},1,(int[]){2},1,s));
        OK(mlx_slice(&b,b_raw,(int[]){0},1,(int[]){n2},1,(int[]){2},1,s));
        release(a_raw); release(b_raw);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
    } else if(p==10){
        mlx_array a=in(r,0);
        int bdims[2]={1,r->dims[1]};
        mlx_array b=make(r->dt,bdims,2,r->seeds[1]);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
    } else if(p==11){
        int tdims[2]={r->dims[1],r->dims[0]};
        mlx_array a_raw=make(r->dt,tdims,2,r->seeds[0]), b_raw=make(r->dt,tdims,2,r->seeds[1]);
        mlx_array a=mlx_array_new(), b=mlx_array_new();
        OK(mlx_transpose_axes(&a,a_raw,(int[]){1,0},2,s));
        OK(mlx_transpose_axes(&b,b_raw,(int[]){1,0},2,s));
        release(a_raw); release(b_raw);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
    } else if(p==12){
        mlx_array a=in(r,0);
        int bdims[3]={r->dims[0],1,r->dims[2]};
        mlx_array b=make(r->dt,bdims,3,r->seeds[1]);
        RUN(mlx_multiply(&y,a,b,s));
        release(b); release(a);
    } else if(p==13||p==15){
        int adims[4]={r->dims[0],1,r->dims[2],r->dims[3]};
        int bdims[4]={1,r->dims[1],r->dims[2],1};
        mlx_array a=make(r->dt,adims,4,r->seeds[0]), b=make(r->dt,bdims,4,r->seeds[1]);
        if(p==13) RUN(mlx_add(&y,a,b,s));
        else RUN(mlx_equal(&y,a,b,s));
        release(b); release(a);
    } else if(p==14){
        mlx_array a=in(r,0), b=in(r,1);
        RUN(mlx_greater(&y,a,b,s));
        release(b); release(a);
    } else if(p==16){
        mlx_array a=in(r,0), b=in(r,1);
        RUN(mlx_logical_and(&y,a,b,s));
        release(b); release(a);
    } else {
        mlx_array a1=make(r->dt,(int[]){1},1,r->seeds[0]), b1=make(r->dt,(int[]){1},1,r->seeds[1]);
        mlx_array a=mlx_array_new(), b=mlx_array_new();
        OK(mlx_reshape(&a,a1,(int[]){},0,s));
        OK(mlx_reshape(&b,b1,(int[]){},0,s));
        release(a1); release(b1);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
    }
}

// Log-probs: x (rows,V) is the row (seeds[0]) minus a (rows,1) column (seeds[1]).
// FORM: subtract_rows seeds=2 rank=2..2 param=-
static void f_subtract_rows(const row *r) {
    mlx_array x=in(r,0),col=RAMP(r->dt,r->seeds[1],r->dims[0],1);
    RUN(mlx_subtract(&y,x,col,s));
    release(x); release(col);
}

// FORM: complex64_ops_1369 seeds=0 rank=0..0 param=0..15
static void f_complex64_ops_1369(const row *r) {
    int p=r->param;
    if(p==0) {
        // Mixed float32 + complex64 (audio codec istft pattern: 1x6x641).
        const int dims[3]={1,6,641};
        size_t n=1*6*641;
        float *rv=malloc(n*sizeof(float)),*cv=malloc(2*n*sizeof(float));
        for(size_t i=0;i<n;i++){
            rv[i]=signed_value(i,7);
            cv[2*i]=signed_value(i,11);
            cv[2*i+1]=signed_value(i,13);
        }
        mlx_array a=mlx_array_new_data(rv,dims,3,MLX_FLOAT32);
        mlx_array b=mlx_array_new_data(cv,dims,3,MLX_COMPLEX64);
        free(rv); free(cv);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
        return;
    }
    if(p==1) {
        // Complex64 broadcast (4x1 + 1x8 -> 4x8, General layout).
        static const float av[8]={1.5f,-2.0f,0.25f,3.0f,-1.0f,0.5f,2.25f,-0.75f};
        static const float bv[16]={-0.5f,1.0f,2.0f,-1.5f,0.75f,0.25f,-3.0f,4.0f,1.25f,-2.5f,0.0f,1.0f,-1.0f,0.0f,3.5f,-0.25f};
        mlx_array a=mlx_array_new_data(av,(int[]){4,1},2,MLX_COMPLEX64);
        mlx_array b=mlx_array_new_data(bv,(int[]){1,8},2,MLX_COMPLEX64);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
        return;
    }
    static const float av[12]={1.5f,-2.0f, 0.5f,1.25f, -3.0f,0.0f, 2.0f,2.0f, 0.0f,-1.0f, -0.5f,-0.5f};
    static const float bv[12]={-0.5f,1.0f, 0.5f,1.25f,  1.0f,-2.0f, 1.0f,0.5f, 0.0f,-1.0f, 2.0f,1.0f};
    mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
    mlx_array b=mlx_array_new_data(bv,(int[]){2,3},2,MLX_COMPLEX64);
    switch(p) {
        case 2: RUN(mlx_subtract(&y,a,b,s)); break;
        case 3: RUN(mlx_divide(&y,a,b,s)); break;
        case 4: RUN(mlx_maximum(&y,a,b,s)); break;
        case 5: RUN(mlx_minimum(&y,a,b,s)); break;
        case 6: RUN(mlx_logaddexp(&y,a,b,s)); break;
        case 7: RUN(mlx_power(&y,a,b,s)); break;
        case 8: RUN(mlx_equal(&y,a,b,s)); break;
        case 9: RUN(mlx_not_equal(&y,a,b,s)); break;
        case 10: RUN(mlx_less(&y,a,b,s)); break;
        case 11: RUN(mlx_less_equal(&y,a,b,s)); break;
        case 12: RUN(mlx_greater(&y,a,b,s)); break;
        case 13: RUN(mlx_greater_equal(&y,a,b,s)); break;
        case 14: RUN(mlx_array_equal(&y,a,a,true,s)); break;
        default: RUN(mlx_negative(&y,a,s)); break;
    }
    release(b); release(a);
}

// FORM: complex64_1484 seeds=0 rank=0..0 param=0..50
static void f_complex64_1484(const row *r) {
    int p=r->param;
    // Non-zero well-conditioned complex64 [2, 3] input.
    static const float av[12]={0.5f,-0.25f, -0.4f,0.3f, 0.6f,0.2f, -0.25f,-0.5f, 1.25f,-0.75f, -0.75f,0.5f};
    static const float bv[12]={-0.5f,0.75f, 0.25f,-0.5f, 1.0f,0.25f, 0.5f,0.5f, -0.25f,1.0f, 0.75f,-0.25f};
    mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
    mlx_array b=mlx_array_new_data(bv,(int[]){2,3},2,MLX_COMPLEX64);
    if(p<=19) {
        switch(p) {
            case 0: RUN(mlx_exp(&y,a,s)); break;
            case 1: RUN(mlx_log(&y,a,s)); break;
            case 2: RUN(mlx_log1p(&y,a,s)); break;
            case 3: RUN(mlx_log2(&y,a,s)); break;
            case 4: RUN(mlx_log10(&y,a,s)); break;
            case 5: RUN(mlx_tanh(&y,a,s)); break;
            case 6: RUN(mlx_sqrt(&y,a,s)); break;
            case 7: RUN(mlx_rsqrt(&y,a,s)); break;
            case 8: RUN(mlx_sign(&y,a,s)); break;
            case 9: RUN(mlx_cos(&y,a,s)); break;
            case 10: RUN(mlx_sin(&y,a,s)); break;
            case 11: RUN(mlx_square(&y,a,s)); break;
            case 12: RUN(mlx_tan(&y,a,s)); break;
            case 13: RUN(mlx_arcsin(&y,a,s)); break;
            case 14: RUN(mlx_arccos(&y,a,s)); break;
            case 15: RUN(mlx_arctan(&y,a,s)); break;
            case 16: RUN(mlx_sinh(&y,a,s)); break;
            case 17: RUN(mlx_cosh(&y,a,s)); break;
            case 18: RUN(mlx_round(&y,a,1,s)); break;
            default: RUN(mlx_reciprocal(&y,a,s)); break;
        }
        release(b); release(a);
        return;
    }
    if(p==20) {
        mlx_array v1=mlx_array_new_data(av,(int[]){3},1,MLX_COMPLEX64);
        mlx_array v2=mlx_array_new_data(bv,(int[]){4},1,MLX_COMPLEX64);
        RUN(mlx_outer(&y,v1,v2,s));
        release(v2); release(v1); release(b); release(a);
        return;
    }
    if(p>=21 && p<=27) {
        const float sp[10]={1.0f,2.0f, NAN,0.0f, INFINITY,0.0f, -INFINITY,0.0f, 0.0f,-INFINITY};
        mlx_array z=mlx_array_new_data(sp,(int[]){5},1,MLX_COMPLEX64);
        switch(p) {
            case 21: RUN(mlx_isnan(&y,z,s)); break;
            case 22: RUN(mlx_isinf(&y,z,s)); break;
            case 23: RUN(mlx_isfinite(&y,z,s)); break;
            case 24: RUN(mlx_isposinf(&y,z,s)); break;
            case 25: RUN(mlx_isneginf(&y,z,s)); break;
            case 26: RUN(mlx_isclose(&y,a,a,1e-5,1e-8,false,s)); break;
            default: RUN(mlx_allclose(&y,a,a,1e-5,1e-8,false,s)); break;
        }
        release(z); release(b); release(a);
        return;
    }
    if(p==28) {
        const float cv[10]={0.0f,0.0f, 0.0f,1.0f, 1.0f,0.0f, -0.0f,-0.0f, NAN,0.0f};
        mlx_array z=mlx_array_new_data(cv,(int[]){5},1,MLX_COMPLEX64);
        RUN(mlx_logical_not(&y,z,s));
        release(z); release(b); release(a);
        return;
    }
    if(p==29) {
        static const bool condv[6]={true,false,true,false,true,false};
        mlx_array cond=mlx_array_new_data(condv,(int[]){2,3},2,MLX_BOOL);
        RUN(mlx_where(&y,cond,a,b,s));
        release(cond); release(b); release(a);
        return;
    }
    if(p>=30 && p<=36) {
        switch(p) {
            case 30: RUN(mlx_any(&y,a,false,s)); break;
            case 31: RUN(mlx_all(&y,a,false,s)); break;
            case 32: RUN(mlx_prod_axis(&y,a,1,false,s)); break;
            case 33: RUN(mlx_min_axis(&y,a,1,false,s)); break;
            case 34: RUN(mlx_max_axis(&y,a,1,false,s)); break;
            case 35: RUN(mlx_mean_axis(&y,a,1,false,s)); break;
            default: RUN(mlx_var(&y,a,false,0,s)); break;
        }
        release(b); release(a);
        return;
    }
    if(p==37) { RUN(mlx_median_axis(&y,a,1,false,s)); release(b); release(a); return; }
    if(p>=38 && p<=40) {
        mlx_optional_dtype no_dt={.value=MLX_COMPLEX64,.has_value=false};
        switch(p) {
            case 38: RUN(mlx_cumsum_axis(&y,a,1,false,true,no_dt,s)); break;
            case 39: RUN(mlx_cumprod_axis(&y,a,1,true,false,no_dt,s)); break;
            default: RUN(mlx_logcumsumexp_axis(&y,a,1,false,true,s)); break;
        }
        release(b); release(a);
        return;
    }
    if(p==41) { RUN(mlx_sort_axis(&y,a,1,s)); release(b); release(a); return; }
    if(p==42) { RUN(mlx_argsort_axis(&y,a,1,s)); release(b); release(a); return; }
    if(p==43) {
        static const int32_t iv[2]={2,0};
        mlx_array idx=mlx_array_new_data(iv,(int[]){2},1,MLX_INT32);
        RUN(mlx_take_axis(&y,a,idx,1,s));
        release(idx); release(b); release(a);
        return;
    }
    if(p==44) {
        static const int32_t iv[3]={0,0,1};
        static const float uv[6]={1.0f,2.0f, 3.0f,4.0f, 5.0f,6.0f};
        static const float zv[6]={0.0f,0.0f, 0.0f,0.0f, 0.0f,0.0f};
        mlx_array dst=mlx_array_new_data(zv,(int[]){3},1,MLX_COMPLEX64);
        mlx_array idx=mlx_array_new_data(iv,(int[]){3},1,MLX_INT32);
        mlx_array upd=mlx_array_new_data(uv,(int[]){3},1,MLX_COMPLEX64);
        RUN(mlx_scatter_add_axis(&y,dst,idx,upd,0,s));
        release(upd); release(idx); release(dst); release(b); release(a);
        return;
    }
    if(p==45) {
        // matmul (2x3 @ 3x2) + addmm via mlx_addmm on complex64.
        mlx_array bt=mlx_array_new_data(bv,(int[]){3,2},2,MLX_COMPLEX64);
        mlx_array c=mlx_array_new_data(av,(int[]){2,2},2,MLX_COMPLEX64);
        RUN(mlx_addmm(&y,c,a,bt,1.5f,-0.5f,s));
        release(c); release(bt); release(b); release(a);
        return;
    }
    if(p>=46 && p<=49) {
        // Complex64 GEMV (M=1, N=1, 1x1) and split-K (16x512 @ 512x16).
        const int M=(p==46||p==48)?1:(p==47?13:16);
        const int N=(p==47||p==48)?1:(p==46?13:16);
        const int K=(p==48)?17:(p==49?512:29);
        size_t na=(size_t)M*K, nb=(size_t)K*N;
        float *ma=malloc(2*na*sizeof(float)), *mb=malloc(2*nb*sizeof(float));
        for(size_t i=0;i<na;i++){ ma[2*i]=((float)((int)(i%7)-3))*0.25f; ma[2*i+1]=((float)((int)((i*3)%5)-2))*0.25f; }
        for(size_t i=0;i<nb;i++){ mb[2*i]=((float)((int)((i*5)%7)-3))*0.25f; mb[2*i+1]=((float)((int)((i*2)%5)-2))*0.25f; }
        mlx_array ma_arr=mlx_array_new_data(ma,(int[]){M,K},2,MLX_COMPLEX64);
        mlx_array mb_arr=mlx_array_new_data(mb,(int[]){K,N},2,MLX_COMPLEX64);
        free(ma); free(mb);
        RUN(mlx_matmul(&y,ma_arr,mb_arr,s));
        release(mb_arr); release(ma_arr); release(b); release(a);
        return;
    }
    // p == 50: multi-block sort (N=2048).
    {
        const int N=2048;
        float *sv=malloc(2*(size_t)N*sizeof(float));
        for(int i=0;i<N;i++){
            sv[2*i]=(float)(((i*73)%199)-100);
            sv[2*i+1]=(float)(((i*37)%101)-50);
        }
        mlx_array sa=mlx_array_new_data(sv,(int[]){N},1,MLX_COMPLEX64);
        free(sv);
        RUN(mlx_sort_axis(&y,sa,0,s));
        release(sa); release(b); release(a);
    }
}

// FORM: complex64_1484_cpu seeds=0 rank=0..0 param=0..27
static void f_complex64_1484_cpu(const row *r) {
    int p=r->param;
    static const float av[12]={0.5f,-0.25f, -0.4f,0.3f, 0.6f,0.2f, -0.25f,-0.5f, 1.25f,-0.75f, -0.75f,0.5f};
    static const float bv[12]={-0.5f,0.75f, 0.25f,-0.5f, 1.0f,0.25f, 0.5f,0.5f, -0.25f,1.0f, 0.75f,-0.25f};
    mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
    mlx_array b=mlx_array_new_data(bv,(int[]){2,3},2,MLX_COMPLEX64);
    if(p<=19) {
        switch(p) {
            case 0: RUN(mlx_exp(&y,a,cpu_s)); break;
            case 1: RUN(mlx_log(&y,a,cpu_s)); break;
            case 2: RUN(mlx_log1p(&y,a,cpu_s)); break;
            case 3: RUN(mlx_log2(&y,a,cpu_s)); break;
            case 4: RUN(mlx_log10(&y,a,cpu_s)); break;
            case 5: RUN(mlx_tanh(&y,a,cpu_s)); break;
            case 6: RUN(mlx_sqrt(&y,a,cpu_s)); break;
            case 7: RUN(mlx_rsqrt(&y,a,cpu_s)); break;
            case 8: RUN(mlx_sign(&y,a,cpu_s)); break;
            case 9: RUN(mlx_cos(&y,a,cpu_s)); break;
            case 10: RUN(mlx_sin(&y,a,cpu_s)); break;
            case 11: RUN(mlx_square(&y,a,cpu_s)); break;
            case 12: RUN(mlx_tan(&y,a,cpu_s)); break;
            case 13: RUN(mlx_arcsin(&y,a,cpu_s)); break;
            case 14: RUN(mlx_arccos(&y,a,cpu_s)); break;
            case 15: RUN(mlx_arctan(&y,a,cpu_s)); break;
            case 16: RUN(mlx_sinh(&y,a,cpu_s)); break;
            case 17: RUN(mlx_cosh(&y,a,cpu_s)); break;
            case 18: RUN(mlx_round(&y,a,1,cpu_s)); break;
            default: RUN(mlx_reciprocal(&y,a,cpu_s)); break;
        }
        release(b); release(a);
        return;
    }
    if(p==20) {
        static const float ev[8]={100.0f,0.0f, -100.0f,0.0f, 0.0f,0.0f, 0.5f,-0.25f};
        mlx_array ez=mlx_array_new_data(ev,(int[]){4},1,MLX_COMPLEX64);
        RUN(mlx_exp(&y,ez,cpu_s));
        release(ez); release(b); release(a);
        return;
    }
    switch(p) {
        case 21: RUN(mlx_logcumsumexp_axis(&y,a,1,false,true,cpu_s)); break;
        case 22: RUN(mlx_prod_axis(&y,a,1,false,cpu_s)); break;
        case 23: RUN(mlx_min_axis(&y,a,1,false,cpu_s)); break;
        case 24: RUN(mlx_max_axis(&y,a,1,false,cpu_s)); break;
        case 25: RUN(mlx_sort_axis(&y,a,1,cpu_s)); break;
        case 26: RUN(mlx_argsort_axis(&y,a,1,cpu_s)); break;
        default: {
            mlx_array bt=mlx_array_new_data(bv,(int[]){3,2},2,MLX_COMPLEX64);
            mlx_array c=mlx_array_new_data(av,(int[]){2,2},2,MLX_COMPLEX64);
            RUN(mlx_addmm(&y,c,a,bt,1.5f,-0.5f,cpu_s));
            release(c); release(bt);
            break;
        }
    }
    release(b); release(a);
}

// Remaining #547 complex64 generic ops (floor_divide, logsumexp, softmax, abs, multiply, copy,
// contiguous, logical_and, logical_or, max, mean).
// FORM: complex64_547 seeds=0 rank=0..0 param=0..15
static void f_complex64_547(const row *r) {
    int p=r->param;
    static const float av[12]={0.5f,-0.25f, -0.4f,0.3f, 0.6f,0.2f, -0.25f,-0.5f, 1.25f,-0.75f, -0.75f,0.5f};
    static const float bv[12]={-0.5f,0.75f, 0.25f,-0.5f, 1.0f,0.25f, 0.5f,0.5f, -0.25f,1.0f, 0.75f,-0.25f};
    mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
    mlx_array b=mlx_array_new_data(bv,(int[]){2,3},2,MLX_COMPLEX64);
    switch(p) {
        case 0: RUN(mlx_floor_divide(&y,a,b,s)); break;
        case 1: RUN(mlx_floor_divide(&y,a,b,cpu_s)); break;
        case 2: RUN(mlx_logsumexp_axis(&y,a,1,false,s)); break;
        case 3: RUN(mlx_logsumexp_axis(&y,a,1,true,s)); break;
        case 4: RUN(mlx_logsumexp(&y,a,false,s)); break;
        case 5: RUN(mlx_softmax_axis(&y,a,1,false,s)); break;
        case 6: RUN(mlx_softmax_axis(&y,a,1,true,s)); break;
        case 7: RUN(mlx_softmax(&y,a,false,s)); break;
        case 8: RUN(mlx_abs(&y,a,s)); break;
        case 9: RUN(mlx_multiply(&y,a,b,s)); break;
        case 10: RUN(mlx_copy(&y,a,s)); break;
        case 11: {
            mlx_array t=mlx_array_new();
            OK(mlx_transpose(&t,a,s));
            RUN(mlx_contiguous(&y,t,false,s));
            release(t);
            break;
        }
        case 12:
        case 13: {
            static const float zav[12]={0.0f,0.0f, 0.0f,1.5f, 1.0f,0.0f, 0.0f,0.0f, -0.5f,0.5f, -0.0f,-0.0f};
            static const float zbv[12]={0.0f,0.0f, 1.0f,0.0f, 0.0f,0.0f, 0.0f,-2.0f, 0.0f,0.25f, 0.0f,0.0f};
            mlx_array za=mlx_array_new_data(zav,(int[]){2,3},2,MLX_COMPLEX64);
            mlx_array zb=mlx_array_new_data(zbv,(int[]){2,3},2,MLX_COMPLEX64);
            if(p==12) RUN(mlx_logical_and(&y,za,zb,s));
            else RUN(mlx_logical_or(&y,za,zb,s));
            release(zb); release(za);
            break;
        }
        case 14: RUN(mlx_max(&y,a,false,s)); break;
        default: RUN(mlx_mean(&y,a,false,s)); break;
    }
    release(b); release(a);
}

// All 27 mlx_astype pairs involving complex64 (#547):
// 0..11: real device dtypes -> complex64 (GPU); 12..23: complex64 -> real device dtypes (GPU);
// 24: complex64 -> complex64 (GPU); 25: float64 -> complex64 (CPU); 26: complex64 -> float64 (CPU).
// FORM: complex64_astype_547 seeds=0 rank=0..0 param=0..26
static void f_complex64_astype_547(const row *r) {
    static const mlx_dtype real_dts[12]={
        MLX_BOOL, MLX_UINT8, MLX_UINT16, MLX_UINT32, MLX_UINT64,
        MLX_INT8, MLX_INT16, MLX_INT32, MLX_INT64,
        MLX_FLOAT16, MLX_FLOAT32, MLX_BFLOAT16
    };
    static const float cv[12]={0.0f,1.5f, 1.0f,-2.5f, 2.0f,0.0f, 3.0f,4.0f, 5.0f,-0.5f, 0.0f,0.0f};
    int p=r->param;
    if(p<12) {
        mlx_array x=make(real_dts[p],(int[]){2,3},2,7);
        RUN(mlx_astype(&y,x,MLX_COMPLEX64,s));
        release(x);
        return;
    }
    if(p<24) {
        mlx_array c=mlx_array_new_data(cv,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_astype(&y,c,real_dts[p-12],s));
        release(c);
        return;
    }
    if(p==24) {
        mlx_array c=mlx_array_new_data(cv,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_astype(&y,c,MLX_COMPLEX64,s));
        release(c);
        return;
    }
    if(p==25) {
        static const double dv[6]={0.0, 1.5, 2.25, 3.0, -4.5, 0.0};
        mlx_array d=mlx_array_new_data(dv,(int[]){2,3},2,MLX_FLOAT64);
        RUN(mlx_astype(&y,d,MLX_COMPLEX64,cpu_s));
        release(d);
        return;
    }
    {
        mlx_array c=mlx_array_new_data(cv,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_astype(&y,c,MLX_FLOAT64,cpu_s));
        release(c);
    }
}

static int refused_or_eval_failed(int rc, mlx_array *out) {
    int r = (rc != 0) ? 1 : (mlx_array_eval(*out) != 0);
    release(*out);
    *out = mlx_array_new();
    return r;
}

// #547 refusal parity: mlx_negative(bool) and the 11 generic exports MLX refuses on complex64 GPU.
// FORM: dtype_refusals_547 seeds=0 rank=0..0 param=-
static void f_dtype_refusals_547(const row *r) {
    static const bool bv[6]={true,false,true,false,true,false};
    static const float cv[12]={0.5f,-0.25f, -0.4f,0.3f, 0.6f,0.2f, -0.25f,-0.5f, 1.25f,-0.75f, -0.75f,0.5f};
    mlx_array b=mlx_array_new_data(bv,(int[]){2,3},2,MLX_BOOL);
    mlx_array c=mlx_array_new_data(cv,(int[]){2,3},2,MLX_COMPLEX64);
    mlx_array out=mlx_array_new();
    int32_t refused[12];
    mlx_set_error_handler(ignore_error,NULL,NULL);
    refused[0]=refused_or_eval_failed(mlx_negative(&out,b,s),&out);
    refused[1]=refused_or_eval_failed(mlx_argmax_axis(&out,c,1,false,s),&out);
    refused[2]=refused_or_eval_failed(mlx_bitwise_and(&out,c,c,s),&out);
    refused[3]=refused_or_eval_failed(mlx_bitwise_xor(&out,c,c,s),&out);
    refused[4]=refused_or_eval_failed(mlx_ceil(&out,c,s),&out);
    refused[5]=refused_or_eval_failed(mlx_erf(&out,c,s),&out);
    refused[6]=refused_or_eval_failed(mlx_floor(&out,c,s),&out);
    refused[7]=refused_or_eval_failed(mlx_left_shift(&out,c,c,s),&out);
    refused[8]=refused_or_eval_failed(mlx_remainder(&out,c,c,s),&out);
    refused[9]=refused_or_eval_failed(mlx_right_shift(&out,c,c,s),&out);
    refused[10]=refused_or_eval_failed(mlx_sigmoid(&out,c,s),&out);
    refused[11]=refused_or_eval_failed(mlx_to_fp8(&out,c,s),&out);
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,12);
    release(out); release(c); release(b);
}

// #547 extended complex64 ops (diff, tril, triu, searchsorted, slice_update*, slice_dynamic,
// slice_update_dynamic on GPU+CPU; arcsinh, arccosh, arctanh, arange, argmax*, argmin* on CPU + GPU refusals).
// FORM: complex64_547_ext seeds=0 rank=0..0 param=0..33
static void f_complex64_547_ext(const row *r) {
    int p=r->param;
    static const float av[12]={0.5f,-0.25f, -0.4f,0.3f, 0.6f,0.2f, -0.25f,-0.5f, 1.25f,-0.75f, -0.75f,0.5f};
    static const float uv[8]={2.0f,-1.0f, -0.5f,0.75f, 1.5f,0.25f, -1.25f,2.0f};
    static const float sqv[18]={1.0f,0.5f, 2.0f,-1.0f, 3.0f,0.25f, 4.0f,-0.5f, 5.0f,1.5f, 6.0f,-2.0f, 7.0f,0.0f, 8.0f,0.75f, 9.0f,-0.25f};
    static const float seqv[10]={-2.0f,0.0f, -0.5f,1.0f, 0.5f,-1.0f, 0.5f,2.0f, 3.0f,0.0f};
    static const float qv[8]={-3.0f,0.0f, 0.5f,-1.0f, 0.5f,0.0f, 4.0f,0.0f};
    mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
    mlx_array u=mlx_array_new_data(uv,(int[]){2,2},2,MLX_COMPLEX64);
    mlx_array sq=mlx_array_new_data(sqv,(int[]){3,3},2,MLX_COMPLEX64);
    mlx_array seq=mlx_array_new_data(seqv,(int[]){5},1,MLX_COMPLEX64);
    mlx_array q=mlx_array_new_data(qv,(int[]){4},1,MLX_COMPLEX64);
    mlx_array st=mlx_array_new_data((int32_t[]){1},(int[]){1},1,MLX_INT32);
    switch(p) {
        case 0: RUN(mlx_diff(&y,a,1,1,s)); break;
        case 1: RUN(mlx_diff(&y,a,1,1,cpu_s)); break;
        case 2: RUN(mlx_tril(&y,sq,0,s)); break;
        case 3: RUN(mlx_triu(&y,sq,1,s)); break;
        case 4: RUN(mlx_tril(&y,sq,-1,cpu_s)); break;
        case 5: RUN(mlx_searchsorted(&y,seq,q,"left",s)); break;
        case 6: RUN(mlx_searchsorted(&y,seq,q,"right",s)); break;
        case 7: RUN(mlx_searchsorted(&y,seq,q,"left",cpu_s)); break;
        case 8: RUN(mlx_slice_update(&y,a,u,(int[]){0,1},2,(int[]){2,3},2,(int[]){1,1},2,s)); break;
        case 9: RUN(mlx_slice_update(&y,a,u,(int[]){0,2},2,(int[]){2,0},2,(int[]){1,-1},2,s)); break;
        case 10: RUN(mlx_slice_update(&y,a,u,(int[]){0,1},2,(int[]){2,3},2,(int[]){1,1},2,cpu_s)); break;
        case 11: RUN(mlx_slice_update_add(&y,a,u,(int[]){0,1},2,(int[]){2,3},2,(int[]){1,1},2,s)); break;
        case 12: RUN(mlx_slice_update_prod(&y,a,u,(int[]){0,1},2,(int[]){2,3},2,(int[]){1,1},2,s)); break;
        case 13: RUN(mlx_slice_update_max(&y,a,u,(int[]){0,1},2,(int[]){2,3},2,(int[]){1,1},2,s)); break;
        case 14: RUN(mlx_slice_update_min(&y,a,u,(int[]){0,1},2,(int[]){2,3},2,(int[]){1,1},2,s)); break;
        case 15: RUN(mlx_slice_update_add(&y,a,u,(int[]){0,1},2,(int[]){2,3},2,(int[]){1,1},2,cpu_s)); break;
        case 16: RUN(mlx_slice_dynamic(&y,a,st,(int[]){1},1,(int[]){2,2},2,s)); break;
        case 17: RUN(mlx_slice_dynamic(&y,a,st,(int[]){1},1,(int[]){2,2},2,cpu_s)); break;
        case 18: RUN(mlx_slice_update_dynamic(&y,a,u,st,(int[]){1},1,s)); break;
        case 19: RUN(mlx_slice_update_dynamic(&y,a,u,st,(int[]){1},1,cpu_s)); break;
        case 20: RUN(mlx_arcsinh(&y,a,cpu_s)); break;
        case 21: {
            static const float cv2[8]={1.5f,0.25f, 2.0f,-1.0f, -1.5f,0.5f, 0.5f,1.25f};
            mlx_array c2=mlx_array_new_data(cv2,(int[]){2,2},2,MLX_COMPLEX64);
            RUN(mlx_arccosh(&y,c2,cpu_s));
            release(c2);
            break;
        }
        case 22: RUN(mlx_arctanh(&y,a,cpu_s)); break;
        case 23: RUN(mlx_arange(&y,1.5,4.5,0.5,MLX_COMPLEX64,cpu_s)); break;
        case 24: RUN(mlx_argmax(&y,a,false,cpu_s)); break;
        case 25: RUN(mlx_argmin(&y,a,false,cpu_s)); break;
        case 26: RUN(mlx_argmax_axis(&y,a,1,false,cpu_s)); break;
        case 27: RUN(mlx_argmin_axis(&y,a,1,false,cpu_s)); break;
        case 28: {
            mlx_array out=mlx_array_new();
            int32_t refused[7];
            mlx_set_error_handler(ignore_error,NULL,NULL);
            refused[0]=refused_or_eval_failed(mlx_arcsinh(&out,a,s),&out);
            refused[1]=refused_or_eval_failed(mlx_arccosh(&out,a,s),&out);
            refused[2]=refused_or_eval_failed(mlx_arctanh(&out,a,s),&out);
            refused[3]=refused_or_eval_failed(mlx_arange(&out,0.0,4.0,1.0,MLX_COMPLEX64,s),&out);
            refused[4]=refused_or_eval_failed(mlx_argmax(&out,a,false,s),&out);
            refused[5]=refused_or_eval_failed(mlx_argmin(&out,a,false,s),&out);
            refused[6]=refused_or_eval_failed(mlx_argmin_axis(&out,a,1,false,s),&out);
            mlx_set_error_handler(report_error,NULL,NULL);
            emit_ints(r->id,refused,7);
            release(out);
            break;
        }
        case 29:
        case 30: {
            mlx_array h=mlx_array_new(), hr=mlx_array_new(), ht=mlx_array_new();
            if(p==29) {
                OK(mlx_arange(&h,0.0,6.0,1.0,MLX_COMPLEX64,cpu_s));
                OK(mlx_reshape(&hr,h,(int[]){3,2},2,cpu_s));
                OK(mlx_transpose(&ht,hr,cpu_s));
                RUN(mlx_slice_dynamic(&y,ht,st,(int[]){1},1,(int[]){2,2},2,s));
            } else {
                OK(mlx_arange(&h,10.0,14.0,1.0,MLX_COMPLEX64,cpu_s));
                OK(mlx_reshape(&hr,h,(int[]){2,2},2,cpu_s));
                OK(mlx_transpose(&ht,hr,cpu_s));
                RUN(mlx_slice_update(&y,a,ht,(int[]){0,1},2,(int[]){2,3},2,(int[]){1,1},2,s));
            }
            release(ht); release(hr); release(h);
            break;
        }
        case 31: RUN(mlx_arange(&y,16777217.0,16777221.0,1.0,MLX_COMPLEX64,cpu_s)); break;
        case 32:
        default: {
            float qnan=NAN;
            float s5v[10]={0.0f,0.0f, 1.0f,2.0f, qnan,2.0f, 1.0f,qnan, 3.0f,4.0f};
            float u4v[8]={qnan,5.0f, 2.0f,5.0f, 2.0f,5.0f, 2.0f,qnan};
            mlx_array s5=mlx_array_new_data(s5v,(int[]){5},1,MLX_COMPLEX64);
            mlx_array u4=mlx_array_new_data(u4v,(int[]){4},1,MLX_COMPLEX64);
            if(p==32) RUN(mlx_slice_update_max(&y,s5,u4,(int[]){1},1,(int[]){5},1,(int[]){1},1,cpu_s));
            else RUN(mlx_slice_update_min(&y,s5,u4,(int[]){1},1,(int[]){5},1,(int[]){1},1,cpu_s));
            release(u4); release(s5);
            break;
        }
    }
    release(st); release(q); release(seq); release(sq); release(u); release(a);
}
