// Parity forms for unary (included via forms.inc; metadata parsed by parity.py).

// FORM: clip seeds=1 rank=1..6 param=-
static void f_clip(const row *r) {
    mlx_array x=in(r,0),low=mlx_array_new_float(.25f),high=mlx_array_new_float(1.f);
    RUN(mlx_clip(&y,x,low,high,s));
    release(x); release(low); release(high);
}

// FORM: round_all16 seeds=0 rank=1..1 param=0..2
static void f_round_all16(const row *r) {
    static const int decs[3]={0,1,-1};
    mlx_array x=in_all16(r,0);
    RUN(mlx_round(&y,x,decs[r->param],s));
    release(x);
}

// FORM: round_decimals seeds=1 rank=1..6 param=0,1,-1
static void f_round_decimals(const row *r) {
    mlx_array x=in(r,0);
    RUN(mlx_round(&y,x,r->param,s));
    release(x);
}

static void run_strided_unary_op(const row *r,mlx_array v) {
    switch(r->param){
        case 0: RUN(mlx_sigmoid(&y,v,s)); break;
        case 1: RUN(mlx_exp(&y,v,s)); break;
        case 2: RUN(mlx_tanh(&y,v,s)); break;
        case 3: RUN(mlx_log1p(&y,v,s)); break;
        default: exit(3);
    }
}

// FORM: unary_strided_1d seeds=1 rank=1..1 param=0..3
static void f_unary_strided_1d(const row *r) {
    note_input(r,r->dt);
    mlx_array base=make_with(r->dt,r->dims,1,r->seeds[0],signed_value);
    mlx_array v=mlx_array_new();
    OK(mlx_slice(&v,base,(int[]){0},1,r->dims,1,(int[]){2},1,s));
    release(base);
    run_strided_unary_op(r,v);
    release(v);
}

// FORM: unary_strided_2d seeds=1 rank=2..2 param=0..3
static void f_unary_strided_2d(const row *r) {
    note_input(r,r->dt);
    mlx_array base=make_with(r->dt,r->dims,2,r->seeds[0],signed_value);
    mlx_array v=mlx_array_new();
    OK(mlx_transpose(&v,base,s));
    release(base);
    run_strided_unary_op(r,v);
    release(v);
}

// FORM: unary_strided_3d seeds=1 rank=3..3 param=0..3
static void f_unary_strided_3d(const row *r) {
    note_input(r,r->dt);
    mlx_array base=make_with(r->dt,r->dims,3,r->seeds[0],signed_value);
    mlx_array v=mlx_array_new();
    OK(mlx_transpose_axes(&v,base,(int[]){2,0,1},3,s));
    release(base);
    run_strided_unary_op(r,v);
    release(v);
}

// FORM: unary_strided_4d seeds=1 rank=4..4 param=0..3
static void f_unary_strided_4d(const row *r) {
    note_input(r,r->dt);
    mlx_array base=make_with(r->dt,r->dims,4,r->seeds[0],signed_value);
    mlx_array v=mlx_array_new();
    OK(mlx_transpose_axes(&v,base,(int[]){2,0,3,1},4,s));
    release(base);
    run_strided_unary_op(r,v);
    release(v);
}

// FORM: erfinv_grid seeds=0 rank=1..1 param=-
static void f_erfinv_grid(const row *r) {
    note_input(r,r->dt);
    int n=r->dims[0];
    unsigned char *data=malloc((size_t)n*4);
    for(int i=0;i<n;i++){
        float v=-1.f+(2.f*i+1.f)/n;
        switch(r->dt){
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: exit(3);
        }
    }
    mlx_array x=mlx_array_new_data(data,r->dims,1,r->dt);
    free(data);
    RUN(mlx_erfinv(&y,x,s));
    release(x);
}

// FORM: inf_preds seeds=1 rank=2..2 param=0..5
static void f_inf_preds(const row *r) {
    // param: 0=isinf float specials, 1=isposinf float specials, 2=isneginf float specials,
    // 3=isinf int/bool, 4=isposinf int/bool, 5=isneginf int/bool.
    if(r->param<3){
        note_input(r,r->dt);
        const float vals[8]={-INFINITY, INFINITY, NAN, -0.0f, 0.0f, 1.5f, -3.25f, INFINITY};
        mlx_array x=make_float_bits(r->dt,(int[]){2,4},2,vals,8);
        if(r->param==0) RUN(mlx_isinf(&y,x,s));
        else if(r->param==1) RUN(mlx_isposinf(&y,x,s));
        else RUN(mlx_isneginf(&y,x,s));
        release(x);
    }else{
        mlx_array x=in(r,0);
        if(r->param==3) RUN(mlx_isinf(&y,x,s));
        else if(r->param==4) RUN(mlx_isposinf(&y,x,s));
        else RUN(mlx_isneginf(&y,x,s));
        release(x);
    }
}

// FORM: nan_to_num_op seeds=1 rank=2..2 param=0..4
static void f_nan_to_num_op(const row *r) {
    // param: 0=default (nan=0, posinf=none, neginf=none), 1=custom all,
    // 2=nan=+inf (posinf must NOT overwrite replaced nan), 3=non-float passthrough,
    // 4=nan=-NaN (host bfloat16 cast must produce stock's 0x7FC0).
    if(r->param==3){
        mlx_array x=in(r,0);
        RUN(mlx_nan_to_num(&y,x,0.0f,(mlx_optional_float){0},(mlx_optional_float){0},s));
        release(x);
        return;
    }
    note_input(r,r->dt);
    const float vals[8]={NAN, INFINITY, -INFINITY, -0.0f, 0.0f, 1.5f, -2.5f, order_val_at(7)};
    mlx_array x=make_float_bits(r->dt,(int[]){2,4},2,vals,8);
    if(r->param==0){
        RUN(mlx_nan_to_num(&y,x,0.0f,(mlx_optional_float){0},(mlx_optional_float){0},s));
    }else if(r->param==1){
        RUN(mlx_nan_to_num(&y,x,-1.5f,(mlx_optional_float){.value=100.0f,.has_value=true},(mlx_optional_float){.value=-100.0f,.has_value=true},s));
    }else if(r->param==2){
        RUN(mlx_nan_to_num(&y,x,INFINITY,(mlx_optional_float){.value=42.0f,.has_value=true},(mlx_optional_float){.value=-42.0f,.has_value=true},s));
    }else{
        uint32_t neg_nan_u=0xffc00000u;
        float neg_nan;
        memcpy(&neg_nan,&neg_nan_u,4);
        RUN(mlx_nan_to_num(&y,x,neg_nan,(mlx_optional_float){0},(mlx_optional_float){0},s));
    }
    release(x);
}

// FORM: to_fp8_strided seeds=1 rank=2..2 param=-
static void f_to_fp8_strided(const row *r) {
    mlx_array x=in(r,0),xt=mlx_array_new();
    OK(mlx_transpose(&xt,x,s));
    RUN(mlx_to_fp8(&y,xt,s));
    release(x); release(xt);
}

// FORM: from_fp8_dtype seeds=1 rank=1..6 param=-
static void f_from_fp8_dtype(const row *r) {
    mlx_array x=in(r,0),codes=mlx_array_new();
    OK(mlx_to_fp8(&codes,x,s));
    RUN(mlx_from_fp8(&y,codes,r->dt,s));
    release(x); release(codes);
}

// FORM: from_fp8_all256 seeds=0 rank=1..1 param=-
static void f_from_fp8_all256(const row *r) {
    uint8_t bytes[256];
    for(int i=0;i<256;i++) bytes[i]=(uint8_t)i;
    mlx_array codes=mlx_array_new_data(bytes,(int[]){256},1,MLX_UINT8);
    RUN(mlx_from_fp8(&y,codes,r->dt,s));
    release(codes);
}

// FORM: from_fp8_strided seeds=0 rank=2..2 param=-
static void f_from_fp8_strided(const row *r) {
    uint8_t bytes[256];
    for(int i=0;i<256;i++) bytes[i]=(uint8_t)i;
    mlx_array codes=mlx_array_new_data(bytes,(int[]){16,16},2,MLX_UINT8),ct=mlx_array_new();
    OK(mlx_transpose(&ct,codes,s));
    RUN(mlx_from_fp8(&y,ct,r->dt,s));
    release(codes); release(ct);
}
