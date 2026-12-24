// Parity forms for rope (included via forms.inc; metadata parsed by parity.py).

static const mlx_optional_float rope_base={10000,true};

// FORM: rope seeds=1 rank=4..4 param=-
X_FORM(f_rope,mlx_fast_rope(&y,x,r->dims[3],false,rope_base,1,13,none,s))

// param: the position offset.
// FORM: rope_dynamic seeds=1 rank=4..4 param=int
static void f_rope_dynamic(const row *r) {
    mlx_array x=in(r,0),offset=mlx_array_new_int(r->param);
    RUN(mlx_fast_rope_dynamic(&y,x,r->dims[3],false,rope_base,1,offset,none,s));
    release(x); release(offset);
}

// Partial RoPE:
// param 0: dims = D - 8, NeoX, scale 0.75; param 1: dims = D - 8, traditional, scale 0.75;
// param 2: partial_rotary_factor 0.75 (dims = 3*D/4), NeoX, scale 1.0;
// param 3: partial_rotary_factor 0.50 (dims = D/2), NeoX, scale 1.0.
// FORM: rope_partial seeds=1 rank=4..4 param=0..3
static void f_rope_partial(const row *r) {
    mlx_array x=in(r,0);
    int d=r->dims[3];
    int dims=(r->param==2)?(3*d/4):(r->param==3)?(d/2):(d-8);
    bool trad=(r->param==1);
    float sc=(r->param<=1)?0.75f:1.f;
    RUN(mlx_fast_rope(&y,x,dims,trad,rope_base,sc,13,none,s));
    release(x);
}

// Partial dynamic RoPE: param bit 0 = traditional, bit 1 = per-batch offsets (else broadcast scalar).
// FORM: rope_dynamic_partial seeds=1 rank=4..4 param=0..3
static void f_rope_dynamic_partial(const row *r) {
    mlx_array x=in(r,0);
    int dims=r->dims[3]-8;
    mlx_array offset;
    if(r->param&2) {
        int b=r->dims[0];
        int32_t *offs=malloc((size_t)b*sizeof(int32_t));
        for(int i=0;i<b;i++) offs[i]=5+i*14;
        offset=mlx_array_new_data(offs,&b,1,MLX_INT32);
        free(offs);
    } else {
        offset=mlx_array_new_int(13);
    }
    RUN(mlx_fast_rope_dynamic(&y,x,dims,(r->param&1)!=0,rope_base,0.75f,offset,none,s));
    release(x); release(offset);
}

// Llama-3-style explicit f32 freqs vector of length dims / 2.
static mlx_array make_rope_freqs(int half_d) {
    float *vals=malloc((size_t)half_d*sizeof(float));
    for(int i=0;i<half_d;i++) {
        // Non-uniform scaled periods (base 500000 with low/high-freq piecewise blend).
        double exp_term=pow(500000.0,(double)(2*i)/(double)(2*half_d));
        double scale_fac=(i<half_d/3)?1.0:(i<2*half_d/3)?4.0:8.0;
        vals[i]=(float)(exp_term*scale_fac);
    }
    mlx_array f=mlx_array_new_data(vals,&half_d,1,MLX_FLOAT32);
    free(vals);
    return f;
}

// Explicit-freqs static RoPE:
// param 0: full dims, NeoX; param 1: partial dims (D-8), traditional, scale 0.75;
// param 2: strided input ([B,S,H,D] swapaxes(1,2) -> [B,H,S,D]), full dims, NeoX;
// param 3: partial_rotary_factor 0.75 (dims = 3*D/4), contiguous, NeoX;
// param 4: partial_rotary_factor 0.75 (dims = 3*D/4), strided swapaxes(1,2), NeoX;
// param 5: partial_rotary_factor 0.50 (dims = D/2), contiguous, NeoX;
// param 6: partial_rotary_factor 0.50 (dims = D/2), strided swapaxes(1,2), NeoX.
// FORM: rope_freqs seeds=1 rank=4..4 param=0..6
static void f_rope_freqs(const row *r) {
    int d=r->dims[3];
    int dims=(r->param==1)?(d-8):(r->param==3||r->param==4)?(3*d/4):(r->param==5||r->param==6)?(d/2):d;
    bool strided=(r->param==2||r->param==4||r->param==6);
    mlx_array freqs=make_rope_freqs(dims/2);
    mlx_optional_float no_base={0,false};
    if(strided) {
        note_input(r,r->dt);
        int raw_d[4]={r->dims[0],r->dims[2],r->dims[1],r->dims[3]};
        mlx_array x_raw=make(r->dt,raw_d,4,r->seeds[0]), x=mlx_array_new();
        OK(mlx_swapaxes(&x,x_raw,1,2,s));
        RUN(mlx_fast_rope(&y,x,dims,false,no_base,1.f,19,freqs,s));
        release(x_raw); release(x);
    } else {
        mlx_array x=in(r,0);
        float sc=(r->param==1)?0.75f:1.f;
        RUN(mlx_fast_rope(&y,x,dims,r->param==1,no_base,sc,19,freqs,s));
        release(x);
    }
    release(freqs);
}

// Explicit-freqs dynamic RoPE: bit 0 = traditional + partial dims (D-8, scale 0.75), bit 1 = per-batch offsets.
// FORM: rope_dynamic_freqs seeds=1 rank=4..4 param=0..3
static void f_rope_dynamic_freqs(const row *r) {
    mlx_array x=in(r,0);
    bool trad=(r->param&1)!=0;
    int dims=trad?(r->dims[3]-8):r->dims[3];
    float sc=trad?0.75f:1.f;
    mlx_array freqs=make_rope_freqs(dims/2);
    mlx_array offset;
    if(r->param&2) {
        int b=r->dims[0];
        int32_t *offs=malloc((size_t)b*sizeof(int32_t));
        for(int i=0;i<b;i++) offs[i]=7+i*17;
        offset=mlx_array_new_data(offs,&b,1,MLX_INT32);
        free(offs);
    } else {
        offset=mlx_array_new_int(19);
    }
    mlx_optional_float no_base={0,false};
    RUN(mlx_fast_rope_dynamic(&y,x,dims,trad,no_base,sc,offset,freqs,s));
    release(x); release(offset); release(freqs);
}
