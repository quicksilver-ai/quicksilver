// Parity forms for quant (included via forms.inc; metadata parsed by parity.py).

// FORM: from_fp8 seeds=1 rank=1..6 param=-
static void f_from_fp8(const row *r) {
    mlx_array x=in(r,0),codes=mlx_array_new();
    OK(mlx_to_fp8(&codes,x,s));
    RUN(mlx_from_fp8(&y,codes,MLX_FLOAT32,s));
    release(x); release(codes);
}

// FORM: qqmm seeds=2 rank=2..2 param=-
static void f_qqmm(const row *r) { matmul_form(r,2); }

// a: (E,1,K) seeds[0]; w: (E,32,K) seeds[1].
// FORM: gather_qqmm seeds=2 rank=3..3 param=-
static void f_gather_qqmm(const row *r) {
    mlx_array a=in(r,0),w=RAMP(r->dt,r->seeds[1],r->dims[0],32,r->dims[2]),ids=expert_ids();
    mlx_optional_int def={0};
    RUN(mlx_gather_qqmm(&y,a,w,none,ids,ids,def,def,"mxfp4",none,none,false,s));
    release(a); release(w); release(ids);
}

// Affine quantize of w at group_size gs and bits; releases w.
static void quantize_w(mlx_array w,mlx_optional_int gs,mlx_optional_int bits,mlx_array *packed,mlx_array *scales,mlx_array *biases) {
    mlx_vector_array parts=mlx_vector_array_new();
    OK(mlx_quantize(&parts,w,gs,bits,"affine",none,s));
    *packed=mlx_array_new(); *scales=mlx_array_new(); *biases=mlx_array_new();
    OK(mlx_vector_array_get(packed,parts,0));
    OK(mlx_vector_array_get(scales,parts,1));
    OK(mlx_vector_array_get(biases,parts,2));
    OK(mlx_vector_array_free(parts));
    release(w);
}

// Affine 4-bit, group 64, of w: (N,K) seeds[0].
static const mlx_optional_int group64={64,true},bits4={4,true};

static void quantize(const row *r,mlx_array *packed,mlx_array *scales,mlx_array *biases) {
    quantize_w(in(r,0),group64,bits4,packed,scales,biases);
}

// FORM: quantize seeds=1 rank=2..2 param=0..2
static void f_quantize(const row *r) {
    mlx_array part[3];
    quantize(r,&part[0],&part[1],&part[2]);
    emit(r->id,part[r->param]);
    for(int i=0;i<3;i++) release(part[i]);
}

// param = bits*10000 + group_size*10 + part: affine quantize of the hashed w: (N,K) seeds[0] at
// that width and group size. quantize_bits emits the part (0 packed, 1 scales, 2 biases);
// dequantize_bits emits the dequantized w in the row dtype.
static mlx_optional_int param_bits(const row *r) { return (mlx_optional_int){r->param/10000,true}; }

static mlx_optional_int param_group(const row *r) { return (mlx_optional_int){r->param/10%1000,true}; }

// FORM: quantize_bits seeds=1 rank=2..2 param=20320..20322,20640..20642,21280..21282,30320..30322,30640..30642,31280..31282,40320..40322,40640..40642,41280..41282,50320..50322,50640..50642,51280..51282,60320..60322,60640..60642,61280..61282,80320..80322,80640..80642,81280..81282
static void f_quantize_bits(const row *r) {
    mlx_array part[3];
    quantize_w(make_hashed(r),param_group(r),param_bits(r),&part[0],&part[1],&part[2]);
    emit(r->id,part[r->param%10]);
    for(int i=0;i<3;i++) release(part[i]);
}

// FORM: dequantize_bits seeds=1 rank=2..2 param=20320,20640,21280,30320,30640,31280,40320,40640,41280,50320,50640,51280,60320,60640,61280,80320,80640,81280
static void f_dequantize_bits(const row *r) {
    mlx_array packed,scales,biases;
    quantize_w(make_hashed(r),param_group(r),param_bits(r),&packed,&scales,&biases);
    RUN(mlx_dequantize(&y,packed,scales,biases,param_group(r),param_bits(r),"affine",none,(mlx_optional_dtype){r->dt,true},s));
    release(packed); release(scales); release(biases);
}

// x: (1,K) seeds[1].
// FORM: qmm seeds=2 rank=2..2 param=-
static void f_qmm(const row *r) {
    mlx_array packed,scales,biases,x=RAMP(r->dt,r->seeds[1],1,r->dims[1]);
    quantize(r,&packed,&scales,&biases);
    RUN(mlx_quantized_matmul(&y,x,packed,scales,biases,true,group64,bits4,"affine",s));
    release(x); release(packed); release(scales); release(biases);
}

// bf16 weights whose quantization groups differ: a hash of the index picks one of 256 values in
// [-2,2), so each group gets its own min and max (make_bf16_mixed repeats one set every 64).
static mlx_array make_bf16_hashed(const int *dims,int rank,int seed) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    uint16_t lut[256];
    for(int j=0;j<256;j++) lut[j]=bf16_bits((float)(j-128)/64.f+(float)(j%7)/448.f);
    uint16_t *data=malloc(n*sizeof(uint16_t));
    for(size_t i=0;i<n;i++) {
        uint32_t h=(uint32_t)i*2654435761u+(uint32_t)seed*40503u;
        h^=h>>15;
        h*=2246822519u;
        h^=h>>13;
        data[i]=lut[h&255u];
    }
    mlx_array x=mlx_array_new_data(data,dims,rank,MLX_BFLOAT16);
    free(data);
    return x;
}

// Affine quantization of w at bits and group size into part[] (packed, scales, biases). Returns
// false, with the row refused, when the provider refuses it.
static bool quantize_affine(const row *r,mlx_array w,int bits,int group,mlx_array part[3]) {
    mlx_vector_array parts=mlx_vector_array_new();
    for(int i=0;i<3;i++) part[i]=mlx_array_new();
    bool done=!mlx_quantize(&parts,w,(mlx_optional_int){group,true},(mlx_optional_int){bits,true},"affine",none,s);
    if(done) for(int i=0;i<3;i++) OK(mlx_vector_array_get(&part[i],parts,i));
    else refuse(r->id,"mlx_quantize");
    OK(mlx_vector_array_free(parts));
    return done;
}

static void release_parts(mlx_array part[3]) { for(int i=0;i<3;i++) release(part[i]); }

// Affine quantized_matmul at a served layout: x (M,K) is the row (seeds[1]); w (param=N,K) seeds[0]
// is quantized at the form's bits and group size, then used transposed. With bias (seeds[2]), the
// result is nn.QuantizedLinear's quantized_matmul(...) + bias.
static void qmm_affine(const row *r,int bits,int group,bool bias) {
    note_input(r,r->dt);
    int wdims[2]={r->param,r->dims[1]};
    bool bf16=r->dt==MLX_BFLOAT16;
    mlx_array x=bf16 ? make_bf16_mixed(r->dims,2,r->seeds[1]) : make_with(r->dt,r->dims,2,r->seeds[1],signed_value);
    mlx_array w=bf16 ? make_bf16_hashed(wdims,2,r->seeds[0]) : make_with(r->dt,wdims,2,r->seeds[0],bf16_hashed_value);
    mlx_array part[3],prod=mlx_array_new(),b=bias ? make_with(r->dt,&r->param,1,r->seeds[2],signed_value) : none;
    if(quantize_affine(r,w,bits,group,part)) {
        mlx_array *out=bias ? &prod : &y;
        int rc=mlx_quantized_matmul(out,x,part[0],part[1],part[2],true,(mlx_optional_int){group,true},
                                    (mlx_optional_int){bits,true},"affine",s);
        if(rc) refuse(r->id,"mlx_quantized_matmul");
        else if(bias) RUN(mlx_add(&y,prod,b,s));
        else emit(r->id,y);
    }
    release(w); release(x); release(prod); release_parts(part);
    if(bias) release(b);
}

// FORM: qmm_b8g64 seeds=2 rank=2..2 param=1,32,64,256,512,640,2048,4096,8192,12352,248320
static void f_qmm_b8g64(const row *r) { qmm_affine(r,8,64,false); }

// FORM: qmm_b8g128 seeds=2 rank=2..2 param=1,32,64,256,512,640,2048,4096,8192,12352,248320
static void f_qmm_b8g128(const row *r) { qmm_affine(r,8,128,false); }

// FORM: qmm_b6g64 seeds=2 rank=2..2 param=1,32,64,256,512,640,2048,4096,8192,12352,248320
static void f_qmm_b6g64(const row *r) { qmm_affine(r,6,64,false); }

// FORM: qmm_b3g128 seeds=2 rank=2..2 param=1,32,64,256,512,640,2048,4096,8192,12352,248320
static void f_qmm_b3g128(const row *r) { qmm_affine(r,3,128,false); }

// FORM: qmm_b4g64 seeds=2 rank=2..2 param=1,32,64,256,512,640,2048,4096,8192,12352,248320
static void f_qmm_b4g64(const row *r) { qmm_affine(r,4,64,false); }

// FORM: qlinear_b8g64 seeds=3 rank=2..2 param=8
static void f_qlinear_b8g64(const row *r) { qmm_affine(r,8,64,true); }

// Embedding and coarse-head layouts: w is the row (seeds[0]). dequantize takes no dtype, as the
// Python call passes none.
static void dequantize_affine(const row *r,int bits,int group) {
    note_input(r,r->dt);
    mlx_array w=make_bf16_hashed(r->dims,2,r->seeds[0]),part[3];
    if(quantize_affine(r,w,bits,group,part))
        RUN(mlx_dequantize(&y,part[0],part[1],part[2],(mlx_optional_int){group,true},
                           (mlx_optional_int){bits,true},"affine",none,(mlx_optional_dtype){0},s));
    release(w); release_parts(part);
}

// FORM: dequantize_b8g64 seeds=1 rank=2..2 param=-
static void f_dequantize_b8g64(const row *r) { dequantize_affine(r,8,64); }

// FORM: dequantize_b4g32 seeds=1 rank=2..2 param=-
static void f_dequantize_b4g32(const row *r) { dequantize_affine(r,4,32); }

// FORM: dequantize_b6g64 seeds=1 rank=2..2 param=-
static void f_dequantize_b6g64(const row *r) { dequantize_affine(r,6,64); }

// param: the output compared (0 packed, 1 scales, 2 biases).
// FORM: quantize_b3g128 seeds=1 rank=2..2 param=0..2
static void f_quantize_b3g128(const row *r) {
    note_input(r,r->dt);
    mlx_array w=make_bf16_hashed(r->dims,2,r->seeds[0]),part[3];
    if(quantize_affine(r,w,3,128,part)) emit(r->id,part[r->param]);
    release(w); release_parts(part);
}

// Sorted gather_qmm over E experts of (param=N,K), 4-bit group 64 (seeds[0]); x (B,1,K) is the row
// (seeds[1]); ids are B uint32 expert ids in ascending order.
static void gather_qmm_sorted(const row *r,int experts,const uint32_t *ids) {
    note_input(r,r->dt);
    int b=r->dims[0],k=r->dims[2];
    mlx_array x=make_with(r->dt,r->dims,r->rank,r->seeds[1],signed_value),part[3];
    mlx_array w=make_bf16_hashed((int[]){experts,r->param,k},3,r->seeds[0]);
    mlx_array idx=mlx_array_new_data(ids,&b,1,MLX_UINT32);
    if(quantize_affine(r,w,4,64,part))
        RUN(mlx_gather_qmm(&y,x,part[0],part[1],part[2],none,idx,true,group64,bits4,"affine",none,true,s));
    release(x); release(w); release(idx); release_parts(part);
}

// m5_gather_qmm_nax.py:1720 _CANARY_COUNTS: rows per expert, an empty expert among them.
// FORM: gather_qmm_canary seeds=2 rank=3..3 param=128
static void f_gather_qmm_canary(const row *r) {
    static const int counts[]={70,0,5,33,64,17,140,11};
    uint32_t ids[340];
    int n=0;
    for(int e=0;e<8;e++) for(int i=0;i<counts[e];i++) ids[n++]=(uint32_t)e;
    assert(n==r->dims[0]);
    gather_qmm_sorted(r,8,ids);
}

// B/8 tokens routed to 8 distinct experts each, sorted as moe_routes.sort_routes leaves them. The
// model has 256 experts; 64 keep B/E below 4, so MLX takes the same gather_qmv route
// (quantized.cpp:2754 takes gather_qmm_rhs only at B/E >= 4), with a quarter of the weight memory.
static int ascending(const void *a,const void *b) {
    uint32_t x=*(const uint32_t*)a,y=*(const uint32_t*)b;
    return (x>y)-(x<y);
}

// FORM: gather_qmm_routes seeds=2 rank=3..3 param=1024,2048
static void f_gather_qmm_routes(const row *r) {
    int b=r->dims[0];
    assert(b<4*64);
    uint32_t *ids=malloc((size_t)b*sizeof(uint32_t));
    for(int i=0;i<b;i++) ids[i]=(uint32_t)((i/8)*37+(i%8)*29)%64u;
    qsort(ids,(size_t)b,sizeof(uint32_t),ascending);
    gather_qmm_sorted(r,64,ids);
    free(ids);
}

// The (N,K) weight split into 2 experts; a: (2,1,K) seeds[1].
// FORM: gather_qmm seeds=2 rank=2..2 param=-
static void f_gather_qmm(const row *r) {
    int n=r->dims[0]/2,k=r->dims[1];
    mlx_array packed,scales,biases,a=RAMP(r->dt,r->seeds[1],2,1,k),ids=expert_ids();
    mlx_array pw=mlx_array_new(),sw=mlx_array_new(),bw=mlx_array_new();
    quantize(r,&packed,&scales,&biases);
    OK(mlx_reshape(&pw,packed,(int[]){2,n,k/8},3,s));
    OK(mlx_reshape(&sw,scales,(int[]){2,n,k/64},3,s));
    OK(mlx_reshape(&bw,biases,(int[]){2,n,k/64},3,s));
    RUN(mlx_gather_qmm(&y,a,pw,sw,bw,ids,ids,true,group64,bits4,"affine",none,false,s));
    release(packed); release(scales); release(biases); release(a); release(ids);
    release(pw); release(sw); release(bw);
}

static mlx_array make_bf16_hashed_shape(const int *dims,int rank,int seed) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    uint16_t *data=malloc(n*2);
    uint32_t key=mix32((uint32_t)seed);
    for(size_t i=0;i<n;i++) {
        uint32_t h=mix32((uint32_t)i^key);
        float v=(1.f+(float)(h&0xffffu)/65536.f)*(float)(1u<<((h>>16)%5u))/8.f;
        if(h>>31) v=-v;
        data[i]=bf16_bits(v);
    }
    mlx_array x=mlx_array_new_data(data,dims,rank,MLX_BFLOAT16);
    free(data);
    return x;
}

// Direct packed affine weights/scales/biases (used for large E=256 real-pack shapes without
// materializing >512 MiB on host, and for b2 where symmetric hashed quantize makes q*s+b exact in bf16).
// E=0 makes 2-D arrays.
static void make_packed_affine(int E,int N,int K,int gs,int bits,int seed,
                               mlx_array *pw,mlx_array *sw,mlx_array *bw) {
    const int skip=E==0, rank=3-skip;
    if(skip) E=1;
    int kw=(K*bits)/32, kg=K/gs;
    size_t nw=(size_t)E*(size_t)N*(size_t)kw;
    size_t ng=(size_t)E*(size_t)N*(size_t)kg;
    uint32_t *wdata=malloc(nw*4);
    uint16_t *sdata=malloc(ng*2), *bdata=malloc(ng*2);
    uint32_t kw_key=mix32((uint32_t)seed), ks_key=mix32((uint32_t)seed^0x9e3779b9u), kb_key=mix32((uint32_t)seed^0x85ebca6bu);
    for(size_t i=0;i<nw;i++) wdata[i]=mix32((uint32_t)i^kw_key);
    for(size_t i=0;i<ng;i++) {
        uint32_t hs=mix32((uint32_t)i^ks_key), hb=mix32((uint32_t)i^kb_key);
        float sv=(0.05f+(float)(hs&0xfffu)/8192.f)*(float)(1u<<((hs>>12)%3u));
        float bv=((float)(hb&0xfffu)/4096.f - 0.5f)*0.5f;
        sdata[i]=bf16_bits(sv);
        bdata[i]=bf16_bits(bv);
    }
    *pw=mlx_array_new_data(wdata,(int[]){E,N,kw}+skip,rank,MLX_UINT32);
    *sw=mlx_array_new_data(sdata,(int[]){E,N,kg}+skip,rank,MLX_BFLOAT16);
    *bw=mlx_array_new_data(bdata,(int[]){E,N,kg}+skip,rank,MLX_BFLOAT16);
    free(wdata); free(sdata); free(bdata);
}

// Sorted/route-boundary bf16 affine gather_qmm cases (#579 slice 3):
// shape = Bx1xK (x), seeds = (w_seed, x_seed), param selects the exact (E, N, gs, sorted, counts) case.
// FORM: gather_qmm_sorted seeds=2 rank=3..3 param=0..15
static void f_gather_qmm_sorted(const row *r) {
    static const int canary_counts[8]={70,0,5,33,64,17,140,11};
    static const int bm64_counts[8]={0,1,129,0,64,15,290,61};
    static const int ak_counts[8]={0,1,12,0,15,1,7,4};
    static const int small_counts[8]={0,1,9,0,11,1,6,4};
    static const int below_counts[16]={0,1,7,0,5,1,0,8,4,0,6,1,9,0,3,3};
    note_input(r,r->dt);
    int B=r->dims[0], K=r->dims[2];
    int E=8, N=128, gs=64, bits=4;
    bool sorted=true, direct_pack=false;
    uint32_t *ids=malloc((size_t)B*sizeof(uint32_t));
    int pos=0;
    switch(r->param) {
        case 1: E=8; N=96;  gs=64; for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 2: E=8; N=1024; gs=64; for(int e=0;e<8;e++) for(int i=0;i<bm64_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 3: E=8; N=2048; gs=64; for(int e=0;e<8;e++) for(int i=0;i<bm64_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 4: // Real-pack gate+up: E=256, N=1024, K=2048, M=1056 (uneven ascending with empty & 1-row experts)
        case 5: // Real-pack down:    E=256, N=2048, K=512,  M=1056
            E=256; N=(r->param==4 ? 1024 : 2048); gs=64; direct_pack=true;
            for(int e=0;e<256;e++) {
                int cnt=(e%4==0)?0:((e%4==1)?1:((e%4==2)?4:11)); // sum over 64 quads = 64*(0+1+4+11) = 1024; add 32 to e=7
                if(e==7) cnt+=32;
                for(int i=0;i<cnt;i++) ids[pos++]=(uint32_t)e;
            }
            break;
        case 6: E=8; N=96;  gs=32; for(int e=0;e<8;e++) for(int i=0;i<ak_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 7: E=8; N=128; gs=64; sorted=true;  for(int e=0;e<8;e++) for(int i=0;i<small_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 8: E=8; N=128; gs=64; sorted=false; for(int e=0;e<8;e++) for(int i=0;i<small_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 9: E=16; N=128; gs=64; sorted=true; for(int e=0;e<16;e++) for(int i=0;i<below_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 10: E=8; N=128; gs=64;  bits=2; direct_pack=true; for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 11: E=8; N=128; gs=64;  bits=3; for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 12: E=8; N=128; gs=64;  bits=5; for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 13: E=8; N=128; gs=64;  bits=6; for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 14: E=8; N=128; gs=64;  bits=8; for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 15: E=8; N=128; gs=128; bits=4; for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        default: fprintf(stderr,"bad gather_qmm_sorted param %d\n",r->param); exit(3);
    }
    if(pos!=B) { fprintf(stderr,"gather_qmm_sorted count mismatch %d != %d\n",pos,B); exit(3); }
    mlx_array x=make_bf16_hashed_shape(r->dims,r->rank,r->seeds[1]);
    mlx_array idx=mlx_array_new_data(ids,&B,1,MLX_UINT32);
    free(ids);
    mlx_array pw,sw,bw;
    mlx_optional_int ogs={gs,true};
    mlx_optional_int obits={bits,true};
    if(direct_pack) {
        make_packed_affine(E,N,K,gs,bits,r->seeds[0],&pw,&sw,&bw);
    } else {
        mlx_array w=make_bf16_hashed_shape((int[]){E,N,K},3,r->seeds[0]);
        quantize_w(w,ogs,obits,&pw,&sw,&bw);
    }
    RUN(mlx_gather_qmm(&y,x,pw,sw,bw,none,idx,true,ogs,obits,"affine",none,sorted,s));
    release(x); release(idx); release(pw); release(sw); release(bw);
}

// Unsorted / B/E < 4 / single-token MoE decode bf16 affine gather_qmv cases (#579):
// shape = Bx1xK (x), seeds = (w_seed, x_seed), param selects the exact (E, N, gs, bits, sorted, lhs_bcast) case.
// FORM: gather_qmv seeds=2 rank=3..3 param=0..12
static void f_gather_qmv(const row *r) {
    note_input(r,r->dt);
    int B=r->dims[0], K=r->dims[2];
    int E=16, N=128, gs=64, bits=4;
    bool sorted=false, direct_pack=false, bcast_i32=false;
    switch(r->param) {
        case 0:  E=64; N=1024; gs=64;  bits=4; break; // single-token decode gate/up (fast)
        case 1:  E=64; N=2048; gs=64;  bits=4; break; // single-token decode down (fast)
        case 2:  E=64; N=1024; gs=64;  bits=4; sorted=true; break; // sorted B<16 & B/E<4 (fast)
        case 3:  E=16; N=68;   gs=64;  bits=4; break; // N%8 != 0 -> affine_gather_qmv (slow)
        case 4:  E=16; N=64;   gs=64;  bits=4; break; // K=256 % 512 != 0 -> affine_gather_qmv (slow)
        case 5:  E=16; N=128;  gs=64;  bits=2; direct_pack=true; break; // b2 fast (k_align=512)
        case 6:  E=16; N=128;  gs=64;  bits=3; break; // b3 fast (k_align=512)
        case 7:  E=16; N=128;  gs=64;  bits=5; break; // b5 fast (k_align=512)
        case 8:  E=16; N=128;  gs=64;  bits=6; break; // b6 fast (K=256, k_align=256)
        case 9:  E=16; N=128;  gs=64;  bits=8; break; // b8 fast (K=256, k_align=256)
        case 10: E=16; N=128;  gs=32;  bits=4; break; // gs=32 fast
        case 11: E=16; N=128;  gs=128; bits=4; break; // gs=128 fast
        case 12: E=16; N=128;  gs=64;  bits=4; bcast_i32=true; break; // explicit lhs [4,1] + rhs [4,2] int32 indices
        default: fprintf(stderr,"bad gather_qmv param %d\n",r->param); exit(3);
    }
    mlx_array x=make_bf16_hashed_shape(r->dims,r->rank,r->seeds[1]);
    mlx_array pw,sw,bw;
    mlx_optional_int ogs={gs,true};
    mlx_optional_int obits={bits,true};
    if(direct_pack) {
        make_packed_affine(E,N,K,gs,bits,r->seeds[0],&pw,&sw,&bw);
    } else {
        mlx_array w=make_bf16_hashed_shape((int[]){E,N,K},3,r->seeds[0]);
        quantize_w(w,ogs,obits,&pw,&sw,&bw);
    }
    if(bcast_i32) {
        static const int32_t lhs_i32[4]={3,0,2,1};
        static const int32_t rhs_i32[8]={15,3,0,15,7,14,4,1};
        mlx_array lhs=mlx_array_new_data(lhs_i32,(int[]){4,1},2,MLX_INT32);
        mlx_array rhs=mlx_array_new_data(rhs_i32,(int[]){4,2},2,MLX_INT32);
        RUN(mlx_gather_qmm(&y,x,pw,sw,bw,lhs,rhs,true,ogs,obits,"affine",none,false,s));
        release(lhs); release(rhs);
    } else {
        uint32_t *ids=malloc((size_t)B*sizeof(uint32_t));
        for(int i=0;i<B;i++) ids[i]=(uint32_t)((i*7+3)%E);
        if(sorted) qsort(ids,(size_t)B,sizeof(uint32_t),ascending);
        mlx_array idx=mlx_array_new_data(ids,&B,1,MLX_UINT32);
        free(ids);
        RUN(mlx_gather_qmm(&y,x,pw,sw,bw,none,idx,true,ogs,obits,"affine",none,sorted,s));
        release(idx);
    }
    release(x); release(pw); release(sw); release(bw);
}
// Every path of MLX's GatherQMM::eval_gpu: x is (B,M,K) in the row's dtype, over 3 experts whose
// matrix has 128 packed columns and param/100 rows. param%100 = 4*quant + 2*sorted + transposed.
// FORM: gather_qmm_path seeds=2 rank=3..3 param=int
static void f_gather_qmm_path(const row *r) {
    static const struct { const char *mode; int bits,gs; bool scaled; } quants[12]={
        {"affine",4,64,false},{"mxfp8",8,32,false},{"mxfp4",4,32,false},{"nvfp4",4,16,false},{"nvfp4",4,16,true},
        {"affine",1,64,false},{"affine",2,64,false},{"affine",3,64,false},{"affine",5,64,false},{"affine",6,64,false},
        {"affine",8,32,false},{"affine",4,128,false}};
    note_input(r,r->dt);
    int q=r->param%100/4, rows=r->param/100, B=r->dims[0];
    bool sorted=r->param&2, transposed=r->param&1, affine=quants[q].mode[0]=='a';
    int bits=quants[q].bits, gs=quants[q].gs, kw=4*bits, kg=128/gs;
    size_t nw=(size_t)3*rows*kw, ng=(size_t)3*rows*kg;
    uint32_t *words=malloc(nw*4);
    // 0x7f and 0xff are the NaNs of mxfp8's E4M3.
    for(size_t i=0;i<nw;i++) words[i]=mix32((uint32_t)i^mix32(r->seeds[0]))&(bits==8 && !affine ? 0xfbfbfbfbu : ~0u);
    uint8_t *bytes=malloc(ng);
    for(size_t i=0;i<ng;i++) bytes[i]=(uint8_t)((gs==16 ? 0x28 : 122)+mix32((uint32_t)i^r->seeds[1])%(gs==16 ? 32 : 9));
    uint32_t *ids=malloc((size_t)B*4);
    for(int i=0;i<B;i++) ids[i]=(uint32_t)(sorted ? i*3/B : (i*2+1)%3);
    int sd[3]={3,rows,kg};
    mlx_array x=make_with(r->dt,r->dims,r->rank,r->seeds[1],bf16_hashed_value);
    mlx_array w=mlx_array_new_data(words,(int[]){3,rows,kw},3,MLX_UINT32);
    mlx_array sc=affine ? make_with(r->dt,sd,3,r->seeds[0],bf16_hashed_value) : mlx_array_new_data(bytes,sd,3,MLX_UINT8);
    mlx_array bi=affine ? make_with(r->dt,sd,3,r->seeds[1],bf16_hashed_value) : none;
    mlx_array gscale=quants[q].scaled ? mlx_array_new_data((float[]){1.25f,0.75f,3.1f},(int[]){3},1,MLX_FLOAT32) : none;
    mlx_array idx=mlx_array_new_data(ids,&B,1,MLX_UINT32);
    free(words); free(bytes); free(ids);
    RUN(mlx_gather_qmm(&y,x,w,sc,bi,none,idx,transposed,(mlx_optional_int){gs,true},(mlx_optional_int){bits,true},quants[q].mode,gscale,sorted,s));
    release(x); release(w); release(sc); release(idx);
    if(affine) release(bi);
    if(quants[q].scaled) release(gscale);
}

// bf16 affine quantized_matmul: dims = M,K; param = N*1000 + group size; seeds = w,x.
// skip = elements of x's buffer before its first one, so x is a contiguous view at a byte offset.
static void qmm_bf16_form(const row *r,int bits,int skip) {
    int N=r->param/1000, gs=r->param%1000, M=r->dims[0], K=r->dims[1];
    note_input(r,r->dt);
    mlx_array x,pw,sw,bw;
    if(skip==0) x=make_bf16_hashed_shape((int[]){1,M,K},3,r->seeds[1]);
    else {
        mlx_array flat=make_bf16_hashed_shape((int[]){M*K+skip},1,r->seeds[1]),view=mlx_array_new();
        x=mlx_array_new();
        OK(mlx_slice(&view,flat,(int[]){skip},1,(int[]){M*K+skip},1,(int[]){1},1,s));
        OK(mlx_reshape(&x,view,(int[]){1,M,K},3,s));
        release(flat); release(view);
    }
    mlx_optional_int ogs={gs,true},ob={bits,true};
    make_packed_affine(0,N,r->dims[1],gs,bits,r->seeds[0],&pw,&sw,&bw);
    RUN(mlx_quantized_matmul(&y,x,pw,sw,bw,true,ogs,ob,"affine",s));
    release(x); release(pw); release(sw); release(bw);
}

// FORM: qmm_b6 seeds=2 rank=2..2 param=256064,512064,2048064,2048128,4096064,10001064
static void f_qmm_b6(const row *r) { qmm_bf16_form(r,6,0); }

// FORM: qmm_b8 seeds=2 rank=2..2 param=1064,1128,32064,32128,256064,256128,512064,512128,544064,640064,1000064,2048064,2048128,3584064,4096064,8192064,10001064,12352064
static void f_qmm_b8(const row *r) { qmm_bf16_form(r,8,0); }

// FORM: qmm_b8_offset seeds=2 rank=2..2 param=256064,2048064,12352064
static void f_qmm_b8_offset(const row *r) { qmm_bf16_form(r,8,1); }

// General bf16 affine quantized_matmul (#1360/#1358): dims = M,K;
// param = N*10000 + group_size*10 + bits; seeds = w,x.
// When skip > 0, slices x, packed w, scales and biases from larger 1-D buffers so x/s/b have
// byte offset 2*skip and w has byte offset 4*skip (unaligned to 8 and 16 for odd skip).
static void qmm_bf16_t_form(const row *r,bool transpose,int skip) {
    int N=r->param/10000, rem=r->param%10000, gs=rem/10, bits=rem%10;
    int M=r->dims[0], K=r->dims[1];
    note_input(r,r->dt);
    mlx_array x,pw,sw,bw;
    if(skip==0) {
        x=make_bf16_hashed_shape((int[]){1,M,K},3,r->seeds[1]);
        if(transpose) make_packed_affine(0,N,K,gs,bits,r->seeds[0],&pw,&sw,&bw);
        else make_packed_affine(0,K,N,gs,bits,r->seeds[0],&pw,&sw,&bw);
    } else {
        mlx_array xflat=make_bf16_hashed_shape((int[]){M*K+skip},1,r->seeds[1]), xview=mlx_array_new();
        x=mlx_array_new();
        OK(mlx_slice(&xview,xflat,(int[]){skip},1,(int[]){M*K+skip},1,(int[]){1},1,s));
        OK(mlx_reshape(&x,xview,(int[]){1,M,K},3,s));
        release(xflat); release(xview);
        int w_rows=transpose ? N : K, q_axis=transpose ? K : N;
        int kw=(q_axis*bits)/32, kg=q_axis/gs;
        size_t nw=(size_t)w_rows*(size_t)kw, ng=(size_t)w_rows*(size_t)kg;
        uint32_t *wdata=malloc((nw+(size_t)skip)*4);
        uint16_t *sdata=malloc((ng+(size_t)skip)*2), *bdata=malloc((ng+(size_t)skip)*2);
        assert(wdata&&sdata&&bdata);
        uint32_t kw_key=mix32((uint32_t)r->seeds[0]), ks_key=mix32((uint32_t)r->seeds[0]^0x9e3779b9u), kb_key=mix32((uint32_t)r->seeds[0]^0x85ebca6bu);
        for(size_t i=0;i<nw+(size_t)skip;i++) wdata[i]=mix32((uint32_t)i^kw_key);
        for(size_t i=0;i<ng+(size_t)skip;i++) {
            uint32_t hs=mix32((uint32_t)i^ks_key), hb=mix32((uint32_t)i^kb_key);
            float sv=(0.05f+(float)(hs&0xfffu)/8192.f)*(float)(1u<<((hs>>12)%3u));
            float bv=((float)(hb&0xfffu)/4096.f - 0.5f)*0.5f;
            sdata[i]=bf16_bits(sv);
            bdata[i]=bf16_bits(bv);
        }
        mlx_array wflat=mlx_array_new_data(wdata,(int[]){(int)nw+skip},1,MLX_UINT32);
        mlx_array sflat=mlx_array_new_data(sdata,(int[]){(int)ng+skip},1,MLX_BFLOAT16);
        mlx_array bflat=mlx_array_new_data(bdata,(int[]){(int)ng+skip},1,MLX_BFLOAT16);
        free(wdata); free(sdata); free(bdata);
        mlx_array wview=mlx_array_new(), sview=mlx_array_new(), bview=mlx_array_new();
        pw=mlx_array_new(); sw=mlx_array_new(); bw=mlx_array_new();
        OK(mlx_slice(&wview,wflat,(int[]){skip},1,(int[]){(int)nw+skip},1,(int[]){1},1,s));
        OK(mlx_reshape(&pw,wview,(int[]){w_rows,kw},2,s));
        OK(mlx_slice(&sview,sflat,(int[]){skip},1,(int[]){(int)ng+skip},1,(int[]){1},1,s));
        OK(mlx_reshape(&sw,sview,(int[]){w_rows,kg},2,s));
        OK(mlx_slice(&bview,bflat,(int[]){skip},1,(int[]){(int)ng+skip},1,(int[]){1},1,s));
        OK(mlx_reshape(&bw,bview,(int[]){w_rows,kg},2,s));
        release(wflat); release(sflat); release(bflat);
        release(wview); release(sview); release(bview);
    }
    mlx_optional_int ogs={gs,true}, ob={bits,true};
    RUN(mlx_quantized_matmul(&y,x,pw,sw,bw,transpose,ogs,ob,"affine",s));
    release(x); release(pw); release(sw); release(bw);
}

// FORM: qmm_bf16_t seeds=2 rank=2..2 param=int
static void f_qmm_bf16_t(const row *r) { qmm_bf16_t_form(r,true,0); }

// FORM: qmm_bf16_t_offset seeds=2 rank=2..2 param=int
static void f_qmm_bf16_t_offset(const row *r) { qmm_bf16_t_form(r,true,1); }

// FORM: qmm_bf16_n seeds=2 rank=2..2 param=int
static void f_qmm_bf16_n(const row *r) { qmm_bf16_t_form(r,false,0); }

// Full-mantissa float32 affine quantized_matmul (#579): dims = M,K;
// param = N*10000 + group_size*10 + bits; seeds = w,x.
static mlx_array make_f32_full_mantissa(const int *dims,int rank,int seed) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    float *d=malloc(n*sizeof(float)); assert(d);
    for(size_t i=0;i<n;i++) {
        uint32_t h=(uint32_t)((i+1u)*2654435761u^(uint32_t)seed*40503u);
        h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
        d[i]=((float)(h&0x00ffffffu)*(1.0f/16777216.0f)-0.5f)*2.0f;
    }
    mlx_array a=mlx_array_new_data(d,dims,rank,MLX_FLOAT32);
    free(d);
    return a;
}

static void make_f32_packed_affine(int rows,int q_axis,int gs,int bits,int seed,
                                   mlx_array *pw,mlx_array *sw,mlx_array *bw) {
    int kw=(q_axis*bits)/32, kg=q_axis/gs;
    size_t nw=(size_t)rows*(size_t)kw, ng=(size_t)rows*(size_t)kg;
    uint32_t *wdata=malloc(nw*sizeof(uint32_t));
    float *sdata=malloc(ng*sizeof(float)), *bdata=malloc(ng*sizeof(float));
    assert(wdata&&sdata&&bdata);
    for(size_t i=0;i<nw;i++) {
        uint32_t h=(uint32_t)((i+1u)*2654435761u^(uint32_t)seed*2246822519u);
        h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
        wdata[i]=h;
    }
    for(size_t i=0;i<ng;i++) {
        uint32_t h1=(uint32_t)((i+1u)*2246822519u^(uint32_t)seed*3266489917u);
        h1^=h1>>16; h1*=0x7feb352du; h1^=h1>>15;
        uint32_t h2=h1*0x846ca68bu+0x9e3779b9u;
        h2^=h2>>16;
        sdata[i]=0.005f+(float)(h1&0x00ffffffu)*(0.095f/16777216.0f);
        bdata[i]=((float)(h2&0x00ffffffu)*(1.0f/16777216.0f)-0.5f)*0.5f;
    }
    *pw=mlx_array_new_data(wdata,(int[]){rows,kw},2,MLX_UINT32);
    *sw=mlx_array_new_data(sdata,(int[]){rows,kg},2,MLX_FLOAT32);
    *bw=mlx_array_new_data(bdata,(int[]){rows,kg},2,MLX_FLOAT32);
    free(wdata); free(sdata); free(bdata);
}

static void qmm_f32_form(const row *r,bool transpose) {
    int N=r->param/10000, rem=r->param%10000, gs=rem/10, bits=rem%10;
    int M=r->dims[0], K=r->dims[1];
    note_input(r,r->dt);
    mlx_array x=make_f32_full_mantissa((int[]){M,K},2,r->seeds[1]);
    mlx_array pw,sw,bw;
    if(transpose) make_f32_packed_affine(N,K,gs,bits,r->seeds[0],&pw,&sw,&bw);
    else make_f32_packed_affine(K,N,gs,bits,r->seeds[0],&pw,&sw,&bw);
    mlx_optional_int ogs={gs,true}, ob={bits,true};
    RUN(mlx_quantized_matmul(&y,x,pw,sw,bw,transpose,ogs,ob,"affine",s));
    release(x); release(pw); release(sw); release(bw);
}

// FORM: qmm_f32_t seeds=2 rank=2..2 param=int
static void f_qmm_f32_t(const row *r) { qmm_f32_form(r,true); }

// FORM: qmm_f32_n seeds=2 rank=2..2 param=int
static void f_qmm_f32_n(const row *r) { qmm_f32_form(r,false); }

// Full-mantissa float16 affine quantized_matmul (#579): dims = M,K;
// param = N*10000 + group_size*10 + bits; seeds = w,x; skip = leading elements for byte-offset views.
static mlx_array make_f16_full_mantissa(const int *dims,int rank,int seed) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    _Float16 *d=malloc(n*sizeof(_Float16)); assert(d);
    for(size_t i=0;i<n;i++) {
        uint32_t h=(uint32_t)((i+1u)*2654435761u^(uint32_t)seed*40503u);
        h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
        d[i]=(_Float16)(((float)(h&0x00ffffffu)*(1.0f/16777216.0f)-0.5f)*2.0f);
    }
    mlx_array a=mlx_array_new_data(d,dims,rank,MLX_FLOAT16);
    free(d);
    return a;
}

static void make_f16_packed_affine(int rows,int q_axis,int gs,int bits,int seed,
                                   mlx_array *pw,mlx_array *sw,mlx_array *bw) {
    int kw=(q_axis*bits)/32, kg=q_axis/gs;
    size_t nw=(size_t)rows*(size_t)kw, ng=(size_t)rows*(size_t)kg;
    uint32_t *wdata=malloc(nw*sizeof(uint32_t));
    _Float16 *sdata=malloc(ng*sizeof(_Float16)), *bdata=malloc(ng*sizeof(_Float16));
    assert(wdata&&sdata&&bdata);
    for(size_t i=0;i<nw;i++) {
        uint32_t h=(uint32_t)((i+1u)*2654435761u^(uint32_t)seed*2246822519u);
        h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
        wdata[i]=h;
    }
    for(size_t i=0;i<ng;i++) {
        uint32_t h1=(uint32_t)((i+1u)*2246822519u^(uint32_t)seed*3266489917u);
        h1^=h1>>16; h1*=0x7feb352du; h1^=h1>>15;
        uint32_t h2=h1*0x846ca68bu+0x9e3779b9u;
        h2^=h2>>16;
        sdata[i]=(_Float16)(0.002f+(float)(h1&0x00ffffffu)*(0.020f/16777216.0f));
        bdata[i]=(_Float16)(((float)(h2&0x00ffffffu)*(1.0f/16777216.0f)-0.5f)*0.5f);
    }
    *pw=mlx_array_new_data(wdata,(int[]){rows,kw},2,MLX_UINT32);
    *sw=mlx_array_new_data(sdata,(int[]){rows,kg},2,MLX_FLOAT16);
    *bw=mlx_array_new_data(bdata,(int[]){rows,kg},2,MLX_FLOAT16);
    free(wdata); free(sdata); free(bdata);
}

static void qmm_f16_form(const row *r,bool transpose,int skip) {
    int N=r->param/10000, rem=r->param%10000, gs=rem/10, bits=rem%10;
    int M=r->dims[0], K=r->dims[1];
    note_input(r,r->dt);
    mlx_array x;
    if(skip==0) x=make_f16_full_mantissa((int[]){M,K},2,r->seeds[1]);
    else {
        mlx_array flat=make_f16_full_mantissa((int[]){M*K+skip},1,r->seeds[1]), view=mlx_array_new();
        x=mlx_array_new();
        OK(mlx_slice(&view,flat,(int[]){skip},1,(int[]){M*K+skip},1,(int[]){1},1,s));
        OK(mlx_reshape(&x,view,(int[]){M,K},2,s));
        release(flat); release(view);
    }
    mlx_array pw,sw,bw;
    if(transpose) make_f16_packed_affine(N,K,gs,bits,r->seeds[0],&pw,&sw,&bw);
    else make_f16_packed_affine(K,N,gs,bits,r->seeds[0],&pw,&sw,&bw);
    mlx_optional_int ogs={gs,true}, ob={bits,true};
    RUN(mlx_quantized_matmul(&y,x,pw,sw,bw,transpose,ogs,ob,"affine",s));
    release(x); release(pw); release(sw); release(bw);
}

// FORM: qmm_f16_t seeds=2 rank=2..2 param=int
static void f_qmm_f16_t(const row *r) { qmm_f16_form(r,true,0); }

// FORM: qmm_f16_t_offset seeds=2 rank=2..2 param=int
static void f_qmm_f16_t_offset(const row *r) { qmm_f16_form(r,true,1); }

// FORM: qmm_f16_n seeds=2 rank=2..2 param=int
static void f_qmm_f16_n(const row *r) { qmm_f16_form(r,false,0); }

// Batched `transpose=false` quantized_matmul: x[2,3,M,K] against w[2,3,K,128]. M < 4 and K >= 1024
// takes `qvm_splitk`, whose partial sums keep the batch axes (quantized.cpp:873-945).
// param 0 = affine 4-bit, 1 = nvfp4.
// FORM: qmm_n_batched seeds=2 rank=2..2 param=0..1
static void f_qmm_n_batched(const row *r) {
    int m=r->dims[0], k=r->dims[1];
    note_input(r,r->dt);
    mlx_array w=make_with(r->dt,(int[]){2,3,k,128},4,r->seeds[0],bf16_hashed_value);
    mlx_array x=make_with(r->dt,(int[]){2,3,m,k},4,r->seeds[1],signed_value);
    if(r->param==0) {
        mlx_array part[3];
        if(quantize_affine(r,w,4,64,part))
            RUN(mlx_quantized_matmul(&y,x,part[0],part[1],part[2],false,(mlx_optional_int){64,true},(mlx_optional_int){4,true},"affine",s));
        release_parts(part);
    } else {
        mlx_array pw=mlx_array_new(), sw=mlx_array_new();
        mlx_vector_array qv=mlx_vector_array_new();
        OK(mlx_quantize(&qv,w,mxfp_group(2),mxfp_bits(2),"nvfp4",none,s));
        OK(mlx_vector_array_get(&pw,qv,0));
        OK(mlx_vector_array_get(&sw,qv,1));
        OK(mlx_vector_array_free(qv));
        RUN(mlx_quantized_matmul(&y,x,pw,sw,none,false,mxfp_group(2),mxfp_bits(2),"nvfp4",s));
        release(sw); release(pw);
    }
    release(x); release(w);
}

// FORM: dequantize seeds=1 rank=2..2 param=-
static void f_dequantize(const row *r) {
    mlx_array packed,scales,biases;
    quantize(r,&packed,&scales,&biases);
    RUN(mlx_dequantize(&y,packed,scales,biases,group64,bits4,"affine",none,(mlx_optional_dtype){r->dt,true},s));
    release(packed); release(scales); release(biases);
}

// FORM: omlx_suite_qmm_1369 seeds=0 rank=0..0 param=0..9
static void f_omlx_suite_qmm_1369(const row *r) {
    int p=r->param;
    if(p==0) {
        mlx_array w=make_with(MLX_FLOAT16,(int[]){32,128},2,19,bf16_hashed_value);
        mlx_array x=make_with(MLX_FLOAT16,(int[]){1,128},2,23,signed_value);
        mlx_array part[3];
        if(quantize_affine(r,w,1,64,part)) {
            RUN(mlx_quantized_matmul(&y,x,part[0],part[1],part[2],true,(mlx_optional_int){64,true},(mlx_optional_int){1,true},"affine",s));
        }
        release_parts(part); release(x); release(w);
    } else if(p==1||p==2) {
        bool tr=(p==1);
        mlx_array w=make_with(MLX_BFLOAT16,(int[]){4,32,64},3,42+p,bf16_hashed_value);
        mlx_array x=make_with(MLX_BFLOAT16,tr ? (int[]){1,1,28,64} : (int[]){1,1,6,32},4,58+p,signed_value);
        mlx_array part[3];
        if(quantize_affine(r,w,4,64,part)) {
            RUN(mlx_quantized_matmul(&y,x,part[0],part[1],part[2],tr,(mlx_optional_int){64,true},(mlx_optional_int){4,true},"affine",s));
        }
        release_parts(part); release(x); release(w);
    } else if(p==3) {
        mlx_array w=make_with(MLX_FLOAT32,(int[]){2,2,1,15,32},5,53,bf16_hashed_value);
        mlx_array x=make_with(MLX_FLOAT32,(int[]){2,2,2,3,32},5,59,signed_value);
        mlx_array part[3];
        if(quantize_affine(r,w,4,32,part)) {
            RUN(mlx_quantized_matmul(&y,x,part[0],part[1],part[2],true,(mlx_optional_int){32,true},(mlx_optional_int){4,true},"affine",s));
        }
        release_parts(part); release(x); release(w);
    } else if(p>=4&&p<=6) {
        int m=(p==5) ? 1 : 0; // 0=mxfp8, 1=mxfp4
        bool tr=(p!=6);
        mlx_array w=make_with(MLX_BFLOAT16,(int[]){4,32,64},3,72+p,bf16_hashed_value);
        mlx_array x=make_with(MLX_BFLOAT16,tr ? (int[]){1,1,8,64} : (int[]){1,1,6,32},4,82+p,signed_value);
        mlx_vector_array qv=mlx_vector_array_new();
        OK(mlx_quantize(&qv,w,mxfp_group(m),mxfp_bits(m),mxfp_mode_name(m),none,s));
        mlx_array pw=mlx_array_new(), sw=mlx_array_new();
        OK(mlx_vector_array_get(&pw,qv,0));
        OK(mlx_vector_array_get(&sw,qv,1));
        OK(mlx_vector_array_free(qv));
        RUN(mlx_quantized_matmul(&y,x,pw,sw,none,tr,mxfp_group(m),mxfp_bits(m),mxfp_mode_name(m),s));
        release(sw); release(pw); release(x); release(w);
    } else if(p==7) {
        // B == 1 with w.ndim > 2 (non_batched = false): must still take split-K (quantized.cpp:2539).
        mlx_array w=make_with(MLX_BFLOAT16,(int[]){1,256,4096},3,91,bf16_hashed_value);
        mlx_array x=make_with(MLX_BFLOAT16,(int[]){1,64,4096},3,97,signed_value);
        mlx_array part[3];
        if(quantize_affine(r,w,4,64,part)) {
            RUN(mlx_quantized_matmul(&y,x,part[0],part[1],part[2],true,(mlx_optional_int){64,true},(mlx_optional_int){4,true},"affine",s));
        }
        release_parts(part); release(x); release(w);
    } else if(p==8) {
        // 2-D x[5,128] against 3-D w[3,64,128]: Stock ops.cpp:5097 keeps shape (5, 64), no batch broadcast.
        mlx_array w=make_with(MLX_BFLOAT16,(int[]){3,64,128},3,101,bf16_hashed_value);
        mlx_array x=make_with(MLX_BFLOAT16,(int[]){5,128},2,103,signed_value);
        mlx_array part[3];
        if(quantize_affine(r,w,4,64,part)) {
            RUN(mlx_quantized_matmul(&y,x,part[0],part[1],part[2],true,(mlx_optional_int){64,true},(mlx_optional_int){4,true},"affine",s));
        }
        release_parts(part); release(x); release(w);
    } else {
        // 1-D x[128] against 2-D w[64,128]: shape (64,).
        mlx_array w=make_with(MLX_BFLOAT16,(int[]){64,128},2,107,bf16_hashed_value);
        mlx_array x=make_with(MLX_BFLOAT16,(int[]){128},1,109,signed_value);
        mlx_array part[3];
        if(quantize_affine(r,w,4,64,part)) {
            RUN(mlx_quantized_matmul(&y,x,part[0],part[1],part[2],true,(mlx_optional_int){64,true},(mlx_optional_int){4,true},"affine",s));
        }
        release_parts(part); release(x); release(w);
    }
}

// Opt-in int8-activation NAX affine quantized_matmul (#1501): dims = M,K;
// param = N*10000 + group_size*10 + bits; seeds = w,x.
// FORM: qmm_bf16_int_nax seeds=2 rank=2..2 param=int
static void f_qmm_bf16_int_nax(const row *r) {
    int N=r->param/10000, rem=r->param%10000, gs=rem/10, bits=rem%10;
    int M=r->dims[0], K=r->dims[1];
    note_input(r,r->dt);
    mlx_array x=make_bf16_hashed_shape((int[]){M,K},2,r->seeds[1]);
    mlx_array pw,sw,bw;
    make_packed_affine(0,N,K,gs,bits,r->seeds[0],&pw,&sw,&bw);
    mlx_optional_int ogs={gs,true}, ob={bits,true};
    RUN(mlx_quantized_matmul(&y,x,pw,sw,bw,true,ogs,ob,"affine",s));
    release(x); release(pw); release(sw); release(bw);
}
