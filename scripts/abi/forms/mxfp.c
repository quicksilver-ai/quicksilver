// Parity forms for mxfp (included via forms.inc; metadata parsed by parity.py).

static const char *mxfp_mode_name(int m) {
    return m==0 ? "mxfp8" : (m==1 ? "mxfp4" : "nvfp4");
}

static mlx_optional_int mxfp_group(int m) {
    return (mlx_optional_int){m==2 ? 16 : 32, true};
}

static mlx_optional_int mxfp_bits(int m) {
    return (mlx_optional_int){m==0 ? 8 : 4, true};
}

static void mxfp_quantize_pair_gs(const row *r,int m,float (*val)(size_t,int),mlx_array gs_arr,mlx_array *packed,mlx_array *scales) {
    mlx_array w=make_with(r->dt,r->dims,r->rank,r->seeds[0],val);
    note_input(r,r->dt);
    mlx_vector_array parts=mlx_vector_array_new();
    OK(mlx_quantize(&parts,w,mxfp_group(m),mxfp_bits(m),mxfp_mode_name(m),gs_arr,s));
    *packed=mlx_array_new(); *scales=mlx_array_new();
    OK(mlx_vector_array_get(packed,parts,0));
    OK(mlx_vector_array_get(scales,parts,1));
    OK(mlx_vector_array_free(parts));
    release(w);
}

static void mxfp_quantize_pair_with(const row *r,int m,float (*val)(size_t,int),mlx_array *packed,mlx_array *scales) {
    mxfp_quantize_pair_gs(r,m,val,none,packed,scales);
}

static void mxfp_quantize_pair(const row *r,int m,mlx_array *packed,mlx_array *scales) {
    mxfp_quantize_pair_with(r,m,ramp_value,packed,scales);
}

// FORM: mxfp_quantize seeds=1 rank=2..2 param=0..8
static void f_mxfp_quantize(const row *r) {
    if(r->param==8) {
        mlx_array w=make_with(r->dt,r->dims,r->rank,r->seeds[0],ramp_value);
        note_input(r,r->dt);
        mlx_array aw=mlx_array_new(), gs_arr=mlx_array_new();
        OK(mlx_abs(&aw,w,s));
        OK(mlx_max(&gs_arr,aw,false,s));
        release(aw);
        mlx_vector_array parts=mlx_vector_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        REFUSAL(mlx_quantize(&parts,w,mxfp_group(2),mxfp_bits(2),"nvfp4",gs_arr,s));
        mlx_set_error_handler(report_error,NULL,NULL);
        OK(mlx_vector_array_free(parts));
        release(gs_arr); release(w);
        return;
    }
    mlx_array part[2];
    if(r->param>=6) {
        mlx_array w=make_with(r->dt,r->dims,r->rank,r->seeds[0],ramp_value);
        note_input(r,r->dt);
        mlx_array gs_arr=mlx_array_new_float(1.75f);
        mlx_vector_array parts=mlx_vector_array_new();
        OK(mlx_quantize(&parts,w,mxfp_group(2),mxfp_bits(2),"nvfp4",gs_arr,s));
        part[0]=mlx_array_new(); part[1]=mlx_array_new();
        OK(mlx_vector_array_get(&part[0],parts,0));
        OK(mlx_vector_array_get(&part[1],parts,1));
        OK(mlx_vector_array_free(parts));
        release(gs_arr); release(w);
    } else {
        mxfp_quantize_pair(r,r->param/2,&part[0],&part[1]);
    }
    emit(r->id,part[r->param%2]);
    release(part[0]); release(part[1]);
}

// FORM: mxfp_dequantize seeds=1 rank=2..2 param=0..7
static void f_mxfp_dequantize(const row *r) {
    int p=r->param;
    int m=(p==6 || p==7) ? 2 : (p%3);
    bool omit_dtype=(p>=3 && p<=5);
    bool with_gscale=(p==6 || p==7);
    mlx_array packed,scales;
    mlx_array gs_arr=with_gscale ? mlx_array_new_float(1.75f) : none;
    if(p==7) {
        mxfp_quantize_pair_gs(r,2,ramp_value,gs_arr,&packed,&scales);
    } else {
        mxfp_quantize_pair(r,m,&packed,&scales);
    }
    mlx_optional_dtype odt=omit_dtype ? (mlx_optional_dtype){MLX_FLOAT32,false} : (mlx_optional_dtype){r->dt,true};
    RUN(mlx_dequantize(&y,packed,scales,none,mxfp_group(m),mxfp_bits(m),mxfp_mode_name(m),gs_arr,odt,s));
    if(with_gscale) release(gs_arr);
    release(packed); release(scales);
}

static float hashed_value(size_t i,int seed) {
    uint32_t h=mix32((uint32_t)i^mix32((uint32_t)seed));
    float v=(1.f+(float)(h&0xffffu)/65536.f)*(float)(1u<<((h>>16)%7u))/8.f;
    return (h>>31) ? -v : v;
}

// FORM: mxfp_qmm seeds=2 rank=2..2 param=0..15
static void f_mxfp_qmm(const row *r) {
    int p=r->param;
    if(p==14) {
        int xk=r->dims[1];
        mlx_array packed,scales;
        int32_t *iv=malloc((size_t)xk*sizeof(int32_t));
        for(int i=0;i<xk;i++) iv[i]=(i%7)-3;
        mlx_array x=mlx_array_new_data(iv,(int[]){1,xk},2,MLX_INT32);
        free(iv);
        mxfp_quantize_pair_with(r,1,ramp_value,&packed,&scales);
        mlx_set_error_handler(ignore_error,NULL,NULL);
        REFUSAL(mlx_quantized_matmul(&y,x,packed,scales,none,true,mxfp_group(1),mxfp_bits(1),"mxfp4",s));
        mlx_set_error_handler(report_error,NULL,NULL);
        release(x); release(packed); release(scales);
        return;
    }
    if(p==15) {
        // Odd byte offset on nvfp4 scales (`scales.offset() % 2 != 0`): must decline `qmv_nax`/`qmv_mma`.
        int n=r->dims[0], k=r->dims[1];
        int rows=16;
        mlx_array packed,scales;
        mlx_array x=make_with(r->dt,(int[]){rows,k},2,r->seeds[1],hashed_value);
        mxfp_quantize_pair_with(r,2,hashed_value,&packed,&scales);
        int sc_elems=n*(k/16);
        mlx_array sc_flat=mlx_array_new(), pad1=mlx_array_new(), cat=mlx_array_new(), sc_sl=mlx_array_new(), sc_off=mlx_array_new();
        OK(mlx_reshape(&sc_flat,scales,(int[]){sc_elems},1,s));
        OK(mlx_zeros(&pad1,(int[]){1},1,MLX_UINT8,s));
        mlx_vector_array cv=mlx_vector_array_new_data((mlx_array[]){pad1,sc_flat},2);
        OK(mlx_concatenate_axis(&cat,cv,0,s));
        OK(mlx_vector_array_free(cv));
        OK(mlx_slice(&sc_sl,cat,(int[]){1},1,(int[]){1+sc_elems},1,(int[]){1},1,s));
        OK(mlx_reshape(&sc_off,sc_sl,(int[]){n,k/16},2,s));
        RUN(mlx_quantized_matmul(&y,x,packed,sc_off,none,true,mxfp_group(2),mxfp_bits(2),"nvfp4",s));
        release(sc_off); release(sc_sl); release(cat); release(pad1); release(sc_flat);
        release(x); release(packed); release(scales);
        return;
    }
    int m=p%3;
    bool transpose=true;
    int rows=1;
    bool use_hashed=false;
    if(p<3) { transpose=true; rows=1; }
    else if(p<6) { transpose=false; rows=1; }
    else if(p<9) { transpose=true; rows=4; use_hashed=true; }
    else if(p<12) { transpose=true; rows=32; use_hashed=true; }
    else if(p==12) { m=0; transpose=true; rows=1920; use_hashed=true; }
    else { m=0; transpose=true; rows=1024; use_hashed=true; }
    int xk=transpose ? r->dims[1] : r->dims[0];
    mlx_array packed,scales;
    mlx_array x=make_with(r->dt,(int[]){rows,xk},2,r->seeds[1],use_hashed ? hashed_value : ramp_value);
    mxfp_quantize_pair_with(r,m,use_hashed ? hashed_value : ramp_value,&packed,&scales);
    RUN(mlx_quantized_matmul(&y,x,packed,scales,none,transpose,mxfp_group(m),mxfp_bits(m),mxfp_mode_name(m),s));
    release(x); release(packed); release(scales);
}

// FORM: mxfp_gather_qmm seeds=2 rank=2..2 param=0..3
static void f_mxfp_gather_qmm(const row *r) {
    int p=r->param;
    int m=(p==3) ? 2 : p;
    bool with_gscale=(p==3);
    int n=r->dims[0]/2,k=r->dims[1];
    int pack=m==0 ? 4 : 8, gs=m==2 ? 16 : 32;
    mlx_array packed,scales;
    mlx_array a=make_with(r->dt,(int[]){2,1,k},3,r->seeds[1],hashed_value);
    mlx_array ids=expert_ids();
    mlx_array pw=mlx_array_new(),sw=mlx_array_new();
    mxfp_quantize_pair_with(r,m,hashed_value,&packed,&scales);
    OK(mlx_reshape(&pw,packed,(int[]){2,n,k/pack},3,s));
    OK(mlx_reshape(&sw,scales,(int[]){2,n,k/gs},3,s));
    mlx_array gs_arr=with_gscale ? mlx_array_new_data((float[]){1.25f,0.75f},(int[]){2},1,MLX_FLOAT32) : none;
    RUN(mlx_gather_qmm(&y,a,pw,sw,none,ids,ids,true,mxfp_group(m),mxfp_bits(m),mxfp_mode_name(m),gs_arr,false,s));
    if(with_gscale) release(gs_arr);
    release(packed); release(scales); release(a); release(ids);
    release(pw); release(sw);
}

// Sorted and route-boundary bf16 MXFP8 gather_qmm cases (#1337):
// shape = Bx1xK (x), seeds = (w_seed, x_seed).
// Multi-scale bf16 values spanning 2^-6..2^6 per 32-element group so f32 summation order across
// K groups (NAX MMA vs 32-lane qmv vs 8-lane scalar) is non-associative and sensitive to rounding.
static mlx_array make_bf16_multiscale(const int *dims,int rank,int seed) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    uint16_t *data=malloc(n*sizeof(uint16_t));
    for(size_t i=0;i<n;i++) {
        uint32_t g=(uint32_t)(i>>5);
        uint32_t hg=mix32(g^mix32((uint32_t)seed));
        uint32_t h=mix32((uint32_t)i^mix32((uint32_t)seed*3u+17u));
        int exp_shift=(int)((hg>>20)%13u)-6; // 2^-6 .. 2^6 per 32-elem group
        float mant=1.f+(float)(h&127u)/128.f;
        float v=ldexpf(mant,exp_shift);
        if(h>>31) v=-v;
        data[i]=bf16_bits(v);
    }
    mlx_array a=mlx_array_new_data(data,dims,rank,MLX_BFLOAT16);
    free(data);
    return a;
}

// FORM: mxfp8_gather_qmm_sorted seeds=2 rank=3..3 param=0..11
static void f_mxfp8_gather_qmm_sorted(const row *r) {
    static const int canary_counts[8]={70,0,5,33,64,17,140,11};
    static const int bm64_counts[8]={0,1,129,0,64,15,290,61};
    static const int ak_counts[8]={0,1,12,0,15,1,7,4};
    static const int below_counts[16]={0,1,7,0,5,1,0,8,4,0,6,1,9,0,3,3};
    note_input(r,r->dt);
    int B=r->dims[0], K=r->dims[2];
    int E=8, N=128;
    bool sorted=true, bcast_i32=false;
    uint32_t *ids=malloc((size_t)B*sizeof(uint32_t));
    int pos=0;
    switch(r->param) {
        case 0: E=8; N=128;  for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break; // bm=32 aligned
        case 1: E=8; N=96;   for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break; // bm=32 align_N=0
        case 2: E=8; N=80;   for(int e=0;e<8;e++) for(int i=0;i<ak_counts[e];i++) ids[pos++]=(uint32_t)e; break;     // bm=32 align_N=0, align_K=0 (K=96)
        case 3: E=8; N=1024; for(int e=0;e<8;e++) for(int i=0;i<bm64_counts[e];i++) ids[pos++]=(uint32_t)e; break;   // bm=64 gate_up (B/E=70>=64)
        case 4: E=8; N=2048; for(int e=0;e<8;e++) for(int i=0;i<bm64_counts[e];i++) ids[pos++]=(uint32_t)e; break;   // bm=64 down (B/E=70>=64)
        case 5: // E=64, B=264 (B/E=4 exact threshold boundary), uneven with empty & 1-row experts
            E=64; N=512;
            for(int e=0;e<64;e++) {
                int cnt=(e%4==0)?0:((e%4==1)?1:((e%4==2)?4:11)); // 16*(0+1+4+11)=256; +8 on e=7 -> 264
                if(e==7) cnt+=8;
                for(int i=0;i<cnt;i++) ids[pos++]=(uint32_t)e;
            }
            break;
        case 6: E=16; N=128; for(int e=0;e<16;e++) for(int i=0;i<below_counts[e];i++) ids[pos++]=(uint32_t)e; break; // B/E=3<4 -> qmv_fast
        case 7: E=2; N=128; for(int i=0;i<B;i++) ids[pos++]=(uint32_t)(i>=3?1:0); break;                             // B=8<16 -> qmv_fast
        case 8: E=8; N=128; sorted=false; for(int i=0;i<B;i++) ids[pos++]=(uint32_t)((i*5+3)%E); break;              // unsorted -> qmv_fast
        case 9: E=8; N=68;  sorted=false; for(int i=0;i<B;i++) ids[pos++]=(uint32_t)((i*3+1)%E); break;              // N%8!=0 -> qmv slow
        case 10: E=8; N=64; sorted=false; for(int i=0;i<B;i++) ids[pos++]=(uint32_t)((i*3+1)%E); break;              // K=128%256!=0 -> qmv slow
        case 11: E=16; N=128; sorted=false; bcast_i32=true; pos=B; break;                                            // explicit lhs+rhs int32 -> qmv_fast
        default: fprintf(stderr,"bad mxfp8_gather_qmm_sorted param %d\n",r->param); exit(3);
    }
    if(pos!=B) { fprintf(stderr,"mxfp8_gather_qmm_sorted count mismatch %d != %d\n",pos,B); exit(3); }
    mlx_array x=make_bf16_multiscale(r->dims,r->rank,r->seeds[1]);
    mlx_array w=make_bf16_multiscale((int[]){E,N,K},3,r->seeds[0]);
    mlx_vector_array parts=mlx_vector_array_new();
    OK(mlx_quantize(&parts,w,mxfp_group(0),mxfp_bits(0),"mxfp8",none,s));
    mlx_array pw=mlx_array_new(), sw=mlx_array_new();
    OK(mlx_vector_array_get(&pw,parts,0));
    OK(mlx_vector_array_get(&sw,parts,1));
    OK(mlx_vector_array_free(parts));
    release(w);
    if(bcast_i32) {
        static const int32_t lhs_i32[4]={3,0,2,1};
        static const int32_t rhs_i32[8]={15,3,0,15,7,14,4,1};
        mlx_array lhs=mlx_array_new_data(lhs_i32,(int[]){4,1},2,MLX_INT32);
        mlx_array rhs=mlx_array_new_data(rhs_i32,(int[]){4,2},2,MLX_INT32);
        RUN(mlx_gather_qmm(&y,x,pw,sw,none,lhs,rhs,true,mxfp_group(0),mxfp_bits(0),"mxfp8",none,false,s));
        release(lhs); release(rhs);
    } else {
        mlx_array idx=mlx_array_new_data(ids,&B,1,MLX_UINT32);
        RUN(mlx_gather_qmm(&y,x,pw,sw,none,none,idx,true,mxfp_group(0),mxfp_bits(0),"mxfp8",none,sorted,s));
        release(idx);
    }
    free(ids);
    release(x); release(pw); release(sw);
}

// Sorted, unsorted, and 5-D 1-row bf16 MXFP4 gather_qmm cases (gpt-oss 20B & route boundaries):
// shape = (B,1,K) or 5-D (1,1,{1,4},1,K) for x; seeds = (w_seed, x_seed).
// FORM: mxfp4_gather_qmm_sorted seeds=2 rank=3..5 param=0..13
static void f_mxfp4_gather_qmm_sorted(const row *r) {
    static const int canary_counts[8]={70,0,5,33,64,17,140,11};
    static const int bm64_counts[8]={0,1,129,0,64,15,290,61};
    static const int ak_counts[8]={0,1,12,0,15,1,7,4};
    static const int below_counts[16]={0,1,7,0,5,1,0,8,4,0,6,1,9,0,3,3};
    note_input(r,r->dt);
    int K=r->dims[r->rank-1];
    int E=8, N=128, B=r->dims[0];
    bool sorted=true, bcast_i32=false, idx_5d=false;
    int idx_ndim=1;
    int idx_dims[3]={B,1,1};
    int idx_len=B;
    if(r->param==11 || r->param==12) {
        idx_5d=true; sorted=false; E=32; N=256;
        idx_ndim=3; idx_dims[0]=1; idx_dims[1]=1; idx_dims[2]=4; idx_len=4;
    }
    uint32_t *ids=malloc((size_t)idx_len*sizeof(uint32_t));
    int pos=0;
    switch(r->param) {
        case 0: E=8; N=128;  for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 1: E=8; N=96;   for(int e=0;e<8;e++) for(int i=0;i<canary_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 2: E=8; N=80;   for(int e=0;e<8;e++) for(int i=0;i<ak_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 3: E=8; N=512;  for(int e=0;e<8;e++) for(int i=0;i<bm64_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 4: E=8; N=2880; for(int e=0;e<8;e++) for(int i=0;i<bm64_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 5:
            E=32; N=512;
            for(int e=0;e<32;e++) {
                int cnt=(e%4==0)?0:((e%4==1)?1:((e%4==2)?9:22)); // 8*(0+1+9+22)=256
                for(int i=0;i<cnt;i++) ids[pos++]=(uint32_t)e;
            }
            break;
        case 6: E=16; N=128; for(int e=0;e<16;e++) for(int i=0;i<below_counts[e];i++) ids[pos++]=(uint32_t)e; break;
        case 7: E=2; N=128;  for(int i=0;i<B;i++) ids[pos++]=(uint32_t)(i>=3?1:0); break;
        case 8: E=8; N=128;  sorted=false; for(int i=0;i<B;i++) ids[pos++]=(uint32_t)((i*5+3)%E); break;
        case 9: E=8; N=128;  sorted=false; for(int i=0;i<B;i++) ids[pos++]=(uint32_t)((i*3+1)%E); break;
        case 10: E=8; N=68;  sorted=false; for(int i=0;i<B;i++) ids[pos++]=(uint32_t)((i*3+1)%E); break;
        case 11: ids[0]=27; ids[1]=3; ids[2]=19; ids[3]=0; pos=4; break;
        case 12: ids[0]=31; ids[1]=0; ids[2]=14; ids[3]=7; pos=4; break;
        case 13: E=16; N=128; sorted=false; bcast_i32=true; pos=idx_len; break;
        default: fprintf(stderr,"bad mxfp4_gather_qmm_sorted param %d\n",r->param); exit(3);
    }
    if(pos!=idx_len) { fprintf(stderr,"mxfp4_gather_qmm_sorted count mismatch %d != %d\n",pos,idx_len); exit(3); }
    (void)idx_5d;
    mlx_array x=make_bf16_multiscale(r->dims,r->rank,r->seeds[1]);
    mlx_array w=make_bf16_multiscale((int[]){E,N,K},3,r->seeds[0]);
    mlx_vector_array parts=mlx_vector_array_new();
    OK(mlx_quantize(&parts,w,mxfp_group(1),mxfp_bits(1),"mxfp4",none,s));
    mlx_array pw=mlx_array_new(), sw=mlx_array_new();
    OK(mlx_vector_array_get(&pw,parts,0));
    OK(mlx_vector_array_get(&sw,parts,1));
    OK(mlx_vector_array_free(parts));
    release(w);
    if(bcast_i32) {
        static const int32_t lhs_i32[4]={3,0,2,1};
        static const int32_t rhs_i32[8]={15,3,0,15,7,14,4,1};
        mlx_array lhs=mlx_array_new_data(lhs_i32,(int[]){4,1},2,MLX_INT32);
        mlx_array rhs=mlx_array_new_data(rhs_i32,(int[]){4,2},2,MLX_INT32);
        RUN(mlx_gather_qmm(&y,x,pw,sw,none,lhs,rhs,true,mxfp_group(1),mxfp_bits(1),"mxfp4",none,false,s));
        release(lhs); release(rhs);
    } else {
        mlx_array idx=mlx_array_new_data(ids,idx_dims,idx_ndim,MLX_UINT32);
        RUN(mlx_gather_qmm(&y,x,pw,sw,none,none,idx,true,mxfp_group(1),mxfp_bits(1),"mxfp4",none,sorted,s));
        release(idx);
    }
    free(ids);
    release(x); release(pw); release(sw);
}

// FORM: mxfp_refusals seeds=1 rank=2..2 param=-
static void f_mxfp_refusals(const row *r) {
    mlx_array packed,scales;
    mxfp_quantize_pair(r,2,&packed,&scales);
    int n=r->dims[0]/2,k=r->dims[1];
    mlx_array x=RAMP(r->dt,r->seeds[0],1,k);
    mlx_array bias_2d=RAMP(r->dt,r->seeds[0],r->dims[0],k/16);
    mlx_array pw3=mlx_array_new(),sw3=mlx_array_new(),b3=mlx_array_new();
    OK(mlx_reshape(&pw3,packed,(int[]){2,n,k/8},3,s));
    OK(mlx_reshape(&sw3,scales,(int[]){2,n,k/16},3,s));
    OK(mlx_reshape(&b3,bias_2d,(int[]){2,n,k/16},3,s));
    mlx_array a3=RAMP(r->dt,r->seeds[0],2,1,k),ids=expert_ids();
    mlx_array w1d=RAMP(r->dt,r->seeds[0],k);
    mlx_array w1d_q=RAMP(MLX_UINT32,r->seeds[0],k/8);
    mlx_array s1d=RAMP(MLX_UINT8,r->seeds[0],k/16);
    mlx_array w_u8=RAMP(MLX_UINT8,r->seeds[0],r->dims[0],k/2);
    mlx_array w_u8_3d=RAMP(MLX_UINT8,r->seeds[0],2,n,k/2);
    mlx_array gs_scalar=mlx_array_new_float(1.5f);
    mlx_array out=mlx_array_new();
    mlx_vector_array qout=mlx_vector_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[9];
    refused[0]=mlx_dequantize(&out,packed,scales,bias_2d,mxfp_group(2),mxfp_bits(2),"nvfp4",none,(mlx_optional_dtype){r->dt,true},s)!=0;
    refused[1]=mlx_quantized_matmul(&out,x,packed,scales,bias_2d,true,mxfp_group(2),mxfp_bits(2),"nvfp4",s)!=0;
    refused[2]=mlx_gather_qmm(&out,a3,pw3,sw3,b3,ids,ids,true,mxfp_group(2),mxfp_bits(2),"nvfp4",none,false,s)!=0;
    refused[3]=mlx_quantize(&qout,w1d,mxfp_group(2),mxfp_bits(2),"nvfp4",none,s)!=0;
    refused[4]=mlx_dequantize(&out,w1d_q,s1d,none,mxfp_group(2),mxfp_bits(2),"nvfp4",none,(mlx_optional_dtype){r->dt,true},s)!=0;
    refused[5]=mlx_dequantize(&out,w_u8,scales,none,mxfp_group(2),mxfp_bits(2),"nvfp4",none,(mlx_optional_dtype){r->dt,true},s)!=0;
    refused[6]=mlx_quantized_matmul(&out,x,w_u8,scales,none,true,mxfp_group(2),mxfp_bits(2),"nvfp4",s)!=0;
    refused[7]=mlx_gather_qmm(&out,a3,w_u8_3d,sw3,none,ids,ids,true,mxfp_group(2),mxfp_bits(2),"nvfp4",none,false,s)!=0;
    refused[8]=mlx_gather_qmm(&out,a3,pw3,sw3,none,ids,ids,true,mxfp_group(2),mxfp_bits(2),"nvfp4",gs_scalar,false,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,9);
    release(packed); release(scales); release(x); release(bias_2d);
    release(pw3); release(sw3); release(b3); release(a3); release(ids);
    release(w1d); release(w1d_q); release(s1d); release(w_u8); release(w_u8_3d);
    release(gs_scalar); release(out); OK(mlx_vector_array_free(qout));
}

static const char *qqmm_mode_name(int m) {
    return m==0 ? "mxfp4" : m==1 ? "mxfp8" : "nvfp4";
}
static int qqmm_mode_gs(int m) { return m>=2 ? 16 : 32; }
static int qqmm_mode_bits(int m) { return m==1 ? 8 : 4; }
static void make_host_fp_quant(int m,const int *lead,int lead_nd,int K,int seed,mlx_array *wq,mlx_array *sc) {
    int gs=qqmm_mode_gs(m), bits=qqmm_mode_bits(m);
    int w_dims[4], s_dims[4];
    size_t rows=1;
    for(int i=0;i<lead_nd;i++) { w_dims[i]=lead[i]; s_dims[i]=lead[i]; rows*=(size_t)lead[i]; }
    int kw=(K*bits)/32, ks=K/gs;
    w_dims[lead_nd]=kw; s_dims[lead_nd]=ks;
    uint32_t *wd=malloc(rows*(size_t)kw*sizeof(uint32_t));
    uint8_t *sd=malloc(rows*(size_t)ks);
    for(size_t i=0;i<rows*(size_t)kw;i++) {
        uint32_t h=(uint32_t)((i*2654435761u)^(uint32_t)(seed*97+13));
        if(bits==8) {
            uint32_t wv=0;
            for(int b=0;b<4;b++) {
                uint8_t mag=(uint8_t)(16+((h>>(b*6))&0x3fu));
                uint8_t sgn=(uint8_t)(((h>>(b*7+3))&1u)?0x80u:0u);
                wv|=(uint32_t)(sgn|mag)<<(b*8);
            }
            wd[i]=wv;
        } else wd[i]=h;
    }
    for(size_t i=0;i<rows*(size_t)ks;i++) {
        uint32_t h=(uint32_t)((i*1103515245u)+(uint32_t)(seed*31+7));
        sd[i]=(m>=2) ? (uint8_t)(0x28u+(h%24u)) : (uint8_t)(124u+(h%6u));
    }
    *wq=mlx_array_new_data(wd,w_dims,lead_nd+1,MLX_UINT32);
    *sc=mlx_array_new_data(sd,s_dims,lead_nd+1,MLX_UINT8);
    free(wd); free(sd);
}

// Extended qqmm coverage (#1468):
// - rank 2: dims = {K, N} -> 1-D x[K], float w[N,K]
// - rank 3: dims = {M, K, N} -> 2-D x[M,K], w[N,K] (float if param<10, pre-quantized if param>=10)
// - rank 4: dims = {B, M, K, N} -> 3-D x[B,M,K], w[N,K] (float if param<10, pre-quantized if param>=10)
// param % 10: 0=mxfp4, 1=mxfp8, 2=nvfp4, 3=nvfp4+global_scales.
// FORM: qqmm_ext seeds=2 rank=2..4 param=0,1,2,3,10,11,12,13
static void f_qqmm_ext(const row *r) {
    int m=r->param%10, preq=r->param>=10;
    const char *mode=qqmm_mode_name(m);
    mlx_optional_int gs={qqmm_mode_gs(m),true}, bits={qqmm_mode_bits(m),true};
    int K, N, x_dims[3], x_nd;
    if(r->rank==2) { K=r->dims[0]; N=r->dims[1]; x_dims[0]=K; x_nd=1; }
    else if(r->rank==3) { x_dims[0]=r->dims[0]; K=r->dims[1]; N=r->dims[2]; x_dims[1]=K; x_nd=2; }
    else { x_dims[0]=r->dims[0]; x_dims[1]=r->dims[1]; K=r->dims[2]; N=r->dims[3]; x_dims[2]=K; x_nd=3; }
    note_input(r,r->dt);
    mlx_array x=make_mixed_float(r->dt,x_dims,x_nd,r->seeds[0]);
    mlx_array gx=none, gw=none;
    if(m==3) {
        gx=mlx_array_new_data((float[]){12.5f},(int[]){1},1,MLX_FLOAT32);
        gw=mlx_array_new_data((float[]){9.25f},(int[]){1},1,MLX_FLOAT32);
    }
    if(preq) {
        mlx_array wq, sc;
        make_host_fp_quant(m,(int[]){N},1,K,r->seeds[1],&wq,&sc);
        RUN(mlx_qqmm(&y,x,wq,sc,gs,bits,mode,gx,gw,s));
        release(wq); release(sc);
    } else {
        mlx_array w=make_mixed_float(r->dt,(int[]){N,K},2,r->seeds[1]);
        RUN(mlx_qqmm(&y,x,w,none,gs,bits,mode,gx,gw,s));
        release(w);
    }
    release(x);
    if(m==3) { release(gx); release(gw); }
}

// Extended gather_qqmm coverage (#1468/#1484): dims = {E, M, K, N}; param = kind*10 + mode:
// mode: 0=mxfp4, 1=mxfp8, 2=nvfp4, 3=nvfp4+global_scales.
// kind: 0=float w + explicit lhs/rhs, 1=pre-quantized w + explicit lhs/rhs,
//       2=pre-quantized w + sorted rhs only (M=1, B=16 -> rhs path when bf16+nvfp4+gs),
//       3=pre-quantized w + 2-D batch indices [2,3],
//       4=pre-quantized w + per-expert global_scale_w[E] + sorted rhs only (B=24, M=1),
//       5=pre-quantized w + per-expert global_scale_w[E] + explicit lhs/rhs (large M).
// FORM: gather_qqmm_ext seeds=2 rank=4..4 param=0..3,10..13,20..23,30..33,43,53
static void f_gather_qqmm_ext(const row *r) {
    int E=r->dims[0], M=r->dims[1], K=r->dims[2], N=r->dims[3];
    int kind=r->param/10, m=r->param%10;
    const char *mode=qqmm_mode_name(m);
    mlx_optional_int gs={qqmm_mode_gs(m),true}, bits={qqmm_mode_bits(m),true};
    note_input(r,r->dt);
    mlx_array gx=none, gw=none;
    if(m==3) {
        gx=mlx_array_new_data((float[]){12.5f},(int[]){1},1,MLX_FLOAT32);
        if(kind==4 || kind==5) {
            float *gwd=malloc((size_t)E*sizeof(float));
            for(int e=0;e<E;e++) gwd[e]=3.5f + 4.25f*(float)e;
            gw=mlx_array_new_data(gwd,(int[]){E},1,MLX_FLOAT32);
            free(gwd);
        } else {
            gw=mlx_array_new_data((float[]){9.25f},(int[]){1},1,MLX_FLOAT32);
        }
    }
    mlx_array x, li=none, ri=none;
    bool sorted=false;
    if(kind==2 || kind==4) {
        int B=(kind==4) ? 24 : 16;
        x=make_mixed_float(r->dt,(int[]){B,M,K},3,r->seeds[0]);
        uint32_t *rd=malloc((size_t)B*sizeof(uint32_t));
        for(int i=0;i<B;i++) rd[i]=(uint32_t)((i*E)/B);
        ri=mlx_array_new_data(rd,(int[]){B},1,MLX_UINT32);
        free(rd);
        sorted=true;
    } else if(kind==3) {
        x=make_mixed_float(r->dt,(int[]){E,M,K},3,r->seeds[0]);
        uint32_t ld[6]={0,(uint32_t)(1%E),(uint32_t)(2%E),(uint32_t)(1%E),0,(uint32_t)(2%E)};
        uint32_t rd[6]={(uint32_t)(2%E),0,(uint32_t)(1%E),0,(uint32_t)(2%E),(uint32_t)(1%E)};
        li=mlx_array_new_data(ld,(int[]){2,3},2,MLX_UINT32);
        ri=mlx_array_new_data(rd,(int[]){2,3},2,MLX_UINT32);
    } else {
        x=make_mixed_float(r->dt,(int[]){E,M,K},3,r->seeds[0]);
        uint32_t ld[4]={(uint32_t)(E-1),0,(uint32_t)(1%E),(uint32_t)(2%E)};
        uint32_t rd[4]={(uint32_t)(1%E),(uint32_t)(E-1),0,(uint32_t)(1%E)};
        li=mlx_array_new_data(ld,(int[]){4},1,MLX_UINT32);
        ri=mlx_array_new_data(rd,(int[]){4},1,MLX_UINT32);
    }
    if(kind==0) {
        mlx_array w=make_mixed_float(r->dt,(int[]){E,N,K},3,r->seeds[1]);
        RUN(mlx_gather_qqmm(&y,x,w,none,li,ri,gs,bits,mode,gx,gw,sorted,s));
        release(w);
    } else {
        mlx_array wq, sc;
        make_host_fp_quant(m,(int[]){E,N},2,K,r->seeds[1],&wq,&sc);
        RUN(mlx_gather_qqmm(&y,x,wq,sc,li,ri,gs,bits,mode,gx,gw,sorted,s));
        release(wq); release(sc);
    }
    release(x);
    if(kind!=2 && kind!=4) release(li);
    release(ri);
    if(m==3) { release(gx); release(gw); }
}

// Empty-input parity for mlx_qqmm and mlx_gather_qqmm (#1468/#1484):
// param: 0=qqmm M=0, 1=qqmm N=0, 3=gather_qqmm M=0, 4=gather_qqmm empty indices.
// (K=0 is covered in GPU tests; Stock MLX leaves K=0 output memory unwritten.)
// FORM: qqmm_empty_1468 seeds=1 rank=1..1 param=0,1,3,4
static void f_qqmm_empty_1468(const row *r) {
    note_input(r,r->dt);
    mlx_optional_int def={0};
    if(r->param==0) {
        mlx_array x=mlx_array_new_data(NULL,(int[]){0,64},2,r->dt);
        mlx_array w=make_mixed_float(r->dt,(int[]){32,64},2,r->seeds[0]);
        RUN_EMPTY(mlx_qqmm(&y,x,w,none,def,def,"mxfp4",none,none,s));
        release(x); release(w);
    } else if(r->param==1) {
        mlx_array x=make_mixed_float(r->dt,(int[]){4,64},2,r->seeds[0]);
        mlx_array w=mlx_array_new_data(NULL,(int[]){0,64},2,r->dt);
        RUN_EMPTY(mlx_qqmm(&y,x,w,none,def,def,"mxfp4",none,none,s));
        release(x); release(w);
    } else if(r->param==3) {
        mlx_array x=mlx_array_new_data(NULL,(int[]){2,0,64},3,r->dt);
        mlx_array w=make_mixed_float(r->dt,(int[]){3,32,64},3,r->seeds[0]);
        uint32_t ld[2]={0,1}, rd[2]={2,0};
        mlx_array li=mlx_array_new_data(ld,(int[]){2},1,MLX_UINT32);
        mlx_array ri=mlx_array_new_data(rd,(int[]){2},1,MLX_UINT32);
        RUN_EMPTY(mlx_gather_qqmm(&y,x,w,none,li,ri,def,def,"mxfp4",none,none,false,s));
        release(x); release(w); release(li); release(ri);
    } else {
        mlx_array x=make_mixed_float(r->dt,(int[]){2,2,64},3,r->seeds[0]);
        mlx_array w=make_mixed_float(r->dt,(int[]){3,32,64},3,r->seeds[0]+1);
        mlx_array ei=mlx_array_new_data(NULL,(int[]){0},1,MLX_UINT32);
        RUN_EMPTY(mlx_gather_qqmm(&y,x,w,none,ei,ei,def,def,"mxfp4",none,none,false,s));
        release(x); release(w); release(ei);
    }
}
