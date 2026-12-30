// Parity forms for sdpa (included via forms.inc; metadata parsed by parity.py).

// k: (B,H,T,D) seeds[0]; q: (B,H,1,D) seeds[1]; v: like k, seeds[2].
// FORM: sdpa seeds=3 rank=4..4 param=-
static void f_sdpa(const row *r) {
    const int *d=r->dims;
    mlx_array k=in(r,0),q=RAMP(r->dt,r->seeds[1],d[0],d[1],1,d[3]),v=in(r,2);
#ifdef OLD_SDPA
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,.125f,"",none,none,false,s));
#else
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,.125f,-1,"",none,none,false,s));
#endif
    release(q); release(k); release(v);
}

// k: (1,HKV,SK,D) seeds[0]; q: (1,HQ=2*HKV,SQ=3,D) seeds[1]; v: like k seeds[2];
// additive array mask (1,HQ,SQ,SK) with -inf tail and sinks (HQ) from seeds[3].
// FORM: sdpa_masked_sinks seeds=4 rank=4..4 param=-
static void f_sdpa_masked_sinks(const row *r) {
    const int *d=r->dims;
    int hq=d[1]*2,sq=3,sk=d[2];
    mlx_array k=in(r,0),q=RAMP(r->dt,r->seeds[1],d[0],hq,sq,d[3]),v=in(r,2);
    int mdims[4]={d[0],hq,sq,sk};
    size_t mn=(size_t)d[0]*(size_t)hq*(size_t)sq*(size_t)sk;
    unsigned char *mdata=malloc(mn*4);
    for(size_t i=0;i<mn;i++) {
        int s_q=(int)((i/(size_t)sk)%(size_t)sq),s_k=(int)(i%(size_t)sk);
        float mv=(s_k>10+s_q) ? -INFINITY : (0.6f*signed_value(i,r->seeds[3]));
        if(r->dt==MLX_FLOAT32) ((float*)mdata)[i]=mv;
        else if(r->dt==MLX_FLOAT16) ((_Float16*)mdata)[i]=(_Float16)mv;
        else ((uint16_t*)mdata)[i]=bf16_bits(mv);
    }
    mlx_array mask=mlx_array_new_data(mdata,mdims,4,r->dt);
    free(mdata);
    mlx_array sinks=make_with(r->dt,&hq,1,r->seeds[3]+17,signed_value);
#ifdef OLD_SDPA
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,.125f,"array",mask,sinks,false,s));
#else
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,.125f,-1,"array",mask,sinks,false,s));
#endif
    release(q); release(k); release(v); release(mask); release(sinks);
}

static float sdpa_sink_value(size_t i,int seed) { return 7.5f+0.5f*ramp_value(i,seed); }

// k: (1,HKV,SK>=4096,D) seeds[0]; q: (1,HQ=2*HKV,SQ=2,D) seeds[1]; v: like k seeds[2];
// sinks: (HQ) ~ln(SK) from seeds[3]. HKV<HQ && SK>=4096 triggers the 2-pass kernel on every GPU.
// FORM: sdpa_causal_sinks seeds=4 rank=4..4 param=-
static void f_sdpa_causal_sinks(const row *r) {
    const int *d=r->dims;
    int hq=d[1]*2,sq=2;
    mlx_array k=in(r,0),q=RAMP(r->dt,r->seeds[1],d[0],hq,sq,d[3]),v=in(r,2);
    mlx_array sinks=make_with(r->dt,&hq,1,r->seeds[3],sdpa_sink_value);
#ifdef OLD_SDPA
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,.125f,"causal",none,sinks,false,s));
#else
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,.125f,-1,"causal",none,sinks,false,s));
#endif
    release(q); release(k); release(v); release(sinks);
}

// Grouped-query attention, 8 query heads per kv head: k, v are the row (B,Hkv,Lk,D) (seeds[0],
// seeds[2]); q is (B,8*Hkv,param=Lq,D) (seeds[1]); scale D^-0.5; causal when Lq > 1, else no mask.
// The call itself; returns its rc. mask_arr and sinks may be none.
static int sdpa_call(mlx_array q,mlx_array k,mlx_array v,float scale,const char *mask,mlx_array mask_arr,mlx_array sinks,bool fused) {
#ifdef OLD_SDPA
    return mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,mask,mask_arr,sinks,fused,s);
#else
    return mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,-1,mask,mask_arr,sinks,fused,s);
#endif
}

// Grouped-query inputs: k, v are the row (B,Hkv,Lk,D) (seeds[0], seeds[2]); q is
// (B,8*Hkv,param=Lq,D) (seeds[1]).
static void sdpa_gqa8_mode(const row *r,const char *mask,mlx_array mask_arr,bool fused,bool refusal) {
    const int *d=r->dims;
    mlx_array k=signed_in(r,0),v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],8*d[1],r->param,d[3]},4,r->seeds[1],signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    if(refusal) REFUSAL(sdpa_call(q,k,v,scale,mask,mask_arr,none,fused));
    else RUN(sdpa_call(q,k,v,scale,mask,mask_arr,none,fused));
    release(q); release(k); release(v);
}

// FORM: sdpa_gqa8_causal seeds=3 rank=4..4 param=1,2,4,6,12,64,512,2051
static void f_sdpa_gqa8_causal(const row *r) { sdpa_gqa8_mode(r,r->param>1?"causal":"",none,false,false); }

// FORM: sdpa_gqa8_fused seeds=3 rank=4..4 param=17,8192
static void f_sdpa_gqa8_fused(const row *r) { sdpa_gqa8_mode(r,r->param>1?"causal":"",none,true,false); }

// FORM: sdpa_gqa4_causal seeds=3 rank=4..4 param=1,12,1024,1025,2048
static void f_sdpa_gqa4_causal(const row *r) {
    const int *d=r->dims;
    mlx_array k=signed_in(r,0),v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],4*d[1],r->param,d[3]},4,r->seeds[1],signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(q,k,v,scale,r->param>1?"causal":"",none,none,false));
    release(q); release(k); release(v);
}

// FORM: sdpa_gqa1_causal seeds=3 rank=4..4 param=1025
static void f_sdpa_gqa1_causal(const row *r) {
    const int *d=r->dims;
    mlx_array k=signed_in(r,0),v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],d[1],r->param,d[3]},4,r->seeds[1],signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(q,k,v,scale,r->param>1?"causal":"",none,none,false));
    release(q); release(k); release(v);
}

// FORM: sdpa_gqa8_nocausal seeds=3 rank=4..4 param=4,6,12
static void f_sdpa_gqa8_nocausal(const row *r) { sdpa_gqa8_mode(r,"",none,false,false); }

// FORM: sdpa_gqa8_masked seeds=4 rank=4..4 param=1,6,12
static void f_sdpa_gqa8_masked(const row *r) {
    const int *d=r->dims;
    int hq=8*d[1],sq=r->param,sk=d[2];
    int mdims[4]={d[0],hq,sq,sk};
    size_t mn=(size_t)d[0]*(size_t)hq*(size_t)sq*(size_t)sk;
    unsigned char *mdata=malloc(mn*4);
    for(size_t i=0;i<mn;i++) {
        int s_q=(int)((i/(size_t)sk)%(size_t)sq),s_k=(int)(i%(size_t)sk);
        float mv=(s_k>(sk-sq)+s_q) ? -INFINITY : (0.6f*signed_value(i,r->seeds[3]));
        if(r->dt==MLX_FLOAT32) ((float*)mdata)[i]=mv;
        else if(r->dt==MLX_FLOAT16) ((_Float16*)mdata)[i]=(_Float16)mv;
        else ((uint16_t*)mdata)[i]=bf16_bits(mv);
    }
    mlx_array mask_arr=mlx_array_new_data(mdata,mdims,4,r->dt);
    free(mdata);
    sdpa_gqa8_mode(r,"array",mask_arr,false,false);
    release(mask_arr);
}

// More queries than keys under the causal mask: the layout sdpa256_attention.py:264-268 keeps
// away from the fused kernel. The row compares whether each provider refuses it.
// FORM: sdpa_gqa8_fused_refusal seeds=3 rank=4..4 param=32
static void f_sdpa_gqa8_fused_refusal(const row *r) { sdpa_gqa8_mode(r,r->param>1?"causal":"",none,true,true); }

// General GQA vector/2-pass/split SDPA: k, v are (B,HKV,SK,D) (seeds[0], seeds[2]);
// param = gqa * 100 + sq * 10 + causal_bit (0 or 1). q is (B, gqa*HKV, sq, D) (seeds[1]).
// FORM: sdpa_gqa seeds=3 rank=4..4 param=int
static void f_sdpa_gqa(const row *r) {
    const int *d=r->dims;
    int causal=r->param%10, sq=(r->param/10)%10, gqa=r->param/100;
    mlx_array k=signed_in(r,0), v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],gqa*d[1],sq,d[3]},4,r->seeds[1],signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    const char *mask=causal ? "causal" : "";
    RUN(sdpa_call(q,k,v,scale,mask,none,none,false));
    release(q); release(k); release(v);
}

// General GQA prefill SDPA (SQ > 8): k, v are (B,HKV,SK,D) (seeds[0], seeds[2]);
// param = gqa * 100000 + sq * 10 + causal_bit (0 or 1). q is (B, gqa*HKV, sq, D) (seeds[1]).
// FORM: sdpa_prefill seeds=3 rank=4..4 param=int
static void f_sdpa_prefill(const row *r) {
    const int *d=r->dims;
    int causal=r->param%10, sq=(r->param/10)%10000, gqa=r->param/100000;
    mlx_array k=signed_in(r,0), v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],gqa*d[1],sq,d[3]},4,r->seeds[1],signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    const char *mask=causal ? "causal" : "";
    RUN(sdpa_call(q,k,v,scale,mask,none,none,false));
    release(q); release(k); release(v);
}

// Windowed SDPA: k, v are (B,HKV,SK,D) (seeds[0], seeds[2]);
// param = window_size * 1000 + gqa * 100 + sq * 10 + causal_bit.
// FORM: sdpa_window seeds=3 rank=4..4 param=int
static void f_sdpa_window(const row *r) {
    const int *d=r->dims;
    int causal=r->param%10, sq=(r->param/10)%10, gqa=(r->param/100)%10, win=r->param/1000;
    mlx_array k=signed_in(r,0), v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],gqa*d[1],sq,d[3]},4,r->seeds[1],signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    const char *mask=causal ? "causal" : "";
#ifdef OLD_SDPA
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,mask,none,none,false,s));
#else
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,win,mask,none,none,false,s));
#endif
    release(q); release(k); release(v);
}

// Masked / sinks vector & 2-pass SDPA: k, v are (B,HKV,SK,D) (seeds[0], seeds[2]);
// gqa=2; param: 0=bool mask, 1=float/bf16 mask, 2=bool+sinks, 3=float/bf16+sinks,
// 4=B>=2 nonstandard batch-stride K/V & bool mask (swapaxes 0<->1) to verify contiguous copy.
// FORM: sdpa_masked_vec seeds=4 rank=4..4 param=0..4
static void f_sdpa_masked_vec(const row *r) {
    const int *d=r->dims;
    int hq=d[1]*2, sk=d[2];
    bool nonstd_batch=(r->param==4);
    int sq=(nonstd_batch || sk>=1024) ? 2 : 3;
    bool is_fmask=(r->param==1 || r->param==3);
    bool use_sinks=(r->param==2 || r->param==3);
    mlx_array k=none, v=none;
    if(nonstd_batch) {
        note_input(r,r->dt);
        mlx_array kr=make_with(r->dt,(int[]){d[1],d[0],sk,d[3]},4,r->seeds[0],signed_value);
        mlx_array vr=make_with(r->dt,(int[]){d[1],d[0],sk,d[3]},4,r->seeds[2],signed_value);
        OK(mlx_swapaxes(&k,kr,0,1,s));
        OK(mlx_swapaxes(&v,vr,0,1,s));
        release(kr); release(vr);
    } else {
        k=signed_in(r,0); v=signed_in(r,2);
    }
    mlx_array q=make_with(r->dt,(int[]){d[0],hq,sq,d[3]},4,r->seeds[1],signed_value);
    int mdims[4]={d[0],hq,sq,sk};
    size_t mn=(size_t)d[0]*(size_t)hq*(size_t)sq*(size_t)sk;
    mlx_array mask=none;
    if(!is_fmask) {
        unsigned char *bdata=malloc(mn);
        for(size_t i=0;i<mn;i++) {
            int s_q=(int)((i/(size_t)sk)%(size_t)sq), s_k=(int)(i%(size_t)sk);
            bool keep=(s_k <= sk - sq + s_q) && (((s_k + s_q*3 + (int)r->seeds[3]) % 17) != 0);
            bdata[i]=keep ? 1 : 0;
        }
        if(nonstd_batch) {
            int rmdims[4]={hq,d[0],sq,sk};
            mlx_array mr=mlx_array_new_data(bdata,rmdims,4,MLX_BOOL);
            OK(mlx_swapaxes(&mask,mr,0,1,s));
            release(mr);
        } else {
            mask=mlx_array_new_data(bdata,mdims,4,MLX_BOOL);
        }
        free(bdata);
    } else {
        unsigned char *mdata=malloc(mn*4);
        for(size_t i=0;i<mn;i++) {
            int s_q=(int)((i/(size_t)sk)%(size_t)sq), s_k=(int)(i%(size_t)sk);
            bool masked=(s_k > sk - sq + s_q) || (((s_k + s_q*5 + (int)r->seeds[3]) % 19) == 0);
            float mv=masked ? -INFINITY : (0.5f*signed_value(i,r->seeds[3]));
            if(r->dt==MLX_FLOAT32) ((float*)mdata)[i]=mv;
            else if(r->dt==MLX_FLOAT16) ((_Float16*)mdata)[i]=(_Float16)mv;
            else ((uint16_t*)mdata)[i]=bf16_bits(mv);
        }
        mask=mlx_array_new_data(mdata,mdims,4,r->dt);
        free(mdata);
    }
    mlx_array sinks=use_sinks ? make_with(r->dt,&hq,1,r->seeds[3]+17,sk>=1024 ? sdpa_sink_value : signed_value) : none;
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(q,k,v,scale,"array",mask,sinks,false));
    release(q); release(k); release(v); release(mask);
    if(use_sinks) release(sinks);
}

// The bool mask (B,1,1,SK) of a left-padded batch: row b masks its first b*param columns.
static mlx_array left_padding_mask(const row *r) {
    int batch=r->dims[0], sk=r->dims[2];
    unsigned char *bdata=malloc((size_t)batch*(size_t)sk);
    for(int b=0;b<batch;b++) for(int c=0;c<sk;c++) bdata[b*sk+c]=c>=b*r->param;
    mlx_array mask=mlx_array_new_data(bdata,(int[]){batch,1,1,sk},4,MLX_BOOL);
    free(bdata);
    return mask;
}

// One query token per row of a left-padded batch: k, v are (B,H,SK,D) (seeds[0], seeds[2]), q is (B,H,1,D) (seeds[1]).
// FORM: sdpa_left_padded seeds=3 rank=4..4 param=int
static void f_sdpa_left_padded(const row *r) {
    const int *d=r->dims;
    mlx_array k=signed_in(r,0), v=signed_in(r,2), mask=left_padding_mask(r);
    mlx_array q=make_with(r->dt,(int[]){d[0],d[1],1,d[3]},4,r->seeds[1],signed_value);
    RUN(sdpa_call(q,k,v,.125f,"array",mask,none,false));
    release(q); release(k); release(v); release(mask);
}

// The same inputs through the operations of stock's unfused fallback (mlx/fast.cpp:835-926), float32 only. The SDPA call
// takes that path for a CPU stream, where stock runs it on the CPU; here both providers run it on the GPU.
// FORM: sdpa_left_padded_unfused seeds=3 rank=4..4 param=int
static void f_sdpa_left_padded_unfused(const row *r) {
    const int *d=r->dims;
    const float scale=.125f, lowest=-0x1.fffffep127f;
    assert(r->dt==MLX_FLOAT32);
    mlx_array k=signed_in(r,0), v=signed_in(r,2), mask=left_padding_mask(r);
    mlx_array q=make_with(r->dt,(int[]){d[0],d[1],1,d[3]},4,r->seeds[1],signed_value);
    mlx_array factor=mlx_array_new_data(&scale,d,0,r->dt), min=mlx_array_new_data(&lowest,d,0,r->dt);
    mlx_array qs=mlx_array_new(), kt=mlx_array_new(), scores=mlx_array_new(), masked=mlx_array_new(), probs=mlx_array_new();
    OK(mlx_multiply(&qs,factor,q,s));
    OK(mlx_swapaxes(&kt,k,-1,-2,s));
    OK(mlx_matmul(&scores,qs,kt,s));
    OK(mlx_where(&masked,mask,scores,min,s));
    OK(mlx_softmax_axis(&probs,masked,-1,true,s));
    RUN(mlx_matmul(&y,probs,v,s));
    release(q); release(k); release(v); release(mask); release(factor); release(min);
    release(qs); release(kt); release(scores); release(masked); release(probs);
}

// Sliding-window causal vector/2-pass SDPA: k, v are (B,HKV,SK,D) (seeds[0], seeds[2]);
// gqa=2, sq=2, window_size=param, causal="causal". Compared bit-for-bit against stock's window call.
// FORM: sdpa_window_vec seeds=3 rank=4..4 param=int
static void f_sdpa_window_vec(const row *r) {
    const int *d=r->dims;
    int hq=d[1]*2, sq=2;
    mlx_array k=signed_in(r,0), v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],hq,sq,d[3]},4,r->seeds[1],signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
#ifdef OLD_SDPA
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,"causal",none,none,false,s));
#else
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,r->param,"causal",none,none,false,s));
#endif
    release(q); release(k); release(v);
}

// Sinks GQA SDPA (prefill NAX FC 302, decode 1-pass/2-pass, and unfused shapes):
// k, v are (B,HKV,SK,D) (seeds[0], seeds[2]); param = gqa * 10000 + sq * 10 + mode
// (mode: 0=nomask, 1=causal, 2=bool_mask [B,1,SQ,SK]); sinks (HQ) from seeds[3].
// FORM: sdpa_sinks_gqa seeds=4 rank=4..4 param=int
static void f_sdpa_sinks_gqa(const row *r) {
    const int *d=r->dims;
    int mode=r->param%10, sq=(r->param/10)%1000, gqa=r->param/10000;
    int hq=gqa*d[1], sk=d[2];
    mlx_array k=signed_in(r,0), v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],hq,sq,d[3]},4,r->seeds[1],signed_value);
    mlx_array sinks=make_with(r->dt,&hq,1,r->seeds[3],sk>=1024 ? sdpa_sink_value : signed_value);
    mlx_array mask_arr=none;
    const char *mm="";
    if(mode==1) {
        mm="causal";
    } else if(mode==2) {
        mm="array";
        int mdims[4]={d[0],1,sq,sk};
        size_t mn=(size_t)d[0]*(size_t)sq*(size_t)sk;
        bool *mdata=malloc(mn);
        for(size_t i=0;i<mn;i++) {
            int s_q=(int)((i/(size_t)sk)%(size_t)sq), s_k=(int)(i%(size_t)sk);
            mdata[i]=(s_k <= sk - sq + s_q) && (((s_k + s_q*7 + (int)r->seeds[3]) % 17) != 0);
        }
        mask_arr=mlx_array_new_data(mdata,mdims,4,MLX_BOOL);
        free(mdata);
    }
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(q,k,v,scale,mm,mask_arr,sinks,false));
    release(q); release(k); release(v); release(sinks);
    if(mode==2) release(mask_arr);
}

// Sliding-window + sinks GQA=8 SDPA (gpt-oss prefill FC 302+304 and decode FC 25+27):
// k, v are (B,HKV,SK,D) (seeds[0], seeds[2]); param = window_size * 10000 + sq * 10 + causal_bit;
// sinks (8*HKV) from seeds[3].
// FORM: sdpa_window_sinks seeds=4 rank=4..4 param=int
static void f_sdpa_window_sinks(const row *r) {
    const int *d=r->dims;
    int causal=r->param%10, sq=(r->param/10)%1000, win=r->param/10000;
    int hq=8*d[1], sk=d[2];
    mlx_array k=signed_in(r,0), v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],hq,sq,d[3]},4,r->seeds[1],signed_value);
    mlx_array sinks=make_with(r->dt,&hq,1,r->seeds[3],sk>=1024 ? sdpa_sink_value : signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    const char *mm=causal ? "causal" : "";
#ifdef OLD_SDPA
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,mm,none,sinks,false,s));
#else
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,win,mm,none,sinks,false,s));
#endif
    release(q); release(k); release(v); release(sinks);
}

// Masked/sinks prefill (SQ > 8) or high-GQA sinks unfused SDPA:
// param = sq * 10 + flags (bit 0: float mask vs bool mask; bit 1: sinks; bit 2: gqa=8 vs gqa=2).
// FORM: sdpa_prefill_masked seeds=4 rank=4..4 param=int
static void f_sdpa_prefill_masked(const row *r) {
    const int *d=r->dims;
    int flags=r->param%10, sq=r->param/10;
    int gqa=(flags&4)!=0 ? 8 : 2;
    int hq=d[1]*gqa, sk=d[2];
    bool is_fmask=(flags&1)!=0, use_sinks=(flags&2)!=0;
    mlx_array k=signed_in(r,0), v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],hq,sq,d[3]},4,r->seeds[1],signed_value);
    int mdims[4]={d[0],hq,sq,sk};
    size_t mn=(size_t)d[0]*(size_t)hq*(size_t)sq*(size_t)sk;
    mlx_array mask;
    if(!is_fmask) {
        unsigned char *bdata=malloc(mn);
        for(size_t i=0;i<mn;i++) {
            int s_q=(int)((i/(size_t)sk)%(size_t)sq), s_k=(int)(i%(size_t)sk);
            bool keep=(s_k <= sk - sq + s_q) && (((s_k + s_q*3 + (int)r->seeds[3]) % 17) != 0);
            bdata[i]=keep ? 1 : 0;
        }
        mask=mlx_array_new_data(bdata,mdims,4,MLX_BOOL);
        free(bdata);
    } else {
        unsigned char *mdata=malloc(mn*4);
        for(size_t i=0;i<mn;i++) {
            int s_q=(int)((i/(size_t)sk)%(size_t)sq), s_k=(int)(i%(size_t)sk);
            bool masked=(s_k > sk - sq + s_q) || (((s_k + s_q*5 + (int)r->seeds[3]) % 19) == 0);
            float mv=masked ? -INFINITY : (0.5f*signed_value(i,r->seeds[3]));
            if(r->dt==MLX_FLOAT32) ((float*)mdata)[i]=mv;
            else if(r->dt==MLX_FLOAT16) ((_Float16*)mdata)[i]=(_Float16)mv;
            else ((uint16_t*)mdata)[i]=bf16_bits(mv);
        }
        mask=mlx_array_new_data(mdata,mdims,4,r->dt);
        free(mdata);
    }
    mlx_array sinks=use_sinks ? make_with(r->dt,&hq,1,r->seeds[3]+17,signed_value) : none;
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(q,k,v,scale,"array",mask,sinks,false));
    release(q); release(k); release(v); release(mask);
    if(use_sinks) release(sinks);
}

// Unfused BF16 edge rows (#1420): SQ=12, D=256 (routes .unfused on all hosts);
// param 0 = row 0 all-false bool mask; param 1 = row 0 all -inf bfloat16 mask.
// FORM: sdpa_unfused_edge seeds=4 rank=4..4 param=0,1
static void f_sdpa_unfused_edge(const row *r) {
    const int *d=r->dims;
    int hq=d[1]*2, sq=12, sk=d[2];
    mlx_array k=signed_in(r,0), v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],hq,sq,d[3]},4,r->seeds[1],signed_value);
    int mdims[4]={d[0],hq,sq,sk};
    size_t mn=(size_t)d[0]*(size_t)hq*(size_t)sq*(size_t)sk;
    mlx_array mask=none;
    if(r->param==0) {
        bool *mdata=malloc(mn);
        for(size_t i=0;i<mn;i++) {
            int s_q=(int)((i/(size_t)sk)%(size_t)sq), s_k=(int)(i%(size_t)sk);
            mdata[i]=(s_q!=0) && (s_k <= sk - sq + s_q);
        }
        mask=mlx_array_new_data(mdata,mdims,4,MLX_BOOL);
        free(mdata);
    } else {
        uint16_t *mdata=malloc(mn*2);
        for(size_t i=0;i<mn;i++) {
            int s_q=(int)((i/(size_t)sk)%(size_t)sq), s_k=(int)(i%(size_t)sk);
            float mv=(s_q==0 || s_k > sk - sq + s_q) ? -INFINITY : (0.5f*signed_value(i,r->seeds[3]));
            mdata[i]=bf16_bits(mv);
        }
        mask=mlx_array_new_data(mdata,mdims,4,MLX_BFLOAT16);
        free(mdata);
    }
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(q,k,v,scale,"array",mask,none,false));
    release(q); release(k); release(v); release(mask);
}

// Asymmetric head-dim SDPA (#1468): Q[B,2*HKV,SQ,D], K[B,HKV,SK,D], V[B,HKV,SK,V_D] -> [B,2*HKV,SQ,V_D].
// param = V_D * 10000 + SQ * 10 + mode (0=nomask, 1=causal, 2=bool_mask, 3=causal+sinks, 4=window64_nocausal).
// FORM: sdpa_asym seeds=4 rank=4..4 param=int
static void f_sdpa_asym(const row *r) {
    const int *d=r->dims;
    int mode=r->param%10, sq=(r->param/10)%1000, vd=r->param/10000;
    int hq=d[1]*2, sk=d[2];
    mlx_array k=signed_in(r,0);
    mlx_array q=make_with(r->dt,(int[]){d[0],hq,sq,d[3]},4,r->seeds[1],signed_value);
    mlx_array v=make_with(r->dt,(int[]){d[0],d[1],sk,vd},4,r->seeds[2],signed_value);
    mlx_array mask_arr=none, sinks=none;
    const char *mm="";
    if(mode==1 || mode==3) {
        mm="causal";
    } else if(mode==2) {
        mm="array";
        int mdims[4]={d[0],hq,sq,sk};
        size_t mn=(size_t)d[0]*(size_t)hq*(size_t)sq*(size_t)sk;
        unsigned char *bdata=malloc(mn);
        for(size_t i=0;i<mn;i++) {
            int s_q=(int)((i/(size_t)sk)%(size_t)sq), s_k=(int)(i%(size_t)sk);
            bdata[i]=((s_k <= sk - sq + s_q) && (((s_k + s_q*3 + (int)r->seeds[3]) % 17) != 0)) ? 1 : 0;
        }
        mask_arr=mlx_array_new_data(bdata,mdims,4,MLX_BOOL);
        free(bdata);
    }
    if(mode==3) {
        sinks=make_with(r->dt,&hq,1,r->seeds[3],sk>=1024 ? sdpa_sink_value : signed_value);
    }
    float scale=(float)(1.0/sqrt((double)d[3]));
    if(mode==4) {
#ifdef OLD_SDPA
        RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,"",none,none,false,s));
#else
        RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,64,"",none,none,false,s));
#endif
    } else {
        RUN(sdpa_call(q,k,v,scale,mm,mask_arr,sinks,false));
    }
    release(q); release(k); release(v);
    if(mode==2) release(mask_arr);
    if(mode==3) release(sinks);
}

// Mixed-dtype Q/K/V promotion for mask check and empty result (#1484):
// param 0: q float16, k/v float32, float32 mask -> float32 output.
// param 1: empty SQ=0, q float16 [1,4,0,96], k float32 [1,2,16,96], v float32 [1,2,16,64] -> float32 [1,4,0,64].
// FORM: sdpa_promoted_1484 seeds=4 rank=4..4 param=0..1
static void f_sdpa_promoted_1484(const row *r) {
    const int *d=r->dims;
    int hq=d[1]*2, sk=d[2];
    mlx_array k=signed_in(r,0);
    if(r->param==0) {
        int sq=4;
        mlx_array q=make_with(MLX_FLOAT16,(int[]){d[0],hq,sq,d[3]},4,r->seeds[1],signed_value);
        mlx_array v=make_with(MLX_FLOAT32,(int[]){d[0],d[1],sk,d[3]},4,r->seeds[2],signed_value);
        mlx_array mask=make_with(MLX_FLOAT32,(int[]){d[0],hq,sq,sk},4,r->seeds[3],signed_value);
        float scale=(float)(1.0/sqrt((double)d[3]));
        RUN(sdpa_call(q,k,v,scale,"array",mask,none,false));
        release(q); release(v); release(mask);
    } else {
        mlx_array v=make_with(MLX_FLOAT32,(int[]){d[0],d[1],sk,64},4,r->seeds[2],signed_value);
        mlx_array q=mlx_array_new_data(NULL,(int[]){d[0],hq,0,96},4,MLX_FLOAT16);
        float scale=(float)(1.0/sqrt(96.0));
        RUN_EMPTY(sdpa_call(q,k,v,scale,"",none,none,false));
        release(q); release(v);
    }
    release(k);
}

// Unfused SDPA on non-contiguous Q/K/V views (#1484):
// param 0: sliced (step 2 on last axis); param 1: transposed; param 2: reversed (stride -1 on last axis).
// FORM: sdpa_noncontig_1484 seeds=3 rank=4..4 param=0..2
static void f_sdpa_noncontig_1484(const row *r) {
    const int *d=r->dims;
    mlx_array views[3];
    for(int a=0;a<3;a++) {
        mlx_array base, v=mlx_array_new();
        if(r->param==0) {
            int bd[4]={d[0],d[1],d[2],d[3]*2};
            int lo[4]={0,0,0,0}, hi[4]={d[0],d[1],d[2],d[3]*2}, st[4]={1,1,1,2};
            base=make_with(r->dt,bd,4,r->seeds[a],signed_value);
            OK(mlx_slice(&v,base,lo,4,hi,4,st,4,s));
        } else if(r->param==1) {
            int bd[4]={d[3],d[2],d[1],d[0]};
            base=make_with(r->dt,bd,4,r->seeds[a],signed_value);
            OK(mlx_transpose(&v,base,s));
        } else {
            base=make_with(r->dt,d,4,r->seeds[a],signed_value);
            OK(reverse_last(&v,base,d,4));
        }
        release(base);
        views[a]=v;
    }
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(views[0],views[1],views[2],scale,"",none,none,false));
    for(int a=0;a<3;a++) release(views[a]);
}

// Unfused SDPA with a 0-D scalar bool mask (#1484): param 0 = false (all zeros), param 1 = true (all visible).
// FORM: sdpa_scalar_bool_1484 seeds=3 rank=4..4 param=0..1
static void f_sdpa_scalar_bool_1484(const row *r) {
    const int *d=r->dims;
    mlx_array q=signed_in(r,0);
    mlx_array k=make_with(r->dt,d,4,r->seeds[1],signed_value);
    mlx_array v=make_with(r->dt,d,4,r->seeds[2],signed_value);
    bool bval=(r->param!=0);
    mlx_array mask=mlx_array_new_data(&bval,NULL,0,MLX_BOOL);
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(q,k,v,scale,"array",mask,none,false));
    release(q); release(k); release(v); release(mask);
}

// Vector / 2-pass SDPA with a reversed (negative-stride) mask view and sinks (#1512):
// k, v are (B, HKV, SK, D) (seeds[0], seeds[2]); q is (B, HQ=2*HKV, 1, D) (seeds[1]);
// mask is a reversed-last-axis view of (B, HQ, 1, SK) via reverse_last (stride -1, offset SK-1).
// param 0 = additive float/bf16 mask, param 1 = bool mask.
// FORM: sdpa_rev_mask_1512 seeds=4 rank=4..4 param=0..1
static void f_sdpa_rev_mask_1512(const row *r) {
    const int *d=r->dims;
    int hq=d[1]*2, sk=d[2];
    mlx_array k=signed_in(r,0), v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],hq,1,d[3]},4,r->seeds[1],signed_value);
    int mdims[4]={d[0],hq,1,sk};
    size_t mn=(size_t)d[0]*(size_t)hq*(size_t)sk;
    mlx_array base=none, mask=mlx_array_new();
    if(r->param==1) {
        unsigned char *bdata=malloc(mn);
        for(size_t i=0;i<mn;i++) bdata[i]=(((i*7 + (size_t)r->seeds[3]) % 11) != 0) ? 1 : 0;
        base=mlx_array_new_data(bdata,mdims,4,MLX_BOOL);
        free(bdata);
    } else {
        unsigned char *mdata=malloc(mn*4);
        for(size_t i=0;i<mn;i++) {
            float mv=(((i*5 + (size_t)r->seeds[3]) % 19) == 0) ? -INFINITY : (0.5f*signed_value(i,r->seeds[3]));
            if(r->dt==MLX_FLOAT32) ((float*)mdata)[i]=mv;
            else if(r->dt==MLX_FLOAT16) ((_Float16*)mdata)[i]=(_Float16)mv;
            else ((uint16_t*)mdata)[i]=bf16_bits(mv);
        }
        base=mlx_array_new_data(mdata,mdims,4,r->dt);
        free(mdata);
    }
    OK(reverse_last(&mask,base,mdims,4));
    release(base);
    mlx_array sinks=make_with(r->dt,&hq,1,r->seeds[3]+17,sk>=1024 ? sdpa_sink_value : signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(q,k,v,scale,"array",mask,sinks,false));
    release(q); release(k); release(v); release(mask); release(sinks);
}
