// Parity forms for conv (included via forms.inc; metadata parsed by parity.py).

// x: (1,L,C) ramp seeds[0]; depthwise weight (C,3,1) ramp seeds[1].
// FORM: conv1d seeds=2 rank=3..3 param=-
static void f_conv1d(const row *r) {
    mlx_array x=in(r,0),w=RAMP(r->dt,r->seeds[1],r->dims[2],3,1);
    RUN(mlx_conv1d(&y,x,w,1,0,1,r->dims[2],s));
    release(x); release(w);
}

// q=k: (B,H,T,64) seeds[0]; v: (B,H,T,32) seeds[1]; gate, beta: (B,H,T) seeds[2], seeds[3].
// FORM: gated_delta seeds=4 rank=4..4 param=0,1
static void f_gated_delta(const row *r) {
    const int *d=r->dims;
    mlx_array qk=in(r,0),v=RAMP(r->dt,r->seeds[1],d[0],d[1],d[2],32);
    mlx_array gate=RAMP(r->dt,r->seeds[2],d[0],d[1],d[2]),beta=RAMP(r->dt,r->seeds[3],d[0],d[1],d[2]);
    mlx_vector_array out=mlx_vector_array_new();
    OK(mlx_fast_gated_delta_update(&out,qk,qk,v,gate,beta,none,none,s));
    RUN(mlx_vector_array_get(&y,out,r->param));
    OK(mlx_vector_array_free(out));
    release(qk); release(v); release(gate); release(beta);
}

static float gd_small_signed(size_t i,int seed) { return 0.25f*signed_value(i,seed); }

static float gd_decay(size_t i,int seed) { return 0.50f+0.45f*(float)(((int64_t)i*seed+7)%89)/88.0f; }

static float gd_beta(size_t i,int seed) { return 0.05f+0.30f*(float)(((int64_t)i*seed+11)%83)/82.0f; }

// Stock gated_delta_update coverage (#1369): dims = (B,T,Hk,Dk), Dv=Dk, Hv=Hk*hv_mult.
// param = out_idx + 10*hv_mult + 100*flags (flags: 1=init_state, 2=vectorized_g, 4=mask, 8=noncontig_q).
// FORM: gated_delta_stock seeds=4 rank=4..4 param=int
static void f_gated_delta_stock(const row *r) {
    note_input(r,r->dt);
    const int *d=r->dims;
    int out_idx=r->param%10;
    int hv_mult=(r->param/10)%10;
    int flags=r->param/100;
    bool use_init=(flags&1)!=0, vec_g=(flags&2)!=0, use_mask=(flags&4)!=0, noncontig_q=(flags&8)!=0;
    int B=d[0], T=d[1], Hk=d[2], Dk=d[3], Hv=Hk*hv_mult, Dv=Dk;
    mlx_array q=none;
    if(noncontig_q) {
        mlx_array qr=make_with(r->dt,(int[]){B,Hk,T,Dk},4,r->seeds[0],gd_small_signed);
        OK(mlx_swapaxes(&q,qr,1,2,s));
        release(qr);
    } else {
        q=make_with(r->dt,(int[]){B,T,Hk,Dk},4,r->seeds[0],gd_small_signed);
    }
    mlx_array k=make_with(r->dt,(int[]){B,T,Hk,Dk},4,r->seeds[0]+7,gd_small_signed);
    mlx_array v=make_with(r->dt,(int[]){B,T,Hv,Dv},4,r->seeds[1],gd_small_signed);
    mlx_array g=vec_g
        ? make_with(MLX_FLOAT32,(int[]){B,T,Hv,Dk},4,r->seeds[2],gd_decay)
        : make_with(MLX_FLOAT32,(int[]){B,T,Hv},3,r->seeds[2],gd_decay);
    mlx_array beta=make_with(MLX_FLOAT32,(int[]){B,T,Hv},3,r->seeds[3],gd_beta);
    mlx_array h0=use_init
        ? make_with(MLX_FLOAT32,(int[]){B,Hv,Dv,Dk},4,r->seeds[1]+19,gd_small_signed)
        : none;
    mlx_array mask=none;
    if(use_mask) {
        size_t mn=(size_t)B*(size_t)T;
        bool *md=malloc(mn);
        for(size_t i=0;i<mn;i++) md[i]=(((int)i+r->seeds[3])%3)!=0;
        mask=mlx_array_new_data(md,(int[]){B,T},2,MLX_BOOL);
        free(md);
    }
    mlx_vector_array out=mlx_vector_array_new();
    OK(mlx_fast_gated_delta_update(&out,q,k,v,g,beta,h0,mask,s));
    RUN(mlx_vector_array_get(&y,out,out_idx));
    OK(mlx_vector_array_free(out));
    release(q); release(k); release(v); release(g); release(beta);
    if(use_init) release(h0);
    if(use_mask) release(mask);
}

// Depthwise conv1d, kernel 4, stride 1, no padding, dilation param: x (1,L,C) is the row (seeds[0]);
// w (C,4,1) seeds[1].
// FORM: conv1d_dw_k4 seeds=2 rank=3..3 param=1,3
static void f_conv1d_dw_k4(const row *r) {
    int c=r->dims[2];
    mlx_array x=signed_in(r,0),w=make_with(r->dt,(int[]){c,4,1},3,r->seeds[1],signed_value);
    RUN(mlx_conv1d(&y,x,w,1,0,r->param,c,s));
    release(x); release(w);
}

// Stock MLX 0.33.0 conv_1D_gpu branch matrix (`conv.cpp:1395-1597`): param selects one route/shape config.
// FORM: conv1d_spec seeds=2 rank=3..3 param=0..13
static void f_conv1d_spec(const row *r) {
    int c=r->dims[2];
    int o=c, kw=4, st=1, pad=0, dil=1, g=c;
    switch (r->param) {
        case 0: o=c;  kw=4;  st=1; pad=0;  dil=1; g=c; break; // depthwise_1d (unpadded)
        case 1: o=c;  kw=5;  st=1; pad=2;  dil=1; g=c; break; // depthwise_1d (padded, K <= L_out)
        case 2: o=c;  kw=5;  st=2; pad=1;  dil=1; g=c; break; // depthwise_2d (stride=2, K<=7, C%8==0)
        case 3: o=c;  kw=5;  st=1; pad=2;  dil=1; g=c; break; // depthwise_2d (K > L_out boundary)
        case 4: o=32; kw=4;  st=1; pad=1;  dil=1; g=1; break; // implicit_2d aligned small filter
        case 5: o=32; kw=17; st=1; pad=0;  dil=1; g=1; break; // implicit_2d aligned large filter (wS[0]>16)
        case 6: o=4;  kw=3;  st=2; pad=1;  dil=2; g=2; break; // implicit_2d grouped small channel (C_per_g=3)
        case 7: o=16; kw=9;  st=1; pad=4;  dil=1; g=1; break; // pad_in_channels_2d (C=8, N*L_out>=256, K>=9)
        case 8: o=16; kw=5;  st=1; pad=2;  dil=1; g=1; break; // implicit_2d_general (C=8, N*L_out>=256, K<9)
        case 9: o=16; kw=3;  st=1; pad=0;  dil=1; g=1; break; // explicit_nd2 (C=8, N*L_out<256)
        case 10: o=7; kw=3;  st=1; pad=1;  dil=1; g=1; break; // explicit_nd1 (unaligned C=5, O=7)
        case 11: o=21; kw=3; st=1; pad=1;  dil=1; g=3; break; // explicit_group_nd1 (groups=3, C=15, O=21)
        case 12: o=c; kw=3;  st=1; pad=-2; dil=1; g=c; break; // negative padding (slices input)
        case 13: o=1; kw=3;  st=1; pad=0;  dil=1; g=1; break; // explicit_nd1 unit M=1, N=1
        default: exit(2);
    }
    mlx_array x=signed_in(r,0),w=make_with(r->dt,(int[]){o,kw,c/g},3,r->seeds[1],signed_value);
    RUN(mlx_conv1d(&y,x,w,st,pad,dil,g,s));
    release(x); release(w);
}

// oMLX's GDN q/k L2 normalize sum: mlx_vlm qwen4_exp language.py:803 and :1771.
// FORM: gdn_sumsq seeds=1 rank=4..4 param=-
static void f_gdn_sumsq(const row *r) {
    mlx_array x=make_hashed(r),sq=mlx_array_new();
    OK(mlx_square(&sq,x,s));
    RUN(mlx_sum_axis(&y,sq,-1,true,s));
    release(x); release(sq);
}

// Every branch of stock's convolution dispatch: kernel [O, k..., C/groups], stride, low and high
// padding, kernel and input dilation. api 0 is mlx_conv_general, 1 mlx_convNd, 2
// mlx_conv_transposeNd (hi is its output padding).
static const struct { int O; int k[3],s[3],lo[3],hi[3],kd[3],id[3]; int groups,flip,api; } conv_cases[]={
    {16,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},16,0,1},
    {16,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},16,0,0},
    {8,{5,7,0},{2,1,0},{2,3,0},{2,3,0},{1,1,0},{1,1,0},8,1,0},
    {24,{7,7,0},{2,2,0},{3,3,0},{3,3,0},{1,1,0},{1,1,0},24,0,1},
    {8,{9,9,0},{1,1,0},{4,4,0},{4,4,0},{1,1,0},{1,1,0},8,0,1},
    {8,{3,3,0},{1,1,0},{2,2,0},{2,2,0},{2,2,0},{1,1,0},8,0,1},
    {12,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},12,0,1},
    {16,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},4,0,1},
    {10,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},2,0,1},
    {64,{3,2,0},{1,1,0},{0,0,0},{0,0,0},{1,1,0},{1,1,0},2,0,1},
    {32,{3,3,0},{1,1,0},{0,0,0},{0,0,0},{1,1,0},{1,1,0},2,0,1},
    {128,{3,3,0},{2,2,0},{0,0,0},{0,0,0},{1,1,0},{1,1,0},2,1,0},
    {6,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},2,0,1},
    {34,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},2,0,1},
    {8,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{2,2,0},4,0,0},
    {8,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{2,3,0},8,1,0},
    {8,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,0,1},
    {1,{3,3,0},{1,2,0},{1,0,0},{1,0,0},{1,1,0},{1,1,0},1,0,1},
    {16,{3,3,0},{1,2,0},{1,0,0},{1,0,0},{1,1,0},{1,1,0},1,0,1},
    {32,{3,3,0},{1,2,0},{1,0,0},{1,0,0},{1,1,0},{1,1,0},1,0,1},
    {64,{3,3,0},{1,2,0},{1,0,0},{1,0,0},{1,1,0},{1,1,0},1,0,1},
    {80,{3,3,0},{1,2,0},{1,0,0},{1,0,0},{1,1,0},{1,1,0},1,0,1},
    {32,{3,4,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,0,0},
    {64,{5,5,0},{1,1,0},{2,2,0},{2,2,0},{1,1,0},{1,1,0},1,0,1},
    {16,{1,1,0},{1,1,0},{0,0,0},{0,0,0},{1,1,0},{1,1,0},1,0,1},
    {32,{17,3,0},{1,1,0},{0,0,0},{0,0,0},{1,1,0},{1,1,0},1,0,1},
    {32,{3,4,0},{2,3,0},{2,1,0},{2,1,0},{2,3,0},{1,1,0},1,1,0},
    {32,{3,3,0},{1,1,0},{0,2,0},{3,1,0},{1,1,0},{1,1,0},1,0,0},
    {128,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,0,1},
    {224,{3,3,0},{1,1,0},{1,0,0},{1,0,0},{1,1,0},{1,1,0},1,0,1},
    {192,{3,3,0},{1,1,0},{0,1,0},{2,0,0},{1,1,0},{1,1,0},1,0,0},
    {128,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,0,0},
    {128,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,1,0},
    {16,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,0,1},
    {32,{3,5,0},{1,1,0},{1,2,0},{1,2,0},{1,1,0},{1,1,0},1,0,1},
    {8,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,1,0},
    {20,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,0,1},
    {72,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,0,1},
    {32,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{2,2,0},1,0,0},
    {16,{4,5,0},{3,2,0},{2,3,0},{2,3,0},{2,1,0},{4,3,0},1,0,0},
    {7,{4,5,0},{2,3,0},{2,3,0},{2,3,0},{1,2,0},{3,2,0},1,1,0},
    {7,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,0,1},
    {17,{3,2,0},{2,1,0},{1,1,0},{1,1,0},{2,2,0},{1,1,0},1,1,0},
    {17,{9,9,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,0,1},
    {1,{3,3,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},1,0,0},
    {1,{3,3,0},{1,1,0},{0,0,0},{0,0,0},{1,1,0},{1,1,0},1,0,1},
    {32,{3,3,0},{1,1,0},{-2,1,0},{-1,-3,0},{1,1,0},{1,1,0},1,0,0},
    {32,{3,3,0},{1,1,0},{-3,1,0},{-1,-4,0},{1,1,0},{2,3,0},1,0,0},
    {4,{1,1,0},{1,1,0},{-3,0,0},{4,0,0},{1,1,0},{1,1,0},1,0,0},
    {32,{3,3,0},{2,2,0},{1,1,0},{0,0,0},{1,1,0},{1,1,0},1,0,2},
    {7,{3,3,0},{2,2,0},{1,1,0},{0,0,0},{1,1,0},{1,1,0},1,0,2},
    {16,{3,3,0},{2,2,0},{1,1,0},{0,0,0},{1,1,0},{1,1,0},1,0,2},
    {20,{4,3,0},{2,3,0},{1,0,0},{1,2,0},{1,2,0},{1,1,0},1,0,2},
    {16,{3,3,0},{2,2,0},{1,1,0},{1,1,0},{1,1,0},{1,1,0},16,0,2},
    {16,{3,3,0},{1,1,0},{1,1,0},{0,0,0},{1,1,0},{1,1,0},1,0,2},
    {16,{3,3,0},{1,1,0},{1,1,0},{0,0,0},{1,1,0},{1,1,0},16,0,2},
    {7,{3,3,3},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,1},1,0,1},
    {17,{2,3,1},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,1},1,0,0},
    {32,{3,2,3},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,1},1,0,1},
    {17,{3,2,3},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,1},1,1,0},
    {32,{3,3,3},{1,1,1},{0,1,1},{0,1,1},{1,1,1},{1,1,1},1,0,1},
    {8,{2,3,2},{1,2,1},{0,1,2},{0,1,2},{1,1,1},{1,1,1},1,1,0},
    {128,{3,3,3},{1,1,1},{0,1,1},{0,1,1},{1,1,1},{1,1,1},1,0,1},
    {8,{3,3,2},{1,1,1},{0,1,1},{2,1,1},{1,1,1},{1,1,1},1,0,0},
    {16,{3,3,3},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,1},1,0,1},
    {64,{3,3,3},{1,2,1},{1,1,1},{1,1,1},{1,1,2},{1,1,1},1,0,1},
    {64,{3,3,3},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{1,1,1},1,0,1},
    {32,{17,2,3},{1,1,1},{0,0,0},{0,0,0},{1,1,1},{1,1,1},1,0,1},
    {7,{3,3,3},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{1,2,3},1,0,0},
    {16,{3,2,2},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{2,2,2},1,1,0},
    {8,{2,2,2},{2,2,2},{0,0,0},{0,0,0},{1,1,1},{1,1,1},1,0,2},
    {17,{2,2,2},{2,2,2},{0,0,0},{0,0,0},{1,1,1},{1,1,1},1,0,2},
    {4,{2,2,2},{1,1,1},{1,1,1},{1,1,1},{1,1,1},{2,2,2},1,1,0},
    {8,{3,3,3},{3,3,3},{1,1,1},{1,0,2},{1,1,1},{1,1,1},1,0,2},
    {16,{3,3,3},{1,1,1},{1,1,1},{0,0,0},{1,1,1},{1,1,1},1,0,2},
    {24,{4,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},1,0,0},
    {24,{4,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},1,1,0},
    {40,{4,0,0},{1,0,0},{0,0,0},{0,0,0},{1,0,0},{1,0,0},1,0,0},
    {16,{9,0,0},{1,0,0},{2,0,0},{2,0,0},{1,0,0},{1,0,0},1,0,0},
    {16,{5,0,0},{2,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},1,1,0},
    {32,{5,0,0},{1,0,0},{2,0,0},{2,0,0},{1,0,0},{1,0,0},1,1,0},
    {20,{5,0,0},{1,0,0},{2,0,0},{2,0,0},{1,0,0},{1,0,0},1,1,0},
    {16,{9,0,0},{1,0,0},{2,0,0},{2,0,0},{1,0,0},{1,0,0},1,1,0},
    {7,{3,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},1,1,0},
    {16,{3,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},{2,0,0},1,0,0},
    {16,{3,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},{3,0,0},4,1,0},
    {34,{3,0,0},{2,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},2,0,0},
    {16,{3,0,0},{1,0,0},{-3,0,0},{1,0,0},{1,0,0},{1,0,0},1,0,0},
    {32,{4,0,0},{2,0,0},{1,0,0},{0,0,0},{1,0,0},{1,0,0},1,0,2},
    {7,{4,0,0},{3,0,0},{1,0,0},{2,0,0},{2,0,0},{1,0,0},1,0,2},
    {8,{4,0,0},{2,0,0},{1,0,0},{1,0,0},{1,0,0},{1,0,0},8,0,2},
    {8,{4,0,0},{1,0,0},{1,0,0},{0,0,0},{1,0,0},{1,0,0},8,0,2}};

static int conv_call(mlx_array *out,mlx_array x,mlx_array w,int n,int i) {
    const int *s_=conv_cases[i].s,*p=conv_cases[i].lo,*h=conv_cases[i].hi,*d=conv_cases[i].kd,*id=conv_cases[i].id;
    int g=conv_cases[i].groups;
    size_t c=(size_t)n;
    switch(conv_cases[i].api*4+n) {
        case 5: return mlx_conv1d(out,x,w,s_[0],p[0],d[0],g,s);
        case 6: return mlx_conv2d(out,x,w,s_[0],s_[1],p[0],p[1],d[0],d[1],g,s);
        case 7: return mlx_conv3d(out,x,w,s_[0],s_[1],s_[2],p[0],p[1],p[2],d[0],d[1],d[2],g,s);
        case 9: return mlx_conv_transpose1d(out,x,w,s_[0],p[0],d[0],h[0],g,s);
        case 10: return mlx_conv_transpose2d(out,x,w,s_[0],s_[1],p[0],p[1],d[0],d[1],h[0],h[1],g,s);
        case 11: return mlx_conv_transpose3d(out,x,w,s_[0],s_[1],s_[2],p[0],p[1],p[2],d[0],d[1],d[2],h[0],h[1],h[2],g,s);
        default: return mlx_conv_general(out,x,w,s_,c,p,c,h,c,d,c,id,c,g,conv_cases[i].flip,s);
    }
}

// param = how*1000 + case. how 1 stores input and weight with their first two axes swapped, 2 gives
// the weight dtype float32, 3 int32.
// FORM: conv seeds=2 rank=3..5 param=int
static void f_conv(const row *r) {
    int i=r->param%1000,how=r->param/1000,n=r->rank-2,wd[5];
    wd[0]=conv_cases[i].O;
    for(int k=0;k<n;k++) wd[k+1]=conv_cases[i].k[k];
    wd[n+1]=r->dims[n+1]/conv_cases[i].groups;
    mlx_array x,w;
    if(how==1) {
        int axes[5]={1,0,2,3,4},xs[5],ws[5];
        for(int k=0;k<r->rank;k++) { xs[k]=r->dims[axes[k]]; ws[k]=wd[axes[k]]; }
        note_input(r,r->dt);
        mlx_array xt=make_with(r->dt,xs,r->rank,r->seeds[0],signed_value),wt=make_with(r->dt,ws,r->rank,r->seeds[1],signed_value);
        x=mlx_array_new(),w=mlx_array_new();
        OK(mlx_transpose_axes(&x,xt,axes,(size_t)r->rank,s));
        OK(mlx_transpose_axes(&w,wt,axes,(size_t)r->rank,s));
        release(xt); release(wt);
    } else {
        x=signed_in(r,0);
        w=make_with(how==2?MLX_FLOAT32:how==3?MLX_INT32:r->dt,wd,r->rank,r->seeds[1],signed_value);
    }
    RUN(conv_call(&y,x,w,n,i));
    release(x); release(w);
}

// Shapes and arguments stock refuses, then the empty inputs and weights it accepts.
// FORM: conv_refusals seeds=1 rank=4..4 param=-
static void f_conv_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new(),w[8],xi=mlx_array_new(),e=mlx_array_new(),x5=mlx_array_new(),w5=mlx_array_new();
    static const int wd[8][4]={{4,3,3,4},{4,3,3,2},{3,3,3,2},{4,9,9,4},{4,3,3,3},{0,3,3,4},{4,0,3,4},{4,3,3,4}};
    int one[3]={1,1,1},two[2]={2,2},zero[3]={0,0,0},bad[3]={0,1,1};
    int32_t refused[22];
    int n=0;
    for(int k=0;k<8;k++) { w[k]=mlx_array_new(); OK(mlx_ones(&w[k],wd[k],4,r->dt,s)); }
    OK(mlx_ones(&xi,r->dims,4,MLX_INT32,s));
    OK(mlx_ones(&e,(int[]){1,0,6,4},4,r->dt,s));
    OK(mlx_ones(&x5,(int[]){1,4,4,4,4},5,r->dt,s));
    OK(mlx_ones(&w5,(int[]){4,1,1,1,2},5,r->dt,s));
    mlx_set_error_handler(ignore_error,NULL,NULL);
#define G(x,w,st,ns,lo,nlo,hi,nhi,kd,nkd,id,nid,g) refused[n++]=mlx_conv_general(&out,x,w,st,ns,lo,nlo,hi,nhi,kd,nkd,id,nid,g,false,s)!=0
    G(x,w[0],one,2,zero,2,zero,2,one,2,one,2,1);
    G(x,w[0],one,1,zero,1,zero,1,one,1,one,1,1);
    G(x,w[0],one,0,zero,0,zero,0,one,0,one,0,1);
    G(x,w[0],one,3,zero,2,zero,2,one,2,one,2,1);
    G(x,w[0],one,2,zero,3,zero,2,one,2,one,2,1);
    G(x,w[0],one,2,zero,2,zero,2,one,3,one,2,1);
    G(x,w[0],one,2,zero,2,zero,2,one,2,one,3,1);
    G(x,w[0],bad,2,zero,2,zero,2,one,2,one,2,1);
    G(x,w[0],one,2,zero,2,zero,2,bad,2,one,2,1);
    G(x,w[0],one,2,zero,2,zero,2,one,2,bad,2,1);
    G(x,w[1],one,2,zero,2,zero,2,one,2,one,2,1);
    G(x,w[1],one,2,zero,2,zero,2,one,2,one,2,2);
    G(x,w[2],one,2,zero,2,zero,2,one,2,one,2,2);
    G(x,w[0],one,2,zero,2,zero,2,one,2,one,2,3);
    G(x,w[3],one,2,zero,2,zero,2,one,2,one,2,1);
    G(x,w[5],one,2,zero,2,zero,2,one,2,one,2,1);
    G(x,w[6],one,2,zero,2,zero,2,one,2,one,2,1);
    G(xi,w[0],one,2,zero,2,zero,2,one,2,one,2,1);
    G(e,w[0],one,2,zero,2,zero,2,one,2,one,2,1);
    G(e,w[0],one,2,two,2,two,2,one,2,one,2,1);
    G(x5,w5,one,3,zero,3,zero,3,one,3,one,3,2);
    refused[n++]=mlx_conv_transpose3d(&out,x,w[0],1,1,1,0,0,0,1,1,1,0,0,0,1,s)!=0;
#undef G
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,n);
    for(int k=0;k<8;k++) release(w[k]);
    release(xi); release(e); release(x5); release(w5); release(out); release(x);
}
