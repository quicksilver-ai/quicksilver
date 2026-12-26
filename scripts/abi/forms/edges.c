// Parity forms for edges (included via forms.inc; metadata parsed by parity.py).

// Integer edges, both inputs in the row's dtype: element i pairs x = xs[i/10%8] with b = bs[i%10],
// written as the dtype's low bits, so a row of 80 elements holds every pair once.
static mlx_array make_edges(const row *r,bool second) {
    mlx_dtype dt=r->dt;
    int bits=dt==MLX_UINT8||dt==MLX_INT8?8:dt==MLX_UINT16||dt==MLX_INT16?16:dt==MLX_UINT32||dt==MLX_INT32?32:64;
    bool sign=dt==MLX_INT8||dt==MLX_INT16||dt==MLX_INT32||dt==MLX_INT64;
    int64_t max=(int64_t)(~0ull>>(64-bits+sign)),min=sign?-max-1:0;
    const int64_t xs[]={min,min+1,-7,-1,0,1,7,max},bs[]={0,-1,1,3,bits-1,bits,bits+1,2*bits,max,min};
    int n=r->dims[0];
    unsigned char *data=malloc((size_t)n*8);
    for(int i=0;i<n;i++){
        int64_t v=second?bs[i%10]:xs[i/10%8];
        switch(dt){
#define HOST(tag,type) case MLX_##tag: ((type*)data)[i]=(type)v; break
            HOST(UINT8,uint8_t); HOST(UINT16,uint16_t); HOST(UINT32,uint32_t); HOST(UINT64,uint64_t);
            HOST(INT8,int8_t); HOST(INT16,int16_t); HOST(INT32,int32_t); HOST(INT64,int64_t);
#undef HOST
            default: fprintf(stderr,"no edge bits for dtype %d\n",dt); exit(3);
        }
    }
    mlx_array a=mlx_array_new_data(data,r->dims,1,dt);
    free(data);
    return a;
}

// Float pairs that tell stock's remainder (fmod, then + b when r and b differ in sign) and
// floor_divide (the floor of the quotient rounded to the dtype) from other formulas. The first 24 are also inputs of
// one-operand rows. In the others the exact quotient is just below a whole number and rounds up to it in one dtype:
// 9 in float16, then 8 in bfloat16, then 4 in float32. Numpy gives one less there.
static const float fedge[][2]={
    {1e20f,3},{-1e20f,3},{-7.5f,2},{7.5f,-2},{-7.5f,-2},{7.5f,2},{-6,3},{6,-3},{-0.f,2},{0.f,-2},
    {1e30f,1e-30f},{-1e-30f,1e30f},{2,INFINITY},{-2,INFINITY},{5,0},{INFINITY,2},{60000,1e-4f},
    {65504,3},{5.3f,.1f},{-5.5f,2},{255,.9921875f},{1501,1.0009765625f},{1,3},{-1,3},
    {90.5f,15.0859375f},{67.0625f,3.048828125f},{54.4375f,1.9443359375f},{81.625f,9.0703125f},{69.8125f,1.369140625f},
    {81.3125f,27.109375f},{64.25f,10.7109375f},{98.625f,2.666015625f},{64.25f,1.78515625f},
    {89.5f,14.9375f},{73,1.4921875f},{61.75f,12.375f},{24.875f,8.3125f},{83.5f,6.96875f},{97.5f,1.84375f},{92.5f,15.4375f},
    {47.25f,3.640625f},
    {876.9417724609375f,10.19699764251709f},{1963.245361328125f,37.04236602783203f},
    {2171.3916015625f,35.59658432006836f},{3426.357421875f,92.60425567626953f}};

// After the listed pairs: numbers from 1 to 100 with fractions, the same in every run.
static float fedge_value(int i,int k) {
    int listed=(int)(sizeof fedge/sizeof fedge[0]);
    if(i<listed) return fedge[i][k];
    uint32_t h=(uint32_t)(2*i+k)*2654435761u;
    h^=h>>15; h*=2246822519u; h^=h>>13;
    return 1+99*(float)(h>>8)/16777216.f;
}

static mlx_array make_fedges(const row *r,int k) {
    int n=r->dims[0];
    unsigned char *data=malloc((size_t)n*4);
    for(int i=0;i<n;i++){
        float v=fedge_value(i,k);
        switch(r->dt){
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: fprintf(stderr,"no float edges for dtype %d\n",r->dt); exit(3);
        }
    }
    mlx_array a=mlx_array_new_data(data,r->dims,1,r->dt);
    free(data);
    return a;
}

// FORM: edges_floor_divide seeds=0 rank=1..1 param=-
EDGE_FORM(f_edges_floor_divide,make_edges,mlx_floor_divide(&y,x,b,s))

// FORM: edges_remainder seeds=0 rank=1..1 param=-
EDGE_FORM(f_edges_remainder,make_edges,mlx_remainder(&y,x,b,s))

// FORM: edges_power seeds=0 rank=1..1 param=-
EDGE_FORM(f_edges_power,make_edges,mlx_power(&y,x,b,s))

// FORM: edges_left_shift seeds=0 rank=1..1 param=-
EDGE_FORM(f_edges_left_shift,make_edges,mlx_left_shift(&y,x,b,s))

// FORM: edges_right_shift seeds=0 rank=1..1 param=-
EDGE_FORM(f_edges_right_shift,make_edges,mlx_right_shift(&y,x,b,s))

// FORM: fedges_floor_divide seeds=0 rank=1..1 param=-
EDGE_FORM(f_fedges_floor_divide,make_fedges,mlx_floor_divide(&y,x,b,s))

// FORM: fedges_remainder seeds=0 rank=1..1 param=-
EDGE_FORM(f_fedges_remainder,make_fedges,mlx_remainder(&y,x,b,s))

// param 0: the quotient; 1: the remainder.
// FORM: fedges_divmod seeds=0 rank=1..1 param=0..1
static void f_fedges_divmod(const row *r) {
    note_input(r,r->dt);
    mlx_array x=make_fedges(r,0),b=make_fedges(r,1);
    mlx_vector_array out=mlx_vector_array_new();
    OK(mlx_divmod(&out,x,b,s));
    OK(mlx_vector_array_get(&y,out,(size_t)r->param));
    emit(r->id,y);
    OK(mlx_vector_array_free(out));
    release(x); release(b);
}

// FORM: fedges_sin seeds=0 rank=1..1 param=-
static void f_fedges_sin(const row *r){ note_input(r,r->dt); mlx_array x=make_fedges(r,0); RUN(mlx_sin(&y,x,s)); release(x); }

// FORM: fedges_cos seeds=0 rank=1..1 param=-
static void f_fedges_cos(const row *r){ note_input(r,r->dt); mlx_array x=make_fedges(r,0); RUN(mlx_cos(&y,x,s)); release(x); }

// FORM: edges_sin seeds=0 rank=1..1 param=-
static void f_edges_sin(const row *r){ note_input(r,r->dt); mlx_array x=make_edges(r,0); RUN(mlx_sin(&y,x,s)); release(x); }

// FORM: edges_cos seeds=0 rank=1..1 param=-
static void f_edges_cos(const row *r){ note_input(r,r->dt); mlx_array x=make_edges(r,0); RUN(mlx_cos(&y,x,s)); release(x); }

static mlx_array make_order_pairs(const row *r,int which) {
    int n=r->dims[0];
    float *vals=malloc((size_t)n*sizeof(float));
    for(int i=0;i<n;i++) vals[i]=which==0?order_val_at(i/9):order_val_at(i%9);
    mlx_array a=make_float_bits(r->dt,r->dims,1,vals,(size_t)n);
    free(vals);
    return a;
}

// FORM: order_maximum seeds=0 rank=1..1 param=-
static void f_order_maximum(const row *r){ note_input(r,r->dt); mlx_array x=make_order_pairs(r,0),b=make_order_pairs(r,1); RUN(mlx_maximum(&y,x,b,s)); release(x); release(b); }

// FORM: order_minimum seeds=0 rank=1..1 param=-
static void f_order_minimum(const row *r){ note_input(r,r->dt); mlx_array x=make_order_pairs(r,0),b=make_order_pairs(r,1); RUN(mlx_minimum(&y,x,b,s)); release(x); release(b); }

// FORM: order_clip seeds=0 rank=1..1 param=-
static void f_order_clip(const row *r) {
    note_input(r,r->dt);
    const float qnan=order_val_at(6),nnan=order_val_at(7),pnan=order_val_at(8);
    const float xs[15]={qnan,nnan,pnan,0.f,0.f,0.f,-0.f,0.f,-0.f,0.f,-INFINITY,INFINITY,-2.f,2.f,-0.f};
    const float los[15]={-1.f,-1.f,-1.f,nnan,pnan,-1.f,0.f,-0.f,-1.f,-1.f,-1.f,-1.f,-1.f,-1.f,-0.f};
    const float his[15]={1.f,1.f,1.f,1.f,1.f,nnan,1.f,1.f,0.f,-0.f,1.f,1.f,1.f,1.f,0.f};
    int n=r->dims[0];
    float *xv=malloc((size_t)n*sizeof(float)),*lv=malloc((size_t)n*sizeof(float)),*hv=malloc((size_t)n*sizeof(float));
    for(int i=0;i<n;i++){ xv[i]=xs[i%15]; lv[i]=los[i%15]; hv[i]=his[i%15]; }
    mlx_array x=make_float_bits(r->dt,r->dims,1,xv,(size_t)n);
    mlx_array lo=make_float_bits(r->dt,r->dims,1,lv,(size_t)n);
    mlx_array hi=make_float_bits(r->dt,r->dims,1,hv,(size_t)n);
    RUN(mlx_clip(&y,x,lo,hi,s));
    release(x); release(lo); release(hi);
    free(xv); free(lv); free(hv);
}

// FORM: order_reduce_minmax seeds=0 rank=2..2 param=0,1
static void f_order_reduce_minmax(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    float *vals=malloc((size_t)rows*(size_t)cols*sizeof(float));
    for(int row_i=0;row_i<rows;row_i++){
        float fill=(row_i==4)?1.f:(row_i==5)?0.f:(row_i==6)?INFINITY:-1.f;
        for(int c=0;c<cols;c++) vals[row_i*cols+c]=fill;
    }
    if(rows>=8 && cols>=4){
        vals[0*cols+0]=1.f; vals[0*cols+2]=NAN; vals[0*cols+cols-1]=2.f;
        vals[1*cols+0]=-0.f; vals[1*cols+1]=0.f;
        vals[2*cols+0]=0.f; vals[2*cols+1]=-0.f;
        vals[3*cols+1]=-0.f; vals[3*cols+2]=0.f;
        vals[4*cols+1]=-0.f; vals[4*cols+2]=0.f;
        vals[5*cols+0]=-INFINITY; vals[5*cols+cols-1]=INFINITY;
        vals[6*cols+0]=-INFINITY; vals[6*cols+cols-1]=-NAN;
        int b=cols>=64?31:(cols/2-1);
        vals[7*cols+b]=-0.f; vals[7*cols+b+1]=0.f;
    }
    mlx_array x=make_float_bits(r->dt,r->dims,2,vals,(size_t)rows*(size_t)cols);
    free(vals);
    if(r->param==0) RUN(mlx_max_axis(&y,x,1,false,s));
    else RUN(mlx_min_axis(&y,x,1,false,s));
    release(x);
}

// FORM: order_cummax seeds=0 rank=2..2 param=0..3
static void f_order_cummax(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    float *vals=malloc((size_t)rows*(size_t)cols*sizeof(float));
    if(cols>=260){
        for(int c=0;c<cols;c++){
            vals[0*cols+c]=c<256?0.f:-0.f;
            if(rows>1) vals[1*cols+c]=c<256?-0.f:0.f;
            if(rows>2) vals[2*cols+c]=c<255?-1.f:(c==255?NAN:2.f);
            if(rows>3) vals[3*cols+c]=c<100?-INFINITY:(c<200?-0.f:(c<256?0.f:INFINITY));
        }
    } else {
        static const float small_rows[4][8]={
            {1.f,NAN,2.f,-INFINITY,-1.f,0.f,-0.f,INFINITY},
            {0.f,-0.f,-0.f,-1.f,0.f,-0.f,0.f,-1.f},
            {-2.f,-0.f,0.f,1.5f,1.5f,-0.f,2.f,-2.f},
            {-INFINITY,-0.f,0.f,INFINITY,-NAN,-1.f,2.f,0.f},
        };
        for(int row_i=0;row_i<rows;row_i++)
            for(int c=0;c<cols;c++) vals[row_i*cols+c]=small_rows[row_i%4][c%8];
    }
    mlx_array x=make_float_bits(r->dt,r->dims,2,vals,(size_t)rows*(size_t)cols);
    free(vals);
    bool rev=(r->param&2)!=0,incl=(r->param&1)==0;
    RUN(mlx_cummax_axis(&y,x,1,rev,incl,s));
    release(x);
}

// #1328 bf16 edge inputs: +0, -0, +min_subnormal, -min_subnormal, +max_subnormal,
// +0.5, -0.5, +1.5, -1.5, +100.0, -100.0, +inf, -inf, +qNaN, -qNaN, +payload qNaN (0x7fc5).
static const uint16_t bf16_edge16[16]={
    0x0000u,0x8000u,0x0001u,0x8001u,0x007fu,0x3f00u,0xbf00u,0x3fc0u,
    0xbfc0u,0x42c8u,0xc2c8u,0x7f80u,0xff80u,0x7fc0u,0xffc0u,0x7fc5u};

static float bf16_edge_f32(uint16_t bits) {
    uint32_t u=(uint32_t)bits<<16;
    float f;
    memcpy(&f,&u,4);
    return f;
}

// FORM: bf16_edge_fill seeds=0 rank=1..1 param=0..4
static void f_bf16_edge_fill(const row *r) {
    static const uint16_t vals[5]={0x3fc0u,0x8000u,0x0000u,0x7fc0u,0xffc0u};
    note_input(r,r->dt);
    mlx_array v=mlx_array_new_float(bf16_edge_f32(vals[r->param]));
    RUN(mlx_full(&y,r->dims,r->rank,v,r->dt,s));
    release(v);
}

// FORM: bf16_edge_cast_i32 seeds=0 rank=1..1 param=-
static void f_bf16_edge_cast_i32(const row *r) {
    static const int32_t vals[20]={
        0,-1,1,255,256,257,258,259,-257,-258,65535,65536,
        16777215,16777216,2147483647,(-2147483647-1),1073741823,-1073741823,
        1077936129,-1077936129};
    note_input(r,r->dt);
    int n=r->dims[0];
    int32_t *buf=malloc((size_t)n*sizeof(int32_t));
    for(int i=0;i<n;i++) buf[i]=vals[i%20];
    mlx_array x=mlx_array_new_data(buf,r->dims,1,MLX_INT32);
    free(buf);
    RUN(mlx_astype(&y,x,MLX_BFLOAT16,s));
    release(x);
}

// FORM: bf16_edge_binary seeds=0 rank=1..1 param=0,2
static void f_bf16_edge_binary(const row *r) {
    note_input(r,r->dt);
    int n=r->dims[0];
    uint16_t *ab=malloc((size_t)n*sizeof(uint16_t)),*bb=malloc((size_t)n*sizeof(uint16_t));
    for(int i=0;i<n;i++){
        if(n<16){ ab[i]=bf16_edge16[(i*3+1)%16]; bb[i]=bf16_edge16[(i*5+2)%16]; }
        else { ab[i]=bf16_edge16[(i/16)%16]; bb[i]=bf16_edge16[i%16]; }
    }
    mlx_array a=mlx_array_new_data(ab,r->dims,1,MLX_BFLOAT16);
    mlx_array b=mlx_array_new_data(bb,r->dims,1,MLX_BFLOAT16);
    free(ab); free(bb);
    if(r->param==0) RUN(mlx_add(&y,a,b,s));
    else RUN(mlx_multiply(&y,a,b,s));
    release(a); release(b);
}

// FORM: bf16_edge_reduce seeds=0 rank=2..2 param=2,3
static void f_bf16_edge_reduce(const row *r) {
    note_input(r,r->dt);
    size_t outer=(size_t)r->dims[0],R=(size_t)r->dims[1];
    uint16_t *buf=malloc(outer*R*sizeof(uint16_t));
    for(size_t o=0;o<outer;o++){
        for(size_t k=0;k<R;k++){
            size_t slot=o%8;
            uint16_t v;
            switch(slot){
                case 0: v=bf16_edge16[(k%6)+5]; break; // ordinary finite (+0.5..-100)
                case 1: v=(k&1)?0x0001u:0x007fu; break; // positive subnormals
                case 2: v=(k&1)?0x8001u:0x0001u; break; // signed subnormals
                case 3: v=0x8000u; break; // all -0.0
                case 4: v=(k==R/2)?0x0000u:0x8000u; break; // -0.0 + +0.0
                case 5: v=(k==R/3)?0x7fc5u:0x3fc0u; break; // +payload qNaN 0x7fc5
                case 6: v=(k==R/2)?0xffc0u:0xbfc0u; break; // -qNaN 0xffc0
                default: v=(k==0)?0xff80u:((k==R-1)?0x7f80u:bf16_edge16[(k%4)+5]); break; // +-inf + finite
            }
            buf[o*R+k]=v;
        }
    }
    mlx_array x=mlx_array_new_data(buf,r->dims,2,MLX_BFLOAT16);
    free(buf);
    if(r->param==2) RUN(mlx_max_axis(&y,x,1,false,s));
    else RUN(mlx_min_axis(&y,x,1,false,s));
    release(x);
}

static mlx_array make_order_argmax_in(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    unsigned char *data=malloc((size_t)rows*(size_t)cols*4+1);
    const uint32_t f32_neg1=0xbf800000u,f32_pos1=0x3f800000u,f32_pos2=0x40000000u;
    const uint32_t f32_pinf=0x7f800000u,f32_ninf=0xff800000u,f32_qnan=0x7fc00000u,f32_nnan=0xffc00000u;
    const uint32_t f32_pos0=0x00000000u,f32_neg0=0x80000000u,f32_psub=0x00000001u,f32_nsub=0x80000001u;
    const uint16_t bf16_neg1=0xbf80u,bf16_pos1=0x3f80u,bf16_pos2=0x4000u;
    const uint16_t bf16_pinf=0x7f80u,bf16_ninf=0xff80u,bf16_qnan=0x7fc0u,bf16_nnan=0xffc0u;
    const uint16_t bf16_pos0=0x0000u,bf16_neg0=0x8000u,bf16_psub=0x0001u,bf16_nsub=0x8001u;
    const uint16_t f16_neg1=0xbc00u,f16_pos1=0x3c00u,f16_pos2=0x4000u;
    const uint16_t f16_pinf=0x7c00u,f16_ninf=0xfc00u,f16_qnan=0x7e00u,f16_nnan=0xfe00u;
    const uint16_t f16_pos0=0x0000u,f16_neg0=0x8000u,f16_psub=0x0001u,f16_nsub=0x8001u;
    for(int row_i=0;row_i<rows;row_i++){
        for(int c=0;c<cols;c++){
            size_t idx=(size_t)row_i*(size_t)cols+(size_t)c;
            if(r->dt==MLX_FLOAT32){
                uint32_t v=f32_neg1;
                if(rows>=9 && cols>=4){
                    if(row_i==0){ if(c==0) v=f32_pos1; else if(c==1) v=f32_qnan; else if(c==2) v=f32_pos2; }
                    else if(row_i==1){ if(c==0) v=f32_pinf; else if(c==1) v=f32_nnan; else if(c==2) v=f32_ninf; }
                    else if(row_i==2){ if(c==0) v=f32_pos2; else if(c==(cols>=300?257:3)) v=f32_qnan; else if(c==(cols>=300?3:1)) v=f32_nnan; }
                    else if(row_i==3){ if(c==0) v=f32_pinf; else if(c==cols-1) v=f32_qnan; }
                    else if(row_i==4){ if(c==0) v=f32_pos0; else if(c==1) v=f32_neg0; }
                    else if(row_i==5){ if(c==0) v=f32_neg0; else if(c==1) v=f32_pos0; }
                    else if(row_i==6){ if(c==0) v=f32_pos0; else if(c==1) v=f32_psub; }
                    else if(row_i==7){ if(c==0) v=f32_psub; else if(c==1) v=f32_pos0; }
                    else if(row_i==8){ if(c==0) v=f32_nsub; else if(c==1) v=f32_neg0; }
                }
                memcpy(data+4*idx,&v,4);
            } else if(r->dt==MLX_BFLOAT16){
                uint16_t v=bf16_neg1;
                if(rows>=9 && cols>=4){
                    if(row_i==0){ if(c==0) v=bf16_pos1; else if(c==1) v=bf16_qnan; else if(c==2) v=bf16_pos2; }
                    else if(row_i==1){ if(c==0) v=bf16_pinf; else if(c==1) v=bf16_nnan; else if(c==2) v=bf16_ninf; }
                    else if(row_i==2){ if(c==0) v=bf16_pos2; else if(c==(cols>=300?257:3)) v=bf16_qnan; else if(c==(cols>=300?3:1)) v=bf16_nnan; }
                    else if(row_i==3){ if(c==0) v=bf16_pinf; else if(c==cols-1) v=bf16_qnan; }
                    else if(row_i==4){ if(c==0) v=bf16_pos0; else if(c==1) v=bf16_neg0; }
                    else if(row_i==5){ if(c==0) v=bf16_neg0; else if(c==1) v=bf16_pos0; }
                    else if(row_i==6){ if(c==0) v=bf16_pos0; else if(c==1) v=bf16_psub; }
                    else if(row_i==7){ if(c==0) v=bf16_psub; else if(c==1) v=bf16_pos0; }
                    else if(row_i==8){ if(c==0) v=bf16_nsub; else if(c==1) v=bf16_neg0; }
                }
                memcpy(data+2*idx,&v,2);
            } else {
                uint16_t v=f16_neg1;
                if(rows>=9 && cols>=4){
                    if(row_i==0){ if(c==0) v=f16_pos1; else if(c==1) v=f16_qnan; else if(c==2) v=f16_pos2; }
                    else if(row_i==1){ if(c==0) v=f16_pinf; else if(c==1) v=f16_nnan; else if(c==2) v=f16_ninf; }
                    else if(row_i==2){ if(c==0) v=f16_pos2; else if(c==(cols>=300?257:3)) v=f16_qnan; else if(c==(cols>=300?3:1)) v=f16_nnan; }
                    else if(row_i==3){ if(c==0) v=f16_pinf; else if(c==cols-1) v=f16_qnan; }
                    else if(row_i==4){ if(c==0) v=f16_pos0; else if(c==1) v=f16_neg0; }
                    else if(row_i==5){ if(c==0) v=f16_neg0; else if(c==1) v=f16_pos0; }
                    else if(row_i==6){ if(c==0) v=f16_pos0; else if(c==1) v=f16_psub; }
                    else if(row_i==7){ if(c==0) v=f16_psub; else if(c==1) v=f16_pos0; }
                    else if(row_i==8){ if(c==0) v=f16_nsub; else if(c==1) v=f16_neg0; }
                }
                memcpy(data+2*idx,&v,2);
            }
        }
    }
    mlx_array x=mlx_array_new_data(data,r->dims,2,r->dt);
    free(data);
    return x;
}

// FORM: order_argmax seeds=0 rank=2..2 param=-
static void f_order_argmax(const row *r) {
    mlx_array x=make_order_argmax_in(r);
    RUN(mlx_argmax_axis(&y,x,1,false,s));
    release(x);
}

static mlx_array make_order_sort_in(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    unsigned char *data=malloc((size_t)rows*(size_t)cols*4+1);
    const uint32_t f32_p[4][8]={
        {0x00000000u,0x80000000u,0x00000001u,0x80000001u,0xbf800000u,0x7f800000u,0x7fc00000u,0xff800000u},
        {0x80000000u,0x00000000u,0x7fc00000u,0xffc00000u,0x00000000u,0x80000000u,0x40000000u,0xbf800000u},
        {0x7fc00000u,0x00000000u,0x80000000u,0x7f800000u,0xff800000u,0x00000000u,0x80000000u,0x3f800000u},
        {0x00000001u,0x80000001u,0x00000000u,0x80000000u,0x3f800000u,0xbf800000u,0x7f800000u,0xff800000u},
    };
    const uint16_t bf16_p_sub[4][8]={
        {0x0000u,0x8000u,0x0001u,0x8001u,0xbf80u,0x7f80u,0x7fc0u,0xff80u},
        {0x8000u,0x0000u,0x7fc0u,0xffc0u,0x0000u,0x8000u,0x4000u,0xbf80u},
        {0x7fc0u,0x0000u,0x8000u,0x7f80u,0xff80u,0x0000u,0x8000u,0x3f80u},
        {0x0001u,0x8001u,0x0000u,0x8000u,0x3f80u,0xbf80u,0x7f80u,0xff80u},
    };
    const uint16_t f16_p[4][8]={
        {0x0000u,0x8000u,0x0001u,0x8001u,0xbc00u,0x7c00u,0x7e00u,0xfc00u},
        {0x8000u,0x0000u,0x7e00u,0xfe00u,0x0000u,0x8000u,0x4000u,0xbc00u},
        {0x7e00u,0x0000u,0x8000u,0x7c00u,0xfc00u,0x0000u,0x8000u,0x3c00u},
        {0x0001u,0x8001u,0x0000u,0x8000u,0x3c00u,0xbc00u,0x7c00u,0xfc00u},
    };
    for(int row_i=0;row_i<rows;row_i++){
        for(int c=0;c<cols;c++){
            size_t idx=(size_t)row_i*(size_t)cols+(size_t)c;
            if(r->dt==MLX_FLOAT32){
                uint32_t v=(c<8)?f32_p[row_i%4][c]:0x3f800000u;
                memcpy(data+4*idx,&v,4);
            } else if(r->dt==MLX_BFLOAT16){
                uint16_t v=(c<8)?bf16_p_sub[row_i%4][c]:0x3f80u;
                memcpy(data+2*idx,&v,2);
            } else {
                uint16_t v=(c<8)?f16_p[row_i%4][c]:0x3c00u;
                memcpy(data+2*idx,&v,2);
            }
        }
    }
    mlx_array x=mlx_array_new_data(data,r->dims,2,r->dt);
    free(data);
    return x;
}

// FORM: order_sort_op seeds=0 rank=2..2 param=0..2
static void f_order_sort_op(const row *r) {
    mlx_array x=make_order_sort_in(r);
    if(r->param==0) RUN(mlx_argsort_axis(&y,x,1,s));
    else if(r->param==1) RUN(mlx_sort_axis(&y,x,1,s));
    else RUN(mlx_topk_axis(&y,x,2,1,s));
    release(x);
}

// FORM: order_categorical_nan seeds=0 rank=2..2 param=-
static void f_order_categorical_nan(const row *r) {
    note_input(r,r->dt);
    static const float vals[12]={1.f,NAN,2.f,0.f, NAN,1.f,2.f,0.f, 1.f,2.f,NAN,0.f};
    mlx_array x=make_float_bits(r->dt,r->dims,2,vals,12),key=mlx_array_new();
    OK(mlx_random_key(&key,42));
    RUN(mlx_random_categorical(&y,x,-1,key,s));
    release(x); release(key);
}

// FORM: order_softmax seeds=0 rank=2..2 param=0..3
static void f_order_softmax(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    bool ax0=(r->param&1)!=0,precise=(r->param&2)==0;
    static const float edge6[6][4]={
        {1.f,NAN,2.f,0.f},
        {NAN,NAN,NAN,NAN},
        {1.f,INFINITY,2.f,0.f},
        {INFINITY,-INFINITY,1.f,0.f},
        {-INFINITY,-INFINITY,-INFINITY,-INFINITY},
        {1.f,-INFINITY,2.f,0.f},
    };
    float *vals=malloc((size_t)rows*(size_t)cols*sizeof(float));
    if(ax0){
        for(int rr=0;rr<rows;rr++){
            for(int c=0;c<cols;c++){
                float v;
                if(cols==1){
                    // Non-last axis with size-1 trailing dim (inner == 1, axis != ndim - 1):
                    // exercises Stock MLX's exp/sum decomposition vs .mlx_row fast::exp*(1/sum).
                    v=(rows==4)?edge6[5][rr]:((float)(rr%7)*0.25f);
                } else if(c<6){
                    if(rr<4) v=edge6[c][rr];
                    else if(c==1) v=NAN;
                    else if(c==4) v=-INFINITY;
                    else v=0.25f;
                } else {
                    v=(float)(rr%7)*0.25f;
                }
                vals[rr*cols+c]=v;
            }
        }
    } else {
        for(int rr=0;rr<rows;rr++){
            int ei=rr%6;
            for(int c=0;c<cols;c++){
                float v;
                if(cols>=5000){
                    // Exercise looped path iteration 1 (c=4500) for NaN/+inf/finite.
                    if(ei==1) v=NAN;
                    else if(ei==4) v=-INFINITY;
                    else if(ei==0) v=(c==4500)?NAN:((c<4)?(float)c*0.5f:-2.f);
                    else if(ei==2) v=(c==4500)?INFINITY:((c<4)?(float)c*0.5f:-2.f);
                    else if(ei==3) v=(c==4500)?INFINITY:((c==0)?-INFINITY:-2.f);
                    else v=(c==1)?-INFINITY:((c<4)?edge6[5][c]:-2.f);
                } else {
                    v=edge6[ei][c%4];
                }
                vals[rr*cols+c]=v;
            }
        }
    }
    mlx_array x=make_float_bits(r->dt,r->dims,2,vals,(size_t)rows*(size_t)cols);
    free(vals);
    RUN(mlx_softmax_axis(&y,x,ax0?0:1,precise,s));
    release(x);
}
