// One case program, compiled once per provider against its own headers. parity.py renders
// scripts/abi/cases/*.tsv into cases.inc and scripts/abi/forms/*.c into forms.inc: one block
// per row, opened with a CASE line on stderr so every traced export is attributed to its row.
#include <mlx/c/mlx.h>
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "trace.inc"
#define OK(call) do { if ((call)!=0) {fprintf(stderr,"%s failed\n",#call); exit(2);} } while(0)
static mlx_stream s, cpu_s;
// Stock's Load primitive runs on the CPU only, so the loads take a CPU stream.
static mlx_stream load_s;
static mlx_array none, y;

typedef struct { const char *id; mlx_dtype dt; int rank; int dims[6]; int seeds[4]; int param; } row;

// The `ramp` input set: ((i*seed+7)%61+1)/32, written on the host as the target dtype's bits, so
// both processes get the same bytes and no provider op runs to build an input.
static float ramp_value(size_t i,int seed) { return (((int64_t)i*seed+7)%61+1)/32.f; }
// Mixed-sign values in [-2,2] in steps of 1/24; bfloat16 rounds most of them.
static float signed_value(size_t i,int seed) { return (float)(((int64_t)i*seed+13)%97-48)/24.f; }
static uint16_t bf16_bits(float v) {
    uint32_t u;
    memcpy(&u,&v,4);
    if((u&0x7fffffff)>0x7f800000) return (uint16_t)((u>>16)|0x40); // a NaN stays a (quiet) NaN
    return (uint16_t)((u+0x7fff+((u>>16)&1))>>16); // round to nearest even
}
// Known vectors for the host converters; the ramp's values are exact, so they never stress them.
static void host_bit_checks(void) {
    static const struct { uint32_t f32; uint16_t bf16,f16; } v[]={
        {0x3f800000,0x3f80,0x3c00}, {0xbf800000,0xbf80,0xbc00}, {0x80000000,0x8000,0x8000},
        {0x3f808000,0x3f80,0x3c04}, // 1+2^-8: a bfloat16 tie, to even (down)
        {0x3f818000,0x3f82,0x3c0c}, // 1+3*2^-8: a bfloat16 tie, to even (up)
        {0x00000001,0x0000,0x0000}, // the smallest float32 denormal
        {0x477ff000,0x4780,0x7c00}, // 65520: a float16 tie, to even (infinity)
        {0x7f800000,0x7f80,0x7c00}, {0x7fc00000,0x7fc0,0x7e00},
        {0x7f800001,0x7fc0,0x7e00}, // a signaling NaN with a low payload stays a NaN
    };
    for(size_t i=0;i<sizeof v/sizeof v[0];i++) {
        float f;
        uint16_t h;
        memcpy(&f,&v[i].f32,4);
        _Float16 half=(_Float16)f;
        memcpy(&h,&half,2);
        assert(bf16_bits(f)==v[i].bf16 && h==v[i].f16);
    }
}
static mlx_array make_with(mlx_dtype dt,const int *dims,int rank,int seed,float (*value)(size_t,int)) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=dims[i];
    unsigned char *data=malloc(n*8);
    for(size_t i=0;i<n;i++){
        float v=value(i,seed);
        switch(dt){
#define HOST(tag,type,expr) case MLX_##tag: ((type*)data)[i]=(expr); break
            HOST(BOOL,bool,v!=0); HOST(UINT8,uint8_t,(uint8_t)v); HOST(UINT16,uint16_t,(uint16_t)v);
            HOST(UINT32,uint32_t,(uint32_t)v); HOST(UINT64,uint64_t,(uint64_t)v);
            HOST(INT8,int8_t,(int8_t)v); HOST(INT16,int16_t,(int16_t)v); HOST(INT32,int32_t,(int32_t)v);
            HOST(INT64,int64_t,(int64_t)v); HOST(FLOAT16,_Float16,(_Float16)v); HOST(FLOAT32,float,v);
            HOST(BFLOAT16,uint16_t,bf16_bits(v));
#undef HOST
            default: fprintf(stderr,"no host bits for dtype %d\n",dt); exit(3);
        }
    }
    mlx_array x=mlx_array_new_data(data,dims,rank,dt);
    free(data);
    return x;
}
static mlx_array make(mlx_dtype dt,const int *dims,int rank,int seed) { return make_with(dt,dims,rank,seed,ramp_value); }
#define RAMP(dt,seed,...) make(dt,(int[]){__VA_ARGS__},sizeof((int[]){__VA_ARGS__})/sizeof(int),seed)
// Every table input prints an INPUT line, which parity.py checks against the dtype and shape cells.
static void note_input(const row *r,mlx_dtype dt) {
    fprintf(stderr,"INPUT %d",dt);
    for(int i=0;i<r->rank;i++) fprintf(stderr,",%d",r->dims[i]);
    fputc('\n',stderr);
}
static mlx_array in(const row *r,int k) {
    note_input(r,r->dt);
    return make(r->dt,r->dims,r->rank,r->seeds[k]);
}
// A table input of mixed-sign values instead of the ramp.
static mlx_array signed_in(const row *r,int k) {
    note_input(r,r->dt);
    return make_with(r->dt,r->dims,r->rank,r->seeds[k],signed_value);
}
static void release(mlx_array a) { OK(mlx_array_free(a)); }

// Each output is a line "<row id> <dtype>,<dims...> <byte count>" followed by its raw bytes.
static void emit(const char *name,mlx_array out){
    mlx_array dense=mlx_array_new();
    mlx_dtype odt=mlx_array_dtype(out);
    OK(mlx_contiguous(&dense,out,false,(odt==MLX_FLOAT64||odt==MLX_COMPLEX64)?cpu_s:s));
    OK(mlx_array_eval(dense));
    printf("%s %d",name,odt);
    for(int i=0;i<mlx_array_ndim(out);i++) printf(",%d",mlx_array_dim(out,i));
    const unsigned char *raw=NULL;
#define DATA(dt,suffix) case MLX_##dt: raw=(const unsigned char*)mlx_array_data_##suffix(dense); break
    switch(mlx_array_dtype(dense)){
        DATA(FLOAT64,float64); DATA(FLOAT32,float32); DATA(FLOAT16,float16); DATA(BFLOAT16,bfloat16);
        DATA(INT32,int32); DATA(UINT32,uint32); DATA(UINT16,uint16); DATA(UINT8,uint8);
        DATA(INT64,int64); DATA(UINT64,uint64); DATA(INT16,int16); DATA(INT8,int8);
        DATA(BOOL,bool);
        case MLX_COMPLEX64: raw=(const unsigned char*)mlx_array_data_uint8(dense); break;
        default: exit(3);
    }
    if(!raw) exit(4);
    size_t n=mlx_array_nbytes(dense);
    printf(" %zu\n",n);
    fwrite(raw,1,n,stdout);
    release(dense);
}
// A call one provider refuses ends its row with the output "error", which matches nothing, and the
// run goes on to the next row.
static void refuse(const char *id,const char *call) {
    fprintf(stderr,"%s refused\n",call);
    printf("%s error 0\n",id);
}
static void emit_ints(const char *name,const int32_t *values,int n){
    mlx_array a=mlx_array_new_data(values,(int[]){n},1,MLX_INT32);
    emit(name,a);
    release(a);
}
static void emit_meta(const char *id,mlx_array a) {
    int32_t out[10];
    int nd=(int)mlx_array_ndim(a);
    out[0]=(int32_t)mlx_array_dtype(a);
    out[1]=nd;
    for(int i=0;i<nd && i<8;i++) out[2+i]=mlx_array_dim(a,i);
    emit_ints(id,out,2+(nd<8?nd:8));
}
#define RUN(expr) do { if ((expr)!=0) refuse(r->id,#expr); else emit(r->id,y); } while(0)
#define RUN_EMPTY(expr) do { if ((expr)!=0) refuse(r->id,#expr); else emit_meta(r->id,y); } while(0)
// For a row that expects a refusal: the output is whether the call was refused (1) or not (0), so
// the row passes when both providers refuse. The rc values differ by provider (#546).
#define REFUSAL(expr) emit_ints(r->id,(int32_t[]){(expr)!=0},1)
#define BEGIN(...) { const row row_={__VA_ARGS__}; fprintf(stderr,"CASE %s\n",row_.id); const row *r=&row_;
#define END }

// MLX's default handler exits; this one reports, so a failing call names itself through OK().
static void report_error(const char *msg,void *data) {
    (void)data;
    fprintf(stderr,"MLX error: %s\n",msg);
}

// Forms whose only ramp input is x (seeds[0]) or x and b (seeds[0], seeds[1]).
#define X_FORM(name,call) static void name(const row *r){ mlx_array x=in(r,0); RUN(call); release(x); }
#define XB_FORM(name,call) static void name(const row *r){ mlx_array x=in(r,0),b=in(r,1); RUN(call); release(x); release(b); }

// Shared helpers used across multiple scripts/abi/forms/*.c files.
static void ignore_error(const char *msg,void *data) { (void)msg; (void)data; }
static const int axis1[]={1};
// A bool table input: x > b on the host values of the row's two float ramps.
static mlx_array host_mask(const row *r) {
    note_input(r,MLX_BOOL);
    int n=r->dims[0]*r->dims[1];
    bool *mask=malloc(n);
    for(int i=0;i<n;i++) mask[i]=ramp_value(i,r->seeds[0])>ramp_value(i,r->seeds[1]);
    mlx_array m=mlx_array_new_data(mask,r->dims,r->rank,MLX_BOOL);
    free(mask);
    return m;
}
// 1 to 97, not in order: exact in every numeric dtype and never 0.
static float divisor_value(size_t i,int seed) { return (float)((i*(size_t)seed+11)%97+1); }
// Any bit pattern of any dtype (bool: 0 or 1): an op that only moves elements must keep them all.
// With raw_ramp, the ramp instead: values an arithmetic op can take.
static bool raw_ramp;
static mlx_array make_raw(mlx_dtype dt,const int *dims,int rank,int seed) {
    if(raw_ramp) return make_with(dt,dims,rank,seed,divisor_value);
    size_t n=1,w=mlx_dtype_size(dt);
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    unsigned char *data=malloc(n*w+1);
    uint64_t h=(uint64_t)(uint32_t)seed*0x9e3779b97f4a7c15ull+1;
    for(size_t i=0;i<n*w;i++) {
        h^=h<<13; h^=h>>7; h^=h<<17;
        data[i]=dt==MLX_BOOL ? (h>>11)&1 : (unsigned char)(h>>11);
    }
    mlx_array a=mlx_array_new_data(data,dims,rank,dt);
    free(data);
    return a;
}
// base[..., ::-1] as a view with stride -1; quicksilver's mlx_slice copies for a negative step.
static int reverse_last(mlx_array *v,mlx_array base,const int *dims,int rank) {
    int64_t st[6],step=1;
    for(int i=rank-1;i>=0;i--) { st[i]=step; step*=dims[i]; }
    st[rank-1]=-1;
    return mlx_as_strided(v,base,dims,(size_t)rank,st,(size_t)rank,(size_t)dims[rank-1]-1,s);
}
// The operand layouts stock's elementwise kernels are chosen by, each giving a view of shape dims.
enum operand_layout { DENSE, SCALAR, TRANSPOSED, REVERSED, STEP2, OFFSET1, BCAST_FIRST, BCAST_SECOND, BCAST_LAST };
static mlx_array make_operand(mlx_dtype dt,const int *dims,int rank,int seed,enum operand_layout layout) {
    int d[6],lo[6]={0},hi[6],st[6],n=rank-1;
    memcpy(d,dims,sizeof(int)*(size_t)rank);
    for(int i=0;i<rank;i++) { hi[i]=dims[i]; st[i]=1; }
    mlx_array base,v=mlx_array_new();
    switch(layout) {
        case DENSE: release(v); return make_raw(dt,dims,rank,seed);
        case SCALAR: release(v); return make_raw(dt,dims,0,seed);
        case TRANSPOSED:
            for(int i=0;i<rank;i++) d[i]=dims[n-i];
            base=make_raw(dt,d,rank,seed);
            OK(mlx_transpose(&v,base,s));
            break;
        case REVERSED:
            base=make_raw(dt,dims,rank,seed);
            OK(reverse_last(&v,base,dims,rank));
            break;
        case STEP2: case OFFSET1:
            d[n]=layout==STEP2 ? 2*dims[n] : dims[n]+1;
            base=make_raw(dt,d,rank,seed);
            lo[n]=layout==OFFSET1; hi[n]=d[n]; st[n]=layout==STEP2 ? 2 : 1;
            OK(mlx_slice(&v,base,lo,(size_t)rank,hi,(size_t)rank,st,(size_t)rank,s));
            break;
        default: // a size-1 dim, which the op broadcasts
            release(v);
            d[layout==BCAST_FIRST ? 0 : layout==BCAST_SECOND ? 1 : n]=1;
            return make_raw(dt,d,rank,seed);
    }
    release(base);
    return v;
}
static void emit_strides(const char *name,mlx_array out);
static void emit_strides(const char *name,mlx_array out){
    int32_t v[9];
    int n=(int)mlx_array_ndim(out);
    OK(mlx_array_eval(out));
    const size_t *st=mlx_array_strides(out);
    v[0]=n;
    for(int i=0;i<n && i<8;i++) v[1+i]=(int32_t)st[i];
    emit_ints(name,v,n+1);
}
// The string's bytes, as a uint8 array.
static void emit_string(const char *name,mlx_array a) {
    mlx_string text=mlx_string_new();
    OK(mlx_array_tostring(&text,a));
    const char *bytes=mlx_string_data(text);
    mlx_array out=mlx_array_new_data(bytes,(int[]){(int)strlen(bytes)},1,MLX_UINT8);
    emit(name,out);
    release(out);
    OK(mlx_string_free(text));
}
// The `hashed_int` input set for integer and bool dtypes: a 64-bit mix of (i, seed), written as the
// dtype's low bits, so sums and products wrap and signed values go negative. One element in four
// is a small value in -3..4 and one in four is in 0..63, so divisors, exponents and shift counts
// also take 0, -1, in-range and out-of-range values.
static uint64_t hashed_bits(int i,int seed) {
    uint64_t z=(uint64_t)i*0x9e3779b97f4a7c15ull+(uint64_t)seed*0xd1b54a32d192ed03ull+1;
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;
    z=(z^(z>>27))*0x94d049bb133111ebull;
    z^=z>>31;
    if((z&3)==0) return (uint64_t)((int64_t)((z>>8)&7)-3);
    if((z&3)==1) return (z>>8)&63;
    return z;
}
static mlx_array make_hashed_int(mlx_dtype dt,const int *dims,int rank,int seed) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=dims[i];
    unsigned char *data=malloc(n*8);
    for(size_t i=0;i<n;i++){
        uint64_t v=hashed_bits((int)i,seed);
        switch(dt){
#define HOST(tag,type,expr) case MLX_##tag: ((type*)data)[i]=(expr); break
            HOST(BOOL,bool,v&1); HOST(UINT8,uint8_t,(uint8_t)v); HOST(UINT16,uint16_t,(uint16_t)v);
            HOST(UINT32,uint32_t,(uint32_t)v); HOST(UINT64,uint64_t,v); HOST(INT8,int8_t,(int8_t)v);
            HOST(INT16,int16_t,(int16_t)v); HOST(INT32,int32_t,(int32_t)v); HOST(INT64,int64_t,(int64_t)v);
#undef HOST
            default: fprintf(stderr,"no hashed bits for dtype %d\n",dt); exit(3);
        }
    }
    mlx_array x=mlx_array_new_data(data,dims,rank,dt);
    free(data);
    return x;
}
// Mixed-dtype binary forms: x is hashed_int in the row's dtype and b in the param dtype, so the
// output dtype is the op's own rule and the bits are the op computed in that dtype.
#define MIXED_FORM(name,call) static void name(const row *r){ note_input(r,r->dt); \
    mlx_array x=make_hashed_int(r->dt,r->dims,r->rank,r->seeds[0]),b=make_hashed_int((mlx_dtype)r->param,r->dims,r->rank,r->seeds[1]); \
    RUN(call); release(x); release(b); }
static mlx_array in_hashed(const row *r,int k) {
    note_input(r,r->dt);
    return make_hashed_int(r->dt,r->dims,r->rank,r->seeds[k]);
}
// Equal seeds pair each special value with itself; different seeds pair it with another.
static const float specials[]={0.f,-0.f,1e-8f,-1e-8f,.5f,-.5f,1,-1,.6931472f,10,-10,87.5f,88,89,-88,-89,
                               100,-100,1e-30f,-1e-30f,INFINITY,-INFINITY,NAN,-NAN};
static mlx_array in_special(const row *r,int k) {
    note_input(r,r->dt);
    int n=r->dims[0],count=(int)(sizeof specials/sizeof specials[0]);
    unsigned char *data=malloc((size_t)n*4);
    for(int i=0;i<n;i++){
        float v=specials[(i+r->seeds[k])%count];
        switch(r->dt){
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: fprintf(stderr,"no special values for dtype %d\n",r->dt); exit(3);
        }
    }
    mlx_array a=mlx_array_new_data(data,r->dims,1,r->dt);
    free(data);
    return a;
}
// All 65,536 16-bit patterns (0x0000..0xFFFF) for exhaustive float16 / bfloat16 unary parity.
static mlx_array in_all16(const row *r,int k) {
    (void)k;
    note_input(r,r->dt);
    assert((r->dt==MLX_FLOAT16 || r->dt==MLX_BFLOAT16) && r->rank==1 && r->dims[0]==65536);
    uint16_t *data=malloc(65536*sizeof(uint16_t));
    for(uint32_t i=0;i<65536;i++) data[i]=(uint16_t)i;
    mlx_array a=mlx_array_new_data(data,r->dims,1,r->dt);
    free(data);
    return a;
}
#define EDGE_FORM(name,make,call) static void name(const row *r){ note_input(r,r->dt); \
    mlx_array x=make(r,0),b=make(r,1); RUN(call); release(x); release(b); }
// #1190 float ordering edge inputs: NaN (incl. -NaN and payload NaN), both +-0 orders, and +-inf.
static mlx_array make_float_bits(mlx_dtype dt,const int *dims,int rank,const float *vals,size_t n) {
    unsigned char *data=malloc(n*4+1);
    for(size_t i=0;i<n;i++){
        float v=vals[i];
        switch(dt){
            case MLX_FLOAT32: memcpy(data+4*i,&v,4); break;
            case MLX_FLOAT16: {
                uint32_t u; memcpy(&u,&v,4);
                uint16_t h;
                if((u&0x7fffffffu)>0x7f800000u){
                    h=(uint16_t)(((u>>16)&0x8000u)|0x7e00u|((u>>13)&0x03ffu));
                } else {
                    _Float16 hf=(_Float16)v; memcpy(&h,&hf,2);
                }
                memcpy(data+2*i,&h,2);
                break;
            }
            case MLX_BFLOAT16: { uint16_t b=bf16_bits(v); memcpy(data+2*i,&b,2); break; }
            default: fprintf(stderr,"no float order bits for dtype %d\n",dt); exit(3);
        }
    }
    mlx_array a=mlx_array_new_data(data,dims,rank,dt);
    free(data);
    return a;
}
static float order_val_at(int idx) {
    // 9 values: -inf, -1.5, -0, +0, +1.5, +inf, +qNaN, -qNaN, +payload qNaN (f16 0x7e2d, bf16 0x7fc5).
    static const uint32_t bits[9]={
        0xff800000u,0xbfc00000u,0x80000000u,0x00000000u,0x3fc00000u,
        0x7f800000u,0x7fc00000u,0xffc00000u,0x7fc5a000u};
    float f;
    memcpy(&f,&bits[idx%9],4);
    return f;
}
// Random forms: the output has the row's shape and dtype; seeds[0] is the key seed. The bits
// forms take the width in bytes as param.
static mlx_array key_of(int seed) {
    mlx_array key=mlx_array_new();
    OK(mlx_random_key(&key,seed));
    return key;
}
static mlx_array expert_ids(void) { return mlx_array_new_data((int32_t[]){0,1},(int[]){2},1,MLX_INT32); }
// x: (1,K) seeds[0]; w: (N,K) seeds[1], N = 32, or param for block_masked_mm.
static void matmul_form(const row *r,int which) {
    int k=r->dims[1],n=which==1?r->param:32;
    mlx_array x=in(r,0),w=RAMP(r->dt,r->seeds[1],n,k),wt=mlx_array_new();
    mlx_optional_int def={0};
    if(which<2) OK(mlx_transpose(&wt,w,s));
    if(which==0) {
        mlx_array segments=mlx_array_new_data((int32_t[]){0,k/2,k/2,k},(int[]){2,2},2,MLX_INT32);
        RUN(mlx_segmented_mm(&y,x,wt,segments,s));
        release(segments);
    } else if(which==1) {
        mlx_array mask=mlx_array_new_data((bool[]){true},(int[]){1,1},2,MLX_BOOL);
        RUN(mlx_block_masked_mm(&y,x,wt,32,mask,none,none,s));
        release(mask);
    } else RUN(mlx_qqmm(&y,x,w,none,def,def,"mxfp4",none,none,s));
    release(x); release(w); release(wt);
}
// Fast mixed-sign bf16 host builder (handles up to 8192x4096 in a few ms without overflowing dot products).
static mlx_array make_bf16_mixed(const int *dims,int rank,int seed) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    uint16_t lut[64];
    for(int j=0;j<64;j++) {
        float sign=(j&1) ? -1.f : 1.f;
        float v=sign*(float)((j*7+3)%31+1)/64.f;
        lut[j]=bf16_bits(v);
    }
    uint16_t *data=malloc(n*sizeof(uint16_t));
    uint32_t sd=(uint32_t)seed;
    for(size_t i=0;i<n;i++) data[i]=lut[(i*sd+(i>>6)+7u)&63u];
    mlx_array x=mlx_array_new_data(data,dims,rank,MLX_BFLOAT16);
    free(data);
    return x;
}
static uint32_t mix32(uint32_t x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
    return x;
}
// The `hashed` input set: each element's sign, 16 mantissa bits and a power of two in [1/8, 8]
// come from a hash of (i, seed). Groups then differ in min, max and scale, and no pattern repeats
// with the group size. Written on the host as the row dtype's bits, like the ramp.
static mlx_array make_hashed(const row *r) {
    note_input(r,r->dt);
    size_t n=1;
    for(int i=0;i<r->rank;i++) n*=(size_t)r->dims[i];
    unsigned char *data=malloc(n*4);
    uint32_t key=mix32((uint32_t)r->seeds[0]);
    for(size_t i=0;i<n;i++) {
        uint32_t h=mix32((uint32_t)i^key);
        float v=(1.f+(float)(h&0xffffu)/65536.f)*(float)(1u<<((h>>16)%7u))/8.f;
        if(h>>31) v=-v;
        switch(r->dt) {
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: fprintf(stderr,"no hashed bits for dtype %d\n",r->dt); exit(3);
        }
    }
    mlx_array x=mlx_array_new_data(data,r->dims,r->rank,r->dt);
    free(data);
    return x;
}
// make_bf16_hashed's values for any dtype (it allocates 8 bytes per element; for small operands).
static float bf16_hashed_value(size_t i,int seed) {
    uint32_t h=(uint32_t)i*2654435761u+(uint32_t)seed*40503u;
    h^=h>>15;
    h*=2246822519u;
    h^=h>>13;
    int j=(int)(h&255u);
    return (float)(j-128)/64.f+(float)(j%7)/448.f;
}
// Streams in memory for the mlx_io_* exports.
typedef struct { uint8_t data[65536]; size_t len,pos; int freed; } mem_io;
static bool mem_ok(void *d){ (void)d; return true; }
static size_t mem_tell(void *d){ return ((mem_io*)d)->pos; }
static int mem_seek(void *d,int64_t off,int whence){ mem_io *m=d; m->pos=(size_t)(off+(whence==SEEK_SET?0:whence==SEEK_CUR?(int64_t)m->pos:(int64_t)m->len)); return 0; }
static size_t mem_read_at(void *d,char *out,size_t n,size_t off){ mem_io *m=d; if(off>m->len) return 0; if(n>m->len-off) n=m->len-off; memcpy(out,m->data+off,n); return n; }
static size_t mem_read(void *d,char *out,size_t n){ mem_io *m=d; n=mem_read_at(d,out,n,m->pos); m->pos+=n; return n; }
static size_t mem_write(void *d,const char *in_,size_t n){ mem_io *m=d; if(m->pos+n>sizeof m->data) return 0; memcpy(m->data+m->pos,in_,n); m->pos+=n; if(m->pos>m->len) m->len=m->pos; return n; }
static const char *mem_label(void *d){ (void)d; return "memory"; }
static void mem_free(void *d){ ((mem_io*)d)->freed++; }
static const mlx_io_vtable mem_vtable={mem_ok,mem_ok,mem_tell,mem_seek,mem_read,mem_read_at,mem_write,mem_label,mem_free};
static void emit_bytes(const char *id,const uint8_t *p,size_t n) {
    int d=(int)n;
    mlx_array a=mlx_array_new_data(p,&d,1,MLX_UINT8);
    emit(id,a);
    release(a);
}
static mlx_array make_f64(const int *dims,int rank,int seed,bool positive_only);
// High-precision IEEE-754 double values (non-dyadic, >24 mantissa bits, mixed signs).
static mlx_array make_f64(const int *dims,int rank,int seed,bool positive_only) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    double *buf=malloc((n?n:1)*sizeof(double));
    for(size_t i=0;i<n;i++){
        uint64_t h=((uint64_t)(i+1)*0x9e3779b97f4a7c15ULL)^((uint64_t)(uint32_t)seed*0xbf58476d1ce4e5b9ULL);
        h^=h>>30; h*=0xbf58476d1ce4e5b9ULL; h^=h>>27; h*=0x94d049bb133111ebULL; h^=h>>31;
        double frac=(double)(h&0x001fffffffffffffULL)/(double)(1ULL<<53);
        double mag=0.125+3.75*frac+(1.0/3.0)*((double)((i+seed)%7)/7.0);
        buf[i]=(!positive_only && ((h>>53)&1))?-mag:mag;
    }
    mlx_array a=mlx_array_new_data(buf,dims,rank,MLX_FLOAT64);
    free(buf);
    return a;
}
static int call_slice_update_op(int op,mlx_array *out,mlx_array src,mlx_array upd,
                                const int *st,size_t stn,const int *sp,size_t spn,
                                const int *sd,size_t sdn) {
    if(op==0) return mlx_slice_update_add(out,src,upd,st,stn,sp,spn,sd,sdn,s);
    if(op==1) return mlx_slice_update_max(out,src,upd,st,stn,sp,spn,sd,sdn,s);
    if(op==2) return mlx_slice_update_min(out,src,upd,st,stn,sp,spn,sd,sdn,s);
    return mlx_slice_update_prod(out,src,upd,st,stn,sp,spn,sd,sdn,s);
}
#include "values.h"

#include "forms.inc"

// Runtime invariants on both providers: asserts only. GPU names, handles and allocation counters
// are process-specific; the compared rows are in cases.inc.
static void runtime_checks(void) {
    value_checks();
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
    int count,index;
    bool available;
    mlx_device_type type;
    mlx_device copy=mlx_device_new();
    OK(mlx_device_count(&count,MLX_GPU));assert(count>0);
    OK(mlx_device_get_index(&index,dev));assert(index==0);
    OK(mlx_device_get_type(&type,dev));assert(type==MLX_GPU);
    OK(mlx_device_is_available(&available,dev));assert(available);
    OK(mlx_metal_is_available(&available));assert(available);
    OK(mlx_device_set(&copy,dev));assert(mlx_device_equal(dev,copy));
    OK(mlx_get_default_device(&copy));OK(mlx_set_default_device(copy));
    mlx_device_info info=mlx_device_info_new();
    OK(mlx_device_info_get(&info,dev));
    const char *name=NULL;
    size_t size=0;
    OK(mlx_device_info_get_string(&name,info,"device_name"));assert(name && *name);
    fprintf(stderr,"DEVICE %s\n",name); // parity.py records each provider's device
    OK(mlx_device_info_get_size(&size,info,"max_buffer_length"));assert(size>0);
    OK(mlx_device_info_free(info));
    mlx_stream cpu=mlx_default_cpu_stream_new(),a=mlx_stream_new_device(dev),b=mlx_stream_new();
    OK(mlx_stream_set(&b,a));assert(mlx_stream_equal(a,b));
    OK(mlx_stream_get_device(&copy,b));assert(mlx_device_equal(copy,dev));
    OK(mlx_device_free(copy));OK(mlx_stream_free(cpu));OK(mlx_stream_free(a));OK(mlx_stream_free(b));
    mlx_stream current=mlx_stream_new();
    OK(mlx_get_default_stream(&current,dev));
    assert(mlx_stream_equal(current,s));
    OK(mlx_stream_free(current));
    OK(mlx_device_free(dev));
    mlx_array x=mlx_array_new_data((float[]){1,2},(int[]){2},1,MLX_FLOAT32);
    mlx_vector_array inputs=mlx_vector_array_new_value(x);
    OK(mlx_async_eval(inputs));
    OK(mlx_eval(inputs));
    OK(mlx_vector_array_free(inputs));
    OK(mlx_synchronize(s));
    OK(mlx_synchronize_default());
    release(x);
}

static void memory_checks(void) {
    size_t active,peak,cached;
    // A GPU result, so both providers hold an active allocation.
    mlx_array x=RAMP(MLX_FLOAT32,23,2,17),live=mlx_array_new();
    OK(mlx_add(&live,x,x,s));
    OK(mlx_array_eval(live));
    release(x);
    OK(mlx_get_active_memory(&active));
    OK(mlx_get_peak_memory(&peak));
    assert(active>0 && peak>=active);
    OK(mlx_reset_peak_memory());
    OK(mlx_get_peak_memory(&peak));
    assert(peak==0);
    // MLX returns a released buffer to its cache from the command buffer's completion handler, so
    // wait for the GPU first; otherwise a late free can refill the cache after clear_cache.
    OK(mlx_synchronize(s));
    OK(mlx_clear_cache());
    OK(mlx_get_cache_memory(&cached));
    assert(cached==0);
    release(live);
}

#ifdef PARITY_NATIVE_ORDER
int qs_ext_set_math_order(int math_order); // quicksilver_ext.h: the native API's process default
#endif

int main(void) {
    setbuf(stdout,NULL);
#ifdef PARITY_NATIVE_ORDER
    // The native API changes the process default before any mlx_* call; mlx_* must ignore it.
    OK(qs_ext_set_math_order(PARITY_NATIVE_ORDER));
#endif
    s=mlx_default_gpu_stream_new();
    cpu_s=mlx_default_cpu_stream_new();
    load_s=mlx_default_cpu_stream_new();
    y=mlx_array_new();
    mlx_set_error_handler(report_error,NULL,NULL);
    host_bit_checks();
    runtime_checks();
    memory_checks();
    #include "cases.inc"
    fprintf(stderr,"CASES END\n");
    OK(mlx_stream_free(load_s));
    OK(mlx_stream_free(cpu_s));
    OK(mlx_stream_free(s));
    return 0;
}
