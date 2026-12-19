// One case program, compiled once per provider against its own headers. parity.py renders
// scripts/abi/parity-cases.tsv into cases.inc: one block per row, opened with a CASE line on
// stderr so every traced export is attributed to its row.
#include <mlx/c/mlx.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "trace.inc"
#define OK(call) do { if ((call)!=0) {fprintf(stderr,"%s failed\n",#call); exit(2);} } while(0)
static mlx_stream s;
static mlx_array none, y;

#include "constants.inc"
typedef struct { const char *id; mlx_dtype dt; int rank; int dims[6]; int param; } row;
static int dim(const row *r,int j) {
    if(j>=r->rank) { fprintf(stderr,"%s: D(%d) is past rank %d\n",r->id,j,r->rank); exit(5); }
    return r->dims[j];
}
#define D(j) dim(r,j)

// Inputs are host bits, so no provider op builds one. `ramp`: ((i*seed+7)%61+1)/32, in [0.03, 1.9].
static float ramp_value(int i,int seed) { return (((int64_t)i*seed+7)%61+1)/32.f; }
static uint16_t bf16_bits(float v) {
    uint32_t u;
    memcpy(&u,&v,4);
    if((u&0x7fffffff)>0x7f800000) return (uint16_t)((u>>16)|0x40); // a NaN stays a (quiet) NaN
    return (uint16_t)((u+0x7fff+((u>>16)&1))>>16); // round to nearest even
}
static uint64_t float_bits(mlx_dtype dt,float v) {
    uint32_t u32;
    uint16_t u16;
    _Float16 h=(_Float16)v;
    if(dt==MLX_BFLOAT16) return bf16_bits(v);
    if(dt==MLX_FLOAT16) { memcpy(&u16,&h,2); return u16; }
    memcpy(&u32,&v,4);
    return u32;
}
static uint64_t splitmix64(uint64_t x) {
    x+=0x9e3779b97f4a7c15ull;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull;
    return x^(x>>31);
}
// Builders: the only code that calls host_bits or an mlx_array_new_* constructor.
static bool case_open;
// Element i of table input k. `edge`: pattern (i/16^k)%16. `normal`, `wide`: splitmix64, floats in
// [-1,1] and [-50,50]. `nonzero`: `normal` with 0 and all-ones replaced by 1.
static uint64_t host_bits(mlx_dtype dt,int set,int seed,size_t i,int k) {
    if(set==SET_RAMP) {
        float v=ramp_value((int)i,seed);
        return dtype_float[dt]?float_bits(dt,v):(uint64_t)(int64_t)v;
    }
    if(set==SET_EDGE) {
        size_t e=i;
        for(int j=0;j<k;j++) e/=16;
        return edge[dt][e%16];
    }
    uint64_t r=splitmix64(((uint64_t)seed<<32)+i);
    if(dtype_float[dt]) return float_bits(dt,(float)((set==SET_WIDE?50:1)*(2*((r>>11)*0x1p-53)-1)));
    uint64_t mask=dtype_bytes[dt]==8?~0ull:(1ull<<(8*dtype_bytes[dt]))-1;
    if(dt==MLX_BOOL) mask=1;
    if(set==SET_NONZERO && ((r&mask)==0 || (r&mask)==mask)) r=1;
    return r&mask;
}
// Known vectors for the generators and the host converters.
static void host_bit_checks(void) {
    assert(splitmix64(0)==0xe220a8397b1dcdafull && splitmix64(1)==0x910a2dec89025cc1ull);
    assert(host_bits(MLX_FLOAT32,SET_NORMAL,101,5,0)==0xbd079f06);
    for(size_t i=0;i<64;i++) {
        assert(host_bits(MLX_INT8,SET_NONZERO,101,i,1)!=0 && host_bits(MLX_INT8,SET_NONZERO,101,i,1)!=0xff && host_bits(MLX_UINT64,SET_NONZERO,101,i,1)!=0);
        assert(host_bits(MLX_BOOL,SET_RAMP,29,i,0)==((i*29+7)%61>=31));
    }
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
// INPUT <pos> <role> <kind> <set> <digit> <dtype> <shape> <seed>. The array is read before any
// printing, because its traced accessors print lines too.
static char last_input[200];
static void note(int pos,const char *role,const char *kind,int set,int digit,int seed,mlx_array a,bool dtype) {
    const char *name=dtype?dtype_names[mlx_array_dtype(a)]:"-";
    char shape[96]="scalar",number[16];
    size_t rank=mlx_array_ndim(a);
    for(size_t i=0;i<rank;i++) {
        snprintf(number,sizeof number,"%d",mlx_array_dim(a,(int)i));
        if(!i) shape[0]=0; else strcat(shape,"x");
        strcat(shape,number);
    }
    char digits[16]="-",seeds[16]="-";
    if(digit>=0) snprintf(digits,sizeof digits,"%d",digit);
    if(seed>=0) snprintf(seeds,sizeof seeds,"%d",seed);
    snprintf(last_input,sizeof last_input,"%d %s %s %s %s %s %s %s",pos,role,kind,set<0?"-":set_names[set],
             digits,name,shape,seeds);
    fprintf(stderr,"INPUT %s\n",last_input);
}
static mlx_array table_op(int pos,const char *role,mlx_dtype dt,int rank,const int *dims,int set,int seed,int digit) {
    if(dt==MLX_FLOAT64 || dt==MLX_COMPLEX64) { fprintf(stderr,"no host bits for dtype %d\n",dt); exit(3); }
    size_t n=1,size=dtype_bytes[dt];
    for(int i=0;i<rank;i++) n*=dims[i];
    unsigned char *data=malloc(n*size);
    for(size_t i=0;i<n;i++) {
        uint64_t bits=host_bits(dt,set,seed,i,digit);
        memcpy(data+i*size,&bits,size); // little-endian: the low bytes are the value
    }
    mlx_array x=mlx_array_new_data(data,dims,rank,dt);
    free(data);
    note(pos,role,"table",set,digit,seed,x,true);
    return x;
}
static mlx_array key_op(int pos,const char *role,int seed) {
    mlx_array key=mlx_array_new();
    OK(mlx_random_key(&key,seed));
    note(pos,role,"key",-1,-1,seed,key,false);
    return key;
}
static void seed_op(int pos,int seed) {
    OK(mlx_random_seed(seed));
    fprintf(stderr,"INPUT %d - global - - - - %d\n",pos,seed);
}
static mlx_array const_op(int pos,const char *role,mlx_array a) {
    note(pos,role,"const",-1,-1,-1,a,true);
    return a;
}
static void release(mlx_array a) { OK(mlx_array_free(a)); }

static const unsigned char *array_bytes(mlx_array a) {
    const unsigned char *raw=NULL;
#define DATA(dt,suffix) case MLX_##dt: raw=(const unsigned char*)mlx_array_data_##suffix(a); break
    switch(mlx_array_dtype(a)){
        DATA(FLOAT32,float32); DATA(FLOAT16,float16); DATA(BFLOAT16,bfloat16);
        DATA(INT8,int8); DATA(INT16,int16); DATA(INT32,int32); DATA(INT64,int64);
        DATA(UINT8,uint8); DATA(UINT16,uint16); DATA(UINT32,uint32); DATA(UINT64,uint64);
        DATA(BOOL,bool);
        default: exit(3);
    }
    if(!raw) exit(4);
    return raw;
}
// table_op end to end: each grid entry's bytes and INPUT line against known vectors.
static void table_checks(void) {
    static const struct { mlx_dtype dt; int set,seed,digit,n; const char *bytes,*line; } grid[]={
        {MLX_FLOAT32,SET_NORMAL,101,0,2,"913c04bf99090cbe","0 check table normal 0 float32 2 101"},
        {MLX_FLOAT32,SET_WIDE,101,1,2,"a29ecec1ffcedac0","0 check table wide 1 float32 2 101"},
        {MLX_BFLOAT16,SET_RAMP,23,1,4,"803e783fd83f003f","0 check table ramp 1 bfloat16 4 23"},
        {MLX_INT8,SET_NONZERO,34,0,8,"b573d050d944c301","0 check table nonzero 0 int8 8 34"},
        {MLX_INT8,SET_NONZERO,34,1,8,"b573d050d944c301","0 check table nonzero 1 int8 8 34"},
        {MLX_INT32,SET_EDGE,101,0,4,"0000000001000000ffffffff02000000","0 check table edge 0 int32 4 101"},
        {MLX_UINT8,SET_EDGE,101,1,17,"0000000000000000000000000000000001","0 check table edge 1 uint8 17 101"},
        {MLX_BOOL,SET_RAMP,29,0,8,"0001000100000100","0 check table ramp 0 bool 8 29"},
    };
    for(size_t g=0;g<sizeof grid/sizeof grid[0];g++) {
        mlx_array a=table_op(0,"check",grid[g].dt,1,&grid[g].n,grid[g].set,grid[g].seed,grid[g].digit);
        OK(mlx_array_eval(a));
        const unsigned char *raw=array_bytes(a);
        char hex[80]={0};
        if(2*mlx_array_nbytes(a)>=sizeof hex) { fprintf(stderr,"table_op check %zu: too many bytes\n",g); exit(6); }
        for(size_t i=0;i<mlx_array_nbytes(a);i++) snprintf(hex+2*i,3,"%02x",raw[i]);
        if(strcmp(hex,grid[g].bytes) || strcmp(last_input,grid[g].line)) {
            fprintf(stderr,"table_op check %zu: built %s \"%s\", want %s \"%s\"\n",g,hex,last_input,grid[g].bytes,grid[g].line);
            exit(6);
        }
        release(a);
    }
}

static void emit(const char *name,mlx_array out){
    mlx_array dense=mlx_array_new();
    OK(mlx_contiguous(&dense,out,false,s));
    OK(mlx_array_eval(dense));
    printf("%s %d",name,mlx_array_dtype(out));
    for(int i=0;i<mlx_array_ndim(out);i++) printf(",%d",mlx_array_dim(out,i));
    const unsigned char *raw=array_bytes(dense);
    for(size_t i=0;i<mlx_array_nbytes(dense);i++) printf(" %02x",raw[i]);
    puts("");
    release(dense);
}
static void emit_ints(const char *name,const int32_t *values,int n){
    mlx_array a=mlx_array_new_data(values,(int[]){n},1,MLX_INT32);
    emit(name,a);
    release(a);
}
// A float32 vector for the checks outside cases; inside a case every operand comes from SIGNATURES.
static mlx_array host_floats(const float *values,int n) {
    if(case_open) { fprintf(stderr,"host_floats called inside a case\n"); exit(7); }
    return mlx_array_new_data(values,(int[]){n},1,MLX_FLOAT32);
}
// End of builders.
#define RUN(expr) do { OK(expr); emit(r->id,y); } while(0)
#define BEGIN(...) { const row row_={__VA_ARGS__}; case_open=true; fprintf(stderr,"CASE %s\n",row_.id); const row *r=&row_;
#define END case_open=false; }

// MLX's default handler exits; this one reports, so a failing call names itself through OK().
static void report_error(const char *msg,void *data) {
    (void)data;
    fprintf(stderr,"MLX error: %s\n",msg);
}
typedef struct { int calls,destroyed; } handler_payload;
static void count_payload(const char *msg,void *data) { (void)msg; ++((handler_payload *)data)->calls; }
static void destroy_payload(void *data) { ++((handler_payload *)data)->destroyed; }
static int dependent_identity(mlx_vector_array *out, const mlx_vector_array input, void *payload) {
    ++*(unsigned *)payload;
    return mlx_depends(out,input,input);
}

// Case bodies. Each f_<form> takes the row and its SIGNATURES operands, in order, by role name.
#define X_FORM(name,call) static void name(const row *r,mlx_array x){ RUN(call); }
#define XB_FORM(name,call) static void name(const row *r,mlx_array x,mlx_array b){ RUN(call); }
static const int axis1[]={1};
X_FORM(f_mean_axes,mlx_mean_axes(&y,x,axis1,1,true,s))
X_FORM(f_any_axes,mlx_any_axes(&y,x,axis1,1,true,s))
X_FORM(f_swapaxes,mlx_swapaxes(&y,x,0,1,s))
X_FORM(f_transpose_axes,mlx_transpose_axes(&y,x,(int[]){1,0},2,s))
X_FORM(f_expand_dims,mlx_expand_dims(&y,x,0,s))
X_FORM(f_reshape,mlx_reshape(&y,x,(int[]){D(1),D(0)},2,s))
X_FORM(f_as_strided,mlx_as_strided(&y,x,r->dims,2,(int64_t[]){D(1),1},2,0,s))
X_FORM(f_slice,mlx_slice(&y,x,(int[]){0,0},2,r->dims,2,(int[]){1,1},2,s))
X_FORM(f_repeat_axis,mlx_repeat_axis(&y,x,2,0,s))
X_FORM(f_tile,mlx_tile(&y,x,(int[]){2,1},2,s))
X_FORM(f_cummax_axis,mlx_cummax_axis(&y,x,1,false,true,s))
X_FORM(f_cumsum_axis,mlx_cumsum_axis(&y,x,1,false,true,(mlx_optional_dtype){0},s))
X_FORM(f_softmax_axes,mlx_softmax_axes(&y,x,axis1,1,true,s))
X_FORM(f_astype,mlx_astype(&y,x,(mlx_dtype)r->param,s))
X_FORM(f_layer_norm,mlx_fast_layer_norm(&y,x,none,none,1e-5f,s))
X_FORM(f_topk,mlx_topk(&y,x,1,s))
X_FORM(f_topk_axis,mlx_topk_axis(&y,x,1,1,s))
X_FORM(f_view,mlx_view(&y,x,MLX_FLOAT32,s))
X_FORM(f_argpartition_axis,mlx_argpartition_axis(&y,x,0,1,s))
XB_FORM(f_array_equal,mlx_array_equal(&y,x,b,false,s))
XB_FORM(f_slice_update,mlx_slice_update(&y,x,b,(int[]){0,0},2,r->dims,2,(int[]){1,1},2,s))

static void f_from_fp8(const row *r,mlx_array x) {
    mlx_array codes=mlx_array_new();
    OK(mlx_to_fp8(&codes,x,s));
    RUN(mlx_from_fp8(&y,codes,MLX_FLOAT32,s));
    release(codes);
}
static void f_clip(const row *r,mlx_array x,mlx_array low,mlx_array high) { RUN(mlx_clip(&y,x,low,high,s)); }
static void f_where(const row *r,mlx_array x,mlx_array b,mlx_array mask) { RUN(mlx_where(&y,mask,x,b,s)); }
static void f_take(const row *r,mlx_array x,mlx_array i) { RUN(mlx_take(&y,x,i,s)); }
static void f_take_axis(const row *r,mlx_array x,mlx_array i) { RUN(mlx_take_axis(&y,x,i,1,s)); }
static void f_take_along_axis(const row *r,mlx_array x,mlx_array i) { RUN(mlx_take_along_axis(&y,x,i,1,s)); }
static void f_broadcast_to(const row *r,mlx_array low) { RUN(mlx_broadcast_to(&y,low,r->dims,r->rank,s)); }
static void f_arange(const row *r) { RUN(mlx_arange(&y,0,D(0),1,r->dt,s)); }
static void f_full(const row *r,mlx_array low) { RUN(mlx_full(&y,r->dims,r->rank,low,r->dt,s)); }
static void f_ones(const row *r) { RUN(mlx_ones(&y,r->dims,r->rank,r->dt,s)); }
static void f_zeros(const row *r) { RUN(mlx_zeros(&y,r->dims,r->rank,r->dt,s)); }
static void f_transpose_add(const row *r,mlx_array x,mlx_array low) {
    mlx_array t=mlx_array_new();
    OK(mlx_transpose(&t,x,s));
    RUN(mlx_add(&y,t,low,s));
    release(t);
}
static void f_transpose_contiguous(const row *r,mlx_array x) {
    mlx_array t=mlx_array_new();
    OK(mlx_transpose(&t,x,s));
    RUN(mlx_contiguous(&y,t,false,s));
    release(t);
}
static void split_form(const row *r,mlx_array x,bool stack) {
    mlx_vector_array parts=mlx_vector_array_new();
    OK(mlx_split(&parts,x,2,0,s));
    if(stack) RUN(mlx_stack_axis(&y,parts,0,s));
    else RUN(mlx_concatenate_axis(&y,parts,0,s));
    OK(mlx_vector_array_free(parts));
}
static void f_split_concat(const row *r,mlx_array x) { split_form(r,x,false); }
static void f_split_stack(const row *r,mlx_array x) { split_form(r,x,true); }
static void f_pad(const row *r,mlx_array x,mlx_array low) {
    RUN(mlx_pad(&y,x,axis1,1,(int[]){1},1,(int[]){2},1,low,"constant",s));
}
static void f_put_along_axis(const row *r,mlx_array x,mlx_array updates,mlx_array idx) {
    RUN(mlx_put_along_axis(&y,x,idx,updates,1,s));
}
static void f_scatter_add_axis(const row *r,mlx_array x,mlx_array updates,mlx_array idx) {
    RUN(mlx_scatter_add_axis(&y,x,idx,updates,1,s));
}
static void f_slice_update_dynamic(const row *r,mlx_array x,mlx_array updates,mlx_array start) {
    RUN(mlx_slice_update_dynamic(&y,x,updates,start,axis1,1,s));
}

// Random forms: the output has the row's shape and dtype. The bits
// forms take the width in bytes as param.
static void f_random_bits_default(const row *r) { RUN(mlx_random_bits(&y,r->dims,r->rank,r->param,none,s)); }
static void f_random_split(const row *r,mlx_array key) {
    mlx_array left=mlx_array_new(),right=mlx_array_new();
    OK(mlx_random_split(&left,&right,key,s));
    emit(r->id,r->param?right:left);
    release(left); release(right);
}
static void f_random_bits(const row *r,mlx_array key) { RUN(mlx_random_bits(&y,r->dims,r->rank,r->param,key,s)); }
static void f_random_uniform(const row *r,mlx_array key,mlx_array low,mlx_array high) {
    RUN(mlx_random_uniform(&y,low,high,r->dims,r->rank,r->dt,key,s));
}
static void f_random_normal(const row *r,mlx_array key) { RUN(mlx_random_normal(&y,r->dims,r->rank,r->dt,0,1,key,s)); }
static void f_random_randint(const row *r,mlx_array key,mlx_array low,mlx_array high) {
    RUN(mlx_random_randint(&y,low,high,r->dims,r->rank,r->dt,key,s));
}
static void f_random_categorical(const row *r,mlx_array x,mlx_array key) {
    RUN(mlx_random_categorical(&y,x,-1,key,s));
}
static void f_random_categorical_shape(const row *r,mlx_array x,mlx_array key) {
    RUN(mlx_random_categorical_shape(&y,x,-1,(int[]){D(0)},1,key,s));
}
static void f_random_categorical_num_samples(const row *r,mlx_array x,mlx_array key) {
    RUN(mlx_random_categorical_num_samples(&y,x,-1,3,key,s));
}

static void f_gather_mm(const row *r,mlx_array a,mlx_array b,mlx_array ids) {
    RUN(mlx_gather_mm(&y,a,b,ids,ids,false,s));
}
static void f_conv1d(const row *r,mlx_array x,mlx_array w) { RUN(mlx_conv1d(&y,x,w,1,0,1,D(2),s)); }
// k is passed as both q and k.
static void f_gated_delta(const row *r,mlx_array k,mlx_array v,mlx_array gate,mlx_array beta) {
    mlx_vector_array out=mlx_vector_array_new();
    OK(mlx_fast_gated_delta_update(&out,k,k,v,gate,beta,none,none,s));
    RUN(mlx_vector_array_get(&y,out,r->param));
    OK(mlx_vector_array_free(out));
}
static void f_segmented_mm(const row *r,mlx_array x,mlx_array w,mlx_array segments) {
    mlx_array wt=mlx_array_new();
    OK(mlx_transpose(&wt,w,s));
    RUN(mlx_segmented_mm(&y,x,wt,segments,s));
    release(wt);
}
static void f_block_masked_mm(const row *r,mlx_array x,mlx_array w,mlx_array mask) {
    mlx_array wt=mlx_array_new();
    OK(mlx_transpose(&wt,w,s));
    RUN(mlx_block_masked_mm(&y,x,wt,32,mask,none,none,s));
    release(wt);
}
static const mlx_optional_int no_int={0};
static void f_qqmm(const row *r,mlx_array x,mlx_array w) {
    RUN(mlx_qqmm(&y,x,w,none,no_int,no_int,"mxfp4",none,none,s));
}
static void f_gather_qqmm(const row *r,mlx_array a,mlx_array w,mlx_array ids) {
    RUN(mlx_gather_qqmm(&y,a,w,none,ids,ids,no_int,no_int,"mxfp4",none,none,false,s));
}
static void f_gemv(const row *r,mlx_array a,mlx_array w) {
    mlx_array wt=mlx_array_new();
    OK(mlx_transpose(&wt,w,s));
    RUN(mlx_matmul(&y,a,wt,s));
    release(wt);
}
// a is passed as both c and a.
static void f_addmm(const row *r,mlx_array a,mlx_array b) { RUN(mlx_addmm(&y,a,a,b,1,1,s)); }
static void f_rms_norm(const row *r,mlx_array x,mlx_array w) { RUN(mlx_fast_rms_norm(&y,x,w,1e-5f,s)); }
static const mlx_optional_float rope_base={10000,true};
X_FORM(f_rope,mlx_fast_rope(&y,x,D(3),false,rope_base,1,13,none,s))
static void f_rope_dynamic(const row *r,mlx_array x,mlx_array offset) {
    RUN(mlx_fast_rope_dynamic(&y,x,D(3),false,rope_base,1,offset,none,s));
}
X_FORM(f_softmax_last,mlx_softmax_axis(&y,x,-1,true,s))
static void f_sdpa(const row *r,mlx_array k,mlx_array q,mlx_array v) {
#ifdef OLD_SDPA
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,.125f,"",none,none,false,s));
#else
    RUN(mlx_fast_scaled_dot_product_attention(&y,q,k,v,.125f,-1,"",none,none,false,s));
#endif
}
static const mlx_optional_int group64={64,true},bits4={4,true};
static void quantize(mlx_array w,mlx_array *packed,mlx_array *scales,mlx_array *biases) {
    mlx_vector_array parts=mlx_vector_array_new();
    OK(mlx_quantize(&parts,w,group64,bits4,"affine",none,s));
    *packed=mlx_array_new(); *scales=mlx_array_new(); *biases=mlx_array_new();
    OK(mlx_vector_array_get(packed,parts,0));
    OK(mlx_vector_array_get(scales,parts,1));
    OK(mlx_vector_array_get(biases,parts,2));
    OK(mlx_vector_array_free(parts));
}
static void f_quantize(const row *r,mlx_array w) {
    mlx_array part[3];
    quantize(w,&part[0],&part[1],&part[2]);
    emit(r->id,part[r->param]);
    for(int i=0;i<3;i++) release(part[i]);
}
static void f_qmm(const row *r,mlx_array w,mlx_array x) {
    mlx_array packed,scales,biases;
    quantize(w,&packed,&scales,&biases);
    RUN(mlx_quantized_matmul(&y,x,packed,scales,biases,true,group64,bits4,"affine",s));
    release(packed); release(scales); release(biases);
}
// The (N,K) weight split into 2 experts.
static void f_gather_qmm(const row *r,mlx_array w,mlx_array a,mlx_array ids) {
    int n=D(0)/2,k=D(1);
    mlx_array packed,scales,biases;
    mlx_array pw=mlx_array_new(),sw=mlx_array_new(),bw=mlx_array_new();
    quantize(w,&packed,&scales,&biases);
    OK(mlx_reshape(&pw,packed,(int[]){2,n,k/8},3,s));
    OK(mlx_reshape(&sw,scales,(int[]){2,n,k/64},3,s));
    OK(mlx_reshape(&bw,biases,(int[]){2,n,k/64},3,s));
    RUN(mlx_gather_qmm(&y,a,pw,sw,bw,ids,ids,true,group64,bits4,"affine",none,false,s));
    release(packed); release(scales); release(biases);
    release(pw); release(sw); release(bw);
}
static void f_dequantize(const row *r,mlx_array w) {
    mlx_array packed,scales,biases;
    quantize(w,&packed,&scales,&biases);
    RUN(mlx_dequantize(&y,packed,scales,biases,group64,bits4,"affine",none,(mlx_optional_dtype){r->dt,true},s));
    release(packed); release(scales); release(biases);
}

static void f_device(const row *r) {
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
    int index;
    bool available;
    mlx_device_type type;
    OK(mlx_device_get_index(&index,dev));
    OK(mlx_device_get_type(&type,dev));
    OK(mlx_metal_is_available(&available));
    emit_ints(r->id,(int32_t[]){index,type,available},3);
    OK(mlx_device_free(dev));
}
static void f_nax(const row *r) {
    bool nax=false;
    OK(mlx_metal_is_nax_available(&nax));
    emit_ints(r->id,(int32_t[]){nax},1);
}
// mlx_set_*_limit returns the previous limit: set L1 (returns the default), set L2 (returns L1),
// restore (returns L2). Both providers run on one device, so the defaults compare too.
static void f_limits(const row *r) {
    const size_t l1=1<<20,l2=2<<20;
    size_t cache0,cache1,cache2,mem0,mem1,mem2,wired0,wired1,wired2;
    OK(mlx_set_cache_limit(&cache0,l1)); OK(mlx_set_cache_limit(&cache1,l2)); OK(mlx_set_cache_limit(&cache2,cache0));
    OK(mlx_set_memory_limit(&mem0,l1)); OK(mlx_set_memory_limit(&mem1,l2)); OK(mlx_set_memory_limit(&mem2,mem0));
    OK(mlx_set_wired_limit(&wired0,l1)); OK(mlx_set_wired_limit(&wired1,l2)); OK(mlx_set_wired_limit(&wired2,wired0));
    emit_ints(r->id,(int32_t[]){cache1==l1,cache2==l2,mem1==l1,mem2==l2,wired1==l1,wired2==l2,
                                (int32_t)(cache0>>32),(int32_t)cache0,(int32_t)(mem0>>32),(int32_t)mem0,
                                (int32_t)(wired0>>32),(int32_t)wired0},12);
}
// Install a handler with a payload and destructor, raise an error both providers report (a bitwise
// op on floats), then put the reporting handler back, which must destroy the payload. The subject
// is the handler: the return code belongs to the refusal rows (#546).
static void f_error_handler(const row *r,mlx_array x) {
    static handler_payload payload;
    mlx_array out=mlx_array_new();
    mlx_set_error_handler(count_payload,&payload,destroy_payload);
    (void)mlx_bitwise_and(&out,x,x,s);
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,(int32_t[]){payload.calls,payload.destroyed},2);
    release(out);
}
static void f_custom_kernel(const row *r,mlx_array x) {
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    mlx_vector_string in_names=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out_names=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_check",in_names,out_names,
        "uint i=thread_position_in_grid.x; dst[i]=T(src[i]+K);","",true,false);
    mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
    OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,(int[]){2},1,MLX_FLOAT32));
    OK(mlx_fast_metal_kernel_config_add_template_arg_bool(cfg,"flag",true));
    OK(mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg,"T",MLX_FLOAT32));
    OK(mlx_fast_metal_kernel_config_add_template_arg_int(cfg,"K",3));
    OK(mlx_fast_metal_kernel_config_set_grid(cfg,2,1,1));
    OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,2,1,1));
    OK(mlx_fast_metal_kernel_config_set_init_value(cfg,0));
    OK(mlx_fast_metal_kernel_config_set_verbose(cfg,false));
    OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,s));
    RUN(mlx_vector_array_get(&y,outputs,0));
    mlx_fast_metal_kernel_config_free(cfg);mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in_names));OK(mlx_vector_string_free(out_names));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
}
static void f_compile_closure(const row *r,mlx_array x) {
    static unsigned calls;
    mlx_closure identity=mlx_closure_new_func_payload(dependent_identity,&calls,NULL);
    mlx_closure compiled={0};
    OK(mlx_compile(&compiled,identity,false));
    OK(mlx_closure_free(identity));
    mlx_vector_array inputs=mlx_vector_array_new_value(x), outputs=mlx_vector_array_new();
    OK(mlx_closure_apply(&outputs,compiled,inputs));
    assert(calls && mlx_vector_array_size(outputs)==1);
    RUN(mlx_vector_array_get(&y,outputs,0));
    assert(mlx_array_nbytes(y)==mlx_array_nbytes(x));
    assert(!memcmp(mlx_array_data_float32(y),mlx_array_data_float32(x),mlx_array_nbytes(x)));
    OK(mlx_vector_array_free(inputs));
    OK(mlx_vector_array_free(outputs));
    OK(mlx_closure_free(compiled));
}
// End of case bodies.

#include "values.h"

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
    mlx_array x=host_floats((float[]){1,2},2);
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
    mlx_array x=host_floats((float[]){1,2},2),live=mlx_array_new();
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

int main(void) {
    setbuf(stdout,NULL);
    s=mlx_default_gpu_stream_new();
    y=mlx_array_new();
    mlx_set_error_handler(report_error,NULL,NULL);
    host_bit_checks();
    table_checks();
    runtime_checks();
    memory_checks();
    #include "cases.inc"
    fprintf(stderr,"CASES END\n");
    OK(mlx_stream_free(s));
    return 0;
}
