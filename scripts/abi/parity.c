// One case program, compiled once per provider against its own headers. parity.py renders
// scripts/abi/parity-cases.tsv into cases.inc: one block per row, opened with a CASE line on
// stderr so every traced export is attributed to its row.
#include <mlx/c/mlx.h>
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "trace.inc"
#define OK(call) do { if ((call)!=0) {fprintf(stderr,"%s failed\n",#call); exit(2);} } while(0)
static mlx_stream s;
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
    OK(mlx_contiguous(&dense,out,false,s));
    OK(mlx_array_eval(dense));
    printf("%s %d",name,mlx_array_dtype(out));
    for(int i=0;i<mlx_array_ndim(out);i++) printf(",%d",mlx_array_dim(out,i));
    const unsigned char *raw=NULL;
#define DATA(dt,suffix) case MLX_##dt: raw=(const unsigned char*)mlx_array_data_##suffix(dense); break
    switch(mlx_array_dtype(dense)){
        DATA(FLOAT32,float32); DATA(FLOAT16,float16); DATA(BFLOAT16,bfloat16);
        DATA(INT32,int32); DATA(UINT32,uint32); DATA(UINT16,uint16); DATA(UINT8,uint8);
        DATA(INT64,int64); DATA(UINT64,uint64); DATA(INT16,int16); DATA(INT8,int8);
        DATA(BOOL,bool);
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
#define RUN(expr) do { if ((expr)!=0) refuse(r->id,#expr); else emit(r->id,y); } while(0)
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
static const int axis1[]={1};
X_FORM(f_mean_axes,mlx_mean_axes(&y,x,axis1,1,true,s))
X_FORM(f_swapaxes,mlx_swapaxes(&y,x,0,1,s))
X_FORM(f_transpose_axes,mlx_transpose_axes(&y,x,(int[]){1,0},2,s))
X_FORM(f_expand_dims,mlx_expand_dims(&y,x,0,s))
X_FORM(f_reshape,mlx_reshape(&y,x,(int[]){r->dims[1],r->dims[0]},2,s))
X_FORM(f_as_strided,mlx_as_strided(&y,x,r->dims,2,(int64_t[]){r->dims[1],1},2,0,s))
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

static void f_from_fp8(const row *r) {
    mlx_array x=in(r,0),codes=mlx_array_new();
    OK(mlx_to_fp8(&codes,x,s));
    RUN(mlx_from_fp8(&y,codes,MLX_FLOAT32,s));
    release(x); release(codes);
}
static void f_clip(const row *r) {
    mlx_array x=in(r,0),low=mlx_array_new_float(.25f),high=mlx_array_new_float(1.f);
    RUN(mlx_clip(&y,x,low,high,s));
    release(x); release(low); release(high);
}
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
static void f_any_axes(const row *r) {
    mlx_array mask=host_mask(r);
    RUN(mlx_any_axes(&y,mask,axis1,1,true,s));
    release(mask);
}
static void f_where(const row *r) {
    mlx_array x=in(r,0),b=in(r,1),mask=host_mask(r);
    RUN(mlx_where(&y,mask,x,b,s));
    release(mask); release(x); release(b);
}
// Index forms: x is the row dtype, the indices are an int32 ramp (seeds[1]) of the same shape.
static void take_form(const row *r,int which) {
    mlx_array x=in(r,0),i=make(MLX_INT32,r->dims,r->rank,r->seeds[1]);
    if(which==0) RUN(mlx_take(&y,x,i,s));
    else if(which==1) RUN(mlx_take_axis(&y,x,i,1,s));
    else RUN(mlx_take_along_axis(&y,x,i,1,s));
    release(x); release(i);
}
static void f_take(const row *r) { take_form(r,0); }
static void f_take_axis(const row *r) { take_form(r,1); }
static void f_take_along_axis(const row *r) { take_form(r,2); }
static void f_broadcast_to(const row *r) {
    mlx_array low=mlx_array_new_float(.25f);
    RUN(mlx_broadcast_to(&y,low,r->dims,r->rank,s));
    release(low);
}
static void f_arange(const row *r) { RUN(mlx_arange(&y,0,r->dims[0],1,r->dt,s)); }
static void f_full(const row *r) {
    mlx_array low=mlx_array_new_float(.25f);
    RUN(mlx_full(&y,r->dims,r->rank,low,r->dt,s));
    release(low);
}
static void f_ones(const row *r) { RUN(mlx_ones(&y,r->dims,r->rank,r->dt,s)); }
static void f_zeros(const row *r) { RUN(mlx_zeros(&y,r->dims,r->rank,r->dt,s)); }
static void f_transpose_add(const row *r) {
    mlx_array x=in(r,0),t=mlx_array_new(),low=mlx_array_new_float(.25f);
    OK(mlx_transpose(&t,x,s));
    RUN(mlx_add(&y,t,low,s));
    release(x); release(t); release(low);
}
static void f_transpose_contiguous(const row *r) {
    mlx_array x=in(r,0),t=mlx_array_new();
    OK(mlx_transpose(&t,x,s));
    RUN(mlx_contiguous(&y,t,false,s));
    release(x); release(t);
}
static void split_form(const row *r,bool stack) {
    mlx_array x=in(r,0);
    mlx_vector_array parts=mlx_vector_array_new();
    OK(mlx_split(&parts,x,2,0,s));
    if(stack) RUN(mlx_stack_axis(&y,parts,0,s));
    else RUN(mlx_concatenate_axis(&y,parts,0,s));
    OK(mlx_vector_array_free(parts));
    release(x);
}
static void f_split_concat(const row *r) { split_form(r,false); }
// x in the row's dtype and b in the param dtype: the output dtype is promote_types of the two.
static void f_concat_mixed(const row *r) {
    mlx_array parts_data[2]={in(r,0),make((mlx_dtype)r->param,r->dims,r->rank,r->seeds[1])};
    mlx_vector_array parts=mlx_vector_array_new_data(parts_data,2);
    RUN(mlx_concatenate_axis(&y,parts,0,s));
    OK(mlx_vector_array_free(parts));
    release(parts_data[0]); release(parts_data[1]);
}
static void f_split_stack(const row *r) { split_form(r,true); }
static void f_pad(const row *r) {
    mlx_array x=in(r,0),low=mlx_array_new_float(.25f);
    RUN(mlx_pad(&y,x,axis1,1,(int[]){1},1,(int[]){2},1,low,"constant",s));
    release(x); release(low);
}
// Unique indices per row, so scatter results don't depend on the GPU's atomic order.
static void scatter_form(const row *r,int which) {
    mlx_array x=in(r,0),updates=RAMP(r->dt,r->seeds[1],2,2);
    mlx_array idx=mlx_array_new_data((int32_t[]){0,1,1,0},(int[]){2,2},2,MLX_INT32);
    mlx_array start=mlx_array_new_data((int32_t[]){0},(int[]){1},1,MLX_INT32);
    if(which==0) RUN(mlx_put_along_axis(&y,x,idx,updates,1,s));
    else if(which==1) RUN(mlx_scatter_add_axis(&y,x,idx,updates,1,s));
    else RUN(mlx_slice_update_dynamic(&y,x,updates,start,axis1,1,s));
    release(x); release(updates); release(idx); release(start);
}
static void f_put_along_axis(const row *r) { scatter_form(r,0); }
static void f_scatter_add_axis(const row *r) { scatter_form(r,1); }
static void f_slice_update_dynamic(const row *r) { scatter_form(r,2); }

// Random forms: the output has the row's shape and dtype; seeds[0] is the key seed. The bits
// forms take the width in bytes as param.
static mlx_array key_of(int seed) {
    mlx_array key=mlx_array_new();
    OK(mlx_random_key(&key,seed));
    return key;
}
static void f_random_bits_default(const row *r) {
    OK(mlx_random_seed(r->seeds[0]));
    RUN(mlx_random_bits(&y,r->dims,r->rank,r->param,none,s));
}
static void f_random_split(const row *r) {
    mlx_array key=key_of(r->seeds[0]),left=mlx_array_new(),right=mlx_array_new();
    OK(mlx_random_split(&left,&right,key,s));
    emit(r->id,r->param?right:left);
    release(key); release(left); release(right);
}
static void f_random_bits(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_bits(&y,r->dims,r->rank,r->param,key,s));
    release(key);
}
static void f_random_uniform(const row *r) {
    mlx_array key=key_of(r->seeds[0]),low=mlx_array_new_float(.25f),high=mlx_array_new_float(1.f);
    RUN(mlx_random_uniform(&y,low,high,r->dims,r->rank,r->dt,key,s));
    release(key); release(low); release(high);
}
static void f_random_normal(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_normal(&y,r->dims,r->rank,r->dt,0,1,key,s));
    release(key);
}
static void f_random_randint(const row *r) {
    mlx_array key=key_of(r->seeds[0]),low=mlx_array_new_int(0),high=mlx_array_new_int(13);
    RUN(mlx_random_randint(&y,low,high,r->dims,r->rank,r->dt,key,s));
    release(key); release(low); release(high);
}
// Categorical forms: logits are the row's ramp (seeds[0]); seeds[1] is the key seed.
static void categorical_form(const row *r,int which) {
    mlx_array x=in(r,0),key=key_of(r->seeds[1]);
    if(which==0) RUN(mlx_random_categorical(&y,x,-1,key,s));
    else if(which==1) RUN(mlx_random_categorical_shape(&y,x,-1,(int[]){r->dims[0]},1,key,s));
    else RUN(mlx_random_categorical_num_samples(&y,x,-1,3,key,s));
    release(x); release(key);
}
static void f_random_categorical(const row *r) { categorical_form(r,0); }
static void f_random_categorical_shape(const row *r) { categorical_form(r,1); }
static void f_random_categorical_num_samples(const row *r) { categorical_form(r,2); }

static mlx_array expert_ids(void) { return mlx_array_new_data((int32_t[]){0,1},(int[]){2},1,MLX_INT32); }
// a: (E,1,K) ramp seeds[0]; b: (E,K,32) ramp seeds[1].
static void f_gather_mm(const row *r) {
    mlx_array a=in(r,0),b=RAMP(r->dt,r->seeds[1],r->dims[0],r->dims[2],32),ids=expert_ids();
    RUN(mlx_gather_mm(&y,a,b,ids,ids,false,s));
    release(a); release(b); release(ids);
}
// x: (1,L,C) ramp seeds[0]; depthwise weight (C,3,1) ramp seeds[1].
static void f_conv1d(const row *r) {
    mlx_array x=in(r,0),w=RAMP(r->dt,r->seeds[1],r->dims[2],3,1);
    RUN(mlx_conv1d(&y,x,w,1,0,1,r->dims[2],s));
    release(x); release(w);
}
// q=k: (B,H,T,64) seeds[0]; v: (B,H,T,32) seeds[1]; gate, beta: (B,H,T) seeds[2], seeds[3].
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
// x: (1,K) seeds[0]; w: (32,K) seeds[1].
static void matmul_form(const row *r,int which) {
    int k=r->dims[1];
    mlx_array x=in(r,0),w=RAMP(r->dt,r->seeds[1],32,k),wt=mlx_array_new();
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
static void f_segmented_mm(const row *r) { matmul_form(r,0); }
static void f_block_masked_mm(const row *r) { matmul_form(r,1); }
static void f_qqmm(const row *r) { matmul_form(r,2); }
// a: (E,1,K) seeds[0]; w: (E,32,K) seeds[1].
static void f_gather_qqmm(const row *r) {
    mlx_array a=in(r,0),w=RAMP(r->dt,r->seeds[1],r->dims[0],32,r->dims[2]),ids=expert_ids();
    mlx_optional_int def={0};
    RUN(mlx_gather_qqmm(&y,a,w,none,ids,ids,def,def,"mxfp4",none,none,false,s));
    release(a); release(w); release(ids);
}
// a: (1,K) seeds[0]; w: (32,K) seeds[1], used transposed.
static void f_gemv(const row *r) {
    mlx_array a=in(r,0),w=RAMP(r->dt,r->seeds[1],32,r->dims[1]),wt=mlx_array_new();
    OK(mlx_transpose(&wt,w,s));
    RUN(mlx_matmul(&y,a,wt,s));
    release(a); release(w); release(wt);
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
// a: (M,K) seeds[0]; w: (param=N,K) seeds[1], transposed -> (K,N). Covers gemv_wide and gemv (transpose_mat=false).
static void f_matmul_mlx_nt(const row *r) {
    note_input(r,r->dt);
    mlx_array a=make_bf16_mixed(r->dims,2,r->seeds[0]);
    int wdims[2]={r->param,r->dims[1]};
    mlx_array w=make_bf16_mixed(wdims,2,r->seeds[1]),wt=mlx_array_new();
    OK(mlx_transpose(&wt,w,s));
    RUN(mlx_matmul(&y,a,wt,s));
    release(a); release(w); release(wt);
}
// a: (M,K) seeds[0]; b: (K,param=N) seeds[1] contiguous. Covers dot_product (M=1,N=1) and gemv_t (transpose_mat=true).
static void f_matmul_mlx_nn(const row *r) {
    note_input(r,r->dt);
    mlx_array a=make_bf16_mixed(r->dims,2,r->seeds[0]);
    int bdims[2]={r->dims[1],r->param};
    mlx_array b=make_bf16_mixed(bdims,2,r->seeds[1]);
    RUN(mlx_matmul(&y,a,b,s));
    release(a); release(b);
}
// c=a: (1,K) seeds[0]; b: (K,K) seeds[1].
static void f_addmm(const row *r) {
    int k=r->dims[1];
    mlx_array a=in(r,0),b=RAMP(r->dt,r->seeds[1],k,k);
    RUN(mlx_addmm(&y,a,a,b,1,1,s));
    release(a); release(b);
}
// x: (B,H,T,D) seeds[0]; weight: (D) seeds[1].
static void f_rms_norm(const row *r) {
    mlx_array x=in(r,0),w=RAMP(r->dt,r->seeds[1],r->dims[3]);
    RUN(mlx_fast_rms_norm(&y,x,w,1e-5f,s));
    release(x); release(w);
}
// Non-dyadic, mixed-sign, multi-scale host values sensitive to f32 accumulation and w*(x*inv_rms) reassociation.
static float rms_sensitive_value(size_t i,int seed) {
    float sign=((i+(size_t)seed)&1u) ? -1.f : 1.f;
    float mant=1.f+(float)(((int64_t)i*seed+13)%97)/37.f;
    float scale=(float)(1u<<(((unsigned)i*3u+(unsigned)seed)%7u))/8.f;
    return sign*mant*scale;
}
// The rms_norm_mlx forms take eps = 10^-param.
static float rms_eps(const row *r) { return r->param==6 ? 1e-6f : 1e-5f; }
// x: the row (seeds[0]); weight: (last dim) of dtype wdt (seeds[1]) when weighted, else none.
static void rms_mlx(const row *r,bool weighted,mlx_dtype wdt) {
    note_input(r,r->dt);
    mlx_array x=make_with(r->dt,r->dims,r->rank,r->seeds[0],rms_sensitive_value),w=none;
    int h=r->dims[r->rank-1];
    if(weighted) w=make_with(wdt,&h,1,r->seeds[1],rms_sensitive_value);
    RUN(mlx_fast_rms_norm(&y,x,w,rms_eps(r),s));
    release(x);
    if(weighted) release(w);
}
static void f_rms_norm_mlx_w(const row *r) { rms_mlx(r,true,r->dt); }
static void f_rms_norm_mlx_nw(const row *r) { rms_mlx(r,false,r->dt); }
static void f_rms_norm_w32(const row *r) { rms_mlx(r,true,MLX_FLOAT32); }
static const mlx_optional_float rope_base={10000,true};
X_FORM(f_rope,mlx_fast_rope(&y,x,r->dims[3],false,rope_base,1,13,none,s))
static void f_rope_dynamic(const row *r) {
    mlx_array x=in(r,0),offset=mlx_array_new_int(13);
    RUN(mlx_fast_rope_dynamic(&y,x,r->dims[3],false,rope_base,1,offset,none,s));
    release(x); release(offset);
}
// Partial RoPE with dims = D - 8 (odd half_d for D = 22 -> dims = 14, half_d = 7) and non-unit scale 0.75.
// param: 0 = NeoX, 1 = traditional.
static void f_rope_partial(const row *r) {
    mlx_array x=in(r,0);
    int dims=r->dims[3]-8;
    RUN(mlx_fast_rope(&y,x,dims,r->param!=0,rope_base,0.75f,13,none,s));
    release(x);
}
// Partial dynamic RoPE: param bit 0 = traditional, bit 1 = per-batch offsets (else broadcast scalar).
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
// Non-associative bf16 rows ([1024, 2, 2, 2] repeating in block 0, 2 in extra tail) for sum/mean.
// param bit 0: 0 = sum, 1 = mean; bit 1: 0 = last axis (inner==1), 1 = axis 1 (inner>1).
static void f_reduce_mlx_bf16(const row *r) {
    note_input(r,r->dt);
    int axis=(r->param&2) ? 1 : (r->rank-1);
    size_t outer=1,inner=1,R=(size_t)r->dims[axis];
    for(int d=0;d<axis;d++) outer*=(size_t)r->dims[d];
    for(int d=axis+1;d<r->rank;d++) inner*=(size_t)r->dims[d];
    size_t n=outer*R*inner;
    uint16_t *data=malloc(n*sizeof(uint16_t));
    for(size_t o=0;o<outer;o++) {
        for(size_t k=0;k<R;k++) {
            for(size_t i=0;i<inner;i++) {
                float v;
                if(R<=32) v=(k==0) ? ((o==0) ? 1024.f : 512.f) : ((o==0) ? 2.f : 1.f);
                else if(k>=4096) v=2.f;
                else if((k&3u)==0u) v=(o==0) ? 1024.f : 512.f;
                else v=(o==0) ? 2.f : 1.f;
                data[(o*R+k)*inner+i]=bf16_bits(v);
            }
        }
    }
    mlx_array x=mlx_array_new_data(data,r->dims,r->rank,r->dt);
    free(data);
    if(r->param&1) RUN(mlx_mean_axis(&y,x,axis,false,s));
    else RUN(mlx_sum_axis(&y,x,axis,false,s));
    release(x);
}
X_FORM(f_softmax_last,mlx_softmax_axis(&y,x,-1,true,s))
// +100.0-shifted logits spanning non-integer negative deltas; chunk 1 (k>=4096) shifts up by +1.5
// so looped softmax exercises online max rescaling, fast::exp vs precise::exp, and bf16 reciprocal multiply.
// param: 0 = precise=false, 1 = precise=true.
static void f_softmax_shifted(const row *r) {
    note_input(r,r->dt);
    size_t outer=1,R=(size_t)r->dims[r->rank-1];
    for(int d=0;d<r->rank-1;d++) outer*=(size_t)r->dims[d];
    size_t n=outer*R;
    int seed=r->seeds[0];
    mlx_array x;
    if(r->dt==MLX_FLOAT32) {
        float *data=malloc(n*sizeof(float));
        for(size_t o=0;o<outer;o++) {
            for(size_t k=0;k<R;k++) {
                float delta=(float)(((int64_t)(k+o*17)*seed+5)%73)*0.11f;
                float bump=(k>=4096) ? 1.5f : 0.f;
                data[o*R+k]=100.f+bump-delta;
            }
        }
        x=mlx_array_new_data(data,r->dims,r->rank,r->dt);
        free(data);
    } else {
        uint16_t *data=malloc(n*sizeof(uint16_t));
        for(size_t o=0;o<outer;o++) {
            for(size_t k=0;k<R;k++) {
                float delta=(float)(((int64_t)(k+o*17)*seed+5)%73)*0.11f;
                float bump=(k>=4096) ? 1.5f : 0.f;
                data[o*R+k]=bf16_bits(100.f+bump-delta);
            }
        }
        x=mlx_array_new_data(data,r->dims,r->rank,r->dt);
        free(data);
    }
    RUN(mlx_softmax_axis(&y,x,-1,r->param!=0,s));
    release(x);
}
// k: (B,H,T,D) seeds[0]; q: (B,H,1,D) seeds[1]; v: like k, seeds[2].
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
// Affine 4-bit, group 64, of w: (N,K) seeds[0].
static const mlx_optional_int group64={64,true},bits4={4,true};
static void quantize(const row *r,mlx_array *packed,mlx_array *scales,mlx_array *biases) {
    mlx_array w=in(r,0);
    mlx_vector_array parts=mlx_vector_array_new();
    OK(mlx_quantize(&parts,w,group64,bits4,"affine",none,s));
    *packed=mlx_array_new(); *scales=mlx_array_new(); *biases=mlx_array_new();
    OK(mlx_vector_array_get(packed,parts,0));
    OK(mlx_vector_array_get(scales,parts,1));
    OK(mlx_vector_array_get(biases,parts,2));
    OK(mlx_vector_array_free(parts));
    release(w);
}
static void f_quantize(const row *r) {
    mlx_array part[3];
    quantize(r,&part[0],&part[1],&part[2]);
    emit(r->id,part[r->param]);
    for(int i=0;i<3;i++) release(part[i]);
}
// x: (1,K) seeds[1].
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
// make_bf16_hashed's values for any dtype (it allocates 8 bytes per element; for small operands).
static float hashed_value(size_t i,int seed) {
    uint32_t h=(uint32_t)i*2654435761u+(uint32_t)seed*40503u;
    h^=h>>15;
    h*=2246822519u;
    h^=h>>13;
    int j=(int)(h&255u);
    return (float)(j-128)/64.f+(float)(j%7)/448.f;
}
// Affine quantized_matmul at a served layout: x (M,K) is the row (seeds[1]); w (param=N,K) seeds[0]
// is quantized at the form's bits and group size, then used transposed. With bias (seeds[2]), the
// result is nn.QuantizedLinear's quantized_matmul(...) + bias.
static void qmm_affine(const row *r,int bits,int group,bool bias) {
    note_input(r,r->dt);
    int wdims[2]={r->param,r->dims[1]};
    bool bf16=r->dt==MLX_BFLOAT16;
    mlx_array x=bf16 ? make_bf16_mixed(r->dims,2,r->seeds[1]) : make_with(r->dt,r->dims,2,r->seeds[1],signed_value);
    mlx_array w=bf16 ? make_bf16_hashed(wdims,2,r->seeds[0]) : make_with(r->dt,wdims,2,r->seeds[0],hashed_value);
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
static void f_qmm_b8g64(const row *r) { qmm_affine(r,8,64,false); }
static void f_qmm_b8g128(const row *r) { qmm_affine(r,8,128,false); }
static void f_qmm_b6g64(const row *r) { qmm_affine(r,6,64,false); }
static void f_qmm_b3g128(const row *r) { qmm_affine(r,3,128,false); }
static void f_qmm_b4g64(const row *r) { qmm_affine(r,4,64,false); }
static void f_qlinear_b8g64(const row *r) { qmm_affine(r,8,64,true); }
// nn.Linear with bias (linear.py): addmm(bias, x, weight.T). x (M,K) is the row (seeds[0]); weight
// (param=N,K) seeds[1]; bias (N) seeds[2].
static void f_linear_bias(const row *r) {
    mlx_array x=signed_in(r,0),wt=mlx_array_new();
    mlx_array w=make_with(r->dt,(int[]){r->param,r->dims[1]},2,r->seeds[1],hashed_value);
    mlx_array b=make_with(r->dt,&r->param,1,r->seeds[2],signed_value);
    OK(mlx_transpose(&wt,w,s));
    RUN(mlx_addmm(&y,b,x,wt,1,1,s));
    release(x); release(w); release(wt); release(b);
}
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
static void f_dequantize_b8g64(const row *r) { dequantize_affine(r,8,64); }
static void f_dequantize_b4g32(const row *r) { dequantize_affine(r,4,32); }
static void f_dequantize_b6g64(const row *r) { dequantize_affine(r,6,64); }
// param: the output compared (0 packed, 1 scales, 2 biases).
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
static void f_gather_qmm_routes(const row *r) {
    int b=r->dims[0];
    assert(b<4*64);
    uint32_t *ids=malloc((size_t)b*sizeof(uint32_t));
    for(int i=0;i<b;i++) ids[i]=(uint32_t)((i/8)*37+(i%8)*29)%64u;
    qsort(ids,(size_t)b,sizeof(uint32_t),ascending);
    gather_qmm_sorted(r,64,ids);
    free(ids);
}
// Grouped-query attention, 8 query heads per kv head: k, v are the row (B,Hkv,Lk,D) (seeds[0],
// seeds[2]); q is (B,8*Hkv,param=Lq,D) (seeds[1]); scale D^-0.5; causal when Lq > 1, else no mask.
// The call itself; returns its rc. sinks may be none.
static int sdpa_call(mlx_array q,mlx_array k,mlx_array v,float scale,const char *mask,mlx_array sinks,bool fused) {
#ifdef OLD_SDPA
    return mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,mask,none,sinks,fused,s);
#else
    return mlx_fast_scaled_dot_product_attention(&y,q,k,v,scale,-1,mask,none,sinks,fused,s);
#endif
}
// Grouped-query inputs: k, v are the row (B,Hkv,Lk,D) (seeds[0], seeds[2]); q is
// (B,8*Hkv,param=Lq,D) (seeds[1]); sinks, when sinks_seed >= 0, are one bf16 logit per query head.
static void sdpa_gqa8(const row *r,bool fused,int sinks_seed,bool refusal) {
    const int *d=r->dims;
    mlx_array k=signed_in(r,0),v=signed_in(r,2),sinks=none;
    mlx_array q=make_with(r->dt,(int[]){d[0],8*d[1],r->param,d[3]},4,r->seeds[1],signed_value);
    if(sinks_seed>=0) sinks=make_with(r->dt,(int[]){8*d[1]},1,sinks_seed,signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    const char *mask=r->param>1 ? "causal" : "";
    if(refusal) REFUSAL(sdpa_call(q,k,v,scale,mask,sinks,fused));
    else RUN(sdpa_call(q,k,v,scale,mask,sinks,fused));
    release(q); release(k); release(v);
    if(sinks_seed>=0) release(sinks);
}
static void f_sdpa_gqa8_causal(const row *r) { sdpa_gqa8(r,false,-1,false); }
// sdpa256_attention.py:277-284 (oMLX's head_dim 256 prefill route): force_fused=True.
static void f_sdpa_gqa8_fused(const row *r) { sdpa_gqa8(r,true,-1,false); }
static void f_sdpa_gqa8_fused_sinks(const row *r) { sdpa_gqa8(r,true,r->seeds[3],false); }
// More queries than keys under the causal mask: the layout sdpa256_attention.py:264-268 keeps
// away from the fused kernel. The row compares whether each provider refuses it.
static void f_sdpa_gqa8_fused_refusal(const row *r) { sdpa_gqa8(r,true,-1,true); }
// Depthwise conv1d, kernel 4, stride 1, no padding, dilation param: x (1,L,C) is the row (seeds[0]);
// w (C,4,1) seeds[1].
static void f_conv1d_dw_k4(const row *r) {
    int c=r->dims[2];
    mlx_array x=signed_in(r,0),w=make_with(r->dt,(int[]){c,4,1},3,r->seeds[1],signed_value);
    RUN(mlx_conv1d(&y,x,w,1,0,r->param,c,s));
    release(x); release(w);
}
// argpartition on the last axis with kth = -param (the top param entries end the row).
static void f_argpartition_last(const row *r) {
    mlx_array x=signed_in(r,0);
    RUN(mlx_argpartition_axis(&y,x,-r->param,-1,s));
    release(x);
}
// moe_routes.py:26-31: put_along_axis(zeros, order, arange, axis=0) inverts the permutation order,
// the row (n a power of two; order[i] = (i*seed+7) mod n with seed odd). zeros and arange are host data.
static void f_put_along_axis_perm(const row *r) {
    note_input(r,r->dt);
    int n=r->dims[0];
    assert(r->dt==MLX_UINT32 && !(n&(n-1)) && (r->seeds[0]&1));
    uint32_t *order=malloc((size_t)n*4),*count=malloc((size_t)n*4),*zero=calloc((size_t)n,4);
    for(int i=0;i<n;i++) {
        order[i]=(uint32_t)(((int64_t)i*r->seeds[0]+7)&(n-1));
        count[i]=(uint32_t)i;
    }
    mlx_array o=mlx_array_new_data(order,&n,1,MLX_UINT32),a=mlx_array_new_data(count,&n,1,MLX_UINT32);
    mlx_array z=mlx_array_new_data(zero,&n,1,MLX_UINT32);
    free(order); free(count); free(zero);
    RUN(mlx_put_along_axis(&y,z,o,a,0,s));
    release(o); release(a); release(z);
}
// Router top-8 gather: x (T,C) is the row (seeds[0]); indices (T,8) uint32 < C from seeds[1].
static void f_take_along_axis_k8(const row *r) {
    int t=r->dims[0],c=r->dims[1];
    mlx_array x=signed_in(r,0);
    uint32_t *ids=malloc((size_t)t*8*4);
    for(int i=0;i<t*8;i++) ids[i]=(uint32_t)(((int64_t)(i/8)*r->seeds[1]+(i%8)*29)%c);
    mlx_array idx=mlx_array_new_data(ids,(int[]){t,8},2,MLX_UINT32);
    free(ids);
    RUN(mlx_take_along_axis(&y,x,idx,-1,s));
    release(x); release(idx);
}
// Embedding lookup weight[ids] (quantized.py:151-160): the table (R,C) is the row; ids (1,param)
// int32 < R from seeds[1]. Integer tables hold a hash of the index, so every row differs.
static float index_hash(size_t i,int seed) { return (float)((uint32_t)(i*2654435761u+(uint32_t)seed)>>8); }
static void f_take_rows(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0];
    mlx_array table=make_with(r->dt,r->dims,r->rank,r->seeds[0],r->dt==MLX_UINT32 ? index_hash : signed_value);
    int32_t *ids=malloc((size_t)r->param*4);
    for(int i=0;i<r->param;i++) ids[i]=(int32_t)(((int64_t)i*r->seeds[1]+3)%rows);
    mlx_array idx=mlx_array_new_data(ids,(int[]){1,r->param},2,MLX_INT32);
    free(ids);
    RUN(mlx_take_axis(&y,table,idx,0,s));
    release(table); release(idx);
}
// Log-probs: x (rows,V) is the row (seeds[0]) minus a (rows,1) column (seeds[1]).
static void f_subtract_rows(const row *r) {
    mlx_array x=in(r,0),col=RAMP(r->dt,r->seeds[1],r->dims[0],1);
    RUN(mlx_subtract(&y,x,col,s));
    release(x); release(col);
}
// The int64 n-gram hashing of qwen4_exp language.py:4527-4579 at its magnitudes: token ids below
// the vocab size 248320, an eos every 97 positions, odd multipliers below (2^63-1)/248320
// (_build_layer_multipliers, :3312-3323), so the products and their xor reach 2^62, and per-head
// sizes that are primes near 1e7. The row is the op's first int64 operand; the others and the
// Python scalars (rank-0 int64 arrays, as the binding makes them) are host data too.
enum { PLE_MUL, PLE_XOR, PLE_REM, PLE_ADD, PLE_SUB, PLE_MAX, PLE_EQ, PLE_GE, PLE_WHERE, PLE_CUMMAX, PLE_TAKE };
static const int64_t ple_eos=248044,ple_mult[2]={30000000000001,23456789012345};
static const int64_t ple_sizes[8]={10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189};
static int64_t ple_token(int64_t i) {
    return i%97==5 ? ple_eos : (int64_t)((uint64_t)(i+1)*2654435761u%248320u);
}
static mlx_array i64(const int64_t *v,const int *dims,int rank) { return mlx_array_new_data(v,dims,rank,MLX_INT64); }
static void f_ple_i64(const row *r) {
    note_input(r,MLX_INT64);
    int n=1,len=r->dims[r->rank==1 ? 0 : 1];
    for(int i=0;i<r->rank;i++) n*=r->dims[i];
    int64_t *a=malloc((size_t)n*8),*b=malloc((size_t)n*8);
    bool *cond=malloc((size_t)len);
    int64_t start=0;
    for(int i=0;i<n;i++) {
        int64_t t=ple_token(i/(n/len)),t1=ple_token(i/(n/len)+1);
        int64_t mixed=(t*ple_mult[0])^(t1*ple_mult[1]);
        switch(r->param) {
            case PLE_MUL: case PLE_EQ: case PLE_TAKE: a[i]=t; break;
            case PLE_XOR: a[i]=t*ple_mult[0]; b[i]=t1*ple_mult[1]; break;
            case PLE_REM: a[i]=mixed; break;
            case PLE_ADD: a[i]=mixed%ple_sizes[i%8]; break;
            case PLE_SUB: a[i]=i; b[i]=start; start=t==ple_eos ? i+1 : start; break;
            case PLE_MAX: a[i]=i-2; break;
            case PLE_GE: a[i]=i-start; start=t==ple_eos ? i+1 : start; break;
            case PLE_WHERE: a[i]=i; cond[i]=t==ple_eos; break;
            case PLE_CUMMAX: a[i]=t==ple_eos ? i : -1; break;
        }
        if(r->param==PLE_TAKE) b[i]=i<2 ? 0 : i-2;
    }
    int64_t offsets[8],total=0;
    for(int h=0;h<8;h++) { offsets[h]=total; total+=ple_sizes[h]; }
    mlx_array x=i64(a,r->dims,r->rank),other=mlx_array_new();
    switch(r->param) {
        case PLE_MUL: other=i64(&ple_mult[0],NULL,0); RUN(mlx_multiply(&y,x,other,s)); break;
        case PLE_XOR: other=i64(b,r->dims,r->rank); RUN(mlx_bitwise_xor(&y,x,other,s)); break;
        case PLE_REM: other=i64(ple_sizes,(int[]){1,1,8},3); RUN(mlx_remainder(&y,x,other,s)); break;
        case PLE_ADD: other=i64(offsets,(int[]){1,1,8},3); RUN(mlx_add(&y,x,other,s)); break;
        case PLE_SUB: other=i64(b,r->dims,r->rank); RUN(mlx_subtract(&y,x,other,s)); break;
        case PLE_MAX: other=i64((int64_t[]){0},NULL,0); RUN(mlx_maximum(&y,x,other,s)); break;
        case PLE_EQ: other=i64(&ple_eos,NULL,0); RUN(mlx_equal(&y,x,other,s)); break;
        case PLE_GE: other=i64((int64_t[]){2},NULL,0); RUN(mlx_greater_equal(&y,x,other,s)); break;
        case PLE_WHERE: {
            mlx_array c=mlx_array_new_data(cond,r->dims,r->rank,MLX_BOOL);
            other=i64((int64_t[]){-1},NULL,0);
            RUN(mlx_where(&y,c,x,other,s));
            release(c);
            break;
        }
        case PLE_CUMMAX: RUN(mlx_cummax_axis(&y,x,1,false,true,s)); break;
        case PLE_TAKE: other=i64(b,r->dims,r->rank); RUN(mlx_take_along_axis(&y,x,other,1,s)); break;
    }
    release(x); release(other);
    free(a); free(b); free(cond);
}
// moe_routes.py:22: argsort of the flattened routes, 8 distinct experts of 256 per token (uint32
// keys), so most keys tie and the order of equal keys decides the bytes.
static void f_argsort_ties(const row *r) {
    note_input(r,r->dt);
    int n=r->dims[0];
    uint32_t *keys=malloc((size_t)n*4);
    for(int i=0;i<n;i++) keys[i]=(uint32_t)((uint64_t)(i/8)*r->seeds[0]+(i%8)*29u)%256u;
    mlx_array x=mlx_array_new_data(keys,&n,1,MLX_UINT32);
    free(keys);
    RUN(mlx_argsort_axis(&y,x,-1,s));
    release(x);
}
// mx.tile(x, (1,...,1,param)).
static void f_tile_reps(const row *r) {
    int reps[6]={1,1,1,1,1,1};
    reps[r->rank-1]=r->param;
    mlx_array x=in(r,0);
    RUN(mlx_tile(&y,x,reps,(size_t)r->rank,s));
    release(x);
}
// The (N,K) weight split into 2 experts; a: (2,1,K) seeds[1].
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
static void f_dequantize(const row *r) {
    mlx_array packed,scales,biases;
    quantize(r,&packed,&scales,&biases);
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
typedef struct { int calls,destroyed; } handler_payload;
static void count_payload(const char *msg,void *data) { (void)msg; ++((handler_payload *)data)->calls; }
static void destroy_payload(void *data) { ++((handler_payload *)data)->destroyed; }
// Install a handler with a payload and destructor, raise an error both providers report (a bitwise
// op on floats), then put the reporting handler back, which must destroy the payload. The subject
// is the handler: the return code belongs to the refusal rows (#546).
static void f_error_handler(const row *r) {
    static handler_payload payload;
    mlx_array x=in(r,0),out=mlx_array_new();
    mlx_set_error_handler(count_payload,&payload,destroy_payload);
    (void)mlx_bitwise_and(&out,x,x,s);
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,(int32_t[]){payload.calls,payload.destroyed},2);
    release(x); release(out);
}
static void f_custom_kernel(const row *r) {
    mlx_array x=mlx_array_new_data((float[]){1,2},(int[]){2},1,MLX_FLOAT32);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_check",in,out,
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
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
    release(x);
}
// The empty handle, the only one a consumer can pass, is refused by both providers.
static void f_compile_clear_cache_refusal(const row *r) {
    REFUSAL(mlx_detail_compile_clear_cache((mlx_compile_cache){0}));
}
static int dependent_identity(mlx_vector_array *out, const mlx_vector_array input, void *payload) {
    ++*(unsigned *)payload;
    return mlx_depends(out,input,input);
}
static void f_compile_closure(const row *r) {
    static unsigned calls;
    mlx_array x=in(r,0);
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
    release(x);
}

// Compiled closures from the oMLX path. Stock fuses each one with mx.compile; each closure here
// repeats its Python source op for op, so the two providers run the same graph.
typedef struct { mlx_array a[64]; int n; } pool;
static void keep(pool *p,mlx_array a) { assert(p->n<64); p->a[p->n++]=a; }
static void drain(pool *p) { while(p->n) release(p->a[--p->n]); }
#define ARG(name,k) mlx_array name=mlx_array_new(); OK(mlx_vector_array_get(&name,in,k)); keep(&p,name)
#define OP(name,fn,...) mlx_array name=mlx_array_new(); OK(fn(&name,__VA_ARGS__,s)); keep(&p,name)
#define YIELD(a) outs[count++]=(a)
// Stock passes an empty handle for the outputs and Quicksilver the caller's vector: replace either.
#define CLOSURE(name) static int name(mlx_vector_array *out,const mlx_vector_array in,void *payload) { \
    (void)payload; pool p={0}; mlx_array outs[2]; size_t count=0;
#define CLOSURE_END if(out->ctx) OK(mlx_vector_array_free(*out)); \
    *out=mlx_vector_array_new_data(outs,count); drain(&p); return 0; }
// A Python scalar operand: the binding makes it an array of the other operand's dtype.
static mlx_array scalar_of(mlx_dtype dt,float v) {
    uint16_t bf=bf16_bits(v);
    _Float16 half=(_Float16)v;
    assert(dt==MLX_BFLOAT16 || dt==MLX_FLOAT16 || dt==MLX_FLOAT32);
    return mlx_array_new_data(dt==MLX_BFLOAT16 ? (void*)&bf : dt==MLX_FLOAT16 ? (void*)&half : (void*)&v,NULL,0,dt);
}
#define PY_SCALAR(name,like,v) mlx_array name=scalar_of(mlx_array_dtype(like),v); keep(&p,name)
// mlx nn.silu (activations.py:140-147): x * sigmoid(x).
static mlx_array silu(pool *pp,mlx_array x) {
    pool p={0};
    OP(sg,mlx_sigmoid,x);
    mlx_array o=mlx_array_new();
    OK(mlx_multiply(&o,x,sg,s));
    keep(pp,o);
    drain(&p);
    return o;
}
// qwen4_exp hc_fused.py:1072-1078 (_act): silu(y / 4).
CLOSURE(hc_act)
    ARG(yv,0);
    PY_SCALAR(four,yv,4);
    OP(t,mlx_divide,yv,four);
    YIELD(silu(&p,t));
CLOSURE_END
// qwen4_exp hc_fused.py:1081-1096 (_tail, not shapeless): gate = sigmoid(up);
// acc = gate[..., :H] * normed[..., :H]; acc = acc + gate[..., jH:(j+1)H] * normed[..., jH:(j+1)H]
// for j = 1..3; return acc * (1.0 / 4).
CLOSURE(hc_tail)
    ARG(up,0); ARG(n,1);
    OP(g,mlx_sigmoid,up);
    int rows=mlx_array_dim(up,0),h=mlx_array_dim(up,1)/4;
    mlx_array acc={0};
    for(int j=0;j<4;j++) {
        const int start[]={0,j*h},stop[]={rows,(j+1)*h},step[]={1,1};
        OP(gj,mlx_slice,g,start,2,stop,2,step,2);
        OP(nj,mlx_slice,n,start,2,stop,2,step,2);
        OP(prod,mlx_multiply,gj,nj);
        if(j==0) { acc=prod; continue; }
        OP(sum,mlx_add,acc,prod);
        acc=sum;
    }
    PY_SCALAR(quarter,acc,.25f);
    OP(o,mlx_multiply,acc,quarter);
    YIELD(o);
CLOSURE_END
// mlx nn.softplus (activations.py:98-104): logaddexp(x, 0).
static mlx_array softplus(pool *pp,mlx_array x) {
    pool p={0};
    PY_SCALAR(zero,x,0);
    mlx_array o=mlx_array_new();
    OK(mlx_logaddexp(&o,x,zero,s));
    keep(pp,o);
    drain(&p);
    return o;
}
// mlx-vlm qwen3_5/gated_delta.py:407-409 (compute_g): exp(-exp(A_log.astype(f32)) * softplus(a + dt_bias)).
static mlx_array compute_g(pool *pp,mlx_array a_log,mlx_array a,mlx_array dt_bias) {
    pool p={0};
    OP(a32,mlx_astype,a_log,MLX_FLOAT32);
    OP(e,mlx_exp,a32);
    OP(ne,mlx_negative,e);
    OP(x,mlx_add,a,dt_bias);
    OP(prod,mlx_multiply,ne,softplus(&p,x));
    mlx_array o=mlx_array_new();
    OK(mlx_exp(&o,prod,s));
    keep(pp,o);
    drain(&p);
    return o;
}
// Arguments in the Python order: compute_g(A_log, a, dt_bias).
CLOSURE(gdn_g)
    ARG(a_log,0); ARG(a,1); ARG(dt_bias,2);
    YIELD(compute_g(&p,a_log,a,dt_bias));
CLOSURE_END
// gated_delta.py:412-414 (_compute_g_beta(A_log, a, b, dt_bias)): compute_g(...), sigmoid(b).
CLOSURE(gdn_g_beta)
    ARG(a_log,0); ARG(a,1); ARG(b,2); ARG(dt_bias,3);
    YIELD(compute_g(&p,a_log,a,dt_bias));
    OP(beta,mlx_sigmoid,b);
    YIELD(beta);
CLOSURE_END
// mlx-vlm activations.py:7-9 (swiglu(gate, x)): silu(gate) * x.
CLOSURE(swiglu)
    ARG(gate,0); ARG(x,1);
    OP(o,mlx_multiply,silu(&p,gate),x);
    YIELD(o);
CLOSURE_END
CLOSURE(silu_closure)
    ARG(x,0);
    YIELD(silu(&p,x));
CLOSURE_END
CLOSURE(softplus_closure)
    ARG(x,0);
    YIELD(softplus(&p,x));
CLOSURE_END
#undef ARG
#undef OP
#undef YIELD
#undef CLOSURE
#undef CLOSURE_END
#undef PY_SCALAR
// Compile fn (shapeless as at its Python site), apply it to args and emit output `which`.
static void run_compiled(const row *r,int (*fn)(mlx_vector_array*,const mlx_vector_array,void*),
                         bool shapeless,const mlx_array *args,int count,int which) {
    mlx_closure eager=mlx_closure_new_func_payload(fn,NULL,NULL),compiled={0};
    OK(mlx_compile(&compiled,eager,shapeless));
    OK(mlx_closure_free(eager));
    mlx_vector_array inputs=mlx_vector_array_new_data(args,count),outputs=mlx_vector_array_new();
    OK(mlx_closure_apply(&outputs,compiled,inputs));
    RUN(mlx_vector_array_get(&y,outputs,which));
    OK(mlx_vector_array_free(inputs));
    OK(mlx_vector_array_free(outputs));
    OK(mlx_closure_free(compiled));
    for(int k=0;k<count;k++) release(args[k]);
}
// Per-head vectors of the row's last dim (seeds[k]).
static mlx_array signed_heads(const row *r,int k) {
    return make_with(r->dt,&r->dims[r->rank-1],1,r->seeds[k],signed_value);
}
static void f_compile_hc_act(const row *r) { run_compiled(r,hc_act,true,(mlx_array[]){signed_in(r,0)},1,0); }
// up: seeds[0], normed: seeds[1], both (rows, 4 x hidden).
static void f_compile_hc_tail(const row *r) {
    run_compiled(r,hc_tail,false,(mlx_array[]){signed_in(r,0),signed_in(r,1)},2,0);
}
// a: the row (seeds[0]); A_log, dt_bias: (heads) seeds[1], seeds[2].
static void f_compile_gdn_g(const row *r) {
    run_compiled(r,gdn_g,true,(mlx_array[]){signed_heads(r,1),signed_in(r,0),signed_heads(r,2)},3,0);
}
// a, b: the row (seeds[0], seeds[1]); A_log, dt_bias: (heads) seeds[2], seeds[3]. param: 0 = g, 1 = beta.
static void f_compile_gdn_g_beta(const row *r) {
    mlx_array a=signed_in(r,0),b=signed_in(r,1);
    run_compiled(r,gdn_g_beta,true,(mlx_array[]){signed_heads(r,2),a,b,signed_heads(r,3)},4,r->param);
}
// gate: seeds[0], x: seeds[1].
static void f_compile_swiglu(const row *r) {
    run_compiled(r,swiglu,true,(mlx_array[]){signed_in(r,0),signed_in(r,1)},2,0);
}
static void f_compile_silu(const row *r) { run_compiled(r,silu_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_softplus(const row *r) {
    run_compiled(r,softplus_closure,true,(mlx_array[]){signed_in(r,0)},1,0);
}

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

int main(void) {
    setbuf(stdout,NULL);
    s=mlx_default_gpu_stream_new();
    y=mlx_array_new();
    mlx_set_error_handler(report_error,NULL,NULL);
    host_bit_checks();
    runtime_checks();
    memory_checks();
    #include "cases.inc"
    fprintf(stderr,"CASES END\n");
    OK(mlx_stream_free(s));
    return 0;
}
