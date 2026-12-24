// One case program, compiled once per provider against its own headers. parity.py renders
// scripts/abi/parity-cases.tsv into cases.inc: one block per row, opened with a CASE line on
// stderr so every traced export is attributed to its row.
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
// Extended Stock copy.metal coverage (#1369):
// param 0 = transposed 2D astype to bfloat16 (g2_copy)
// param 1 = transposed 4D astype to float32 (gn2_copy, odd inner tail)
// param 2 = 4D KV-style slice_update (gg1/gg2)
// param 3 = 4D strided slice_update with step=2 on all axes (ggn2)
// param 4 = 2D negative-step (-2) slice_update (negative out_strides)
// param 5 = 2D broadcast scalar slice_update
// param 6 = 2D transposed constant pad (fill + barrier + gg2)
// param 7 = 3D transposed concatenate along axis 1 (concurrent GeneralGeneral wave)
static void f_copy_ext1(const row *r) {
    note_input(r,r->dt);
    if(r->param==0) {
        mlx_array x=in(r,0),t=mlx_array_new();
        OK(mlx_transpose(&t,x,s));
        RUN(mlx_astype(&y,t,MLX_BFLOAT16,s));
        release(t); release(x);
    } else if(r->param==1) {
        mlx_array x=in(r,0),t=mlx_array_new();
        OK(mlx_transpose_axes(&t,x,(int[]){2,0,3,1},4,s));
        RUN(mlx_astype(&y,t,MLX_FLOAT32,s));
        release(t); release(x);
    } else if(r->param==6) {
        mlx_array x=in(r,0),t=mlx_array_new(),pv=mlx_array_new_float(1.5f),pvc=mlx_array_new();
        OK(mlx_transpose(&t,x,s));
        OK(mlx_astype(&pvc,pv,r->dt,s));
        RUN(mlx_pad(&y,t,(int[]){0,1},2,(int[]){1,2},2,(int[]){2,1},2,pvc,"constant",s));
        release(pvc); release(pv); release(t); release(x);
    } else {
        exit(3);
    }
}
static void f_copy_ext2(const row *r) {
    note_input(r,r->dt);
    if(r->param==2) {
        mlx_array dst=in(r,0);
        int udims[4]={r->dims[0],r->dims[1],3,r->dims[3]};
        mlx_array upd=make_with(r->dt,udims,4,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,dst,upd,(int[]){0,0,5,0},4,(int[]){r->dims[0],r->dims[1],8,r->dims[3]},4,(int[]){1,1,1,1},4,s));
        release(dst); release(upd);
    } else if(r->param==3) {
        mlx_array dst=in(r,0);
        int udims[4]={(r->dims[0]+1)/2,(r->dims[1]+1)/2,(r->dims[2]+1)/2,(r->dims[3]+1)/2};
        mlx_array upd=make_with(r->dt,udims,4,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,dst,upd,(int[]){0,0,0,0},4,r->dims,4,(int[]){2,2,2,2},4,s));
        release(dst); release(upd);
    } else if(r->param==4) {
        mlx_array dst=in(r,0);
        int cols=r->dims[1],len=(cols-2+1)/2;
        int udims[2]={r->dims[0],len};
        mlx_array upd=make_with(r->dt,udims,2,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,dst,upd,(int[]){0,cols-1},2,(int[]){r->dims[0],1},2,(int[]){1,-2},2,s));
        release(dst); release(upd);
    } else if(r->param==5) {
        mlx_array dst=in(r,0);
        int one=1;
        mlx_array upd=make_with(r->dt,&one,1,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,dst,upd,(int[]){1,2},2,(int[]){r->dims[0],r->dims[1]-3},2,(int[]){1,2},2,s));
        release(dst); release(upd);
    } else if(r->param==7) {
        mlx_array a=in(r,0),b=in(r,1),ta=mlx_array_new(),tb=mlx_array_new();
        OK(mlx_transpose_axes(&ta,a,(int[]){1,0,2},3,s));
        OK(mlx_transpose_axes(&tb,b,(int[]){1,0,2},3,s));
        mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){ta,tb},2);
        RUN(mlx_concatenate_axis(&y,v,1,s));
        mlx_vector_array_free(v); release(ta); release(tb); release(a); release(b);
    } else {
        exit(3);
    }
}
X_FORM(f_layer_norm,mlx_fast_layer_norm(&y,x,none,none,1e-5f,s))
// x: (rows, cols) seeds[0], with row 2 constant 3.3f when rows >= 3 to exercise the var+eps floor;
// weight, bias: (cols) seeds[1], seeds[2].
static void f_layer_norm_affine(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    size_t n=(size_t)rows*(size_t)cols;
    unsigned char *xdata=malloc(n*4);
    for(int rr=0;rr<rows;rr++) {
        for(int c=0;c<cols;c++) {
            size_t idx=(size_t)rr*(size_t)cols+(size_t)c;
            float v=(rr==2) ? 3.3f : ramp_value(idx,r->seeds[0]);
            if(r->dt==MLX_FLOAT32) ((float*)xdata)[idx]=v;
            else if(r->dt==MLX_FLOAT16) ((_Float16*)xdata)[idx]=(_Float16)v;
            else ((uint16_t*)xdata)[idx]=bf16_bits(v);
        }
    }
    mlx_array x=mlx_array_new_data(xdata,r->dims,2,r->dt);
    free(xdata);
    mlx_array w=RAMP(r->dt,r->seeds[1],cols),b=RAMP(r->dt,r->seeds[2],cols);
    RUN(mlx_fast_layer_norm(&y,x,w,b,1e-5f,s));
    release(x); release(w); release(b);
}
// Extended LayerNorm coverage (Stock MLX layer_norm.metal):
// param 0 = weight-only, 1 = bias-only, 2 = bias-only mixed dtype (f32 bias, verifies fast.cpp:337),
// 3 = strided 1D w+b (offset 1, step 2), 4 = transposed non-contiguous 2D x, 5 = mixed affine (f32 w).
static float rms_sensitive_value(size_t i, int seed);
static void f_layer_norm_ext(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    int tdims[2]={cols,rows};
    mlx_array x=none,w=none,b=none;
    if(r->param==4) {
        mlx_array x_raw=make_with(r->dt,tdims,2,r->seeds[0],rms_sensitive_value);
        x=mlx_array_new();
        OK(mlx_transpose(&x,x_raw,s));
        release(x_raw);
    } else {
        x=make_with(r->dt,r->dims,2,r->seeds[0],rms_sensitive_value);
    }
    if(r->param==0) {
        w=make_with(r->dt,&cols,1,r->seeds[1],rms_sensitive_value);
    } else if(r->param==1) {
        b=make_with(r->dt,&cols,1,r->seeds[2],rms_sensitive_value);
    } else if(r->param==2) {
        b=make_with(MLX_FLOAT32,&cols,1,r->seeds[2],rms_sensitive_value);
    } else if(r->param==3) {
        int n2=2*cols+1;
        mlx_array w_raw=make_with(r->dt,&n2,1,r->seeds[1],rms_sensitive_value);
        mlx_array b_raw=make_with(r->dt,&n2,1,r->seeds[2],rms_sensitive_value);
        w=mlx_array_new(); b=mlx_array_new();
        OK(mlx_slice(&w,w_raw,(int[]){1},1,(int[]){n2},1,(int[]){2},1,s));
        OK(mlx_slice(&b,b_raw,(int[]){1},1,(int[]){n2},1,(int[]){2},1,s));
        release(w_raw); release(b_raw);
    } else if(r->param==4) {
        w=make_with(r->dt,&cols,1,r->seeds[1],rms_sensitive_value);
        b=make_with(r->dt,&cols,1,r->seeds[2],rms_sensitive_value);
    } else if(r->param==5) {
        w=make_with(MLX_FLOAT32,&cols,1,r->seeds[1],rms_sensitive_value);
        b=make_with(r->dt,&cols,1,r->seeds[2],rms_sensitive_value);
    } else {
        exit(3);
    }
    RUN(mlx_fast_layer_norm(&y,x,w,b,1e-5f,s));
    release(x);
    if(r->param!=1 && r->param!=2) release(w);
    if(r->param!=0) release(b);
}
X_FORM(f_topk,mlx_topk(&y,x,1,s))
X_FORM(f_topk_axis,mlx_topk_axis(&y,x,1,1,s))
static void f_topk_full(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_topk_axis(&y,x,r->dims[1],1,s));
    else RUN(mlx_topk(&y,x,r->dims[0]*r->dims[1],s));
    release(x);
}
// Stock sort.metal / sort.cpp matrix:
// param 0: argsort axis=-1; 1: sort axis=-1; 2: argsort axis=0; 3: sort axis=0;
// param 4: argsort transposed axis=-1 (nc); 5: sort neg-stride reversed slice axis=-1 (nc);
// param 6: argsort 3D middle axis=1 (nc); 7: sort 3D middle axis=1 (nc).
static void f_sort_stock(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0) {
        RUN(mlx_argsort_axis(&y,x,-1,s));
    } else if(r->param==1) {
        RUN(mlx_sort_axis(&y,x,-1,s));
    } else if(r->param==2) {
        RUN(mlx_argsort_axis(&y,x,0,s));
    } else if(r->param==3) {
        RUN(mlx_sort_axis(&y,x,0,s));
    } else if(r->param==4) {
        mlx_array t=mlx_array_new();
        OK(mlx_transpose(&t,x,s));
        RUN(mlx_argsort_axis(&y,t,-1,s));
        release(t);
    } else if(r->param==5) {
        mlx_array sl=mlx_array_new();
        int st[2]={0,r->dims[1]-1}, sp[2]={r->dims[0],-r->dims[1]-1}, sr[2]={1,-1};
        OK(mlx_slice(&sl,x,st,2,sp,2,sr,2,s));
        RUN(mlx_sort_axis(&y,sl,-1,s));
        release(sl);
    } else if(r->param==6) {
        RUN(mlx_argsort_axis(&y,x,1,s));
    } else if(r->param==7) {
        RUN(mlx_sort_axis(&y,x,1,s));
    } else {
        exit(3);
    }
    release(x);
}
X_FORM(f_view,mlx_view(&y,x,MLX_FLOAT32,s))
X_FORM(f_argpartition_axis,mlx_argpartition_axis(&y,x,0,1,s))
X_FORM(f_partition_axis,mlx_partition_axis(&y,x,3,1,s))
X_FORM(f_partition_flat,mlx_partition(&y,x,5,s))
X_FORM(f_argpartition_flat,mlx_argpartition(&y,x,5,s))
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
// The layouts of (condition, x, y), one per branch of stock's choice (ternary.h get_ternary_op_type).
static const enum operand_layout where_layouts[][3]={
    {DENSE,DENSE,DENSE}, {SCALAR,SCALAR,SCALAR}, {DENSE,SCALAR,DENSE}, {DENSE,DENSE,SCALAR},
    {DENSE,SCALAR,SCALAR}, {SCALAR,DENSE,DENSE}, {TRANSPOSED,TRANSPOSED,TRANSPOSED},
    {DENSE,TRANSPOSED,DENSE}, {REVERSED,REVERSED,REVERSED}, {STEP2,DENSE,OFFSET1},
    {BCAST_FIRST,BCAST_SECOND,BCAST_LAST}, {TRANSPOSED,SCALAR,TRANSPOSED}, {OFFSET1,OFFSET1,OFFSET1}};

// param: a row of where_layouts; + 20 broadcasts all three to the row's shape first; + 40 takes a
// uint8 condition and an int32 y, so stock casts both.
static mlx_array where_operands(const row *r,mlx_array v[3]) {
    const enum operand_layout *l=where_layouts[r->param%20];
    bool cast=r->param>=40;
    note_input(r,r->dt);
    mlx_dtype dts[3]={cast ? MLX_UINT8 : MLX_BOOL,r->dt,cast ? MLX_INT32 : r->dt};
    for(int k=0;k<3;k++) {
        v[k]=make_operand(dts[k],r->dims,r->rank,r->seeds[0]+k,l[k]);
        if(r->param/20==1) OK(mlx_broadcast_to(&v[k],v[k],r->dims,(size_t)r->rank,s));
    }
    return v[0];
}
static void f_where_layout(const row *r) {
    mlx_array v[3];
    where_operands(r,v);
    RUN(mlx_where(&y,v[0],v[1],v[2],s));
    for(int k=0;k<3;k++) release(v[k]);
}
// where on transposed x and y (param 0: and a transposed condition; 1: a dense one), then the sum of
// all elements: stock sums in memory order, so a wrong layout of where's result changes the bits.
static void f_where_sum(const row *r) {
    note_input(r,r->dt);
    const int t[2]={r->dims[1],r->dims[0]};
    mlx_array v[3],w=mlx_array_new();
    v[0]=make_operand(MLX_BOOL,r->dims,2,r->seeds[0],r->param ? DENSE : TRANSPOSED);
    for(int k=1;k<3;k++) {
        mlx_array base=make_with(r->dt,t,2,r->seeds[0]+k,signed_value);
        v[k]=mlx_array_new();
        OK(mlx_transpose(&v[k],base,s));
        release(base);
    }
    OK(mlx_where(&w,v[0],v[1],v[2],s));
    RUN(mlx_sum(&y,w,false,s));
    release(w);
    for(int k=0;k<3;k++) release(v[k]);
}
static void f_where_strides(const row *r) {
    mlx_array v[3];
    where_operands(r,v);
    OK(mlx_where(&y,v[0],v[1],v[2],s));
    emit_strides(r->id,y);
    for(int k=0;k<3;k++) release(v[k]);
}
static void ignore_error(const char *msg,void *data);
// param 0: a size-0 dim against size 1; 1: a size-0 dim in all three; 2: shapes that do not broadcast.
static void f_where_edge(const row *r) {
    mlx_array c=make_raw(MLX_BOOL,(int[]){0,r->param==0 ? 1 : 3},2,1);
    mlx_array x=make_raw(r->dt,(int[]){r->param==1 ? 0 : 1,3},2,2),b=make_raw(r->dt,(int[]){3},1,3);
    if(r->param==2) {
        mlx_array bad=make_raw(r->dt,(int[]){4},1,4);
        mlx_set_error_handler(ignore_error,NULL,NULL);
        REFUSAL(mlx_where(&y,c,x,bad,s));
        mlx_set_error_handler(report_error,NULL,NULL);
        release(bad);
    } else RUN_EMPTY(mlx_where(&y,c,x,b,s));
    release(c); release(x); release(b);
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
static void emit_strides(const char *name,mlx_array out){
    int32_t v[9];
    int n=(int)mlx_array_ndim(out);
    OK(mlx_array_eval(out));
    const size_t *st=mlx_array_strides(out);
    v[0]=n;
    for(int i=0;i<n && i<8;i++) v[1+i]=(int32_t)st[i];
    emit_ints(name,v,n+1);
}
// Axes in any order with negative entries: param 0 is for a rank-2 input, 1 for rank 3.
static const int expand_axes[][3]={{0,-1},{-1,1,3}};
static const size_t expand_count[]={2,3};
static void expand_axes_form(const row *r,bool strides) {
    mlx_array x=in(r,0),t=mlx_array_new();
    int set=r->param==2 ? 0 : r->param;
    if(r->param==2) OK(mlx_transpose(&t,x,s));
    OK(mlx_expand_dims_axes(&y,r->param==2 ? t : x,expand_axes[set],expand_count[set],s));
    if(strides) emit_strides(r->id,y); else emit(r->id,y);
    release(x); release(t);
}
static void f_expand_dims_axes(const row *r) { expand_axes_form(r,false); }
// param 2: the rank-2 input transposed, then axes set 0.
static void f_expand_dims_axes_strides(const row *r) { expand_axes_form(r,true); }
// A (1,2,1,17) input: param 0 squeezes {0,-2}, 1 no axes, 2 {-4}; the strides form's param 1
// squeezes {1,3} of the transposed (17,1,2,1) input.
static const int squeeze_axes[][2]={{0,-2},{0},{-4}};
static const size_t squeeze_count[]={2,0,1};
static void squeeze_axes_form(const row *r,bool strides) {
    mlx_array x=in(r,0),t=mlx_array_new();
    if(strides && r->param==1) {
        OK(mlx_transpose(&t,x,s));
        OK(mlx_squeeze_axes(&y,t,(int[]){1,3},2,s));
    } else OK(mlx_squeeze_axes(&y,x,squeeze_axes[r->param],squeeze_count[r->param],s));
    if(strides) emit_strides(r->id,y); else emit(r->id,y);
    release(x); release(t);
}
static void f_squeeze_axes(const row *r) { squeeze_axes_form(r,false); }
static void f_squeeze_axes_strides(const row *r) { squeeze_axes_form(r,true); }
// param 0 squeezes axis -2, 1 axis 0.
X_FORM(f_squeeze_axis,mlx_squeeze_axis(&y,x,r->param ? 0 : -2,s))
// Five inputs that broadcast to (2,5,17,1): x (2,1,17,1) is the row's input, then (5,1,1)
// seeds[1], (17,1) seeds[2], a 0-d array seeds[3] and one already (2,5,17,1) seeds[0]. param
// k < 5 emits output k, k >= 5 the strides of output k-5.
static void f_broadcast_arrays(const row *r) {
    mlx_array parts[5]={in(r,0),RAMP(r->dt,r->seeds[1],5,1,1),RAMP(r->dt,r->seeds[2],17,1),
                        make(r->dt,NULL,0,r->seeds[3]),RAMP(r->dt,r->seeds[0],2,5,17,1)};
    mlx_vector_array inputs=mlx_vector_array_new_data(parts,5),outputs=mlx_vector_array_new();
    OK(mlx_broadcast_arrays(&outputs,inputs,s));
    OK(mlx_vector_array_get(&y,outputs,r->param%5));
    if(r->param<5) emit(r->id,y); else emit_strides(r->id,y);
    OK(mlx_vector_array_free(outputs)); OK(mlx_vector_array_free(inputs));
    for(int i=0;i<5;i++) release(parts[i]);
}
// mlx_array_tostring inputs: ties at the seventh significant digit, both notations of %g and the
// values at their edges, signed zero, infinities, NaNs of both signs, subnormals, and float16 and
// bfloat16 rounding. Integer dtypes take the low bytes of print_ints, bool its low bit.
static const float print_floats[]={0.1f,-0.f,1e-5f,1e7f,INFINITY,-INFINITY,NAN,-NAN,1/3.f,123456789.f,
    1.5f,-2.25f,65504.f,3.14159265f,1e-40f,1.234565e-5f,1234565.f,1234575.f,1e16f,100000.f,999999.5f,
    1e-4f,9.99995e-5f,1e-45f,2.5f,1e20f,-1e-7f,65520.f,1.00390625f,1.01171875f,999999.f,9999995.f,
    123456.f,1234567.f,3.4028235e38f,1.17549435e-38f,-123.456f,6.1035156e-5f,5.9604645e-8f,2049.f};
static const int64_t print_ints[]={0,1,-1,7,-7,42,127,-128,128,255,256,-129,32767,-32768,65535,65536,
    2147483647,-2147483648LL,4294967295LL,4294967296LL,INT64_MAX,INT64_MIN,-2,1000000,123456789012LL,99,-100};
static size_t int_bytes(mlx_dtype dt) {
    switch(dt){
        case MLX_UINT8: case MLX_INT8: return 1;
        case MLX_UINT16: case MLX_INT16: return 2;
        case MLX_UINT32: case MLX_INT32: return 4;
        default: return 8;
    }
}
// Element i holds print value i+seed of its kind.
static mlx_array make_print(mlx_dtype dt,const int *dims,int rank,int seed) {
    const size_t nf=sizeof print_floats/sizeof print_floats[0],ni=sizeof print_ints/sizeof print_ints[0];
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    unsigned char *data=malloc(n*8+1);
    for(size_t i=0;i<n;i++){
        float f=print_floats[(i+seed)%nf];
        uint64_t u=(uint64_t)print_ints[(i+seed)%ni];
        switch(dt){
            case MLX_FLOAT32: memcpy(data+4*i,&f,4); break;
            case MLX_FLOAT16: { _Float16 h=(_Float16)f; memcpy(data+2*i,&h,2); break; }
            case MLX_BFLOAT16: { uint16_t b=bf16_bits(f); memcpy(data+2*i,&b,2); break; }
            case MLX_BOOL: data[i]=(unsigned char)(u&1); break;
            default: memcpy(data+int_bytes(dt)*i,&u,int_bytes(dt)); // little-endian low bytes
        }
    }
    mlx_array x=mlx_array_new_data(data,dims,rank,dt);
    free(data);
    return x;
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
// The row's print values (seeds[0] rotates them): param 0 as they are, 1 transposed, 2 broadcast
// along a new leading axis of 2.
static void f_tostring(const row *r) {
    note_input(r,r->dt);
    mlx_array x=make_print(r->dt,r->dims,r->rank,r->seeds[0]),v=mlx_array_new();
    int wide[7]={2};
    memcpy(wide+1,r->dims,(size_t)r->rank*sizeof(int));
    if(r->param==1) OK(mlx_transpose(&v,x,s));
    if(r->param==2) OK(mlx_broadcast_to(&v,x,wide,r->rank+1,s));
    emit_string(r->id,r->param ? v : x);
    release(x); release(v);
}
// A 0-d array of the param dtype that holds print value seeds[0].
static void f_tostring_scalar(const row *r) {
    mlx_array x=make_print((mlx_dtype)r->param,NULL,0,r->seeds[0]);
    emit_string(r->id,x);
    release(x);
}
// Empty arrays: param 0 is float32 (0), 1 bool (2,0,3), 2 bfloat16 (0,4).
static void f_tostring_empty(const row *r) {
    static const int shapes[][3]={{0},{2,0,3},{0,4}},ranks[]={1,3,2};
    static const mlx_dtype dts[]={MLX_FLOAT32,MLX_BOOL,MLX_BFLOAT16};
    mlx_array x=make_print(dts[r->param],shapes[r->param],ranks[r->param],0);
    emit_string(r->id,x);
    release(x);
}
// Set a new CPU stream as the CPU default, then the GPU stream as the GPU default, then restore
// the CPU default. Each get_default_stream must return the stream set for that device.
static void f_default_stream(const row *r) {
    mlx_device cpu=mlx_device_new_type(MLX_CPU,0),gpu=mlx_device_new_type(MLX_GPU,0);
    mlx_stream old_cpu=mlx_stream_new(),fresh=mlx_stream_new_device(cpu),got=mlx_stream_new();
    int32_t v[4];
    OK(mlx_get_default_stream(&old_cpu,cpu));
    OK(mlx_set_default_stream(fresh));
    OK(mlx_get_default_stream(&got,cpu)); v[0]=mlx_stream_equal(got,fresh);
    OK(mlx_get_default_stream(&got,gpu)); v[1]=mlx_stream_equal(got,s);
    OK(mlx_set_default_stream(s));
    OK(mlx_get_default_stream(&got,gpu)); v[2]=mlx_stream_equal(got,s);
    OK(mlx_set_default_stream(old_cpu));
    OK(mlx_get_default_stream(&got,cpu)); v[3]=mlx_stream_equal(got,old_cpu);
    emit_ints(r->id,v,4);
    OK(mlx_stream_free(old_cpu)); OK(mlx_stream_free(fresh)); OK(mlx_stream_free(got));
    OK(mlx_device_free(cpu)); OK(mlx_device_free(gpu));
}
static void f_arange(const row *r) { RUN(mlx_arange(&y,0,r->dims[0],1,r->dt,s)); }
// Stock casts start and start+step to the output dtype and steps by their difference in that
// dtype. Each (start, step) pair is inexact in some dtype; stop gives a length of dims[0].
static void f_arange_step(const row *r) {
    static const double pairs[][2]={{-7.0234375,1.37890625},{.5,.75},{9.005859375,-1.37548828125},
                                    {4294967301.0,3},{.1,.2},{256,1.5},{-1.5,.33},{.1,.013},
                                    {3e9,1},{5e9,1}};
    double start=pairs[r->param][0],step=pairs[r->param][1];
    RUN(mlx_arange(&y,start,start+(r->dims[0]-.5)*step,step,r->dt,s));
}
// param 0: stop behind start; 1: an infinite step toward stop; 2: away from it; 3: every refusal.
static void f_arange_edge(const row *r) {
    if(r->param==3) {
        static const double bad[][3]={{NAN,1,1},{0,NAN,1},{0,1,NAN},{INFINITY,1,1},{0,INFINITY,1},{0,1,0},{0,3e9,1}};
        int32_t refused[8];
        mlx_set_error_handler(ignore_error,NULL,NULL);
        for(int i=0;i<7;i++) refused[i]=mlx_arange(&y,bad[i][0],bad[i][1],bad[i][2],MLX_FLOAT32,s)!=0;
        refused[7]=mlx_arange(&y,0,4,1,MLX_BOOL,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,8);
    } else if(r->param==1) RUN(mlx_arange(&y,2.75,-10,-INFINITY,r->dt,s));
    else RUN_EMPTY(mlx_arange(&y,2.75,r->param ? 10 : -10,r->param ? -INFINITY : 1,MLX_FLOAT16,s));
}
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
MIXED_FORM(f_mixed_add,mlx_add(&y,x,b,s))
MIXED_FORM(f_mixed_multiply,mlx_multiply(&y,x,b,s))
MIXED_FORM(f_mixed_floor_divide,mlx_floor_divide(&y,x,b,s))
MIXED_FORM(f_mixed_remainder,mlx_remainder(&y,x,b,s))
MIXED_FORM(f_mixed_power,mlx_power(&y,x,b,s))
MIXED_FORM(f_mixed_left_shift,mlx_left_shift(&y,x,b,s))
MIXED_FORM(f_mixed_right_shift,mlx_right_shift(&y,x,b,s))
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
static void f_round_all16(const row *r) {
    static const int decs[3]={0,1,-1};
    mlx_array x=in_all16(r,0);
    RUN(mlx_round(&y,x,decs[r->param],s));
    release(x);
}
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
static void f_unary_strided_1d(const row *r) {
    note_input(r,r->dt);
    mlx_array base=make_with(r->dt,r->dims,1,r->seeds[0],signed_value);
    mlx_array v=mlx_array_new();
    OK(mlx_slice(&v,base,(int[]){0},1,r->dims,1,(int[]){2},1,s));
    release(base);
    run_strided_unary_op(r,v);
    release(v);
}
static void f_unary_strided_2d(const row *r) {
    note_input(r,r->dt);
    mlx_array base=make_with(r->dt,r->dims,2,r->seeds[0],signed_value);
    mlx_array v=mlx_array_new();
    OK(mlx_transpose(&v,base,s));
    release(base);
    run_strided_unary_op(r,v);
    release(v);
}
static void f_unary_strided_3d(const row *r) {
    note_input(r,r->dt);
    mlx_array base=make_with(r->dt,r->dims,3,r->seeds[0],signed_value);
    mlx_array v=mlx_array_new();
    OK(mlx_transpose_axes(&v,base,(int[]){2,0,1},3,s));
    release(base);
    run_strided_unary_op(r,v);
    release(v);
}
static void f_unary_strided_4d(const row *r) {
    note_input(r,r->dt);
    mlx_array base=make_with(r->dt,r->dims,4,r->seeds[0],signed_value);
    mlx_array v=mlx_array_new();
    OK(mlx_transpose_axes(&v,base,(int[]){2,0,3,1},4,s));
    release(base);
    run_strided_unary_op(r,v);
    release(v);
}
X_FORM(f_zeros_like,mlx_zeros_like(&y,x,s))
X_FORM(f_zeros_like_dtype,mlx_zeros_like_dtype(&y,x,(mlx_dtype)r->param,s))
X_FORM(f_ones_like,mlx_ones_like(&y,x,s))
X_FORM(f_ones_like_dtype,mlx_ones_like_dtype(&y,x,(mlx_dtype)r->param,s))
static void ignore_error(const char *msg,void *data);
static void f_ones_like_edge(const row *r) {
    note_input(r,r->dt);
    if(r->param==0){
        mlx_array sc=mlx_array_new_data((float[]){2.5f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_ones_like(&y,sc,s));
        release(sc);
    }else if(r->param==1){
        mlx_array sc=mlx_array_new_data((float[]){2.5f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_ones_like_dtype(&y,sc,MLX_BFLOAT16,s));
        release(sc);
    }else{
        mlx_array empty=mlx_array_new_data((double[]){0},(int[]){0,3},2,r->dt);
        RUN_EMPTY(mlx_ones_like(&y,empty,s));
        release(empty);
    }
}
static void f_cumsum_flat(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_cumsum(&y,x,false,true,(mlx_optional_dtype){0},s));
    else if(r->param==1) RUN(mlx_cumsum(&y,x,true,true,(mlx_optional_dtype){0},s));
    else if(r->param==2) RUN(mlx_cumsum(&y,x,false,false,(mlx_optional_dtype){0},s));
    else if(r->param==3) RUN(mlx_cumsum(&y,x,true,false,(mlx_optional_dtype){0},s));
    else if(r->param==4) RUN(mlx_cumsum(&y,x,false,true,(mlx_optional_dtype){.value=MLX_FLOAT32,.has_value=true},s));
    else if(r->param==5) RUN(mlx_cumsum(&y,x,false,true,(mlx_optional_dtype){.value=MLX_INT64,.has_value=true},s));
    else if(r->param==6){
        // Float input cast to bool then accumulated as int32: distinguishes cast-before-promote vs direct int32 cast.
        const float vals[4]={0.0f,1.5f,2.5f,0.0f};
        mlx_array fx=mlx_array_new_data(vals,(int[]){4},1,MLX_FLOAT32);
        RUN(mlx_cumsum(&y,fx,false,true,(mlx_optional_dtype){.value=MLX_BOOL,.has_value=true},s));
        release(fx);
    }else if(r->param==7){
        mlx_array sc=mlx_array_new_data((float[]){3.5f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_cumsum(&y,sc,false,true,(mlx_optional_dtype){0},s));
        release(sc);
    }else if(r->param==8){
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose(&xt,x,s));
        RUN(mlx_cumsum(&y,xt,false,true,(mlx_optional_dtype){0},s));
        release(xt);
    }else{
        mlx_array empty=mlx_array_new_data((double[]){0},(int[]){0,3},2,r->dt);
        RUN_EMPTY(mlx_cumsum(&y,empty,false,true,(mlx_optional_dtype){0},s));
        release(empty);
    }
    release(x);
}
static void f_outer_1d(const row *r) {
    mlx_array a=in(r,0);
    int bdim=r->dims[0]+2;
    if(r->param==0){
        mlx_array b=make(r->dt,(int[]){bdim},1,r->seeds[1]);
        RUN(mlx_outer(&y,a,b,s));
        release(b);
    }else if(r->param==1){
        mlx_array ai=make(MLX_INT32,r->dims,1,r->seeds[0]);
        mlx_array bf=make(MLX_FLOAT32,(int[]){bdim},1,r->seeds[1]);
        RUN(mlx_outer(&y,ai,bf,s));
        release(bf); release(ai);
    }else if(r->param==2){
        mlx_array ab=make(MLX_BFLOAT16,r->dims,1,r->seeds[0]);
        mlx_array bf=make(MLX_FLOAT32,(int[]){bdim},1,r->seeds[1]);
        RUN(mlx_outer(&y,ab,bf,s));
        release(bf); release(ab);
    }else if(r->param==3){
        mlx_array b=make(r->dt,(int[]){bdim},1,r->seeds[1]);
        mlx_array av=mlx_array_new(), bv=mlx_array_new();
        OK(mlx_slice(&av,a,(int[]){0},1,(int[]){r->dims[0]},1,(int[]){2},1,s));
        OK(mlx_slice(&bv,b,(int[]){bdim-1},1,(int[]){-bdim-1},1,(int[]){-1},1,s));
        RUN(mlx_outer(&y,av,bv,s));
        release(bv); release(av); release(b);
    }else if(r->param==4){
        mlx_array ea=mlx_array_new_data((double[]){0},(int[]){0},1,r->dt);
        mlx_array b=make(r->dt,(int[]){bdim},1,r->seeds[1]);
        RUN_EMPTY(mlx_outer(&y,ea,b,s));
        release(b); release(ea);
    }else{
        mlx_array eb=mlx_array_new_data((double[]){0},(int[]){0},1,r->dt);
        RUN_EMPTY(mlx_outer(&y,a,eb,s));
        release(eb);
    }
    release(a);
}
static void f_outer_refusals(const row *r) {
    mlx_array a2=in(r,0);
    mlx_array v1=RAMP(r->dt,11,4);
    mlx_array sc=mlx_array_new_data((float[]){2.0f},(int[]){0},0,MLX_FLOAT32);
    mlx_array out=mlx_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[4];
    refused[0]=mlx_outer(&out,a2,v1,s)!=0;
    refused[1]=mlx_outer(&out,v1,a2,s)!=0;
    refused[2]=mlx_outer(&out,sc,v1,s)!=0;
    refused[3]=mlx_outer(&out,v1,sc,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,4);
    release(out); release(sc); release(v1); release(a2);
}
static void f_meshgrid_op(const row *r) {
    mlx_array a=in(r,0);
    int bdim=r->dims[0]+2;
    mlx_array b=make(r->dt,(int[]){bdim},1,r->seeds[1]);
    if(r->param==12){
        mlx_vector_array empty_in=mlx_vector_array_new(), outv=mlx_vector_array_new();
        OK(mlx_meshgrid(&outv,empty_in,false,"xy",s));
        int32_t checks[2];
        checks[0]=(int32_t)(mlx_vector_array_size(outv)==0);
        mlx_vector_array two_in=mlx_vector_array_new_data((mlx_array[]){a,b},2);
        mlx_set_error_handler(ignore_error,NULL,NULL);
        checks[1]=(int32_t)(mlx_meshgrid(&outv,two_in,false,"bad",s)!=0);
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,checks,2);
        mlx_vector_array_free(two_in); mlx_vector_array_free(outv); mlx_vector_array_free(empty_in);
        release(b); release(a);
        return;
    }
    mlx_vector_array outv=mlx_vector_array_new();
    if(r->param<=5){
        mlx_vector_array inv=mlx_vector_array_new_data((mlx_array[]){a,b},2);
        const char *idx=(r->param==2 || r->param==3)?"ij":"xy";
        bool sparse=(r->param==4 || r->param==5);
        OK(mlx_meshgrid(&outv,inv,sparse,idx,s));
        RUN(mlx_vector_array_get(&y,outv,(size_t)(r->param&1)));
        mlx_vector_array_free(inv);
    }else if(r->param<=8){
        mlx_array c=make(r->dt,(int[]){r->dims[0]+1},1,r->seeds[0]+3);
        mlx_vector_array inv=mlx_vector_array_new_data((mlx_array[]){a,b,c},3);
        OK(mlx_meshgrid(&outv,inv,false,"xy",s));
        RUN(mlx_vector_array_get(&y,outv,(size_t)(r->param-6)));
        mlx_vector_array_free(inv); release(c);
    }else if(r->param==9){
        mlx_vector_array inv=mlx_vector_array_new_data((mlx_array[]){a},1);
        OK(mlx_meshgrid(&outv,inv,false,"xy",s));
        RUN(mlx_vector_array_get(&y,outv,0));
        mlx_vector_array_free(inv);
    }else if(r->param==10){
        mlx_array m2=RAMP(r->dt,19,2,2);
        mlx_array sc=mlx_array_new_data((float[]){7.0f},(int[]){0},0,MLX_FLOAT32);
        mlx_vector_array inv=mlx_vector_array_new_data((mlx_array[]){m2,sc},2);
        OK(mlx_meshgrid(&outv,inv,false,"xy",s));
        RUN(mlx_vector_array_get(&y,outv,0));
        mlx_vector_array_free(inv); release(sc); release(m2);
    }else{
        mlx_array ai=make(MLX_INT32,r->dims,1,r->seeds[0]);
        mlx_array bf=make(MLX_FLOAT32,(int[]){bdim},1,r->seeds[1]);
        mlx_vector_array inv=mlx_vector_array_new_data((mlx_array[]){ai,bf},2);
        OK(mlx_meshgrid(&outv,inv,false,"ij",s));
        RUN(mlx_vector_array_get(&y,outv,0));
        mlx_vector_array_free(inv); release(bf); release(ai);
    }
    mlx_vector_array_free(outv);
    release(b); release(a);
}
static void f_repeat_flat(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_repeat(&y,x,3,s));
    else if(r->param==1) RUN(mlx_repeat(&y,x,1,s));
    else if(r->param==2) RUN_EMPTY(mlx_repeat(&y,x,0,s));
    else if(r->param==3){
        mlx_array sc=mlx_array_new_data((float[]){4.25f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_repeat(&y,sc,4,s));
        release(sc);
    }else if(r->param==4){
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose(&xt,x,s));
        RUN(mlx_repeat(&y,xt,2,s));
        release(xt);
    }else if(r->param==5){
        mlx_array empty=mlx_array_new_data((double[]){0},(int[]){0,3},2,r->dt);
        RUN_EMPTY(mlx_repeat(&y,empty,3,s));
        release(empty);
    }else{
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[1]={mlx_repeat(&out,x,-1,s)!=0};
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,1);
        release(out);
    }
    release(x);
}
static void f_tril_op(const row *r) { mlx_array x=in(r,0); RUN(mlx_tril(&y,x,r->param-10,s)); release(x); }
static void f_triu_op(const row *r) { mlx_array x=in(r,0); RUN(mlx_triu(&y,x,r->param-10,s)); release(x); }
static void f_tri_edge(const row *r) {
    note_input(r,r->dt);
    if(r->param==0 || r->param==1){
        const float vals[9]={-0.0f,NAN,2.0f,NAN,3.0f,-0.0f,4.0f,-0.0f,NAN};
        mlx_array x=mlx_array_new_data(vals,(int[]){3,3},2,MLX_FLOAT32);
        if(r->param==0) RUN(mlx_tril(&y,x,0,s));
        else RUN(mlx_triu(&y,x,0,s));
        release(x);
    }else if(r->param==2){
        mlx_array empty=mlx_array_new_data((double[]){0},(int[]){0,4},2,r->dt);
        RUN_EMPTY(mlx_tril(&y,empty,0,s));
        release(empty);
    }else if(r->param==3){
        mlx_array empty=mlx_array_new_data((double[]){0},(int[]){4,0},2,r->dt);
        RUN_EMPTY(mlx_triu(&y,empty,0,s));
        release(empty);
    }else{
        mlx_array sc=mlx_array_new_data((float[]){1.0f},(int[]){0},0,MLX_FLOAT32);
        mlx_array v1=RAMP(r->dt,11,4);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[4];
        refused[0]=mlx_tril(&out,sc,0,s)!=0;
        refused[1]=mlx_tril(&out,v1,0,s)!=0;
        refused[2]=mlx_triu(&out,sc,0,s)!=0;
        refused[3]=mlx_triu(&out,v1,0,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,4);
        release(out); release(v1); release(sc);
    }
}
static void f_eye_op(const row *r) {
    note_input(r,r->dt);
    if(r->param==30) RUN_EMPTY(mlx_eye(&y,0,3,0,r->dt,s));
    else if(r->param==31) RUN_EMPTY(mlx_eye(&y,3,0,0,r->dt,s));
    else RUN(mlx_eye(&y,r->dims[0],r->dims[1],r->param-10,r->dt,s));
}
static void f_eye_refusals(const row *r) {
    mlx_array out=mlx_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[3];
    refused[0]=mlx_eye(&out,-1,3,0,MLX_FLOAT32,s)!=0;
    refused[1]=mlx_eye(&out,3,-1,0,MLX_FLOAT32,s)!=0;
    refused[2]=mlx_eye(&out,-1,-1,0,MLX_FLOAT32,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,3);
    release(out);
}
static void f_roll_op(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_roll(&y,x,(int[]){3},1,s));
    else if(r->param==1) RUN(mlx_roll(&y,x,(int[]){-5},1,s));
    else if(r->param==2) RUN(mlx_roll(&y,x,(int[]){2,-5,4},3,s));
    else if(r->param==3) RUN(mlx_roll(&y,x,NULL,0,s));
    else if(r->param==4){
        mlx_array sc=mlx_array_new_data((float[]){5.5f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_roll(&y,sc,(int[]){7},1,s));
        release(sc);
    }else if(r->param==5){
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose(&xt,x,s));
        RUN(mlx_roll(&y,xt,(int[]){2},1,s));
        release(xt);
    }else if(r->param==6) RUN(mlx_roll_axis(&y,x,(int[]){2},1,0,s));
    else if(r->param==7) RUN(mlx_roll_axis(&y,x,(int[]){-7},1,-1,s));
    else if(r->param==8) RUN(mlx_roll_axis(&y,x,(int[]){1,2},2,1,s));
    else if(r->param==9) RUN(mlx_roll_axes(&y,x,(int[]){1,-2},2,(int[]){0,1},2,s));
    else if(r->param==10) RUN(mlx_roll_axes(&y,x,(int[]){2,-1},2,(int[]){1,1},2,s));
    else if(r->param==11) RUN(mlx_roll_axes(&y,x,(int[]){1,-2,99},3,(int[]){0,-1},2,s));
    else if(r->param==12) RUN(mlx_roll_axes(&y,x,NULL,0,NULL,0,s));
    else{
        mlx_array empty=mlx_array_new_data((double[]){0},(int[]){0,3},2,r->dt);
        RUN_EMPTY(mlx_roll_axes(&y,empty,(int[]){1,2},2,(int[]){0,1},2,s));
        release(empty);
    }
    release(x);
}
static void f_roll_refusals(const row *r) {
    mlx_array x=in(r,0);
    mlx_array sc=mlx_array_new_data((float[]){1.0f},(int[]){0},0,MLX_FLOAT32);
    mlx_array out=mlx_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[4];
    refused[0]=mlx_roll_axes(&out,x,(int[]){1},1,(int[]){0,1},2,s)!=0;
    refused[1]=mlx_roll_axis(&out,x,(int[]){1},1,5,s)!=0;
    refused[2]=mlx_roll_axes(&out,x,(int[]){1,1},2,(int[]){0,-5},2,s)!=0;
    refused[3]=mlx_roll_axis(&out,sc,(int[]){1},1,0,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,4);
    release(out); release(sc); release(x);
}
static void f_argmax_flat(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_argmax(&y,x,false,s));
    else if(r->param==1) RUN(mlx_argmax(&y,x,true,s));
    else if(r->param==2){
        mlx_array sc=mlx_array_new_data((float[]){5.0f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_argmax(&y,sc,false,s));
        release(sc);
    }else if(r->param==3){
        mlx_array sc=mlx_array_new_data((float[]){5.0f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_argmax(&y,sc,true,s));
        release(sc);
    }else if(r->param==4){
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose(&xt,x,s));
        RUN(mlx_argmax(&y,xt,false,s));
        release(xt);
    }else{
        mlx_array e2=mlx_array_new_data((double[]){0},(int[]){0,3},2,r->dt);
        mlx_array e1=mlx_array_new_data((double[]){0},(int[]){0},1,r->dt);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[2];
        refused[0]=mlx_argmax(&out,e2,false,s)!=0;
        refused[1]=mlx_argmax(&out,e1,true,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,2);
        release(out); release(e1); release(e2);
    }
    release(x);
}
// Case 2 is the mel-filter call in mlx_audio dsp.py.
static void f_linspace(const row *r) {
    static const double cases[][3]={{0,1,1},{-3.5,7.25,0},{0,8000,1},{2.5,-1,1},{1e-3,0.1,0}};
    const double *c=cases[r->param];
    note_input(r,r->dt);
    if(r->param==0) RUN(mlx_linspace(&y,c[0],c[1],r->dims[0],r->dt,s));
    else RUN(mlx_linspace_endpoint(&y,c[0],c[1],r->dims[0],c[2]!=0,r->dt,s));
}
static void f_thread_local_stream(const row *r) {
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
    mlx_stream_thread_local tls=mlx_stream_thread_local_new(dev),copy=mlx_stream_thread_local_new(dev);
    OK(mlx_stream_thread_local_set(&copy,tls));
    mlx_stream ts=mlx_stream_new();
    OK(mlx_stream_from_thread_local(&ts,copy));
    mlx_array x=in(r,0);
    RUN(mlx_add(&y,x,x,ts));
    release(x);
    OK(mlx_stream_free(ts));
    OK(mlx_stream_thread_local_free(copy));
    OK(mlx_stream_thread_local_free(tls));
    OK(mlx_device_free(dev));
}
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
// floor_divide (the floor of the quotient rounded to the dtype) from other formulas.
static const float fedge[][2]={
    {1e20f,3},{-1e20f,3},{-7.5f,2},{7.5f,-2},{-7.5f,-2},{7.5f,2},{-6,3},{6,-3},{-0.f,2},{0.f,-2},
    {1e30f,1e-30f},{-1e-30f,1e30f},{2,INFINITY},{-2,INFINITY},{5,0},{INFINITY,2},{60000,1e-4f},
    {65504,3},{5.3f,.1f},{-5.5f,2},{255,.9921875f},{1501,1.0009765625f},{1,3},{-1,3}};
static mlx_array make_fedges(const row *r,int k) {
    int n=r->dims[0];
    unsigned char *data=malloc((size_t)n*4);
    for(int i=0;i<n;i++){
        float v=fedge[i%(int)(sizeof fedge/sizeof fedge[0])][k];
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
#define EDGE_FORM(name,make,call) static void name(const row *r){ note_input(r,r->dt); \
    mlx_array x=make(r,0),b=make(r,1); RUN(call); release(x); release(b); }
EDGE_FORM(f_edges_floor_divide,make_edges,mlx_floor_divide(&y,x,b,s))
EDGE_FORM(f_edges_remainder,make_edges,mlx_remainder(&y,x,b,s))
EDGE_FORM(f_edges_power,make_edges,mlx_power(&y,x,b,s))
EDGE_FORM(f_edges_left_shift,make_edges,mlx_left_shift(&y,x,b,s))
EDGE_FORM(f_edges_right_shift,make_edges,mlx_right_shift(&y,x,b,s))
EDGE_FORM(f_fedges_floor_divide,make_fedges,mlx_floor_divide(&y,x,b,s))
EDGE_FORM(f_fedges_remainder,make_fedges,mlx_remainder(&y,x,b,s))
static void f_fedges_sin(const row *r){ note_input(r,r->dt); mlx_array x=make_fedges(r,0); RUN(mlx_sin(&y,x,s)); release(x); }
static void f_fedges_cos(const row *r){ note_input(r,r->dt); mlx_array x=make_fedges(r,0); RUN(mlx_cos(&y,x,s)); release(x); }
static void f_edges_sin(const row *r){ note_input(r,r->dt); mlx_array x=make_edges(r,0); RUN(mlx_sin(&y,x,s)); release(x); }
static void f_edges_cos(const row *r){ note_input(r,r->dt); mlx_array x=make_edges(r,0); RUN(mlx_cos(&y,x,s)); release(x); }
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
static mlx_array make_order_pairs(const row *r,int which) {
    int n=r->dims[0];
    float *vals=malloc((size_t)n*sizeof(float));
    for(int i=0;i<n;i++) vals[i]=which==0?order_val_at(i/9):order_val_at(i%9);
    mlx_array a=make_float_bits(r->dt,r->dims,1,vals,(size_t)n);
    free(vals);
    return a;
}
static void f_order_maximum(const row *r){ note_input(r,r->dt); mlx_array x=make_order_pairs(r,0),b=make_order_pairs(r,1); RUN(mlx_maximum(&y,x,b,s)); release(x); release(b); }
static void f_order_minimum(const row *r){ note_input(r,r->dt); mlx_array x=make_order_pairs(r,0),b=make_order_pairs(r,1); RUN(mlx_minimum(&y,x,b,s)); release(x); release(b); }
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
static void f_bf16_edge_fill(const row *r) {
    static const uint16_t vals[4]={0x3fc0u,0x8000u,0x0000u,0x7fc0u};
    note_input(r,r->dt);
    mlx_array v=mlx_array_new_float(bf16_edge_f32(vals[r->param]));
    RUN(mlx_full(&y,r->dims,r->rank,v,r->dt,s));
    release(v);
}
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
static void f_order_argmax(const row *r) {
    mlx_array x=make_order_argmax_in(r);
    RUN(mlx_argmax_axis(&y,x,1,false,s));
    release(x);
}
static void ignore_error(const char *msg,void *data);
// Argmax coverage across all 12 dtypes, high-precision 64-bit integers (>2^53), strided transpose,
// keepdims, 1D -> 0D scalar output, and empty-array refusal.
// param: 0=last axis, 1=axis 0, 2=axis 1 keepdims, 3=transposed view axis 0,
//        4=i64/u64 high-bit precision (>2^53), 5=empty refusal.
static void f_argmax_stock(const row *r) {
    int p=r->param;
    if(p==4) {
        note_input(r,r->dt);
        if(r->dt==MLX_INT64) {
            int64_t vals[8]={
                ((int64_t)1<<53)+1, ((int64_t)1<<53)+4, ((int64_t)1<<53)+2, ((int64_t)1<<53)+4,
                -((int64_t)1<<53)-5, ((int64_t)1<<53)+1, -1, ((int64_t)1<<53)+1
            };
            mlx_array x=mlx_array_new_data(vals,r->dims,r->rank,MLX_INT64);
            RUN(mlx_argmax_axis(&y,x,1,false,s));
            release(x);
        } else {
            uint64_t vals[8]={
                ((uint64_t)1<<53)+1, ((uint64_t)1<<53)+2, ((uint64_t)1<<53)+5, ((uint64_t)1<<53)+5,
                ((uint64_t)1<<62)+1, ((uint64_t)1<<62)+3, ((uint64_t)1<<62)+2, ((uint64_t)1<<62)+3
            };
            mlx_array x=mlx_array_new_data(vals,r->dims,r->rank,MLX_UINT64);
            RUN(mlx_argmax_axis(&y,x,1,false,s));
            release(x);
        }
        return;
    }
    if(p==5) {
        note_input(r,r->dt);
        int32_t dummy=0;
        int dims0[2]={2,0}, dims1[2]={0,4};
        mlx_array x0=mlx_array_new_data(&dummy,dims0,2,r->dt),out0=mlx_array_new();
        mlx_array x1=mlx_array_new_data(&dummy,dims1,2,r->dt),out1=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t rc[2]={
            mlx_argmax_axis(&out0,x0,1,false,s)!=0?1:0,
            mlx_argmax_axis(&out1,x1,1,false,s)!=0?1:0,
        };
        mlx_set_error_handler(NULL,NULL,NULL);
        release(out0); release(x0); release(out1); release(x1);
        mlx_array y=mlx_array_new_data(rc,(int[]){2},1,MLX_INT32);
        emit(r->id,y); release(y);
        return;
    }
    mlx_array x=in(r,0);
    if(p==3) {
        mlx_array xt=mlx_array_new();
        if(mlx_transpose(&xt,x,s)!=0){fprintf(stderr,"%s: transpose failed\n",r->id);exit(2);}
        RUN(mlx_argmax_axis(&y,xt,0,false,s));
        release(xt);
    } else if(p==2) {
        RUN(mlx_argmax_axis(&y,x,1,true,s));
    } else if(p==1) {
        RUN(mlx_argmax_axis(&y,x,0,false,s));
    } else {
        RUN(mlx_argmax_axis(&y,x,-1,false,s));
    }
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
static void f_order_sort_op(const row *r) {
    mlx_array x=make_order_sort_in(r);
    if(r->param==0) RUN(mlx_argsort_axis(&y,x,1,s));
    else if(r->param==1) RUN(mlx_sort_axis(&y,x,1,s));
    else RUN(mlx_topk_axis(&y,x,2,1,s));
    release(x);
}
static void f_order_categorical_nan(const row *r) {
    note_input(r,r->dt);
    static const float vals[12]={1.f,NAN,2.f,0.f, NAN,1.f,2.f,0.f, 1.f,2.f,NAN,0.f};
    mlx_array x=make_float_bits(r->dt,r->dims,2,vals,12),key=mlx_array_new();
    OK(mlx_random_key(&key,42));
    RUN(mlx_random_categorical(&y,x,-1,key,s));
    release(x); release(key);
}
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
static void f_split_stack(const row *r) { split_form(r,true); }
static void f_pad(const row *r) {
    mlx_array x=in(r,0),low=mlx_array_new_float(.25f);
    RUN(mlx_pad(&y,x,axis1,1,(int[]){1},1,(int[]){2},1,low,"constant",s));
    release(x); release(low);
}
// param: 0=2D multi-axis edge pad, 1=3D negative-axis edge pad, 2=transposed 2D edge pad.
static void f_pad_edge(const row *r) {
    mlx_array x=in(r,0),low=mlx_array_new_float(.25f);
    if(r->param==0){
        RUN(mlx_pad(&y,x,(int[]){0,1},2,(int[]){1,2},2,(int[]){1,1},2,low,"edge",s));
    }else if(r->param==1){
        RUN(mlx_pad(&y,x,(int[]){-1,0},2,(int[]){2,1},2,(int[]){1,2},2,low,"edge",s));
    }else{
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose_axes(&xt,x,(int[]){1,0},2,s));
        RUN(mlx_pad(&y,xt,(int[]){0,1},2,(int[]){2,1},2,(int[]){1,3},2,low,"edge",s));
        release(xt);
    }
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

static void f_slice_dynamic(const row *r) {
    mlx_array x=signed_in(r,0);
    if(r->param==0){
        mlx_array st=mlx_array_new_data((int32_t[]){5},(int[]){1},1,MLX_INT32);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){0},1,(int[]){6},1,s));
        release(st);
    }else if(r->param==1){
        mlx_array st=mlx_array_new_data((int64_t[]){2,3},(int[]){2},1,MLX_INT64);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){0,1},2,(int[]){3,4},2,s));
        release(st);
    }else if(r->param==2){
        mlx_array st=mlx_array_new_data((int16_t[]){2},(int[]){1},0,MLX_INT16);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){-2},1,(int[]){3,8},2,s));
        release(st);
    }else if(r->param==3){
        mlx_array st=mlx_array_new_data((uint8_t[]){0},(int[]){0},1,MLX_UINT8);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){0},0,(int[]){3,5},2,s));
        release(st);
    }else if(r->param==4){
        mlx_array xt=mlx_array_new(), st_raw=mlx_array_new_data((uint32_t[]){1,9,2,8},(int[]){4},1,MLX_UINT32), st=mlx_array_new();
        OK(mlx_transpose_axes(&xt,x,(int[]){1,0},2,s));
        OK(mlx_slice(&st,st_raw,(int[]){0},1,(int[]){4},1,(int[]){2},1,s));
        RUN(mlx_slice_dynamic(&y,xt,st,(int[]){0,1},2,(int[]){4,3},2,s));
        release(st); release(st_raw); release(xt);
    }else if(r->param==5){
        mlx_array st=mlx_array_new_data((uint64_t[]){1,2},(int[]){2},1,MLX_UINT64);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){0,2},2,(int[]){2,5,4},3,s));
        release(st);
    }else if(r->param==6){
        mlx_array xt=mlx_array_new(), st=mlx_array_new_data((int8_t[]){1,2,1,2},(int[]){4},1,MLX_INT8);
        OK(mlx_transpose_axes(&xt,x,(int[]){0,2,1,3},4,s));
        RUN(mlx_slice_dynamic(&y,xt,st,(int[]){0,1,2,3},4,(int[]){1,2,2,2},4,s));
        release(st); release(xt);
    }else if(r->param==7){
        mlx_array st=mlx_array_new_data((uint16_t[]){2},(int[]){1},1,MLX_UINT16);
        RUN_EMPTY(mlx_slice_dynamic(&y,x,st,(int[]){0},1,(int[]){0,4},2,s));
        release(st);
    }else if(r->param==8){
        mlx_array st=mlx_array_new_data((int32_t[]){2,1},(int[]){2},1,MLX_INT32);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){1,0},2,(int[]){4,5},2,s));
        release(st);
    }else{
        mlx_array st=mlx_array_new_data((int32_t[]){2,1},(int[]){2},1,MLX_INT32);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){0,1},2,(int[]){3,4},2,s));
        release(st);
    }
    release(x);
}

static void f_slice_update_dynamic_ext(const row *r) {
    if(r->param==4){
        note_input(r,r->dt);
        mlx_array sc=make_with(r->dt,(int[]){1},0,r->seeds[0],signed_value), src=mlx_array_new();
        OK(mlx_broadcast_to(&src,sc,r->dims,r->rank,s));
        mlx_array upd=make_with(r->dt,(int[]){2,3},2,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((uint32_t[]){1,2},(int[]){2},1,MLX_UINT32);
        RUN(mlx_slice_update_dynamic(&y,src,upd,st,(int[]){0,1},2,s));
        release(st); release(upd); release(src); release(sc);
        return;
    }
    if(r->param==5){
        note_input(r,r->dt);
        mlx_array row_v=make_with(r->dt,(int[]){r->dims[1]},1,r->seeds[0],signed_value), src=mlx_array_new();
        OK(mlx_broadcast_to(&src,row_v,r->dims,r->rank,s));
        mlx_array upd=make_with(r->dt,(int[]){2,3},2,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((uint16_t[]){3,2},(int[]){2},1,MLX_UINT16);
        RUN(mlx_slice_update_dynamic(&y,src,upd,st,(int[]){0,1},2,s));
        release(st); release(upd); release(src); release(row_v);
        return;
    }
    mlx_array x=signed_in(r,0);
    if(r->param==0){
        mlx_array upd=make_with(r->dt,(int[]){5},1,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((int32_t[]){4},(int[]){1},1,MLX_INT32);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){0},1,s));
        release(st); release(upd);
    }else if(r->param==1){
        mlx_array xt=mlx_array_new(), u_raw=make_with(r->dt,(int[]){3,4},2,r->seeds[1],signed_value), ut=mlx_array_new();
        mlx_array st_raw=mlx_array_new_data((int64_t[]){2,9,1,8},(int[]){4},1,MLX_INT64), st=mlx_array_new();
        OK(mlx_transpose_axes(&xt,x,(int[]){1,0},2,s));
        OK(mlx_transpose_axes(&ut,u_raw,(int[]){1,0},2,s));
        OK(mlx_slice(&st,st_raw,(int[]){0},1,(int[]){4},1,(int[]){2},1,s));
        RUN(mlx_slice_update_dynamic(&y,xt,ut,st,(int[]){0,1},2,s));
        release(st); release(st_raw); release(ut); release(u_raw); release(xt);
    }else if(r->param==2){
        mlx_array upd=make_with(r->dt,(int[]){1},0,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((uint8_t[]){2},(int[]){1},0,MLX_UINT8);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){-2},1,s));
        release(st); release(upd);
    }else if(r->param==3){
        mlx_array upd=make_with(r->dt,(int[]){3},1,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((int16_t[]){2},(int[]){1},1,MLX_INT16);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){1},1,s));
        release(st); release(upd);
    }else if(r->param==6){
        mlx_array xt=mlx_array_new(), upd=make_with(r->dt,(int[]){1,2,2,2},4,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((int8_t[]){1,2,1,2},(int[]){4},1,MLX_INT8);
        OK(mlx_transpose_axes(&xt,x,(int[]){0,2,1,3},4,s));
        RUN(mlx_slice_update_dynamic(&y,xt,upd,st,(int[]){0,1,2,3},4,s));
        release(st); release(upd); release(xt);
    }else if(r->param==7){
        mlx_array upd=make_with(MLX_INT32,(int[]){2,3},2,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((uint64_t[]){1,3},(int[]){2},1,MLX_UINT64);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){0,1},2,s));
        release(st); release(upd);
    }else if(r->param==8){
        mlx_array upd=make_with(r->dt,(int[]){0,4},2,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((int32_t[]){1},(int[]){1},1,MLX_INT32);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){0},1,s));
        release(st); release(upd);
    }else{
        mlx_array upd=make_with(r->dt,(int[]){3,4},2,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((int32_t[]){0},(int[]){0},1,MLX_INT32);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){0},0,s));
        release(st); release(upd);
    }
    release(x);
}

static void f_slice_dynamic_refusals(const row *r) {
    mlx_array src=in(r,0), out=mlx_array_new();
    mlx_array upd=make(r->dt,(int[]){1,2},2,r->seeds[1]);
    mlx_array upd_big1=make(r->dt,(int[]){9},1,r->seeds[1]);
    mlx_array upd_big2=make(r->dt,(int[]){1,9},2,r->seeds[1]);
    mlx_array st1=mlx_array_new_data((int32_t[]){1},(int[]){1},1,MLX_INT32);
    mlx_array st2=mlx_array_new_data((int32_t[]){1,0},(int[]){2},1,MLX_INT32);
    mlx_array st3=mlx_array_new_data((int32_t[]){1,0,0},(int[]){3},1,MLX_INT32);
    mlx_array st_f=mlx_array_new_data((float[]){1.0f},(int[]){1},1,MLX_FLOAT32);
    mlx_array st_b=mlx_array_new_data((bool[]){true},(int[]){1},1,MLX_BOOL);
    mlx_array st_2d=mlx_array_new_data((int32_t[]){1},(int[]){1,1},2,MLX_INT32);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[14];
    refused[0]=mlx_slice_dynamic(&out,src,st3,(int[]){0,0,0},3,(int[]){1,1},2,s)!=0;
    refused[1]=mlx_slice_dynamic(&out,src,st2,(int[]){0},1,(int[]){1,1},2,s)!=0;
    refused[2]=mlx_slice_dynamic(&out,src,st1,(int[]){3},1,(int[]){1,1},2,s)!=0;
    refused[3]=mlx_slice_dynamic(&out,src,st2,(int[]){0,0},2,(int[]){1,1},2,s)!=0;
    refused[4]=mlx_slice_dynamic(&out,src,st1,(int[]){0},1,(int[]){2,9},2,s)!=0;
    refused[5]=mlx_slice_dynamic(&out,src,st_f,(int[]){0},1,(int[]){1,1},2,s)!=0;
    refused[6]=mlx_slice_dynamic(&out,src,st_b,(int[]){0},1,(int[]){1,1},2,s)!=0;
    refused[7]=mlx_slice_dynamic(&out,src,st_2d,(int[]){0},1,(int[]){1,1},2,s)!=0;
    refused[8]=mlx_slice_update_dynamic(&out,src,upd,st3,(int[]){0,0,0},3,s)!=0;
    refused[9]=mlx_slice_update_dynamic(&out,src,upd,st2,(int[]){0},1,s)!=0;
    refused[10]=mlx_slice_update_dynamic(&out,src,upd,st1,(int[]){3},1,s)!=0;
    refused[11]=mlx_slice_update_dynamic(&out,src,upd,st2,(int[]){0,0},2,s)!=0;
    refused[12]=mlx_slice_update_dynamic(&out,src,upd_big1,st1,(int[]){0},1,s)!=0;
    refused[13]=mlx_slice_update_dynamic(&out,src,upd_big2,st1,(int[]){0},1,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,14);
    release(st_2d); release(st_b); release(st_f); release(st3); release(st2); release(st1);
    release(upd_big2); release(upd_big1); release(upd); release(out); release(src);
}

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
static void f_random_normal_affine(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_normal(&y,r->dims,r->rank,r->dt,-1.25f,2.5f,key,s));
    release(key);
}
static void f_random_normal_loc_scale(const row *r) {
    static const float cases[][2]={{.25f,1},{0,1.5f},{-2,.3f}};
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_normal(&y,r->dims,r->rank,r->dt,cases[r->param][0],cases[r->param][1],key,s));
    release(key);
}
static void f_random_normal_broadcast(const row *r) {
    mlx_array key=key_of(r->seeds[0]),loc=mlx_array_new(),scale=mlx_array_new();
    switch(r->param){
        case 1: release(loc); loc=mlx_array_new_float(.25f); break;
        case 2: release(scale); scale=mlx_array_new_float(1.5f); break;
        case 3: release(loc); release(scale);
                loc=make(r->dt,&r->dims[1],1,r->seeds[1]); scale=mlx_array_new_float(.3f); break;
        case 4: { release(loc); release(scale);
                  scale=make(r->dt,(int[]){r->dims[0],1},2,r->seeds[1]);
                  uint16_t bits=bf16_bits(-2.f);
                  loc=mlx_array_new_data(&bits,(int[]){1},0,MLX_BFLOAT16); break; }
    }
    RUN(mlx_random_normal_broadcast(&y,r->dims,r->rank,r->dt,loc,scale,key,s));
    release(key); release(loc); release(scale);
}
static void ignore_error(const char *msg,void *data);
static void f_random_normal_refusals(const row *r) {
    note_input(r,r->dt); // the requested dtype and shape
    mlx_array key=key_of(r->seeds[0]),out=mlx_array_new();
    mlx_array bad_loc=make(r->dt,(int[]){r->dims[1]+1},1,r->seeds[0]);
    mlx_array bad_scale=make(r->dt,(int[]){1,r->dims[0],r->dims[1]},3,r->seeds[0]);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[4];
    refused[0]=mlx_random_normal_broadcast(&out,r->dims,r->rank,r->dt,bad_loc,none,key,s)!=0;
    refused[1]=mlx_random_normal_broadcast(&out,r->dims,r->rank,r->dt,none,bad_scale,key,s)!=0;
    refused[2]=mlx_random_normal_broadcast(&out,r->dims,r->rank,MLX_INT32,none,none,key,s)!=0;
    refused[3]=mlx_random_normal(&out,r->dims,r->rank,MLX_INT32,0,1,key,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,4);
    release(key); release(out); release(bad_loc); release(bad_scale);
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
// #1369 random.cpp extensions: 0=bernoulli(scalar p), 1=bernoulli(array p), 2=gumbel, 3=laplace,
// 4=truncated_normal, 5=permutation_arange, 6=permutation(axis=0), 7=permutation(axis=1).
static void f_random_ext_1369(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    int p=r->param;
    if(p==0) {
        note_input(r,r->dt);
        mlx_array prob=mlx_array_new_float(0.35f), prob_dt=mlx_array_new();
        OK(mlx_astype(&prob_dt,prob,r->dt,s));
        RUN(mlx_random_bernoulli(&y,prob_dt,r->dims,(size_t)r->rank,key,s));
        release(prob); release(prob_dt);
    } else if(p==1) {
        note_input(r,r->dt);
        float pv[4]={0.0f,0.25f,0.75f,1.0f};
        mlx_array p0=mlx_array_new_data(pv,(int[]){1,4},2,MLX_FLOAT32), pd=mlx_array_new();
        OK(mlx_astype(&pd,p0,r->dt,s));
        RUN(mlx_random_bernoulli(&y,pd,r->dims,(size_t)r->rank,key,s));
        release(p0); release(pd);
    } else if(p==2) {
        RUN(mlx_random_gumbel(&y,r->dims,(size_t)r->rank,r->dt,key,s));
    } else if(p==3) {
        RUN(mlx_random_laplace(&y,r->dims,(size_t)r->rank,r->dt,0.5f,2.0f,key,s));
    } else if(p==4) {
        mlx_array lo=mlx_array_new_float(-1.25f), hi=mlx_array_new_float(1.75f);
        RUN(mlx_random_truncated_normal(&y,lo,hi,r->dims,(size_t)r->rank,r->dt,key,s));
        release(lo); release(hi);
    } else if(p==5) {
        RUN(mlx_random_permutation_arange(&y,r->dims[0],key,s));
    } else {
        mlx_array x=in(r,1);
        RUN(mlx_random_permutation(&y,x,p==6?0:1,key,s));
        release(x);
    }
    release(key);
}
// #1369 ops.cpp misc compositions:
// 0=identity, 1=full_like(scalar), 2=full_like(bcast), 3=concatenate(no-axis), 4=stack(no-axis),
// 5=unstack(no-axis), 6=unstack_axis(-1), 7=pad_symmetric(constant), 8=pad_symmetric(edge),
// 9=isclose(equal_nan=false, edge inf/nan), 10=isclose(equal_nan=true),
// 11=allclose(false), 12=allclose(true), 13=count_nonzero, 14=count_nonzero_axis,
// 15=count_nonzero_axes, 16=number_of_elements(normal), 17=number_of_elements(inverted).
static void f_ops_misc_1369(const row *r) {
    int p=r->param;
    if(p==0) {
        RUN(mlx_identity(&y,r->dims[0],r->dt,s));
    } else if(p==1||p==2) {
        mlx_array a=in(r,0);
        mlx_array v=(p==1)?mlx_array_new_float(3.25f):RAMP(MLX_FLOAT32,r->seeds[1],1,r->dims[r->rank-1]);
        RUN(mlx_full_like(&y,a,v,r->dt,s));
        release(a); release(v);
    } else if(p==3||p==4) {
        mlx_array a=in(r,0), b=in(r,1);
        mlx_vector_array vec=mlx_vector_array_new_data((mlx_array[]){a,b},2);
        if(p==3) RUN(mlx_concatenate(&y,vec,s));
        else RUN(mlx_stack(&y,vec,s));
        OK(mlx_vector_array_free(vec));
        release(a); release(b);
    } else if(p==5||p==6) {
        mlx_array a=in(r,0);
        mlx_vector_array out=mlx_vector_array_new();
        if(p==5) OK(mlx_unstack(&out,a,s));
        else OK(mlx_unstack_axis(&out,a,-1,s));
        RUN(mlx_vector_array_get(&y,out,p==5?0:1));
        OK(mlx_vector_array_free(out));
        release(a);
    } else if(p==7||p==8) {
        mlx_array a=in(r,0), pv=mlx_array_new_float(-2.0f);
        RUN(mlx_pad_symmetric(&y,a,2,pv,p==7?"constant":"edge",s));
        release(a); release(pv);
    } else if(p>=9&&p<=12) {
        note_input(r,r->dt);
        if(r->dt==MLX_INT32) {
            int32_t ad[6]={0,1,2,100,1000,10000}, bd[6]={0,1,3,100,1000,10001};
            mlx_array a=mlx_array_new_data(ad,(int[]){2,3},2,MLX_INT32), b=mlx_array_new_data(bd,(int[]){2,3},2,MLX_INT32);
            if(p<=10) RUN(mlx_isclose(&y,a,b,1e-5,1e-8,p==10,s));
            else RUN(mlx_allclose(&y,a,b,1e-5,1e-8,p==12,s));
            release(a); release(b);
        } else {
            float inf=1.0f/0.0f, nanv=0.0f/0.0f;
            float ad[8]={1.0f,1.000001f,2.0f,inf,-inf,inf,nanv,0.0f};
            float bd[8]={1.0f,1.0f,     2.5f,inf,-inf,-inf,nanv,1e-9f};
            mlx_array a0=mlx_array_new_data(ad,(int[]){2,4},2,MLX_FLOAT32), b0=mlx_array_new_data(bd,(int[]){2,4},2,MLX_FLOAT32);
            mlx_array a=mlx_array_new(), b=mlx_array_new();
            OK(mlx_astype(&a,a0,r->dt,s)); OK(mlx_astype(&b,b0,r->dt,s));
            if(p<=10) RUN(mlx_isclose(&y,a,b,1e-4,1e-6,p==10,s));
            else RUN(mlx_allclose(&y,a,b,1e-4,1e-6,p==12,s));
            release(a0); release(b0); release(a); release(b);
        }
    } else if(p>=13&&p<=15) {
        mlx_array a0=in(r,0), zero=mlx_array_new_int(0), mask=mlx_array_new(), a=mlx_array_new();
        mlx_array zdt=mlx_array_new(); OK(mlx_astype(&zdt,zero,r->dt,s));
        // Zero out ~half the elements so count_nonzero exercises both zero and nonzero.
        mlx_array thr=mlx_array_new_float(0.0f), thr_dt=mlx_array_new();
        OK(mlx_astype(&thr_dt,thr,r->dt,s));
        OK(mlx_greater(&mask,a0,thr_dt,s));
        OK(mlx_where(&a,mask,a0,zdt,s));
        if(p==13) RUN(mlx_count_nonzero(&y,a,false,s));
        else if(p==14) RUN(mlx_count_nonzero_axis(&y,a,1,true,s));
        else RUN(mlx_count_nonzero_axes(&y,a,(int[]){0,2},2,false,s));
        release(a0); release(zero); release(zdt); release(thr); release(thr_dt); release(mask); release(a);
    } else {
        mlx_array a=in(r,0);
        int ax[2]={0,2};
        RUN(mlx_number_of_elements(&y,a,ax,2,p==17,p==17?MLX_FLOAT32:r->dt,s));
        release(a);
    }
}
// #1369 window functions: 0=bartlett, 1=hanning, 2=hamming, 3=blackman, 4=bartlett(0).
static void f_windows_1369(const row *r) {
    int p=r->param;
    if(p==4) { RUN_EMPTY(mlx_bartlett(&y,0,s)); return; }
    int M=r->dims[0];
    if(p==0) RUN(mlx_bartlett(&y,M,s));
    else if(p==1) RUN(mlx_hanning(&y,M,s));
    else if(p==2) RUN(mlx_hamming(&y,M,s));
    else RUN(mlx_blackman(&y,M,s));
}
// #1369 tensor/contraction ops:
// 0=kron, 1=tensordot, 2=tensordot_axis, 3=inner, 4=vecdot,
// 5=einsum("ij,jk->ik"), 6=einsum("bij,bjk->bik"), 7=einsum("ii->i"),
// 8=einsum("...ij,...jk->...ik"), 9=einsum("ij,jk,kl->il"), 10=einsum("ij,kj").
static void f_tensor_ops_1369(const row *r) {
    int p=r->param;
    if(p==0) {
        mlx_array a=in(r,0), b=RAMP(r->dt,r->seeds[1],2,3);
        RUN(mlx_kron(&y,a,b,s));
        release(a); release(b);
    } else if(p==1) {
        mlx_array a=in(r,0), b=RAMP(r->dt,r->seeds[1],r->dims[1],r->dims[2],5);
        RUN(mlx_tensordot(&y,a,b,(int[]){1,2},2,(int[]){0,1},2,s));
        release(a); release(b);
    } else if(p==2) {
        mlx_array a=in(r,0), b=RAMP(r->dt,r->seeds[1],r->dims[1],r->dims[2],5);
        RUN(mlx_tensordot_axis(&y,a,b,2,s));
        release(a); release(b);
    } else if(p==3) {
        mlx_array a=in(r,0), b=RAMP(r->dt,r->seeds[1],4,r->dims[1]);
        RUN(mlx_inner(&y,a,b,s));
        release(a); release(b);
    } else if(p==4) {
        mlx_array a=in(r,0), b=in(r,1);
        RUN(mlx_vecdot(&y,a,b,-1,s));
        release(a); release(b);
    } else if(p==5||p==10) {
        mlx_array a=in(r,0), b=RAMP(r->dt,r->seeds[1],p==5?r->dims[1]:5,p==5?5:r->dims[1]);
        mlx_vector_array ops=mlx_vector_array_new_data((mlx_array[]){a,b},2);
        RUN(mlx_einsum(&y,p==5?"ij,jk->ik":"ij,kj",ops,s));
        OK(mlx_vector_array_free(ops));
        release(a); release(b);
    } else if(p==6||p==8) {
        mlx_array a=in(r,0), b=RAMP(r->dt,r->seeds[1],r->dims[0],r->dims[2],5);
        mlx_vector_array ops=mlx_vector_array_new_data((mlx_array[]){a,b},2);
        RUN(mlx_einsum(&y,p==6?"bij,bjk->bik":"...ij,...jk->...ik",ops,s));
        OK(mlx_vector_array_free(ops));
        release(a); release(b);
    } else if(p==7) {
        mlx_array a=in(r,0);
        mlx_vector_array ops=mlx_vector_array_new_data((mlx_array[]){a},1);
        RUN(mlx_einsum(&y,"ii->i",ops,s));
        OK(mlx_vector_array_free(ops));
        release(a);
    } else {
        mlx_array a=in(r,0), b=RAMP(r->dt,r->seeds[1],r->dims[1],6), c=RAMP(r->dt,r->seeds[0]+r->seeds[1],6,4);
        mlx_vector_array ops=mlx_vector_array_new_data((mlx_array[]){a,b,c},3);
        RUN(mlx_einsum(&y,"ij,jk,kl->il",ops,s));
        OK(mlx_vector_array_free(ops));
        release(a); release(b); release(c);
    }
}
// #1369 unique: 0=vals(default fill), 1=vals(custom fill), 2=return_index, 3=return_inverse, 4=return_counts, 5=all(counts).
static void f_unique_1369(const row *r) {
    int p=r->param;
    note_input(r,r->dt);
    int32_t d[8]={5,2,5,1,2,5,3,1};
    mlx_array a0=mlx_array_new_data(d,(int[]){2,4},2,MLX_INT32), a=mlx_array_new();
    OK(mlx_astype(&a,a0,r->dt,s));
    mlx_array fv=(p==1)?mlx_array_new_int(-9):none;
    mlx_vector_array out=mlx_vector_array_new();
    bool ri=(p==2||p==5), rinv=(p==3||p==5), rc=(p==4||p==5);
    OK(mlx_unique(&out,a,6,ri,rinv,rc,fv,s));
    size_t pick=(p<=1)?0:(p==5?3:1);
    RUN(mlx_vector_array_get(&y,out,pick));
    OK(mlx_vector_array_free(out));
    release(a0); release(a);
    if(p==1) release(fv);
}
static mlx_array make_la_mat(mlx_dtype dt,const double *vals,const int *dims,int rank) {
    size_t n=1; for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    if(dt==MLX_FLOAT64) return mlx_array_new_data(vals,dims,rank,MLX_FLOAT64);
    float tmp[64];
    for(size_t i=0;i<n;i++) tmp[i]=(float)vals[i];
    return mlx_array_new_data(tmp,dims,rank,MLX_FLOAT32);
}
static mlx_array make_la_c64_herm(void) {
    // 3x3 Hermitian positive-definite matrix (re,im interleaved)
    const float v[18]={
        4.0f, 0.0f,  1.0f,-0.5f,  0.5f, 0.25f,
        1.0f, 0.5f,  5.0f, 0.0f,  0.75f,-0.5f,
        0.5f,-0.25f, 0.75f, 0.5f, 6.0f, 0.0f
    };
    return mlx_array_new_data(v,(int[]){3,3},2,MLX_COMPLEX64);
}
static mlx_array make_la_c64_gen(void) {
    const float v[18]={
        2.5f, 0.5f, -1.0f, 0.25f, 0.5f,-0.75f,
        0.75f,-0.5f, 3.0f, 1.0f, -0.25f, 0.5f,
       -0.5f, 0.25f, 1.25f,-0.5f, 4.0f,-0.25f
    };
    return mlx_array_new_data(v,(int[]){3,3},2,MLX_COMPLEX64);
}
// #1369 CPU linalg ops (f32 / f64 / complex64):
// 0=cholesky(L), 1=cholesky(U), 2=cholesky_inv(L), 3=cholesky_inv(U),
// 4=inv, 5=tri_inv(L), 6=tri_inv(U), 7=qr(Q), 8=qr(R), 9=qr_wide(R),
// 10=lu_factor(LU), 11=lu_factor(piv), 12=lu(P), 13=lu(L), 14=lu(U),
// 15=svd(S_only), 16=svd(U), 17=svd(S), 18=svd(Vt),
// 19=eigh(vals,L), 20=eigh(vecs,L), 21=eigh(vals,U), 22=eigvalsh(L),
// 23=eig(vals), 24=eig(vecs), 25=eigvals,
// 26=pinv(4x3), 27=solve_tri(L,2D), 28=solve_tri(U,1D), 29=solve(2D), 30=solve(1D),
// 31=det(2x2), 32=det(3x3), 33=det(4x4), 34=slogdet_sign(4x4), 35=slogdet_log(4x4),
// 36=slogdet_singular(log), 37=norm_mat(ord=2), 38=norm_mat(ord=-2), 39=norm_matrix("nuc"),
// 40=svd_c64(U), 41=eigh_c64(vecs), 42=eigvalsh_c64, 43=eig_c64(vecs), 44=eigvals_c64.
static void f_linalg_cpu_1369(const row *r) {
    static const double spd4[16]={
        4.0, 1.0, 0.5, 0.25,
        1.0, 5.0, 0.75, 0.5,
        0.5, 0.75, 6.0, 1.0,
        0.25, 0.5, 1.0, 7.0
    };
    static const double gen4[16]={
        3.5, 1.25,-0.5, 0.75,
       -1.0, 4.25, 1.5,-0.25,
        0.5,-0.75, 5.0, 1.25,
        0.25, 1.0,-1.25, 3.75
    };
    static const double low4[16]={
        2.0, 0.0, 0.0, 0.0,
        0.5, 3.0, 0.0, 0.0,
       -0.25, 0.75, 2.5, 0.0,
        1.0,-0.5, 0.25, 4.0
    };
    static const double up4[16]={
        2.0, 0.5,-0.25, 1.0,
        0.0, 3.0, 0.75,-0.5,
        0.0, 0.0, 2.5, 0.25,
        0.0, 0.0, 0.0, 4.0
    };
    static const double rect43[12]={
        1.5,-0.5, 2.0,
        0.25, 3.0,-1.0,
       -2.0, 1.25, 0.75,
        0.5, 0.75, 2.5
    };
    static const double rhs42[8]={1.0,-2.0, 3.5, 0.5,-1.25, 2.25, 0.75,-0.5};
    static const double rhs4[4]={1.5,-2.5, 3.0, 0.75};
    static const double sing4[16]={
        1.0, 2.0, 3.0, 4.0,
        2.0, 4.0, 6.0, 8.0,
        0.5,-1.0, 2.0, 1.0,
       -1.0, 0.5, 1.5, 3.0
    };
    int p=r->param;
    mlx_dtype dt=r->dt;
    if(r->rank>0) note_input(r,dt);
    if(p>=40) {
        mlx_array a=(p==41||p==42)?make_la_c64_herm():make_la_c64_gen();
        if(p==40) {
            mlx_vector_array v=mlx_vector_array_new();
            OK(mlx_linalg_svd(&v,a,true,cpu_s));
            RUN(mlx_vector_array_get(&y,v,0));
            OK(mlx_vector_array_free(v));
        } else if(p==41) {
            mlx_array w=mlx_array_new();
            RUN(mlx_linalg_eigh(&w,&y,a,"L",cpu_s));
            release(w);
        } else if(p==42) {
            RUN(mlx_linalg_eigvalsh(&y,a,"L",cpu_s));
        } else if(p==43) {
            mlx_array w=mlx_array_new();
            RUN(mlx_linalg_eig(&w,&y,a,cpu_s));
            release(w);
        } else {
            RUN(mlx_linalg_eigvals(&y,a,cpu_s));
        }
        release(a);
        return;
    }
    if(p==0||p==1) {
        mlx_array a=make_la_mat(dt,spd4,(int[]){4,4},2);
        RUN(mlx_linalg_cholesky(&y,a,p==1,cpu_s));
        release(a);
    } else if(p==2||p==3) {
        mlx_array a=make_la_mat(dt,p==2?low4:up4,(int[]){4,4},2);
        RUN(mlx_linalg_cholesky_inv(&y,a,p==3,cpu_s));
        release(a);
    } else if(p==4) {
        mlx_array a=make_la_mat(dt,gen4,(int[]){4,4},2);
        RUN(mlx_linalg_inv(&y,a,cpu_s));
        release(a);
    } else if(p==5||p==6) {
        mlx_array a=make_la_mat(dt,p==5?low4:up4,(int[]){4,4},2);
        RUN(mlx_linalg_tri_inv(&y,a,p==6,cpu_s));
        release(a);
    } else if(p>=7&&p<=9) {
        mlx_array a=make_la_mat(dt,rect43,(p==9)?(int[]){3,4}:(int[]){4,3},2);
        mlx_array q=mlx_array_new(), rm=mlx_array_new();
        OK(mlx_linalg_qr(&q,&rm,a,cpu_s));
        RUN(mlx_array_set(&y,p==7?q:rm));
        release(a); release(q); release(rm);
    } else if(p==10||p==11) {
        mlx_array a=make_la_mat(dt,gen4,(int[]){4,4},2);
        mlx_array lu=mlx_array_new(), piv=mlx_array_new();
        OK(mlx_linalg_lu_factor(&lu,&piv,a,cpu_s));
        RUN(mlx_array_set(&y,p==10?lu:piv));
        release(a); release(lu); release(piv);
    } else if(p>=12&&p<=14) {
        mlx_array a=make_la_mat(dt,rect43,(int[]){4,3},2);
        mlx_vector_array v=mlx_vector_array_new();
        OK(mlx_linalg_lu(&v,a,cpu_s));
        RUN(mlx_vector_array_get(&y,v,(size_t)(p-12)));
        OK(mlx_vector_array_free(v));
        release(a);
    } else if(p>=15&&p<=18) {
        mlx_array a=make_la_mat(dt,rect43,(int[]){4,3},2);
        mlx_vector_array v=mlx_vector_array_new();
        OK(mlx_linalg_svd(&v,a,p!=15,cpu_s));
        RUN(mlx_vector_array_get(&y,v,p==15?0:(size_t)(p-16)));
        OK(mlx_vector_array_free(v));
        release(a);
    } else if(p>=19&&p<=22) {
        mlx_array a=make_la_mat(dt,spd4,(int[]){4,4},2);
        if(p==22) {
            RUN(mlx_linalg_eigvalsh(&y,a,"L",cpu_s));
        } else {
            mlx_array w=mlx_array_new(), vec=mlx_array_new();
            OK(mlx_linalg_eigh(&w,&vec,a,p==21?"U":"L",cpu_s));
            RUN(mlx_array_set(&y,p==20?vec:w));
            release(w); release(vec);
        }
        release(a);
    } else if(p>=23&&p<=25) {
        mlx_array a=make_la_mat(dt,gen4,(int[]){4,4},2);
        if(p==25) {
            RUN(mlx_linalg_eigvals(&y,a,cpu_s));
        } else {
            mlx_array w=mlx_array_new(), vec=mlx_array_new();
            OK(mlx_linalg_eig(&w,&vec,a,cpu_s));
            RUN(mlx_array_set(&y,p==23?w:vec));
            release(w); release(vec);
        }
        release(a);
    } else if(p==26) {
        mlx_array a=make_la_mat(dt,rect43,(int[]){4,3},2);
        RUN(mlx_linalg_pinv(&y,a,cpu_s));
        release(a);
    } else if(p==27||p==28) {
        mlx_array a=make_la_mat(dt,p==27?low4:up4,(int[]){4,4},2);
        mlx_array b=(p==27)?make_la_mat(dt,rhs42,(int[]){4,2},2):make_la_mat(dt,rhs4,(int[]){4},1);
        RUN(mlx_linalg_solve_triangular(&y,a,b,p==28,cpu_s));
        release(a); release(b);
    } else if(p==29||p==30) {
        mlx_array a=make_la_mat(dt,gen4,(int[]){4,4},2);
        mlx_array b=(p==29)?make_la_mat(dt,rhs42,(int[]){4,2},2):make_la_mat(dt,rhs4,(int[]){4},1);
        RUN(mlx_linalg_solve(&y,a,b,cpu_s));
        release(a); release(b);
    } else if(p>=31&&p<=33) {
        int n=(p==31)?2:((p==32)?3:4);
        mlx_array a=make_la_mat(dt,gen4,(int[]){n,n},2);
        RUN(mlx_linalg_det(&y,a,cpu_s));
        release(a);
    } else if(p>=34&&p<=36) {
        mlx_array a=make_la_mat(dt,p==36?sing4:gen4,(int[]){4,4},2);
        mlx_array sg=mlx_array_new(), lg=mlx_array_new();
        OK(mlx_linalg_slogdet(&sg,&lg,a,cpu_s));
        RUN(mlx_array_set(&y,p==34?sg:lg));
        release(a); release(sg); release(lg);
    } else if(p==37||p==38) {
        mlx_array a=make_la_mat(dt,rect43,(int[]){4,3},2);
        RUN(mlx_linalg_norm(&y,a,p==37?2.0:-2.0,(int[]){0,1},2,false,cpu_s));
        release(a);
    } else {
        mlx_array a=make_la_mat(dt,rect43,(int[]){4,3},2);
        RUN(mlx_linalg_norm_matrix(&y,a,"nuc",(int[]){0,1},2,true,cpu_s));
        release(a);
    }
}
// #1369 GPU-supported linalg ops (norm_l2, norm, norm_matrix, cross):
// 0=norm_l2(null,kd=0), 1=norm_l2(null,kd=1), 2=norm_l2(ax=-1), 3=norm(vec,ord=0),
// 4=norm(vec,ord=1), 5=norm(vec,ord=2), 6=norm(vec,ord=inf), 7=norm(vec,ord=-inf),
// 8=norm(vec,ord=3), 9=norm(mat,ord=1), 10=norm(mat,ord=-1), 11=norm(mat,ord=inf),
// 12=norm(mat,ord=-inf), 13=norm_matrix("fro"), 14=cross(3D,3D,ax=-1),
// 15=cross(2D,3D,ax=-1), 16=cross(2D,2D,ax=-1), 17=cross(3D,3D,ax=0).
static void f_linalg_gpu_1369(const row *r) {
    int p=r->param;
    if(p<=2) {
        mlx_array a=in(r,0);
        if(p<=1) RUN(mlx_linalg_norm_l2(&y,a,NULL,0,p==1,s));
        else RUN(mlx_linalg_norm_l2(&y,a,(int[]){-1},1,false,s));
        release(a);
    } else if(p<=8) {
        mlx_array a=in(r,0);
        double ord=(p==3)?0.0:(p==4)?1.0:(p==5)?2.0:(p==6)?(1.0/0.0):(p==7)?(-1.0/0.0):3.0;
        RUN(mlx_linalg_norm(&y,a,ord,(int[]){-1},1,false,s));
        release(a);
    } else if(p<=12) {
        mlx_array a=in(r,0);
        double ord=(p==9)?1.0:(p==10)?-1.0:(p==11)?(1.0/0.0):(-1.0/0.0);
        RUN(mlx_linalg_norm(&y,a,ord,(int[]){0,1},2,p==12,s));
        release(a);
    } else if(p==13) {
        mlx_array a=in(r,0);
        RUN(mlx_linalg_norm_matrix(&y,a,"fro",(int[]){0,1},2,false,s));
        release(a);
    } else if(p==14||p==17) {
        mlx_array a=in(r,0), b=in(r,1);
        RUN(mlx_linalg_cross(&y,a,b,p==14?-1:0,s));
        release(a); release(b);
    } else {
        note_input(r,r->dt);
        mlx_array a=RAMP(r->dt,r->seeds[0],2,2);
        mlx_array b=(p==15)?RAMP(r->dt,r->seeds[1],2,3):RAMP(r->dt,r->seeds[1],2,2);
        RUN(mlx_linalg_cross(&y,a,b,-1,s));
        release(a); release(b);
    }
}
static int g_la_gpu_msg_hit = 0;
static void count_la_gpu_error(const char *msg, void *data) {
    (void)data;
    if (msg && strstr(msg, "This op is not yet supported on the GPU. Explicitly pass a CPU stream to run it.")) {
        g_la_gpu_msg_hit = 1;
    }
}
static int check_la_gpu_refused(int rc) {
    int ok = (rc != 0) && (g_la_gpu_msg_hit != 0);
    g_la_gpu_msg_hit = 0;
    return ok;
}
// #1369 GPU-stream refusal parity for all CPU-only linalg ops + multivariate_normal.
static void f_linalg_refuse_1369(const row *r) {
    static const double spd2[4]={4.0,1.0,1.0,5.0};
    static const double rhs2[2]={1.0,2.0};
    mlx_array a=make_la_mat(MLX_FLOAT32,spd2,(int[]){2,2},2);
    mlx_array b=make_la_mat(MLX_FLOAT32,rhs2,(int[]){2},1);
    mlx_array key=key_of(r->seeds[0]);
    mlx_array o0=mlx_array_new(), o1=mlx_array_new();
    mlx_vector_array ov=mlx_vector_array_new();
    g_la_gpu_msg_hit=0;
    mlx_set_error_handler(count_la_gpu_error,NULL,NULL);
    int32_t refused[20];
    refused[0]=check_la_gpu_refused(mlx_linalg_cholesky(&o0,a,false,s));
    refused[1]=check_la_gpu_refused(mlx_linalg_cholesky_inv(&o0,a,false,s));
    refused[2]=check_la_gpu_refused(mlx_linalg_inv(&o0,a,s));
    refused[3]=check_la_gpu_refused(mlx_linalg_tri_inv(&o0,a,false,s));
    refused[4]=check_la_gpu_refused(mlx_linalg_qr(&o0,&o1,a,s));
    refused[5]=check_la_gpu_refused(mlx_linalg_lu(&ov,a,s));
    refused[6]=check_la_gpu_refused(mlx_linalg_lu_factor(&o0,&o1,a,s));
    refused[7]=check_la_gpu_refused(mlx_linalg_svd(&ov,a,true,s));
    refused[8]=check_la_gpu_refused(mlx_linalg_eigh(&o0,&o1,a,"L",s));
    refused[9]=check_la_gpu_refused(mlx_linalg_eigvalsh(&o0,a,"L",s));
    refused[10]=check_la_gpu_refused(mlx_linalg_eig(&o0,&o1,a,s));
    refused[11]=check_la_gpu_refused(mlx_linalg_eigvals(&o0,a,s));
    refused[12]=check_la_gpu_refused(mlx_linalg_pinv(&o0,a,s));
    refused[13]=check_la_gpu_refused(mlx_linalg_solve(&o0,a,b,s));
    refused[14]=check_la_gpu_refused(mlx_linalg_solve_triangular(&o0,a,b,false,s));
    refused[15]=check_la_gpu_refused(mlx_linalg_det(&o0,a,s));
    refused[16]=check_la_gpu_refused(mlx_linalg_slogdet(&o0,&o1,a,s));
    refused[17]=check_la_gpu_refused(mlx_linalg_norm(&o0,a,2.0,(int[]){0,1},2,false,s));
    refused[18]=check_la_gpu_refused(mlx_linalg_norm_matrix(&o0,a,"nuc",(int[]){0,1},2,false,s));
    refused[19]=check_la_gpu_refused(mlx_random_multivariate_normal(&o0,b,a,(int[]){3},1,MLX_FLOAT32,key,s));
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,20);
    OK(mlx_vector_array_free(ov));
    release(o0); release(o1); release(key); release(a); release(b);
}
// #1369 random::multivariate_normal on CPU stream (0=single, 1=batched).
static void f_mvnormal_1369(const row *r) {
    static const double mean3[3]={0.5,-1.0,2.25};
    static const double cov3[9]={
        4.0, 0.8, 0.2,
        0.8, 3.0, 0.5,
        0.2, 0.5, 2.5
    };
    mlx_array key=key_of(r->seeds[0]);
    mlx_array mu=make_la_mat(MLX_FLOAT32,mean3,(int[]){3},1);
    mlx_array cv=make_la_mat(MLX_FLOAT32,cov3,(int[]){3,3},2);
    if(r->param==0) {
        RUN(mlx_random_multivariate_normal(&y,mu,cv,(int[]){4},1,MLX_FLOAT32,key,cpu_s));
    } else {
        RUN(mlx_random_multivariate_normal(&y,mu,cv,(int[]){2,3},2,MLX_FLOAT32,key,cpu_s));
    }
    release(mu); release(cv); release(key);
}

// A key that is a view. param/10: 0 step 2, 1 offset 1 (still dense), 2 the default key sequence's
// second key. param%10: the width in bytes. No reversed key: stock's rbits computes its location in
// 32 unsigned bits, so a negative stride reads out of bounds.
static void f_random_bits_key(const row *r) {
    static const uint32_t words[4]={0x12345678u,0x9abcdef0u,77u,0xdeadbeefu};
    static const int v[2][3]={{0,4,2},{1,3,1}};
    int k=r->param/10;
    mlx_array base=mlx_array_new_data(words,(int[]){4},1,MLX_UINT32),key=mlx_array_new();
    OK(mlx_random_seed(r->seeds[0]));
    if(k<2) OK(mlx_slice(&key,base,&v[k][0],1,&v[k][1],1,&v[k][2],1,s));
    else OK(mlx_random_bits(&y,(int[]){1},1,4,none,s));
    RUN(mlx_random_bits(&y,r->dims,r->rank,r->param%10,k<2 ? key : none,s));
    release(base); release(key);
}
static void f_random_split_default(const row *r) {
    OK(mlx_random_seed(r->seeds[0]));
    mlx_array a=mlx_array_new(),b=mlx_array_new(),c=mlx_array_new(),d=mlx_array_new();
    mlx_array k=key_of(r->seeds[0]);
    OK(mlx_random_split(&a,&b,k,s));
    OK(mlx_random_split(&c,&d,b,s)); // a key that is itself a row of a split
    RUN(mlx_random_uniform(&y,mlx_array_new_float(0),mlx_array_new_float(1),r->dims,r->rank,r->dt,r->param ? d : none,s));
    release(a); release(b); release(c); release(d); release(k);
}
// Bounds over the last axis (d[1]) and over the rows (d[0],1); param 1 swaps them.
static void f_random_uniform_bounds(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    mlx_array lo=make_with(MLX_FLOAT32,&r->dims[1],1,r->seeds[0],signed_value),hi=make_with(MLX_BFLOAT16,(int[]){r->dims[0],1},2,r->seeds[0]+1,ramp_value);
    RUN(mlx_random_uniform(&y,r->param?hi:lo,r->param?lo:hi,r->dims,r->rank,r->dt,key,s));
    release(key); release(lo); release(hi);
}
static void f_random_uniform_refusals(const row *r) {
    mlx_array key=key_of(1),lo=mlx_array_new_float(0),hi=RAMP(MLX_FLOAT32,5,3),fkey=RAMP(MLX_FLOAT32,5,2),lkey=mlx_array_new_data((uint32_t[]){1,2,3},(int[]){3},1,MLX_UINT32),out=mlx_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t v[10];
    v[0]=mlx_random_uniform(&out,lo,hi,(int[]){2,4},2,MLX_FLOAT32,key,s)!=0;
    v[1]=mlx_random_uniform(&out,lo,hi,NULL,0,MLX_FLOAT32,key,s)!=0;
    v[2]=mlx_random_uniform(&out,lo,lo,(int[]){4},1,MLX_INT32,key,s)!=0;
    v[3]=mlx_random_uniform(&out,lo,lo,(int[]){-1},1,MLX_FLOAT32,key,s)!=0;
    v[4]=mlx_random_bits(&out,(int[]){4},1,3,key,s)!=0;
    v[5]=mlx_random_bits(&out,(int[]){4},1,4,fkey,s)!=0;
    v[6]=mlx_random_bits(&out,(int[]){4},1,4,lkey,s)!=0;
    v[7]=mlx_random_randint(&out,lo,hi,(int[]){3},1,MLX_FLOAT16,key,s)!=0;
    v[8]=mlx_random_categorical(&out,hi,1,key,s)!=0;
    v[9]=mlx_random_categorical_shape(&out,hi,0,NULL,0,key,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,v,10);
    release(key); release(lo); release(hi); release(fkey); release(lkey); release(out);
}
// param: 0 scalar bounds [-5, 200); 1 int64 bounds past 2^24, where float32 is inexact; 2 a low per
// column; 3 high <= low; 4 an empty output.
static void f_random_randint_bounds(const row *r) {
    mlx_array key=key_of(r->seeds[0]),low,high;
    int cols=r->dims[r->rank-1];
    if(r->param==1) {
        low=mlx_array_new_data((int64_t[]){16777217},NULL,0,MLX_INT64);
        high=mlx_array_new_data((int64_t[]){16777300},NULL,0,MLX_INT64);
    } else if(r->param==2) { low=make(MLX_INT32,&cols,1,r->seeds[0]); high=mlx_array_new_int(9); }
    else if(r->param==3) { low=mlx_array_new_int(7); high=mlx_array_new_int(7); }
    else { low=mlx_array_new_int(-5); high=mlx_array_new_int(200); }
    if(r->param==4) RUN_EMPTY(mlx_random_randint(&y,low,high,(int[]){0,3},2,MLX_INT32,key,s));
    else RUN(mlx_random_randint(&y,low,high,r->dims,r->rank,r->dt,key,s));
    release(key); release(low); release(high);
}
// param: 0 p=.3, 1 p per column, 2 p=1, 3 p=0, 4 the refusals.
static void f_random_bernoulli(const row *r) {
    note_input(r,r->dt);
    mlx_array key=key_of(r->seeds[0]),p;
    if(r->param==1) p=make_with(r->dt,&r->dims[1],1,r->seeds[0],ramp_value);
    else { static const float v[]={.3f,0,1,0,.5f}; p=make_float_bits(r->dt,NULL,0,&v[r->param],1); }
    if(r->param==4) {
        mlx_array ip=mlx_array_new_int(1),wide=make(r->dt,(int[]){r->dims[1]+1},1,1);
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t v[2]={mlx_random_bernoulli(&y,ip,r->dims,2,key,s)!=0,mlx_random_bernoulli(&y,wide,r->dims,2,key,s)!=0};
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,v,2);
        release(ip); release(wide);
    } else RUN(mlx_random_bernoulli(&y,p,r->dims,r->rank,key,s));
    release(key); release(p);
}
static void f_random_truncated_normal(const row *r) {
    mlx_array key=key_of(r->seeds[0]),lo,hi=mlx_array_new_float(1.5f);
    lo=r->param ? make_with(MLX_FLOAT32,&r->dims[1],1,r->seeds[0],signed_value) : mlx_array_new_float(-.75f);
    RUN(mlx_random_truncated_normal(&y,lo,hi,r->dims,r->rank,r->dt,key,s));
    release(key); release(lo); release(hi);
}
static void f_random_gumbel(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_gumbel(&y,r->dims,r->rank,r->dt,key,s));
    release(key);
}
static void f_random_laplace(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_laplace(&y,r->dims,r->rank,r->dt,r->param&1 ? .3f : 0,r->param&2 ? 1.7f : 1,key,s));
    release(key);
}
// param 0: permutation(n); 1: of x's rows; 2: of its columns (axis -1).
static void f_random_permutation(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    if(r->param==0) RUN(mlx_random_permutation_arange(&y,r->dims[0],key,s));
    else {
        mlx_array x=make_raw(r->dt,r->dims,r->rank,r->seeds[0]);
        RUN(mlx_random_permutation(&y,x,r->param==1 ? 0 : -1,key,s));
        release(x);
    }
    release(key);
}
// Every sampling path of stock's categorical_impl. param: 0 categorical(axis -1); 1 axis 0; 2 with
// shape (4, d0); 3 5 samples; 4 5 samples over axis 0; 5: 0 on transposed logits; + 10 puts an
// infinite logit in each row.
static void f_random_categorical_case(const row *r) {
    note_input(r,r->dt);
    size_t n=1;
    for(int i=0;i<r->rank;i++) n*=(size_t)r->dims[i];
    float *vals=malloc(n*sizeof(float));
    for(size_t i=0;i<n;i++) vals[i]=(float)(hashed_bits((int)i,r->seeds[0])%513)/64.f-4.f;
    if(r->param>=10) for(size_t i=1;i<n;i+=(size_t)r->dims[r->rank-1]) { vals[i]=INFINITY; vals[i+2]=INFINITY; }
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl ? make_float_bits(r->dt,r->dims,r->rank,vals,n) : make(r->dt,r->dims,r->rank,r->seeds[0]);
    free(vals);
    mlx_array key=key_of(r->seeds[1]);
    switch(r->param%10) {
        case 0: RUN(mlx_random_categorical(&y,x,-1,key,s)); break;
        case 1: RUN(mlx_random_categorical(&y,x,0,key,s)); break;
        case 2: RUN(mlx_random_categorical_shape(&y,x,-1,(int[]){4,r->rank>1 ? r->dims[0] : 3},2,key,s)); break;
        case 3: RUN(mlx_random_categorical_num_samples(&y,x,-1,5,key,s)); break;
        case 4: RUN(mlx_random_categorical_num_samples(&y,x,0,5,key,s)); break;
        default: {
            mlx_array t=mlx_array_new();
            OK(mlx_transpose(&t,x,s));
            RUN(mlx_random_categorical(&y,t,-1,key,s));
            release(t);
        }
    }
    release(x); release(key);
}
// searchsorted: a is sorted on the host from the row's dtype. param%10: the layout of a (0 dense,
// 1 step 2, 2 reversed) and of the values (3 transposed, 4 0-d, 5 int32 against a's dtype, 6 empty,
// 7 an empty a); + 10 is side "right".
static int by_value(const void *a,const void *b) { float x=*(const float*)a,y=*(const float*)b; return (x>y)-(x<y); }
static void f_searchsorted(const row *r) {
    note_input(r,r->dt);
    int n=r->dims[0],l=r->param%10,m=l==1 ? 2*n : n;
    float *vals=malloc(sizeof(float)*(size_t)(m+1));
    for(int i=0;i<m;i++) vals[i]=ramp_value((size_t)i,r->seeds[0])*8;
    qsort(vals,(size_t)m,sizeof(float),by_value);
    if(l==2) for(int i=0;i<m/2;i++) { float t=vals[i]; vals[i]=vals[m-1-i]; vals[m-1-i]=t; }
    mlx_array f=mlx_array_new_data(vals,(int[]){l==7 ? 0 : m},1,MLX_FLOAT32),a=mlx_array_new();
    free(vals);
    OK(mlx_astype(&a,f,r->dt,s));
    if(l==1) OK(mlx_slice(&a,a,(int[]){0},1,(int[]){m},1,(int[]){2},1,s));
    if(l==2) OK(reverse_last(&a,a,&m,1));
    mlx_array v=make(l==5 ? MLX_INT32 : r->dt,(int[]){7,l==6 ? 0 : 9},l==4 ? 0 : 2,r->seeds[1]);
    if(l==3) OK(mlx_transpose(&v,v,s));
    const char *side=r->param>=10 ? "right" : "left";
    if(l==6) RUN_EMPTY(mlx_searchsorted(&y,a,v,side,s));
    else RUN(mlx_searchsorted(&y,a,v,side,s));
    release(f); release(a); release(v);
}
static void f_searchsorted_nan(const row *r) {
    note_input(r,r->dt);
    static const float av[6]={-INFINITY,-1,-0.f,0.f,INFINITY,NAN},vv[7]={NAN,INFINITY,-INFINITY,0.f,-0.f,-1,2};
    mlx_array a=make_float_bits(r->dt,(int[]){6},1,av,6),v=make_float_bits(r->dt,(int[]){7},1,vv,7);
    RUN(mlx_searchsorted(&y,a,v,r->param ? "right" : "left",s));
    release(a); release(v);
}
static void f_searchsorted_refusals(const row *r) {
    mlx_array a=RAMP(MLX_FLOAT32,3,2,2),b=RAMP(MLX_FLOAT32,3,4),c=mlx_array_new_float(1),out=mlx_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t v[3]={mlx_searchsorted(&out,a,b,"left",s)!=0,mlx_searchsorted(&out,b,b,"middle",s)!=0,mlx_searchsorted(&out,c,b,"left",s)!=0};
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,v,3);
    release(a); release(b); release(c); release(out);
}
// divmod. param%20: the layouts of (a, b), one per branch of stock's choice; + 20 emits the second
// output, + 40 the strides of the first. b has no zero: Metal does not define x / 0 for integers.
static const enum operand_layout divmod_layouts[][2]={
    {DENSE,DENSE}, {SCALAR,SCALAR}, {SCALAR,DENSE}, {DENSE,SCALAR}, {TRANSPOSED,TRANSPOSED}, {TRANSPOSED,DENSE},
    {REVERSED,REVERSED}, {STEP2,OFFSET1}, {BCAST_FIRST,BCAST_LAST}, {SCALAR,TRANSPOSED}, {BCAST_SECOND,BCAST_LAST}};
static void f_divmod(const row *r) {
    note_input(r,r->dt);
    const enum operand_layout *l=divmod_layouts[r->param%20];
    mlx_array a,b;
    raw_ramp=true;
    a=make_operand(r->dt,r->dims,r->rank,r->seeds[0],l[0]);
    b=make_operand(r->dt,r->dims,r->rank,r->seeds[1],l[1]);
    raw_ramp=false;
    if(l[0]==SCALAR && l[1]==SCALAR) { OK(mlx_broadcast_to(&a,a,r->dims,r->rank,s)); OK(mlx_broadcast_to(&b,b,r->dims,r->rank,s)); }
    mlx_vector_array out=mlx_vector_array_new();
    if(mlx_divmod(&out,a,b,s)!=0) refuse(r->id,"mlx_divmod");
    else {
        OK(mlx_vector_array_get(&y,out,(r->param/20)==1));
        if(r->param>=40) emit_strides(r->id,y); else emit(r->id,y);
    }
    OK(mlx_vector_array_free(out));
    release(a); release(b);
}
// param 0: int32 with float32 operands; 1: shapes that do not broadcast; 2: a size-0 dim.
static void f_divmod_edge(const row *r) {
    mlx_array a=RAMP(MLX_INT32,5,3,4),b=RAMP(MLX_FLOAT32,7,4),bad=RAMP(MLX_FLOAT32,7,5),e=mlx_array_new_data(&(int){0},(int[]){0,4},2,MLX_INT32);
    mlx_vector_array out=mlx_vector_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int rc=mlx_divmod(&out,r->param==2 ? e : a,r->param==1 ? bad : b,s);
    mlx_set_error_handler(report_error,NULL,NULL);
    if(r->param==1) emit_ints(r->id,(int32_t[]){rc!=0},1);
    else { OK(rc); OK(mlx_vector_array_get(&y,out,1)); if(r->param==2) emit_meta(r->id,y); else emit(r->id,y); }
    OK(mlx_vector_array_free(out));
    release(a); release(b); release(bad); release(e);
}
static void f_cross_entropy_refusals(const row *r) {
    mlx_array l=RAMP(MLX_FLOAT32,5,3,4),t=RAMP(MLX_INT32,5,3),t2=RAMP(MLX_INT32,5,4),tf=RAMP(MLX_FLOAT32,5,3),tb=RAMP(MLX_BOOL,5,3),li=RAMP(MLX_INT32,5,3,4),z=mlx_array_new_float(1);
    mlx_array e=mlx_array_new_data(&(float){0},(int[]){3,0},2,MLX_FLOAT32),out=mlx_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t v[6]={mlx_fast_cross_entropy(&out,l,t2,s)!=0,mlx_fast_cross_entropy(&out,l,tf,s)!=0,mlx_fast_cross_entropy(&out,l,tb,s)!=0,
                  mlx_fast_cross_entropy(&out,li,t,s)!=0,mlx_fast_cross_entropy(&out,z,t,s)!=0,0};
    v[5]=mlx_fast_cross_entropy(&out,e,t,s)!=0||mlx_array_eval(out)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,v,6);
    release(l); release(t); release(t2); release(tf); release(tb); release(li); release(z); release(e); release(out);
}
// fast cross_entropy. param: 0 int32 targets; 1 negative targets; 2 uint8; 3 int64; 4 transposed
// logits and targets; 5 broadcast rows; 6 a 1-D input.
static void f_cross_entropy(const row *r) {
    int p=r->param;
    note_input(r,r->dt);
    int nd=r->rank,cols=r->dims[nd-1],rows=nd>1 ? r->dims[0] : 1,b[2]={p==5 ? 1 : rows,cols};
    if(p==4) { b[0]=cols; b[1]=rows; }
    size_t n=(size_t)b[0]*(size_t)b[1];
    float *vals=malloc(n*sizeof(float));
    for(size_t i=0;i<n;i++) vals[i]=(float)(hashed_bits((int)i,r->seeds[0])%4001)/256.f-8.f;
    mlx_array x=make_float_bits(r->dt,nd>1 ? b : &cols,nd,vals,n),v=mlx_array_new();
    free(vals);
    if(p==4) OK(mlx_transpose(&v,x,s));
    else if(p==5) OK(mlx_broadcast_to(&v,x,r->dims,2,s));
    else OK(mlx_array_set(&v,x));
    int step=p==4 ? 2 : 1;
    int64_t *t64=calloc((size_t)(rows*step),8); int32_t *t32=calloc((size_t)(rows*step),4); uint8_t *t8=calloc((size_t)(rows*step),1);
    for(int i=0;i<rows*step;i++) { t32[i]=(i*37+3)%cols-(p==1 ? cols : 0); t64[i]=t32[i]; t8[i]=(uint8_t)(t32[i]%(cols<200 ? cols : 200)); }
    int trank=nd-1;
    mlx_array t=p==2 ? mlx_array_new_data(t8,&rows,trank,MLX_UINT8) : p==3 ? mlx_array_new_data(t64,&rows,trank,MLX_INT64) : mlx_array_new_data(t32,(int[]){rows*step},trank,MLX_INT32);
    free(t64); free(t32); free(t8);
    if(p==4) OK(mlx_slice(&t,t,(int[]){0},1,(int[]){2*rows},1,(int[]){2},1,s));
    RUN(mlx_fast_cross_entropy(&y,v,t,s));
    release(x); release(v); release(t);
}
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
static float gd_small_signed(size_t i,int seed) { return 0.25f*signed_value(i,seed); }
static float gd_decay(size_t i,int seed) { return 0.50f+0.45f*(float)(((int64_t)i*seed+7)%89)/88.0f; }
static float gd_beta(size_t i,int seed) { return 0.05f+0.30f*(float)(((int64_t)i*seed+11)%83)/82.0f; }
// Stock gated_delta_update coverage (#1369): dims = (B,T,Hk,Dk), Dv=Dk, Hv=Hk*hv_mult.
// param = out_idx + 10*hv_mult + 100*flags (flags: 1=init_state, 2=vectorized_g, 4=mask, 8=noncontig_q).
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
static void f_segmented_mm(const row *r) { matmul_form(r,0); }
static void f_block_masked_mm(const row *r) { matmul_form(r,1); }
static void f_qqmm(const row *r) { matmul_form(r,2); }
static mlx_array make_mixed_float(mlx_dtype dt,const int *dims,int rank,int seed);
// Extended segmented_mm coverage (#1369): dims = {M, K, N}; param:
// 0=nn 2-seg, 1=nt 2-seg, 2=tn 3-seg, 3=tt 3-seg, 4=nt 4-seg (incl empty), 5=nt non-contig segments slice.
static void f_segmented_mm_ext(const row *r) {
    int M=r->dims[0], K=r->dims[1], N=r->dims[2], p=r->param;
    int ta=(p==2||p==3), tb=(p==1||p==3||p==4||p==5);
    note_input(r,r->dt);
    mlx_array a_raw=make_mixed_float(r->dt,(int[]){ta?K:M,ta?M:K},2,r->seeds[0]);
    mlx_array b_raw=make_mixed_float(r->dt,(int[]){tb?N:K,tb?K:N},2,r->seeds[1]);
    mlx_array a=a_raw, b=b_raw, at=mlx_array_new(), bt=mlx_array_new();
    if(ta) { OK(mlx_transpose(&at,a_raw,s)); a=at; }
    if(tb) { OK(mlx_transpose(&bt,b_raw,s)); b=bt; }
    mlx_array seg=mlx_array_new(), seg_raw=mlx_array_new();
    if(p<=1) {
        int32_t d[4]={0,K/3,K/3,K};
        seg=mlx_array_new_data(d,(int[]){2,2},2,MLX_INT32);
    } else if(p<=3) {
        int32_t d[6]={0,K/4,K/4,(3*K)/4,(3*K)/4,K};
        seg=mlx_array_new_data(d,(int[]){3,2},2,MLX_INT32);
    } else if(p==4) {
        int32_t d[8]={0,0,0,17,17,K/2,K/2,K};
        seg=mlx_array_new_data(d,(int[]){4,2},2,MLX_INT32);
    } else {
        int32_t d[4]={0,17,K/2,K};
        seg_raw=mlx_array_new_data(d,(int[]){4},1,MLX_INT32);
        OK(mlx_as_strided(&seg,seg_raw,(int[]){3,2},2,(int64_t[]){1,1},2,0,s));
    }
    RUN(mlx_segmented_mm(&y,a,b,seg,s));
    release(a_raw); release(b_raw); release(at); release(bt); release(seg); release(seg_raw);
}
static mlx_array make_block_mask(mlx_dtype dt,int B,int rows,int cols,int rank,int seed) {
    int dims[3];
    if(rank==2) { dims[0]=rows; dims[1]=cols; }
    else { dims[0]=B; dims[1]=rows; dims[2]=cols; }
    size_t n=(size_t)(rank==2?1:B)*(size_t)rows*(size_t)cols;
    if(dt==MLX_BOOL) {
        bool *data=malloc(n*sizeof(bool));
        for(size_t i=0;i<n;i++) data[i]=(((i*7u+(size_t)seed)%3u)!=0u);
        mlx_array m=mlx_array_new_data(data,dims,rank,MLX_BOOL);
        free(data);
        return m;
    }
    return make_mixed_float(dt,dims,rank,seed);
}
// Extended block_masked_mm + gemv_masked coverage (#1369): dims = {B, M, K, N}; param:
// 0=bs32 nn out:bool, 1=bs32 nt out:bool, 2=bs64 nt all:bool, 3=bs32 nt all:float,
// 4=bs32 nn op:bool, 5=bs32 nt lhs:bool only, 6=bs32 tn out:bool rhs:float,
// 7=bs64 tt out:float, 8=bs32 nt nomask, 9=bs32 nn out:bool op:float.
static void f_block_masked_mm_ext(const row *r) {
    int B=r->dims[0], M=r->dims[1], K=r->dims[2], N=r->dims[3], p=r->param;
    int bs=(p==2||p==7)?64:32;
    int ta=(p==6||p==7), tb=(p==1||p==2||p==3||p==5||p==7||p==8);
    int rank=(B>1)?3:2;
    int adims[3], bdims[3];
    if(rank==2) { adims[0]=ta?K:M; adims[1]=ta?M:K; bdims[0]=tb?N:K; bdims[1]=tb?K:N; }
    else { adims[0]=B; adims[1]=ta?K:M; adims[2]=ta?M:K; bdims[0]=B; bdims[1]=tb?N:K; bdims[2]=tb?K:N; }
    note_input(r,r->dt);
    mlx_array a_raw=make_mixed_float(r->dt,adims,rank,r->seeds[0]);
    mlx_array b_raw=make_mixed_float(r->dt,bdims,rank,r->seeds[1]);
    mlx_array a=a_raw, b=b_raw, at=mlx_array_new(), bt=mlx_array_new();
    int ax2[2]={1,0}, ax3[3]={0,2,1};
    const int *ax=(rank==2)?ax2:ax3;
    if(ta) { OK(mlx_transpose_axes(&at,a_raw,ax,rank,s)); a=at; }
    if(tb) { OK(mlx_transpose_axes(&bt,b_raw,ax,rank,s)); b=bt; }
    int bm=(M+bs-1)/bs, bn=(N+bs-1)/bs, bk=(K+bs-1)/bs;
    mlx_array om=none, lm=none, rm=none;
    int has_om=(p==0||p==1||p==2||p==3||p==6||p==7||p==9);
    int has_lm=(p==2||p==3||p==4||p==5||p==9);
    int has_rm=(p==2||p==3||p==4||p==6||p==9);
    mlx_dtype om_dt=(p==3||p==7)?r->dt:MLX_BOOL;
    mlx_dtype op_dt=(p==3||p==6||p==9)?r->dt:MLX_BOOL;
    if(has_om) om=make_block_mask(om_dt,B,bm,bn,rank,r->seeds[0]+3);
    if(has_lm) lm=make_block_mask(op_dt,B,bm,bk,rank,r->seeds[1]+5);
    if(has_rm) rm=make_block_mask(op_dt,B,bk,bn,rank,r->seeds[0]+7);
    RUN(mlx_block_masked_mm(&y,a,b,bs,om,lm,rm,s));
    release(a_raw); release(b_raw); release(at); release(bt);
    if(has_om) release(om);
    if(has_lm) release(lm);
    if(has_rm) release(rm);
}
// Extended gather_mm coverage (#1369): dims = {E, M, K, N}; param:
// 0=rhs_sorted nn (a=(M,1,K), lhs=none), 1=rhs_sorted nt (a=(M,1,K), lhs=none),
// 2=gather_mv nn (M=1, unsorted), 3=gather_mv nt (M=1, unsorted), 4=gather_mv is_mv (N=1),
// 5=gather_mm_wide (nt, M=2..8, N>=64), 6=steel nn, 7=steel nt,
// 8=steel tn 2D batch (2x3, has_batch=true), 9=steel tt lhs=none.
static void f_gather_mm_ext(const row *r) {
    int E=r->dims[0], M=r->dims[1], K=r->dims[2], N=r->dims[3], p=r->param;
    note_input(r,r->dt);
    int ta=(p==8||p==9), tb=(p==1||p==3||p==5||p==7||p==9);
    int ax3[3]={0,2,1};
    if(p<=1) {
        int R=M;
        mlx_array a=make_mixed_float(r->dt,(int[]){R,1,K},3,r->seeds[0]);
        mlx_array b_raw=make_mixed_float(r->dt,(int[]){E,tb?N:K,tb?K:N},3,r->seeds[1]);
        mlx_array b=b_raw, bt=mlx_array_new();
        if(tb) { OK(mlx_transpose_axes(&bt,b_raw,ax3,3,s)); b=bt; }
        int32_t *ri_d=malloc((size_t)R*sizeof(int32_t));
        for(int i=0;i<R;i++) ri_d[i]=(i*E)/R;
        mlx_array ri=mlx_array_new_data(ri_d,(int[]){R},1,MLX_INT32);
        free(ri_d);
        RUN(mlx_gather_mm(&y,a,b,none,ri,true,s));
        release(a); release(b_raw); release(bt); release(ri);
        return;
    }
    int a_batch=(p==9)?3:E;
    mlx_array a_raw=make_mixed_float(r->dt,(int[]){a_batch,ta?K:M,ta?M:K},3,r->seeds[0]);
    mlx_array b_raw=make_mixed_float(r->dt,(int[]){E,tb?N:K,tb?K:N},3,r->seeds[1]);
    mlx_array a=a_raw, b=b_raw, at=mlx_array_new(), bt=mlx_array_new();
    if(ta) { OK(mlx_transpose_axes(&at,a_raw,ax3,3,s)); a=at; }
    if(tb) { OK(mlx_transpose_axes(&bt,b_raw,ax3,3,s)); b=bt; }
    mlx_array li=none, ri=none;
    if(p==8) {
        int32_t ld[6]={0,1%E,2%E,1%E,0,2%E}, rd[6]={2%E,0,1%E,0,2%E,1%E};
        li=mlx_array_new_data(ld,(int[]){2,3},2,MLX_INT32);
        ri=mlx_array_new_data(rd,(int[]){2,3},2,MLX_INT32);
    } else if(p==9) {
        int32_t rd[3]={E-1,0,1%E};
        ri=mlx_array_new_data(rd,(int[]){3},1,MLX_INT32);
    } else {
        int cnt=(p==2||p==3)?4:3;
        int32_t ld[4]={E-1,0,1%E,2%E}, rd[4]={1%E,E-1,0,1%E};
        li=mlx_array_new_data(ld,(int[]){cnt},1,MLX_INT32);
        ri=mlx_array_new_data(rd,(int[]){cnt},1,MLX_INT32);
    }
    RUN(mlx_gather_mm(&y,a,b,li,ri,false,s));
    release(a_raw); release(b_raw); release(at); release(bt);
    if(p!=9) release(li);
    release(ri);
}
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
// Host f32 values with full mantissas, so that two orders of summation give different bits.
static mlx_array make_f32_mixed(const int *dims,int rank,int seed) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    float *data=malloc(n*sizeof(float));
    uint32_t v=(uint32_t)seed*2654435761u+1u;
    for(size_t i=0;i<n;i++) { v=v*1664525u+1013904223u; data[i]=(float)(int32_t)v/1073741824.f; }
    mlx_array x=mlx_array_new_data(data,dims,rank,MLX_FLOAT32);
    free(data);
    return x;
}
// Host f16 values in +-[0.5, 2) with full mantissas.
static mlx_array make_f16_mixed(const int *dims,int rank,int seed) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    uint16_t *data=malloc(n*sizeof(uint16_t));
    uint32_t v=(uint32_t)seed*2654435761u+1u;
    for(size_t i=0;i<n;i++) { v=v*1664525u+1013904223u; data[i]=(uint16_t)(((v>>31)<<15)|(0x3800u+((v>>16)&0x7ffu))); }
    mlx_array x=mlx_array_new_data(data,dims,rank,MLX_FLOAT16);
    free(data);
    return x;
}
static mlx_array make_mixed_float(mlx_dtype dt,const int *dims,int rank,int seed) {
    if(dt==MLX_FLOAT32) return make_f32_mixed(dims,rank,seed);
    if(dt==MLX_BFLOAT16) return make_bf16_mixed(dims,rank,seed);
    return make_f16_mixed(dims,rank,seed);
}
// a: (1,B,M,K) seeds[0]; w: (1,1,param=N,K) seeds[1], shared by the batch, used transposed. gemv_wide.
static void f_matmul_wide(const row *r) {
    int adims[4]={1,r->dims[0],r->dims[1],r->dims[2]},wdims[4]={1,1,r->param,r->dims[2]};
    note_input(r,r->dt);
    mlx_array a=make_mixed_float(r->dt,adims,4,r->seeds[0]),w=make_mixed_float(r->dt,wdims,4,r->seeds[1]),wt=mlx_array_new();
    OK(mlx_transpose_axes(&wt,w,(int[]){0,1,3,2},4,s));
    RUN(mlx_matmul(&y,a,wt,s));
    release(a); release(w); release(wt);
}
// shape: BxMxKxN, mixed-sign inputs.
// param: 0=nn, 1=nt, 2=tn, 3=tt, 4=nn shared-B fold, 5=nt shared-B fold, 6=nt shared-B with a inner-stride-2 slice,
//        7=nn and 8=nt with batch axes (B,1) by (1,3), 9=addmm (2.5, 0.5) of 8 with c (3,1,N).
static void f_matmul_mn(const row *r) {
    int B=r->dims[0], M=r->dims[1], K=r->dims[2], N=r->dims[3], p=r->param;
    int ta=(p==2||p==3), tb=(p==1||p==3||p==5||p==6), shared_b=(p==4||p==5||p==6), stride2_a=(p==6);
    note_input(r,r->dt);
    if(p>=7) {
        int nt=(p!=7);
        mlx_array x=make_mixed_float(r->dt,(int[]){B,1,M,K},4,r->seeds[0]), z=make_mixed_float(r->dt,(int[]){1,3,nt?N:K,nt?K:N},4,r->seeds[1]);
        mlx_array c=make_mixed_float(r->dt,(int[]){3,1,N},3,r->seeds[1]), zt=mlx_array_new();
        if(nt) OK(mlx_transpose_axes(&zt,z,(int[]){0,1,3,2},4,s));
        if(p==9) RUN(mlx_addmm(&y,c,x,zt,2.5f,0.5f,s));
        else RUN(mlx_matmul(&y,x,nt?zt:z,s));
        release(x); release(z); release(c); release(zt);
        return;
    }
    int rank=(B>1||shared_b)?3:2;
    int adims[3], bdims[3];
    if(rank==2) {
        adims[0]=ta?K:M; adims[1]=ta?M:(stride2_a?2*K:K);
        bdims[0]=tb?N:K; bdims[1]=tb?K:N;
    } else {
        adims[0]=B; adims[1]=ta?K:M; adims[2]=ta?M:(stride2_a?2*K:K);
        bdims[0]=shared_b?1:B; bdims[1]=tb?N:K; bdims[2]=tb?K:N;
    }
    mlx_array a_raw=make_mixed_float(r->dt,adims,rank,r->seeds[0]), b_raw=make_mixed_float(r->dt,bdims,rank,r->seeds[1]);
    mlx_array a=a_raw, b=b_raw, at=mlx_array_new(), bt=mlx_array_new();
    int ax2[2]={1,0}, ax3[3]={0,2,1};
    const int *ax=(rank==2)?ax2:ax3;
    if(stride2_a) {
        int st[3]={0,0,0}, sp[3]={B,M,2*K}, str[3]={1,1,2};
        OK(mlx_slice(&at,a_raw,st,(size_t)rank,sp,(size_t)rank,str,(size_t)rank,s));
        a=at;
    } else if(ta) { OK(mlx_transpose_axes(&at,a_raw,ax,rank,s)); a=at; }
    if(tb) { OK(mlx_transpose_axes(&bt,b_raw,ax,rank,s)); b=bt; }
    RUN(mlx_matmul(&y,a,b,s));
    release(a_raw); release(b_raw); release(at); release(bt);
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
// shape: MxK (rank 2), BxMxK (rank 3), or B0xB1xMxK (rank 4), mixed-sign inputs.
// param = N * 1000 + trans_mode * 100 + bias_kind * 10 + ab_kind:
//   trans_mode: 0=nn, 1=nt, 2=tn, 3=tt, 4=nt shared-B, 5=nn shared-B, 6=nt stride2-a, 7=nt offset4-a,
//               8=nt 2D-b with last-token sliced rank-3 a (ops.cpp:6211 reshape), 9=nt 2D-b (rank 4)
//   bias_kind:  0=(N,), 1=(M,N), 2=(1,), 3=(M,1), 4=(B,M,N), 5=(B,1,N) [or (B1,1,N) for rank 4], 6=(N,M)^T
//   ab_kind:    0=(1,1), 1=(2.5,0.5), 2=(1,0), 3=(0,0.75), 4=(-1.25,-0.5), 5=(0,1)
static void f_addmm_mn(const row *r) {
    int rank=r->rank;
    int B0=(rank==4)?r->dims[0]:1;
    int B=(rank==4)?r->dims[1]:((rank==3)?r->dims[0]:1);
    int M=r->dims[rank-2], K=r->dims[rank-1];
    int N=r->param/1000, tm=(r->param/100)%10, bk=(r->param/10)%10, abk=r->param%10;
    int ta=(tm==2||tm==3), tb=(tm==1||tm==3||tm==4||tm==6||tm==7||tm==8||tm==9);
    int shared_b=(tm==4||tm==5), stride2_a=(tm==6), off4_a=(tm==7), slice_m_a=(tm==8), b_2d=(tm==8||tm==9);
    static const float alphas[6]={1.f,2.5f,1.f,0.f,-1.25f,0.f};
    static const float betas[6]={1.f,0.5f,0.f,0.75f,-0.5f,1.f};
    float alpha=alphas[abk], beta=betas[abk];
    note_input(r,r->dt);
    int adims[4], bdims[4];
    int b_rank = b_2d ? 2 : rank;
    if(rank==2) {
        adims[0]=ta?K:M; adims[1]=ta?M:(stride2_a?2*K:(off4_a?K+4:K));
        bdims[0]=tb?N:K; bdims[1]=tb?K:N;
    } else if(rank==3) {
        adims[0]=B; adims[1]=ta?K:(slice_m_a?4:M); adims[2]=ta?M:(stride2_a?2*K:(off4_a?K+4:K));
        if(b_2d) { bdims[0]=tb?N:K; bdims[1]=tb?K:N; }
        else { bdims[0]=shared_b?1:B; bdims[1]=tb?N:K; bdims[2]=tb?K:N; }
    } else {
        adims[0]=B0; adims[1]=B; adims[2]=ta?K:M; adims[3]=ta?M:K;
        if(b_2d) { bdims[0]=tb?N:K; bdims[1]=tb?K:N; }
        else { bdims[0]=shared_b?1:B0; bdims[1]=shared_b?1:B; bdims[2]=tb?N:K; bdims[3]=tb?K:N; }
    }
    mlx_array a_raw=make_mixed_float(r->dt,adims,rank,r->seeds[0]);
    mlx_array b_raw=make_mixed_float(r->dt,bdims,b_rank,r->seeds[1]);
    mlx_array a=a_raw, b=b_raw, at=mlx_array_new(), bt=mlx_array_new();
    int ax2[2]={1,0}, ax3[3]={0,2,1}, ax4[4]={0,1,3,2};
    const int *ax=(rank==2)?ax2:((rank==3)?ax3:ax4);
    const int *bax=(b_rank==2)?ax2:((b_rank==3)?ax3:ax4);
    if(slice_m_a) {
        int st[3]={0,3,0}, sp[3]={B,4,K}, str[3]={1,1,1};
        OK(mlx_slice(&at,a_raw,st,3,sp,3,str,3,s));
        a=at;
    } else if(stride2_a) {
        int st[3]={0,0,0}, sp[3]={0,0,0}, str[3]={1,1,1};
        if(rank==2) { sp[0]=M; sp[1]=2*K; str[1]=2; }
        else { sp[0]=B; sp[1]=M; sp[2]=2*K; str[2]=2; }
        OK(mlx_slice(&at,a_raw,st,(size_t)rank,sp,(size_t)rank,str,(size_t)rank,s));
        a=at;
    } else if(off4_a) {
        int st[3]={0,0,0}, sp[3]={0,0,0}, str[3]={1,1,1};
        if(rank==2) { st[1]=1; sp[0]=M; sp[1]=K+1; }
        else { st[2]=1; sp[0]=B; sp[1]=M; sp[2]=K+1; }
        OK(mlx_slice(&at,a_raw,st,(size_t)rank,sp,(size_t)rank,str,(size_t)rank,s));
        a=at;
    } else if(ta) {
        OK(mlx_transpose_axes(&at,a_raw,ax,rank,s));
        a=at;
    }
    if(tb) {
        OK(mlx_transpose_axes(&bt,b_raw,bax,b_rank,s));
        b=bt;
    }
    mlx_array c_raw=mlx_array_new(), ct=mlx_array_new(), c;
    if(bk==0) { int cd[1]={N}; c_raw=make_mixed_float(r->dt,cd,1,r->seeds[2]); c=c_raw; }
    else if(bk==1) { int cd[2]={M,N}; c_raw=make_mixed_float(r->dt,cd,2,r->seeds[2]); c=c_raw; }
    else if(bk==2) { int cd[1]={1}; c_raw=make_mixed_float(r->dt,cd,1,r->seeds[2]); c=c_raw; }
    else if(bk==3) { int cd[2]={M,1}; c_raw=make_mixed_float(r->dt,cd,2,r->seeds[2]); c=c_raw; }
    else if(bk==4) { int cd[3]={B,M,N}; c_raw=make_mixed_float(r->dt,cd,3,r->seeds[2]); c=c_raw; }
    else if(bk==5) { int cd[3]={B,1,N}; c_raw=make_mixed_float(r->dt,cd,3,r->seeds[2]); c=c_raw; }
    else { int cd[2]={N,M}; c_raw=make_mixed_float(r->dt,cd,2,r->seeds[2]); OK(mlx_transpose_axes(&ct,c_raw,ax2,2,s)); c=ct; }
    RUN(mlx_addmm(&y,c,a,b,alpha,beta,s));
    release(a_raw); release(b_raw); release(at); release(bt); release(c_raw); release(ct);
}
static void f_addmm_refusal(const row *r) {
    int M=r->dims[0], K=r->dims[1], N=r->param;
    note_input(r,r->dt);
    mlx_array a=make_f32_mixed(r->dims,2,r->seeds[0]);
    int bdims[2]={K,N}, cdims[3]={4,M,N};
    mlx_array b=make_f32_mixed(bdims,2,r->seeds[1]);
    mlx_array c=make_f32_mixed(cdims,3,r->seeds[2]);
    REFUSAL(mlx_addmm(&y,c,a,b,1.f,1.f,s));
    release(a); release(b); release(c);
}
// 1-D operand mlx_matmul parity (#1337): shape = BxMxKxN.
// param: 0=[M,K]@[K], 1=[K]@[K,N], 2=[K]@[K]->0D, 3=[B,M,K]@[K], 4=[K]@[B,K,N],
//        5=[K,M]^T@[K], 6=[K]@[N,K]^T, 7=[M,K]@b[::2], 8=a[::2]@[K,N].
static void f_matmul_1d(const row *r) {
    int B=r->dims[0], M=r->dims[1], K=r->dims[2], N=r->dims[3], p=r->param;
    note_input(r,r->dt);
    mlx_array a_raw=mlx_array_new(), b_raw=mlx_array_new(), a_v=mlx_array_new(), b_v=mlx_array_new();
    mlx_array a=mlx_array_new(), b=mlx_array_new();
    if(p==0) {
        a_raw=make_mixed_float(r->dt,(int[]){M,K},2,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[1]);
        a=a_raw; b=b_raw;
    } else if(p==1) {
        a_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){K,N},2,r->seeds[1]);
        a=a_raw; b=b_raw;
    } else if(p==2) {
        a_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[1]);
        a=a_raw; b=b_raw;
    } else if(p==3) {
        a_raw=make_mixed_float(r->dt,(int[]){B,M,K},3,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[1]);
        a=a_raw; b=b_raw;
    } else if(p==4) {
        a_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){B,K,N},3,r->seeds[1]);
        a=a_raw; b=b_raw;
    } else if(p==5) {
        a_raw=make_mixed_float(r->dt,(int[]){K,M},2,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[1]);
        OK(mlx_transpose(&a_v,a_raw,s));
        a=a_v; b=b_raw;
    } else if(p==6) {
        a_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){N,K},2,r->seeds[1]);
        OK(mlx_transpose(&b_v,b_raw,s));
        a=a_raw; b=b_v;
    } else if(p==7) {
        a_raw=make_mixed_float(r->dt,(int[]){M,K},2,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){2*K},1,r->seeds[1]);
        OK(mlx_slice(&b_v,b_raw,(int[]){0},1,(int[]){2*K},1,(int[]){2},1,s));
        a=a_raw; b=b_v;
    } else {
        a_raw=make_mixed_float(r->dt,(int[]){2*K},1,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){K,N},2,r->seeds[1]);
        OK(mlx_slice(&a_v,a_raw,(int[]){0},1,(int[]){2*K},1,(int[]){2},1,s));
        a=a_v; b=b_raw;
    }
    RUN(mlx_matmul(&y,a,b,s));
    release(a_raw); release(b_raw); release(a_v); release(b_v);
}
// 1-D operand mlx_addmm parity (#1337): shape = BxMxKxN.
// param: 0=c[M]+a[M,K]@b[K] (1,1), 1=c[M]+a[M,K]@b[K] (0.75,-1.25), 2=c[N]+a[K]@b[K,N] (0.75,-1.25),
//        3=c[]+a[K]@b[K]->0D (0.75,-1.25), 4=c[B,M]+a[B,M,K]@b[K] (0.75,-1.25),
//        5=c[B,N]+a[K]@b[B,K,N] (0.75,-1.25), 6=c[1]+a[M,K]@b[K] (0.75,-1.25),
//        7=c[N]+a[K]@b[N,K]^T (0.75,-1.25), 8=c[M](f32)+a[M,K](bf16)@b[K](bf16),
//        9=c[M]+a[M,K]@b[K] (1.0,0.0), 10=c[1]+a[B,M,K]@b[K] (0.75,-1.25).
static void f_addmm_1d(const row *r) {
    int B=r->dims[0], M=r->dims[1], K=r->dims[2], N=r->dims[3], p=r->param;
    note_input(r,r->dt);
    float alpha=(p==0||p==9)?1.0f:0.75f;
    float beta=(p==0)?1.0f:(p==9?0.0f:-1.25f);
    mlx_array a_raw=mlx_array_new(), b_raw=mlx_array_new(), b_v=mlx_array_new(), c=mlx_array_new();
    mlx_array a=mlx_array_new(), b=mlx_array_new();
    if(p==0||p==1||p==6||p==8||p==9) {
        mlx_dtype ab_dt=(p==8)?MLX_BFLOAT16:r->dt;
        a_raw=make_mixed_float(ab_dt,(int[]){M,K},2,r->seeds[0]);
        b_raw=make_mixed_float(ab_dt,(int[]){K},1,r->seeds[1]);
        if(p==6) c=make_mixed_float(r->dt,(int[]){1},1,r->seeds[2]);
        else c=make_mixed_float(r->dt,(int[]){M},1,r->seeds[2]);
        a=a_raw; b=b_raw;
    } else if(p==2) {
        a_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){K,N},2,r->seeds[1]);
        c=make_mixed_float(r->dt,(int[]){N},1,r->seeds[2]);
        a=a_raw; b=b_raw;
    } else if(p==3) {
        a_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[1]);
        c=make_mixed_float(r->dt,NULL,0,r->seeds[2]);
        a=a_raw; b=b_raw;
    } else if(p==4||p==10) {
        a_raw=make_mixed_float(r->dt,(int[]){B,M,K},3,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[1]);
        if(p==10) c=make_mixed_float(r->dt,(int[]){1},1,r->seeds[2]);
        else c=make_mixed_float(r->dt,(int[]){B,M},2,r->seeds[2]);
        a=a_raw; b=b_raw;
    } else if(p==5) {
        a_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){B,K,N},3,r->seeds[1]);
        c=make_mixed_float(r->dt,(int[]){B,N},2,r->seeds[2]);
        a=a_raw; b=b_raw;
    } else {
        a_raw=make_mixed_float(r->dt,(int[]){K},1,r->seeds[0]);
        b_raw=make_mixed_float(r->dt,(int[]){N,K},2,r->seeds[1]);
        OK(mlx_transpose(&b_v,b_raw,s));
        c=make_mixed_float(r->dt,(int[]){N},1,r->seeds[2]);
        a=a_raw; b=b_v;
    }
    RUN(mlx_addmm(&y,c,a,b,alpha,beta,s));
    release(a_raw); release(b_raw); release(b_v); release(c);
}
static void f_matmul_1d_refusals(const row *r) {
    note_input(r,r->dt);
    mlx_array s0=make_mixed_float(r->dt,NULL,0,r->seeds[0]);
    mlx_array v4=make_mixed_float(r->dt,(int[]){4},1,r->seeds[0]);
    mlx_array v5=make_mixed_float(r->dt,(int[]){5},1,r->seeds[0]);
    mlx_array v1=make_mixed_float(r->dt,(int[]){1},1,r->seeds[0]);
    mlx_array m3x4=make_mixed_float(r->dt,(int[]){3,4},2,r->seeds[0]);
    mlx_array c2x3=make_mixed_float(r->dt,(int[]){2,3},2,r->seeds[0]);
    mlx_array b2x3x4=make_mixed_float(r->dt,(int[]){2,3,4},3,r->seeds[0]);
    mlx_array v3=make_mixed_float(r->dt,(int[]){3},1,r->seeds[0]);
    mlx_array out=mlx_array_new();
    uint8_t refused[8];
    refused[0]=mlx_matmul(&out,s0,v4,s)!=0;
    refused[1]=mlx_matmul(&out,v4,s0,s)!=0;
    refused[2]=mlx_matmul(&out,m3x4,v5,s)!=0;
    refused[3]=mlx_addmm(&out,s0,s0,v4,1,1,s)!=0;
    refused[4]=mlx_addmm(&out,s0,v4,s0,1,1,s)!=0;
    refused[5]=mlx_addmm(&out,v1,v4,v4,1,1,s)!=0;
    refused[6]=mlx_addmm(&out,c2x3,m3x4,v4,1,1,s)!=0;
    refused[7]=mlx_addmm(&out,v3,b2x3x4,v4,1,1,s)!=0;
    y=mlx_array_new_data(refused,(int[]){8},1,MLX_UINT8);
    emit(r->id,y);
    release(out); release(s0); release(v4); release(v5); release(v1);
    release(m3x4); release(c2x3); release(b2x3x4); release(v3);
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
// Extended RMSNorm coverage (Stock MLX rms_norm.metal):
// param 0 = strided 1D w (offset 1, step 2), 1 = transposed non-contiguous 2D x,
// 2 = broadcast 1D w (w_stride=0).
static void f_rms_norm_ext(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0],cols=r->dims[1];
    int tdims[2]={cols,rows};
    mlx_array x=none,w=none;
    if(r->param==1) {
        mlx_array x_raw=make_with(r->dt,tdims,2,r->seeds[0],rms_sensitive_value);
        x=mlx_array_new();
        OK(mlx_transpose(&x,x_raw,s));
        release(x_raw);
        w=make_with(r->dt,&cols,1,r->seeds[1],rms_sensitive_value);
    } else {
        x=make_with(r->dt,r->dims,2,r->seeds[0],rms_sensitive_value);
        if(r->param==0) {
            int n2=2*cols+1;
            mlx_array w_raw=make_with(r->dt,&n2,1,r->seeds[1],rms_sensitive_value);
            w=mlx_array_new();
            OK(mlx_slice(&w,w_raw,(int[]){1},1,(int[]){n2},1,(int[]){2},1,s));
            release(w_raw);
        } else if(r->param==2) {
            int one=1;
            mlx_array w_raw=make_with(r->dt,&one,1,r->seeds[1],rms_sensitive_value);
            w=mlx_array_new();
            OK(mlx_broadcast_to(&w,w_raw,&cols,1,s));
            release(w_raw);
        } else {
            exit(3);
        }
    }
    RUN(mlx_fast_rms_norm(&y,x,w,1e-5f,s));
    release(x); release(w);
}
static const mlx_optional_float rope_base={10000,true};
X_FORM(f_rope,mlx_fast_rope(&y,x,r->dims[3],false,rope_base,1,13,none,s))
// param: the position offset.
static void f_rope_dynamic(const row *r) {
    mlx_array x=in(r,0),offset=mlx_array_new_int(r->param);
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
// param 2: strided input ([B,S,H,D] swapaxes(1,2) -> [B,H,S,D]), full dims, NeoX.
static void f_rope_freqs(const row *r) {
    int dims=(r->param==1)?(r->dims[3]-8):r->dims[3];
    mlx_array freqs=make_rope_freqs(dims/2);
    mlx_optional_float no_base={0,false};
    if(r->param==2) {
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
static void f_stock_binary_1362(const row *r) {
    int p=r->param;
    note_input(r,r->dt);
    if(p==0||p==1||p==2||p==3||p==4||p==5){
        mlx_array x=in(r,0), sc=make(r->dt,(int[]){1},1,r->seeds[1]);
        mlx_array sc0=mlx_array_new();
        OK(mlx_reshape(&sc0,sc,(int[]){},0,s));
        release(sc);
        if(p==0||p==4) RUN(mlx_add(&y,sc0,x,s));
        else if(p==1) RUN(mlx_add(&y,x,sc0,s));
        else if(p==2||p==5) RUN(mlx_multiply(&y,x,sc0,s));
        else {
            mlx_array p3=mlx_array_new_float(3.0f), p3c=mlx_array_new();
            OK(mlx_astype(&p3c,p3,r->dt,s));
            RUN(mlx_power(&y,x,p3c,s));
            release(p3c); release(p3);
        }
        release(sc0); release(x);
    } else if(p==6){
        mlx_array a=in(r,0), b=in(r,1);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
    } else if(p==7||p==8){
        int n1=r->dims[0]+1;
        mlx_array a_raw=make(r->dt,&n1,1,r->seeds[0]), a=mlx_array_new();
        OK(mlx_slice(&a,a_raw,(int[]){1},1,(int[]){n1},1,(int[]){1},1,s));
        release(a_raw);
        if(p==7){
            mlx_array one=mlx_array_new_float(1.0f), onec=mlx_array_new();
            OK(mlx_astype(&onec,one,r->dt,s));
            RUN(mlx_add(&y,onec,a,s));
            release(onec); release(one);
        } else {
            mlx_array b_raw=make(r->dt,&n1,1,r->seeds[1]), b=mlx_array_new();
            OK(mlx_slice(&b,b_raw,(int[]){1},1,(int[]){n1},1,(int[]){1},1,s));
            release(b_raw);
            RUN(mlx_add(&y,a,b,s));
            release(b);
        }
        release(a);
    } else if(p==9){
        int n2=r->dims[0]*2;
        mlx_array a_raw=make(r->dt,&n2,1,r->seeds[0]), b_raw=make(r->dt,&n2,1,r->seeds[1]);
        mlx_array a=mlx_array_new(), b=mlx_array_new();
        OK(mlx_slice(&a,a_raw,(int[]){0},1,(int[]){n2},1,(int[]){2},1,s));
        OK(mlx_slice(&b,b_raw,(int[]){0},1,(int[]){n2},1,(int[]){2},1,s));
        release(a_raw); release(b_raw);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
    } else if(p==10){
        mlx_array a=in(r,0);
        int bdims[2]={1,r->dims[1]};
        mlx_array b=make(r->dt,bdims,2,r->seeds[1]);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
    } else if(p==11){
        int tdims[2]={r->dims[1],r->dims[0]};
        mlx_array a_raw=make(r->dt,tdims,2,r->seeds[0]), b_raw=make(r->dt,tdims,2,r->seeds[1]);
        mlx_array a=mlx_array_new(), b=mlx_array_new();
        OK(mlx_transpose_axes(&a,a_raw,(int[]){1,0},2,s));
        OK(mlx_transpose_axes(&b,b_raw,(int[]){1,0},2,s));
        release(a_raw); release(b_raw);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
    } else if(p==12){
        mlx_array a=in(r,0);
        int bdims[3]={r->dims[0],1,r->dims[2]};
        mlx_array b=make(r->dt,bdims,3,r->seeds[1]);
        RUN(mlx_multiply(&y,a,b,s));
        release(b); release(a);
    } else if(p==13||p==15){
        int adims[4]={r->dims[0],1,r->dims[2],r->dims[3]};
        int bdims[4]={1,r->dims[1],r->dims[2],1};
        mlx_array a=make(r->dt,adims,4,r->seeds[0]), b=make(r->dt,bdims,4,r->seeds[1]);
        if(p==13) RUN(mlx_add(&y,a,b,s));
        else RUN(mlx_equal(&y,a,b,s));
        release(b); release(a);
    } else if(p==14){
        mlx_array a=in(r,0), b=in(r,1);
        RUN(mlx_greater(&y,a,b,s));
        release(b); release(a);
    } else if(p==16){
        mlx_array a=in(r,0), b=in(r,1);
        RUN(mlx_logical_and(&y,a,b,s));
        release(b); release(a);
    } else {
        mlx_array a1=make(r->dt,(int[]){1},1,r->seeds[0]), b1=make(r->dt,(int[]){1},1,r->seeds[1]);
        mlx_array a=mlx_array_new(), b=mlx_array_new();
        OK(mlx_reshape(&a,a1,(int[]){},0,s));
        OK(mlx_reshape(&b,b1,(int[]){},0,s));
        release(a1); release(b1);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
    }
}
X_FORM(f_softmax_last,mlx_softmax_axis(&y,x,-1,true,s))
// +100.0-shifted logits spanning non-integer negative deltas; chunk 1 (k>=4096) shifts up by +1.5
// so looped softmax exercises online max rescaling, fast::exp vs precise::exp, and low-precision reciprocal multiply.
// param: 0 = precise=false, 1 = precise=true.
static void f_softmax_shifted(const row *r) {
    note_input(r,r->dt);
    size_t outer=1,R=(size_t)r->dims[r->rank-1];
    for(int d=0;d<r->rank-1;d++) outer*=(size_t)r->dims[d];
    size_t n=outer*R;
    int seed=r->seeds[0];
    float *vals=malloc(n*sizeof(float));
    for(size_t o=0;o<outer;o++) {
        for(size_t k=0;k<R;k++) {
            float delta=(float)(((int64_t)(k+o*17)*seed+5)%73)*0.11f;
            float bump=(k>=4096) ? 1.5f : 0.f;
            vals[o*R+k]=100.f+bump-delta;
        }
    }
    mlx_array x=make_float_bits(r->dt,r->dims,r->rank,vals,n);
    free(vals);
    RUN(mlx_softmax_axis(&y,x,-1,r->param!=0,s));
    release(x);
}
// Multi-axis and empty-axis mlx_softmax_axes coverage matching Stock MLX ops.cpp:
// 0/1: 3D axes {0, 2} precise=false/true; 2/3: 2D axes {0, 1} precise=false/true;
// 4: empty axes on {1.0, +inf, -inf, NaN}; 5: 2D axes {0, 1} int32 (precise=false).
static void f_softmax_multi(const row *r) {
    int p=r->param;
    if(p==4) {
        note_input(r,r->dt);
        static const float edges[4]={1.f,INFINITY,-INFINITY,NAN};
        mlx_array x=make_float_bits(r->dt,r->dims,r->rank,edges,4);
        RUN(mlx_softmax_axes(&y,x,NULL,0,false,s));
        release(x);
        return;
    }
    mlx_array x=in(r,0);
    if(p==0||p==1) {
        const int axes[2]={0,2};
        RUN(mlx_softmax_axes(&y,x,axes,2,p==1,s));
    } else {
        const int axes[2]={0,1};
        RUN(mlx_softmax_axes(&y,x,axes,2,p==3,s));
    }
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
// k: (1,HKV,SK,D) seeds[0]; q: (1,HQ=2*HKV,SQ=3,D) seeds[1]; v: like k seeds[2];
// additive array mask (1,HQ,SQ,SK) with -inf tail and sinks (HQ) from seeds[3].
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
static void f_quantize(const row *r) {
    mlx_array part[3];
    quantize(r,&part[0],&part[1],&part[2]);
    emit(r->id,part[r->param]);
    for(int i=0;i<3;i++) release(part[i]);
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
// param = bits*10000 + group_size*10 + part: affine quantize of the hashed w: (N,K) seeds[0] at
// that width and group size. quantize_bits emits the part (0 packed, 1 scales, 2 biases);
// dequantize_bits emits the dequantized w in the row dtype.
static mlx_optional_int param_bits(const row *r) { return (mlx_optional_int){r->param/10000,true}; }
static mlx_optional_int param_group(const row *r) { return (mlx_optional_int){r->param/10%1000,true}; }
static void f_quantize_bits(const row *r) {
    mlx_array part[3];
    quantize_w(make_hashed(r),param_group(r),param_bits(r),&part[0],&part[1],&part[2]);
    emit(r->id,part[r->param%10]);
    for(int i=0;i<3;i++) release(part[i]);
}
static void f_dequantize_bits(const row *r) {
    mlx_array packed,scales,biases;
    quantize_w(make_hashed(r),param_group(r),param_bits(r),&packed,&scales,&biases);
    RUN(mlx_dequantize(&y,packed,scales,biases,param_group(r),param_bits(r),"affine",none,(mlx_optional_dtype){r->dt,true},s));
    release(packed); release(scales); release(biases);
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
static float bf16_hashed_value(size_t i,int seed) {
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
    mlx_array w=make_with(r->dt,(int[]){r->param,r->dims[1]},2,r->seeds[1],bf16_hashed_value);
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
static void f_sdpa_gqa8_causal(const row *r) { sdpa_gqa8_mode(r,r->param>1?"causal":"",none,false,false); }
static void f_sdpa_gqa4_causal(const row *r) {
    const int *d=r->dims;
    mlx_array k=signed_in(r,0),v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],4*d[1],r->param,d[3]},4,r->seeds[1],signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(q,k,v,scale,r->param>1?"causal":"",none,none,false));
    release(q); release(k); release(v);
}
static void f_sdpa_gqa1_causal(const row *r) {
    const int *d=r->dims;
    mlx_array k=signed_in(r,0),v=signed_in(r,2);
    mlx_array q=make_with(r->dt,(int[]){d[0],d[1],r->param,d[3]},4,r->seeds[1],signed_value);
    float scale=(float)(1.0/sqrt((double)d[3]));
    RUN(sdpa_call(q,k,v,scale,r->param>1?"causal":"",none,none,false));
    release(q); release(k); release(v);
}
static void f_sdpa_gqa8_nocausal(const row *r) { sdpa_gqa8_mode(r,"",none,false,false); }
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
static void f_sdpa_gqa8_fused_refusal(const row *r) { sdpa_gqa8_mode(r,r->param>1?"causal":"",none,true,true); }
// General GQA vector/2-pass/split SDPA: k, v are (B,HKV,SK,D) (seeds[0], seeds[2]);
// param = gqa * 100 + sq * 10 + causal_bit (0 or 1). q is (B, gqa*HKV, sq, D) (seeds[1]).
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
// Sliding-window causal vector/2-pass SDPA: k, v are (B,HKV,SK,D) (seeds[0], seeds[2]);
// gqa=2, sq=2, window_size=param, causal="causal". Compared bit-for-bit against stock's window call.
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
// Depthwise conv1d, kernel 4, stride 1, no padding, dilation param: x (1,L,C) is the row (seeds[0]);
// w (C,4,1) seeds[1].
static void f_conv1d_dw_k4(const row *r) {
    int c=r->dims[2];
    mlx_array x=signed_in(r,0),w=make_with(r->dt,(int[]){c,4,1},3,r->seeds[1],signed_value);
    RUN(mlx_conv1d(&y,x,w,1,0,r->param,c,s));
    release(x); release(w);
}
// Stock MLX 0.33.0 conv_1D_gpu branch matrix (`conv.cpp:1395-1597`): param selects one route/shape config.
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
// param: 0=2D multi-axis (2,3), 1=rank-expanding reps>ndim (2,1,3), 2=reps<ndim (3,),
// 3=5D all-5-axes tiled (2,2,2,2,2) (>MAX_DIMS expansion), 4=strided transposed 2D tiled (2,3).
static void f_tile_ext(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0){
        RUN(mlx_tile(&y,x,(int[]){2,3},2,s));
    }else if(r->param==1){
        RUN(mlx_tile(&y,x,(int[]){2,1,3},3,s));
    }else if(r->param==2){
        RUN(mlx_tile(&y,x,(int[]){3},1,s));
    }else if(r->param==3){
        RUN(mlx_tile(&y,x,(int[]){2,2,2,2,2},5,s));
    }else{
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose_axes(&xt,x,(int[]){1,0},2,s));
        RUN(mlx_tile(&y,xt,(int[]){2,3},2,s));
        release(xt);
    }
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
static void f_qmm_b6(const row *r) { qmm_bf16_form(r,6,0); }
static void f_qmm_b8(const row *r) { qmm_bf16_form(r,8,0); }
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
static void f_qmm_bf16_t(const row *r) { qmm_bf16_t_form(r,true,0); }
static void f_qmm_bf16_t_offset(const row *r) { qmm_bf16_t_form(r,true,1); }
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
static void f_qmm_f32_t(const row *r) { qmm_f32_form(r,true); }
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
static void f_qmm_f16_t(const row *r) { qmm_f16_form(r,true,0); }
static void f_qmm_f16_t_offset(const row *r) { qmm_f16_form(r,true,1); }
static void f_qmm_f16_n(const row *r) { qmm_f16_form(r,false,0); }
static void f_dequantize(const row *r) {
    mlx_array packed,scales,biases;
    quantize(r,&packed,&scales,&biases);
    RUN(mlx_dequantize(&y,packed,scales,biases,group64,bits4,"affine",none,(mlx_optional_dtype){r->dt,true},s));
    release(packed); release(scales); release(biases);
}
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
static void f_mxfp_quantize(const row *r) {
    mlx_array part[2];
    if(r->param>=6) {
        mlx_array w=make_with(r->dt,r->dims,r->rank,r->seeds[0],ramp_value);
        note_input(r,r->dt);
        mlx_array gs_arr;
        if(r->param<8) {
            gs_arr=mlx_array_new_float(1.75f);
        } else {
            gs_arr=mlx_array_new();
            mlx_array aw=mlx_array_new();
            OK(mlx_abs(&aw,w,s));
            OK(mlx_max(&gs_arr,aw,false,s));
            release(aw);
        }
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
        RUN(mlx_quantized_matmul(&y,x,packed,scales,none,true,mxfp_group(1),mxfp_bits(1),"mxfp4",s));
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
static void ignore_error(const char *msg,void *data) { (void)msg; (void)data; }
typedef struct { int calls; char last[256]; } err_capture;
static void noop_dtor(void *data) { (void)data; }
static void capture_error(const char *msg,void *data) {
    err_capture *c=(err_capture *)data;
    ++c->calls;
    if(msg) { snprintf(c->last,sizeof c->last,"%s",msg); } else { c->last[0]=0; }
}
static void emit_saved_file(const char *id,int rc,const char *path) {
    uint8_t buf[4096];
    buf[0]=(uint8_t)(rc & 0xff);
    FILE *fp=fopen(path,"rb");
    size_t len=2;
    if(fp) {
        buf[1]=1;
        size_t n=fread(buf+2,1,sizeof(buf)-2,fp);
        fclose(fp);
        remove(path);
        len=2+n;
    } else {
        buf[1]=0;
    }
    int d=(int)len;
    mlx_array a=mlx_array_new_data(buf,&d,1,MLX_UINT8);
    emit(id,a);
    release(a);
}
// A result keeps the memory order MLX gives it: its strides, then the float32 sum over it, whose kernel (and rounding)
// depends on that order. The input is transposed (batch and row axes swapped, the last axis dense for 5 to 8).
static mlx_array layout_op(const row *r,int k) {
    note_input(r,r->dt);
    mlx_array x=make_with(r->dt,r->dims,r->rank,r->seeds[0],signed_value),v=mlx_array_new(),y=mlx_array_new();
    if(k<5) OK(mlx_transpose(&v,x,s)); else OK(mlx_transpose_axes(&v,x,(int[]){1,0,2},3,s));
    mlx_array none={0};
    switch(k){
        case 0: OK(mlx_astype(&y,v,r->dt==MLX_FLOAT32?MLX_BFLOAT16:MLX_FLOAT32,s)); break;
        case 1: OK(mlx_exp(&y,v,s)); break;
        case 2: OK(mlx_add(&y,v,v,s)); break;
        case 3: { mlx_array c=mlx_array_new_float(1.5f); OK(mlx_multiply(&y,v,c,s)); release(c); break; }
        case 4: OK(mlx_softmax_axis(&y,v,-1,false,s)); break;
        case 5: OK(mlx_softmax_axis(&y,v,-1,true,s)); break;
        case 6: OK(mlx_fast_rms_norm(&y,v,none,1e-5f,s)); break;
        case 7: OK(mlx_fast_layer_norm(&y,v,none,none,1e-5f,s)); break;
        case 8: OK(mlx_astype(&y,v,r->dt==MLX_FLOAT32?MLX_BFLOAT16:MLX_FLOAT32,s)); break;
        default: exit(3);
    }
    release(x); release(v);
    return y;
}
static void f_layout_strides(const row *r) { mlx_array y=layout_op(r,r->param); emit_strides(r->id,y); release(y); }
static void f_layout_sum(const row *r) {
    mlx_array y=layout_op(r,r->param),f=mlx_array_new(),t=mlx_array_new();
    OK(mlx_astype(&f,y,MLX_FLOAT32,s));
    OK(mlx_sum(&t,f,false,s));
    emit(r->id,t);
    release(y); release(f); release(t);
}
static void f_layout_value(const row *r) { mlx_array y=layout_op(r,r->param); emit(r->id,y); release(y); }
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
// The input of the save rows: 0 as made, 1 transposed, 2 every other element of the last axis.
static mlx_array save_input(const row *r) {
    mlx_stream w=r->dt==MLX_FLOAT64?cpu_s:s;
    if(r->dt==MLX_FLOAT64) note_input(r,r->dt);
    mlx_array x=r->dt==MLX_FLOAT64?make_f64(r->dims,r->rank,r->seeds[0],false):in(r,0),v=mlx_array_new();
    if(r->param==0){ release(v); return x; }
    if(r->param==1) OK(mlx_transpose(&v,x,w));
    else {
        int start[6]={0},stride[6]={1,1,1,1,1,1};
        stride[r->rank-1]=2;
        OK(mlx_slice(&v,x,start,(size_t)r->rank,r->dims,(size_t)r->rank,stride,(size_t)r->rank,w));
    }
    release(x);
    return v;
}
static void f_save_npy(const row *r) {
    char dir[]="/tmp/qs-parity-npy-XXXXXX",path[96],full[96];
    if(!mkdtemp(dir)) exit(2);
    snprintf(path,sizeof path,"%s/out",dir);
    snprintf(full,sizeof full,"%s/out.npy",dir);
    mlx_array x=save_input(r);
    int rc=mlx_save(path,x);
    emit_saved_file(r->id,rc,full);
    rmdir(dir);
    release(x);
}
static void f_save_npy_writer(const row *r) {
    static mem_io m; memset(&m,0,sizeof m);
    mlx_array x=save_input(r);
    mlx_io_writer w=mlx_io_writer_new(&m,mem_vtable);
    OK(mlx_save_writer(w,x));
    OK(mlx_io_writer_free(w));
    m.data[m.len++]=(uint8_t)m.freed;
    emit_bytes(r->id,m.data,m.len);
    release(x);
}
static void f_load_npy_reader(const row *r) {
    static mem_io m; memset(&m,0,sizeof m);
    mlx_array x=save_input(r),y=mlx_array_new();
    mlx_io_writer w=mlx_io_writer_new(&m,mem_vtable);
    OK(mlx_save_writer(w,x));
    OK(mlx_io_writer_free(w));
    m.pos=0;
    mlx_io_reader rd=mlx_io_reader_new(&m,mem_vtable);
    OK(mlx_load_reader(&y,rd,cpu_s));
    OK(mlx_array_eval(y));
    OK(mlx_io_reader_free(rd));
    emit(r->id,y);
    release(y);
    release(x);
}
static void f_safetensors_stream(const row *r) {
    static mem_io m; memset(&m,0,sizeof m);
    mlx_array x=save_input(r),y=mlx_array_new();
    mlx_map_string_to_array a=mlx_map_string_to_array_new(),b=mlx_map_string_to_array_new();
    mlx_map_string_to_string c=mlx_map_string_to_string_new(),d=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(a,"x",x));
    OK(mlx_map_string_to_string_insert(c,"k","v"));
    mlx_io_writer w=mlx_io_writer_new(&m,mem_vtable);
    OK(mlx_save_safetensors_writer(w,a,c));
    OK(mlx_io_writer_free(w));
    if(r->seeds[0]%2==0) { emit_bytes(r->id,m.data,m.len); }
    else {
        m.pos=0;
        mlx_io_reader rd=mlx_io_reader_new(&m,mem_vtable);
        OK(mlx_load_safetensors_reader(&b,&d,rd,cpu_s));
        OK(mlx_map_string_to_array_get(&y,b,"x"));
        OK(mlx_array_eval(y));
        OK(mlx_io_reader_free(rd));
        emit(r->id,y);
    }
    OK(mlx_map_string_to_array_free(a)); OK(mlx_map_string_to_array_free(b));
    OK(mlx_map_string_to_string_free(c)); OK(mlx_map_string_to_string_free(d));
    release(y);
    release(x);
}
static int key_order(const void *a,const void *b){ return strcmp(*(char *const*)a,*(char *const*)b); }
// Device, stream, memory, vector and CUDA exports: one text of every answer that does not depend on the program's history.
static void f_runtime_text(const row *r) {
    char out[2048]; int n=0;
#define PUT(...) n+=snprintf(out+n,sizeof out-(size_t)n,__VA_ARGS__)
    mlx_device gpu=mlx_device_new_type(MLX_GPU,0),cpu=mlx_device_new_type(MLX_CPU,0);
    mlx_string t=mlx_string_new();
    OK(mlx_device_tostring(&t,gpu)); PUT("%s;",mlx_string_data(t));
    OK(mlx_device_tostring(&t,cpu)); PUT("%s;",mlx_string_data(t));
    OK(mlx_stream_tostring(&t,s)); PUT("%.23s;",mlx_string_data(t));
    int idx=-1; OK(mlx_stream_get_index(&idx,s)); PUT("%d;",idx>=0);
    mlx_stream u=mlx_stream_new_thread_unsafe(gpu); mlx_device ud=mlx_device_new();
    OK(mlx_stream_get_device(&ud,u)); PUT("%d;",mlx_device_equal(ud,gpu));
    mlx_stream_thread_local tls=mlx_stream_thread_local_new(gpu);
    OK(mlx_synchronize_thread_local(tls)); OK(mlx_stream_thread_local_free(tls));
    mlx_device_info info=mlx_device_info_new(); OK(mlx_device_info_get(&info,gpu));
    mlx_vector_string keys=mlx_vector_string_new(); OK(mlx_device_info_get_keys(&keys,info));
    char *names[16]; size_t nk=mlx_vector_string_size(keys);
    for(size_t i=0;i<nk&&i<16;i++) OK(mlx_vector_string_get(&names[i],keys,i));
    qsort(names,nk,sizeof names[0],key_order);
    for(size_t i=0;i<nk;i++) PUT("%s,",names[i]);
    size_t v=0; OK(mlx_device_info_get_size(&v,info,"memory_size")); PUT("%zu;",v);
    OK(mlx_device_info_get_size(&v,info,"resource_limit")); PUT("%zu;",v);
    char *none;
    mlx_set_error_handler(ignore_error,NULL,NULL);
    PUT("%d;",mlx_vector_string_get(&none,keys,nk)!=0);
    mlx_set_error_handler(report_error,NULL,NULL);
    OK(mlx_vector_string_free(keys)); OK(mlx_device_info_free(info));
    size_t before=0,old=0,now=0;
    OK(mlx_get_memory_limit(&before)); OK(mlx_set_memory_limit(&old,before)); OK(mlx_get_memory_limit(&now)); PUT("%d;",before==old&&now==before);
    mlx_array a=mlx_array_new_int(3),b=mlx_array_new_int(4);
    mlx_vector_array va=mlx_vector_array_new_data((mlx_array[]){a,b},2),vb=mlx_vector_array_new_value(b);
    OK(mlx_vector_array_set(&vb,va)); PUT("%zu;",mlx_vector_array_size(vb));
    OK(mlx_get_array_buffer_size(&v,vb)); PUT("%d;",v>0);
    OK(mlx_vector_array_free(va)); OK(mlx_vector_array_free(vb)); release(a); release(b);
    bool cuda=true; OK(mlx_cuda_is_available(&cuda)); PUT("%d;",cuda);
    mlx_vector_string archs=mlx_vector_string_new(); OK(mlx_cuda_get_arch_list(&archs)); PUT("%zu;",mlx_vector_string_size(archs)); OK(mlx_vector_string_free(archs));
    mlx_fast_cuda_kernel_config c=mlx_fast_cuda_kernel_config_new();
    PUT("%d",mlx_fast_cuda_kernel_config_set_grid(c,1,1,1)|mlx_fast_cuda_kernel_config_set_thread_group(c,1,1,1)|
        mlx_fast_cuda_kernel_config_set_init_value(c,0)|mlx_fast_cuda_kernel_config_set_verbose(c,false)|
        mlx_fast_cuda_kernel_config_add_output_arg(c,(int[]){1},1,MLX_FLOAT32)|mlx_fast_cuda_kernel_config_add_template_arg_int(c,"a",1)|
        mlx_fast_cuda_kernel_config_add_template_arg_bool(c,"b",true)|mlx_fast_cuda_kernel_config_add_template_arg_dtype(c,"c",MLX_FLOAT32));
    mlx_vector_array res=mlx_vector_array_new(),none_in=mlx_vector_array_new();
    mlx_vector_string ns=mlx_vector_string_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    mlx_fast_cuda_kernel k=mlx_fast_cuda_kernel_new("k",ns,ns,"","",true,0);
    PUT("%d%d;",k.ctx!=NULL,mlx_fast_cuda_kernel_apply(&res,k,none_in,c,s)!=0);
    mlx_set_error_handler(report_error,NULL,NULL);
    mlx_fast_cuda_kernel_free(k); mlx_fast_cuda_kernel_config_free(c);
    OK(mlx_vector_array_free(res)); OK(mlx_vector_array_free(none_in)); OK(mlx_vector_string_free(ns)); OK(mlx_string_free(t));
#undef PUT
    emit_bytes(r->id,(const uint8_t*)out,(size_t)n);
}
// mlx_save_safetensors' file name rule, read back from the file system: x saved to <dir>/out and to
// <dir>/w.safetensors in a fresh directory; 1 where <dir>/out, <dir>/out.safetensors,
// <dir>/w.safetensors and <dir>/w.safetensors.safetensors exist.
static void f_save_safetensors_suffix(const row *r) {
    char dir[]="/tmp/qs-parity-save-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"x",x));
    char out[96],w[96];
    snprintf(out,sizeof out,"%s/out",dir);
    snprintf(w,sizeof w,"%s/w.safetensors",dir);
    OK(mlx_save_safetensors(out,m,meta));
    OK(mlx_save_safetensors(w,m,meta));
    static const char *names[4]={"out","out.safetensors","w.safetensors","w.safetensors.safetensors"};
    int32_t exists[4];
    for(int i=0;i<4;i++){
        char p[128];
        snprintf(p,sizeof p,"%s/%s",dir,names[i]);
        exists[i]=access(p,F_OK)==0;
        remove(p);
    }
    rmdir(dir);
    emit_ints(r->id,exists,4);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}
// P02: empty path "" becomes ".safetensors" in cwd and saves with rc 0.
static void f_save_safetensors_empty_path(const row *r) {
    char old_cwd[1024];
    if(!getcwd(old_cwd,sizeof old_cwd)) exit(2);
    char dir[]="/tmp/qs-parity-p02-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    if(chdir(dir)!=0) exit(2);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"x",x));
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int rc=mlx_save_safetensors("",m,meta);
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_saved_file(r->id,rc,".safetensors");
    if(chdir(old_cwd)!=0) exit(2);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}
// H01: top-level header keys in bytewise order, with "__metadata__" sorted among tensor keys ("A" < "__metadata__" < "a").
static void f_save_safetensors_header_key_order(const row *r) {
    char dir[]="/tmp/qs-parity-h01-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"a",x));
    OK(mlx_map_string_to_array_insert(m,"A",x));
    OK(mlx_map_string_to_string_insert(meta,"k","v"));
    int rc=mlx_save_safetensors(out,m,meta);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}
// H02: tensor entry fields in alphabetical order: data_offsets, dtype, shape.
static void f_save_safetensors_entry_field_order(const row *r) {
    char dir[]="/tmp/qs-parity-h02-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"a",x));
    OK(mlx_map_string_to_string_insert(meta,"k","v"));
    int rc=mlx_save_safetensors(out,m,meta);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}
// H03: empty metadata map writes "__metadata__":null.
static void f_save_safetensors_empty_metadata(const row *r) {
    char dir[]="/tmp/qs-parity-h03-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"a",x));
    int rc=mlx_save_safetensors(out,m,meta);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}
// H04: null metadata map fails with rc 1 and leaves no file.
static void f_save_safetensors_null_metadata(const row *r) {
    char dir[]="/tmp/qs-parity-h04-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    OK(mlx_map_string_to_array_insert(m,"a",x));
    mlx_map_string_to_string null_meta={NULL};
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int rc=mlx_save_safetensors(out,m,null_meta);
    mlx_set_error_handler(report_error,NULL,NULL);
    int32_t res[2]={rc,access(out,F_OK)==0};
    remove(out);
    rmdir(dir);
    emit_ints(r->id,res,2);
    OK(mlx_map_string_to_array_free(m));
    release(x);
}
// H11: mlx_array_new_data for float64 returns non-NULL; saving float64 fails with "received invalid dtype", rc 1, no file.
static void f_save_safetensors_float64(const row *r) {
    char dir[]="/tmp/qs-parity-h11-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_device prev=mlx_device_new(),cpu=mlx_device_new_type(MLX_CPU,0);
    OK(mlx_get_default_device(&prev));
    OK(mlx_set_default_device(cpu));
    double vals[2]={1.0,2.0};
    int dims[1]={2};
    mlx_array f64=mlx_array_new_data(vals,dims,1,MLX_FLOAT64);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"f",f64));
    err_capture cap={0,{0}};
    mlx_set_error_handler(capture_error,&cap,noop_dtor);
    int rc=mlx_save_safetensors(out,m,meta);
    mlx_set_error_handler(report_error,NULL,NULL);
    OK(mlx_set_default_device(prev));
    OK(mlx_device_free(cpu));
    OK(mlx_device_free(prev));
    int32_t res[4]={f64.ctx!=NULL,rc,access(out,F_OK)==0,strstr(cap.last,"received invalid dtype")!=NULL};
    remove(out);
    rmdir(dir);
    emit_ints(r->id,res,4);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(f64);
}
// H12: pack tensor data by descending element size, then name, so larger dtypes stay aligned.
static void f_save_safetensors_data_order(const row *r) {
    char dir[]="/tmp/qs-parity-h12-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array f32=in(r,0);
    uint8_t u8v[3]={1,2,3};
    int u8d[1]={3};
    mlx_array u8=mlx_array_new_data(u8v,u8d,1,MLX_UINT8);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"a",u8));
    OK(mlx_map_string_to_array_insert(m,"b",f32));
    int rc=mlx_save_safetensors(out,m,meta);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(u8);
    release(f32);
}
// H19: invalid UTF-8 in tensor key, metadata key, or metadata value fails with rc 1 and leaves no file.
static void f_save_safetensors_invalid_utf8(const row *r) {
    char dir[]="/tmp/qs-parity-h19-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char p1[128],p2[128],p3[128];
    snprintf(p1,sizeof p1,"%s/k.safetensors",dir);
    snprintf(p2,sizeof p2,"%s/mv.safetensors",dir);
    snprintf(p3,sizeof p3,"%s/mk.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m1=mlx_map_string_to_array_new();
    mlx_map_string_to_array m2=mlx_map_string_to_array_new();
    mlx_map_string_to_string empty_meta=mlx_map_string_to_string_new();
    mlx_map_string_to_string bad_mv=mlx_map_string_to_string_new();
    mlx_map_string_to_string bad_mk=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m1,"\xff",x));
    OK(mlx_map_string_to_array_insert(m2,"a",x));
    OK(mlx_map_string_to_string_insert(bad_mv,"k","\xfe"));
    OK(mlx_map_string_to_string_insert(bad_mk,"\xfe","v"));
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int rc1=mlx_save_safetensors(p1,m1,empty_meta);
    int rc2=mlx_save_safetensors(p2,m2,bad_mv);
    int rc3=mlx_save_safetensors(p3,m2,bad_mk);
    mlx_set_error_handler(report_error,NULL,NULL);
    int32_t res[6]={rc1,access(p1,F_OK)==0,rc2,access(p2,F_OK)==0,rc3,access(p3,F_OK)==0};
    remove(p1); remove(p2); remove(p3);
    rmdir(dir);
    emit_ints(r->id,res,6);
    OK(mlx_map_string_to_string_free(empty_meta));
    OK(mlx_map_string_to_string_free(bad_mv));
    OK(mlx_map_string_to_string_free(bad_mk));
    OK(mlx_map_string_to_array_free(m1));
    OK(mlx_map_string_to_array_free(m2));
    release(x);
}
// H20: tensor named "__metadata__" overwrites the metadata entry with rc 0.
static void f_save_safetensors_metadata_tensor_name(const row *r) {
    char dir[]="/tmp/qs-parity-h20-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"__metadata__",x));
    OK(mlx_map_string_to_string_insert(meta,"k","v"));
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int rc=mlx_save_safetensors(out,m,meta);
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}
// D09: empty tensor map writes stock's 32-byte file ({"__metadata__":null} padded to 24 bytes).
static void f_save_safetensors_empty_map(const row *r) {
    char dir[]="/tmp/qs-parity-d09-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    int rc=mlx_save_safetensors(out,m,meta);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
}
// E04: error handler receives the current error's message, not an older latched message.
static void f_save_safetensors_error_handler_current(const row *r) {
    char dir[]="/tmp/qs-parity-e04-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0),tmp_out=mlx_array_new();
    mlx_map_string_to_array null_m={NULL};
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    err_capture cap={0,{0}};
    char msg1[256]={0},msg2[256]={0};
    mlx_set_error_handler(capture_error,&cap,noop_dtor);
    (void)mlx_bitwise_and(&tmp_out,x,x,s);
    snprintf(msg1,sizeof msg1,"%s",cap.last);
    (void)mlx_save_safetensors(out,null_m,meta);
    snprintf(msg2,sizeof msg2,"%s",cap.last);
    mlx_set_error_handler(report_error,NULL,NULL);
    remove(out);
    rmdir(dir);
    int32_t res[4]={cap.calls==2,msg1[0]!=0,msg2[0]!=0,strcmp(msg1,msg2)!=0};
    emit_ints(r->id,res,4);
    OK(mlx_map_string_to_string_free(meta));
    release(tmp_out);
    release(x);
}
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
static const struct { int n; int axes[3]; bool keep; } sum_cases[]={
    {0,{0},false},{1,{1},true},{2,{0,2},false},{2,{2,0},true},{2,{1,2},false},{3,{0,1,2},true},
    {2,{-1,-3},false},{2,{0,1},true}};
static void f_sum_axes(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    RUN(mlx_sum_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}
static mlx_array ints(mlx_dtype dt,const int64_t *v,const int *dims,int rank) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=dims[i];
    unsigned char *data=malloc(n*8+1);
    for(size_t i=0;i<n;i++) switch(dt){
        case MLX_INT8: ((int8_t*)data)[i]=(int8_t)v[i]; break;
        case MLX_UINT8: ((uint8_t*)data)[i]=(uint8_t)v[i]; break;
        case MLX_INT16: ((int16_t*)data)[i]=(int16_t)v[i]; break;
        case MLX_UINT16: ((uint16_t*)data)[i]=(uint16_t)v[i]; break;
        case MLX_INT32: ((int32_t*)data)[i]=(int32_t)v[i]; break;
        case MLX_UINT32: ((uint32_t*)data)[i]=(uint32_t)v[i]; break;
        case MLX_INT64: ((int64_t*)data)[i]=v[i]; break;
        case MLX_UINT64: ((uint64_t*)data)[i]=(uint64_t)v[i]; break;
        case MLX_BOOL: ((bool*)data)[i]=v[i]!=0; break;
        case MLX_FLOAT32: ((float*)data)[i]=(float)v[i]; break;
        default: exit(3);
    }
    mlx_array a=mlx_array_new_data(data,dims,rank,dt);
    free(data);
    return a;
}
// Cases 0-1 are a[idx] as the binding calls it: axis 0, whole rows.
static void f_gather(const row *r) {
    mlx_array a=in(r,0);
    const int *d=r->dims;
    mlx_array ix[3];
    int n=0,axes[3]={0,0,0},slice[3];
    switch(r->param){
        case 0: ix[n++]=ints(MLX_INT32,(int64_t[]){3,-1,0,d[0]-2,1,-d[0]},(int[]){2,3},2);
                slice[0]=1; slice[1]=d[1]; break;
        case 1: ix[n++]=ints(MLX_UINT8,(int64_t[]){3,0,1,2},(int[]){4},1);
                slice[0]=1; slice[1]=d[1]; break;
        case 2: ix[n++]=ints(MLX_INT32,(int64_t[]){0,-1,2},(int[]){3,1},2);
                ix[n++]=ints(MLX_INT32,(int64_t[]){4,-2},(int[]){1,2},2);
                axes[1]=2; slice[0]=1; slice[1]=d[1]; slice[2]=1; break;
        case 3: ix[n++]=ints(MLX_INT32,(int64_t[]){1,-1,0,3},(int[]){4},1);
                axes[0]=1; slice[0]=2; slice[1]=1; slice[2]=3; break;
        case 4: slice[0]=2; slice[1]=3; slice[2]=4; break;
        case 5: ix[n++]=ints(MLX_INT64,(int64_t[]){-1,-d[1],2,0},(int[]){2,2},2);
                axes[0]=1; slice[0]=d[0]; slice[1]=1; slice[2]=d[2]; break;
        case 6: ix[n++]=ints(MLX_INT32,(int64_t[]){0,-2,3,-d[0]},(int[]){2,2},2);
                slice[0]=2; slice[1]=d[1]; break;
        case 7: ix[n++]=ints(MLX_INT8,(int64_t[]){-1,-d[0],0,2},(int[]){2,2},2);
                slice[0]=1; slice[1]=d[1]; break;
        case 8: ix[n++]=ints(MLX_INT16,(int64_t[]){-1,-d[0],0,2},(int[]){2,2},2);
                slice[0]=1; slice[1]=d[1]; break;
        case 9: ix[n++]=ints(MLX_INT8,(int64_t[]){-1,-d[1],2,0},(int[]){2,2},2);
                axes[0]=1; slice[0]=d[0]; slice[1]=1; slice[2]=d[2]; break;
        case 10: ix[n++]=ints(MLX_INT16,(int64_t[]){-1,-d[1],2,0},(int[]){2,2},2);
                 axes[0]=1; slice[0]=d[0]; slice[1]=1; slice[2]=d[2]; break;
        // One element per index triple; the second index broadcasts.
        case 11: ix[n++]=ints(MLX_INT64,(int64_t[]){0,1,2,-1,1,0},(int[]){2,3},2);
                 ix[n++]=ints(MLX_UINT32,(int64_t[]){5,0,2},(int[]){1,3},2);
                 ix[n++]=ints(MLX_INT64,(int64_t[]){-1,4,0,1,-2,3},(int[]){2,3},2);
                 axes[1]=1; axes[2]=2; slice[0]=slice[1]=slice[2]=1; break;
        // Neither the array nor the index is row contiguous.
        case 12: { mlx_array t=mlx_array_new(),u=mlx_array_new(),raw=ints(MLX_INT32,(int64_t[]){0,1,2,-1,3,-2},(int[]){2,3},2);
                 OK(mlx_transpose_axes(&t,a,(int[]){2,0,1},3,s)); release(a); a=t;
                 OK(mlx_transpose_axes(&u,raw,(int[]){1,0},2,s)); release(raw); ix[n++]=u;
                 slice[0]=1; slice[1]=2; slice[2]=3; break; }
        // Three rank-3 unsigned index arrays mixing uint64, uint32 (with broadcast) and uint16.
        case 13: ix[n++]=ints(MLX_UINT64,(int64_t[]){0,1,2,3,1,0},(int[]){1,2,3},3);
                 ix[n++]=ints(MLX_UINT32,(int64_t[]){5,0,2},(int[]){1,1,3},3);
                 ix[n++]=ints(MLX_UINT16,(int64_t[]){4,0,2,1,3,2},(int[]){1,2,3},3);
                 axes[1]=1; axes[2]=2; slice[0]=slice[1]=slice[2]=1; break;
        // Reversed (negative-stride) source [d0-1, d1-1, d2-1] and reversed index view [3].
        case 14: { mlx_array ra=mlx_array_new(),ri=mlx_array_new(),raw=ints(MLX_INT32,(int64_t[]){0,1,-1,2},(int[]){4},1);
                 OK(mlx_slice(&ra,a,(int[]){d[0]-1,d[1]-1,d[2]-1},3,(int[]){0,0,0},3,(int[]){-1,-1,-1},3,s)); release(a); a=ra;
                 OK(mlx_slice(&ri,raw,(int[]){3},1,(int[]){0},1,(int[]){-1},1,s)); release(raw); ix[n++]=ri;
                 axes[0]=1; slice[0]=2; slice[1]=1; slice[2]=3; break; }
        // Narrow signed/unsigned indices (int8, int16, uint8) with negative in-range values.
        case 15: ix[n++]=ints(MLX_INT8,(int64_t[]){-1,0,-d[0],2},(int[]){2,2},2);
                 ix[n++]=ints(MLX_INT16,(int64_t[]){-2,3,-d[1],1},(int[]){2,2},2);
                 ix[n++]=ints(MLX_UINT8,(int64_t[]){4,0,2,1},(int[]){2,2},2);
                 axes[1]=1; axes[2]=2; slice[0]=slice[1]=slice[2]=1; break;
        // Scalar (0-d) index array on axis 1.
        case 16: ix[n++]=ints(MLX_INT32,(int64_t[]){-2},(int[]){},0);
                 axes[0]=1; slice[0]=2; slice[1]=1; slice[2]=3; break;
    }
    mlx_vector_array v=mlx_vector_array_new_data(ix,n);
    RUN(mlx_gather(&y,a,v,axes,n,slice,r->rank,s));
    OK(mlx_vector_array_free(v));
    for(int i=0;i<n;i++) release(ix[i]);
    release(a);
}
static void ignore_error(const char *msg,void *data);
static void f_gather_refusals(const row *r) {
    mlx_array a=in(r,0),out=mlx_array_new();
    mlx_array i1=ints(MLX_INT32,(int64_t[]){0,1},(int[]){2},1),i3=ints(MLX_INT32,(int64_t[]){0,1,0},(int[]){3},1);
    mlx_array ib=ints(MLX_BOOL,(int64_t[]){1,0},(int[]){2},1),ifl=ints(MLX_FLOAT32,(int64_t[]){0,1},(int[]){2},1);
    const int *d=r->dims;
    int whole[3]={1,d[1],d[2]},big[3]={1,d[1]+1,d[2]};
    mlx_vector_array vb=mlx_vector_array_new_data(&ib,1),vf=mlx_vector_array_new_data(&ifl,1);
    mlx_vector_array v1=mlx_vector_array_new_data(&i1,1),v2=mlx_vector_array_new_data((mlx_array[]){i1,i1},2);
    mlx_vector_array v13=mlx_vector_array_new_data((mlx_array[]){i1,i3},2);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[8];
    refused[0]=mlx_gather(&out,a,vb,(int[]){0},1,whole,3,s)!=0;
    refused[1]=mlx_gather(&out,a,vf,(int[]){0},1,whole,3,s)!=0;
    refused[2]=mlx_gather(&out,a,v2,(int[]){1,1},2,(int[]){1,1,d[2]},3,s)!=0;
    refused[3]=mlx_gather(&out,a,v1,(int[]){-3},1,whole,3,s)!=0;
    refused[4]=mlx_gather(&out,a,v2,(int[]){0},1,whole,3,s)!=0;
    refused[5]=mlx_gather(&out,a,v1,(int[]){0},1,big,3,s)!=0;
    refused[6]=mlx_gather(&out,a,v1,(int[]){0},1,whole,2,s)!=0;
    refused[7]=mlx_gather(&out,a,v13,(int[]){0,1},2,(int[]){1,1,d[2]},3,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,8);
    OK(mlx_vector_array_free(vb)); OK(mlx_vector_array_free(vf)); OK(mlx_vector_array_free(v1));
    OK(mlx_vector_array_free(v2)); OK(mlx_vector_array_free(v13));
    release(i1); release(i3); release(ib); release(ifl); release(out); release(a);
}

// Stock MLX v0.33.0 indexing parity form (#1369): exercises gather_front (wpt=1/2), gather
// (incl. 4-index JIT tail), take/take_axis, gather_axis (cc/ncnc + broadcast), scatter_axis
// (none/sum + nc + broadcast), scatter (none/add/max/min/prod + nidx=0,1,2,3 + nwork=1,4),
// and masked_scatter (full/prefix mask, non-contiguous src, broadcast value, OOB true count).
static void f_stock_indexing_1369(const row *r) {
    const int *d=r->dims;
    switch(r->param) {
        case 0: { // take_axis axis=0 -> gather_front wpt=2 (sizeof<4, slice>8) / wpt=1 (sizeof>=4)
            mlx_array a=in(r,0);
            mlx_array idx=ints(MLX_INT32,(int64_t[]){0,-1,3,-d[0],2,1},(int[]){2,3},2);
            RUN(mlx_take_axis(&y,a,idx,0,s));
            release(idx); release(a);
            break;
        }
        case 1: { // take_axis axis=0 -> gather_front wpt=1 (slice_size == 8) with int64 indices
            mlx_array a=in(r,0);
            mlx_array idx=ints(MLX_INT64,(int64_t[]){-1,0,4,-d[0],2},(int[]){5},1);
            RUN(mlx_take_axis(&y,a,idx,0,s));
            release(idx); release(a);
            break;
        }
        case 2: { // take_axis axis=1 on 3D (general gather + transpose + squeeze)
            mlx_array a=in(r,0);
            mlx_array idx=ints(MLX_INT16,(int64_t[]){-1,0,2,-d[1]},(int[]){2,2},2);
            RUN(mlx_take_axis(&y,a,idx,1,s));
            release(idx); release(a);
            break;
        }
        case 3: { // take on transposed + reversed source
            mlx_array a=in(r,0), t=mlx_array_new(), rev=mlx_array_new();
            OK(mlx_transpose_axes(&t,a,(int[]){2,0,1},3,s));
            OK(mlx_slice(&rev,t,(int[]){d[2]-1,d[0]-1,d[1]-1},3,(int[]){0,0,0},3,(int[]){-1,-1,-1},3,s));
            mlx_array idx=ints(MLX_INT32,(int64_t[]){0,-1,7,-5,12,3},(int[]){2,3},2);
            RUN(mlx_take(&y,rev,idx,s));
            release(idx); release(rev); release(t); release(a);
            break;
        }
        case 4: { // take_along_axis cc with uint16 indices
            mlx_array a=in(r,0);
            mlx_array idx=ints(MLX_UINT16,(int64_t[]){
                0,2,1,3, 4,1,0,2, 3,0,4,1,
                1,3,2,0, 2,4,1,3, 0,1,3,4
            },(int[]){2,3,4},3);
            RUN(mlx_take_along_axis(&y,a,idx,1,s));
            release(idx); release(a);
            break;
        }
        case 5: { // take_along_axis ncnc (transposed src + transposed int8 idx with broadcast + negative wrap)
            mlx_array a=in(r,0), at=mlx_array_new();
            OK(mlx_transpose_axes(&at,a,(int[]){1,0,2},3,s)); // [d1, d0, d2] = [6, 4, 5]
            mlx_array raw2=ints(MLX_INT8,(int64_t[]){-1,0,2,-4, 1,-2,3,0, -3,1,0,-1, 2,-1,0,1, -2,3,1,-4},(int[]){5,4},2);
            mlx_array rt2=mlx_array_new(), idx2=mlx_array_new();
            OK(mlx_transpose_axes(&rt2,raw2,(int[]){1,0},2,s)); // [4, 5] non-contiguous
            OK(mlx_expand_dims(&idx2,rt2,0,s));                 // [1, 4, 5] broadcasts dim 0 -> 6
            RUN(mlx_take_along_axis(&y,at,idx2,1,s));
            release(idx2); release(rt2); release(raw2); release(at); release(a);
            break;
        }
        case 6: { // put_along_axis: strictly unique indices per lane (k=0,1,2 -> distinct mod 6), transposed nc upd + negative wrap
            mlx_array a=in(r,0); // [4, 6, 5]
            int8_t idx_vals[4*3*5];
            for(int o=0;o<4;o++) for(int k=0;k<3;k++) for(int inn=0;inn<5;inn++) {
                int v=(k*2+o+inn)%6;
                idx_vals[(o*3+k)*5+inn]=(int8_t)((k==1)?(v-6):v);
            }
            mlx_array idx=mlx_array_new_data(idx_vals,(int[]){4,3,5},3,MLX_INT8);
            mlx_array u0=make(r->dt,(int[]){5,3,4},3,r->seeds[1]), ut=mlx_array_new();
            OK(mlx_transpose_axes(&ut,u0,(int[]){2,1,0},3,s)); // [4, 3, 5] non-contiguous
            RUN(mlx_put_along_axis(&y,a,idx,ut,1,s));
            release(ut); release(u0); release(idx); release(a);
            break;
        }
        case 7: { // scatter_add_axis: unique indices per lane + scalar/broadcast upd + non-contiguous idx
            mlx_array a=in(r,0); // [4, 6, 5]
            mlx_array raw=ints(MLX_INT16,(int64_t[]){
                0,-1,2, 1,-2,3, 2,-3,4, 3,-4,5, 4,-5,0
            },(int[]){5,3},2);
            mlx_array it=mlx_array_new(), idx=mlx_array_new();
            OK(mlx_transpose_axes(&it,raw,(int[]){1,0},2,s)); // [3, 5] non-contiguous
            OK(mlx_expand_dims(&idx,it,0,s));                 // [1, 3, 5] broadcasts dim 0 -> 4
            mlx_array upd=make(r->dt,(int[]){4,3,5},3,r->seeds[1]);
            RUN(mlx_scatter_add_axis(&y,a,idx,upd,1,s));
            release(upd); release(idx); release(it); release(raw); release(a);
            break;
        }
        case 8: { // mlx_scatter (None), nidx=1, updc=true, unique indices + negative wrap
            mlx_array a=in(r,0); // [6, 5]
            mlx_array i0=ints(MLX_INT32,(int64_t[]){0,-1,3,1},(int[]){4},1);
            mlx_array upd=make(r->dt,(int[]){4,1,5},3,r->seeds[1]);
            mlx_vector_array v=mlx_vector_array_new_data(&i0,1);
            RUN(mlx_scatter(&y,a,v,upd,(int[]){0},1,s));
            OK(mlx_vector_array_free(v));
            release(upd); release(i0); release(a);
            break;
        }
        case 9: { // mlx_scatter_add (Sum), nidx=2 (int32 + uint16 broadcast), updc=false (transposed upd)
            mlx_array a=in(r,0); // [4, 6, 5]
            mlx_array i0=ints(MLX_INT32,(int64_t[]){0,-1,2},(int[]){3,1},2);
            mlx_array i1=ints(MLX_UINT16,(int64_t[]){1,4},(int[]){1,2},2);
            mlx_array u0=make(r->dt,(int[]){5,2,3},3,r->seeds[1]), ut=mlx_array_new(), upd=mlx_array_new();
            OK(mlx_transpose_axes(&ut,u0,(int[]){2,1,0},3,s)); // [3, 2, 5] non-contiguous
            OK(mlx_reshape(&upd,ut,(int[]){3,2,1,1,5},5,s));   // non-contiguous [3, 2, 1, 1, 5]
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){i0,i1},2);
            RUN(mlx_scatter_add(&y,a,v,upd,(int[]){0,1},2,s));
            OK(mlx_vector_array_free(v));
            release(upd); release(ut); release(u0); release(i1); release(i0); release(a);
            break;
        }
        case 10: { // mlx_scatter_max (Max), nidx=1, idx_ndim=2 with idx_to_out=2 -> nwork=4, updc=true
            mlx_array a=in(r,0); // [4, 5] (size=20)
            int32_t ids[40];
            for(int k=0;k<40;k++) ids[k]=(k*3+1)%4;
            mlx_array i0=mlx_array_new_data(ids,(int[]){4,10},2,MLX_INT32); // idx_size=40 -> idx_to_out=2 -> nwork=4
            mlx_array upd=make(r->dt,(int[]){4,10,1,5},4,r->seeds[1]);
            mlx_vector_array v=mlx_vector_array_new_data(&i0,1);
            RUN(mlx_scatter_max(&y,a,v,upd,(int[]){0},1,s));
            OK(mlx_vector_array_free(v));
            release(upd); release(i0); release(a);
            break;
        }
        case 11: { // mlx_scatter_min (Min), nidx=1, idx_ndim=2 (nwork=4), updc=false
            mlx_array a=in(r,0); // [4, 5]
            int32_t ids[40];
            for(int k=0;k<40;k++) ids[k]=((k*5+2)%4)-((k%3==0)?4:0); // mix positive and negative
            mlx_array i0=mlx_array_new_data(ids,(int[]){4,10},2,MLX_INT32);
            mlx_array u0=make(r->dt,(int[]){5,10,4},3,r->seeds[1]), ut=mlx_array_new(), upd=mlx_array_new();
            OK(mlx_transpose_axes(&ut,u0,(int[]){2,1,0},3,s)); // [4, 10, 5] non-contiguous
            OK(mlx_expand_dims(&upd,ut,2,s));                  // [4, 10, 1, 5] non-contiguous
            mlx_vector_array v=mlx_vector_array_new_data(&i0,1);
            RUN(mlx_scatter_min(&y,a,v,upd,(int[]){0},1,s));
            OK(mlx_vector_array_free(v));
            release(upd); release(ut); release(u0); release(i0); release(a);
            break;
        }
        case 12: { // mlx_scatter_prod (Prod), nidx=1 with int64 indices, unique destinations
            mlx_array a=in(r,0); // [6, 5]
            mlx_array i0=ints(MLX_INT64,(int64_t[]){1,-1,4,0},(int[]){4},1);
            mlx_array upd=make(r->dt,(int[]){4,1,5},3,r->seeds[1]);
            mlx_vector_array v=mlx_vector_array_new_data(&i0,1);
            RUN(mlx_scatter_prod(&y,a,v,upd,(int[]){0},1,s));
            OK(mlx_vector_array_free(v));
            release(upd); release(i0); release(a);
            break;
        }
        case 13: { // mlx_masked_scatter: full-rank mask + non-contiguous strided src + extra true positions beyond src
            mlx_array a=in(r,0); // [4, 5]
            mlx_array mask=ints(MLX_BOOL,(int64_t[]){
                1,0,1,0,1,
                0,1,1,0,0,
                1,1,0,1,0,
                0,1,0,1,1
            },(int[]){4,5},2); // 11 trues; src has only 8 elements -> last 3 trues keep a's values
            mlx_array s1=make(r->dt,(int[]){16},1,r->seeds[1]), src_nc=mlx_array_new();
            OK(mlx_slice(&src_nc,s1,(int[]){0},1,(int[]){16},1,(int[]){2},1,s)); // [8] stride 2 -> non-contiguous!
            RUN(mlx_masked_scatter(&y,a,mask,src_nc,s));
            release(src_nc); release(s1); release(mask); release(a);
            break;
        }
        case 14: { // mlx_masked_scatter: prefix mask [4] on [4, 5] + broadcast value [3, 1] -> [3, 5]
            mlx_array a=in(r,0); // [4, 5]
            mlx_array mask=ints(MLX_BOOL,(int64_t[]){1,0,1,1},(int[]){4},1);
            mlx_array src=make(r->dt,(int[]){3,1},2,r->seeds[1]);
            RUN(mlx_masked_scatter(&y,a,mask,src,s));
            release(src); release(mask); release(a);
            break;
        }
        case 15: { // Counted JIT tail: 4-index gather (nidx=4) on [2, 3, 2, 3]
            mlx_array a=in(r,0);
            mlx_array i0=ints(MLX_INT32,(int64_t[]){0,-1,1},(int[]){3},1);
            mlx_array i1=ints(MLX_INT32,(int64_t[]){2,0,-1},(int[]){3},1);
            mlx_array i2=ints(MLX_INT32,(int64_t[]){1,0,1},(int[]){3},1);
            mlx_array i3=ints(MLX_INT32,(int64_t[]){-1,1,0},(int[]){3},1);
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){i0,i1,i2,i3},4);
            RUN(mlx_gather(&y,a,v,(int[]){0,1,2,3},4,(int[]){1,1,1,1},4,s));
            OK(mlx_vector_array_free(v));
            release(i3); release(i2); release(i1); release(i0); release(a);
            break;
        }
    }
}

static void f_stock_indexing_refusals(const row *r) {
    mlx_array a=in(r,0), out=mlx_array_new(); // [4, 5] float32
    mlx_array a64=make(MLX_INT64,(int[]){4,5},2,r->seeds[0]);
    mlx_array u64=make(MLX_UINT64,(int[]){4,5},2,r->seeds[0]);
    mlx_array idx2=ints(MLX_INT32,(int64_t[]){0,1,2,3, 1,2,3,0},(int[]){4,2},2);
    mlx_array upd2=make(MLX_FLOAT32,(int[]){4,2},2,11);
    mlx_array upd64=make(MLX_INT64,(int[]){4,2},2,11);
    mlx_array i1=ints(MLX_INT32,(int64_t[]){0,1},(int[]){2},1);
    mlx_array ib=ints(MLX_BOOL,(int64_t[]){1,0},(int[]){2},1);
    mlx_array ifl=make(MLX_FLOAT32,(int[]){2},1,7);
    mlx_array su=make(MLX_FLOAT32,(int[]){2,1,5},3,13);
    mlx_array su64=make(MLX_INT64,(int[]){2,1,5},3,13);
    mlx_array bad_su=make(MLX_FLOAT32,(int[]){2,2,6},3,13);
    mlx_array m_bad_dt=ints(MLX_INT32,(int64_t[]){1,0,1,0},(int[]){4},1);
    mlx_array m_bad_sh=ints(MLX_BOOL,(int64_t[]){1,0,1},(int[]){3},1);
    mlx_array m_ok=ints(MLX_BOOL,(int64_t[]){1,0,1,0},(int[]){4},1);
    mlx_array v_bad_nd=make(MLX_FLOAT32,(int[]){2,2,5},3,17);
    mlx_vector_array v1=mlx_vector_array_new_data(&i1,1);
    mlx_vector_array vb=mlx_vector_array_new_data(&ib,1);
    mlx_vector_array vf=mlx_vector_array_new_data(&ifl,1);
    mlx_vector_array v2=mlx_vector_array_new_data((mlx_array[]){i1,i1},2);

    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[12];
    refused[0]=(mlx_put_along_axis(&out,a64,idx2,upd64,1,s)!=0 || mlx_array_eval(out)!=0);
    refused[1]=(mlx_scatter_add_axis(&out,u64,idx2,upd64,1,s)!=0 || mlx_array_eval(out)!=0);
    refused[2]=(mlx_scatter(&out,a64,v1,su64,(int[]){0},1,s)!=0 || mlx_array_eval(out)!=0);
    refused[3]=(mlx_scatter_add(&out,u64,v1,su64,(int[]){0},1,s)!=0 || mlx_array_eval(out)!=0);
    // Note: stock ops.cpp:4138 throws raw `const char*` on bool scatter indices (uncaught by mlx-c);
    // test mismatched axes/indices count instead here.
    refused[4]=mlx_scatter(&out,a,v2,su,(int[]){0},1,s)!=0;
    refused[5]=mlx_scatter(&out,a,vf,su,(int[]){0},1,s)!=0;
    refused[6]=mlx_scatter(&out,a,v2,su,(int[]){0,0},2,s)!=0;
    refused[7]=mlx_scatter(&out,a,v1,bad_su,(int[]){0},1,s)!=0;
    refused[8]=mlx_take_along_axis(&out,a,i1,1,s)!=0;
    refused[9]=mlx_masked_scatter(&out,a,m_bad_dt,upd2,s)!=0;
    refused[10]=mlx_masked_scatter(&out,a,m_bad_sh,upd2,s)!=0;
    refused[11]=mlx_masked_scatter(&out,a,m_ok,v_bad_nd,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,12);

    OK(mlx_vector_array_free(v2)); OK(mlx_vector_array_free(vf)); OK(mlx_vector_array_free(vb)); OK(mlx_vector_array_free(v1));
    release(v_bad_nd); release(m_ok); release(m_bad_sh); release(m_bad_dt); release(bad_su); release(su64); release(su);
    release(ifl); release(ib); release(i1); release(upd64); release(upd2); release(idx2); release(u64); release(a64);
    release(out); release(a);
}
static void f_flatten(const row *r) {
    static const int cases[][2]={{0,-1},{1,2},{-2,-1},{1,1},{-10,10}};
    mlx_array x=in(r,0);
    RUN(mlx_flatten(&y,x,cases[r->param][0],cases[r->param][1],s));
    release(x);
}
// (3,4,6): a middle, a last and a first axis; -1 in each place; a transposed input; one entry.
static void f_unflatten(const row *r) {
    static const int cases[7][4]={{1,2,2,0},{-1,2,-1,0},{2,-1,3,0},{0,1,3,0},{-1,3,1,2},{1,2,2,1},{1,-1,0,0}};
    const int *c=cases[r->param];
    mlx_array x=in(r,0);
    if(r->param==5) { mlx_array t=mlx_array_new(); OK(mlx_transpose_axes(&t,x,(int[]){2,1,0},3,s)); release(x); x=t; }
    int n=r->param==6 ? 1 : r->param==4 ? 3 : 2;
    RUN(mlx_unflatten(&y,x,c[0],c+1,n,s));
    release(x);
}
static void f_unflatten_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[7];
    refused[0]=mlx_unflatten(&out,x,1,(int[]){3,2},2,s)!=0;
    refused[1]=mlx_unflatten(&out,x,1,(int[]){-1,-1},2,s)!=0;
    refused[2]=mlx_unflatten(&out,x,1,(int[]){0,-1},2,s)!=0;
    refused[3]=mlx_unflatten(&out,x,3,(int[]){2,2},2,s)!=0;
    refused[4]=mlx_unflatten(&out,x,-4,(int[]){2,2},2,s)!=0;
    refused[5]=mlx_unflatten(&out,x,1,(int[]){3,-1},2,s)!=0;
    refused[6]=mlx_unflatten(&out,x,1,(int[]){2,2},0,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,7);
    release(out); release(x);
}
static void f_flatten_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[3];
    refused[0]=mlx_flatten(&out,x,2,1,s)!=0;
    refused[1]=mlx_flatten(&out,x,3,3,s)!=0;
    refused[2]=mlx_flatten(&out,x,0,-4,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,3);
    release(out); release(x);
}
static void f_random_split_num(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_split_num(&y,key,r->param,s));
    release(key);
}
// Stock refuses later work on the cleared thread's streams; QS keeps one stream per device.
struct clear_job { mlx_array x, out; int rc; };
static void *clear_worker(void *arg) {
    struct clear_job *j=arg;
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
    mlx_stream_thread_local tls=mlx_stream_thread_local_new(dev);
    mlx_stream ts=mlx_stream_new();
    j->out=mlx_array_new();
    j->rc=mlx_stream_from_thread_local(&ts,tls)||mlx_add(&j->out,j->x,j->x,ts)||mlx_array_eval(j->out)
        ||mlx_stream_free(ts)||mlx_stream_thread_local_free(tls)||mlx_device_free(dev)||mlx_clear_streams();
    return NULL;
}
static void f_clear_streams(const row *r) {
    struct clear_job j={in(r,0),{0},0};
    pthread_t t;
    if(pthread_create(&t,NULL,clear_worker,&j)) exit(2);
    pthread_join(t,NULL);
    if(j.rc){fprintf(stderr,"clear_streams worker failed\n"); exit(2);}
    RUN(mlx_copy(&y,j.out,s));
    release(j.out); release(j.x);
}
static const struct { int n; int axes[3]; bool keep; } median_cases[]={
    {1,{1},false},{2,{0,2},true},{3,{2,0,1},false},{1,{-1},true}};
static void f_median_axes(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    RUN(mlx_median_axes(&y,x,median_cases[r->param].axes,median_cases[r->param].n,median_cases[r->param].keep,s));
    release(x);
}
// oMLX's served call: omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/.../qwen4_exp.py:86.
static void f_median_all(const row *r) {
    mlx_array x=make_hashed(r);
    RUN(mlx_median_axes(&y,x,(int[]){0},1,false,s));
    release(x);
}
static void f_median_special(const row *r) {
    mlx_array x=in_special(r,0);
    RUN(mlx_median_axes(&y,x,(int[]){0},1,false,s));
    release(x);
}
static const struct { int n; int axes[3]; bool keep; } lse_cases[]={
    {1,{0},false},{1,{1},true},{2,{0,2},false},{2,{0,1},true},
    {1,{-1},false},{2,{1,2},false},{0,{0},false}};
static void f_logsumexp_axes(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    RUN(mlx_logsumexp_axes(&y,x,lse_cases[r->param].axes,lse_cases[r->param].n,lse_cases[r->param].keep,s));
    release(x);
}
static void f_logsumexp(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    RUN(mlx_logsumexp(&y,x,r->param!=0,s));
    release(x);
}
// logsumexp over the last axis (param below 20) or over axes {0, 1} (+ 20) of a rank-3 view with the
// row's shape: one layout per branch of logsumexp.cpp's copy and output rules. + 10 emits strides.
static void f_logsumexp_layout(const row *r) {
    const int *d=r->dims;
    note_input(r,r->dt);
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    int l=r->param%10,b[3]={d[0],d[1],d[2]};
    if(l==1) { b[0]=d[1]; b[1]=d[0]; }               // rows permuted, last axis still dense
    if(l==2) b[0]=1;                                   // rows broadcast
    if(l==3) { b[0]=d[2]; b[1]=d[1]; b[2]=d[0]; }      // last axis strided
    if(l==5) b[2]=2*d[2];
    if(l==6) b[2]=d[2]+1;
    row q=*r;
    memcpy(q.dims,b,sizeof b);
    size_t n=(size_t)b[0]*(size_t)b[1]*(size_t)b[2];
    float *vals=malloc(n*sizeof(float));
    for(size_t i=0;i<n;i++) vals[i]=(float)(hashed_bits((int)i,r->seeds[0])%4001)/256.f-8.f;
    mlx_array x=fl ? make_float_bits(r->dt,b,3,vals,n) : make_hashed_int(r->dt,b,3,r->seeds[0]);
    free(vals);
    mlx_array v=mlx_array_new();
    const int one[3]={1,1,1};
    switch(l) {
        case 1: OK(mlx_transpose_axes(&v,x,(int[]){1,0,2},3,s)); break;
        case 2: OK(mlx_broadcast_to(&v,x,d,3,s)); break;
        case 3: OK(mlx_transpose(&v,x,s)); break;
        case 4: OK(reverse_last(&v,x,d,3)); break;
        case 5: OK(mlx_slice(&v,x,(int[]){0,0,0},3,b,3,(int[]){1,1,2},3,s)); break;
        case 6: OK(mlx_slice(&v,x,(int[]){0,0,1},3,b,3,one,3,s)); break;
        case 7: OK(mlx_slice(&v,x,(int[]){0,0,0},3,(int[]){d[0],d[1],1},3,one,3,s)); break; // one element per row
        default: OK(mlx_array_set(&v,x));
    }
    int rc=r->param>=20 ? mlx_logsumexp_axes(&y,v,(int[]){0,1},2,true,s) : mlx_logsumexp_axis(&y,v,-1,true,s);
    if(rc) refuse(r->id,"mlx_logsumexp");
    else if(r->param%20>=10) emit_strides(r->id,y);
    else emit(r->id,y);
    release(v); release(x);
}
static void f_logsumexp_special(const row *r) {
    static const float vals[16]={
        -INFINITY,-INFINITY,-INFINITY,-INFINITY,
        INFINITY,1.0f,-2.0f,-INFINITY,
        1.0f,NAN,-2.0f,0.5f,
        INFINITY,NAN,1.0f,-INFINITY,
    };
    note_input(r,r->dt);
    unsigned char data[16*4];
    for(int i=0;i<16;i++){
        float v=vals[i];
        switch(r->dt){
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: exit(3);
        }
    }
    mlx_array x=mlx_array_new_data(data,(int[]){4,4},2,r->dt);
    if(r->param==0){
        RUN(mlx_logsumexp_axes(&y,x,(int[]){1},1,false,s));
    }else{
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose_axes(&xt,x,(int[]){1,0},2,s));
        RUN(mlx_logsumexp_axes(&y,xt,(int[]){0},1,false,s));
        release(xt);
    }
    release(x);
}
static void f_logsumexp_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new();
    mlx_array empty=mlx_array_new_data((float[]){0},(int[]){0,3},2,MLX_FLOAT32);
    mlx_array sc=mlx_array_new_float(2.5f);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[6];
    refused[0]=mlx_logsumexp_axes(&out,empty,(int[]){0},1,false,s)!=0;
    refused[1]=mlx_logsumexp(&out,empty,false,s)!=0;
    refused[2]=mlx_logsumexp_axes(&out,sc,(int[]){0},1,false,s)!=0;
    refused[3]=mlx_logsumexp_axes(&out,x,(int[]){3},1,false,s)!=0;
    refused[4]=mlx_logsumexp_axes(&out,x,(int[]){-4},1,false,s)!=0;
    refused[5]=mlx_logsumexp_axes(&out,x,(int[]){1,-2},2,false,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,6);
    release(empty); release(sc); release(out); release(x);
}
static void f_logsumexp_raw_axes(const row *r) {
    mlx_array x=make_hashed(r);
    RUN(mlx_logsumexp_axes(&y,x,(int[]){0,-1},2,false,s));
    release(x);
}
// Distinguishes Stock MLX's N_READS=4 + simd_sum block reduction from sequential accumulation on
// every Apple GPU: exp(-17.2f) < 2^-24 is absorbed by 1.0f sequentially (giving 0.0f), whereas
// lane 1 accumulates 4 * exp(-17.2f) > 2^-24 before simd_sum (giving ~1.19e-7f).
static void f_logsumexp_order(const row *r) {
    static const float vals[8]={
        0.0f,-17.2f,-17.2f,-17.2f,
        -17.2f,-17.2f,-17.2f,-17.2f,
    };
    note_input(r,r->dt);
    mlx_array x=mlx_array_new_data(vals,(int[]){1,8},2,MLX_FLOAT32);
    RUN(mlx_logsumexp_axis(&y,x,-1,false,s));
    release(x);
}
// Balanced inputs near 1.0 so long floating-point cumprod chains (>4096, >8192, strided >32)
// stay finite and non-zero while exercising every block/chunk prefix carry.
static mlx_array make_near_one(const row *r) {
    size_t n=1;
    for(int i=0;i<r->rank;i++) n*=(size_t)r->dims[i];
    unsigned char *data=malloc(n*4+4);
    float step=r->dt==MLX_FLOAT32?0.00025f:(r->dt==MLX_FLOAT16?0.001953125f:0.0078125f);
    for(size_t i=0;i<n;i++){
        size_t pair=i>>1;
        uint64_t h=((uint64_t)(pair+1)*0x9e3779b97f4a7c15ULL)^((uint64_t)(uint32_t)r->seeds[0]*0xbf58476d1ce4e5b9ULL);
        h^=h>>30; h*=0xbf58476d1ce4e5b9ULL; h^=h>>27;
        float mag=step*(float)(1u+(unsigned)(h&1u));
        float sign=(((h>>2)&1u)^(i&1u))?1.0f:-1.0f;
        float v=1.0f+sign*mag;
        switch(r->dt){
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: exit(3);
        }
    }
    mlx_array a=mlx_array_new_data(data,r->dims,r->rank,r->dt);
    free(data);
    return a;
}
static const struct { int axis; bool rev; bool incl; } cumprod_near1_cases[]={
    {1,false,true},{1,false,false},{1,true,true}};
static void f_cumprod_near1(const row *r) {
    mlx_array x=make_near_one(r);
    RUN(mlx_cumprod_axis(&y,x,cumprod_near1_cases[r->param].axis,cumprod_near1_cases[r->param].rev,
                         cumprod_near1_cases[r->param].incl,(mlx_optional_dtype){0},s));
    release(x);
}
static mlx_array make_u64_cum(const row *r) {
    size_t n=1;
    for(int i=0;i<r->rank;i++) n*=(size_t)r->dims[i];
    uint64_t *data=malloc(n*8+8);
    if(n==16 && r->dt==MLX_INT64){
        const int64_t fixed[16]={
            5,1,3,2,-7,-9,4,-1,
            -(1LL<<55),-(1LL<<56),(1LL<<54)+3,(1LL<<54)+1,0,-42,(1LL<<60),-100};
        memcpy(data,fixed,sizeof(fixed));
    }else if(n==16 && r->dt==MLX_UINT64){
        const uint64_t fixed[16]={
            5,1,3,2,7,9,4,1,
            10ULL,(1ULL<<63)|1ULL,99ULL,(1ULL<<63)|7ULL,0ULL,(1ULL<<62),5ULL,(1ULL<<63)|3ULL};
        memcpy(data,fixed,sizeof(fixed));
    }else{
        for(size_t i=0;i<n;i++){
            uint64_t h=((uint64_t)(i+1)*0x9e3779b97f4a7c15ULL)^((uint64_t)(uint32_t)r->seeds[0]*0xbf58476d1ce4e5b9ULL);
            h^=h>>30; h*=0xbf58476d1ce4e5b9ULL; h^=h>>27; h*=0x94d049bb133111ebULL; h^=h>>31;
            data[i]=h;
        }
    }
    mlx_array a=mlx_array_new_data(data,r->dims,r->rank,r->dt);
    free(data);
    return a;
}
static const struct { int op; bool rev; bool incl; } cum_u64_cases[]={
    {0,false,true},{0,false,false},{0,true,true},   // cummax: incl, excl, rev
    {1,false,true},{1,false,false},                 // cumsum: incl, excl
    {2,false,true}};                                // cumprod: incl
static void f_cum_u64(const row *r) {
    mlx_array x=make_u64_cum(r);
    int op=cum_u64_cases[r->param].op;
    bool rev=cum_u64_cases[r->param].rev, incl=cum_u64_cases[r->param].incl;
    if(op==0) RUN(mlx_cummax_axis(&y,x,1,rev,incl,s));
    else if(op==1) RUN(mlx_cumsum_axis(&y,x,1,rev,incl,(mlx_optional_dtype){0},s));
    else RUN(mlx_cumprod_axis(&y,x,1,rev,incl,(mlx_optional_dtype){0},s));
    release(x);
}
static const struct { int axis; bool rev; bool incl; bool has_dt; mlx_dtype dt; } cumprod_axis_cases[]={
    {0,false,true,false,MLX_FLOAT32},{1,false,true,false,MLX_FLOAT32},
    {-1,false,true,false,MLX_FLOAT32},{-1,true,true,false,MLX_FLOAT32},
    {-1,false,false,false,MLX_FLOAT32},{-1,true,false,false,MLX_FLOAT32},
    {0,true,false,false,MLX_FLOAT32},{-1,false,true,true,MLX_FLOAT32},
    {-1,false,true,true,MLX_INT32}};
static void f_cumprod_axis(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    mlx_optional_dtype odt={cumprod_axis_cases[r->param].dt,cumprod_axis_cases[r->param].has_dt};
    RUN(mlx_cumprod_axis(&y,x,cumprod_axis_cases[r->param].axis,cumprod_axis_cases[r->param].rev,
                         cumprod_axis_cases[r->param].incl,odt,s));
    release(x);
}
static const struct { bool rev; bool incl; bool has_dt; mlx_dtype dt; } cumprod_cases[]={
    {false,true,false,MLX_FLOAT32},{true,true,false,MLX_FLOAT32},
    {false,false,false,MLX_FLOAT32},{true,false,false,MLX_FLOAT32},
    {false,true,true,MLX_FLOAT32}};
static void f_cumprod(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    mlx_optional_dtype odt={cumprod_cases[r->param].dt,cumprod_cases[r->param].has_dt};
    RUN(mlx_cumprod(&y,x,cumprod_cases[r->param].rev,cumprod_cases[r->param].incl,odt,s));
    release(x);
}
static void f_cumprod_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new(),sc=mlx_array_new_float(2.5f);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[3];
    refused[0]=mlx_cumprod_axis(&out,x,3,false,true,(mlx_optional_dtype){0},s)!=0;
    refused[1]=mlx_cumprod_axis(&out,x,-4,false,true,(mlx_optional_dtype){0},s)!=0;
    refused[2]=mlx_cumprod_axis(&out,sc,0,false,true,(mlx_optional_dtype){0},s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,3);
    release(sc); release(out); release(x);
}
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
static void f_f64_binary(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64(r->dims,r->rank,r->seeds[0],r->param==4);
    mlx_array b=make_f64(r->dims,r->rank,r->seeds[1],false);
    switch(r->param){
        case 0: RUN(mlx_add(&y,a,b,cpu_s)); break;
        case 1: RUN(mlx_subtract(&y,a,b,cpu_s)); break;
        case 2: RUN(mlx_multiply(&y,a,b,cpu_s)); break;
        case 3: RUN(mlx_divide(&y,a,b,cpu_s)); break;
        case 4: RUN(mlx_power(&y,a,b,cpu_s)); break;
        case 5: RUN(mlx_minimum(&y,a,b,cpu_s)); break;
        case 6: RUN(mlx_maximum(&y,a,b,cpu_s)); break;
    }
    release(a); release(b);
}
static void f_f64_binary_bcast(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64((int[]){r->dims[0],1},2,r->seeds[0],false);
    mlx_array b=make_f64((int[]){1,r->dims[1]},2,r->seeds[1],false);
    RUN(mlx_add(&y,a,b,cpu_s));
    release(a); release(b);
}
static void f_f64_binary_mixed(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64(r->dims,r->rank,r->seeds[0],false);
    mlx_array b=make(r->param==0?MLX_FLOAT32:MLX_INT32,r->dims,r->rank,r->seeds[1]);
    if(r->param==0) RUN(mlx_add(&y,a,b,cpu_s));
    else RUN(mlx_multiply(&y,b,a,cpu_s));
    release(a); release(b);
}
static void f_f64_binary_special(const row *r) {
    static const double av[]={0.0,-0.0,1.5,-2.25,INFINITY,-INFINITY,NAN,3.141592653589793,2.0,0.0};
    static const double bv[]={-0.0,0.0,NAN,2.25,-INFINITY,INFINITY,1.0,2.718281828459045,-3.0,0.0};
    note_input(r,MLX_FLOAT64);
    mlx_array a=mlx_array_new_data(av,(int[]){10},1,MLX_FLOAT64);
    mlx_array b=mlx_array_new_data(bv,(int[]){10},1,MLX_FLOAT64);
    switch(r->param){
        case 0: RUN(mlx_minimum(&y,a,b,cpu_s)); break;
        case 1: RUN(mlx_maximum(&y,a,b,cpu_s)); break;
        case 2: RUN(mlx_power(&y,a,b,cpu_s)); break;
    }
    release(a); release(b);
}
static void f_f64_negative(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64(r->dims,r->rank,r->seeds[0],false);
    RUN(mlx_negative(&y,a,cpu_s));
    release(a);
}
static void f_f64_linspace(const row *r) {
    note_input(r,MLX_FLOAT64);
    switch(r->param){
        case 0: RUN(mlx_linspace(&y,-1.0/3.0,3.141592653589793,r->dims[0],MLX_FLOAT64,cpu_s)); break;
        case 1: RUN(mlx_linspace_endpoint(&y,1.0/7.0,2.718281828459045,r->dims[0],false,MLX_FLOAT64,cpu_s)); break;
        case 2: RUN(mlx_linspace_endpoint(&y,1.2345678901234567,9.0,1,true,MLX_FLOAT64,cpu_s)); break;
    }
}
static void f_f64_zeros_like(const row *r) {
    if(r->param==0){
        note_input(r,MLX_FLOAT64);
        mlx_array a=make_f64(r->dims,r->rank,r->seeds[0],false);
        RUN(mlx_zeros_like(&y,a,cpu_s));
        release(a);
    }else if(r->param==1){
        mlx_array a=in(r,0);
        RUN(mlx_zeros_like_dtype(&y,a,MLX_FLOAT64,cpu_s));
        release(a);
    }else if(r->param==2){
        note_input(r,MLX_FLOAT64);
        mlx_array a=make_f64(r->dims,r->rank,r->seeds[0],false);
        RUN(mlx_zeros_like_dtype(&y,a,MLX_FLOAT32,cpu_s));
        release(a);
    }else{
        RUN(mlx_zeros(&y,r->dims,r->rank,MLX_FLOAT64,cpu_s));
    }
}
static void f_f64_astype_from(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64(r->dims,r->rank,r->seeds[0],false);
    RUN(mlx_astype(&y,a,(mlx_dtype)r->param,cpu_s));
    release(a);
}
static void f_f64_astype_to(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array a=fl?make_hashed(r):in_hashed(r,0);
    RUN(mlx_astype(&y,a,MLX_FLOAT64,cpu_s));
    release(a);
}
static void f_f64_gpu_to_f64(const row *r) {
    mlx_array a=in(r,0),b=mlx_array_new();
    OK(mlx_add(&b,a,a,s));
    RUN(mlx_astype(&y,b,MLX_FLOAT64,cpu_s));
    release(b); release(a);
}
static void f_f64_views(const row *r) {
    if(r->param==10){
        mlx_array u=in_hashed(r,0);
        RUN(mlx_view(&y,u,MLX_FLOAT64,cpu_s));
        release(u);
        return;
    }
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64(r->dims,r->rank,r->seeds[0],false);
    switch(r->param){
        case 0: RUN(mlx_reshape(&y,a,(int[]){r->dims[1],r->dims[0]},2,cpu_s)); break;
        case 1: {
            mlx_array tr=mlx_array_new();
            OK(mlx_transpose_axes(&tr,a,(int[]){1,0},2,cpu_s));
            RUN(mlx_reshape(&y,tr,(int[]){r->dims[0]*r->dims[1]},1,cpu_s));
            release(tr);
            break;
        }
        case 2: {
            mlx_array sw=mlx_array_new();
            OK(mlx_swapaxes(&sw,a,0,1,cpu_s));
            mlx_array b=make_f64((int[]){r->dims[1],r->dims[0]},2,r->seeds[1],false);
            RUN(mlx_add(&y,sw,b,cpu_s));
            release(b); release(sw);
            break;
        }
        case 3: RUN(mlx_slice(&y,a,(int[]){1,0},2,(int[]){r->dims[0],r->dims[1]},2,(int[]){1,2},2,cpu_s)); break;
        case 4: RUN(mlx_slice(&y,a,(int[]){r->dims[0]-1,r->dims[1]-1},2,(int[]){0,0},2,(int[]){-1,-2},2,cpu_s)); break;
        case 5: RUN(mlx_as_strided(&y,a,(int[]){r->dims[0]-1,r->dims[1]-1},2,(int64_t[]){r->dims[1],1},2,1,cpu_s)); break;
        case 6: {
            mlx_array col=make_f64((int[]){r->dims[0],1},2,r->seeds[0],false);
            RUN(mlx_broadcast_to(&y,col,r->dims,2,cpu_s));
            release(col);
            break;
        }
        case 7: {
            mlx_array ex=mlx_array_new();
            OK(mlx_expand_dims_axes(&ex,a,(int[]){0,2},2,cpu_s));
            RUN(mlx_squeeze_axes(&y,ex,(int[]){0,2},2,cpu_s));
            release(ex);
            break;
        }
        case 8: RUN(mlx_flatten(&y,a,0,-1,cpu_s)); break;
        case 9: RUN(mlx_view(&y,a,MLX_UINT64,cpu_s)); break;
        case 11: RUN(mlx_copy(&y,a,cpu_s)); break;
        case 12: RUN(mlx_stop_gradient(&y,a,cpu_s)); break;
        case 13: {
            mlx_array col=make_f64((int[]){r->dims[0],1},2,r->seeds[0],false);
            mlx_array rw=make_f64((int[]){1,r->dims[1]},2,r->seeds[1],false);
            mlx_vector_array vin=mlx_vector_array_new_data((mlx_array[]){col,rw},2);
            mlx_vector_array vout=mlx_vector_array_new();
            OK(mlx_broadcast_arrays(&vout,vin,cpu_s));
            mlx_array b0=mlx_array_new(),b1=mlx_array_new();
            OK(mlx_vector_array_get(&b0,vout,0));
            OK(mlx_vector_array_get(&b1,vout,1));
            RUN(mlx_add(&y,b0,b1,cpu_s));
            release(b1); release(b0);
            mlx_vector_array_free(vout); mlx_vector_array_free(vin);
            release(rw); release(col);
            break;
        }
        case 14: {
            mlx_array tr=mlx_array_new(),ex=mlx_array_new();
            OK(mlx_transpose(&tr,a,cpu_s));
            OK(mlx_expand_dims(&ex,tr,0,cpu_s));
            RUN(mlx_squeeze(&y,ex,cpu_s));
            release(ex); release(tr);
            break;
        }
        case 15: RUN(mlx_moveaxis(&y,a,0,1,cpu_s)); break;
        case 16: RUN(mlx_unflatten(&y,a,0,(int[]){2,2},2,cpu_s)); break;
        case 17: {
            mlx_array ex=mlx_array_new();
            OK(mlx_expand_dims(&ex,a,0,cpu_s));
            RUN(mlx_squeeze_axis(&y,ex,0,cpu_s));
            release(ex);
            break;
        }
        case 18: {
            mlx_vector_array vout=mlx_vector_array_new();
            OK(mlx_split(&vout,a,2,0,cpu_s));
            mlx_array p0=mlx_array_new(),p1=mlx_array_new();
            OK(mlx_vector_array_get(&p0,vout,0));
            OK(mlx_vector_array_get(&p1,vout,1));
            RUN(mlx_add(&y,p0,p1,cpu_s));
            release(p1); release(p0);
            mlx_vector_array_free(vout);
            break;
        }
        case 19: {
            mlx_vector_array vout=mlx_vector_array_new();
            OK(mlx_split_sections(&vout,a,(int[]){2},1,1,cpu_s));
            mlx_array p1=mlx_array_new();
            OK(mlx_vector_array_get(&p1,vout,1));
            RUN(mlx_copy(&y,p1,cpu_s));
            release(p1);
            mlx_vector_array_free(vout);
            break;
        }
        case 20: {
            mlx_array u=make_f64((int[]){3},1,r->seeds[0],false);
            mlx_array v=make_f64((int[]){4},1,r->seeds[1],false);
            mlx_vector_array vin=mlx_vector_array_new_data((mlx_array[]){u,v},2);
            mlx_vector_array vout=mlx_vector_array_new();
            OK(mlx_meshgrid(&vout,vin,false,"xy",cpu_s));
            mlx_array g0=mlx_array_new(),g1=mlx_array_new();
            OK(mlx_vector_array_get(&g0,vout,0));
            OK(mlx_vector_array_get(&g1,vout,1));
            RUN(mlx_add(&y,g0,g1,cpu_s));
            release(g1); release(g0);
            mlx_vector_array_free(vout); mlx_vector_array_free(vin);
            release(v); release(u);
            break;
        }
        case 21: RUN(mlx_matrix_transpose(&y,a,cpu_s)); break;
        case 22: {
            mlx_array sc=mlx_array_new_data((double[]){3.25},(int[]){0},0,MLX_FLOAT64);
            RUN(mlx_atleast_1d(&y,sc,cpu_s));
            release(sc);
            break;
        }
        case 23: {
            mlx_array v1=make_f64((int[]){4},1,r->seeds[0],false);
            RUN(mlx_atleast_2d(&y,v1,cpu_s));
            release(v1);
            break;
        }
        case 24: RUN(mlx_atleast_3d(&y,a,cpu_s)); break;
        case 25: RUN(mlx_flip(&y,a,cpu_s)); break;
        case 26: RUN(mlx_flip_axis(&y,a,1,cpu_s)); break;
        case 27: RUN(mlx_flip_axes(&y,a,(int[]){0,1},2,cpu_s)); break;
    }
    release(a);
}
static void f_f64_scalars(const row *r) {
    mlx_array a=mlx_array_new_double(3.14159265358979323846);
    mlx_array b=mlx_array_new_float64(2.71828182845904523536);
    mlx_array sum=mlx_array_new();
    OK(mlx_add(&sum,a,b,cpu_s));
    double got=0.0;
    OK(mlx_array_item_float64(&got,sum));
    mlx_array out=mlx_array_new_data(&got,(int[]){1},1,MLX_FLOAT64);
    assert(mlx_array_data_float64(out)[0]==got);
    emit(r->id,out);
    release(out); release(sum); release(a); release(b);
}
static int g_f64_gpu_msg_hit = 0;
static void count_f64_gpu_error(const char *msg, void *data) {
    (void)data;
    if (msg && strstr(msg, "float64") && (strstr(msg, "GPU") || strstr(msg, "gpu"))) {
        g_f64_gpu_msg_hit = 1;
    }
}
static int check_f64_gpu_refused(int rc) {
    int ok = (rc != 0) && (g_f64_gpu_msg_hit != 0);
    g_f64_gpu_msg_hit = 0;
    return ok;
}
static void write_f64_npy_tmp(char *path, size_t path_cap, const char *tag, const double *vals, int r0, int r1) {
    char header[160];
    int h=snprintf(header,sizeof header,"{'descr': '<f8', 'fortran_order': False, 'shape': (%d, %d), }",r0,r1);
    while((10+h+1)%64) header[h++]=' ';
    header[h++]='\n';
    uint16_t hlen=(uint16_t)h;
    snprintf(path,path_cap,"/tmp/qs_f64_%s_%d.npy",tag,(int)getpid());
    FILE *f=fopen(path,"wb");
    assert(f!=NULL);
    assert(fwrite("\x93NUMPY\x01\x00",1,8,f)==8);
    assert(fwrite(&hlen,2,1,f)==1);
    assert(fwrite(header,1,(size_t)h,f)==(size_t)h);
    size_t count=(size_t)r0*(size_t)r1;
    assert(fwrite(vals,sizeof(double),count,f)==count);
    assert(fclose(f)==0);
}
static void f_f64_load(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[6]={1.5,-2.25,3.0,4.5,-5.0,6.25};
    char path[96];
    write_f64_npy_tmp(path,sizeof path,"load",vals,2,3);
    RUN(mlx_load(&y,path,cpu_s));
    OK(remove(path));
}
static void f_f64_gpu_refusals(const row *r) {
    mlx_array a=make_f64((int[]){3,4},2,11,false);
    mlx_array b=make_f64((int[]){3,4},2,17,false);
    mlx_array col=make_f64((int[]){3,1},2,11,false);
    mlx_array sq=make_f64((int[]){1,3,1,4},4,11,false);
    mlx_array sc=mlx_array_new_double(2.5);
    mlx_array f32=in(r,0),out=mlx_array_new();
    mlx_array u64_cast=mlx_array_new();
    OK(mlx_astype(&u64_cast,f32,MLX_UINT64,s));
    const double npy_vals[6]={1.5,-2.25,3.0,4.5,-5.0,6.25};
    char npy_path[96];
    write_f64_npy_tmp(npy_path,sizeof npy_path,"gpu_refuse",npy_vals,2,3);
    g_f64_gpu_msg_hit=0;
    mlx_set_error_handler(count_f64_gpu_error,NULL,NULL);
    mlx_vector_array bvin=mlx_vector_array_new_data((mlx_array[]){col,a},2);
    mlx_vector_array bvout=mlx_vector_array_new();
    int32_t refused[48];
    refused[0]=check_f64_gpu_refused(mlx_add(&out,a,b,s));
    refused[1]=check_f64_gpu_refused(mlx_subtract(&out,a,b,s));
    refused[2]=check_f64_gpu_refused(mlx_multiply(&out,a,b,s));
    refused[3]=check_f64_gpu_refused(mlx_divide(&out,a,b,s));
    refused[4]=check_f64_gpu_refused(mlx_power(&out,a,b,s));
    refused[5]=check_f64_gpu_refused(mlx_negative(&out,a,s));
    refused[6]=check_f64_gpu_refused(mlx_minimum(&out,a,b,s));
    refused[7]=check_f64_gpu_refused(mlx_maximum(&out,a,b,s));
    refused[8]=check_f64_gpu_refused(mlx_linspace(&out,0.0,1.0,5,MLX_FLOAT64,s));
    refused[9]=check_f64_gpu_refused(mlx_zeros_like(&out,a,s));
    refused[10]=check_f64_gpu_refused(mlx_astype(&out,f32,MLX_FLOAT64,s));
    refused[11]=check_f64_gpu_refused(mlx_astype(&out,a,MLX_FLOAT32,s));
    refused[12]=check_f64_gpu_refused(mlx_reshape(&out,a,(int[]){4,3},2,s));
    refused[13]=check_f64_gpu_refused(mlx_transpose_axes(&out,a,(int[]){1,0},2,s));
    refused[14]=check_f64_gpu_refused(mlx_slice(&out,a,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s));
    refused[15]=check_f64_gpu_refused(mlx_view(&out,a,MLX_UINT64,s));
    refused[16]=check_f64_gpu_refused(mlx_copy(&out,a,s));
    refused[17]=check_f64_gpu_refused(mlx_broadcast_to(&out,col,(int[]){3,4},2,s));
    refused[18]=check_f64_gpu_refused(mlx_as_strided(&out,a,(int[]){2,2},2,(int64_t[]){4,1},2,0,s));
    refused[19]=check_f64_gpu_refused(mlx_squeeze_axes(&out,sq,(int[]){0,2},2,s));
    refused[20]=check_f64_gpu_refused(mlx_expand_dims_axes(&out,a,(int[]){0},1,s));
    refused[21]=check_f64_gpu_refused(mlx_swapaxes(&out,a,0,1,s));
    refused[22]=check_f64_gpu_refused(mlx_flatten(&out,a,0,-1,s));
    refused[23]=check_f64_gpu_refused(mlx_contiguous(&out,a,false,s));
    refused[24]=check_f64_gpu_refused(mlx_zeros(&out,(int[]){3,4},2,MLX_FLOAT64,s));
    refused[25]=check_f64_gpu_refused(mlx_linspace_endpoint(&out,0.0,1.0,5,false,MLX_FLOAT64,s));
    refused[26]=check_f64_gpu_refused(mlx_zeros_like_dtype(&out,f32,MLX_FLOAT64,s));
    refused[27]=check_f64_gpu_refused(mlx_view(&out,u64_cast,MLX_FLOAT64,s));
    refused[28]=check_f64_gpu_refused(mlx_full(&out,(int[]){3,4},2,sc,MLX_FLOAT64,s));
    refused[29]=check_f64_gpu_refused(mlx_transpose(&out,a,s));
    refused[30]=check_f64_gpu_refused(mlx_expand_dims(&out,a,0,s));
    refused[31]=check_f64_gpu_refused(mlx_squeeze(&out,sq,s));
    refused[32]=check_f64_gpu_refused(mlx_broadcast_arrays(&bvout,bvin,s));
    refused[33]=check_f64_gpu_refused(mlx_stop_gradient(&out,a,s));
    refused[34]=check_f64_gpu_refused(mlx_moveaxis(&out,a,0,1,s));
    refused[35]=check_f64_gpu_refused(mlx_unflatten(&out,a,0,(int[]){1,3},2,s));
    refused[36]=check_f64_gpu_refused(mlx_squeeze_axis(&out,sq,0,s));
    refused[37]=check_f64_gpu_refused(mlx_split(&bvout,a,3,0,s));
    refused[38]=check_f64_gpu_refused(mlx_split_sections(&bvout,a,(int[]){1},1,0,s));
    refused[39]=check_f64_gpu_refused(mlx_load(&out,npy_path,s));
    refused[40]=check_f64_gpu_refused(mlx_meshgrid(&bvout,bvin,false,"xy",s));
    refused[41]=check_f64_gpu_refused(mlx_matrix_transpose(&out,a,s));
    refused[42]=check_f64_gpu_refused(mlx_atleast_1d(&out,sc,s));
    refused[43]=check_f64_gpu_refused(mlx_atleast_2d(&out,sc,s));
    refused[44]=check_f64_gpu_refused(mlx_atleast_3d(&out,a,s));
    refused[45]=check_f64_gpu_refused(mlx_flip(&out,a,s));
    refused[46]=check_f64_gpu_refused(mlx_flip_axis(&out,a,0,s));
    refused[47]=check_f64_gpu_refused(mlx_flip_axes(&out,a,(int[]){0,1},2,s));
    mlx_set_error_handler(report_error,NULL,NULL);
    OK(remove(npy_path));
    emit_ints(r->id,refused,48);
    mlx_vector_array_free(bvout); mlx_vector_array_free(bvin);
    release(u64_cast); release(out); release(f32); release(sc); release(sq); release(col); release(a); release(b);
}
static void f_f64_device_refusals(const row *r) {
    mlx_array a=make_f64((int[]){3,4},2,11,false);
    mlx_array b=make_f64((int[]){4,3},2,17,false);
    mlx_array empty_f64=mlx_array_new_data(NULL,(int[]){0,4},2,MLX_FLOAT64);
    mlx_array f32=in(r,0),out=mlx_array_new();
    mlx_vector_array gidx_f64=mlx_vector_array_new_data((mlx_array[]){a},1);
    mlx_array i32_idx=mlx_array_new_data((int32_t[]){0},(int[]){1},1,MLX_INT32);
    mlx_vector_array gidx_i32=mlx_vector_array_new_data((mlx_array[]){i32_idx},1);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[8];
    refused[0]=mlx_isfinite(&out,a,s)!=0;
    refused[1]=mlx_isnan(&out,a,s)!=0;
    refused[2]=mlx_bitwise_invert(&out,a,cpu_s)!=0;
    refused[3]=mlx_bitwise_invert(&out,a,s)!=0;
    refused[4]=mlx_gather(&out,f32,gidx_f64,(int[]){0},1,(int[]){1,4},2,cpu_s)!=0;
    refused[5]=mlx_gather(&out,empty_f64,gidx_i32,(int[]){0},1,(int[]){1,4},2,s)!=0;
    refused[6]=mlx_sum(&out,a,false,s)!=0;
    refused[7]=mlx_matmul(&out,a,b,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,8);
    mlx_vector_array_free(gidx_i32); release(i32_idx); mlx_vector_array_free(gidx_f64);
    release(out); release(f32); release(empty_f64); release(b); release(a);
}
static void f_f64_full_pad(const row *r) {
    if(r->param==0){
        mlx_array v=mlx_array_new_double(2.5);
        RUN(mlx_full(&y,(int[]){4},1,v,r->dt,cpu_s));
        release(v);
    }else if(r->param==1){
        mlx_array a=in(r,0),v=mlx_array_new_double(9.5);
        RUN(mlx_pad(&y,a,(int[]){0},1,(int[]){1},1,(int[]){1},1,v,"constant",cpu_s));
        release(v); release(a);
    }else{
        mlx_array v=mlx_array_new_double(2.5);
        RUN(mlx_full(&y,(int[]){4},1,v,MLX_FLOAT64,cpu_s));
        release(v);
    }
}
static void f_f64_item_raw(const row *r) {
    mlx_array a=mlx_array_new_double(7.0);
    bool vb=true; float vf=-1.f; int32_t vi32=-1; int64_t vi64=-1; uint64_t vu64=0;
    int8_t vi8=-1; uint8_t vu8=0; int16_t vi16=-1; uint16_t vu16=0; uint32_t vu32=0; double vf64=0.0;
    float16_t vf16=0; bfloat16_t vbf16=0;
    int32_t out_vals[14];
    out_vals[0]=(mlx_array_item_bool(&vb,a)==0)?(int32_t)vb:-99;
    out_vals[1]=(mlx_array_item_float32(&vf,a)==0)?*(int32_t*)&vf:-99;
    out_vals[2]=(mlx_array_item_int32(&vi32,a)==0)?vi32:-99;
    out_vals[3]=(mlx_array_item_int8(&vi8,a)==0)?(int32_t)vi8:-99;
    out_vals[4]=(mlx_array_item_uint8(&vu8,a)==0)?(int32_t)vu8:-99;
    out_vals[5]=(mlx_array_item_int16(&vi16,a)==0)?(int32_t)vi16:-99;
    out_vals[6]=(mlx_array_item_uint16(&vu16,a)==0)?(int32_t)vu16:-99;
    out_vals[7]=(mlx_array_item_uint32(&vu32,a)==0)?(int32_t)vu32:-99;
    out_vals[8]=(mlx_array_item_int64(&vi64,a)==0)?(int32_t)(vi64>>32):-99;
    out_vals[9]=(mlx_array_item_uint64(&vu64,a)==0)?(int32_t)(vu64>>32):-99;
    out_vals[10]=(mlx_array_item_float64(&vf64,a)==0)?(int32_t)vf64:-99;
    out_vals[11]=(int32_t)(vu64&0xffffffffu);
    uint16_t f16_bits=0, bf16_bits=0;
    int rc_f16=mlx_array_item_float16(&vf16,a);
    int rc_bf16=mlx_array_item_bfloat16(&vbf16,a);
    memcpy(&f16_bits,&vf16,2);
    memcpy(&bf16_bits,&vbf16,2);
    out_vals[12]=(rc_f16==0)?(int32_t)f16_bits:-99;
    out_vals[13]=(rc_bf16==0)?(int32_t)bf16_bits:-99;
    emit_ints(r->id,out_vals,14);
    release(a);
}
static void f_f64_meta(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64(r->dims,2,r->seeds[0],false);
    mlx_array b=mlx_array_new();
    const double set_vals[2]={1.25,-2.5};
    OK(mlx_array_set_data(&b,set_vals,(int[]){2},1,MLX_FLOAT64));
    mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){a},1);
    OK(mlx_async_eval(v));
    OK(mlx_eval(v));
    const int *sh=mlx_array_shape(a);
    const size_t *st=mlx_array_strides(a);
    const uint8_t *raw=mlx_array_data_uint8(a);
    uint32_t lo=0, hi=0;
    if(raw){ memcpy(&lo,raw,4); memcpy(&hi,raw+4,4); }
    int32_t meta_vals[11]={
        (int32_t)mlx_array_size(a),
        (int32_t)mlx_array_itemsize(a),
        sh[0], sh[1],
        (int32_t)st[0], (int32_t)st[1],
        raw ? (int32_t)lo : -1,
        raw ? (int32_t)hi : -1,
        mlx_array_dim(a,0),
        mlx_array_dim(a,-1),
        (int32_t)mlx_array_size(b),
    };
    emit_ints(r->id,meta_vals,11);
    mlx_vector_array_free(v);
    release(b);
    release(a);
}
static void f_f64_astype_oor(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[18]={
        200.5,-1.5,1e10,-1e10,(double)NAN,40000.0,-40000.0,3e9,-3e9,
        1e19,-1e19,9223372036854775808.0,-9223372036854777856.0,
        18446744073709551616.0,(double)INFINITY,-(double)INFINITY,-0.0,0.0};
    mlx_array a=mlx_array_new_data(vals,(int[]){18},1,MLX_FLOAT64);
    RUN(mlx_astype(&y,a,(mlx_dtype)r->param,cpu_s));
    release(a);
}
static void f_f64_maxmin_tail(const row *r) {
    note_input(r,MLX_FLOAT64);
    union { uint64_t u; double d; } na={0xfff8000000000001ULL}, nb={0x7ff8000000000002ULL};
    double av[5]={1.0,1.0,1.0,1.0,0.0};
    double bv[5]={1.0,1.0,1.0,1.0,-0.0};
    if(r->param==1){ av[4]=-0.0; bv[4]=0.0; }
    else if(r->param==2 || r->param==3){
        // Cover both-NaN pairs at SIMD lanes 0..3 (both sign orders) and tail index 4.
        av[0]=na.d; bv[0]=nb.d;
        av[1]=nb.d; bv[1]=na.d;
        av[2]=na.d; bv[2]=nb.d;
        av[3]=nb.d; bv[3]=na.d;
        av[4]=na.d; bv[4]=nb.d;
    }
    mlx_array a=mlx_array_new_data(av,(int[]){5},1,MLX_FLOAT64);
    mlx_array b=mlx_array_new_data(bv,(int[]){5},1,MLX_FLOAT64);
    if(r->param==0 || r->param==2) RUN(mlx_maximum(&y,a,b,cpu_s));
    else RUN(mlx_minimum(&y,a,b,cpu_s));
    release(b); release(a);
}
static void f_f64_power_layout(const row *r) {
    note_input(r,MLX_FLOAT64);
    if(r->param==0){
        mlx_array a=make_f64(r->dims,2,r->seeds[0],true),b=make_f64(r->dims,2,r->seeds[1],false);
        mlx_array at=mlx_array_new(),bt=mlx_array_new();
        OK(mlx_transpose_axes(&at,a,(int[]){1,0},2,cpu_s));
        OK(mlx_transpose_axes(&bt,b,(int[]){1,0},2,cpu_s));
        RUN(mlx_power(&y,at,bt,cpu_s));
        release(bt); release(at); release(b); release(a);
    }else if(r->param==1){
        mlx_array a=make_f64((int[]){r->dims[0],1},2,r->seeds[0],true);
        mlx_array b=make_f64((int[]){1,r->dims[1]},2,r->seeds[1],false);
        RUN(mlx_power(&y,a,b,cpu_s));
        release(b); release(a);
    }else if(r->param==2){
        mlx_array sc=mlx_array_new_double(2.718281828459045);
        mlx_array ab=mlx_array_new();
        OK(mlx_broadcast_to(&ab,sc,r->dims,2,cpu_s));
        mlx_array b=make_f64(r->dims,2,r->seeds[1],false);
        RUN(mlx_power(&y,ab,b,cpu_s));
        release(b); release(ab); release(sc);
    }else if(r->param==3){
        mlx_array a=make_f64(r->dims,2,r->seeds[0],true);
        mlx_array sc=mlx_array_new_double(1.618033988749895);
        mlx_array bb=mlx_array_new();
        OK(mlx_broadcast_to(&bb,sc,r->dims,2,cpu_s));
        RUN(mlx_power(&y,a,bb,cpu_s));
        release(bb); release(sc); release(a);
    }else if(r->param==4){
        mlx_array sc=mlx_array_new_double(2.718281828459045);
        mlx_array b=make_f64(r->dims,3,r->seeds[1],false);
        mlx_array bt=mlx_array_new();
        OK(mlx_transpose_axes(&bt,b,(int[]){1,0,2},3,cpu_s));
        RUN(mlx_power(&y,sc,bt,cpu_s));
        release(bt); release(b); release(sc);
    }else if(r->param==5){
        mlx_array sc=mlx_array_new_double(2.718281828459045);
        mlx_array ab=mlx_array_new(),ac=mlx_array_new(),bc=mlx_array_new();
        OK(mlx_broadcast_to(&ab,sc,r->dims,2,cpu_s));
        OK(mlx_copy(&ac,ab,cpu_s));
        mlx_array b=make_f64(r->dims,2,r->seeds[1],false);
        OK(mlx_copy(&bc,b,cpu_s));
        RUN(mlx_power(&y,ac,bc,cpu_s));
        release(bc); release(b); release(ac); release(ab); release(sc);
    }else{
        mlx_array sa=mlx_array_new_double(2.718281828459045);
        mlx_array sb=mlx_array_new_double(1.618033988749895);
        mlx_array ab=mlx_array_new(),bb=mlx_array_new(),ac=mlx_array_new(),bc=mlx_array_new();
        OK(mlx_broadcast_to(&ab,sa,r->dims,2,cpu_s));
        OK(mlx_broadcast_to(&bb,sb,r->dims,2,cpu_s));
        OK(mlx_copy(&ac,ab,cpu_s));
        OK(mlx_copy(&bc,bb,cpu_s));
        RUN(mlx_power(&y,ac,bc,cpu_s));
        release(bc); release(ac); release(bb); release(ab); release(sb); release(sa);
    }
}
static void f_f64_astype_bf16_round(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[8]={
        1.0117187490686774, -1.0117187490686774, 0x1.01p0, 0x1.0100008p0,
        0x1.00ffff8p0, 3.3895313892515355e38, -0.0, (double)NAN};
    mlx_array a=mlx_array_new_data(vals,(int[]){8},1,MLX_FLOAT64);
    RUN(mlx_astype(&y,a,MLX_BFLOAT16,cpu_s));
    release(a);
}
static void f_f64_tostring(const row *r) {
    const double vals[7]={1e300,1e-50,1.2345649999,-0.0,(double)NAN,(double)INFINITY,-(double)INFINITY};
    mlx_array a=mlx_array_new_data(vals,(int[]){7},1,MLX_FLOAT64);
    emit_string(r->id,a);
    release(a);
}
struct tls_job { mlx_array x, out; int op; int rc; };
static void *tls_worker(void *arg) {
    struct tls_job *j=arg;
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
    mlx_stream_thread_local tls=mlx_stream_thread_local_new(dev);
    mlx_stream ts=mlx_stream_new();
    j->out=mlx_array_new();
    j->rc=mlx_stream_from_thread_local(&ts,tls)
        ||(j->op==0?mlx_add(&j->out,j->x,j->x,ts):mlx_multiply(&j->out,j->x,j->x,ts))
        ||mlx_array_eval(j->out)
        ||mlx_stream_free(ts)||mlx_stream_thread_local_free(tls)||mlx_device_free(dev);
    return NULL;
}
static void f_thread_local_two_threads(const row *r) {
    mlx_array x=in(r,0);
    struct tls_job jobs[2]={{x,{0},0,0},{x,{0},1,0}};
    pthread_t t[2];
    for(int i=0;i<2;i++) if(pthread_create(&t[i],NULL,tls_worker,&jobs[i])) exit(2);
    for(int i=0;i<2;i++) pthread_join(t[i],NULL);
    for(int i=0;i<2;i++) if(jobs[i].rc){fprintf(stderr,"thread %d failed\n",i); exit(2);}
    mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){jobs[0].out,jobs[1].out},2);
    RUN(mlx_concatenate_axis(&y,v,0,s));
    OK(mlx_vector_array_free(v));
    release(jobs[0].out); release(jobs[1].out); release(x);
}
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
// oMLX's GDN q/k L2 normalize sum: mlx_vlm qwen4_exp language.py:803 and :1771.
static void f_gdn_sumsq(const row *r) {
    mlx_array x=make_hashed(r),sq=mlx_array_new();
    OK(mlx_square(&sq,x,s));
    RUN(mlx_sum_axis(&y,sq,-1,true,s));
    release(x); release(sq);
}
// Cases 1 and 5 take stock's Split primitive; the others take its slice path.
static const struct { int n; int idx[12]; int axis; } split_cases[]={
    {0,{0},0},{2,{2,5},1},{2,{5,2},1},{3,{0,3,9},1},{2,{-3,20},-1},{3,{1,2,3},2},
    {11,{1,2,3,4,5,6,7,8,9,10,11},1},{3,{2,2,4},0}};
static mlx_vector_array split_parts(const row *r,mlx_array x) {
    mlx_vector_array parts=mlx_vector_array_new();
    OK(mlx_split_sections(&parts,x,split_cases[r->param].idx,split_cases[r->param].n,split_cases[r->param].axis,s));
    return parts;
}
static void f_split_sections(const row *r) {
    mlx_array x=in(r,0);
    mlx_vector_array parts=split_parts(r,x);
    RUN(mlx_concatenate_axis(&y,parts,split_cases[r->param].axis,s));
    OK(mlx_vector_array_free(parts));
    release(x);
}
static void f_split_sections_shapes(const row *r) {
    mlx_array x=in(r,0),part=mlx_array_new();
    mlx_vector_array parts=split_parts(r,x);
    int32_t out[1+12*3];
    int n=(int)mlx_vector_array_size(parts),k=1;
    out[0]=n;
    for(int i=0;i<n;i++){
        OK(mlx_vector_array_get(&part,parts,i));
        for(int d=0;d<3;d++) out[k++]=mlx_array_dim(part,d);
    }
    emit_ints(r->id,out,k);
    OK(mlx_vector_array_free(parts));
    release(part); release(x);
}
static void f_axes_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new();
    mlx_vector_array parts=mlx_vector_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[6];
    refused[0]=mlx_sum_axes(&out,x,(int[]){1,1},2,false,s)!=0;
    refused[1]=mlx_sum_axes(&out,x,(int[]){0,-3},2,false,s)!=0;
    refused[2]=mlx_sum_axes(&out,x,(int[]){0,3},2,false,s)!=0;
    refused[3]=mlx_sum_axes(&out,x,(int[]){-4,1},2,false,s)!=0;
    refused[4]=mlx_split_sections(&parts,x,(int[]){1},1,3,s)!=0;
    refused[5]=mlx_split_sections(&parts,x,(int[]){1},1,-4,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,6);
    OK(mlx_vector_array_free(parts));
    release(out); release(x);
}

static mlx_array make_reduce_in(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    if(fl) return make_hashed(r);
    if(r->dt==MLX_INT8||r->dt==MLX_INT16||r->dt==MLX_INT32||r->dt==MLX_INT64) return signed_in(r,0);
    return in(r,0);
}
static void f_max_axes(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_max_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}
static void f_min_axes(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_min_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}
static void f_minmax_special(const row *r) {
    static const float vals[16]={
        -0.0f, 0.0f, -1.5f, 1.5f,
        NAN, 0.0f, -INFINITY, 2.0f,
        -INFINITY, INFINITY, -0.0f, -0.0f,
        3.25f, -3.25f, 0.0f, -0.0f,
    };
    note_input(r,r->dt);
    unsigned char data[16*4];
    for(int i=0;i<16;i++){
        float v=vals[i];
        switch(r->dt){
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: exit(3);
        }
    }
    mlx_array x=mlx_array_new_data(data,(int[]){4,4},2,r->dt);
    if(r->param==0) RUN(mlx_min(&y,x,false,s));
    else if(r->param==1) RUN(mlx_max_axes(&y,x,(int[]){1},1,true,s));
    else RUN(mlx_min_axes(&y,x,(int[]){0},1,false,s));
    release(x);
}
// Deterministic mixed-zero / non-zero pattern so all() and any() return non-trivial true/false
// outcomes across slices regardless of dtype.
static mlx_array make_bool_pattern(const row *r) {
    note_input(r,r->dt);
    size_t n=1;
    for(int i=0;i<r->rank;i++) n*=(size_t)r->dims[i];
    unsigned char *data=malloc(n*8+8);
    int last=r->dims[r->rank-1];
    for(size_t i=0;i<n;i++){
        size_t row_idx=i/(size_t)last;
        size_t col_idx=i%(size_t)last;
        int pat=(int)((row_idx+(size_t)r->seeds[0])%4);
        int nz=0;
        if(pat==0) nz=1; // all true
        else if(pat==1) nz=0; // all false
        else if(pat==2) nz=(col_idx==0)?0:1; // one false at col 0
        else nz=(col_idx+1==(size_t)last)?1:0; // one true at last col
        switch(r->dt){
            case MLX_BOOL: ((bool*)data)[i]=nz!=0; break;
            case MLX_INT32: ((int32_t*)data)[i]=nz?-3:0; break;
            case MLX_FLOAT32: ((float*)data)[i]=nz?0.5f:0.0f; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(nz?-1.5f:0.0f); break;
            case MLX_UINT8: ((uint8_t*)data)[i]=nz?7:0; break;
            default: exit(3);
        }
    }
    mlx_array a=mlx_array_new_data(data,r->dims,r->rank,r->dt);
    free(data);
    return a;
}
static const struct { int axis; bool keep; } axis_bool_cases[]={
    {0,false},{1,true},{-1,false}};
static void f_all_axis(const row *r) {
    mlx_array x=make_bool_pattern(r);
    RUN(mlx_all_axis(&y,x,axis_bool_cases[r->param].axis,axis_bool_cases[r->param].keep,s));
    release(x);
}
static void f_all_axes(const row *r) {
    mlx_array x=make_bool_pattern(r);
    RUN(mlx_all_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}
static void f_any_all(const row *r) {
    mlx_array x=make_bool_pattern(r);
    RUN(mlx_any(&y,x,r->param!=0,s));
    release(x);
}
static void f_any_axis(const row *r) {
    mlx_array x=make_bool_pattern(r);
    RUN(mlx_any_axis(&y,x,axis_bool_cases[r->param].axis,axis_bool_cases[r->param].keep,s));
    release(x);
}
static void f_any_axes_3d(const row *r) {
    mlx_array x=make_bool_pattern(r);
    RUN(mlx_any_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}
static const struct { int ddof; bool keep; } var_all_cases[]={
    {0,false},{1,true},{100,false},{-1,false},{0,true}};
static void f_var_all(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_var(&y,x,var_all_cases[r->param].keep,var_all_cases[r->param].ddof,s));
    release(x);
}
static void f_std_all(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_std(&y,x,var_all_cases[r->param].keep,var_all_cases[r->param].ddof,s));
    release(x);
}
static const struct { int axis; int ddof; bool keep; } var_axis_cases[]={
    {1,0,false},{1,1,true},{0,1,false},{-1,100,false},{-1,-1,false}};
static void f_var_axis(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_var_axis(&y,x,var_axis_cases[r->param].axis,var_axis_cases[r->param].keep,var_axis_cases[r->param].ddof,s));
    release(x);
}
static void f_std_axis(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_std_axis(&y,x,var_axis_cases[r->param].axis,var_axis_cases[r->param].keep,var_axis_cases[r->param].ddof,s));
    release(x);
}
static void f_var_axes(const row *r) {
    mlx_array x=make_reduce_in(r);
    RUN(mlx_var_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,r->param&1,s));
    release(x);
}
static void f_std_axes(const row *r) {
    mlx_array x=make_reduce_in(r);
    if(r->param==8) RUN(mlx_std_axes(&y,x,sum_cases[5].axes,sum_cases[5].n,sum_cases[5].keep,-1,s));
    else RUN(mlx_std_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,r->param&1,s));
    release(x);
}
static void f_var_empty(const row *r) {
    mlx_array x=mlx_array_new_data((float[]){0},(int[]){2,0,3},3,MLX_FLOAT32);
    if(r->param==0) RUN(mlx_var_axis(&y,x,1,false,0,s));
    else if(r->param==1) RUN(mlx_var_axis(&y,x,1,true,1,s));
    else if(r->param==2) RUN(mlx_std_axis(&y,x,1,false,0,s));
    else RUN(mlx_var(&y,x,false,0,s));
    release(x);
}
static void f_all_any_empty(const row *r) {
    mlx_array x=mlx_array_new_data((bool[]){0},(int[]){2,0,3},3,MLX_BOOL);
    if(r->param==0) RUN(mlx_all_axis(&y,x,1,false,s));
    else if(r->param==1) RUN(mlx_any_axis(&y,x,1,true,s));
    else if(r->param==2) RUN(mlx_all(&y,x,false,s));
    else RUN(mlx_any(&y,x,false,s));
    release(x);
}
static mlx_array make_prod_in(const row *r) {
    note_input(r,r->dt);
    size_t n=1;
    for(int i=0;i<r->rank;i++) n*=(size_t)r->dims[i];
    unsigned char *data=malloc(n*8+8);
    uint64_t st=(uint64_t)r->seeds[0]*0x9e3779b97f4a7c15ULL+1ULL;
    for(size_t i=0;i<n;i++){
        st^=st>>12; st^=st<<25; st^=st>>27;
        uint64_t v=st*0x2545F4914F6CDD1DULL;
        int sgn=(v&1)?-1:1;
        // Keep floats near +-1 so long reductions (up to 5000 elements) stay finite and sensitive to every lane.
        float fv=(float)sgn*(1.0f+((float)((int)((v>>8)&31)-15))*0.0005f);
        switch(r->dt){
            case MLX_BOOL: ((bool*)data)[i]=((v>>4)&7)!=0; break;
            case MLX_INT8: ((int8_t*)data)[i]=(int8_t)(sgn*(1+(int)((v>>4)&1))); break;
            case MLX_UINT8: ((uint8_t*)data)[i]=(uint8_t)(1+((v>>4)&1)); break;
            case MLX_INT16: ((int16_t*)data)[i]=(int16_t)(sgn*(1+(int)((v>>4)&3))); break;
            case MLX_UINT16: ((uint16_t*)data)[i]=(uint16_t)(1+((v>>4)&3)); break;
            case MLX_INT32: ((int32_t*)data)[i]=(int32_t)(sgn*(1+(int)((v>>4)&3))); break;
            case MLX_UINT32: ((uint32_t*)data)[i]=(uint32_t)(1+((v>>4)&3)); break;
            case MLX_INT64: ((int64_t*)data)[i]=(int64_t)(sgn*(1+(int)((v>>4)&3))); break;
            case MLX_UINT64: ((uint64_t*)data)[i]=(uint64_t)(1+((v>>4)&3)); break;
            case MLX_FLOAT32: ((float*)data)[i]=fv; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)fv; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(fv); break;
            default: exit(3);
        }
    }
    mlx_array a=mlx_array_new_data(data,r->dims,r->rank,r->dt);
    free(data);
    return a;
}
static void f_prod_all(const row *r) {
    mlx_array x=make_prod_in(r);
    RUN(mlx_prod(&y,x,r->param!=0,s));
    release(x);
}
static const struct { int axis; bool keep; } prod_axis_cases[]={
    {0,false},{1,false},{1,true},{-1,false}};
static void f_prod_axis(const row *r) {
    mlx_array x=make_prod_in(r);
    RUN(mlx_prod_axis(&y,x,prod_axis_cases[r->param].axis,prod_axis_cases[r->param].keep,s));
    release(x);
}
static void f_prod_axes(const row *r) {
    mlx_array x=make_prod_in(r);
    RUN(mlx_prod_axes(&y,x,sum_cases[r->param].axes,sum_cases[r->param].n,sum_cases[r->param].keep,s));
    release(x);
}
static void f_prod_empty(const row *r) {
    mlx_dtype dt=(mlx_dtype)r->param;
    uint64_t z=0;
    mlx_array x=mlx_array_new_data(&z,(int[]){2,0,3},3,dt);
    RUN(mlx_prod_axis(&y,x,1,false,s));
    release(x);
}
static void f_prod_special(const row *r) {
    static const float vals[16]={
        -0.0f, 0.0f, -1.5f, 1.5f,
        NAN, 1.0f, -INFINITY, 2.0f,
        -INFINITY, INFINITY, -0.0f, 1.0f,
        2.0f, -2.0f, 0.5f, -0.5f,
    };
    note_input(r,r->dt);
    unsigned char data[16*4];
    for(int i=0;i<16;i++){
        float v=vals[i];
        switch(r->dt){
            case MLX_FLOAT32: ((float*)data)[i]=v; break;
            case MLX_FLOAT16: ((_Float16*)data)[i]=(_Float16)v; break;
            case MLX_BFLOAT16: ((uint16_t*)data)[i]=bf16_bits(v); break;
            default: exit(3);
        }
    }
    mlx_array x=mlx_array_new_data(data,(int[]){4,4},2,r->dt);
    if(r->param==0) RUN(mlx_prod_axis(&y,x,1,false,s));
    else RUN(mlx_prod(&y,x,false,s));
    release(x);
}
// Exercises every Stock MLX reduction plan/strategy including transposed & strided views:
// 0: row_simple (sum axis=1, rows>=32, row_size>64)
// 1: row_looped (sum axis=1, rows<32, row_size>64)
// 2: col_longcolumn (sum axis=1, inner<32, R>=1024)
// 3: col_2pass (sum axis=1, inner>=32, R>256)
// 4: col_looped (sum axis=1, 32<=R<=256)
// 5: GeneralContiguousReduce (transpose 3D [2,0,1] then sum axis=1 -> stride 1 in non-contig view)
// 6: GeneralStridedReduce (transpose 3D [1,0,2] then sum axis=0 -> strided view with contig tail)
// 7: GeneralReduce (transpose 2D [1,0] + slice stride 2, then sum axis=0 -> contiguous copy + reduce)
// 8: row_simple max
// 9: col_2pass min
// 10: row_looped non-row sum axes={0,2}
// 11: col_looped non-col sum axes={0,1} on 4D [3,4,5,7]
static void f_stock_red(const row *r) {
    mlx_array x=make_reduce_in(r);
    if(r->param==0||r->param==1||r->param==2||r->param==3||r->param==4){
        RUN(mlx_sum_axis(&y,x,1,false,s));
    }else if(r->param==5){
        mlx_array t=mlx_array_new();
        OK(mlx_transpose_axes(&t,x,(int[]){0,2,1},3,s));
        RUN(mlx_sum_axis(&y,t,1,false,s));
        release(t);
    }else if(r->param==6){
        mlx_array t=mlx_array_new();
        OK(mlx_transpose_axes(&t,x,(int[]){1,0,2},3,s));
        RUN(mlx_sum_axis(&y,t,0,false,s));
        release(t);
    }else if(r->param==7){
        mlx_array t=mlx_array_new(), sl=mlx_array_new();
        OK(mlx_transpose_axes(&t,x,(int[]){1,0},2,s));
        OK(mlx_slice(&sl,t,(int[]){0,0},2,(int[]){r->dims[1],r->dims[0]},2,(int[]){2,2},2,s));
        RUN(mlx_sum_axis(&y,sl,0,false,s));
        release(sl); release(t);
    }else if(r->param==8){
        RUN(mlx_max_axis(&y,x,1,false,s));
    }else if(r->param==9){
        RUN(mlx_min_axis(&y,x,1,false,s));
    }else if(r->param==10){
        RUN(mlx_sum_axes(&y,x,(int[]){0,2},2,false,s));
    }else if(r->param==11){
        RUN(mlx_sum_axes(&y,x,(int[]){0,1},2,false,s));
    }else if(r->param==12||r->param==13){
        bool mixed[12]={false,true,true,false,true,false,false,false,true,true,false,true};
        mlx_array b=mlx_array_new_data(mixed,(int[]){3,4},2,MLX_BOOL);
        if(r->param==12) RUN(mlx_min_axis(&y,b,1,false,s));
        else RUN(mlx_max_axis(&y,b,1,false,s));
        release(b);
    }else{
        mlx_array h=make_hashed(r);
        RUN(mlx_sum_axis(&y,h,1,false,s));
        release(h);
    }
    release(x);
}
static void f_reduce_new_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new();
    mlx_array empty=mlx_array_new_data((float[]){0},(int[]){2,0,3},3,MLX_FLOAT32);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[13];
    refused[0]=mlx_max_axes(&out,empty,(int[]){1},1,false,s)!=0;
    refused[1]=mlx_min_axes(&out,empty,(int[]){1},1,false,s)!=0;
    refused[2]=mlx_min(&out,empty,false,s)!=0;
    refused[3]=mlx_max_axes(&out,x,(int[]){1,-2},2,false,s)!=0;
    refused[4]=mlx_min_axes(&out,x,(int[]){3},1,false,s)!=0;
    refused[5]=mlx_all_axes(&out,x,(int[]){0,-3},2,false,s)!=0;
    refused[6]=mlx_all_axes(&out,x,(int[]){3},1,false,s)!=0;
    refused[7]=mlx_any_axes(&out,x,(int[]){2,-1},2,false,s)!=0;
    refused[8]=mlx_any_axes(&out,x,(int[]){-4},1,false,s)!=0;
    refused[9]=mlx_var_axes(&out,x,(int[]){1,1},2,false,0,s)!=0;
    refused[10]=mlx_var_axes(&out,x,(int[]){3},1,false,0,s)!=0;
    refused[11]=mlx_std_axes(&out,x,(int[]){0,-3},2,false,1,s)!=0;
    refused[12]=mlx_std_axes(&out,x,(int[]){-4},1,false,1,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,13);
    release(empty); release(out); release(x);
}
static int call_slice_update_op(int op,mlx_array *out,mlx_array src,mlx_array upd,
                                const int *st,size_t stn,const int *sp,size_t spn,
                                const int *sd,size_t sdn) {
    if(op==0) return mlx_slice_update_add(out,src,upd,st,stn,sp,spn,sd,sdn,s);
    if(op==1) return mlx_slice_update_max(out,src,upd,st,stn,sp,spn,sd,sdn,s);
    if(op==2) return mlx_slice_update_min(out,src,upd,st,stn,sp,spn,sd,sdn,s);
    return mlx_slice_update_prod(out,src,upd,st,stn,sp,spn,sd,sdn,s);
}
// param = op*6 + mode (op: 0=add,1=max,2=min,3=prod; mode: 0=pos stride, 1=neg stride,
// 2=scalar bcast, 3=1D row bcast, 4=mixed dtype cast, 5=empty slice).
static void f_slice_update_op(const row *r) {
    int op=r->param/6, mode=r->param%6;
    mlx_array src=signed_in(r,0);
    int st[2], sp[2], sd[2];
    mlx_array upd;
    if(mode==0){
        st[0]=1; st[1]=1; sp[0]=5; sp[1]=7; sd[0]=2; sd[1]=2;
        upd=make_with(r->dt,(int[]){2,3},2,r->seeds[1],signed_value);
    }else if(mode==1){
        st[0]=5; st[1]=6; sp[0]=0; sp[1]=0; sd[0]=-2; sd[1]=-2;
        upd=make_with(r->dt,(int[]){3,3},2,r->seeds[1],signed_value);
    }else if(mode==2){
        st[0]=0; st[1]=1; sp[0]=6; sp[1]=7; sd[0]=2; sd[1]=3;
        upd=make_with(r->dt,(int[]){1},0,r->seeds[1],signed_value);
    }else if(mode==3){
        st[0]=1; st[1]=0; sp[0]=5; sp[1]=6; sd[0]=1; sd[1]=2;
        upd=make_with(r->dt,(int[]){3},1,r->seeds[1],signed_value);
    }else if(mode==4){
        st[0]=0; st[1]=0; sp[0]=4; sp[1]=5; sd[0]=2; sd[1]=2;
        if(r->dt==MLX_INT32){
            // Use values whose pre-cast vs post-cast results differ (e.g. 2 + int(-0.75)=2 vs int(1.25)=1,
            // and 2 * int(1.5)=2 vs int(3.0)=3).
            release(src);
            int32_t sv[48];
            for(int i=0;i<48;i++) sv[i]=(i%2==0)?(2+(i%5)):(-(2+(i%4)));
            src=mlx_array_new_data(sv,r->dims,r->rank,MLX_INT32);
            static const float uv[6]={-0.75f,1.5f,-1.75f,0.75f,2.5f,-0.5f};
            upd=mlx_array_new_data(uv,(int[]){2,3},2,MLX_FLOAT32);
        }else{
            upd=make_with(MLX_INT32,(int[]){2,3},2,r->seeds[1],signed_value);
        }
    }else{
        st[0]=2; st[1]=1; sp[0]=2; sp[1]=5; sd[0]=1; sd[1]=1;
        upd=make_with(r->dt,(int[]){0,4},2,r->seeds[1],signed_value);
    }
    RUN(call_slice_update_op(op,&y,src,upd,st,2,sp,2,sd,2));
    release(upd); release(src);
}
// #1369 inputs where a port that is right on dense real arrays goes wrong: a broadcast source or destination,
// a reversed complex64 view, -0.0 in L, an outer-product einsum, complex norms, .npy of float64 and complex64.
// 0-3: slice_update_{add,max,min,prod} into row 1 of a broadcast. 4: slice_update into the broadcast. 5: into a
// transposed source. 6: into a cast of the broadcast. 7: scatter_add_axis, 8: put_along_axis on the broadcast.
// 9: einsum. 10: lu. 11: reversed complex64 slice on the CPU. 12: norm_l2, 13: "fro" norm of complex64.
// 14: save complex64, 15: save float64.
static void f_stock_edges_1369(const row *r) {
    int p=r->param;
    static const float rowv[4]={1.5f,-2.0f,3.25f,0.5f}, updv[4]={0.25f,4.0f,-1.0f,2.0f};
    static const float cv[8]={3.0f,-4.0f,0.1f,0.7f,-1.5f,2.25f,1e-3f,-5.0f};
    if(p<=8) {
        mlx_array one=mlx_array_new_data(rowv,(int[]){1,4},2,MLX_FLOAT32), src=mlx_array_new();
        mlx_array upd=mlx_array_new_data(updv,(int[]){1,4},2,MLX_FLOAT32);
        const int st[2]={1,0},sp[2]={2,4},sd[2]={1,1};
        if(p==5) {
            mlx_array x=RAMP(MLX_FLOAT32,7,4,3);
            OK(mlx_transpose(&src,x,s)); release(x);
        } else OK(mlx_broadcast_to(&src,one,(int[]){3,4},2,s));
        if(p==6) {
            mlx_array c=mlx_array_new();
            OK(mlx_astype(&c,src,MLX_FLOAT16,s)); OK(mlx_array_set(&src,c)); release(c);
        }
        if(p<=3) RUN(call_slice_update_op(p,&y,src,upd,st,2,sp,2,sd,2));
        else if(p<=6) RUN(mlx_slice_update(&y,src,upd,st,2,sp,2,sd,2,s));
        else {
            static const int32_t iv[4]={1,2,1,0};
            mlx_array idx=mlx_array_new_data(iv,(int[]){1,4},2,MLX_INT32);
            if(p==7) RUN(mlx_scatter_add_axis(&y,src,idx,upd,0,s));
            else RUN(mlx_put_along_axis(&y,src,idx,upd,0,s));
            release(idx);
        }
        release(upd); release(src); release(one);
    } else if(p==9) {
        mlx_array a=RAMP(MLX_FLOAT32,3,2), b=RAMP(MLX_FLOAT32,5,3), c=RAMP(MLX_FLOAT32,7,5), d=RAMP(MLX_FLOAT32,11,7);
        mlx_vector_array ops=mlx_vector_array_new_data((mlx_array[]){a,b,c,d},4);
        RUN(mlx_einsum(&y,"a,b,c,d->abcd",ops,s));
        OK(mlx_vector_array_free(ops));
        release(a); release(b); release(c); release(d);
    } else if(p==10) {
        static const float m[4]={0.0f,1.0f,-2.0f,1.0f};
        mlx_array a=mlx_array_new_data(m,(int[]){2,2},2,MLX_FLOAT32);
        mlx_vector_array v=mlx_vector_array_new();
        OK(mlx_linalg_lu(&v,a,cpu_s));
        RUN(mlx_vector_array_get(&y,v,1));
        OK(mlx_vector_array_free(v)); release(a);
    } else if(p==15) {
        static mem_io m; memset(&m,0,sizeof m);
        static const double dv[3]={0.1,-2.5,1e200};
        mlx_array x=mlx_array_new_data(dv,(int[]){3},1,MLX_FLOAT64);
        mlx_device cpu=mlx_device_new_type(MLX_CPU,0), gpu=mlx_device_new_type(MLX_GPU,0);
        mlx_io_writer w=mlx_io_writer_new(&m,mem_vtable);
        OK(mlx_set_default_device(cpu));
        OK(mlx_save_writer(w,x));
        OK(mlx_set_default_device(gpu));
        OK(mlx_io_writer_free(w)); OK(mlx_device_free(cpu)); OK(mlx_device_free(gpu));
        emit_bytes(r->id,m.data,m.len);
        release(x);
    } else {
        mlx_array a=mlx_array_new_data(cv,(int[]){2,2},2,MLX_COMPLEX64);
        if(p==11) RUN(mlx_slice(&y,a,(int[]){0,1},2,(int[]){2,-3},2,(int[]){1,-1},2,cpu_s));
        else if(p==12) RUN(mlx_linalg_norm_l2(&y,a,(int[]){-1},1,false,s));
        else if(p==13) RUN(mlx_linalg_norm_matrix(&y,a,"fro",(int[]){0,1},2,false,s));
        else {
            static mem_io m; memset(&m,0,sizeof m);
            mlx_io_writer w=mlx_io_writer_new(&m,mem_vtable);
            OK(mlx_save_writer(w,a));
            OK(mlx_io_writer_free(w));
            emit_bytes(r->id,m.data,m.len);
        }
        release(a);
    }
}
static void f_c64_shape_1468(const row *r) {
    int p=r->param;
    static const float c12[12]={1.0f,-2.0f,3.5f,0.25f,-4.0f,5.0f,0.0f,-0.0f,6.25f,-7.5f,-1.0f,2.0f};
    static const float c24[24]={
        1.0f,-2.0f,3.5f,0.25f,-4.0f,5.0f,0.0f,-0.0f,6.25f,-7.5f,-1.0f,2.0f,
        -0.5f,1.25f,2.5f,-3.0f,4.0f,0.5f,-2.25f,-1.5f,0.75f,3.0f,-5.0f,1.0f
    };
    if(p==0) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_reshape(&y,a,(int[]){3,-1},2,s));
        release(a);
    } else if(p==1) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64), tr=mlx_array_new();
        OK(mlx_transpose(&tr,a,s));
        RUN(mlx_reshape(&y,tr,(int[]){6},1,s));
        release(tr); release(a);
    } else if(p==2) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_transpose(&y,a,s));
        release(a);
    } else if(p==3) {
        mlx_array a=mlx_array_new_data(c24,(int[]){2,2,3},3,MLX_COMPLEX64);
        RUN(mlx_transpose_axes(&y,a,(int[]){2,0,1},3,s));
        release(a);
    } else if(p==4) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_swapaxes(&y,a,0,1,s));
        release(a);
    } else if(p==5) {
        mlx_array a=mlx_array_new_data(c24,(int[]){2,2,3},3,MLX_COMPLEX64);
        RUN(mlx_moveaxis(&y,a,2,0,s));
        release(a);
    } else if(p==6) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_expand_dims(&y,a,1,s));
        release(a);
    } else if(p==7) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_expand_dims_axes(&y,a,(int[]){0,3},2,s));
        release(a);
    } else if(p==8) {
        mlx_array a=mlx_array_new_data(c12,(int[]){1,2,1,3},4,MLX_COMPLEX64);
        RUN(mlx_squeeze(&y,a,s));
        release(a);
    } else if(p==9) {
        mlx_array a=mlx_array_new_data(c12,(int[]){1,2,1,3},4,MLX_COMPLEX64);
        RUN(mlx_squeeze_axis(&y,a,2,s));
        release(a);
    } else if(p==10) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,1},2,MLX_COMPLEX64);
        RUN(mlx_broadcast_to(&y,a,(int[]){2,3},2,s));
        release(a);
    } else if(p==11 || p==12) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2},1,MLX_COMPLEX64);
        mlx_array b=mlx_array_new_data(c12+4,(int[]){3},1,MLX_COMPLEX64);
        mlx_vector_array inv=mlx_vector_array_new_data((mlx_array[]){a,b},2);
        mlx_vector_array outv=mlx_vector_array_new();
        OK(mlx_meshgrid(&outv,inv,p==12,p==11?"xy":"ij",s));
        RUN(mlx_vector_array_get(&y,outv,p==11?0:1));
        OK(mlx_vector_array_free(outv)); OK(mlx_vector_array_free(inv));
        release(b); release(a);
    } else if(p==13) {
        mlx_array a=mlx_array_new_data(c12,(int[]){6},1,MLX_COMPLEX64);
        RUN(mlx_as_strided(&y,a,(int[]){2,2},2,(int64_t[]){2,1},2,1,s));
        release(a);
    } else if(p==14) {
        static const float f8[8]={1.0f,2.0f,3.0f,4.0f,5.0f,6.0f,7.0f,8.0f};
        mlx_array a=mlx_array_new_data(f8,(int[]){2,4},2,MLX_FLOAT32);
        RUN(mlx_view(&y,a,MLX_COMPLEX64,s));
        release(a);
    } else if(p==15) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_view(&y,a,MLX_FLOAT32,s));
        release(a);
    } else if(p==16) {
        static const float f5[5]={99.0f,1.5f,-2.5f,3.5f,-4.5f};
        mlx_array a=mlx_array_new_data(f5,(int[]){5},1,MLX_FLOAT32), sl=mlx_array_new();
        OK(mlx_slice(&sl,a,(int[]){1},1,(int[]){5},1,(int[]){1},1,s));
        RUN(mlx_view(&y,sl,MLX_COMPLEX64,s));
        release(sl); release(a);
    } else if(p==17) {
        mlx_array a=mlx_array_new_data(c24,(int[]){2,2,3},3,MLX_COMPLEX64);
        RUN(mlx_flatten(&y,a,0,1,s));
        release(a);
    } else if(p==18) {
        mlx_array a=mlx_array_new_data(c12,(int[]){6},1,MLX_COMPLEX64);
        RUN(mlx_unflatten(&y,a,0,(int[]){2,3},2,s));
        release(a);
    } else if(p==19) {
        mlx_array a=mlx_array_new_data(c24,(int[]){2,2,3},3,MLX_COMPLEX64);
        RUN(mlx_matrix_transpose(&y,a,s));
        release(a);
    } else if(p==20) {
        mlx_array sc=mlx_array_new_data(c12,NULL,0,MLX_COMPLEX64);
        mlx_array d1=mlx_array_new(), d2=mlx_array_new();
        OK(mlx_atleast_1d(&d1,sc,s));
        OK(mlx_atleast_2d(&d2,d1,s));
        RUN(mlx_atleast_3d(&y,d2,s));
        release(d2); release(d1); release(sc);
    } else if(p==21) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_flip(&y,a,s));
        release(a);
    } else if(p==22) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_flip_axis(&y,a,1,cpu_s));
        release(a);
    } else if(p==23) {
        static const float scv[2]={1.5f,-2.25f};
        mlx_array sc=mlx_array_new_data(scv,NULL,0,MLX_COMPLEX64);
        RUN(mlx_full(&y,(int[]){2,3},2,sc,MLX_COMPLEX64,s));
        release(sc);
    } else if(p==24) {
        static const float scv[2]={-0.5f,3.0f};
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        mlx_array sc=mlx_array_new_data(scv,NULL,0,MLX_COMPLEX64);
        RUN(mlx_full_like(&y,a,sc,MLX_COMPLEX64,s));
        release(sc); release(a);
    } else if(p==25) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_negative(&y,a,s));
        release(a);
    } else if(p==26) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_stop_gradient(&y,a,s));
        release(a);
    } else if(p==27) {
        mlx_array o=mlx_array_new(), tl=mlx_array_new();
        OK(mlx_ones(&o,(int[]){1,2},2,MLX_COMPLEX64,s));
        OK(mlx_tile(&tl,o,(int[]){2,1},2,s));
        RUN(mlx_repeat_axis(&y,tl,2,1,s));
        release(tl); release(o);
    } else {
        static const float f4[4]={10.0f,20.0f,30.0f,40.0f};
        mlx_array a=mlx_array_new_data(c12,(int[]){2,2},2,MLX_COMPLEX64);
        mlx_array b=mlx_array_new_data(f4,(int[]){2,2},2,MLX_FLOAT32);
        mlx_vector_array v1=mlx_vector_array_new_data((mlx_array[]){a,b},2);
        mlx_array cat=mlx_array_new(), st=mlx_array_new();
        OK(mlx_concatenate_axis(&cat,v1,1,s));
        mlx_vector_array v2=mlx_vector_array_new_data((mlx_array[]){cat,cat},2);
        OK(mlx_stack_axis(&st,v2,0,s));
        RUN(mlx_roll_axis(&y,st,(int[]){1},1,2,s));
        OK(mlx_vector_array_free(v2)); OK(mlx_vector_array_free(v1));
        release(st); release(cat); release(b); release(a);
    }
}
static void f_slice_update_neg(const row *r) {
    mlx_array src=signed_in(r,0);
    if(r->param==0){
        mlx_array upd=make_with(r->dt,(int[]){3,3},2,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,src,upd,(int[]){5,6},2,(int[]){0,0},2,(int[]){-2,-2},2,s));
        release(upd);
    }else{
        mlx_array upd=make_with(r->dt,(int[]){4},1,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,src,upd,(int[]){1,7},2,(int[]){5,0},2,(int[]){2,-2},2,s));
        release(upd);
    }
    release(src);
}
// param: op (0=add,1=max,2=min,3=prod) + 4 for an array update instead of a scalar. The source is a transposed view, half
// of its last axis is updated: the scaled long-context RoPE (`x.at[..., :dim].multiply(scale)`).
static void f_slice_update_op_tr(const row *r) {
    mlx_array x=signed_in(r,0),src=mlx_array_new(),upd;
    OK(mlx_transpose_axes(&src,x,(int[]){0,2,1,3},4,s));
    int half=r->dims[3]/2, ud[4]={r->dims[0],r->dims[2],r->dims[1],half};
    upd=make_with(r->dt,ud,r->param<4?0:4,r->seeds[1],signed_value);
    RUN(call_slice_update_op(r->param%4,&y,src,upd,(int[]){0,0,0,0},4,ud,4,(int[]){1,1,1,1},4));
    release(upd); release(src); release(x);
}
// #1369 part2 #9: src [2,1,3,8], update [1,1,1,4], stop {2,1,3,4}.
// param: 0=add, 1=max, 2=min, 3=prod, 4=plain slice_update.
static void f_slice_update_unit_bcast(const row *r) {
    mlx_array src=signed_in(r,0);
    mlx_array upd=make_with(r->dt,(int[]){1,1,1,4},4,r->seeds[1],signed_value);
    int st[4]={0,0,0,0}, sp[4]={2,1,3,4}, sd[4]={1,1,1,1};
    if(r->param==4) RUN(mlx_slice_update(&y,src,upd,st,4,sp,4,sd,4,s));
    else RUN(call_slice_update_op(r->param,&y,src,upd,st,4,sp,4,sd,4));
    release(upd); release(src);
}
static void f_slice_update_op_special(const row *r) {
    static const float svals[8]={-0.0f, 0.0f, NAN, 1.5f, -2.0f, INFINITY, -0.0f, 3.0f};
    static const float uvals[4]={0.0f, -0.0f, 2.0f, NAN};
    note_input(r,r->dt);
    unsigned char sd[8*4], ud[4*4];
    for(int i=0;i<8;i++){
        float v=svals[i];
        if(r->dt==MLX_FLOAT32) ((float*)sd)[i]=v;
        else if(r->dt==MLX_FLOAT16) ((_Float16*)sd)[i]=(_Float16)v;
        else ((uint16_t*)sd)[i]=bf16_bits(v);
    }
    for(int i=0;i<4;i++){
        float v=uvals[i];
        if(r->dt==MLX_FLOAT32) ((float*)ud)[i]=v;
        else if(r->dt==MLX_FLOAT16) ((_Float16*)ud)[i]=(_Float16)v;
        else ((uint16_t*)ud)[i]=bf16_bits(v);
    }
    mlx_array src=mlx_array_new_data(sd,(int[]){2,4},2,r->dt);
    mlx_array upd=mlx_array_new_data(ud,(int[]){2,2},2,r->dt);
    RUN(call_slice_update_op(r->param,&y,src,upd,(int[]){0,0},2,(int[]){2,4},2,(int[]){1,2},2));
    release(upd); release(src);
}
// param: 0=partial max, 1=partial min, 2=full-pos max, 3=full-pos min.
// Tests -NaN and payload NaN in both src and update to verify partial slices canonicalize
// NaN (matching SliceUpdate Max/Min) while full positive-stride slices preserve input NaN bits.
static void f_slice_update_op_nan_bits(const row *r) {
    note_input(r,r->dt);
    const float nnan=order_val_at(7), pnan=order_val_at(8);
    const float svals[8]={nnan, 1.5f, pnan, -2.0f, 3.0f, nnan, -1.0f, pnan};
    const float uvals_part[4]={2.0f, -0.5f, nnan, pnan};
    const float uvals_full[8]={2.0f, nnan, -0.5f, pnan, nnan, 1.0f, pnan, 0.5f};
    int op=(r->param&1)==0?1:2;
    bool full=(r->param>=2);
    mlx_array src=make_float_bits(r->dt,(int[]){2,4},2,svals,8);
    if(full){
        mlx_array upd=make_float_bits(r->dt,(int[]){2,4},2,uvals_full,8);
        RUN(call_slice_update_op(op,&y,src,upd,(int[]){0,0},2,(int[]){2,4},2,(int[]){1,1},2));
        release(upd);
    }else{
        mlx_array upd=make_float_bits(r->dt,(int[]){2,2},2,uvals_part,4);
        RUN(call_slice_update_op(op,&y,src,upd,(int[]){0,0},2,(int[]){2,4},2,(int[]){1,2},2));
        release(upd);
    }
    release(src);
}
static void f_slice_update_op_refusals(const row *r) {
    mlx_array src=in(r,0), out=mlx_array_new();
    mlx_array big=make(r->dt,(int[]){4,4},2,r->seeds[1]);
    mlx_array ok=make(r->dt,(int[]){2,2},2,r->seeds[1]);
    mlx_array extra_dim=make(r->dt,(int[]){1,2,2},3,r->seeds[1]);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[12];
    // Oversized update that cannot broadcast into (2,2) slice:
    refused[0]=mlx_slice_update_add(&out,src,big,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[1]=mlx_slice_update_max(&out,src,big,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[2]=mlx_slice_update_min(&out,src,big,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[3]=mlx_slice_update_prod(&out,src,big,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    // Zero stride:
    refused[4]=mlx_slice_update_add(&out,src,ok,(int[]){0,0},2,(int[]){2,2},2,(int[]){0,1},2,s)!=0;
    refused[5]=mlx_slice_update_max(&out,src,ok,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,0},2,s)!=0;
    // Wrong start/stop length:
    refused[6]=mlx_slice_update_min(&out,src,ok,(int[]){0},1,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[7]=mlx_slice_update_prod(&out,src,ok,(int[]){0,0},2,(int[]){2},1,(int[]){1,1},2,s)!=0;
    // Update with more dims than slice (leading size-1 dim): stock refuses via broadcast_to:
    refused[8]=mlx_slice_update_add(&out,src,extra_dim,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[9]=mlx_slice_update_max(&out,src,extra_dim,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[10]=mlx_slice_update_min(&out,src,extra_dim,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[11]=mlx_slice_update_prod(&out,src,extra_dim,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,12);
    release(extra_dim); release(big); release(ok); release(out); release(src);
}
static void f_slice_update_refusals(const row *r) {
    mlx_array src=in(r,0), out=mlx_array_new();
    mlx_array big=make(r->dt,(int[]){4,4},2,r->seeds[1]);
    mlx_array extra1=make(r->dt,(int[]){1,2,2},3,r->seeds[1]);
    mlx_array extra5=make(r->dt,(int[]){5,2,2},3,r->seeds[1]);
    mlx_array don1=in(r,0);
    mlx_array don2=in(r,0);
    mlx_array don3=in(r,0);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[8];
    // Non-donated: update with more dims than src (leading size-1 or >1 dim) must refuse (#1378):
    refused[0]=mlx_slice_update(&out,src,extra1,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[1]=mlx_slice_update(&out,src,extra5,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    // Empty slice (0,4) / (0,2): non-broadcastable or higher-rank update must still refuse:
    refused[2]=mlx_slice_update(&out,src,big,(int[]){2,0},2,(int[]){2,4},2,(int[]){1,1},2,s)!=0;
    refused[3]=mlx_slice_update(&out,src,extra1,(int[]){2,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    // Donated path (res == src): higher-rank and empty-slice non-broadcastable must refuse:
    refused[4]=mlx_slice_update(&don1,don1,extra1,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[5]=mlx_slice_update(&don2,don2,big,(int[]){2,0},2,(int[]){2,4},2,(int[]){1,1},2,s)!=0;
    refused[6]=mlx_slice_update(&don3,don3,extra5,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    // Negative stride with higher-rank update into (2,2) slice:
    refused[7]=mlx_slice_update(&out,src,extra1,(int[]){5,6},2,(int[]){1,2},2,(int[]){-2,-2},2,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,8);
    release(don3); release(don2); release(don1); release(extra5); release(extra1); release(big); release(out); release(src);
}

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
static void f_nan_to_num_op(const row *r) {
    // param: 0=default (nan=0, posinf=none, neginf=none), 1=custom all,
    // 2=nan=+inf (posinf must NOT overwrite replaced nan), 3=non-float passthrough.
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
    }else{
        RUN(mlx_nan_to_num(&y,x,INFINITY,(mlx_optional_float){.value=42.0f,.has_value=true},(mlx_optional_float){.value=-42.0f,.has_value=true},s));
    }
    release(x);
}
static void f_diff_op(const row *r) {
    // param: 0=(n=1,ax=-1), 1=(n=2,ax=-1), 2=(n=1,ax=0), 3=(n=0,ax=0),
    // 4=(n=dim -> empty), 5=(n=dim+2 -> empty), 6=(transposed n=1 ax=1), 7=refusals.
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_diff(&y,x,1,-1,s));
    else if(r->param==1) RUN(mlx_diff(&y,x,2,-1,s));
    else if(r->param==2) RUN(mlx_diff(&y,x,1,0,s));
    else if(r->param==3) RUN(mlx_diff(&y,x,0,0,s));
    else if(r->param==4) RUN_EMPTY(mlx_diff(&y,x,r->dims[1],-1,s));
    else if(r->param==5) RUN_EMPTY(mlx_diff(&y,x,r->dims[1]+2,-1,s));
    else if(r->param==6){
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose(&xt,x,s));
        RUN(mlx_diff(&y,xt,1,1,s));
        release(xt);
    }else{
        mlx_array sc=mlx_array_new_data((float[]){1.0f},(int[]){0},0,MLX_FLOAT32);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[3];
        refused[0]=mlx_diff(&out,x,-1,0,s)!=0;
        refused[1]=mlx_diff(&out,x,1,5,s)!=0;
        refused[2]=mlx_diff(&out,sc,1,0,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,3);
        release(out); release(sc);
    }
    release(x);
}
static void f_flip_op(const row *r) {
    // param: 0=flip all, 1=flip 0-d, 2=flip_axis(0), 3=flip_axis(-1),
    // 4=flip_axes({0,2}), 5=flip_axes dup({1,1}), 6=flip_axes empty({}),
    // 7=flip empty(0x3), 8=refusals.
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_flip(&y,x,s));
    else if(r->param==1){
        mlx_array sc=mlx_array_new_data((float[]){5.25f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_flip(&y,sc,s));
        release(sc);
    }else if(r->param==2) RUN(mlx_flip_axis(&y,x,0,s));
    else if(r->param==3) RUN(mlx_flip_axis(&y,x,-1,s));
    else if(r->param==4) RUN(mlx_flip_axes(&y,x,(int[]){0,2},2,s));
    else if(r->param==5) RUN(mlx_flip_axes(&y,x,(int[]){1,1},2,s));
    else if(r->param==6) RUN(mlx_flip_axes(&y,x,NULL,0,s));
    else if(r->param==7){
        mlx_array empty=mlx_array_new_data((double[]){0},(int[]){0,3},2,r->dt);
        RUN_EMPTY(mlx_flip(&y,empty,s));
        release(empty);
    }else{
        mlx_array sc=mlx_array_new_data((float[]){1.0f},(int[]){0},0,MLX_FLOAT32);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[3];
        refused[0]=mlx_flip_axis(&out,x,5,s)!=0;
        refused[1]=mlx_flip_axes(&out,x,(int[]){-5},1,s)!=0;
        refused[2]=mlx_flip_axis(&out,sc,0,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,3);
        release(out); release(sc);
    }
    release(x);
}
static void f_median_op(const row *r) {
    // param: 0=median(keep=false), 1=median(keep=true), 2=median 0-d(keep=true),
    // 3=median_axis(0,false), 4=median_axis(-1,true), 5=median with NaN, 6=refusals.
    if(r->param==5){
        note_input(r,r->dt);
        const float vals[6]={1.0f, NAN, 3.0f, 4.0f, 5.0f, 6.0f};
        mlx_array x=make_float_bits(r->dt,(int[]){2,3},2,vals,6);
        RUN(mlx_median_axis(&y,x,1,false,s));
        release(x);
        return;
    }
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_median(&y,x,false,s));
    else if(r->param==1) RUN(mlx_median(&y,x,true,s));
    else if(r->param==2){
        mlx_array sc=mlx_array_new_data((float[]){4.5f},(int[]){0},0,MLX_FLOAT32);
        RUN(mlx_median(&y,sc,true,s));
        release(sc);
    }else if(r->param==3) RUN(mlx_median_axis(&y,x,0,false,s));
    else if(r->param==4) RUN(mlx_median_axis(&y,x,-1,true,s));
    else{
        mlx_array empty=mlx_array_new_data((double[]){0},(int[]){0,3},2,r->dt);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[3];
        refused[0]=mlx_median(&out,empty,false,s)!=0;
        refused[1]=mlx_median_axis(&out,empty,0,false,s)!=0;
        refused[2]=mlx_median_axis(&out,x,5,false,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,3);
        release(out); release(empty);
    }
    release(x);
}
static void f_matrix_transpose_op(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_matrix_transpose(&y,x,s));
    else{
        mlx_array sc=mlx_array_new_data((float[]){1.0f},(int[]){0},0,MLX_FLOAT32);
        mlx_array v1=RAMP(r->dt,11,4);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[2];
        refused[0]=mlx_matrix_transpose(&out,sc,s)!=0;
        refused[1]=mlx_matrix_transpose(&out,v1,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,2);
        release(out); release(v1); release(sc);
    }
    release(x);
}
static void f_atleast_op(const row *r) {
    // param: 0=1d(0d), 1=1d(1d), 2=2d(0d), 3=2d(1d), 4=2d(2d),
    // 5=3d(0d), 6=3d(1d), 7=3d(2d), 8=3d(3d).
    mlx_array x=in(r,0);
    if(r->param==0 || r->param==2 || r->param==5){
        mlx_array sc=mlx_array_new_data((float[]){6.5f},(int[]){0},0,MLX_FLOAT32);
        if(r->param==0) RUN(mlx_atleast_1d(&y,sc,s));
        else if(r->param==2) RUN(mlx_atleast_2d(&y,sc,s));
        else RUN(mlx_atleast_3d(&y,sc,s));
        release(sc);
    }else if(r->param==1) RUN(mlx_atleast_1d(&y,x,s));
    else if(r->param==3 || r->param==4) RUN(mlx_atleast_2d(&y,x,s));
    else RUN(mlx_atleast_3d(&y,x,s));
    release(x);
}
static void f_tri_op(const row *r) {
    note_input(r,r->dt);
    if(r->param==30) RUN_EMPTY(mlx_tri(&y,0,4,0,r->dt,s));
    else if(r->param==31) RUN_EMPTY(mlx_tri(&y,-2,4,0,r->dt,s));
    else RUN(mlx_tri(&y,r->dims[0],r->dims[1],r->param-10,r->dt,s));
}
static void f_diag_op(const row *r) {
    // param: 0..20 => k = param - 10; 30 => 1d empty k=0; 31 => 1d empty k=2;
    // 32 => 2d empty; 33 => refusals (0d, 3d).
    mlx_array x=in(r,0);
    if(r->param<=20) RUN(mlx_diag(&y,x,r->param-10,s));
    else if(r->param==30){
        mlx_array e1=mlx_array_new_data((double[]){0},(int[]){0},1,r->dt);
        RUN_EMPTY(mlx_diag(&y,e1,0,s));
        release(e1);
    }else if(r->param==31){
        mlx_array e1=mlx_array_new_data((double[]){0},(int[]){0},1,r->dt);
        RUN(mlx_diag(&y,e1,2,s));
        release(e1);
    }else if(r->param==32){
        mlx_array e2=mlx_array_new_data((double[]){0},(int[]){0,3},2,r->dt);
        RUN_EMPTY(mlx_diag(&y,e2,0,s));
        release(e2);
    }else{
        mlx_array sc=mlx_array_new_data((float[]){1.0f},(int[]){0},0,MLX_FLOAT32);
        mlx_array t3=RAMP(r->dt,11,2,2,2);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[2];
        refused[0]=mlx_diag(&out,sc,0,s)!=0;
        refused[1]=mlx_diag(&out,t3,0,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,2);
        release(out); release(t3); release(sc);
    }
    release(x);
}
static void f_diagonal_op(const row *r) {
    // param: 0=(off=0,ax=0,1), 1=(off=1,ax=0,2), 2=(off=-1,ax=2,0),
    // 3=(off=1,ax=-2,-1), 4=(off=10 -> empty), 5=transposed, 6=refusals.
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_diagonal(&y,x,0,0,1,s));
    else if(r->param==1) RUN(mlx_diagonal(&y,x,1,0,2,s));
    else if(r->param==2) RUN(mlx_diagonal(&y,x,-1,2,0,s));
    else if(r->param==3) RUN(mlx_diagonal(&y,x,1,-2,-1,s));
    else if(r->param==4) RUN_EMPTY(mlx_diagonal(&y,x,10,0,1,s));
    else if(r->param==5){
        mlx_array xt=mlx_array_new();
        OK(mlx_transpose(&xt,x,s));
        RUN(mlx_diagonal(&y,xt,0,0,1,s));
        release(xt);
    }else{
        mlx_array v1=RAMP(r->dt,11,4);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[3];
        refused[0]=mlx_diagonal(&out,v1,0,0,1,s)!=0;
        refused[1]=mlx_diagonal(&out,x,0,1,1,s)!=0;
        refused[2]=mlx_diagonal(&out,x,0,0,5,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,3);
        release(out); release(v1);
    }
    release(x);
}
static void f_trace_op(const row *r) {
    // param: 0=trace default, 1=trace_axes(off=1,0,1,f32), 2=trace_axes(off=-1,1,2,i32),
    // 3=trace_axes(off=1,2,0,same), 4=trace_axes(off=10 -> zeros), 5=refusals.
    mlx_array x=in(r,0);
    if(r->param==0) RUN(mlx_trace(&y,x,s));
    else if(r->param==1) RUN(mlx_trace_axes(&y,x,1,0,1,MLX_FLOAT32,s));
    else if(r->param==2) RUN(mlx_trace_axes(&y,x,-1,1,2,MLX_INT32,s));
    else if(r->param==3) RUN(mlx_trace_axes(&y,x,1,2,0,r->dt,s));
    else if(r->param==4) RUN(mlx_trace_axes(&y,x,10,1,2,r->dt,s));
    else{
        mlx_array v1=RAMP(r->dt,11,4);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[3];
        refused[0]=mlx_trace(&out,v1,s)!=0;
        refused[1]=mlx_trace_axes(&out,x,0,1,1,r->dt,s)!=0;
        refused[2]=mlx_trace_axes(&out,x,0,0,5,r->dt,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,3);
        release(out); release(v1);
    }
    release(x);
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
typedef struct { int calls; char msg[512]; } capture_err_payload;
static void noop_capture_dtor(void *data) { (void)data; }
static void record_capture_err(const char *msg, void *data) {
    capture_err_payload *p=(capture_err_payload *)data;
    ++p->calls;
    if (msg) {
        // mlx-c's _mlx_error appends " at <file>:<line>" to the C++ exception string.
        const char *at=strstr(msg," at ");
        size_t n=at ? (size_t)(at-msg) : strlen(msg);
        if (n>=sizeof(p->msg)) n=sizeof(p->msg)-1;
        memcpy(p->msg,msg,n);
        p->msg[n]='\0';
    }
}
static void f_metal_capture(const row *r) {
    capture_err_payload p_empty={0}, p_file={0};
    OK(mlx_metal_set_metallib_path(""));
    mlx_set_error_handler(record_capture_err,&p_empty,noop_capture_dtor);
    int rc_empty=mlx_metal_start_capture("");
    if (rc_empty==0) OK(mlx_metal_stop_capture());
    mlx_set_error_handler(record_capture_err,&p_file,noop_capture_dtor);
    int rc_file=mlx_metal_start_capture("/tmp/qs_parity_no_capture.gputrace");
    mlx_set_error_handler(report_error,NULL,NULL);
    OK(mlx_metal_stop_capture());
    size_t n1=strlen(p_empty.msg), n2=strlen(p_file.msg);
    unsigned char buf[4+512+1+512+1];
    buf[0]=(unsigned char)(rc_empty!=0);
    buf[1]=(unsigned char)p_empty.calls;
    buf[2]=(unsigned char)(rc_file!=0);
    buf[3]=(unsigned char)p_file.calls;
    memcpy(buf+4,p_empty.msg,n1+1);
    memcpy(buf+4+n1+1,p_file.msg,n2+1);
    int total=(int)(4+n1+1+n2+1);
    mlx_array a=mlx_array_new_data(buf,(int[]){total},1,MLX_UINT8);
    emit(r->id,a);
    release(a);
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
static void f_custom_bf16_precise_exp(const row *r) {
    uint16_t raw[]={0xC000,0xBF80,0xBF00,0x0000,0x3F00,0x3F80,0x4000,0x4080}; // -2,-1,-0.5,0,0.5,1,2,4
    mlx_array x=mlx_array_new_data(raw,(int[]){8},1,MLX_BFLOAT16);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_1060_precise_exp",in,out,
        "uint i=thread_position_in_grid.x; bfloat16_t v=src[i]; "
        "bfloat16_t pe=metal::precise::exp(-v); auto fe=metal::fast::exp(v); "
        "dst[i]=(i<4u)?(v/(bfloat16_t(1.0f)+pe)):bfloat16_t(fe);","",true,false);
    mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
    OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,(int[]){8},1,MLX_BFLOAT16));
    OK(mlx_fast_metal_kernel_config_set_grid(cfg,8,1,1));
    OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,8,1,1));
    OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,s));
    RUN(mlx_vector_array_get(&y,outputs,0));
    mlx_fast_metal_kernel_config_free(cfg);mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
    release(x);
}
static void f_custom_bf16_math(const row *r) {
    uint16_t raw[]={0x3F80,0x4000,0xBF80,0x4040}; // 1,2,-1,3
    mlx_array x=mlx_array_new_data(raw,(int[]){4},1,MLX_BFLOAT16);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_1060_bf16_math",in,out,
        "uint i=thread_position_in_grid.x; bfloat16_t v=src[i]; "
        "bfloat16_t m=metal::atan2(v,bfloat16_t(1.0f))+metal::fmod(v,bfloat16_t(2.0f))"
        "+metal::sinh(v)+metal::rint(v); "
        "complex64_t z=complex64_t(float(m),1.0f)*complex64_t(1.0f,-1.0f); "
        "dst[i]=bfloat16_t(z.real);","",true,false);
    mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
    OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,(int[]){4},1,MLX_BFLOAT16));
    OK(mlx_fast_metal_kernel_config_set_grid(cfg,4,1,1));
    OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,4,1,1));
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
// Unqualified fp32 exp and log in a custom kernel over hashed inputs. Stock compiles custom kernels
// through the JIT with mathMode Safe and the SDK's default fp32 functions (Fast), not with its AOT
// -fno-fast-math, so this row pins which stock compile path the custom-kernel binding mirrors.
static void f_custom_kernel_exp(const row *r) {
    note_input(r,r->dt);
    mlx_array x=make_with(r->dt,r->dims,1,r->seeds[0],signed_value);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_check_exp",in,out,
        "uint i=thread_position_in_grid.x; dst[i]=exp(src[i])+log(1.0f+src[i]*src[i]);","",true,false);
    mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
    OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,r->dims,1,MLX_FLOAT32));
    OK(mlx_fast_metal_kernel_config_set_grid(cfg,r->dims[0],1,1));
    OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,64,1,1));
    OK(mlx_fast_metal_kernel_config_set_verbose(cfg,false));
    OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,s));
    RUN(mlx_vector_array_get(&y,outputs,0));
    mlx_fast_metal_kernel_config_free(cfg);mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
    release(x);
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
// mlx nn.gelu (activations.py:167): x * (1 + erf(x / sqrt(2))) / 2.
static mlx_array gelu_op(pool *pp,mlx_array x) {
    pool p={0};
    PY_SCALAR(s2,x,1.4142135623730951f);
    PY_SCALAR(one,x,1.0f);
    PY_SCALAR(two,x,2.0f);
    OP(t1,mlx_divide,x,s2);
    OP(t2,mlx_erf,t1);
    OP(t3,mlx_add,one,t2);
    OP(t4,mlx_multiply,x,t3);
    mlx_array o=mlx_array_new();
    OK(mlx_divide(&o,t4,two,s));
    keep(pp,o);
    drain(&p);
    return o;
}
// mlx nn.gelu_approx (activations.py:187-190): clip + tanh + stop_gradient.
static mlx_array gelu_approx_op(pool *pp,mlx_array x) {
    pool p={0};
    PY_SCALAR(m10,x,-10.0f);
    PY_SCALAR(p10,x,10.0f);
    PY_SCALAR(three,x,3.0f);
    PY_SCALAR(k,x,0.044715f);
    PY_SCALAR(c,x,0.7978845608028654f);
    PY_SCALAR(one,x,1.0f);
    PY_SCALAR(half,x,0.5f);
    OP(t,mlx_clip,x,m10,p10);
    OP(t3,mlx_power,t,three);
    OP(m1,mlx_multiply,k,t3);
    OP(a1,mlx_add,t,m1);
    OP(m2,mlx_multiply,c,a1);
    OP(th,mlx_tanh,m2);
    OP(u,mlx_add,one,th);
    OP(v,mlx_stop_gradient,u);
    OP(hx,mlx_multiply,half,x);
    OP(p1,mlx_multiply,hx,v);
    OP(ht,mlx_multiply,half,t);
    OP(du,mlx_subtract,u,v);
    OP(p2,mlx_multiply,ht,du);
    mlx_array o=mlx_array_new();
    OK(mlx_add(&o,p1,p2,s));
    keep(pp,o);
    drain(&p);
    return o;
}
// mlx nn.gelu_fast_approx (activations.py:210): x * sigmoid(1.702 * x).
static mlx_array gelu_fast_op(pool *pp,mlx_array x) {
    pool p={0};
    PY_SCALAR(k,x,1.702f);
    OP(m,mlx_multiply,k,x);
    OP(sg,mlx_sigmoid,m);
    mlx_array o=mlx_array_new();
    OK(mlx_multiply(&o,x,sg,s));
    keep(pp,o);
    drain(&p);
    return o;
}
CLOSURE(gelu_closure)
    ARG(x,0);
    YIELD(gelu_op(&p,x));
CLOSURE_END
CLOSURE(gelu_approx_closure)
    ARG(x,0);
    YIELD(gelu_approx_op(&p,x));
CLOSURE_END
CLOSURE(gelu_fast_closure)
    ARG(x,0);
    YIELD(gelu_fast_op(&p,x));
CLOSURE_END
// Gemma 3 / Gemma 4 geglu(gate, x): nn.gelu_approx(gate) * x.
CLOSURE(geglu_closure)
    ARG(gate,0); ARG(x,1);
    OP(o,mlx_multiply,gelu_approx_op(&p,gate),x);
    YIELD(o);
CLOSURE_END
// Additional mlx.nn compiled activations (#1351 PR 2).
CLOSURE(relu_closure)
    ARG(x,0);
    PY_SCALAR(zero,x,0.0f);
    OP(o,mlx_maximum,x,zero);
    YIELD(o);
CLOSURE_END
CLOSURE(relu2_closure)
    ARG(x,0);
    PY_SCALAR(zero,x,0.0f);
    OP(r,mlx_maximum,x,zero);
    OP(o,mlx_square,r);
    YIELD(o);
CLOSURE_END
CLOSURE(relu6_closure)
    ARG(x,0);
    PY_SCALAR(zero,x,0.0f);
    PY_SCALAR(six,x,6.0f);
    OP(r,mlx_maximum,x,zero);
    OP(o,mlx_minimum,r,six);
    YIELD(o);
CLOSURE_END
CLOSURE(log_sigmoid_closure)
    ARG(x,0);
    OP(nx,mlx_negative,x);
    OP(o,mlx_negative,softplus(&p,nx));
    YIELD(o);
CLOSURE_END
CLOSURE(softsign_closure)
    ARG(x,0);
    PY_SCALAR(one,x,1.0f);
    OP(ax,mlx_abs,x);
    OP(d,mlx_add,one,ax);
    OP(o,mlx_divide,x,d);
    YIELD(o);
CLOSURE_END
CLOSURE(mish_closure)
    ARG(x,0);
    OP(th,mlx_tanh,softplus(&p,x));
    OP(o,mlx_multiply,x,th);
    YIELD(o);
CLOSURE_END
CLOSURE(hardswish_closure)
    ARG(x,0);
    PY_SCALAR(zero,x,0.0f);
    PY_SCALAR(three,x,3.0f);
    PY_SCALAR(six,x,6.0f);
    OP(s3,mlx_add,x,three);
    OP(mx,mlx_maximum,s3,zero);
    OP(mn,mlx_minimum,mx,six);
    OP(pr,mlx_multiply,x,mn);
    OP(o,mlx_divide,pr,six);
    YIELD(o);
CLOSURE_END
CLOSURE(hard_tanh_closure)
    ARG(x,0);
    PY_SCALAR(m1,x,-1.0f);
    PY_SCALAR(p1,x,1.0f);
    OP(lo,mlx_maximum,x,m1);
    OP(o,mlx_minimum,lo,p1);
    YIELD(o);
CLOSURE_END
CLOSURE(celu1_closure)
    ARG(x,0);
    PY_SCALAR(zero,x,0.0f);
    PY_SCALAR(one,x,1.0f);
    OP(pos,mlx_maximum,x,zero);
    OP(neg,mlx_minimum,x,zero);
    OP(dv,mlx_divide,neg,one);
    OP(ex,mlx_exp,dv);
    OP(sb,mlx_subtract,ex,one);
    OP(sc,mlx_multiply,one,sb);
    OP(o,mlx_add,pos,sc);
    YIELD(o);
CLOSURE_END
// Qwen3.5 GDN gated-RMSNorm: (silu(z.astype(f32)) * y.astype(f32)).astype(T).
CLOSURE(swiglu_f32_closure)
    ARG(z,0); ARG(y,1);
    mlx_dtype dt=mlx_array_dtype(z);
    OP(z32,mlx_astype,z,MLX_FLOAT32);
    OP(y32,mlx_astype,y,MLX_FLOAT32);
    OP(pr,mlx_multiply,silu(&p,z32),y32);
    OP(o,mlx_astype,pr,dt);
    YIELD(o);
CLOSURE_END
// GPT-OSS / MiniMax SwigluOAI(gate, x, alpha, limit) (mlx_lm/models/activations.py:21-27):
//   gate = minimum(gate, limit); x = clip(x, -limit, limit);
//   return (x + 1.0) * (gate * sigmoid(alpha * gate)).
typedef struct { float alpha, limit; } swiglu_oai_cfg;
static int swiglu_oai_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    const swiglu_oai_cfg *cfg=(const swiglu_oai_cfg*)payload;
    pool p={0}; mlx_array outs[2]; size_t count=0;
    ARG(gate,0); ARG(x,1);
    PY_SCALAR(lim,gate,cfg->limit);
    PY_SCALAR(nlim,gate,-cfg->limit);
    PY_SCALAR(one,gate,1.0f);
    PY_SCALAR(alpha,gate,cfg->alpha);
    OP(g,mlx_minimum,gate,lim);
    OP(x_cl,mlx_clip,x,nlim,lim);
    OP(x_p1,mlx_add,x_cl,one);
    OP(ag,mlx_multiply,alpha,g);
    OP(sg,mlx_sigmoid,ag);
    OP(glu,mlx_multiply,g,sg);
    OP(o,mlx_multiply,x_p1,glu);
    YIELD(o);
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_data(outs,count);
    drain(&p);
    return 0;
}
#undef ARG
#undef OP
#undef YIELD
#undef CLOSURE
#undef CLOSURE_END
#undef PY_SCALAR
// Compile fn (shapeless as at its Python site), apply it to args and emit output `which`.
static void run_compiled_payload(const row *r,int (*fn)(mlx_vector_array*,const mlx_vector_array,void*),
                                 void *payload,bool shapeless,const mlx_array *args,int count,int which) {
    mlx_closure eager=mlx_closure_new_func_payload(fn,payload,NULL),compiled={0};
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
static void run_compiled(const row *r,int (*fn)(mlx_vector_array*,const mlx_vector_array,void*),
                         bool shapeless,const mlx_array *args,int count,int which) {
    run_compiled_payload(r,fn,NULL,shapeless,args,count,which);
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
// a: the row (seeds[0]); A_log, dt_bias: (heads) seeds[1], seeds[2]. param: 0 = A_log in r->dt, 1 = A_log in f32.
static void f_compile_gdn_g(const row *r) {
    mlx_array a_log=(r->param==1)?make_with(MLX_FLOAT32,&r->dims[r->rank-1],1,r->seeds[1],signed_value):signed_heads(r,1);
    run_compiled(r,gdn_g,true,(mlx_array[]){a_log,signed_in(r,0),signed_heads(r,2)},3,0);
}
// a, b: the row (seeds[0], seeds[1]); A_log, dt_bias: (heads) seeds[2], seeds[3].
// param: 0/1 = g/beta with A_log in r->dt; 2/3 = g/beta with A_log in f32.
static void f_compile_gdn_g_beta(const row *r) {
    mlx_array a=signed_in(r,0),b=signed_in(r,1);
    mlx_array a_log=(r->param>=2)?make_with(MLX_FLOAT32,&r->dims[r->rank-1],1,r->seeds[2],signed_value):signed_heads(r,2);
    run_compiled(r,gdn_g_beta,true,(mlx_array[]){a_log,a,b,signed_heads(r,3)},4,r->param&1);
}
// gate: seeds[0], x: seeds[1].
static void f_compile_swiglu(const row *r) {
    run_compiled(r,swiglu,true,(mlx_array[]){signed_in(r,0),signed_in(r,1)},2,0);
}
static void f_compile_silu(const row *r) { run_compiled(r,silu_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_softplus(const row *r) {
    run_compiled(r,softplus_closure,true,(mlx_array[]){signed_in(r,0)},1,0);
}
static void f_compile_gelu(const row *r) { run_compiled(r,gelu_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_gelu_approx(const row *r) { run_compiled(r,gelu_approx_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_gelu_fast(const row *r) { run_compiled(r,gelu_fast_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_geglu(const row *r) {
    run_compiled(r,geglu_closure,true,(mlx_array[]){signed_in(r,0),signed_in(r,1)},2,0);
}
static void f_compile_relu(const row *r) { run_compiled(r,relu_closure,true,(mlx_array[]){in_special(r,0)},1,0); }
static void f_compile_relu2(const row *r) { run_compiled(r,relu2_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_relu6(const row *r) { run_compiled(r,relu6_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_log_sigmoid(const row *r) { run_compiled(r,log_sigmoid_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_softsign(const row *r) { run_compiled(r,softsign_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_mish(const row *r) { run_compiled(r,mish_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_hardswish(const row *r) { run_compiled(r,hardswish_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_hard_tanh(const row *r) { run_compiled(r,hard_tanh_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_celu1(const row *r) { run_compiled(r,celu1_closure,true,(mlx_array[]){signed_in(r,0)},1,0); }
static void f_compile_swiglu_f32(const row *r) {
    run_compiled(r,swiglu_f32_closure,true,(mlx_array[]){signed_in(r,0),signed_in(r,1)},2,0);
}
// Mixed-sign values in [-10, 10] so SwigluOAI exercises both clamped and unclamped regions.
static float swiglu_oai_value(size_t i,int seed) { return signed_value(i,seed)*5.0f; }
// param: 0 = default (1.702, 7.0), 1 = custom captured (1.5, 5.0), 2 = broadcast (..., 1) x (..., cols) with (1.702, 7.0).
static void f_compile_swiglu_oai(const row *r) {
    note_input(r,r->dt);
    swiglu_oai_cfg cfg=(r->param==1)?(swiglu_oai_cfg){1.5f,5.0f}:(swiglu_oai_cfg){1.702f,7.0f};
    int gdims[6];
    for(int d=0;d<r->rank;d++) gdims[d]=r->dims[d];
    if(r->param==2 && r->rank>=2) gdims[r->rank-1]=1;
    mlx_array gate=make_with(r->dt,gdims,r->rank,r->seeds[0],swiglu_oai_value);
    mlx_array x=make_with(r->dt,r->dims,r->rank,r->seeds[1],swiglu_oai_value);
    run_compiled_payload(r,swiglu_oai_closure,&cfg,true,(mlx_array[]){gate,x},2,0);
}
// Edge matrix (15x15 = 225): NaN/-NaN/payload NaN, -0.0/+0.0, +/-1, +/-limit, +/-(limit+-0.5), +/-inf.
// param: 0 = default (1.702, 7.0), 1 = custom captured (1.5, 5.0).
static void f_compile_swiglu_oai_edges(const row *r) {
    note_input(r,r->dt);
    swiglu_oai_cfg cfg=(r->param==1)?(swiglu_oai_cfg){1.5f,5.0f}:(swiglu_oai_cfg){1.702f,7.0f};
    const float qnan=order_val_at(6),nnan=order_val_at(7),pnan=order_val_at(8),lim=cfg.limit;
    const float vals[15]={
        -INFINITY,-(lim+0.5f),-lim,-(lim-0.5f),-1.f,-0.f,0.f,1.f,
        lim-0.5f,lim,lim+0.5f,INFINITY,qnan,nnan,pnan
    };
    int n=r->dims[0];
    float *gv=malloc((size_t)n*sizeof(float)),*xv=malloc((size_t)n*sizeof(float));
    for(int i=0;i<n;i++){ gv[i]=vals[(i/15)%15]; xv[i]=vals[i%15]; }
    mlx_array gate=make_float_bits(r->dt,r->dims,1,gv,(size_t)n);
    mlx_array x=make_float_bits(r->dt,r->dims,1,xv,(size_t)n);
    free(gv); free(xv);
    run_compiled_payload(r,swiglu_oai_closure,&cfg,true,(mlx_array[]){gate,x},2,0);
}

// Class C (#1468): compiled closures with lazy/broadcast inputs & same-dtype astype / argpartition.
static int compile_gdn_safe_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    (void)payload;
    mlx_array alog=mlx_array_new(),a=mlx_array_new(),bias=mlx_array_new();
    OK(mlx_vector_array_get(&alog,in,0));
    OK(mlx_vector_array_get(&a,in,1));
    OK(mlx_vector_array_get(&bias,in,2));
    mlx_array alog_f=mlx_array_new(),ea=mlx_array_new(),ab=mlx_array_new(),pr=mlx_array_new();
    mlx_array sg=mlx_array_new(),lb=mlx_array_new_float(-5.0f),sc=mlx_array_new(),res=mlx_array_new();
    OK(mlx_astype(&alog_f,alog,MLX_FLOAT32,s));
    OK(mlx_exp(&ea,alog_f,s));
    OK(mlx_add(&ab,a,bias,s));
    OK(mlx_multiply(&pr,ea,ab,s));
    OK(mlx_sigmoid(&sg,pr,s));
    OK(mlx_multiply(&sc,lb,sg,s));
    OK(mlx_exp(&res,sc,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(res);
    release(res); release(sc); release(lb); release(sg); release(pr); release(ab); release(ea); release(alog_f);
    release(bias); release(a); release(alog);
    return 0;
}
static int compile_centered_rms_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    (void)payload;
    mlx_array x=mlx_array_new(),w=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_vector_array_get(&w,in,1));
    mlx_dtype dt=mlx_array_dtype(x);
    mlx_array xf=mlx_array_new(),sq=mlx_array_new(),v=mlx_array_new(),eps=mlx_array_new_float(1e-6f);
    mlx_array ve=mlx_array_new(),rs=mlx_array_new(),x1=mlx_array_new(),wf=mlx_array_new();
    mlx_array one=mlx_array_new_float(1.0f),w1=mlx_array_new(),x2=mlx_array_new(),res=mlx_array_new();
    OK(mlx_astype(&xf,x,MLX_FLOAT32,s));
    OK(mlx_square(&sq,xf,s));
    OK(mlx_mean_axis(&v,sq,-1,true,s));
    OK(mlx_add(&ve,v,eps,s));
    OK(mlx_rsqrt(&rs,ve,s));
    OK(mlx_multiply(&x1,xf,rs,s));
    OK(mlx_astype(&wf,w,MLX_FLOAT32,s));
    OK(mlx_add(&w1,one,wf,s));
    OK(mlx_multiply(&x2,x1,w1,s));
    OK(mlx_astype(&res,x2,dt,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(res);
    release(res); release(x2); release(w1); release(one); release(wf); release(x1); release(rs);
    release(ve); release(eps); release(v); release(sq); release(xf); release(w); release(x);
    return 0;
}
static int compile_bcast_swiglu_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    (void)payload;
    mlx_array g=mlx_array_new(),u=mlx_array_new();
    OK(mlx_vector_array_get(&g,in,0));
    OK(mlx_vector_array_get(&u,in,1));
    mlx_array gf=mlx_array_new(),uf=mlx_array_new(),sg=mlx_array_new(),gl=mlx_array_new(),res=mlx_array_new();
    OK(mlx_astype(&gf,g,MLX_FLOAT32,s));
    OK(mlx_astype(&uf,u,MLX_FLOAT32,s));
    OK(mlx_sigmoid(&sg,gf,s));
    OK(mlx_multiply(&gl,gf,sg,s));
    OK(mlx_multiply(&res,gl,uf,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(res);
    release(res); release(gl); release(sg); release(uf); release(gf); release(u); release(g);
    return 0;
}
static int compile_expert_argpart_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    (void)payload;
    mlx_array gates=mlx_array_new(),bias=mlx_array_new();
    OK(mlx_vector_array_get(&gates,in,0));
    OK(mlx_vector_array_get(&bias,in,1));
    mlx_array gf=mlx_array_new(),sc=mlx_array_new(),sc2=mlx_array_new(),neg=mlx_array_new(),inds=mlx_array_new();
    OK(mlx_astype(&gf,gates,MLX_FLOAT32,s));
    OK(mlx_sigmoid(&sc,gf,s));
    OK(mlx_add(&sc2,sc,bias,s));
    OK(mlx_negative(&neg,sc2,s));
    OK(mlx_argpartition_axis(&inds,neg,1,-1,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(inds);
    release(inds); release(neg); release(sc2); release(sc); release(gf); release(bias); release(gates);
    return 0;
}
static void f_compile_lazy_1369(const row *r) {
    int p=r->param;
    if(p==0) {
        mlx_array alog=mlx_array_new(),a=signed_in(r,0),bias=mlx_array_new();
        OK(mlx_zeros(&alog,(int[]){r->dims[r->rank-1]},1,MLX_FLOAT32,s));
        OK(mlx_zeros(&bias,(int[]){r->dims[r->rank-1]},1,MLX_FLOAT32,s));
        run_compiled(r,compile_gdn_safe_closure,true,(mlx_array[]){alog,a,bias},3,0);
    } else if(p==1) {
        mlx_array x=signed_in(r,0),w=mlx_array_new();
        OK(mlx_zeros(&w,(int[]){r->dims[r->rank-1]},1,MLX_FLOAT32,s));
        run_compiled(r,compile_centered_rms_closure,false,(mlx_array[]){x,w},2,0);
    } else if(p==2) {
        mlx_array g=signed_in(r,0),one=mlx_array_new_float(1.0f),u=mlx_array_new();
        OK(mlx_broadcast_to(&u,one,r->dims,r->rank,s));
        release(one);
        run_compiled(r,compile_bcast_swiglu_closure,false,(mlx_array[]){g,u},2,0);
    } else {
        mlx_array gates=signed_in(r,0),bias=mlx_array_new();
        OK(mlx_zeros(&bias,(int[]){r->dims[r->rank-1]},1,MLX_FLOAT32,s));
        run_compiled(r,compile_expert_argpart_closure,false,(mlx_array[]){gates,bias},2,0);
    }
}

// Class D2 (#1468): complex64 binary ops + unary negative (GPU).
static void f_complex64_ops_1369(const row *r) {
    int p=r->param;
    if(p==0) {
        // Mixed float32 + complex64 (audio codec istft pattern: 1x6x641).
        const int dims[3]={1,6,641};
        size_t n=1*6*641;
        float *rv=malloc(n*sizeof(float)),*cv=malloc(2*n*sizeof(float));
        for(size_t i=0;i<n;i++){
            rv[i]=signed_value(i,7);
            cv[2*i]=signed_value(i,11);
            cv[2*i+1]=signed_value(i,13);
        }
        mlx_array a=mlx_array_new_data(rv,dims,3,MLX_FLOAT32);
        mlx_array b=mlx_array_new_data(cv,dims,3,MLX_COMPLEX64);
        free(rv); free(cv);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
        return;
    }
    if(p==1) {
        // Complex64 broadcast (4x1 + 1x8 -> 4x8, General layout).
        static const float av[8]={1.5f,-2.0f,0.25f,3.0f,-1.0f,0.5f,2.25f,-0.75f};
        static const float bv[16]={-0.5f,1.0f,2.0f,-1.5f,0.75f,0.25f,-3.0f,4.0f,1.25f,-2.5f,0.0f,1.0f,-1.0f,0.0f,3.5f,-0.25f};
        mlx_array a=mlx_array_new_data(av,(int[]){4,1},2,MLX_COMPLEX64);
        mlx_array b=mlx_array_new_data(bv,(int[]){1,8},2,MLX_COMPLEX64);
        RUN(mlx_add(&y,a,b,s));
        release(b); release(a);
        return;
    }
    static const float av[12]={1.5f,-2.0f, 0.5f,1.25f, -3.0f,0.0f, 2.0f,2.0f, 0.0f,-1.0f, -0.5f,-0.5f};
    static const float bv[12]={-0.5f,1.0f, 0.5f,1.25f,  1.0f,-2.0f, 1.0f,0.5f, 0.0f,-1.0f, 2.0f,1.0f};
    mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
    mlx_array b=mlx_array_new_data(bv,(int[]){2,3},2,MLX_COMPLEX64);
    switch(p) {
        case 2: RUN(mlx_subtract(&y,a,b,s)); break;
        case 3: RUN(mlx_divide(&y,a,b,s)); break;
        case 4: RUN(mlx_maximum(&y,a,b,s)); break;
        case 5: RUN(mlx_minimum(&y,a,b,s)); break;
        case 6: RUN(mlx_logaddexp(&y,a,b,s)); break;
        case 7: RUN(mlx_power(&y,a,b,s)); break;
        case 8: RUN(mlx_equal(&y,a,b,s)); break;
        case 9: RUN(mlx_not_equal(&y,a,b,s)); break;
        case 10: RUN(mlx_less(&y,a,b,s)); break;
        case 11: RUN(mlx_less_equal(&y,a,b,s)); break;
        case 12: RUN(mlx_greater(&y,a,b,s)); break;
        case 13: RUN(mlx_greater_equal(&y,a,b,s)); break;
        case 14: RUN(mlx_array_equal(&y,a,a,true,s)); break;
        default: RUN(mlx_negative(&y,a,s)); break;
    }
    release(b); release(a);
}

typedef struct { mlx_array *w; int calls; } trace_cap_ctx;
static int trace_cap_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    trace_cap_ctx *c=(trace_cap_ctx*)payload;
    c->calls++;
    mlx_array x=mlx_array_new(),sum=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_add(&sum,x,*c->w,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(sum);
    release(sum); release(x);
    return 0;
}
typedef struct { const int *dims; int rank; mlx_dtype dt; int calls; } trace_rand_ctx;
static int trace_rand_closure(mlx_vector_array *out,const mlx_vector_array in,void *payload) {
    trace_rand_ctx *c=(trace_rand_ctx*)payload;
    c->calls++;
    mlx_array x=mlx_array_new(),lo=mlx_array_new_float(0.0f),hi=mlx_array_new_float(1.0f);
    mlx_array empty_key=mlx_array_new(),u=mlx_array_new(),sum=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_random_uniform(&u,lo,hi,c->dims,c->rank,c->dt,empty_key,s));
    OK(mlx_add(&sum,x,u,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(sum);
    release(sum); release(u); release(empty_key); release(hi); release(lo); release(x);
    return 0;
}
static void f_compile_trace_once(const row *r) {
    mlx_array x=in(r,0);
    if(r->param==0){
        float w10v[4]={10.0f,10.0f,10.0f,10.0f},w20v[4]={20.0f,20.0f,20.0f,20.0f};
        mlx_array w10=mlx_array_new_data(w10v,(int[]){4},1,MLX_FLOAT32);
        mlx_array w20=mlx_array_new_data(w20v,(int[]){4},1,MLX_FLOAT32);
        trace_cap_ctx ctx={&w10,0};
        mlx_closure eager=mlx_closure_new_func_payload(trace_cap_closure,&ctx,NULL),compiled={0};
        OK(mlx_compile(&compiled,eager,false));
        OK(mlx_closure_free(eager));
        mlx_vector_array ins=mlx_vector_array_new_value(x),o1=mlx_vector_array_new(),o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,compiled,ins));
        ctx.w=&w20;
        OK(mlx_closure_apply(&o2,compiled,ins));
        assert(ctx.calls==1);
        RUN(mlx_vector_array_get(&y,o2,0));
        OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1)); OK(mlx_vector_array_free(ins));
        OK(mlx_closure_free(compiled));
        release(w20); release(w10);
    }else if(r->param==1){
        trace_rand_ctx ctx={r->dims,r->rank,r->dt,0};
        mlx_closure eager=mlx_closure_new_func_payload(trace_rand_closure,&ctx,NULL),compiled={0};
        OK(mlx_compile(&compiled,eager,false));
        OK(mlx_closure_free(eager));
        mlx_vector_array ins=mlx_vector_array_new_value(x),o1=mlx_vector_array_new(),o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&o1,compiled,ins));
        OK(mlx_closure_apply(&o2,compiled,ins));
        mlx_array a1=mlx_array_new(),a2=mlx_array_new(),eq=mlx_array_new();
        OK(mlx_vector_array_get(&a1,o1,0));
        OK(mlx_vector_array_get(&a2,o2,0));
        OK(mlx_array_equal(&eq,a1,a2,false,s));
        OK(mlx_array_eval(eq));
        int32_t res[2]={ctx.calls,(int32_t)(mlx_array_data_bool(eq)[0]?1:0)};
        emit_ints(r->id,res,2);
        release(eq); release(a2); release(a1);
        OK(mlx_vector_array_free(o2)); OK(mlx_vector_array_free(o1)); OK(mlx_vector_array_free(ins));
        OK(mlx_closure_free(compiled));
    }else{
        float x1v[4]={1.0f,2.0f,3.0f,4.0f},w10v[4]={10.0f,10.0f,10.0f,10.0f},w20v[4]={20.0f,20.0f,20.0f,20.0f};
        mlx_array x1=mlx_array_new_data(x1v,(int[]){4},1,MLX_FLOAT32);
        mlx_array w10=mlx_array_new_data(w10v,(int[]){4},1,MLX_FLOAT32);
        mlx_array w20=mlx_array_new_data(w20v,(int[]){4},1,MLX_FLOAT32);
        mlx_vector_array ins=mlx_vector_array_new_value(x1);
        OK(mlx_disable_compile());
        trace_cap_ctx c1={&w10,0};
        mlx_closure e1=mlx_closure_new_func_payload(trace_cap_closure,&c1,NULL),comp1={0};
        OK(mlx_compile(&comp1,e1,false)); OK(mlx_closure_free(e1));
        mlx_vector_array d1=mlx_vector_array_new(),d2=mlx_vector_array_new();
        OK(mlx_closure_apply(&d1,comp1,ins));
        c1.w=&w20;
        OK(mlx_closure_apply(&d2,comp1,ins));
        mlx_array a_dis=mlx_array_new();
        OK(mlx_vector_array_get(&a_dis,d2,0));
        OK(mlx_array_eval(a_dis));
        int32_t dis_v=(int32_t)mlx_array_data_float32(a_dis)[0];
        OK(mlx_enable_compile());
        trace_cap_ctx c2={&w10,0};
        mlx_closure e2=mlx_closure_new_func_payload(trace_cap_closure,&c2,NULL),comp2={0};
        OK(mlx_compile(&comp2,e2,false)); OK(mlx_closure_free(e2));
        mlx_vector_array e_o1=mlx_vector_array_new(),e_o2=mlx_vector_array_new();
        OK(mlx_closure_apply(&e_o1,comp2,ins));
        c2.w=&w20;
        OK(mlx_closure_apply(&e_o2,comp2,ins));
        mlx_array a_en=mlx_array_new();
        OK(mlx_vector_array_get(&a_en,e_o2,0));
        OK(mlx_array_eval(a_en));
        int32_t en_v=(int32_t)mlx_array_data_float32(a_en)[0];
        int32_t res[4]={c1.calls,dis_v,c2.calls,en_v};
        emit_ints(r->id,res,4);
        release(a_en); release(a_dis);
        OK(mlx_vector_array_free(e_o2)); OK(mlx_vector_array_free(e_o1)); OK(mlx_closure_free(comp2));
        OK(mlx_vector_array_free(d2)); OK(mlx_vector_array_free(d1)); OK(mlx_closure_free(comp1));
        OK(mlx_vector_array_free(ins));
        release(w20); release(w10); release(x1);
    }
    release(x);
}

// mlx_moveaxis: param 0 moves axis 0 to 2, param 1 moves -1 to 0, param 2 names one axis twice.
static void f_moveaxis(const row *r) {
    static const int from[]={0,-1,1},to[]={2,0,-2};
    mlx_array x=in(r,0);
    RUN(mlx_moveaxis(&y,x,from[r->param],to[r->param],s));
    release(x);
}

// Loading: each row writes a fixture file with the same bytes on both providers, loads it and
// removes it. Element bytes are hashed (non-periodic); float elements keep a normal exponent
// (no NaN, infinity or denormal) so no copy can change their bits, and bool elements are 0 or 1.
static uint64_t mix64(uint64_t x) {
    x+=0x9e3779b97f4a7c15ull;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull;
    return x^(x>>31);
}
static void fill_elements(unsigned char *out,size_t count,mlx_dtype dt,int item,uint64_t salt) {
    for(size_t i=0;i<count;i++){
        uint64_t h=mix64(salt*0x100000001b3ull+i);
        unsigned char *e=out+i*item;
        for(int b=0;b<item;b++) e[b]=(unsigned char)(h>>(8*b));
        if(dt==MLX_FLOAT32||dt==MLX_FLOAT16||dt==MLX_BFLOAT16) e[item-1]=(unsigned char)((e[item-1]&0x9f)|0x20);
        else if(dt==MLX_BOOL) e[0]&=1;
    }
}
static size_t elem_count(const int *dims,int rank) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    return n;
}
static void temp_path(char *path,size_t size,const char *ext) {
    static int marker;
    int n=snprintf(path,size,"/tmp/qs_abi_load_%p%s",(void *)&marker,ext);
    assert(n>0 && (size_t)n<size);
}
static void write_file(const char *path,const unsigned char *bytes,size_t n) {
    FILE *f=fopen(path,"wb");
    if(!f || fwrite(bytes,1,n,f)!=n || fclose(f)!=0) { fprintf(stderr,"cannot write %s\n",path); exit(2); }
}

// One tensor per dtype stock loads (F8_E4M3 and F8_E8M0 load as uint8), and an empty one.
typedef struct { const char *name,*tag; mlx_dtype dt; int item,rank,dims[3]; } st_tensor;
static const st_tensor st_tensors[]={
    {"t_f32","F32",MLX_FLOAT32,4,2,{3,5}}, {"t_f16","F16",MLX_FLOAT16,2,1,{7}},
    {"t_bf16","BF16",MLX_BFLOAT16,2,3,{2,3,4}}, {"t_i64","I64",MLX_INT64,8,1,{5}},
    {"t_i32","I32",MLX_INT32,4,2,{4,3}}, {"t_i16","I16",MLX_INT16,2,1,{9}},
    {"t_i8","I8",MLX_INT8,1,2,{3,3}}, {"t_u64","U64",MLX_UINT64,8,2,{2,2}},
    {"t_u32","U32",MLX_UINT32,4,1,{6}}, {"t_u16","U16",MLX_UINT16,2,0,{0}},
    {"t_u8","U8",MLX_UINT8,1,1,{17}}, {"t_bool","BOOL",MLX_BOOL,1,1,{11}},
    {"t_f8e4m3","F8_E4M3",MLX_UINT8,1,2,{2,8}}, {"t_f8e8m0","F8_E8M0",MLX_UINT8,1,1,{5}},
    {"t_empty","F32",MLX_FLOAT32,4,2,{0,3}},
};
#define ST_COUNT (sizeof st_tensors/sizeof st_tensors[0])
static void load_fixture(mlx_map_string_to_array *arrays,mlx_map_string_to_string *meta) {
    char header[2048],path[96];
    size_t h=0,offset=0;
    h+=snprintf(header,sizeof header,"{\"__metadata__\":{\"format\":\"mlx\",\"note\":\"a \\\"quoted\\\" value\",\"empty\":\"\"}");
    for(size_t k=0;k<ST_COUNT;k++){
        const st_tensor *t=&st_tensors[k];
        size_t nb=elem_count(t->dims,t->rank)*t->item;
        h+=snprintf(header+h,sizeof header-h,",\"%s\":{\"dtype\":\"%s\",\"shape\":[",t->name,t->tag);
        for(int i=0;i<t->rank;i++) h+=snprintf(header+h,sizeof header-h,"%s%d",i?",":"",t->dims[i]);
        h+=snprintf(header+h,sizeof header-h,"],\"data_offsets\":[%zu,%zu]}",offset,offset+nb);
        offset+=nb;
    }
    h+=snprintf(header+h,sizeof header-h,"}");
    while(h%8) header[h++]=' ';
    assert(h<sizeof header);
    unsigned char *file=malloc(8+h+offset);
    for(int b=0;b<8;b++) file[b]=(unsigned char)((uint64_t)h>>(8*b));
    memcpy(file+8,header,h);
    offset=0;
    for(size_t k=0;k<ST_COUNT;k++){
        const st_tensor *t=&st_tensors[k];
        size_t n=elem_count(t->dims,t->rank);
        fill_elements(file+8+h+offset,n,t->dt,t->item,k+1);
        offset+=n*t->item;
    }
    temp_path(path,sizeof path,".safetensors");
    write_file(path,file,8+h+offset);
    free(file);
    OK(mlx_load_safetensors(arrays,meta,path,load_s));
    // Stock reads lazily through its open descriptor, so the name can go now.
    OK(remove(path));
}
// One tensor of the fixture (param = index in st_tensors), into maps that already exist.
static void f_load_safetensors(const row *r) {
    mlx_map_string_to_array arrays=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    load_fixture(&arrays,&meta);
    RUN(mlx_map_string_to_array_get(&y,arrays,st_tensors[r->param].name));
    OK(mlx_map_string_to_array_free(arrays));
    OK(mlx_map_string_to_string_free(meta));
}
typedef struct { const char *key,*value; int dt,rank,dims[3]; } map_entry;
static int entry_order(const void *a,const void *b) {
    return strcmp(((const map_entry *)a)->key,((const map_entry *)b)->key);
}
static int put_text(int32_t *out,int n,const char *text) {
    out[n++]=(int32_t)strlen(text);
    while(*text) out[n++]=(unsigned char)*text++;
    return n;
}
// Both maps walked with their iterators into empty handles, encoded in key order (stock iterates
// in hash order): counts and end codes, then each tensor's key, dtype and shape and each
// metadata key and value.
static void f_load_safetensors_maps(const row *r) {
    mlx_map_string_to_array arrays={0};
    mlx_map_string_to_string meta={0};
    load_fixture(&arrays,&meta);
    map_entry entries[32],metas[8];
    int n_arrays=0,n_meta=0,rc,again;
    const char *key=NULL,*value=NULL;
    mlx_array v=mlx_array_new();
    mlx_map_string_to_array_iterator ai=mlx_map_string_to_array_iterator_new(arrays);
    while((rc=mlx_map_string_to_array_iterator_next(&key,&v,ai))==0){
        assert(n_arrays<32);
        map_entry *e=&entries[n_arrays++];
        e->key=key; e->dt=mlx_array_dtype(v); e->rank=(int)mlx_array_ndim(v);
        for(int i=0;i<e->rank && i<3;i++) e->dims[i]=mlx_array_dim(v,i);
    }
    again=mlx_map_string_to_array_iterator_next(&key,&v,ai);
    OK(mlx_map_string_to_array_iterator_free(ai));
    int32_t out[1024];
    int n=0;
    out[n++]=n_arrays; out[n++]=rc; out[n++]=again;
    qsort(entries,n_arrays,sizeof entries[0],entry_order);
    for(int k=0;k<n_arrays;k++){
        n=put_text(out,n,entries[k].key);
        out[n++]=entries[k].dt; out[n++]=entries[k].rank;
        for(int i=0;i<entries[k].rank && i<3;i++) out[n++]=entries[k].dims[i];
    }
    mlx_map_string_to_string_iterator si=mlx_map_string_to_string_iterator_new(meta);
    while((rc=mlx_map_string_to_string_iterator_next(&key,&value,si))==0){
        assert(n_meta<8);
        metas[n_meta].key=key; metas[n_meta++].value=value;
    }
    again=mlx_map_string_to_string_iterator_next(&key,&value,si);
    OK(mlx_map_string_to_string_iterator_free(si));
    out[n++]=n_meta; out[n++]=rc; out[n++]=again;
    qsort(metas,n_meta,sizeof metas[0],entry_order);
    for(int k=0;k<n_meta;k++){ n=put_text(out,n,metas[k].key); n=put_text(out,n,metas[k].value); }
    assert(n<=1024);
    emit_ints(r->id,out,n);
    release(v);
    OK(mlx_map_string_to_array_free(arrays));
    OK(mlx_map_string_to_string_free(meta));
}

// .npy files (param = index in npy_cases): every descr stock reads (incl. big-endian and the
// bfloat16 'V2'), fortran_order, a scalar, a version 2 header and stock's two-character skip,
// which reads the shape "(2,3)" as (2,).
typedef struct { const char *descr; mlx_dtype dt; int item; const char *shape; int count,version,fortran; } npy_case;
static const npy_case npy_cases[]={
    {"<f4",MLX_FLOAT32,4,"(3, 4)",12,1,0}, {"<f2",MLX_FLOAT16,2,"(5,)",5,1,0},
    {"<V2",MLX_BFLOAT16,2,"(2, 3)",6,1,0}, {"<i8",MLX_INT64,8,"(4,)",4,1,0},
    {"<i4",MLX_INT32,4,"(2, 2, 2)",8,1,0}, {"<i2",MLX_INT16,2,"(3,)",3,1,0},
    {"|i1",MLX_INT8,1,"(7,)",7,1,0}, {"<u8",MLX_UINT64,8,"(3,)",3,1,0},
    {"<u4",MLX_UINT32,4,"(5,)",5,1,0}, {"<u2",MLX_UINT16,2,"(2, 3)",6,1,0},
    {"|u1",MLX_UINT8,1,"(9,)",9,1,0}, {"|b1",MLX_BOOL,1,"(6,)",6,1,0},
    {">f4",MLX_FLOAT32,4,"(2, 3)",6,1,0}, {">i2",MLX_INT16,2,"(4,)",4,1,0},
    {">V2",MLX_BFLOAT16,2,"(3,)",3,1,0}, {"<f4",MLX_FLOAT32,4,"(3, 4)",12,1,1},
    {"<i4",MLX_INT32,4,"()",1,1,0}, {"<f4",MLX_FLOAT32,4,"(2, 5)",10,2,0},
    {"<u2",MLX_UINT16,2,"(2,3)",6,1,0},
};
static void f_load_npy(const row *r) {
    const npy_case *c=&npy_cases[r->param];
    char header[256],path[96];
    int h=snprintf(header,sizeof header,"{'descr': '%s', 'fortran_order': %s, 'shape': %s, }",
                   c->descr,c->fortran?"True":"False",c->shape);
    size_t prefix=c->version==1?10:12;
    while((prefix+h+1)%64) header[h++]=' ';
    header[h++]='\n';
    size_t nb=(size_t)c->count*c->item;
    unsigned char *file=malloc(prefix+h+nb);
    memcpy(file,"\x93NUMPY",6);
    file[6]=(unsigned char)c->version; file[7]=0;
    for(size_t b=0;b<prefix-8;b++) file[8+b]=(unsigned char)(h>>(8*b));
    memcpy(file+prefix,header,h);
    unsigned char *data=file+prefix+h;
    fill_elements(data,c->count,c->dt,c->item,100+r->param);
    if(c->descr[0]=='>')
        for(int i=0;i<c->count;i++)
            for(int b=0;b<c->item/2;b++){
                unsigned char t=data[i*c->item+b];
                data[i*c->item+b]=data[i*c->item+c->item-1-b];
                data[i*c->item+c->item-1-b]=t;
            }
    temp_path(path,sizeof path,".npy");
    write_file(path,file,prefix+h+nb);
    free(file);
    RUN(mlx_load(&y,path,load_s));
    OK(remove(path));
}

#include "values.h"

// Several outputs of one dtype and shape as one record with a leading axis of n.
static void emit_stack(const char *name,mlx_array *outs,int n) {
    size_t bytes=0;
    const unsigned char *raw[16];
    mlx_array dense[16];
    assert(n<=16);
    for(int k=0;k<n;k++) {
        dense[k]=mlx_array_new();
        OK(mlx_contiguous(&dense[k],outs[k],false,s));
        OK(mlx_array_eval(dense[k]));
        assert(mlx_array_dtype(outs[k])==mlx_array_dtype(outs[0]) && mlx_array_nbytes(outs[k])==mlx_array_nbytes(outs[0]));
        bytes+=mlx_array_nbytes(dense[k]);
        switch(mlx_array_dtype(dense[k])) {
            case MLX_FLOAT32: raw[k]=(const unsigned char*)mlx_array_data_float32(dense[k]); break;
            case MLX_FLOAT16: raw[k]=(const unsigned char*)mlx_array_data_float16(dense[k]); break;
            case MLX_BFLOAT16: raw[k]=(const unsigned char*)mlx_array_data_bfloat16(dense[k]); break;
            case MLX_INT32: raw[k]=(const unsigned char*)mlx_array_data_int32(dense[k]); break;
            case MLX_UINT32: raw[k]=(const unsigned char*)mlx_array_data_uint32(dense[k]); break;
            case MLX_INT16: raw[k]=(const unsigned char*)mlx_array_data_int16(dense[k]); break;
            case MLX_UINT16: raw[k]=(const unsigned char*)mlx_array_data_uint16(dense[k]); break;
            case MLX_INT8: raw[k]=(const unsigned char*)mlx_array_data_int8(dense[k]); break;
            case MLX_UINT8: raw[k]=(const unsigned char*)mlx_array_data_uint8(dense[k]); break;
            case MLX_INT64: raw[k]=(const unsigned char*)mlx_array_data_int64(dense[k]); break;
            case MLX_UINT64: raw[k]=(const unsigned char*)mlx_array_data_uint64(dense[k]); break;
            case MLX_BOOL: raw[k]=(const unsigned char*)mlx_array_data_bool(dense[k]); break;
            default: exit(3);
        }
        if(!raw[k]) exit(4);
    }
    printf("%s %d,%d",name,mlx_array_dtype(outs[0]),n);
    for(int i=0;i<(int)mlx_array_ndim(outs[0]);i++) printf(",%d",mlx_array_dim(outs[0],i));
    printf(" %zu\n",bytes);
    for(int k=0;k<n;k++) { fwrite(raw[k],1,mlx_array_nbytes(dense[k]),stdout); release(dense[k]); }
}
// Stock's layout classes of an input (0 is x itself): 1 transposed, 2 broadcast along a new axis 0,
// 3 reversed on every axis, 4 every second element of the last axis, 5 empty, 6 without the first
// row, 7 transposed without the first column, 8 without the last column, 9 last axis broadcast.
static mlx_array layout_view(const row *r,mlx_array x,int view) {
    mlx_array v=mlx_array_new(),t=mlx_array_new();
    int n=r->rank,lo[8]={0},hi[8],step[8];
    for(int i=0;i<n;i++) { hi[i]=r->dims[i]; step[i]=1; }
    switch(view) {
        case 1: OK(mlx_transpose(&v,x,s)); break;
        case 2: { int d[8]={3}; for(int i=0;i<n;i++) d[i+1]=r->dims[i]; OK(mlx_broadcast_to(&v,x,d,(size_t)n+1,s)); break; }
        case 3: for(int i=0;i<n;i++) { lo[i]=r->dims[i]-1; hi[i]=-r->dims[i]-1; step[i]=-1; } break;
        case 4: step[n-1]=2; break;
        case 5: hi[0]=0; break;
        case 6: lo[0]=1; break;
        case 7: OK(mlx_transpose(&t,x,s));
                for(int i=0;i<n;i++) hi[i]=r->dims[n-1-i];
                lo[n-1]=1;
                OK(mlx_slice(&v,t,lo,(size_t)n,hi,(size_t)n,step,(size_t)n,s)); break;
        case 8: hi[n-1]--; break;
        case 9: hi[n-1]=1; OK(mlx_slice(&t,x,lo,(size_t)n,hi,(size_t)n,step,(size_t)n,s));
                OK(mlx_broadcast_to(&v,t,r->dims,(size_t)n,s)); break;
        default: exit(3);
    }
    if((view>=3 && view<=6) || view==8) OK(mlx_slice(&v,x,lo,(size_t)n,hi,(size_t)n,step,(size_t)n,s));
    release(t);
    return v;
}
static int scan_call(mlx_array *out,int op,mlx_array x,int axis,int flags,mlx_optional_dtype dt) {
    bool rev=flags&1,incl=!(flags&2),flat=axis==9;
    switch(op) {
        case 0: return flat?mlx_cumsum(out,x,rev,incl,dt,s):mlx_cumsum_axis(out,x,axis,rev,incl,dt,s);
        case 1: return flat?mlx_cumprod(out,x,rev,incl,dt,s):mlx_cumprod_axis(out,x,axis,rev,incl,dt,s);
        case 2: return flat?mlx_cummax(out,x,rev,incl,s):mlx_cummax_axis(out,x,axis,rev,incl,s);
        case 3: return flat?mlx_cummin(out,x,rev,incl,s):mlx_cummin_axis(out,x,axis,rev,incl,s);
        default: return flat?mlx_logcumsumexp(out,x,rev,incl,s):mlx_logcumsumexp_axis(out,x,axis,rev,incl,s);
    }
}
// param = strides*10000 + view*1000 + axis*100 + how*10 + op. axis 9 is the flat call. how 0..3 is
// reverse + 2*exclusive, 4 stacks all four, 5 stacks them with dtype float32, 6 with bool.
static void f_scan(const row *r) {
    int op=r->param%10,how=r->param/10%10,axis=r->param/100%10,view=r->param/1000%10;
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=op==1&&fl?(note_input(r,r->dt),make_near_one(r)):fl?make_hashed(r):in_hashed(r,0),v=view?layout_view(r,x,view):x;
    mlx_optional_dtype dt={0};
    if(how>=5) dt=(mlx_optional_dtype){.value=how==5?MLX_FLOAT32:MLX_BOOL,.has_value=true};
    if(r->param>=10000) {
        if(scan_call(&y,op,v,axis,0,dt)) refuse(r->id,"scan"); else emit_strides(r->id,y);
    } else if(how<4) {
        if(scan_call(&y,op,v,axis,how,dt)) refuse(r->id,"scan");
        else if(view==5) emit_meta(r->id,y);
        else emit(r->id,y);
    } else {
        mlx_array o[4];
        int bad=0;
        for(int k=0;k<4;k++) { o[k]=mlx_array_new(); bad|=scan_call(&o[k],op,v,axis,k,dt); }
        if(bad) refuse(r->id,"scan"); else emit_stack(r->id,o,4);
        for(int k=0;k<4;k++) release(o[k]);
    }
    if(view) release(v);
    release(x);
}
// NaN, infinities and signed zeros in every position class of a contiguous and a strided scan.
static void f_scan_special(const row *r) {
    mlx_array x=in_special(r,0),v=mlx_array_new(),o[8];
    OK(mlx_reshape(&v,x,(int[]){r->dims[0]/3,3},2,s));
    for(int k=0;k<8;k++) { o[k]=mlx_array_new(); OK(scan_call(&o[k],r->param,v,k/4,k%4,(mlx_optional_dtype){0})); }
    emit_stack(r->id,o,8);
    for(int k=0;k<8;k++) release(o[k]);
    release(v);
    release(x);
}
static void f_scan_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new(),sc=mlx_array_new_float(2.5f);
    int32_t refused[20];
    mlx_set_error_handler(ignore_error,NULL,NULL);
    for(int op=0;op<5;op++) {
        refused[op*4]=scan_call(&out,op,x,3,0,(mlx_optional_dtype){0})!=0;
        refused[op*4+1]=scan_call(&out,op,x,-4,0,(mlx_optional_dtype){0})!=0;
        refused[op*4+2]=scan_call(&out,op,sc,0,0,(mlx_optional_dtype){0})!=0;
        refused[op*4+3]=scan_call(&out,op,sc,9,0,(mlx_optional_dtype){0})!=0; // flattens to one element
    }
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,20);
    release(sc); release(out); release(x);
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

// Hadamard transform over the last axis, m*2^k long. param 0 default scale, 1 scale 0.5, 2 scale 1,
// 3 transposed input, 4 the last axis sliced from a wider array, 5 a scalar, 6 a scalar with scale 1.
static void f_hadamard(const row *r) {
    mlx_array x=signed_in(r,0),v=mlx_array_new();
    mlx_optional_float sc={0};
    if(r->param==1) sc=(mlx_optional_float){.value=.5f,.has_value=true};
    if(r->param==2 || r->param==6) sc=(mlx_optional_float){.value=1.f,.has_value=true};
    if(r->param==3) OK(mlx_transpose(&v,x,s));
    else if(r->param==4) OK(mlx_slice(&v,x,(int[]){0,0},2,(int[]){r->dims[0],r->dims[1]/2},2,(int[]){1,1},2,s));
    else if(r->param>=5) OK(mlx_reshape(&v,x,NULL,0,s));
    RUN(mlx_hadamard_transform(&y,r->param>=3?v:x,sc,s));
    release(v); release(x);
}
// param = 10*inverse + k: k 0 rolls the last axis, 1 axes {0,-1}, 2 no axes, 3 {-1,-1}.
static void f_fftshift(const row *r) {
    static const int ax[4][2]={{-1,0},{0,-1},{0,0},{-1,-1}};
    static const size_t nax[4]={1,2,0,2};
    int k=r->param%10;
    mlx_array x=in(r,0);
    if(r->param>=10) RUN(mlx_fft_ifftshift(&y,x,ax[k],nax[k],s));
    else RUN(mlx_fft_fftshift(&y,x,ax[k],nax[k],s));
    release(x);
}
// The output is the row: dims[0] elements of fftfreq (param 0) or rfftfreq (1: n even, 2: n odd).
static void f_fftfreq(const row *r) {
    int n=r->dims[0];
    if(r->param==0) RUN(mlx_fft_fftfreq(&y,n,0.3,s));
    else RUN(mlx_fft_rfftfreq(&y,2*(n-1)+(r->param==2),0.3,s));
}
static void f_fft_hadamard_refusals(const row *r) {
    mlx_array x=in(r,0),out=mlx_array_new(),e=mlx_array_new(),odd=mlx_array_new();
    int32_t refused[8];
    OK(mlx_ones(&e,(int[]){0,4},2,r->dt,s));
    OK(mlx_ones(&odd,(int[]){4,0},2,r->dt,s));
    mlx_set_error_handler(ignore_error,NULL,NULL);
    refused[0]=mlx_hadamard_transform(&out,e,(mlx_optional_float){0},s)!=0;
    refused[1]=mlx_hadamard_transform(&out,odd,(mlx_optional_float){0},s)!=0;
    refused[2]=mlx_fft_fftfreq(&out,0,1.,s)!=0;
    refused[3]=mlx_fft_fftfreq(&out,4,0.,s)!=0;
    refused[4]=mlx_fft_rfftfreq(&out,-1,1.,s)!=0;
    refused[5]=mlx_fft_rfftfreq(&out,4,0.,s)!=0;
    refused[6]=mlx_fft_fftshift(&out,x,(int[]){2},1,s)!=0;
    refused[7]=mlx_fft_ifftshift(&out,x,(int[]){-3},1,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,8);
    release(x); release(out); release(e); release(odd);
}
// FFT GPU parity (#1369): Stockham, Rader, fused Bluestein (+ twiddle table), four-step pow2,
// multi-upload Bluestein, strided load, 2D/3D ND, norms, pad/truncate, and error refusals.
static mlx_array make_fft_input(const row *r) {
    note_input(r,r->dt);
    size_t elems=1;
    for(int i=0;i<r->rank;i++) elems*=(size_t)r->dims[i];
    if(r->dt==MLX_COMPLEX64) {
        float *buf=(float*)malloc((elems*2+2)*sizeof(float));
        for(size_t i=0;i<elems*2;i++) {
            uint32_t h=(uint32_t)(i*2654435761u+17u);
            buf[i]=((float)(int32_t)(h%2001)-1000.0f)*0.001f;
        }
        mlx_array a=mlx_array_new_data(buf,r->dims,r->rank,MLX_COMPLEX64);
        free(buf);
        return a;
    }
    if(r->dt==MLX_INT32) {
        int32_t *buf=(int32_t*)malloc((elems+1)*sizeof(int32_t));
        for(size_t i=0;i<elems;i++) buf[i]=(int32_t)((i*13+5)%29)-14;
        mlx_array a=mlx_array_new_data(buf,r->dims,r->rank,MLX_INT32);
        free(buf);
        return a;
    }
    float *buf=(float*)malloc((elems+1)*sizeof(float));
    for(size_t i=0;i<elems;i++) {
        uint32_t h=(uint32_t)(i*2654435761u+31u);
        buf[i]=((float)(int32_t)(h%2001)-1000.0f)*0.001f;
    }
    mlx_array a=mlx_array_new_data(buf,r->dims,r->rank,MLX_FLOAT32);
    free(buf);
    return a;
}
static void f_fft_1369(const row *r) {
    int p=r->param;
    mlx_array x=make_fft_input(r);
    if(p==26) {
        mlx_array out=mlx_array_new(), sc=mlx_array_new_data((float[]){1.0f},NULL,0,MLX_FLOAT32);
        int32_t refused[8];
        mlx_set_error_handler(ignore_error,NULL,NULL);
        refused[0]=mlx_fft_fftn(&out,sc,(int[]){1},1,(int[]){0},1,MLX_FFT_NORM_BACKWARD,s)!=0;
        refused[1]=mlx_fft_fftn(&out,x,(int[]){2},1,(int[]){0,1},2,MLX_FFT_NORM_BACKWARD,s)!=0;
        refused[2]=mlx_fft_fftn(&out,x,(int[]){0},1,(int[]){0},1,MLX_FFT_NORM_BACKWARD,s)!=0;
        refused[3]=mlx_fft_fftn(&out,x,(int[]){2,2},2,(int[]){0,0},2,MLX_FFT_NORM_BACKWARD,s)!=0;
        refused[4]=mlx_fft_fftn(&out,x,(int[]){2},1,(int[]){2},1,MLX_FFT_NORM_BACKWARD,s)!=0;
        refused[5]=mlx_fft_ifftn(&out,x,(int[]){-1},1,(int[]){0},1,MLX_FFT_NORM_BACKWARD,s)!=0;
        refused[6]=mlx_fft_rfftn(&out,x,(int[]){0},1,(int[]){0},1,MLX_FFT_NORM_BACKWARD,s)!=0;
        refused[7]=mlx_fft_irfftn(&out,x,(int[]){0},1,(int[]){0},1,MLX_FFT_NORM_BACKWARD,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,8);
        release(sc); release(out); release(x);
        return;
    }
    int last=r->dims[r->rank-1];
    if(p==0||p==7) RUN(mlx_fft_fftn(&y,x,&last,1,(int[]){-1},1,MLX_FFT_NORM_BACKWARD,s));
    else if(p==1) RUN(mlx_fft_fftn(&y,x,&last,1,(int[]){-1},1,MLX_FFT_NORM_ORTHO,s));
    else if(p==2) RUN(mlx_fft_fftn(&y,x,&last,1,(int[]){-1},1,MLX_FFT_NORM_FORWARD,s));
    else if(p==3) RUN(mlx_fft_fftn(&y,x,&r->dims[0],1,(int[]){0},1,MLX_FFT_NORM_BACKWARD,s));
    else if(p==4) RUN(mlx_fft_fftn(&y,x,r->dims,2,(int[]){0,1},2,MLX_FFT_NORM_BACKWARD,s));
    else if(p==5) RUN(mlx_fft_fftn(&y,x,r->dims,3,(int[]){0,1,2},3,MLX_FFT_NORM_BACKWARD,s));
    else if(p==6) RUN(mlx_fft_fftn(&y,x,(int[]){4,16},2,(int[]){0,1},2,MLX_FFT_NORM_BACKWARD,s));
    else if(p==10) RUN(mlx_fft_ifftn(&y,x,&last,1,(int[]){-1},1,MLX_FFT_NORM_BACKWARD,s));
    else if(p==11) RUN(mlx_fft_ifftn(&y,x,r->dims,3,(int[]){0,1,2},3,MLX_FFT_NORM_ORTHO,s));
    else if(p==12) RUN(mlx_fft_ifftn(&y,x,r->dims,2,(int[]){0,1},2,MLX_FFT_NORM_FORWARD,s));
    else if(p==13) RUN(mlx_fft_ifftn(&y,x,&r->dims[0],1,(int[]){0},1,MLX_FFT_NORM_BACKWARD,s));
    else if(p==15) RUN(mlx_fft_rfftn(&y,x,&last,1,(int[]){-1},1,MLX_FFT_NORM_BACKWARD,s));
    else if(p==16) RUN(mlx_fft_rfftn(&y,x,&r->dims[0],1,(int[]){0},1,MLX_FFT_NORM_BACKWARD,s));
    else if(p==17) RUN(mlx_fft_rfftn(&y,x,r->dims,2,(int[]){0,1},2,MLX_FFT_NORM_ORTHO,s));
    else if(p==18) RUN(mlx_fft_rfftn(&y,x,r->dims,3,(int[]){0,1,2},3,MLX_FFT_NORM_FORWARD,s));
    else if(p==19) RUN(mlx_fft_rfftn(&y,x,(int[]){4,16},2,(int[]){0,1},2,MLX_FFT_NORM_BACKWARD,s));
    else if(p==20) { int n=(last-1)*2; RUN(mlx_fft_irfftn(&y,x,&n,1,(int[]){-1},1,MLX_FFT_NORM_BACKWARD,s)); }
    else if(p==21) { int n=(last-1)*2+1; RUN(mlx_fft_irfftn(&y,x,&n,1,(int[]){-1},1,MLX_FFT_NORM_BACKWARD,s)); }
    else if(p==22) { int n=(r->dims[0]-1)*2; RUN(mlx_fft_irfftn(&y,x,&n,1,(int[]){0},1,MLX_FFT_NORM_BACKWARD,s)); }
    else if(p==23) { int ns[2]={r->dims[0],(r->dims[1]-1)*2}; RUN(mlx_fft_irfftn(&y,x,ns,2,(int[]){0,1},2,MLX_FFT_NORM_ORTHO,s)); }
    else if(p==24) { int ns[3]={r->dims[0],r->dims[1],(r->dims[2]-1)*2+1}; RUN(mlx_fft_irfftn(&y,x,ns,3,(int[]){0,1,2},3,MLX_FFT_NORM_FORWARD,s)); }
    else if(p==25) RUN(mlx_fft_irfftn(&y,x,(int[]){4,24},2,(int[]){0,1},2,MLX_FFT_NORM_BACKWARD,s));
    else if(p==33) RUN(mlx_fft_rfftn(&y,x,&last,1,(int[]){-1},1,MLX_FFT_NORM_ORTHO,s));
    else if(p>=27 && p<=32) {
        if(p==27) RUN(mlx_fft_rfftn(&y,x,&last,1,(int[]){-1},1,MLX_FFT_NORM_BACKWARD,cpu_s));
        else if(p==28) { int n=(last-1)*2; RUN(mlx_fft_irfftn(&y,x,&n,1,(int[]){-1},1,MLX_FFT_NORM_BACKWARD,cpu_s)); }
        else if(p==29) { int n=(last-1)*2+1; RUN(mlx_fft_irfftn(&y,x,&n,1,(int[]){-1},1,MLX_FFT_NORM_BACKWARD,cpu_s)); }
        else if(p==30) RUN(mlx_fft_fftn(&y,x,&last,1,(int[]){-1},1,MLX_FFT_NORM_BACKWARD,cpu_s));
        else if(p==31) RUN(mlx_fft_ifftn(&y,x,r->dims,2,(int[]){0,1},2,MLX_FFT_NORM_BACKWARD,cpu_s));
        else if(p==32) RUN(mlx_fft_rfftn(&y,x,r->dims,2,(int[]){0,1},2,MLX_FFT_NORM_BACKWARD,cpu_s));
    }
    release(x);
}

static int cls_omlx_lazy_astype_take(mlx_vector_array *out, const mlx_vector_array in, void *payload) {
    (void)payload;
    mlx_array x=mlx_array_new(), same=mlx_array_new(), idx0=mlx_array_new(), taken=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_astype(&same,x,MLX_FLOAT32,s));
    OK(mlx_zeros(&idx0,NULL,0,MLX_INT32,s));
    OK(mlx_take_axis(&taken,same,idx0,0,s));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(taken);
    release(taken); release(idx0); release(same); release(x);
    return 0;
}

static int cls_omlx_lazy_sg_chain(mlx_vector_array *out, const mlx_vector_array in, void *payload) {
    (void)payload;
    mlx_array x=mlx_array_new(), sg=mlx_array_new(), rsh=mlx_array_new(), ab=mlx_array_new();
    mlx_array dbl=mlx_array_new(), nrm=mlx_array_new(), esl=mlx_array_new(), cat=mlx_array_new();
    OK(mlx_vector_array_get(&x,in,0));
    OK(mlx_stop_gradient(&sg,x,s));
    OK(mlx_reshape(&rsh,sg,(int[]){1,3},2,s));
    OK(mlx_abs(&ab,rsh,s));
    OK(mlx_add(&dbl,ab,ab,s));
    OK(mlx_fast_rms_norm(&nrm,dbl,none,1e-5f,s));
    OK(mlx_slice(&esl,nrm,(int[]){0,0},2,(int[]){0,3},2,(int[]){1,1},2,s));
    mlx_vector_array cv=mlx_vector_array_new_data((mlx_array[]){nrm,esl},2);
    OK(mlx_concatenate_axis(&cat,cv,0,s));
    OK(mlx_vector_array_free(cv));
    if(out->ctx) OK(mlx_vector_array_free(*out));
    *out=mlx_vector_array_new_value(cat);
    release(cat); release(esl); release(nrm); release(dbl);
    release(ab); release(rsh); release(sg); release(x);
    return 0;
}

// oMLX full-suite Class A (lazy compiled same-dtype views, empty views), Class B3 (0 vs 1 broadcast),
// Class B1 (asymmetric SDPA V_D != D), and Class B2 (1-bit affine & N-D batched quantized_matmul).
static void f_omlx_suite_1369(const row *r) {
    int p=r->param;
    if(p==0||p==1) {
        mlx_array x=mlx_array_new();
        OK(mlx_ones(&x,(int[]){3},1,MLX_FLOAT32,s));
        mlx_closure raw=mlx_closure_new_func_payload(p==0 ? cls_omlx_lazy_astype_take : cls_omlx_lazy_sg_chain,NULL,NULL);
        mlx_closure comp={0};
        OK(mlx_compile(&comp,raw,false));
        OK(mlx_closure_free(raw));
        mlx_vector_array iv=mlx_vector_array_new_value(x), ov=mlx_vector_array_new();
        OK(mlx_closure_apply(&ov,comp,iv));
        RUN(mlx_vector_array_get(&y,ov,0));
        OK(mlx_vector_array_free(ov)); OK(mlx_vector_array_free(iv));
        OK(mlx_closure_free(comp)); release(x);
    } else if(p==2) {
        mlx_array ez=mlx_array_new(), rv=mlx_array_new(), bv=mlx_array_new();
        OK(mlx_zeros(&ez,(int[]){0,4},2,MLX_FLOAT32,s));
        OK(mlx_reshape(&rv,ez,(int[]){0},1,s));
        OK(mlx_broadcast_to(&bv,ez,(int[]){2,0,4},3,s));
        int32_t meta[6]={
            (int32_t)mlx_array_ndim(rv), mlx_array_dim(rv,0),
            (int32_t)mlx_array_ndim(bv), mlx_array_dim(bv,0), mlx_array_dim(bv,1), mlx_array_dim(bv,2),
        };
        emit_ints(r->id,meta,6);
        release(bv); release(rv); release(ez);
    } else if(p==3||p==4) {
        mlx_array a0=mlx_array_new(), i1=mlx_array_new(), o1=mlx_array_new();
        OK(mlx_zeros(&a0,(int[]){1,0,4},3,MLX_FLOAT32,s));
        OK(mlx_zeros(&i1,(int[]){2,1,2},3,MLX_INT32,s));
        if(p==3) {
            mlx_array a1=mlx_array_new(), i0=mlx_array_new(), o2=mlx_array_new();
            OK(mlx_zeros(&a1,(int[]){2,1,4},3,MLX_FLOAT32,s));
            OK(mlx_zeros(&i0,(int[]){1,0,2},3,MLX_INT32,s));
            OK(mlx_take_along_axis(&o1,a0,i1,2,s));
            OK(mlx_take_along_axis(&o2,a1,i0,2,s));
            int32_t dims[6]={
                mlx_array_dim(o1,0), mlx_array_dim(o1,1), mlx_array_dim(o1,2),
                mlx_array_dim(o2,0), mlx_array_dim(o2,1), mlx_array_dim(o2,2),
            };
            emit_ints(r->id,dims,6);
            release(o2); release(i0); release(a1);
        } else {
            mlx_array v1=mlx_array_new();
            OK(mlx_zeros(&v1,(int[]){2,1,2},3,MLX_FLOAT32,s));
            OK(mlx_put_along_axis(&o1,a0,i1,v1,2,s));
            int32_t dims[3]={ mlx_array_dim(o1,0), mlx_array_dim(o1,1), mlx_array_dim(o1,2) };
            emit_ints(r->id,dims,3);
            release(v1);
        }
        release(o1); release(i1); release(a0);
    } else if(p>=5&&p<=10) {
        static const struct { mlx_dtype dt; int sq,sk,d,vd; bool causal; } tcs[6]={
            { MLX_BFLOAT16, 4, 8, 63, 64, false },
            { MLX_BFLOAT16, 4, 8, 256, 128, true },
            { MLX_BFLOAT16, 1, 16, 192, 128, false },
            { MLX_FLOAT16, 2, 16, 96, 64, true },
            { MLX_BFLOAT16, 16, 16, 96, 64, true },
            { MLX_FLOAT32, 16, 16, 96, 64, false },
        };
        int idx=p-5;
        mlx_array q=make_with(tcs[idx].dt,(int[]){1,2,tcs[idx].sq,tcs[idx].d},4,17+p,signed_value);
        mlx_array k=make_with(tcs[idx].dt,(int[]){1,2,tcs[idx].sk,tcs[idx].d},4,29+p,signed_value);
        mlx_array v=make_with(tcs[idx].dt,(int[]){1,2,tcs[idx].sk,tcs[idx].vd},4,43+p,signed_value);
        float scale=(float)(1.0/sqrt((double)tcs[idx].d));
        RUN(sdpa_call(q,k,v,scale,tcs[idx].causal ? "causal" : "",none,none,false));
        release(v); release(k); release(q);
    } else if(p==11) {
        mlx_array w=make_with(MLX_FLOAT16,(int[]){32,128},2,19,bf16_hashed_value);
        mlx_array x=make_with(MLX_FLOAT16,(int[]){1,128},2,23,signed_value);
        mlx_array part[3];
        if(quantize_affine(r,w,1,64,part)) {
            RUN(mlx_quantized_matmul(&y,x,part[0],part[1],part[2],true,(mlx_optional_int){64,true},(mlx_optional_int){1,true},"affine",s));
        }
        release_parts(part); release(x); release(w);
    } else if(p==12||p==13) {
        bool tr=(p==12);
        mlx_array w=make_with(MLX_BFLOAT16,(int[]){4,32,64},3,31+p,bf16_hashed_value);
        mlx_array x=make_with(MLX_BFLOAT16,tr ? (int[]){1,1,28,64} : (int[]){1,1,6,32},4,47+p,signed_value);
        mlx_array part[3];
        if(quantize_affine(r,w,4,64,part)) {
            RUN(mlx_quantized_matmul(&y,x,part[0],part[1],part[2],tr,(mlx_optional_int){64,true},(mlx_optional_int){4,true},"affine",s));
        }
        release_parts(part); release(x); release(w);
    } else if(p==14) {
        mlx_array w=make_with(MLX_FLOAT32,(int[]){2,2,1,15,32},5,53,bf16_hashed_value);
        mlx_array x=make_with(MLX_FLOAT32,(int[]){2,2,2,3,32},5,59,signed_value);
        mlx_array part[3];
        if(quantize_affine(r,w,4,32,part)) {
            RUN(mlx_quantized_matmul(&y,x,part[0],part[1],part[2],true,(mlx_optional_int){32,true},(mlx_optional_int){4,true},"affine",s));
        }
        release_parts(part); release(x); release(w);
    } else {
        int m=(p==16) ? 1 : 0; // 0=mxfp8, 1=mxfp4
        bool tr=(p!=17);
        mlx_array w=make_with(MLX_BFLOAT16,(int[]){4,32,64},3,61+p,bf16_hashed_value);
        mlx_array x=make_with(MLX_BFLOAT16,tr ? (int[]){1,1,8,64} : (int[]){1,1,6,32},4,71+p,signed_value);
        mlx_vector_array qv=mlx_vector_array_new();
        OK(mlx_quantize(&qv,w,mxfp_group(m),mxfp_bits(m),mxfp_mode_name(m),none,s));
        mlx_array pw=mlx_array_new(), sw=mlx_array_new();
        OK(mlx_vector_array_get(&pw,qv,0));
        OK(mlx_vector_array_get(&sw,qv,1));
        OK(mlx_vector_array_free(qv));
        RUN(mlx_quantized_matmul(&y,x,pw,sw,none,tr,mxfp_group(m),mxfp_bits(m),mxfp_mode_name(m),s));
        release(sw); release(pw); release(x); release(w);
    }
}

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
