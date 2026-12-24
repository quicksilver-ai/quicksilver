// Parity forms for sort (included via forms.inc; metadata parsed by parity.py).

// FORM: topk seeds=1 rank=1..6 param=-
X_FORM(f_topk,mlx_topk(&y,x,1,s))

// FORM: topk_axis seeds=1 rank=2..2 param=-
X_FORM(f_topk_axis,mlx_topk_axis(&y,x,1,1,s))

// FORM: topk_full seeds=1 rank=2..2 param=0,1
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
// FORM: sort_stock seeds=1 rank=1..3 param=0..7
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

// FORM: argpartition_axis seeds=1 rank=1..6 param=-
X_FORM(f_argpartition_axis,mlx_argpartition_axis(&y,x,0,1,s))

// FORM: partition_axis seeds=1 rank=1..6 param=-
X_FORM(f_partition_axis,mlx_partition_axis(&y,x,3,1,s))

// FORM: partition_flat seeds=1 rank=1..6 param=-
X_FORM(f_partition_flat,mlx_partition(&y,x,5,s))

// FORM: argpartition_flat seeds=1 rank=1..6 param=-
X_FORM(f_argpartition_flat,mlx_argpartition(&y,x,5,s))

// #1369 unique: 0=vals(default fill), 1=vals(custom fill), 2=return_index, 3=return_inverse, 4=return_counts, 5=all(counts).
// FORM: unique_1369 seeds=0 rank=2..2 param=0..5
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

// searchsorted: a is sorted on the host from the row's dtype. param%10: the layout of a (0 dense,
// 1 step 2, 2 reversed) and of the values (3 transposed, 4 0-d, 5 int32 against a's dtype, 6 empty,
// 7 an empty a); + 10 is side "right".
static int by_value(const void *a,const void *b) { float x=*(const float*)a,y=*(const float*)b; return (x>y)-(x<y); }

// FORM: searchsorted seeds=2 rank=1..1 param=0..7,10..17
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

// FORM: searchsorted_nan seeds=0 rank=1..1 param=0,1
static void f_searchsorted_nan(const row *r) {
    note_input(r,r->dt);
    static const float av[6]={-INFINITY,-1,-0.f,0.f,INFINITY,NAN},vv[7]={NAN,INFINITY,-INFINITY,0.f,-0.f,-1,2};
    mlx_array a=make_float_bits(r->dt,(int[]){6},1,av,6),v=make_float_bits(r->dt,(int[]){7},1,vv,7);
    RUN(mlx_searchsorted(&y,a,v,r->param ? "right" : "left",s));
    release(a); release(v);
}

// FORM: searchsorted_refusals seeds=0 rank=0..0 param=-
static void f_searchsorted_refusals(const row *r) {
    mlx_array a=RAMP(MLX_FLOAT32,3,2,2),b=RAMP(MLX_FLOAT32,3,4),c=mlx_array_new_float(1),out=mlx_array_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t v[3]={mlx_searchsorted(&out,a,b,"left",s)!=0,mlx_searchsorted(&out,b,b,"middle",s)!=0,mlx_searchsorted(&out,c,b,"left",s)!=0};
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,v,3);
    release(a); release(b); release(c); release(out);
}

// argpartition on the last axis with kth = -param (the top param entries end the row).
// FORM: argpartition_last seeds=1 rank=1..6 param=8,512
static void f_argpartition_last(const row *r) {
    mlx_array x=signed_in(r,0);
    RUN(mlx_argpartition_axis(&y,x,-r->param,-1,s));
    release(x);
}

// moe_routes.py:22: argsort of the flattened routes, 8 distinct experts of 256 per token (uint32
// keys), so most keys tie and the order of equal keys decides the bytes.
// FORM: argsort_ties seeds=1 rank=1..1 param=-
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
