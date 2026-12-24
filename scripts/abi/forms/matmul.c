// Parity forms for matmul (included via forms.inc; metadata parsed by parity.py).

// FORM: outer_1d seeds=2 rank=1..1 param=0..5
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

// FORM: outer_refusals seeds=1 rank=2..2 param=-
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

// a: (E,1,K) ramp seeds[0]; b: (E,K,32) ramp seeds[1].
// FORM: gather_mm seeds=2 rank=3..3 param=-
static void f_gather_mm(const row *r) {
    mlx_array a=in(r,0),b=RAMP(r->dt,r->seeds[1],r->dims[0],r->dims[2],32),ids=expert_ids();
    RUN(mlx_gather_mm(&y,a,b,ids,ids,false,s));
    release(a); release(b); release(ids);
}

// FORM: segmented_mm seeds=2 rank=2..2 param=-
static void f_segmented_mm(const row *r) { matmul_form(r,0); }

// FORM: block_masked_mm seeds=2 rank=2..2 param=int
static void f_block_masked_mm(const row *r) { matmul_form(r,1); }

static mlx_array make_mixed_float(mlx_dtype dt,const int *dims,int rank,int seed);

// Extended segmented_mm coverage (#1369): dims = {M, K, N}; param:
// 0=nn 2-seg, 1=nt 2-seg, 2=tn 3-seg, 3=tt 3-seg, 4=nt 4-seg (incl empty), 5=nt non-contig segments slice.
// FORM: segmented_mm_ext seeds=2 rank=3..3 param=0..5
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
// FORM: block_masked_mm_ext seeds=2 rank=4..4 param=0..9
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
// FORM: gather_mm_ext seeds=2 rank=4..4 param=0..9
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
// 1-D operands: dims = {E, K, N}. param 0 = a (K), 1 = b (K), 2 = both (K); a or b that is not 1-D has E matrices.
// FORM: gather_mm_1d seeds=2 rank=3..3 param=0..2
static void f_gather_mm_1d(const row *r) {
    int E=r->dims[0], K=r->dims[1], N=r->dims[2], p=r->param;
    note_input(r,r->dt);
    mlx_array a=p==1 ? make_mixed_float(r->dt,(int[]){E,N,K},3,r->seeds[0]) : make_mixed_float(r->dt,&K,1,r->seeds[0]);
    mlx_array b=p==0 ? make_mixed_float(r->dt,(int[]){E,K,N},3,r->seeds[1]) : make_mixed_float(r->dt,&K,1,r->seeds[1]);
    int32_t ids[5]={0,1,1,2,2};
    if(p==2) memset(ids,0,sizeof ids);
    mlx_array idx=mlx_array_new_data(ids,(int[]){5},1,MLX_INT32);
    RUN(mlx_gather_mm(&y,a,b,p==0 ? none : idx,p==0 ? idx : none,true,s));
    release(a); release(b); release(idx);
}

// a: (1,K) seeds[0]; w: (32,K) seeds[1], used transposed.
// FORM: gemv seeds=2 rank=2..2 param=-
static void f_gemv(const row *r) {
    mlx_array a=in(r,0),w=RAMP(r->dt,r->seeds[1],32,r->dims[1]),wt=mlx_array_new();
    OK(mlx_transpose(&wt,w,s));
    RUN(mlx_matmul(&y,a,wt,s));
    release(a); release(w); release(wt);
}

// a: (M,K) seeds[0]; w: (param=N,K) seeds[1], transposed -> (K,N). Covers gemv_wide and gemv (transpose_mat=false).
// FORM: matmul_mlx_nt seeds=2 rank=2..2 param=3,7,17,37,64,128,256,4103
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
// FORM: matmul_wide seeds=2 rank=3..3 param=37,515,4461,65540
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
// FORM: matmul_mn seeds=2 rank=4..4 param=0..9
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
// FORM: matmul_mlx_nn seeds=2 rank=2..2 param=1,3,37,67,515,2048,2051,4096
static void f_matmul_mlx_nn(const row *r) {
    note_input(r,r->dt);
    mlx_array a=make_bf16_mixed(r->dims,2,r->seeds[0]);
    int bdims[2]={r->dims[1],r->param};
    mlx_array b=make_bf16_mixed(bdims,2,r->seeds[1]);
    RUN(mlx_matmul(&y,a,b,s));
    release(a); release(b);
}

// c=a: (1,K) seeds[0]; b: (K,K) seeds[1].
// FORM: addmm seeds=2 rank=2..2 param=-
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
// FORM: addmm_mn seeds=3 rank=2..4 param=int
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

// FORM: addmm_refusal seeds=3 rank=2..2 param=int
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
// FORM: matmul_1d seeds=2 rank=4..4 param=0..8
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
// FORM: addmm_1d seeds=3 rank=4..4 param=0..10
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

// FORM: matmul_1d_refusals seeds=1 rank=1..1 param=-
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

// nn.Linear with bias (linear.py): addmm(bias, x, weight.T). x (M,K) is the row (seeds[0]); weight
// (param=N,K) seeds[1]; bias (N) seeds[2].
// FORM: linear_bias seeds=3 rank=2..2 param=8
static void f_linear_bias(const row *r) {
    mlx_array x=signed_in(r,0),wt=mlx_array_new();
    mlx_array w=make_with(r->dt,(int[]){r->param,r->dims[1]},2,r->seeds[1],bf16_hashed_value);
    mlx_array b=make_with(r->dt,&r->param,1,r->seeds[2],signed_value);
    OK(mlx_transpose(&wt,w,s));
    RUN(mlx_addmm(&y,b,x,wt,1,1,s));
    release(x); release(w); release(wt); release(b);
}
