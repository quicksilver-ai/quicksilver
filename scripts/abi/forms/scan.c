// Parity forms for scan (included via forms.inc; metadata parsed by parity.py).

// FORM: cummax_axis seeds=1 rank=2..2 param=-
X_FORM(f_cummax_axis,mlx_cummax_axis(&y,x,1,false,true,s))

// FORM: cumsum_axis seeds=1 rank=2..2 param=-
X_FORM(f_cumsum_axis,mlx_cumsum_axis(&y,x,1,false,true,(mlx_optional_dtype){0},s))

// FORM: cumsum_flat seeds=1 rank=1..6 param=0..9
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

// FORM: cumprod_near1 seeds=1 rank=2..3 param=0..2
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

// FORM: cum_u64 seeds=1 rank=2..2 param=0..5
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

// FORM: cumprod_axis seeds=1 rank=2..3 param=0..8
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

// FORM: cumprod seeds=1 rank=1..6 param=0..4
static void f_cumprod(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array x=fl?make_hashed(r):in_hashed(r,0);
    mlx_optional_dtype odt={cumprod_cases[r->param].dt,cumprod_cases[r->param].has_dt};
    RUN(mlx_cumprod(&y,x,cumprod_cases[r->param].rev,cumprod_cases[r->param].incl,odt,s));
    release(x);
}

// FORM: cumprod_refusals seeds=1 rank=3..3 param=-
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
// FORM: scan seeds=1 rank=1..6 param=int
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
// FORM: scan_special seeds=1 rank=1..1 param=0..4
static void f_scan_special(const row *r) {
    mlx_array x=in_special(r,0),v=mlx_array_new(),o[8];
    OK(mlx_reshape(&v,x,(int[]){r->dims[0]/3,3},2,s));
    for(int k=0;k<8;k++) { o[k]=mlx_array_new(); OK(scan_call(&o[k],r->param,v,k/4,k%4,(mlx_optional_dtype){0})); }
    emit_stack(r->id,o,8);
    for(int k=0;k<8;k++) release(o[k]);
    release(v);
    release(x);
}

// FORM: scan_refusals seeds=1 rank=3..3 param=-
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
