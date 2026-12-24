// Parity forms for random (included via forms.inc; metadata parsed by parity.py).

// FORM: random_bits_default seeds=1 rank=1..6 param=1,2,4
static void f_random_bits_default(const row *r) {
    OK(mlx_random_seed(r->seeds[0]));
    RUN(mlx_random_bits(&y,r->dims,r->rank,r->param,none,s));
}

// FORM: random_split seeds=1 rank=1..1 param=0,1
static void f_random_split(const row *r) {
    mlx_array key=key_of(r->seeds[0]),left=mlx_array_new(),right=mlx_array_new();
    OK(mlx_random_split(&left,&right,key,s));
    emit(r->id,r->param?right:left);
    release(key); release(left); release(right);
}

// FORM: random_bits seeds=1 rank=1..6 param=1,2,4
static void f_random_bits(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_bits(&y,r->dims,r->rank,r->param,key,s));
    release(key);
}

// FORM: random_uniform seeds=1 rank=1..6 param=-
static void f_random_uniform(const row *r) {
    mlx_array key=key_of(r->seeds[0]),low=mlx_array_new_float(.25f),high=mlx_array_new_float(1.f);
    RUN(mlx_random_uniform(&y,low,high,r->dims,r->rank,r->dt,key,s));
    release(key); release(low); release(high);
}

// FORM: random_normal seeds=1 rank=1..6 param=-
static void f_random_normal(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_normal(&y,r->dims,r->rank,r->dt,0,1,key,s));
    release(key);
}

// FORM: random_normal_affine seeds=1 rank=1..6 param=-
static void f_random_normal_affine(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_normal(&y,r->dims,r->rank,r->dt,-1.25f,2.5f,key,s));
    release(key);
}

// FORM: random_normal_loc_scale seeds=1 rank=1..6 param=0..2
static void f_random_normal_loc_scale(const row *r) {
    static const float cases[][2]={{.25f,1},{0,1.5f},{-2,.3f}};
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_normal(&y,r->dims,r->rank,r->dt,cases[r->param][0],cases[r->param][1],key,s));
    release(key);
}

// FORM: random_normal_broadcast seeds=2 rank=2..2 param=0..4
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

// FORM: random_normal_refusals seeds=1 rank=2..2 param=-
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

// FORM: random_randint seeds=1 rank=1..6 param=-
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

// FORM: random_categorical seeds=2 rank=2..2 param=-
static void f_random_categorical(const row *r) { categorical_form(r,0); }

// FORM: random_categorical_shape seeds=2 rank=2..2 param=-
static void f_random_categorical_shape(const row *r) { categorical_form(r,1); }

// FORM: random_categorical_num_samples seeds=2 rank=2..2 param=-
static void f_random_categorical_num_samples(const row *r) { categorical_form(r,2); }

// #1369 random.cpp extensions: 0=bernoulli(scalar p), 1=bernoulli(array p), 2=gumbel, 3=laplace,
// 4=truncated_normal, 5=permutation_arange, 6=permutation(axis=0), 7=permutation(axis=1).
// FORM: random_ext_1369 seeds=2 rank=1..2 param=0..7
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

// A key that is a view. param/10: 0 step 2, 1 offset 1 (still dense), 2 the default key sequence's
// second key. param%10: the width in bytes. No reversed key: stock's rbits computes its location in
// 32 unsigned bits, so a negative stride reads out of bounds.
// FORM: random_bits_key seeds=1 rank=1..6 param=1,2,4,11,12,14,21,22,24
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

// FORM: random_split_default seeds=1 rank=1..6 param=0,1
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
// FORM: random_uniform_bounds seeds=1 rank=2..2 param=0,1
static void f_random_uniform_bounds(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    mlx_array lo=make_with(MLX_FLOAT32,&r->dims[1],1,r->seeds[0],signed_value),hi=make_with(MLX_BFLOAT16,(int[]){r->dims[0],1},2,r->seeds[0]+1,ramp_value);
    RUN(mlx_random_uniform(&y,r->param?hi:lo,r->param?lo:hi,r->dims,r->rank,r->dt,key,s));
    release(key); release(lo); release(hi);
}

// FORM: random_uniform_refusals seeds=0 rank=0..0 param=-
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
// FORM: random_randint_bounds seeds=1 rank=1..6 param=0..4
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
// FORM: random_bernoulli seeds=1 rank=2..2 param=0..4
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

// FORM: random_truncated_normal seeds=1 rank=2..2 param=0,1
static void f_random_truncated_normal(const row *r) {
    mlx_array key=key_of(r->seeds[0]),lo,hi=mlx_array_new_float(1.5f);
    lo=r->param ? make_with(MLX_FLOAT32,&r->dims[1],1,r->seeds[0],signed_value) : mlx_array_new_float(-.75f);
    RUN(mlx_random_truncated_normal(&y,lo,hi,r->dims,r->rank,r->dt,key,s));
    release(key); release(lo); release(hi);
}

// FORM: random_gumbel seeds=1 rank=1..6 param=-
static void f_random_gumbel(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_gumbel(&y,r->dims,r->rank,r->dt,key,s));
    release(key);
}

// FORM: random_laplace seeds=1 rank=1..6 param=0..3
static void f_random_laplace(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_laplace(&y,r->dims,r->rank,r->dt,r->param&1 ? .3f : 0,r->param&2 ? 1.7f : 1,key,s));
    release(key);
}

// param 0: permutation(n); 1: of x's rows; 2: of its columns (axis -1).
// FORM: random_permutation seeds=1 rank=1..6 param=0..2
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
// FORM: random_categorical_case seeds=2 rank=1..6 param=0..5,10..15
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

// FORM: random_split_num seeds=1 rank=2..2 param=1,3
static void f_random_split_num(const row *r) {
    mlx_array key=key_of(r->seeds[0]);
    RUN(mlx_random_split_num(&y,key,r->param,s));
    release(key);
}
