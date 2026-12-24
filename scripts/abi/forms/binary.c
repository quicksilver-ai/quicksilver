// Parity forms for binary (included via forms.inc; metadata parsed by parity.py).

// FORM: mixed_add seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_add,mlx_add(&y,x,b,s))

// FORM: mixed_multiply seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_multiply,mlx_multiply(&y,x,b,s))

// FORM: mixed_floor_divide seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_floor_divide,mlx_floor_divide(&y,x,b,s))

// FORM: mixed_remainder seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_remainder,mlx_remainder(&y,x,b,s))

// FORM: mixed_power seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_power,mlx_power(&y,x,b,s))

// FORM: mixed_left_shift seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_left_shift,mlx_left_shift(&y,x,b,s))

// FORM: mixed_right_shift seeds=2 rank=1..6 param=dtype
MIXED_FORM(f_mixed_right_shift,mlx_right_shift(&y,x,b,s))

// divmod. param%20: the layouts of (a, b), one per branch of stock's choice; + 20 emits the second
// output, + 40 the strides of the first. b has no zero: Metal does not define x / 0 for integers.
static const enum operand_layout divmod_layouts[][2]={
    {DENSE,DENSE}, {SCALAR,SCALAR}, {SCALAR,DENSE}, {DENSE,SCALAR}, {TRANSPOSED,TRANSPOSED}, {TRANSPOSED,DENSE},
    {REVERSED,REVERSED}, {STEP2,OFFSET1}, {BCAST_FIRST,BCAST_LAST}, {SCALAR,TRANSPOSED}, {BCAST_SECOND,BCAST_LAST}};

// FORM: divmod seeds=2 rank=1..6 param=0..10,20..30,40..50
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
// FORM: divmod_edge seeds=0 rank=0..0 param=0..2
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

// FORM: stock_binary_1362 seeds=2 rank=0..4 param=0..17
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

// Log-probs: x (rows,V) is the row (seeds[0]) minus a (rows,1) column (seeds[1]).
// FORM: subtract_rows seeds=2 rank=2..2 param=-
static void f_subtract_rows(const row *r) {
    mlx_array x=in(r,0),col=RAMP(r->dt,r->seeds[1],r->dims[0],1);
    RUN(mlx_subtract(&y,x,col,s));
    release(x); release(col);
}
