// Parity forms for movement (included via forms.inc; metadata parsed by parity.py).

// FORM: swapaxes seeds=1 rank=2..2 param=-
X_FORM(f_swapaxes,mlx_swapaxes(&y,x,0,1,s))

// FORM: transpose_axes seeds=1 rank=2..2 param=-
X_FORM(f_transpose_axes,mlx_transpose_axes(&y,x,(int[]){1,0},2,s))

// FORM: expand_dims seeds=1 rank=1..6 param=-
X_FORM(f_expand_dims,mlx_expand_dims(&y,x,0,s))

// FORM: reshape seeds=1 rank=2..2 param=-
X_FORM(f_reshape,mlx_reshape(&y,x,(int[]){r->dims[1],r->dims[0]},2,s))

// FORM: as_strided seeds=1 rank=2..2 param=-
X_FORM(f_as_strided,mlx_as_strided(&y,x,r->dims,2,(int64_t[]){r->dims[1],1},2,0,s))

// FORM: repeat_axis seeds=1 rank=1..6 param=-
X_FORM(f_repeat_axis,mlx_repeat_axis(&y,x,2,0,s))

// FORM: tile seeds=1 rank=2..2 param=-
X_FORM(f_tile,mlx_tile(&y,x,(int[]){2,1},2,s))

// FORM: view seeds=1 rank=1..6 param=-
X_FORM(f_view,mlx_view(&y,x,MLX_FLOAT32,s))

// FORM: broadcast_to seeds=0 rank=1..6 param=-
static void f_broadcast_to(const row *r) {
    mlx_array low=mlx_array_new_float(.25f);
    RUN(mlx_broadcast_to(&y,low,r->dims,r->rank,s));
    release(low);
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

// FORM: expand_dims_axes seeds=1 rank=2..3 param=0,1
static void f_expand_dims_axes(const row *r) { expand_axes_form(r,false); }

// param 2: the rank-2 input transposed, then axes set 0.
// FORM: expand_dims_axes_strides seeds=1 rank=2..3 param=0..2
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

// FORM: squeeze_axes seeds=1 rank=4..4 param=0..2
static void f_squeeze_axes(const row *r) { squeeze_axes_form(r,false); }

// FORM: squeeze_axes_strides seeds=1 rank=4..4 param=0,1
static void f_squeeze_axes_strides(const row *r) { squeeze_axes_form(r,true); }

// param 0 squeezes axis -2, 1 axis 0.
// FORM: squeeze_axis seeds=1 rank=4..4 param=0,1
X_FORM(f_squeeze_axis,mlx_squeeze_axis(&y,x,r->param ? 0 : -2,s))

// Five inputs that broadcast to (2,5,17,1): x (2,1,17,1) is the row's input, then (5,1,1)
// seeds[1], (17,1) seeds[2], a 0-d array seeds[3] and one already (2,5,17,1) seeds[0]. param
// k < 5 emits output k, k >= 5 the strides of output k-5.
// FORM: broadcast_arrays seeds=4 rank=4..4 param=0..9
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

// FORM: arange seeds=0 rank=1..1 param=-
static void f_arange(const row *r) { RUN(mlx_arange(&y,0,r->dims[0],1,r->dt,s)); }

// Stock casts start and start+step to the output dtype and steps by their difference in that
// dtype. Each (start, step) pair is inexact in some dtype; stop gives a length of dims[0].
// FORM: arange_step seeds=0 rank=1..1 param=0..9
static void f_arange_step(const row *r) {
    static const double pairs[][2]={{-7.0234375,1.37890625},{.5,.75},{9.005859375,-1.37548828125},
                                    {4294967301.0,3},{.1,.2},{256,1.5},{-1.5,.33},{.1,.013},
                                    {3e9,1},{5e9,1}};
    double start=pairs[r->param][0],step=pairs[r->param][1];
    RUN(mlx_arange(&y,start,start+(r->dims[0]-.5)*step,step,r->dt,s));
}

// param 0: stop behind start; 1: an infinite step toward stop; 2: away from it; 3: every refusal.
// FORM: arange_edge seeds=0 rank=0..1 param=0..3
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

// FORM: full seeds=0 rank=1..6 param=-
static void f_full(const row *r) {
    mlx_array low=mlx_array_new_float(.25f);
    RUN(mlx_full(&y,r->dims,r->rank,low,r->dt,s));
    release(low);
}

// FORM: ones seeds=0 rank=1..6 param=-
static void f_ones(const row *r) { RUN(mlx_ones(&y,r->dims,r->rank,r->dt,s)); }

// FORM: zeros seeds=0 rank=1..6 param=-
static void f_zeros(const row *r) { RUN(mlx_zeros(&y,r->dims,r->rank,r->dt,s)); }

// FORM: transpose_add seeds=1 rank=2..2 param=-
static void f_transpose_add(const row *r) {
    mlx_array x=in(r,0),t=mlx_array_new(),low=mlx_array_new_float(.25f);
    OK(mlx_transpose(&t,x,s));
    RUN(mlx_add(&y,t,low,s));
    release(x); release(t); release(low);
}

// FORM: transpose_contiguous seeds=1 rank=2..2 param=-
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

// FORM: split_concat seeds=1 rank=1..6 param=-
static void f_split_concat(const row *r) { split_form(r,false); }

// x in the row's dtype and b in the param dtype: the output dtype is promote_types of the two.
// FORM: concat_mixed seeds=2 rank=1..6 param=dtype
static void f_concat_mixed(const row *r) {
    mlx_array parts_data[2]={in(r,0),make((mlx_dtype)r->param,r->dims,r->rank,r->seeds[1])};
    mlx_vector_array parts=mlx_vector_array_new_data(parts_data,2);
    RUN(mlx_concatenate_axis(&y,parts,0,s));
    OK(mlx_vector_array_free(parts));
    release(parts_data[0]); release(parts_data[1]);
}

// FORM: zeros_like seeds=1 rank=1..6 param=-
X_FORM(f_zeros_like,mlx_zeros_like(&y,x,s))

// FORM: zeros_like_dtype seeds=1 rank=1..6 param=dtype
X_FORM(f_zeros_like_dtype,mlx_zeros_like_dtype(&y,x,(mlx_dtype)r->param,s))

// FORM: ones_like seeds=1 rank=1..6 param=-
X_FORM(f_ones_like,mlx_ones_like(&y,x,s))

// FORM: ones_like_dtype seeds=1 rank=1..6 param=dtype
X_FORM(f_ones_like_dtype,mlx_ones_like_dtype(&y,x,(mlx_dtype)r->param,s))

// FORM: ones_like_edge seeds=0 rank=2..2 param=0..2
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

// FORM: meshgrid_op seeds=2 rank=1..1 param=0..12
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

// FORM: repeat_flat seeds=1 rank=1..6 param=0..6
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

// FORM: tril_op seeds=1 rank=2..4 param=0,8..12,20
static void f_tril_op(const row *r) { mlx_array x=in(r,0); RUN(mlx_tril(&y,x,r->param-10,s)); release(x); }

// FORM: triu_op seeds=1 rank=2..4 param=0,8..12,20
static void f_triu_op(const row *r) { mlx_array x=in(r,0); RUN(mlx_triu(&y,x,r->param-10,s)); release(x); }

// FORM: tri_edge seeds=0 rank=2..2 param=0..4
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

// FORM: eye_op seeds=0 rank=2..2 param=0,8..12,20,30,31
static void f_eye_op(const row *r) {
    note_input(r,r->dt);
    if(r->param==30) RUN_EMPTY(mlx_eye(&y,0,3,0,r->dt,s));
    else if(r->param==31) RUN_EMPTY(mlx_eye(&y,3,0,0,r->dt,s));
    else RUN(mlx_eye(&y,r->dims[0],r->dims[1],r->param-10,r->dt,s));
}

// FORM: eye_refusals seeds=0 rank=0..0 param=-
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

// FORM: roll_op seeds=1 rank=1..6 param=0..13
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

// FORM: roll_refusals seeds=1 rank=2..2 param=-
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

// Case 2 is the mel-filter call in mlx_audio dsp.py.
// FORM: linspace seeds=0 rank=1..1 param=0..4
static void f_linspace(const row *r) {
    static const double cases[][3]={{0,1,1},{-3.5,7.25,0},{0,8000,1},{2.5,-1,1},{1e-3,0.1,0}};
    const double *c=cases[r->param];
    note_input(r,r->dt);
    if(r->param==0) RUN(mlx_linspace(&y,c[0],c[1],r->dims[0],r->dt,s));
    else RUN(mlx_linspace_endpoint(&y,c[0],c[1],r->dims[0],c[2]!=0,r->dt,s));
}

// FORM: split_stack seeds=1 rank=1..6 param=-
static void f_split_stack(const row *r) { split_form(r,true); }

// FORM: pad seeds=1 rank=2..2 param=-
static void f_pad(const row *r) {
    mlx_array x=in(r,0),low=mlx_array_new_float(.25f);
    RUN(mlx_pad(&y,x,axis1,1,(int[]){1},1,(int[]){2},1,low,"constant",s));
    release(x); release(low);
}

// param: 0=2D multi-axis edge pad, 1=3D negative-axis edge pad, 2=transposed 2D edge pad.
// FORM: pad_edge seeds=1 rank=2..3 param=0..2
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

// #1369 ops.cpp misc compositions:
// 0=identity, 1=full_like(scalar), 2=full_like(bcast), 3=concatenate(no-axis), 4=stack(no-axis),
// 5=unstack(no-axis), 6=unstack_axis(-1), 7=pad_symmetric(constant), 8=pad_symmetric(edge),
// 9=isclose(equal_nan=false, edge inf/nan), 10=isclose(equal_nan=true),
// 11=allclose(false), 12=allclose(true), 13=count_nonzero, 14=count_nonzero_axis,
// 15=count_nonzero_axes, 16=number_of_elements(normal), 17=number_of_elements(inverted).
// FORM: ops_misc_1369 seeds=2 rank=1..3 param=0..17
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
// FORM: windows_1369 seeds=0 rank=0..1 param=0..4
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
// FORM: tensor_ops_1369 seeds=2 rank=2..3 param=0..10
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

// FORM: ple_i64 seeds=0 rank=1..3 param=0..10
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

// mx.tile(x, (1,...,1,param)).
// FORM: tile_reps seeds=1 rank=1..6 param=4
static void f_tile_reps(const row *r) {
    int reps[6]={1,1,1,1,1,1};
    reps[r->rank-1]=r->param;
    mlx_array x=in(r,0);
    RUN(mlx_tile(&y,x,reps,(size_t)r->rank,s));
    release(x);
}

// param: 0=2D multi-axis (2,3), 1=rank-expanding reps>ndim (2,1,3), 2=reps<ndim (3,),
// 3=5D all-5-axes tiled (2,2,2,2,2) (>MAX_DIMS expansion), 4=strided transposed 2D tiled (2,3).
// FORM: tile_ext seeds=1 rank=2..5 param=0..4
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

// FORM: layout_strides seeds=1 rank=3..3 param=0..8
static void f_layout_strides(const row *r) { mlx_array y=layout_op(r,r->param); emit_strides(r->id,y); release(y); }

// FORM: layout_sum seeds=1 rank=3..3 param=0..8
static void f_layout_sum(const row *r) {
    mlx_array y=layout_op(r,r->param),f=mlx_array_new(),t=mlx_array_new();
    OK(mlx_astype(&f,y,MLX_FLOAT32,s));
    OK(mlx_sum(&t,f,false,s));
    emit(r->id,t);
    release(y); release(f); release(t);
}

// FORM: layout_value seeds=1 rank=3..3 param=0..8
static void f_layout_value(const row *r) { mlx_array y=layout_op(r,r->param); emit(r->id,y); release(y); }

// Two-call op-then-sum parity across transposed, broadcast and reversed inputs (#1441).
// op = param / 3: 0=copy, 1=compare(less), 2=logical(logical_and), 3=unary(exp), 4=binary(add), 5=cast(astype).
// lay = param % 3: 0=transposed, 1=broadcast, 2=reversed.
// 18..20: tril, triu, pad on a transposed input.
// 21..23: ternary (where) with condition and both values in layout (param - 21).
// 24..26: slice_update over the whole array with an update in layout (param - 24): MLX returns the
//         update itself (ops.cpp:910-913), so the sum reads the update's layout.
// FORM: layout_op_sum seeds=1 rank=3..3 param=0..26
static void f_layout_op_sum(const row *r) {
    note_input(r,r->dt);
    int op=r->param<18 ? r->param/3 : r->param>=24 ? 24 : r->param>=21 ? 21 : r->param;
    int lay=r->param<18 ? r->param%3 : r->param>=24 ? r->param-24 : r->param>=21 ? r->param-21 : 0;
    mlx_array x={0}, v=mlx_array_new(), y=mlx_array_new(), f=mlx_array_new(), t=mlx_array_new();
    if(lay==0) {
        x=make_with(r->dt,r->dims,r->rank,r->seeds[0],signed_value);
        OK(mlx_transpose(&v,x,s));
    } else if(lay==1) {
        int bdims[3]={1,r->dims[1],r->dims[2]};
        x=make_with(r->dt,bdims,3,r->seeds[0],signed_value);
        OK(mlx_broadcast_to(&v,x,r->dims,3,s));
    } else {
        x=make_with(r->dt,r->dims,r->rank,r->seeds[0],signed_value);
        int64_t st[3]={-(int64_t)r->dims[1]*r->dims[2],r->dims[2],1};
        size_t off=(size_t)(r->dims[0]-1)*(size_t)r->dims[1]*(size_t)r->dims[2];
        OK(mlx_as_strided(&v,x,r->dims,3,st,3,off,s));
    }
    switch(op) {
        case 0: OK(mlx_copy(&y,v,s)); break;
        case 1: {
            mlx_array z=mlx_array_new_float(0.0f);
            OK(mlx_less(&y,v,z,s));
            release(z);
            break;
        }
        case 2: {
            mlx_array b=mlx_array_new(), z=mlx_array_new_float(0.0f);
            OK(mlx_greater(&b,v,z,s));
            OK(mlx_logical_and(&y,b,b,s));
            release(b); release(z);
            break;
        }
        case 3: OK(mlx_exp(&y,v,s)); break;
        case 4: OK(mlx_add(&y,v,v,s)); break;
        case 5: OK(mlx_astype(&y,v,r->dt==MLX_FLOAT32?MLX_BFLOAT16:MLX_FLOAT32,s)); break;
        case 18: OK(mlx_tril(&y,v,1000,s)); break;
        case 19: OK(mlx_triu(&y,v,-1000,s)); break;
        case 20: {
            mlx_array z=mlx_array_new_float(0.0f);
            OK(mlx_pad(&y,v,NULL,0,NULL,0,NULL,0,z,"edge",s));
            release(z);
            break;
        }
        case 21: {
            mlx_array c=mlx_array_new(), w=mlx_array_new(), z=mlx_array_new_float(0.0f);
            OK(mlx_greater(&c,v,z,s));
            OK(mlx_negative(&w,v,s));
            OK(mlx_where(&y,c,v,w,s));
            release(c); release(w); release(z);
            break;
        }
        case 24: {
            int vdims[3]={lay==0 ? r->dims[2] : r->dims[0], r->dims[1], lay==0 ? r->dims[0] : r->dims[2]};
            mlx_array src=make_with(r->dt,vdims,3,r->seeds[0]+1,signed_value);
            int st[3]={0,0,0}, sp[3]={vdims[0],vdims[1],vdims[2]}, sd[3]={1,1,1};
            OK(mlx_slice_update(&y,src,v,st,3,sp,3,sd,3,s));
            release(src);
            break;
        }
        default: exit(3);
    }
    OK(mlx_astype(&f,y,MLX_FLOAT32,s));
    OK(mlx_sum(&t,f,false,s));
    emit(r->id,t);
    release(x); release(v); release(y); release(f); release(t);
}

// FORM: flatten seeds=1 rank=3..3 param=0..4
static void f_flatten(const row *r) {
    static const int cases[][2]={{0,-1},{1,2},{-2,-1},{1,1},{-10,10}};
    mlx_array x=in(r,0);
    RUN(mlx_flatten(&y,x,cases[r->param][0],cases[r->param][1],s));
    release(x);
}

// (3,4,6): a middle, a last and a first axis; -1 in each place; a transposed input; one entry.
// FORM: unflatten seeds=1 rank=3..3 param=0..6
static void f_unflatten(const row *r) {
    static const int cases[7][4]={{1,2,2,0},{-1,2,-1,0},{2,-1,3,0},{0,1,3,0},{-1,3,1,2},{1,2,2,1},{1,-1,0,0}};
    const int *c=cases[r->param];
    mlx_array x=in(r,0);
    if(r->param==5) { mlx_array t=mlx_array_new(); OK(mlx_transpose_axes(&t,x,(int[]){2,1,0},3,s)); release(x); x=t; }
    int n=r->param==6 ? 1 : r->param==4 ? 3 : 2;
    RUN(mlx_unflatten(&y,x,c[0],c+1,n,s));
    release(x);
}

// FORM: unflatten_refusals seeds=1 rank=3..3 param=-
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

// FORM: flatten_refusals seeds=1 rank=3..3 param=-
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

// Cases 1 and 5 take stock's Split primitive; the others take its slice path.
static const struct { int n; int idx[12]; int axis; } split_cases[]={
    {0,{0},0},{2,{2,5},1},{2,{5,2},1},{3,{0,3,9},1},{2,{-3,20},-1},{3,{1,2,3},2},
    {11,{1,2,3,4,5,6,7,8,9,10,11},1},{3,{2,2,4},0}};

static mlx_vector_array split_parts(const row *r,mlx_array x) {
    mlx_vector_array parts=mlx_vector_array_new();
    OK(mlx_split_sections(&parts,x,split_cases[r->param].idx,split_cases[r->param].n,split_cases[r->param].axis,s));
    return parts;
}

// FORM: split_sections seeds=1 rank=3..3 param=0..7
static void f_split_sections(const row *r) {
    mlx_array x=in(r,0);
    mlx_vector_array parts=split_parts(r,x);
    RUN(mlx_concatenate_axis(&y,parts,split_cases[r->param].axis,s));
    OK(mlx_vector_array_free(parts));
    release(x);
}

// FORM: split_sections_shapes seeds=1 rank=3..3 param=0..7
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

// #1369 inputs where a port that is right on dense real arrays goes wrong: a broadcast source or destination,
// a reversed complex64 view, -0.0 in L, an outer-product einsum, complex norms, .npy of float64 and complex64.
// 0-3: slice_update_{add,max,min,prod} into row 1 of a broadcast. 4: slice_update into the broadcast. 5: into a
// transposed source. 6: into a cast of the broadcast. 7: scatter_add_axis, 8: put_along_axis on the broadcast.
// 9: einsum. 10: lu. 11: reversed complex64 slice on the CPU. 12: norm_l2, 13: "fro" norm of complex64.
// 14: save complex64, 15: save float64.
// FORM: stock_edges_1369 seeds=0 rank=0..0 param=0..15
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

// FORM: diff_op seeds=1 rank=2..3 param=0..7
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

// FORM: flip_op seeds=1 rank=1..3 param=0..8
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

// FORM: matrix_transpose_op seeds=1 rank=2..4 param=0,1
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

// FORM: atleast_op seeds=1 rank=1..3 param=0..8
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

// FORM: tri_op seeds=0 rank=2..2 param=0,8..12,20,30,31
static void f_tri_op(const row *r) {
    note_input(r,r->dt);
    if(r->param==30) RUN_EMPTY(mlx_tri(&y,0,4,0,r->dt,s));
    else if(r->param==31) RUN_EMPTY(mlx_tri(&y,-2,4,0,r->dt,s));
    else RUN(mlx_tri(&y,r->dims[0],r->dims[1],r->param-10,r->dt,s));
}

// FORM: diag_op seeds=1 rank=1..2 param=8..12,30..33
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

// FORM: diagonal_op seeds=1 rank=2..3 param=0..6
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

// FORM: trace_op seeds=1 rank=2..3 param=0..5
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

// mlx_moveaxis: param 0 moves axis 0 to 2, param 1 moves -1 to 0, param 2 names one axis twice.
// FORM: moveaxis seeds=1 rank=3..3 param=0..2
static void f_moveaxis(const row *r) {
    static const int from[]={0,-1,1},to[]={2,0,-2};
    mlx_array x=in(r,0);
    RUN(mlx_moveaxis(&y,x,from[r->param],to[r->param],s));
    release(x);
}

// Complex64 vecdot, flip, and sum (#1468): param 0..15.
// FORM: c64_vecdot_flip seeds=0 rank=0..0 param=0..15
static void f_c64_vecdot_flip(const row *r) {
    int p=r->param;
    static const float av[12]={1.0f,2.0f, -2.0f,0.5f, 3.5f,-1.0f, 0.5f,4.0f, -1.5f,1.0f, 2.0f,-3.0f};
    static const float bv[12]={-0.5f,1.0f, 1.5f,-2.5f, 2.0f,0.5f, -1.0f,2.0f, 3.0f,-0.5f, 0.25f,1.5f};
    static const float rf[6]={-0.5f, 1.5f, 2.0f, -1.0f, 3.0f, 0.25f};
    if(p==0) {
        mlx_array a=mlx_array_new_data(av,(int[]){6},1,MLX_COMPLEX64);
        mlx_array b=mlx_array_new_data(bv,(int[]){6},1,MLX_COMPLEX64);
        RUN(mlx_vecdot(&y,a,b,-1,s));
        release(a); release(b);
    } else if(p==1 || p==2 || p==6) {
        mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
        mlx_array b=mlx_array_new_data(bv,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_vecdot(&y,a,b,p==1 ? 0 : (p==2 ? 1 : -1),p==6 ? cpu_s : s));
        release(a); release(b);
    } else if(p==3) {
        mlx_array a=mlx_array_new_data(av,(int[]){2,1,3},3,MLX_COMPLEX64);
        mlx_array b=mlx_array_new_data(bv,(int[]){1,2,3},3,MLX_COMPLEX64);
        RUN(mlx_vecdot(&y,a,b,-1,s));
        release(a); release(b);
    } else if(p==4 || p==5) {
        mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
        mlx_array bf=mlx_array_new_data(rf,(int[]){2,3},2,MLX_FLOAT32);
        if(p==4) RUN(mlx_vecdot(&y,a,bf,-1,s));
        else RUN(mlx_vecdot(&y,bf,a,-1,s));
        release(a); release(bf);
    } else if(p>=7 && p<=10) {
        mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
        if(p==7) RUN(mlx_flip(&y,a,s));
        else if(p==8) RUN(mlx_flip_axis(&y,a,0,s));
        else if(p==9) RUN(mlx_flip_axes(&y,a,(int[]){0,1},2,s));
        else RUN(mlx_flip(&y,a,cpu_s));
        release(a);
    } else if(p==14) {
        float *big=malloc(4096*2*sizeof(float));
        for(int i=0;i<4096;i++) {
            big[2*i]=(float)((i%17)-8)*0.25f;
            big[2*i+1]=(float)(((i*3)%19)-9)*0.25f;
        }
        mlx_array a=mlx_array_new_data(big,(int[]){4096},1,MLX_COMPLEX64);
        free(big);
        RUN(mlx_sum(&y,a,false,s));
        release(a);
    } else {
        mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
        if(p==11) RUN(mlx_sum(&y,a,false,s));
        else if(p==12) RUN(mlx_sum_axis(&y,a,1,false,s));
        else if(p==13) RUN(mlx_sum_axis(&y,a,0,true,s));
        else RUN(mlx_sum(&y,a,false,cpu_s));
        release(a);
    }
}

// mlx_pad / mlx_pad_symmetric reflect and symmetric modes (#1468): param 0..8.
// FORM: pad_reflect_1468 seeds=1 rank=1..2 param=0..8
static void f_pad_reflect_1468(const row *r) {
    int p=r->param;
    mlx_array a=in(r,0), pv=mlx_array_new_float(0.0f);
    if(p<=3) {
        int ax[1]={0}, lo[1]={p<2?1:5}, hi[1]={p<2?1:4};
        RUN(mlx_pad(&y,a,ax,1,lo,1,hi,1,pv,(p%2==0)?"reflect":"symmetric",s));
    } else if(p<=5) {
        int ax[2]={0,1}, lo[2]={1,0}, hi[2]={2,1};
        RUN(mlx_pad(&y,a,ax,2,lo,2,hi,2,pv,p==4?"reflect":"symmetric",s));
    } else if(p<=7) {
        RUN(mlx_pad_symmetric(&y,a,2,pv,p==6?"reflect":"symmetric",s));
    } else {
        int ax[1]={0}, lo[1]={2}, hi[1]={2};
        RUN(mlx_pad(&y,a,ax,1,lo,1,hi,1,pv,"reflect",s));
    }
    release(a); release(pv);
}

// FORM: c64_shape_1468 seeds=0 rank=0..0 param=0..32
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
    } else if(p==28) {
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
    } else if(p==29) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_fft_fftshift(&y,a,(int[]){0,1},2,s));
        release(a);
    } else if(p==30) {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        RUN(mlx_fft_ifftshift(&y,a,(int[]){0,1},2,s));
        release(a);
    } else if(p==31) {
        static const float pv_val[2]={1.5f,-2.25f};
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        mlx_array pv=mlx_array_new_data(pv_val,NULL,0,MLX_COMPLEX64);
        RUN(mlx_pad(&y,a,(int[]){0,1},2,(int[]){1,0},2,(int[]){0,2},2,pv,"constant",s));
        release(pv); release(a);
    } else {
        mlx_array a=mlx_array_new_data(c12,(int[]){2,3},2,MLX_COMPLEX64);
        mlx_array pv=mlx_array_new_float(0.0f);
        RUN(mlx_pad(&y,a,(int[]){0,1},2,(int[]){1,1},2,(int[]){1,1},2,pv,"edge",s));
        release(pv); release(a);
    }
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

// oMLX full-suite Class A (lazy compiled same-dtype views, empty views) and Class B3 (0 vs 1 broadcast).
// FORM: omlx_suite_edges_1369 seeds=0 rank=0..0 param=0..4
static void f_omlx_suite_edges_1369(const row *r) {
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
    }
}

// #1484: put_along_axis empty float32 indices + empty-axis shapes + int64/uint64 CPU vs GPU refusal.
// FORM: put_along_1484 seeds=0 rank=0..0 param=0..2
static void f_put_along_1484(const row *r) {
    if(r->param==0) {
        mlx_array a=mlx_array_new_data(NULL,(int[]){0},1,MLX_FLOAT32);
        mlx_array idx=mlx_array_new_data(NULL,(int[]){0},1,MLX_FLOAT32);
        mlx_array val=mlx_array_new_data(NULL,(int[]){0},1,MLX_FLOAT32);
        mlx_array out=mlx_array_new();
        OK(mlx_put_along_axis(&out,a,idx,val,0,s));
        int32_t res[2]={(int32_t)mlx_array_ndim(out), mlx_array_dim(out,0)};
        emit_ints(r->id,res,2);
        release(out); release(val); release(idx); release(a);
    } else if(r->param==1) {
        mlx_array a=mlx_array_new_data(NULL,(int[]){3,0},2,MLX_FLOAT32);
        mlx_array idx=mlx_array_new_data(NULL,(int[]){3,0},2,MLX_INT32);
        mlx_array val=mlx_array_new_data(NULL,(int[]){3,0},2,MLX_FLOAT32);
        mlx_array out=mlx_array_new();
        OK(mlx_put_along_axis(&out,a,idx,val,1,s));
        int32_t res[3]={(int32_t)mlx_array_ndim(out), mlx_array_dim(out,0), mlx_array_dim(out,1)};
        emit_ints(r->id,res,3);
        release(out); release(val); release(idx); release(a);
    } else {
        int64_t av[4]={10,20,30,40}, vv[2]={99,-77};
        int32_t iv[2]={2,0};
        mlx_array a=mlx_array_new_data(av,(int[]){4},1,MLX_INT64);
        mlx_array idx=mlx_array_new_data(iv,(int[]){2},1,MLX_INT32);
        mlx_array val=mlx_array_new_data(vv,(int[]){2},1,MLX_INT64);
        mlx_array gpu_out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int gpu_rc=mlx_put_along_axis(&gpu_out,a,idx,val,0,s);
        if(gpu_rc==0) gpu_rc=mlx_array_eval(gpu_out); // stock refuses when it evaluates
        mlx_set_error_handler(report_error,NULL,NULL);
        assert(gpu_rc!=0);
        RUN(mlx_put_along_axis(&y,a,idx,val,0,cpu_s));
        release(gpu_out); release(val); release(idx); release(a);
    }
}

// #1457 MLX port follow-up parity rows:
// 0: number_of_elements f16 single rounding (N=8283, inverted=true)
// 1: copy(broadcast_to(ones(), [64,5])) -> add(c, c)
// 2-4: abs/sign/square on bool
// 5-6: floor/ceil on int32
// 7: negative-step slice on axis 0 of [64,128] -> sum(axis=1)
// 8: slice_update full-overwrite with scalar -> add(y, y)
// 9: slice_update size-1 axis with step=5
// FORM: followups_1457 seeds=0 rank=0..0 param=0..9
static void f_followups_1457(const row *r) {
    int p=r->param;
    if(p==0) {
        mlx_array a=mlx_array_new();
        OK(mlx_zeros(&a,(int[]){8283},1,MLX_FLOAT32,s));
        RUN(mlx_number_of_elements(&y,a,(int[]){0},1,true,MLX_FLOAT16,s));
        release(a);
    } else if(p==1) {
        static const float one=1.0f;
        mlx_array sc=mlx_array_new_data(&one,NULL,0,MLX_FLOAT32), bc=mlx_array_new(), cp=mlx_array_new();
        OK(mlx_broadcast_to(&bc,sc,(int[]){64,5},2,s));
        OK(mlx_copy(&cp,bc,s));
        RUN(mlx_add(&y,cp,cp,s));
        release(cp); release(bc); release(sc);
    } else if(p>=2 && p<=4) {
        static const bool bv[5]={true,false,true,false,true};
        mlx_array a=mlx_array_new_data(bv,(int[]){5},1,MLX_BOOL);
        if(p==2) RUN(mlx_abs(&y,a,s));
        else if(p==3) RUN(mlx_sign(&y,a,s));
        else RUN(mlx_square(&y,a,s));
        release(a);
    } else if(p==5 || p==6) {
        static const int32_t iv[5]={-7,-1,0,3,42};
        mlx_array a=mlx_array_new_data(iv,(int[]){5},1,MLX_INT32);
        if(p==5) RUN(mlx_floor(&y,a,s));
        else RUN(mlx_ceil(&y,a,s));
        release(a);
    } else if(p==7) {
        mlx_array ar=mlx_array_new(), mat=mlx_array_new(), rev=mlx_array_new();
        OK(mlx_arange(&ar,0.0,64.0*128.0,1.0,MLX_FLOAT32,s));
        OK(mlx_reshape(&mat,ar,(int[]){64,128},2,s));
        OK(mlx_slice(&rev,mat,(int[]){63,0},2,(int[]){-65,128},2,(int[]){-1,1},2,s));
        RUN(mlx_sum_axis(&y,rev,1,false,s));
        release(rev); release(mat); release(ar);
    } else if(p==8) {
        static const float v=3.5f;
        mlx_array base=mlx_array_new(), upd=mlx_array_new_data(&v,NULL,0,MLX_FLOAT32), su=mlx_array_new();
        OK(mlx_zeros(&base,(int[]){4,5},2,MLX_FLOAT32,s));
        OK(mlx_slice_update(&su,base,upd,(int[]){0,0},2,(int[]){4,5},2,(int[]){1,1},2,s));
        RUN(mlx_add(&y,su,su,s));
        release(su); release(upd); release(base);
    } else {
        static const float v=2.25f;
        mlx_array base=mlx_array_new(), upd=mlx_array_new_data(&v,NULL,0,MLX_FLOAT32);
        OK(mlx_zeros(&base,(int[]){1,5},2,MLX_FLOAT32,s));
        RUN(mlx_slice_update(&y,base,upd,(int[]){0,0},2,(int[]){1,5},2,(int[]){5,1},2,s));
        release(upd); release(base);
    }
}
