// Parity forms for f64 (included via forms.inc; metadata parsed by parity.py).

// FORM: f64_binary seeds=2 rank=2..2 param=0..6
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

// FORM: f64_binary_bcast seeds=2 rank=2..2 param=-
static void f_f64_binary_bcast(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64((int[]){r->dims[0],1},2,r->seeds[0],false);
    mlx_array b=make_f64((int[]){1,r->dims[1]},2,r->seeds[1],false);
    RUN(mlx_add(&y,a,b,cpu_s));
    release(a); release(b);
}

// FORM: f64_binary_mixed seeds=2 rank=2..2 param=0,1
static void f_f64_binary_mixed(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64(r->dims,r->rank,r->seeds[0],false);
    mlx_array b=make(r->param==0?MLX_FLOAT32:MLX_INT32,r->dims,r->rank,r->seeds[1]);
    if(r->param==0) RUN(mlx_add(&y,a,b,cpu_s));
    else RUN(mlx_multiply(&y,b,a,cpu_s));
    release(a); release(b);
}

// FORM: f64_binary_special seeds=0 rank=1..1 param=0..2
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

// FORM: f64_negative seeds=1 rank=2..2 param=-
static void f_f64_negative(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64(r->dims,r->rank,r->seeds[0],false);
    RUN(mlx_negative(&y,a,cpu_s));
    release(a);
}

// FORM: f64_linspace seeds=0 rank=1..1 param=0..2
static void f_f64_linspace(const row *r) {
    note_input(r,MLX_FLOAT64);
    switch(r->param){
        case 0: RUN(mlx_linspace(&y,-1.0/3.0,3.141592653589793,r->dims[0],MLX_FLOAT64,cpu_s)); break;
        case 1: RUN(mlx_linspace_endpoint(&y,1.0/7.0,2.718281828459045,r->dims[0],false,MLX_FLOAT64,cpu_s)); break;
        case 2: RUN(mlx_linspace_endpoint(&y,1.2345678901234567,9.0,1,true,MLX_FLOAT64,cpu_s)); break;
    }
}

// FORM: f64_zeros_like seeds=1 rank=2..2 param=0..3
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

// FORM: f64_astype_from seeds=1 rank=2..2 param=dtype
static void f_f64_astype_from(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64(r->dims,r->rank,r->seeds[0],false);
    RUN(mlx_astype(&y,a,(mlx_dtype)r->param,cpu_s));
    release(a);
}

// FORM: f64_astype_to seeds=1 rank=2..2 param=-
static void f_f64_astype_to(const row *r) {
    bool fl=r->dt==MLX_FLOAT32||r->dt==MLX_FLOAT16||r->dt==MLX_BFLOAT16;
    mlx_array a=fl?make_hashed(r):in_hashed(r,0);
    RUN(mlx_astype(&y,a,MLX_FLOAT64,cpu_s));
    release(a);
}

// FORM: f64_gpu_to_f64 seeds=1 rank=2..2 param=-
static void f_f64_gpu_to_f64(const row *r) {
    mlx_array a=in(r,0),b=mlx_array_new();
    OK(mlx_add(&b,a,a,s));
    RUN(mlx_astype(&y,b,MLX_FLOAT64,cpu_s));
    release(b); release(a);
}

// FORM: f64_views seeds=2 rank=2..2 param=0..37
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
        case 28: {
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){a,a},2);
            RUN(mlx_concatenate_axis(&y,v,1,cpu_s));
            OK(mlx_vector_array_free(v));
            break;
        }
        case 29: RUN(mlx_roll(&y,a,(int[]){3},1,cpu_s)); break;
        case 30: RUN(mlx_roll_axis(&y,a,(int[]){2},1,1,cpu_s)); break;
        case 31: RUN(mlx_roll_axes(&y,a,(int[]){1,-2},2,(int[]){0,1},2,cpu_s)); break;
        case 32: RUN(mlx_fft_fftshift(&y,a,(int[]){0,1},2,cpu_s)); break;
        case 33: RUN(mlx_fft_ifftshift(&y,a,(int[]){0,1},2,cpu_s)); break;
        case 34: {
            mlx_array pv=mlx_array_new_double(9.5);
            RUN(mlx_pad(&y,a,(int[]){0,1},2,(int[]){1,0},2,(int[]){0,2},2,pv,"constant",cpu_s));
            release(pv);
            break;
        }
        case 35: {
            mlx_array pv=mlx_array_new_double(0.0);
            RUN(mlx_pad(&y,a,(int[]){0,1},2,(int[]){1,2},2,(int[]){2,1},2,pv,"edge",cpu_s));
            release(pv);
            break;
        }
        case 36: RUN(mlx_fft_fftn(&y,a,(int[]){6,8},2,(int[]){0,1},2,MLX_FFT_NORM_BACKWARD,cpu_s)); break;
        case 37: RUN(mlx_fft_rfftn(&y,a,(int[]){6,8},2,(int[]){0,1},2,MLX_FFT_NORM_BACKWARD,cpu_s)); break;
    }
    release(a);
}

// FORM: f64_scalars seeds=0 rank=0..0 param=-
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

// FORM: f64_load seeds=1 rank=2..2 param=-
static void f_f64_load(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[6]={1.5,-2.25,3.0,4.5,-5.0,6.25};
    char path[96];
    write_f64_npy_tmp(path,sizeof path,"load",vals,2,3);
    RUN(mlx_load(&y,path,cpu_s));
    OK(remove(path));
}

// FORM: f64_gpu_refusals seeds=1 rank=2..2 param=-
static void f_f64_gpu_refusals(const row *r) {
    mlx_array a=make_f64((int[]){3,4},2,11,false);
    mlx_array b=make_f64((int[]){3,4},2,17,false);
    mlx_array sq2=make_f64((int[]){2,2},2,19,false);
    mlx_array col=make_f64((int[]){3,1},2,11,false);
    mlx_array sq=make_f64((int[]){1,3,1,4},4,11,false);
    mlx_array sc=mlx_array_new_double(2.5);
    mlx_array lo=mlx_array_new_double(-1.0);
    mlx_array hi=mlx_array_new_double(1.0);
    mlx_array cond=mlx_array_new_data((bool[]){true,false,true,false,false,true,false,true,true,true,false,false},(int[]){3,4},2,MLX_BOOL);
    mlx_array idx=mlx_array_new_data((int32_t[]){0,1},(int[]){2},1,MLX_INT32);
    mlx_array c1_x=make_f64((int[]){1,4,2},3,23,false);
    mlx_array c1_w=make_f64((int[]){2,2,2},3,29,false);
    mlx_array c2_x=make_f64((int[]){1,4,4,2},4,31,false);
    mlx_array c2_w=make_f64((int[]){2,2,2,2},4,37,false);
    mlx_array c3_x=make_f64((int[]){1,3,3,3,2},5,41,false);
    mlx_array c3_w=make_f64((int[]){2,2,2,2,2},5,43,false);
    mlx_array rkey=mlx_array_new();
    OK(mlx_random_key(&rkey,7));
    mlx_array f32=in(r,0),out=mlx_array_new();
    mlx_array u64_cast=mlx_array_new();
    OK(mlx_astype(&u64_cast,f32,MLX_UINT64,s));
    const double npy_vals[6]={1.5,-2.25,3.0,4.5,-5.0,6.25};
    char npy_path[96];
    write_f64_npy_tmp(npy_path,sizeof npy_path,"gpu_refuse",npy_vals,2,3);
    g_f64_gpu_msg_hit=0;
    mlx_set_error_handler(count_f64_gpu_error,NULL,NULL);
    mlx_vector_array bvin=mlx_vector_array_new_data((mlx_array[]){col,a},2);
    mlx_vector_array catvin=mlx_vector_array_new_data((mlx_array[]){a,b},2);
    mlx_vector_array gidx=mlx_vector_array_new_data((mlx_array[]){idx},1);
    mlx_vector_array bvout=mlx_vector_array_new();
    mlx_optional_float no_opt={0};
    mlx_array u8=mlx_array_new_data((uint8_t[]){0x38,0x39,0x7E,0x7F},(int[]){4},1,MLX_UINT8);
    mlx_array q4=make_f64((int[]){1,1,2,4},4,11,false);
    mlx_optional_dtype no_dt={0};
    mlx_array v1=make_f64((int[]){4},1,11,false);
    mlx_array idx2=mlx_array_new_data((int32_t[]){0,1,2,0,1,2,0,1,2,0,1,2},(int[]){3,4},2,MLX_INT32);
    mlx_array m2=mlx_array_new_data((bool[]){1,0,1,0, 0,1,0,1, 1,1,0,0},(int[]){3,4},2,MLX_BOOL);
    mlx_array ms_src=make_f64((int[]){12},1,13,false);
    mlx_array st1=mlx_array_new_data((int32_t[]){1},(int[]){1},1,MLX_INT32);
    mlx_array upd24=make_f64((int[]){2,4},2,15,false);
    mlx_array sc_upd=make_f64((int[]){2,1,4},3,17,false);
    mlx_array segs=mlx_array_new_data((int32_t[]){0,3},(int[]){1,2},2,MLX_INT32);
    mlx_array sc_half=mlx_array_new_double(0.5);
    mlx_array st0=mlx_array_new_int(0);
    mlx_array no_arr=mlx_array_new();
    mlx_array dq_w=mlx_array_new_data((uint32_t[]){0x01234567u,0x89abcdefu,0x11223344u,0x55667788u},(int[]){1,4},2,MLX_UINT32);
    mlx_array dq_s=mlx_array_new_data((float[]){0.25f},(int[]){1,1},2,MLX_FLOAT32);
    mlx_array dq_b=mlx_array_new_data((float[]){-0.5f},(int[]){1,1},2,MLX_FLOAT32);
    mlx_optional_float rope_base={10000.f,true};
    mlx_optional_int dq_gs={32,true}, dq_bits={4,true};
    mlx_optional_dtype opt_f64={MLX_FLOAT64,true};
    int32_t refused[241];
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
    refused[48]=check_f64_gpu_refused(mlx_concatenate_axis(&out,catvin,0,s));
    refused[49]=check_f64_gpu_refused(mlx_roll(&out,a,(int[]){1},1,s));
    refused[50]=check_f64_gpu_refused(mlx_roll_axis(&out,a,(int[]){1},1,0,s));
    refused[51]=check_f64_gpu_refused(mlx_roll_axes(&out,a,(int[]){1},1,(int[]){0},1,s));
    refused[52]=check_f64_gpu_refused(mlx_fft_fftshift(&out,a,(int[]){0},1,s));
    refused[53]=check_f64_gpu_refused(mlx_fft_ifftshift(&out,a,(int[]){0},1,s));
    refused[54]=check_f64_gpu_refused(mlx_pad(&out,a,(int[]){0},1,(int[]){1},1,(int[]){1},1,sc,"constant",s));
    refused[55]=check_f64_gpu_refused(mlx_abs(&out,a,s));
    refused[56]=check_f64_gpu_refused(mlx_exp(&out,a,s));
    refused[57]=check_f64_gpu_refused(mlx_sin(&out,a,s));
    refused[58]=check_f64_gpu_refused(mlx_cos(&out,a,s));
    refused[59]=check_f64_gpu_refused(mlx_erf(&out,a,s));
    refused[60]=check_f64_gpu_refused(mlx_erfinv(&out,a,s));
    refused[61]=check_f64_gpu_refused(mlx_isnan(&out,a,s));
    refused[62]=check_f64_gpu_refused(mlx_isposinf(&out,a,s));
    refused[63]=check_f64_gpu_refused(mlx_isneginf(&out,a,s));
    refused[64]=check_f64_gpu_refused(mlx_isinf(&out,a,s));
    refused[65]=check_f64_gpu_refused(mlx_equal(&out,a,b,s));
    refused[66]=check_f64_gpu_refused(mlx_not_equal(&out,a,b,s));
    refused[67]=check_f64_gpu_refused(mlx_less(&out,a,b,s));
    refused[68]=check_f64_gpu_refused(mlx_less_equal(&out,a,b,s));
    refused[69]=check_f64_gpu_refused(mlx_greater(&out,a,b,s));
    refused[70]=check_f64_gpu_refused(mlx_greater_equal(&out,a,b,s));
    refused[71]=check_f64_gpu_refused(mlx_array_equal(&out,a,b,false,s));
    refused[72]=check_f64_gpu_refused(mlx_isclose(&out,a,b,1e-5,1e-8,false,s));
    refused[73]=check_f64_gpu_refused(mlx_allclose(&out,a,b,1e-5,1e-8,false,s));
    refused[74]=check_f64_gpu_refused(mlx_where(&out,cond,a,b,s));
    refused[75]=check_f64_gpu_refused(mlx_clip(&out,a,lo,hi,s));
    refused[76]=check_f64_gpu_refused(mlx_nan_to_num(&out,a,0.0f,no_opt,no_opt,s));
    refused[77]=check_f64_gpu_refused(mlx_eye(&out,3,3,0,MLX_FLOAT64,s));
    refused[78]=check_f64_gpu_refused(mlx_tril(&out,sq2,0,s));
    refused[79]=check_f64_gpu_refused(mlx_triu(&out,sq2,0,s));
    refused[80]=check_f64_gpu_refused(mlx_diag(&out,sq2,0,s));
    refused[81]=check_f64_gpu_refused(mlx_diagonal(&out,sq2,0,0,1,s));
    refused[82]=check_f64_gpu_refused(mlx_stack_axis(&out,catvin,0,s));
    refused[83]=check_f64_gpu_refused(mlx_take_axis(&out,a,idx,0,s));
    refused[84]=check_f64_gpu_refused(mlx_matmul(&out,sq2,sq2,s));
    refused[85]=check_f64_gpu_refused(mlx_conv1d(&out,c1_x,c1_w,1,0,1,1,s));
    refused[86]=check_f64_gpu_refused(mlx_conv2d(&out,c2_x,c2_w,1,1,0,0,1,1,1,s));
    refused[87]=check_f64_gpu_refused(mlx_conv3d(&out,c3_x,c3_w,1,1,1,0,0,0,1,1,1,1,s));
    refused[88]=check_f64_gpu_refused(mlx_conv_general(&out,c2_x,c2_w,(int[]){1,1},2,(int[]){0,0},2,(int[]){0,0},2,(int[]){1,1},2,(int[]){1,1},2,1,false,s));
    refused[89]=check_f64_gpu_refused(mlx_random_uniform(&out,lo,hi,(int[]){4},1,MLX_FLOAT64,rkey,s));
    refused[90]=check_f64_gpu_refused(mlx_random_truncated_normal(&out,lo,hi,(int[]){4},1,MLX_FLOAT64,rkey,s));
    refused[91]=check_f64_gpu_refused(mlx_gather(&out,a,gidx,(int[]){0},1,(int[]){1,4},2,s));
    refused[92]=check_f64_gpu_refused(mlx_to_fp8(&out,a,s));
    refused[93]=check_f64_gpu_refused(mlx_from_fp8(&out,u8,MLX_FLOAT64,s));
    refused[94]=check_f64_gpu_refused(mlx_softmax_axes(&out,a,(int[]){1},1,true,s));
#ifdef OLD_SDPA
    refused[95]=check_f64_gpu_refused(mlx_fast_scaled_dot_product_attention(&out,q4,q4,q4,0.5f,"",none,none,false,s));
#else
    refused[95]=check_f64_gpu_refused(mlx_fast_scaled_dot_product_attention(&out,q4,q4,q4,0.5f,-1,"",none,none,false,s));
#endif
    refused[96]=check_f64_gpu_refused(mlx_log(&out,a,s));
    refused[97]=check_f64_gpu_refused(mlx_sqrt(&out,a,s));
    refused[98]=check_f64_gpu_refused(mlx_square(&out,a,s));
    refused[99]=check_f64_gpu_refused(mlx_sum(&out,a,false,s));
    refused[100]=check_f64_gpu_refused(mlx_sum_axis(&out,a,0,false,s));
    refused[101]=check_f64_gpu_refused(mlx_sum_axes(&out,a,(int[]){0,1},2,false,s));
    refused[102]=check_f64_gpu_refused(mlx_prod(&out,a,false,s));
    refused[103]=check_f64_gpu_refused(mlx_prod_axis(&out,a,0,false,s));
    refused[104]=check_f64_gpu_refused(mlx_prod_axes(&out,a,(int[]){0,1},2,false,s));
    refused[105]=check_f64_gpu_refused(mlx_max(&out,a,false,s));
    refused[106]=check_f64_gpu_refused(mlx_max_axis(&out,a,0,false,s));
    refused[107]=check_f64_gpu_refused(mlx_max_axes(&out,a,(int[]){0,1},2,false,s));
    refused[108]=check_f64_gpu_refused(mlx_min(&out,a,false,s));
    refused[109]=check_f64_gpu_refused(mlx_min_axis(&out,a,0,false,s));
    refused[110]=check_f64_gpu_refused(mlx_min_axes(&out,a,(int[]){0,1},2,false,s));
    refused[111]=check_f64_gpu_refused(mlx_all(&out,a,false,s));
    refused[112]=check_f64_gpu_refused(mlx_all_axis(&out,a,0,false,s));
    refused[113]=check_f64_gpu_refused(mlx_all_axes(&out,a,(int[]){0,1},2,false,s));
    refused[114]=check_f64_gpu_refused(mlx_any(&out,a,false,s));
    refused[115]=check_f64_gpu_refused(mlx_any_axis(&out,a,0,false,s));
    refused[116]=check_f64_gpu_refused(mlx_any_axes(&out,a,(int[]){0,1},2,false,s));
    refused[117]=check_f64_gpu_refused(mlx_mean(&out,a,false,s));
    refused[118]=check_f64_gpu_refused(mlx_mean_axis(&out,a,0,false,s));
    refused[119]=check_f64_gpu_refused(mlx_mean_axes(&out,a,(int[]){0,1},2,false,s));
    refused[120]=check_f64_gpu_refused(mlx_var(&out,a,false,0,s));
    refused[121]=check_f64_gpu_refused(mlx_var_axis(&out,a,0,false,1,s));
    refused[122]=check_f64_gpu_refused(mlx_var_axes(&out,a,(int[]){0,1},2,false,0,s));
    refused[123]=check_f64_gpu_refused(mlx_std(&out,a,false,0,s));
    refused[124]=check_f64_gpu_refused(mlx_std_axis(&out,a,0,false,1,s));
    refused[125]=check_f64_gpu_refused(mlx_std_axes(&out,a,(int[]){0,1},2,false,0,s));
    refused[126]=check_f64_gpu_refused(mlx_logsumexp(&out,a,false,s));
    refused[127]=check_f64_gpu_refused(mlx_logsumexp_axis(&out,a,0,false,s));
    refused[128]=check_f64_gpu_refused(mlx_logsumexp_axes(&out,a,(int[]){0,1},2,false,s));
    refused[129]=check_f64_gpu_refused(mlx_argmax(&out,a,false,s));
    refused[130]=check_f64_gpu_refused(mlx_argmax_axis(&out,a,0,false,s));
    refused[131]=check_f64_gpu_refused(mlx_argmin(&out,a,false,s));
    refused[132]=check_f64_gpu_refused(mlx_argmin_axis(&out,a,0,false,s));
    refused[133]=check_f64_gpu_refused(mlx_cumsum(&out,a,false,true,no_dt,s));
    refused[134]=check_f64_gpu_refused(mlx_cumsum_axis(&out,a,0,false,true,no_dt,s));
    refused[135]=check_f64_gpu_refused(mlx_cumprod(&out,a,false,true,no_dt,s));
    refused[136]=check_f64_gpu_refused(mlx_cumprod_axis(&out,a,0,false,true,no_dt,s));
    refused[137]=check_f64_gpu_refused(mlx_cummax(&out,a,false,true,s));
    refused[138]=check_f64_gpu_refused(mlx_cummax_axis(&out,a,0,false,true,s));
    refused[139]=check_f64_gpu_refused(mlx_cummin(&out,a,false,true,s));
    refused[140]=check_f64_gpu_refused(mlx_cummin_axis(&out,a,0,false,true,s));
    refused[141]=check_f64_gpu_refused(mlx_logcumsumexp(&out,a,false,true,s));
    refused[142]=check_f64_gpu_refused(mlx_logcumsumexp_axis(&out,a,0,false,true,s));
    refused[143]=check_f64_gpu_refused(mlx_sort(&out,a,s));
    refused[144]=check_f64_gpu_refused(mlx_sort_axis(&out,a,0,s));
    refused[145]=check_f64_gpu_refused(mlx_argsort(&out,a,s));
    refused[146]=check_f64_gpu_refused(mlx_argsort_axis(&out,a,0,s));
    refused[147]=check_f64_gpu_refused(mlx_partition(&out,a,1,s));
    refused[148]=check_f64_gpu_refused(mlx_partition_axis(&out,a,1,0,s));
    refused[149]=check_f64_gpu_refused(mlx_argpartition(&out,a,1,s));
    refused[150]=check_f64_gpu_refused(mlx_argpartition_axis(&out,a,1,0,s));
    refused[151]=check_f64_gpu_refused(mlx_topk(&out,a,1,s));
    refused[152]=check_f64_gpu_refused(mlx_topk_axis(&out,a,1,0,s));
    refused[153]=check_f64_gpu_refused(mlx_median(&out,a,false,s));
    refused[154]=check_f64_gpu_refused(mlx_median_axis(&out,a,0,false,s));
    refused[155]=check_f64_gpu_refused(mlx_median_axes(&out,a,(int[]){0,1},2,false,s));
    refused[156]=check_f64_gpu_refused(mlx_softmax(&out,a,false,s));
    refused[157]=check_f64_gpu_refused(mlx_softmax_axis(&out,a,0,false,s));
    refused[158]=check_f64_gpu_refused(mlx_ones(&out,(int[]){3,4},2,MLX_FLOAT64,s));
    refused[159]=check_f64_gpu_refused(mlx_ones_like(&out,a,s));
    refused[160]=check_f64_gpu_refused(mlx_ones_like_dtype(&out,f32,MLX_FLOAT64,s));
    refused[161]=check_f64_gpu_refused(mlx_tri(&out,3,4,0,MLX_FLOAT64,s));
    refused[162]=check_f64_gpu_refused(mlx_arange(&out,0.0,4.0,1.0,MLX_FLOAT64,s));
    refused[163]=check_f64_gpu_refused(mlx_degrees(&out,a,s));
    refused[164]=check_f64_gpu_refused(mlx_radians(&out,a,s));
    refused[165]=check_f64_gpu_refused(mlx_reciprocal(&out,a,s));
    refused[166]=check_f64_gpu_refused(mlx_isfinite(&out,a,s));
    refused[167]=check_f64_gpu_refused(mlx_logical_not(&out,a,s));
    refused[168]=check_f64_gpu_refused(mlx_outer(&out,v1,v1,s));
    refused[169]=check_f64_gpu_refused(mlx_trace(&out,sq2,s));
    refused[170]=check_f64_gpu_refused(mlx_trace_axes(&out,sq2,0,0,1,MLX_FLOAT64,s));
    refused[171]=check_f64_gpu_refused(mlx_arccos(&out,a,s));
    refused[172]=check_f64_gpu_refused(mlx_arccosh(&out,a,s));
    refused[173]=check_f64_gpu_refused(mlx_arcsin(&out,a,s));
    refused[174]=check_f64_gpu_refused(mlx_arcsinh(&out,a,s));
    refused[175]=check_f64_gpu_refused(mlx_arctan(&out,a,s));
    refused[176]=check_f64_gpu_refused(mlx_arctanh(&out,a,s));
    refused[177]=check_f64_gpu_refused(mlx_ceil(&out,a,s));
    refused[178]=check_f64_gpu_refused(mlx_cosh(&out,a,s));
    refused[179]=check_f64_gpu_refused(mlx_expm1(&out,a,s));
    refused[180]=check_f64_gpu_refused(mlx_floor(&out,a,s));
    refused[181]=check_f64_gpu_refused(mlx_log10(&out,a,s));
    refused[182]=check_f64_gpu_refused(mlx_log1p(&out,a,s));
    refused[183]=check_f64_gpu_refused(mlx_log2(&out,a,s));
    refused[184]=check_f64_gpu_refused(mlx_round(&out,a,0,s));
    refused[185]=check_f64_gpu_refused(mlx_rsqrt(&out,a,s));
    refused[186]=check_f64_gpu_refused(mlx_sigmoid(&out,a,s));
    refused[187]=check_f64_gpu_refused(mlx_sign(&out,a,s));
    refused[188]=check_f64_gpu_refused(mlx_sinh(&out,a,s));
    refused[189]=check_f64_gpu_refused(mlx_tan(&out,a,s));
    refused[190]=check_f64_gpu_refused(mlx_tanh(&out,a,s));
    refused[191]=check_f64_gpu_refused(mlx_trunc(&out,a,s));
    refused[192]=check_f64_gpu_refused(mlx_arctan2(&out,a,b,s));
    refused[193]=check_f64_gpu_refused(mlx_floor_divide(&out,a,b,s));
    refused[194]=check_f64_gpu_refused(mlx_remainder(&out,a,b,s));
    refused[195]=check_f64_gpu_refused(mlx_divmod(&bvout,a,b,s));
    refused[196]=check_f64_gpu_refused(mlx_logaddexp(&out,a,b,s));
    refused[197]=check_f64_gpu_refused(mlx_logical_and(&out,a,b,s));
    refused[198]=check_f64_gpu_refused(mlx_logical_or(&out,a,b,s));
    refused[199]=check_f64_gpu_refused(mlx_logical_xor(&out,a,b,s));
    refused[200]=check_f64_gpu_refused(mlx_addmm(&out,sq2,sq2,sq2,1.0f,1.0f,s));
    refused[201]=check_f64_gpu_refused(mlx_repeat(&out,a,2,s));
    refused[202]=check_f64_gpu_refused(mlx_repeat_axis(&out,a,2,0,s));
    refused[203]=check_f64_gpu_refused(mlx_tile(&out,a,(int[]){2,1},2,s));
    refused[204]=check_f64_gpu_refused(mlx_diff(&out,a,1,1,s));
    refused[205]=check_f64_gpu_refused(mlx_take(&out,a,idx,s));
    refused[206]=check_f64_gpu_refused(mlx_take_along_axis(&out,a,idx2,0,s));
    refused[207]=check_f64_gpu_refused(mlx_searchsorted(&out,v1,v1,"left",s));
    refused[208]=check_f64_gpu_refused(mlx_full(&out,(int[]){3,4},2,sc,MLX_FLOAT32,s));
    refused[209]=check_f64_gpu_refused(mlx_put_along_axis(&out,a,idx2,a,0,s));
    refused[210]=check_f64_gpu_refused(mlx_masked_scatter(&out,a,m2,ms_src,s));
    refused[211]=check_f64_gpu_refused(mlx_slice_dynamic(&out,a,st1,(int[]){0},1,(int[]){2,4},2,s));
    refused[212]=check_f64_gpu_refused(mlx_slice_update(&out,a,upd24,(int[]){0,0},2,(int[]){2,4},2,(int[]){1,1},2,s));
    refused[213]=check_f64_gpu_refused(mlx_slice_update_dynamic(&out,a,upd24,st1,(int[]){0},1,s));
    refused[214]=check_f64_gpu_refused(mlx_slice_update_add(&out,a,a,(int[]){0,0},2,(int[]){3,4},2,(int[]){1,1},2,s));
    refused[215]=check_f64_gpu_refused(mlx_slice_update_max(&out,a,a,(int[]){0,0},2,(int[]){3,4},2,(int[]){1,1},2,s));
    refused[216]=check_f64_gpu_refused(mlx_slice_update_min(&out,a,a,(int[]){0,0},2,(int[]){3,4},2,(int[]){1,1},2,s));
    refused[217]=check_f64_gpu_refused(mlx_slice_update_prod(&out,a,a,(int[]){0,0},2,(int[]){3,4},2,(int[]){1,1},2,s));
    refused[218]=check_f64_gpu_refused(mlx_scatter(&out,a,gidx,sc_upd,(int[]){0},1,s));
    refused[219]=check_f64_gpu_refused(mlx_scatter_add(&out,a,gidx,sc_upd,(int[]){0},1,s));
    refused[220]=check_f64_gpu_refused(mlx_scatter_add_axis(&out,a,idx2,a,0,s));
    refused[221]=check_f64_gpu_refused(mlx_scatter_max(&out,a,gidx,sc_upd,(int[]){0},1,s));
    refused[222]=check_f64_gpu_refused(mlx_scatter_min(&out,a,gidx,sc_upd,(int[]){0},1,s));
    refused[223]=check_f64_gpu_refused(mlx_scatter_prod(&out,a,gidx,sc_upd,(int[]){0},1,s));
    refused[224]=check_f64_gpu_refused(mlx_conv_transpose1d(&out,c1_x,c1_w,1,0,1,0,1,s));
    refused[225]=check_f64_gpu_refused(mlx_conv_transpose2d(&out,c2_x,c2_w,1,1,0,0,1,1,0,0,1,s));
    refused[226]=check_f64_gpu_refused(mlx_conv_transpose3d(&out,c3_x,c3_w,1,1,1,0,0,0,1,1,1,0,0,0,1,s));
    refused[227]=check_f64_gpu_refused(mlx_segmented_mm(&out,sq2,sq2,segs,s));
    refused[228]=check_f64_gpu_refused(mlx_random_normal(&out,(int[]){3,4},2,MLX_FLOAT64,0.f,1.f,rkey,s));
    refused[229]=check_f64_gpu_refused(mlx_random_normal_broadcast(&out,(int[]){3,4},2,MLX_FLOAT64,sc,sc,rkey,s));
    refused[230]=check_f64_gpu_refused(mlx_random_laplace(&out,(int[]){3,4},2,MLX_FLOAT64,0.f,1.f,rkey,s));
    refused[231]=check_f64_gpu_refused(mlx_random_gumbel(&out,(int[]){3,4},2,MLX_FLOAT64,rkey,s));
    refused[232]=check_f64_gpu_refused(mlx_random_bernoulli(&out,sc_half,(int[]){3,4},2,rkey,s));
    refused[233]=check_f64_gpu_refused(mlx_random_categorical(&out,a,-1,rkey,s));
    refused[234]=check_f64_gpu_refused(mlx_random_categorical_num_samples(&out,a,-1,2,rkey,s));
    refused[235]=check_f64_gpu_refused(mlx_random_categorical_shape(&out,a,-1,(int[]){2,3},2,rkey,s));
    refused[236]=check_f64_gpu_refused(mlx_fast_rms_norm(&out,a,v1,1e-5f,s));
    refused[237]=check_f64_gpu_refused(mlx_fast_layer_norm(&out,a,v1,v1,1e-5f,s));
    refused[238]=check_f64_gpu_refused(mlx_fast_rope(&out,q4,4,false,rope_base,1.f,0,no_arr,s));
    refused[239]=check_f64_gpu_refused(mlx_fast_rope_dynamic(&out,q4,4,false,rope_base,1.f,st0,no_arr,s));
    refused[240]=check_f64_gpu_refused(mlx_dequantize(&out,dq_w,dq_s,dq_b,dq_gs,dq_bits,"affine",no_arr,opt_f64,s));
    mlx_set_error_handler(report_error,NULL,NULL);
    OK(remove(npy_path));
    emit_ints(r->id,refused,241);
    release(dq_b); release(dq_s); release(dq_w); release(no_arr); release(st0); release(sc_half);
    release(segs); release(sc_upd); release(upd24); release(st1); release(ms_src); release(m2);
    release(idx2); release(v1); release(u8); release(q4);
    mlx_vector_array_free(bvout); mlx_vector_array_free(gidx); mlx_vector_array_free(catvin); mlx_vector_array_free(bvin);
    release(u64_cast); release(out); release(f32); release(rkey);
    release(c3_w); release(c3_x); release(c2_w); release(c2_x); release(c1_w); release(c1_x);
    release(idx); release(cond); release(hi); release(lo); release(sc); release(sq); release(col); release(sq2); release(a); release(b);
}

// FORM: f64_device_refusals seeds=1 rank=2..2 param=-
static void f_f64_device_refusals(const row *r) {
    mlx_array a=make_f64((int[]){3,4},2,11,false);
    mlx_array empty_f64=mlx_array_new_data(NULL,(int[]){0,4},2,MLX_FLOAT64);
    mlx_array f32=in(r,0),out=mlx_array_new();
    mlx_vector_array gidx_f64=mlx_vector_array_new_data((mlx_array[]){a},1);
    mlx_array i32_idx=mlx_array_new_data((int32_t[]){0},(int[]){1},1,MLX_INT32);
    mlx_vector_array gidx_i32=mlx_vector_array_new_data((mlx_array[]){i32_idx},1);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[6];
    refused[0]=mlx_isfinite(&out,a,s)!=0;
    refused[1]=mlx_bitwise_invert(&out,a,cpu_s)!=0;
    refused[2]=mlx_bitwise_invert(&out,a,s)!=0;
    refused[3]=mlx_gather(&out,f32,gidx_f64,(int[]){0},1,(int[]){1,4},2,cpu_s)!=0;
    refused[4]=mlx_gather(&out,empty_f64,gidx_i32,(int[]){0},1,(int[]){1,4},2,s)!=0;
    refused[5]=mlx_sum(&out,a,false,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,6);
    mlx_vector_array_free(gidx_i32); release(i32_idx); mlx_vector_array_free(gidx_f64);
    release(out); release(f32); release(empty_f64); release(a);
}

// FORM: f64_full_pad seeds=1 rank=1..1 param=0..2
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

// FORM: f64_item_raw seeds=0 rank=0..0 param=-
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

// FORM: f64_meta seeds=1 rank=2..2 param=-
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

// FORM: f64_astype_oor seeds=0 rank=1..1 param=dtype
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

// FORM: f64_maxmin_tail seeds=0 rank=1..1 param=0..3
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

// FORM: f64_power_layout seeds=2 rank=2..3 param=0..6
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

// FORM: f64_astype_bf16_round seeds=0 rank=1..1 param=-
static void f_f64_astype_bf16_round(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[8]={
        1.0117187490686774, -1.0117187490686774, 0x1.01p0, 0x1.0100008p0,
        0x1.00ffff8p0, 3.3895313892515355e38, -0.0, (double)NAN};
    mlx_array a=mlx_array_new_data(vals,(int[]){8},1,MLX_FLOAT64);
    RUN(mlx_astype(&y,a,MLX_BFLOAT16,cpu_s));
    release(a);
}

// #1703: float64 -NaN / payload NaN cast to bfloat16 must match stock's host 0x7FC0.
// FORM: f64_astype_bf16_neg_nan seeds=0 rank=1..1 param=-
static void f_f64_astype_bf16_neg_nan(const row *r) {
    note_input(r,MLX_FLOAT64);
    const uint64_t raw[4]={
        0xfff8000000000000ULL, // -qNaN
        0xfff8000000001234ULL, // -qNaN with payload
        0x7ff0000000000001ULL, // +sNaN
        0x7ff8000000000000ULL, // +qNaN
    };
    double vals[4];
    memcpy(vals,raw,sizeof vals);
    mlx_array a=mlx_array_new_data(vals,(int[]){4},1,MLX_FLOAT64);
    RUN(mlx_astype(&y,a,MLX_BFLOAT16,cpu_s));
    release(a);
}

// #1703: compare stock float64->integer casts at 1e10, -1e10, 2^31, NaN for every writeElemFromF64 caller.
// FORM: f64_astype4_int_edge seeds=0 rank=1..1 param=dtype
static void f_f64_astype4_int_edge(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[4]={1e10,-1e10,2147483648.0,(double)NAN};
    mlx_array a=mlx_array_new_data(vals,(int[]){4},1,MLX_FLOAT64);
    RUN(mlx_astype(&y,a,(mlx_dtype)r->param,cpu_s));
    release(a);
}

// FORM: f64_astype5_int_edge seeds=0 rank=1..1 param=dtype
static void f_f64_astype5_int_edge(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[5]={1e10,-1e10,2147483648.0,(double)NAN,1e10};
    mlx_array a=mlx_array_new_data(vals,(int[]){5},1,MLX_FLOAT64);
    RUN(mlx_astype(&y,a,(mlx_dtype)r->param,cpu_s));
    release(a);
}

// 7 elements with out-of-range values at offsets 4, 5, 6 to distinguish NEON width 4 (8/16-bit) vs width 2 (32-bit).
// FORM: f64_astype7_int_edge seeds=0 rank=1..1 param=dtype
static void f_f64_astype7_int_edge(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[7]={1e10,-1e10,2147483648.0,(double)NAN,1e10,-1e10,2147483648.0};
    mlx_array a=mlx_array_new_data(vals,(int[]){7},1,MLX_FLOAT64);
    RUN(mlx_astype(&y,a,(mlx_dtype)r->param,cpu_s));
    release(a);
}

// Broadcast 1-element f64 to (4,): contiguous with data_size=1 -> stock uses scalar cast for all 4 elements.
// FORM: f64_astype_bcast_int_edge seeds=0 rank=1..1 param=dtype
static void f_f64_astype_bcast_int_edge(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double v[1]={1e10};
    mlx_array a=mlx_array_new_data(v,(int[]){1},1,MLX_FLOAT64);
    mlx_array b=mlx_array_new();
    OK(mlx_broadcast_to(&b,a,(int[]){4},1,cpu_s));
    RUN(mlx_astype(&y,b,(mlx_dtype)r->param,cpu_s));
    release(b); release(a);
}

// Transposed (3,2) -> (2,3): col-contiguous with data_size=6; 1e10 at [2,0] is memory offset 4 (scalar tail for 8/16-bit, NEON for 32-bit).
// FORM: f64_astype_transpose_int_edge seeds=0 rank=2..2 param=dtype
static void f_f64_astype_transpose_int_edge(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[6]={0.0,1.0,2.0,3.0,1e10,-1e10};
    mlx_array a=mlx_array_new_data(vals,(int[]){3,2},2,MLX_FLOAT64);
    mlx_array at=mlx_array_new();
    OK(mlx_transpose_axes(&at,a,(int[]){1,0},2,cpu_s));
    RUN(mlx_astype(&y,at,(mlx_dtype)r->param,cpu_s));
    release(at); release(a);
}

// FORM: f64_astype1_int_edge seeds=0 rank=1..1 param=dtype
static void f_f64_astype1_int_edge(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[4]={1e10,-1e10,2147483648.0,(double)NAN};
    unsigned char bytes[4*8];
    int n=0;
    for(int i=0;i<4;i++){
        mlx_array a=mlx_array_new_data(&vals[i],(int[]){1},1,MLX_FLOAT64);
        mlx_array got=mlx_array_new();
        OK(mlx_astype(&got,a,(mlx_dtype)r->param,cpu_s));
        OK(mlx_array_eval(got));
        int sz=(int)mlx_array_nbytes(got);
        memcpy(bytes+n,mlx_array_data_uint8(got),sz);
        n+=sz;
        release(got); release(a);
    }
    mlx_array all=mlx_array_new_data(bytes,&n,1,MLX_UINT8);
    emit(r->id,all);
    release(all);
}

// FORM: f64_full_int_edge seeds=0 rank=1..1 param=dtype
static void f_f64_full_int_edge(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[4]={1e10,-1e10,2147483648.0,(double)NAN};
    unsigned char bytes[4*4*8];
    int n=0;
    for(int i=0;i<4;i++){
        mlx_array v=mlx_array_new_double(vals[i]);
        mlx_array got=mlx_array_new();
        OK(mlx_full(&got,(int[]){4},1,v,(mlx_dtype)r->param,cpu_s));
        OK(mlx_array_eval(got));
        int sz=(int)mlx_array_nbytes(got);
        memcpy(bytes+n,mlx_array_data_uint8(got),sz);
        n+=sz;
        release(got); release(v);
    }
    mlx_array all=mlx_array_new_data(bytes,&n,1,MLX_UINT8);
    emit(r->id,all);
    release(all);
}

// FORM: f64_pad_int_edge seeds=0 rank=1..1 param=dtype
static void f_f64_pad_int_edge(const row *r) {
    note_input(r,MLX_FLOAT64);
    const double vals[4]={1e10,-1e10,2147483648.0,(double)NAN};
    mlx_array base=mlx_array_new();
    OK(mlx_zeros(&base,(int[]){2},1,(mlx_dtype)r->param,cpu_s));
    unsigned char bytes[4*4*8];
    int n=0;
    for(int i=0;i<4;i++){
        mlx_array v=mlx_array_new_double(vals[i]);
        mlx_array got=mlx_array_new();
        OK(mlx_pad(&got,base,(int[]){0},1,(int[]){1},1,(int[]){1},1,v,"constant",cpu_s));
        OK(mlx_array_eval(got));
        int sz=(int)mlx_array_nbytes(got);
        memcpy(bytes+n,mlx_array_data_uint8(got),sz);
        n+=sz;
        release(got); release(v);
    }
    mlx_array all=mlx_array_new_data(bytes,&n,1,MLX_UINT8);
    emit(r->id,all);
    release(all);
    release(base);
}

// FORM: f64_tostring seeds=0 rank=0..0 param=-
static void f_f64_tostring(const row *r) {
    const double vals[7]={1e300,1e-50,1.2345649999,-0.0,(double)NAN,(double)INFINITY,-(double)INFINITY};
    mlx_array a=mlx_array_new_data(vals,(int[]){7},1,MLX_FLOAT64);
    emit_string(r->id,a);
    release(a);
}

// FORM: f64_unary_1484 seeds=0 rank=1..1 param=0..16
static void f_f64_unary_1484(const row *r) {
    static const double vals[10]={-2.25,-0.5,-0.0,0.0,0.5,1.0+1e-12,(double)INFINITY,-(double)INFINITY,(double)NAN,3.141592653589793};
    static const double erfinv_vals[9]={-0.95,-0.8892732539968533,-0.5030191268782487,-0.0,0.0,0.5,0.7939734604709578,0.99999,-1.0};
    note_input(r,MLX_FLOAT64);
    if(r->param==11) {
        double src[10]={-0.9,-0.8892732539968533,-0.7,-0.5030191268782487,-0.2,0.1,0.4,0.7939734604709578,0.85,0.95};
        mlx_array full=mlx_array_new_data(src,(int[]){10},1,MLX_FLOAT64);
        mlx_array sv=mlx_array_new();
        OK(mlx_slice(&sv,full,(int[]){0},1,(int[]){10},1,(int[]){2},1,cpu_s));
        RUN(mlx_erfinv(&y,sv,cpu_s));
        release(sv); release(full);
        return;
    }
    if(r->param==12 || r->param==13) {
        uint64_t neg_nan_bits=0xfff8000000000000ULL;
        double neg_nan=0.0;
        memcpy(&neg_nan,&neg_nan_bits,sizeof(neg_nan));
        double nv[9]={neg_nan,neg_nan,neg_nan,neg_nan,neg_nan,neg_nan,neg_nan,neg_nan,neg_nan};
        int n=(r->param==12)?1:9;
        mlx_array a=mlx_array_new_data(nv,(int[]){n},1,MLX_FLOAT64);
        RUN(mlx_erfinv(&y,a,cpu_s));
        release(a);
        return;
    }
    if(r->param>=14 && r->param<=16) {
        mlx_array a=mlx_array_new_data(vals,(int[]){5},1,MLX_FLOAT64);
        if(r->param==14) RUN(mlx_sin(&y,a,cpu_s));
        else if(r->param==15) RUN(mlx_cos(&y,a,cpu_s));
        else RUN(mlx_exp(&y,a,cpu_s));
        release(a);
        return;
    }
    mlx_array a=(r->param==5||r->param==10)
        ? mlx_array_new_data(erfinv_vals,(int[]){r->param==5?9:3},1,MLX_FLOAT64)
        : mlx_array_new_data(vals,(int[]){10},1,MLX_FLOAT64);
    switch(r->param){
        case 0: RUN(mlx_abs(&y,a,cpu_s)); break;
        case 1: RUN(mlx_exp(&y,a,cpu_s)); break;
        case 2: RUN(mlx_sin(&y,a,cpu_s)); break;
        case 3: RUN(mlx_cos(&y,a,cpu_s)); break;
        case 4: RUN(mlx_erf(&y,a,cpu_s)); break;
        case 5: RUN(mlx_erfinv(&y,a,cpu_s)); break;
        case 6: RUN(mlx_isnan(&y,a,cpu_s)); break;
        case 7: RUN(mlx_isposinf(&y,a,cpu_s)); break;
        case 8: RUN(mlx_isneginf(&y,a,cpu_s)); break;
        case 9: RUN(mlx_isinf(&y,a,cpu_s)); break;
        case 10: RUN(mlx_erfinv(&y,a,cpu_s)); break;
    }
    release(a);
}

// FORM: f64_compare_1484 seeds=0 rank=1..1 param=0..10
static void f_f64_compare_1484(const row *r) {
    static const double av[8]={1.0,-0.0,1.0+1e-12,-2.5,(double)INFINITY,-(double)INFINITY,(double)NAN,3.0};
    static const double bv[8]={1.0,0.0,1.0,-2.5,(double)INFINITY,(double)INFINITY,(double)NAN,2.5};
    note_input(r,MLX_FLOAT64);
    mlx_array a=mlx_array_new_data(av,(int[]){8},1,MLX_FLOAT64);
    mlx_array b=mlx_array_new_data(bv,(int[]){8},1,MLX_FLOAT64);
    switch(r->param){
        case 0: RUN(mlx_equal(&y,a,b,cpu_s)); break;
        case 1: RUN(mlx_not_equal(&y,a,b,cpu_s)); break;
        case 2: RUN(mlx_less(&y,a,b,cpu_s)); break;
        case 3: RUN(mlx_less_equal(&y,a,b,cpu_s)); break;
        case 4: RUN(mlx_greater(&y,a,b,cpu_s)); break;
        case 5: RUN(mlx_greater_equal(&y,a,b,cpu_s)); break;
        case 6: RUN(mlx_array_equal(&y,a,b,true,cpu_s)); break;
        case 7: RUN(mlx_isclose(&y,a,b,1e-10,1e-13,true,cpu_s)); break;
        case 8: RUN(mlx_allclose(&y,a,b,1e-10,1e-13,true,cpu_s)); break;
        case 9: {
            const double c0[2]={1.0,1.0+1e-12}, c1[2]={1.0,1.0};
            mlx_array x0=mlx_array_new_data(c0,(int[]){2},1,MLX_FLOAT64);
            mlx_array x1=mlx_array_new_data(c1,(int[]){2},1,MLX_FLOAT64);
            RUN(mlx_allclose(&y,x0,x1,1e-10,1e-13,false,cpu_s));
            release(x1); release(x0);
            break;
        }
        case 10: {
            const double c0[1]={0.0}, c1[1]={1.0000000001e-10};
            mlx_array x0=mlx_array_new_data(c0,(int[]){1},1,MLX_FLOAT64);
            mlx_array x1=mlx_array_new_data(c1,(int[]){1},1,MLX_FLOAT64);
            RUN(mlx_isclose(&y,x0,x1,0.0,1e-10,false,cpu_s));
            release(x1); release(x0);
            break;
        }
    }
    release(b); release(a);
}

// FORM: f64_select_1484 seeds=0 rank=1..1 param=0..3
static void f_f64_select_1484(const row *r) {
    static const double av[6]={-5.0,-0.0,0.5,(double)NAN,(double)INFINITY,-(double)INFINITY};
    static const double bv[6]={10.0,20.0,30.0,40.0,50.0,60.0};
    static const bool cv[6]={true,false,true,false,true,false};
    note_input(r,MLX_FLOAT64);
    mlx_array a=mlx_array_new_data(av,(int[]){6},1,MLX_FLOAT64);
    mlx_array b=mlx_array_new_data(bv,(int[]){6},1,MLX_FLOAT64);
    mlx_array c=mlx_array_new_data(cv,(int[]){6},1,MLX_BOOL);
    mlx_array lo=mlx_array_new_double(-1.25);
    mlx_array hi=mlx_array_new_double(2.75);
    mlx_optional_float no_opt={0};
    mlx_optional_float pos={.value=99.0f,.has_value=true};
    mlx_optional_float neg={.value=-88.0f,.has_value=true};
    switch(r->param){
        case 0: RUN(mlx_where(&y,c,a,b,cpu_s)); break;
        case 1: RUN(mlx_clip(&y,a,lo,hi,cpu_s)); break;
        case 2: RUN(mlx_nan_to_num(&y,a,0.0f,no_opt,no_opt,cpu_s)); break;
        case 3: RUN(mlx_nan_to_num(&y,a,7.5f,pos,neg,cpu_s)); break;
    }
    release(hi); release(lo); release(c); release(b); release(a);
}

// FORM: f64_shape_1484 seeds=2 rank=2..2 param=0..8
static void f_f64_shape_1484(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array a=make_f64(r->dims,2,r->seeds[0],false);
    mlx_array b=make_f64(r->dims,2,r->seeds[1],false);
    switch(r->param){
        case 0: RUN(mlx_eye(&y,4,5,1,MLX_FLOAT64,cpu_s)); break;
        case 1: RUN(mlx_tril(&y,a,-1,cpu_s)); break;
        case 2: RUN(mlx_triu(&y,a,1,cpu_s)); break;
        case 3: RUN(mlx_diag(&y,a,1,cpu_s)); break;
        case 4: {
            mlx_array v1=make_f64((int[]){4},1,r->seeds[0],false);
            RUN(mlx_diag(&y,v1,-1,cpu_s));
            release(v1);
            break;
        }
        case 5: {
            mlx_array a3=make_f64((int[]){2,3,4},3,r->seeds[0],false);
            RUN(mlx_diagonal(&y,a3,1,1,2,cpu_s));
            release(a3);
            break;
        }
        case 6: {
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){a,b},2);
            RUN(mlx_stack_axis(&y,v,1,cpu_s));
            OK(mlx_vector_array_free(v));
            break;
        }
        case 7: {
            mlx_array idx=mlx_array_new_data((int32_t[]){-1,0,2},(int[]){3},1,MLX_INT32);
            RUN(mlx_take_axis(&y,a,idx,1,cpu_s));
            release(idx);
            break;
        }
        case 8: {
            mlx_array idx=mlx_array_new_data((int32_t[]){2,0,3},(int[]){3},1,MLX_INT32);
            mlx_vector_array gv=mlx_vector_array_new_data((mlx_array[]){idx},1);
            RUN(mlx_gather(&y,a,gv,(int[]){0},1,(int[]){1,r->dims[1]},2,cpu_s));
            OK(mlx_vector_array_free(gv));
            release(idx);
            break;
        }
    }
    release(b); release(a);
}

// FORM: f64_matmul_conv_1484 seeds=2 rank=2..2 param=0..20
static void f_f64_matmul_conv_1484(const row *r) {
    note_input(r,(r->param==19||r->param==20)?MLX_FLOAT32:MLX_FLOAT64);
    switch(r->param){
        case 0: {
            mlx_array a=make_f64((int[]){3,5},2,r->seeds[0],false);
            mlx_array b=make_f64((int[]){5,4},2,r->seeds[1],false);
            RUN(mlx_matmul(&y,a,b,cpu_s));
            release(b); release(a);
            break;
        }
        case 1: {
            mlx_array a=make_f64((int[]){2,1,3,4},4,r->seeds[0],false);
            mlx_array b=make_f64((int[]){1,3,4,2},4,r->seeds[1],false);
            RUN(mlx_matmul(&y,a,b,cpu_s));
            release(b); release(a);
            break;
        }
        case 2: {
            mlx_array a=make_f64((int[]){2,5,3},3,r->seeds[0],false);
            mlx_array w=make_f64((int[]){4,3,3},3,r->seeds[1],false);
            RUN(mlx_conv1d(&y,a,w,2,1,1,1,cpu_s));
            release(w); release(a);
            break;
        }
        case 3: {
            double eps=1.0/1073741824.0;
            double xvals[9]={1.0+eps,1.0,1.0, 1.0,1.0+eps,1.0, 1.0,1.0,1.0+eps};
            double wvals[4]={1.0,-1.0, -1.0,1.0};
            mlx_array a=mlx_array_new_data(xvals,(int[]){1,3,3,1},4,MLX_FLOAT64);
            mlx_array w=mlx_array_new_data(wvals,(int[]){1,2,2,1},4,MLX_FLOAT64);
            RUN(mlx_conv2d(&y,a,w,1,1,0,0,1,1,1,cpu_s));
            release(w); release(a);
            break;
        }
        case 4: {
            mlx_array a=make_f64((int[]){1,4,4,4,2},5,r->seeds[0],false);
            mlx_array w=make_f64((int[]){3,2,2,2,2},5,r->seeds[1],false);
            RUN(mlx_conv3d(&y,a,w,1,1,1,0,0,0,1,1,1,1,cpu_s));
            release(w); release(a);
            break;
        }
        case 5: {
            mlx_array a=make_f64((int[]){1,5,5,4},4,r->seeds[0],false);
            mlx_array w=make_f64((int[]){4,2,2,2},4,r->seeds[1],false);
            RUN(mlx_conv_general(&y,a,w,(int[]){1,2},2,(int[]){1,0},2,(int[]){0,1},2,(int[]){2,1},2,(int[]){1,1},2,2,true,cpu_s));
            release(w); release(a);
            break;
        }
        case 6: {
            mlx_array a=make_f64((int[]){4},1,r->seeds[0],false);
            mlx_array b=make_f64((int[]){4,3},2,r->seeds[1],false);
            RUN(mlx_matmul(&y,a,b,cpu_s));
            release(b); release(a);
            break;
        }
        case 7: {
            mlx_array a=make_f64((int[]){4,1,64},3,r->seeds[0],false);
            mlx_array b=make_f64((int[]){64,64},2,r->seeds[1],false);
            RUN(mlx_matmul(&y,a,b,cpu_s));
            release(b); release(a);
            break;
        }
        case 8: {
            mlx_array a=make_f64((int[]){5,3},2,r->seeds[0],false);
            mlx_array b=make_f64((int[]){5,4},2,r->seeds[1],false);
            mlx_array at=mlx_array_new();
            OK(mlx_transpose(&at,a,cpu_s));
            RUN(mlx_matmul(&y,at,b,cpu_s));
            release(at); release(b); release(a);
            break;
        }
        case 9: {
            mlx_array a=make_f64((int[]){2,12,6},3,r->seeds[0],false);
            mlx_array w=make_f64((int[]){8,5,3},3,r->seeds[1],false);
            RUN(mlx_conv1d(&y,a,w,1,0,1,2,cpu_s));
            release(w); release(a);
            break;
        }
        case 10: {
            // Column-sliced operand a[:, :3] of [4, 5] has stride[-2]=5 != shape[-1]=3: must copy like Stock check_transpose.
            mlx_array a=make_f64((int[]){4,5},2,r->seeds[0],false);
            mlx_array b=make_f64((int[]){3,2},2,r->seeds[1],false);
            mlx_array as=mlx_array_new();
            OK(mlx_slice(&as,a,(int[]){0,0},2,(int[]){4,3},2,(int[]){1,1},2,cpu_s));
            RUN(mlx_matmul(&y,as,b,cpu_s));
            release(as); release(b); release(a);
            break;
        }
        case 11: {
            // 1D groups > 1 with flip routes to slow_conv_1D (Stock conv.cpp:1141-1180).
            mlx_array a=make_f64((int[]){2,8,6},3,r->seeds[0],false);
            mlx_array w=make_f64((int[]){4,3,3},3,r->seeds[1],false);
            RUN(mlx_conv_general(&y,a,w,(int[]){1},1,(int[]){1},1,(int[]){1},1,(int[]){1},1,(int[]){1},1,2,true,cpu_s));
            release(w); release(a);
            break;
        }
        case 12: {
            // 2D kernel_dilation={2,1} routes to slow_conv_2D with sequential f64 FMA accumulation.
            mlx_array a=make_f64((int[]){1,5,5,8},4,r->seeds[0],false);
            mlx_array w=make_f64((int[]){3,2,2,8},4,r->seeds[1],false);
            RUN(mlx_conv_general(&y,a,w,(int[]){1,1},2,(int[]){0,0},2,(int[]){0,0},2,(int[]){2,1},2,(int[]){1,1},2,1,false,cpu_s));
            release(w); release(a);
            break;
        }
        case 13: {
            // 3D kernel_dilation={2,1,1} routes to slow_conv_3D.
            mlx_array a=make_f64((int[]){1,5,4,4,4},5,r->seeds[0],false);
            mlx_array w=make_f64((int[]){2,2,2,2,4},5,r->seeds[1],false);
            RUN(mlx_conv_general(&y,a,w,(int[]){1,1,1},3,(int[]){0,0,0},3,(int[]){0,0,0},3,(int[]){2,1,1},3,(int[]){1,1,1},3,1,false,cpu_s));
            release(w); release(a);
            break;
        }
        case 14: {
            // Mixed float64 @ complex64 on CPU stream (matches test_linalg::test_eig).
            double av[4]={1.0,1.0,3.0,4.0};
            float bv[8]={0.5f,-0.25f,1.25f,0.75f,-0.5f,2.0f,0.25f,-1.5f};
            mlx_array a=mlx_array_new_data(av,(int[]){2,2},2,MLX_FLOAT64);
            mlx_array b=mlx_array_new_data(bv,(int[]){2,2},2,MLX_COMPLEX64);
            RUN(mlx_matmul(&y,a,b,cpu_s));
            release(b); release(a);
            break;
        }
        case 15: {
            // Mixed complex64 @ float64 on CPU stream.
            float av[12]={1.0f,-0.5f,2.0f,0.25f,-1.5f,0.75f, 0.5f,1.5f,-0.25f,-1.0f,3.0f,0.5f};
            mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_COMPLEX64);
            mlx_array b=make_f64((int[]){3,2},2,r->seeds[1],false);
            RUN(mlx_matmul(&y,a,b,cpu_s));
            release(b); release(a);
            break;
        }
        case 16: {
            // Mixed addmm(float64, float64, complex64) on CPU stream.
            mlx_array c=make_f64((int[]){2,2},2,r->seeds[0],false);
            mlx_array a=make_f64((int[]){2,3},2,r->seeds[1],false);
            float bv[12]={0.5f,0.25f,-1.0f,0.5f, 1.5f,-0.75f,0.25f,1.25f, -0.5f,0.75f,2.0f,-0.25f};
            mlx_array b=mlx_array_new_data(bv,(int[]){3,2},2,MLX_COMPLEX64);
            RUN(mlx_addmm(&y,c,a,b,1.5f,0.5f,cpu_s));
            release(b); release(a); release(c);
            break;
        }
        case 17: {
            // Mixed float64 @ complex64 on GPU stream must refuse.
            double av[4]={1.0,1.0,3.0,4.0};
            float bv[8]={1.0f,0.0f,0.0f,1.0f,0.0f,-1.0f,1.0f,0.0f};
            mlx_array a=mlx_array_new_data(av,(int[]){2,2},2,MLX_FLOAT64);
            mlx_array b=mlx_array_new_data(bv,(int[]){2,2},2,MLX_COMPLEX64);
            mlx_set_error_handler(ignore_error,NULL,NULL);
            REFUSAL(mlx_matmul(&y,a,b,s));
            mlx_set_error_handler(report_error,NULL,NULL);
            release(b); release(a);
            break;
        }
        case 18: {
            // addmm with float64 c and non-power-of-two beta=0.1: beta*c must round in f64 before complex64 promotion.
            double cv[64];
            for(int i=0;i<64;i++) cv[i]=((double)i+1.0)/7.0+1.0e-9*(double)(i*i);
            float zv[128]={0};
            mlx_array c=mlx_array_new_data(cv,(int[]){1,64},2,MLX_FLOAT64);
            mlx_array a=mlx_array_new_data(zv,(int[]){1,1},2,MLX_COMPLEX64);
            mlx_array b=mlx_array_new_data(zv,(int[]){1,64},2,MLX_COMPLEX64);
            RUN(mlx_addmm(&y,c,a,b,1.0f,0.1f,cpu_s));
            release(b); release(a); release(c);
            break;
        }
        case 19:
        case 20: {
            // addmm with float32 inf c and complex64 a, b: multiply(beta, c) stays real so im stays 1.0 (not NaN).
            float cv[1]={INFINITY};
            float av[2]={1.0f,1.0f};
            float bv[2]={1.0f,0.0f};
            mlx_array c=mlx_array_new_data(cv,(int[]){1,1},2,MLX_FLOAT32);
            mlx_array a=mlx_array_new_data(av,(int[]){1,1},2,MLX_COMPLEX64);
            mlx_array b=mlx_array_new_data(bv,(int[]){1,1},2,MLX_COMPLEX64);
            RUN(mlx_addmm(&y,c,a,b,1.0f,1.0f,r->param==19?s:cpu_s));
            release(b); release(a); release(c);
            break;
        }
    }
}

// FORM: f64_random_1484 seeds=0 rank=1..1 param=0..1
static void f_f64_random_1484(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array key=mlx_array_new();
    OK(mlx_random_key(&key,19));
    mlx_array lo=mlx_array_new_double(-1.25);
    mlx_array hi=mlx_array_new_double(2.5);
    if(r->param==0) RUN(mlx_random_uniform(&y,lo,hi,r->dims,1,MLX_FLOAT64,key,cpu_s));
    else RUN(mlx_random_truncated_normal(&y,lo,hi,r->dims,1,MLX_FLOAT64,key,cpu_s));
    release(hi); release(lo); release(key);
}

// FORM: f64_fp8_1484 seeds=0 rank=1..1 param=0..3
static void f_f64_fp8_1484(const row *r) {
    note_input(r,MLX_FLOAT64);
    double eps=1.0/1073741824.0;
    double vals[16]={448.0,1.0625-eps,1.0625,1.0625+eps,-(1.0625+eps),0.015625,0.001953125,0.0009765625,
                     (double)INFINITY,-(double)INFINITY,1e300,(double)NAN,-0.0,3.0e-3,-500.0,1.0e-300};
    mlx_array x=mlx_array_new_data(vals,(int[]){16},1,MLX_FLOAT64);
    switch(r->param){
        case 0: RUN(mlx_to_fp8(&y,x,cpu_s)); break;
        case 1: {
            mlx_array xs=mlx_array_new();
            OK(mlx_slice(&xs,x,(int[]){15},1,(int[]){-17},1,(int[]){-2},1,cpu_s));
            RUN(mlx_to_fp8(&y,xs,cpu_s));
            release(xs);
            break;
        }
        case 2: {
            uint8_t codes[256];
            for(int i=0;i<256;i++) codes[i]=(uint8_t)i;
            mlx_array u=mlx_array_new_data(codes,(int[]){256},1,MLX_UINT8);
            RUN(mlx_from_fp8(&y,u,MLX_FLOAT64,cpu_s));
            release(u);
            break;
        }
        case 3: {
            uint8_t codes[12]={0x00,0x01,0x07,0x08,0x38,0x39,0x7E,0x7F,0x80,0xB9,0xFE,0xFF};
            mlx_array u=mlx_array_new_data(codes,(int[]){3,4},2,MLX_UINT8);
            mlx_array ut=mlx_array_new();
            OK(mlx_transpose(&ut,u,cpu_s));
            RUN(mlx_from_fp8(&y,ut,MLX_FLOAT64,cpu_s));
            release(ut); release(u);
            break;
        }
    }
    release(x);
}

#ifdef OLD_SDPA
#define F64_SDPA(out,q,k,v,scale,mode,mask,sinks) mlx_fast_scaled_dot_product_attention(out,q,k,v,scale,mode,mask,sinks,false,cpu_s)
#else
#define F64_SDPA(out,q,k,v,scale,mode,mask,sinks) mlx_fast_scaled_dot_product_attention(out,q,k,v,scale,-1,mode,mask,sinks,false,cpu_s)
#endif

// FORM: f64_softmax_sdpa_1484 seeds=0 rank=1..1 param=0..8
static void f_f64_softmax_sdpa_1484(const row *r) {
    note_input(r,MLX_FLOAT64);
    switch(r->param){
        case 0: {
            mlx_array a=make_f64((int[]){3,7},2,11,false);
            RUN(mlx_softmax_axis(&y,a,-1,true,cpu_s));
            release(a);
            break;
        }
        case 1: {
            mlx_array a=make_f64((int[]){4,2,9},3,13,false);
            mlx_array at=mlx_array_new();
            OK(mlx_transpose_axes(&at,a,(int[]){1,0,2},3,cpu_s));
            RUN(mlx_softmax_axes(&y,at,(int[]){2},1,false,cpu_s));
            release(at); release(a);
            break;
        }
        case 2: {
            mlx_array a=make_f64((int[]){3,12},2,17,false);
            mlx_array as=mlx_array_new();
            OK(mlx_slice(&as,a,(int[]){0,0},2,(int[]){3,12},2,(int[]){1,2},2,cpu_s));
            RUN(mlx_softmax_axis(&y,as,1,true,cpu_s));
            release(as); release(a);
            break;
        }
        case 3: {
            double v[16]={0.0,-(double)INFINITY,700.0,-700.0, 1.0,2.0,3.0,4.0,
                          -(double)INFINITY,-(double)INFINITY,-(double)INFINITY,-(double)INFINITY, -0.0,0.0,1e-300,-1e300};
            mlx_array a=mlx_array_new_data(v,(int[]){4,4},2,MLX_FLOAT64);
            RUN(mlx_softmax_axis(&y,a,-1,true,cpu_s));
            release(a);
            break;
        }
        case 4: {
            mlx_array q=make_f64((int[]){1,4,3,8},4,19,false);
            mlx_array k=make_f64((int[]){1,2,5,8},4,23,false);
            mlx_array v=make_f64((int[]){1,2,5,6},4,29,false);
            RUN(F64_SDPA(&y,q,k,v,0.35f,"",none,none));
            release(v); release(k); release(q);
            break;
        }
        case 5: {
            double qv[8]={1,2,3,4, 4,3,2,1};
            double kv[16]={1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
            double vv[16]={1,1,1,1, 2,2,2,2, 100,100,100,100, 200,200,200,200};
            double mv[8]={0.0,0.0,-(double)INFINITY,-(double)INFINITY, -(double)INFINITY,-(double)INFINITY,-(double)INFINITY,-(double)INFINITY};
            mlx_array q=mlx_array_new_data(qv,(int[]){1,1,2,4},4,MLX_FLOAT64);
            mlx_array k=mlx_array_new_data(kv,(int[]){1,1,4,4},4,MLX_FLOAT64);
            mlx_array v=mlx_array_new_data(vv,(int[]){1,1,4,4},4,MLX_FLOAT64);
            mlx_array m=mlx_array_new_data(mv,(int[]){1,1,2,4},4,MLX_FLOAT64);
            RUN(F64_SDPA(&y,q,k,v,0.5f,"array",m,none));
            release(m); release(v); release(k); release(q);
            break;
        }
        case 6: {
            mlx_array q=make_f64((int[]){2,2,3,4},4,31,false);
            mlx_array k=make_f64((int[]){2,2,5,4},4,37,false);
            mlx_array v=make_f64((int[]){2,2,5,4},4,41,false);
            bool mv[15]={true,false,true,true,false, false,false,false,false,false, true,true,true,true,true};
            mlx_array m=mlx_array_new_data(mv,(int[]){3,5},2,MLX_BOOL);
            RUN(F64_SDPA(&y,q,k,v,0.5f,"array",m,none));
            release(m); release(v); release(k); release(q);
            break;
        }
        case 7: {
            mlx_array q=make_f64((int[]){1,2,4,8},4,43,false);
            mlx_array k=make_f64((int[]){1,1,6,8},4,47,false);
            mlx_array v=make_f64((int[]){1,1,6,8},4,53,false);
            mlx_array sk=mlx_array_new_data((double[]){0.25,-1.5},(int[]){2},1,MLX_FLOAT64);
            RUN(F64_SDPA(&y,q,k,v,0.125f,"causal",none,sk));
            release(sk); release(v); release(k); release(q);
            break;
        }
        case 8: {
            mlx_array q64=make_f64((int[]){1,2,3,4},4,59,false);
            mlx_array q=mlx_array_new();
            OK(mlx_astype(&q,q64,MLX_FLOAT32,cpu_s));
            mlx_array k=make_f64((int[]){1,2,3,4},4,61,false);
            mlx_array v=make_f64((int[]){1,2,3,4},4,67,false);
            RUN(F64_SDPA(&y,q,k,v,0.5f,"",none,none));
            release(v); release(k); release(q); release(q64);
            break;
        }
    }
}

// FORM: f64_reduce_1295 seeds=0 rank=1..1 param=0..75
static void f_f64_reduce_1295(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_optional_dtype no_dt={0};
    mlx_array a=make_f64((int[]){3,7},2,11,false);
    mlx_array ap=make_f64((int[]){3,7},2,17,true);
    mlx_array a3=make_f64((int[]){2,3,5},3,23,false);
    switch(r->param){
        case 0: RUN(mlx_log(&y,ap,cpu_s)); break;
        case 1: RUN(mlx_sqrt(&y,ap,cpu_s)); break;
        case 2: RUN(mlx_square(&y,a,cpu_s)); break;
        case 3: RUN(mlx_sum(&y,a,false,cpu_s)); break;
        case 4: RUN(mlx_sum_axis(&y,a,1,false,cpu_s)); break;
        case 5: RUN(mlx_sum_axis(&y,a,0,true,cpu_s)); break;
        case 6: RUN(mlx_sum_axes(&y,a3,(int[]){0,2},2,false,cpu_s)); break;
        case 7: {
            mlx_array at=mlx_array_new();
            OK(mlx_transpose(&at,a,cpu_s));
            RUN(mlx_sum_axis(&y,at,0,false,cpu_s));
            release(at);
            break;
        }
        case 8: {
            mlx_array ar=mlx_array_new();
            OK(mlx_slice(&ar,a,(int[]){2,6},2,(int[]){-4,-8},2,(int[]){-1,-1},2,cpu_s));
            RUN(mlx_sum_axis(&y,ar,1,false,cpu_s));
            release(ar);
            break;
        }
        case 9: RUN(mlx_prod(&y,ap,false,cpu_s)); break;
        case 10: RUN(mlx_prod_axis(&y,ap,1,false,cpu_s)); break;
        case 11: RUN(mlx_prod_axes(&y,a3,(int[]){0,2},2,true,cpu_s)); break;
        case 12: RUN(mlx_max(&y,a,false,cpu_s)); break;
        case 13: RUN(mlx_max_axis(&y,a,0,false,cpu_s)); break;
        case 14: RUN(mlx_max_axes(&y,a3,(int[]){0,2},2,false,cpu_s)); break;
        case 15: {
            double v[6]={-0.0,0.0,1.0,(double)NAN,2.0,-3.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_max_axis(&y,x,1,false,cpu_s));
            release(x);
            break;
        }
        case 16: RUN(mlx_min(&y,a,false,cpu_s)); break;
        case 17: RUN(mlx_min_axis(&y,a,1,false,cpu_s)); break;
        case 18: RUN(mlx_min_axes(&y,a3,(int[]){0,2},2,true,cpu_s)); break;
        case 19: {
            double v[6]={0.0,-0.0,-1.0,(double)NAN,-2.0,3.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_min_axis(&y,x,1,false,cpu_s));
            release(x);
            break;
        }
        case 20: {
            double v[6]={1.0,-0.0,2.0,1.0,(double)NAN,3.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_all(&y,x,false,cpu_s));
            release(x);
            break;
        }
        case 21: {
            double v[6]={1.0,-0.0,2.0,1.0,(double)NAN,3.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_all_axis(&y,x,1,false,cpu_s));
            release(x);
            break;
        }
        case 22: {
            double v[6]={1.0,-0.0,2.0,1.0,(double)NAN,3.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_all_axes(&y,x,(int[]){1},1,true,cpu_s));
            release(x);
            break;
        }
        case 23: {
            double v[6]={0.0,-0.0,0.0,0.0,(double)NAN,0.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_any(&y,x,false,cpu_s));
            release(x);
            break;
        }
        case 24: {
            double v[6]={0.0,-0.0,0.0,0.0,(double)NAN,0.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_any_axis(&y,x,1,false,cpu_s));
            release(x);
            break;
        }
        case 25: {
            double v[6]={0.0,-0.0,0.0,0.0,(double)NAN,0.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_any_axes(&y,x,(int[]){1},1,true,cpu_s));
            release(x);
            break;
        }
        case 26: RUN(mlx_mean(&y,a,false,cpu_s)); break;
        case 27: RUN(mlx_mean_axis(&y,a,0,false,cpu_s)); break;
        case 28: RUN(mlx_mean_axes(&y,a3,(int[]){0,2},2,true,cpu_s)); break;
        case 29: RUN(mlx_var(&y,a,false,0,cpu_s)); break;
        case 30: RUN(mlx_var_axis(&y,a,1,false,1,cpu_s)); break;
        case 31: RUN(mlx_var_axes(&y,a3,(int[]){0,2},2,true,1,cpu_s)); break;
        case 32: RUN(mlx_std(&y,a,false,0,cpu_s)); break;
        case 33: RUN(mlx_std_axis(&y,a,1,false,1,cpu_s)); break;
        case 34: RUN(mlx_std_axes(&y,a3,(int[]){0,2},2,false,1,cpu_s)); break;
        case 35: RUN(mlx_logsumexp(&y,a,false,cpu_s)); break;
        case 36: RUN(mlx_logsumexp_axis(&y,a,1,false,cpu_s)); break;
        case 37: RUN(mlx_logsumexp_axes(&y,a,(int[]){0},1,true,cpu_s)); break;
        case 38: {
            mlx_array at=mlx_array_new();
            OK(mlx_transpose_axes(&at,a3,(int[]){1,0,2},3,cpu_s));
            RUN(mlx_logsumexp_axis(&y,at,-1,false,cpu_s));
            release(at);
            break;
        }
        case 39: RUN(mlx_argmax(&y,a,false,cpu_s)); break;
        case 40: {
            double v[8]={1.0,(double)NAN,5.0,(double)NAN, 3.0,3.0,2.0,1.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,4},2,MLX_FLOAT64);
            RUN(mlx_argmax_axis(&y,x,1,false,cpu_s));
            release(x);
            break;
        }
        case 41: RUN(mlx_argmin(&y,a,true,cpu_s)); break;
        case 42: {
            double v[8]={1.0,(double)NAN,-5.0,(double)NAN, 3.0,1.0,1.0,2.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,4},2,MLX_FLOAT64);
            RUN(mlx_argmin_axis(&y,x,1,false,cpu_s));
            release(x);
            break;
        }
        case 43: RUN(mlx_cumsum(&y,a,false,true,no_dt,cpu_s)); break;
        case 44: RUN(mlx_cumsum_axis(&y,a,0,true,false,no_dt,cpu_s)); break;
        case 45: RUN(mlx_cumprod(&y,ap,false,true,no_dt,cpu_s)); break;
        case 46: RUN(mlx_cumprod_axis(&y,ap,1,true,false,no_dt,cpu_s)); break;
        case 47: RUN(mlx_cummax(&y,a,false,true,cpu_s)); break;
        case 48: {
            double v[6]={1.0,(double)NAN,2.0, 3.0,1.0,4.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_cummax_axis(&y,x,1,false,true,cpu_s));
            release(x);
            break;
        }
        case 49: RUN(mlx_cummin(&y,a,false,true,cpu_s)); break;
        case 50: {
            double v[6]={1.0,(double)NAN,2.0, 3.0,1.0,4.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_cummin_axis(&y,x,1,true,false,cpu_s));
            release(x);
            break;
        }
        case 51: RUN(mlx_logcumsumexp(&y,a,false,true,cpu_s)); break;
        case 52: {
            double v[6]={-(double)INFINITY,1.0,2.0, (double)INFINITY,3.0,(double)NAN};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_logcumsumexp_axis(&y,x,1,false,true,cpu_s));
            release(x);
            break;
        }
        case 53: RUN(mlx_sort(&y,a,cpu_s)); break;
        case 54: {
            double v[8]={3.0,(double)NAN,-0.0,0.0, 2.0,1.0,(double)NAN,-1.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,4},2,MLX_FLOAT64);
            RUN(mlx_sort_axis(&y,x,1,cpu_s));
            release(x);
            break;
        }
        case 55: RUN(mlx_argsort(&y,a,cpu_s)); break;
        case 56: {
            double v[8]={3.0,(double)NAN,1.0,1.0, 2.0,(double)NAN,2.0,-1.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,4},2,MLX_FLOAT64);
            RUN(mlx_argsort_axis(&y,x,1,cpu_s));
            release(x);
            break;
        }
        case 57: {
            double v[3]={3.0,1.0,2.0};
            mlx_array x=mlx_array_new_data(v,(int[]){3},1,MLX_FLOAT64);
            RUN(mlx_partition(&y,x,1,cpu_s));
            release(x);
            break;
        }
        case 58: {
            double v[6]={3.0,1.0,2.0, 9.0,5.0,7.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_partition_axis(&y,x,1,1,cpu_s));
            release(x);
            break;
        }
        case 59: {
            double v[3]={3.0,1.0,2.0};
            mlx_array x=mlx_array_new_data(v,(int[]){3},1,MLX_FLOAT64);
            RUN(mlx_argpartition(&y,x,1,cpu_s));
            release(x);
            break;
        }
        case 60: {
            double v[6]={3.0,1.0,2.0, 9.0,5.0,7.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_argpartition_axis(&y,x,1,1,cpu_s));
            release(x);
            break;
        }
        case 61: RUN(mlx_topk(&y,a,1,cpu_s)); break;
        case 62: RUN(mlx_topk_axis(&y,a,1,1,cpu_s)); break;
        case 63: RUN(mlx_median(&y,a,false,cpu_s)); break;
        case 64: RUN(mlx_median_axis(&y,a,1,false,cpu_s)); break;
        case 65: {
            double v[8]={4.0,1.0,3.0,2.0, 1.0,(double)NAN,3.0,2.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,4},2,MLX_FLOAT64);
            RUN(mlx_median_axes(&y,x,(int[]){1},1,true,cpu_s));
            release(x);
            break;
        }
        case 66: RUN(mlx_softmax(&y,a,false,cpu_s)); break;
        case 67: RUN(mlx_softmax_axis(&y,a,0,false,cpu_s)); break;
        case 68: {
            mlx_array at=mlx_array_new();
            OK(mlx_transpose(&at,a,cpu_s));
            RUN(mlx_softmax_axis(&y,at,0,false,cpu_s));
            release(at);
            break;
        }
        case 69: {
            double v[6]={(double)NAN,-(double)INFINITY,1.0, 2.0,-(double)INFINITY,3.0};
            mlx_array x=mlx_array_new_data(v,(int[]){2,3},2,MLX_FLOAT64);
            RUN(mlx_softmax_axis(&y,x,0,false,cpu_s));
            release(x);
            break;
        }
        case 70: {
            uint64_t b[2]={0x8000000000000000ULL, 0x0000000000000000ULL};
            double v[2]; memcpy(v,b,sizeof v);
            mlx_array x=mlx_array_new_data(v,(int[]){2},1,MLX_FLOAT64);
            RUN(mlx_max(&y,x,false,cpu_s));
            release(x);
            break;
        }
        case 71: {
            uint64_t b[8]={0x0000000000000000ULL,0xfff0000000000000ULL,0xfff0000000000000ULL,0xfff0000000000000ULL,
                           0x8000000000000000ULL,0xfff0000000000000ULL,0xfff0000000000000ULL,0xfff0000000000000ULL};
            double v[8]; memcpy(v,b,sizeof v);
            mlx_array x=mlx_array_new_data(v,(int[]){8},1,MLX_FLOAT64);
            RUN(mlx_max(&y,x,false,cpu_s));
            release(x);
            break;
        }
        case 72: {
            uint64_t b[8]={0x8000000000000000ULL,0x7ff0000000000000ULL,0x7ff0000000000000ULL,0x7ff0000000000000ULL,
                           0x0000000000000000ULL,0x7ff0000000000000ULL,0x7ff0000000000000ULL,0x7ff0000000000000ULL};
            double v[8]; memcpy(v,b,sizeof v);
            mlx_array x=mlx_array_new_data(v,(int[]){8},1,MLX_FLOAT64);
            RUN(mlx_min(&y,x,false,cpu_s));
            release(x);
            break;
        }
        case 73: {
            uint64_t b[2]={0x7ff8000000000000ULL, 0xfff8000000000000ULL};
            double v[2]; memcpy(v,b,sizeof v);
            mlx_array x=mlx_array_new_data(v,(int[]){2},1,MLX_FLOAT64);
            RUN(mlx_max(&y,x,false,cpu_s));
            release(x);
            break;
        }
        case 74: {
            uint64_t b[10]={0x0000000000000000ULL,0x8000000000000000ULL,0x7ff8000000000042ULL,0xfff8000000000000ULL,0x8000000000000000ULL,
                            0x8000000000000000ULL,0x0000000000000000ULL,0xfff8000000000000ULL,0x7ff8000000000000ULL,0x0000000000000000ULL};
            double v[10]; memcpy(v,b,sizeof v);
            mlx_array x=mlx_array_new_data(v,(int[]){2,5},2,MLX_FLOAT64);
            RUN(mlx_max_axis(&y,x,0,false,cpu_s));
            release(x);
            break;
        }
        case 75: {
            uint64_t b[10]={0x0000000000000000ULL,0x8000000000000000ULL,0x7ff8000000000042ULL,0xfff8000000000000ULL,0x8000000000000000ULL,
                            0x8000000000000000ULL,0x0000000000000000ULL,0xfff8000000000000ULL,0x7ff8000000000000ULL,0x0000000000000000ULL};
            double v[10]; memcpy(v,b,sizeof v);
            mlx_array x=mlx_array_new_data(v,(int[]){2,5},2,MLX_FLOAT64);
            RUN(mlx_min_axis(&y,x,0,false,cpu_s));
            release(x);
            break;
        }
    }
    release(a3); release(ap); release(a);
}

static mlx_array rev_f64_1d(mlx_array x, int n) {
    mlx_array rev=mlx_array_new();
    OK(mlx_slice(&rev,x,(int[]){n-1},1,(int[]){-(n+1)},1,(int[]){-1},1,cpu_s));
    return rev;
}

// FORM: f64_bucket_a_1295 seeds=0 rank=1..1 param=0..66
static void f_f64_bucket_a_1295(const row *r) {
    note_input(r,MLX_FLOAT64);
    // 11-element test vectors (2 full 4-lane SIMD chunks + 3-element scalar tail) in domain ranges.
    static const double u_unit[11]={-0.93,-0.61,-0.25,-0.0,0.0,0.17,0.42,0.73,0.95,1.0,-1.0};
    static const double u_ge1[11]={1.0,1.05,1.37,2.5,4.2,9.8,25.0,100.5,1.0001,3.14159,7.77};
    static const double u_gen[11]={-3.7,-1.5,-0.5,-0.0,0.0,0.5,1.5,2.5,3.7,12.345,-0.125};
    static const double u_pos[11]={0.01,0.25,0.75,1.0,1.5,2.718,4.0,9.5,16.25,100.0,0.001};
    static const double b_rhs[11]={2.5,-2.5,1.7,-1.0,1.0,2.5,-2.5,3.0,-3.0,0.75,-0.75};
    static const double rem_a[12]={-0.0,0.0,7.0,-7.0,7.0,-7.0,1.0,-1.0,6.0,-6.0,5.0,-5.0};
    static const double rem_b[12]={1.0,-1.0,2.5,2.5,-2.5,-2.5,0.0,-0.0,3.0,3.0,INFINITY,INFINITY};
    mlx_array xu=mlx_array_new_data(u_unit,(int[]){11},1,MLX_FLOAT64);
    mlx_array x1=mlx_array_new_data(u_ge1,(int[]){11},1,MLX_FLOAT64);
    mlx_array xg=mlx_array_new_data(u_gen,(int[]){11},1,MLX_FLOAT64);
    mlx_array xp=mlx_array_new_data(u_pos,(int[]){11},1,MLX_FLOAT64);
    mlx_array xb=mlx_array_new_data(b_rhs,(int[]){11},1,MLX_FLOAT64);
    mlx_array xra=mlx_array_new_data(rem_a,(int[]){12},1,MLX_FLOAT64);
    mlx_array xrb=mlx_array_new_data(rem_b,(int[]){12},1,MLX_FLOAT64);
    switch(r->param){
        // Creation & wrappers
        case 0: RUN(mlx_ones(&y,(int[]){3,4},2,MLX_FLOAT64,cpu_s)); break;
        case 1: RUN(mlx_ones_like(&y,xg,cpu_s)); break;
        case 2: {
            mlx_array f32=mlx_array_new_data((float[]){1.f,2.f,3.f},(int[]){3},1,MLX_FLOAT32);
            RUN(mlx_ones_like_dtype(&y,f32,MLX_FLOAT64,cpu_s));
            release(f32);
            break;
        }
        case 3: RUN(mlx_tri(&y,4,5,-1,MLX_FLOAT64,cpu_s)); break;
        case 4: RUN(mlx_arange(&y,0.3,5.0,0.1,MLX_FLOAT64,cpu_s)); break;
        case 5: RUN(mlx_arange(&y,5.0,0.3,-0.1,MLX_FLOAT64,cpu_s)); break;
        case 6: RUN(mlx_degrees(&y,xg,cpu_s)); break;
        case 7: RUN(mlx_radians(&y,xg,cpu_s)); break;
        case 8: RUN(mlx_reciprocal(&y,xp,cpu_s)); break;
        case 9: {
            double sp[6]={0.0,-0.0,1.5,INFINITY,-INFINITY,NAN};
            mlx_array xs=mlx_array_new_data(sp,(int[]){6},1,MLX_FLOAT64);
            RUN(mlx_isfinite(&y,xs,cpu_s));
            release(xs);
            break;
        }
        case 10: {
            double sp[6]={0.0,-0.0,1.5,INFINITY,-INFINITY,NAN};
            mlx_array xs=mlx_array_new_data(sp,(int[]){6},1,MLX_FLOAT64);
            RUN(mlx_logical_not(&y,xs,cpu_s));
            release(xs);
            break;
        }
        case 11: RUN(mlx_outer(&y,xg,xb,cpu_s)); break;
        case 12: {
            mlx_array m=make_f64((int[]){3,4},2,11,false);
            RUN(mlx_trace(&y,m,cpu_s));
            release(m);
            break;
        }
        case 13: {
            mlx_array m=make_f64((int[]){2,3,4},3,17,false);
            RUN(mlx_trace_axes(&y,m,1,1,2,MLX_FLOAT64,cpu_s));
            release(m);
            break;
        }
        // 21 unary math ops (contiguous + strided/reversed for SIMD transcendentals)
        case 14: RUN(mlx_arccos(&y,xu,cpu_s)); break;
        case 15: { mlx_array rv=rev_f64_1d(xu,11); RUN(mlx_arccos(&y,rv,cpu_s)); release(rv); break; }
        case 16: RUN(mlx_arccosh(&y,x1,cpu_s)); break;
        case 17: { mlx_array rv=rev_f64_1d(x1,11); RUN(mlx_arccosh(&y,rv,cpu_s)); release(rv); break; }
        case 18: RUN(mlx_arcsin(&y,xu,cpu_s)); break;
        case 19: { mlx_array rv=rev_f64_1d(xu,11); RUN(mlx_arcsin(&y,rv,cpu_s)); release(rv); break; }
        case 20: RUN(mlx_arcsinh(&y,xg,cpu_s)); break;
        case 21: { mlx_array rv=rev_f64_1d(xg,11); RUN(mlx_arcsinh(&y,rv,cpu_s)); release(rv); break; }
        case 22: RUN(mlx_arctan(&y,xg,cpu_s)); break;
        case 23: { mlx_array rv=rev_f64_1d(xg,11); RUN(mlx_arctan(&y,rv,cpu_s)); release(rv); break; }
        case 24: RUN(mlx_arctanh(&y,xu,cpu_s)); break;
        case 25: { mlx_array rv=rev_f64_1d(xu,11); RUN(mlx_arctanh(&y,rv,cpu_s)); release(rv); break; }
        case 26: RUN(mlx_ceil(&y,xg,cpu_s)); break;
        case 27: RUN(mlx_cosh(&y,xg,cpu_s)); break;
        case 28: { mlx_array rv=rev_f64_1d(xg,11); RUN(mlx_cosh(&y,rv,cpu_s)); release(rv); break; }
        case 29: RUN(mlx_expm1(&y,xg,cpu_s)); break;
        case 30: { mlx_array rv=rev_f64_1d(xg,11); RUN(mlx_expm1(&y,rv,cpu_s)); release(rv); break; }
        case 31: RUN(mlx_floor(&y,xg,cpu_s)); break;
        case 32: RUN(mlx_log10(&y,xp,cpu_s)); break;
        case 33: { mlx_array rv=rev_f64_1d(xp,11); RUN(mlx_log10(&y,rv,cpu_s)); release(rv); break; }
        case 34: RUN(mlx_log1p(&y,xp,cpu_s)); break;
        case 35: { mlx_array rv=rev_f64_1d(xp,11); RUN(mlx_log1p(&y,rv,cpu_s)); release(rv); break; }
        case 36: RUN(mlx_log2(&y,xp,cpu_s)); break;
        case 37: { mlx_array rv=rev_f64_1d(xp,11); RUN(mlx_log2(&y,rv,cpu_s)); release(rv); break; }
        case 38: RUN(mlx_round(&y,xg,0,cpu_s)); break;
        case 39: RUN(mlx_round(&y,xg,2,cpu_s)); break;
        case 40: RUN(mlx_round(&y,xg,-1,cpu_s)); break;
        case 41: RUN(mlx_rsqrt(&y,xp,cpu_s)); break;
        case 42: RUN(mlx_sigmoid(&y,xg,cpu_s)); break;
        case 43: {
            double sp[7]={-2.5,-0.0,0.0,3.5,INFINITY,-INFINITY,NAN};
            mlx_array xs=mlx_array_new_data(sp,(int[]){7},1,MLX_FLOAT64);
            RUN(mlx_sign(&y,xs,cpu_s));
            release(xs);
            break;
        }
        case 44: RUN(mlx_sinh(&y,xg,cpu_s)); break;
        case 45: { mlx_array rv=rev_f64_1d(xg,11); RUN(mlx_sinh(&y,rv,cpu_s)); release(rv); break; }
        case 46: RUN(mlx_tan(&y,xg,cpu_s)); break;
        case 47: { mlx_array rv=rev_f64_1d(xg,11); RUN(mlx_tan(&y,rv,cpu_s)); release(rv); break; }
        case 48: RUN(mlx_tanh(&y,xg,cpu_s)); break;
        case 49: { mlx_array rv=rev_f64_1d(xg,11); RUN(mlx_tanh(&y,rv,cpu_s)); release(rv); break; }
        case 50: RUN(mlx_trunc(&y,xg,cpu_s)); break;
        // Binary math & logical
        case 51: RUN(mlx_arctan2(&y,xg,xb,cpu_s)); break;
        case 52: { mlx_array r1=rev_f64_1d(xg,11),r2=rev_f64_1d(xb,11); RUN(mlx_arctan2(&y,r1,r2,cpu_s)); release(r2); release(r1); break; }
        case 53: RUN(mlx_floor_divide(&y,xra,xrb,cpu_s)); break;
        case 54: RUN(mlx_remainder(&y,xra,xrb,cpu_s)); break;
        case 55: { mlx_array r1=rev_f64_1d(xra,12),r2=rev_f64_1d(xrb,12); RUN(mlx_remainder(&y,r1,r2,cpu_s)); release(r2); release(r1); break; }
        case 56: {
            mlx_vector_array dv=mlx_vector_array_new();
            OK(mlx_divmod(&dv,xra,xrb,cpu_s));
            mlx_array d0=mlx_array_new(),d1=mlx_array_new();
            OK(mlx_vector_array_get(&d0,dv,0));
            OK(mlx_vector_array_get(&d1,dv,1));
            mlx_vector_array pair=mlx_vector_array_new_data((mlx_array[]){d0,d1},2);
            RUN(mlx_stack_axis(&y,pair,0,cpu_s));
            mlx_vector_array_free(pair);
            release(d1); release(d0); mlx_vector_array_free(dv);
            break;
        }
        case 57: RUN(mlx_logaddexp(&y,xg,xb,cpu_s)); break;
        case 58: { mlx_array r1=rev_f64_1d(xg,11),r2=rev_f64_1d(xb,11); RUN(mlx_logaddexp(&y,r1,r2,cpu_s)); release(r2); release(r1); break; }
        case 59: {
            double la[6]={0.0,-0.0,1.5,0.0,NAN,-2.0};
            double lb[6]={0.0,1.0,2.0,NAN,0.0,-3.0};
            mlx_array a1=mlx_array_new_data(la,(int[]){6},1,MLX_FLOAT64);
            mlx_array b1=mlx_array_new_data(lb,(int[]){6},1,MLX_FLOAT64);
            mlx_array o0=mlx_array_new(),o1=mlx_array_new(),o2=mlx_array_new();
            OK(mlx_logical_and(&o0,a1,b1,cpu_s));
            OK(mlx_logical_or(&o1,a1,b1,cpu_s));
            OK(mlx_logical_xor(&o2,a1,b1,cpu_s));
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){o0,o1,o2},3);
            RUN(mlx_stack_axis(&y,v,0,cpu_s));
            mlx_vector_array_free(v);
            release(o2); release(o1); release(o0); release(b1); release(a1);
            break;
        }
        // Shape / movement / indexing / GEMM wrappers
        case 60: {
            mlx_array c=make_f64((int[]){2,1,4},3,11,false);
            mlx_array a=make_f64((int[]){2,3,5},3,17,false);
            mlx_array b=make_f64((int[]){1,5,4},3,23,false);
            RUN(mlx_addmm(&y,c,a,b,1.5f,0.75f,cpu_s));
            release(b); release(a); release(c);
            break;
        }
        case 61: {
            mlx_array m=make_f64((int[]){2,3},2,11,false);
            mlx_array r0=mlx_array_new(),r1=mlx_array_new(),r2=mlx_array_new(),r3=mlx_array_new();
            OK(mlx_repeat(&r0,m,2,cpu_s));
            OK(mlx_repeat_axis(&r1,m,2,1,cpu_s));
            OK(mlx_tile(&r2,m,(int[]){1,2},2,cpu_s));
            OK(mlx_diff(&r3,r2,1,1,cpu_s));
            mlx_array f0=mlx_array_new(),f1=mlx_array_new(),f2=mlx_array_new(),f3=mlx_array_new();
            OK(mlx_flatten(&f0,r0,0,-1,cpu_s));
            OK(mlx_flatten(&f1,r1,0,-1,cpu_s));
            OK(mlx_flatten(&f2,r2,0,-1,cpu_s));
            OK(mlx_flatten(&f3,r3,0,-1,cpu_s));
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){f0,f1,f2,f3},4);
            RUN(mlx_concatenate_axis(&y,v,0,cpu_s));
            mlx_vector_array_free(v);
            release(f3); release(f2); release(f1); release(f0);
            release(r3); release(r2); release(r1); release(r0); release(m);
            break;
        }
        case 62: {
            mlx_array m=make_f64((int[]){3,4},2,11,false);
            mlx_array idx1=mlx_array_new_data((int32_t[]){5,0,-1,3},(int[]){4},1,MLX_INT32);
            mlx_array idx2=mlx_array_new_data((int32_t[]){2,0,1,3, 0,3,2,1, 1,2,0,3},(int[]){3,4},2,MLX_INT32);
            mlx_array t0=mlx_array_new(),t1=mlx_array_new(),tf=mlx_array_new();
            OK(mlx_take(&t0,m,idx1,cpu_s));
            OK(mlx_take_along_axis(&t1,m,idx2,1,cpu_s));
            OK(mlx_flatten(&tf,t1,0,-1,cpu_s));
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){t0,tf},2);
            RUN(mlx_concatenate_axis(&y,v,0,cpu_s));
            mlx_vector_array_free(v);
            release(tf); release(t1); release(t0); release(idx2); release(idx1); release(m);
            break;
        }
        case 63: {
            double seq_v[6]={-1.0,0.0,2.0,2.0,5.0,NAN};
            double val_v[7]={-2.0,-0.0,0.0,2.0,3.0,6.0,NAN};
            mlx_array seq=mlx_array_new_data(seq_v,(int[]){6},1,MLX_FLOAT64);
            mlx_array vals=mlx_array_new_data(val_v,(int[]){7},1,MLX_FLOAT64);
            mlx_array sl=mlx_array_new(),sr=mlx_array_new();
            OK(mlx_searchsorted(&sl,seq,vals,"left",cpu_s));
            OK(mlx_searchsorted(&sr,seq,vals,"right",cpu_s));
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){sl,sr},2);
            RUN(mlx_stack_axis(&y,v,0,cpu_s));
            mlx_vector_array_free(v);
            release(sr); release(sl); release(vals); release(seq);
            break;
        }
        case 64: {
            // Stock ops.cpp:6211-6228 flatten path: a[4,1,256] @ b[256,8] + c[8] -> single [4,256] dgemm.
            mlx_array c=make_f64((int[]){8},1,11,false);
            mlx_array a=make_f64((int[]){4,1,256},3,17,false);
            mlx_array b=make_f64((int[]){256,8},2,23,false);
            RUN(mlx_addmm(&y,c,a,b,1.25f,0.5f,cpu_s));
            release(b); release(a); release(c);
            break;
        }
        case 65: {
            double av[8]={(double)INFINITY,-(double)INFINITY,1.0,0.0,-0.0,(double)NAN,-7.0,7.0};
            double bv[8]={1.0,1.0,0.0,0.0,1.0,1.0,2.5,-2.5};
            mlx_array a=mlx_array_new_data(av,(int[]){8},1,MLX_FLOAT64);
            mlx_array b=mlx_array_new_data(bv,(int[]){8},1,MLX_FLOAT64);
            mlx_vector_array dv=mlx_vector_array_new();
            OK(mlx_divmod(&dv,a,b,cpu_s));
            RUN(mlx_stack_axis(&y,dv,0,cpu_s));
            mlx_vector_array_free(dv);
            release(b); release(a);
            break;
        }
        case 66: {
            // K==0 with beta==1 copies c directly (preserving signaling NaN bits).
            uint64_t snan_bits=0x7ff0000000000001ULL;
            double cv[4]={0.0,1.5,-0.0,2.25};
            memcpy(&cv[0],&snan_bits,sizeof(double));
            mlx_array c=mlx_array_new_data(cv,(int[]){2,2},2,MLX_FLOAT64);
            mlx_array a=mlx_array_new_data(NULL,(int[]){2,0},2,MLX_FLOAT64);
            mlx_array b=mlx_array_new_data(NULL,(int[]){0,2},2,MLX_FLOAT64);
            RUN(mlx_addmm(&y,c,a,b,1.0f,1.0f,cpu_s));
            release(b); release(a); release(c);
            break;
        }
    }
    release(xrb); release(xra); release(xb); release(xp); release(xg); release(x1); release(xu);
}

// FORM: f64_probe_1263 seeds=0 rank=1..1 param=0..1
static void f_f64_probe_1263(const row *r) {
    if(r->param==0){
        // #1263 Probe 1: mlx_view shares underlying buffer on f64 <-> u64 (mutation visible through view).
        double init_v[2]={1.0,2.0};
        mlx_array a=mlx_array_new_data(init_v,(int[]){2},1,MLX_FLOAT64);
        mlx_array v=mlx_array_new();
        OK(mlx_view(&v,a,MLX_UINT64,cpu_s));
        OK(mlx_array_eval(v));
        const uint64_t *vp=mlx_array_data_uint64(v);
        uint64_t before=vp[0];
        double *ap=(double*)mlx_array_data_float64(a);
        ap[0]=3.5;
        uint64_t after=vp[0];
        int32_t out_vals[4]={
            (int32_t)(before>>32),(int32_t)(before&0xffffffffu),
            (int32_t)(after>>32),(int32_t)(after&0xffffffffu),
        };
        emit_ints(r->id,out_vals,4);
        release(v); release(a);
    }else{
        // #1263 Probe 2: mlx_full with f64 scalar into f32 target refuses GPU and succeeds on CPU.
        mlx_array sc=mlx_array_new_double(2.5);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t gpu_refused=(mlx_full(&out,(int[]){4},1,sc,MLX_FLOAT32,s)!=0)?1:0;
        mlx_set_error_handler(report_error,NULL,NULL);
        OK(mlx_full(&out,(int[]){4},1,sc,MLX_FLOAT32,cpu_s));
        OK(mlx_array_eval(out));
        const float *fp=mlx_array_data_float32(out);
        int32_t cpu_bits=0;
        memcpy(&cpu_bits,&fp[0],4);
        int32_t out_vals[2]={gpu_refused,cpu_bits};
        emit_ints(r->id,out_vals,2);
        release(out); release(sc);
    }
}

// FORM: f64_bucket_b_1295 seeds=0 rank=1..1 param=0..39
static void f_f64_bucket_b_1295(const row *r) {
    note_input(r,MLX_FLOAT64);
    mlx_array no_arr=mlx_array_new();
    mlx_array rkey=mlx_array_new();
    switch(r->param){
        // Group 1: scatter & slice updates (0..11)
        case 0: {
            mlx_array a=make_f64((int[]){3,4},2,11,false);
            mlx_array idx=mlx_array_new_data((int32_t[]){2,0,1,2, 1,2,0,1},(int[]){2,4},2,MLX_INT32);
            mlx_array v=make_f64((int[]){2,4},2,17,false);
            RUN(mlx_put_along_axis(&y,a,idx,v,0,cpu_s));
            release(v); release(idx); release(a);
            break;
        }
        case 1: {
            mlx_array a=make_f64((int[]){3,4},2,11,false);
            mlx_array idx=mlx_array_new_data((int32_t[]){0,0,2,-1, 0,1,2,-1},(int[]){2,4},2,MLX_INT32);
            mlx_array v=make_f64((int[]){2,4},2,19,false);
            RUN(mlx_scatter_add_axis(&y,a,idx,v,0,cpu_s));
            release(v); release(idx); release(a);
            break;
        }
        case 2: {
            mlx_array a=make_f64((int[]){2,3,2},3,11,false);
            mlx_array m=mlx_array_new_data((bool[]){1,0,1, 0,1,0},(int[]){2,3},2,MLX_BOOL);
            mlx_array src=make_f64((int[]){3,2},2,23,false);
            RUN(mlx_masked_scatter(&y,a,m,src,cpu_s));
            release(src); release(m); release(a);
            break;
        }
        case 3: {
            mlx_array a=make_f64((int[]){4,5},2,11,false);
            mlx_array st=mlx_array_new_data((int32_t[]){1,2},(int[]){2},1,MLX_INT32);
            RUN(mlx_slice_dynamic(&y,a,st,(int[]){0,1},2,(int[]){2,3},2,cpu_s));
            release(st); release(a);
            break;
        }
        case 4: {
            mlx_array a=make_f64((int[]){4,5},2,11,false);
            mlx_array u=make_f64((int[]){2,3},2,29,false);
            mlx_array st=mlx_array_new_data((int32_t[]){1,2},(int[]){2},1,MLX_INT32);
            RUN(mlx_slice_update_dynamic(&y,a,u,st,(int[]){0,1},2,cpu_s));
            release(st); release(u); release(a);
            break;
        }
        case 5: {
            mlx_array a=make_f64((int[]){4,5},2,11,false);
            mlx_array u=make_f64((int[]){2,3},2,31,false);
            RUN(mlx_slice_update(&y,a,u,(int[]){3,0},2,(int[]){-5,5},2,(int[]){-2,2},2,cpu_s));
            release(u); release(a);
            break;
        }
        case 6:
        case 7:
        case 8:
        case 9: {
            // Pairs all 4 signed-zero/NaN edges: (+0,-0), (-0,+0), (NaN,1.5), (2.0,NaN).
            double av[6]={0.0,-0.0,1.0,(double)NAN,2.0,-3.0};
            double uv[4]={-0.0,0.0,1.5,(double)NAN};
            mlx_array a=mlx_array_new_data(av,(int[]){2,3},2,MLX_FLOAT64);
            mlx_array u=mlx_array_new_data(uv,(int[]){2,2},2,MLX_FLOAT64);
            if(r->param==6) RUN(mlx_slice_update_add(&y,a,u,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,cpu_s));
            else if(r->param==7) RUN(mlx_slice_update_max(&y,a,u,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,cpu_s));
            else if(r->param==8) RUN(mlx_slice_update_min(&y,a,u,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,cpu_s));
            else RUN(mlx_slice_update_prod(&y,a,u,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,cpu_s));
            release(u); release(a);
            break;
        }
        case 10:
        case 11: {
            double av[10]={0.0,-0.0,1.0,(double)NAN,2.0, -1.0,3.0,-2.0,0.5,4.0};
            double uv[10]={-0.0,0.0,(double)NAN,1.0,-5.0, 2.0,-0.0,0.0,1.5,-1.0};
            mlx_array a=mlx_array_new_data(av,(int[]){2,5},2,MLX_FLOAT64);
            mlx_array u=mlx_array_new_data(uv,(int[]){2,1,5},3,MLX_FLOAT64);
            mlx_array ix=mlx_array_new_data((int32_t[]){0,0},(int[]){2},1,MLX_INT32);
            mlx_vector_array iv=mlx_vector_array_new_data((mlx_array[]){ix},1);
            if(r->param==10){
                mlx_array o0=mlx_array_new(),o1=mlx_array_new(),o2=mlx_array_new();
                OK(mlx_scatter(&o0,a,iv,u,(int[]){0},1,cpu_s));
                OK(mlx_scatter_add(&o1,a,iv,u,(int[]){0},1,cpu_s));
                OK(mlx_scatter_prod(&o2,a,iv,u,(int[]){0},1,cpu_s));
                mlx_vector_array stk=mlx_vector_array_new_data((mlx_array[]){o0,o1,o2},3);
                RUN(mlx_stack_axis(&y,stk,0,cpu_s));
                mlx_vector_array_free(stk);
                release(o2); release(o1); release(o0);
            }else{
                mlx_array o0=mlx_array_new(),o1=mlx_array_new();
                OK(mlx_scatter_max(&o0,a,iv,u,(int[]){0},1,cpu_s));
                OK(mlx_scatter_min(&o1,a,iv,u,(int[]){0},1,cpu_s));
                mlx_vector_array stk=mlx_vector_array_new_data((mlx_array[]){o0,o1},2);
                RUN(mlx_stack_axis(&y,stk,0,cpu_s));
                mlx_vector_array_free(stk);
                release(o1); release(o0);
            }
            mlx_vector_array_free(iv); release(ix); release(u); release(a);
            break;
        }
        // Group 2: conv_transpose{1d,2d,3d} & segmented_mm (12..15)
        case 12: {
            mlx_array x=make_f64((int[]){1,4,2},3,11,false);
            mlx_array w=make_f64((int[]){3,3,2},3,13,false);
            RUN(mlx_conv_transpose1d(&y,x,w,2,1,1,1,1,cpu_s));
            release(w); release(x);
            break;
        }
        case 13: {
            mlx_array x=make_f64((int[]){1,3,3,2},4,11,false);
            mlx_array w=make_f64((int[]){2,2,2,2},4,13,false);
            RUN(mlx_conv_transpose2d(&y,x,w,2,2,1,0,1,1,0,0,1,cpu_s));
            release(w); release(x);
            break;
        }
        case 14: {
            mlx_array x=make_f64((int[]){1,2,2,2,2},5,11,false);
            mlx_array w=make_f64((int[]){2,2,2,2,2},5,13,false);
            RUN(mlx_conv_transpose3d(&y,x,w,1,1,1,0,0,0,1,1,1,0,0,0,1,cpu_s));
            release(w); release(x);
            break;
        }
        case 15: {
            mlx_array a=make_f64((int[]){3,6},2,11,false);
            mlx_array b=make_f64((int[]){6,4},2,17,false);
            mlx_array segs=mlx_array_new_data((int32_t[]){0,2, 2,6, 4,4},(int[]){3,2},2,MLX_INT32);
            RUN(mlx_segmented_mm(&y,a,b,segs,cpu_s));
            release(segs); release(b); release(a);
            break;
        }
        // Group 3: random distributions (16..22)
        case 16: {
            OK(mlx_random_key(&rkey,42));
            RUN(mlx_random_normal(&y,(int[]){2,5},2,MLX_FLOAT64,1.25f,0.75f,rkey,cpu_s));
            break;
        }
        case 17: {
            OK(mlx_random_key(&rkey,42));
            mlx_array lc=make_f64((int[]){1,5},2,11,false);
            mlx_array sc=make_f64((int[]){2,1},2,13,true);
            RUN(mlx_random_normal_broadcast(&y,(int[]){2,5},2,MLX_FLOAT64,lc,sc,rkey,cpu_s));
            release(sc); release(lc);
            break;
        }
        case 18: {
            OK(mlx_random_key(&rkey,42));
            RUN(mlx_random_laplace(&y,(int[]){2,5},2,MLX_FLOAT64,-0.5f,1.5f,rkey,cpu_s));
            break;
        }
        case 19: {
            OK(mlx_random_key(&rkey,42));
            RUN(mlx_random_gumbel(&y,(int[]){2,5},2,MLX_FLOAT64,rkey,cpu_s));
            break;
        }
        case 20: {
            OK(mlx_random_key(&rkey,42));
            mlx_array p=mlx_array_new_data((double[]){0.0,0.25,0.5,0.75,1.0},(int[]){5},1,MLX_FLOAT64);
            RUN(mlx_random_bernoulli(&y,p,(int[]){3,5},2,rkey,cpu_s));
            release(p);
            break;
        }
        case 21: {
            OK(mlx_random_key(&rkey,42));
            mlx_array logits=make_f64((int[]){3,5},2,11,false);
            RUN(mlx_random_categorical(&y,logits,-1,rkey,cpu_s));
            release(logits);
            break;
        }
        case 22: {
            OK(mlx_random_key(&rkey,42));
            mlx_array l1=make_f64((int[]){5},1,11,false);
            mlx_array o0=mlx_array_new(),o1=mlx_array_new(),f0=mlx_array_new(),f1=mlx_array_new();
            OK(mlx_random_categorical_num_samples(&o0,l1,-1,4,rkey,cpu_s));
            OK(mlx_random_categorical_shape(&o1,l1,-1,(int[]){2,3},2,rkey,cpu_s));
            OK(mlx_flatten(&f0,o0,0,-1,cpu_s));
            OK(mlx_flatten(&f1,o1,0,-1,cpu_s));
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){f0,f1},2);
            RUN(mlx_concatenate_axis(&y,v,0,cpu_s));
            mlx_vector_array_free(v);
            release(f1); release(f0); release(o1); release(o0); release(l1);
            break;
        }
        // Group 4: fast_rms_norm, fast_layer_norm, fast_rope{,_dynamic}, dequantize, save_safetensors (23..28)
        case 23: {
            mlx_array x=make_f64((int[]){3,17},2,11,false);
            mlx_array w=make_f64((int[]){17},1,13,false);
            RUN(mlx_fast_rms_norm(&y,x,w,1e-5f,cpu_s));
            release(w); release(x);
            break;
        }
        case 24: {
            mlx_array x=make_f64((int[]){3,17},2,11,false);
            mlx_array w=make_f64((int[]){17},1,13,false);
            mlx_array b=make_f64((int[]){17},1,19,false);
            RUN(mlx_fast_layer_norm(&y,x,w,b,1e-5f,cpu_s));
            release(b); release(w); release(x);
            break;
        }
        case 25: {
            mlx_array x=make_f64((int[]){2,2,3,6},4,11,false);
            mlx_optional_float base={10000.f,true};
            RUN(mlx_fast_rope(&y,x,4,false,base,1.f,3,no_arr,cpu_s));
            release(x);
            break;
        }
        case 26: {
            mlx_array x=make_f64((int[]){2,2,3,6},4,11,false);
            mlx_array freqs=mlx_array_new_data((double[]){1.0,100.0},(int[]){2},1,MLX_FLOAT64);
            mlx_array offs=mlx_array_new_data((int32_t[]){2,5},(int[]){2},1,MLX_INT32);
            mlx_optional_float no_base={0};
            RUN(mlx_fast_rope_dynamic(&y,x,4,true,no_base,0.5f,offs,freqs,cpu_s));
            release(offs); release(freqs); release(x);
            break;
        }
        case 27: {
            mlx_array w_f32=mlx_array_new();
            mlx_array src=make_f64((int[]){2,64},2,11,false);
            OK(mlx_astype(&w_f32,src,MLX_FLOAT32,cpu_s));
            mlx_vector_array qv=mlx_vector_array_new();
            OK(mlx_quantize(&qv,w_f32,(mlx_optional_int){32,true},(mlx_optional_int){4,true},"affine",no_arr,cpu_s));
            mlx_array qw=mlx_array_new(),qs=mlx_array_new(),qb=mlx_array_new();
            OK(mlx_vector_array_get(&qw,qv,0));
            OK(mlx_vector_array_get(&qs,qv,1));
            OK(mlx_vector_array_get(&qb,qv,2));
            mlx_array qs64=mlx_array_new(),qb64=mlx_array_new();
            OK(mlx_astype(&qs64,qs,MLX_FLOAT64,cpu_s));
            OK(mlx_astype(&qb64,qb,MLX_FLOAT64,cpu_s));
            mlx_array o0=mlx_array_new(),o1=mlx_array_new();
            OK(mlx_dequantize(&o0,qw,qs,qb,(mlx_optional_int){32,true},(mlx_optional_int){4,true},"affine",no_arr,(mlx_optional_dtype){MLX_FLOAT64,true},cpu_s));
            OK(mlx_dequantize(&o1,qw,qs64,qb64,(mlx_optional_int){32,true},(mlx_optional_int){4,true},"affine",no_arr,(mlx_optional_dtype){MLX_FLOAT64,true},cpu_s));
            mlx_vector_array stk=mlx_vector_array_new_data((mlx_array[]){o0,o1},2);
            RUN(mlx_stack_axis(&y,stk,0,cpu_s));
            mlx_vector_array_free(stk);
            release(o1); release(o0); release(qb64); release(qs64);
            release(qb); release(qs); release(qw); mlx_vector_array_free(qv);
            release(src); release(w_f32);
            break;
        }
        case 28: {
            // fp_dequantize in float64: mxfp4, nvfp4 (with f32 global_scale), and mxfp8.
            uint32_t w4[4]={0x01234567u,0x89abcdefu,0x76543210u,0xfedcba98u};
            uint8_t s_mxfp4[1]={126u};
            uint8_t s_nvfp4[2]={0x38u,0x40u};
            uint32_t w8[8]={0x383c4044u,0xb8bcc0c4u,0x20283034u,0xa0a8b0b4u,0x01020408u,0x81828488u,0x484c5054u,0xc8ccd0d4u};
            uint8_t s_mxfp8[1]={128u};
            mlx_array aw4=mlx_array_new_data(w4,(int[]){1,4},2,MLX_UINT32);
            mlx_array as4=mlx_array_new_data(s_mxfp4,(int[]){1,1},2,MLX_UINT8);
            mlx_array asn=mlx_array_new_data(s_nvfp4,(int[]){1,2},2,MLX_UINT8);
            mlx_array aw8=mlx_array_new_data(w8,(int[]){1,8},2,MLX_UINT32);
            mlx_array as8=mlx_array_new_data(s_mxfp8,(int[]){1,1},2,MLX_UINT8);
            mlx_array gs32=mlx_array_new_float(3.5f);
            mlx_array o0=mlx_array_new(),o1=mlx_array_new(),o2=mlx_array_new();
            OK(mlx_dequantize(&o0,aw4,as4,no_arr,(mlx_optional_int){32,true},(mlx_optional_int){4,true},"mxfp4",no_arr,(mlx_optional_dtype){MLX_FLOAT64,true},cpu_s));
            OK(mlx_dequantize(&o1,aw4,asn,no_arr,(mlx_optional_int){16,true},(mlx_optional_int){4,true},"nvfp4",gs32,(mlx_optional_dtype){MLX_FLOAT64,true},cpu_s));
            OK(mlx_dequantize(&o2,aw8,as8,no_arr,(mlx_optional_int){32,true},(mlx_optional_int){8,true},"mxfp8",no_arr,(mlx_optional_dtype){MLX_FLOAT64,true},cpu_s));
            mlx_vector_array stk=mlx_vector_array_new_data((mlx_array[]){o0,o1,o2},3);
            RUN(mlx_stack_axis(&y,stk,0,cpu_s));
            mlx_vector_array_free(stk);
            release(o2); release(o1); release(o0); release(gs32);
            release(as8); release(aw8); release(asn); release(as4); release(aw4);
            break;
        }
        case 29: {
            // fast_rope_dynamic with 1-D [1] offset vector.
            mlx_array x=make_f64((int[]){2,2,3,6},4,11,false);
            mlx_array off1=mlx_array_new_data((int32_t[]){4},(int[]){1},1,MLX_INT32);
            mlx_optional_float base={10000.f,true};
            RUN(mlx_fast_rope_dynamic(&y,x,4,false,base,1.f,off1,no_arr,cpu_s));
            release(off1); release(x);
            break;
        }
        case 30: {
            // segmented_mm with transposed operands and s0 > 0.
            mlx_array a0=make_f64((int[]){6,3},2,11,false);
            mlx_array b0=make_f64((int[]){4,6},2,17,false);
            mlx_array at=mlx_array_new(),bt=mlx_array_new();
            OK(mlx_transpose(&at,a0,cpu_s));
            OK(mlx_transpose(&bt,b0,cpu_s));
            mlx_array segs=mlx_array_new_data((int32_t[]){1,4, 2,6},(int[]){2,2},2,MLX_INT32);
            RUN(mlx_segmented_mm(&y,at,bt,segs,cpu_s));
            release(segs); release(bt); release(at); release(b0); release(a0);
            break;
        }
        case 31: {
            // slice_update_max / min SIMD threshold (suffix == 35 >= 32): SIMD lanes 0..31 vs scalar tail 32..34.
            double zv[70]={0.0};
            double nan_dst_arr[70], nan_upd_arr[35];
            uint64_t b_dst=0x7ff8000000000123ULL, b_upd=0x7ff8000000000456ULL;
            for(int i=0;i<70;i++) memcpy(&nan_dst_arr[i],&b_dst,8);
            for(int i=0;i<35;i++) memcpy(&nan_upd_arr[i],&b_upd,8);
            mlx_array z=mlx_array_new_data(zv,(int[]){2,35},2,MLX_FLOAT64);
            mlx_array neg0=mlx_array_new_double(-0.0);
            mlx_array nd=mlx_array_new_data(nan_dst_arr,(int[]){2,35},2,MLX_FLOAT64);
            mlx_array nu=mlx_array_new_data(nan_upd_arr,(int[]){1,35},2,MLX_FLOAT64);
            mlx_array o0=mlx_array_new(),o1=mlx_array_new(),o2=mlx_array_new();
            OK(mlx_slice_update_max(&o0,z,neg0,(int[]){0,0},2,(int[]){1,35},2,(int[]){1,1},2,cpu_s));
            OK(mlx_slice_update_min(&o1,z,neg0,(int[]){0,0},2,(int[]){1,35},2,(int[]){1,1},2,cpu_s));
            OK(mlx_slice_update_max(&o2,nd,nu,(int[]){0,0},2,(int[]){1,35},2,(int[]){1,1},2,cpu_s));
            mlx_vector_array stk=mlx_vector_array_new_data((mlx_array[]){o0,o1,o2},3);
            RUN(mlx_stack_axis(&y,stk,0,cpu_s));
            mlx_vector_array_free(stk);
            release(o2); release(o1); release(o0); release(nu); release(nd); release(neg0); release(z);
            break;
        }
        case 32: {
            // rms_norm / layer_norm with 10 rows: rows 0..7 hit simd_precise_rsqrt, rows 8..9 hit 1/sqrt tail.
            mlx_array x=make_f64((int[]){10,8},2,42,false);
            mlx_array w=make_f64((int[]){8},1,43,false);
            mlx_array o0=mlx_array_new(),o1=mlx_array_new();
            OK(mlx_fast_rms_norm(&o0,x,w,1e-5f,cpu_s));
            OK(mlx_fast_layer_norm(&o1,x,w,no_arr,1e-5f,cpu_s));
            mlx_vector_array stk=mlx_vector_array_new_data((mlx_array[]){o0,o1},2);
            RUN(mlx_stack_axis(&y,stk,0,cpu_s));
            mlx_vector_array_free(stk);
            release(o1); release(o0); release(w); release(x);
            break;
        }
        case 33: {
            // rms_norm / layer_norm on col-contiguous transposed input [4, 16] (stride[-1] == 4 != 1).
            mlx_array x0=make_f64((int[]){16,4},2,51,false);
            mlx_array xt=mlx_array_new();
            OK(mlx_transpose(&xt,x0,cpu_s));
            mlx_array w=make_f64((int[]){16},1,53,false);
            mlx_array o0=mlx_array_new(),o1=mlx_array_new();
            OK(mlx_fast_rms_norm(&o0,xt,w,1e-5f,cpu_s));
            OK(mlx_fast_layer_norm(&o1,xt,w,no_arr,1e-5f,cpu_s));
            mlx_vector_array stk=mlx_vector_array_new_data((mlx_array[]){o0,o1},2);
            RUN(mlx_stack_axis(&y,stk,0,cpu_s));
            mlx_vector_array_free(stk);
            release(o1); release(o0); release(w); release(xt); release(x0);
            break;
        }
        case 34: {
            // rope 8-lane sincos_checked chunking: scalar offset (theta len 4 -> tail) vs vec offset (len 8 -> 8-lane).
            mlx_array x=make_f64((int[]){2,1,1,8},4,61,false);
            mlx_array freqs=mlx_array_new_data((float[]){1e-6f,1.0f,2.0f,3.0f},(int[]){4},1,MLX_FLOAT32);
            mlx_array offs=mlx_array_new_data((int32_t[]){10,10},(int[]){2},1,MLX_INT32);
            mlx_optional_float no_base={0};
            mlx_array o0=mlx_array_new(),o1=mlx_array_new();
            OK(mlx_fast_rope(&o0,x,8,false,no_base,1.0f,10,freqs,cpu_s));
            OK(mlx_fast_rope_dynamic(&o1,x,8,false,no_base,1.0f,offs,freqs,cpu_s));
            mlx_vector_array stk=mlx_vector_array_new_data((mlx_array[]){o0,o1},2);
            RUN(mlx_stack_axis(&y,stk,0,cpu_s));
            mlx_vector_array_free(stk);
            release(o1); release(o0); release(offs); release(freqs); release(x);
            break;
        }
        case 35: {
            // block_masked_mm with f32 a,b and f64 mask_out on CPU (casts mask to f32).
            mlx_array a64=make_f64((int[]){32,32},2,71,false);
            mlx_array b64=make_f64((int[]){32,32},2,73,false);
            mlx_array a32=mlx_array_new(),b32=mlx_array_new();
            OK(mlx_astype(&a32,a64,MLX_FLOAT32,cpu_s));
            OK(mlx_astype(&b32,b64,MLX_FLOAT32,cpu_s));
            mlx_array m64=mlx_array_new_data((double[]){0.5},(int[]){1,1},2,MLX_FLOAT64);
            RUN(mlx_block_masked_mm(&y,a32,b32,32,m64,no_arr,no_arr,cpu_s));
            release(m64); release(b32); release(a32); release(b64); release(a64);
            break;
        }
        case 36: {
            // slice_dynamic / slice_update_dynamic int8(-1)->255 & segmented_mm [-1,3] zero-fill.
            mlx_array arr=mlx_array_new();
            OK(mlx_arange(&arr,0.0,300.0,1.0,MLX_FLOAT64,cpu_s));
            mlx_array neg1=mlx_array_new_data((int8_t[]){-1},(int[]){1},1,MLX_INT8);
            mlx_array upd=mlx_array_new_data((double[]){999.0},(int[]){1},1,MLX_FLOAT64);
            mlx_array sd=mlx_array_new(),sud=mlx_array_new(),sud_sub=mlx_array_new();
            OK(mlx_slice_dynamic(&sd,arr,neg1,(int[]){0},1,(int[]){1},1,cpu_s));
            OK(mlx_slice_update_dynamic(&sud,arr,upd,neg1,(int[]){0},1,cpu_s));
            OK(mlx_slice(&sud_sub,sud,(int[]){254},1,(int[]){257},1,(int[]){1},1,cpu_s));
            mlx_array am=make_f64((int[]){2,4},2,81,false);
            mlx_array bm=make_f64((int[]){4,2},2,83,false);
            mlx_array segs=mlx_array_new_data((int32_t[]){-1,3, 0,2},(int[]){2,2},2,MLX_INT32);
            mlx_array smm=mlx_array_new(),smm_f=mlx_array_new();
            OK(mlx_segmented_mm(&smm,am,bm,segs,cpu_s));
            OK(mlx_flatten(&smm_f,smm,0,-1,cpu_s));
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){sd,sud_sub,smm_f},3);
            RUN(mlx_concatenate_axis(&y,v,0,cpu_s));
            mlx_vector_array_free(v);
            release(smm_f); release(smm); release(segs); release(bm); release(am);
            release(sud_sub); release(sud); release(sd); release(upd); release(neg1); release(arr);
            break;
        }
        case 37: {
            // Whole-array same-dtype same-shape slice_update returns upd directly (no SliceUpdate primitive -> succeeds on GPU).
            mlx_array a=make_f64((int[]){3,4},2,11,false);
            mlx_array u=make_f64((int[]){3,4},2,17,false);
            RUN(mlx_slice_update(&y,a,u,(int[]){0,0},2,(int[]){3,4},2,(int[]){1,1},2,s));
            release(u); release(a);
            break;
        }
        case 38: {
            // Whole-array slice_update with f32 update refuses on GPU (astype float32 -> float64 on GPU).
            mlx_array a=make_f64((int[]){3,4},2,11,false);
            mlx_array u32=make(MLX_FLOAT32,(int[]){3,4},2,17);
            mlx_array out=mlx_array_new();
            g_f64_gpu_msg_hit=0;
            mlx_set_error_handler(count_f64_gpu_error,NULL,NULL);
            int32_t ref=check_f64_gpu_refused(mlx_slice_update(&out,a,u32,(int[]){0,0},2,(int[]){3,4},2,(int[]){1,1},2,s));
            mlx_set_error_handler(report_error,NULL,NULL);
            emit_ints(r->id,&ref,1);
            release(out); release(u32); release(a);
            break;
        }
        case 39: {
            // Whole-array slice_update with broadcast update refuses on GPU (broadcast_to float64 on GPU).
            mlx_array a=make_f64((int[]){3,4},2,11,false);
            mlx_array row14=make_f64((int[]){1,4},2,17,false);
            mlx_array out=mlx_array_new();
            g_f64_gpu_msg_hit=0;
            mlx_set_error_handler(count_f64_gpu_error,NULL,NULL);
            int32_t ref=check_f64_gpu_refused(mlx_slice_update(&out,a,row14,(int[]){0,0},2,(int[]){3,4},2,(int[]){1,1},2,s));
            mlx_set_error_handler(report_error,NULL,NULL);
            emit_ints(r->id,&ref,1);
            release(out); release(row14); release(a);
            break;
        }
    }
    release(rkey); release(no_arr);
}
