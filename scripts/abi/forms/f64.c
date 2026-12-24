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
    mlx_vector_array catvin=mlx_vector_array_new_data((mlx_array[]){a,b},2);
    mlx_vector_array bvout=mlx_vector_array_new();
    int32_t refused[55];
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
    mlx_set_error_handler(report_error,NULL,NULL);
    OK(remove(npy_path));
    emit_ints(r->id,refused,55);
    mlx_vector_array_free(bvout); mlx_vector_array_free(catvin); mlx_vector_array_free(bvin);
    release(u64_cast); release(out); release(f32); release(sc); release(sq); release(col); release(a); release(b);
}

// FORM: f64_device_refusals seeds=1 rank=2..2 param=-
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

// FORM: f64_tostring seeds=0 rank=0..0 param=-
static void f_f64_tostring(const row *r) {
    const double vals[7]={1e300,1e-50,1.2345649999,-0.0,(double)NAN,(double)INFINITY,-(double)INFINITY};
    mlx_array a=mlx_array_new_data(vals,(int[]){7},1,MLX_FLOAT64);
    emit_string(r->id,a);
    release(a);
}
