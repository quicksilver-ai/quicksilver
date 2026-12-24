// Parity forms for fft (included via forms.inc; metadata parsed by parity.py).

// Hadamard transform over the last axis, m*2^k long. param 0 default scale, 1 scale 0.5, 2 scale 1,
// 3 transposed input, 4 the last axis sliced from a wider array, 5 a scalar, 6 a scalar with scale 1.
// FORM: hadamard seeds=1 rank=1..6 param=0..6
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
// FORM: fftshift seeds=1 rank=2..2 param=0..3,10..13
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
// FORM: fftfreq seeds=0 rank=1..1 param=0..2
static void f_fftfreq(const row *r) {
    int n=r->dims[0];
    if(r->param==0) RUN(mlx_fft_fftfreq(&y,n,0.3,s));
    else RUN(mlx_fft_rfftfreq(&y,2*(n-1)+(r->param==2),0.3,s));
}

// FORM: fft_hadamard_refusals seeds=1 rank=2..2 param=-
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

// FORM: fft_1369 seeds=0 rank=1..3 param=0..7,10..13,15..33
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

// #1484: CPU-stream Hadamard transform accumulates in f32 before rounding to f16/bf16.
// param: 0 = [2048, 1, 2048, 0..0] len 24 with scale=1.0; 1 = signed_in default scale; 2 = scale 0.5; 3 = transposed.
// FORM: hadamard_cpu_1484 seeds=1 rank=1..2 param=0..3
static void f_hadamard_cpu_1484(const row *r) {
    if(r->param==0) {
        note_input(r,r->dt);
        float vals[24]={0};
        vals[0]=2048.0f; vals[1]=1.0f; vals[2]=2048.0f;
        mlx_array xf=mlx_array_new_data(vals,(int[]){24},1,MLX_FLOAT32);
        mlx_array x=mlx_array_new();
        OK(mlx_astype(&x,xf,r->dt,cpu_s));
        mlx_optional_float sc={.value=1.0f,.has_value=true};
        RUN(mlx_hadamard_transform(&y,x,sc,cpu_s));
        release(x); release(xf);
        return;
    }
    mlx_array x=signed_in(r,0),v=mlx_array_new();
    mlx_optional_float sc={0};
    if(r->param==2) sc=(mlx_optional_float){.value=0.5f,.has_value=true};
    if(r->param==3) OK(mlx_transpose(&v,x,cpu_s));
    RUN(mlx_hadamard_transform(&y,r->param==3?v:x,sc,cpu_s));
    release(v); release(x);
}
