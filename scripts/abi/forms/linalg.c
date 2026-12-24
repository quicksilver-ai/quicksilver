// Parity forms for linalg (included via forms.inc; metadata parsed by parity.py).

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
// FORM: linalg_cpu_1369 seeds=0 rank=0..2 param=0..44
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
// FORM: linalg_gpu_1369 seeds=2 rank=1..3 param=0..17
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
// FORM: linalg_refuse_1369 seeds=1 rank=0..0 param=0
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
// FORM: mvnormal_1369 seeds=1 rank=0..0 param=0,1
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

// #1457 small-matrix slogdet sign on NaN (0=2x2, 1=3x3): Stock sign(NaN) == 0.0.
// FORM: slogdet_nan_1457 seeds=0 rank=0..0 param=0,1
static void f_slogdet_nan_1457(const row *r) {
    mlx_array a, l0=mlx_array_new();
    if(r->param==0) {
        const float m2[4]={NAN,1.0f,2.0f,3.0f};
        a=mlx_array_new_data(m2,(int[]){2,2},2,MLX_FLOAT32);
    } else {
        const float m3[9]={NAN,1.0f,0.0f,2.0f,3.0f,1.0f,0.5f,-1.0f,2.0f};
        a=mlx_array_new_data(m3,(int[]){3,3},2,MLX_FLOAT32);
    }
    RUN(mlx_linalg_slogdet(&y,&l0,a,cpu_s));
    release(l0); release(a);
}

// #1457 item 19: solve and solve_triangular with f32 `a` and f64 `b` (factor/invert `a` in f32,
// promote only in the matmul). 0=solve 1D b, 1=solve 2D b, 2=solve_triangular lower 1D b,
// 3=solve_triangular upper 2D b.
// FORM: solve_mixed_1457 seeds=0 rank=0..0 param=0..3
static void f_solve_mixed_1457(const row *r) {
    const float a_full[9]={1.1f,2.3f,-0.7f, 3.7f,-1.9f,0.4f, -0.5f,4.1f,2.9f};
    const float a_low[9] ={1.1f,0.0f,0.0f,  3.7f,-1.9f,0.0f, -0.5f,4.1f,2.9f};
    const float a_up[9]  ={1.1f,2.3f,-0.7f, 0.0f,-1.9f,0.4f,  0.0f,0.0f,2.9f};
    const double b1[3]={1.234567890123456,-2.345678901234567,0.987654321098765};
    const double b2[6]={1.234567890123456,-0.5,-2.345678901234567,1.75,0.987654321098765,-3.25};
    const int p=r->param;
    const float *ap=(p==2)?a_low:((p==3)?a_up:a_full);
    mlx_array a=mlx_array_new_data(ap,(int[]){3,3},2,MLX_FLOAT32);
    mlx_array b=(p==0||p==2)
        ? mlx_array_new_data(b1,(int[]){3},1,MLX_FLOAT64)
        : mlx_array_new_data(b2,(int[]){3,2},2,MLX_FLOAT64);
    if(p<=1) { RUN(mlx_linalg_solve(&y,a,b,cpu_s)); }
    else     { RUN(mlx_linalg_solve_triangular(&y,a,b,p==3,cpu_s)); }
    release(a); release(b);
}
