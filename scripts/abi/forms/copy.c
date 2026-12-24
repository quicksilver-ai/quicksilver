// Parity forms for copy (included via forms.inc; metadata parsed by parity.py).

// FORM: astype seeds=1 rank=1..6 param=dtype
X_FORM(f_astype,mlx_astype(&y,x,(mlx_dtype)r->param,s))

// Extended Stock copy.metal coverage (#1369):
// param 0 = transposed 2D astype to bfloat16 (g2_copy)
// param 1 = transposed 4D astype to float32 (gn2_copy, odd inner tail)
// param 2 = 4D KV-style slice_update (gg1/gg2)
// param 3 = 4D strided slice_update with step=2 on all axes (ggn2)
// param 4 = 2D negative-step (-2) slice_update (negative out_strides)
// param 5 = 2D broadcast scalar slice_update
// param 6 = 2D transposed constant pad (fill + barrier + gg2)
// param 7 = 3D transposed concatenate along axis 1 (concurrent GeneralGeneral wave)
// FORM: copy_ext1 seeds=1 rank=2..4 param=0,1,6
static void f_copy_ext1(const row *r) {
    note_input(r,r->dt);
    if(r->param==0) {
        mlx_array x=in(r,0),t=mlx_array_new();
        OK(mlx_transpose(&t,x,s));
        RUN(mlx_astype(&y,t,MLX_BFLOAT16,s));
        release(t); release(x);
    } else if(r->param==1) {
        mlx_array x=in(r,0),t=mlx_array_new();
        OK(mlx_transpose_axes(&t,x,(int[]){2,0,3,1},4,s));
        RUN(mlx_astype(&y,t,MLX_FLOAT32,s));
        release(t); release(x);
    } else if(r->param==6) {
        mlx_array x=in(r,0),t=mlx_array_new(),pv=mlx_array_new_float(1.5f),pvc=mlx_array_new();
        OK(mlx_transpose(&t,x,s));
        OK(mlx_astype(&pvc,pv,r->dt,s));
        RUN(mlx_pad(&y,t,(int[]){0,1},2,(int[]){1,2},2,(int[]){2,1},2,pvc,"constant",s));
        release(pvc); release(pv); release(t); release(x);
    } else {
        exit(3);
    }
}

// FORM: copy_ext2 seeds=2 rank=2..4 param=2..5,7
static void f_copy_ext2(const row *r) {
    note_input(r,r->dt);
    if(r->param==2) {
        mlx_array dst=in(r,0);
        int udims[4]={r->dims[0],r->dims[1],3,r->dims[3]};
        mlx_array upd=make_with(r->dt,udims,4,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,dst,upd,(int[]){0,0,5,0},4,(int[]){r->dims[0],r->dims[1],8,r->dims[3]},4,(int[]){1,1,1,1},4,s));
        release(dst); release(upd);
    } else if(r->param==3) {
        mlx_array dst=in(r,0);
        int udims[4]={(r->dims[0]+1)/2,(r->dims[1]+1)/2,(r->dims[2]+1)/2,(r->dims[3]+1)/2};
        mlx_array upd=make_with(r->dt,udims,4,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,dst,upd,(int[]){0,0,0,0},4,r->dims,4,(int[]){2,2,2,2},4,s));
        release(dst); release(upd);
    } else if(r->param==4) {
        mlx_array dst=in(r,0);
        int cols=r->dims[1],len=(cols-2+1)/2;
        int udims[2]={r->dims[0],len};
        mlx_array upd=make_with(r->dt,udims,2,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,dst,upd,(int[]){0,cols-1},2,(int[]){r->dims[0],1},2,(int[]){1,-2},2,s));
        release(dst); release(upd);
    } else if(r->param==5) {
        mlx_array dst=in(r,0);
        int one=1;
        mlx_array upd=make_with(r->dt,&one,1,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,dst,upd,(int[]){1,2},2,(int[]){r->dims[0],r->dims[1]-3},2,(int[]){1,2},2,s));
        release(dst); release(upd);
    } else if(r->param==7) {
        mlx_array a=in(r,0),b=in(r,1),ta=mlx_array_new(),tb=mlx_array_new();
        OK(mlx_transpose_axes(&ta,a,(int[]){1,0,2},3,s));
        OK(mlx_transpose_axes(&tb,b,(int[]){1,0,2},3,s));
        mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){ta,tb},2);
        RUN(mlx_concatenate_axis(&y,v,1,s));
        mlx_vector_array_free(v); release(ta); release(tb); release(a); release(b);
    } else {
        exit(3);
    }
}
